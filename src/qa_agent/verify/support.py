"""Support checking: verify each claim against its cited passages.

Support calls are the slow part of verification (one model call per claim
and candidate passage). Claims run in a bounded thread pool, at most
SUPPORT_CHECK_WORKERS (default 4) model calls at once, and results keep
their input order. A claim's candidate passages are checked one at a time,
strongest tier first, and the search stops as soon as the outcome is
settled: the verifier runs on Groq's free tier (8,000 tokens a minute), so
a call that cannot change the verdict is never made. The first failed call
(e.g. Groq 429s after the model's own retries) ends the whole check.

check_claims_support_batched (used by the verify node) keeps that
per-claim search but sends every claim waiting on the same passage in one
call (prompt "support_batch": the passage once, the claims numbered),
falling back to one call per claim for any claim the batched reply does
not answer cleanly.

check_claims_support_all (used when the verify model's primary is Claude,
FallbackChain.prefers_single_call) sends the claims with their candidate
passages in one call per chunk of up to SUPPORT_ALL_CHUNK_CLAIMS claims,
chunks in parallel (prompt "support_all"; each cited passage once per
chunk). A chunk whose reply hit the reply cap is split in two and asked
again, never claim by claim. Every answer gets the same span check and the
same strongest-tier-first decision; a claim the replies do not settle goes
through check_claims_support_batched.

Every path reads a passage through verify.text.passage_text: the same first
PASSAGE_TEXT_CHARS characters the drafter saw, and the span check runs on
that text too, so a span from text no checker read is no evidence.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

from qa_agent.evidence.tiers import TIER_1, TIER_2, TIER_3, TIER_BG
from qa_agent.models import BaseModel, ModelUnavailableError, ReplyTruncatedError
from qa_agent.prompts import SUPPORT_ALL_PROMPT, VERIFY_SUPPORT_BATCH_PROMPT, PromptStore
from qa_agent.verify.text import PASSAGE_TEXT_CHARS, passage_text

logger = logging.getLogger(__name__)

VERDICTS = ("supported", "contradicted", "not_found")

DEFAULT_SUPPORT_WORKERS = 4
MAX_SUPPORT_WORKERS = 16

# Claims per support_all call. Longer answers are cut into balanced chunks
# checked in parallel: a 30-claim answer is two calls of 15, each well under
# the support_all reply cap (config.CLAUDE_CALL_PROFILES) with Haiku's
# thinking, and two shorter replies finish sooner than one long one.
SUPPORT_ALL_CHUNK_CLAIMS = 15

# Characters of each passage sent in the single support call: the shared
# cap, so the checker sees exactly what the drafter saw.
SUPPORT_ALL_PASSAGE_CHARS = PASSAGE_TEXT_CHARS
_TIER_LABELS = {TIER_1: "tier 1, peer-reviewed", TIER_2: "tier 2, fact-check",
                TIER_3: "tier 3, preprint", TIER_BG: "background"}

# Support from these tiers is overridden by a contradicting tier-1 passage:
# "where the two disagree the paper wins" (plan, Sources).
_OVERRIDABLE_TIERS = (TIER_BG, TIER_3)
# Strongest first when choosing which supporting passage a verdict rests on.
_TIER_RANK = {TIER_1: 0, TIER_2: 1, TIER_3: 2, TIER_BG: 3}


def support_workers() -> int:
    """Concurrent support calls: SUPPORT_CHECK_WORKERS, default 4.

    A non-integer or empty value gives the default; the value is clamped to
    1..MAX_SUPPORT_WORKERS.
    """
    raw = (os.getenv("SUPPORT_CHECK_WORKERS") or "").strip()
    try:
        n = int(raw)
    except ValueError:
        return DEFAULT_SUPPORT_WORKERS
    return max(1, min(n, MAX_SUPPORT_WORKERS))


def check_support(
    claim: str,
    passage_text: str,
    model: BaseModel,
    prompt_store: PromptStore,
) -> dict:
    """Check whether a passage supports a claim.

    Returns dict with:
    - verdict: "supported" | "contradicted" | "not_found"
    - span: str (exact text span from the passage, or empty)

    Any output that is not a JSON object with a known verdict counts as
    not_found: the verifier's reply is data, never trusted on its word.
    """
    return _support_call(claim, passage_text, model, support_system_text(prompt_store))


def support_system_text(prompt_store: PromptStore) -> str:
    """The active support-check prompt. Read it in the calling thread: the
    prompt store's SQLite connection may not be used from worker threads."""
    prompt = prompt_store.get_active("support_check")
    return prompt.text if prompt else "Check if passage supports the claim."


def _support_call(claim: str, passage_text: str, model: BaseModel, system_text: str) -> dict:
    user_message = f"Claim: {claim}\n\nPassage: {passage_text}"
    response = model.generate(system_text, user_message)
    return _parse_support(response)


def _parse_support(response) -> dict:
    data = _json_object(response)
    if data is None:
        return {"verdict": "not_found", "span": ""}
    return _verdict_of(data) or {"verdict": "not_found", "span": _span_of(data)}


def _json_object(response) -> dict | None:
    """The JSON object in a model reply (code fences allowed), else None."""
    if not isinstance(response, str):
        return None
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _verdict_of(data: dict) -> dict | None:
    """{verdict, span} from a parsed reply; None when the verdict is unknown."""
    verdict = data.get("verdict", "not_found")
    verdict = verdict.strip().lower().replace(" ", "_") if isinstance(verdict, str) else None
    if verdict not in VERDICTS:
        return None
    return {"verdict": verdict, "span": _span_of(data)}


def _span_of(data: dict) -> str:
    span = data.get("span", "")
    return span.strip() if isinstance(span, str) else ""


# --- batched support ----------------------------------------------------------

def support_batch_system_text(prompt_store: PromptStore) -> str:
    """The active batched support prompt (read it in the calling thread)."""
    prompt = prompt_store.get_active("support_batch")
    return prompt.text if prompt else VERIFY_SUPPORT_BATCH_PROMPT


def check_claims_batch(
    claims: list[str],
    passage,
    model: BaseModel,
    prompt_store: PromptStore | None = None,
    *,
    system_text: str | None = None,
    single_text: str | None = None,
    abort: threading.Event | None = None,
) -> list[dict]:
    """Check several claims against one passage in a single model call.

    The passage (a passage dict or its text) is sent once with the claims
    numbered from 1; the reply must be {"results": [{"claim_index",
    "verdict", "span"}]}. Each answer gets the same span check as a single
    call (a "supported" verdict, or any span, must be found word for word in
    the passage). A claim whose answer is missing, has an unknown verdict,
    or whose index appears more than once falls back to its own single
    support call; a malformed reply falls back for every claim. One claim
    alone is a single call.

    Returns one {verdict, span} per claim, in input order.
    """
    text = passage_text(passage)
    claims = list(claims)
    if not claims:
        return []
    if single_text is None:
        single_text = support_system_text(prompt_store)
    if len(claims) == 1:
        return [_check_text(claims[0], text, model, single_text)]
    if system_text is None:
        system_text = support_batch_system_text(prompt_store)

    numbered = "\n".join(f"{i}. {' '.join(str(c).split())}" for i, c in enumerate(claims, 1))
    response = model.generate(system_text, f"Claims:\n{numbered}\n\nPassage: {text}")
    answers = _parse_batch(response, len(claims))

    results = []
    for i, claim in enumerate(claims):
        answer = answers.get(i)
        if answer is None:
            if abort is not None and abort.is_set():
                raise _SupportAborted("another support check failed")
            results.append(_check_text(claim, text, model, single_text))
        else:
            results.append(_span_checked(answer, text))
    return results


def _parse_batch(response, n: int) -> dict[int, dict]:
    """Usable answers of a batched reply: {claim position (0-based): {verdict, span}}.

    Items with an index outside 1..n are ignored; an index given twice and an
    item with an unknown verdict yield no answer for that claim.
    """
    data = _json_object(response)
    results = data.get("results") if data is not None else None
    if not isinstance(results, list):
        return {}
    answers: dict[int, dict | None] = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        idx = _claim_index(item.get("claim_index"))
        if idx is None or not 1 <= idx <= n:
            continue
        answers[idx - 1] = None if idx - 1 in answers else _verdict_of(item)
    return {i: a for i, a in answers.items() if a is not None}


def _claim_index(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def check_claims_support_batched(
    items: list[tuple[str, list[str]]],
    passages_by_id: dict[str, dict],
    model: BaseModel,
    prompt_store: PromptStore,
    workers: int | None = None,
) -> list[dict]:
    """check_claims_support with claims that wait on the same passage batched.

    Each claim keeps check_claim_support's search: candidates strongest tier
    first, one at a time, stopping once settled, and the same decision. The
    search runs in rounds: every unsettled claim's next candidate is looked
    up, claims waiting on the same passage share one check_claims_batch
    call, and the round's calls run in the bounded worker pool (at most
    `workers`, default support_workers(), at once). Results are in input
    order; the first failed call ends the whole check as in
    check_claims_support.
    """
    items = list(items)
    if not items:
        return []
    n = workers or support_workers()
    abort = threading.Event()
    single_text = support_system_text(prompt_store)
    batch_text = support_batch_system_text(prompt_store)

    candidates = [_ranked_candidates(pids, passages_by_id) for _, pids in items]
    checked: list[list[tuple[str, dict, dict]]] = [[] for _ in items]
    pending = [i for i, cands in enumerate(candidates) if cands]

    def run(group: tuple[str, list[int]]) -> list[dict]:
        pid, members = group
        if abort.is_set():
            raise _SupportAborted("another support check failed")
        return check_claims_batch([items[i][0] for i in members], passages_by_id[pid], model,
                                  system_text=batch_text, single_text=single_text, abort=abort)

    while pending:
        groups: dict[str, list[int]] = {}
        for i in pending:
            groups.setdefault(candidates[i][len(checked[i])][0], []).append(i)
        tasks = list(groups.items())
        for (pid, members), results in zip(tasks, _map(run, tasks, n, abort)):
            for i, result in zip(members, results):
                checked[i].append((pid, passages_by_id[pid], result))
        pending = [i for i in pending
                   if len(checked[i]) < len(candidates[i])
                   and not _settled(checked[i], candidates[i][len(checked[i]):])]
    return [_decide(c) for c in checked]


def check_claim_support(
    claim: str,
    passage_ids: list[str],
    passages_by_id: dict[str, dict],
    model: BaseModel,
    prompt_store: PromptStore,
    *,
    system_text: str | None = None,
    abort: threading.Event | None = None,
) -> dict:
    """Check a claim against its candidate passages, with the span check.

    Candidates are checked one at a time, strongest tier first (peer-reviewed
    papers, then library textbooks, fact-checks, preprints, background; the
    given order within a tier), and the search stops once the outcome is
    settled (_settled): a tier-1 support, two fact-check supports, or any
    other support once every stronger candidate has been checked. Because
    every tier-1 candidate comes first, a tier-1 contradiction is always seen
    before background or preprint support is accepted.

    A "supported" verdict must come with a non-empty span that appears word
    for word in the passage (rules.check_span), or it is downgraded to
    not_found. Any other verdict with a span that is not in the passage is
    downgraded too: a verifier that invents its evidence is not believed.

    Decision over the checked passages:
    - supported when any passage supports it, resting on the strongest-tier
      supporter (first in check order within a tier);
    - except that a tier-1 contradiction beats support that comes only from
      background or preprint passages: the paper wins (plan, Sources);
    - otherwise contradicted when any passage contradicts it (a tier-1
      contradiction first), else not_found.

    `abort` is set by check_claims_support when another claim's call failed;
    no further call is made then.

    Returns dict with:
    - verdict: "supported" | "contradicted" | "not_found"
    - span: the evidence span (empty when none survived)
    - passage_id: the passage the verdict rests on ("" when none)
    - supporting_ids: every checked passage that supported the claim
    - overridden_by: the tier-1 passage id that overrode background or
      preprint support ("" otherwise)
    """
    candidates = _ranked_candidates(passage_ids, passages_by_id)
    if not candidates:
        return _decide([])
    if system_text is None:
        system_text = support_system_text(prompt_store)

    checked: list[tuple[str, dict, dict]] = []
    for i, (pid, passage) in enumerate(candidates):
        if abort is not None and abort.is_set():
            raise _SupportAborted("another support check failed")
        checked.append((pid, passage, _check_one(claim, passage, model, system_text)))
        if _settled(checked, candidates[i + 1:]):
            break
    return _decide(checked)


def check_claims_support(
    items: list[tuple[str, list[str]]],
    passages_by_id: dict[str, dict],
    model: BaseModel,
    prompt_store: PromptStore,
    workers: int | None = None,
) -> list[dict]:
    """check_claim_support for every (claim, passage_ids) item, in parallel.

    At most `workers` (default support_workers()) claims, and so model calls,
    are in flight at once. Results are in input order. The first exception
    is re-raised after cancelling the claims not yet started and stopping
    the running ones before their next call.
    """
    n = workers or support_workers()
    abort = threading.Event()
    system_text = support_system_text(prompt_store) if items else ""
    return _map(
        lambda item: check_claim_support(item[0], item[1], passages_by_id, model, prompt_store,
                                         system_text=system_text, abort=abort),
        list(items), n, abort,
    )


# --- single call (Claude primary) -------------------------------------------------

def support_all_system_text(prompt_store: PromptStore | None) -> str:
    """The active single-call support prompt (read it in the calling thread)."""
    prompt = prompt_store.get_active("support_all") if prompt_store is not None else None
    return prompt.text if prompt else SUPPORT_ALL_PROMPT


def check_claims_support_all(
    items: list[tuple[str, list[str]]],
    passages_by_id: dict[str, dict],
    model: BaseModel,
    prompt_store: PromptStore,
    *,
    fallback_model: BaseModel | None = None,
    workers: int | None = None,
    chunk_claims: int | None = None,
) -> list[dict]:
    """check_claims_support_batched in one model call per chunk of claims.

    The claims that have candidate passages are cut, in order, into
    balanced chunks of at most ``chunk_claims`` (default
    SUPPORT_ALL_CHUNK_CLAIMS); the chunks run in parallel (at most
    ``workers``, default support_workers(), at once), one model call each.
    A chunk's user message numbers its claims from 1 ("<n>. <claim>
    [candidates: <id>, ...]", candidates strongest tier first) and sends
    each of their passages once, as "[P<k> id=<id>] (<tier>) <title>" and
    its passage_text (the first PASSAGE_TEXT_CHARS characters, as the
    drafter saw them) on one line. The reply must be {"results":
    [{"claim_index", "passage_id", "verdict", "span"}]}; a "P<k>" label is
    accepted as the id.

    Every answer gets the span check (_span_checked). A claim is decided
    from its answers walked in check order, exactly as the batched search
    would: stop once _settled, or when every candidate was answered. A
    claim whose answers stop short of that (a missing claim or candidate,
    an unknown verdict, an index or passage that is not its own, two
    different answers for one passage, or a malformed reply) goes through
    check_claims_support_batched on ``fallback_model`` (default ``model``).

    A chunk whose reply stopped at the reply cap (ReplyTruncatedError) is
    split in two and both halves are asked again, in parallel; a half (or
    a single claim) that still does not fit goes to the batched path. Only
    one split: each support_all call is billed at its full reply cap, so a
    model that keeps truncating costs at most three calls per chunk. A chunk that is
    otherwise unavailable (ModelUnavailableError) sends its claims to the
    batched path while the other chunks' answers are kept; when every
    chunk is unavailable the first error propagates, and the caller then
    runs the batched path on its whole chain. Returns one result per item,
    in input order, shaped like check_claim_support's.
    """
    items = list(items)
    candidates = [_ranked_candidates(pids, passages_by_id) for _, pids in items]
    results: list[dict | None] = [None if cands else _decide([]) for cands in candidates]
    asked = [i for i, cands in enumerate(candidates) if cands]
    if not asked:
        return results  # type: ignore[return-value]

    system_text = support_all_system_text(prompt_store)  # read in this thread
    n_workers = workers or support_workers()
    size = max(1, chunk_claims or SUPPORT_ALL_CHUNK_CLAIMS)

    def ask(chunk: list[int], may_split: bool = True
            ) -> tuple[dict[int, dict[str, dict]], list[int], list[BaseException]]:
        """(answers, claims with no reply, unavailable errors) for one chunk.
        A truncated chunk is split in two once (may_split); a half that
        truncates again leaves its claims to the batched path."""
        try:
            return _support_all_call(chunk, items, candidates, passages_by_id, model,
                                     system_text), [], []
        except ReplyTruncatedError as exc:
            if len(chunk) == 1 or not may_split:
                logger.warning("support_all reply for %d claim(s) stopped at its reply cap (%s); "
                               "checking them on the batched path", len(chunk), exc)
                return {}, list(chunk), []
            logger.warning("support_all reply for %d claims stopped at its reply cap; "
                           "asking again in two halves", len(chunk))
            answers: dict[int, dict[str, dict]] = {}
            open_claims: list[int] = []
            errors: list[BaseException] = []
            halves = _balanced_chunks(chunk, (len(chunk) + 1) // 2)
            for part in _map(lambda half: ask(half, may_split=False), halves, n_workers):
                answers.update(part[0])
                open_claims.extend(part[1])
                errors.extend(part[2])
            return answers, open_claims, errors
        except ModelUnavailableError as exc:
            return {}, list(chunk), [exc]

    outcomes = _map(ask, _balanced_chunks(asked, size), n_workers)
    errors = [err for _, _, errs in outcomes for err in errs]
    answers: dict[int, dict[str, dict]] = {}
    for part, _, _ in outcomes:
        answers.update(part)
    if errors and not answers:
        raise errors[0]

    unresolved = []
    for i in asked:
        decided = _resolve_answers(candidates[i], answers.get(i, {}))
        if decided is None:
            unresolved.append(i)
        else:
            results[i] = decided
    if unresolved:
        rest = check_claims_support_batched([items[i] for i in unresolved], passages_by_id,
                                            fallback_model or model, prompt_store, workers)
        for i, result in zip(unresolved, rest):
            results[i] = result
    return results  # type: ignore[return-value]


def _balanced_chunks(indices: list[int], size: int) -> list[list[int]]:
    """``indices`` in order, cut into the fewest chunks of at most ``size``,
    their lengths differing by at most one."""
    count = -(-len(indices) // size)
    base, extra = divmod(len(indices), count)
    chunks, start = [], 0
    for k in range(count):
        end = start + base + (1 if k < extra else 0)
        chunks.append(indices[start:end])
        start = end
    return chunks


def _support_all_call(
    chunk: list[int],
    items: list[tuple[str, list[str]]],
    candidates: list[list[tuple[str, dict]]],
    passages_by_id: dict[str, dict],
    model: BaseModel,
    system_text: str,
) -> dict[int, dict[str, dict]]:
    """One support_all call for the claims at ``chunk``: span-checked answers
    {item index: {passage id: result}}."""
    labels: dict[str, str] = {}
    for i in chunk:
        for pid, _ in candidates[i]:
            labels.setdefault(pid, f"P{len(labels) + 1}")
    claim_lines = "\n".join(
        f"{n}. {' '.join(str(items[i][0]).split())} "
        f"[candidates: {', '.join(pid for pid, _ in candidates[i])}]"
        for n, i in enumerate(chunk, 1)
    )
    passage_lines = "\n\n".join(_support_all_passage(label, pid, passages_by_id[pid])
                                 for pid, label in labels.items())
    response = model.generate(system_text, f"Claims:\n{claim_lines}\n\nPassages:\n{passage_lines}")
    return _parse_support_all(response, chunk, candidates, labels)


def _support_all_passage(label: str, pid: str, passage: dict) -> str:
    tier = _TIER_LABELS.get(_tier(passage), f"tier {_tier(passage)}")
    title = " ".join(str(passage.get("title") or "").split())
    text = " ".join(passage_text(passage).split())
    return f"[{label} id={pid}] ({tier}) {title}".rstrip() + f"\n{text}"


def _parse_support_all(
    response, asked: list[int], candidates: list[list[tuple[str, dict]]], labels: dict[str, str],
) -> dict[int, dict[str, dict]]:
    """Span-checked answers of a single-call reply: {item index: {passage id: result}}."""
    data = _json_object(response)
    rows = data.get("results") if data is not None else None
    if not isinstance(rows, list):
        return {}
    by_label = {label: pid for pid, label in labels.items()}
    seen: dict[tuple[int, str], dict | None] = {}
    conflicted: set[tuple[int, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        n = _claim_index(row.get("claim_index"))
        if n is None or not 1 <= n <= len(asked):
            continue
        i = asked[n - 1]
        raw = row.get("passage_id")
        if not isinstance(raw, str):
            continue
        own = dict(candidates[i])
        pid = raw.strip()
        pid = pid if pid in own else by_label.get(pid, "")
        if pid not in own:
            continue
        verdict = _verdict_of(row)
        result = _span_checked(verdict, passage_text(own[pid])) if verdict else None
        key = (i, pid)
        if key in seen and seen[key] != result:
            conflicted.add(key)
        seen[key] = result
    answers: dict[int, dict[str, dict]] = {}
    for (i, pid), result in seen.items():
        if result is not None and (i, pid) not in conflicted:
            answers.setdefault(i, {})[pid] = result
    return answers


def _resolve_answers(cands: list[tuple[str, dict]], answered: dict[str, dict]) -> dict | None:
    """The batched search's decision from answers given all at once, or
    None when the answers stop before the search would have."""
    checked: list[tuple[str, dict, dict]] = []
    for j, (pid, passage) in enumerate(cands):
        if pid not in answered:
            return None
        checked.append((pid, passage, answered[pid]))
        if _settled(checked, cands[j + 1:]):
            break
    return _decide(checked)


# --- helpers ----------------------------------------------------------------


def _ranked_candidates(passage_ids, passages_by_id: dict[str, dict]) -> list[tuple[str, dict]]:
    """A claim's known candidate passages, deduplicated, in check order."""
    return sorted(
        ((pid, passages_by_id[pid]) for pid in dict.fromkeys(passage_ids or []) if passages_by_id.get(pid)),
        key=lambda item: _check_rank(item[1]),
    )

class _SupportAborted(RuntimeError):
    """A support check skipped because another one failed (never surfaces)."""


def _map(fn, items: list, workers: int, abort: threading.Event | None = None) -> list:
    """fn over items, in order; threads only when there is something to overlap.

    Each task runs in a copy of the caller's context so tracing spans
    (Langfuse / OpenTelemetry context variables) nest under the caller. The
    first task to fail sets `abort`, pending tasks are cancelled and its
    exception is re-raised once the running ones have returned.
    """
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futures = [pool.submit(contextvars.copy_context().run, fn, item) for item in items]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        failed = [f for f in futures if f in done and f.exception() is not None]
        if failed:
            if abort is not None:
                abort.set()
            for f in futures:
                f.cancel()
            raise next((f.exception() for f in failed if not isinstance(f.exception(), _SupportAborted)),
                       failed[0].exception())
        return [f.result() for f in futures]


def _check_one(claim: str, passage: dict, model: BaseModel, system_text: str) -> dict:
    """One support call plus the span check (safe to run in a worker thread)."""
    return _check_text(claim, passage_text(passage), model, system_text)


def _check_text(claim: str, passage_text: str, model: BaseModel, system_text: str) -> dict:
    return _span_checked(_support_call(claim, passage_text, model, system_text), passage_text)


def _span_checked(result: dict, passage_text: str) -> dict:
    """Downgrade a verdict whose evidence is not in the passage to not_found."""
    from qa_agent.verify.rules import check_span

    verdict = result.get("verdict", "not_found")
    span = result.get("span", "")
    if (verdict == "supported" or span) and not check_span(span, passage_text):
        # Supported needs real evidence; a fabricated span is no evidence.
        verdict, span = "not_found", ""
    return {"verdict": verdict, "span": span}


def _check_rank(passage: dict) -> tuple[int, int]:
    """Check order: tier 1 papers, tier 1 library, tier 2, tier 3, background."""
    from qa_agent.verify.rules import is_library

    return _TIER_RANK.get(_tier(passage), len(_TIER_RANK)), int(is_library(passage))


def _settled(checked: list[tuple[str, dict, dict]], remaining: list[tuple[str, dict]]) -> bool:
    """True when no unchecked candidate can change the outcome.

    Candidates come strongest tier first, so once a claim is supported only
    a second fact-check can still matter (two independent tier-2 passages
    pass the tier rule where one does not).
    """
    tiers = [_tier(p) for _, p, r in checked if r["verdict"] == "supported"]
    if not tiers:
        return False
    if TIER_1 in tiers or tiers.count(TIER_2) >= 2:
        return True
    return not (TIER_2 in tiers and remaining and _tier(remaining[0][1]) == TIER_2)


def _tier(passage: dict) -> int:
    return passage.get("tier", TIER_3)


def _decide(checked: list[tuple[str, dict, dict]]) -> dict:
    supported = [(pid, p, r) for pid, p, r in checked if r["verdict"] == "supported"]
    contradicted = [(pid, p, r) for pid, p, r in checked if r["verdict"] == "contradicted"]
    tier1_contra = [c for c in contradicted if _tier(c[1]) == TIER_1]

    if supported:
        best = min(supported, key=lambda c: _TIER_RANK.get(_tier(c[1]), len(_TIER_RANK)))
        only_weak = all(_tier(p) in _OVERRIDABLE_TIERS for _, p, _ in supported)
        if not (only_weak and tier1_contra):
            return {
                "verdict": "supported", "span": best[2]["span"], "passage_id": best[0],
                "supporting_ids": [pid for pid, _, _ in supported], "overridden_by": "",
            }
        pid, _, res = tier1_contra[0]
        return {
            "verdict": "contradicted", "span": res["span"], "passage_id": pid,
            "supporting_ids": [pid for pid, _, _ in supported], "overridden_by": pid,
        }

    if contradicted:
        pid, _, res = (tier1_contra or contradicted)[0]
        return {"verdict": "contradicted", "span": res["span"], "passage_id": pid,
                "supporting_ids": [], "overridden_by": ""}
    return {"verdict": "not_found", "span": "", "passage_id": "", "supporting_ids": [], "overridden_by": ""}
