"""Answer cache: a question asked again costs $0 and returns at once.

One ``answer_cache`` row per normalized question (``normalize_question``:
the genuine question nodes.plan.sanitize_question keeps, NFKC, trailing
sentence punctuation and outer whitespace dropped, whitespace collapsed).
The key is conservative, because an exact hit is served without a word:
a word is lowercased only when no letter after its first is a capital
("What" -> "what", but CO, NO, US and mRNA keep their case), and
punctuation that belongs to a token stays ("C#", "C++", "5%", "and/or",
"fine-tuning", "-40", "3.5"); other punctuation becomes a space. Looser
matches are near hits, which are only suggestions. A row points at the run
that answered it (``run_id``); the answer, its passages, claims and steps
stay on that run.

Lookup (``lookup``):

- exact: the normalized question has an unexpired row whose run still has
  the row's status and whose stored question still normalizes to the key
  (a row keyed by an older, looser normalization is not served).
  graph.iter_pipeline serves it: a new run is created,
  ``runs.cached_from`` points at the source run, the answer and status are
  copied, cost_usd is 0 and no model or source is called (``serve``).
- near: no exact row, but an answered row's question embedding has cosine
  >= NEAR_THRESHOLD (env ANSWER_CACHE_NEAR_THRESHOLD) with this one. A near
  hit is a suggestion only, never served by itself: the Ask page calls
  ``lookup`` before it starts a run and offers "Show that answer / Ask
  anyway". iter_pipeline looks up exact rows only (no embedding).

Storage (``maybe_store``, called by iter_pipeline after a run finishes):
only live runs (mode "live") of the ask flow (origin not eval or learn) on
real models (no model name with "mock", QA_AGENT_MOCK_MODELS unset; the
predicate is injectable), never a run reviewed "wrong".

- answered with a passed final check: kept ANSWER_TTL (30 days);
- abstained for a content reason, kept ABSTAIN_TTL (7 days): the final
  check found a premise problem; or, when every source had its full say
  (no tool error, and the retrieve record shows no call cut short by the
  step's deadline, no planned call skipped, no enabled source skipped for
  a cooldown and no optional source's 429), the sources do not answer the
  question or the answer did not address it (only when nothing was pruned
  by verify or the final check: a pruned answer that misses the point is a
  quality failure), no evidence was found (NO_EVIDENCE_REASON), or the
  tier rule alone failed (NO_TIER_REASON with valid citations, a parsed
  relevant reply and every claim supported);
- nothing else: a source failure or a degraded retrieval, a quality
  failure of the final check (contradiction, uncited sentence, malformed
  reply), a check-model failure behind NO_TIER_REASON, failed
  verification, the budget, the kill switch or an error.

The retrieve record and verification_checks come from the run's final
state, else from its recorded steps; a run with no retrieve record at all
counts as clean.

Replacement (``_may_replace``): an expired row is always replaced, and a
live abstention is replaced by any answer, whatever its tier. A pinned
answer (a person checked it) is never replaced by a new run. Otherwise a
claude-tier row replaces a free-tier row for the same question, a free row
never replaces an unexpired claude row, and a newer row of the same tier
replaces an older one, except that an abstention never replaces an
unexpired answer. A pinned row (``pin_run``: an answer reviewed "correct")
does not expire; ``unpin_run`` (a later review that is neither "correct"
nor "wrong") ends the pin; ``invalidate_run`` (an answer reviewed "wrong")
deletes the row.

Every function takes an EvidenceStore (or anything with its ``_conn``, such
as the console's watched store) and never raises on a store without one:
the cache is an optimisation, a failure only means a miss.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal

import numpy as np

logger = logging.getLogger(__name__)

ANSWER_TTL = timedelta(days=30)
ABSTAIN_TTL = timedelta(days=7)
NEAR_THRESHOLD = 0.90
THRESHOLD_ENV = "ANSWER_CACHE_NEAR_THRESHOLD"
# ANSWER_CACHE=0 (or false / off / no) turns the cache off: no lookup, no store.
DISABLE_ENV = "ANSWER_CACHE"
TIERS = ("free", "claude")
_TIER_RANK = {"free": 0, "claude": 1}
# Origins that never read or write the cache (evals measure the pipeline).
EXCLUDED_ORIGINS = ("eval", "learn")
LIVE_MODE = "live"
_OFF_WORDS = frozenset({"0", "false", "off", "no"})
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_WS_RE = re.compile(r"\s+")
# Sentence punctuation (and whitespace) at the end of a question.
_TRAILING_RE = re.compile(r"[\s?!.]+$")
# Punctuation that belongs to its token wherever it stands: "C#", "5%",
# "and/or", "AT&T", "A*", "@name", "snake_case".
_TOKEN_PUNCT = frozenset("#%/&*@_")

CacheKind = Literal["exact", "near", "miss"]
EmbedFn = Callable[[str], Any]


@dataclass(frozen=True)
class CacheResult:
    """What lookup found: kind "exact" | "near" | "miss", the entry (a dict
    of the answer_cache row without its embedding) and the similarity
    (1.0 for an exact hit, the cosine for a near hit, None for a miss)."""

    kind: CacheKind
    entry: dict | None = None
    similarity: float | None = None


MISS = CacheResult("miss")


# --- normalization -----------------------------------------------------------------------


def normalize_question(question: Any) -> str:
    """The cache key of a question (module docstring): its genuine part
    (sanitize_question drops embedded instructions), NFKC, trailing
    sentence punctuation dropped, token punctuation kept, other punctuation
    replaced by spaces, whitespace collapsed, and only words with no
    capital after their first letter lowercased. "" for an empty or
    non-text question."""
    if not isinstance(question, str):
        return ""
    from qa_agent.nodes.plan import sanitize_question  # local: keeps this module light

    clean, _spans = sanitize_question(question)
    text = _TRAILING_RE.sub("", unicodedata.normalize("NFKC", clean or question).strip())
    text = "".join(ch if _keeps(text, i) else " " for i, ch in enumerate(text))
    return " ".join(_fold_case(word) for word in _WS_RE.split(text) if word)


def _keeps(text: str, i: int) -> bool:
    """Whether text[i] stays in the key: anything but punctuation; token
    punctuation (_TOKEN_PUNCT); a dash inside a word or before a number
    ("fine-tuning", "COVID-19", "-40"); a point inside or before a number
    ("3.5", ".5")."""
    ch = text[i]
    category = unicodedata.category(ch)
    if not category.startswith("P") or ch in _TOKEN_PUNCT:
        return True
    prev = text[i - 1] if i > 0 else ""
    nxt = text[i + 1] if i + 1 < len(text) else ""
    if category == "Pd":
        return nxt.isalnum() and (prev.isalnum() or nxt.isdigit())
    if ch == ".":
        return nxt.isdigit() and (prev.isdigit() or not prev.isalnum())
    return False


def _fold_case(word: str) -> str:
    """The word casefolded when no letter after its first is a capital
    ("What", "Co", "binary"); unchanged otherwise ("CO", "NO", "mRNA")."""
    letters = [ch for ch in word if ch.isalpha()]
    return word if any(ch.isupper() for ch in letters[1:]) else word.casefold()


def enabled() -> bool:
    """False when ANSWER_CACHE is 0 / false / off / no."""
    return (os.getenv(DISABLE_ENV) or "").strip().lower() not in _OFF_WORDS


def near_threshold() -> float:
    """NEAR_THRESHOLD, or ANSWER_CACHE_NEAR_THRESHOLD when it is a number in (0, 1]."""
    try:
        value = float(os.getenv(THRESHOLD_ENV) or NEAR_THRESHOLD)
    except ValueError:
        return NEAR_THRESHOLD
    return value if 0.0 < value <= 1.0 else NEAR_THRESHOLD


def default_embed(text: str) -> Any:
    """The MiniLM encoder evidence.index already loads (never a second copy;
    the onnxruntime encoder of evidence.embed)."""
    from qa_agent.evidence.index import _get_embed_model

    return _get_embed_model().encode(text)


def default_is_mock(model_names: Iterable[Any]) -> bool:
    """True when QA_AGENT_MOCK_MODELS is on or any model name contains "mock"."""
    if (os.getenv("QA_AGENT_MOCK_MODELS") or "").strip().lower() in _TRUE_WORDS:
        return True
    return any("mock" in str(name or "").lower() for name in model_names)


# --- plumbing ----------------------------------------------------------------------------


def _conn(store: Any) -> sqlite3.Connection | None:
    """The store's connection (through a wrapper's ``_store``); None without one."""
    for _ in range(3):
        conn = getattr(store, "_conn", None)
        if isinstance(conn, sqlite3.Connection):
            return conn
        store = getattr(store, "_store", None)
        if store is None:
            return None
    return None


def _utc(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _parse(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _entry(row: sqlite3.Row | dict | None) -> dict | None:
    if row is None:
        return None
    entry = dict(row)
    entry.pop("embedding", None)
    return entry


def _live(entry: dict, now: datetime | None = None) -> bool:
    """Pinned, or not yet expired."""
    if entry.get("pinned"):
        return True
    expires = _parse(entry.get("expires_at"))
    return expires is not None and expires > _utc(now)


def _source_ok(conn: sqlite3.Connection, entry: dict) -> bool:
    """The entry's run still exists with the entry's status and is not itself a served copy."""
    row = conn.execute("SELECT status, cached_from FROM runs WHERE id = ?", (entry["run_id"],)).fetchone()
    return row is not None and row["status"] == entry["status"] and not row["cached_from"]


def _related_ids(conn: sqlite3.Connection, run_id: str) -> list[str]:
    """The run and, for a served run, the source run it was served from."""
    ids = [str(run_id)]
    row = conn.execute("SELECT cached_from FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is not None and row["cached_from"]:
        ids.append(str(row["cached_from"]))
    return ids


def _unit(vector: Any) -> np.ndarray | None:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if arr.size and norm > 0 else None


# --- reading -----------------------------------------------------------------------------


def get_entry(store: Any, key: str) -> dict | None:
    """The row for a normalized question, expired or not; None without one."""
    conn = _conn(store)
    if conn is None or not key:
        return None
    return _entry(conn.execute("SELECT * FROM answer_cache WHERE key = ?", (key,)).fetchone())


def entry_for_run(store: Any, run_id: str) -> dict | None:
    """The row whose source is this run (or, for a served run, its source run)."""
    conn = _conn(store)
    if conn is None or not run_id:
        return None
    ids = _related_ids(conn, run_id)
    row = conn.execute(
        f"SELECT * FROM answer_cache WHERE run_id IN ({', '.join('?' for _ in ids)}) "
        "ORDER BY created_at DESC LIMIT 1", ids,
    ).fetchone()
    return _entry(row)


def lookup(store: Any, question: str, *, embed: EmbedFn | None | Literal[False] = None,
           threshold: float | None = None, now: datetime | None = None,
           pinned_only: bool = False) -> CacheResult:
    """Exact hit, near hit (a suggestion) or miss for a question.

    embed=False looks up exact rows only; None uses default_embed (MiniLM).
    threshold defaults to near_threshold(). Near hits are answered rows
    only. Any failure is a miss.

    Privacy: pinned_only=True (a visitor's lookup, like the public FAQ)
    suggests only pinned rows as near hits, so another visitor's unreviewed
    question is never shown. An exact hit is unaffected: the asker typed it."""
    conn = _conn(store)
    key = normalize_question(question)
    if conn is None or not key or not enabled():
        return MISS
    try:
        entry = get_entry(store, key)
        if (entry is not None and _live(entry, now) and _source_ok(conn, entry)
                and normalize_question(entry.get("question")) == key):
            return CacheResult("exact", entry, 1.0)
        if embed is False:
            return MISS
        return _near(conn, key, embed or default_embed,
                     near_threshold() if threshold is None else float(threshold), now,
                     pinned_only=pinned_only)
    except Exception as exc:  # noqa: BLE001 - a cache failure is a miss
        logger.warning("Answer cache lookup failed: %s", exc)
        return MISS


def _near(conn: sqlite3.Connection, key: str, embed: EmbedFn, threshold: float,
          now: datetime | None, *, pinned_only: bool = False) -> CacheResult:
    """Brute-force cosine over the unexpired answered rows with an embedding
    (pinned rows only when pinned_only)."""
    rows = [r for r in conn.execute(
        "SELECT * FROM answer_cache WHERE status = 'answered' AND embedding IS NOT NULL AND key != ?"
        + (" AND pinned = 1" if pinned_only else ""), (key,),
    ).fetchall() if _live(dict(r), now)]
    query = _unit(embed(key))
    if not rows or query is None:
        return MISS
    matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    if matrix.shape[1] != query.shape[0]:
        return MISS
    scores = matrix @ query
    for i in np.argsort(-scores):
        score = float(scores[i])
        if score < threshold:
            break
        entry = _entry(rows[int(i)])
        if _source_ok(conn, entry):
            return CacheResult("near", entry, min(score, 1.0))
    return MISS


def is_public_run(store: Any, run_id: str, now: datetime | None = None, *,
                  pinned_only: bool = False) -> bool:
    """True when the run is the source of an unexpired answered row: any
    visitor may open it (the FAQ links to it). pinned_only=True (the
    public FAQ) also requires the row to be pinned (reviewed correct)."""
    conn = _conn(store)
    if conn is None or not run_id:
        return False
    try:
        rows = conn.execute(
            "SELECT * FROM answer_cache WHERE run_id = ? AND status = 'answered'", (str(run_id),),
        ).fetchall()
        return any(_live(dict(r), now) and _source_ok(conn, dict(r))
                   and (not pinned_only or bool(r["pinned"])) for r in rows)
    except sqlite3.Error as exc:
        logger.warning("Answer cache check failed: %s", exc)
        return False


def faq_entries(store: Any, query: str | None = None, limit: int = 50,
                now: datetime | None = None, *, pinned_only: bool = False) -> list[dict]:
    """Unexpired answered rows, pinned first, then most hit, then newest;
    each row plus its run's answer and finished_at. query keeps the rows
    whose question holds every search word of it (store.tokenize_query).

    Privacy: pinned_only=True (the public FAQ) keeps only pinned rows, the
    answers the owner reviewed correct; another person's unreviewed
    question is listed for the owner only. (An exact repeat of a question
    is still served from an unpinned row: the asker typed it.)"""
    conn = _conn(store)
    if conn is None:
        return []
    from qa_agent.evidence.store import tokenize_query

    words = tokenize_query(query or "")
    rows = conn.execute(
        "SELECT c.*, r.answer AS answer, r.finished_at AS finished_at, r.cost_usd AS cost_usd "
        "FROM answer_cache c JOIN runs r ON r.id = c.run_id "
        "WHERE c.status = 'answered' AND r.status = 'answered' AND r.cached_from IS NULL "
        + ("AND c.pinned = 1 " if pinned_only else "")
        + "ORDER BY c.pinned DESC, c.hits DESC, c.created_at DESC",
    ).fetchall()
    out: list[dict] = []
    for row in rows:
        entry = _entry(row)
        if not _live(entry, now) or not all(w.casefold() in entry["key"].casefold() for w in words):
            continue
        out.append(entry)
        if len(out) >= max(int(limit), 0):
            break
    return out


def stats(store: Any, now: datetime | None = None) -> dict:
    """entries / answered / abstained / pinned (unexpired rows), hits (all
    rows), served (runs served from the cache), live_runs (live ask runs,
    served ones included), hit_rate (served / live_runs, None without
    runs) and saved_usd (each row's source run cost_usd times its hits)."""
    empty = {"entries": 0, "answered": 0, "abstained": 0, "pinned": 0, "hits": 0, "served": 0,
             "live_runs": 0, "hit_rate": None, "saved_usd": 0.0}
    conn = _conn(store)
    if conn is None:
        return empty
    rows = [dict(r) for r in conn.execute(
        "SELECT c.status, c.pinned, c.hits, c.expires_at, r.cost_usd AS cost_usd "
        "FROM answer_cache c LEFT JOIN runs r ON r.id = c.run_id",
    ).fetchall()]
    live = [r for r in rows if _live(r, now)]
    excluded = ", ".join("?" for _ in EXCLUDED_ORIGINS)
    served = conn.execute(
        f"SELECT COUNT(*) FROM runs WHERE cached_from IS NOT NULL AND origin NOT IN ({excluded})",
        EXCLUDED_ORIGINS,
    ).fetchone()[0]
    total = conn.execute(
        f"SELECT COUNT(*) FROM runs WHERE mode = ? AND origin NOT IN ({excluded})",
        (LIVE_MODE, *EXCLUDED_ORIGINS),
    ).fetchone()[0]
    return {
        "entries": len(live),
        "answered": sum(1 for r in live if r["status"] == "answered"),
        "abstained": sum(1 for r in live if r["status"] == "abstained"),
        "pinned": sum(1 for r in live if r["pinned"]),
        "hits": sum(int(r["hits"] or 0) for r in rows),
        "served": int(served or 0),
        "live_runs": int(total or 0),
        "hit_rate": (served / total) if total else None,
        "saved_usd": round(sum(float(r["cost_usd"] or 0.0) * int(r["hits"] or 0) for r in rows), 6),
    }


# --- writing -----------------------------------------------------------------------------


def record_hit(store: Any, key: str, now: datetime | None = None) -> None:
    """One more serve of the row: hits + 1, last_hit_at = now."""
    conn = _conn(store)
    if conn is None or not key:
        return
    conn.execute("UPDATE answer_cache SET hits = hits + 1, last_hit_at = ? WHERE key = ?",
                 (_utc(now).isoformat(), key))
    conn.commit()


def serve(store: Any, run_id: str, entry: dict, *, finish: bool = True,
          now: datetime | None = None) -> dict:
    """Make ``run_id`` (a new run) a copy of the entry's source run.

    Sets runs.cached_from and counts a hit. Returns {status, reason, answer,
    answer_passage_ids, source_run_id}; with finish=True the run is also
    finished with them and cost_usd 0 (graph.iter_pipeline finishes it
    through its own recorder instead)."""
    conn = _conn(store)
    source = store.get_run(entry["run_id"]) or {}
    status = source.get("status") or entry["status"]
    answered = status == "answered"
    served = {
        "status": status,
        "reason": source.get("status_reason"),
        "answer": (source.get("answer") or "") if answered else "",
        "answer_passage_ids": [str(i) for i in _json_ids(source.get("answer_passage_ids"))] if answered else [],
        "source_run_id": entry["run_id"],
    }
    if conn is not None:
        conn.execute("UPDATE runs SET cached_from = ? WHERE id = ?", (entry["run_id"], run_id))
        conn.commit()
    record_hit(store, entry["key"], now)
    if finish:
        store.finish_run(
            run_id, status, reason=served["reason"], duration_s=0.0, tool_error_count=0,
            answer=(served["answer"] or None) if answered else None,
            answer_passage_ids=served["answer_passage_ids"] if answered else None,
            cost_usd=0.0,
        )
    return served


def _json_ids(value: Any) -> list:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def maybe_store(
    store: Any,
    run_id: str,
    *,
    state: dict | None = None,
    model_tier: str | None = None,
    model_names: Iterable[Any] = (),
    is_mock: Callable[[list[str]], bool] | None = None,
    embed: EmbedFn | None | Literal[False] = None,
    now: datetime | None = None,
) -> bool:
    """Store the finished run as its question's cache row when the policy
    (module docstring) allows it; True when a row was written.

    state is the run's final state (its final_check wins over the step
    record); model_names adds names to the recorded step models the mock
    predicate (default_is_mock) sees; model_tier "claude" | "free" (None:
    "claude" when a recorded or given model name says claude). embed=False
    stores no embedding (no near hits for the row)."""
    conn = _conn(store)
    if conn is None or not run_id or not enabled():
        return False
    try:
        return _maybe_store(conn, store, run_id, state or {}, model_tier, list(model_names),
                            is_mock or default_is_mock, embed, now)
    except Exception as exc:  # noqa: BLE001 - the cache never fails a run
        logger.warning("Answer cache store for run %s failed: %s", run_id, exc)
        return False


def _maybe_store(conn: sqlite3.Connection, store: Any, run_id: str, state: dict, model_tier: str | None,
                 model_names: list, is_mock: Callable[[list[str]], bool], embed: Any,
                 now: datetime | None) -> bool:
    run = store.get_run(run_id)
    if run is None or run.get("cached_from"):
        return False
    if (run.get("origin") or "manual") in EXCLUDED_ORIGINS or run.get("mode") != LIVE_MODE:
        return False
    steps = store.get_run_steps(run_id)
    step_models = [s.get("model") for s in steps if s.get("model")]
    if is_mock([str(n) for n in [*model_names, *step_models] if n]):
        return False
    review = store.get_answer_review(run_id) if hasattr(store, "get_answer_review") else None
    if review and review.get("verdict") == "wrong":
        return False

    check = state.get("final_check") if isinstance(state.get("final_check"), dict) else _step_check(steps)
    status = run.get("status")
    if status == "answered":
        if not (check or {}).get("passed") or not (run.get("answer") or "").strip():
            return False
        ttl = ANSWER_TTL
    elif status == "abstained" and _content_abstention(run, check or {}, _run_facts(state, steps)):
        ttl = ABSTAIN_TTL
    else:
        return False

    key = normalize_question(run.get("question"))
    if not key:
        return False
    draft_models = [s.get("model") for s in steps if s.get("node") == "draft" and s.get("model")]
    tier = _effective_tier(model_tier, [*model_names, *step_models], draft_models)
    created = _utc(now)
    existing = get_entry(store, key)
    if existing is not None and not _may_replace(existing, status, tier, created):
        return False
    blob = _embedding_blob(key, embed) if status == "answered" else None
    conn.execute(
        "INSERT OR REPLACE INTO answer_cache (key, question, run_id, status, model_tier, embedding, "
        "created_at, expires_at, pinned, hits, last_hit_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, NULL)",
        (key, run.get("question") or "", run_id, status, tier, blob, created.isoformat(),
         (created + ttl).isoformat()),
    )
    conn.commit()
    return True


def _step_output(steps: list[dict], node: str) -> dict:
    """The output of the node's last successful step; {} without one."""
    rows = [s for s in steps if s.get("node") == node and s.get("status", "ok") == "ok"]
    out = rows[-1].get("output") if rows else None
    return out if isinstance(out, dict) else {}


def _step_check(steps: list[dict]) -> dict | None:
    check = _step_output(steps, "final_check").get("final_check")
    return check if isinstance(check, dict) else None


def _run_facts(state: dict, steps: list[dict]) -> dict:
    """What the abstention rule reads besides the run row: "retrieval" (the
    retrieve record), "checks" (verify's verification_checks) and
    "faithfulness"; from the final state, else from the recorded steps."""
    retrieval = state.get("retrieval_stats")
    if not isinstance(retrieval, dict):
        retrieval = _step_output(steps, "retrieve")
    verify = None if isinstance(state.get("verification_checks"), dict) else _step_output(steps, "verify")
    checks = state.get("verification_checks") if verify is None else verify.get("verification_checks")
    faithfulness = state.get("faithfulness") if verify is None else verify.get("faithfulness")
    return {"retrieval": retrieval or {}, "checks": checks if isinstance(checks, dict) else {},
            "faithfulness": faithfulness}


def _retrieval_degraded(stats: dict) -> bool:
    """True when a source did not get its full say: a call cut short by the
    step's deadline, a planned call skipped (cooldown, slot too far, after a
    timeout or 429), an enabled source skipped, or an optional source's 429.
    A source switched off by design is skipped but never in per_source."""
    if any(stats.get(k) for k in ("cut_short", "cut_short_calls", "skipped_calls", "rate_limited_calls")):
        return True
    skipped = stats.get("skipped_sources") or []
    enabled = stats.get("per_source")
    if not isinstance(enabled, dict):
        return bool(skipped)
    return any(source in enabled for source in skipped)


def _tier_rule_only(facts: dict) -> bool:
    """NO_TIER_REASON stands for the tier rule alone: the citations were
    valid, the relevance reply parsed and said relevant, every claim was
    supported and the tier rule failed."""
    from qa_agent.nodes.verify import FAITHFULNESS_GATE, RELEVANCE_MALFORMED_NOTE

    checks = facts["checks"]
    faithfulness = facts.get("faithfulness")
    return (checks.get("citations_ok") is True and checks.get("relevant") is True
            and checks.get("relevance_note") != RELEVANCE_MALFORMED_NOTE
            and checks.get("all_tier_ok") is False
            and isinstance(faithfulness, (int, float)) and faithfulness >= FAITHFULNESS_GATE)


def _content_abstention(run: dict, check: dict, facts: dict | None = None) -> bool:
    """True when the run abstained for what the question is, not for how the
    run went (module docstring). facts is _run_facts (default: none known)."""
    from qa_agent.nodes.final_check import FINAL_CHECK_FAILED, NOT_ANSWERED_NOTE
    from qa_agent.nodes.verify import NO_EVIDENCE_REASON, NO_TIER_REASON

    facts = facts or {"retrieval": {}, "checks": {}, "faithfulness": None}
    reason = run.get("status_reason") or ""
    clean = int(run.get("tool_error_count") or 0) == 0 and not _retrieval_degraded(facts["retrieval"])
    if reason.startswith(FINAL_CHECK_FAILED):
        if check.get("malformed"):
            return False
        answers = check.get("answers_question") or {}
        if answers.get("premise_problem"):
            return True
        pruned = bool(check.get("rejudged") or check.get("pruned") or facts["checks"].get("pruned"))
        not_answered = NOT_ANSWERED_NOTE in reason or answers.get("verdict") == "no"
        off_topic = check.get("relevant") is False
        return clean and not pruned and (not_answered or off_topic)
    if reason == NO_EVIDENCE_REASON:
        return clean
    if reason == NO_TIER_REASON:
        return clean and _tier_rule_only(facts)
    return False


def _effective_tier(requested: str | None, names: list, draft_models: list) -> str:
    """The tier the row is stored under: the requested one, except that a
    claude run whose recorded drafts never came from Claude is free."""
    says_claude = any("claude" in str(n).lower() for n in names)
    tier = requested if requested in TIERS else ("claude" if says_claude else "free")
    if tier == "claude" and draft_models and not any("claude" in str(m).lower() for m in draft_models):
        return "free"
    return tier


def _may_replace(old: dict, new_status: str, new_tier: str, now: datetime) -> bool:
    """Whether a new (never pinned) row may replace ``old`` (module docstring)."""
    if not _live(old, now):
        return True
    old_answered = old.get("status") == "answered"
    if not old_answered and new_status == "answered":
        return True
    if old.get("pinned") and old_answered:
        return False
    if _TIER_RANK.get(new_tier, 0) < _TIER_RANK.get(old.get("model_tier"), 0):
        return False
    return not (old_answered and new_status != "answered")


def _embedding_blob(key: str, embed: Any) -> bytes | None:
    if embed is False:
        return None
    try:
        vector = _unit((embed or default_embed)(key))
    except Exception as exc:  # noqa: BLE001 - the row still serves exact hits
        logger.warning("Answer cache embedding failed: %s", exc)
        return None
    return None if vector is None else vector.astype(np.float32).tobytes()


def invalidate_run(store: Any, run_id: str) -> int:
    """Delete the rows of the run (or of the source of a served run); the count deleted."""
    conn = _conn(store)
    if conn is None or not run_id:
        return 0
    ids = _related_ids(conn, run_id)
    cur = conn.execute(f"DELETE FROM answer_cache WHERE run_id IN ({', '.join('?' for _ in ids)})", ids)
    conn.commit()
    return int(cur.rowcount or 0)


def pin_run(store: Any, run_id: str) -> bool:
    """Pin the rows of the run (or of the source of a served run): a pinned
    row never expires and leads the FAQ. True when a row was pinned."""
    conn = _conn(store)
    if conn is None or not run_id:
        return False
    ids = _related_ids(conn, run_id)
    cur = conn.execute(
        f"UPDATE answer_cache SET pinned = 1 WHERE run_id IN ({', '.join('?' for _ in ids)})", ids,
    )
    conn.commit()
    return bool(cur.rowcount)


def unpin_run(store: Any, run_id: str, now: datetime | None = None) -> bool:
    """End the pin of the rows of the run (or of the source of a served run):
    the row expires again, ANSWER_TTL after it was stored (now, when that
    has passed). True when a pinned row was unpinned."""
    conn = _conn(store)
    if conn is None or not run_id:
        return False
    ids = _related_ids(conn, run_id)
    rows = conn.execute(
        f"SELECT key, created_at FROM answer_cache WHERE pinned = 1 AND run_id IN "
        f"({', '.join('?' for _ in ids)})", ids,
    ).fetchall()
    current = _utc(now)
    for row in rows:
        created = _parse(row["created_at"]) or current
        expires = max(current, created + ANSWER_TTL)
        conn.execute("UPDATE answer_cache SET pinned = 0, expires_at = ? WHERE key = ?",
                     (expires.isoformat(), row["key"]))
    conn.commit()
    return bool(rows)


def clear(store: Any) -> int:
    """Delete every row; the count deleted."""
    conn = _conn(store)
    if conn is None:
        return 0
    cur = conn.execute("DELETE FROM answer_cache")
    conn.commit()
    return int(cur.rowcount or 0)
