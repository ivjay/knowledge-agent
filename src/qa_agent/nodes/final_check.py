"""Final check node: the whole answer is checked once more before it is stored.

Runs after verify passed (it skips a run that abstained or failed
verification). Steps:

0. Recheck (only when the answer differs from the text verify checked,
   i.e. the owner edited it in step mode): claim split, support, span and
   tier checks on the new text (verify.recheck.recheck_text). A failure
   fails the final check.
1. Code checks: the answer is split into sentences (verify.text); every
   sentence that states something must cite an [id], and every cited id
   must be a passage of this run. Headings and bold labels that state
   nothing ("**Tokenization.**", "**How the mechanism works overall.**")
   need no citation (_is_label): a label opens with how/why/what/... or
   only names plan concepts. List items and bold or one-line sentences that
   say anything more ("**Smoking causes lung cancer.**") still do.
2. One model call (the "final_check" prompt, on the verify model) judges
   contradictions (a sentence a cited passage contradicts, or that
   contradicts another sentence), coverage of each plan concept and its
   sub-question, and relevance with a score. completeness = covered /
   concepts (None when the plan has no concepts). Malformed output after
   one retry counts as a failure.

The check passes when every sentence is cited, nothing is contradicted,
the answer is relevant and completeness >= FINAL_COMPLETENESS_GATE. The
completeness gate is waived (record completeness_waived=True) when the
judge says the passages answer the question directly and the question's
own concept (the one whose sub-question is the question, case and
punctuation aside) is covered: draft prompt v5 answers first and skips
outline items the answer does not need (live run 9c4f2ef4852a abstained at
0.40 with a direct, fully cited answer).

When it fails only on uncited or contradicted sentences (or sentences that
cite ids outside the run), those sentences are removed, with any heading,
label or list lead-in ("... in pseudocode [id]:") left with nothing under
it, and the code checks run again on the rest. When at least PRUNE_MIN_CLAIMS supported claims (or
PRUNE_MIN_SHARE of the claims) still sit in kept sentences, the pruned
answer is judged again with one more call: a removed sentence may have been
the only one covering a concept, or the rest may no longer address the
question. The pruned answer is kept only when that judgment passes too
(nothing contradicted, relevant, completeness >= FINAL_COMPLETENESS_GATE);
otherwise the run abstains. The record's coverage, completeness and
relevance then describe the pruned answer (rejudged=True); contradictions,
uncited and invalid_ids still describe the answer before pruning.

Output: final_check (see _record), answer, answer_passage_ids and, on a
failure, abstain=True with abstain_reason "Final answer check failed: ...".
The answer is "" when the run did not pass.
"""

from __future__ import annotations

import json
import logging
import re

from langfuse import get_client, observe

from qa_agent import guardrails
from qa_agent.models import BaseModel
from qa_agent.nodes.verify import PRUNE_MIN_CLAIMS, PRUNE_MIN_SHARE
from qa_agent.prompts import FINAL_CHECK_PROMPT, PromptStore
from qa_agent.verify.claims import extract_passage_ids
from qa_agent.verify.recheck import ranked_candidate_ids, recheck_text
from qa_agent.verify.text import (
    PASSAGE_TEXT_CHARS,
    cohere_removed,
    is_content_sentence,
    join_pieces,
    locate_claim,
    passage_text,
    short_sentence,
    split_sentences,
)

logger = logging.getLogger(__name__)

# The gate stays at 0.5: live eval eval-20261207-162801-f52d07 answered its
# good questions at completeness 0.67-1.0 but the injected q57 scored 0.4 on
# an answer worth giving, and q41 (0.5) is caught by answers_question, not by
# a higher gate.
FINAL_COMPLETENESS_GATE = 0.5
# The shared passage cap: the judge reads what the drafter saw.
FINAL_CHECK_PASSAGE_CHARS = PASSAGE_TEXT_CHARS
FINAL_CHECK_FAILED = "Final answer check failed"
MALFORMED_NOTE = "the answer check returned malformed output"
NOT_ANSWERED_NOTE = "the sources do not answer this question"
ANSWER_VERDICTS = ("direct", "partial", "no")
# The field a v2+ prompt asks for; a prompt without it (v1, or a Langfuse
# version not yet synced) gets replies judged without it.
ANSWERS_FIELD = "answers_question"
_RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON. Reply with only a JSON object: "
    '{"contradictions": [...], "coverage": [...], "relevant": true or false, '
    '"relevance_score": a number from 0 to 1}.'
)
_RETRY_SUFFIX_V2 = (
    "\n\nYour previous reply was not valid JSON. Reply with only a JSON object: "
    '{"contradictions": [...], "coverage": [...], "relevant": true or false, '
    '"relevance_score": a number from 0 to 1, "answers_question": {"verdict": '
    '"direct", "partial" or "no", "reason": a short sentence, "premise_problem": '
    "a short sentence or null}}."
)
# How a free-form judge says "no premise problem". The text before the first
# separator (" - ", ":", ";", ",", ".", "(") must match one of these whole, so
# "None identified" or "N/A - the question is well-posed" mean none, while a
# real problem that starts with "No" ("No complete theory ... exists yet") or
# "None of ..." does not.
_NO_PREMISE_HEAD = re.compile(
    r"(?:none|nil|null|n/?a|nothing|not applicable|false|no|0)"
    r"(?: (?:identified|found|detected|noted|apparent|present|evident|here|given|known))?"
    r"|(?:there (?:is|are|was|were) )?(?:none|no (?:(?:clear|obvious|apparent|real|evident|"
    r"identifiable|known) )?(?:premise(?: problems?| issues?| flaws?)?|false premises?|"
    r"problems?|issues?|flaws?))(?: (?:identified|found|detected|noted|apparent|present|here))?"
    r"|the question (?:is|seems|appears(?: to be)?) (?:well[- ]posed|valid|answerable|fine|"
    r"sound|legitimate|reasonable)"
)
_PREMISE_SEPARATOR = re.compile(r"\s+[-–—]+\s+|[:;,.(]")


@observe(name="final_check", capture_input=False, capture_output=False)
def final_check_node(
    state: dict,
    verify_model: BaseModel,
    store,
    prompt_store: PromptStore,
) -> dict:
    """Check the verified answer as a whole; see the module docstring.

    Input state: question, plan, draft (the answer), verified_text,
    passages, claims, run_id, abstain, verification_passed.
    Output: final_check, answer, answer_passage_ids; plus abstain and
    abstain_reason when the check fails.
    """
    langfuse = get_client()
    if state.get("abstain") or not state.get("verification_passed"):
        reason = "skipped: the run abstained" if state.get("abstain") else "skipped: verification failed"
        result = {"final_check": _record(skipped=True, reason=reason), "answer": "",
                  "answer_passage_ids": []}
        langfuse.update_current_span(output={"skipped": True, "reason": reason})
        return result

    question = guardrails.model_question(state)
    text = (state.get("draft") or "").strip()
    passages = [p for p in (state.get("passages") or []) if isinstance(p, dict)]
    passages_by_id = {p["id"]: p for p in passages if p.get("id")}
    run_ids = set(passages_by_id) | _stored_ids(store, state.get("run_id", ""))
    claims = [c for c in (state.get("claims") or []) if isinstance(c, dict)]

    # 0. An answer edited after verify gets the claim checks again.
    recheck = None
    verified_text = state.get("verified_text")
    if verified_text is not None and text != (verified_text or "").strip():
        recheck = recheck_text(
            text, passages_by_id, verify_model, prompt_store,
            candidate_ids=ranked_candidate_ids(passages, extract_passage_ids(text)),
        )
        if not recheck["passed"]:
            problems = [f"the edited answer did not pass the claim check: {recheck['reason']}"]
            record = _record(reason="; ".join(problems), recheck=recheck)
            return _fail(langfuse, record, problems)
        claims = recheck["claims"]

    # 1. Code checks.
    pieces = split_sentences(text)
    label_vocab = _label_vocab(state.get("plan"))
    code = _code_checks(pieces, run_ids, label_vocab)
    if not code["numbered"]:
        record = _record(reason="the answer is empty", recheck=recheck)
        return _fail(langfuse, record, ["the answer is empty"])

    # 2. One model call: contradictions, coverage, relevance.
    concepts = _concepts(state.get("plan"))
    cited = [pid for pid in dict.fromkeys(extract_passage_ids(text)) if pid in passages_by_id]
    user = _user_message(question, concepts, code["numbered"], cited, passages_by_id)
    system = _system_text(prompt_store)
    judged = _judge(verify_model, system, user, len(code["numbered"]), len(concepts))
    if judged is None:
        record = _record(reason=MALFORMED_NOTE, malformed=True, recheck=recheck,
                         sentence_count=len(code["numbered"]), **_code_fields(code))
        return _fail(langfuse, record, [MALFORMED_NOTE])

    a = _assess(judged, concepts, code["numbered"], question)
    fields = dict(
        coverage=a["coverage"], covered=a["covered"], concept_count=len(concepts),
        completeness=a["completeness"], contradictions=a["contradictions"],
        relevant=a["relevant"], relevance_score=a["relevance_score"],
        answers_question=a["answers_question"], completeness_waived=a["completeness_waived"],
        sentence_count=len(code["numbered"]), recheck=recheck, **_code_fields(code),
    )
    problems = _problems(code, a)
    if not problems:
        record = _record(passed=True, reason="", **fields)
        return _pass(langfuse, record, text)

    # Only uncited, out-of-run or contradicted sentences: prune them.
    bad_sentences = set(code["uncited"]) | set(code["invalid_sentences"]) | {
        c["sentence"] for c in a["contradictions"]}
    if a["relevant"] and a["complete_ok"] and a["answers_ok"] and bad_sentences:
        bad = {code["numbered"][n - 1][0] for n in bad_sentences}
        # A sentence that points back at a removed one ("This forces ...")
        # goes with it, as in verify's pruning (verify.text.cohere_removed);
        # a heading, label or list lead-in left with nothing under it goes too.
        grown, _ = cohere_removed(pieces, bad)
        removed = grown | _orphaned_headers(pieces, grown, label_vocab)
        followers = [short_sentence(pieces[i][0]) for i in sorted(grown - bad)]
        pruned = _prune(pieces, removed, claims, run_ids, label_vocab)
        if pruned is not None:
            dropped = [short_sentence(pieces[i][0]) for i in sorted(bad)]
            prune_fields = dict(pruned=dropped, kept_claims=pruned["kept_claims"], rejudged=True)
            after = f"after removing {len(dropped)} sentence(s): "

            # The pruned answer is judged again: coverage and relevance may
            # have gone with the removed sentences.
            p_code = _code_checks(split_sentences(pruned["text"]), run_ids, label_vocab)
            p_cited = [pid for pid in dict.fromkeys(extract_passage_ids(pruned["text"]))
                       if pid in passages_by_id]
            p_user = _user_message(question, concepts, p_code["numbered"], p_cited, passages_by_id)
            rejudged = _judge(verify_model, system, p_user, len(p_code["numbered"]), len(concepts))
            if rejudged is None:
                stale = dict(coverage=None, covered=None, completeness=None, relevant=None,
                             relevance_score=None, answers_question=None)
                problems = problems + [after + MALFORMED_NOTE]
                record = _record(reason="; ".join(problems), malformed=True,
                                 **prune_fields, **{**fields, **stale})
                return _fail(langfuse, record, problems)

            b = _assess(rejudged, concepts, p_code["numbered"], question)
            fields.update(coverage=b["coverage"], covered=b["covered"],
                          completeness=b["completeness"], relevant=b["relevant"],
                          relevance_score=b["relevance_score"],
                          answers_question=b["answers_question"],
                          completeness_waived=b["completeness_waived"])
            prune_fields["pruned_contradictions"] = b["contradictions"]
            later = _problems(p_code, b)
            if later:
                problems = problems + [after + p for p in later]
                record = _record(reason="; ".join(problems), **prune_fields, **fields)
                return _fail(langfuse, record, problems)

            listed = "; ".join(f'"{s}"' for s in dropped[:3])
            if len(dropped) > 3:
                listed += f" and {len(dropped) - 3} more"
            reason = (f"Answered after removing {len(dropped)} sentence(s) "
                      f"({'; '.join(problems)}): {listed}")
            if followers:
                more = "; ".join(f'"{s}"' for s in followers[:3])
                if len(followers) > 3:
                    more += f" and {len(followers) - 3} more"
                reason += f"; removed {len(followers)} more that depended on them: {more}"
            record = _record(passed=True, reason=reason, **prune_fields, **fields)
            return _pass(langfuse, record, pruned["text"])

    record = _record(reason="; ".join(problems), **fields)
    return _fail(langfuse, record, problems)


# --- outcome -------------------------------------------------------------------


def _record(
    *,
    passed: bool = False,
    skipped: bool = False,
    reason: str = "",
    all_cited: bool | None = None,
    uncited: list[int] | None = None,
    invalid_ids: list[str] | None = None,
    contradictions: list[dict] | None = None,
    coverage: list[dict] | None = None,
    covered: int | None = None,
    concept_count: int | None = None,
    completeness: float | None = None,
    relevant: bool | None = None,
    relevance_score: float | None = None,
    answers_question: dict | None = None,
    completeness_waived: bool = False,
    sentence_count: int | None = None,
    pruned: list[str] | None = None,
    kept_claims: int | None = None,
    rejudged: bool = False,
    pruned_contradictions: list[dict] | None = None,
    malformed: bool = False,
    recheck: dict | None = None,
) -> dict:
    """The final_check record (state key and step output)."""
    return {
        "passed": passed,
        "skipped": skipped,
        "reason": reason,
        "all_cited": all_cited,
        "uncited": list(uncited or []),
        "invalid_ids": list(invalid_ids or []),
        "contradictions": list(contradictions or []),
        "coverage": list(coverage or []),
        "covered": covered,
        "concept_count": concept_count,
        "completeness": completeness,
        "relevant": relevant,
        "relevance_score": relevance_score,
        "answers_question": dict(answers_question) if answers_question else None,
        "completeness_waived": completeness_waived,
        "sentence_count": sentence_count,
        "pruned": list(pruned or []),
        "kept_claims": kept_claims,
        "rejudged": rejudged,
        "pruned_contradictions": list(pruned_contradictions or []),
        "malformed": malformed,
        "rechecked": recheck is not None,
        "recheck": recheck,
    }


def _pass(langfuse, record: dict, text: str) -> dict:
    ids = list(dict.fromkeys(extract_passage_ids(text)))
    langfuse.update_current_span(output={
        "passed": True, "completeness": record.get("completeness"),
        "pruned": len(record.get("pruned") or []), "chars": len(text),
    })
    return {"final_check": record, "answer": text, "answer_passage_ids": ids}


def _fail(langfuse, record: dict, problems: list[str]) -> dict:
    reason = f"{FINAL_CHECK_FAILED}: " + "; ".join(problems)
    langfuse.update_current_span(output={"passed": False, "reason": reason})
    return {"final_check": record, "answer": "", "answer_passage_ids": [],
            "abstain": True, "abstain_reason": reason}


def _problems(code: dict, a: dict) -> list[str]:
    """Readable problems from the code checks and an _assess result."""
    problems = []
    if not a["answers_ok"]:
        verdict = a["answers_question"] or {}
        why = verdict.get("premise_problem") or verdict.get("reason") or "no reason given"
        problems.append(f"{NOT_ANSWERED_NOTE} ({why})")
    if code["uncited"]:
        nums = ", ".join(f"S{n}" for n in code["uncited"])
        problems.append(f"{len(code['uncited'])} sentence(s) cite no passage: {nums}")
    if code["invalid_ids"]:
        problems.append(f"cites passage ids that are not in this run: {code['invalid_ids']}")
    for c in a["contradictions"]:
        where = f" by [{c['passage_id']}]" if c.get("passage_id") else ""
        problems.append(f"S{c['sentence']} is contradicted{where}: {c.get('reason') or 'no reason given'}")
    if not a["relevant"]:
        problems.append(f"the answer does not address the question (relevance {a['relevance_score']:.2f})")
    if not a["complete_ok"]:
        coverage = a["coverage"]
        missing = [c["term"] for c in coverage if not c["covered"]]
        problems.append(
            f"covers {len(coverage) - len(missing)} of {len(coverage)} concepts "
            f"(completeness {a['completeness']:.2f}, needs {FINAL_COMPLETENESS_GATE}); missing: "
            + ", ".join(missing)
        )
    return problems


# --- code checks ------------------------------------------------------------------


def _stored_ids(store, run_id: str) -> set[str]:
    get = getattr(store, "get_passages", None)
    if not run_id or not callable(get):
        return set()
    try:
        return {p["id"] for p in get(run_id) if p.get("id")}
    except Exception as exc:  # noqa: BLE001 - the state's passages still count
        logger.warning("Could not read the passages of run %s: %s", run_id, exc)
        return set()


def _code_checks(pieces: list[tuple[str, str]], run_ids: set[str],
                 label_vocab: frozenset[str] = frozenset()) -> dict:
    """numbered: [(piece index, sentence)] of non-empty sentences (S1 is
    numbered[0]); uncited: S numbers of statements without an [id] (a label,
    see _is_label with label_vocab, is not one); invalid_sentences /
    invalid_ids: sentences citing ids outside the run."""
    numbered: list[tuple[int, str]] = []
    uncited: list[int] = []
    invalid_sentences: list[int] = []
    invalid_ids: list[str] = []
    for i, (sentence, _) in enumerate(pieces):
        if not sentence.strip():
            continue
        numbered.append((i, sentence.strip()))
        n = len(numbered)
        ids = extract_passage_ids(sentence)
        bad = [pid for pid in ids if pid not in run_ids]
        if bad:
            invalid_sentences.append(n)
            invalid_ids.extend(pid for pid in bad if pid not in invalid_ids)
        elif (not ids and is_content_sentence(sentence)
              and not _is_label(sentence, _whole_line(pieces, i), label_vocab)):
            uncited.append(n)
    return {"numbered": numbered, "uncited": uncited, "invalid_sentences": invalid_sentences,
            "invalid_ids": invalid_ids}


# --- headings, labels and list lead-ins ---------------------------------------------
#
# A draft may open a paragraph with a bold label ("**Tokenization.**",
# "**How the mechanism works overall.**") or put a short heading on its own
# line. Neither states a fact, so neither needs a citation. A bold or one-line
# sentence is a label only when it opens with how/why/what/... or when every
# word in it, apart from numbering and function words, comes from the plan's
# concept names ("**1. Scaled dot-product attention.**"). Anything else is
# treated as a claim, since no word list can tell a claim's verb apart
# ("**Smoking causes lung cancer.**", "Vaccines prevent measles outbreaks").
# Pruning a real label by mistake costs only a heading; exempting a claim
# would publish it uncited. Live run 2bbce728c664 also showed a cited lead-in
# ("... in pseudocode [id]:") left dangling after its uncited list items were
# pruned: a header whose content was all removed is removed with it.

LABEL_MAX_WORDS = 8
PLAIN_LABEL_MAX_WORDS = 6
_BOLD_RE = re.compile(r"^(\*\*|__|\*)(?P<inner>[^*_].*?)\1\s*[.:]?$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_LABEL_WORD_RE = re.compile(r"[a-z0-9]+")
_HEADING_LEADS = frozenset({"how", "why", "what", "when", "where", "which", "step"})
# Words a concept-name label may hold besides the concept names.
_LABEL_FILLER = frozenset("""
    a an the of and or in on for with to by vs versus its their from into at as
    over across between within without about under through via per
    part step overview basics
""".split())
_VERB_CUES = frozenset("""
    is are was were be been being has have had does do did can cannot could will would should
    may might must uses use used takes take makes make means mean runs run gives give finds find
    returns return requires require splits split compares compare computes compute divides divide
    works work stores store needs need shows show allows allow lets let helps help
""".split())


def _whole_line(pieces: list[tuple[str, str]], i: int) -> bool:
    """True when piece i is a line of its own."""
    starts = i == 0 or "\n" in pieces[i - 1][1]
    ends = i == len(pieces) - 1 or "\n" in pieces[i][1]
    return starts and ends


def _label_stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _label_vocab(plan) -> frozenset[str]:
    """Stemmed words of the plan's concept names (not its sub-questions,
    which carry verbs)."""
    plan = plan if isinstance(plan, dict) else {}
    words: set[str] = set()
    for item in plan.get("concepts") or []:
        term = item.get("term") if isinstance(item, dict) else item
        if isinstance(term, str):
            words |= {_label_stem(w) for w in _LABEL_WORD_RE.findall(term.lower())}
    return frozenset(words - _LABEL_FILLER)


def _names_concepts(words: list[str], label_vocab: frozenset[str]) -> bool:
    """True when no word is a verb cue and every word, apart from numbering
    and _LABEL_FILLER, is a word of a plan concept name."""
    if not label_vocab or set(words) & _VERB_CUES:
        return False
    rest = [w for w in words if not w.isdigit() and w not in _LABEL_FILLER]
    return bool(rest) and all(_label_stem(w) in label_vocab for w in rest)


def _label_words(sentence: str, whole_line: bool) -> list[str] | None:
    """The words of a label-shaped sentence (bold or italic, or a short line
    of its own without end punctuation), else None."""
    s = (sentence or "").strip()
    if not s or extract_passage_ids(s):
        return None
    m = _BOLD_RE.match(s)
    if m:
        inner, limit = m.group("inner"), LABEL_MAX_WORDS
    elif whole_line and not _LIST_ITEM_RE.match(s) and s[-1] not in ".!?:;,)]\"'":
        inner, limit = s, PLAIN_LABEL_MAX_WORDS
    else:
        return None
    words = _LABEL_WORD_RE.findall(inner.lower())
    return words if words and len(words) <= limit else None


def _is_header(sentence: str, whole_line: bool, label_vocab: frozenset[str]) -> bool:
    """A label, or a label-shaped piece too short to state anything
    ("**Arrays and indexing.**"): it heads the text after it."""
    if _is_label(sentence, whole_line, label_vocab):
        return True
    return _label_words(sentence, whole_line) is not None and not is_content_sentence(sentence)


def _is_label(sentence: str, whole_line: bool,
              label_vocab: frozenset[str] = frozenset()) -> bool:
    """True for a heading or a bold label that states nothing.

    A markdown heading; or a sentence wholly in bold or italics with at most
    LABEL_MAX_WORDS words, or a whole line without end punctuation of at
    most PLAIN_LABEL_MAX_WORDS words (not a list item), that opens with
    how/why/what/... or only names plan concepts (label_vocab, from
    _label_vocab). A sentence citing an [id] is never a label.
    """
    s = (sentence or "").strip()
    if not s or extract_passage_ids(s):
        return False
    if s.startswith("#"):
        return True
    words = _label_words(s, whole_line)
    if words is None:
        return False
    return words[0] in _HEADING_LEADS or _names_concepts(words, label_vocab)


def _is_lead_in(sentence: str) -> bool:
    bare = re.sub(r"\[[^\[\]]*\]", " ", sentence or "").strip()
    return bare.rstrip(" *_").endswith(":")


def _orphaned_headers(pieces: list[tuple[str, str]], removed: set[int],
                      label_vocab: frozenset[str] = frozenset()) -> set[int]:
    """Headers left with nothing under them once ``removed`` goes.

    A list lead-in (ends with ":") heads the list items right after it; a
    heading or label heads everything up to the next heading or label. A
    header goes when it heads at least one sentence and all of them go.
    """
    n = len(pieces)
    live = [i for i in range(n) if pieces[i][0].strip()]
    line_start = {i for i in live if i == 0 or "\n" in pieces[i - 1][1]}
    labels = {i for i in live if _is_header(pieces[i][0], _whole_line(pieces, i), label_vocab)}
    leads = {i for i in live if i not in labels and _is_lead_in(pieces[i][0])}
    orphans: set[int] = set()

    for i in sorted(leads):
        items = []
        for j in live:
            if j <= i:
                continue
            if j in line_start and not _LIST_ITEM_RE.match(pieces[j][0]):
                break
            items.append(j)
        if items and all(j in removed for j in items):
            orphans.add(i)

    gone = removed | orphans
    for i in sorted(labels):
        section = []
        for j in live:
            if j <= i:
                continue
            if j in labels:
                break
            section.append(j)
        if section and all(j in gone for j in section):
            orphans.add(i)
    return orphans


def _code_fields(code: dict) -> dict:
    return {"all_cited": not code["uncited"] and not code["invalid_ids"],
            "uncited": code["uncited"], "invalid_ids": code["invalid_ids"]}


def _prune(pieces: list[tuple[str, str]], removed: set[int], claims: list[dict],
           run_ids: set[str], label_vocab: frozenset[str] = frozenset()) -> dict | None:
    """{text, kept_claims} without the removed sentences, or None when the
    rest fails the code checks or too few supported claims remain."""
    text = join_pieces(pieces, removed)
    if not text:
        return None
    rest = _code_checks(split_sentences(text), run_ids, label_vocab)
    if not rest["numbered"] or rest["uncited"] or rest["invalid_ids"]:
        return None
    if not extract_passage_ids(text):
        return None
    kept = 0
    for claim in claims:
        if claim.get("verdict") != "supported":
            continue
        where = locate_claim(claim, pieces)
        if where and not removed.intersection(where):
            kept += 1
    if not kept or (kept < PRUNE_MIN_CLAIMS and kept < PRUNE_MIN_SHARE * len(claims)):
        return None
    return {"text": text, "kept_claims": kept}


# --- the model call ---------------------------------------------------------------


def _judge(verify_model: BaseModel, system: str, user: str, n_sentences: int,
           n_concepts: int) -> dict | None:
    """The parsed judgment (see _parse_reply), retried once on malformed
    output; None when both replies are unusable."""
    suffix = _RETRY_SUFFIX_V2 if ANSWERS_FIELD in (system or "") else _RETRY_SUFFIX
    for attempt in range(2):
        response = verify_model.generate(system, user if attempt == 0 else user + suffix)
        judged = _parse_reply(response, n_sentences, n_concepts)
        if judged is not None:
            return judged
        logger.debug("Final check returned malformed output (attempt %d)", attempt + 1)
    return None


def _assess(judged: dict, concepts: list[dict], numbered: list[tuple[int, str]],
            question: str = "") -> dict:
    """{coverage, covered, completeness, complete_ok, completeness_waived,
    contradictions (with the sentence text), relevant, relevance_score,
    answers_question, answers_ok} from one judgment. answers_ok is False on
    a "no" verdict or a stated premise problem; a reply without the field
    (a v1 prompt) is judged on the other checks alone. Below the gate,
    complete_ok is still True (completeness_waived) when the verdict is
    "direct" and the concept whose sub-question is ``question`` is covered."""
    coverage = [
        {"concept": n, "term": c["term"], "sub_question": c["sub_question"],
         "covered": bool(judged["coverage"].get(n, False))}
        for n, c in enumerate(concepts, 1)
    ]
    covered = sum(1 for c in coverage if c["covered"])
    completeness = covered / len(concepts) if concepts else None
    answers = judged.get("answers_question")
    answers_ok = answers is None or (answers["verdict"] != "no" and not answers["premise_problem"])
    complete_ok = completeness is None or completeness >= FINAL_COMPLETENESS_GATE
    key = _match_key(question)
    waived = (not complete_ok and bool(key) and answers is not None
              and answers["verdict"] == "direct" and not answers["premise_problem"]
              and any(c["covered"] and _match_key(c["sub_question"]) == key for c in coverage))
    return {
        "coverage": coverage,
        "covered": covered,
        "completeness": completeness,
        "complete_ok": complete_ok or waived,
        "completeness_waived": waived,
        "contradictions": [dict(c, text=short_sentence(numbered[c["sentence"] - 1][1]))
                           for c in judged["contradictions"]],
        "relevant": judged["relevant"],
        "relevance_score": judged["relevance_score"],
        "answers_question": answers,
        "answers_ok": answers_ok,
    }


def _match_key(value) -> str:
    """Lower-case words of ``value`` (punctuation and spacing ignored)."""
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"[a-z0-9']+", value.lower()))


def _system_text(prompt_store: PromptStore) -> str:
    prompt = prompt_store.get_active("final_check") if prompt_store is not None else None
    return prompt.text if prompt else FINAL_CHECK_PROMPT


def _concepts(plan) -> list[dict]:
    """[{term, sub_question}] from the plan (concepts, else sub_questions)."""
    plan = plan if isinstance(plan, dict) else {}
    out = []
    for item in plan.get("concepts") or []:
        if isinstance(item, dict) and str(item.get("term") or "").strip():
            term = " ".join(str(item["term"]).split())
            sub = " ".join(str(item.get("sub_question") or "").split()) or f"What is {term}?"
            out.append({"term": term, "sub_question": sub})
        elif isinstance(item, str) and item.strip():
            term = " ".join(item.split())
            out.append({"term": term, "sub_question": f"What is {term}?"})
    if not out:
        for sub in plan.get("sub_questions") or []:
            if isinstance(sub, str) and sub.strip():
                sub = " ".join(sub.split())
                out.append({"term": sub, "sub_question": sub})
    return out


def _user_message(question: str, concepts: list[dict], numbered: list[tuple[int, str]],
                  cited: list[str], passages_by_id: dict[str, dict]) -> str:
    lines = [f"Question: {' '.join((question or '').split())}", "Concepts:"]
    if concepts:
        lines += [f"C{n}. {c['term']}: {c['sub_question']}" for n, c in enumerate(concepts, 1)]
    else:
        lines.append("- none")
    lines.append("Answer sentences:")
    lines += [f"S{n}. {' '.join(sentence.split())}" for n, (_, sentence) in enumerate(numbered, 1)]
    lines.append("Passages:")
    blocks = []
    for k, pid in enumerate(cited, 1):
        p = passages_by_id[pid]
        title = " ".join(str(p.get("title") or "").split())
        body = " ".join(passage_text(p).split())
        blocks.append(f"[P{k} id={pid}] {title}\n{body}")
    return "\n".join(lines) + "\n" + "\n\n".join(blocks)


def _parse_reply(response, n_sentences: int, n_concepts: int) -> dict | None:
    """{contradictions, coverage {concept n: covered}, relevant,
    relevance_score, answers_question}, or None when the reply is not
    usable. answers_question is None when the reply leaves it out (or null);
    a present but malformed one makes the whole reply unusable."""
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
    except (TypeError, ValueError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start:end + 1])
        except (TypeError, ValueError):
            return None
    if not isinstance(data, dict) or "relevant" not in data:
        return None

    relevant = _as_bool(data.get("relevant"))
    if relevant is None:
        return None
    try:
        score = float(data.get("relevance_score", 1.0 if relevant else 0.0))
    except (TypeError, ValueError):
        return None
    score = min(max(score, 0.0), 1.0)

    raw_contradictions = data.get("contradictions") or []
    raw_coverage = data.get("coverage") or []
    if not isinstance(raw_contradictions, list) or not isinstance(raw_coverage, list):
        return None
    contradictions, seen = [], set()
    for item in raw_contradictions:
        if not isinstance(item, dict):
            continue
        n = _as_index(item.get("sentence"), "S")
        if n is None or not 1 <= n <= n_sentences or n in seen:
            continue
        seen.add(n)
        contradictions.append({
            "sentence": n,
            "passage_id": str(item.get("passage_id") or "").strip(),
            "reason": " ".join(str(item.get("reason") or "").split())[:300],
        })
    coverage: dict[int, bool] = {}
    for item in raw_coverage:
        if not isinstance(item, dict):
            continue
        n = _as_index(item.get("concept"), "C")
        covered = _as_bool(item.get("covered"))
        if n is None or covered is None or not 1 <= n <= n_concepts:
            continue
        coverage[n] = covered
    answers = None
    if data.get(ANSWERS_FIELD) is not None:
        answers = _parse_answers(data[ANSWERS_FIELD])
        if answers is None:
            return None
    return {"contradictions": contradictions, "coverage": coverage, "relevant": relevant,
            "relevance_score": score, "answers_question": answers}


def _parse_answers(raw) -> dict | None:
    """{verdict, reason, premise_problem} from the answers_question field,
    or None when it is malformed: not an object, a verdict outside
    ANSWER_VERDICTS, a reason that is not text, or a premise_problem that
    is neither text, a list of text, nor empty. See _premise_text for what
    counts as "no premise problem"."""
    if not isinstance(raw, dict):
        return None
    verdict = raw.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().lower() not in ANSWER_VERDICTS:
        return None
    reason = raw.get("reason")
    if reason is not None and not isinstance(reason, str):
        return None
    premise = _premise_text(raw.get("premise_problem"))
    if premise is False:
        return None
    return {"verdict": verdict.strip().lower(),
            "reason": " ".join((reason or "").split())[:300],
            "premise_problem": premise}


def _premise_text(raw) -> str | None | bool:
    """The stated premise problem, None when the judge says there is none,
    or False when the value is malformed.

    None: null, any empty or falsy value (false, 0, [], {}), text with no
    letters or digits ("-", "..."), or text whose head before the first
    separator is a no-problem phrase (_NO_PREMISE_HEAD: "None identified",
    "No premise problem", "There is none.", "N/A - the question is
    well-posed"). A list of text is joined with "; ". Other non-text values
    (true, 3, a non-empty object) are malformed."""
    if isinstance(raw, list) and raw and all(isinstance(x, str) for x in raw):
        parts = [p for p in (_premise_text(x) for x in raw) if p]
        return "; ".join(parts)[:300] or None
    if not isinstance(raw, str):
        return None if not raw else False
    text = " ".join(raw.split())[:300]
    if not re.search(r"[^\W_]", text):
        return None
    head = _PREMISE_SEPARATOR.split(text, maxsplit=1)[0].strip().lower()
    if _NO_PREMISE_HEAD.fullmatch(head):
        return None
    return text


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes"):
            return True
        if lowered in ("false", "no"):
            return False
    return None


def _as_index(value, prefix: str) -> int | None:
    """1-based index from 3, "3" or "S3"/"C3"."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        raw = value.strip().upper()
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
        if raw.isdigit():
            return int(raw)
    return None
