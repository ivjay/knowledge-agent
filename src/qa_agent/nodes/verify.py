"""Verify node: runs the full verification pipeline on a draft.

Steps (cheapest first):
0. No passages at all (code): abstain without any model call
1. Citation check (code): every cited passage ID exists
2. Claim split (model): split into atomic claims
3. Factcheck cross-reference: check claims against Google Fact Check API
4. Support check (model): each claim vs its passages. With Claude first
   (model.prefers_single_call) one call checks every claim
   (check_claims_support_all on the primary; verify.recheck.check_support);
   otherwise claims run in a bounded thread pool (SUPPORT_CHECK_WORKERS,
   default 4) in claim order. Candidates strongest tier first, stopping
   once settled; a tier-1 passage that contradicts background or preprint
   support wins
5. Span check (code): a supported verdict needs a span found in the passage
6. Tier rules (code): enforce tier requirements (claim kinds matter)
7. Relevance check (model): answer addresses the question; fails closed

Verification passes only when faithfulness >= 0.95, every citation is
valid, the answer is relevant and every claim satisfies the tier rules.

Tier rule (plan, Sources): "A background citation is enough for a
definition or a textbook fact. A number, a recent result or a contested
claim still needs a tier-1 source, and where the two disagree the paper
wins." A claim that passes on background support alone while tier-1 or
library passages were retrieved gets a non-blocking suggestion in
verification_summary; it never goes to verification_feedback, which would
trigger a rewrite.

Prune first: when a draft (the first one or the rewrite) fails only
because some claims are not_found or fail the tier rules (nothing
contradicted, every citation valid, the answer relevant), every sentence
holding such a claim is removed, with an uncited sentence no kept claim
covers and the other half of an unsupported claim split over two
sentences, then whatever no longer reads on its own (a sentence opening
with "It"/"These"/"For this reason" after a removed one, a list lead-in
left without items, a heading left without a section; see
verify.text.cohere_removed). The claims of every removed sentence go with
it. If at least PRUNE_MIN_CLAIMS verified
claims (or PRUNE_MIN_SHARE of the claims) remain and the pruned text is
still relevant (checked again), the attempt passes with the pruned text and
the kept claims (verification_checks["pruned"] is True): on the first
attempt the run goes straight to the final check with no rewrite, after
the rewrite it answers instead of abstaining. Pruning needs a tier-1 or
tier-2 passage in the run.

Outcome (plan, Verification step 8): a failed first attempt that pruning
cannot save, with tier-1 or tier-2 evidence in the run, does NOT abstain,
so the graph can route to the single rewrite. A failure after the rewrite
(rewrite_count >= 1) that pruning cannot save abstains with the
verification summary as the reason. A run with no tier-1/2 passage
abstains on the first failure, because no rewrite can fix it.

The claims of the latest attempt are the only ones persisted: the previous
attempt's rows are removed through store.delete_claims when the store has
it, then every claim is written with store.add_claim.

Every result carries verified_text: the text this attempt checked (the
pruned answer when pruning kept one). The final check compares it with the
answer it gets, so an answer edited after verify (step mode) is checked
again (verify.recheck.recheck_text).
"""

from __future__ import annotations

import json
import logging

from langfuse import get_client, observe

from qa_agent import guardrails
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import TIER_1, TIER_2
from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore
from qa_agent.verify.claims import extract_passage_ids, split_claims
from qa_agent.verify.rules import (
    TIER_BACKGROUND_ONLY,
    TIER_UNATTRIBUTED,
    check_citations,
    check_tier_rules,
    compute_faithfulness,
    is_library,
)
from qa_agent.verify.recheck import check_support
from qa_agent.verify.text import (
    BRACKET_RE,
    LOCATE_MIN_OVERLAP,
    WORD_RE,
    cohere_removed as _cohere_removed,
    content_words as _content_words,
    heading_level as _heading_level,
    is_heading_like as _is_heading_like,
    is_content_sentence as _is_content_sentence,
    join_pieces as _join_pieces,
    locate_claim as _locate_claim,
    short_sentence as _short_sentence,
    split_sentences as _split_sentences,
)

logger = logging.getLogger(__name__)

FAITHFULNESS_GATE = 0.95

# Pruning (first attempt or after the rewrite) keeps the answer when at
# least this many verified claims, or this share of all claims, remain.
PRUNE_MIN_CLAIMS = 3
PRUNE_MIN_SHARE = 0.6
# A removed sentence's bold label ("**Overfitting.** ...") may stay to head
# the kept sentence after it only when it reads as a heading: at most this
# many words, none of _LABEL_VERBS or _LABEL_NEGATIONS (unless it opens with
# how/why/...), no unverified claim placed in it, and every content word
# vouched for by the question, a plan concept name or a kept verified claim
# (unless it opens with how/why/...). "**Bias correction unnecessary in
# practice.**" sums up its removed, unsupported sentence; kept, it would
# read as an assertion carrying the next sentence's citation.
PRUNE_LABEL_MAX_WORDS = 8
_LABEL_VERBS = frozenset("""
    is are was were be been being has have had does do did can cannot could will would should
    may might must causes cause caused prevents prevent prevented reduces reduce reduced
    increases increase increased improves improve improved leads lead makes make uses use
    means mean shows show showed helps help works work needs need requires require
    outperforms outperform beats beat gives give takes take
""".split())
_LABEL_LEADS = frozenset({"how", "why", "what", "when", "where", "which"})
_LABEL_NEGATIONS = frozenset({"no", "not", "never", "none", "nothing", "nor", "neither", "cannot"})

NO_EVIDENCE_REASON = "No evidence found for this question"
NO_TIER_REASON = (
    "No peer-reviewed (tier 1) or fact-check (tier 2) passage was retrieved; "
    "background and preprint sources alone cannot carry a factual answer"
)
RELEVANCE_MALFORMED_NOTE = "relevance check returned malformed output and was treated as not relevant"


@observe(name="verify", capture_input=False, capture_output=False)
def verify_node(
    state: dict,
    verify_model: BaseModel,
    store: EvidenceStore,
    prompt_store: PromptStore,
) -> dict:
    """Run all verification steps on the draft.

    Input state: question, draft, cited_passage_ids, passages, run_id and,
    on a rewrite, rewrite_count.
    Output: adds claims, faithfulness, relevance_score, verification_passed,
    verification_feedback, verification_summary, abstain, abstain_reason
    and verification_checks ({citations_ok, missing_ids, relevant,
    relevance_note, all_tier_ok, support_path, pruned}; relevant is None
    when not checked). A pruned pass also returns draft, cited_passage_ids
    and verified_text for the pruned answer.

    verification_feedback is a list of {claim, reason} for every claim that
    is not supported or fails the tier rules (plus one entry when the answer
    does not address the question); draft_node uses it for the one rewrite
    the plan allows. Claims are persisted with store.add_claim (verdict
    values: supported / contradicted / not_found) after the previous
    attempt's claims for the run are deleted.
    """
    draft = state.get("draft", "")
    run_id = state.get("run_id", "")
    question = guardrails.model_question(state)
    passages_list = list(state.get("passages") or [])
    cited_ids = list(state.get("cited_passage_ids") or [])
    rewrite_count = _int(state.get("rewrite_count", 0))

    has_evidence = any(p.get("tier") in (TIER_1, TIER_2) for p in passages_list)
    langfuse = get_client()

    # 0. Cheapest first: nothing retrieved means nothing to verify. No model
    # call, no claims, abstain straight away.
    if not passages_list:
        _replace_claims(store, run_id, [])
        summary = f"Verification failed: no passages retrieved, abstained: {NO_EVIDENCE_REASON}"
        result = _result([], 0.0, _no_relevance(), False, [], summary, True, NO_EVIDENCE_REASON)
        result["verification_checks"] = _checks(True, [], None, "not checked: no passages", False)
        result["verified_text"] = draft
        _trace(langfuse, draft, 0, result)
        return result

    passages_by_id = {p["id"]: p for p in passages_list if p.get("id")}

    # 1. Citation check
    citation_checks = check_citations(cited_ids, store, run_id)
    missing = [c["passage_id"] for c in citation_checks if not c["exists"]]
    if missing:
        _replace_claims(store, run_id, [])
        hint = _tier1_hint(passages_list, cited_ids)
        feedback = [{"claim": draft, "reason": f"cites passage ids that do not exist: {missing}" + hint}]
        summary = f"Verification {_outcome(rewrite_count)}: invalid citation ids {missing}"
        abstain, abstain_reason, summary = _decide_abstention(False, has_evidence, rewrite_count, summary)
        result = _result([], 0.0, _no_relevance(), False, feedback, summary, abstain, abstain_reason)
        result["verification_checks"] = _checks(False, missing, None, "not checked: invalid citations", False)
        result["verified_text"] = draft
        _trace(langfuse, draft, 0, result)
        return result

    # 2. Claim split
    claims = split_claims(draft, verify_model, prompt_store)

    # 3. Factcheck cross-reference (optional, non-blocking)
    factcheck_verdicts = _factcheck_claims(claims, state.get("factcheck_server"))

    # 4 & 5. Support check + span check for each claim: one call with
    # Claude first, otherwise bounded parallel batches (results in claim
    # order; claims waiting on the same passage share one batched call)
    supports, support_path = check_support(
        [(c.get("claim", ""), c.get("passage_ids", [])) for c in claims],
        passages_by_id, verify_model, prompt_store,
    )
    verified_claims = []
    for claim, support in zip(claims, supports):
        claim_text = claim.get("claim", "")
        pids = claim.get("passage_ids", [])
        best_verdict = support["verdict"]
        best_span = support["span"]

        # A published fact-check rating of false blocks the claim.
        fc = factcheck_verdicts.get(claim_text)
        if fc and fc.get("rating_false"):
            best_verdict = "contradicted"
            best_span = best_span or fc.get("url", "")

        verified_claims.append({
            "claim": claim_text,
            "passage_ids": pids,
            "kind": claim.get("kind", "fact"),
            "verdict": best_verdict,
            "span": best_span,
            "supporting_ids": support.get("supporting_ids", []),
            "overridden_by": support.get("overridden_by", ""),
            "factcheck": fc,
        })

    # 6. Tier rules
    verified_claims = check_tier_rules(verified_claims, passages_by_id)

    # Persist this attempt's claims only (verdict stays supported /
    # contradicted / not_found so the Review and Analyze pages keep working).
    _replace_claims(store, run_id, verified_claims)

    # 7. Relevance check (fails closed on malformed output)
    relevance = _check_relevance(question, draft, verify_model, prompt_store)

    faithfulness = compute_faithfulness(verified_claims)
    all_tier_ok = all(c.get("tier_ok") for c in verified_claims)
    verification_passed = (
        faithfulness >= FAITHFULNESS_GATE
        and bool(relevance.get("relevant", False))
        and all_tier_ok
    )

    # Prune first (any attempt): answer with the verified claims only when
    # the failure is just unsupported or not-tier-ok sentences; on the first
    # attempt this replaces the rewrite.
    if not verification_passed and has_evidence:
        pruned = _prune_answer(question, draft, verified_claims, relevance, verify_model, prompt_store,
                               plan=state.get("plan"))
        if pruned is not None:
            _replace_claims(store, run_id, pruned["claims"])
            result = _result(
                pruned["claims"], compute_faithfulness(pruned["claims"]), pruned["relevance"],
                True, [], pruned["summary"], False, "",
            )
            result["draft"] = pruned["draft"]
            result["cited_passage_ids"] = pruned["cited_passage_ids"]
            result["verification_checks"] = _checks(True, [], True, pruned["relevance"].get("note"), True,
                                                    support_path, pruned=True)
            result["verified_text"] = pruned["draft"]
            _trace(langfuse, draft, len(claims), result)
            return result

    feedback = _build_feedback(verified_claims, passages_list, cited_ids, relevance, question)
    summary = _summarise(verified_claims, verification_passed, relevance, rewrite_count)
    suggestion = _background_suggestion(verified_claims, passages_list, cited_ids)
    if suggestion:
        summary = f"{summary}; {suggestion}"
    abstain, abstain_reason, summary = _decide_abstention(
        verification_passed, has_evidence, rewrite_count, summary
    )

    result = _result(
        verified_claims, faithfulness, relevance, verification_passed,
        feedback, summary, abstain, abstain_reason,
    )
    result["verification_checks"] = _checks(
        True, [], bool(relevance.get("relevant", False)), relevance.get("note"), all_tier_ok,
        support_path,
    )
    result["verified_text"] = draft
    _trace(langfuse, draft, len(claims), result)
    return result


# --- outcome helpers --------------------------------------------------------

def _decide_abstention(
    verification_passed: bool,
    has_evidence: bool,
    rewrite_count: int,
    summary: str,
) -> tuple[bool, str, str]:
    """Return (abstain, abstain_reason, summary) for this attempt.

    - A pass never abstains (a preprint-only or background-only answer that
      passes is labelled, not blocked).
    - No tier-1/2 passage in the run: abstain now, a rewrite cannot help.
    - First failure with evidence that pruning could not save: do not
      abstain, the graph rewrites once.
    - Failure after the rewrite: abstain with the summary as the reason.
    """
    if verification_passed:
        return False, "", summary
    if not has_evidence:
        return True, NO_TIER_REASON, f"{summary}, abstained: {NO_TIER_REASON}"
    if rewrite_count >= 1:
        return True, summary, summary
    return False, "", summary


def _outcome(rewrite_count: int, passed: bool = False) -> str:
    if passed:
        return "passed"
    return "failed after rewrite" if rewrite_count >= 1 else "failed"


def _result(
    claims: list[dict],
    faithfulness: float,
    relevance: dict,
    verification_passed: bool,
    feedback: list[dict],
    summary: str,
    abstain: bool,
    abstain_reason: str,
) -> dict:
    return {
        "claims": claims,
        "faithfulness": faithfulness,
        "relevance_score": float(relevance.get("score", 0.0) or 0.0),
        "verification_passed": verification_passed,
        "verification_feedback": feedback,
        "verification_summary": summary,
        "abstain": abstain,
        "abstain_reason": abstain_reason,
    }


def _checks(
    citations_ok: bool,
    missing_ids: list,
    relevant: bool | None,
    relevance_note: str | None,
    all_tier_ok: bool,
    support_path: str | None = None,
    *,
    pruned: bool = False,
) -> dict:
    """Which gate decided the outcome (verification_checks): relevant is
    None when the relevance check did not run; support_path is how the
    support check ran ("single", "single_unavailable", "batched"; None when
    it did not run); pruned is True when the attempt passed with the
    unverified sentences removed."""
    return {
        "citations_ok": citations_ok,
        "missing_ids": list(missing_ids),
        "relevant": relevant,
        "relevance_note": relevance_note,
        "all_tier_ok": all_tier_ok,
        "support_path": support_path,
        "pruned": pruned,
    }


def _no_relevance() -> dict:
    return {"relevant": False, "score": 0.0}


def _int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _trace(langfuse, draft: str, claim_count: int, result: dict) -> None:
    langfuse.update_current_span(
        input={"draft_length": len(draft), "claim_count": claim_count},
        output={
            "faithfulness": result["faithfulness"],
            "verification_passed": result["verification_passed"],
            "verification_summary": result["verification_summary"],
            "abstain": result["abstain"],
        },
    )


def _replace_claims(store, run_id: str, verified_claims: list[dict]) -> None:
    """Persist this attempt's claims, dropping the previous attempt's rows.

    store.delete_claims is being added in parallel; until it exists the old
    rows stay (the Review page then shows both attempts).
    """
    delete = getattr(store, "delete_claims", None)
    if callable(delete):
        delete(run_id)
    for vc in verified_claims:
        store.add_claim(
            run_id,
            vc["claim"],
            json.dumps(vc.get("passage_ids", [])),
            vc["verdict"],
            vc.get("span", "") or "",
            kind=vc.get("kind") or "fact",
            tier_status=vc.get("tier_status") or "",
            tier_note=vc.get("tier_note") or "",
        )


# --- pruning (first attempt or after the rewrite) --------------------------

def _prune_answer(
    question: str,
    draft: str,
    verified_claims: list[dict],
    relevance: dict,
    model: BaseModel,
    prompt_store: PromptStore,
    plan: dict | None = None,
) -> dict | None:
    """The draft without the sentences holding unverified claims, or None.

    Only when the failure is unsupported (not_found) or not-tier-ok claims:
    none contradicted and the full answer relevant. Each claim is placed in
    the sentence(s) that match it best (text overlap, then cited ids); a
    sentence is kept only if every claim placed in it is supported and
    tier_ok. A statement no claim was placed in goes too when an unverified
    claim placed in the sentence just before or after it covers at least
    LOCATE_MIN_OVERLAP of its words (the other half of a claim split over
    two sentences), or when it cites nothing and no kept claim covers it
    that way (the final check would drop it as uncited, leaving what
    follows it dangling). Then, until nothing changes, whatever no longer
    reads on its own goes too (verify.text.cohere_removed: a "It ..." /
    "These ..." / "For this reason ..." sentence after a removed one, a
    lead-in without its list, a heading without its section), and its
    claims are no longer kept. A removed sentence's bold label stays when
    the next sentence on its line stays and _label_reads_as_heading (its
    words vouched for by the question, the plan's concept names or a kept
    claim). Pruning only removes text.

    None (rewrite, or abstain after the rewrite) when an unverified claim
    cannot be placed, fewer than PRUNE_MIN_CLAIMS verified claims and less
    than PRUNE_MIN_SHARE of the claims remain, the pruned text cites
    nothing, or the pruned text is not relevant to the question (checked
    again).

    Returns {draft, cited_passage_ids, claims, relevance, summary}.
    """
    if not verified_claims or not relevance.get("relevant", False):
        return None
    if any(c.get("verdict") == "contradicted" for c in verified_claims):
        return None
    bad = [not (c.get("verdict") == "supported" and c.get("tier_ok")) for c in verified_claims]
    if not any(bad):
        return None

    pieces = _split_sentences(draft)
    placed = [_locate_claim(c, pieces) for c in verified_claims]
    removed: set[int] = set()
    for is_bad, where in zip(bad, placed):
        if is_bad:
            if not where:
                return None
            removed.update(where)
    unsupported = set(removed)
    words = [_content_words(BRACKET_RE.sub(" ", c.get("claim", "") or "")) for c in verified_claims]
    bad_words = [w for w, is_bad in zip(words, bad) if is_bad]

    def bad_next_to(i: int) -> list[set[str]]:
        """Unverified claims placed in the sentence just before or after i."""
        return [words[k] for k, is_bad in enumerate(bad)
                if is_bad and any(abs(j - i) == 1 for j in placed[k])]

    def kept_claims() -> list[int]:
        return [k for k, (is_bad, where) in enumerate(zip(bad, placed))
                if not is_bad and where and not removed.intersection(where)]

    base_vocab = _content_words(question or "") | _plan_concept_words(plan)
    labels: set[int] = set()
    while True:
        kept_ids = kept_claims()
        holding = {i for k in kept_ids for i in placed[k]}
        kept_words = [words[k] for k in kept_ids]
        vocab = base_vocab.union(*kept_words)
        unverified = {i for i, (sentence, _) in enumerate(pieces)
                      if i not in removed and i not in holding and _is_content_sentence(sentence)
                      and not _is_heading_like(pieces, i)
                      and (_covered(sentence, bad_next_to(i))
                           or (not extract_passage_ids(sentence) and not _covered(sentence, kept_words)))}
        unsupported |= unverified
        grown, labels = _cohere_removed(pieces, removed | unverified,
                                        label_ok=lambda label: _label_reads_as_heading(
                                            label, bad_words, vocab))
        if grown == removed:
            break
        removed = grown

    kept = [verified_claims[k] for k in kept_claims()]
    if not kept or (len(kept) < PRUNE_MIN_CLAIMS and len(kept) < PRUNE_MIN_SHARE * len(verified_claims)):
        return None

    text = _join_pieces(pieces, removed, labels)
    cited = extract_passage_ids(text)
    if not text or not cited:
        return None
    pruned_relevance = _check_relevance(question, text, model, prompt_store)
    if not pruned_relevance.get("relevant", False):
        return None

    dropped = [_short_sentence(pieces[i][0]) for i in sorted(unsupported)]
    followers = [_short_sentence(pieces[i][0]) for i in sorted(removed - unsupported)
                 if pieces[i][0].strip() and not _heading_level(pieces, i)]
    summary = (f"Answered with verified claims only; removed {len(dropped)} "
               f"unsupported sentence(s): {_listed(dropped)}")
    if followers:
        summary += f"; removed {len(followers)} more that depended on them: {_listed(followers)}"
    return {"draft": text, "cited_passage_ids": cited, "claims": kept,
            "relevance": pruned_relevance, "summary": summary}


def _covered(sentence: str, claim_words: list[set[str]]) -> bool:
    """True when one claim holds at least LOCATE_MIN_OVERLAP of the
    sentence's words: the sentence carries part of that claim (a claim
    split over two sentences is placed in only one of them)."""
    sentence_words = _content_words(BRACKET_RE.sub(" ", sentence))
    return bool(sentence_words) and any(
        len(sentence_words & cw) / len(sentence_words) >= LOCATE_MIN_OVERLAP for cw in claim_words)


def _listed(sentences: list[str]) -> str:
    listed = "; ".join(f'"{s}"' for s in sentences[:3])
    if len(sentences) > 3:
        listed += f" and {len(sentences) - 3} more"
    return listed


def _label_reads_as_heading(label: str, bad_words: list[set[str]],
                            vocab: set[str] | None = None) -> bool:
    """True when a removed sentence's bold label can stay as a heading: at
    most PRUNE_LABEL_MAX_WORDS words, no _LABEL_VERBS or _LABEL_NEGATIONS
    word unless it opens with how/why/..., no unverified claim placed in it
    (at least LOCATE_MIN_OVERLAP of the claim's words in the label), and,
    when ``vocab`` is given and it does not open with how/why/..., every
    content word of it in ``vocab`` (the words of the question, the plan's
    concept names and the kept verified claims; compared by _label_stem). A
    label that only names what the kept text is about stays; one that
    states something nothing kept vouches for ("Faster than SGD", "Bias
    correction unnecessary in practice") goes with its sentence."""
    words = WORD_RE.findall(BRACKET_RE.sub(" ", label).lower())
    if not words or len(words) > PRUNE_LABEL_MAX_WORDS:
        return False
    leads = words[0] in _LABEL_LEADS
    if not leads and set(words) & (_LABEL_VERBS | _LABEL_NEGATIONS):
        return False
    present = set(words)
    if any(cw and len(cw & present) / len(cw) >= LOCATE_MIN_OVERLAP for cw in bad_words):
        return False
    if vocab is None or leads:
        return True
    known = {_label_stem(w) for w in vocab}
    return all(_label_stem(w) in known for w in _content_words(BRACKET_RE.sub(" ", label)))


def _label_stem(word: str) -> str:
    """A crude stem for matching label words: no possessive, no plural."""
    word = word.lower()
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _plan_concept_words(plan) -> set[str]:
    """Content words of the plan's concept names (not its sub-questions)."""
    words: set[str] = set()
    concepts = plan.get("concepts") if isinstance(plan, dict) else None
    for item in concepts or []:
        term = item.get("term") if isinstance(item, dict) else item
        if isinstance(term, str):
            words |= _content_words(term)
    return words


# --- feedback and summary ---------------------------------------------------

def _suggest_tier1_ids(
    passages_list: list[dict],
    cited_ids: list[str],
    limit: int = 3,
    papers_only: bool = False,
) -> list[str]:
    """Tier-1 passage ids from the run that the draft did not cite (up to limit).

    Library (textbook) passages are tier 1 and included unless papers_only.
    Falls back to cited tier-1 ids when every tier-1 passage was already cited.
    """
    cited = set(cited_ids)
    tier1 = [p for p in passages_list if p.get("tier") == TIER_1 and p.get("text")
             and not (papers_only and is_library(p))]
    tier1.sort(key=lambda p: -(p.get("cited_by_count") or 0))
    uncited = [p["id"] for p in tier1 if p["id"] not in cited]
    pool = uncited or [p["id"] for p in tier1]
    return pool[:limit]


def _tier1_hint(passages_list: list[dict], cited_ids: list[str], papers_only: bool = False) -> str:
    suggestions = _suggest_tier1_ids(passages_list, cited_ids, papers_only=papers_only)
    if not suggestions:
        return ""
    what = "a peer-reviewed paper" if papers_only else "a tier-1 passage"
    return f"; cite {what} such as " + ", ".join(f"[{pid}]" for pid in suggestions)


def _background_suggestion(verified_claims: list[dict], passages_list: list[dict], cited_ids: list[str]) -> str:
    """Non-blocking advice for claims that pass on background support alone
    while textbook or peer-reviewed passages were retrieved ("" otherwise)."""
    leaning = [c for c in verified_claims
               if c.get("tier_ok") and c.get("tier_status") == TIER_BACKGROUND_ONLY]
    if not leaning:
        return ""
    ids = _suggest_tier1_ids(passages_list, cited_ids)
    if not ids:
        return ""
    n = len(leaning)
    return (f"suggestion: {n} claim{'s' if n != 1 else ''} rest{'' if n != 1 else 's'} on Wikipedia "
            "(background) alone; a textbook or peer-reviewed passage such as "
            + ", ".join(f"[{pid}]" for pid in ids) + " would make the answer stronger")


def _build_feedback(
    verified_claims: list[dict],
    passages_list: list[dict],
    cited_ids: list[str],
    relevance: dict | None = None,
    question: str = "",
) -> list[dict]:
    """One {claim, reason} per claim that is not supported or not tier_ok,
    plus one entry for the whole answer when it does not address the question."""
    hint = _tier1_hint(passages_list, cited_ids)
    paper_hint = _tier1_hint(passages_list, cited_ids, papers_only=True)

    feedback = []
    for c in verified_claims:
        reasons = []
        verdict = c.get("verdict")
        kind = c.get("kind", "fact")
        uncited = c.get("tier_status") == "none" or not c.get("passage_ids")
        if verdict == "contradicted":
            if c.get("factcheck") and c["factcheck"].get("rating_false"):
                reasons.append("contradicted by a published fact-check")
            elif c.get("overridden_by"):
                reasons.append(
                    f"the peer-reviewed passage [{c['overridden_by']}] contradicts it and outranks "
                    "the background or preprint source that supports it: follow the paper and say "
                    "the sources disagree"
                )
            else:
                reasons.append("contradicted by the cited passage")
        elif verdict != "supported" and not uncited:
            reasons.append("not supported by the cited passage")

        if not c.get("tier_ok"):
            status = c.get("tier_status")
            if status == "none" or uncited:
                reasons.append("no passage cited" + hint)
            elif status == TIER_UNATTRIBUTED:
                reasons.append("an opinion must be attributed: say whose view it is "
                               "(for example \"Vaswani et al. argue\") and cite them")
            elif status == "background_only":
                label = kind.replace("_", " ")
                reasons.append("cited only Wikipedia (background), which is not evidence for a "
                               f"{label}; a {label} needs a tier-1 source"
                               + (paper_hint if kind == "recent_result" else hint))
            else:
                reasons.append(f"insufficient evidence tier ({c.get('tier_note', '')})"
                               + (paper_hint if kind == "recent_result" else hint))
        elif uncited:
            reasons.append("no passage cited" + hint)

        if reasons:
            feedback.append({"claim": c.get("claim", ""), "reason": "; ".join(reasons)})

    if relevance is not None and not relevance.get("relevant", False):
        reason = "the answer does not address the question"
        if question:
            reason += f": {question}"
        if relevance.get("note"):
            reason += f" ({relevance['note']})"
        feedback.append({"claim": "(whole answer)", "reason": reason})
    return feedback


def _summarise(
    verified_claims: list[dict],
    verification_passed: bool,
    relevance: dict,
    rewrite_count: int = 0,
) -> str:
    """One short line describing the verification outcome."""
    total = len(verified_claims)
    supported = sum(1 for c in verified_claims if c.get("verdict") == "supported")
    tier_failed = sum(1 for c in verified_claims if not c.get("tier_ok"))
    labelled = sum(1 for c in verified_claims if c.get("tier_status") == "preprint_only")
    background = sum(1 for c in verified_claims
                     if c.get("tier_ok") and c.get("tier_status") == TIER_BACKGROUND_ONLY)
    overridden = sum(1 for c in verified_claims if c.get("overridden_by"))
    parts = [f"{supported}/{total} claims supported"]
    if tier_failed:
        parts.append(f"{tier_failed} failed tier rules")
    if labelled:
        parts.append(f"{labelled} preprint-only (labelled)")
    if background:
        parts.append(f"{background} background-only (textbook knowledge)")
    if overridden:
        parts.append(f"{overridden} contradicted by a peer-reviewed passage over Wikipedia or a preprint")
    if not relevance.get("relevant", False):
        parts.append("answer not relevant to the question")
    if relevance.get("note"):
        parts.append(relevance["note"])
    return f"Verification {_outcome(rewrite_count, verification_passed)}: " + ", ".join(parts)


# --- model-backed checks ----------------------------------------------------

def _factcheck_claims(
    claims: list[dict],
    factcheck_server=None,
) -> dict[str, dict]:
    """Cross-reference claims against the factcheck server.

    Returns a dict mapping claim text -> factcheck result.
    If no factcheck server is provided, returns an empty dict (non-blocking).
    """
    if factcheck_server is None:
        return {}

    from qa_agent.nodes.retrieve import _run_async

    results: dict[str, dict] = {}
    for claim in claims:
        claim_text = claim.get("claim", "")
        if not claim_text:
            continue
        try:
            coro = factcheck_server.call_tool("check_claim", {"query": claim_text})
            fc_result = _run_async(coro)
            if isinstance(fc_result, dict) and fc_result.get("results"):
                # Check if any review rated the claim as false
                rating_false = False
                url = ""
                for fc_claim in fc_result["results"]:
                    for review in fc_claim.get("reviews", []):
                        rating = (review.get("rating") or "").lower()
                        if rating in ("false", "pants on fire", "mostly false", "incorrect"):
                            rating_false = True
                            url = review.get("url", "")
                            break
                    if rating_false:
                        break
                results[claim_text] = {
                    "checked": True,
                    "rating_false": rating_false,
                    "total_results": fc_result.get("total", 0),
                    "url": url,
                }
        except Exception:
            logger.debug("Factcheck lookup failed for claim: %s", claim_text[:60])
    return results


def _check_relevance(
    question: str,
    answer: str,
    model: BaseModel,
    prompt_store: PromptStore,
) -> dict:
    """Check if the answer addresses the question.

    Returns {relevant: bool, score: float} and, when the model's output
    could not be parsed after one retry, {relevant: False, score: 0.0,
    note: ...}. Malformed output never counts as a pass.
    """
    prompt = prompt_store.get_active("relevance")
    system_text = prompt.text if prompt else "Check relevance."
    user_message = f"Question: {question}\n\nAnswer: {answer}"
    retry_suffix = (
        '\n\nYour previous reply was not valid JSON. Reply with only a JSON object: '
        '{"relevant": true or false, "score": a number from 0 to 1}.'
    )

    for attempt in range(2):
        response = model.generate(system_text, user_message if attempt == 0 else user_message + retry_suffix)
        parsed = _parse_relevance(response)
        if parsed is not None:
            return parsed
        logger.debug("Relevance check returned malformed output (attempt %d)", attempt + 1)

    return {"relevant": False, "score": 0.0, "note": RELEVANCE_MALFORMED_NOTE}


def _parse_relevance(response) -> dict | None:
    """Parse the relevance model's reply; None when it is not usable."""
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
    if not isinstance(data, dict) or "relevant" not in data:
        return None

    relevant = data["relevant"]
    if isinstance(relevant, str):
        lowered = relevant.strip().lower()
        if lowered in ("true", "yes"):
            relevant = True
        elif lowered in ("false", "no"):
            relevant = False
        else:
            return None
    if not isinstance(relevant, bool):
        return None

    score = data.get("score", 1.0 if relevant else 0.0)
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    score = min(max(score, 0.0), 1.0)
    return {"relevant": relevant, "score": score}
