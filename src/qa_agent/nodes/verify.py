"""Verify node: runs the full verification pipeline on a draft.

Steps (cheapest first):
1. Citation check (code): every cited passage ID exists
2. Claim split (model): split into atomic claims
3. Support check (model): each claim vs its passage
4. Span check (code): evidence span appears in passage
5. Tier rules (code): enforce tier requirements
6. Relevance check (model): answer addresses the question
"""

from __future__ import annotations

from langfuse import get_client, observe

from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore
from qa_agent.verify.claims import split_claims
from qa_agent.verify.rules import (
    check_citations,
    check_span,
    check_tier_rules,
    compute_faithfulness,
)
from qa_agent.verify.support import check_support


@observe(name="verify", capture_input=False, capture_output=False)
def verify_node(
    state: dict,
    verify_model: BaseModel,
    store: EvidenceStore,
    prompt_store: PromptStore,
) -> dict:
    """Run all verification steps on the draft.

    Input state: question, draft, cited_passage_ids, passages, run_id
    Output: adds claims, faithfulness, verification_passed, abstain, abstain_reason
    """
    draft = state.get("draft", "")
    run_id = state.get("run_id", "")
    question = state.get("question", "")
    passages_list = state.get("passages", [])

    # Build passage lookup
    passages_by_id = {p["id"]: p for p in passages_list}

    # 1. Citation check
    cited_ids = state.get("cited_passage_ids", [])
    citation_checks = check_citations(cited_ids, store, run_id)
    all_citations_valid = all(c["exists"] for c in citation_checks)

    if not all_citations_valid:
        missing = [c["passage_id"] for c in citation_checks if not c["exists"]]
        return {
            "claims": [],
            "faithfulness": 0.0,
            "verification_passed": False,
            "abstain": False,
            "abstain_reason": f"Invalid citation IDs: {missing}",
        }

    # 2. Claim split
    claims = split_claims(draft, verify_model, prompt_store)

    # 3 & 4. Support check + span check for each claim
    verified_claims = []
    for claim in claims:
        claim_text = claim.get("claim", "")
        pids = claim.get("passage_ids", [])

        # Check support against each cited passage
        best_verdict = "not_found"
        best_span = ""

        for pid in pids:
            passage = passages_by_id.get(pid)
            if not passage:
                continue

            passage_text = passage.get("text", "")
            result = check_support(claim_text, passage_text, verify_model, prompt_store)

            verdict = result.get("verdict", "not_found")
            span = result.get("span", "")

            # Span check: verify the span appears in the passage
            if span and not check_span(span, passage_text):
                # Verifier fabricated its evidence
                verdict = "not_found"
                span = ""

            if verdict == "supported":
                best_verdict = "supported"
                best_span = span
                break
            elif verdict == "contradicted":
                best_verdict = "contradicted"
                best_span = span

        verified_claims.append({
            "claim": claim_text,
            "passage_ids": pids,
            "verdict": best_verdict,
            "span": best_span,
        })

    # 5. Tier rules
    verified_claims = check_tier_rules(verified_claims, passages_by_id)

    # 6. Relevance check
    relevance = _check_relevance(question, draft, verify_model, prompt_store)

    # Compute faithfulness
    faithfulness = compute_faithfulness(verified_claims)

    # Determine if verification passed
    verification_passed = (
        faithfulness >= 0.95
        and all_citations_valid
        and relevance.get("relevant", False)
    )

    # Abstention logic
    abstain = False
    abstain_reason = ""
    if not passages_list:
        abstain = True
        abstain_reason = "No evidence found for this question"
    elif faithfulness < 0.5:
        abstain = True
        abstain_reason = f"Low faithfulness ({faithfulness:.2f}): insufficient evidence"

    result = {
        "claims": verified_claims,
        "faithfulness": faithfulness,
        "relevance_score": relevance.get("score", 0.0),
        "verification_passed": verification_passed,
        "abstain": abstain,
        "abstain_reason": abstain_reason,
    }

    langfuse = get_client()
    langfuse.update_current_span(
        input={"draft_length": len(draft), "claim_count": len(claims)},
        output={
            "faithfulness": faithfulness,
            "verification_passed": verification_passed,
            "abstain": abstain,
        },
    )
    return result


def _check_relevance(
    question: str,
    answer: str,
    model: BaseModel,
    prompt_store: PromptStore,
) -> dict:
    """Check if the answer addresses the question."""
    import json

    prompt = prompt_store.get_active("relevance")
    system_text = prompt.text if prompt else "Check relevance."

    user_message = f"Question: {question}\n\nAnswer: {answer}"
    response = model.generate(system_text, user_message)

    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        return json.loads(text)
    except (json.JSONDecodeError, KeyError):
        return {"relevant": True, "score": 0.5}
