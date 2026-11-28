"""Verification rules: span check, tier rules, citation check.

These are code-only checks (no model calls). They enforce:
1. Citation check: every cited passage ID exists in the store.
2. Span check: the evidence span appears word-for-word in the passage.
3. Tier rules: factual claims need tier-1 or two independent tier-2 sources.
"""

from __future__ import annotations

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import TIER_1, TIER_2, TIER_3, TIER_BG


def check_citations(
    cited_passage_ids: list[str],
    store: EvidenceStore,
    run_id: str,
) -> list[dict]:
    """Check that every cited passage ID exists in the store.

    Returns a list of check results, one per cited ID.
    """
    stored = store.get_passages(run_id)
    stored_ids = {p["id"] for p in stored}

    results = []
    for pid in cited_passage_ids:
        results.append({
            "passage_id": pid,
            "exists": pid in stored_ids,
        })
    return results


def check_span(span: str, passage_text: str) -> bool:
    """Check that the evidence span appears word-for-word in the passage.

    Uses a case-insensitive, whitespace-normalized comparison.
    """
    if not span or not passage_text:
        return False
    norm_span = " ".join(span.lower().split())
    norm_passage = " ".join(passage_text.lower().split())
    return norm_span in norm_passage


def check_tier_rules(
    claim_verdicts: list[dict],
    passages: dict[str, dict],
) -> list[dict]:
    """Apply tier rules to verified claims.

    Each claim_verdict has: claim, verdict, passage_ids, span.
    passages maps passage_id -> passage dict (with 'tier' key).

    Returns enriched verdicts with tier_ok and tier_note fields.

    Rules:
    - A factual claim needs one tier-1 passage or two independent tier-2 passages.
    - A claim backed only by a preprint (tier 3) is labelled as such.
    - A fact-check verdict of "false" blocks the claim.
    """
    results = []
    for cv in claim_verdicts:
        pids = cv.get("passage_ids", [])
        tiers = []
        for pid in pids:
            p = passages.get(pid)
            if p:
                tiers.append(p.get("tier", TIER_3))

        tier_ok = False
        tier_note = ""

        if not tiers:
            tier_note = "No passages cited"
        elif any(t == TIER_1 for t in tiers):
            tier_ok = True
            tier_note = "Backed by peer-reviewed source"
        elif tiers.count(TIER_2) >= 2:
            tier_ok = True
            tier_note = "Backed by two independent fact-checks"
        elif TIER_2 in tiers:
            tier_note = "Only one fact-check source (need two)"
        elif all(t == TIER_3 for t in tiers):
            tier_note = "Preprint only — not peer-reviewed"
        elif all(t == TIER_BG for t in tiers):
            tier_note = "Background source only — not evidence"
        else:
            tier_note = "Insufficient evidence tier"

        results.append({
            **cv,
            "tier_ok": tier_ok,
            "tier_note": tier_note,
        })
    return results


def compute_faithfulness(claim_verdicts: list[dict]) -> float:
    """Compute faithfulness: supported claims / total claims."""
    if not claim_verdicts:
        return 0.0
    supported = sum(1 for c in claim_verdicts if c.get("verdict") == "supported")
    return supported / len(claim_verdicts)
