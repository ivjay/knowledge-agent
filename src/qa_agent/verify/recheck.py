"""Claim checks on a text outside the verify node.

- ``check_support(items, passages_by_id, model, prompt_store)`` picks the
  support path for a model: a model that prefers a single call (a
  FallbackChain with Claude first) gets check_claims_support_all on its
  primary (one call per chunk of claims, chunks in parallel; a chunk whose
  reply hit its cap is split in two, not checked claim by claim), with the
  whole chain for the claims the replies leave open; when every chunk's
  call is unavailable, every claim goes through
  check_claims_support_batched on the whole chain, so the free fallback
  (Groq) never gets the large prompt. Any other model uses the batched
  path. Returns (results, path) with path "single", "single_unavailable"
  or "batched".
- ``recheck_text(text, passages_by_id, verify_model, prompt_store)`` runs
  the claim split, support, span and tier checks on a text (an answer the
  owner edited in step mode after verify checked it; formerly the post
  check of nodes/compose.py). Returns {passed, claims, reason}.
"""

from __future__ import annotations

import logging

from qa_agent.evidence.tiers import TIER_1, TIER_2, TIER_3, TIER_BG
from qa_agent.models import BaseModel, ModelUnavailableError
from qa_agent.prompts import PromptStore
from qa_agent.verify.claims import split_claims
from qa_agent.verify.rules import check_tier_rules
from qa_agent.verify.support import check_claims_support_all, check_claims_support_batched

logger = logging.getLogger(__name__)

SUPPORT_PATHS = ("single", "single_unavailable", "batched")

# Candidate order: strongest evidence first.
_TIER_ORDER = {TIER_1: 0, TIER_2: 1, TIER_3: 2, TIER_BG: 3}


def check_support(
    items: list[tuple[str, list[str]]],
    passages_by_id: dict[str, dict],
    model: BaseModel,
    prompt_store: PromptStore,
) -> tuple[list[dict], str]:
    """Support results (one per item, in order) and the path that ran."""
    items = list(items)
    if getattr(model, "prefers_single_call", False) and getattr(model, "primary", None) is not None:
        try:
            results = check_claims_support_all(
                items, passages_by_id, model.primary, prompt_store, fallback_model=model,
            )
            return results, "single"
        except ModelUnavailableError as exc:
            logger.warning("Single support call unavailable (%s); checking claim by claim", exc)
            return check_claims_support_batched(items, passages_by_id, model, prompt_store), \
                "single_unavailable"
    return check_claims_support_batched(items, passages_by_id, model, prompt_store), "batched"


def ranked_candidate_ids(passages: list[dict], cited_ids: list[str]) -> list[str]:
    """Passages a claim without its own [id] may rest on: the cited ones,
    strongest tier first; every passage when nothing is cited."""
    cited_set = set(cited_ids)
    pool = [p for p in passages if p.get("id") in cited_set] or list(passages)
    pool = sorted(pool, key=lambda p: _TIER_ORDER.get(p.get("tier"), 2))
    return [p["id"] for p in pool if p.get("id")]


def recheck_text(
    text: str,
    passages_by_id: dict[str, dict],
    verify_model: BaseModel,
    prompt_store: PromptStore,
    candidate_ids: list[str] | None = None,
) -> dict:
    """Claim split, support, span and tier checks on ``text``.

    A claim without passage ids is checked against candidate_ids (default:
    every passage, strongest tier first) and attributed to the passage
    that supports it. Returns {passed, claims, reason, support_path}.
    """
    if not (text or "").strip():
        return {"passed": False, "claims": [], "reason": "the answer is empty", "support_path": None}

    if candidate_ids is None:
        candidate_ids = ranked_candidate_ids(list(passages_by_id.values()), [])

    claims = split_claims(text, verify_model, prompt_store)
    if not claims:
        return {"passed": False, "claims": [], "reason": "no claims found in the answer",
                "support_path": None}

    items = [
        (claim.get("claim", ""),
         [pid for pid in claim.get("passage_ids", []) if pid in passages_by_id] or list(candidate_ids))
        for claim in claims
    ]
    supports, path = check_support(items, passages_by_id, verify_model, prompt_store)
    verified = []
    for claim, (claim_text, pids), support in zip(claims, items, supports):
        verified.append({
            "claim": claim_text,
            "kind": claim.get("kind", "fact"),
            "passage_ids": [support["passage_id"]] if support.get("passage_id") else pids,
            "verdict": support["verdict"],
            "span": support.get("span", ""),
        })
    verified = check_tier_rules(verified, passages_by_id)

    problems = []
    for c in verified:
        short = c["claim"][:80]
        if c["verdict"] == "contradicted":
            problems.append(f'"{short}" is contradicted by the cited passage')
        elif c["verdict"] != "supported":
            problems.append(f'"{short}" is not supported by any cited passage')
        if not c.get("tier_ok"):
            if c.get("tier_status") == "background_only":
                problems.append(f'"{short}" rests only on a background source (Wikipedia)')
            else:
                problems.append(f'"{short}" fails the tier rule ({c.get("tier_note", "")})')

    return {"passed": not problems, "claims": verified, "reason": "; ".join(problems),
            "support_path": path}
