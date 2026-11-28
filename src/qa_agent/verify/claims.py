"""Claim splitting: break a draft into atomic, verifiable claims."""

from __future__ import annotations

import json
import re
from typing import Any

from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore


def split_claims(
    draft: str,
    model: BaseModel,
    prompt_store: PromptStore,
) -> list[dict]:
    """Split a draft into atomic claims.

    Returns a list of dicts with keys:
    - claim: str (the atomic claim)
    - passage_ids: list[str] (passage IDs cited in the claim)
    """
    prompt = prompt_store.get_active("claim_split")
    system_text = prompt.text if prompt else "Split text into atomic claims as JSON."

    response = model.generate(system_text, draft)

    # Parse JSON response
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        data = json.loads(text)
        claims = data.get("claims", [])
    except (json.JSONDecodeError, KeyError):
        # Fallback: treat each sentence as a claim
        claims = []
        sentences = re.split(r'(?<=[.!?])\s+', draft)
        for s in sentences:
            s = s.strip()
            if s:
                cited = re.findall(r'\[([a-f0-9]+)\]', s)
                claims.append({"claim": s, "passage_ids": cited})

    # Ensure passage_ids are extracted even if the model didn't provide them
    for claim in claims:
        if not claim.get("passage_ids"):
            claim["passage_ids"] = re.findall(r'\[([a-f0-9]+)\]', claim.get("claim", ""))

    return claims
