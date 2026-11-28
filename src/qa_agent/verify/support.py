"""Support checking: verify each claim against its cited passage."""

from __future__ import annotations

import json
from typing import Any

from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore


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
    """
    prompt = prompt_store.get_active("support_check")
    system_text = prompt.text if prompt else "Check if passage supports the claim."

    user_message = f"Claim: {claim}\n\nPassage: {passage_text}"
    response = model.generate(system_text, user_message)

    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        data = json.loads(text)
        return {
            "verdict": data.get("verdict", "not_found"),
            "span": data.get("span", ""),
        }
    except (json.JSONDecodeError, KeyError):
        return {"verdict": "not_found", "span": ""}
