"""Draft node: writes a cited answer using retrieved passages."""

from __future__ import annotations

import json
import re
from typing import Any

from langfuse import get_client, observe

from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore


MAX_DRAFT_PASSAGES = 10
MAX_PASSAGE_CHARS = 1200


@observe(name="draft", capture_input=False, capture_output=False)
def draft_node(state: dict, model: BaseModel, prompt_store: PromptStore) -> dict:
    """Write a cited answer from the retrieved passages.

    Input state: {"question": str, "passages": list[dict]}
    Output: adds "draft": str, "cited_passage_ids": list[str]
    """
    question = state["question"]
    passages = state.get("passages", [])

    if not passages:
        return {
            "draft": "I could not find sufficient evidence to answer this question.",
            "cited_passage_ids": [],
        }

    # Prefer top-ranked passages with actual abstract/body text to keep prompts focused
    passages_with_text = [p for p in passages if (p.get("text") or "").strip()]
    selected_passages = (passages_with_text or passages)[:MAX_DRAFT_PASSAGES]

    prompt = prompt_store.get_active("draft")
    system_text = prompt.text if prompt else "Write a cited answer."

    # Build the passages context for the model
    passage_text = _format_passages(selected_passages)
    user_message = f"Question: {question}\n\nPassages:\n{passage_text}"

    draft = model.generate(system_text, user_message)

    # Extract cited passage IDs from [id] brackets
    cited_ids = re.findall(r'\[([a-f0-9]+)\]', draft)
    # Deduplicate while preserving order
    seen = set()
    unique_ids = []
    for cid in cited_ids:
        if cid not in seen:
            seen.add(cid)
            unique_ids.append(cid)

    langfuse = get_client()
    langfuse.update_current_span(
        input={"question": question, "passage_count": len(passages)},
        output={"draft_length": len(draft), "cited_ids": unique_ids},
    )
    return {"draft": draft, "cited_passage_ids": unique_ids}


def _format_passages(passages: list[dict]) -> str:
    """Format passages for the model prompt."""
    parts = []
    for p in passages:
        pid = p.get("id", "unknown")
        title = p.get("title", "Untitled")
        text = (p.get("text") or "").strip()
        if len(text) > MAX_PASSAGE_CHARS:
            text = text[:MAX_PASSAGE_CHARS].rstrip() + "..."
        year = p.get("year", "")
        doi = p.get("doi", "")

        header = f"[Passage id={pid}] {title}"
        if year:
            header += f" ({year})"
        if doi:
            header += f" DOI: {doi}"

        parts.append(f"{header}\n{text}\n")
    return "\n".join(parts)
