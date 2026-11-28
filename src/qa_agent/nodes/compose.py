"""Compose node: turns a long cited answer into a short post."""

from __future__ import annotations

import json
import re

from langfuse import get_client, observe

from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore


@observe(name="compose", capture_input=False, capture_output=False)
def compose_node(
    state: dict,
    model: BaseModel,
    store: EvidenceStore,
    prompt_store: PromptStore,
) -> dict:
    """Compress a draft answer into a short post.

    Input state: question, draft, passages, run_id, verification_passed, abstain
    Output: adds post_text, post_id
    """
    # Don't compose if abstaining or verification failed
    if state.get("abstain"):
        return {"post_text": "", "post_id": ""}
    if not state.get("verification_passed"):
        return {"post_text": "", "post_id": ""}

    draft = state.get("draft", "")
    passages = state.get("passages", [])
    run_id = state.get("run_id", "")

    prompt = prompt_store.get_active("compose_post")
    system_text = prompt.text if prompt else "Compress into a short post."

    # Build context with passage metadata for citation formatting
    passage_info = _format_passage_citations(passages)
    user_message = f"Answer:\n{draft}\n\nPassage citation info:\n{passage_info}"

    post_text = model.generate(system_text, user_message)

    # Enforce 280 char limit
    if len(post_text) > 280:
        post_text = post_text[:277] + "..."

    # Store the post
    post_id = store.add_post(run_id, post_text, target="dry_run")

    langfuse = get_client()
    langfuse.update_current_span(
        input={"draft_length": len(draft)},
        output={"post_text": post_text, "post_length": len(post_text)},
    )
    return {"post_text": post_text, "post_id": post_id}


def _format_passage_citations(passages: list[dict]) -> str:
    """Format passage metadata for citation in posts (no URLs/DOIs)."""
    parts = []
    for p in passages:
        authors = p.get("authors", "[]")
        if isinstance(authors, str):
            try:
                authors = json.loads(authors)
            except json.JSONDecodeError:
                authors = []
        first_author = authors[0] if authors else "Unknown"
        year = p.get("year", "")
        title = p.get("title", "")[:40]
        parts.append(f"[{p.get('id', '')}] {first_author} ({year}) {title}")
    return "\n".join(parts)
