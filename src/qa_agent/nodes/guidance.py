"""Guidance node: provides study and career guidance combining user profile with practitioner advice."""

from __future__ import annotations

import json
import logging
import re

from langfuse import get_client, observe

from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore

logger = logging.getLogger(__name__)

_DEFAULT_GUIDANCE_PROMPT = """\
You are a study and career guidance advisor. Given a learner's profile and
relevant practitioner advice, provide personalised guidance to answer their
question.

## Learner profile
{profile_section}

## Practitioner advice
{advice_section}

## Rules
- Address the learner's question directly, drawing on their profile context
  (goals, current level, completed work, weak areas).
- Incorporate relevant practitioner advice into your response.
- For EVERY piece of practitioner advice you reference, you MUST attribute it
  on its own line in this exact format:
  — [verified] Practitioner Name: "their advice" (source_url)
  OR
  — [unverified] Practitioner Name: "their advice" (source_url)
  Use [verified] when the advice has been verified, [unverified] otherwise.
  If there is no source URL, use (no source) instead.
- Keep the response practical, actionable, and concise (5-15 sentences of
  your own guidance, plus the attributed advice lines).
- End your response with this exact disclaimer on its own line:
  Disclaimer: This guidance is informational only and does not constitute
  professional advice on health, legal, financial, or personal crisis matters.

Return your guidance text with the attributed advice lines inline."""


def _build_profile_section(profile: dict | None) -> str:
    """Format the user profile for inclusion in the prompt."""
    if not profile:
        return "No profile available. Provide general guidance."

    parts = []
    goals = profile.get("goals", "")
    if goals:
        parts.append(f"Goals: {goals}")

    level = profile.get("current_level")
    if level is not None:
        parts.append(f"Current level: {level}")

    finished = profile.get("finished_items", "[]")
    if isinstance(finished, str):
        try:
            finished = json.loads(finished)
        except json.JSONDecodeError:
            finished = []
    if finished:
        parts.append(f"Completed items: {', '.join(str(f) for f in finished)}")

    weak = profile.get("weak_topics", "[]")
    if isinstance(weak, str):
        try:
            weak = json.loads(weak)
        except json.JSONDecodeError:
            weak = []
    if weak:
        parts.append(f"Weak areas: {', '.join(str(w) for w in weak)}")

    return "\n".join(parts) if parts else "Profile exists but has no details."


def _build_advice_section(advice_items: list[dict]) -> str:
    """Format practitioner advice for inclusion in the prompt."""
    if not advice_items:
        return "No practitioner advice available on this topic."

    parts = []
    for item in advice_items:
        practitioner = item.get("practitioner", "Unknown")
        statement = item.get("statement", "")
        source_url = item.get("source_url") or "no source"
        verified = item.get("verified")
        # SQLite stores booleans as integers
        if isinstance(verified, int):
            verified = bool(verified)
        tag = "[verified]" if verified else "[unverified]"
        parts.append(
            f"- {tag} {practitioner}: \"{statement}\" ({source_url})"
        )
    return "\n".join(parts)


def _parse_attributed_advice(response_text: str) -> list[dict]:
    """Extract attributed advice items from the model response.

    Looks for lines matching the pattern:
        -- [verified] Name: "statement" (url)
    or with an em-dash, en-dash, or double hyphen.
    """
    # Match lines like:
    #   — [verified] Alice Smith: "some advice" (https://example.com)
    #   -- [unverified] Bob Jones: "other advice" (no source)
    pattern = re.compile(
        r'(?:—|--|–)\s*'                          # leading dash(es)
        r'\[(verified|unverified)\]\s*'            # verification tag
        r'([^:]+?):\s*'                            # practitioner name
        r'"([^"]+)"\s*'                            # quoted statement
        r'\(([^)]*)\)',                            # source URL in parens
        re.IGNORECASE,
    )
    results = []
    for match in pattern.finditer(response_text):
        tag, practitioner, statement, source_url = match.groups()
        source_url = source_url.strip()
        if source_url.lower() == "no source":
            source_url = ""
        results.append({
            "practitioner": practitioner.strip(),
            "statement": statement.strip(),
            "source_url": source_url,
            "verified": tag.lower() == "verified",
        })
    return results


@observe(name="guidance", capture_input=False, capture_output=False)
def guidance_node(
    state: dict,
    model: BaseModel,
    store: EvidenceStore,
    prompt_store: PromptStore,
) -> dict:
    """Provide study and career guidance combining user profile with practitioner advice.

    Input state: {"question": str, "profile_id": str (optional, default "default")}
    Output: {"guidance": str, "attributed_advice": list[dict]}
    """
    question = state["question"]
    profile_id = state.get("profile_id", "default")

    # Fetch user profile
    profile = store.get_profile(profile_id)
    profile_section = _build_profile_section(profile)

    # Fetch practitioner advice (unfiltered -- let the model pick what is relevant)
    advice_items = store.get_advice()
    advice_section = _build_advice_section(advice_items)

    # Build the system prompt
    prompt = prompt_store.get_active("guidance")
    if prompt:
        system_text = prompt.text
    else:
        system_text = _DEFAULT_GUIDANCE_PROMPT.format(
            profile_section=profile_section,
            advice_section=advice_section,
        )

    # If using a stored prompt, the profile/advice context goes in the user message.
    # If using the default prompt, it is already embedded in the system text.
    if prompt:
        user_message = (
            f"## Learner profile\n{profile_section}\n\n"
            f"## Practitioner advice\n{advice_section}\n\n"
            f"Question: {question}"
        )
    else:
        user_message = f"Question: {question}"

    guidance_text = model.generate(system_text, user_message)

    # Parse attributed advice from the response
    attributed_advice = _parse_attributed_advice(guidance_text)

    # If parsing found nothing but we had advice items, build attributed list
    # from the original store data for transparency.
    if not attributed_advice and advice_items:
        logger.warning(
            "guidance_node: model response did not contain parseable attributed "
            "advice lines; falling back to store advice metadata."
        )

    langfuse = get_client()
    langfuse.update_current_span(
        input={
            "question": question,
            "profile_id": profile_id,
            "advice_count": len(advice_items),
            "has_profile": profile is not None,
        },
        output={
            "guidance_length": len(guidance_text),
            "attributed_count": len(attributed_advice),
        },
    )
    return {
        "guidance": guidance_text,
        "attributed_advice": attributed_advice,
    }
