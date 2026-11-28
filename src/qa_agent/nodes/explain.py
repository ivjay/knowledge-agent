"""Explain node: generates a cited explanation at the user's level (Learn mode)."""

from __future__ import annotations

import json
import logging
import re

from langfuse import get_client, observe

from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Level descriptors used in the prompt to calibrate depth / style
# ---------------------------------------------------------------------------
_LEVEL_DESCRIPTORS: dict[int, str] = {
    1: (
        "a complete beginner with no background in this area. "
        "Use simple language, everyday analogies, and avoid jargon. "
        "If you must use a technical term, define it immediately."
    ),
    2: (
        "someone with casual familiarity (e.g. read a popular-science article). "
        "Use plain language but you may introduce basic terminology with brief definitions."
    ),
    3: (
        "an undergraduate student or informed generalist. "
        "You may assume standard terminology and moderate technical depth."
    ),
    4: (
        "a graduate student or working professional in a related field. "
        "Use precise terminology, discuss nuances, and reference methodological details."
    ),
    5: (
        "a domain expert or active researcher. "
        "Write at research-paper depth: discuss limitations, open questions, "
        "competing theories, and methodological trade-offs."
    ),
}

# ---------------------------------------------------------------------------
# Default prompt template -- used when the PromptStore has no "explain" entry
# ---------------------------------------------------------------------------
_DEFAULT_EXPLAIN_PROMPT = """\
You are an expert educator. Your task is to explain a topic using ONLY the
provided passages as evidence. Tailor your explanation to the reader's level.

Reader level: {level_descriptor}

Rules:
- EVERY factual sentence MUST end with a citation in square brackets using
  the passage index, e.g. [P1], [P2]. The index is the 1-based position of
  the passage in the list below.
- Only cite passages that are provided. Never invent passage references.
- Structure the explanation with clear sections or paragraphs.
- If the passages do not contain enough information to cover the topic fully,
  say so explicitly and explain only what the evidence supports.
- After the explanation, provide a "Study Path" section: an ordered list of
  3-5 recommended resources the reader should follow next, ordered by
  prerequisites (easiest / most foundational first). For each resource give:
  title, type (e.g. "textbook", "video course", "research paper", "tutorial"),
  url (a real, well-known URL if possible, otherwise omit), and a one-sentence
  reason explaining why it belongs at that position in the path.

Return your response in the following JSON format (no other text):
{{
  "explanation": "<your cited explanation>",
  "study_path": [
    {{"title": "...", "type": "...", "url": "...", "reason": "..."}},
    ...
  ]
}}

Return ONLY valid JSON."""


# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------
@observe(name="explain", capture_input=False, capture_output=False)
def explain_node(state: dict, model: BaseModel, prompt_store: PromptStore) -> dict:
    """Generate a cited explanation at the requested level.

    Input state:
        topic:     str          -- the topic to explain
        level:     int (1-5)    -- 1=beginner, 5=expert
        passages:  list[dict]   -- retrieved passages with id, text, title, source
        question:  str (opt.)   -- specific question about the topic

    Output: {"explanation": str, "study_path": list[dict]}
    """
    topic = state["topic"]
    level = max(1, min(5, state.get("level", 3)))
    passages = state.get("passages", [])
    question = state.get("question", "")

    # ----- handle empty passages early -----
    if not passages:
        return {
            "explanation": (
                "I could not find sufficient evidence to explain this topic."
            ),
            "study_path": [],
        }

    # ----- resolve the prompt template -----
    prompt = prompt_store.get_active("explain")
    prompt_text = prompt.text if prompt else None
    if not prompt_text:
        prompt_text = _DEFAULT_EXPLAIN_PROMPT

    level_descriptor = _LEVEL_DESCRIPTORS.get(level, _LEVEL_DESCRIPTORS[3])
    system_text = prompt_text.format(level_descriptor=level_descriptor)

    # ----- build the user message -----
    passage_text = _format_passages(passages)
    user_message = f"Topic: {topic}\n"
    if question:
        user_message += f"Specific question: {question}\n"
    user_message += f"\nPassages:\n{passage_text}"

    # ----- call the model -----
    raw = model.generate(system_text, user_message)

    # ----- parse the response -----
    explanation, study_path = _parse_response(raw)

    # ----- record telemetry -----
    langfuse = get_client()
    langfuse.update_current_span(
        input={
            "topic": topic,
            "level": level,
            "passage_count": len(passages),
            "has_question": bool(question),
        },
        output={
            "explanation_length": len(explanation),
            "study_path_count": len(study_path),
        },
    )

    return {"explanation": explanation, "study_path": study_path}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_passages(passages: list[dict]) -> str:
    """Format passages for the model prompt, using 1-based [P<n>] indices."""
    parts: list[str] = []
    for idx, p in enumerate(passages, start=1):
        pid = p.get("id", "unknown")
        title = p.get("title", "Untitled")
        source = p.get("source", "")
        text = p.get("text", "")

        header = f"[P{idx} id={pid}] {title}"
        if source:
            header += f" (source: {source})"

        parts.append(f"{header}\n{text}\n")
    return "\n".join(parts)


def _parse_response(raw: str) -> tuple[str, list[dict]]:
    """Parse the model's JSON response into (explanation, study_path).

    Tolerates markdown code-fence wrappers and partial JSON.
    """
    text = raw.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        data = json.loads(text)
        explanation = data.get("explanation", "")
        study_path = data.get("study_path", [])

        # Normalise study_path entries
        normalised: list[dict] = []
        for item in study_path:
            normalised.append({
                "title": item.get("title", ""),
                "type": item.get("type", ""),
                "url": item.get("url", ""),
                "reason": item.get("reason", ""),
            })

        return explanation, normalised

    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning("Failed to parse explain response as JSON: %s", exc)
        # Fall back: treat the entire raw response as the explanation
        return raw.strip(), []
