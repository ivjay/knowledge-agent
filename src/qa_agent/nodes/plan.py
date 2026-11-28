"""Plan node: generates search terms from a question."""

from __future__ import annotations

import json
from typing import Any

from langfuse import get_client, observe

from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore


@observe(name="plan", capture_input=False, capture_output=False)
def plan_node(state: dict, model: BaseModel, prompt_store: PromptStore) -> dict:
    """Generate search terms for the question.

    Input state: {"question": str}
    Output: adds "search_terms": list[str]
    """
    question = state["question"]

    prompt = prompt_store.get_active("plan")
    system_text = prompt.text if prompt else "Generate search terms as JSON."

    response = model.generate(system_text, question)

    # Parse the response as JSON
    try:
        # Strip markdown code fences if present
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        data = json.loads(text)
        search_terms = data.get("search_terms", [question])
    except (json.JSONDecodeError, KeyError):
        # Fallback: use the question itself as the search term
        search_terms = [question]

    langfuse = get_client()
    langfuse.update_current_span(
        input={"question": question},
        output={"search_terms": search_terms},
    )
    return {"search_terms": search_terms}
