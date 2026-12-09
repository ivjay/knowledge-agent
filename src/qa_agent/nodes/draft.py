"""Draft node: writes a cited answer using retrieved passages.

Answer first (draft prompt v5, live check 2026-12-09): the answer opens with
a direct, cited answer to the question in 1-3 sentences before any label,
then covers only the concepts this question needs, defining each before it
is used, with no closing restatement. The outline from the plan lists the
question's own concept first (plan v5); a v4 plan lists it last, so
_format_outline moves the concept whose sub-question is the question to the
front.

Tier steering (plan, Sources: "A background citation is enough for a
definition or a textbook fact. A number, a recent result or a contested
claim still needs a tier-1 source"): the passages are shown library first,
then tier 1 in rank order, then tier 2, tier 3 and background last, each
header labelled with its tier, after one line telling the writer to prefer
textbook and peer-reviewed passages.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langfuse import get_client, observe

from qa_agent import guardrails
from qa_agent.evidence.tiers import TIER_1, TIER_2, TIER_3, TIER_BG
from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore
from qa_agent.verify.claims import extract_passage_ids
from qa_agent.verify.rules import is_library
from qa_agent.verify.text import passage_text

DRAFT_STEERING_LINE = (
    "Prefer textbook and peer-reviewed passages; cite background passages only for definitions."
)

TEXTBOOK_LABEL = "Textbook"
_TIER_LABELS = {
    TIER_1: "Peer-reviewed",
    TIER_2: "Fact-check",
    TIER_3: "Preprint",
    TIER_BG: "Background (Wikipedia: cite for definitions only)",
}
# Display order: library, tier 1, tier 2, tier 3, passages without a tier,
# background last.
_LIBRARY_RANK = 0
_TIER_RANK = {TIER_1: 1, TIER_2: 2, TIER_3: 3, TIER_BG: 5}
_NO_TIER_RANK = 4


@observe(name="draft", capture_input=False, capture_output=False)
def draft_node(state: dict, model: BaseModel, prompt_store: PromptStore) -> dict:
    """Write a cited answer from the retrieved passages.

    Input state: {"question": str, "passages": list[dict]} plus, on a
    rewrite, "verification_feedback": list[{claim, reason}] and
    "rewrite_count": int. An optional "plan" dict (from the plan node) with
    a non-empty "concepts" list adds an Outline section to the prompt: the
    question's own concept first, then the concepts the answer needs;
    without it the prompt is unchanged.
    Output: adds "draft": str, "cited_passage_ids": list[str] and
    "rewrite_count": int (incremented only when feedback was applied).
    """
    question = guardrails.model_question(state)  # the sanitized need the safety check saw
    passages = state.get("passages", [])
    feedback = state.get("verification_feedback") or []
    rewrite_count = state.get("rewrite_count", 0) or 0

    if not passages:
        return {
            "draft": "I could not find sufficient evidence to answer this question.",
            "cited_passage_ids": [],
            "rewrite_count": rewrite_count,
        }

    prompt = prompt_store.get_active("draft")
    system_text = prompt.text if prompt else "Write a cited answer."

    # Build the passages context for the model (strongest tiers first)
    passage_text = _format_passages(passages)
    user_message = f"Question: {question}\n\n"
    outline = _format_outline(state.get("plan"), question)
    if outline:
        user_message += outline + "\n\n"
    user_message += f"{DRAFT_STEERING_LINE}\n\nPassages:\n{passage_text}"

    if feedback:
        user_message += "\n\n" + _format_feedback(feedback)
        rewrite_count += 1

    draft = model.generate(system_text, user_message)

    # Cited passage IDs from [id] and [id1, id2] brackets, unique, in order
    unique_ids = extract_passage_ids(draft)

    langfuse = get_client()
    langfuse.update_current_span(
        input={"question": question, "passage_count": len(passages),
               "outline": bool(outline)},
        output={"draft_length": len(draft), "cited_ids": unique_ids},
    )
    return {"draft": draft, "cited_passage_ids": unique_ids, "rewrite_count": rewrite_count}


OUTLINE_INSTRUCTION = (
    "Open with a direct answer to the question in 1-3 sentences, each cited, before any "
    "heading or label. Then cover the other items the answer needs, in order, defining each "
    "concept before using it; skip an item that is only a general field the question does "
    "not ask about. Do not end with a summary that repeats the opening."
)


def _format_outline(plan: Any, question: str | None = None) -> str:
    """Outline section listing the plan's concepts, or "" without one.

    The plan node emits ``plan["concepts"]`` as ordered ``{"term",
    "sub_question"}`` dicts: plan v5 puts the question's own subject first,
    v4 listed concepts from prerequisite to target with the question last.
    With ``question`` given, the first concept whose sub-question is the
    question (case, spacing and punctuation aside) moves to the front, so
    either plan gives an answer-first outline; the rest keep their order.
    """
    if not isinstance(plan, dict):
        return ""
    concepts = _question_first(list(plan.get("concepts") or []), question)
    lines = []
    for concept in concepts:
        if isinstance(concept, dict):
            term = _outline_text(concept.get("term"))
            sub_question = _outline_text(concept.get("sub_question"))
        else:
            term, sub_question = _outline_text(concept), ""
        if not term:
            continue
        lines.append(f"{len(lines) + 1}. {term}: {sub_question}" if sub_question
                     else f"{len(lines) + 1}. {term}")
    if not lines:
        return ""
    return "Outline:\n" + "\n".join(lines) + "\n" + OUTLINE_INSTRUCTION


def _question_first(concepts: list, question: str | None) -> list:
    """``concepts`` with the one whose sub-question is ``question`` first."""
    key = _match_key(question)
    if not key:
        return concepts
    for i, concept in enumerate(concepts):
        if isinstance(concept, dict) and _match_key(concept.get("sub_question")) == key:
            return [concept] + concepts[:i] + concepts[i + 1:] if i else concepts
    return concepts


def _match_key(value: Any) -> str:
    """Lower-case words of ``value`` (punctuation and spacing ignored)."""
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"[a-z0-9']+", value.lower()))


def _outline_text(value: Any) -> str:
    """One line of outline text: whitespace collapsed, square brackets turned
    into parentheses so a term can never look like a [passage-id] citation."""
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text.replace("[", "(").replace("]", ")")


def _format_feedback(feedback: list[dict]) -> str:
    """Section appended to the user message on a rewrite."""
    lines = ["Your previous draft failed verification. Fix these problems:"]
    for item in feedback:
        claim = (item.get("claim") or "").strip()
        reason = (item.get("reason") or "").strip()
        lines.append(f"- Claim: {claim}\n  Problem: {reason}")
    lines.append(
        "Cite tier-1 (textbook or peer-reviewed) passages for factual claims. A "
        "Wikipedia (background) passage may back a definition or a textbook fact, "
        "never a number, a recent result or a contested claim; a recent result "
        "needs a paper. Attribute every opinion to its source. Where a paper and "
        "Wikipedia disagree, follow the paper and say so. Only state what the "
        "cited passage says."
    )
    return "\n".join(lines)


def _order_passages(passages: list[dict]) -> list[dict]:
    """Library first, then tier 1, tier 2, tier 3, untiered, background last.

    The sort is stable, so the retrieval rank order holds within each group.
    """
    return sorted(passages, key=_passage_rank)


def _passage_rank(p: dict) -> int:
    if is_library(p):
        return _LIBRARY_RANK
    if "tier" not in p:
        return _NO_TIER_RANK
    return _TIER_RANK.get(p["tier"], _NO_TIER_RANK)


def _passage_label(p: dict) -> str:
    """Tier label for a passage header ("" when the passage has no tier)."""
    if is_library(p):
        return TEXTBOOK_LABEL
    if "tier" not in p:
        return ""
    return _TIER_LABELS.get(p["tier"], "")


def _format_passages(passages: list[dict]) -> str:
    """Format passages for the model prompt, strongest tiers first.

    The header keeps the exact "[Passage id=<id>]" prefix that MockModel
    parses, followed by the tier number and label, then the title:
    "[Passage id=<id>] (Tier 1, Peer-reviewed) <title> (<year>) DOI: <doi>"
    (a library passage reads "(Tier 1, Textbook)"). The body is
    verify.text.passage_text: the same first PASSAGE_TEXT_CHARS characters
    the support checks and the final check read, so the drafter cites only
    what its checkers see.
    """
    parts = []
    for p in _order_passages(passages):
        pid = p.get("id", "unknown")
        title = p.get("title", "Untitled")
        text = passage_text(p)
        year = p.get("year", "")
        doi = p.get("doi", "")

        header = f"[Passage id={pid}]"
        label = _passage_label(p)
        if label:
            header += f" (Tier {p.get('tier', TIER_1)}, {label})"
        header += f" {title}"
        if year:
            header += f" ({year})"
        if doi:
            header += f" DOI: {doi}"

        parts.append(f"{header}\n{text}\n")
    return "\n".join(parts)
