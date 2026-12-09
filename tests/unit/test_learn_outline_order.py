"""The Learn flow keeps its basics-first outline under plan v5.

Plan v5 (answer first, 2026-12-09) lists the question's own concept first
for the Ask draft. The explain node shares the plan and its prompt follows
the outline "in the order given", so it moves the question's concept back
to the end: prerequisites first, then the subject.
"""

from __future__ import annotations

from qa_agent.nodes.explain import _format_outline

Q = "What problem does the Adam optimizer's bias correction solve?"
V5 = {"concepts": [
    {"term": "Adam bias correction", "sub_question": Q},
    {"term": "Adam moment estimates", "sub_question": "What are Adam's moment estimates?"},
    {"term": "initialization bias toward zero", "sub_question": "Why are early estimates biased?"},
]}


def _terms(outline: str) -> list[str]:
    return [line.split(". ", 1)[1] for line in outline.splitlines()[1:]]


def test_a_v5_plan_is_taught_basics_first():
    assert _terms(_format_outline(V5, Q)) == [
        "Adam moment estimates", "initialization bias toward zero", "Adam bias correction"]


def test_a_v4_plan_keeps_its_order():
    v4 = {"concepts": V5["concepts"][1:] + V5["concepts"][:1]}
    assert _terms(_format_outline(v4, Q)) == [
        "Adam moment estimates", "initialization bias toward zero", "Adam bias correction"]


def test_matching_ignores_case_and_punctuation():
    assert _terms(_format_outline(V5, "what problem does the adam optimizer's bias correction solve"))[-1] \
        == "Adam bias correction"


def test_without_a_question_or_a_match_the_order_stays():
    expected = ["Adam bias correction", "Adam moment estimates", "initialization bias toward zero"]
    assert _terms(_format_outline(V5)) == expected
    assert _terms(_format_outline(V5, "Something else entirely?")) == expected


def test_no_plan_gives_no_outline():
    assert _format_outline(None, Q) == ""
    assert _format_outline({"concepts": []}, Q) == ""
