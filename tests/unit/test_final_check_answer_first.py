"""The final check's completeness gate under answer-first drafting.

Draft prompt v5 opens with a direct answer and is told to skip outline items
the answer does not need; plan v5 may still list up to five concepts. Live
run 9c4f2ef4852a (2026-12-09, free tier) answered "What is the vanishing
gradient problem in recurrent neural networks?" directly (judge verdict
"direct", the question's own concept covered) and abstained at completeness
0.40 because three supporting concepts were skipped. The gate is now waived
when the question's own concept (the one whose sub-question is the question)
is covered and the judge says the passages answer the question directly.
Every other check (citations, contradictions, relevance) is unchanged.

Offline: a scripted judge and a temp SQLite store.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.final_check import FINAL_COMPLETENESS_GATE, final_check_node
from qa_agent.prompts import PromptStore

from tests.unit.test_final_check import THREE, THREE_CLAIMS, Judge, _state

Q = "What does attention do in a transformer?"
TARGET = {"term": "attention in a transformer", "sub_question": "what does attention do in a transformer"}
OTHERS = [{"term": t, "sub_question": f"What is {t}?"}
          for t in ("tokens", "embeddings", "softmax", "positional encoding")]


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "fca1.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "fca1.db")
    yield ps
    ps.close()


def _reply(covered: list[int], verdict: str = "direct", n: int = 5) -> dict:
    return {"contradictions": [], "relevant": True, "relevance_score": 0.9,
            "coverage": [{"concept": i, "covered": i in covered} for i in range(1, n + 1)],
            "answers_question": {"verdict": verdict, "reason": "r", "premise_problem": None}}


def _run(store, prompt_store, concepts, reply):
    state = _state(question=Q, plan={"concepts": concepts}, draft=THREE, verified_text=THREE,
                   claims=THREE_CLAIMS)
    return final_check_node(state, Judge(reply), store, prompt_store)


def test_a_direct_answer_to_the_question_passes_below_the_gate(store, prompt_store):
    out = _run(store, prompt_store, [TARGET] + OTHERS, _reply([1, 2]))
    check = out["final_check"]
    assert check["completeness"] == pytest.approx(0.4)
    assert check["completeness"] < FINAL_COMPLETENESS_GATE
    assert check["passed"] is True
    assert check["completeness_waived"] is True
    assert out["answer"] == THREE


def test_the_question_concept_may_come_last_as_in_a_v4_plan(store, prompt_store):
    out = _run(store, prompt_store, OTHERS + [TARGET], _reply([1, 5]))
    assert out["final_check"]["passed"] is True


def test_a_partial_answer_still_needs_the_gate(store, prompt_store):
    out = _run(store, prompt_store, [TARGET] + OTHERS, _reply([1, 2], verdict="partial"))
    check = out["final_check"]
    assert check["passed"] is False
    assert check["completeness_waived"] is False
    assert "covers 2 of 5 concepts" in check["reason"]


def test_the_question_concept_must_be_covered(store, prompt_store):
    out = _run(store, prompt_store, [TARGET] + OTHERS, _reply([2, 3]))
    assert out["final_check"]["passed"] is False


def test_without_a_question_concept_the_gate_applies(store, prompt_store):
    out = _run(store, prompt_store, OTHERS + [{"term": "x", "sub_question": "What is x?"}],
               _reply([1, 2]))
    assert out["final_check"]["passed"] is False


def test_a_complete_answer_is_not_marked_waived(store, prompt_store):
    out = _run(store, prompt_store, [TARGET] + OTHERS, _reply([1, 2, 3]))
    assert out["final_check"]["passed"] is True
    assert out["final_check"]["completeness_waived"] is False
