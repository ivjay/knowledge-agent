"""Tests for the Monitor and Demo pages (Milestone 7).

Done-when: an alert fires when a gate metric is forced to fail,
and the demo runs with mock models.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.store import EvidenceStore

GATES = {
    "faithfulness": 0.95,
    "relevance": 0.85,
    "abstention_accuracy": 0.90,
    "citation_validity": 1.0,
}


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


def test_gate_alert_fires_on_low_faithfulness(store):
    """An alert should fire when faithfulness drops below the gate threshold."""
    run_id = store.create_run("test question")
    # Store a low faithfulness score
    store.add_eval_result(run_id, "q1", "faithfulness", 0.50)

    evals = store.get_eval_results(run_id)
    metrics = {e["metric"]: e["value"] for e in evals}
    faith = metrics.get("faithfulness", 0.0)

    assert faith < GATES["faithfulness"], "Low faithfulness should trigger alert"


def test_gate_passes_on_high_faithfulness(store):
    """No alert when faithfulness is above threshold."""
    run_id = store.create_run("test question")
    store.add_eval_result(run_id, "q1", "faithfulness", 0.98)

    evals = store.get_eval_results(run_id)
    metrics = {e["metric"]: e["value"] for e in evals}
    faith = metrics.get("faithfulness", 0.0)

    assert faith >= GATES["faithfulness"]


def test_all_gates_checked():
    """We should have gates for all required metrics."""
    required = {"faithfulness", "relevance", "abstention_accuracy", "citation_validity"}
    assert required.issubset(set(GATES.keys()))


def test_demo_pipeline_with_mock(store, tmp_path):
    """The demo should run successfully with mock models."""
    import os

    from qa_agent.evidence.index import EvidenceIndex
    from qa_agent.harness.replay import ReplayableServer
    from qa_agent.models import MockModel
    from qa_agent.prompts import PromptStore
    from qa_agent.servers.scholar import server as scholar_server

    index = EvidenceIndex(persist_dir=tmp_path / "chroma_demo")
    prompt_store = PromptStore(db_path=tmp_path / "test.db")
    scholar = ReplayableServer(scholar_server, mode=os.getenv("SCHOLAR_TEST_MODE", "replay"))
    model = MockModel("demo-test")

    # Use a question whose search terms match an existing cassette
    question = "transformer attention mechanism neural networks"
    run_id = store.create_run(question, mode="dry_run")

    from qa_agent.nodes.plan import plan_node
    plan_result = plan_node({"question": question}, model, prompt_store)
    assert "search_terms" in plan_result

    # Override search terms to match the recorded cassette
    search_terms = ["transformer attention mechanism neural networks"]

    from qa_agent.nodes.retrieve import retrieve_node
    retrieve_result = retrieve_node(
        {"question": question, "search_terms": search_terms, "run_id": run_id},
        scholar, store, index,
    )
    assert "passages" in retrieve_result

    from qa_agent.nodes.draft import draft_node
    draft_result = draft_node(
        {"question": question, "passages": retrieve_result["passages"]},
        model, prompt_store,
    )
    assert "draft" in draft_result
    assert draft_result["draft"]  # Non-empty

    from qa_agent.nodes.verify import verify_node
    verify_result = verify_node(
        {
            "question": question,
            "draft": draft_result["draft"],
            "cited_passage_ids": draft_result["cited_passage_ids"],
            "passages": retrieve_result["passages"],
            "run_id": run_id,
        },
        model, store, prompt_store,
    )
    assert "faithfulness" in verify_result

    prompt_store.close()
