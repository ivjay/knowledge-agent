"""Tests for the SQLite evidence store."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from qa_agent.evidence.store import EvidenceStore


@pytest.fixture
def store(tmp_path):
    """Create a fresh store in a temp directory."""
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


def test_create_and_get_run(store):
    run_id = store.create_run("What is backpropagation?")
    run = store.get_run(run_id)
    assert run is not None
    assert run["question"] == "What is backpropagation?"
    assert run["mode"] == "dry_run"
    assert run["status"] == "pending"


def test_update_run_status(store):
    run_id = store.create_run("test question")
    store.update_run_status(run_id, "completed")
    run = store.get_run(run_id)
    assert run["status"] == "completed"


def test_list_runs(store):
    store.create_run("q1")
    store.create_run("q2")
    runs = store.list_runs()
    assert len(runs) == 2


def test_add_and_get_passage(store):
    run_id = store.create_run("test")
    pid = store.add_passage(
        run_id=run_id,
        source="openalex",
        tier=1,
        title="Attention Is All You Need",
        text="We propose a new architecture...",
        doi="10.5555/3295222.3295349",
        year=2017,
    )
    passages = store.get_passages(run_id)
    assert len(passages) == 1
    assert passages[0]["title"] == "Attention Is All You Need"
    assert passages[0]["tier"] == 1

    passage = store.get_passage(pid)
    assert passage is not None
    assert passage["source"] == "openalex"


def test_add_and_get_claim(store):
    run_id = store.create_run("test")
    cid = store.add_claim(
        run_id=run_id,
        text="Transformers use self-attention.",
        passage_ids='["p1", "p2"]',
        verdict="supported",
        evidence_span="self-attention mechanism",
    )
    claims = store.get_claims(run_id)
    assert len(claims) == 1
    assert claims[0]["verdict"] == "supported"


def test_add_and_update_post(store):
    run_id = store.create_run("test")
    pid = store.add_post(run_id, "Transformers changed NLP.", target="dry_run")
    post = store.get_post(pid)
    assert post["state"] == "drafted"

    store.update_post_state(pid, "approved", approver="human")
    post = store.get_post(pid)
    assert post["state"] == "approved"
    assert post["approver"] == "human"

    store.update_post_state(pid, "published")
    post = store.get_post(pid)
    assert post["state"] == "published"
    assert post["published_at"] is not None


def test_eval_results(store):
    run_id = store.create_run("test")
    store.add_eval_result(run_id, "q1", "faithfulness", 0.95)
    store.add_eval_result(run_id, "q1", "relevance", 0.88)
    results = store.get_eval_results(run_id)
    assert len(results) == 2
    metrics = {r["metric"]: r["value"] for r in results}
    assert metrics["faithfulness"] == 0.95
    assert metrics["relevance"] == 0.88


def test_all_passages(store):
    r1 = store.create_run("q1")
    r2 = store.create_run("q2")
    store.add_passage(r1, "openalex", 1, "Paper 1", "text 1")
    store.add_passage(r2, "openalex", 1, "Paper 2", "text 2")
    all_p = store.all_passages()
    assert len(all_p) == 2
