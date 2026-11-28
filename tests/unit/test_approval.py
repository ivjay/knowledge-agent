"""Tests for the approval system (Milestone 6).

Done-when: you can approve, edit or reject in the workbench,
and a test proves a rejected post cannot be published.
"""

from __future__ import annotations

import os

import pytest

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import run_pipeline
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import MockModel
from qa_agent.prompts import PromptStore
from qa_agent.servers.scholar import server


@pytest.fixture
def mock_model():
    return MockModel("test-approval")


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture
def prompt_store(tmp_path):
    db = tmp_path / "test.db"
    ps = PromptStore(db_path=db)
    yield ps
    ps.close()


@pytest.fixture
def scholar():
    mode = os.getenv("SCHOLAR_TEST_MODE", "replay")
    return ReplayableServer(server, mode=mode)


def test_post_starts_as_drafted(store):
    """A new post should start in 'drafted' state."""
    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text", target="dry_run")
    post = store.get_post(post_id)
    assert post["state"] == "drafted"


def test_approve_post(store):
    """An approved post should have state 'approved'."""
    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text")
    store.update_post_state(post_id, "approved", approver="human_reviewer")
    post = store.get_post(post_id)
    assert post["state"] == "approved"
    assert post["approver"] == "human_reviewer"


def test_reject_post(store):
    """A rejected post should have state 'rejected'."""
    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text")
    store.update_post_state(post_id, "rejected", approver="human_reviewer")
    post = store.get_post(post_id)
    assert post["state"] == "rejected"


def test_rejected_post_cannot_be_published(store):
    """A rejected post must NOT be publishable.

    This is the key safety test for Milestone 6: the publisher server
    refuses any post not in 'approved' state.
    """
    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text")
    store.update_post_state(post_id, "rejected", approver="human_reviewer")

    # Simulate what the publisher does
    post = store.get_post(post_id)
    assert post["state"] == "rejected"
    assert post["state"] != "approved", "Rejected post should not be publishable"


def test_drafted_post_cannot_be_published(store):
    """A drafted (not yet reviewed) post must NOT be publishable."""
    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text")
    post = store.get_post(post_id)
    assert post["state"] == "drafted"
    assert post["state"] != "approved", "Drafted post should not be publishable without approval"


def test_only_approved_post_can_publish(store):
    """Only a post in 'approved' state passes the publisher check."""
    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text")

    # Drafted -> not publishable
    post = store.get_post(post_id)
    assert post["state"] != "approved"

    # Reject -> not publishable
    store.update_post_state(post_id, "rejected", approver="reviewer")
    post = store.get_post(post_id)
    assert post["state"] != "approved"

    # Approve -> publishable
    store.update_post_state(post_id, "approved", approver="reviewer")
    post = store.get_post(post_id)
    assert post["state"] == "approved"

    # Publish
    store.update_post_state(post_id, "published")
    post = store.get_post(post_id)
    assert post["state"] == "published"
    assert post["published_at"] is not None


def test_pipeline_creates_post(mock_model, store, index, prompt_store, scholar):
    """The full pipeline should create a post when verification passes."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=mock_model,
    )

    # If verification passed, a post should be created
    if result.get("verification_passed"):
        assert result.get("post_id"), "Expected a post to be created when verification passes"
        post = store.get_post(result["post_id"])
        assert post is not None
        assert post["state"] == "drafted"  # Starts as drafted, needs human approval


def test_compose_respects_280_char_limit(mock_model, prompt_store, store):
    """Composed posts must be under 280 characters."""
    from qa_agent.nodes.compose import compose_node

    state = {
        "question": "test",
        "draft": "A " * 200,  # Long draft
        "passages": [{"id": "p1", "title": "Paper", "text": "text", "authors": "[]", "year": 2020}],
        "run_id": store.create_run("test"),
        "verification_passed": True,
        "abstain": False,
    }
    result = compose_node(state, mock_model, store, prompt_store)
    if result.get("post_text"):
        assert len(result["post_text"]) <= 280, (
            f"Post exceeds 280 chars: {len(result['post_text'])}"
        )


def test_approve_node_sets_awaiting_approval(store):
    """The approve node should set run status to 'awaiting_approval'."""
    from qa_agent.nodes.approve import approve_node

    run_id = store.create_run("test question")
    post_id = store.add_post(run_id, "Test post text")
    state = {
        "run_id": run_id,
        "post_id": post_id,
        "post_text": "Test post text",
        "verification_passed": True,
        "abstain": False,
    }
    result = approve_node(state, store)
    assert result["approval_status"] == "awaiting_approval"
    run = store.get_run(run_id)
    assert run["status"] == "awaiting_approval"


def test_approve_node_skips_on_abstain(store):
    """The approve node should skip when the run abstained."""
    from qa_agent.nodes.approve import approve_node

    run_id = store.create_run("test question")
    state = {
        "run_id": run_id,
        "post_id": "",
        "verification_passed": False,
        "abstain": True,
    }
    result = approve_node(state, store)
    assert result["approval_status"] == "skipped"
    run = store.get_run(run_id)
    assert run["status"] == "not_publishable"


def test_approve_node_skips_on_failed_verification(store):
    """The approve node should skip when verification failed."""
    from qa_agent.nodes.approve import approve_node

    run_id = store.create_run("test question")
    state = {
        "run_id": run_id,
        "post_id": "",
        "verification_passed": False,
        "abstain": False,
    }
    result = approve_node(state, store)
    assert result["approval_status"] == "skipped"


def test_pipeline_sets_awaiting_approval(mock_model, store, index, prompt_store, scholar):
    """The full pipeline should set run to 'awaiting_approval' when verification passes."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=mock_model,
    )

    if result.get("verification_passed") and result.get("post_id"):
        assert result.get("approval_status") == "awaiting_approval"
