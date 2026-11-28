"""Tests for the cited draft pipeline (Milestone 3).

Done-when: every sentence in a draft carries a passage ID,
and citation validity is 100% (all cited IDs exist in the store).
"""

from __future__ import annotations

import json
import os
import re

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
    return MockModel("test-draft")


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


def test_plan_node_returns_search_terms(mock_model, prompt_store):
    """Plan node should produce a list of search terms."""
    from qa_agent.nodes.plan import plan_node
    state = {"question": "What is the transformer attention mechanism?"}
    result = plan_node(state, mock_model, prompt_store)
    assert "search_terms" in result
    assert isinstance(result["search_terms"], list)
    assert len(result["search_terms"]) >= 1


def test_draft_node_cites_passages(mock_model, prompt_store):
    """Draft node should cite passage IDs in brackets."""
    from qa_agent.nodes.draft import draft_node

    passages = [
        {"id": "abc123", "title": "Test Paper", "text": "Some finding about attention.", "year": 2020},
        {"id": "def456", "title": "Other Paper", "text": "Another finding.", "year": 2021},
    ]
    state = {"question": "What is attention?", "passages": passages}
    result = draft_node(state, mock_model, prompt_store)

    assert "draft" in result
    assert "cited_passage_ids" in result
    # The mock model should produce citations
    assert len(result["cited_passage_ids"]) >= 1


def test_draft_all_sentences_have_citations(mock_model, prompt_store):
    """Every factual sentence in the draft should carry a passage ID citation."""
    from qa_agent.nodes.draft import draft_node

    passages = [
        {"id": "aaa111", "title": "Paper A", "text": "Finding A about transformers.", "year": 2020},
        {"id": "bbb222", "title": "Paper B", "text": "Finding B about attention.", "year": 2021},
        {"id": "ccc333", "title": "Paper C", "text": "Finding C about BERT.", "year": 2019},
    ]
    state = {"question": "How do transformers work?", "passages": passages}
    result = draft_node(state, mock_model, prompt_store)
    draft = result["draft"]

    # Split into sentences
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', draft) if s.strip()]

    # Every sentence should have at least one [id] citation
    for sentence in sentences:
        citations = re.findall(r'\[[a-f0-9]+\]', sentence)
        assert len(citations) >= 1, (
            f"Sentence missing citation: '{sentence}'"
        )


def test_citation_validity_100_percent(mock_model, prompt_store):
    """All cited passage IDs in the draft must exist in the provided passages."""
    from qa_agent.nodes.draft import draft_node

    passages = [
        {"id": "abc123", "title": "Paper A", "text": "Finding about topic A.", "year": 2020},
        {"id": "def456", "title": "Paper B", "text": "Finding about topic B.", "year": 2021},
    ]
    state = {"question": "What about topics?", "passages": passages}
    result = draft_node(state, mock_model, prompt_store)

    passage_ids = {p["id"] for p in passages}
    cited_ids = result["cited_passage_ids"]

    for cid in cited_ids:
        assert cid in passage_ids, (
            f"Draft cites passage '{cid}' which does not exist in the store. "
            f"Available: {passage_ids}"
        )


def test_full_pipeline_with_mock(mock_model, store, index, prompt_store, scholar):
    """Run the full plan->retrieve->draft pipeline with mock model and replay scholar."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
    )

    assert "draft" in result
    assert "passages" in result
    assert "search_terms" in result
    assert len(result["passages"]) >= 1
    assert result["draft"]  # Non-empty draft


def test_pipeline_citation_validity(mock_model, store, index, prompt_store, scholar):
    """In the full pipeline, all cited IDs should exist as stored passages."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
    )

    # Get all passage IDs from the store
    run_id = result["run_id"]
    stored_passages = store.get_passages(run_id)
    stored_ids = {p["id"] for p in stored_passages}

    # Check every cited ID exists
    for cid in result.get("cited_passage_ids", []):
        assert cid in stored_ids, (
            f"Draft cites '{cid}' which is not in the store. "
            f"Stored IDs: {stored_ids}"
        )


def test_prompt_store_seed(prompt_store):
    """Prompt store should have all default prompts seeded."""
    names = prompt_store.list_names()
    assert "plan" in names
    assert "draft" in names
    assert "claim_split" in names
    assert "support_check" in names
    assert "relevance" in names
    assert "compose_post" in names


def test_prompt_versioning(prompt_store):
    """Should be able to add and activate new prompt versions."""
    v2 = prompt_store.add_version("plan", "New plan prompt v2", activate=True)
    assert v2 == 2

    active = prompt_store.get_active("plan")
    assert active.version == 2
    assert "New plan prompt v2" in active.text

    # Activate v1 again
    prompt_store.activate_version("plan", 1)
    active = prompt_store.get_active("plan")
    assert active.version == 1
