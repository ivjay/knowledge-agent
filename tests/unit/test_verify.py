"""Tests for the verification pipeline (Milestone 4).

Done-when: answer faithfulness >= 0.95, abstention accuracy >= 0.90,
verifier accuracy measured on labelled claims.
"""

from __future__ import annotations

import json
import os
import re

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import run_pipeline
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import MockModel
from qa_agent.prompts import PromptStore
from qa_agent.servers.scholar import server
from qa_agent.verify.claims import split_claims
from qa_agent.verify.rules import (
    check_citations,
    check_span,
    check_tier_rules,
    compute_faithfulness,
)
from qa_agent.verify.support import check_support
from qa_agent.evidence.index import EvidenceIndex


@pytest.fixture
def mock_model():
    return MockModel("test-verify")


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


# --- Claim splitting tests ---

def test_claim_split_produces_claims(mock_model, prompt_store):
    draft = "Transformers use self-attention [abc123]. They were introduced in 2017 [def456]."
    claims = split_claims(draft, mock_model, prompt_store)
    assert len(claims) >= 1
    for c in claims:
        assert "claim" in c
        assert "passage_ids" in c


def test_claim_split_extracts_passage_ids(mock_model, prompt_store):
    draft = "The model uses attention [abc123]. It outperforms RNNs [def456]."
    claims = split_claims(draft, mock_model, prompt_store)
    all_pids = []
    for c in claims:
        all_pids.extend(c["passage_ids"])
    # At least some passage IDs should be extracted
    assert len(all_pids) >= 1


# --- Support check tests ---

def test_support_check_returns_verdict(mock_model, prompt_store):
    result = check_support(
        "Transformers use self-attention.",
        "The Transformer model uses multi-head self-attention mechanisms.",
        mock_model,
        prompt_store,
    )
    assert "verdict" in result
    assert result["verdict"] in ("supported", "contradicted", "not_found")
    assert "span" in result


# --- Span check tests ---

def test_span_check_exact_match():
    assert check_span("self-attention", "The model uses self-attention mechanisms.")


def test_span_check_case_insensitive():
    assert check_span("Self-Attention", "the model uses self-attention mechanisms.")


def test_span_check_normalized_whitespace():
    assert check_span("self  attention", "The model uses self attention mechanisms.")


def test_span_check_no_match():
    assert not check_span("reinforcement learning", "The model uses self-attention.")


def test_span_check_empty():
    assert not check_span("", "Some text")
    assert not check_span("text", "")


# --- Citation check tests ---

def test_citation_check_all_valid(store):
    run_id = store.create_run("test")
    pid1 = store.add_passage(run_id, "openalex", 1, "Paper 1", "text 1")
    pid2 = store.add_passage(run_id, "openalex", 1, "Paper 2", "text 2")
    results = check_citations([pid1, pid2], store, run_id)
    assert all(r["exists"] for r in results)


def test_citation_check_invalid_id(store):
    run_id = store.create_run("test")
    store.add_passage(run_id, "openalex", 1, "Paper 1", "text 1")
    results = check_citations(["nonexistent"], store, run_id)
    assert not results[0]["exists"]


# --- Tier rules tests ---

def test_tier_rule_tier1_ok():
    claims = [{"claim": "fact", "passage_ids": ["p1"], "verdict": "supported", "span": "x"}]
    passages = {"p1": {"tier": 1}}
    results = check_tier_rules(claims, passages)
    assert results[0]["tier_ok"] is True


def test_tier_rule_two_tier2_ok():
    claims = [{"claim": "fact", "passage_ids": ["p1", "p2"], "verdict": "supported", "span": "x"}]
    passages = {"p1": {"tier": 2}, "p2": {"tier": 2}}
    results = check_tier_rules(claims, passages)
    assert results[0]["tier_ok"] is True


def test_tier_rule_one_tier2_not_ok():
    claims = [{"claim": "fact", "passage_ids": ["p1"], "verdict": "supported", "span": "x"}]
    passages = {"p1": {"tier": 2}}
    results = check_tier_rules(claims, passages)
    assert results[0]["tier_ok"] is False


def test_tier_rule_preprint_only():
    claims = [{"claim": "fact", "passage_ids": ["p1"], "verdict": "supported", "span": "x"}]
    passages = {"p1": {"tier": 3}}
    results = check_tier_rules(claims, passages)
    assert results[0]["tier_ok"] is False
    assert "preprint" in results[0]["tier_note"].lower()


# --- Faithfulness tests ---

def test_faithfulness_all_supported():
    claims = [
        {"verdict": "supported"},
        {"verdict": "supported"},
        {"verdict": "supported"},
    ]
    assert compute_faithfulness(claims) == 1.0


def test_faithfulness_mixed():
    claims = [
        {"verdict": "supported"},
        {"verdict": "not_found"},
        {"verdict": "supported"},
        {"verdict": "supported"},
    ]
    assert compute_faithfulness(claims) == 0.75


def test_faithfulness_none():
    claims = [{"verdict": "not_found"}]
    assert compute_faithfulness(claims) == 0.0


def test_faithfulness_empty():
    assert compute_faithfulness([]) == 0.0


# --- Full pipeline with verification ---

def test_full_pipeline_with_verification(mock_model, store, index, prompt_store, scholar):
    """Run the full plan->retrieve->draft->verify pipeline."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=mock_model,
    )

    assert "draft" in result
    assert "claims" in result
    assert "faithfulness" in result
    assert isinstance(result["faithfulness"], float)
    assert "verification_passed" in result


def test_pipeline_faithfulness_with_mock(mock_model, store, index, prompt_store, scholar):
    """With mock model (always returns 'supported'), faithfulness should be 1.0."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=mock_model,
    )
    # Mock model always returns 'supported', so faithfulness should be high
    assert result["faithfulness"] >= 0.95, (
        f"Expected faithfulness >= 0.95, got {result['faithfulness']}"
    )


def test_abstention_no_passages(mock_model, store, index, prompt_store):
    """Pipeline should abstain when no passages are found."""
    from qa_agent.nodes.verify import verify_node

    state = {
        "question": "What is quantum gravity?",
        "draft": "I could not find sufficient evidence to answer this question.",
        "cited_passage_ids": [],
        "passages": [],
        "run_id": store.create_run("test"),
    }
    result = verify_node(state, mock_model, store, prompt_store)
    assert result["abstain"] is True
    assert result["abstain_reason"]
