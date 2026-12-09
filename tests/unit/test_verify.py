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
    # Plan, Verification step 5: a claim backed only by a preprint is
    # labelled as such, not blocked. (Old expectation was tier_ok False.)
    claims = [{"claim": "fact", "passage_ids": ["p1"], "verdict": "supported", "span": "x"}]
    passages = {"p1": {"tier": 3}}
    results = check_tier_rules(claims, passages)
    assert results[0]["tier_ok"] is True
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


# ---------------------------------------------------------------------------
# Tier rules with claim kinds, pass decision, feedback and claim persistence
# ---------------------------------------------------------------------------

from qa_agent.models import BaseModel as _BaseModel
from qa_agent.nodes.verify import verify_node
from qa_agent.prompts import VERIFY_CLAIM_SPLIT_PROMPT


class ScriptedVerifyModel(_BaseModel):
    """Test-local stub: scripted claim split and support verdicts.

    ``claims`` is what the claim splitter returns. ``verdicts`` maps a
    passage id to the verdict the support check gives for that passage
    (default "supported"). The span is the first five words of the passage,
    so the span check passes unless ``bad_span`` is set.
    """

    def __init__(self, claims, verdicts=None, bad_span=False, relevant=True):
        self.claims = claims
        self.verdicts = verdicts or {}
        self.bad_span = bad_span
        self.relevant = relevant
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        s = system.lower()
        if "split" in s and "claim" in s:
            return json.dumps({"claims": self.claims})
        if "relevance" in s:
            return json.dumps({"relevant": self.relevant, "score": 0.9})
        if "support" in s:
            passage = user.split("Passage:", 1)[1].strip() if "Passage:" in user else ""
            verdict = "supported"
            for pid, v in self.verdicts.items():
                if f"__{pid}__" in passage:
                    verdict = v
            span = "words that are not in the passage" if self.bad_span else " ".join(passage.split()[:5])
            return json.dumps({"verdict": verdict, "span": span})
        return "stub"

    def name(self) -> str:
        return "scripted-verify"


def _seed_run(store, specs):
    """Create a run and passages. specs: list of (source, tier, title, text).

    Returns (run_id, passages_state_list). Each passage text is tagged with
    a marker so the stub model can tell passages apart.
    """
    run_id = store.create_run("How does attention work?")
    passages = []
    for source, tier, title, text in specs:
        pid = store.add_passage(run_id, source, tier, title, text)
        tagged = f"{text} __{pid}__"
        # Store the tagged text so span checks match the stored passage too
        store._conn.execute("UPDATE passages SET text = ? WHERE id = ?", (tagged, pid))
        store._conn.commit()
        passages.append({
            "id": pid, "source": source, "tier": tier, "title": title,
            "text": tagged, "authors": [], "year": 2017, "url": None, "venue": None,
        })
    return run_id, passages


def _claim(text, pids, kind="fact"):
    return {"claim": text, "passage_ids": pids, "kind": kind}


def test_claim_split_defaults_kind_to_fact(prompt_store):
    model = ScriptedVerifyModel([{"claim": "Attention uses softmax [abc123].", "passage_ids": ["abc123"]}])
    claims = split_claims("Attention uses softmax [abc123].", model, prompt_store)
    assert claims[0]["kind"] == "fact"


def test_claim_split_keeps_valid_kind_and_normalises_unknown(prompt_store):
    model = ScriptedVerifyModel([
        _claim("Attention is a weighting [abc123].", ["abc123"], "definition"),
        _claim("It scored 28.4 BLEU [abc123].", ["abc123"], "weird_kind"),
    ])
    claims = split_claims("x", model, prompt_store)
    assert claims[0]["kind"] == "definition"
    assert claims[1]["kind"] == "fact"


def test_claim_split_prompt_asks_for_kind(prompt_store):
    active = prompt_store.get_active("claim_split")
    assert active.version >= 2
    assert '"kind"' in active.text
    for kind in ("definition", "fact", "number", "recent_result", "opinion"):
        assert kind in active.text
    assert "kind" in VERIFY_CLAIM_SPLIT_PROMPT


def test_prompt_seed_upgrades_existing_database(tmp_path):
    """A database seeded by older code gets the new version and it becomes active."""
    db = tmp_path / "old.db"
    ps = PromptStore(db_path=db)
    # Simulate the old database: only v1 exists and is active
    ps._conn.execute("DELETE FROM prompts WHERE name = 'claim_split' AND version > 1")
    ps._conn.execute("UPDATE prompts SET active = 1 WHERE name = 'claim_split' AND version = 1")
    ps._conn.commit()
    ps.close()

    ps = PromptStore(db_path=db)
    versions = ps.get_all_versions("claim_split")
    assert [v.version for v in versions][:2] == [1, 2]
    active = ps.get_active("claim_split")
    assert active.version == 2
    assert sum(1 for v in versions if v.active) == 1
    ps.close()


def test_prompt_seed_does_not_override_user_authored_higher_version(tmp_path):
    """A user-authored v3 that is active stays active when default v2 is seeded."""
    db = tmp_path / "user_v3.db"
    ps = PromptStore(db_path=db)
    ps._conn.execute("DELETE FROM prompts WHERE name = 'claim_split' AND version > 1")
    ps._conn.execute(
        "INSERT INTO prompts (name, version, text, active) VALUES ('claim_split', 3, 'my own splitter', 1)"
    )
    ps._conn.execute("UPDATE prompts SET active = 0 WHERE name = 'claim_split' AND version = 1")
    ps._conn.commit()
    ps.close()

    ps = PromptStore(db_path=db)
    versions = {v.version: v for v in ps.get_all_versions("claim_split")}
    assert set(versions) == {1, 2, 3}  # default v2 is still inserted
    assert ps.get_active("claim_split").version == 3
    assert versions[2].active is False
    ps.close()


def test_claim_split_tolerates_list_json_and_odd_kind_casing(prompt_store):
    """A bare JSON list (no "claims" key) must not crash the splitter."""
    class ListModel(_BaseModel):
        def generate(self, system, user):
            return json.dumps([{"claim": "A fact [abc123].", "kind": " Recent-Result "}])

        def name(self):
            return "list"

    claims = split_claims("A fact [abc123]. Another one.", ListModel(), prompt_store)
    assert claims  # fell back to sentence splitting or accepted the list
    assert all(c["kind"] in ("fact", "recent_result") for c in claims)
    assert claims[0]["passage_ids"] == ["abc123"]


def test_tier_rule_normalises_kind_casing():
    claims = [_claim("Attention is a weighting.", ["w1"], " Definition ")]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "background_only"


def test_prompt_seed_keeps_user_choice_when_new_version_already_present(tmp_path):
    """Re-opening a database must not override a version the user activated."""
    db = tmp_path / "choice.db"
    ps = PromptStore(db_path=db)
    ps.activate_version("claim_split", 1)
    ps.close()
    ps = PromptStore(db_path=db)
    assert ps.get_active("claim_split").version == 1
    ps.close()


# --- Tier rules with kinds ---

def test_tier_rule_tier1_status_ok():
    claims = [_claim("fact", ["p1"])]
    results = check_tier_rules(claims, {"p1": {"tier": 1}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "ok"


def test_tier_rule_preprint_only_is_labelled_not_blocked():
    claims = [_claim("fact", ["p1"])]
    results = check_tier_rules(claims, {"p1": {"tier": 3}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "preprint_only"
    assert "preprint" in results[0]["tier_note"].lower()


def test_tier_rule_background_only_fact_passes_with_label():
    """Textbook fact on Wikipedia passes, labelled as background.

    Plan, Sources: "A background citation is enough for a definition or a
    textbook fact. A number, a recent result or a contested claim still needs a
    tier-1 source, and where the two disagree the paper wins."
    """
    claims = [_claim("Attention weights sum to one.", ["w1"], "fact")]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "background_only"
    assert results[0]["tier_note"] == "Background source (textbook knowledge)"


def test_tier_rule_background_only_definition_passes():
    claims = [_claim("Attention is a weighting over inputs.", ["w1"], "definition")]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "background_only"
    assert results[0]["tier_note"] == "Background source (textbook knowledge)"


def test_tier_rule_background_only_number_fails():
    """Plan, Sources: A background citation is enough for a definition or a
    textbook fact. A number, a recent result or a contested claim still needs a
    tier-1 source, and where the two disagree the paper wins.
    """
    claims = [_claim("It has 8 heads.", ["w1"], "number")]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["tier_ok"] is False
    assert results[0]["tier_status"] == "background_only"
    assert "number" in results[0]["tier_note"]


def test_tier_rule_background_only_recent_result_fails():
    claims = [_claim("A 2026 model beats it.", ["w1"], "recent_result")]
    results = check_tier_rules(claims, {"w1": {"tier": 0, "source": "wikipedia"}})
    assert results[0]["tier_ok"] is False
    assert results[0]["tier_status"] == "background_only"


def test_tier_rule_no_passages_is_none():
    claims = [_claim("fact", [])]
    results = check_tier_rules(claims, {})
    assert results[0]["tier_ok"] is False
    assert results[0]["tier_status"] == "none"


def test_tier_rule_one_tier2_is_insufficient():
    claims = [_claim("fact", ["p1"])]
    results = check_tier_rules(claims, {"p1": {"tier": 2}})
    assert results[0]["tier_ok"] is False
    assert results[0]["tier_status"] == "insufficient"


def test_tier_rule_two_tier2_status_ok():
    claims = [_claim("fact", ["p1", "p2"])]
    results = check_tier_rules(claims, {"p1": {"tier": 2}, "p2": {"tier": 2}})
    assert results[0]["tier_status"] == "ok"


def test_tier_rule_factcheck_false_stays_contradicted():
    claims = [{**_claim("fact", ["p1"]), "verdict": "contradicted", "span": ""}]
    results = check_tier_rules(claims, {"p1": {"tier": 1}})
    assert results[0]["verdict"] == "contradicted"


# --- verify_node pass decision ---

def test_verify_background_only_number_fails_pass_decision(store, prompt_store):
    """A number on Wikipedia alone fails and the rewrite feedback names tier-1 ids.

    Plan, Sources: "A background citation is enough for a definition or a
    textbook fact. A number, a recent result or a contested claim still needs a
    tier-1 source, and where the two disagree the paper wins."
    """
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "Attention (machine learning)", "Attention weights are computed with a softmax."),
        ("openalex", 1, "Attention Is All You Need", "Scaled dot-product attention uses softmax over scores."),
        ("openalex", 1, "Another paper", "Multi-head attention runs several heads in parallel."),
    ])
    wiki, t1a, t1b = (p["id"] for p in passages)
    draft = f"Attention weights are computed with a softmax [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "number")])

    state = {"question": "How does attention work?", "draft": draft,
             "cited_passage_ids": [wiki], "passages": passages, "run_id": run_id}
    result = verify_node(state, model, store, prompt_store)

    assert result["faithfulness"] == 1.0
    assert result["claims"][0]["tier_ok"] is False
    assert result["verification_passed"] is False
    assert result["abstain"] is False  # tier-1 passages exist, just not cited
    fb = result["verification_feedback"]
    assert len(fb) == 1
    assert fb[0]["claim"] == draft
    assert "wikipedia" in fb[0]["reason"].lower()
    assert t1a in fb[0]["reason"] and t1b in fb[0]["reason"]
    assert wiki not in fb[0]["reason"].split("such as")[-1]
    assert isinstance(result["verification_summary"], str) and result["verification_summary"]


def test_verify_feedback_suggests_at_most_three_tier1_ids(store, prompt_store):
    specs = [("wikipedia", 0, "W", "Background text here.")]
    specs += [("openalex", 1, f"Paper {i}", f"Tier one text {i}.") for i in range(5)]
    run_id, passages = _seed_run(store, specs)
    wiki = passages[0]["id"]
    draft = f"Background text here [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "number")])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [wiki],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    reason = result["verification_feedback"][0]["reason"]
    suggested = [p["id"] for p in passages[1:] if p["id"] in reason]
    assert 1 <= len(suggested) <= 3


def test_verify_background_only_definition_passes(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "Attention (machine learning)", "Attention is a weighting over input positions."),
        ("openalex", 1, "Attention Is All You Need", "Scaled dot-product attention uses softmax over scores."),
    ])
    wiki = passages[0]["id"]
    draft = f"Attention is a weighting over input positions [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "definition")])
    result = verify_node({"question": "What is attention?", "draft": draft, "cited_passage_ids": [wiki],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["claims"][0]["tier_ok"] is True
    assert result["verification_passed"] is True
    assert result["verification_feedback"] == []
    assert result["abstain"] is False


def test_verify_preprint_only_passes_with_label(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("arxiv", 3, "A preprint", "Sparse attention reduces cost quadratically."),
    ])
    pid = passages[0]["id"]
    draft = f"Sparse attention reduces cost quadratically [{pid}]."
    model = ScriptedVerifyModel([_claim(draft, [pid])])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [pid],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["claims"][0]["tier_status"] == "preprint_only"
    assert "preprint" in result["claims"][0]["tier_note"].lower()


def test_verify_tier1_passes(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("openalex", 1, "Attention Is All You Need", "Scaled dot-product attention uses softmax over scores."),
    ])
    pid = passages[0]["id"]
    draft = f"Scaled dot-product attention uses softmax over scores [{pid}]."
    model = ScriptedVerifyModel([_claim(draft, [pid])])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [pid],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["claims"][0]["tier_status"] == "ok"
    assert result["verification_feedback"] == []


def test_verify_feedback_for_unsupported_and_contradicted_claims(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("openalex", 1, "P1", "Attention uses softmax."),
        ("openalex", 1, "P2", "Attention uses eight heads."),
    ])
    p1, p2 = (p["id"] for p in passages)
    c1 = f"Attention uses softmax [{p1}]."
    c2 = f"Attention uses nine heads [{p2}]."
    model = ScriptedVerifyModel([_claim(c1, [p1]), _claim(c2, [p2])], verdicts={p2: "contradicted"})
    result = verify_node({"question": "q", "draft": f"{c1} {c2}", "cited_passage_ids": [p1, p2],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is False
    reasons = {fb["claim"]: fb["reason"] for fb in result["verification_feedback"]}
    assert c1 not in reasons
    assert "contradicted" in reasons[c2]


def test_verify_persists_claims(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("openalex", 1, "P1", "Attention uses softmax."),
        ("openalex", 1, "P2", "Attention uses eight heads."),
        ("openalex", 1, "P3", "Attention was introduced in 2017."),
    ])
    p1, p2, p3 = (p["id"] for p in passages)
    c1 = f"Attention uses softmax [{p1}]."
    c2 = f"Attention uses nine heads [{p2}]."
    c3 = f"Attention was introduced in 2017 [{p3}]."
    model = ScriptedVerifyModel(
        [_claim(c1, [p1]), _claim(c2, [p2]), _claim(c3, [p3])],
        verdicts={p2: "contradicted", p3: "not_found"},
    )
    verify_node({"question": "q", "draft": f"{c1} {c2} {c3}", "cited_passage_ids": [p1, p2, p3],
                 "passages": passages, "run_id": run_id}, model, store, prompt_store)

    rows = store.get_claims(run_id)
    assert len(rows) == 3
    by_text = {r["text"]: r for r in rows}
    assert by_text[c1]["verdict"] == "supported"
    assert by_text[c2]["verdict"] == "contradicted"
    assert by_text[c3]["verdict"] == "not_found"
    assert json.loads(by_text[c1]["passage_ids"]) == [p1]
    assert by_text[c1]["evidence_span"]
    assert set(r["verdict"] for r in rows) <= {"supported", "contradicted", "not_found"}


def test_verify_abstains_without_tier1_or_tier2_passages(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "W", "Attention weights are computed with a softmax."),
        ("arxiv", 3, "Pre", "Sparse attention reduces cost."),
    ])
    wiki = passages[0]["id"]
    draft = f"Attention weights are computed with a softmax [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "number")])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [wiki],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["abstain"] is True
    assert result["abstain_reason"]
    assert result["verification_passed"] is False


def test_verify_definition_from_background_does_not_abstain(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "W", "Attention is a weighting over input positions."),
    ])
    wiki = passages[0]["id"]
    draft = f"Attention is a weighting over input positions [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "definition")])
    result = verify_node({"question": "What is attention?", "draft": draft, "cited_passage_ids": [wiki],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["abstain"] is False


def test_verify_invalid_citation_returns_feedback_keys(store, prompt_store):
    run_id = store.create_run("q")
    model = ScriptedVerifyModel([])
    result = verify_node({"question": "q", "draft": "x [deadbeef]", "cited_passage_ids": ["deadbeef"],
                          "passages": [{"id": "deadbeef", "tier": 1, "text": "x"}], "run_id": run_id},
                         model, store, prompt_store)
    assert result["verification_passed"] is False
    assert "verification_feedback" in result
    assert "verification_summary" in result
    assert store.get_claims(run_id) == []


# ---------------------------------------------------------------------------
# Abstention vs rewrite, cheapest-first, loopholes, claims per attempt
# ---------------------------------------------------------------------------

from qa_agent.verify.support import check_claim_support


def _ensure_delete_claims(store):
    """Engineer A is adding store.delete_claims; until it lands, give the
    test store an equivalent so verify_node's getattr path is exercised."""
    if not hasattr(store, "delete_claims"):
        def _delete(run_id):
            store._conn.execute("DELETE FROM claims WHERE run_id = ?", (run_id,))
            store._conn.commit()
        store.delete_claims = _delete
    return store


def _tier1_state(store, verdict="not_found"):
    """One tier-1 passage cited by a one-claim draft; the stub gives `verdict`."""
    run_id, passages = _seed_run(store, [
        ("openalex", 1, "Attention Is All You Need", "Scaled dot-product attention uses softmax over scores."),
        ("wikipedia", 0, "Attention", "Attention is a weighting over input positions."),
    ])
    pid = passages[0]["id"]
    draft = f"Attention uses a sigmoid over scores [{pid}]."
    model = ScriptedVerifyModel([_claim(draft, [pid])], verdicts={pid: verdict})
    state = {"question": "How does attention work?", "draft": draft, "cited_passage_ids": [pid],
             "passages": passages, "run_id": run_id}
    return state, model


def test_first_failure_with_tier1_evidence_does_not_abstain(store, prompt_store):
    """Live finding: a low-faithfulness first attempt must leave room for the
    single rewrite when tier-1/2 evidence exists."""
    state, model = _tier1_state(store, verdict="not_found")
    result = verify_node(state, model, store, prompt_store)
    assert result["faithfulness"] == 0.0
    assert result["verification_passed"] is False
    assert result["abstain"] is False
    assert result["abstain_reason"] == ""
    assert result["verification_feedback"]  # the graph needs feedback to route to draft


def test_second_failure_abstains_with_summary_as_reason(store, prompt_store):
    state, model = _tier1_state(store, verdict="not_found")
    state["rewrite_count"] = 1
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["abstain"] is True
    assert result["abstain_reason"] == result["verification_summary"]
    assert result["abstain_reason"]


def test_first_tier_failure_with_tier1_evidence_does_not_abstain(store, prompt_store):
    """Wikipedia-only number with uncited tier-1 passages: rewrite, not abstain.

    A number still needs a tier-1 source (plan, Sources)."""
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "W", "Attention weights are computed with a softmax."),
        ("openalex", 1, "P", "Scaled dot-product attention uses softmax over scores."),
    ])
    wiki = passages[0]["id"]
    draft = f"Attention weights are computed with a softmax [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "number")])
    state = {"question": "q", "draft": draft, "cited_passage_ids": [wiki], "passages": passages, "run_id": run_id}
    first = verify_node(state, model, store, prompt_store)
    assert first["verification_passed"] is False
    assert first["abstain"] is False and first["abstain_reason"] == ""
    second = verify_node({**state, "rewrite_count": 1}, model, store, prompt_store)
    assert second["abstain"] is True
    assert second["abstain_reason"] == second["verification_summary"]


def test_no_tier12_evidence_abstains_on_first_failure(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "W", "Attention weights are computed with a softmax."),
        ("arxiv", 3, "Pre", "Sparse attention reduces cost."),
    ])
    wiki = passages[0]["id"]
    draft = f"Attention weights are computed with a softmax [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "number")])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [wiki],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["abstain"] is True
    assert "tier 1" in result["abstain_reason"].lower() or "peer-reviewed" in result["abstain_reason"].lower()


def test_preprint_only_pass_does_not_abstain(store, prompt_store):
    """Plan step 5: preprint-only claims are labelled, not blocked."""
    run_id, passages = _seed_run(store, [("arxiv", 3, "A preprint", "Sparse attention reduces cost quadratically.")])
    pid = passages[0]["id"]
    draft = f"Sparse attention reduces cost quadratically [{pid}]."
    model = ScriptedVerifyModel([_claim(draft, [pid])])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [pid],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["abstain"] is False


def test_invalid_citation_first_failure_leaves_room_for_rewrite(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    model = ScriptedVerifyModel([])
    state = {"question": "q", "draft": "x [deadbeef]", "cited_passage_ids": ["deadbeef"],
             "passages": passages + [{"id": "deadbeef", "tier": 1, "text": "x"}], "run_id": run_id}
    first = verify_node(state, model, store, prompt_store)
    assert first["verification_passed"] is False
    assert first["abstain"] is False and first["abstain_reason"] == ""
    assert first["verification_feedback"]
    second = verify_node({**state, "rewrite_count": 1}, model, store, prompt_store)
    assert second["abstain"] is True
    assert second["abstain_reason"] == second["verification_summary"]


# --- cheapest first ---

def test_no_passages_abstains_without_any_model_call(store, prompt_store):
    model = ScriptedVerifyModel([_claim("anything", [])])
    run_id = store.create_run("q")
    result = verify_node({"question": "q", "draft": "I could not find sufficient evidence.",
                          "cited_passage_ids": [], "passages": [], "run_id": run_id}, model, store, prompt_store)
    assert model.calls == []
    assert result["abstain"] is True
    assert result["abstain_reason"]
    assert result["verification_passed"] is False
    assert result["claims"] == []
    assert result["faithfulness"] == 0.0
    assert result["relevance_score"] == 0.0
    assert result["verification_feedback"] == []
    assert isinstance(result["verification_summary"], str) and result["verification_summary"]
    assert store.get_claims(run_id) == []


# --- feedback wording ---

def test_feedback_for_uncited_claim_says_no_passage_cited(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    uncited = "Attention was invented in 1990."
    model = ScriptedVerifyModel([_claim(uncited, [])])
    result = verify_node({"question": "q", "draft": uncited, "cited_passage_ids": [],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    reason = result["verification_feedback"][0]["reason"]
    assert "no passage cited" in reason
    assert "not supported by the cited passage" not in reason
    assert p1 in reason  # suggests a tier-1 id


def test_feedback_lists_relevance_failure(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    draft = f"Attention uses softmax [{p1}]."
    model = ScriptedVerifyModel([_claim(draft, [p1])], relevant=False)
    result = verify_node({"question": "What is the capital of France?", "draft": draft,
                          "cited_passage_ids": [p1], "passages": passages, "run_id": run_id},
                         model, store, prompt_store)
    assert result["faithfulness"] == 1.0
    assert result["verification_passed"] is False
    assert any("question" in fb["reason"].lower() for fb in result["verification_feedback"])
    assert "not relevant" in result["verification_summary"]


# --- loopholes ---

class EmptySpanModel(ScriptedVerifyModel):
    """Says 'supported' but never points at a span."""

    def generate(self, system, user):
        out = super().generate(system, user)
        if "support" in system.lower():
            return json.dumps({"verdict": "supported", "span": ""})
        return out


def test_supported_without_span_becomes_not_found(prompt_store):
    passages = {"p1": {"id": "p1", "tier": 1, "text": "Attention uses softmax."}}
    model = EmptySpanModel([])
    result = check_claim_support("Attention uses softmax.", ["p1"], passages, model, prompt_store)
    assert result["verdict"] == "not_found"
    assert result["span"] == ""


def test_supported_with_fabricated_span_becomes_not_found(prompt_store):
    passages = {"p1": {"id": "p1", "tier": 1, "text": "Attention uses softmax."}}
    model = ScriptedVerifyModel([], bad_span=True)
    result = check_claim_support("Attention uses softmax.", ["p1"], passages, model, prompt_store)
    assert result["verdict"] == "not_found"


def test_verify_node_rejects_supported_without_span(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    draft = f"Attention uses softmax [{p1}]."
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [p1],
                          "passages": passages, "run_id": run_id},
                         EmptySpanModel([_claim(draft, [p1])]), store, prompt_store)
    assert result["claims"][0]["verdict"] == "not_found"
    assert result["faithfulness"] == 0.0
    assert result["verification_passed"] is False


def test_support_check_tolerates_non_object_json(prompt_store):
    class ListModel(_BaseModel):
        def generate(self, system, user):
            return json.dumps(["supported"])

        def name(self):
            return "list"

    passages = {"p1": {"id": "p1", "tier": 1, "text": "Attention uses softmax."}}
    result = check_claim_support("Attention uses softmax.", ["p1"], passages, ListModel(), prompt_store)
    assert result["verdict"] == "not_found"


class GarbageRelevanceModel(ScriptedVerifyModel):
    def __init__(self, claims, outputs):
        super().__init__(claims)
        self.outputs = list(outputs)
        self.relevance_calls = 0

    def generate(self, system, user):
        if "relevance" in system.lower():
            self.calls.append((system, user))
            self.relevance_calls += 1
            idx = min(self.relevance_calls - 1, len(self.outputs) - 1)
            return self.outputs[idx]
        return super().generate(system, user)


def test_relevance_malformed_output_fails_closed_after_one_retry(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    draft = f"Attention uses softmax [{p1}]."
    model = GarbageRelevanceModel([_claim(draft, [p1])], ["Sure! The answer is relevant.", "{not json"])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [p1],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert model.relevance_calls == 2
    assert result["faithfulness"] == 1.0
    assert result["relevance_score"] == 0.0
    assert result["verification_passed"] is False
    assert "relevance" in result["verification_summary"].lower()


def test_relevance_retry_recovers_from_one_bad_output(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    draft = f"Attention uses softmax [{p1}]."
    model = GarbageRelevanceModel([_claim(draft, [p1])], ["garbage", json.dumps({"relevant": True, "score": 0.8})])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [p1],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert model.relevance_calls == 2
    assert result["verification_passed"] is True
    assert result["relevance_score"] == 0.8


def test_relevance_json_without_relevant_key_fails_closed(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    draft = f"Attention uses softmax [{p1}]."
    model = GarbageRelevanceModel([_claim(draft, [p1])], [json.dumps({"score": 0.9})])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [p1],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert model.relevance_calls == 2
    assert result["verification_passed"] is False
    assert result["relevance_score"] == 0.0


# --- claims per attempt ---

def test_two_verify_calls_leave_one_set_of_claims(store, prompt_store):
    _ensure_delete_claims(store)
    run_id, passages = _seed_run(store, [
        ("openalex", 1, "P1", "Attention uses softmax."),
        ("openalex", 1, "P2", "Attention uses eight heads."),
    ])
    p1, p2 = (p["id"] for p in passages)
    c1 = f"Attention uses softmax [{p1}]."
    c2 = f"Attention uses nine heads [{p2}]."
    state = {"question": "q", "draft": f"{c1} {c2}", "cited_passage_ids": [p1, p2],
             "passages": passages, "run_id": run_id}
    verify_node(state, ScriptedVerifyModel([_claim(c1, [p1]), _claim(c2, [p2])], verdicts={p2: "not_found"}),
                store, prompt_store)
    assert len(store.get_claims(run_id)) == 2

    # The rewrite drops the bad claim: only the second attempt's claims remain.
    verify_node({**state, "draft": c1, "cited_passage_ids": [p1], "rewrite_count": 1},
                ScriptedVerifyModel([_claim(c1, [p1])]), store, prompt_store)
    rows = store.get_claims(run_id)
    assert len(rows) == 1
    assert rows[0]["text"] == c1


def test_verify_node_works_when_store_lacks_delete_claims(store, prompt_store):
    class NoDelete:
        """Forwards everything to the real store except delete_claims."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "delete_claims":
                raise AttributeError(name)
            return getattr(self._inner, name)

    run_id, passages = _seed_run(store, [("openalex", 1, "P1", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    c1 = f"Attention uses softmax [{p1}]."
    state = {"question": "q", "draft": c1, "cited_passage_ids": [p1], "passages": passages, "run_id": run_id}
    result = verify_node(state, ScriptedVerifyModel([_claim(c1, [p1])]), NoDelete(store), prompt_store)
    assert result["verification_passed"] is True
    assert len(store.get_claims(run_id)) == 1


# ---------------------------------------------------------------------------
# Tier rule per the plan (Sources): "A background citation is enough for a
# definition or a textbook fact. A number, a recent result or a contested
# claim still needs a tier-1 source, and where the two disagree the paper
# wins."
# ---------------------------------------------------------------------------

import threading
import time

from qa_agent.models import ModelUnavailableError
from qa_agent.verify.rules import is_attributed
from qa_agent.verify.support import check_claims_support, support_workers


def test_tier_rule_library_recent_result_needs_a_paper():
    """Library passages are tier 1 (textbooks), but a recent result needs a paper."""
    lib = {"tier": 1, "source": "library"}
    results = check_tier_rules([_claim("A 2026 model beats it.", ["l1"], "recent_result")], {"l1": lib})
    assert results[0]["tier_ok"] is False
    assert "needs a paper" in results[0]["tier_note"]

    # The same library passage is enough for a fact or a number (tier 1).
    for kind in ("fact", "number", "definition"):
        ok = check_tier_rules([_claim("Softmax normalises scores.", ["l1"], kind)], {"l1": lib})
        assert ok[0]["tier_ok"] is True, kind
        assert ok[0]["tier_status"] == "ok"

    # A recent result with a real paper next to the textbook passes.
    both = check_tier_rules([_claim("A 2026 model beats it.", ["l1", "p1"], "recent_result")],
                            {"l1": lib, "p1": {"tier": 1, "source": "openalex"}})
    assert both[0]["tier_ok"] is True
    # Library plus a preprint: the preprint carries it, labelled.
    pre = check_tier_rules([_claim("A 2026 model beats it.", ["l1", "a1"], "recent_result")],
                           {"l1": lib, "a1": {"tier": 3, "source": "arxiv"}})
    assert pre[0]["tier_ok"] is True
    assert pre[0]["tier_status"] == "preprint_only"


def test_tier_rule_preprint_with_background_stays_labelled_ok():
    results = check_tier_rules([_claim("Sparse attention is cheaper.", ["a1", "w1"])],
                               {"a1": {"tier": 3}, "w1": {"tier": 0}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "preprint_only"


def test_tier_rule_contradicted_background_fact_still_fails_faithfulness():
    claims = [{**_claim("Attention uses cosine.", ["w1"]), "verdict": "contradicted", "span": ""}]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["verdict"] == "contradicted"
    assert compute_faithfulness(results) == 0.0


def test_tier_rule_uses_supporting_passages_not_every_cited_one():
    """A claim citing a paper that does not back it plus Wikipedia that does
    rests on Wikipedia only: fine for a fact, not for a number."""
    passages = {"p1": {"tier": 1}, "w1": {"tier": 0}}
    for kind, ok in (("fact", True), ("number", False)):
        cv = {**_claim("x", ["p1", "w1"], kind), "verdict": "supported", "supporting_ids": ["w1"]}
        res = check_tier_rules([cv], passages)[0]
        assert res["tier_status"] == "background_only"
        assert res["tier_ok"] is ok


def test_is_attributed_heuristic():
    assert is_attributed("Vaswani et al. argue that attention is all you need.")
    assert is_attributed("According to the authors, transformers will replace RNNs.")
    assert not is_attributed("Transformers are the best architecture.")


def test_tier_rule_opinion_needs_attribution():
    passages = {"p1": {"tier": 1}}
    attributed = check_tier_rules(
        [_claim("Vaswani et al. argue that recurrence is unnecessary.", ["p1"], "opinion")], passages)
    assert attributed[0]["tier_ok"] is True
    bare = check_tier_rules([_claim("Recurrence is unnecessary.", ["p1"], "opinion")], passages)
    assert bare[0]["tier_ok"] is False
    assert bare[0]["tier_status"] == "unattributed"
    uncited = check_tier_rules([_claim("Vaswani et al. argue that recurrence is unnecessary.", [], "opinion")], {})
    assert uncited[0]["tier_ok"] is False


def test_faithfulness_scores_opinions_like_any_claim():
    """Plan, Verification: a post is published only if every claim in it is
    supported by a stored passage. An attributed opinion is a claim about
    what a source says, so the passage must say it: "Researchers argue X"
    with a passage that never argues X is not supported."""
    claims = [
        {"claim": "a", "kind": "fact", "verdict": "supported"},
        {"claim": "Researchers argue b", "kind": "opinion", "verdict": "not_found"},
    ]
    assert compute_faithfulness(claims) == 0.5
    claims.append({"claim": "Vaswani et al. argue c", "kind": "opinion", "verdict": "supported"})
    assert abs(compute_faithfulness(claims) - 2 / 3) < 1e-9
    assert compute_faithfulness([{"claim": "b", "kind": "opinion", "verdict": "not_found"}]) == 0.0


# --- support: tier-1 contradiction beats background support ---

def _support_passages():
    return {
        "w1": {"id": "w1", "tier": 0, "source": "wikipedia", "text": "Attention uses cosine similarity. __w1__"},
        "p1": {"id": "p1", "tier": 1, "source": "openalex", "text": "Attention uses scaled dot products. __p1__"},
        "p2": {"id": "p2", "tier": 1, "source": "openalex", "text": "Attention uses dot products too. __p2__"},
        "a1": {"id": "a1", "tier": 3, "source": "arxiv", "text": "Attention uses cosine in a preprint. __a1__"},
    }


def test_tier1_contradiction_beats_background_support(prompt_store):
    passages = _support_passages()
    model = ScriptedVerifyModel([], verdicts={"w1": "supported", "p1": "contradicted"})
    for order in (["w1", "p1"], ["p1", "w1"]):
        result = check_claim_support("Attention uses cosine.", order, passages, model, prompt_store)
        assert result["verdict"] == "contradicted", order
        assert result["passage_id"] == "p1"
        assert result["overridden_by"] == "p1"
        assert result["span"] and result["span"] in passages["p1"]["text"]


def test_tier1_contradiction_beats_preprint_support(prompt_store):
    passages = _support_passages()
    model = ScriptedVerifyModel([], verdicts={"a1": "supported", "p1": "contradicted"})
    result = check_claim_support("Attention uses cosine.", ["a1", "p1"], passages, model, prompt_store)
    assert result["verdict"] == "contradicted"


def test_tier1_support_is_not_overridden(prompt_store):
    passages = _support_passages()
    model = ScriptedVerifyModel([], verdicts={"p1": "contradicted", "p2": "supported"})
    result = check_claim_support("Attention uses dot products.", ["p1", "p2"], passages, model, prompt_store)
    assert result["verdict"] == "supported"
    assert result["passage_id"] == "p2"
    assert result["supporting_ids"] == ["p2"]


def test_background_support_without_tier1_disagreement_stays_supported(prompt_store):
    passages = _support_passages()
    model = ScriptedVerifyModel([], verdicts={"p1": "not_found"})
    result = check_claim_support("Attention uses cosine.", ["p1", "w1"], passages, model, prompt_store)
    assert result["verdict"] == "supported"
    assert result["passage_id"] == "w1"
    assert result["supporting_ids"] == ["w1"]


def test_verify_tier1_contradiction_beats_wikipedia(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "W", "Attention weights use cosine similarity."),
        ("openalex", 1, "P", "Attention weights use scaled dot products."),
    ])
    wiki, p1 = (p["id"] for p in passages)
    draft = f"Attention weights use cosine similarity [{wiki}][{p1}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki, p1], "fact")], verdicts={p1: "contradicted"})
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [wiki, p1],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["claims"][0]["verdict"] == "contradicted"
    assert result["verification_passed"] is False
    reason = result["verification_feedback"][0]["reason"].lower()
    assert "peer-reviewed" in reason and p1 in reason


# --- verify_node: textbook fact on Wikipedia, suggestion in the summary ---

def test_verify_textbook_fact_on_wikipedia_passes_with_summary_suggestion(store, prompt_store):
    """Plan, Sources: "A background citation is enough for a definition or a
    textbook fact." The pass is labelled; a non-blocking suggestion to cite
    the tier-1 passages goes to verification_summary, never to the feedback
    (which would trigger a rewrite)."""
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "Attention (machine learning)", "Attention weights are computed with a softmax."),
        ("openalex", 1, "Attention Is All You Need", "Scaled dot-product attention uses softmax over scores."),
        ("library", 1, "Deep Learning Book", "Attention lets a model focus on parts of the input."),
    ])
    wiki, t1, lib = (p["id"] for p in passages)
    draft = f"Attention weights are computed with a softmax [{wiki}]."
    model = ScriptedVerifyModel([_claim(draft, [wiki], "fact")])
    result = verify_node({"question": "How does attention work?", "draft": draft, "cited_passage_ids": [wiki],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    claim = result["claims"][0]
    assert claim["tier_ok"] is True
    assert claim["tier_status"] == "background_only"
    assert claim["tier_note"] == "Background source (textbook knowledge)"
    assert result["verification_passed"] is True
    assert result["abstain"] is False
    assert result["verification_feedback"] == []
    summary = result["verification_summary"]
    assert summary.startswith("Verification passed")
    assert "suggestion" in summary.lower()
    assert t1 in summary and lib in summary
    assert wiki not in summary.split("such as")[-1]


def test_verify_background_fact_without_stronger_passages_has_no_suggestion(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("wikipedia", 0, "W", "Attention weights are computed with a softmax."),
    ])
    wiki = passages[0]["id"]
    draft = f"Attention weights are computed with a softmax [{wiki}]."
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [wiki], "passages": passages,
                          "run_id": run_id}, ScriptedVerifyModel([_claim(draft, [wiki], "fact")]),
                         store, prompt_store)
    assert result["verification_passed"] is True
    assert result["abstain"] is False
    assert "suggestion" not in result["verification_summary"].lower()


def test_verify_library_recent_result_fails_with_paper_hint(store, prompt_store):
    run_id, passages = _seed_run(store, [
        ("library", 1, "Deep Learning Book", "Transformers beat recurrent networks on translation."),
        ("openalex", 1, "Attention Is All You Need", "The transformer beats recurrent models on WMT 2014."),
    ])
    lib, paper = (p["id"] for p in passages)
    draft = f"Transformers beat recurrent networks on translation [{lib}]."
    model = ScriptedVerifyModel([_claim(draft, [lib], "recent_result")])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [lib], "passages": passages,
                          "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["claims"][0]["tier_ok"] is False
    reason = result["verification_feedback"][0]["reason"]
    assert "needs a paper" in reason
    assert paper in reason and lib not in reason.split("such as")[-1]


def test_verify_attributed_opinion_not_in_the_passage_fails(store, prompt_store):
    """Attribution words ("Vaswani et al. argue") must not let an
    unsupported claim through: the opinion still needs its passage."""
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    fact = f"Attention uses softmax [{p1}]."
    opinion = f"Vaswani et al. argue that recurrence is no longer needed [{p1}]."
    model = ScriptedVerifyModel([_claim(fact, [p1]), _claim(opinion, [p1], "opinion")])
    base = model.generate

    def generate(system, user):
        if "support" in system.lower() and "argue" in user:
            model.calls.append((system, user))
            return json.dumps({"verdict": "not_found", "span": ""})
        return base(system, user)

    model.generate = generate
    result = verify_node({"question": "q", "draft": f"{fact} {opinion}", "cited_passage_ids": [p1],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["faithfulness"] == 0.5
    assert result["verification_passed"] is False
    assert [f["claim"] for f in result["verification_feedback"]] == [opinion]
    assert "not supported" in result["verification_feedback"][0]["reason"]
    assert "not scored" not in result["verification_summary"]


def test_verify_attributed_opinion_found_in_the_passage_passes(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "We argue that recurrence is unnecessary.")])
    p1 = passages[0]["id"]
    opinion = f"Vaswani et al. argue that recurrence is unnecessary [{p1}]."
    result = verify_node({"question": "q", "draft": opinion, "cited_passage_ids": [p1], "passages": passages,
                          "run_id": run_id}, ScriptedVerifyModel([_claim(opinion, [p1], "opinion")]),
                         store, prompt_store)
    assert result["faithfulness"] == 1.0
    assert result["verification_passed"] is True


def test_verify_unattributed_opinion_fails_with_feedback(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Attention uses softmax.")])
    p1 = passages[0]["id"]
    opinion = f"Recurrence is no longer needed [{p1}]."
    model = ScriptedVerifyModel([_claim(opinion, [p1], "opinion")])
    result = verify_node({"question": "q", "draft": opinion, "cited_passage_ids": [p1],
                          "passages": passages, "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert "attribut" in result["verification_feedback"][0]["reason"].lower()


# --- parallel support checks ---

class SlowSupportModel(ScriptedVerifyModel):
    """Support calls sleep (longest for the first passages) and record the
    peak number of concurrent support calls."""

    def __init__(self, *args, delays=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.delays = delays or {}
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.support_calls = 0

    def generate(self, system, user):
        if "support" not in system.lower():
            return super().generate(system, user)
        with self._lock:
            self.active += 1
            self.support_calls += 1
            self.peak = max(self.peak, self.active)
        try:
            for marker, delay in self.delays.items():
                if marker in user:
                    time.sleep(delay)
            return super().generate(system, user)
        finally:
            with self._lock:
                self.active -= 1


def _many_passages(n, tier=1):
    return {f"p{i}": {"id": f"p{i}", "tier": tier, "source": "openalex",
                      "text": f"Passage number {i} says attention matters. __p{i}__"} for i in range(n)}


def test_support_workers_env(monkeypatch):
    monkeypatch.delenv("SUPPORT_CHECK_WORKERS", raising=False)
    assert support_workers() == 4
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "2")
    assert support_workers() == 2
    for bad, expected in (("0", 1), ("-3", 1), ("lots", 4), ("", 4), ("99", 16)):
        monkeypatch.setenv("SUPPORT_CHECK_WORKERS", bad)
        assert support_workers() == expected, bad


def test_parallel_support_preserves_order_and_counts_calls(prompt_store, monkeypatch):
    monkeypatch.delenv("SUPPORT_CHECK_WORKERS", raising=False)
    passages = _many_passages(6)
    verdicts = {"p1": "contradicted", "p3": "not_found"}
    # Earlier passages are slower, so completion order is reversed.
    model = SlowSupportModel([], verdicts=verdicts, delays={f"__p{i}__": 0.05 * (6 - i) for i in range(6)})
    items = [(f"Claim {i}.", [f"p{i}"]) for i in range(6)]
    results = check_claims_support(items, passages, model, prompt_store)
    assert [r["verdict"] for r in results] == [
        "supported", "contradicted", "supported", "not_found", "supported", "supported"]
    assert [r["passage_id"] for r in results if r["verdict"] != "not_found"] == ["p0", "p1", "p2", "p4", "p5"]
    for r, (_, pids) in zip(results, items):
        if r["verdict"] == "supported":
            assert r["span"] in passages[pids[0]]["text"]  # exact span check kept
    assert model.support_calls == 6
    assert 1 < model.peak <= 4


def test_parallel_support_respects_worker_env(prompt_store, monkeypatch):
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "1")
    passages = _many_passages(4)
    model = SlowSupportModel([], delays={"__p": 0.01})
    results = check_claims_support([(f"c{i}", [f"p{i}"]) for i in range(4)], passages, model, prompt_store)
    assert [r["passage_id"] for r in results] == ["p0", "p1", "p2", "p3"]
    assert model.peak == 1


def test_parallel_support_bounds_concurrent_calls_across_claims(prompt_store, monkeypatch):
    """Claims run in parallel, never more than SUPPORT_CHECK_WORKERS model
    calls at once; each claim checks its candidates one at a time."""
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "3")
    passages = _many_passages(8, tier=0)
    model = SlowSupportModel([], verdicts={f"p{i}": "not_found" for i in range(8)}, delays={"__p": 0.02})
    items = [(f"c{i}", [f"p{i}"]) for i in range(8)]
    results = check_claims_support(items, passages, model, prompt_store)
    assert model.support_calls == 8
    assert 1 < model.peak <= 3
    assert [r["verdict"] for r in results] == ["not_found"] * 8


def test_candidate_checks_stop_after_tier1_support(prompt_store, monkeypatch):
    """A tier-1 support ends the search: no further calls (Groq free tier:
    8,000 tokens a minute, so every extra support call counts)."""
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "4")
    passages = _many_passages(6)
    model = SlowSupportModel([], verdicts={"p0": "not_found"})
    result = check_claim_support("c", [f"p{i}" for i in range(6)], passages, model, prompt_store)
    assert result["verdict"] == "supported" and result["passage_id"] == "p1"
    assert model.support_calls == 2


def test_candidates_are_checked_strongest_tier_first(prompt_store):
    """A cited Wikipedia passage listed before a paper is checked after it,
    so a supporting paper settles the claim in one call."""
    passages = _support_passages()
    model = SlowSupportModel([])
    result = check_claim_support("Attention uses dot products.", ["w1", "a1", "p1"], passages, model, prompt_store)
    assert result["verdict"] == "supported" and result["passage_id"] == "p1"
    assert result["supporting_ids"] == ["p1"]
    assert model.support_calls == 1


def test_background_support_ends_the_search_once_papers_were_checked(prompt_store):
    passages = {**_support_passages(),
                "w2": {"id": "w2", "tier": 0, "source": "wikipedia", "text": "Attention again. __w2__"}}
    model = SlowSupportModel([], verdicts={"p1": "not_found", "p2": "not_found"})
    result = check_claim_support("c", ["w1", "w2", "p1", "p2"], passages, model, prompt_store)
    assert result["verdict"] == "supported" and result["supporting_ids"] == ["w1"]
    assert model.support_calls == 3  # p1, p2, then w1 settles it


def test_one_fact_check_support_keeps_looking_for_a_second(prompt_store):
    """Two independent fact-checks pass the tier rule, so after one tier-2
    support the other tier-2 candidates are still checked."""
    passages = {
        "f1": {"id": "f1", "tier": 2, "source": "google_factcheck", "text": "Rated true. __f1__"},
        "f2": {"id": "f2", "tier": 2, "source": "google_factcheck", "text": "Also true. __f2__"},
        "w1": {"id": "w1", "tier": 0, "source": "wikipedia", "text": "Background. __w1__"},
    }
    model = SlowSupportModel([])
    result = check_claim_support("c", ["w1", "f1", "f2"], passages, model, prompt_store)
    assert result["supporting_ids"] == ["f1", "f2"]
    assert model.support_calls == 2
    tiered = check_tier_rules([{**_claim("c", ["w1", "f1", "f2"]), **result}], passages)[0]
    assert tiered["tier_ok"] is True and tiered["tier_status"] == "ok"


def test_paper_is_checked_before_a_library_passage(prompt_store):
    """A recent result needs a paper, so among tier-1 candidates papers go
    first and a supporting paper is what the claim rests on."""
    passages = {
        "l1": {"id": "l1", "tier": 1, "source": "library", "text": "Textbook text. __l1__"},
        "p1": {"id": "p1", "tier": 1, "source": "openalex", "text": "Paper text. __p1__"},
    }
    model = SlowSupportModel([])
    result = check_claim_support("c", ["l1", "p1"], passages, model, prompt_store)
    assert result["passage_id"] == "p1" and model.support_calls == 1
    tiered = check_tier_rules([{**_claim("c", ["l1", "p1"], "recent_result"), **result}], passages)[0]
    assert tiered["tier_ok"] is True


class FailingSupportModel(SlowSupportModel):
    """Support calls for claim "c0" fail the way an exhausted Groq quota does."""

    def generate(self, system, user):
        if "support" in system.lower() and user.startswith("Claim: c0\n"):
            with self._lock:
                self.support_calls += 1
            raise ModelUnavailableError([("groq", RuntimeError("HTTP 429 from Groq"))])
        return super().generate(system, user)


def test_support_failure_stops_the_remaining_calls(prompt_store, monkeypatch):
    """One failed support call (e.g. Groq 429s after every retry) ends the
    whole check: queued claims are cancelled and running ones make no
    further calls, instead of spending the rest of the daily quota."""
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "4")
    passages = _many_passages(4, tier=0)
    model = FailingSupportModel([], verdicts={f"p{i}": "not_found" for i in range(4)},
                                delays={"__p": 0.05})
    items = [(f"c{i}", list(passages)) for i in range(12)]  # 48 calls without the stop
    with pytest.raises(ModelUnavailableError):
        check_claims_support(items, passages, model, prompt_store)
    assert model.support_calls <= 8


def test_support_failure_propagates_without_threads(prompt_store, monkeypatch):
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "1")
    passages = _many_passages(2)
    model = FailingSupportModel([])
    with pytest.raises(ModelUnavailableError):
        check_claims_support([("c1", ["p0"]), ("c0", ["p1"]), ("c2", ["p0"])], passages, model, prompt_store)
    assert model.support_calls == 2


def test_verify_node_parallel_claims_keep_order(store, prompt_store, monkeypatch):
    monkeypatch.delenv("SUPPORT_CHECK_WORKERS", raising=False)
    run_id, passages = _seed_run(store, [("openalex", 1, f"P{i}", f"Finding {i} about attention.")
                                         for i in range(5)])
    ids = [p["id"] for p in passages]
    claims = [_claim(f"Finding {i} about attention [{pid}].", [pid]) for i, pid in enumerate(ids)]
    model = SlowSupportModel(claims, verdicts={ids[2]: "contradicted"},
                             delays={f"__{pid}__": 0.04 * (5 - i) for i, pid in enumerate(ids)})
    draft = " ".join(c["claim"] for c in claims)
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": ids, "passages": passages,
                          "run_id": run_id}, model, store, prompt_store)
    assert [c["claim"] for c in result["claims"]] == [c["claim"] for c in claims]
    assert [c["verdict"] for c in result["claims"]] == [
        "supported", "supported", "contradicted", "supported", "supported"]
    # 1 claim split + 5 support checks + 1 relevance check
    assert model.support_calls == 5
    assert len(model.calls) == 7
    assert 1 < model.peak <= 4


# --- Multi-id citation brackets ("[id1, id2]", as live drafts write them) ---


def test_claim_split_fills_ids_from_multi_id_bracket(prompt_store):
    model = ScriptedVerifyModel([{"claim": "Attention uses softmax [abc123, def456].", "kind": "fact"}])
    claims = split_claims("x", model, prompt_store)
    assert claims[0]["passage_ids"] == ["abc123", "def456"]


def test_claim_split_fallback_reads_multi_id_brackets(prompt_store):
    class NotJson(_BaseModel):
        def generate(self, system, user):
            return "not json"

        def name(self):
            return "not-json"

    claims = split_claims("Attention uses softmax [abc123, def456]. It scales [def456].", NotJson(), prompt_store)
    assert [c["passage_ids"] for c in claims] == [["abc123", "def456"], ["def456"]]


def test_claim_split_string_passage_ids_become_a_list(prompt_store):
    model = ScriptedVerifyModel([{"claim": "Attention uses softmax.", "passage_ids": "abc123, def456"}])
    claims = split_claims("x", model, prompt_store)
    assert claims[0]["passage_ids"] == ["abc123", "def456"]


def test_verify_flags_unknown_id_inside_multi_id_bracket(store, prompt_store):
    """A made-up id listed next to a real one must fail the citation check."""
    from qa_agent.nodes.draft import draft_node

    run_id, passages = _seed_run(store, [("openalex", 1, "Paper", "Attention uses softmax weights.")])
    real = passages[0]["id"]

    class Draft(_BaseModel):
        def generate(self, system, user):
            return f"Attention uses softmax weights [{real}, deadbeef0000]."

        def name(self):
            return "draft"

    drafted = draft_node({"question": "q", "passages": passages}, Draft(), prompt_store)
    assert drafted["cited_passage_ids"] == [real, "deadbeef0000"]

    model = ScriptedVerifyModel([_claim(f"Attention uses softmax weights [{real}].", [real])])
    result = verify_node(
        {"question": "q", "run_id": run_id, "passages": passages, **drafted},
        model, store, prompt_store,
    )
    assert result["verification_passed"] is False
    assert "deadbeef0000" in result["verification_summary"]


# --- Numbers inside facts and definitions ---------------------------------------
# A claim labelled fact or definition that carries a number (other than a
# four-digit year) is held to the number rule: background-only support fails.

from qa_agent.verify.rules import contains_number  # noqa: E402


@pytest.mark.parametrize("text", [
    "Binary search runs in at most 31 comparisons on 2 billion items.",
    "About 40% of lookups miss the cache.",
    "The ratio is 1.5 on average.",
    "It uses 8 attention heads.",
    "A list of 1,000,000 items needs about 20 steps.",
    "The free tier allows 8000 tokens per minute.",
    "Accuracy rose by 3.2 percent.",
    "The constant is 0.5.",
    "A complexity of O(1) per lookup.",
])
def test_contains_number_true(text):
    assert contains_number(text), text


@pytest.mark.parametrize("text", [
    "Binary search was first published in 1946.",
    "Between 1962 and 2019 the method spread.",
    "Binary search halves the search interval each step.",
    "GPT-4 and COVID-19 are names, not quantities.",
    "Binary search halves the interval [abc123].",
    "Citations like [deadbeef0000, 9f8e7d] are not numbers.",
    "The x86 and H2O tokens are identifiers.",
    "",
])
def test_contains_number_false(text):
    assert not contains_number(text), text


@pytest.mark.parametrize("kind", ["fact", "definition"])
def test_background_only_fact_with_number_fails(kind):
    claims = [_claim("Binary search needs at most 20 comparisons for a million items.", ["w1"], kind)]
    results = check_tier_rules(claims, {"w1": {"tier": 0, "source": "wikipedia"}})
    assert results[0]["tier_ok"] is False
    assert results[0]["tier_status"] == "background_only"
    assert "number" in results[0]["tier_note"]
    assert results[0]["kind"] == kind, "the claim's own kind is left as the splitter said"


@pytest.mark.parametrize("kind", ["fact", "definition"])
def test_background_only_fact_with_only_a_year_still_passes(kind):
    claims = [_claim("Binary search was described in 1946 [w1].", ["w1"], kind)]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "background_only"
    assert results[0]["tier_note"] == "Background source (textbook knowledge)"


def test_background_only_fact_with_percentage_fails():
    claims = [_claim("Roughly 50% of the interval is discarded per step.", ["w1"], "fact")]
    results = check_tier_rules(claims, {"w1": {"tier": 0}})
    assert results[0]["tier_ok"] is False


def test_fact_with_number_still_passes_on_tier1():
    claims = [_claim("Binary search needs at most 20 comparisons.", ["p1"], "fact")]
    results = check_tier_rules(claims, {"p1": {"tier": 1}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "ok"


def test_fact_with_number_on_library_passes():
    claims = [_claim("A sorted array of 1024 items needs 10 halvings.", ["l1"], "fact")]
    results = check_tier_rules(claims, {"l1": {"tier": 1, "source": "library"}})
    assert results[0]["tier_ok"] is True


def test_fact_with_number_on_preprint_is_labelled_not_blocked():
    claims = [_claim("It saves 12.5 ms per query.", ["a1"], "fact")]
    results = check_tier_rules(claims, {"a1": {"tier": 3}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_status"] == "preprint_only"


def test_opinion_with_number_keeps_opinion_rules():
    claims = [_claim("The authors argue 3 passes suffice.", ["p1"], "opinion")]
    results = check_tier_rules(claims, {"p1": {"tier": 1}})
    assert results[0]["tier_ok"] is True
    assert results[0]["tier_note"].startswith("Attributed opinion")


# ---------------------------------------------------------------------------
# Pruning: first on attempt 1 (before any rewrite), again after the single
# rewrite; answer with the verified claims only
# ---------------------------------------------------------------------------

_BS_SENTENCES = [
    "Binary search halves the search interval at every step",
    "It requires the input array to be sorted beforehand",
    "Each comparison discards half of the remaining elements",
    "The worst-case running time grows logarithmically with the array size",
    "A sorted array is a data structure that stores items in ascending order",
]


def _prune_setup(store, n=5, bad=(4,), bad_verdict="not_found", relevant=True, kinds=None):
    """n tier-1 passages, one claim and one cited sentence per passage."""
    run_id, passages = _seed_run(store, [("openalex", 1, f"P{i}", f"Paper {i} on binary search.")
                                         for i in range(n)])
    ids = [p["id"] for p in passages]
    kinds = kinds or ["fact"] * n
    sentences = [f"{_BS_SENTENCES[i]} [{ids[i]}]." for i in range(n)]
    claims = [_claim(_BS_SENTENCES[i] + ".", [ids[i]], kinds[i]) for i in range(n)]
    model = ScriptedVerifyModel(claims, verdicts={ids[i]: bad_verdict for i in bad}, relevant=relevant)
    state = {"question": "How does binary search work?", "draft": " ".join(sentences),
             "cited_passage_ids": ids, "passages": passages, "run_id": run_id, "rewrite_count": 1}
    return state, model, ids, sentences


def test_prune_after_rewrite_answers_with_verified_claims_only(store, prompt_store):
    _ensure_delete_claims(store)
    state, model, ids, sentences = _prune_setup(store)
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["abstain"] is False and result["abstain_reason"] == ""
    assert result["draft"] == " ".join(sentences[:4])
    assert "A sorted array" not in result["draft"]
    assert all(f"[{pid}]" in result["draft"] for pid in ids[:4])  # brackets intact
    assert result["cited_passage_ids"] == ids[:4]
    assert [c["claim"] for c in result["claims"]] == [s + "." for s in _BS_SENTENCES[:4]]
    assert result["faithfulness"] == 1.0
    assert result["verification_feedback"] == []
    summary = result["verification_summary"]
    assert summary.startswith("Answered with verified claims only; removed 1 unsupported sentence(s): ")
    assert "A sorted array" in summary
    # The kept claims are what is persisted.
    assert [r["text"] for r in store.get_claims(state["run_id"])] == [c["claim"] for c in result["claims"]]
    # Relevance was checked again, on the pruned text.
    relevance_calls = [u for s, u in model.calls if "relevance" in s.lower()]
    assert len(relevance_calls) == 2
    assert "A sorted array" not in relevance_calls[-1]


def test_first_attempt_is_pruned_before_any_rewrite(store, prompt_store):
    """Prune first: a failing first attempt that pruning can save passes
    with the pruned text, so the graph never asks for a second draft."""
    _ensure_delete_claims(store)
    state, model, ids, sentences = _prune_setup(store)
    state["rewrite_count"] = 0
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["abstain"] is False and result["abstain_reason"] == ""
    assert result["draft"] == " ".join(sentences[:4])
    assert result["verified_text"] == result["draft"]
    assert result["cited_passage_ids"] == ids[:4]
    assert result["verification_feedback"] == []
    assert result["verification_checks"]["pruned"] is True
    assert result["verification_summary"].startswith("Answered with verified claims only")
    assert len(result["claims"]) == 4
    # The same limits and the post-prune relevance check as after a rewrite.
    relevance_calls = [u for s, u in model.calls if "relevance" in s.lower()]
    assert len(relevance_calls) == 2 and "A sorted array" not in relevance_calls[-1]


def test_unprunable_first_attempt_asks_for_the_rewrite(store, prompt_store):
    # 3 claims, 2 unsupported: 1 left, under 3 and under 60%: rewrite instead.
    state, model, _, _ = _prune_setup(store, n=3, bad=(1, 2))
    state["rewrite_count"] = 0
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["abstain"] is False
    assert "draft" not in result
    assert len(result["claims"]) == 3
    assert result["verification_feedback"]
    assert result["verification_checks"]["pruned"] is False


def test_contradicted_first_attempt_asks_for_the_rewrite(store, prompt_store):
    state, model, _, _ = _prune_setup(store, bad_verdict="contradicted")
    state["rewrite_count"] = 0
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["abstain"] is False
    assert "draft" not in result
    assert result["verification_feedback"]


def test_first_attempt_pruned_text_must_still_be_relevant(store, prompt_store):
    state, model, _, _ = _prune_setup(store)
    state["rewrite_count"] = 0
    answers = iter([True, False])
    base = model.generate

    def generate(system, user):
        if "relevance" in system.lower():
            model.calls.append((system, user))
            return json.dumps({"relevant": next(answers), "score": 0.5})
        return base(system, user)

    model.generate = generate
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["abstain"] is False, "the rewrite still runs"
    assert "draft" not in result
    assert result["verification_feedback"]


def test_first_attempt_without_tier1_evidence_still_abstains(store, prompt_store):
    """Abstention when evidence is missing is unchanged: no pruning, no rewrite."""
    run_id, passages = _seed_run(store, [("wikipedia", 0, f"W{i}", f"Background {i}.") for i in range(4)])
    ids = [p["id"] for p in passages]
    sentences = [f"{_BS_SENTENCES[i]} [{ids[i]}]." for i in range(4)]
    claims = [_claim(_BS_SENTENCES[i] + ".", [ids[i]]) for i in range(4)]
    model = ScriptedVerifyModel(claims, verdicts={ids[3]: "not_found"})
    state = {"question": "How does binary search work?", "draft": " ".join(sentences),
             "cited_passage_ids": ids, "passages": passages, "run_id": run_id, "rewrite_count": 0}
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["abstain"] is True
    assert "draft" not in result


def test_contradicted_claim_keeps_the_abstention(store, prompt_store):
    state, model, _, _ = _prune_setup(store, bad_verdict="contradicted")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert result["abstain"] is True
    assert "draft" not in result


def test_too_few_remaining_claims_keep_the_abstention(store, prompt_store):
    # 3 claims, 2 unsupported: 1 left, under 3 and under 60%.
    state, model, _, _ = _prune_setup(store, n=3, bad=(1, 2))
    result = verify_node(state, model, store, prompt_store)
    assert result["abstain"] is True
    assert result["verification_passed"] is False


def test_sixty_percent_of_the_claims_is_enough(store, prompt_store):
    # 3 claims, 1 unsupported: 2 left (fewer than 3 but 67% of the claims).
    # (The last one: removing the first would take "It requires ..." with it,
    # see test_prune_coherence.py.)
    state, model, ids, sentences = _prune_setup(store, n=3, bad=(2,))
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["draft"] == " ".join(sentences[:2])
    assert result["cited_passage_ids"] == ids[:2]


def test_pruned_answer_must_still_be_relevant(store, prompt_store):
    state, model, _, _ = _prune_setup(store)
    answers = iter([True, False])
    base = model.generate

    def generate(system, user):
        if "relevance" in system.lower():
            model.calls.append((system, user))
            return json.dumps({"relevant": next(answers), "score": 0.5})
        return base(system, user)

    model.generate = generate
    result = verify_node(state, model, store, prompt_store)
    assert result["abstain"] is True
    assert result["verification_passed"] is False
    assert "draft" not in result


def test_irrelevant_full_answer_is_not_pruned(store, prompt_store):
    state, model, _, _ = _prune_setup(store, relevant=False)
    result = verify_node(state, model, store, prompt_store)
    assert result["abstain"] is True


def test_not_tier_ok_claim_is_pruned(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, f"P{i}", f"Paper {i}.") for i in range(3)]
                                 + [("wikipedia", 0, "W", "Binary search background.")])
    ids = [p["id"] for p in passages]
    sentences = [f"{_BS_SENTENCES[i]} [{ids[i]}]." for i in range(3)]
    number = f"Binary search needs at most 20 comparisons for a million items [{ids[3]}]."
    claims = [_claim(_BS_SENTENCES[i] + ".", [ids[i]]) for i in range(3)]
    claims.append(_claim("Binary search needs at most 20 comparisons for a million items.", [ids[3]], "number"))
    model = ScriptedVerifyModel(claims)
    state = {"question": "How does binary search work?", "draft": " ".join(sentences[:2] + [number, sentences[2]]),
             "cited_passage_ids": ids, "passages": passages, "run_id": run_id, "rewrite_count": 1}
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["draft"] == " ".join(sentences)
    assert ids[3] not in result["cited_passage_ids"]
    assert all(c["tier_ok"] for c in result["claims"])


def test_sentence_with_a_bad_claim_is_removed_whole(store, prompt_store):
    """A sentence is kept only if every claim in it is verified; its good
    claim goes with it."""
    run_id, passages = _seed_run(store, [("openalex", 1, f"P{i}", f"Paper {i}.") for i in range(5)])
    ids = [p["id"] for p in passages]
    keep = [f"{_BS_SENTENCES[i]} [{ids[i]}]." for i in range(3)]
    mixed = (f"Multi-head attention runs several heads in parallel [{ids[3]}] and "
             f"each head uses a separate projection [{ids[4]}].")
    claims = [_claim(_BS_SENTENCES[i] + ".", [ids[i]]) for i in range(3)] + [
        _claim("Multi-head attention runs several heads in parallel.", [ids[3]]),
        _claim("Each head uses a separate projection.", [ids[4]]),
    ]
    model = ScriptedVerifyModel(claims, verdicts={ids[4]: "not_found"})
    state = {"question": "q", "draft": "\n\n".join([" ".join(keep[:2]), mixed + " " + keep[2]]),
             "cited_passage_ids": ids, "passages": passages, "run_id": run_id, "rewrite_count": 1}
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert "Multi-head" not in result["draft"]
    assert result["draft"] == " ".join(keep[:2]) + "\n\n" + keep[2]
    assert len(result["claims"]) == 3
    assert result["cited_passage_ids"] == ids[:3]


def test_unlocatable_bad_claim_keeps_the_abstention(store, prompt_store):
    """When an unsupported claim cannot be matched to a sentence, nothing is
    pruned: the answer might still carry it."""
    state, model, ids, _ = _prune_setup(store)
    model.claims[4] = _claim("Quantum chromodynamics governs gluon colour charge.", [])
    result = verify_node(state, model, store, prompt_store)
    assert result["abstain"] is True


def test_split_sentences_keeps_citations_and_abbreviations():
    from qa_agent.nodes.verify import _split_sentences

    text = "First, e.g. this one [ab12]. Second ends here. [cd34]\n\n- Third point! Fourth?"
    parts = [s for s, _ in _split_sentences(text)]
    assert parts == ["First, e.g. this one [ab12].", "Second ends here. [cd34]", "- Third point!", "Fourth?"]
    assert "".join(s + sep for s, sep in _split_sentences(text)) == text


# ---------------------------------------------------------------------------
# Batched support: one call per passage for every claim waiting on it
# ---------------------------------------------------------------------------

from qa_agent.prompts import VERIFY_SUPPORT_BATCH_PROMPT  # noqa: E402
from qa_agent.verify.support import (  # noqa: E402
    check_claims_batch,
    check_claims_support_batched,
)


class BatchSupportModel(ScriptedVerifyModel):
    """Answers the batched support prompt. ``batch_verdicts`` maps a claim
    text to its verdict (default supported); ``batch_reply`` overrides the
    whole reply (a callable taking the claim list)."""

    def __init__(self, *args, batch_verdicts=None, batch_reply=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_verdicts = batch_verdicts or {}
        self.batch_reply = batch_reply
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[str] = []
        self._lock = threading.Lock()

    def generate(self, system, user):
        if "claim_index" in system:
            claims = re.findall(r"^(\d+)\. (.*)$", user.split("\n\nPassage:", 1)[0], re.MULTILINE)
            texts = [t for _, t in claims]
            passage = user.split("Passage:", 1)[1].strip()
            with self._lock:
                self.calls.append((system, user))
                self.batch_calls.append(texts)
            if self.batch_reply is not None:
                return self.batch_reply(texts)
            for pid, v in self.verdicts.items():
                if f"__{pid}__" in passage:
                    default = v
                    break
            else:
                default = "supported"
            return json.dumps({"results": [
                {"claim_index": i, "verdict": self.batch_verdicts.get(t, default),
                 "span": " ".join(passage.split()[:5])}
                for i, t in enumerate(texts, 1)]})
        if "support" in system.lower():
            with self._lock:
                self.single_calls.append(user.split("\n", 1)[0])
        return super().generate(system, user)


_ONE_PASSAGE = {"id": "p0", "tier": 1, "source": "openalex", "text": "Binary search halves the interval. __p0__"}


def test_support_batch_prompt_is_a_default(prompt_store):
    assert prompt_store.get_active("support_batch").text == VERIFY_SUPPORT_BATCH_PROMPT
    assert '"results"' in VERIFY_SUPPORT_BATCH_PROMPT and "claim_index" in VERIFY_SUPPORT_BATCH_PROMPT


def test_check_claims_batch_sends_the_passage_once(prompt_store):
    model = BatchSupportModel([], batch_verdicts={"c2": "not_found"})
    results = check_claims_batch(["c1", "c2", "c3"], _ONE_PASSAGE, model, prompt_store)
    assert [r["verdict"] for r in results] == ["supported", "not_found", "supported"]
    assert results[0]["span"] in _ONE_PASSAGE["text"]
    assert model.batch_calls == [["c1", "c2", "c3"]]
    assert model.single_calls == []


def test_check_claims_batch_applies_the_span_check_per_claim(prompt_store):
    def reply(texts):
        return json.dumps({"results": [
            {"claim_index": 1, "verdict": "supported", "span": "Binary search halves"},
            {"claim_index": 2, "verdict": "supported", "span": "an invented span"},
        ]})

    model = BatchSupportModel([], batch_reply=reply)
    results = check_claims_batch(["c1", "c2"], _ONE_PASSAGE, model, prompt_store)
    assert results == [{"verdict": "supported", "span": "Binary search halves"},
                       {"verdict": "not_found", "span": ""}]
    assert model.single_calls == []


@pytest.mark.parametrize("reply, fallback", [
    ("not json at all", ["c1", "c2", "c3"]),
    (json.dumps({"verdict": "supported", "span": ""}), ["c1", "c2", "c3"]),
    (json.dumps({"results": [{"claim_index": 1, "verdict": "supported", "span": "Binary search"},
                             {"claim_index": 3, "verdict": "supported", "span": "Binary search"}]}), ["c2"]),
    (json.dumps({"results": [{"claim_index": 1, "verdict": "supported", "span": "Binary search"},
                             {"claim_index": 2, "verdict": "supported", "span": "Binary search"},
                             {"claim_index": 2, "verdict": "not_found", "span": ""},
                             {"claim_index": "3", "verdict": "supported", "span": "Binary search"}]}), ["c2"]),
    (json.dumps({"results": [{"claim_index": 1, "verdict": "maybe", "span": ""},
                             {"claim_index": 2, "verdict": "supported", "span": "Binary search"},
                             {"claim_index": 7, "verdict": "supported", "span": "Binary search"},
                             {"claim_index": 3, "verdict": "supported", "span": "Binary search"}]}), ["c1"]),
])
def test_check_claims_batch_falls_back_per_claim(prompt_store, reply, fallback):
    model = BatchSupportModel([], batch_reply=lambda texts: reply)
    results = check_claims_batch(["c1", "c2", "c3"], _ONE_PASSAGE, model, prompt_store)
    assert model.single_calls == [f"Claim: {c}" for c in fallback]
    assert [r["verdict"] for r in results] == ["supported"] * 3


def test_check_claims_batch_with_mock_model_falls_back(prompt_store):
    results = check_claims_batch(["c1", "c2"], _ONE_PASSAGE, MockModel("m"), prompt_store)
    assert [r["verdict"] for r in results] == ["supported", "supported"]


def test_batched_support_groups_claims_by_passage(prompt_store, monkeypatch):
    monkeypatch.setenv("SUPPORT_CHECK_WORKERS", "4")
    passages = _many_passages(3)
    model = BatchSupportModel([], verdicts={"p0": "not_found"})
    items = [("a", ["p0", "p1"]), ("b", ["p0", "p1"]), ("c", ["p2"]), ("d", ["p2"]), ("e", ["p1"])]
    results = check_claims_support_batched(items, passages, model, prompt_store)
    assert [r["passage_id"] for r in results] == ["p1", "p1", "p2", "p2", "p1"]
    assert all(r["verdict"] == "supported" for r in results)
    # Round 1: p0 {a, b}, p2 {c, d}, p1 {e}; round 2: p1 {a, b}.
    assert sorted(map(sorted, model.batch_calls)) == [["a", "b"], ["a", "b"], ["c", "d"]]
    assert model.single_calls == ["Claim: e"]


def test_batched_support_keeps_the_settled_search(prompt_store):
    """Per-claim results equal the unbatched check: same verdicts, same
    resting passage, and a settled claim is not checked again."""
    passages = {**_support_passages(),
                "w2": {"id": "w2", "tier": 0, "source": "wikipedia", "text": "Attention again. __w2__"}}
    items = [("x", ["w1", "w2", "p1", "p2"]), ("y", ["w1", "p1"]), ("z", ["a1", "w1"])]
    verdicts = {"p1": "not_found", "p2": "not_found"}
    expected = [check_claim_support(c, ids, passages, ScriptedVerifyModel([], verdicts=verdicts), prompt_store)
                for c, ids in items]
    model = BatchSupportModel([], verdicts=verdicts)
    assert check_claims_support_batched(items, passages, model, prompt_store) == expected


def test_batched_support_failure_propagates(prompt_store):
    class Boom(BatchSupportModel):
        def generate(self, system, user):
            if "claim_index" in system:
                raise ModelUnavailableError([("groq", RuntimeError("HTTP 429 from Groq"))])
            return super().generate(system, user)

    with pytest.raises(ModelUnavailableError):
        check_claims_support_batched([("a", ["p0"]), ("b", ["p0"])], _many_passages(1), Boom([]), prompt_store)


def test_verify_node_batches_claims_sharing_a_passage(store, prompt_store):
    run_id, passages = _seed_run(store, [("openalex", 1, "P", "Binary search halves the interval.")])
    p1 = passages[0]["id"]
    claims = [_claim(f"{s}.", [p1]) for s in _BS_SENTENCES[:4]]
    model = BatchSupportModel(claims)
    draft = " ".join(f"{s} [{p1}]." for s in _BS_SENTENCES[:4])
    result = verify_node({"question": "q", "draft": draft, "cited_passage_ids": [p1], "passages": passages,
                          "run_id": run_id}, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert [c["verdict"] for c in result["claims"]] == ["supported"] * 4
    # 1 claim split + 1 batched support call + 1 relevance check
    assert len(model.calls) == 3 and len(model.batch_calls) == 1
