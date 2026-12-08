"""load_run -> RunView, status groups and reason_category.

Recorded runs come from the real graph with scripted models and a stub
scholar (tests/unit/pipeline_stubs.py); legacy runs are seeded through the
store without steps.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.runview import (
    ANSWERED_STATUSES,
    REASON_CATEGORIES,
    STATUS_ALIASES,
    STATUS_GROUPS,
    PassageView,
    RunView,
    load_run,
    reason_category,
    status_group,
)
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import iter_pipeline
from qa_agent.models import MockModel
from qa_agent.nodes.verify import NO_TIER_REASON
from qa_agent.prompts import PromptStore
from tests.unit.pipeline_stubs import (
    E2E_QUESTION,
    EvidenceScholar,
    ScriptedDraftModel,
    ScriptedVerifyModel,
)


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "test.db")
    yield ps
    ps.close()


@pytest.fixture(autouse=True)
def _controls_off(monkeypatch):
    for name in ("KILL_SWITCH", "SOURCES_DISABLED", "RETRIEVE_TOP_K"):
        monkeypatch.delenv(name, raising=False)


def _run(store, index, prompt_store, draft_plan, verdicts) -> str:
    events = list(iter_pipeline(
        E2E_QUESTION, ScriptedDraftModel(draft_plan), EvidenceScholar(), store, index, prompt_store,
        verify_model=ScriptedVerifyModel(verdicts),
    ))
    return events[-1][1]["run_id"]


# --- a recorded rewrite run ----------------------------------------------------------

def test_load_run_on_the_rewrite_run(store, index, prompt_store):
    run_id = _run(store, index, prompt_store, ["tier1", "tier1"], ["not_found"])
    view = load_run(store, run_id)

    assert isinstance(view, RunView) and view.run_id == run_id and view.question == E2E_QUESTION
    assert not view.is_legacy and view.flow == "ask" and view.origin == "manual"
    assert [s.node for s in view.steps] == ["plan", "retrieve", "draft", "verify", "draft", "verify",
                                            "final_check"]
    assert view.status == view.effective_status == "answered"
    assert view.plan["search_terms"] == ["transformer attention"]
    assert view.retrieval["tool_calls"] == 6

    assert len(view.drafts) == 2
    assert view.drafts[0].verification["verification_passed"] is False
    assert view.drafts[1].verification["verification_passed"] is True
    assert view.drafts[1].feedback and not view.drafts[0].feedback
    assert view.draft == view.drafts[1].text

    assert len(view.claims) == 1 and view.claims[0]["verdict"] == "supported"
    assert view.verification["verification_passed"] is True
    assert view.final_check["passed"] is True and view.final_check["all_cited"] is True
    assert view.answer == view.draft == store.get_run(run_id)["answer"]
    assert view.answer_passage_ids == view.cited_ids
    assert view.review is None
    assert view.cost_usd == 0.0
    assert not hasattr(view, "post_text") and not hasattr(view, "posts")

    tier1 = next(p for p in view.passages if p.tier == 1)
    assert isinstance(tier1, PassageView)
    assert tier1.cited and tier1.kept and tier1.supports == 1
    assert not hasattr(tier1, "in_post")
    assert tier1.rank is not None and tier1.rrf_score > 0
    assert tier1.vector_rank is not None or tier1.bm25_rank is not None
    wiki = next(p for p in view.passages if p.source == "wikipedia")
    assert wiki.kept and not wiki.cited and wiki.supports == 0

    assert view.models == {"draft": "scripted-draft", "verify": "scripted-verify",
                           "final_check": "scripted-verify"}
    assert view.duration_s > 0 and view.time_to_draft_s >= 0
    assert view.step("draft", 1).attempt == 1 and view.step("draft").attempt == 2
    assert view.step("explain") is None
    assert view.kept_ids == [p.id for p in view.passages if p.kept]
    assert reason_category(view) is None


def test_passage_ranks_match_the_index_order(store, index, prompt_store):
    run_id = _run(store, index, prompt_store, ["tier1"], None)
    view = load_run(store, run_id)
    asked = view.retrieval["top_k"] + view.retrieval["textless_count"]
    hits = index.search(E2E_QUESTION, top_k=asked, run_id=run_id)
    ranked = [p for p in view.passages if p.rank is not None]
    assert [p.id for p in ranked] == [h["id"] for h in hits]
    assert [p.rank for p in ranked] == list(range(1, len(ranked) + 1))


def test_to_json_round_trips(store, index, prompt_store):
    run_id = _run(store, index, prompt_store, ["tier1"], None)
    data = load_run(store, run_id).to_json()
    assert json.loads(json.dumps(data)) == data
    assert data["run"]["id"] == run_id
    assert {p["id"] for p in data["passages"]} == {p["id"] for p in store.get_passages(run_id)}
    assert data["steps"][0]["node"] == "plan"
    assert data["answer"] and data["final_check"]["passed"] is True
    assert {"answer_passage_ids", "review", "cost_usd"} <= set(data)
    assert not {"post_check", "post_text", "posts"} & set(data)


def test_view_carries_the_newest_answer_review(store, index, prompt_store):
    run_id = _run(store, index, prompt_store, ["tier1"], None)
    store.add_answer_review(run_id, "wrong", note="first look")
    store.add_answer_review(run_id, "partly_correct", note="second look")
    review = load_run(store, run_id).review
    assert review["verdict"] == "partly_correct" and review["note"] == "second look"
    assert review["answer_text"] == store.get_run(run_id)["answer"]


def test_abstained_run_reason_is_unsupported_claims(store, index, prompt_store):
    run_id = _run(store, index, prompt_store, ["tier1", "tier1"], ["not_found", "not_found"])
    view = load_run(store, run_id)
    assert view.status == "abstained" and view.answer is None and view.answer_passage_ids == []
    assert view.final_check["skipped"] is True
    assert reason_category(view) == "unsupported_claims"
    tier1 = next(p for p in view.passages if p.tier == 1)
    assert tier1.cited and tier1.supports == 0


def test_final_check_failure_is_its_own_reason(store, index, prompt_store):
    judge = {"contradictions": [{"sentence": 1, "passage_id": "", "reason": "wrong"}], "coverage": [],
             "relevant": True, "relevance_score": 0.9}
    events = list(iter_pipeline(
        E2E_QUESTION, ScriptedDraftModel(["tier1"]), EvidenceScholar(), store, index, prompt_store,
        verify_model=ScriptedVerifyModel(final_check=judge),
    ))
    view = load_run(store, events[-1][1]["run_id"])
    assert view.status == "abstained" and view.answer is None
    assert view.final_check["passed"] is False and view.final_check["contradictions"][0]["sentence"] == 1
    assert reason_category(view) == "final_check_failed"


def test_learn_run_view(store, index, prompt_store):
    model = MockModel("learn-view")
    events = list(iter_pipeline("Explain attention", model, EvidenceScholar(), store, index, prompt_store,
                                verify_model=model, flow="learn", extra_state={"topic": "attention"}))
    view = load_run(store, events[-1][1]["run_id"])
    assert view.flow == "learn" and view.origin == "learn"
    assert view.explanation["explanation"]
    assert len(view.drafts) == 1 and view.draft == view.explanation["explanation"]
    assert view.drafts[0].verification is not None
    if view.status == "verified":
        assert view.effective_status == "verified" and reason_category(view) is None
        assert status_group("verified", "learn") == "explained"


# --- legacy runs and derived labels --------------------------------------------------

def test_legacy_run_reads_the_tables(store):
    rid = store.create_run("old question")
    pid = store.add_passage(rid, "openalex", 1, "Old paper", "Old text.")
    store.add_passage(rid, "openalex", 1, "No text paper", "")
    store.add_claim(rid, "Old claim.", json.dumps([pid]), "supported", "Old text.")
    store._conn.execute("INSERT INTO posts (id, run_id, text) VALUES ('post1', ?, 'Old post.')", (rid,))
    store._conn.commit()
    store.update_run_status(rid, "verified")

    view = load_run(store, rid)
    assert view.is_legacy and view.steps == [] and view.retrieval is None and view.plan is None
    assert view.effective_status == "legacy"
    assert view.claims == [{"claim": "Old claim.", "passage_ids": [pid], "verdict": "supported",
                            "span": "Old text.", "kind": "fact", "tier_status": "", "tier_note": ""}]
    assert [p.title for p in view.passages] == ["Old paper", "No text paper"]
    assert view.passages[0].cited and view.passages[0].supports == 1 and not view.passages[0].kept
    assert view.passages[1].textless
    assert view.answer is None and view.drafts == [] and view.draft is None
    assert [p["text"] for p in store.get_posts(rid)] == ["Old post."], "old posts stay readable"
    assert json.loads(json.dumps(view.to_json()))["is_legacy"] is True


@pytest.mark.parametrize("old_status", ["awaiting_approval", "not_publishable", "approved"])
def test_post_pipeline_runs_read_as_answered_with_their_draft(store, old_status):
    """Runs of the retired post pipeline keep their raw status; they show as
    answered and their answer is the (pruned) draft verify kept."""
    rid = store.create_run("q")
    keep = store.add_passage(rid, "openalex", 1, "Kept", "kept text")
    store.add_run_step(rid, seq=1, node="draft", attempt=1, started_at="t", finished_at="t", elapsed_s=0.1,
                       output={"draft": f"A [{keep}]. B.", "cited_passage_ids": [keep]})
    store.add_run_step(rid, seq=2, node="verify", attempt=1, started_at="t", finished_at="t", elapsed_s=0.1,
                       output={"verification_passed": True, "draft": f"A [{keep}].", "cited_passage_ids": [keep],
                               "claims": [{"claim": "A", "verdict": "supported", "passage_ids": [keep]}]})
    store.add_run_step(rid, seq=3, node="compose", attempt=1, started_at="t", finished_at="t", elapsed_s=0.1,
                       output={"post_text": "old post", "post_check": {"passed": True}})
    store.finish_run(rid, old_status)
    view = load_run(store, rid)
    assert view.status == old_status
    assert view.effective_status == "answered"
    assert view.answer == f"A [{keep}]." and view.answer_passage_ids == [keep]
    assert view.final_check is None
    assert reason_category(view) is None
    assert status_group(old_status) == "answered"
    assert [r["id"] for r in store.list_review_queue()] == ([rid] if old_status in ANSWERED_STATUSES else [])


def test_unknown_run_is_none(store):
    assert load_run(store, "nope") is None
    assert load_run(store, "") is None


def test_old_pending_run_is_interrupted(store):
    rid = store.create_run("q")
    later = datetime.now(timezone.utc) + timedelta(hours=2)
    assert load_run(store, rid).effective_status == "pending"
    view = load_run(store, rid, now=later)
    assert view.effective_status == "interrupted"
    assert reason_category(view) == "interrupted"
    assert reason_category(load_run(store, rid)) is None, "still running"


def test_status_group():
    assert status_group("answered") == "answered"
    assert status_group("awaiting_approval") == "answered"
    assert status_group("not_publishable") == "answered"
    assert set(STATUS_ALIASES) == {"awaiting_approval", "not_publishable", "approved"}
    assert set(STATUS_ALIASES.values()) == {"answered"}
    assert set(STATUS_GROUPS["answered"]) >= {"answered", *STATUS_ALIASES}
    assert "queued" not in STATUS_GROUPS and "answered_no_post" not in STATUS_GROUPS
    assert status_group("failed_model_unavailable") == "error"
    assert status_group("pending") == "in_progress"
    assert status_group("verified") == "legacy"
    assert status_group("verified", "learn") == "explained"
    assert status_group("drafted") == "legacy"


# --- reason_category on seeded runs ------------------------------------------------

def _seeded(store, status, reason=None, verify=None, retrieved=1, origin="manual"):
    rid = store.create_run("q", origin=origin)
    store.add_passage(rid, "openalex", 1, "P", "text")
    store.add_run_step(rid, seq=1, node="retrieve", attempt=1, started_at="t", finished_at="t",
                       elapsed_s=0.1, output={"retrieved_count": retrieved, "passage_ids": []})
    if verify is not None:
        store.add_run_step(rid, seq=2, node="verify", attempt=1, started_at="t", finished_at="t",
                           elapsed_s=0.1, output=verify)
    store.finish_run(rid, status, reason=reason)
    return load_run(store, rid)


PASSED = {"verification_passed": True, "claims": [{"claim": "c", "verdict": "supported", "tier_ok": True,
                                                   "tier_status": "ok", "passage_ids": []}],
          "verification_checks": {"citations_ok": True, "missing_ids": [], "relevant": True,
                                  "relevance_note": None, "all_tier_ok": True}}


@pytest.mark.parametrize("status, reason, verify, retrieved, expected", [
    ("halted", "Kill switch is on", None, 1, "halted"),
    ("halted", "run abandoned before it finished", None, 1, "interrupted"),
    ("failed", "interrupted: run abandoned after retrieve", None, 1, "interrupted"),
    ("failed_model_unavailable", "all models down", None, 1, "model_unavailable"),
    ("failed", "boom", None, 1, "exception"),
    ("abstained", "No evidence found for this question", {"abstain_reason": "x"}, 0, "no_passages"),
    ("abstained", NO_TIER_REASON, {"abstain_reason": NO_TIER_REASON, "claims": []}, 1, "no_tier_evidence"),
    ("failed_verification", "bad ids", {"claims": [], "verification_checks": {"citations_ok": False}}, 1,
     "invalid_citations"),
    ("abstained", "s", {"claims": [{"verdict": "supported", "tier_ok": False, "tier_status": "background_only"}],
                        "verification_checks": {"citations_ok": True, "relevant": True}}, 1, "tier_rule"),
    ("abstained", "s", {"claims": [{"verdict": "supported", "tier_ok": True}],
                        "verification_checks": {"citations_ok": True, "relevant": False}}, 1, "not_relevant"),
    ("abstained", "Final answer check failed: S1 is contradicted", PASSED, 1, "final_check_failed"),
    ("answered", None, PASSED, 1, None),
    ("not_publishable", "post failed", PASSED, 1, None),
    ("awaiting_approval", None, PASSED, 1, None),
])
def test_reason_category(store, status, reason, verify, retrieved, expected):
    view = _seeded(store, status, reason, verify, retrieved)
    assert reason_category(view) == expected
    assert expected is None or expected in REASON_CATEGORIES
    assert "post_check_failed" not in REASON_CATEGORIES


def test_pruned_answer_from_verify_is_the_final_draft(store):
    """Verify may answer with the verified claims only (after the rewrite):
    the reopened run shows that answer and its citations, not the second
    draft it was pruned from."""
    rid = store.create_run("q")
    keep = store.add_passage(rid, "openalex", 1, "Kept", "kept text")
    drop = store.add_passage(rid, "openalex", 1, "Dropped", "dropped text")

    def step(seq, node, attempt, output):
        store.add_run_step(rid, seq=seq, node=node, attempt=attempt, started_at="t", finished_at="t",
                           elapsed_s=0.1, output=output)

    step(1, "draft", 1, {"draft": f"A [{keep}]. B [{drop}].", "cited_passage_ids": [keep, drop]})
    step(2, "verify", 1, {"verification_passed": False, "claims": []})
    step(3, "draft", 2, {"draft": f"A2 [{keep}]. B2 [{drop}].", "cited_passage_ids": [keep, drop]})
    step(4, "verify", 2, {"verification_passed": True, "draft": f"A2 [{keep}].", "cited_passage_ids": [keep],
                          "claims": [{"claim": "A2", "verdict": "supported", "passage_ids": [keep]}]})
    step(5, "final_check", 1, {"final_check": {"passed": True}, "answer": f"A2 [{keep}].",
                               "answer_passage_ids": [keep]})
    store.finish_run(rid, "answered", answer=f"A2 [{keep}].", answer_passage_ids=[keep])

    view = load_run(store, rid)
    assert [d.text for d in view.drafts] == [f"A [{keep}]. B [{drop}].", f"A2 [{keep}]. B2 [{drop}]."]
    assert view.draft == view.answer == f"A2 [{keep}]."
    assert view.cited_ids == [keep]


def test_final_check_pruning_sets_the_cited_passages(store):
    """The final check may drop sentences: the answer's ids, not the
    draft's, mark the cited passages."""
    rid = store.create_run("q")
    keep = store.add_passage(rid, "openalex", 1, "Kept", "kept text")
    drop = store.add_passage(rid, "openalex", 1, "Dropped", "dropped text")
    store.add_run_step(rid, seq=1, node="draft", attempt=1, started_at="t", finished_at="t", elapsed_s=0.1,
                       output={"draft": f"A [{keep}]. B [{drop}].", "cited_passage_ids": [keep, drop]})
    store.add_run_step(rid, seq=2, node="final_check", attempt=1, started_at="t", finished_at="t",
                       elapsed_s=0.1, output={"final_check": {"passed": True, "pruned": ["B."]},
                                              "answer": f"A [{keep}].", "answer_passage_ids": [keep]})
    store.finish_run(rid, "answered", reason="Answered after removing 1 sentence(s)")
    view = load_run(store, rid)
    assert view.answer == f"A [{keep}]."
    assert view.cited_ids == [keep]


def test_reason_category_legacy_no_tier_from_status_reason(store):
    rid = store.create_run("q")
    store.add_passage(rid, "wikipedia", 0, "W", "text")
    store.finish_run(rid, "abstained", reason=NO_TIER_REASON)
    assert reason_category(load_run(store, rid)) == "no_tier_evidence"
