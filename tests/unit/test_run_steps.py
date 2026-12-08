"""run_steps: the per-node process record written while a run is in progress.

The real graph with the real nodes runs offline: scripted models and a
stub scholar (tests/unit/pipeline_stubs.py), temp store and index.
"""

from __future__ import annotations

import json

import pytest

from qa_agent import graph as graph_module
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.runview import load_run, reason_category
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import (
    ABANDONED_REASON,
    LEARN_NODE_ORDER,
    NODE_ORDER,
    StepRecorder,
    StepRunner,
    compact_update,
    iter_pipeline,
)
from qa_agent.models import MockModel
from qa_agent.prompts import PromptStore
from tests.unit.pipeline_stubs import (
    E2E_QUESTION,
    EvidenceScholar,
    ScriptedDraftModel,
    ScriptedVerifyModel,
)

REWRITE_NODES = ["plan", "retrieve", "draft", "verify", "draft", "verify", "final_check"]
# The abstract sentence no step record may carry (only the raw sample keeps
# a cut copy of the source record).
ABSTRACT_TAIL = "It needs no recurrence and no convolution"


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


def _events(store, index, prompt_store, draft_plan, verdicts, **kwargs):
    return list(iter_pipeline(
        E2E_QUESTION, ScriptedDraftModel(draft_plan), EvidenceScholar(), store, index, prompt_store,
        verify_model=ScriptedVerifyModel(verdicts), **kwargs,
    ))


def _rewrite_run(store, index, prompt_store) -> str:
    events = _events(store, index, prompt_store, ["tier1", "tier1"], ["not_found"])
    assert events[-1][2] == "answered"
    return events[-1][1]["run_id"]


# --- the rewrite scenario ---------------------------------------------------------

def test_rewrite_run_records_seven_steps_in_order(store, index, prompt_store):
    run_id = _rewrite_run(store, index, prompt_store)
    steps = store.get_run_steps(run_id)

    assert [s["node"] for s in steps] == REWRITE_NODES
    assert [s["seq"] for s in steps] == list(range(1, 8))
    assert [s["attempt"] for s in steps if s["node"] == "draft"] == [1, 2]
    assert [s["attempt"] for s in steps if s["node"] == "verify"] == [1, 2]
    assert all(s["status"] == "ok" and s["error"] is None for s in steps)
    assert all(s["elapsed_s"] >= 0 and s["started_at"] <= s["finished_at"] for s in steps)
    models = {s["node"]: s["model"] for s in steps}
    assert models["draft"] == "scripted-draft"
    # The plan runs on the check model, with verify and the final check.
    assert models["plan"] == models["verify"] == models["final_check"] == "scripted-verify"
    assert models["retrieve"] is None
    assert all(s["output"]["cost_usd"] == 0.0 for s in steps), "free models: every step costs 0"


def test_step_records_carry_each_node_output(store, index, prompt_store):
    run_id = _rewrite_run(store, index, prompt_store)
    steps = store.get_run_steps(run_id)
    by = {}
    for s in steps:
        by.setdefault(s["node"], []).append(s["output"])

    plan = by["plan"][0]
    assert plan["search_terms"] == ["transformer attention"] and plan["fallback"] is False

    retrieve = by["retrieve"][0]
    assert retrieve["tool_calls"] == 6
    assert len(retrieve["tool_errors"]) == 4
    assert retrieve["retrieved_count"] == 2
    ranked = retrieve["ranked"]
    assert ranked and all({"vector_rank", "bm25_rank", "rrf_score", "kept"} <= set(r) for r in ranked)
    assert [r["id"] for r in ranked if r["kept"]] == retrieve["passage_ids"]
    assert len(retrieve["passage_ids"]) <= retrieve["top_k"]

    first, second = by["draft"]
    assert first["feedback_applied"] is False and first["feedback"] == []
    assert second["feedback_applied"] is True and second["feedback"]
    assert second["rewrite_count"] == 1 and second["draft"] and second["chars"] == len(second["draft"])

    v1, v2 = by["verify"]
    assert v1["verification_passed"] is False and v2["verification_passed"] is True
    for claim in v2["claims"]:
        assert {"claim", "passage_ids", "kind", "verdict", "span", "tier_status", "tier_ok", "tier_note"} <= set(claim)
    assert v2["claim_count"] == 1 and v2["supported_count"] == 1
    assert v2["verification_checks"] == {"citations_ok": True, "missing_ids": [], "relevant": True,
                                         "relevance_note": None, "all_tier_ok": True,
                                         "support_path": "batched", "pruned": False}
    assert v2["verified_text"] == second["draft"]

    final = by["final_check"][0]
    assert final["final_check"]["passed"] is True
    assert final["final_check"]["all_cited"] is True
    assert final["answer"] == second["draft"] and final["chars"] == len(final["answer"])
    assert final["answer_passage_ids"] == second["cited_passage_ids"]
    assert final["abstain"] is False and final["abstain_reason"] == ""


def test_step_records_hold_no_passage_text(store, index, prompt_store):
    run_id = _rewrite_run(store, index, prompt_store)
    for step in store.get_run_steps(run_id):
        output = dict(step["output"])
        samples = output.pop("raw_samples", {})
        assert ABSTRACT_TAIL not in json.dumps(output), step["node"]
        assert "passages" not in output
        for sample in samples.values():
            assert all(len(v) <= 300 for v in sample["raw"].values() if isinstance(v, str))


def test_rewrite_run_row_and_claims_table(store, index, prompt_store):
    run_id = _rewrite_run(store, index, prompt_store)
    run = store.get_run(run_id)
    assert run["finished_at"] and run["draft_at"] and run["duration_s"] > 0
    assert run["tool_error_count"] == 4
    claims = store.get_claims(run_id)
    assert len(claims) == 1
    assert claims[0]["kind"] == "fact"
    assert claims[0]["tier_status"] and "tier_note" in claims[0]


def test_iter_pipeline_node_elapsed_is_the_recorded_step_time(store, index, prompt_store):
    events = _events(store, index, prompt_store, ["tier1"], None)
    run_id = events[-1][1]["run_id"]
    recorded = [s["elapsed_s"] for s in store.get_run_steps(run_id)]
    streamed = [e[3] for e in events if e[0] == "node"]
    assert streamed == pytest.approx(recorded)


def test_second_failure_abstains_with_seven_steps_and_no_answer(store, index, prompt_store):
    events = _events(store, index, prompt_store, ["tier1", "tier1"], ["not_found", "not_found"])
    run_id = events[-1][1]["run_id"]
    steps = store.get_run_steps(run_id)
    assert [s["node"] for s in steps] == REWRITE_NODES
    assert store.get_run(run_id)["status"] == "abstained"
    final = steps[-1]
    assert final["output"]["final_check"]["skipped"] is True and final["output"]["answer"] == ""
    assert final["output"]["abstain"] is True
    assert final["model"] is None, "a skipped final check called no model"
    assert store.get_run(run_id)["answer"] is None


# --- failures, kill switch, abandonment -------------------------------------------

def test_failing_node_writes_an_error_row_and_fails_the_run(monkeypatch, store, index, prompt_store):
    def broken_draft(state, model, prompt_store):
        raise RuntimeError("draft model exploded")

    monkeypatch.setattr(graph_module, "draft_node", broken_draft)
    with pytest.raises(RuntimeError):
        _events(store, index, prompt_store, ["tier1"], None)
    run = store.list_runs()[0]
    steps = store.get_run_steps(run["id"])
    assert [s["node"] for s in steps] == ["plan", "retrieve", "draft"]
    assert steps[-1]["status"] == "error"
    assert steps[-1]["error"] == "draft model exploded"
    assert steps[-1]["output"] == {"cost_usd": 0.0}
    assert run["status"] == "failed"


def test_kill_switch_run_has_zero_steps(store, index, prompt_store):
    store.set_control("kill_switch", "1")
    events = _events(store, index, prompt_store, ["tier1"], None)
    run_id = events[-1][1]["run_id"]
    assert events[-1][2] == "halted"
    assert store.get_run_steps(run_id) == []
    assert store.get_run(run_id)["status"] == "halted"


def test_kill_switch_from_env_or_store(monkeypatch, store, index, prompt_store):
    monkeypatch.setenv("KILL_SWITCH", "1")
    store.set_control("kill_switch", "0")
    events = _events(store, index, prompt_store, ["tier1"], None)
    assert events[-1][2] == "halted", "env on wins over a store control that is off"


def test_abandoned_generator_keeps_the_finished_steps(store, index, prompt_store):
    gen = iter_pipeline(E2E_QUESTION, ScriptedDraftModel(["tier1"]), EvidenceScholar(), store, index,
                        prompt_store, verify_model=ScriptedVerifyModel())
    assert next(gen)[1] == "plan"
    assert next(gen)[1] == "retrieve"
    gen.close()
    run = store.list_runs()[0]
    assert run["status"] == "failed", "an abandoned run is an error, not a kill-switch halt"
    assert run["status_reason"] == f"{ABANDONED_REASON} after retrieve"
    assert run["status_reason"].startswith("interrupted")
    assert run["finished_at"]
    assert [s["node"] for s in store.get_run_steps(run["id"])] == ["plan", "retrieve"]
    assert reason_category(load_run(store, run["id"])) == "interrupted"


def test_run_duration_covers_the_time_to_draft(monkeypatch, store, index, prompt_store):
    """duration_s and time to draft are measured from the same start: a
    slow create_run (the commit) must not make time to draft exceed the
    run's duration."""
    import time as _time

    real_create = store.create_run

    def slow_create(*args, **kwargs):
        run_id = real_create(*args, **kwargs)
        _time.sleep(0.3)
        return run_id

    monkeypatch.setattr(store, "create_run", slow_create)
    run_id = _rewrite_run(store, index, prompt_store)
    view = load_run(store, run_id)
    assert view.time_to_draft_s is not None and view.duration_s is not None
    assert view.duration_s >= view.time_to_draft_s >= 0.3


# --- step mode ------------------------------------------------------------------------

def test_step_runner_records_every_stepped_node(store, index, prompt_store):
    runner = StepRunner(E2E_QUESTION, ScriptedDraftModel(["tier1"]), EvidenceScholar(), store, index,
                        prompt_store, verify_model=ScriptedVerifyModel())
    runner.start()
    while runner.next_node() is not None:
        runner.next()
    steps = store.get_run_steps(runner.run_id)
    assert [s["node"] for s in steps] == list(NODE_ORDER)
    assert [e[2] for e in runner.events] == pytest.approx([s["elapsed_s"] for s in steps])
    assert runner.status == "answered"


# --- learn flow ---------------------------------------------------------------------

def test_learn_flow_runs_plan_retrieve_explain_verify(store, index, prompt_store):
    model = MockModel("learn-test")
    events = list(iter_pipeline(
        "Explain attention in transformers", model, EvidenceScholar(), store, index, prompt_store,
        verify_model=model, flow="learn",
        extra_state={"topic": "attention", "level": 2, "run_id": "ignored", "question": "ignored"},
    ))
    names = [e[1] for e in events if e[0] == "node"]
    assert names == list(LEARN_NODE_ORDER)
    kind, state, status = events[-1]
    assert kind == "final"
    assert status in ("verified", "failed_verification", "abstained")
    assert state["question"] == "Explain attention in transformers"
    assert state["run_id"] != "ignored"
    run = store.get_run(state["run_id"])
    assert run["origin"] == "learn" and run["status"] == status
    assert run["draft_at"] and run["finished_at"]
    assert run["answer"] is None, "a Learn run stores no answer"

    steps = store.get_run_steps(state["run_id"])
    assert [s["node"] for s in steps] == list(LEARN_NODE_ORDER)
    explain = steps[2]["output"]
    assert explain["explanation"] and explain["level"] == 2 and explain["topic"] == "attention"
    assert isinstance(explain["study_path"], list)
    verify = steps[3]["output"]
    assert verify["verification_passed"] == (status == "verified")
    assert state["explanation"] == explain["explanation"]


def test_learn_flow_rejects_an_unknown_flow(store, index, prompt_store):
    with pytest.raises(ValueError):
        list(iter_pipeline("q", MockModel("m"), EvidenceScholar(), store, index, prompt_store, flow="teach"))
    assert store.list_runs() == []


# --- recorder and compact_update units -------------------------------------------------

def test_step_recorder_survives_a_store_without_steps():
    class NoSteps:
        pass

    rec = StepRecorder(NoSteps(), "r1", MockModel("d"), MockModel("v"))
    wrapped = rec.wrap("plan", lambda state: {"search_terms": ["x"], "plan": {}})
    assert wrapped({"question": "q"}) == {"search_terms": ["x"], "plan": {}}
    assert rec.seq == 1 and rec.counts == {"plan": 1} and rec.last[0] == "plan"


def test_compact_update_verify_keeps_a_pruned_answer():
    """After the rewrite verify may answer with the verified claims only: it
    returns a new draft and its citations, which the record must keep (the
    final check gets that pruned answer)."""
    out = compact_update("verify", {
        "claims": [], "verification_passed": True, "draft": "Pruned answer [p1].",
        "cited_passage_ids": ["p1"],
    }, {"rewrite_count": 1})
    assert out["draft"] == "Pruned answer [p1]." and out["cited_passage_ids"] == ["p1"]
    plain = compact_update("verify", {"claims": [], "verification_passed": False}, {})
    assert "draft" not in plain and "cited_passage_ids" not in plain


def test_compact_update_strips_passage_texts_and_keeps_unknown_nodes_small():
    update = {"passages": [{"id": "p1", "text": "long text"}],
              "retrieval_stats": {"ranked": [{"id": "p1", "rank": 1, "text": "should go"}]}}
    out = compact_update("retrieve", update, {"question": "q"})
    assert out["passage_ids"] == ["p1"]
    assert "text" not in out["ranked"][0]
    other = compact_update("custom", {"passages": [{"id": "p"}], "note": "kept"}, {})
    assert other == {"note": "kept"}
    plan = compact_update("plan", {"search_terms": ["q"], "plan": {}}, {"question": "q"})
    assert plan["fallback"] is True


def test_replay_mock_run_is_recorded_for_page_tests(store, index, prompt_store):
    from tests.unit.pipeline_stubs import record_replay_run

    run_id = record_replay_run(store, index, prompt_store)
    run = store.get_run(run_id)
    assert run["status"] == "answered", run["status_reason"]
    assert run["answer"]
    nodes = [s["node"] for s in store.get_run_steps(run_id)]
    assert nodes[:3] == ["plan", "retrieve", "draft"] and nodes[-2:] == ["verify", "final_check"]
    retrieve = store.get_run_steps(run_id, node="retrieve")[0]["output"]
    assert retrieve["retrieved_count"] > 0 and retrieve["ranked"]


def test_final_check_step_records_the_verify_model_unless_skipped():
    """The final check runs on the verify model; a skipped one called none."""

    class Steps:
        def __init__(self):
            self.rows = []

        def add_run_step(self, run_id, **kwargs):
            self.rows.append(kwargs)

    steps = Steps()
    rec = StepRecorder(steps, "r1", MockModel("mock-draft"), MockModel("mock-verify"))
    ran = rec.wrap("final_check", lambda s: {"final_check": {"passed": True, "skipped": False},
                                             "answer": "A [p1].", "answer_passage_ids": ["p1"]})
    ran({"question": "q"})
    skipped = rec.wrap("final_check", lambda s: {"final_check": {"passed": False, "skipped": True},
                                                 "answer": "", "answer_passage_ids": []})
    skipped({"question": "q", "abstain": True, "abstain_reason": "no evidence"})
    first, second = steps.rows
    assert first["model"] == "mock-verify"
    assert first["output"]["answer"] == "A [p1]." and first["output"]["cost_usd"] == 0.0
    assert second["model"] is None
    assert second["output"]["abstain"] is True and second["output"]["abstain_reason"] == "no evidence"


def test_compact_update_final_check_cuts_recheck_spans():
    long_span = "x" * 900
    out = compact_update("final_check", {
        "final_check": {"passed": True, "recheck": {"passed": True, "claims": [
            {"claim": "c", "span": long_span, "passage_ids": ["p1"]}]}},
        "answer": "A [p1].", "answer_passage_ids": ["p1"],
    }, {})
    assert len(out["final_check"]["recheck"]["claims"][0]["span"]) == 300
    assert out["answer_passage_ids"] == ["p1"] and out["abstain"] is False
