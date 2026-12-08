"""Tests for the pipeline graph: routing after verify, the kill switch,
final status mapping, failure handling, the streaming iter_pipeline event
protocol and the StepRunner.

Everything runs offline: nodes are replaced by scripted stubs, or
build_graph is replaced by a tiny fake app whose stream yields a crafted
state. No cassette, no network, no real model.
"""

from __future__ import annotations

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from qa_agent import graph as graph_module
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import (
    NODE_ORDER,
    PipelineState,
    FINAL_STATUSES,
    StepRunner,
    build_graph,
    iter_pipeline,
    kill_switch_on,
    route_after_verify,
    run_pipeline,
)
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import MockModel, ModelUnavailableError
from qa_agent.prompts import DRAFT_PROMPT_V1, PromptStore
from tests.unit.pipeline_stubs import (
    E2E_QUESTION,
    EvidenceScholar,
    PruningVerifyModel,
    ScriptedDraftModel,
    ScriptedVerifyModel,
)


# --- fixtures ---------------------------------------------------------------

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
    """Tests must not depend on whatever the developer has in .env."""
    for name in ("KILL_SWITCH", "SOURCES_DISABLED"):
        monkeypatch.delenv(name, raising=False)


class CountingModel(MockModel):
    """MockModel that counts generate() calls and records system prompts."""

    def __init__(self, name: str = "counting"):
        super().__init__(name)
        self.calls = 0
        self.systems: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        self.systems.append(system)
        return super().generate(system, user)


class StubScholar:
    """Duck-typed scholar: exposes mode and refuses every call."""

    def __init__(self, mode: str | None = "replay"):
        if mode is not None:
            self.mode = mode
        self.calls = 0

    async def call_tool(self, name: str, arguments: dict):
        self.calls += 1
        raise FileNotFoundError(f"no cassette for {name}")


class FakeApp:
    """Stands in for the compiled graph: stream yields one crafted update."""

    def __init__(self, result: dict | None = None, error: Exception | None = None):
        self._result = result or {}
        self._error = error
        self.invoked_with: dict | None = None

    def stream(self, state: dict, config=None, *, stream_mode="updates"):
        self.invoked_with = dict(state)
        if self._error is not None:
            raise self._error
        yield {"fake": dict(self._result)}

    def invoke(self, state: dict) -> dict:
        merged = dict(state)
        for chunk in self.stream(state):
            for update in chunk.values():
                merged.update(update)
        return merged


def _fake_graph(monkeypatch, result: dict | None = None, error: Exception | None = None) -> FakeApp:
    app = FakeApp(result, error)
    monkeypatch.setattr(graph_module, "build_graph", lambda *a, **k: app)
    return app


def _run(store, index, prompt_store, scholar=None, model=None, **kwargs):
    model = model or MockModel("graph-test")
    return run_pipeline(
        question="what does attention do in a transformer",
        draft_model=model,
        scholar=scholar if scholar is not None else StubScholar("replay"),
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=model,
        **kwargs,
    )


def _events(store, index, prompt_store, scholar=None, model=None, **kwargs):
    model = model or MockModel("graph-test")
    return list(iter_pipeline(
        question="what does attention do in a transformer",
        draft_model=model,
        scholar=scholar if scholar is not None else StubScholar("replay"),
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=model,
        **kwargs,
    ))


TIER1 = {"id": "p1", "source": "openalex", "tier": 1, "title": "Paper", "text": "text"}
WIKI = {"id": "w1", "source": "wikipedia", "tier": 0, "title": "Wiki", "text": "text"}
FEEDBACK = [{"claim": "Claim one.", "reason": "not supported by the cited passage"}]


# --- PipelineState ------------------------------------------------------------

def test_pipeline_state_declares_every_fixed_key():
    """LangGraph drops any key a node returns that is not declared here."""
    expected = {
        "question", "run_id", "mode", "plan", "search_terms", "passages", "cited_passage_ids",
        "draft", "claims", "faithfulness", "relevance_score", "verification_passed",
        "verification_feedback", "verification_summary", "rewrite_count", "abstain",
        "abstain_reason", "final_check", "answer", "answer_passage_ids", "verified_text",
        "tool_errors", "retrieval_stats",
    }
    assert expected <= set(PipelineState.__annotations__)
    retired = {"post_text", "post_id", "post_check", "approval_status"}
    assert not retired & set(PipelineState.__annotations__)


def test_final_statuses_are_the_answer_pipeline_ones():
    assert "answered" in FINAL_STATUSES
    assert not {"awaiting_approval", "not_publishable", "approved"} & set(FINAL_STATUSES)
    assert not hasattr(graph_module, "publish_target")
    assert not hasattr(graph_module, "daily_post_cap")


def test_retrieval_stats_reach_the_stream_and_the_step_state(store, index, prompt_store):
    """retrieve_node returns retrieval_stats for the RAG/Test pages; an
    undeclared key would be dropped by LangGraph."""
    events = list(iter_pipeline(
        E2E_QUESTION, ScriptedDraftModel(["tier1"]), EvidenceScholar(), store, index, prompt_store,
        verify_model=ScriptedVerifyModel(),
    ))
    retrieve_update = next(e[2] for e in events if e[0] == "node" and e[1] == "retrieve")
    assert "retrieval_stats" in retrieve_update
    assert "retrieval_stats" in events[-1][1]


def test_node_order_is_the_plan_pipeline():
    assert NODE_ORDER == ("plan", "retrieve", "draft", "verify", "final_check")


# --- route_after_verify -------------------------------------------------------

def test_route_passed_goes_to_final_check():
    state = {"verification_passed": True, "rewrite_count": 0,
             "verification_feedback": FEEDBACK, "passages": [TIER1]}
    assert route_after_verify(state) == "final_check"


def test_route_first_failure_with_tier1_evidence_goes_to_draft():
    state = {"verification_passed": False, "rewrite_count": 0,
             "verification_feedback": FEEDBACK, "passages": [WIKI, TIER1]}
    assert route_after_verify(state) == "draft"


def test_route_first_failure_with_tier2_evidence_goes_to_draft():
    tier2 = dict(TIER1, id="f1", source="google_factcheck", tier=2)
    state = {"verification_passed": False, "verification_feedback": FEEDBACK, "passages": [tier2]}
    assert route_after_verify(state) == "draft"


def test_route_second_failure_goes_to_final_check():
    state = {"verification_passed": False, "rewrite_count": 1,
             "verification_feedback": FEEDBACK, "passages": [TIER1]}
    assert route_after_verify(state) == "final_check"


def test_route_failure_without_feedback_goes_to_final_check():
    state = {"verification_passed": False, "rewrite_count": 0,
             "verification_feedback": [], "passages": [TIER1]}
    assert route_after_verify(state) == "final_check"


def test_route_failure_with_only_background_evidence_goes_to_final_check():
    state = {"verification_passed": False, "rewrite_count": 0,
             "verification_feedback": FEEDBACK, "passages": [WIKI]}
    assert route_after_verify(state) == "final_check"


def test_route_pruned_first_attempt_goes_to_final_check_without_a_rewrite():
    """verify prunes a failing first attempt itself; a kept answer comes back
    passed, so the graph never drafts again."""
    state = {"verification_passed": True, "rewrite_count": 0, "verification_feedback": [],
             "verification_checks": {"pruned": True}, "passages": [TIER1]}
    assert route_after_verify(state) == "final_check"


def test_route_failure_with_no_passages_goes_to_final_check():
    state = {"verification_passed": False, "verification_feedback": FEEDBACK}
    assert route_after_verify(state) == "final_check"


# --- build_graph wiring --------------------------------------------------------

def _stub_nodes(monkeypatch, verify_outcomes: list[dict], calls: dict, plan_error=None, retrieve_error=None):
    """Replace every node with a scripted stub and record the calls."""

    def plan(state, model, prompt_store):
        calls["plan"] = calls.get("plan", 0) + 1
        calls["plan_model"] = model
        calls["prompt_store"] = prompt_store
        if plan_error is not None:
            raise plan_error
        return {"search_terms": ["attention"], "plan": {"concepts": []}}

    def retrieve(state, scholar, store, index):
        calls["retrieve"] = calls.get("retrieve", 0) + 1
        if retrieve_error is not None:
            raise retrieve_error
        return {"passages": [TIER1], "tool_errors": [{"tool": "search_arxiv", "args": {}, "error": "x"}]}

    def draft(state, model, prompt_store):
        calls["draft"] = calls.get("draft", 0) + 1
        calls.setdefault("draft_feedback", []).append(state.get("verification_feedback"))
        calls.setdefault("draft_prompt_versions", []).append(prompt_store.get_active("draft").version)
        n = (state.get("rewrite_count") or 0) + (1 if state.get("verification_feedback") else 0)
        return {"draft": f"Draft {calls['draft']} [p1].", "cited_passage_ids": ["p1"],
                "rewrite_count": n}

    def verify(state, verify_model, store, prompt_store):
        calls["verify"] = calls.get("verify", 0) + 1
        return dict(verify_outcomes.pop(0))

    def final_check(state, verify_model, store, prompt_store):
        calls["final_check"] = calls.get("final_check", 0) + 1
        calls["final_check_model"] = verify_model
        if not state.get("verification_passed") or state.get("abstain"):
            return {"final_check": {"passed": False, "skipped": True, "reason": "skipped"},
                    "answer": "", "answer_passage_ids": []}
        return {"final_check": {"passed": True, "skipped": False, "reason": "", "completeness": 1.0},
                "answer": state.get("draft") or "", "answer_passage_ids": ["p1"]}

    monkeypatch.setattr(graph_module, "plan_node", plan)
    monkeypatch.setattr(graph_module, "retrieve_node", retrieve)
    monkeypatch.setattr(graph_module, "draft_node", draft)
    monkeypatch.setattr(graph_module, "verify_node", verify)
    monkeypatch.setattr(graph_module, "final_check_node", final_check)


PASS = {"claims": [], "faithfulness": 1.0, "relevance_score": 0.9, "verification_passed": True,
        "verification_feedback": [], "verification_summary": "Verification passed: 1/1 claims supported",
        "abstain": False, "abstain_reason": ""}
FAIL = {"claims": [], "faithfulness": 0.0, "relevance_score": 0.9, "verification_passed": False,
        "verification_feedback": FEEDBACK, "verification_summary": "Verification failed: 0/1 claims supported",
        "abstain": False, "abstain_reason": ""}


def test_graph_runs_the_single_rewrite_then_the_final_check(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(FAIL), dict(PASS)], calls)
    draft_model = MockModel("draft")
    verify_model = MockModel("verify")
    app = build_graph(draft_model, verify_model, StubScholar(), store, index, prompt_store)

    run_id = store.create_run("q")
    result = app.invoke({"question": "q", "run_id": run_id, "mode": "replay"})

    assert calls["draft"] == 2
    assert calls["verify"] == 2
    assert calls["final_check"] == 1
    assert calls["draft_feedback"][1] == FEEDBACK, "rewrite must see the feedback"
    assert result["rewrite_count"] == 1
    assert result["verification_passed"] is True
    assert result["final_check"]["passed"] is True
    assert result["answer"] == "Draft 2 [p1]."
    assert result["answer_passage_ids"] == ["p1"]
    assert result["plan"] == {"concepts": []}, "plan must survive in the state"


def test_graph_rewrites_only_once(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(FAIL), dict(FAIL)], calls)
    app = build_graph(MockModel("d"), MockModel("v"), StubScholar(), store, index, prompt_store)

    result = app.invoke({"question": "q", "run_id": store.create_run("q"), "mode": "replay"})

    assert calls["draft"] == 2
    assert calls["verify"] == 2
    assert calls["final_check"] == 1
    assert result["answer"] == ""
    assert result["final_check"]["skipped"] is True


def test_graph_passes_verify_model_to_final_check(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    verify_model = MockModel("verify")
    app = build_graph(MockModel("draft"), verify_model, StubScholar(), store, index, prompt_store)

    app.invoke({"question": "q", "run_id": store.create_run("q")})

    assert calls["draft"] == 1
    assert calls["final_check_model"] is verify_model


def test_graph_plans_on_the_verify_model_and_drafts_on_the_draft_model(monkeypatch, store, index,
                                                                       prompt_store):
    """The writer (Opus) only drafts; the plan is a check-model call."""
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    seen: dict = {}
    real_draft = graph_module.draft_node

    def draft(state, model, ps):
        seen["draft_model"] = model
        return real_draft(state, model, ps)

    monkeypatch.setattr(graph_module, "draft_node", draft)
    draft_model, verify_model = MockModel("draft"), MockModel("verify")
    app = build_graph(draft_model, verify_model, StubScholar(), store, index, prompt_store)
    app.invoke({"question": "q", "run_id": store.create_run("q")})
    assert calls["plan_model"] is verify_model
    assert seen["draft_model"] is draft_model
    assert calls["final_check_model"] is verify_model


def test_learn_flow_plans_on_the_verify_model(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    monkeypatch.setattr(graph_module, "explain_step_node",
                        lambda state, model, st, ps: {"draft": "x [p1].", "cited_passage_ids": ["p1"],
                                                      "rewrite_count": 1})
    verify_model = MockModel("verify")
    app = build_graph(MockModel("draft"), verify_model, StubScholar(), store, index, prompt_store,
                      flow="learn")
    app.invoke({"question": "q", "run_id": store.create_run("q")})
    assert calls["plan_model"] is verify_model


def test_step_records_name_the_verify_model_for_plan(store):
    from qa_agent.graph import StepRecorder

    rec = StepRecorder(store, "r", MockModel("writer"), MockModel("checker"))
    assert rec.model_for("plan") == "checker"
    assert rec.model_for("draft") == "writer"
    assert rec.model_for("verify") == rec.model_for("final_check") == "checker"


def test_build_graph_accepts_checkpointer_and_interrupt_before(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    app = build_graph(MockModel("d"), MockModel("v"), StubScholar(), store, index, prompt_store,
                      checkpointer=InMemorySaver(), interrupt_before=NODE_ORDER)
    cfg = {"configurable": {"thread_id": "t1"}}
    chunks = list(app.stream({"question": "q", "run_id": store.create_run("q")}, cfg, stream_mode="updates"))
    assert chunks == [{"__interrupt__": ()}]
    assert app.get_state(cfg).next == ("plan",)
    assert calls.get("plan", 0) == 0


# --- run_pipeline: kill switch ---------------------------------------------------

def test_kill_switch_halts_before_any_model_call(monkeypatch, store, index, prompt_store):
    monkeypatch.setenv("KILL_SWITCH", "1")
    model = CountingModel()
    scholar = StubScholar("replay")
    graph_built = []
    monkeypatch.setattr(graph_module, "build_graph",
                        lambda *a, **k: graph_built.append(1) or FakeApp())

    result = _run(store, index, prompt_store, scholar=scholar, model=model)

    assert model.calls == 0
    assert scholar.calls == 0
    assert graph_built == [], "the graph must not even be built"
    assert result["abstain"] is True
    assert result["abstain_reason"] == "Kill switch is on"
    run = store.get_run(result["run_id"])
    assert run["status"] == "halted"
    assert run["status_reason"] == "Kill switch is on"
    assert run["mode"] == "replay"
    assert run["finished_at"]


def test_kill_switch_store_control_halts_with_zero_model_calls(monkeypatch, store, index, prompt_store):
    store.set_control("kill_switch", True)
    model = CountingModel()
    scholar = StubScholar("replay")
    graph_built = []
    monkeypatch.setattr(graph_module, "build_graph",
                        lambda *a, **k: graph_built.append(1) or FakeApp())

    events = _events(store, index, prompt_store, scholar=scholar, model=model)

    assert len(events) == 1
    kind, state, status = events[0]
    assert (kind, status) == ("final", "halted")
    assert state["abstain_reason"] == "Kill switch is on"
    assert model.calls == 0 and scholar.calls == 0 and graph_built == []
    assert store.get_run(state["run_id"])["status"] == "halted"


def test_kill_switch_store_control_off_does_not_override_env(monkeypatch, store, index, prompt_store):
    store.set_control("kill_switch", False)
    monkeypatch.setenv("KILL_SWITCH", "1")
    assert kill_switch_on(store) is True


def test_kill_switch_helper_with_a_plain_store(monkeypatch, store):
    assert kill_switch_on(store) is False
    store.set_control("kill_switch", "1")
    assert kill_switch_on(store) is True
    assert kill_switch_on(object()) is False, "a store without controls falls back to env"


def test_kill_switch_off_runs_the_graph(monkeypatch, store, index, prompt_store):
    monkeypatch.setenv("KILL_SWITCH", "0")
    app = _fake_graph(monkeypatch, {"abstain": True, "abstain_reason": "No evidence found"})
    _run(store, index, prompt_store)
    assert app.invoked_with is not None


# --- run_pipeline: mode -----------------------------------------------------------

def test_mode_defaults_to_scholar_mode(monkeypatch, store, index, prompt_store):
    app = _fake_graph(monkeypatch, {"abstain": True, "abstain_reason": "x"})
    result = _run(store, index, prompt_store, scholar=StubScholar("replay"))
    assert store.get_run(result["run_id"])["mode"] == "replay"
    assert app.invoked_with["mode"] == "replay"
    assert result["mode"] == "replay"


def test_mode_defaults_to_live_when_scholar_has_no_mode(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {"abstain": True, "abstain_reason": "x"})
    result = _run(store, index, prompt_store, scholar=StubScholar(mode=None))
    assert store.get_run(result["run_id"])["mode"] == "live"


def test_mode_argument_is_recorded(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {"abstain": True, "abstain_reason": "x"})
    result = _run(store, index, prompt_store, mode="step")
    assert store.get_run(result["run_id"])["mode"] == "step"


def test_run_pipeline_records_origin_dataset_and_eval_run(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {"abstain": True, "abstain_reason": "x"})
    result = _run(store, index, prompt_store, origin="eval", dataset_version="ds1", eval_run_id="e1")
    run = store.get_run(result["run_id"])
    assert run["origin"] == "eval"
    assert run["dataset_version"] == "ds1"
    assert run["eval_run_id"] == "e1"
    assert store.list_eval_runs()[0]["eval_run_id"] == "e1"


# --- run_pipeline: final status mapping ------------------------------------------

def test_status_abstained(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {
        "verification_passed": False, "abstain": True,
        "abstain_reason": "No evidence found for this question",
        "final_check": {"passed": False, "skipped": True, "reason": "skipped"},
    })
    result = _run(store, index, prompt_store)
    run = store.get_run(result["run_id"])
    assert run["status"] == "abstained"
    assert run["status_reason"] == "No evidence found for this question"


def test_status_answered_stores_the_answer(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {
        "verification_passed": True, "abstain": False,
        "final_check": {"passed": True, "skipped": False, "reason": ""},
        "answer": "Attention weighs tokens [p1].", "answer_passage_ids": ["p1"],
    })
    result = _run(store, index, prompt_store)
    run = store.get_run(result["run_id"])
    assert run["status"] == "answered"
    assert run["status_reason"] is None
    assert run["answer"] == "Attention weighs tokens [p1]."
    assert json.loads(run["answer_passage_ids"]) == ["p1"]
    assert run["cost_usd"] == 0.0, "only free (mock) models ran: measured, nothing spent"


def test_status_answered_after_pruning_keeps_the_reason(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {
        "verification_passed": True, "abstain": False,
        "final_check": {"passed": True, "reason": "Answered after removing 1 sentence(s)"},
        "answer": "A [p1].", "answer_passage_ids": ["p1"],
    })
    run = store.get_run(_run(store, index, prompt_store)["run_id"])
    assert run["status"] == "answered"
    assert run["status_reason"] == "Answered after removing 1 sentence(s)"


def test_status_abstained_when_the_final_check_fails(monkeypatch, store, index, prompt_store):
    reason = "Final answer check failed: S2 is contradicted by [p1]: wrong year"
    _fake_graph(monkeypatch, {
        "verification_passed": True, "abstain": True, "abstain_reason": reason,
        "final_check": {"passed": False, "reason": "S2 is contradicted by [p1]: wrong year"},
        "answer": "", "answer_passage_ids": [],
    })
    run = store.get_run(_run(store, index, prompt_store)["run_id"])
    assert run["status"] == "abstained"
    assert run["status_reason"] == reason
    assert run["answer"] is None and run["answer_passage_ids"] is None


def test_status_failed_verification(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, {
        "verification_passed": False, "abstain": False,
        "final_check": {"passed": False, "skipped": True, "reason": "skipped"},
        "answer": "", "rewrite_count": 1,
        "verification_summary": "Verification failed: 1/3 claims supported, 2 failed tier rules",
    })
    result = _run(store, index, prompt_store)
    run = store.get_run(result["run_id"])
    assert run["status"] == "failed_verification"
    assert run["status_reason"] == "Verification failed: 1/3 claims supported, 2 failed tier rules"


# --- run_pipeline: failures -------------------------------------------------------

def test_generic_exception_marks_run_failed_and_reraises(monkeypatch, store, index, prompt_store):
    _fake_graph(monkeypatch, error=ValueError("boom " + "x" * 600))
    with pytest.raises(ValueError):
        _run(store, index, prompt_store)
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["status"] == "failed"
    assert runs[0]["status_reason"].startswith("boom ")
    assert len(runs[0]["status_reason"]) == 500
    assert runs[0]["finished_at"]


def test_model_unavailable_keeps_its_status(monkeypatch, store, index, prompt_store):
    err = ModelUnavailableError([("gemini", RuntimeError("503 UNAVAILABLE"))])
    _fake_graph(monkeypatch, error=err)
    with pytest.raises(ModelUnavailableError):
        _run(store, index, prompt_store)
    run = store.list_runs()[0]
    assert run["status"] == "failed_model_unavailable"
    assert run["status_reason"]


@pytest.mark.parametrize("protected", ["halted", "failed", "failed_model_unavailable"])
def test_status_mapping_keeps_a_status_protected_mid_run(monkeypatch, store, index, prompt_store, protected):
    """An operator halting the run while the graph runs wins over the mapping."""

    class HaltingApp(FakeApp):
        def stream(self, state, config=None, *, stream_mode="updates"):
            store.update_run_status(state["run_id"], protected, reason="operator stop")
            yield from super().stream(state, config, stream_mode=stream_mode)

    app = HaltingApp({"verification_passed": False, "abstain": True, "abstain_reason": "x",
                      "final_check": {"passed": False, "skipped": True}})
    monkeypatch.setattr(graph_module, "build_graph", lambda *a, **k: app)
    result = _run(store, index, prompt_store)
    run = store.get_run(result["run_id"])
    assert run["status"] == protected
    assert run["status_reason"] == "operator stop"
    assert run["finished_at"], "finish_run still records the end of the run"


# --- iter_pipeline: event protocol ---------------------------------------------

def test_iter_pipeline_yields_one_event_per_node_then_final(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    events = _events(store, index, prompt_store)

    names = [e[1] for e in events if e[0] == "node"]
    assert names == list(NODE_ORDER)
    for kind, name, update, elapsed in events[:-1]:
        assert kind == "node"
        assert isinstance(update, dict)
        assert isinstance(elapsed, float) and elapsed >= 0
    kind, state, status = events[-1]
    assert kind == "final"
    assert status == "answered"
    assert state["answer"] == "Draft 1 [p1]."
    assert state["plan"] == {"concepts": []}
    run = store.get_run(state["run_id"])
    assert run["status"] == "answered"
    assert run["answer"] == "Draft 1 [p1]."


def test_iter_pipeline_rewrite_yields_draft_and_verify_twice(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(FAIL), dict(PASS)], calls)
    events = _events(store, index, prompt_store)
    names = [e[1] for e in events if e[0] == "node"]
    assert names == ["plan", "retrieve", "draft", "verify", "draft", "verify", "final_check"]
    assert events[-1][2] == "answered"


def test_iter_pipeline_finish_run_records_fields_once(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    finishes: list[tuple] = []
    real_finish = store.finish_run

    def recording_finish(run_id, status, **fields):
        finishes.append((run_id, status, fields))
        real_finish(run_id, status, **fields)

    monkeypatch.setattr(store, "finish_run", recording_finish)

    events = _events(store, index, prompt_store)
    run_id = events[-1][1]["run_id"]

    assert len(finishes) == 1
    assert {"answer", "answer_passage_ids", "cost_usd"} <= set(finishes[0][2])
    run = store.get_run(run_id)
    assert run["status"] == "answered"
    assert run["duration_s"] > 0
    assert run["tool_error_count"] == 1
    assert run["finished_at"] and run["draft_at"]
    versions = json.loads(run["prompt_versions"])
    assert {"plan", "draft", "claim_split", "support_check", "relevance", "final_check"} <= set(versions)
    assert all(isinstance(v, int) for v in versions.values())
    assert "trace_id" in run


def test_iter_pipeline_draft_at_is_the_first_draft(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(FAIL), dict(PASS)], calls)
    events = _events(store, index, prompt_store)
    run = store.get_run(events[-1][1]["run_id"])
    first_draft_event = next(e for e in events if e[0] == "node" and e[1] == "draft")
    assert run["draft_at"] is not None
    assert first_draft_event is not None


def test_iter_pipeline_draft_at_none_when_the_graph_fails_before_draft(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls, retrieve_error=RuntimeError("source down"))
    with pytest.raises(RuntimeError):
        _events(store, index, prompt_store)
    run = store.list_runs()[0]
    assert run["status"] == "failed"
    assert run["status_reason"] == "source down"
    assert run["draft_at"] is None
    assert run["finished_at"]


def test_iter_pipeline_abandoned_consumer_marks_the_run_failed_interrupted(monkeypatch, store, index, prompt_store):
    """A page that stops reading the stream must not leave the run pending;
    it is recorded failed ("interrupted: ..."), never as a kill-switch halt."""
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    gen = iter_pipeline("q", MockModel("m"), StubScholar(), store, index, prompt_store)
    first = next(gen)
    assert first[:2] == ("node", "plan")
    gen.close()
    run = store.list_runs()[0]
    assert run["status"] == "failed"
    assert run["status_reason"] == "interrupted: run abandoned after plan"
    assert calls.get("final_check", 0) == 0


def test_iter_pipeline_consumer_stopping_after_final_check_keeps_the_real_status(monkeypatch, store, index,
                                                                                 prompt_store):
    """Every node ran (the answer is checked): a consumer that stops before
    reading the final event must not mark the run halted or failed."""
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    gen = iter_pipeline("q", MockModel("m"), StubScholar(), store, index, prompt_store)
    for event in gen:
        if event[0] == "node" and event[1] == "final_check":
            break
    gen.close()
    run = store.list_runs()[0]
    assert run["status"] == "answered"
    assert run["answer"] == "Draft 1 [p1]."
    assert run["finished_at"]


def test_iter_pipeline_prompt_overrides_reach_the_nodes(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    active_before = prompt_store.get_active("draft").version
    assert active_before != 1
    events = _events(store, index, prompt_store, prompt_overrides={"draft": 1})
    assert calls["draft_prompt_versions"] == [1]
    run = store.get_run(events[-1][1]["run_id"])
    assert json.loads(run["prompt_versions"])["draft"] == 1
    assert prompt_store.get_active("draft").version == active_before, "the store itself is untouched"


def test_iter_pipeline_rejects_unknown_prompt_override(store, index, prompt_store):
    with pytest.raises(ValueError):
        _events(store, index, prompt_store, prompt_overrides={"draft": 99})


def test_run_pipeline_returns_the_final_state(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    result = _run(store, index, prompt_store)
    assert result["final_check"]["passed"] is True
    assert result["search_terms"] == ["attention"]


# --- StepRunner --------------------------------------------------------------------

def _runner(store, index, prompt_store, model=None, **kwargs) -> StepRunner:
    model = model or MockModel("step")
    return StepRunner("q", model, StubScholar(), store, index, prompt_store, verify_model=model, **kwargs)


def test_step_runner_walks_nodes_one_at_a_time(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    runner = _runner(store, index, prompt_store)
    assert runner.config["configurable"]["thread_id"] == runner.run_id
    assert store.get_run(runner.run_id)["mode"] == "step"

    assert runner.start() == "plan"
    assert calls.get("plan", 0) == 0, "start runs nothing"

    seen = []
    for expected_next in ["retrieve", "draft", "verify", "final_check", None]:
        node, update = runner.next()
        seen.append(node)
        assert isinstance(update, dict)
        assert runner.next_node() == expected_next
    assert seen == list(NODE_ORDER)
    assert runner.state()["search_terms"] == ["attention"]
    assert runner.status == "answered"
    run = store.get_run(runner.run_id)
    assert run["status"] == "answered"
    assert run["answer"] == "Draft 1 [p1]."
    assert run["cost_usd"] == 0.0
    assert run["draft_at"] and run["finished_at"]
    with pytest.raises(RuntimeError):
        runner.next()


def test_step_runner_state_after_plan(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    runner = _runner(store, index, prompt_store)
    runner.start()
    runner.next()
    state = runner.state()
    assert state["search_terms"] == ["attention"]
    assert state["run_id"] == runner.run_id
    assert "passages" not in state


def test_step_runner_edit_changes_the_state_before_the_next_node(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    runner = _runner(store, index, prompt_store)
    runner.start()
    runner.next()  # plan
    runner.edit({"search_terms": ["edited term"]})
    assert runner.state()["search_terms"] == ["edited term"]
    assert runner.next_node() == "retrieve"


def test_step_runner_stop_marks_halted(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    runner = _runner(store, index, prompt_store)
    runner.start()
    runner.next()
    runner.stop()
    run = store.get_run(runner.run_id)
    assert run["status"] == "halted"
    assert run["status_reason"] == "stopped in step mode"
    assert runner.status == "halted"
    with pytest.raises(RuntimeError):
        runner.next()
    runner.stop()  # no-op
    assert store.get_run(runner.run_id)["status"] == "halted"
    assert calls.get("retrieve", 0) == 0


def test_step_runner_exception_marks_failed(monkeypatch, store, index, prompt_store):
    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls, retrieve_error=ValueError("no source"))
    runner = _runner(store, index, prompt_store)
    runner.start()
    runner.next()
    with pytest.raises(ValueError):
        runner.next()
    run = store.get_run(runner.run_id)
    assert run["status"] == "failed"
    assert run["status_reason"] == "no source"
    assert runner.status == "failed"


def test_step_runner_kill_switch_returns_none_and_halts(monkeypatch, store, index, prompt_store):
    store.set_control("kill_switch", "1")
    model = CountingModel()
    runner = _runner(store, index, prompt_store, model=model)
    assert runner.start() is None
    assert runner.status == "halted"
    assert store.get_run(runner.run_id)["status_reason"] == "Kill switch is on"
    assert model.calls == 0


# --- end to end: real nodes, scripted models, stub scholar ---------------------
#
# The real build_graph / run_pipeline with the real plan, retrieve, draft,
# verify and final_check nodes on a temp store and index. Only the
# models and the scholar server are scripted, so the test exercises the
# rewrite loop exactly as the plan describes it: the first draft's claim is
# judged not_found, the draft gets one rewrite with the feedback, and the
# second draft (supported) passes. The scripted models and scholar live in
# tests/unit/pipeline_stubs.py.


def _run_e2e(store, index, prompt_store, draft_plan: list[str], support_verdicts: list[str] | None = None):
    draft_model = ScriptedDraftModel(draft_plan)
    verify_model = ScriptedVerifyModel(support_verdicts)
    scholar = EvidenceScholar()
    result = run_pipeline(
        question=E2E_QUESTION,
        draft_model=draft_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=verify_model,
    )
    return result, draft_model, verify_model, scholar


def test_e2e_unsupported_draft_is_rewritten_once_then_answered(store, index, prompt_store):
    result, draft_model, verify_model, scholar = _run_e2e(
        store, index, prompt_store, ["tier1", "tier1"], support_verdicts=["not_found"]
    )

    # Retrieval: both passages reached the draft, the missing cassettes were counted.
    tiers = sorted(p["tier"] for p in result["passages"])
    assert tiers == [0, 1]
    assert len(result["tool_errors"]) == 4, "S2, arXiv, Europe PMC and CORE have no cassette"
    assert "search_papers" in scholar.calls and "search_wikipedia" in scholar.calls

    # Exactly one rewrite, and it saw the feedback naming the failed claim.
    assert len(draft_model.draft_messages) == 2
    assert result["rewrite_count"] == 1
    first, second = draft_model.draft_messages
    assert "failed verification" not in first.lower()
    assert "failed verification" in second.lower()
    assert "self-attention" in second, "feedback must quote the failed claim"
    tier1_id = next(p["id"] for p in result["passages"] if p["tier"] == 1)

    # Second verification passed, the final check passed, the answer is stored.
    assert result["verification_passed"] is True
    assert result["abstain"] is False
    assert result["cited_passage_ids"] == [tier1_id]
    assert result["final_check"]["passed"] is True
    assert result["final_check"]["all_cited"] is True
    assert result["answer"] == result["draft"]
    assert result["answer_passage_ids"] == [tier1_id]
    assert len(verify_model.final_check_messages) == 1
    assert "Concepts:" in verify_model.final_check_messages[0]

    run = store.get_run(result["run_id"])
    assert run["status"] == "answered"
    assert run["answer"] == result["answer"]
    assert run["mode"] == "replay"
    assert run["tool_error_count"] == 4
    assert run["draft_at"] and run["finished_at"] and run["duration_s"] > 0

    # One set of claims: the first attempt's rows were replaced.
    claims = store.get_claims(result["run_id"])
    assert len(claims) == 1
    assert claims[0]["verdict"] == "supported"
    assert json.loads(claims[0]["passage_ids"]) == [tier1_id]

    assert store.get_posts(result["run_id"]) == [], "no post is ever written"
    assert store.count_review_queue() == 1, "the answer waits for the owner's review"
    assert verify_model.calls > 0


def test_e2e_prunable_first_draft_is_pruned_without_a_second_draft(store, index, prompt_store):
    """Attempt 1 fails on one sentence; pruning keeps three verified claims,
    so the run answers with the pruned text and the writer drafts once."""
    draft_model = ScriptedDraftModel(["prunable", "tier1"])
    verify_model = PruningVerifyModel()
    result = run_pipeline(question=E2E_QUESTION, draft_model=draft_model, scholar=EvidenceScholar(),
                          store=store, index=index, prompt_store=prompt_store,
                          verify_model=verify_model)

    assert len(draft_model.draft_messages) == 1, "no second draft"
    assert result["rewrite_count"] == 0
    assert result["verification_passed"] is True
    assert result["verification_checks"]["pruned"] is True
    assert "Unicorns" not in result["draft"]
    assert result["verification_summary"].startswith("Answered with verified claims only")
    assert result["final_check"]["passed"] is True
    assert result["answer"] == result["draft"]
    assert store.get_run(result["run_id"])["status"] == "answered"
    assert len(store.get_claims(result["run_id"])) == 3


def test_e2e_unprunable_first_draft_is_still_rewritten(store, index, prompt_store):
    """A one-claim draft that fails cannot be pruned (nothing would be
    left): the old single rewrite runs."""
    draft_model = ScriptedDraftModel(["tier1", "tier1"])
    verify_model = ScriptedVerifyModel(["not_found"])
    result = run_pipeline(question=E2E_QUESTION, draft_model=draft_model, scholar=EvidenceScholar(),
                          store=store, index=index, prompt_store=prompt_store,
                          verify_model=verify_model)
    assert len(draft_model.draft_messages) == 2
    assert result["rewrite_count"] == 1
    assert result["verification_checks"].get("pruned") is False
    assert store.get_run(result["run_id"])["status"] == "answered"


def test_e2e_second_failure_abstains_with_reason_and_no_answer(store, index, prompt_store):
    result, draft_model, verify_model, scholar = _run_e2e(
        store, index, prompt_store, ["tier1", "tier1"], support_verdicts=["not_found", "not_found"]
    )

    assert len(draft_model.draft_messages) == 2, "exactly one rewrite, never a third draft"
    assert result["rewrite_count"] == 1
    assert result["verification_passed"] is False
    assert result["abstain"] is True
    assert result["abstain_reason"]
    assert result["abstain_reason"] == result["verification_summary"]
    assert "after rewrite" in result["verification_summary"]

    assert result["answer"] == ""
    assert result["final_check"]["skipped"] is True
    assert verify_model.final_check_messages == [], "a skipped final check calls no model"

    run = store.get_run(result["run_id"])
    assert run["status"] == "abstained"
    assert run["status_reason"] == result["abstain_reason"]
    assert run["answer"] is None

    # Still one set of claims after two verify passes.
    assert len(store.get_claims(result["run_id"])) == 1


def test_e2e_iter_pipeline_streams_the_real_nodes(store, index, prompt_store):
    events = list(iter_pipeline(
        E2E_QUESTION, ScriptedDraftModel(["tier1"]), EvidenceScholar(), store, index, prompt_store,
        verify_model=ScriptedVerifyModel(),
    ))
    names = [e[1] for e in events if e[0] == "node"]
    assert names == list(NODE_ORDER)
    assert events[-1][0] == "final"
    assert events[-1][2] == "answered"
    retrieve_update = next(e[2] for e in events if e[1] == "retrieve")
    assert len(retrieve_update["passages"]) == 2


def test_replay_mock_pipeline_answers(store, index, prompt_store):
    """MockModel + replay cassette: the offline regression path must still
    end answered, with the answer in the review queue. This cassette has a paper with no
    abstract among its top results; MockModel cites the first three passages
    it sees, so a text-less passage reaching the draft would sink the run."""
    from qa_agent.servers.scholar import server

    model = MockModel("replay-regression")
    result = run_pipeline(
        question="backpropagation gradient descent deep learning",
        draft_model=model,
        scholar=ReplayableServer(server, mode="replay"),
        store=store,
        index=index,
        prompt_store=prompt_store,
        verify_model=model,
    )
    assert all(p["text"] for p in result["passages"]), "text-less passages must not reach the draft"
    assert result["verification_passed"] is True, result["verification_summary"]
    assert result["final_check"]["passed"] is True, result["final_check"]
    assert result["answer"]
    run = store.get_run(result["run_id"])
    assert run["status"] == "answered"
    assert run["answer"] == result["answer"]
    assert [r["id"] for r in store.list_review_queue()] == [result["run_id"]]


def test_e2e_kill_switch_halts_with_zero_model_calls(monkeypatch, store, index, prompt_store):
    monkeypatch.setenv("KILL_SWITCH", "1")
    result, draft_model, verify_model, scholar = _run_e2e(store, index, prompt_store, ["tier1"])

    assert draft_model.calls == 0
    assert verify_model.calls == 0
    assert scholar.calls == []
    assert result["abstain"] is True
    run = store.get_run(result["run_id"])
    assert run["status"] == "halted"
    assert run["status_reason"] == "Kill switch is on"
    assert store.get_passages(result["run_id"]) == []
    assert store.get_claims(result["run_id"]) == []


# --- final check in the real graph ---------------------------------------------


def test_e2e_final_check_contradiction_abstains_with_the_reason(store, index, prompt_store):
    """The final check judges the one sentence contradicted: pruning it
    leaves too few claims, so the run abstains with the check's reason."""
    judge = {"contradictions": [{"sentence": 1, "passage_id": "", "reason": "wrong claim"}],
             "coverage": [], "relevant": True, "relevance_score": 0.9}
    draft_model = ScriptedDraftModel(["tier1"])
    verify_model = ScriptedVerifyModel(final_check=judge)
    result = run_pipeline(E2E_QUESTION, draft_model, EvidenceScholar(), store, index, prompt_store,
                          verify_model=verify_model)
    assert result["verification_passed"] is True
    assert result["abstain"] is True
    assert result["abstain_reason"].startswith("Final answer check failed: S1 is contradicted")
    run = store.get_run(result["run_id"])
    assert run["status"] == "abstained"
    assert run["status_reason"] == result["abstain_reason"]
    assert run["answer"] is None
    assert store.count_review_queue() == 0


def test_step_runner_edited_answer_is_checked_again(store, index, prompt_store):
    """Editing the answer after verify makes the final check run the claim
    checks on the new text; the added sentence cites nothing, so the run
    abstains on the final check."""
    runner = StepRunner(E2E_QUESTION, ScriptedDraftModel(["tier1"]), EvidenceScholar(), store, index,
                        prompt_store, verify_model=ScriptedVerifyModel())
    runner.start()
    while runner.next_node() != "final_check":
        runner.next()
    state = runner.state()
    assert state["verified_text"] == state["draft"]
    edited = state["draft"] + " It also invented the telephone."
    runner.edit({"draft": edited})
    node, update = runner.next()
    assert node == "final_check"
    check = update["final_check"]
    assert check["rechecked"] is True
    assert check["passed"] is False
    assert check["recheck"]["claims"], "the edited text was split and checked again"
    assert runner.status == "abstained"
    reason = store.get_run(runner.run_id)["status_reason"]
    assert reason.startswith("Final answer check failed")


def test_step_costs_are_recorded_per_step_and_for_the_run(monkeypatch, store, index, prompt_store):
    """Every step records its own Claude spend (cost_usd) and the run's
    total lands in runs.cost_usd; spend inside a node reaches both."""
    from qa_agent.models import record_run_cost

    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    real_draft = graph_module.draft_node

    def paid_draft(state, model, prompt_store):
        record_run_cost(0.05)
        return real_draft(state, model, prompt_store)

    monkeypatch.setattr(graph_module, "draft_node", paid_draft)
    events = _events(store, index, prompt_store)
    run_id = events[-1][1]["run_id"]
    steps = {s["node"]: s["output"] for s in store.get_run_steps(run_id)}
    assert steps["draft"]["cost_usd"] == pytest.approx(0.05)
    assert steps["plan"]["cost_usd"] == 0.0
    assert store.get_run(run_id)["cost_usd"] == pytest.approx(0.05)


def test_step_runner_costs_add_up_across_threads(monkeypatch, store, index, prompt_store):
    """StepRunner steps called from different threads (Streamlit reruns)
    still add to one run total."""
    import threading

    from qa_agent.models import record_run_cost

    calls: dict = {}
    _stub_nodes(monkeypatch, [dict(PASS)], calls)
    real_plan, real_draft = graph_module.plan_node, graph_module.draft_node

    def paid(fn, usd):
        def wrapped(*args):
            record_run_cost(usd)
            return fn(*args)
        return wrapped

    monkeypatch.setattr(graph_module, "plan_node", paid(real_plan, 0.01))
    monkeypatch.setattr(graph_module, "draft_node", paid(real_draft, 0.02))
    runner = _runner(store, index, prompt_store)
    runner.start()
    while runner.next_node() is not None:
        t = threading.Thread(target=runner.next)
        t.start()
        t.join()
    assert runner.status == "answered"
    assert store.get_run(runner.run_id)["cost_usd"] == pytest.approx(0.03)
