"""Every abstained or failed run records a non-empty reason in runs.status_reason.

The reason travels: verify (_decide_abstention) or final_check (_fail) set
abstain_reason -> graph._final_status / _final_status_learn map the final
state to (status, reason) -> _RunRecorder.finish -> store.finish_run. A
node that abstains without a reason, a failed verification with no summary
or an exception with an empty message must still leave a readable reason.
Offline: scripted models, a stub scholar, no cassette.
"""

from __future__ import annotations

import json

import pytest

from qa_agent import graph as graph_module
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import _final_status, _final_status_learn, run_pipeline
from qa_agent.prompts import PromptStore
from tests.unit.pipeline_stubs import (
    E2E_QUESTION,
    EvidenceScholar,
    ScriptedDraftModel,
    ScriptedVerifyModel,
)

NOT_ANSWERED = ("abstained", "failed_verification", "failed", "failed_model_unavailable", "halted")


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
    for name in ("KILL_SWITCH", "SOURCES_DISABLED"):
        monkeypatch.delenv(name, raising=False)


class EmptyScholar:
    """Every source returns nothing: no evidence at all."""

    mode = "replay"

    async def call_tool(self, name: str, arguments: dict):
        return []


class FakeApp:
    def __init__(self, result: dict | None = None, error: Exception | None = None):
        self._result, self._error = result or {}, error

    def stream(self, state: dict, config=None, *, stream_mode="updates"):
        if self._error is not None:
            raise self._error
        yield {"fake": dict(self._result)}


# --- the mapping itself -----------------------------------------------------------

FINAL_STATES = {
    "abstain, empty reason": {"abstain": True, "abstain_reason": ""},
    "abstain, no reason key": {"abstain": True},
    "abstain, reason only in the final check": {
        "abstain": True, "abstain_reason": "",
        "final_check": {"passed": False, "reason": "covers 2 of 5 concepts (completeness 0.40, needs 0.5)"}},
    "abstain, reason only in the summary": {
        "abstain": True, "abstain_reason": None, "verification_summary": "Verification failed: 0/2 claims"},
    "failed verification, empty summary": {"verification_passed": False, "verification_summary": ""},
    "failed verification, failed check reason": {
        "verification_passed": False, "final_check": {"passed": False, "reason": "skipped"}},
    "nothing at all": {},
}


@pytest.mark.parametrize("state", list(FINAL_STATES.values()), ids=list(FINAL_STATES))
@pytest.mark.parametrize("mapper", [_final_status, _final_status_learn], ids=["ask", "learn"])
def test_every_non_answer_status_has_a_reason(mapper, state):
    status, reason = mapper(state)
    if status in ("answered", "verified"):
        pytest.skip("answered")
    assert status in NOT_ANSWERED
    assert isinstance(reason, str) and reason.strip(), (status, state)


def test_a_given_reason_is_kept_verbatim():
    assert _final_status({"abstain": True, "abstain_reason": "No evidence found"}) == \
        ("abstained", "No evidence found")
    assert _final_status({"verification_summary": "Verification failed: 1/3"}) == \
        ("failed_verification", "Verification failed: 1/3")


def test_final_check_reason_is_used_when_abstain_reason_is_lost():
    status, reason = _final_status({
        "abstain": True, "abstain_reason": "",
        "final_check": {"passed": False, "reason": "covers 2 of 5 concepts"}})
    assert status == "abstained"
    assert reason == "Final answer check failed: covers 2 of 5 concepts"


def test_answered_without_pruning_keeps_no_reason():
    assert _final_status({"final_check": {"passed": True, "reason": ""}}) == ("answered", None)


# --- end to end: each abstain path writes runs.status_reason ---------------------

class OutlineVerifyModel(ScriptedVerifyModel):
    """ScriptedVerifyModel whose plan (the plan runs on the check model)
    names three concepts, so the final check has coverage to judge."""

    def generate(self, system: str, user: str) -> str:
        if "research planner" in system.lower():
            self.calls += 1
            return json.dumps({"search_terms": ["transformer attention"], "concepts": [
                {"term": "token", "sub_question": "What is a token?"},
                {"term": "self-attention", "sub_question": "What is self-attention?"},
                {"term": "transformer attention", "sub_question": E2E_QUESTION}]})
        return super().generate(system, user)


def _run(store, index, prompt_store, scholar=None, draft=("tier1",), verdicts=None, final_check=None,
         verify_cls=ScriptedVerifyModel):
    return run_pipeline(
        E2E_QUESTION, ScriptedDraftModel(list(draft)), scholar or EvidenceScholar(), store, index,
        prompt_store, verify_model=verify_cls(verdicts, final_check=final_check),
    )


def _assert_reason(store, result, status="abstained"):
    run = store.get_run(result["run_id"])
    assert run["status"] == status, run
    assert run["status_reason"] and run["status_reason"].strip(), run
    return run["status_reason"]


def test_no_evidence_abstains_with_a_reason(store, index, prompt_store):
    result = _run(store, index, prompt_store, scholar=EmptyScholar(), draft=("tier1",))
    _assert_reason(store, result)


def test_verify_failing_after_the_rewrite_abstains_with_a_reason(store, index, prompt_store):
    result = _run(store, index, prompt_store, draft=("tier1", "tier1"), verdicts=["not_found", "not_found"])
    assert _assert_reason(store, result) == result["abstain_reason"]


def test_incomplete_answer_abstains_with_the_final_check_reason(store, index, prompt_store):
    """The q57 path: the final check finds concepts uncovered."""
    judge = {"contradictions": [],
             "coverage": [{"concept": 1, "covered": False}, {"concept": 2, "covered": False},
                          {"concept": 3, "covered": True}],
             "relevant": True, "relevance_score": 0.9}
    result = _run(store, index, prompt_store, final_check=judge, verify_cls=OutlineVerifyModel)
    reason = _assert_reason(store, result)
    assert reason.startswith("Final answer check failed")
    assert "concepts" in reason


def test_node_abstaining_without_a_reason_still_records_one(monkeypatch, store, index, prompt_store):
    monkeypatch.setattr(graph_module, "build_graph",
                        lambda *a, **k: FakeApp({"abstain": True, "abstain_reason": ""}))
    _assert_reason(store, _run(store, index, prompt_store))


def test_failed_verification_without_a_summary_records_a_reason(monkeypatch, store, index, prompt_store):
    monkeypatch.setattr(graph_module, "build_graph",
                        lambda *a, **k: FakeApp({"verification_passed": False, "abstain": False,
                                                 "verification_summary": "",
                                                 "final_check": {"passed": False, "skipped": True}}))
    _assert_reason(store, _run(store, index, prompt_store), status="failed_verification")


def test_exception_without_a_message_records_a_reason(monkeypatch, store, index, prompt_store):
    monkeypatch.setattr(graph_module, "build_graph", lambda *a, **k: FakeApp(error=RuntimeError()))
    with pytest.raises(RuntimeError):
        _run(store, index, prompt_store)
    run = store.list_runs()[0]
    assert run["status"] == "failed"
    assert run["status_reason"] == "RuntimeError"


def test_kill_switch_halts_with_a_reason(monkeypatch, store, index, prompt_store):
    monkeypatch.setenv("KILL_SWITCH", "1")
    _assert_reason(store, _run(store, index, prompt_store), status="halted")
