"""graph.iter_pipeline and the answer cache: an exact hit is served as a new
run with no model or source call; evals and fresh runs bypass the cache; a
finished live run is stored.

Offline: build_graph is replaced by a fake app (tests/unit/test_graph.py's
pattern) and the embed function by a stand-in, so no model is loaded.
"""

from __future__ import annotations

import numpy as np
import pytest

from qa_agent import graph as graph_module
from qa_agent.evidence import answer_cache as ac
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.runview import load_run
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import iter_pipeline, run_pipeline
from qa_agent.prompts import PromptStore
from tests.unit.test_graph import CountingModel, FakeApp, StubScholar

QUESTION = "How does binary search find a value in a sorted list?"
ANSWERED = {
    "final_check": {"passed": True},
    "answer": "Binary search halves the range each step [p1].",
    "answer_passage_ids": ["p1"],
    "verification_passed": True,
}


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
def _env(monkeypatch):
    for name in ("KILL_SWITCH", "SOURCES_DISABLED", "QA_AGENT_MOCK_MODELS", ac.DISABLE_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ac, "default_embed", lambda text: np.ones(4, dtype=np.float32))


class Built:
    """Counts build_graph calls; every built graph is a FakeApp with ``result``."""

    def __init__(self, monkeypatch, result: dict | None = None):
        self.count = 0
        self.result = dict(result or ANSWERED)
        monkeypatch.setattr(graph_module, "build_graph", self._build)

    def _build(self, *args, **kwargs):
        self.count += 1
        return FakeApp(self.result)


def _events(store, index, prompt_store, *, model=None, scholar=None, question=QUESTION, **kwargs):
    model = model or CountingModel("claude-opus-5-5")
    return list(iter_pipeline(
        question, model, scholar or StubScholar("live"), store, index, prompt_store,
        verify_model=model, **kwargs,
    ))


def _seed_entry(store, index, prompt_store, monkeypatch, **kwargs) -> str:
    """One live answered run stored in the cache; returns its run id."""
    built = Built(monkeypatch)
    events = _events(store, index, prompt_store, **kwargs)
    assert built.count == 1
    run_id = events[-1][1]["run_id"]
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["run_id"] == run_id
    store.finish_run(run_id, "answered", cost_usd=0.34)
    return run_id


def test_a_live_answered_run_is_stored(store, index, prompt_store, monkeypatch):
    source = _seed_entry(store, index, prompt_store, monkeypatch, model_tier="free")
    entry = ac.get_entry(store, ac.normalize_question(QUESTION))
    assert entry["status"] == "answered" and entry["model_tier"] == "free"
    assert store.get_run(source)["cached_from"] is None


def test_the_tier_defaults_from_the_model_name(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["model_tier"] == "claude"


def test_exact_hit_serves_a_new_run_with_no_model_call(store, index, prompt_store, monkeypatch):
    source = _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch)
    model, scholar = CountingModel("claude-opus-5-5"), StubScholar("live")

    events = _events(store, index, prompt_store, model=model, scholar=scholar,
                     question="how does binary search find a value in a sorted list")

    assert built.count == 0 and model.calls == 0 and scholar.calls == 0
    assert len(events) == 1
    kind, state, status = events[0]
    assert (kind, status) == ("final", "answered")
    new = state["run_id"]
    assert new != source
    assert state["answer"] == ANSWERED["answer"] and state["answer_passage_ids"] == ["p1"]
    assert state["cached_from"] == source and state["abstain"] is False
    assert state["cache_hit"]["run_id"] == source and state["cache_hit"]["model_tier"] == "claude"
    run = store.get_run(new)
    assert run["cached_from"] == source and run["status"] == "answered"
    assert run["cost_usd"] == 0.0 and run["answer"] == ANSWERED["answer"]
    assert run["origin"] == "manual" and run["mode"] == "live" and run["finished_at"]
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["hits"] == 1
    # the served run renders as its source run
    view = load_run(store, new)
    assert view.cached_from == source and view.cost_usd == 0.0


def test_a_served_run_is_not_stored_again(store, index, prompt_store, monkeypatch):
    source = _seed_entry(store, index, prompt_store, monkeypatch)
    Built(monkeypatch)
    _events(store, index, prompt_store)
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["run_id"] == source


def test_near_hit_does_not_short_circuit(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch)
    events = _events(store, index, prompt_store, question="How does binary search find a value in a list?")
    assert built.count == 1
    assert events[-1][1].get("cached_from") is None


def test_fresh_bypasses_the_cache_and_replaces_the_entry(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch)
    events = _events(store, index, prompt_store, fresh=True)
    assert built.count == 1
    new = events[-1][1]["run_id"]
    assert store.get_run(new)["cached_from"] is None
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["run_id"] == new


def test_eval_runs_never_read_or_write_the_cache(store, index, prompt_store, monkeypatch):
    source = _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch)
    events = _events(store, index, prompt_store, origin="eval")
    assert built.count == 1
    assert store.get_run(events[-1][1]["run_id"])["cached_from"] is None
    entry = ac.get_entry(store, ac.normalize_question(QUESTION))
    assert entry["run_id"] == source and entry["hits"] == 0


def test_eval_answers_are_not_stored(store, index, prompt_store, monkeypatch):
    Built(monkeypatch)
    _events(store, index, prompt_store, origin="eval")
    assert ac.get_entry(store, ac.normalize_question(QUESTION)) is None


def test_replay_runs_neither_read_nor_write(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch)
    _events(store, index, prompt_store, scholar=StubScholar("replay"))
    assert built.count == 1


def test_mock_models_are_not_stored(store, index, prompt_store, monkeypatch):
    Built(monkeypatch)
    _events(store, index, prompt_store, model=CountingModel("mock-draft"))
    assert ac.get_entry(store, ac.normalize_question(QUESTION)) is None


def test_kill_switch_wins_over_the_cache(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    monkeypatch.setenv("KILL_SWITCH", "1")
    events = _events(store, index, prompt_store)
    assert events[-1][2] == "halted"
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["hits"] == 0


def test_cached_abstention_is_served_as_an_abstention(store, index, prompt_store, monkeypatch):
    from qa_agent.nodes.verify import NO_EVIDENCE_REASON

    built = Built(monkeypatch, {"abstain": True, "abstain_reason": NO_EVIDENCE_REASON,
                                "final_check": {"skipped": True}})
    first = _events(store, index, prompt_store)[-1]
    assert first[2] == "abstained" and built.count == 1
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["status"] == "abstained"
    model = CountingModel("claude-opus-5-5")
    kind, state, status = _events(store, index, prompt_store, model=model)[-1]
    assert status == "abstained" and model.calls == 0 and built.count == 1
    assert state["abstain"] is True and state["abstain_reason"] == NO_EVIDENCE_REASON
    assert store.get_run(state["run_id"])["status_reason"] == NO_EVIDENCE_REASON


def test_run_pipeline_passes_fresh_and_model_tier(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch)
    model = CountingModel("gemini-3.5-flash")
    state = run_pipeline(QUESTION, model, StubScholar("live"), store, index, prompt_store,
                         verify_model=model, fresh=True, model_tier="free")
    assert built.count == 1 and state.get("cached_from") is None
    # a free answer never replaces the unexpired claude entry
    assert ac.get_entry(store, ac.normalize_question(QUESTION))["model_tier"] == "claude"


def test_learn_flow_never_uses_the_cache(store, index, prompt_store, monkeypatch):
    _seed_entry(store, index, prompt_store, monkeypatch)
    built = Built(monkeypatch, {"verification_passed": True})
    _events(store, index, prompt_store, flow="learn")
    assert built.count == 1
