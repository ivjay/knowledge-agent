"""Ask page and the answer cache (AppTest, offline).

A question asked before is served from the cache (no model call, no quota),
shown with "Answered earlier on <date> · from cache" and an "Ask again
fresh" button; a near question shows "Answered before" with "Show that
answer" / "Ask anyway"; "Re-answer with Claude" appears on the Claude tier
for a free-tier answer. Only new, non-cached runs check and count the quota.

The page decides on the cache by the scholar's mode (live), so these tests
swap runs.build_scholar for a live stub that refuses every call and
runs.build_models for counting mock models: nothing reaches a network.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qa_agent.console import access, runs
from qa_agent.console._pages import demo
from qa_agent.evidence import answer_cache as ac
from tests.unit.cache_fixtures import fake_embed, seed_entry
from tests.unit.pipeline_stubs import REPLAY_QUESTION
from tests.unit.test_graph import CountingModel, StubScholar


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text])


class Live:
    """Live stub scholar and counting models for every run the page starts."""

    def __init__(self, monkeypatch):
        self.model = CountingModel("gemini-3.5-flash")
        self.scholar = StubScholar("live")
        self.recorded = 0
        monkeypatch.setattr(runs, "build_scholar", lambda cfg: self.scholar)
        monkeypatch.setattr(runs, "build_models", lambda *a, **k: (self.model, self.model))
        monkeypatch.setattr(access, "record_new_question", self._record)
        monkeypatch.setattr(access, "quota_status", lambda *a, **k: SimpleNamespace(
            allowed=True, reason=None, remaining_hour=5, remaining_day=150))
        monkeypatch.setattr(ac, "default_embed", fake_embed)
        monkeypatch.setenv("SEARCH_CACHE", "0")

    def _record(self, **kwargs):
        self.recorded += 1


def _ask(at, question: str):
    at.text_input(key=demo.QUESTION_KEY).set_value(question)
    at.button(key=demo.SUBMIT_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_an_exact_hit_is_served_free_with_the_cache_note(recorded_run, page_script, monkeypatch):
    store, _index, _prompts, rid = recorded_run
    key = seed_entry(store, rid)
    live = Live(monkeypatch)
    before = len(store.list_runs(limit=10_000))

    # Outer space and trailing punctuation still normalize to the same key
    # (an all-caps retyping does not: acronyms keep their case).
    at = _ask(page_script("demo", timeout=120).run(), f"  {REPLAY_QUESTION.rstrip('?')} ?! ")

    new = at.session_state[runs.RUN_KEY]
    run = store.get_run(new)
    assert new != rid and run["cached_from"] == rid and run["cost_usd"] == 0.0
    assert len(store.list_runs(limit=10_000)) == before + 1
    assert live.model.calls == 0 and live.scholar.calls == 0 and live.recorded == 0
    assert ac.get_entry(store, key)["hits"] == 1
    assert new in at.session_state[access.SESSION_RUNS_KEY]
    html = _html(at)
    assert "pi-seal verified" in html  # the source run's passages and claims render
    assert "Answered earlier on" in _text(at) and "from cache" in _text(at)
    assert at.button(key=demo.FRESH_KEY).label == "Ask again fresh"


def test_ask_again_fresh_starts_a_new_counted_run(recorded_run, page_script, monkeypatch):
    store, _index, _prompts, rid = recorded_run
    seed_entry(store, rid)
    live = Live(monkeypatch)
    at = _ask(page_script("demo", timeout=180).run(), REPLAY_QUESTION)
    served = at.session_state[runs.RUN_KEY]

    at.button(key=demo.FRESH_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    fresh = at.session_state[runs.RUN_KEY]
    assert fresh not in (served, rid)
    assert store.get_run(fresh)["cached_from"] is None
    assert live.recorded == 1 and live.model.calls > 0


def test_a_near_hit_suggests_the_earlier_answer(recorded_run, page_script, monkeypatch):
    store, _index, _prompts, rid = recorded_run
    key = seed_entry(store, rid, embed=True, pinned=1)  # a visitor's near hits are pinned answers
    live = Live(monkeypatch)
    before = len(store.list_runs(limit=10_000))

    at = _ask(page_script("demo", timeout=120).run(), "backpropagation and gradient descent in deep learning")

    assert len(store.list_runs(limit=10_000)) == before  # a suggestion, never served by itself
    assert live.recorded == 0 and live.model.calls == 0
    assert "Answered before" in _text(at) and REPLAY_QUESTION in _text(at)
    assert at.button(key=demo.SHOW_KEY).label == "Show that answer"
    assert at.button(key=demo.ANYWAY_KEY).label == "Ask anyway"

    at.button(key=demo.SHOW_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state[runs.RUN_KEY] == rid  # public: the cached source run is open to all
    assert "pi-seal verified" in _html(at) and "from cache" in _text(at)
    assert ac.get_entry(store, key)["hits"] == 1
    assert live.recorded == 0 and len(store.list_runs(limit=10_000)) == before


def test_ask_anyway_starts_a_new_run(recorded_run, page_script, monkeypatch):
    store, _index, _prompts, rid = recorded_run
    seed_entry(store, rid, embed=True, pinned=1)
    live = Live(monkeypatch)
    at = _ask(page_script("demo", timeout=180).run(), "backpropagation and gradient descent in deep learning")

    at.button(key=demo.ANYWAY_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    new = at.session_state[runs.RUN_KEY]
    assert new != rid and store.get_run(new)["cached_from"] is None
    assert store.get_run(new)["question"] == "backpropagation and gradient descent in deep learning"
    assert live.recorded == 1
    assert demo.SUGGEST_KEY not in at.session_state


def test_the_quota_stops_a_new_question_but_not_a_cached_one(recorded_run, page_script, monkeypatch):
    store, _index, _prompts, rid = recorded_run
    seed_entry(store, rid)
    live = Live(monkeypatch)
    monkeypatch.setattr(access, "quota_status",
                        lambda *a, **k: SimpleNamespace(allowed=False, reason="Five questions an hour.",
                                                        remaining_hour=0, remaining_day=0))
    before = len(store.list_runs(limit=10_000))

    at = _ask(page_script("demo", timeout=120).run(), "What is a completely new question about sorting?")
    assert "Five questions an hour." in _text(at)
    assert len(store.list_runs(limit=10_000)) == before and live.recorded == 0

    at = _ask(at, REPLAY_QUESTION)
    assert store.get_run(at.session_state[runs.RUN_KEY])["cached_from"] == rid


@pytest.mark.parametrize("tier, offered", [("claude", True), ("free", False)])
def test_re_answer_with_claude_for_a_free_entry(recorded_run, page_script, monkeypatch, tier, offered):
    store, _index, _prompts, rid = recorded_run
    seed_entry(store, rid, tier="free")
    Live(monkeypatch)
    monkeypatch.setattr(access, "current_tier", lambda *a, **k: tier)
    at = _ask(page_script("demo", timeout=120).run(), REPLAY_QUESTION)
    keys = [b.key for b in at.button]
    assert (demo.CLAUDE_KEY in keys) is offered
    if offered:
        assert at.button(key=demo.CLAUDE_KEY).label == "Re-answer with Claude"


def test_a_served_run_reopened_by_link_keeps_its_note(recorded_run, page_script, monkeypatch):
    store, _index, _prompts, rid = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    entry = ac.get_entry(store, seed_entry(store, rid))
    served = store.create_run(REPLAY_QUESTION, mode="live", origin="manual")
    ac.serve(store, served, entry)
    at = page_script("demo", served).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "pi-seal verified" in _html(at)
    assert "Answered earlier on" in _text(at)
