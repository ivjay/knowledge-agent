"""Which runs a visitor may open (access.can_view_run), offline.

A visitor opens a run started in this browser session, or a run whose
answer-cache row is pinned (reviewed correct, listed on the public FAQ):
answer_cache.is_public_run(..., pinned_only=True). An unpinned cache row
(another visitor's unreviewed question) is never opened by ``?run=``. The
owner opens every run.

An exact cache hit still renders for the visitor who typed the question:
the served run is a new run of this session (runs.cached_from = the source)
and evidence.runview.load_run reads the source's record through it, with no
can_view_run check on the source.
"""

from __future__ import annotations

from types import SimpleNamespace

from qa_agent.console import access, runs
from qa_agent.console._pages import demo
from qa_agent.evidence import answer_cache as ac
from qa_agent.evidence.runview import load_run
from tests.unit.cache_fixtures import fake_embed, seed_entry
from tests.unit.pipeline_stubs import REPLAY_QUESTION
from tests.unit.test_graph import CountingModel, StubScholar


def _visitor(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")


# --- can_view_run against a real answer cache ---------------------------------------------------


def test_a_visitor_cannot_open_an_unpinned_cached_run(recorded_run, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=0)
    assert ac.is_public_run(store, rid) is True, "the row is live and answered"
    assert access.can_view_run(store, rid, {}) is False


def test_a_visitor_can_open_a_pinned_cached_run(recorded_run, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=1)
    assert access.can_view_run(store, rid, {}) is True


def test_a_run_of_this_session_opens_without_a_cache_row(recorded_run, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    state: dict = {}
    assert access.can_view_run(store, rid, state) is False
    access.remember_run(rid, state)
    assert access.can_view_run(store, rid, state) is True


def test_the_owner_opens_an_unpinned_cached_run(recorded_run, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=0)
    assert access.can_view_run(store, rid, {}) is True


def test_allow_run_also_needs_a_pinned_row(recorded_run, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=0)
    monkeypatch.setattr(runs, "resources", lambda: SimpleNamespace(store=store))
    assert access.allow_run(rid, {}) is False
    ac.pin(store, ac.normalize_question(store.get_run(rid)["question"]), True) if hasattr(ac, "pin") else \
        seed_entry(store, rid, pinned=1)
    assert access.allow_run(rid, {}) is True


def test_a_served_run_of_another_session_stays_private(recorded_run, monkeypatch):
    """Another visitor's served run is not a cache source, so it is not public."""
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    entry = ac.get_entry(store, seed_entry(store, rid, pinned=1))
    served = store.create_run(REPLAY_QUESTION, mode="live", origin="manual")
    ac.serve(store, served, entry)
    assert access.can_view_run(store, served, {}) is False
    assert access.can_view_run(store, served, {access.SESSION_RUNS_KEY: [served]}) is True


def test_load_run_reads_the_source_record_through_the_served_run(recorded_run):
    store, rid = recorded_run.store, recorded_run.run_id
    entry = ac.get_entry(store, seed_entry(store, rid, pinned=0))
    served = store.create_run(REPLAY_QUESTION, mode="live", origin="manual")
    ac.serve(store, served, entry)
    view = load_run(store, served)
    source = load_run(store, rid)
    assert view.cached_from == rid
    assert view.steps and len(view.steps) == len(source.steps)
    assert [p.id for p in view.passages] == [p.id for p in source.passages]


# --- the Ask page ---------------------------------------------------------------------------------


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _live(monkeypatch):
    model = CountingModel("gemini-3.5-flash")
    monkeypatch.setattr(runs, "build_scholar", lambda cfg: StubScholar("live"))
    monkeypatch.setattr(runs, "build_models", lambda *a, **k: (model, model))
    monkeypatch.setattr(access, "record_new_question", lambda **k: None)
    monkeypatch.setattr(access, "quota_status", lambda *a, **k: SimpleNamespace(
        allowed=True, reason=None, remaining_hour=5, remaining_day=150))
    monkeypatch.setattr(ac, "default_embed", fake_embed)
    monkeypatch.setenv("SEARCH_CACHE", "0")
    return model


def test_an_exact_hit_on_an_unpinned_row_renders_for_the_visitor(recorded_run, page_script, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=0)
    model = _live(monkeypatch)
    at = page_script("demo", timeout=120).run()
    at.text_input(key=demo.QUESTION_KEY).set_value(REPLAY_QUESTION)
    at.button(key=demo.SUBMIT_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    served = at.session_state[runs.RUN_KEY]
    assert store.get_run(served)["cached_from"] == rid
    assert model.calls == 0
    assert "pi-seal verified" in _html(at), "the source run's record renders through the served run"
    # The source itself was not added to this session's runs.
    assert rid not in at.session_state[access.SESSION_RUNS_KEY]
    # A rerun (a later widget event) keeps showing the served answer.
    at.run()
    assert not at.exception
    assert "pi-seal verified" in _html(at)


def test_a_visitor_link_to_an_unpinned_source_shows_nothing(recorded_run, page_script, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=0)
    _live(monkeypatch)
    at = page_script("demo", rid, timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "pi-seal" not in _html(at)


def test_a_visitor_link_to_a_pinned_source_renders(recorded_run, page_script, monkeypatch):
    _visitor(monkeypatch)
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, pinned=1)
    _live(monkeypatch)
    at = page_script("demo", rid, timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "pi-seal verified" in _html(at)
