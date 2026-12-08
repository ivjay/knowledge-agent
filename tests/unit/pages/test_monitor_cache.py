"""Monitor's answer-cache section (AppTest, offline): entries, hits, hit
rate and the money the cache saved (each entry's source run cost times
its hits), with an owner-only "Clear cache" button."""

from __future__ import annotations

from qa_agent.console._pages import monitor
from qa_agent.evidence import answer_cache as ac
from tests.unit.cache_fixtures import seed_entry


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _seed(store, run_id) -> str:
    store.finish_run(run_id, "answered", cost_usd=0.34)
    return seed_entry(store, run_id, hits=3)


def test_monitor_shows_the_answer_cache(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store, _, _, run_id = recorded_run
    _seed(store, run_id)
    at = page_script("monitor").run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "Answer cache" in html
    assert "Money saved" in html and "$1.02" in html
    assert "Cache hits" in html
    assert at.button(key=monitor.CLEAR_CACHE_KEY).label == "Clear cache"


def test_clear_cache_empties_it(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store, _, _, run_id = recorded_run
    key = _seed(store, run_id)
    at = page_script("monitor").run()
    at.button(key=monitor.CLEAR_CACHE_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert ac.get_entry(store, key) is None
    assert ac.stats(store)["entries"] == 0


def test_clear_cache_needs_the_owner(recorded_run, monkeypatch):
    from qa_agent.console import access

    store, _, _, run_id = recorded_run
    key = _seed(store, run_id)
    monkeypatch.setattr(access, "is_owner", lambda *a, **k: False)
    monkeypatch.setattr(monitor.runs, "resources", lambda: type("R", (), {"store": store})())
    monitor._clear_cache()
    assert ac.get_entry(store, key) is not None
