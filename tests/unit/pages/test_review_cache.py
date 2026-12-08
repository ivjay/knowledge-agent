"""Answer review and the answer cache: a "wrong" verdict removes the answer
from the cache, a "correct" one pins it (it never expires and leads the
FAQ). Partly correct leaves an unpinned entry as it is and ends an earlier
pin (the newest review counts)."""

from __future__ import annotations

import pytest

from qa_agent.console._pages import review
from qa_agent.evidence import answer_cache as ac
from tests.unit.cache_fixtures import seed_entry


@pytest.fixture(autouse=True)
def _owner(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")


def _save(page_script, run_id: str, verdict: str):
    at = page_script("review", run_id=run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    at.segmented_control(key=review.verdict_key(run_id)).set_value(verdict).run()
    at.button(key=review.save_key(run_id)).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_wrong_verdict_invalidates_the_cached_answer(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    key = seed_entry(store, run_id)
    _save(page_script, run_id, "wrong")
    assert store.get_answer_review(run_id)["verdict"] == "wrong"
    assert ac.get_entry(store, key) is None


def test_correct_verdict_pins_the_cached_answer(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    key = seed_entry(store, run_id)
    _save(page_script, run_id, "correct")
    assert ac.get_entry(store, key)["pinned"] == 1


def test_partly_correct_leaves_the_entry(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    key = seed_entry(store, run_id)
    _save(page_script, run_id, "partly_correct")
    entry = ac.get_entry(store, key)
    assert entry is not None and entry["pinned"] == 0


def test_partly_correct_after_correct_ends_the_pin(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    key = seed_entry(store, run_id)
    _save(page_script, run_id, "correct")
    assert ac.get_entry(store, key)["pinned"] == 1
    _save(page_script, run_id, "partly_correct")
    entry = ac.get_entry(store, key)
    assert entry is not None and entry["pinned"] == 0
    assert all(not e["pinned"] for e in ac.faq_entries(store))
