"""FAQ page (public, AppTest, offline): the answers the cache holds, pinned
first then most asked, with a search box; opening one shows that answer
in full without starting a run or touching the quota."""

from __future__ import annotations

import pytest

from qa_agent.console import access
from qa_agent.console._pages import faq
from qa_agent.evidence import answer_cache as ac
from tests.unit.cache_fixtures import seed_entry


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def _open(page_script):
    at = page_script("faq").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture
def entries(recorded_run):
    """The recorded run (pinned) and a seeded answered run asked three times."""
    store = recorded_run.store
    other = recorded_run.seed["run_ids"]["answered"][-1]
    seed_entry(store, recorded_run.run_id, pinned=1)
    seed_entry(store, other, hits=3)
    return recorded_run.run_id, other


def test_faq_without_answers_says_so(recorded_run, page_script):
    at = _open(page_script)
    assert "No answers yet" in _html(at)
    assert at.text_input(key=faq.SEARCH_KEY)


def test_faq_lists_pinned_then_most_asked_for_the_owner(recorded_run, page_script, entries, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    pinned, asked = entries
    store = recorded_run.store
    at = _open(page_script)
    keys = [b.key for b in at.button if (b.key or "").startswith(faq.OPEN_PREFIX)]
    assert keys == [faq.open_key(pinned), faq.open_key(asked)]
    assert at.button(key=faq.open_key(pinned)).label == store.get_run(pinned)["question"]
    text = _text(at)
    assert "Checked by a person" in text and "Asked 4 times" in text  # the first ask + 3 served


def test_faq_search_filters(recorded_run, page_script, entries):
    pinned, asked = entries
    assert "descent" not in recorded_run.store.get_run(asked)["question"].lower()
    at = _open(page_script)
    at.text_input(key=faq.SEARCH_KEY).set_value("gradient DESCENT").run()
    assert not at.exception
    keys = [b.key for b in at.button if (b.key or "").startswith(faq.OPEN_PREFIX)]
    assert keys == [faq.open_key(pinned)]
    at.text_input(key=faq.SEARCH_KEY).set_value("zebra crossings").run()
    assert "No answer matches" in _html(at)


def test_opening_an_answer_shows_it_free(recorded_run, page_script, entries, monkeypatch):
    pinned, _asked = entries
    store = recorded_run.store
    counted = []
    monkeypatch.setattr(access, "record_new_question", lambda **k: counted.append(1))
    before = len(store.list_runs(limit=10_000))
    at = _open(page_script)

    at.button(key=faq.open_key(pinned)).click().run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-seal verified" in html and "Sources cited" in html
    assert "from cache" in _text(at)
    assert len(store.list_runs(limit=10_000)) == before and counted == []
    assert ac.get_entry(store, ac.normalize_question(store.get_run(pinned)["question"]))["hits"] == 0

    at.button(key=faq.BACK_KEY).click().run()
    assert not at.exception
    assert faq.open_key(pinned) in [b.key for b in at.button]
    assert "pi-seal" not in _html(at)


def test_a_visitor_sees_only_pinned_answers(recorded_run, page_script, entries):
    """Privacy: another person's unreviewed question is never listed publicly."""
    pinned, asked = entries
    at = _open(page_script)
    keys = [b.key for b in at.button if (b.key or "").startswith(faq.OPEN_PREFIX)]
    assert keys == [faq.open_key(pinned)]
    assert recorded_run.store.get_run(asked)["question"] not in " ".join(b.label for b in at.button)


def test_a_visitor_cannot_open_an_unpinned_answer(recorded_run, page_script, entries):
    _pinned, asked = entries
    at = page_script("faq")
    at.session_state[faq.OPEN_KEY] = asked
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "pi-seal" not in _html(at)
    assert faq.OPEN_KEY not in at.session_state


def test_only_unpinned_answers_means_an_empty_public_faq(recorded_run, page_script):
    other = recorded_run.seed["run_ids"]["answered"][-1]
    seed_entry(recorded_run.store, other, hits=5)
    at = _open(page_script)
    assert "No answers yet" in _html(at)
    assert not [b for b in at.button if (b.key or "").startswith(faq.OPEN_PREFIX)]


def test_faq_entries_pinned_only(recorded_run, entries):
    pinned, asked = entries
    store = recorded_run.store
    assert [e["run_id"] for e in ac.faq_entries(store)] == [pinned, asked]
    assert [e["run_id"] for e in ac.faq_entries(store, pinned_only=True)] == [pinned]
    assert ac.is_public_run(store, asked) is True
    assert ac.is_public_run(store, asked, pinned_only=True) is False
    assert ac.is_public_run(store, pinned, pinned_only=True) is True
