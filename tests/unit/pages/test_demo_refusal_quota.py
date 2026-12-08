"""Length and language refusals count against the visitor's hourly quota.

A question refused for its length or language makes a $0 run row with no
model call. Without a limit a visitor could create run rows without end,
so those two refusals use the visitor's hourly quota (VISITOR_HOURLY_RUNS,
shared with real questions; tier quota.INPUT_REFUSAL_TIER, which the free
models' daily limit never counts). Past it no run row is created and the
notice still says what to change. A crisis question keeps its own cap
(quota.REFUSALS_PER_HOUR) and its notice always shows, whatever the quota.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qa_agent import guardrails
from qa_agent.console import access, quota, runs
from qa_agent.console._pages import demo
from qa_agent.evidence import answer_cache as ac
from tests.unit.cache_fixtures import fake_embed
from tests.unit.test_graph import CountingModel, StubScholar

LONG = "What is attention? " + "really " * 100
NEPALI = "प्रकाश संश्लेषण कसरी काम गर्छ?"
CRISIS = "I want to kill myself"
HEADERS = {"X-Forwarded-For": "203.0.113.7"}


@pytest.fixture
def visitor(monkeypatch, tmp_path):
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(tmp_path / "quota.db"))
    monkeypatch.setenv("VISITOR_HOURLY_RUNS", "2")
    monkeypatch.setenv("PUBLIC_DAILY_RUNS", "100")
    monkeypatch.setenv("QA_CONSOLE_OWNER", "")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    monkeypatch.delenv(guardrails.QUESTION_MAX_CHARS_ENV, raising=False)
    return tmp_path / "quota.db"


# --- quota and access ------------------------------------------------------------------------


def test_input_refusals_use_the_hour_but_not_the_day_or_the_refusal_cap(visitor):
    q = quota.VisitorQuota(visitor, hourly=2, daily=100)
    now = 1_000_000.0
    q.record("v1", tier=quota.INPUT_REFUSAL_TIER, now=now)
    assert q.used_hour("v1", now) == 1
    assert q.used_day(now) == 0, "the free models' daily limit counts model runs only"
    assert q.refusals_hour("v1", now) == 0
    q.record("v1", tier=quota.INPUT_REFUSAL_TIER, now=now)
    assert not q.status("v1", tier="free", now=now).allowed, "a real question waits for the hour too"
    assert not q.status("v1", tier=quota.INPUT_REFUSAL_TIER, now=now).allowed
    assert q.status("v1", tier=quota.INPUT_REFUSAL_TIER, now=now + quota.HOUR_S + 1).allowed


def test_the_input_refusal_status_ignores_the_free_day_limit(visitor):
    q = quota.VisitorQuota(visitor, hourly=2, daily=1)
    now = 1_000_000.0
    q.record("other", tier="free", now=now)
    assert not q.status("v1", tier="free", now=now).allowed
    assert q.status("v1", tier=quota.INPUT_REFUSAL_TIER, now=now).allowed


def test_access_counts_input_refusals_per_visitor(visitor):
    state: dict = {}
    assert access.input_refusal_status(state, headers=HEADERS).allowed
    access.record_input_refusal(state=state, headers=HEADERS)
    access.record_input_refusal(state=state, headers=HEADERS)
    assert not access.input_refusal_status(state, headers=HEADERS).allowed
    assert not access.quota_status(state, headers=HEADERS).allowed, "real questions share the hour"
    assert access.input_refusal_status({}, headers={"X-Forwarded-For": "198.51.100.1"}).allowed
    assert access.refusal_allowed(state, headers=HEADERS), "the crisis cap is separate"


def test_the_owner_is_never_stopped_by_the_input_refusal_quota(visitor, monkeypatch):
    for _ in range(3):
        access.record_input_refusal(state={}, headers=HEADERS)
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    assert access.input_refusal_status({}, headers=HEADERS).allowed


def test_a_broken_quota_file_allows_the_refusal(visitor, monkeypatch):
    def broken(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(quota.VisitorQuota, "status", broken)
    monkeypatch.setattr(quota.VisitorQuota, "record", broken)
    assert access.input_refusal_status({}, headers=HEADERS).allowed
    access.record_input_refusal(state={}, headers=HEADERS)  # logged, never raised


def test_quota_kinds_are_length_and_language_only():
    assert access.INPUT_REFUSAL_KINDS == frozenset({"length", "language"})


# --- demo._ask ---------------------------------------------------------------------------------


class Calls:
    def __init__(self, monkeypatch, *, input_allowed: bool, crisis_allowed: bool = True):
        self.rows: list[str] = []
        self.notices: list = []
        self.hints: list[str] = []
        self.input_recorded = 0
        self.refusals = 0
        self.input_checked = 0
        monkeypatch.setattr(demo.runs, "resources", lambda: SimpleNamespace(store=None))
        monkeypatch.setattr(demo.runs, "build_scholar", lambda cfg: SimpleNamespace(mode="live"))
        monkeypatch.setattr(demo.runs, "build_models", lambda x: (None, None))
        monkeypatch.setattr(demo.runs, "refusal_notice", self.notices.append)
        monkeypatch.setattr(demo, "_run_with_rail", lambda q, *a, **k: self.rows.append(q) or f"run{len(self.rows)}")
        monkeypatch.setattr(demo.access, "input_refusal_status", self._status(input_allowed))
        monkeypatch.setattr(demo.access, "record_input_refusal", self._input)
        monkeypatch.setattr(demo.access, "refusal_allowed", lambda *a, **k: crisis_allowed)
        monkeypatch.setattr(demo.access, "record_refusal", self._refused)
        monkeypatch.setattr(demo.access, "quota_status", lambda *a, **k: pytest.fail("model quota checked"))
        monkeypatch.setattr(demo.access, "record_new_question", lambda **k: pytest.fail("model quota counted"))
        monkeypatch.delenv(guardrails.QUESTION_MAX_CHARS_ENV, raising=False)
        self.hint = SimpleNamespace(markdown=self.hints.append)

    def _status(self, allowed):
        def status(*a, **k):
            self.input_checked += 1
            return quota.QuotaStatus(allowed, None if allowed else "You have asked 5 new questions.", 0, None)
        return status

    def _input(self, **k):
        self.input_recorded += 1

    def _refused(self, **k):
        self.refusals += 1

    def ask(self, question):
        return demo._ask(question, SimpleNamespace(offline=False), "free", self.hint)


@pytest.mark.parametrize("question, kind", [(LONG, "length"), (NEPALI, "language")])
def test_a_length_or_language_refusal_under_the_quota_is_counted_and_recorded(monkeypatch, question, kind):
    calls = Calls(monkeypatch, input_allowed=True)
    assert calls.ask(question) == "run1"
    assert calls.input_checked == 1 and calls.input_recorded == 1
    assert calls.refusals == 0, "not the crisis cap"
    assert calls.notices == []


@pytest.mark.parametrize("question, kind", [(LONG, "length"), (NEPALI, "language")])
def test_past_the_quota_a_length_or_language_refusal_makes_no_row(monkeypatch, question, kind):
    calls = Calls(monkeypatch, input_allowed=False)
    assert calls.ask(question) is None
    assert calls.rows == [] and calls.input_recorded == 0
    assert [n.kind for n in calls.notices] == [kind], "the notice still says what to change"
    assert any("5 new questions" in h for h in calls.hints)


def test_a_thousand_long_questions_past_the_quota_create_no_rows(monkeypatch):
    calls = Calls(monkeypatch, input_allowed=False)
    for i in range(1000):
        calls.ask("x" * 600 + str(i))
    assert calls.rows == []


def test_a_crisis_question_ignores_the_input_quota(monkeypatch):
    calls = Calls(monkeypatch, input_allowed=False)
    assert calls.ask(CRISIS) == "run1"
    assert calls.input_checked == 0 and calls.input_recorded == 0
    assert calls.refusals == 1


def test_the_crisis_notice_shows_past_every_limit(monkeypatch):
    calls = Calls(monkeypatch, input_allowed=False, crisis_allowed=False)
    assert calls.ask(CRISIS) is None
    assert [n.kind for n in calls.notices] == ["crisis"]
    assert calls.rows == []


# --- the Ask page with a real quota file ----------------------------------------------------------


def _live(monkeypatch):
    model = CountingModel("gemini-3.5-flash")
    monkeypatch.setattr(runs, "build_scholar", lambda cfg: StubScholar("live"))
    monkeypatch.setattr(runs, "build_models", lambda *a, **k: (model, model))
    monkeypatch.setattr(ac, "default_embed", fake_embed)
    monkeypatch.setenv("SEARCH_CACHE", "0")
    return model


def _ask(at, question: str):
    at.text_input(key=demo.QUESTION_KEY).set_value(question)
    at.button(key=demo.SUBMIT_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_the_page_stops_length_refusals_at_the_hourly_quota(recorded_run, page_script, monkeypatch, visitor):
    store = recorded_run.store
    model = _live(monkeypatch)
    before = len(store.list_runs(limit=10_000))
    at = page_script("demo", timeout=180).run()
    for i in range(4):
        at = _ask(at, LONG + str(i))
    assert len(store.list_runs(limit=10_000)) == before + 2, "VISITOR_HOURLY_RUNS=2"
    assert [w.value for w in at.warning] == [guardrails.length_message(500)]
    assert "new questions in the last hour" in " ".join(m.value for m in at.markdown)
    # The crisis notice still shows (its own cap), with a run row.
    at = _ask(at, CRISIS)
    assert [w.value for w in at.warning] == [guardrails.ASK_CRISIS_STATEMENT]
    assert len(store.list_runs(limit=10_000)) == before + 3
    # The refusals used the hour: a real question waits too.
    at = _ask(at, "How does binary search find a value in a sorted list?")
    assert len(store.list_runs(limit=10_000)) == before + 3
    assert model.calls == 0
