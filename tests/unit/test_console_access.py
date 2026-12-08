"""Public access (console/access.py, C3): free models for visitors, Claude
after a password, the owner by env flag or owner password, a lockout after
five wrong passwords, the visitor quota, and which runs a session may open.

The pure functions take a plain dict as the session state; the sidebar box
is driven through AppTest. Passwords here are test placeholders.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from qa_agent.console import access, quota

CLAUDE_PW = "claude-test-placeholder"
OWNER_PW = "owner-test-placeholder"
NOW = 1_800_000_000.0


@pytest.fixture
def passwords(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", CLAUDE_PW)
    monkeypatch.setenv("QA_OWNER_PASSWORD", OWNER_PW)
    monkeypatch.setenv("QA_CONSOLE_OWNER", "")
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(tmp_path / "quota.db"))
    monkeypatch.setenv("VISITOR_HOURLY_RUNS", "2")
    monkeypatch.setenv("PUBLIC_DAILY_RUNS", "3")


# --- tier and owner ----------------------------------------------------------------


def test_public_session_is_free(passwords):
    state: dict = {}
    assert access.current_tier(state) == "free"
    assert access.is_owner(state) is False


def test_env_owner_is_claude_by_default(passwords, monkeypatch):
    # local use: the flag counts only while no password is configured
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    assert access.current_tier({}) == "claude"
    assert access.is_owner({}) is True


def test_claude_password_unlocks_claude_not_owner(passwords):
    state: dict = {}
    assert access.try_unlock(CLAUDE_PW, state, now=NOW) == "claude"
    assert access.current_tier(state) == "claude"
    assert access.is_owner(state) is False
    with pytest.raises(access.OwnerRequired):
        access.require_owner("Saving", state)


def test_owner_password_unlocks_owner_and_claude(passwords):
    state: dict = {}
    assert access.try_unlock(OWNER_PW, state, now=NOW) == "owner"
    assert access.is_owner(state) is True
    assert access.current_tier(state) == "claude"
    access.require_owner("Saving", state)


def test_lock_returns_to_free(passwords):
    state: dict = {}
    access.try_unlock(OWNER_PW, state, now=NOW)
    access.lock(state)
    assert access.current_tier(state) == "free" and not access.is_owner(state)


@pytest.mark.parametrize("given", ["", "wrong", CLAUDE_PW + " ", CLAUDE_PW.upper()])
def test_wrong_passwords_do_not_unlock(given, passwords):
    state: dict = {}
    assert access.try_unlock(given, state, now=NOW) == "wrong"
    assert access.current_tier(state) == "free"


def test_no_configured_password_never_unlocks(monkeypatch):
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    state: dict = {}
    assert access.try_unlock("", state, now=NOW) == "off"
    assert access.try_unlock("anything", state, now=NOW) == "off"
    assert access.current_tier(state) == "free"
    assert access.unlock_enabled() is False


def test_five_wrong_tries_lock_the_box_for_fifteen_minutes(passwords):
    state: dict = {}
    for _ in range(5):
        assert access.try_unlock("nope", state, now=NOW) == "wrong"
    # locked: even the right password is not checked
    assert access.try_unlock(CLAUDE_PW, state, now=NOW + 60) == "locked"
    assert access.current_tier(state) == "free"
    assert access.lockout_remaining(state, now=NOW + 60) == pytest.approx(15 * 60 - 60)
    # after fifteen minutes the box opens again
    assert access.try_unlock(CLAUDE_PW, state, now=NOW + 15 * 60 + 1) == "claude"


def test_a_success_resets_the_wrong_try_count(passwords):
    state: dict = {}
    for _ in range(4):
        access.try_unlock("nope", state, now=NOW)
    access.try_unlock(CLAUDE_PW, state, now=NOW)
    access.lock(state)
    for _ in range(4):
        assert access.try_unlock("nope", state, now=NOW) == "wrong"
    assert access.try_unlock(CLAUDE_PW, state, now=NOW) == "claude"


def test_the_password_is_never_kept_in_session_state(passwords):
    state: dict = {}
    access.try_unlock(CLAUDE_PW, state, now=NOW)
    access.try_unlock("wrong-one", state, now=NOW)
    assert CLAUDE_PW not in repr(state) and "wrong-one" not in repr(state)


# --- can_view_run -------------------------------------------------------------------


def test_can_view_run_session_runs_and_owner(passwords, monkeypatch):
    state: dict = {}
    access.remember_run("r1", state)
    monkeypatch.setattr(access, "_is_public_run", lambda store, run_id: False)
    assert access.can_view_run(None, "r1", state) is True
    assert access.can_view_run(None, "r2", state) is False
    assert access.can_view_run(None, "", state) is False
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    assert access.can_view_run(None, "r2", state) is False  # a password is set: the flag is ignored
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    assert access.can_view_run(None, "r2", state) is True


def test_can_view_run_allows_public_cached_runs(passwords, monkeypatch):
    seen = []
    monkeypatch.setattr(access, "_is_public_run",
                        lambda store, run_id: seen.append((store, run_id)) or run_id == "pub")
    assert access.can_view_run("STORE", "pub", {}) is True
    assert access.can_view_run("STORE", "priv", {}) is False
    assert ("STORE", "pub") in seen


def test_is_public_run_failure_means_no(passwords, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "qa_agent.evidence.answer_cache", None)  # import fails
    assert access._is_public_run(object(), "x") is False


# --- quota through access -----------------------------------------------------------


def test_quota_for_a_free_visitor(passwords):
    state: dict = {}
    headers = {"X-Forwarded-For": "203.0.113.9"}
    assert access.quota_status(state, headers=headers).allowed
    access.record_new_question(state=state, headers=headers)
    access.record_new_question(state=state, headers=headers)
    st = access.quota_status(state, headers=headers)
    assert not st.allowed and st.remaining_hour == 0
    # a new browser session from the same address is the same visitor
    assert not access.quota_status({}, headers=headers).allowed


def test_cached_answers_never_count(passwords):
    state: dict = {}
    for _ in range(5):
        access.record_new_question(cached=True, state=state, headers={})
    assert access.quota_status(state, headers={}).remaining_hour == 2
    assert quota.VisitorQuota().row_count() == 0


def test_unlocked_claude_skips_the_visitor_limit_but_still_counts(passwords, monkeypatch):
    monkeypatch.setattr(access, "_claude_ready", lambda: True)  # Claude has budget today
    state: dict = {}
    access.try_unlock(CLAUDE_PW, state, now=NOW)
    for _ in range(4):
        access.record_new_question(state=state, headers={})
    assert access.quota_status(state, headers={}).allowed
    assert quota.VisitorQuota().row_count() == 4
    access.lock(state)
    assert not access.quota_status(state, headers={}).allowed  # back on free: the hour is used


def test_the_free_day_limit_covers_all_visitors(passwords):
    for i in range(3):
        access.record_new_question(state={}, headers={"X-Forwarded-For": f"198.51.100.{i}"})
    st = access.quota_status({}, headers={"X-Forwarded-For": "198.51.100.99"})
    assert not st.allowed and st.remaining_day == 0


def test_sessions_without_headers_share_one_visitor(passwords):
    """A reload (a new session) is the same visitor, so it gets no fresh allowance."""
    state: dict = {}
    assert access.visitor_key(state, headers={}) == access.visitor_key(state, headers={})
    assert access.visitor_key(state, headers={}) == access.visitor_key({}, headers={})


# --- the sidebar box ----------------------------------------------------------------


def _unlock_script():
    import streamlit as st

    from qa_agent.console import access

    access.render_claude_unlock()
    st.session_state["tier"] = access.current_tier()
    st.session_state["owner"] = access.is_owner()


def _box(at):
    return " ".join([c.value for c in at.sidebar.caption] + [m.value for m in at.sidebar.markdown]
                    + [e.value for e in at.sidebar.error] + [w.value for w in at.sidebar.warning])


def test_sidebar_box_unlocks_and_locks(passwords):
    at = AppTest.from_function(_unlock_script).run()
    assert not at.exception
    assert at.session_state["tier"] == "free"
    at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).set_value(CLAUDE_PW)
    at.sidebar.button(key=access.UNLOCK_BUTTON_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["tier"] == "claude" and at.session_state["owner"] is False
    assert "Using Claude" in _box(at)
    assert CLAUDE_PW not in _box(at)
    assert not at.sidebar.text_input  # the field is gone once unlocked
    at.sidebar.button(key=access.LOCK_BUTTON_KEY).click().run()
    assert at.session_state["tier"] == "free"


def test_sidebar_box_wrong_password_then_lockout(passwords):
    at = AppTest.from_function(_unlock_script).run()
    for _ in range(5):
        at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).set_value("nope")
        at.sidebar.button(key=access.UNLOCK_BUTTON_KEY).click().run()
        assert not at.exception
        assert "nope" not in _box(at)
    assert at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).disabled
    assert "Too many wrong passwords" in _box(at)
    assert at.session_state["tier"] == "free"


def test_sidebar_box_owner_password(passwords):
    at = AppTest.from_function(_unlock_script).run()
    at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).set_value(OWNER_PW)
    at.sidebar.button(key=access.UNLOCK_BUTTON_KEY).click().run()
    assert not at.exception
    assert at.session_state["owner"] is True and at.session_state["tier"] == "claude"


def test_sidebar_box_is_hidden_without_passwords(monkeypatch):
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    at = AppTest.from_function(_unlock_script).run()
    assert not at.exception
    assert len(at.sidebar.children) == 0
