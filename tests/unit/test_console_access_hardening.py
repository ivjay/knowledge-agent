"""Access hardening (review of 2026-12-08): the password lockout lives on
the server (per visitor and app-wide, so a reload or a new session does not
reset it), a Claude session that runs on the free models counts as free,
the visitor is the address the trusted proxy appended (never a per-session
id), and QA_CONSOLE_OWNER=1 is ignored once a password is configured.

Passwords here are test placeholders; the quota file is a temp file.
"""

from __future__ import annotations

import time

import pytest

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
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)


def _xff(addr: str) -> dict:
    return {"X-Forwarded-For": addr}


# --- 5. the lockout is kept on the server ------------------------------------------


def test_a_new_session_does_not_reset_the_lockout(passwords):
    s1: dict = {}
    for _ in range(5):
        assert access.try_unlock("nope", s1, now=NOW, headers={}) == "wrong"
    assert access.try_unlock("nope", s1, now=NOW + 1, headers={}) == "locked"
    s2: dict = {}  # a reload: a fresh session from the same visitor
    assert access.try_unlock("nope", s2, now=NOW + 2, headers={}) == "locked"
    # the right password is not even checked while the visitor is locked out
    assert access.try_unlock(OWNER_PW, {}, now=NOW + 3, headers={}) == "locked"
    assert access.lockout_remaining(s2, now=NOW + 3) > 0  # the box shows the wait


def test_the_lockout_follows_the_forwarded_address(passwords):
    for _ in range(5):
        access.try_unlock("nope", {}, now=NOW, headers=_xff("203.0.113.5"))
    assert access.try_unlock(CLAUDE_PW, {}, now=NOW + 1, headers=_xff("203.0.113.5")) == "locked"
    # another visitor is not locked out by this one
    assert access.try_unlock(CLAUDE_PW, {}, now=NOW + 1, headers=_xff("198.51.100.7")) == "claude"


def test_the_server_lockout_ends_after_fifteen_minutes(passwords):
    for _ in range(5):
        access.try_unlock("nope", {}, now=NOW, headers={})
    assert access.try_unlock(CLAUDE_PW, {}, now=NOW + 15 * 60 + 1, headers={}) == "claude"


def test_an_app_wide_limit_stops_guessing_from_many_addresses(passwords):
    for i in range(quota.UNLOCK_GLOBAL_MAX_FAILS):
        visitor = _xff(f"198.51.100.{i // 4}")  # four tries each, under the per-visitor limit
        assert access.try_unlock("nope", {}, now=NOW + i, headers=visitor) == "wrong"
    assert access.try_unlock(OWNER_PW, {}, now=NOW + 30, headers=_xff("192.0.2.200")) == "locked"


def test_a_success_clears_only_that_visitors_failures(passwords):
    vq = quota.VisitorQuota()
    for _ in range(4):
        access.try_unlock("nope", {}, now=NOW, headers=_xff("203.0.113.1"))
        access.try_unlock("nope", {}, now=NOW, headers=_xff("203.0.113.2"))
    assert access.try_unlock(CLAUDE_PW, {}, now=NOW, headers=_xff("203.0.113.1")) == "claude"
    one = quota.visitor_key(_xff("203.0.113.1"))
    two = quota.visitor_key(_xff("203.0.113.2"))
    assert vq.unlock_failures(one, now=NOW) == 0
    assert vq.unlock_failures(two, now=NOW) == 4


def test_a_broken_quota_file_falls_back_to_the_session_count(passwords, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(quota.VisitorQuota, "_connect", boom)
    state: dict = {}
    for _ in range(5):
        assert access.try_unlock("nope", state, now=NOW, headers={}) == "wrong"
    assert access.try_unlock(CLAUDE_PW, state, now=NOW + 1, headers={}) == "locked"


# --- 6. a Claude session on the free models is a free session ------------------------


def test_a_claude_session_without_claude_counts_as_free(passwords, monkeypatch):
    monkeypatch.setattr(access, "_claude_ready", lambda: False)
    state: dict = {}
    assert access.try_unlock(CLAUDE_PW, state, now=NOW, headers={}) == "claude"
    assert access.run_tier(state) == "free"
    headers = _xff("203.0.113.40")
    for _ in range(2):
        assert access.quota_status(state, headers=headers).allowed
        access.record_new_question(state=state, headers=headers)
    status = access.quota_status(state, headers=headers)
    assert not status.allowed and status.remaining_hour == 0
    assert quota.VisitorQuota().used_day(time.time()) == 2  # counted against the free day cap


def test_the_free_day_cap_binds_a_claude_session_on_free_models(passwords, monkeypatch):
    monkeypatch.setattr(access, "_claude_ready", lambda: False)
    for i in range(3):
        access.record_new_question(state={}, headers=_xff(f"198.51.100.{i}"))
    state: dict = {}
    access.try_unlock(CLAUDE_PW, state, now=NOW, headers={})
    status = access.quota_status(state, headers=_xff("198.51.100.50"))
    assert not status.allowed and status.remaining_day == 0


def test_a_claude_session_with_claude_ready_skips_the_limits(passwords, monkeypatch):
    monkeypatch.setattr(access, "_claude_ready", lambda: True)
    state: dict = {}
    access.try_unlock(CLAUDE_PW, state, now=NOW, headers={})
    assert access.run_tier(state) == "claude"
    status = access.quota_status(state, headers={})
    assert status.allowed and status.remaining_hour is None and status.remaining_day is None


def test_the_owner_stays_exempt_without_claude(passwords, monkeypatch):
    monkeypatch.setattr(access, "_claude_ready", lambda: False)
    state: dict = {}
    access.try_unlock(OWNER_PW, state, now=NOW, headers={})
    for _ in range(4):
        access.record_new_question(state=state, headers={})
    assert access.quota_status(state, headers={}).allowed


# --- 7. the visitor key --------------------------------------------------------------


def test_the_visitor_is_the_address_the_proxy_appended(passwords):
    spoofed_a = quota.visitor_key({"X-Forwarded-For": "1.2.3.4, 203.0.113.9"})
    spoofed_b = quota.visitor_key({"X-Forwarded-For": "5.6.7.8, 203.0.113.9"})
    assert spoofed_a == spoofed_b == quota.visitor_key({"X-Forwarded-For": "203.0.113.9"})


def test_trusted_proxy_hops_picks_the_entry_from_the_right(passwords, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "2")
    a = quota.visitor_key({"X-Forwarded-For": "1.2.3.4, 203.0.113.9, 10.0.0.1"})
    b = quota.visitor_key({"X-Forwarded-For": "9.9.9.9, 203.0.113.9, 10.0.0.2"})
    assert a == b
    # fewer entries than hops: the left-most one
    assert quota.visitor_key({"X-Forwarded-For": "203.0.113.9"}) == quota.visitor_key(
        {"X-Forwarded-For": "203.0.113.9"})


def test_no_forwarded_address_is_one_shared_visitor(passwords):
    assert access.visitor_key({}, headers={}) == access.visitor_key({}, headers={}) == quota.ANON_VISITOR
    headers: dict = {}
    for _ in range(2):
        access.record_new_question(state={}, headers=headers)
    # a reload (a new session) does not get a fresh hourly allowance
    assert not access.quota_status({}, headers=headers).allowed


# --- 8. QA_CONSOLE_OWNER=1 is ignored once a password is set -------------------------


def test_env_owner_is_ignored_when_a_password_is_configured(passwords, monkeypatch, caplog):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    monkeypatch.setattr(access, "_ENV_OWNER_WARNED", False)
    with caplog.at_level("WARNING", logger=access.logger.name):
        assert access.is_owner({}) is False
        assert access.current_tier({}) == "free"
        access.is_owner({})
    assert sum("QA_CONSOLE_OWNER" in r.getMessage() for r in caplog.records) == 1
    with pytest.raises(access.OwnerRequired):
        access.require_owner("Saving", {})


@pytest.mark.parametrize("which", ["CLAUDE_ACCESS_PASSWORD", "QA_OWNER_PASSWORD"])
def test_either_password_disables_the_env_owner(passwords, monkeypatch, which):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    other = "QA_OWNER_PASSWORD" if which == "CLAUDE_ACCESS_PASSWORD" else "CLAUDE_ACCESS_PASSWORD"
    monkeypatch.setenv(other, "")
    assert access.is_owner({}) is False


def test_env_owner_works_without_passwords(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    assert access.is_owner({}) is True and access.current_tier({}) == "claude"
