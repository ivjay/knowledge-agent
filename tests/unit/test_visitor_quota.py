"""Visitor quota (console/quota.py): a per-visitor hourly limit on new
questions and a global UTC-day limit on free-tier runs, kept in a small
SQLite file of its own (QA_AGENT_QUOTA_DB; a temp file here)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from qa_agent.config import AccessConfig
from qa_agent.console import quota

NOON = datetime(2026, 12, 8, 12, 0, tzinfo=UTC).timestamp()


@pytest.fixture
def vq(tmp_path):
    return quota.VisitorQuota(tmp_path / "q.db", hourly=3, daily=5)


def test_access_config_reads_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("VISITOR_HOURLY_RUNS", "7")
    monkeypatch.setenv("PUBLIC_DAILY_RUNS", "40")
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(tmp_path / "v.db"))
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "pw-claude")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "pw-owner")
    cfg = AccessConfig.from_env()
    assert (cfg.visitor_hourly_runs, cfg.public_daily_runs) == (7, 40)
    assert cfg.quota_db == tmp_path / "v.db"
    assert cfg.claude_password == "pw-claude" and cfg.owner_password == "pw-owner"
    assert "pw-claude" not in repr(cfg) and "pw-owner" not in repr(cfg)


def test_access_config_defaults(monkeypatch, tmp_path):
    for name in ("VISITOR_HOURLY_RUNS", "PUBLIC_DAILY_RUNS", "QA_AGENT_QUOTA_DB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(tmp_path / "db" / "qa_agent.db"))
    cfg = AccessConfig.from_env()
    assert (cfg.visitor_hourly_runs, cfg.public_daily_runs) == (5, 150)
    # next to the configured database (data/visitor_quota.db by default)
    assert cfg.quota_db == tmp_path / "db" / "visitor_quota.db"


@pytest.mark.parametrize("raw", ["", "abc", "-3"])
def test_bad_limits_fall_back_to_the_defaults(raw, monkeypatch):
    monkeypatch.setenv("VISITOR_HOURLY_RUNS", raw)
    monkeypatch.setenv("PUBLIC_DAILY_RUNS", raw)
    cfg = AccessConfig.from_env()
    assert (cfg.visitor_hourly_runs, cfg.public_daily_runs) == (5, 150)


def test_a_new_visitor_is_allowed(vq):
    st = vq.status("v1", tier="free", now=NOON)
    assert st.allowed and st.reason is None
    assert (st.remaining_hour, st.remaining_day) == (3, 5)


def test_the_hourly_limit_is_per_visitor_and_rolls(vq):
    for i in range(3):
        vq.record("v1", tier="free", now=NOON + i)
    st = vq.status("v1", tier="free", now=NOON + 10)
    assert not st.allowed and st.remaining_hour == 0
    assert "hour" in st.reason
    assert vq.status("v2", tier="free", now=NOON + 10).allowed  # another visitor
    assert vq.status("v1", tier="free", now=NOON + 3601).allowed  # an hour later


def test_the_daily_limit_counts_every_free_visitor(vq):
    for i in range(5):
        vq.record(f"v{i}", tier="free", now=NOON + i)
    st = vq.status("fresh", tier="free", now=NOON + 60)
    assert not st.allowed and st.remaining_day == 0
    assert "today" in st.reason
    # a new UTC day starts again
    tomorrow = (datetime(2026, 12, 9, 0, 0, 1, tzinfo=UTC)).timestamp()
    assert vq.status("fresh", tier="free", now=tomorrow).allowed


def test_claude_runs_count_for_the_visitor_but_not_for_the_free_day(vq):
    for i in range(4):
        vq.record("v1", tier="claude", now=NOON + i)
    free = vq.status("v1", tier="free", now=NOON + 10)
    assert not free.allowed  # the visitor's hour counts every run
    assert free.remaining_day == 5  # the free day counts free runs only
    assert vq.status("v1", tier="claude", exempt=True, now=NOON + 10).allowed


def test_exempt_sessions_skip_the_visitor_limit(vq):
    for i in range(3):
        vq.record("owner", tier="claude", now=NOON + i)
    st = vq.status("owner", tier="claude", exempt=True, now=NOON + 10)
    assert st.allowed and st.remaining_hour is None and st.remaining_day is None


def test_the_free_day_still_applies_to_an_exempt_free_run(vq):
    for i in range(5):
        vq.record(f"v{i}", tier="free", now=NOON + i)
    assert not vq.status("owner", tier="free", exempt=True, now=NOON + 10).allowed


def test_zero_limits_block_new_questions(tmp_path):
    vq = quota.VisitorQuota(tmp_path / "q.db", hourly=0, daily=0)
    assert not vq.status("v", tier="free", now=NOON).allowed


def test_old_rows_are_pruned(vq):
    vq.record("v1", tier="free", now=NOON - timedelta(days=5).total_seconds())
    vq.record("v1", tier="free", now=NOON)
    assert vq.row_count() == 1


def test_the_quota_file_lives_where_the_config_says(monkeypatch, tmp_path):
    path = tmp_path / "sub" / "quota.db"
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(path))
    vq = quota.VisitorQuota()
    vq.record("v", tier="free", now=NOON)
    assert path.exists()


def test_visitor_key_uses_the_proxy_appended_ip_hashed(monkeypatch):
    """The right-most X-Forwarded-For entry is the one the trusted proxy
    appended; the ones to its left are the client's to invent."""
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    a = quota.visitor_key({"X-Forwarded-For": "10.0.0.1, 203.0.113.7"}, "sess-1")
    b = quota.visitor_key({"x-forwarded-for": "203.0.113.7"}, "sess-2")
    assert a == b and "203.0.113.7" not in a
    assert quota.visitor_key({"X-Forwarded-For": "198.51.100.1"}, "sess-1") != a


def test_visitor_key_without_a_forwarded_ip_is_one_shared_visitor():
    """Never a per-session id: a reload would reset the hourly limit."""
    assert quota.visitor_key({}, "sess-1") == quota.visitor_key(None, "sess-1") == quota.ANON_VISITOR
    assert quota.visitor_key({}, "sess-1") == quota.visitor_key({}, "sess-2")
    assert quota.visitor_key({"X-Forwarded-For": "  "}, "sess-1") == quota.ANON_VISITOR


def _old_unkeyed(address: str) -> str:
    import hashlib

    return "ip:" + hashlib.sha256(f"qa-visitor:{address}".encode()).hexdigest()[:32]


def test_visitor_key_is_keyed_with_a_server_secret(monkeypatch):
    """The quota file is pushed to the dataset and kept in its history: a
    key anyone can recompute from a public prefix would let a reader
    brute-force every stored IP. With a secret, nobody without it can."""
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    monkeypatch.setenv("VISITOR_HASH_KEY", "secret-one")
    one = quota.visitor_key({"X-Forwarded-For": "203.0.113.57"})
    assert one.startswith("ip:") and one != _old_unkeyed("203.0.113.57")
    assert quota.visitor_key({"X-Forwarded-For": "203.0.113.57"}) == one  # stable
    monkeypatch.setenv("VISITOR_HASH_KEY", "secret-two")
    assert quota.visitor_key({"X-Forwarded-For": "203.0.113.57"}) != one  # rotation unlinks history


def test_visitor_key_falls_back_to_a_key_derived_from_the_owner_password(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    monkeypatch.delenv("VISITOR_HASH_KEY", raising=False)
    monkeypatch.setenv("QA_OWNER_PASSWORD", "owner-pass")
    key = quota.visitor_key({"X-Forwarded-For": "203.0.113.57"})
    assert key != _old_unkeyed("203.0.113.57")
    assert "owner-pass" not in key
    monkeypatch.setenv("QA_OWNER_PASSWORD", "other-pass")
    assert quota.visitor_key({"X-Forwarded-For": "203.0.113.57"}) != key


def test_visitor_key_reads_every_forwarded_for_line(monkeypatch):
    """A client line plus a proxy line (kept apart by Streamlit): the key is
    the proxy's entry, not whatever the client sent first."""
    from streamlit.runtime.context import StreamlitHeaders

    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    real = quota.visitor_key({"X-Forwarded-For": "203.0.113.7"})
    for spoof in ("6.6.6.1", "6.6.6.2"):
        headers = StreamlitHeaders([("X-Forwarded-For", spoof), ("X-Forwarded-For", "203.0.113.7")])
        assert quota.forwarded_for(headers) == f"{spoof}, 203.0.113.7"
        assert quota.visitor_key(headers) == real
    # A plain mapping with differently cased duplicate names is joined too.
    assert quota.forwarded_for({"x-forwarded-for": "1.1.1.1", "X-Forwarded-For": "203.0.113.7"}) == \
        "1.1.1.1, 203.0.113.7"
    assert quota.forwarded_for(None) == ""
