"""Visitor quota for the hosted app: how many new questions may start.

Two limits, both read from config.AccessConfig:

* per visitor: VISITOR_HOURLY_RUNS new questions in any rolling hour
  (default 5). Owner and Claude-unlocked sessions skip it (Claude has its
  own daily dollar budget), but their runs are still recorded.
* free models, all visitors together: PUBLIC_DAILY_RUNS new free-tier
  questions per UTC day (default 150).

Only new runs are recorded (access.record_new_question); a cached answer
never counts. A question a guardrail refuses before any model call makes a
$0 run row, so refusals are limited too, or a visitor could fill the run
table:

* too long or not English: the visitor's hourly limit above, shared with
  real questions (rows with tier INPUT_REFUSAL_TIER; the free models' daily
  limit never counts them). access.input_refusal_status /
  record_input_refusal.
* crisis: its own cap, REFUSALS_PER_HOUR per visitor in any rolling hour
  (rows with tier REFUSAL_TIER, which no other limit counts), so the
  crisis notice never waits for the question quota; past the cap the
  notice still shows, with no run row.

The owner skips both. The counters live in a small SQLite file of their own
(QA_AGENT_QUOTA_DB, default data/visitor_quota.db), never in the evidence
database.

A visitor (visitor_key) is the X-Forwarded-For address the trusted proxy
appended: the TRUSTED_PROXY_HOPS-th entry from the right (env, default 1,
the right-most) of every X-Forwarded-For line joined (forwarded_for; a
proxy may add its own line), so no address is stored. The hash is an HMAC
keyed with VISITOR_HASH_KEY (or, when unset, a key derived from
QA_OWNER_PASSWORD): this file is pushed to the data repo and kept in its
history, and an unkeyed hash of an IPv4 address is reversed by brute
force in hours. Rotating the key unlinks the old rows. The entries to its
left are whatever the client sent, so they never pick the visitor. Without the
header every request is one shared visitor (ANON_VISITOR), so a reload
never brings a fresh allowance.

The same file keeps the wrong passwords typed into the unlock box
(access.try_unlock), so a reload or a new session does not reset the
lockout: a visitor is locked out for UNLOCK_LOCKOUT_S seconds after
UNLOCK_MAX_TRIES wrong passwords, and the box is locked for everyone while
UNLOCK_GLOBAL_MAX_FAILS wrong passwords fall in UNLOCK_GLOBAL_WINDOW_S.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qa_agent.config import UNLOCK_LOCKOUT_S, UNLOCK_MAX_TRIES, AccessConfig

HOUR_S = 3600.0
# Guardrail refusals a visitor may record in any rolling hour (their own
# counter: tier REFUSAL_TIER, never part of the model quota).
REFUSALS_PER_HOUR = 20
REFUSAL_TIER = "refused"
# Length and language refusals: counted in the visitor's hour (used_hour),
# never in the free models' day (used_day counts tier "free" only).
INPUT_REFUSAL_TIER = "refused_input"
# Rows older than this are deleted on each write.
KEEP_S = 3 * 24 * 3600.0
# The visitor when no X-Forwarded-For address arrived: one for all of them.
ANON_VISITOR = "anon"
TRUSTED_PROXY_HOPS_ENV = "TRUSTED_PROXY_HOPS"
# The secret that keys the visitor hash (see the module docstring).
VISITOR_HASH_KEY_ENV = "VISITOR_HASH_KEY"
# Wrong passwords from all visitors together that lock the box for everyone.
UNLOCK_GLOBAL_MAX_FAILS = 20
UNLOCK_GLOBAL_WINDOW_S = 15 * 60.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS visitor_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    visitor TEXT NOT NULL,
    tier TEXT NOT NULL,
    at REAL NOT NULL,
    day TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS visitor_runs_visitor_at ON visitor_runs (visitor, at);
CREATE INDEX IF NOT EXISTS visitor_runs_day_tier ON visitor_runs (day, tier);
CREATE TABLE IF NOT EXISTS unlock_failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    visitor TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS unlock_failures_visitor_at ON unlock_failures (visitor, at);
CREATE INDEX IF NOT EXISTS unlock_failures_at ON unlock_failures (at);
"""


@dataclass(frozen=True)
class QuotaStatus:
    """Whether a new question may start now, and why not.

    ``remaining_hour`` is None when the visitor limit does not apply (owner
    or Claude session); ``remaining_day`` is None when the free models'
    daily limit does not apply (a Claude run).
    """

    allowed: bool
    reason: str | None
    remaining_hour: int | None
    remaining_day: int | None


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).date().isoformat()


def forwarded_for(headers: Mapping[str, Any] | None) -> str:
    """Every X-Forwarded-For line, left to right, joined with ", ".
    Streamlit keeps repeated lines apart (StreamlitHeaders.get_all); a
    plain mapping may hold the name in several cases."""
    if not headers:
        return ""
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        values = list(get_all("X-Forwarded-For") or [])
    else:
        values = [v for k, v in headers.items() if str(k).lower() == "x-forwarded-for"]
    return ", ".join(str(v).strip() for v in values if v and str(v).strip())


def _hash_key() -> bytes:
    """VISITOR_HASH_KEY, else a key derived from QA_OWNER_PASSWORD (never
    the password itself), else a fixed local key (a laptop pushes nothing)."""
    secret = (os.getenv(VISITOR_HASH_KEY_ENV) or "").strip()
    if secret:
        return secret.encode()
    owner = (os.getenv("QA_OWNER_PASSWORD") or "").strip()
    if owner:
        return hmac.new(owner.encode(), b"qa-agent visitor hash key v1", hashlib.sha256).digest()
    return b"qa-visitor"


def _proxy_hops() -> int:
    """TRUSTED_PROXY_HOPS as a count of at least 1 (1 when unset or unreadable)."""
    try:
        return max(1, int((os.getenv(TRUSTED_PROXY_HOPS_ENV) or "1").strip()))
    except ValueError:
        return 1


def visitor_key(headers: Mapping[str, Any] | None, session_id: str = "") -> str:
    """The visitor: the X-Forwarded-For address the trusted proxy appended
    (the TRUSTED_PROXY_HOPS-th from the right, or the left-most when there
    are fewer), hashed; ANON_VISITOR without one. ``session_id`` is no
    longer used (a reload would reset the limit) and kept for callers."""
    entries = [e.strip() for e in forwarded_for(headers).split(",") if e.strip()]
    if not entries:
        return ANON_VISITOR
    address = entries[max(0, len(entries) - _proxy_hops())]
    return "ip:" + hmac.new(_hash_key(), f"qa-visitor:{address}".encode(), hashlib.sha256).hexdigest()[:32]


def _lock_left(times_desc: list[float], limit: int, window: float, now: float) -> float:
    """Seconds until fewer than ``limit`` of the failure times (newest
    first) fall in the ``window`` seconds before now; 0 when already so."""
    if limit <= 0 or len(times_desc) < limit:
        return 0.0
    return max(0.0, times_desc[limit - 1] + window - now)


class VisitorQuota:
    """The counters in one SQLite file; limits default to AccessConfig."""

    def __init__(self, path: Path | str | None = None, *, hourly: int | None = None,
                 daily: int | None = None):
        cfg = AccessConfig.from_env()
        self.path = Path(path) if path is not None else cfg.quota_db
        self.hourly = cfg.visitor_hourly_runs if hourly is None else int(hourly)
        self.daily = cfg.public_daily_runs if daily is None else int(daily)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.executescript(_SCHEMA)
        return conn

    def _count(self, sql: str, args: tuple) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute(sql, args).fetchone()[0])

    def used_hour(self, visitor: str, now: float) -> int:
        """Runs this visitor started in the hour before ``now``: every tier
        (input refusals included) except the crisis refusals (REFUSAL_TIER)."""
        return self._count("SELECT COUNT(*) FROM visitor_runs WHERE visitor = ? AND at > ? AND tier != ?",
                           (visitor, now - HOUR_S, REFUSAL_TIER))

    def refusals_hour(self, visitor: str, now: float) -> int:
        """Guardrail refusals this visitor recorded in the hour before ``now``."""
        return self._count("SELECT COUNT(*) FROM visitor_runs WHERE visitor = ? AND at > ? AND tier = ?",
                           (visitor, now - HOUR_S, REFUSAL_TIER))

    def refusal_allowed(self, visitor: str, *, now: float | None = None) -> bool:
        """May a refused question from ``visitor`` be recorded as a run now?"""
        now = time.time() if now is None else now
        return self.refusals_hour(visitor, now) < REFUSALS_PER_HOUR

    def used_day(self, now: float) -> int:
        """Free-tier runs started on ``now``'s UTC day, all visitors."""
        return self._count("SELECT COUNT(*) FROM visitor_runs WHERE day = ? AND tier = 'free'",
                           (_utc_day(now),))

    def row_count(self) -> int:
        return self._count("SELECT COUNT(*) FROM visitor_runs", ())

    def status(self, visitor: str, *, tier: str, exempt: bool = False,
               now: float | None = None) -> QuotaStatus:
        """May ``visitor`` start a new ``tier`` question now?

        The free models' day limit applies to every free-tier run; the
        visitor's hourly limit to every session that is not ``exempt``
        (INPUT_REFUSAL_TIER: the hourly limit only).
        """
        now = time.time() if now is None else now
        left_day = max(0, self.daily - self.used_day(now)) if tier == "free" else None
        left_hour = None if exempt else max(0, self.hourly - self.used_hour(visitor, now))
        if left_day == 0:
            return QuotaStatus(False, "The free models have answered all the new questions they "
                               "can today. Try again after midnight UTC, or open an answer "
                               "from the FAQ.", left_hour, left_day)
        if left_hour == 0:
            return QuotaStatus(False, f"You have asked {self.hourly} new questions in the last "
                               "hour. Please try again later; earlier answers stay open.",
                               left_hour, left_day)
        return QuotaStatus(True, None, left_hour, left_day)

    def record(self, visitor: str, *, tier: str, now: float | None = None) -> None:
        """Count one new run for ``visitor`` and drop rows older than KEEP_S."""
        now = time.time() if now is None else now
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO visitor_runs (visitor, tier, at, day) VALUES (?, ?, ?, ?)",
                         (visitor, tier, now, _utc_day(now)))
            conn.execute("DELETE FROM visitor_runs WHERE at < ?", (now - KEEP_S,))

    # --- wrong passwords (access.try_unlock) ---------------------------------------

    def _failure_times(self, now: float, window: float, limit: int, visitor: str | None) -> list[float]:
        sql = "SELECT at FROM unlock_failures WHERE at > ?"
        args: tuple = (now - window,)
        if visitor is not None:
            sql += " AND visitor = ?"
            args += (visitor,)
        with closing(self._connect()) as conn:
            rows = conn.execute(sql + " ORDER BY at DESC LIMIT ?", (*args, max(1, limit))).fetchall()
        return [float(r[0]) for r in rows]

    def unlock_failures(self, visitor: str, *, now: float | None = None) -> int:
        """Wrong passwords from ``visitor`` in the UNLOCK_LOCKOUT_S before now."""
        now = time.time() if now is None else now
        return self._count("SELECT COUNT(*) FROM unlock_failures WHERE visitor = ? AND at > ?",
                           (visitor, now - UNLOCK_LOCKOUT_S))

    def unlock_lockout(self, visitor: str, *, now: float | None = None) -> float:
        """Seconds until ``visitor`` may try a password again (0: now): the
        visitor's own lockout or the app-wide one, whichever is longer."""
        now = time.time() if now is None else now
        own = _lock_left(self._failure_times(now, UNLOCK_LOCKOUT_S, UNLOCK_MAX_TRIES, visitor),
                         UNLOCK_MAX_TRIES, UNLOCK_LOCKOUT_S, now)
        everyone = _lock_left(self._failure_times(now, UNLOCK_GLOBAL_WINDOW_S, UNLOCK_GLOBAL_MAX_FAILS, None),
                              UNLOCK_GLOBAL_MAX_FAILS, UNLOCK_GLOBAL_WINDOW_S, now)
        return max(own, everyone)

    def record_unlock_failure(self, visitor: str, *, now: float | None = None) -> None:
        """Count one wrong password from ``visitor``; drop rows older than KEEP_S."""
        now = time.time() if now is None else now
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO unlock_failures (visitor, at) VALUES (?, ?)", (visitor, now))
            conn.execute("DELETE FROM unlock_failures WHERE at < ?", (now - KEEP_S,))

    def clear_unlock_failures(self, visitor: str) -> None:
        """Forget ``visitor``'s wrong passwords (after a right one)."""
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM unlock_failures WHERE visitor = ?", (visitor,))
