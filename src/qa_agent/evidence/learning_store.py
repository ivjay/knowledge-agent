"""Learning tables: quiz items and attempts, spaced-review cards, level-fit
ratings, roadmaps, their steps and the learner's progress on them.

``ensure_schema(conn)`` creates the tables with CREATE TABLE IF NOT EXISTS
(idempotent, safe on an old database another process has open).
``EvidenceStore.__init__`` calls it; every function here also calls it once
per store, so the tables exist even before that wiring lands. When the
``level_fit`` table is created for the first time, the old level-fit rows
kept in ``quiz_results`` ("[level fit] run <id>") are copied over; the
originals are left where they are.

Every function takes an ``EvidenceStore`` or a ``sqlite3.Connection``.
Times are ISO-8601 UTC strings, so they compare as text.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

QUIZ_KINDS = ("mcq", "short")
ATTEMPT_METHODS = ("choice", "exact", "fuzzy", "model", "empty")
ATTEMPT_CONTEXTS = ("quiz", "review")
ROADMAP_STATUSES = ("ready", "partial", "fallback")
STEP_STATUSES = ("todo", "doing", "done", "skipped")
LEVEL_FIT_PREFIX = "[level fit] run "
MASTERED_BOX = 3

_TABLES = ("quiz_items", "quiz_attempts", "review_cards", "level_fit", "roadmaps",
           "roadmap_steps", "roadmap_progress")

_LEARNING_SCHEMA = """\
CREATE TABLE IF NOT EXISTS quiz_items (
    id                  TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL DEFAULT '',
    profile_id          TEXT NOT NULL DEFAULT 'default',
    topic               TEXT NOT NULL DEFAULT '',
    concept             TEXT NOT NULL DEFAULT '',
    kind                TEXT NOT NULL CHECK (kind IN ('mcq', 'short')),
    question            TEXT NOT NULL,
    options_json        TEXT NOT NULL DEFAULT '[]',
    answer_index        INTEGER,
    answer              TEXT NOT NULL DEFAULT '',
    accept_json         TEXT NOT NULL DEFAULT '[]',
    quote               TEXT NOT NULL DEFAULT '',
    passage_id          TEXT NOT NULL DEFAULT '',
    explanation         TEXT NOT NULL DEFAULT '',
    explanation_checked INTEGER NOT NULL DEFAULT 0,
    difficulty          INTEGER NOT NULL DEFAULT 3,
    level               INTEGER NOT NULL DEFAULT 3,
    model               TEXT NOT NULL DEFAULT '',
    prompt_version      TEXT NOT NULL DEFAULT '',
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quiz_items_run ON quiz_items(run_id);
CREATE INDEX IF NOT EXISTS idx_quiz_items_profile_topic ON quiz_items(profile_id, topic);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id            TEXT PRIMARY KEY,
    item_id       TEXT NOT NULL,
    profile_id    TEXT NOT NULL,
    run_id        TEXT NOT NULL DEFAULT '',
    given         TEXT NOT NULL DEFAULT '',
    chosen_index  INTEGER,
    correct       INTEGER NOT NULL DEFAULT 0,
    method        TEXT NOT NULL DEFAULT '',
    context       TEXT NOT NULL DEFAULT 'quiz',
    answered_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quiz_attempts_profile ON quiz_attempts(profile_id, answered_at);
CREATE INDEX IF NOT EXISTS idx_quiz_attempts_item ON quiz_attempts(item_id);

CREATE TABLE IF NOT EXISTS review_cards (
    profile_id        TEXT NOT NULL,
    item_id           TEXT NOT NULL,
    box               INTEGER NOT NULL DEFAULT 1 CHECK (box BETWEEN 1 AND 5),
    due_at            TEXT NOT NULL,
    last_reviewed_at  TEXT,
    reviews           INTEGER NOT NULL DEFAULT 0,
    lapses            INTEGER NOT NULL DEFAULT 0,
    suspended         INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (profile_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_review_cards_due ON review_cards(profile_id, due_at);

CREATE TABLE IF NOT EXISTS level_fit (
    profile_id  TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    rating      INTEGER NOT NULL,
    rated_at    TEXT NOT NULL,
    PRIMARY KEY (profile_id, run_id)
);

CREATE TABLE IF NOT EXISTS roadmaps (
    id              TEXT PRIMARY KEY,
    profile_id      TEXT NOT NULL DEFAULT 'default',
    goal            TEXT NOT NULL DEFAULT '',
    topic           TEXT NOT NULL DEFAULT '',
    level           INTEGER NOT NULL DEFAULT 3,
    status          TEXT NOT NULL DEFAULT 'ready',
    model           TEXT NOT NULL DEFAULT '',
    prompt_version  TEXT NOT NULL DEFAULT '',
    sources_json    TEXT NOT NULL DEFAULT '{}',
    candidates_json TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_roadmaps_profile ON roadmaps(profile_id, created_at);

CREATE TABLE IF NOT EXISTS roadmap_steps (
    id                 TEXT PRIMARY KEY,
    roadmap_id         TEXT NOT NULL,
    seq                INTEGER NOT NULL,
    concept            TEXT NOT NULL DEFAULT '',
    concept_ref        TEXT NOT NULL DEFAULT '',
    description        TEXT NOT NULL DEFAULT '',
    description_url    TEXT NOT NULL DEFAULT '',
    prerequisites_json TEXT NOT NULL DEFAULT '[]',
    resources_json     TEXT NOT NULL DEFAULT '[]',
    UNIQUE (roadmap_id, seq)
);

CREATE TABLE IF NOT EXISTS roadmap_progress (
    profile_id  TEXT NOT NULL,
    step_id     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'todo',
    mastery     REAL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (profile_id, step_id)
);
"""

# Leitner boxes: days until the card is due again.
BOX_DAYS = {1: 1, 2: 3, 3: 7, 4: 16, 5: 35}


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime | None = None) -> str:
    """ISO-8601 UTC text (a naive datetime is taken as UTC)."""
    moment = moment or now_utc()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {r[0] for r in rows}


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the learning tables when missing; copy old level-fit rows once.

    Only CREATE ... IF NOT EXISTS and INSERT, so a database another
    process has open is never rewritten. Does nothing when every table is
    already there.
    """
    existing = _existing_tables(conn)
    if all(t in existing for t in _TABLES):
        return
    conn.executescript(_LEARNING_SCHEMA)
    if "level_fit" not in existing and "quiz_results" in existing:
        _copy_old_level_fit(conn)
    conn.commit()


def _copy_old_level_fit(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT profile_id, question, answer, answered_at FROM quiz_results "
        "WHERE question LIKE ? ORDER BY answered_at, rowid",
        (LEVEL_FIT_PREFIX + "%",),
    ).fetchall()
    for profile_id, question, answer, answered_at in rows:
        run_id = str(question)[len(LEVEL_FIT_PREFIX):].strip()
        try:
            rating = int(answer)
        except (TypeError, ValueError):
            continue
        if run_id and 1 <= rating <= 5:
            conn.execute(
                "INSERT OR REPLACE INTO level_fit (profile_id, run_id, rating, rated_at) VALUES (?, ?, ?, ?)",
                (profile_id, run_id, rating, answered_at),
            )


def _conn(store_or_conn: Any) -> sqlite3.Connection:
    """The connection of a store (schema ensured once per store) or a raw one."""
    if isinstance(store_or_conn, sqlite3.Connection):
        ensure_schema(store_or_conn)
        return store_or_conn
    conn = getattr(store_or_conn, "_conn", None)
    if not isinstance(conn, sqlite3.Connection):
        raise TypeError("expected an EvidenceStore or a sqlite3.Connection")
    if not getattr(store_or_conn, "_learning_schema_ready", False):
        ensure_schema(conn)
        try:
            store_or_conn._learning_schema_ready = True
        except AttributeError:  # pragma: no cover - a store with __slots__
            pass
    return conn


def _rows(cursor: sqlite3.Cursor) -> list[dict]:
    names = [d[0] for d in cursor.description or ()]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _one(cursor: sqlite3.Cursor) -> dict | None:
    rows = _rows(cursor)
    return rows[0] if rows else None


def _loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        value = json.loads(raw or "")
    except (TypeError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


# ---------------------------------------------------------------------------
# Quiz items and attempts
# ---------------------------------------------------------------------------


def _decode_item(row: dict) -> dict:
    row = dict(row)
    row["options"] = [str(o) for o in _loads(row.pop("options_json", "[]"), [])]
    row["accept"] = [str(a) for a in _loads(row.pop("accept_json", "[]"), [])]
    row["explanation_checked"] = bool(row.get("explanation_checked"))
    return row


def add_quiz_items(
    store: Any,
    items: Iterable[dict],
    *,
    run_id: str = "",
    profile_id: str = "default",
    topic: str = "",
    level: int = 3,
    model: str = "",
    prompt_version: str = "",
) -> list[str]:
    """Insert quiz items (one transaction); returns their ids in order."""
    conn = _conn(store)
    ids: list[str] = []
    created = iso()
    with conn:
        for item in items:
            kind = item.get("kind") if item.get("kind") in QUIZ_KINDS else "short"
            iid = str(item.get("id") or _new_id())
            conn.execute(
                "INSERT INTO quiz_items (id, run_id, profile_id, topic, concept, kind, question, "
                "options_json, answer_index, answer, accept_json, quote, passage_id, explanation, "
                "explanation_checked, difficulty, level, model, prompt_version, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    iid, run_id or "", profile_id, item.get("topic") or topic, str(item.get("concept") or ""),
                    kind, str(item.get("question") or ""), json.dumps(list(item.get("options") or [])),
                    item.get("answer_index") if kind == "mcq" else None, str(item.get("answer") or ""),
                    json.dumps(list(item.get("accept") or [])), str(item.get("quote") or ""),
                    str(item.get("passage_id") or ""), str(item.get("explanation") or ""),
                    int(bool(item.get("explanation_checked"))), int(item.get("difficulty") or level),
                    int(level), model or "", str(prompt_version or ""), created,
                ),
            )
            ids.append(iid)
    return ids


def get_quiz_items(store: Any, run_id: str, profile_id: str | None = None) -> list[dict]:
    """The quiz items made for a run, in the order they were written."""
    conn = _conn(store)
    sql = "SELECT * FROM quiz_items WHERE run_id = ?"
    params: list = [run_id]
    if profile_id is not None:
        sql += " AND profile_id = ?"
        params.append(profile_id)
    return [_decode_item(r) for r in _rows(conn.execute(sql + " ORDER BY created_at, rowid", params))]


def get_quiz_item(store: Any, item_id: str) -> dict | None:
    row = _one(_conn(store).execute("SELECT * FROM quiz_items WHERE id = ?", (item_id,)))
    return _decode_item(row) if row else None


def add_attempt(
    store: Any,
    *,
    item_id: str,
    profile_id: str,
    correct: bool,
    method: str,
    run_id: str = "",
    given: str = "",
    chosen_index: int | None = None,
    context: str = "quiz",
    answered_at: str | None = None,
) -> str:
    if method not in ATTEMPT_METHODS:
        raise ValueError(f"method must be one of {ATTEMPT_METHODS}, got {method!r}")
    if context not in ATTEMPT_CONTEXTS:
        raise ValueError(f"context must be one of {ATTEMPT_CONTEXTS}, got {context!r}")
    conn = _conn(store)
    aid = _new_id()
    with conn:
        conn.execute(
            "INSERT INTO quiz_attempts (id, item_id, profile_id, run_id, given, chosen_index, correct, "
            "method, context, answered_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (aid, item_id, profile_id, run_id or "", given or "", chosen_index, int(bool(correct)),
             method, context, answered_at or iso()),
        )
    return aid


def get_attempts(store: Any, profile_id: str, *, item_id: str | None = None, run_id: str | None = None,
                 topic: str | None = None, limit: int = 500) -> list[dict]:
    """Attempts, newest first, each with its item's topic and passage_id."""
    sql = ("SELECT a.*, i.topic AS topic, i.passage_id AS passage_id, i.kind AS kind "
           "FROM quiz_attempts a LEFT JOIN quiz_items i ON a.item_id = i.id WHERE a.profile_id = ?")
    params: list = [profile_id]
    for column, value in (("a.item_id", item_id), ("a.run_id", run_id), ("i.topic", topic)):
        if value is not None:
            sql += f" AND {column} = ?"
            params.append(value)
    sql += " ORDER BY a.answered_at DESC, a.rowid DESC LIMIT ?"
    params.append(int(limit))
    return _rows(_conn(store).execute(sql, params))


# ---------------------------------------------------------------------------
# Review cards (Leitner boxes)
# ---------------------------------------------------------------------------


def get_card(store: Any, profile_id: str, item_id: str) -> dict | None:
    return _one(_conn(store).execute(
        "SELECT * FROM review_cards WHERE profile_id = ? AND item_id = ?", (profile_id, item_id)))


def upsert_card(
    store: Any,
    profile_id: str,
    item_id: str,
    *,
    box: int,
    due_at: str,
    last_reviewed_at: str | None = None,
    reviews: int = 0,
    lapses: int = 0,
    suspended: bool = False,
) -> None:
    conn = _conn(store)
    with conn:
        conn.execute(
            "INSERT INTO review_cards (profile_id, item_id, box, due_at, last_reviewed_at, reviews, lapses, "
            "suspended) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(profile_id, item_id) DO UPDATE SET box = excluded.box, due_at = excluded.due_at, "
            "last_reviewed_at = excluded.last_reviewed_at, reviews = excluded.reviews, "
            "lapses = excluded.lapses, suspended = excluded.suspended",
            (profile_id, item_id, max(1, min(5, int(box))), due_at, last_reviewed_at, int(reviews),
             int(lapses), int(bool(suspended))),
        )


def due_cards(store: Any, profile_id: str, now: datetime | str | None = None, limit: int = 10) -> list[dict]:
    """Cards due at ``now`` (not suspended), oldest due first, each joined
    with its quiz item (options and accept decoded)."""
    moment = now if isinstance(now, str) else iso(now)
    rows = _rows(_conn(store).execute(
        "SELECT c.profile_id AS card_profile_id, c.box, c.due_at, c.last_reviewed_at, c.reviews, c.lapses, "
        "c.suspended, i.* FROM review_cards c JOIN quiz_items i ON c.item_id = i.id "
        "WHERE c.profile_id = ? AND c.suspended = 0 AND c.due_at <= ? "
        "ORDER BY c.due_at, i.id LIMIT ?",
        (profile_id, moment, int(limit)),
    ))
    return [_decode_item(r) for r in rows]


def card_counts(store: Any, profile_id: str, now: datetime | None = None) -> dict[str, int]:
    """{"due_now", "due_week", "total"}: cards due now, due within 7 days
    (including now) and all active cards."""
    moment = now or now_utc()
    conn = _conn(store)
    week = iso(moment + timedelta(days=7))
    row = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN due_at <= ? THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN due_at <= ? THEN 1 ELSE 0 END) FROM review_cards WHERE profile_id = ? AND suspended = 0",
        (iso(moment), week, profile_id),
    ).fetchone()
    return {"total": int(row[0] or 0), "due_now": int(row[1] or 0), "due_week": int(row[2] or 0)}


def topic_mastery(store: Any, profile_id: str, recent: int = 5) -> dict[str, dict]:
    """Per topic: {"cards", "mastered", "mastery", "attempts", "recent_accuracy"}.

    mastery = share of the topic's cards in box MASTERED_BOX or higher;
    recent_accuracy = share correct of the last ``recent`` attempts (None
    when there are none).
    """
    conn = _conn(store)
    out: dict[str, dict] = {}
    for topic, cards, mastered in conn.execute(
        "SELECT i.topic, COUNT(*), SUM(CASE WHEN c.box >= ? THEN 1 ELSE 0 END) FROM review_cards c "
        "JOIN quiz_items i ON c.item_id = i.id WHERE c.profile_id = ? AND c.suspended = 0 GROUP BY i.topic",
        (MASTERED_BOX, profile_id),
    ).fetchall():
        cards, mastered = int(cards or 0), int(mastered or 0)
        out[str(topic)] = {"cards": cards, "mastered": mastered,
                           "mastery": (mastered / cards) if cards else 0.0,
                           "attempts": 0, "recent_accuracy": None}
    attempts: dict[str, list[int]] = {}
    for topic, correct in conn.execute(
        "SELECT i.topic, a.correct FROM quiz_attempts a JOIN quiz_items i ON a.item_id = i.id "
        "WHERE a.profile_id = ? ORDER BY a.answered_at DESC, a.rowid DESC",
        (profile_id,),
    ).fetchall():
        attempts.setdefault(str(topic), []).append(int(correct or 0))
    for topic, marks in attempts.items():
        row = out.setdefault(topic, {"cards": 0, "mastered": 0, "mastery": 0.0,
                                     "attempts": 0, "recent_accuracy": None})
        row["attempts"] = len(marks)
        last = marks[:recent]
        row["recent_accuracy"] = sum(last) / len(last) if last else None
    return out


# ---------------------------------------------------------------------------
# Level fit
# ---------------------------------------------------------------------------


def set_level_fit(store: Any, profile_id: str, run_id: str, rating: int) -> None:
    rating = int(rating)
    if not 1 <= rating <= 5:
        raise ValueError("rating must be 1-5")
    conn = _conn(store)
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO level_fit (profile_id, run_id, rating, rated_at) VALUES (?, ?, ?, ?)",
            (profile_id, run_id, rating, iso()),
        )


def get_level_fit(store: Any, profile_id: str, run_id: str) -> int | None:
    row = _conn(store).execute(
        "SELECT rating FROM level_fit WHERE profile_id = ? AND run_id = ?", (profile_id, run_id)
    ).fetchone()
    return int(row[0]) if row else None


# ---------------------------------------------------------------------------
# Roadmaps
# ---------------------------------------------------------------------------


def _decode_roadmap(row: dict | None) -> dict | None:
    if row is None:
        return None
    row = dict(row)
    row["sources"] = _loads(row.pop("sources_json", "{}"), {})
    row["candidates"] = _loads(row.pop("candidates_json", "{}"), {})
    return row


def add_roadmap(
    store: Any,
    *,
    profile_id: str,
    goal: str,
    topic: str,
    level: int,
    status: str,
    steps: list[dict],
    model: str = "",
    prompt_version: str = "",
    sources: Any = None,
    candidates: Any = None,
) -> str:
    """Insert the roadmap and its steps in one transaction; returns its id.

    Each step: {concept, concept_ref, description, description_url,
    prerequisites (list of seq), resources (list of dicts)}; seq is the
    position (0-based) unless given."""
    if status not in ROADMAP_STATUSES:
        raise ValueError(f"status must be one of {ROADMAP_STATUSES}, got {status!r}")
    conn = _conn(store)
    rid = _new_id()
    with conn:
        conn.execute(
            "INSERT INTO roadmaps (id, profile_id, goal, topic, level, status, model, prompt_version, "
            "sources_json, candidates_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rid, profile_id, goal or "", topic or "", int(level), status, model or "", str(prompt_version or ""),
             json.dumps(sources if sources is not None else {}, default=str),
             json.dumps(candidates if candidates is not None else {}, default=str), iso()),
        )
        for pos, step in enumerate(steps):
            conn.execute(
                "INSERT INTO roadmap_steps (id, roadmap_id, seq, concept, concept_ref, description, "
                "description_url, prerequisites_json, resources_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(step.get("id") or _new_id()), rid, int(step.get("seq", pos)), str(step.get("concept") or ""),
                 str(step.get("concept_ref") or ""), str(step.get("description") or ""),
                 str(step.get("description_url") or ""), json.dumps(list(step.get("prerequisites") or [])),
                 json.dumps(list(step.get("resources") or []), default=str)),
            )
    return rid


def get_roadmap(store: Any, roadmap_id: str) -> dict | None:
    return _decode_roadmap(_one(_conn(store).execute("SELECT * FROM roadmaps WHERE id = ?", (roadmap_id,))))


def latest_roadmap(
    store: Any,
    profile_id: str,
    *,
    topic: str | None = None,
    level: int | None = None,
    max_age_days: float | None = None,
    now: datetime | None = None,
    status: str | None = None,
) -> dict | None:
    """The newest roadmap of the profile (for that topic, level and status,
    no older than max_age_days, when given)."""
    found = find_roadmaps(store, profile_id, topic=topic, level=level, max_age_days=max_age_days, now=now,
                          status=status, limit=1)
    return found[0] if found else None


def find_roadmaps(
    store: Any,
    profile_id: str,
    *,
    topic: str | None = None,
    level: int | None = None,
    max_age_days: float | None = None,
    now: datetime | None = None,
    status: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """The profile's roadmaps, newest first (for that topic, level and
    status, no older than max_age_days, when given)."""
    sql = "SELECT * FROM roadmaps WHERE profile_id = ?"
    params: list = [profile_id]
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    if topic is not None:
        sql += " AND lower(topic) = lower(?)"
        params.append(topic)
    if level is not None:
        sql += " AND level = ?"
        params.append(int(level))
    if max_age_days is not None:
        sql += " AND created_at >= ?"
        params.append(iso((now or now_utc()) - timedelta(days=max_age_days)))
    sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
    params.append(int(limit))
    return [_decode_roadmap(r) for r in _rows(_conn(store).execute(sql, params))]


def list_roadmaps(store: Any, profile_id: str, limit: int = 20) -> list[dict]:
    rows = _rows(_conn(store).execute(
        "SELECT * FROM roadmaps WHERE profile_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
        (profile_id, int(limit)),
    ))
    return [_decode_roadmap(r) for r in rows]


def count_roadmaps_since(store: Any, since: datetime) -> int:
    row = _conn(store).execute("SELECT COUNT(*) FROM roadmaps WHERE created_at >= ?", (iso(since),)).fetchone()
    return int(row[0] or 0)


def get_roadmap_steps(store: Any, roadmap_id: str, profile_id: str | None = None) -> list[dict]:
    """The steps in order, JSON decoded; with ``profile_id`` each step also
    carries that learner's "status" (default "todo") and "mastery"."""
    rows = _rows(_conn(store).execute(
        "SELECT * FROM roadmap_steps WHERE roadmap_id = ? ORDER BY seq", (roadmap_id,)))
    progress = {}
    if profile_id is not None and rows:
        marks = ",".join("?" for _ in rows)
        progress = {r["step_id"]: r for r in _rows(_conn(store).execute(
            f"SELECT * FROM roadmap_progress WHERE profile_id = ? AND step_id IN ({marks})",
            [profile_id] + [r["id"] for r in rows]))}
    out = []
    for row in rows:
        row["prerequisites"] = [int(p) for p in _loads(row.pop("prerequisites_json", "[]"), [])
                                if isinstance(p, int) or str(p).isdigit()]
        row["resources"] = [r for r in _loads(row.pop("resources_json", "[]"), []) if isinstance(r, dict)]
        if profile_id is not None:
            mark = progress.get(row["id"]) or {}
            row["status"] = mark.get("status") or "todo"
            row["mastery"] = mark.get("mastery")
        out.append(row)
    return out


def set_step_status(store: Any, profile_id: str, step_id: str, status: str,
                    mastery: float | None = None) -> None:
    if status not in STEP_STATUSES:
        raise ValueError(f"status must be one of {STEP_STATUSES}, got {status!r}")
    conn = _conn(store)
    with conn:
        conn.execute(
            "INSERT INTO roadmap_progress (profile_id, step_id, status, mastery, updated_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(profile_id, step_id) DO UPDATE SET status = excluded.status, "
            "mastery = COALESCE(excluded.mastery, roadmap_progress.mastery), updated_at = excluded.updated_at",
            (profile_id, step_id, status, mastery, iso()),
        )
