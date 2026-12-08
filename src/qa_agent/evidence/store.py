"""SQLite evidence store for runs (with their answers), passages, claims,
answer reviews, eval results, the learning library, profiles, practitioner
advice, controls, books and the per-node process record of every run
(run_steps). The learning tables of evidence.learning_store are created on
the same connection when that module is present.

The posts table of the retired social-post pipeline is kept, unused, so
old runs still show their post (get_post / get_posts are read-only).

Every schema change is idempotent: tables are created with CREATE TABLE IF
NOT EXISTS and columns added later are checked with PRAGMA table_info, so an
existing data/qa_agent.db keeps working when the store is opened.

The database runs in WAL mode with a 5 s busy timeout, so a page polling
run_steps while a pipeline thread writes them never sees "database is
locked".
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from qa_agent.config import get_settings

RESOURCE_STATUSES = ("pending", "ingested", "failed")
# Run statuses that mean "an answer was given". "answered" is the only one
# the pipeline writes now; the others are rows of the retired post pipeline
# (evidence.runview.STATUS_ALIASES shows them as answered).
ANSWERED_STATUSES = ("answered", "awaiting_approval", "not_publishable")
# The answer review queue: answered runs of these origins with no review
# yet. Eval runs are left out unless asked for, so the owner's queue is not
# flooded by eval runs (Review, the nav count and Monitor all count through
# list_review_queue / count_review_queue).
REVIEW_ORIGINS = ("manual", "x_mention")
EVAL_ORIGIN = "eval"
# A human verdict on an answer (answer_reviews.verdict).
ANSWER_VERDICTS = ("correct", "partly_correct", "wrong")
RUN_STEP_STATUSES = ("ok", "error")
_STEP_ERROR_MAX_CHARS = 500

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    question      TEXT NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'dry_run',
    status        TEXT NOT NULL DEFAULT 'pending',
    cost          REAL NOT NULL DEFAULT 0.0,
    started_at    TEXT NOT NULL,
    status_reason TEXT
);

CREATE TABLE IF NOT EXISTS passages (
    id            TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs(id),
    source        TEXT NOT NULL,
    tier          INTEGER NOT NULL,
    url           TEXT,
    doi           TEXT,
    title         TEXT NOT NULL DEFAULT '',
    text          TEXT NOT NULL DEFAULT '',
    authors       TEXT NOT NULL DEFAULT '[]',
    year          INTEGER,
    cited_by_count INTEGER NOT NULL DEFAULT 0,
    retrieved_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id            TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs(id),
    text          TEXT NOT NULL,
    passage_ids   TEXT NOT NULL DEFAULT '[]',
    verdict       TEXT NOT NULL DEFAULT 'pending',
    evidence_span TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS posts (
    id            TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs(id),
    text          TEXT NOT NULL,
    target        TEXT NOT NULL DEFAULT 'dry_run',
    state         TEXT NOT NULL DEFAULT 'drafted',
    approver      TEXT,
    published_at  TEXT
);

CREATE TABLE IF NOT EXISTS eval_results (
    run_id        TEXT NOT NULL REFERENCES runs(id),
    question_id   TEXT NOT NULL,
    metric        TEXT NOT NULL,
    value         REAL NOT NULL,
    PRIMARY KEY (run_id, question_id, metric)
);

CREATE TABLE IF NOT EXISTS library_resources (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    url           TEXT NOT NULL,
    type          TEXT NOT NULL,
    topic         TEXT NOT NULL,
    licence       TEXT NOT NULL DEFAULT '',
    licence_url   TEXT,
    description   TEXT NOT NULL DEFAULT '',
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    ingested_at   TEXT
);

CREATE TABLE IF NOT EXISTS library_chunks (
    id            TEXT PRIMARY KEY,
    resource_id   TEXT NOT NULL REFERENCES library_resources(id),
    text          TEXT NOT NULL,
    section       TEXT NOT NULL DEFAULT '',
    sequence      INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS user_profiles (
    id              TEXT PRIMARY KEY,
    goals           TEXT NOT NULL DEFAULT '',
    current_level   INTEGER NOT NULL DEFAULT 1,
    finished_items  TEXT NOT NULL DEFAULT '[]',
    weak_topics     TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS practitioner_advice (
    id              TEXT PRIMARY KEY,
    practitioner    TEXT NOT NULL,
    statement       TEXT NOT NULL,
    source_url      TEXT,
    verified        INTEGER NOT NULL DEFAULT 0,
    topic           TEXT NOT NULL DEFAULT '',
    added_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS controls (
    key           TEXT PRIMARY KEY,
    value         TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quiz_results (
    id            TEXT PRIMARY KEY,
    profile_id    TEXT NOT NULL,
    topic         TEXT NOT NULL DEFAULT '',
    question      TEXT NOT NULL,
    answer        TEXT NOT NULL DEFAULT '',
    correct       INTEGER NOT NULL DEFAULT 0,
    answered_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recommended_books (
    id                 TEXT PRIMARY KEY,
    title              TEXT NOT NULL,
    author             TEXT NOT NULL DEFAULT '',
    recommendation_url TEXT NOT NULL,
    notes              TEXT NOT NULL DEFAULT '',
    added_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_steps (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT NOT NULL REFERENCES runs(id),
    seq           INTEGER NOT NULL,
    node          TEXT NOT NULL,
    attempt       INTEGER NOT NULL DEFAULT 1,
    started_at    TEXT NOT NULL,
    finished_at   TEXT NOT NULL,
    elapsed_s     REAL NOT NULL,
    status        TEXT NOT NULL DEFAULT 'ok',
    error         TEXT,
    model         TEXT,
    output_json   TEXT NOT NULL DEFAULT '{}',
    UNIQUE (run_id, seq)
);

CREATE TABLE IF NOT EXISTS answer_reviews (
    id            TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs(id),
    verdict       TEXT NOT NULL CHECK (verdict IN ('correct', 'partly_correct', 'wrong')),
    note          TEXT NOT NULL DEFAULT '',
    reviewer      TEXT NOT NULL DEFAULT 'owner',
    answer_text   TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_answer_reviews_run ON answer_reviews(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_run_steps_run ON run_steps(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_passages_run ON passages(run_id);
CREATE INDEX IF NOT EXISTS idx_claims_run ON claims(run_id);
CREATE INDEX IF NOT EXISTS idx_posts_run ON posts(run_id);
CREATE INDEX IF NOT EXISTS idx_library_chunks_resource ON library_chunks(resource_id);
CREATE INDEX IF NOT EXISTS idx_advice_practitioner ON practitioner_advice(practitioner);
CREATE INDEX IF NOT EXISTS idx_quiz_profile ON quiz_results(profile_id);

-- Answer cache (evidence.answer_cache): one row per normalized question.
CREATE TABLE IF NOT EXISTS answer_cache (
    key           TEXT PRIMARY KEY,
    question      TEXT NOT NULL,
    run_id        TEXT NOT NULL,
    status        TEXT NOT NULL,
    model_tier    TEXT NOT NULL DEFAULT 'claude',
    embedding     BLOB,
    created_at    TEXT NOT NULL,
    expires_at    TEXT NOT NULL,
    pinned        INTEGER NOT NULL DEFAULT 0,
    hits          INTEGER NOT NULL DEFAULT 0,
    last_hit_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_answer_cache_run ON answer_cache(run_id);
"""

# Columns added after the first release: (table, column, declaration).
# ALTER TABLE ADD COLUMN with NOT NULL needs a non-null default.
_MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("runs", "status_reason", "TEXT"),
    ("runs", "trace_id", "TEXT"),
    ("runs", "finished_at", "TEXT"),
    ("runs", "duration_s", "REAL"),
    ("runs", "draft_at", "TEXT"),
    ("runs", "tool_error_count", "INTEGER"),
    ("runs", "prompt_versions", "TEXT"),
    ("runs", "dataset_version", "TEXT"),
    ("runs", "eval_run_id", "TEXT"),
    ("runs", "origin", "TEXT NOT NULL DEFAULT 'manual'"),
    ("runs", "answer", "TEXT"),
    ("runs", "answer_passage_ids", "TEXT"),
    ("runs", "cost_usd", "REAL"),
    # The source run of a run served from the answer cache (evidence.answer_cache).
    ("runs", "cached_from", "TEXT"),
    ("claims", "kind", "TEXT NOT NULL DEFAULT 'fact'"),
    ("claims", "tier_status", "TEXT NOT NULL DEFAULT ''"),
    ("claims", "tier_note", "TEXT NOT NULL DEFAULT ''"),
    ("posts", "original_text", "TEXT"),
    ("posts", "edited_at", "TEXT"),
    ("posts", "edited_by", "TEXT"),
    ("posts", "published_target", "TEXT"),
    ("posts", "remote_id", "TEXT"),
    ("posts", "decided_at", "TEXT"),
    ("library_chunks", "level", "INTEGER"),
    ("library_chunks", "type", "TEXT"),
    ("library_chunks", "licence", "TEXT"),
    ("library_chunks", "url", "TEXT"),
    ("library_resources", "status", "TEXT NOT NULL DEFAULT 'pending'"),
    ("library_resources", "status_note", "TEXT"),
    ("library_resources", "level", "INTEGER"),
    ("library_resources", "prerequisites", "TEXT NOT NULL DEFAULT '[]'"),
    ("library_resources", "licence_confirmed", "INTEGER"),
)

# Indexes on columns that may have been added by ALTER TABLE: created after
# the migrations, never in _SCHEMA (which runs before them).
_LATE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_runs_eval_run ON runs(eval_run_id)",
    "CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)",
    "CREATE INDEX IF NOT EXISTS idx_posts_state ON posts(state)",
    "CREATE INDEX IF NOT EXISTS idx_eval_results_metric ON eval_results(metric)",
)

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "was", "we", "what", "when", "where", "which", "who", "why", "with", "you",
    "your", "can", "could", "would", "should", "about", "into", "than", "then",
    "they", "their", "there", "these", "those", "work", "works", "used", "use",
    "explain", "describe", "define",
})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MAX_QUERY_TOKENS = 12


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _json_list(value) -> str:
    """A list (or JSON text of one) as JSON text; anything else -> '[]'."""
    if value is None:
        return "[]"
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return "[]"
        return json.dumps(parsed) if isinstance(parsed, list) else "[]"
    if isinstance(value, (list, tuple, set)):
        return json.dumps(list(value))
    return "[]"


def _ensure_learning_schema(conn: sqlite3.Connection) -> None:
    """Create the learning tables (evidence.learning_store) on this
    connection; a no-op while that module does not exist."""
    try:
        from qa_agent.evidence import learning_store
    except ImportError:
        return
    ensure = getattr(learning_store, "ensure_schema", None)
    if callable(ensure):
        ensure(conn)


def tokenize_query(query: str) -> list[str]:
    """Search tokens of a free-text query: lower-cased alphanumerics, no
    stopwords, deduplicated, at most _MAX_QUERY_TOKENS."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall((query or "").lower()):
        if len(tok) < 2 or tok in _STOPWORDS or tok in tokens:
            continue
        tokens.append(tok)
        if len(tokens) >= _MAX_QUERY_TOKENS:
            break
    return tokens


class EvidenceStore:
    """Thin wrapper around SQLite for the QA agent's data."""

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            db_path = get_settings().db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: Streamlit reruns a page on a new thread and
        # the Test page keeps a StepRunner (and its store) in session_state.
        # Python's sqlite3 is built in serialized mode (threadsafety 3), and
        # every method here commits its own statement.
        # timeout=5 + WAL: readers never block the writer and a writer waits
        # up to 5 s for another connection's lock instead of failing.
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=5)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        _ensure_learning_schema(self._conn)

    def _migrate(self) -> None:
        """Bring an existing database up to the current schema.

        CREATE TABLE IF NOT EXISTS leaves old tables alone, so columns added
        later are checked with PRAGMA table_info and added with ALTER TABLE.
        Safe to run on every open. One-off backfills run only when their
        column was just added.
        """
        added = {
            (table, column)
            for table, column, declaration in _MIGRATIONS
            if self._add_column_if_missing(table, column, declaration)
        }
        if ("library_resources", "status") in added:
            # Resources ingested before the status column existed.
            self._conn.execute(
                "UPDATE library_resources SET status = 'ingested' WHERE chunk_count > 0"
            )
        for statement in _LATE_INDEXES:
            self._conn.execute(statement)
        self._conn.commit()

    def _columns(self, table: str) -> set[str]:
        return {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}

    def _add_column_if_missing(self, table: str, column: str, declaration: str) -> bool:
        """Add the column when absent; True when it was added just now.

        Only ALTER TABLE ADD COLUMN, so a database another process has open
        (the console, a recording run) is never rewritten. When two
        processes open it at once, the second ALTER fails with "duplicate
        column name": the column is there, so that is not an error."""
        if column in self._columns(table):
            return False
        try:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" in str(exc).lower():
                return False
            raise
        self._conn.commit()
        return True

    def close(self) -> None:
        self._conn.close()

    # --- runs ---

    def create_run(
        self,
        question: str,
        mode: str = "dry_run",
        origin: str = "manual",
        dataset_version: str | None = None,
        eval_run_id: str | None = None,
    ) -> str:
        run_id = _new_id()
        self._conn.execute(
            "INSERT INTO runs (id, question, mode, started_at, origin, dataset_version, eval_run_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, question, mode, _now(), origin or "manual", dataset_version, eval_run_id),
        )
        self._conn.commit()
        return run_id

    def update_run_status(self, run_id: str, status: str, reason: str | None = None) -> None:
        """Set the run's status and the reason behind it (None clears it)."""
        self._conn.execute(
            "UPDATE runs SET status = ?, status_reason = ? WHERE id = ?",
            (status, reason, run_id),
        )
        self._conn.commit()

    def finish_run(
        self,
        run_id: str,
        status: str,
        reason: str | None = None,
        duration_s: float | None = None,
        tool_error_count: int | None = None,
        cost: float | None = None,
        trace_id: str | None = None,
        prompt_versions: dict | str | None = None,
        draft_at: str | None = None,
        answer: str | None = None,
        answer_passage_ids: Sequence[str] | str | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Record the end of a run: status, reason, finished_at and the
        optional measurements. A None value keeps an earlier one.

        answer is the text the run answered with (status "answered"),
        answer_passage_ids the passages it cites (stored as JSON text) and
        cost_usd the run's measured model spend (NULL = not measured)."""
        if isinstance(prompt_versions, dict):
            prompt_versions = json.dumps(prompt_versions, sort_keys=True)
        if answer_passage_ids is not None:
            answer_passage_ids = _json_list(answer_passage_ids)
        self._conn.execute(
            "UPDATE runs SET status = ?, status_reason = ?, finished_at = ?, "
            "duration_s = COALESCE(?, duration_s), "
            "tool_error_count = COALESCE(?, tool_error_count), "
            "cost = COALESCE(?, cost), "
            "trace_id = COALESCE(?, trace_id), "
            "prompt_versions = COALESCE(?, prompt_versions), "
            "draft_at = COALESCE(?, draft_at), "
            "answer = COALESCE(?, answer), "
            "answer_passage_ids = COALESCE(?, answer_passage_ids), "
            "cost_usd = COALESCE(?, cost_usd) "
            "WHERE id = ?",
            (status, reason, _now(), duration_s, tool_error_count, cost, trace_id,
             prompt_versions, draft_at, answer, answer_passage_ids,
             None if cost_usd is None else float(cost_usd), run_id),
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_runs(
        self,
        limit: int = 50,
        status: str | None = None,
        eval_run_id: str | None = None,
        origin: str | None = None,
    ) -> list[dict]:
        """Newest runs first, optionally filtered by status, eval run or origin."""
        query = "SELECT * FROM runs WHERE 1=1"
        params: list = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if eval_run_id is not None:
            query += " AND eval_run_id = ?"
            params.append(eval_run_id)
        if origin is not None:
            query += " AND origin = ?"
            params.append(origin)
        query += " ORDER BY started_at DESC, rowid DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def list_eval_runs(self) -> list[dict]:
        """One row per eval run: eval_run_id, dataset_version, started_at,
        run_count. Newest first."""
        rows = self._conn.execute(
            "SELECT eval_run_id, MAX(dataset_version) AS dataset_version, "
            "MIN(started_at) AS started_at, COUNT(*) AS run_count "
            "FROM runs WHERE eval_run_id IS NOT NULL "
            "GROUP BY eval_run_id ORDER BY started_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # --- run steps (the per-node process record) ---

    def add_run_step(
        self,
        run_id: str,
        *,
        seq: int,
        node: str,
        attempt: int,
        started_at: str,
        finished_at: str,
        elapsed_s: float,
        output: dict | None = None,
        model: str | None = None,
        status: str = "ok",
        error: str | None = None,
    ) -> int:
        """Record one node execution of a run; returns the row id.

        output is stored as JSON text (non-JSON values become strings);
        error is cut to 500 characters. (run_id, seq) is unique.
        """
        if status not in RUN_STEP_STATUSES:
            raise ValueError(f"status must be one of {RUN_STEP_STATUSES}, got {status!r}")
        cur = self._conn.execute(
            "INSERT INTO run_steps (run_id, seq, node, attempt, started_at, finished_at, "
            "elapsed_s, status, error, model, output_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, int(seq), node, int(attempt), started_at, finished_at, float(elapsed_s),
             status, (error or None) and str(error)[:_STEP_ERROR_MAX_CHARS], model,
             json.dumps(output or {}, default=str)),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_run_steps(self, run_id: str, node: str | None = None) -> list[dict]:
        """A run's steps ordered by seq; each row has "output" (parsed
        output_json, {} when unreadable) beside the table columns."""
        return self.get_steps_for_runs([run_id], node=node).get(run_id, [])

    def get_steps_for_runs(
        self, run_ids: Sequence[str], node: str | None = None
    ) -> dict[str, list[dict]]:
        """{run_id: steps ordered by seq} for many runs in one query (runs
        without steps are absent). Optional node filter."""
        ids = list(dict.fromkeys(run_ids))
        out: dict[str, list[dict]] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            query = (
                f"SELECT * FROM run_steps WHERE run_id IN ({', '.join('?' for _ in chunk)})"
            )
            params: list = list(chunk)
            if node is not None:
                query += " AND node = ?"
                params.append(node)
            query += " ORDER BY run_id, seq"
            for row in self._conn.execute(query, params).fetchall():
                step = dict(row)
                try:
                    parsed = json.loads(step.get("output_json") or "{}")
                except (TypeError, ValueError):
                    parsed = {}
                step["output"] = parsed if isinstance(parsed, dict) else {}
                out.setdefault(step["run_id"], []).append(step)
        return out

    # --- passages ---

    def add_passage(
        self,
        run_id: str,
        source: str,
        tier: int,
        title: str,
        text: str,
        url: str | None = None,
        doi: str | None = None,
        authors: str = "[]",
        year: int | None = None,
        cited_by_count: int = 0,
    ) -> str:
        pid = _new_id()
        self._conn.execute(
            "INSERT INTO passages "
            "(id, run_id, source, tier, url, doi, title, text, authors, year, cited_by_count, retrieved_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pid, run_id, source, tier, url, doi, title, text, authors, year, cited_by_count, _now()),
        )
        self._conn.commit()
        return pid

    def add_passages(self, run_id: str, passages: Sequence[dict]) -> list[str]:
        """Insert a run's passages in one transaction; their ids, in order.

        Each dict takes add_passage's keyword names (source, tier, title,
        text, url, doi, authors, year, cited_by_count); missing optional ones
        get add_passage's defaults. Either every row is stored or none is
        (the error is raised). Rows keep the given order (rowid).
        """
        rows: list[tuple] = []
        ids: list[str] = []
        for p in passages:
            pid = _new_id()
            ids.append(pid)
            rows.append((
                pid, run_id, p["source"], p["tier"], p.get("url"), p.get("doi"), p.get("title"),
                p.get("text"), p.get("authors") or "[]", p.get("year"), p.get("cited_by_count") or 0,
                _now(),
            ))
        if not rows:
            return []
        with self._conn:  # commits, or rolls back on error
            self._conn.executemany(
                "INSERT INTO passages "
                "(id, run_id, source, tier, url, doi, title, text, authors, year, cited_by_count, retrieved_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        return ids

    def get_passages(self, run_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM passages WHERE run_id = ? ORDER BY retrieved_at, rowid",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_passage(self, passage_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM passages WHERE id = ?", (passage_id,)
        ).fetchone()
        return dict(row) if row else None

    def all_passages(self, limit: int = 1000) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM passages ORDER BY retrieved_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- claims ---

    def add_claim(
        self,
        run_id: str,
        text: str,
        passage_ids: str = "[]",
        verdict: str = "pending",
        evidence_span: str = "",
        kind: str | None = "fact",
        tier_status: str | None = "",
        tier_note: str | None = "",
    ) -> str:
        cid = _new_id()
        self._conn.execute(
            "INSERT INTO claims "
            "(id, run_id, text, passage_ids, verdict, evidence_span, kind, tier_status, tier_note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, run_id, text, passage_ids, verdict, evidence_span,
             kind or "fact", tier_status or "", tier_note or ""),
        )
        self._conn.commit()
        return cid

    def get_claims(self, run_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM claims WHERE run_id = ? ORDER BY rowid", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_claims(self, run_id: str) -> None:
        """Remove every claim of a run (verify re-runs after a rewrite)."""
        self._conn.execute("DELETE FROM claims WHERE run_id = ?", (run_id,))
        self._conn.commit()

    def list_claims(self, limit: int = 100, verdict: str | None = None) -> list[dict]:
        """Newest claims across runs, each with its run's question."""
        query = (
            "SELECT c.*, r.question AS question FROM claims c "
            "JOIN runs r ON r.id = c.run_id"
        )
        params: list = []
        if verdict is not None:
            query += " WHERE c.verdict = ?"
            params.append(verdict)
        query += " ORDER BY c.rowid DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # --- posts (retired; read-only, for runs recorded before answers) ---

    def get_post(self, post_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM posts WHERE id = ?", (post_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_posts(self, run_id: str) -> list[dict]:
        """Every post of a run, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM posts WHERE run_id = ? ORDER BY rowid DESC", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- answer review ---

    def _review_origins(self, include_eval: bool, eval_only: bool) -> tuple[str, ...]:
        if eval_only:
            return (EVAL_ORIGIN,)
        return REVIEW_ORIGINS + ((EVAL_ORIGIN,) if include_eval else ())

    def _review_queue_sql(self, select: str, origins: tuple[str, ...]) -> tuple[str, list]:
        statuses = ", ".join("?" for _ in ANSWERED_STATUSES)
        query = (
            f"SELECT {select} FROM runs r WHERE r.status IN ({statuses}) "
            f"AND r.origin IN ({', '.join('?' for _ in origins)}) "
            "AND NOT EXISTS (SELECT 1 FROM answer_reviews a WHERE a.run_id = r.id) "
            # A run served from the answer cache repeats its source run's answer:
            # the source run is the one reviewed.
            "AND r.cached_from IS NULL"
        )
        return query, [*ANSWERED_STATUSES, *origins]

    def list_review_queue(
        self, *, include_eval: bool = False, eval_only: bool = False, limit: int = 10_000
    ) -> list[dict]:
        """Answered runs (ANSWERED_STATUSES) with no answer review yet,
        newest first; each row is the runs row. Eval runs only with
        include_eval (or alone with eval_only)."""
        query, params = self._review_queue_sql("r.*", self._review_origins(include_eval, eval_only))
        query += " ORDER BY r.started_at DESC, r.rowid DESC LIMIT ?"
        rows = self._conn.execute(query, [*params, int(limit)]).fetchall()
        return [dict(r) for r in rows]

    def count_review_queue(self, *, include_eval: bool = False, eval_only: bool = False) -> int:
        """len(list_review_queue(...)) with the same filters, in one query."""
        query, params = self._review_queue_sql("COUNT(*)", self._review_origins(include_eval, eval_only))
        row = self._conn.execute(query, params).fetchone()
        return int(row[0] or 0)

    def add_answer_review(
        self,
        run_id: str,
        verdict: str,
        note: str = "",
        reviewer: str = "owner",
        answer_text: str | None = None,
    ) -> str:
        """Record a human verdict on a run's answer; returns the review id.

        verdict is one of ANSWER_VERDICTS. answer_text is the answer as the
        reviewer saw it (default: runs.answer). Older reviews of the run
        stay as history; the newest one counts."""
        if verdict not in ANSWER_VERDICTS:
            raise ValueError(f"verdict must be one of {ANSWER_VERDICTS}, got {verdict!r}")
        run = self.get_run(run_id)
        if run is None:
            raise ValueError(f"unknown run {run_id!r}")
        if answer_text is None:
            answer_text = run.get("answer") or ""
        rid = _new_id()
        self._conn.execute(
            "INSERT INTO answer_reviews (id, run_id, verdict, note, reviewer, answer_text, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (rid, run_id, verdict, note or "", reviewer or "owner", answer_text, _now()),
        )
        self._conn.commit()
        return rid

    def get_answer_review(self, run_id: str) -> dict | None:
        """The newest review of a run, None when it has none."""
        row = self._conn.execute(
            "SELECT * FROM answer_reviews WHERE run_id = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        return dict(row) if row else None

    def list_answer_reviews(
        self,
        verdict: str | Sequence[str] | None = None,
        origin: str | Sequence[str] | None = None,
        limit: int = 100,
        *,
        run_id: str | None = None,
        latest_only: bool = True,
    ) -> list[dict]:
        """Answer reviews, newest first: each answer_reviews row plus its
        run's question, run_status, origin, eval_run_id and run_started_at.

        latest_only (default) keeps the newest review per run (the one that
        counts), so a verdict filter applies to the current verdict;
        latest_only=False with run_id gives a run's whole history.
        verdict / origin take one value or a sequence (any of)."""
        query = (
            "SELECT a.*, r.question AS question, r.status AS run_status, r.origin AS origin, "
            "r.eval_run_id AS eval_run_id, r.started_at AS run_started_at "
            "FROM answer_reviews a JOIN runs r ON r.id = a.run_id WHERE 1=1"
        )
        params: list = []
        if latest_only:
            query += (
                " AND a.rowid = (SELECT a2.rowid FROM answer_reviews a2 WHERE a2.run_id = a.run_id "
                "ORDER BY a2.created_at DESC, a2.rowid DESC LIMIT 1)"
            )
        if run_id is not None:
            query += " AND a.run_id = ?"
            params.append(run_id)
        for column, value in (("a.verdict", verdict), ("r.origin", origin)):
            if value is None:
                continue
            values = [value] if isinstance(value, str) else list(value)
            if not values:
                return []
            query += f" AND {column} IN ({', '.join('?' for _ in values)})"
            params.extend(values)
        query += " ORDER BY a.created_at DESC, a.rowid DESC LIMIT ?"
        params.append(int(limit))
        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # --- eval results ---

    def add_eval_result(
        self, run_id: str, question_id: str, metric: str, value: float
    ) -> None:
        if value is None:
            raise ValueError("eval_results.value cannot be None; skip metrics that are n/a")
        self._conn.execute(
            "INSERT OR REPLACE INTO eval_results (run_id, question_id, metric, value) "
            "VALUES (?, ?, ?, ?)",
            (run_id, question_id, metric, float(value)),
        )
        self._conn.commit()

    def get_eval_results(self, run_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM eval_results WHERE run_id = ?", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_metric_history(self, metric: str, limit: int = 200) -> list[dict]:
        """Chronological values of one metric with run/eval context."""
        rows = self._conn.execute(
            "SELECT e.run_id, e.question_id, e.metric, e.value, r.started_at, "
            "r.eval_run_id, r.dataset_version FROM eval_results e "
            "JOIN runs r ON r.id = e.run_id WHERE e.metric = ? "
            "ORDER BY r.started_at DESC, r.rowid DESC LIMIT ?",
            (metric, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_eval_run_results(self, eval_run_id: str) -> list[dict]:
        """Every eval_results row of the runs in one eval run."""
        rows = self._conn.execute(
            "SELECT e.run_id, e.question_id, e.metric, e.value, r.question, r.status, "
            "r.started_at, r.dataset_version FROM eval_results e "
            "JOIN runs r ON r.id = e.run_id WHERE r.eval_run_id = ? "
            "ORDER BY e.question_id, e.metric",
            (eval_run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # --- controls ---

    def get_control(self, key: str, default=None):
        row = self._conn.execute(
            "SELECT value FROM controls WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def set_control(self, key: str, value) -> None:
        """Store a control value as text; booleans become "1" / "0"."""
        if isinstance(value, bool):
            text = "1" if value else "0"
        else:
            text = str(value)
        self._conn.execute(
            "INSERT INTO controls (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
            "updated_at = excluded.updated_at",
            (key, text, _now()),
        )
        self._conn.commit()

    # --- library resources ---

    def add_resource(
        self,
        resource_id: str,
        name: str,
        url: str,
        resource_type: str,
        topic: str,
        licence: str = "",
        licence_url: str | None = None,
        description: str = "",
        level: int | None = None,
        prerequisites=None,
        status: str = "pending",
    ) -> str:
        if status not in RESOURCE_STATUSES:
            raise ValueError(f"status must be one of {RESOURCE_STATUSES}, got {status!r}")
        self._conn.execute(
            "INSERT OR REPLACE INTO library_resources "
            "(id, name, url, type, topic, licence, licence_url, description, ingested_at, "
            "level, prerequisites, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (resource_id, name, url, resource_type, topic, licence, licence_url, description,
             _now(), level, _json_list(prerequisites), status),
        )
        self._conn.commit()
        return resource_id

    def get_resource(self, resource_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM library_resources WHERE id = ?", (resource_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_resources(self, topic: str | None = None) -> list[dict]:
        if topic is not None:
            rows = self._conn.execute(
                "SELECT * FROM library_resources WHERE topic = ? ORDER BY name", (topic,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM library_resources ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_resource_chunk_count(self, resource_id: str, count: int) -> None:
        self._conn.execute(
            "UPDATE library_resources SET chunk_count = ? WHERE id = ?",
            (count, resource_id),
        )
        self._conn.commit()

    def update_resource_status(
        self, resource_id: str, status: str, note: str | None = None
    ) -> None:
        if status not in RESOURCE_STATUSES:
            raise ValueError(f"status must be one of {RESOURCE_STATUSES}, got {status!r}")
        if status == "ingested":
            self._conn.execute(
                "UPDATE library_resources SET status = ?, status_note = ?, ingested_at = ? "
                "WHERE id = ?",
                (status, note, _now(), resource_id),
            )
        else:
            self._conn.execute(
                "UPDATE library_resources SET status = ?, status_note = ? WHERE id = ?",
                (status, note, resource_id),
            )
        self._conn.commit()

    def set_licence_confirmed(self, resource_id: str, confirmed: bool | None) -> None:
        """Record whether the licence named in the manifest was seen on the
        licence page (None = not checked)."""
        value = None if confirmed is None else int(bool(confirmed))
        self._conn.execute(
            "UPDATE library_resources SET licence_confirmed = ? WHERE id = ?",
            (value, resource_id),
        )
        self._conn.commit()

    # --- library chunks ---

    def add_chunk(
        self,
        resource_id: str,
        text: str,
        section: str = "",
        sequence: int = 0,
        metadata_json: str = "{}",
        level: int | None = None,
        type: str | None = None,
        licence: str | None = None,
        url: str | None = None,
    ) -> str:
        cid = _new_id()
        self._conn.execute(
            "INSERT INTO library_chunks "
            "(id, resource_id, text, section, sequence, metadata_json, level, type, licence, url) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, resource_id, text, section, sequence, metadata_json, level, type, licence, url),
        )
        self._conn.commit()
        return cid

    def get_resource_chunks(self, resource_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM library_chunks WHERE resource_id = ? ORDER BY sequence",
            (resource_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_resource_chunks(self, resource_id: str) -> int:
        """Remove every chunk of a resource (forced re-ingest). Returns the count."""
        cur = self._conn.execute(
            "DELETE FROM library_chunks WHERE resource_id = ?", (resource_id,)
        )
        self._conn.commit()
        return cur.rowcount

    def count_chunks(self, resource_id: str | None = None) -> int:
        if resource_id:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM library_chunks WHERE resource_id = ?",
                (resource_id,),
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM library_chunks").fetchone()
        return row[0] if row else 0

    def search_chunks(
        self,
        query: str,
        limit: int = 20,
        topic: str | None = None,
        level: int | None = None,
        type: str | None = None,
    ) -> list[dict]:
        """Keyword search over library chunks.

        The query is tokenised (see tokenize_query); a chunk matches when it
        contains any token and chunks are ranked by how many distinct tokens
        they contain (match_count), then by sequence. Optional filters on the
        resource topic and on the chunk's level/type (falling back to the
        resource's). Each row carries resource_name, resource_type, topic,
        licence, resource_url and match_count beside the chunk columns.
        """
        tokens = tokenize_query(query)
        if not tokens:
            return []
        match_expr = " + ".join(
            "(CASE WHEN instr(lower(c.text), ?) > 0 THEN 1 ELSE 0 END)" for _ in tokens
        )
        params: list = list(tokens)
        filters = ""
        if topic is not None:
            filters += " AND r.topic = ?"
            params.append(topic)
        if level is not None:
            filters += " AND COALESCE(c.level, r.level) = ?"
            params.append(int(level))
        if type is not None:
            filters += " AND COALESCE(c.type, r.type) = ?"
            params.append(type)
        params.append(limit)
        sql = (
            "SELECT * FROM ("
            "SELECT c.id AS id, c.resource_id AS resource_id, c.text AS text, "
            "c.section AS section, c.sequence AS sequence, c.metadata_json AS metadata_json, "
            "COALESCE(c.level, r.level) AS level, COALESCE(c.type, r.type) AS chunk_type, "
            "c.url AS url, COALESCE(c.licence, r.licence) AS licence, "
            "r.name AS resource_name, r.type AS resource_type, r.topic AS topic, "
            "r.url AS resource_url, "
            f"({match_expr}) AS match_count "
            "FROM library_chunks c JOIN library_resources r ON c.resource_id = r.id "
            f"WHERE 1=1{filters}"
            ") WHERE match_count > 0 "
            "ORDER BY match_count DESC, sequence LIMIT ?"
        )
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # --- user profiles ---

    def create_profile(self, profile_id: str = "default", goals: str = "", level: int = 1) -> str:
        self._conn.execute(
            "INSERT OR REPLACE INTO user_profiles "
            "(id, goals, current_level, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (profile_id, goals, level, _now(), _now()),
        )
        self._conn.commit()
        return profile_id

    def get_profile(self, profile_id: str = "default") -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM user_profiles WHERE id = ?", (profile_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_profile(self, profile_id: str, **kwargs) -> None:
        allowed = {"goals", "current_level", "finished_items", "weak_topics"}
        updates = {}
        for key, value in kwargs.items():
            if key not in allowed:
                continue
            if key in ("finished_items", "weak_topics") and not isinstance(value, str):
                value = _json_list(value)
            updates[key] = value
        if not updates:
            return
        updates["updated_at"] = _now()
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [profile_id]
        self._conn.execute(
            f"UPDATE user_profiles SET {set_clause} WHERE id = ?", values
        )
        self._conn.commit()

    def add_finished_item(self, profile_id: str, item: str) -> None:
        """Append an item to the profile's finished_items once; the profile
        is created when missing."""
        profile = self.get_profile(profile_id)
        if profile is None:
            self.create_profile(profile_id)
            items: list = []
        else:
            items = json.loads(_json_list(profile.get("finished_items")))
        if item not in items:
            items.append(item)
        self.update_profile(profile_id, finished_items=json.dumps(items))

    # --- quiz results ---

    def add_quiz_result(
        self, profile_id: str, topic: str, question: str, answer: str, correct: bool
    ) -> str:
        qid = _new_id()
        self._conn.execute(
            "INSERT INTO quiz_results (id, profile_id, topic, question, answer, correct, answered_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (qid, profile_id, topic, question, answer, int(bool(correct)), _now()),
        )
        self._conn.commit()
        return qid

    def get_quiz_results(self, profile_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM quiz_results WHERE profile_id = ? ORDER BY answered_at, rowid",
            (profile_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # --- practitioner advice ---

    def add_advice(
        self,
        practitioner: str,
        statement: str,
        source_url: str | None = None,
        verified: bool = False,
        topic: str = "",
    ) -> str:
        aid = _new_id()
        self._conn.execute(
            "INSERT INTO practitioner_advice "
            "(id, practitioner, statement, source_url, verified, topic, added_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (aid, practitioner, statement, source_url, int(verified), topic, _now()),
        )
        self._conn.commit()
        return aid

    def get_advice(self, practitioner: str | None = None, topic: str | None = None) -> list[dict]:
        query = "SELECT * FROM practitioner_advice WHERE 1=1"
        params: list = []
        if practitioner:
            query += " AND practitioner = ?"
            params.append(practitioner)
        if topic:
            query += " AND topic = ?"
            params.append(topic)
        query += " ORDER BY practitioner, added_at"
        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def verify_advice(self, advice_id: str, source_url: str) -> None:
        self._conn.execute(
            "UPDATE practitioner_advice SET verified = 1, source_url = ? WHERE id = ?",
            (source_url, advice_id),
        )
        self._conn.commit()

    # --- recommended books ---

    def add_book(self, title: str, author: str, recommendation_url: str, notes: str = "") -> str:
        """A book enters the list only with a recommendation link."""
        if not (recommendation_url or "").strip():
            raise ValueError("recommendation_url is required: a book enters the list only with a link")
        if not (title or "").strip():
            raise ValueError("title is required")
        bid = _new_id()
        self._conn.execute(
            "INSERT INTO recommended_books (id, title, author, recommendation_url, notes, added_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (bid, title.strip(), author or "", recommendation_url.strip(), notes or "", _now()),
        )
        self._conn.commit()
        return bid

    def list_books(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM recommended_books ORDER BY title"
        ).fetchall()
        return [dict(r) for r in rows]
