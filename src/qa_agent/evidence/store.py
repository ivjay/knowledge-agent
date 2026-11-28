"""SQLite evidence store for runs, passages, claims, posts and eval results."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qa_agent.config import get_settings

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    question      TEXT NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'dry_run',
    status        TEXT NOT NULL DEFAULT 'pending',
    cost          REAL NOT NULL DEFAULT 0.0,
    started_at    TEXT NOT NULL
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

CREATE INDEX IF NOT EXISTS idx_passages_run ON passages(run_id);
CREATE INDEX IF NOT EXISTS idx_claims_run ON claims(run_id);
CREATE INDEX IF NOT EXISTS idx_posts_run ON posts(run_id);
CREATE INDEX IF NOT EXISTS idx_library_chunks_resource ON library_chunks(resource_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


class EvidenceStore:
    """Thin wrapper around SQLite for the QA agent's data."""

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            db_path = get_settings().db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # --- runs ---

    def create_run(self, question: str, mode: str = "dry_run") -> str:
        run_id = _new_id()
        self._conn.execute(
            "INSERT INTO runs (id, question, mode, started_at) VALUES (?, ?, ?, ?)",
            (run_id, question, mode, _now()),
        )
        self._conn.commit()
        return run_id

    def update_run_status(self, run_id: str, status: str) -> None:
        self._conn.execute(
            "UPDATE runs SET status = ? WHERE id = ?", (status, run_id)
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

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

    def get_passages(self, run_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM passages WHERE run_id = ? ORDER BY retrieved_at",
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
    ) -> str:
        cid = _new_id()
        self._conn.execute(
            "INSERT INTO claims (id, run_id, text, passage_ids, verdict, evidence_span) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (cid, run_id, text, passage_ids, verdict, evidence_span),
        )
        self._conn.commit()
        return cid

    def get_claims(self, run_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM claims WHERE run_id = ?", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- posts ---

    def add_post(
        self, run_id: str, text: str, target: str = "dry_run"
    ) -> str:
        pid = _new_id()
        self._conn.execute(
            "INSERT INTO posts (id, run_id, text, target) VALUES (?, ?, ?, ?)",
            (pid, run_id, text, target),
        )
        self._conn.commit()
        return pid

    def update_post_state(
        self, post_id: str, state: str, approver: str | None = None
    ) -> None:
        if state == "published":
            self._conn.execute(
                "UPDATE posts SET state = ?, approver = ?, published_at = ? WHERE id = ?",
                (state, approver, _now(), post_id),
            )
        else:
            self._conn.execute(
                "UPDATE posts SET state = ?, approver = ? WHERE id = ?",
                (state, approver, post_id),
            )
        self._conn.commit()

    def get_post(self, post_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM posts WHERE id = ?", (post_id,)
        ).fetchone()
        return dict(row) if row else None

    # --- eval results ---

    def add_eval_result(
        self, run_id: str, question_id: str, metric: str, value: float
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO eval_results (run_id, question_id, metric, value) "
            "VALUES (?, ?, ?, ?)",
            (run_id, question_id, metric, value),
        )
        self._conn.commit()

    def get_eval_results(self, run_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM eval_results WHERE run_id = ?", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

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
    ) -> str:
        self._conn.execute(
            "INSERT OR REPLACE INTO library_resources "
            "(id, name, url, type, topic, licence, licence_url, description, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (resource_id, name, url, resource_type, topic, licence, licence_url, description, _now()),
        )
        self._conn.commit()
        return resource_id

    def get_resource(self, resource_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM library_resources WHERE id = ?", (resource_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_resources(self) -> list[dict]:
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

    # --- library chunks ---

    def add_chunk(
        self,
        resource_id: str,
        text: str,
        section: str = "",
        sequence: int = 0,
        metadata_json: str = "{}",
    ) -> str:
        cid = _new_id()
        self._conn.execute(
            "INSERT INTO library_chunks (id, resource_id, text, section, sequence, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (cid, resource_id, text, section, sequence, metadata_json),
        )
        self._conn.commit()
        return cid

    def get_resource_chunks(self, resource_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM library_chunks WHERE resource_id = ? ORDER BY sequence",
            (resource_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def count_chunks(self, resource_id: str | None = None) -> int:
        if resource_id:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM library_chunks WHERE resource_id = ?",
                (resource_id,),
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM library_chunks").fetchone()
        return row[0] if row else 0

    def search_chunks(self, query: str, limit: int = 20) -> list[dict]:
        """Simple text search across library chunks (FTS would be better for production)."""
        rows = self._conn.execute(
            "SELECT c.*, r.name as resource_name, r.type as resource_type, "
            "r.topic, r.licence, r.url as resource_url "
            "FROM library_chunks c "
            "JOIN library_resources r ON c.resource_id = r.id "
            "WHERE c.text LIKE ? "
            "ORDER BY c.sequence LIMIT ?",
            (f"%{query}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]
