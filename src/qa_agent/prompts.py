"""Versioned prompts for each pipeline node.

Each prompt has a name, version, and template text. The active version
can be changed without editing code.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from qa_agent.config import get_settings

_PROMPT_SCHEMA = """\
CREATE TABLE IF NOT EXISTS prompts (
    name    TEXT NOT NULL,
    version INTEGER NOT NULL,
    text    TEXT NOT NULL,
    active  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (name, version)
);
"""

# --- Built-in prompt templates (version 1) ---

PLAN_PROMPT = """\
You are a research planner. Given a question, produce a JSON object with
a single key "search_terms": a list of 1-3 search queries that would
find relevant academic papers to answer the question.

Return ONLY valid JSON, no other text."""

DRAFT_PROMPT = """\
You are a research writer. Given a question and a set of retrieved passages,
write a clear, accurate answer. EVERY sentence that states a fact MUST end
with a citation in square brackets containing the passage ID, like [abc123].

Rules:
- Only cite passages that are provided. Never invent passage IDs.
- Every factual sentence must have at least one citation.
- Use the exact passage IDs given (the "id" field of each passage).
- Keep the answer concise: 3-8 sentences.
- If the passages do not contain enough information, say so explicitly.

Return ONLY the answer text with citations."""

VERIFY_CLAIM_SPLIT_PROMPT = """\
You are a claim splitter. Given a text, split it into atomic claims.
Each claim should be one verifiable factual statement.

Return a JSON object with key "claims": a list of objects, each with:
- "claim": the atomic claim text
- "passage_ids": list of passage IDs cited in that claim (from [id] brackets)

Return ONLY valid JSON."""

VERIFY_SUPPORT_PROMPT = """\
You are a verification judge. Given a claim and its cited passage, determine
if the passage supports the claim.

Return a JSON object with:
- "verdict": one of "supported", "contradicted", "not_found"
- "span": the exact text span from the passage that supports or contradicts
  the claim (copy it word for word), or empty string if not found

Return ONLY valid JSON."""

RELEVANCE_PROMPT = """\
You are a relevance judge. Given a question and an answer, determine if
the answer addresses the question.

Return a JSON object with:
- "relevant": true or false
- "score": a float from 0.0 to 1.0

Return ONLY valid JSON."""

COMPOSE_POST_PROMPT = """\
You are a post composer. Given a long answer with citations, compress it
into a short post (under 280 characters). Keep the most important finding
and its citation. The citation format should be author, journal, year
(no URLs or DOIs in the post).

Return ONLY the post text."""

# Default prompts: (name, version, text)
_DEFAULTS = [
    ("plan", 1, PLAN_PROMPT),
    ("draft", 1, DRAFT_PROMPT),
    ("claim_split", 1, VERIFY_CLAIM_SPLIT_PROMPT),
    ("support_check", 1, VERIFY_SUPPORT_PROMPT),
    ("relevance", 1, RELEVANCE_PROMPT),
    ("compose_post", 1, COMPOSE_POST_PROMPT),
]


@dataclass
class Prompt:
    name: str
    version: int
    text: str
    active: bool


class PromptStore:
    """Manages versioned prompts in SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            db_path = get_settings().db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_PROMPT_SCHEMA)
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        """Insert default prompts if they don't exist."""
        for name, version, text in _DEFAULTS:
            existing = self._conn.execute(
                "SELECT 1 FROM prompts WHERE name = ? AND version = ?",
                (name, version),
            ).fetchone()
            if not existing:
                self._conn.execute(
                    "INSERT INTO prompts (name, version, text, active) VALUES (?, ?, ?, 1)",
                    (name, version, text),
                )
        self._conn.commit()

    def get_active(self, name: str) -> Prompt | None:
        """Get the active version of a prompt."""
        row = self._conn.execute(
            "SELECT * FROM prompts WHERE name = ? AND active = 1 ORDER BY version DESC LIMIT 1",
            (name,),
        ).fetchone()
        if not row:
            return None
        return Prompt(row["name"], row["version"], row["text"], bool(row["active"]))

    def get_all_versions(self, name: str) -> list[Prompt]:
        """Get all versions of a prompt."""
        rows = self._conn.execute(
            "SELECT * FROM prompts WHERE name = ? ORDER BY version",
            (name,),
        ).fetchall()
        return [Prompt(r["name"], r["version"], r["text"], bool(r["active"])) for r in rows]

    def list_names(self) -> list[str]:
        """List all distinct prompt names."""
        rows = self._conn.execute(
            "SELECT DISTINCT name FROM prompts ORDER BY name"
        ).fetchall()
        return [r["name"] for r in rows]

    def add_version(self, name: str, text: str, activate: bool = False) -> int:
        """Add a new version of a prompt. Returns the new version number."""
        max_ver = self._conn.execute(
            "SELECT MAX(version) as v FROM prompts WHERE name = ?", (name,)
        ).fetchone()["v"]
        new_ver = (max_ver or 0) + 1

        if activate:
            self._conn.execute(
                "UPDATE prompts SET active = 0 WHERE name = ?", (name,)
            )

        self._conn.execute(
            "INSERT INTO prompts (name, version, text, active) VALUES (?, ?, ?, ?)",
            (name, new_ver, text, 1 if activate else 0),
        )
        self._conn.commit()
        return new_ver

    def activate_version(self, name: str, version: int) -> None:
        """Set a specific version as active."""
        self._conn.execute(
            "UPDATE prompts SET active = 0 WHERE name = ?", (name,)
        )
        self._conn.execute(
            "UPDATE prompts SET active = 1 WHERE name = ? AND version = ?",
            (name, version),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
