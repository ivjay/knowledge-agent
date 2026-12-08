"""Search-result cache: scholar search results kept in their own SQLite file.

The retrieve step asks the same sources the same terms again and again (a
repeated question, an eval rerun, a term two plans share). A live call whose
result is in this cache is answered from it: no rate-limit slot, no OpenAlex
budget, no CORE quota, no wait.

Rules:
- Key: harness.record.cassette_key(tool, args), the cassette key, so a cache
  row and a cassette name the same call.
- Only the search tools in CACHED_TOOLS are cached.
- A non-empty result lives TTL_RESULTS seconds (7 days), an empty one
  TTL_EMPTY seconds (1 day: a term may find papers tomorrow). A failure (an
  exception, or an {"error": ...} reply) is never stored, and neither is a
  partial result: a search_wikipedia result with an item that has no
  revision (its summary fetch failed, so the item is the search snippet
  cited by the live page) is fetched again next time.
- Read and write only for a scholar in "live" mode (``active(mode)``):
  replay, record and record_missing go to their cassettes, never here, so
  recordings stay real and replays stay deterministic.
- The file is SEARCH_CACHE_PATH (env, read on every use), default
  data/search_cache.db, apart from the evidence store. SEARCH_CACHE=0 (also
  false/no/off) switches the cache off. Tests point the path at a temp file.
- Every read or write failure (locked, corrupt, unwritable file) is a miss
  or a skipped write, logged at debug level: the cache never fails a run.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from qa_agent.harness.record import cassette_key

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "search_cache.db"
TTL_RESULTS = 7 * 24 * 3600.0
TTL_EMPTY = 24 * 3600.0
CACHED_TOOLS: frozenset[str] = frozenset({
    "search_papers", "search_semantic_scholar", "search_arxiv", "search_europe_pmc",
    "search_core", "search_wikipedia",
})
_OFF = {"0", "false", "no", "off"}

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS search_cache ("
    " key TEXT PRIMARY KEY, tool TEXT NOT NULL, args_json TEXT NOT NULL,"
    " result_json TEXT NOT NULL, stored_at REAL NOT NULL, expires_at REAL NOT NULL)"
)


def _now() -> float:
    """Wall-clock seconds (monkeypatchable)."""
    return time.time()


def cache_path() -> Path:
    """SEARCH_CACHE_PATH, else data/search_cache.db."""
    raw = os.getenv("SEARCH_CACHE_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_PATH


def enabled() -> bool:
    """False when SEARCH_CACHE is 0, false, no or off."""
    return os.getenv("SEARCH_CACHE", "").strip().lower() not in _OFF


def active(mode: Any) -> bool:
    """True when a scholar in this mode may use the cache: live only."""
    return mode == "live" and enabled()


def _connect(create: bool) -> sqlite3.Connection | None:
    path = cache_path()
    if not create and not path.exists():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=2)
    conn.execute(_SCHEMA)
    return conn


def get(tool: str, args: dict) -> list | None:
    """The cached result of this call, or None (not cached, expired, not a
    cached tool, or the file could not be read)."""
    if tool not in CACHED_TOOLS:
        return None
    try:
        conn = _connect(create=False)
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT result_json, expires_at FROM search_cache WHERE key = ?",
                (cassette_key(tool, args),),
            ).fetchone()
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as exc:
        logger.debug("search cache read failed: %s", exc)
        return None
    if row is None or float(row[1]) <= _now():
        return None
    try:
        result = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    return result if isinstance(result, list) else None


def _partial(tool: str, result: list) -> bool:
    """True for a search_wikipedia result with an item that has no revision
    (scholar._wikipedia_summary failed: snippet only, live-page link)."""
    return tool == "search_wikipedia" and any(
        not isinstance(item, dict) or not item.get("revision") for item in result
    )


def put(tool: str, args: dict, result: Any) -> bool:
    """Store a successful search result; True when stored.

    Only lists are stored (a failure is an exception or an {"error": ...}
    dict, never a list), and no partial result (_partial). An empty list
    gets TTL_EMPTY, others TTL_RESULTS.
    """
    if tool not in CACHED_TOOLS or not isinstance(result, list) or _partial(tool, result):
        return False
    try:
        text = json.dumps(result, default=str)
    except (TypeError, ValueError):
        return False
    now = _now()
    ttl = TTL_RESULTS if result else TTL_EMPTY
    try:
        conn = _connect(create=True)
        try:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO search_cache "
                    "(key, tool, args_json, result_json, stored_at, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (cassette_key(tool, args), tool, json.dumps(args, sort_keys=True, default=str),
                     text, now, now + ttl),
                )
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as exc:
        logger.debug("search cache write failed: %s", exc)
        return False
    return True


def purge_expired() -> int:
    """Delete expired rows; returns how many went (0 when there is no file)."""
    try:
        conn = _connect(create=False)
        if conn is None:
            return 0
        try:
            with conn:
                cur = conn.execute("DELETE FROM search_cache WHERE expires_at <= ?", (_now(),))
            return int(cur.rowcount or 0)
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as exc:
        logger.debug("search cache purge failed: %s", exc)
        return 0


def stats() -> dict:
    """{"path", "rows", "live_rows", "by_tool": {tool: live rows}}."""
    out: dict[str, Any] = {"path": str(cache_path()), "rows": 0, "live_rows": 0, "by_tool": {}}
    try:
        conn = _connect(create=False)
        if conn is None:
            return out
        try:
            out["rows"] = conn.execute("SELECT COUNT(*) FROM search_cache").fetchone()[0]
            for tool, n in conn.execute(
                "SELECT tool, COUNT(*) FROM search_cache WHERE expires_at > ? GROUP BY tool", (_now(),)
            ):
                out["by_tool"][tool] = n
                out["live_rows"] += n
        finally:
            conn.close()
    except (OSError, sqlite3.Error) as exc:
        logger.debug("search cache stats failed: %s", exc)
    return out
