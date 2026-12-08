"""Source health: how often each scholar source answered, from the runs' own
retrieve records (run_steps, node "retrieve", output = retrieval_stats plus
tool_errors; see nodes.retrieve).

``source_health(store, since=None, live_only=True)`` returns, for every
source in ``SOURCES`` order:

    {"calls": int,          # calls made (a replayed missing cassette is not one;
                            # a search-cache hit is not one either)
     "errors": int,         # calls that failed, other than rate limits
                            # (missing cassettes excluded): ours, or the source down
     "success": float|None, # calls that returned, of the calls that ran to the
                            # end: (calls - cut_short - errors - rate_limited)
                            # / (calls - cut_short); None without such calls
     "cut_short": int,      # calls in flight when retrieve's overall deadline
                            # cancelled them: neither a success nor a failure
     "cache_hits": int,     # planned calls the search cache answered (no request)
     "rate_limited": int,   # calls the source refused with HTTP 429: its limit, not
                            # an error here. Tool errors with HTTP 429, plus retrieve's
                            # rate_limited_calls (an optional source's 429 while
                            # other sources answered, never a tool error)
     "timeouts": int,       # errors that were a timeout: the step's deadline or the
                            # tool's httpx timeout ("TimeoutError: ...", "SourceTimeout: ...",
                            # older "SourceError: <source>: request failed: <X>Timeout")
     "skipped": int,        # planned calls not made (after a 429 / timeout,
                            # CORE or Semantic Scholar cooldown, slot too far away)
     "runs": int,           # runs that called the source
     "last_error": str|None, "last_error_at": str|None}  # newest failure (error or
                                                          # rate limit), run start

live_only (default) keeps runs that reached the sources: it leaves out runs
with mode "replay", eval runs (origin "eval") and records whose
scholar_mode is "replay". ``since`` (a datetime or ISO string) keeps runs
started at or after it. Records from before calls_by_source existed get
their call counts rebuilt from the search terms the way retrieve planned
them then (every term per term source, arXiv once, Wikipedia once per
background term or once). Read only.

``latency_by_source(store, since=None, live_only=True)`` reads the same
records' call_timings (retrieve's per-call durations) and returns, per
source in ``SOURCES`` order, {"n", "p50", "p90", "max", "mean"} in seconds
over the calls that ran to the end (answered, failed, timed out or rate
limited; cache hits, skipped and cut-short calls left out; None without
any) plus "cut_short" and "cache_hits" counts. Records from before
call_timings existed add nothing.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any

from qa_agent.nodes.retrieve import (
    MAX_BACKGROUND_TERMS,
    QUESTION_SOURCES,
    SWITCHABLE_SOURCES,
    TERM_SOURCES,
    TOOL_SOURCES,
)

SOURCES: tuple[str, ...] = SWITCHABLE_SOURCES
_MISSING_CASSETTE_MARKERS = ("MissingCassetteError", "No cassette found")
# Before calls_by_source, only arXiv was capped (first term only).
_LEGACY_FIRST_TERM_ONLY = frozenset({"arxiv"})


def _since_text(since: datetime | str | None) -> str | None:
    if since is None:
        return None
    if isinstance(since, datetime):
        moment = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat()
    text = str(since).strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return text
    return _since_text(parsed)


def _is_missing_cassette(error: dict) -> bool:
    text = str(error.get("error") or "")
    return any(marker in text for marker in _MISSING_CASSETTE_MARKERS)


def _legacy_calls(out: dict) -> dict[str, int]:
    """Calls per source as retrieve planned them before calls_by_source."""
    terms = [t for t in out.get("search_terms") or [] if isinstance(t, str)]
    background = [t for t in out.get("background_terms") or [] if isinstance(t, str)]
    skipped = {str(s) for s in out.get("skipped_sources") or []}
    calls: dict[str, int] = {}
    for source, _tool, _n in TERM_SOURCES:
        if source in skipped:
            continue
        calls[source] = min(len(terms), 1) if source in _LEGACY_FIRST_TERM_ONLY else len(terms)
    for source, _tool, _n in QUESTION_SOURCES:
        if source not in skipped:
            calls[source] = min(len(background), MAX_BACKGROUND_TERMS) or 1
    return calls


def _calls_by_source(out: dict) -> dict[str, int] | None:
    raw = out.get("calls_by_source")
    if isinstance(raw, dict):
        calls: dict[str, int] = {}
        for source, n in raw.items():
            try:
                calls[str(source)] = max(0, int(n))
            except (TypeError, ValueError):
                continue
        return calls
    if out.get("search_terms") or out.get("tool_calls") is not None:
        return _legacy_calls(out)
    return None


_OLD_HTTPX_TIMEOUT = re.compile(r"^SourceError: [a-z_]+: request failed: \w*Timeout\b")


def _is_timeout(text: str) -> bool:
    """A tool error that was a timeout (see the module docstring)."""
    return (text.startswith(("TimeoutError", "SourceTimeout"))
            or bool(_OLD_HTTPX_TIMEOUT.match(text)))


def _empty() -> dict[str, Any]:
    return {"calls": 0, "errors": 0, "success": None, "rate_limited": 0, "timeouts": 0,
            "skipped": 0, "cut_short": 0, "cache_hits": 0, "runs": 0, "last_error": None,
            "last_error_at": None}


def _counts(raw: Any) -> dict[str, int]:
    """{source: n} from a retrieval_stats count map; bad entries dropped."""
    out: dict[str, int] = {}
    if isinstance(raw, dict):
        for source, n in raw.items():
            try:
                out[str(source)] = max(0, int(n))
            except (TypeError, ValueError):
                continue
    return out


def _retrieve_records(store: Any, since: datetime | str | None,
                      live_only: bool) -> list[tuple[Any, dict]]:
    """(run row, retrieve output) of the matching runs, oldest first."""
    query = (
        "SELECT r.mode AS mode, r.origin AS origin, r.started_at AS started_at, "
        "s.output_json AS output_json FROM run_steps s JOIN runs r ON r.id = s.run_id "
        "WHERE s.node = 'retrieve'"
    )
    params: list = []
    since_text = _since_text(since)
    if since_text is not None:
        query += " AND r.started_at >= ?"
        params.append(since_text)
    if live_only:
        query += " AND COALESCE(r.mode, '') != 'replay' AND COALESCE(r.origin, '') != 'eval'"
    query += " ORDER BY r.started_at, s.id"
    records: list[tuple[Any, dict]] = []
    for row in store._conn.execute(query, params).fetchall():
        try:
            out = json.loads(row["output_json"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(out, dict):
            continue
        if live_only and out.get("scholar_mode") == "replay":
            continue
        records.append((row, out))
    return records


def _source_of(entry: dict) -> str | None:
    source = entry.get("source")
    if isinstance(source, str) and source:
        return source
    return TOOL_SOURCES.get(str(entry.get("tool") or ""))


def source_health(store: Any, since: datetime | str | None = None,
                  live_only: bool = True) -> dict[str, dict[str, Any]]:
    """Per-source calls, errors and success rate (see the module docstring)."""
    health: dict[str, dict[str, Any]] = {source: _empty() for source in SOURCES}
    for row, out in _retrieve_records(store, since, live_only):
        calls = _calls_by_source(out)
        if calls is None:
            continue
        errors = [e for e in out.get("tool_errors") or [] if isinstance(e, dict)]
        for error in errors:
            if _is_missing_cassette(error):
                source = _source_of(error)
                if source in calls:
                    calls[source] = max(0, calls[source] - 1)
        for source, n in calls.items():
            if n <= 0:
                continue
            entry = health.setdefault(source, _empty())
            entry["calls"] += n
            entry["runs"] += 1
        limited = [c for c in out.get("rate_limited_calls") or [] if isinstance(c, dict)]
        for error in errors + limited:
            source = _source_of(error)
            if source is None or _is_missing_cassette(error):
                continue
            entry = health.setdefault(source, _empty())
            text = str(error.get("error") or "")
            if error.get("status") == 429 or "(HTTP 429)" in text:
                entry["rate_limited"] += 1
            else:
                entry["errors"] += 1
            if _is_timeout(text):
                entry["timeouts"] += 1
            entry["last_error"] = text[:300]
            entry["last_error_at"] = row["started_at"]
        for skipped in out.get("skipped_calls") or []:
            if isinstance(skipped, dict):
                source = _source_of(skipped)
                if source is not None:
                    health.setdefault(source, _empty())["skipped"] += 1
        for key in ("cut_short", "cache_hits"):
            for source, n in _counts(out.get(key)).items():
                health.setdefault(source, _empty())[key] += n

    for entry in health.values():
        completed = max(0, entry["calls"] - entry["cut_short"])
        if completed:
            failed = min(entry["errors"] + entry["rate_limited"], completed)
            entry["success"] = (completed - failed) / completed
    return health


_TIMED_OUTCOMES = frozenset({"ok", "error", "timeout", "rate_limited"})


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile of sorted values (q in 0..1)."""
    rank = max(1, min(len(values), math.ceil(q * len(values))))
    return values[rank - 1]


def latency_by_source(store: Any, since: datetime | str | None = None,
                      live_only: bool = True) -> dict[str, dict[str, Any]]:
    """Per-source call durations (see the module docstring)."""
    seconds: dict[str, list[float]] = {source: [] for source in SOURCES}
    counts: dict[str, dict[str, int]] = {source: {"cut_short": 0, "cache_hits": 0} for source in SOURCES}
    for _row, out in _retrieve_records(store, since, live_only):
        for timing in out.get("call_timings") or []:
            if not isinstance(timing, dict):
                continue
            source = _source_of(timing)
            if source is None:
                continue
            outcome = timing.get("outcome")
            row = counts.setdefault(source, {"cut_short": 0, "cache_hits": 0})
            if outcome == "cut_short":
                row["cut_short"] += 1
            elif outcome == "cache_hit":
                row["cache_hits"] += 1
            if outcome not in _TIMED_OUTCOMES:
                continue
            try:
                value = float(timing.get("seconds"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value >= 0:
                seconds.setdefault(source, []).append(value)
    out_map: dict[str, dict[str, Any]] = {}
    for source in dict.fromkeys([*SOURCES, *seconds, *counts]):
        values = sorted(seconds.get(source) or [])
        entry: dict[str, Any] = {"n": len(values), "p50": None, "p90": None, "max": None, "mean": None,
                                 **counts.get(source, {"cut_short": 0, "cache_hits": 0})}
        if values:
            entry.update(p50=_percentile(values, 0.5), p90=_percentile(values, 0.9), max=values[-1],
                         mean=sum(values) / len(values))
        out_map[source] = entry
    return out_map
