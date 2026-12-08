"""source_health: per-source calls, errors and success rate from the
retrieve steps of live runs (replay and eval runs and missing cassettes are
not source failures). Offline, on a throwaway store."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from qa_agent.evidence.source_health import SOURCES, source_health
from qa_agent.evidence.store import EvidenceStore


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "health.db")
    yield s
    s.close()


def _run(store, output: dict, *, mode: str = "live", origin: str = "manual",
         started_at: str | None = None) -> str:
    run_id = store.create_run("q", mode=mode, origin=origin)
    if started_at is not None:
        store._conn.execute("UPDATE runs SET started_at = ? WHERE id = ?", (started_at, run_id))
        store._conn.commit()
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(run_id, seq=2, node="retrieve", attempt=1, started_at=now, finished_at=now,
                       elapsed_s=1.0, output=output)
    return run_id


def _new_shape(**extra) -> dict:
    out = {
        "search_terms": ["a", "b"], "background_terms": [], "skipped_sources": [],
        "calls_by_source": {"openalex": 2, "semantic_scholar": 2, "arxiv": 1, "europe_pmc": 2,
                            "core": 1, "wikipedia": 1},
        "tool_calls": 9,
        "tool_errors": [
            {"tool": "search_semantic_scholar", "args": {"query": "a"},
             "error": "SourceError: semantic_scholar: rate limited after 2 attempts (HTTP 429)", "status": 429},
            {"tool": "search_core", "args": {"query": "a"},
             "error": "TimeoutError: no reply within 10 s", "status": None},
        ],
        "skipped_calls": [{"tool": "search_semantic_scholar", "args": {"query": "b"},
                           "source": "semantic_scholar", "reason": "skipped after ..."}],
        "scholar_mode": "live",
    }
    out.update(extra)
    return out


def test_counts_calls_errors_and_success_per_source(store):
    _run(store, _new_shape())
    health = source_health(store)
    assert list(health) == list(SOURCES)
    assert health["openalex"]["calls"] == 2 and health["openalex"]["errors"] == 0
    assert health["openalex"]["success"] == 1.0
    s2 = health["semantic_scholar"]
    # A 429 is the source's limit: rate limited, not an error of ours.
    assert (s2["calls"], s2["errors"], s2["rate_limited"], s2["skipped"]) == (1 + 1, 0, 1, 1)
    assert s2["success"] == 0.5  # calls that returned, of calls made
    assert "HTTP 429" in s2["last_error"]
    core = health["core"]
    assert (core["calls"], core["errors"], core["timeouts"], core["success"]) == (1, 1, 1, 0.0)
    assert health["europe_pmc"]["runs"] == 1


def test_replay_and_eval_runs_are_left_out_when_live_only(store):
    _run(store, _new_shape())
    _run(store, _new_shape(), mode="replay")
    _run(store, _new_shape(), origin="eval")
    _run(store, _new_shape(scholar_mode="replay"), mode="step")
    live = source_health(store)
    assert live["openalex"]["calls"] == 2
    everything = source_health(store, live_only=False)
    assert everything["openalex"]["calls"] == 8


def test_missing_cassettes_are_not_source_failures(store):
    out = _new_shape(tool_errors=[
        {"tool": "search_papers", "args": {"query": "a"}, "status": None,
         "error": "MissingCassetteError: No cassette found for search_papers({...})."},
    ])
    _run(store, out, mode="step")
    health = source_health(store, live_only=False)
    assert health["openalex"]["errors"] == 0
    assert health["openalex"]["calls"] == 1  # the replayed miss was no real call


def test_since_filters_by_run_start(store):
    old = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
    _run(store, _new_shape(), started_at=old)
    _run(store, _new_shape())
    since = datetime.now(timezone.utc) - timedelta(days=1)
    assert source_health(store, since=since)["openalex"]["calls"] == 2
    assert source_health(store, since=since.isoformat())["openalex"]["calls"] == 2
    assert source_health(store)["openalex"]["calls"] == 4


def test_legacy_records_rebuild_calls_from_the_terms(store):
    """Runs from before calls_by_source: every term source was called once per
    term (arXiv once), Wikipedia once per background term or once."""
    _run(store, {"search_terms": ["a", "b"], "background_terms": ["X", "Y"], "skipped_sources": ["arxiv"],
                 "tool_calls": 10,
                 "tool_errors": [{"tool": "search_core", "args": {}, "error": "UnexpectedToolError: x"}]})
    health = source_health(store)
    assert {s: health[s]["calls"] for s in SOURCES} == {
        "openalex": 2, "semantic_scholar": 2, "arxiv": 0, "europe_pmc": 2, "core": 2, "wikipedia": 2}
    assert health["core"]["errors"] == 1 and health["core"]["success"] == 0.5
    assert health["arxiv"]["success"] is None


def test_runs_without_a_retrieve_record_are_ignored(store):
    _run(store, {})
    health = source_health(store)
    assert all(h["calls"] == 0 and h["runs"] == 0 for h in health.values())


def test_httpx_timeouts_count_as_timeouts(store):
    """Records from before retrieve reported httpx timeouts as TimeoutError
    ("SourceError: <source>: request failed: ReadTimeout: ...") and the
    tool's SourceTimeout count as timeouts too."""
    _run(store, _new_shape(tool_errors=[
        {"tool": "search_europe_pmc", "args": {"query": "a"},
         "error": "SourceError: europe_pmc: request failed: ReadTimeout: ", "status": None},
        {"tool": "search_papers", "args": {"query": "a"},
         "error": "SourceTimeout: openalex: no reply within 24.5 s (ConnectTimeout)", "status": None},
        {"tool": "search_core", "args": {"query": "a"},
         "error": "SourceError: core: request failed: ConnectError: refused", "status": None},
    ]))
    health = source_health(store)
    assert health["europe_pmc"]["timeouts"] == 1
    assert health["openalex"]["timeouts"] == 1
    assert health["core"]["timeouts"] == 0 and health["core"]["errors"] == 1


def test_rate_limited_calls_are_counted_apart_from_errors(store):
    """retrieve records an optional source's 429 (Semantic Scholar, when other
    sources answered) in rate_limited_calls instead of tool_errors."""
    _run(store, _new_shape(
        tool_errors=[{"tool": "search_europe_pmc", "args": {"query": "a"},
                      "error": "TimeoutError: no reply within 15 s", "status": None}],
        rate_limited_calls=[{"tool": "search_semantic_scholar", "args": {"query": "a"},
                             "source": "semantic_scholar", "status": 429,
                             "error": "SourceError: semantic_scholar: rate limited (HTTP 429)"}],
    ))
    health = source_health(store)
    s2 = health["semantic_scholar"]
    assert (s2["calls"], s2["errors"], s2["rate_limited"]) == (2, 0, 1)
    assert s2["success"] == 0.5
    assert "HTTP 429" in s2["last_error"]
    epmc = health["europe_pmc"]
    assert (epmc["errors"], epmc["timeouts"], epmc["rate_limited"]) == (1, 1, 0)
    assert epmc["success"] == 0.5


def test_old_429_errors_count_as_rate_limited_not_errors(store):
    _run(store, _new_shape(tool_errors=[
        {"tool": "search_core", "args": {"query": "a"},
         "error": "SourceError: core: unexpected response (HTTP 429)"},  # no status key
    ]))
    core = source_health(store)["core"]
    assert (core["errors"], core["rate_limited"], core["success"]) == (0, 1, 0.0)
