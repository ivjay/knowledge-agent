"""source_health's cut-short and cache-hit accounting and latency_by_source
(per-source call durations from retrieve's call_timings). Offline, on a
throwaway store."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from qa_agent.evidence.source_health import SOURCES, latency_by_source, source_health
from qa_agent.evidence.store import EvidenceStore


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "latency.db")
    yield s
    s.close()


def _run(store, output: dict, *, mode: str = "live", origin: str = "manual") -> str:
    run_id = store.create_run("q", mode=mode, origin=origin)
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(run_id, seq=2, node="retrieve", attempt=1, started_at=now, finished_at=now,
                       elapsed_s=1.0, output=output)
    return run_id


def _timing(source: str, seconds, outcome: str = "ok") -> dict:
    return {"source": source, "tool": "t", "query": "q", "seconds": seconds, "outcome": outcome}


def _output(**extra) -> dict:
    out = {
        "search_terms": ["a"], "scholar_mode": "live", "tool_errors": [], "skipped_calls": [],
        "calls_by_source": {"openalex": 3, "europe_pmc": 2},
        "cut_short": {"europe_pmc": 1}, "cache_hits": {"openalex": 2},
        "call_timings": [
            _timing("openalex", 1.0), _timing("openalex", 2.0), _timing("openalex", 4.0),
            _timing("openalex", 0.0, "cache_hit"), _timing("openalex", 0.0, "cache_hit"),
            _timing("europe_pmc", 3.5, "timeout"), _timing("europe_pmc", 2.9, "cut_short"),
            _timing("semantic_scholar", None, "skipped"),
        ],
    }
    out.update(extra)
    return out


def test_cut_short_is_left_out_of_the_success_rate(store):
    _run(store, _output(tool_errors=[{"tool": "search_europe_pmc", "args": {}, "status": None,
                                      "error": "TimeoutError: no reply within 8 s"}]))
    health = source_health(store)
    epmc = health["europe_pmc"]
    assert (epmc["calls"], epmc["cut_short"], epmc["errors"]) == (2, 1, 1)
    assert epmc["success"] == 0.0, "one completed call, and it failed"
    assert health["openalex"]["cache_hits"] == 2
    assert health["openalex"]["success"] == 1.0


def test_latency_by_source(store):
    _run(store, _output())
    _run(store, _output(), mode="replay")  # left out
    lat = latency_by_source(store)
    assert list(lat)[:len(SOURCES)] == list(SOURCES)
    oa = lat["openalex"]
    assert (oa["n"], oa["p50"], oa["p90"], oa["max"]) == (3, 2.0, 4.0, 4.0)
    assert oa["mean"] == pytest.approx(7 / 3)
    assert oa["cache_hits"] == 2
    epmc = lat["europe_pmc"]
    assert (epmc["n"], epmc["max"], epmc["cut_short"]) == (1, 3.5, 1)
    assert lat["semantic_scholar"]["n"] == 0 and lat["semantic_scholar"]["p50"] is None


def test_latency_includes_replay_when_asked(store):
    _run(store, _output(), mode="replay")
    assert latency_by_source(store)["openalex"]["n"] == 0
    assert latency_by_source(store, live_only=False)["openalex"]["n"] == 3


def test_records_without_timings_add_nothing(store):
    _run(store, {"search_terms": ["a"], "calls_by_source": {"openalex": 1}, "scholar_mode": "live"})
    assert latency_by_source(store)["openalex"]["n"] == 0
