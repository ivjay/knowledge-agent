"""Monitor page, Source latency section (AppTest, offline): per-source call
times from the live runs' call_timings, with cut-short calls and cache hits
counted apart; an empty state before any run recorded timings."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from qa_agent.console._pages.monitor import latency_rows

MODULE = "monitor"


@pytest.fixture(autouse=True)
def _owner(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")


def _timing(source, seconds, outcome="ok"):
    return {"source": source, "tool": "t", "query": "q", "seconds": seconds, "outcome": outcome}


def _seed(store, *, mode="live"):
    run_id = store.create_run("Latency question", mode=mode, origin="manual")
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(run_id, seq=1, node="retrieve", attempt=1, started_at=now, finished_at=now,
                       elapsed_s=0.1, output={
                           "tool_calls": 3, "calls_by_source": {"openalex": 2, "europe_pmc": 1},
                           "scholar_mode": mode, "tool_errors": [],
                           "cut_short": {"europe_pmc": 1}, "cache_hits": {"openalex": 1},
                           "call_timings": [_timing("openalex", 1.5), _timing("openalex", 2.5),
                                            _timing("openalex", 0.0, "cache_hit"),
                                            _timing("europe_pmc", 3.1, "cut_short")]})
    return run_id


def _latency_frame(at):
    for df in at.dataframe:
        if "90th pct" in df.value.columns:
            return df.value
    return None


def test_latency_rows_keep_sources_with_any_call():
    latency = {"openalex": {"n": 2, "p50": 1.5, "p90": 2.5, "max": 2.5, "mean": 2.0,
                            "cut_short": 0, "cache_hits": 1},
               "arxiv": {"n": 0, "p50": None, "p90": None, "max": None, "mean": None,
                         "cut_short": 0, "cache_hits": 0},
               "europe_pmc": {"n": 0, "p50": None, "p90": None, "max": None, "mean": None,
                              "cut_short": 1, "cache_hits": 0}}
    assert [r["source"] for r in latency_rows(latency)] == ["openalex", "europe_pmc"]


def test_source_latency_table_counts_live_runs(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    _seed(store)
    _seed(store, mode="replay")
    at = page_script(MODULE, run_id=run_id)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    html = "\n".join(h.value for h in at.html)
    assert html.index("<h2>Source health</h2>") < html.index("<h2>Source latency</h2>") < html.index("<h2>Gates</h2>")
    frame = _latency_frame(at)
    assert frame is not None
    rows = {r["Source"]: r for r in frame.to_dict("records")}
    assert rows["OpenAlex"]["Calls"] == 2 and rows["OpenAlex"]["Slowest"] == 2.5
    assert rows["OpenAlex"]["Cache hits"] == 1
    assert rows["Europe PMC"]["Calls"] == 0 and rows["Europe PMC"]["Cut short"] == 1


def test_source_latency_empty_state(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id=run_id)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert _latency_frame(at) is None
