"""The search-result cache (evidence.search_cache) and how retrieve uses it:
live mode only, TTLs for empty and non-empty results, failures never stored,
a hit takes no rate-limit slot and is counted in retrieval_stats["cache_hits"].
Offline: a temp cache file (tests/conftest.py) and scripted scholars."""

from __future__ import annotations

import asyncio

import pytest

from qa_agent.evidence import search_cache
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness.record import cassette_key
from qa_agent.nodes import retrieve as R
from qa_agent.servers import ratelimit

ARGS = {"query": "attention", "max_results": 5}
PAPER = {"title": "Attention Is All You Need", "abstract": "Transformers use attention.",
         "authors": ["A. Vaswani"], "publication_year": 2017, "cited_by_count": 1}


@pytest.fixture
def clock(monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr(search_cache, "_now", lambda: now[0])
    return now


def test_cache_path_comes_from_the_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_CACHE_PATH", str(tmp_path / "c.db"))
    assert search_cache.cache_path() == tmp_path / "c.db"
    monkeypatch.delenv("SEARCH_CACHE_PATH")
    assert search_cache.cache_path() == search_cache.DEFAULT_PATH
    assert search_cache.DEFAULT_PATH.parts[-2:] == ("data", "search_cache.db")


def test_put_then_get_round_trips(clock):
    assert search_cache.get("search_papers", ARGS) is None
    assert search_cache.put("search_papers", ARGS, [PAPER])
    assert search_cache.get("search_papers", ARGS) == [PAPER]
    # The key is the cassette key: argument order does not matter.
    assert search_cache.get("search_papers", {"max_results": 5, "query": "attention"}) == [PAPER]
    assert search_cache.get("search_papers", {"query": "attention", "max_results": 3}) is None


def test_non_empty_results_live_seven_days(clock):
    search_cache.put("search_papers", ARGS, [PAPER])
    clock[0] += 7 * 24 * 3600 - 1
    assert search_cache.get("search_papers", ARGS) == [PAPER]
    clock[0] += 2
    assert search_cache.get("search_papers", ARGS) is None


def test_empty_results_live_one_day(clock):
    search_cache.put("search_papers", ARGS, [])
    clock[0] += 24 * 3600 - 1
    assert search_cache.get("search_papers", ARGS) == []
    clock[0] += 2
    assert search_cache.get("search_papers", ARGS) is None


@pytest.mark.parametrize("result", [{"error": "boom"}, None, "text", RuntimeError("x")])
def test_failures_are_never_stored(clock, result):
    assert not search_cache.put("search_papers", ARGS, result)
    assert search_cache.get("search_papers", ARGS) is None
    assert not search_cache.cache_path().exists()


def test_only_search_tools_are_cached(clock):
    assert not search_cache.put("verify_doi", {"doi": "10.1/x"}, [{"valid": True}])
    assert not search_cache.put("get_paper", {"identifier": "W1"}, [PAPER])


def test_active_only_in_live_mode(monkeypatch):
    assert search_cache.active("live")
    for mode in ("replay", "record", "record_missing", None):
        assert not search_cache.active(mode)
    monkeypatch.setenv("SEARCH_CACHE", "0")
    assert not search_cache.active("live")


def test_unreadable_file_is_a_miss(tmp_path, monkeypatch):
    bad = tmp_path / "bad.db"
    bad.write_text("not a database", encoding="utf-8")
    monkeypatch.setenv("SEARCH_CACHE_PATH", str(bad))
    assert search_cache.get("search_papers", ARGS) is None
    assert not search_cache.put("search_papers", ARGS, [PAPER])


def test_purge_and_stats(clock):
    search_cache.put("search_papers", ARGS, [PAPER])
    search_cache.put("search_arxiv", ARGS, [])
    assert search_cache.stats()["live_rows"] == 2
    clock[0] += 2 * 24 * 3600
    assert search_cache.stats()["by_tool"] == {"search_papers": 1}
    assert search_cache.purge_expired() == 1
    assert search_cache.stats()["rows"] == 1


# --- retrieve ---------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture(autouse=True)
def quiet_span(monkeypatch):
    class Span:
        def update_current_span(self, **kwargs):
            pass

    monkeypatch.setattr("qa_agent.nodes.retrieve.get_client", lambda: Span())


class FakeLimitClock:
    """A clock for the real limiters: sleeping advances it and yields once."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


@pytest.fixture
def limits(monkeypatch, tmp_path):
    """Real limiters on a fake clock; CORE cooldown and OpenAlex budget in tmp."""
    from qa_agent.servers import scholar as scholar_mod

    clock = FakeLimitClock()
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
        monkeypatch.setattr(limiter, "clock", clock)
        monkeypatch.setattr(limiter, "sleep", clock.sleep)
    monkeypatch.setattr(scholar_mod, "CORE_COOLDOWN_PATH", tmp_path / "core_cooldown.json")
    monkeypatch.setattr(scholar_mod, "OPENALEX_BUDGET_PATH", tmp_path / "openalex_budget.json")
    ratelimit.clear_cooldowns()
    yield clock
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
    ratelimit.clear_cooldowns()


class Scholar:
    """Scripted scholar in a given mode; records the calls that reached it."""

    def __init__(self, mode, results=None, raise_for=None):
        self.mode = mode
        self.results = results or {}
        self.raise_for = raise_for or {}
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if name in self.raise_for:
            raise self.raise_for[name]
        return self.results.get(name, [])


def _state(store, question="q", terms=None):
    run_id = store.create_run(question)
    return {"question": question, "search_terms": terms or [question], "run_id": run_id}


def _call(tool="search_papers", source="openalex", query="q", n=5):
    return R._Call(source, tool, query, n)


def test_a_cache_hit_does_not_hit_the_network(limits):
    live = Scholar("live")
    call = _call()
    assert R._would_hit_network(live, call)
    search_cache.put(call.tool, call.args, [PAPER])
    assert not R._would_hit_network(live, call)


def test_cache_is_not_read_outside_live_mode():
    call = _call()
    search_cache.put(call.tool, call.args, [PAPER])
    for mode in ("record", "record_missing", "replay"):
        assert R._cached_result(Scholar(mode), call) is None
    assert R._cached_result(Scholar("live"), call) == [PAPER]


def test_live_results_are_cached_and_served_on_the_next_run(store, index, limits):
    first = Scholar("live", results={"search_papers": [PAPER]})
    out1 = R.retrieve_node(_state(store), first, store, index)
    assert ("search_papers", {"query": "q", "max_results": 5}) in first.calls
    assert out1["retrieval_stats"]["cache_hits"] == {}

    second = Scholar("live", results={"search_papers": [{"title": "Different"}]})
    out2 = R.retrieve_node(_state(store), second, store, index)
    stats = out2["retrieval_stats"]
    assert "search_papers" not in {name for name, _ in second.calls}, "served from the cache"
    assert stats["cache_hits"]["openalex"] == 1
    assert stats["calls_by_source"]["openalex"] == 0, "a cache hit is not a source call"
    assert any(p["title"] == PAPER["title"] for p in out2["passages"])
    timing = [c for c in stats["call_timings"] if c["source"] == "openalex"]
    assert timing and timing[0]["outcome"] == "cache_hit"


def test_cache_hit_takes_no_rate_limit_slot(store, index, limits):
    for source, tool, n in R.TERM_SOURCES + R.QUESTION_SOURCES:
        search_cache.put(tool, {"query": "q", "max_results": n}, [])
    ratelimit.ARXIV.last = limits.now  # a real call would wait 3 s
    scholar = Scholar("live")
    out = R.retrieve_node(_state(store), scholar, store, index)
    assert scholar.calls == []
    assert out["retrieval_stats"]["tool_calls"] == 0
    assert sum(out["retrieval_stats"]["cache_hits"].values()) == 6
    assert limits.sleeps == [], "no slot was waited for"


def test_failed_live_calls_are_not_cached(store, index, limits):
    scholar = Scholar("live", raise_for={"search_papers": RuntimeError("boom")})
    R.retrieve_node(_state(store), scholar, store, index)
    assert search_cache.get("search_papers", {"query": "q", "max_results": 5}) is None
    assert search_cache.get("search_arxiv", {"query": "q", "max_results": 3}) == []


def test_replay_and_record_modes_never_write_the_cache(store, index, limits):
    for mode in ("replay", "record", "record_missing"):
        scholar = Scholar(mode, results={"search_papers": [PAPER]})
        R.retrieve_node(_state(store), scholar, store, index)
    assert not search_cache.cache_path().exists()


def test_cache_key_is_the_cassette_key():
    assert cassette_key("search_papers", ARGS) == cassette_key("search_papers", dict(reversed(ARGS.items())))
