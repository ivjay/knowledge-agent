"""Retrieve speed: the step's overall deadline (grace after enough sources
answered, a hard cap, live mode only), cut-short accounting, parallel terms
for OpenAlex and Europe PMC, the Semantic Scholar shared cooldown, one
question encoding and one ranking search per run, the batch passage insert
and per-call timings. Offline: scripted scholars, fake limiter clocks."""

from __future__ import annotations

import asyncio
import time

import pytest

from qa_agent.evidence import index as index_mod
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes import retrieve as R
from qa_agent.servers import ratelimit
from qa_agent.servers import scholar as scholar_mod


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture(scope="module", autouse=True)
def warm_model():
    """Load the embedding model once, so the library leg's first run does
    not stretch the timed tests."""
    index_mod.warm_up()


@pytest.fixture(autouse=True)
def quiet_span(monkeypatch):
    class Span:
        def update_current_span(self, **kwargs):
            pass

    monkeypatch.setattr("qa_agent.nodes.retrieve.get_client", lambda: Span())


class FakeLimitClock:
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
def live_limits(monkeypatch, tmp_path):
    """Real limiters on a fake clock; cooldown and budget files in tmp; no
    deadline env left over."""
    clock = FakeLimitClock()
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
        monkeypatch.setattr(limiter, "clock", clock)
        monkeypatch.setattr(limiter, "sleep", clock.sleep)
    monkeypatch.setattr(scholar_mod, "CORE_COOLDOWN_PATH", tmp_path / "core_cooldown.json")
    monkeypatch.setattr(scholar_mod, "OPENALEX_BUDGET_PATH", tmp_path / "openalex_budget.json")
    monkeypatch.setenv("CORE_API_KEY", "")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "")
    for var in ("RETRIEVE_SOURCE_TIMEOUT", "RETRIEVE_MAX_QUEUE_WAIT", "RETRIEVE_CUT",
                "RETRIEVE_CUT_GRACE", "RETRIEVE_HARD_CAP"):
        monkeypatch.delenv(var, raising=False)
    ratelimit.clear_cooldowns()
    yield clock
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
    ratelimit.clear_cooldowns()


def _paper(title: str) -> dict:
    return {"title": title, "abstract": f"{title} abstract text.", "authors": ["A"],
            "publication_year": 2020, "cited_by_count": 1}


def _state(store, question="q", terms=None):
    run_id = store.create_run(question)
    return {"question": question, "search_terms": terms or [question], "run_id": run_id}


class TimedScholar:
    """Answers each tool after ``delays[tool]`` seconds (0 by default);
    records starts, finishes and cancellations."""

    def __init__(self, mode="live", delays=None):
        self.mode = mode
        self.delays = delays or {}
        self.calls: list[tuple[str, dict]] = []
        self.finished: list[str] = []
        self.cancelled: list[str] = []
        self.in_flight: dict[str, int] = {}
        self.max_in_flight: dict[str, int] = {}

    async def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        self.in_flight[name] = self.in_flight.get(name, 0) + 1
        self.max_in_flight[name] = max(self.max_in_flight.get(name, 0), self.in_flight[name])
        try:
            await asyncio.sleep(self.delays.get(name, 0.01))
            self.finished.append(name)
            return [_paper(f"{name} {arguments['query']}")]
        except asyncio.CancelledError:
            self.cancelled.append(name)
            raise
        finally:
            self.in_flight[name] -= 1


# --- 1. overall deadline ----------------------------------------------------


def test_slow_source_is_cut_after_the_grace_period(store, index, live_limits, monkeypatch):
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.3")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "5")
    monkeypatch.setenv("RETRIEVE_TIMEOUT_EUROPE_PMC", "30")
    closed: list[bool] = []

    async def close():
        closed.append(True)

    monkeypatch.setattr(scholar_mod, "close_loop_client", close)
    scholar = TimedScholar(delays={"search_europe_pmc": 20})
    started = time.perf_counter()
    out = R.retrieve_node(_state(store), scholar, store, index)
    assert time.perf_counter() - started < 3
    stats = out["retrieval_stats"]
    assert out["tool_errors"] == [], "a cut-short call is not a tool error"
    assert stats["cut_short"] == {"europe_pmc": 1}
    [cut] = stats["cut_short_calls"]
    assert cut["tool"] == "search_europe_pmc" and cut["source"] == "europe_pmc"
    assert 0.2 <= cut["seconds"] < 3
    assert scholar.cancelled == ["search_europe_pmc"], "the in-flight call was cancelled, not leaked"
    assert closed == [True], "the HTTP client is still closed"
    assert stats["calls_by_source"]["europe_pmc"] == 1, "the request was made"
    assert {p["source"] for p in out["passages"]} >= {"openalex", "semantic_scholar", "wikipedia"}


def test_hard_cap_cuts_every_slow_source(store, index, live_limits, monkeypatch):
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "10")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "0.4")
    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", "30")
    slow = {t: 20 for t in ("search_papers", "search_semantic_scholar", "search_arxiv",
                            "search_europe_pmc", "search_core")}
    scholar = TimedScholar(delays=slow)
    started = time.perf_counter()
    out = R.retrieve_node(_state(store), scholar, store, index)
    assert time.perf_counter() - started < 3
    stats = out["retrieval_stats"]
    assert out["tool_errors"] == []
    assert set(stats["cut_short"]) == {"openalex", "semantic_scholar", "arxiv", "europe_pmc", "core"}
    assert sorted(scholar.cancelled) == sorted(slow)


def test_grace_starts_once_library_and_openalex_answered(store, index, live_limits, monkeypatch):
    """OpenAlex plus the library leg are enough: the others get the grace."""
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.3")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "10")
    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", "30")
    slow = {t: 20 for t in ("search_semantic_scholar", "search_arxiv", "search_europe_pmc",
                            "search_core", "search_wikipedia")}
    started = time.perf_counter()
    out = R.retrieve_node(_state(store), TimedScholar(delays=slow), store, index)
    assert time.perf_counter() - started < 3
    assert len(out["retrieval_stats"]["cut_short"]) == 5


def test_no_cut_before_enough_sources_answered(store, index, live_limits, monkeypatch):
    """Two answering sources (no OpenAlex) are not enough: the slow ones run
    to their own deadline (or the hard cap)."""
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.05")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "10")
    monkeypatch.setenv("SOURCES_DISABLED", "openalex,arxiv,core")
    scholar = TimedScholar(delays={"search_europe_pmc": 0.6, "search_wikipedia": 0.6})
    out = R.retrieve_node(_state(store), scholar, store, index)
    stats = out["retrieval_stats"]
    assert stats["cut_short"] == {}
    assert "search_europe_pmc" in scholar.finished


@pytest.mark.parametrize("mode", ["replay", "record", "record_missing", None])
def test_no_cut_outside_live_mode(store, index, live_limits, monkeypatch, mode, tmp_path):
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.01")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "0.05")
    scholar = TimedScholar(mode=mode, delays={"search_europe_pmc": 0.4})
    scholar.cassette_dir = tmp_path  # record_missing: no cassette, a "real" call
    out = R.retrieve_node(_state(store), scholar, store, index)
    assert out["retrieval_stats"]["cut_short"] == {}
    assert "search_europe_pmc" in scholar.finished


def test_cut_can_be_switched_off(store, index, live_limits, monkeypatch):
    monkeypatch.setenv("RETRIEVE_CUT", "0")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "0.05")
    scholar = TimedScholar(delays={"search_europe_pmc": 0.4})
    out = R.retrieve_node(_state(store), scholar, store, index)
    assert out["retrieval_stats"]["cut_short"] == {}


def test_cut_policy_defaults(monkeypatch):
    for var in ("RETRIEVE_CUT", "RETRIEVE_CUT_GRACE", "RETRIEVE_HARD_CAP"):
        monkeypatch.delenv(var, raising=False)

    class Live:
        mode = "live"

    policy = R._cut_policy(Live())
    assert (policy.grace, policy.cap) == (R.CUT_GRACE_SECONDS, R.HARD_CAP_SECONDS) == (3.0, 12.0)
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "abc")
    assert R._cut_policy(Live()).cap == 12.0


def test_cut_short_calls_are_not_source_failures(store, index, live_limits, monkeypatch):
    from datetime import datetime, timezone

    from qa_agent.evidence.source_health import source_health

    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.2")
    monkeypatch.setenv("RETRIEVE_TIMEOUT_EUROPE_PMC", "30")
    state = _state(store)
    out = R.retrieve_node(state, TimedScholar(delays={"search_europe_pmc": 20}), store, index)
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(state["run_id"], seq=2, node="retrieve", attempt=1, started_at=now,
                       finished_at=now, elapsed_s=1.0,
                       output={**out["retrieval_stats"], "tool_errors": out["tool_errors"]})
    health = source_health(store)["europe_pmc"]
    assert health["cut_short"] == 1
    assert health["errors"] == 0
    assert health["success"] is None, "no completed call, so no success rate"


# --- 2. Europe PMC ----------------------------------------------------------


def test_europe_pmc_deadline_is_eight_seconds(monkeypatch):
    for var in ("RETRIEVE_SOURCE_TIMEOUT", "RETRIEVE_TIMEOUT_EUROPE_PMC"):
        monkeypatch.delenv(var, raising=False)
    assert R._source_timeout("europe_pmc") == 8.0


# --- 3. parallel terms ------------------------------------------------------


def test_openalex_and_europe_pmc_terms_run_in_parallel(store, index):
    scholar = TimedScholar(mode=None, delays={t: 0.05 for t in (
        "search_papers", "search_semantic_scholar", "search_europe_pmc", "search_arxiv",
        "search_core", "search_wikipedia")})
    R.retrieve_node(_state(store, "q", ["t1", "t2", "t3"]), scholar, store, index)
    assert scholar.max_in_flight["search_papers"] == 3
    assert scholar.max_in_flight["search_europe_pmc"] == 2
    assert scholar.max_in_flight["search_semantic_scholar"] == 1, "S2 stays behind its limiter"


def test_parallel_terms_keep_the_merge_order(store, index, monkeypatch):
    monkeypatch.setattr(index, "search", lambda *a, **k: [])

    class Reversed(TimedScholar):
        async def call_tool(self, name, arguments):
            if name == "search_papers":
                await asyncio.sleep({"t1": 0.15, "t2": 0.1, "t3": 0.01}[arguments["query"]])
                return [_paper(f"OA {arguments['query']}")]
            return []

    out = R.retrieve_node(_state(store, "q", ["t1", "t2", "t3"]), Reversed(mode=None), store, index)
    assert [p["title"] for p in out["passages"]] == ["OA t1", "OA t2", "OA t3"]


# --- 4. Semantic Scholar shared cooldown --------------------------------------


def test_anonymous_s2_429_starts_the_shared_cooldown(monkeypatch, tmp_path):
    import httpx

    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "")
    path = tmp_path / "s2.json"
    monkeypatch.setenv("S2_COOLDOWN_PATH", str(path))
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda req: httpx.Response(429, json={}))
        return real_client(*args, **kwargs)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)
    ratelimit.SEMANTIC_SCHOLAR.reset()

    async def go():
        with pytest.raises(scholar_mod.SourceError):
            await scholar_mod.search_semantic_scholar("attention", max_results=3)
        await scholar_mod.close_loop_client()

    asyncio.run(go())
    ratelimit.clear_cooldowns()
    assert path.exists()
    left = scholar_mod.s2_cooldown_remaining()
    assert scholar_mod.S2_ANON_COOLDOWN - 5 < left <= scholar_mod.S2_ANON_COOLDOWN == 600.0


def test_keyed_s2_ignores_and_never_writes_the_shared_cooldown(monkeypatch, tmp_path):
    path = tmp_path / "s2.json"
    monkeypatch.setenv("S2_COOLDOWN_PATH", str(path))
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "")
    scholar_mod.start_s2_cooldown(600)
    assert scholar_mod.s2_cooldown_remaining() > 0
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-key-not-real")
    assert scholar_mod.s2_cooldown_remaining() == 0
    path.unlink()
    scholar_mod._s2_cool_down(None)
    ratelimit.clear_cooldowns()
    assert not path.exists()


def test_s2_shared_cooldown_skips_s2_in_live_runs(store, index, live_limits):
    scholar_mod.start_s2_cooldown(600)
    scholar = TimedScholar()
    out = R.retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    stats = out["retrieval_stats"]
    assert "search_semantic_scholar" not in {n for n, _ in scholar.calls}
    assert "semantic_scholar" in stats["skipped_sources"]
    assert [c["source"] for c in stats["skipped_calls"]] == ["semantic_scholar", "semantic_scholar"]
    assert all("cooldown" in c["reason"] for c in stats["skipped_calls"])
    assert out["tool_errors"] == []


def test_s2_shared_cooldown_is_ignored_in_replay(store, index, live_limits):
    scholar_mod.start_s2_cooldown(600)
    scholar = TimedScholar(mode="replay")
    R.retrieve_node(_state(store), scholar, store, index)
    assert "search_semantic_scholar" in {n for n, _ in scholar.calls}


# --- 6. local work ----------------------------------------------------------


def test_the_question_is_encoded_once_per_run(store, index, monkeypatch):
    model = index_mod._get_embed_model()
    encoded: list = []
    real_encode = model.encode

    class Counting:
        def encode(self, texts, *args, **kwargs):
            encoded.append(texts)
            return real_encode(texts, *args, **kwargs)

    monkeypatch.setattr(index_mod, "_get_embed_model", lambda: Counting())
    question = "How does backpropagation train a neural network?"
    scholar = TimedScholar(mode=None)
    R.retrieve_node(_state(store, question, ["t1", "t2"]), scholar, store, index)
    assert sum(1 for t in encoded if t == question) == 1


def test_one_ranking_search_per_run(store, index, monkeypatch):
    real_search = index.search
    run_searches: list[dict] = []

    def search(query, top_k=10, rrf_k=60, run_id=None, where=None, query_embedding=None):
        if run_id is not None:
            run_searches.append({"top_k": top_k})
        return real_search(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id, where=where,
                           query_embedding=query_embedding)

    monkeypatch.setattr(index, "search", search)
    out = R.retrieve_node(_state(store, "q", ["t1", "t2"]), TimedScholar(mode=None), store, index)
    assert len(run_searches) == 1
    assert run_searches[0]["top_k"] >= out["retrieval_stats"]["retrieved_count"]
    assert out["retrieval_stats"]["recall_ranking"]


def test_passages_are_stored_in_one_batch(store, index, monkeypatch):
    batches: list[int] = []
    real = store.add_passages

    def add_passages(run_id, passages):
        batches.append(len(passages))
        return real(run_id, passages)

    monkeypatch.setattr(store, "add_passages", add_passages)
    monkeypatch.setattr(store, "add_passage", lambda *a, **k: pytest.fail("one insert per passage"))
    state = _state(store, "q", ["t1"])
    out = R.retrieve_node(state, TimedScholar(mode=None), store, index)
    assert batches == [out["retrieval_stats"]["retrieved_count"]]
    stored = {p["id"]: p for p in store.get_passages(state["run_id"])}
    assert all(p["id"] in stored for p in out["passages"])
    sample = out["retrieval_stats"]["raw_samples"]["openalex"]
    assert sample["passage_id"] in stored


# --- 7. per-call timings ----------------------------------------------------


def test_every_planned_call_has_a_timing(store, index):
    out = R.retrieve_node(_state(store, "q", ["t1", "t2"]), TimedScholar(mode=None), store, index)
    stats = out["retrieval_stats"]
    timings = stats["call_timings"]
    assert len(timings) == 9
    assert {t["outcome"] for t in timings} == {"ok"}
    assert all(isinstance(t["seconds"], float) and t["seconds"] >= 0 for t in timings)
    assert {"source", "tool", "query", "seconds", "outcome"} <= set(timings[0])
    assert isinstance(stats["fetch_seconds"], float)
    assert stats["cache_hits"] == {} and stats["cut_short"] == {}
