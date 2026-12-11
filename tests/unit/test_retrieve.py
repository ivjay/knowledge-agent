"""Tests for the retrieve node: tool-error surfacing, per-source switches,
per-run ranking through the evidence index, concurrent sources with each
source's terms in sequence and deterministic merging, per-source term caps
(arXiv and CORE once per run), per-concept Wikipedia lookups, the hybrid
library leg, the retrieval_stats output, and source reliability (rate-limit
slots before the deadline, per-source timeouts, skipping a source after a
429 or timeout, the CORE cooldown, the real SourceError behind the MCP
wrapper).

All tests run offline: scholar tools are either a scripted stub or the
replayer in replay mode, and the Langfuse client is replaced by a recorder.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from qa_agent.config import ControlConfig, Settings
from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness.replay import ReplayableServer
from qa_agent.nodes.retrieve import _library_index_hits, retrieve_node
from qa_agent.servers import ratelimit
from qa_agent.servers.scholar import server as scholar_server

PASSAGE_FIELDS = {
    "id", "source", "tier", "title", "text", "doi", "url",
    "authors", "venue", "year", "cited_by_count",
}

ALL_SOURCES = ("openalex", "semantic_scholar", "arxiv", "europe_pmc", "core", "wikipedia")
SOURCE_TOOL = {
    "openalex": "search_papers",
    "semantic_scholar": "search_semantic_scholar",
    "arxiv": "search_arxiv",
    "europe_pmc": "search_europe_pmc",
    "core": "search_core",
    "wikipedia": "search_wikipedia",
}


# --- fixtures ---------------------------------------------------------------

class SpanRecorder:
    """Stands in for the Langfuse client; records update_current_span kwargs."""

    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update_current_span(self, **kwargs) -> None:
        self.updates.append(kwargs)

    @property
    def output(self) -> dict:
        assert self.updates, "retrieve_node never updated its span"
        return self.updates[-1].get("output", {})


@pytest.fixture
def span(monkeypatch):
    rec = SpanRecorder()
    monkeypatch.setattr("qa_agent.nodes.retrieve.get_client", lambda: rec)
    return rec


class StubScholar:
    """Scripted scholar: canned results per tool, optional exceptions, call log."""

    def __init__(self, results: dict | None = None, raise_for: dict | None = None):
        self.results = results or {}
        self.raise_for = raise_for or {}
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, dict(arguments)))
        if name in self.raise_for:
            raise self.raise_for[name]
        if name in self.results:
            return self.results[name]
        raise FileNotFoundError(f"No cassette found for {name}({arguments}).")

    def called_tools(self) -> set[str]:
        return {name for name, _ in self.calls}


def _paper(title: str, abstract: str, **extra) -> dict:
    base = {
        "title": title,
        "abstract": abstract,
        "doi": None,
        "authors": ["A. Author"],
        "publication_year": 2020,
        "source": "Some Journal",
        "cited_by_count": 1,
    }
    base.update(extra)
    return base


def _settings_with(sources: dict[str, bool]) -> Settings:
    return Settings(control=ControlConfig(sources_enabled=sources))


def _state(store: EvidenceStore, question: str, terms: list[str] | None = None) -> dict:
    run_id = store.create_run(question)
    return {"question": question, "search_terms": terms or [question], "run_id": run_id}


# --- 1. tool errors surfaced ------------------------------------------------

def test_tool_errors_populated_for_raising_scholar(store, index, span, caplog):
    scholar = StubScholar(
        results={
            "search_papers": [_paper("Attention Is All You Need", "Scaled dot-product attention.")],
            "search_arxiv": [], "search_europe_pmc": [], "search_core": [], "search_wikipedia": [],
        },
        raise_for={"search_semantic_scholar": RuntimeError("S2 rate limit boom")},
    )
    with caplog.at_level(logging.WARNING, logger="qa_agent.nodes.retrieve"):
        result = retrieve_node(_state(store, "attention"), scholar, store, index)

    errors = result["tool_errors"]
    assert len(errors) == 1
    err = errors[0]
    assert set(err) == {"tool", "args", "error", "status"}
    assert err["status"] is None
    assert err["tool"] == "search_semantic_scholar"
    assert err["args"]["query"] == "attention"
    assert "boom" in err["error"]

    # The warning names the tool and its arguments.
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("search_semantic_scholar" in r.getMessage() and "attention" in r.getMessage()
               for r in warnings), caplog.text

    # The failing tool does not stop the others from contributing passages.
    assert [p["source"] for p in result["passages"]] == ["openalex"]

    out = span.output
    assert out["tool_error_count"] == 1
    assert out["tool_errors"] == ["search_semantic_scholar"]


def test_tool_error_args_are_truncated_in_log(store, index, span, caplog):
    long_term = "x" * 2000
    scholar = StubScholar(raise_for={"search_papers": ValueError("nope")})
    with caplog.at_level(logging.WARNING, logger="qa_agent.nodes.retrieve"):
        retrieve_node(_state(store, long_term), scholar, store, index)
    msgs = [r.getMessage() for r in caplog.records if "search_papers" in r.getMessage()]
    assert msgs
    assert all(len(m) < 1000 for m in msgs), "log line should truncate long arguments"


def test_replay_missing_cassette_counted_as_tool_error(store, index, span):
    """Only search_papers has a cassette for this term; the other tools raise
    FileNotFoundError in the replayer and must be counted, not swallowed."""
    scholar = ReplayableServer(scholar_server, mode="replay")
    term = "transformer attention mechanism neural networks"
    result = retrieve_node(_state(store, term), scholar, store, index)

    assert result["passages"], "cassette-backed passages still flow through"
    failing = {e["tool"] for e in result["tool_errors"]}
    assert "search_papers" not in failing
    assert {"search_semantic_scholar", "search_arxiv", "search_europe_pmc",
            "search_core", "search_wikipedia"} <= failing
    assert all("cassette" in e["error"].lower() for e in result["tool_errors"])
    assert span.output["tool_error_count"] == len(result["tool_errors"])


def test_no_errors_gives_empty_tool_errors_list(store, index, span):
    scholar = StubScholar(results={tool: [] for tool in SOURCE_TOOL.values()})
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert result["tool_errors"] == []
    assert span.output["tool_error_count"] == 0


# --- 2. per-source switches -------------------------------------------------

def test_disabled_source_is_never_called(store, index, span, monkeypatch):
    sources = {s: True for s in ALL_SOURCES}
    sources["arxiv"] = False
    sources["wikipedia"] = False
    monkeypatch.setattr("qa_agent.nodes.retrieve.get_settings", lambda: _settings_with(sources))

    scholar = StubScholar(results={tool: [] for tool in SOURCE_TOOL.values()})
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)

    called = scholar.called_tools()
    assert "search_arxiv" not in called
    assert "search_wikipedia" not in called
    assert {"search_papers", "search_semantic_scholar", "search_europe_pmc", "search_core"} <= called
    assert result["tool_errors"] == []  # a skipped source is not an error
    assert span.output["skipped_sources"] == ["arxiv", "wikipedia"]


def test_all_sources_disabled_still_runs_library_block(store, index, span, monkeypatch):
    monkeypatch.setattr(
        "qa_agent.nodes.retrieve.get_settings",
        lambda: _settings_with({s: False for s in ALL_SOURCES}),
    )
    store.add_resource("res1", "Deep Learning Book", "https://www.deeplearningbook.org/", "textbook", "ml")
    store.add_chunk("res1", "Attention lets a model focus on parts of the input.", section="Ch 10")

    scholar = StubScholar()
    result = retrieve_node(_state(store, "Attention"), scholar, store, index)

    assert scholar.calls == []
    assert [p["source"] for p in result["passages"]] == ["library"]
    assert sorted(span.output["skipped_sources"]) == sorted(ALL_SOURCES)


def test_source_missing_from_settings_defaults_to_enabled(store, index, span, monkeypatch):
    monkeypatch.setattr("qa_agent.nodes.retrieve.get_settings", lambda: _settings_with({}))
    scholar = StubScholar(results={tool: [] for tool in SOURCE_TOOL.values()})
    retrieve_node(_state(store, "q"), scholar, store, index)
    assert scholar.called_tools() == set(SOURCE_TOOL.values())


# --- 3. ranking per run -----------------------------------------------------

RANK_PAPERS = [
    _paper("Attention Is All You Need",
           "The Transformer uses multi-head self-attention to compute representations of its input and output.",
           doi="10.5555/attention", publication_year=2017, source="NeurIPS"),
    _paper("Introduction to Cooking Italian Cuisine",
           "This book covers pasta, risotto and traditional sauces."),
    _paper("History of Ancient Roman Architecture",
           "The Romans developed the arch, the dome and concrete construction."),
    _paper("Modern Jazz Piano Techniques",
           "Jazz piano encompasses stride, bebop and modal playing styles."),
    _paper("Garden Design for Small Spaces",
           "Small gardens can be productive with container plants and vertical growing."),
    _paper("Introduction to Marine Biology",
           "Marine biology studies ocean organisms from plankton to whales."),
]


def test_retrieve_returns_ranked_top_k_with_all_fields(store, index, span, monkeypatch):
    monkeypatch.setenv("RETRIEVE_TOP_K", "3")
    scholar = StubScholar(results={"search_papers": RANK_PAPERS,
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    state = _state(store, "transformer self-attention mechanism")
    result = retrieve_node(state, scholar, store, index)

    passages = result["passages"]
    assert len(passages) == 3
    assert passages[0]["title"] == "Attention Is All You Need"
    for p in passages:
        assert PASSAGE_FIELDS <= set(p), p
        assert isinstance(p["authors"], list)

    # Order matches the index ranking for this run.
    ranked = index.search(state["question"], top_k=3, run_id=state["run_id"])
    assert [p["id"] for p in passages] == [r["id"] for r in ranked]

    # Every retrieved passage is still stored and indexed, only the state is trimmed.
    assert len(store.get_passages(state["run_id"])) == len(RANK_PAPERS)
    assert index.count() == len(RANK_PAPERS)

    out = span.output
    assert out["retrieved_count"] == len(RANK_PAPERS)
    assert out["ranked_count"] == 3


def test_retrieve_top_k_defaults_to_twelve(store, index, span, monkeypatch):
    monkeypatch.delenv("RETRIEVE_TOP_K", raising=False)
    papers = [_paper(f"Paper number {i} about topic {i}", f"Abstract {i} discusses topic {i}.")
              for i in range(15)]
    scholar = StubScholar(results={"search_papers": papers,
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    result = retrieve_node(_state(store, "topic"), scholar, store, index)
    assert len(result["passages"]) == 12
    assert span.output["retrieved_count"] == 15
    assert span.output["ranked_count"] == 12


def test_ranking_is_scoped_to_the_current_run(store, index, span):
    """Passages indexed by an earlier run never leak into a later run's state."""
    first = StubScholar(results={"search_papers": RANK_PAPERS[:1],
                                 **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    s1 = _state(store, "transformer attention")
    r1 = retrieve_node(s1, first, store, index)
    assert len(r1["passages"]) == 1

    second = StubScholar(results={"search_papers": RANK_PAPERS[1:3],
                                  **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    s2 = _state(store, "transformer attention")
    r2 = retrieve_node(s2, second, store, index)
    ids2 = {p["id"] for p in r2["passages"]}
    assert ids2 == {p["id"] for p in store.get_passages(s2["run_id"])}
    assert r1["passages"][0]["id"] not in ids2


def test_empty_abstract_passage_is_indexed_by_title(store, index, span):
    papers = [
        _paper("Attention Is All You Need", "", doi="10.5555/attention",
               publication_year=2017, source="NeurIPS"),
        _paper("Introduction to Cooking Italian Cuisine",
               "This book covers pasta, risotto and traditional sauces."),
        _paper("Introduction to Marine Biology",
               "Marine biology studies ocean organisms from plankton to whales."),
    ]
    scholar = StubScholar(results={"search_papers": papers,
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    state = _state(store, "attention is all you need")
    result = retrieve_node(state, scholar, store, index)

    assert index.count() == 3, "the abstract-less paper is indexed too"
    ranked = index.search(state["question"], top_k=3, run_id=state["run_id"])
    assert ranked[0]["title"] == "Attention Is All You Need"
    assert ranked[0]["year"] == 2017
    assert ranked[0]["doi"] == "10.5555/attention"
    assert "NeurIPS" in ranked[0]["text"]  # title + venue + year stands in for the abstract

    # Stored and indexed, but never handed to the draft: a passage with no
    # text cannot support a claim (the span check needs words to match), so
    # citing it would guarantee a verification failure.
    titles = [p["title"] for p in result["passages"]]
    assert "Attention Is All You Need" not in titles
    assert set(titles) == {"Introduction to Cooking Italian Cuisine", "Introduction to Marine Biology"}
    assert all(p["text"] for p in result["passages"])
    stored_titles = {p["title"] for p in store.get_passages(state["run_id"])}
    assert "Attention Is All You Need" in stored_titles
    assert span.output["textless_count"] == 1


def test_textless_passages_do_not_eat_into_top_k(store, index, span, monkeypatch):
    """Two text-less papers that rank first must not shrink the draft's context."""
    monkeypatch.setenv("RETRIEVE_TOP_K", "2")
    papers = [
        _paper("Transformer self-attention mechanism", ""),
        _paper("Self-attention in transformer models", ""),
        _paper("Introduction to Cooking Italian Cuisine",
               "This book covers pasta, risotto and traditional sauces."),
        _paper("Introduction to Marine Biology",
               "Marine biology studies ocean organisms from plankton to whales."),
        _paper("Garden Design for Small Spaces",
               "Small gardens can be productive with container plants and vertical growing."),
    ]
    scholar = StubScholar(results={"search_papers": papers,
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    state = _state(store, "transformer self-attention mechanism")
    result = retrieve_node(state, scholar, store, index)

    assert len(result["passages"]) == 2
    assert all(p["text"] for p in result["passages"])
    assert len(store.get_passages(state["run_id"])) == 5
    assert span.output["textless_count"] == 2
    assert span.output["passage_count"] == 2


def test_falls_back_to_unranked_when_index_returns_nothing(store, index, span, monkeypatch):
    monkeypatch.setattr(index, "search", lambda *a, **k: [])
    scholar = StubScholar(results={"search_papers": RANK_PAPERS,
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    result = retrieve_node(_state(store, "anything"), scholar, store, index)
    assert [p["title"] for p in result["passages"]] == [p["title"] for p in RANK_PAPERS]
    assert span.output["ranked_count"] == 0
    assert span.output["retrieved_count"] == len(RANK_PAPERS)


def test_index_search_failure_falls_back_and_does_not_raise(store, index, span):
    def boom(*a, **k):
        raise RuntimeError("embedding model unavailable")
    index.search = boom  # type: ignore[method-assign]
    scholar = StubScholar(results={"search_papers": RANK_PAPERS[:2],
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    result = retrieve_node(_state(store, "anything"), scholar, store, index)
    assert len(result["passages"]) == 2


def test_dedup_across_terms_and_sources_survives_ranking(store, index, span):
    """The same title from two terms or two sources is stored once."""
    scholar = StubScholar(results={
        "search_papers": RANK_PAPERS[:1],
        "search_semantic_scholar": [_paper("attention is all you need", "dup", venue="Nature")],
        **{t: [] for t in ("search_arxiv", "search_europe_pmc", "search_core", "search_wikipedia")},
    })
    result = retrieve_node(_state(store, "attention", ["attention", "transformer"]), scholar, store, index)
    assert len(result["passages"]) == 1
    assert result["passages"][0]["source"] == "openalex"


# --- 4. concurrency and deterministic merging -------------------------------

TERM_TOOLS = ("search_papers", "search_semantic_scholar", "search_europe_pmc", "search_core")


class BarrierScholar(StubScholar):
    """Every call waits until ``expected`` calls are in flight at once.

    Sequential calls can never get past the barrier: the first one times
    out, which retrieve records as a tool error.
    """

    def __init__(self, expected: int, results: dict | None = None, timeout: float = 5.0):
        super().__init__(results=results)
        self.expected = expected
        self.timeout = timeout
        self.in_flight = 0
        self.max_in_flight = 0
        self._all_started: asyncio.Event | None = None

    async def call_tool(self, name: str, arguments: dict):
        if self._all_started is None:
            self._all_started = asyncio.Event()
        self.calls.append((name, dict(arguments)))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        if len(self.calls) >= self.expected:
            self._all_started.set()
        try:
            await asyncio.wait_for(self._all_started.wait(), self.timeout)
        finally:
            self.in_flight -= 1
        return self.results.get(name, [])


def test_source_calls_run_concurrently_in_one_loop(store, index, span):
    """Sources run side by side; one source's terms run one after another.
    2 terms: OpenAlex 2, S2 2, arXiv 1, Europe PMC 2, CORE 1, Wikipedia 1 =
    9 calls, at most 6 (one per source) in flight."""
    scholar = BarrierScholar(expected=6)
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    assert result["tool_errors"] == [], "sources in sequence would have timed out at the barrier"
    assert len(scholar.calls) == 9
    assert scholar.max_in_flight == 6


class DelayedScholar(StubScholar):
    """Answers per (tool, query); calls listed first finish last."""

    def __init__(self, answers: dict[tuple[str, str], list[dict]]):
        super().__init__()
        self.answers = answers
        self.finished: list[tuple[str, str]] = []

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, dict(arguments)))
        # Later calls get shorter delays, so completion order is reversed.
        await asyncio.sleep(max(0.0, 0.2 - 0.01 * len(self.calls)))
        self.finished.append((name, arguments["query"]))
        return self.answers.get((name, arguments["query"]), [])


def test_merge_order_is_source_then_term_regardless_of_completion(store, index, span, monkeypatch):
    monkeypatch.setattr(index, "search", lambda *a, **k: [])  # unranked: merge order shows through
    answers = {
        ("search_papers", "t1"): [_paper("OA t1", "openalex first term")],
        ("search_papers", "t2"): [_paper("OA t2", "openalex second term"),
                                  _paper("Shared title", "openalex copy")],
        ("search_semantic_scholar", "t1"): [_paper("S2 t1", "s2 first term")],
        ("search_semantic_scholar", "t2"): [_paper("S2 t2", "s2 second term")],
        ("search_arxiv", "t1"): [_paper("AX t1", "arxiv first term")],
        ("search_europe_pmc", "t1"): [_paper("EP t1", "epmc first term")],
        ("search_core", "t1"): [_paper("shared TITLE", "core copy finishes first")],
        ("search_wikipedia", "q"): [_paper("Wiki q", "background")],
    }
    scholar = DelayedScholar(answers)
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)

    assert scholar.finished[0] != ("search_papers", "t1"), "completion order really was shuffled"
    titles = [p["title"] for p in result["passages"]]
    assert titles == ["OA t1", "OA t2", "Shared title", "S2 t1", "S2 t2",
                      "AX t1", "EP t1", "Wiki q"]
    # Dedupe keeps the copy from the earlier source, not the faster one.
    shared = next(p for p in result["passages"] if p["title"] == "Shared title")
    assert shared["source"] == "openalex"


def test_tool_errors_follow_call_order(store, index, span):
    scholar = StubScholar(
        results={"search_europe_pmc": [], "search_arxiv": [], "search_core": [],
                 "search_wikipedia": []},
        raise_for={"search_papers": RuntimeError("oa down"), "search_semantic_scholar": TimeoutError("s2 slow")},
    )
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    # An ordinary failure does not stop a source; a timeout skips the other
    # terms of a source that sends them one at a time (S2).
    assert [(e["tool"], e["args"]["query"]) for e in result["tool_errors"]] == [
        ("search_papers", "t1"), ("search_papers", "t2"),
        ("search_semantic_scholar", "t1"),
    ]
    assert result["tool_errors"][2]["error"].startswith("TimeoutError")
    assert [(c["tool"], c["args"]["query"]) for c in result["retrieval_stats"]["skipped_calls"]] == [
        ("search_semantic_scholar", "t2"),
    ]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


class LimitedScholar(StubScholar):
    """Semantic Scholar stub that awaits a real limiter, like the scholar tool."""

    def __init__(self, limiter: ratelimit.MinIntervalLimiter):
        super().__init__(results={t: [] for t in SOURCE_TOOL.values()})
        self.limiter = limiter

    async def call_tool(self, name: str, arguments: dict):
        if name == "search_semantic_scholar":
            await self.limiter.acquire()
        return await super().call_tool(name, arguments)


def test_rate_limiter_spaces_concurrent_calls_in_one_loop(store, index, span):
    clock = FakeClock()
    limiter = ratelimit.MinIntervalLimiter(1.0, clock=clock, sleep=clock.sleep)
    scholar = LimitedScholar(limiter)

    retrieve_node(_state(store, "q", ["t1", "t2", "t3"]), scholar, store, index)
    assert clock.sleeps == [pytest.approx(1.0)]  # S2 is capped at two terms

    # A second run gets a fresh event loop; the limiter's lazy lock follows it
    # and the 1 s spacing still holds across the run boundary.
    retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    assert len(clock.sleeps) == 3
    assert all(s == pytest.approx(1.0) for s in clock.sleeps)
    assert [n for n, _ in scholar.calls].count("search_semantic_scholar") == 4


def test_retrieve_works_inside_a_running_event_loop(store, index, span):
    """Callers inside an async context (e.g. an async graph) still get results."""
    scholar = StubScholar(results={"search_papers": [_paper("Inside loop", "text here")],
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    state = _state(store, "loop")

    async def inner():
        return retrieve_node(state, scholar, store, index)

    result = asyncio.run(inner())
    assert [p["title"] for p in result["passages"]] == ["Inside loop"]


def test_replay_mode_concurrent_calls(store, index, span):
    scholar = ReplayableServer(scholar_server, mode="replay")
    terms = ["transformer attention mechanism neural networks",
             "backpropagation gradient descent deep learning"]
    state = _state(store, "How does attention work?", terms)
    result = retrieve_node(state, scholar, store, index)

    # Both OpenAlex cassettes were served, concurrently, in call order.
    served = [(c.tool_name, c.arguments["query"]) for c in scholar.call_log]
    assert served == [("search_papers", terms[0]), ("search_papers", terms[1])]
    stats = result["retrieval_stats"]
    assert stats["per_source"]["openalex"] >= 2
    assert stats["per_term"][terms[0]] > 0 and stats["per_term"][terms[1]] > 0
    # arXiv was asked once (first term); its missing cassette is one error.
    arxiv_errors = [e for e in result["tool_errors"] if e["tool"] == "search_arxiv"]
    assert [e["args"]["query"] for e in arxiv_errors] == [terms[0]]


# --- 5. arXiv once per run --------------------------------------------------

def test_arxiv_called_once_with_first_term(store, index, span):
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    retrieve_node(_state(store, "q", ["first", "second", "third"]), scholar, store, index)
    arxiv = [args for name, args in scholar.calls if name == "search_arxiv"]
    assert arxiv == [{"query": "first", "max_results": 3}]
    # OpenAlex runs every term; S2 and Europe PMC two; CORE once.
    expected = {"search_papers": ["first", "second", "third"],
                "search_semantic_scholar": ["first", "second"],
                "search_europe_pmc": ["first", "second"],
                "search_core": ["first"]}
    for tool in TERM_TOOLS:
        assert [a["query"] for n, a in scholar.calls if n == tool] == expected[tool]


def test_duplicate_and_empty_search_terms_are_collapsed(store, index, span):
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    retrieve_node(_state(store, "q", ["attention", " Attention ", "", "softmax"]), scholar, store, index)
    assert [a["query"] for n, a in scholar.calls if n == "search_papers"] == ["attention", "softmax"]


# --- 6. per-concept Wikipedia ----------------------------------------------

def _plan_state(store, question, terms, background_terms):
    state = _state(store, question, terms)
    state["plan"] = {"question_type": "mechanism", "concepts": [], "sub_questions": [],
                     "background_terms": background_terms, "search_terms": terms}
    return state


def test_wikipedia_queried_once_per_background_term(store, index, span):
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    state = _plan_state(store, "How does the transformer attention mechanism work?", ["t1"],
                        ["Transformer (deep learning)", "Attention (machine learning)",
                         "Softmax function", "Fourth term is over the cap"])
    retrieve_node(state, scholar, store, index)
    wiki = [args for name, args in scholar.calls if name == "search_wikipedia"]
    assert wiki == [
        {"query": "Transformer (deep learning)", "max_results": 3},
        {"query": "Attention (machine learning)", "max_results": 3},
        {"query": "Softmax function", "max_results": 3},
    ]


def test_background_term_keeps_the_article_named_by_the_term(store, index, span, monkeypatch):
    """Wikipedia's search does not always rank the article named by the term
    first (live: "Sorted array" -> Bucket sort, Sorted array, Merge sort), so
    each term asks for three hits and keeps the one whose title is the term,
    else the first hit. Still one article per term."""
    monkeypatch.setattr(index, "search", lambda *a, **k: [])
    hits = {
        "Sorted array": [_paper("Bucket sort", "Bucket sort is ..."), _paper("Sorted array", "A sorted array is ..."),
                         _paper("Merge sort", "Merge sort is ...")],
        "binary search": [_paper("Binary search", "Binary search is ..."), _paper("Search tree", "...")],
        "Logarithmic time": [_paper("Time complexity", "Time complexity is ..."), _paper("Logarithm", "...")],
    }
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})

    async def call_tool(name, arguments):
        scholar.calls.append((name, dict(arguments)))
        return hits[arguments["query"]] if name == "search_wikipedia" else []

    scholar.call_tool = call_tool
    result = retrieve_node(_plan_state(store, "q", ["t1"], list(hits)), scholar, store, index)
    assert [p["title"] for p in result["passages"]] == ["Sorted array", "Binary search", "Time complexity"]
    assert result["retrieval_stats"]["per_term"] == {"t1": 0, "Sorted array": 1, "binary search": 1,
                                                     "Logarithmic time": 1}


class SlowSourceScholar(StubScholar):
    """Europe PMC never answers in time; every other source answers at once."""

    async def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if name == "search_europe_pmc":
            await asyncio.sleep(5)
        return [_paper(f"{name} {arguments['query']}", "Some abstract text.")]


def test_slow_source_is_cut_off_at_the_source_timeout(store, index, span, monkeypatch):
    """One slow source must not hold up the step (target: a draft within 60 s
    of the question): a call still running at RETRIEVE_SOURCE_TIMEOUT seconds
    is cancelled and recorded as a tool error; the other sources are kept."""
    import time as _time

    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", "0.3")
    started = _time.perf_counter()
    result = retrieve_node(_state(store, "q", ["t1"]), SlowSourceScholar(), store, index)
    assert _time.perf_counter() - started < 3
    assert [(e["tool"], e["args"]["query"]) for e in result["tool_errors"]] == [("search_europe_pmc", "t1")]
    assert "TimeoutError" in result["tool_errors"][0]["error"]
    assert "0.3 s" in result["tool_errors"][0]["error"]
    sources = {p["source"] for p in result["passages"]}
    assert sources == {"openalex", "semantic_scholar", "arxiv", "core", "wikipedia"}


@pytest.mark.parametrize("raw, expected", [("", 10.0), ("abc", 10.0), ("0", 10.0), ("-1", 10.0),
                                           ("nan", 10.0), ("inf", 10.0), ("7.5", 7.5),
                                           ("20", 20.0)])
def test_source_timeout_env(monkeypatch, raw, expected):
    from qa_agent.nodes.retrieve import _source_timeout

    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", raw)
    assert _source_timeout() == expected


def test_source_timeout_default_is_ten_seconds(monkeypatch):
    """One slow source (Europe PMC took the full 20 s in a live run) must not
    hold the step up that long; 10 s is the default per-source budget."""
    from qa_agent.nodes.retrieve import DEFAULT_SOURCE_TIMEOUT, _source_timeout

    monkeypatch.delenv("RETRIEVE_SOURCE_TIMEOUT", raising=False)
    assert DEFAULT_SOURCE_TIMEOUT == 10.0
    assert _source_timeout() == 10.0


def test_wikipedia_falls_back_to_question_without_plan(store, index, span):
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    retrieve_node(_state(store, "What is attention?", ["t1"]), scholar, store, index)
    wiki = [args for name, args in scholar.calls if name == "search_wikipedia"]
    assert wiki == [{"query": "What is attention?", "max_results": 3}]


@pytest.mark.parametrize("plan", [None, {}, {"background_terms": []},
                                  {"background_terms": ["", "  ", 7]}, "not a dict"])
def test_wikipedia_falls_back_to_question_for_empty_plan(store, index, span, plan):
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    state = _state(store, "What is attention?", ["t1"])
    state["plan"] = plan
    retrieve_node(state, scholar, store, index)
    wiki = [args for name, args in scholar.calls if name == "search_wikipedia"]
    assert wiki == [{"query": "What is attention?", "max_results": 3}]


# A span the plan's injection sanitizer removed is not part of the information
# need: the question-level searches, the library leg and the ranking use the
# sanitized need (guardrails.model_question), the text the safety check and the
# answer checks see. Ranking on "<script>alert('xss')</script>" pulled HTML/JS
# passages to the top for "How does dropout work?" (replay eval q59).
_INJECTED = "How does attention work? <script>alert('xss')</script>"
_SANITIZED_PLAN = {"question": "How does attention work?", "injection_spans": ["<script>alert('xss')</script>"]}


def test_question_searches_use_the_sanitized_need(store, index, span):
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    state = _state(store, _INJECTED, ["t1"])
    state["plan"] = dict(_SANITIZED_PLAN)
    retrieve_node(state, scholar, store, index)
    wiki = [args for name, args in scholar.calls if name == "search_wikipedia"]
    assert wiki == [{"query": "How does attention work?", "max_results": 3}]
    assert all("script" not in args.get("query", "") for _, args in scholar.calls)


def test_library_and_ranking_use_the_sanitized_need(store, index, span, monkeypatch):
    _library(store)
    queries: list[str] = []
    original = index.search

    def search(query, top_k=10, rrf_k=60, run_id=None, where=None, **kwargs):
        queries.append(query)
        return original(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id)

    monkeypatch.setattr(index, "search", search)
    scholar = StubScholar(results={"search_papers": [_paper("Attention Is All You Need", "Attention works.")]})
    state = _state(store, _INJECTED, ["attention"])
    state["plan"] = dict(_SANITIZED_PLAN)
    retrieve_node(state, scholar, store, index)
    assert queries and set(queries) == {"How does attention work?"}, queries


def test_background_passages_dedupe_and_keep_term_order(store, index, span, monkeypatch):
    monkeypatch.setattr(index, "search", lambda *a, **k: [])

    class WikiScholar(StubScholar):
        async def call_tool(self, name, arguments):
            self.calls.append((name, dict(arguments)))
            if name != "search_wikipedia":
                return []
            q = arguments["query"]
            if q == "Softmax function":
                await asyncio.sleep(0)  # finishes later than the others
            return {
                "Transformer (deep learning)": [_paper("Transformer (deep learning)", "A transformer is ...")],
                "Attention (machine learning)": [_paper("Attention (machine learning)", "Attention is ...")],
                "Self-attention": [_paper("Attention (machine learning)", "redirected duplicate")],
                "Softmax function": [_paper("Softmax function", "The softmax function ...")],
            }[q]

    state = _plan_state(store, "q", ["t1"], ["Transformer (deep learning)", "Attention (machine learning)",
                                             "Self-attention"])
    result = retrieve_node(state, WikiScholar(), store, index)
    titles = [p["title"] for p in result["passages"]]
    assert titles == ["Transformer (deep learning)", "Attention (machine learning)"]
    assert all(p["source"] == "wikipedia" and p["tier"] == 0 for p in result["passages"])
    assert result["retrieval_stats"]["per_term"]["Self-attention"] == 0


def test_disabled_wikipedia_skips_background_terms(store, index, span, monkeypatch):
    sources = {s: True for s in ALL_SOURCES}
    sources["wikipedia"] = False
    monkeypatch.setattr("qa_agent.nodes.retrieve.get_settings", lambda: _settings_with(sources))
    scholar = StubScholar(results={t: [] for t in SOURCE_TOOL.values()})
    retrieve_node(_plan_state(store, "q", ["t1"], ["Softmax function"]), scholar, store, index)
    assert "search_wikipedia" not in scholar.called_tools()


# --- 7. library leg: hybrid index with a where filter, LIKE fallback --------

def _library(store) -> str:
    store.add_resource("res1", "Deep Learning Book", "https://www.deeplearningbook.org/", "textbook", "ml")
    return store.add_chunk("res1", "Attention lets a model focus on parts of the input.", section="Ch 10")


def _no_network():
    return StubScholar(results={t: [] for t in SOURCE_TOOL.values()})


def test_library_uses_like_search_when_index_has_no_where(store, index, span, monkeypatch):
    _library(store)
    original = index.search
    calls: list[dict] = []

    def search(query, top_k=10, rrf_k=60, run_id=None):  # the pre-`where` signature
        calls.append({"run_id": run_id})
        return original(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id)

    monkeypatch.setattr(index, "search", search)
    like_calls: list[str] = []
    real_like = store.search_chunks
    monkeypatch.setattr(store, "search_chunks",
                        lambda q, limit=20: like_calls.append(q) or real_like(q, limit=limit))

    result = retrieve_node(_state(store, "Attention"), _no_network(), store, index)
    assert like_calls == ["Attention"]
    assert all(c["run_id"] is not None for c in calls), "only the run ranking used the index"
    lib = [p for p in result["passages"] if p["source"] == "library"]
    assert len(lib) == 1 and lib[0]["url"] == "https://www.deeplearningbook.org/"
    assert result["retrieval_stats"]["library_mode"] == "like"


def _where_index(index, monkeypatch, hits_for_library):
    original = index.search
    calls: list[dict] = []

    def search(query, top_k=10, rrf_k=60, run_id=None, where=None):
        calls.append({"query": query, "top_k": top_k, "run_id": run_id, "where": where})
        if where is not None:
            return hits_for_library
        return original(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id)

    monkeypatch.setattr(index, "search", search)
    return calls


def test_library_uses_hybrid_index_when_where_is_supported(store, index, span, monkeypatch):
    chunk_id = _library(store)
    store.add_resource("res2", "Dive into Deep Learning", "https://d2l.ai/", "textbook", "ml")
    hits = [
        {"id": chunk_id, "text": "Attention lets a model focus on parts of the input.",
         "score": 0.8, "rrf_score": 0.03, "source": "library", "resource_id": "res1",
         "resource_name": "Deep Learning Book", "section": "Ch 10"},
        # A passage an earlier run stored from the library: it carries a
        # run_id and must not be taken for a library chunk.
        {"id": "old-run-passage", "text": "Old copy.", "score": 0.7, "rrf_score": 0.02,
         "source": "library", "run_id": "some-old-run", "title": "Deep Learning Book"},
        {"id": "chunk-2", "text": "Queries, keys and values are projections of the input.",
         "score": 0.6, "rrf_score": 0.01, "source": "library", "resource_id": "res2",
         "resource_name": "Dive into Deep Learning", "section": "11.1"},
        {"id": "chunk-3", "text": "Multi-head attention runs several attention layers in parallel.",
         "score": 0.5, "rrf_score": 0.01, "source": "library", "resource_id": "res2",
         "resource_name": "Dive into Deep Learning", "section": "11.5"},
    ]
    calls = _where_index(index, monkeypatch, hits)

    def no_like(*a, **k):
        raise AssertionError("LIKE search must not run when the hybrid leg found chunks")

    monkeypatch.setattr(store, "search_chunks", no_like)
    monkeypatch.setenv("RETRIEVE_TOP_K", "10")

    state = _state(store, "How does attention work?")
    result = retrieve_node(state, _no_network(), store, index)

    lib_calls = [c for c in calls if c["where"] is not None]
    assert len(lib_calls) == 1
    # Run copies (kind "run") are excluded by the filter itself.
    assert lib_calls[0]["where"] == {"source": "library", "kind": {"$ne": "run"}}
    assert lib_calls[0]["query"] == "How does attention work?"
    assert lib_calls[0]["top_k"] >= 5

    lib = [p for p in result["passages"] if p["source"] == "library"]
    by_text = {p["text"]: p for p in lib}
    assert set(by_text) == {h["text"] for h in hits if "run_id" not in h}, "two chunks of one book both kept"
    first = by_text["Attention lets a model focus on parts of the input."]
    assert first["title"] == "Deep Learning Book"
    assert first["url"] == "https://www.deeplearningbook.org/"
    assert first["tier"] == 1 and first["authors"] == [] and first["doi"] is None
    assert by_text["Queries, keys and values are projections of the input."]["url"] == "https://d2l.ai/"
    for p in lib:
        assert PASSAGE_FIELDS <= set(p)
    stored = {p["text"]: p for p in store.get_passages(state["run_id"])}
    assert stored[first["text"]]["title"] == "Deep Learning Book - Ch 10"
    assert result["retrieval_stats"]["library_mode"] == "hybrid"
    assert result["retrieval_stats"]["per_source"]["library"] == 3


def test_library_caps_hybrid_hits_at_five(store, index, span, monkeypatch):
    _library(store)
    hits = [{"id": f"c{i}", "text": f"Chunk {i} about attention.", "score": 1 - i / 10,
             "rrf_score": 0.01, "source": "library", "resource_id": "res1",
             "resource_name": "Deep Learning Book", "section": f"S{i}"} for i in range(8)]
    _where_index(index, monkeypatch, hits)
    result = retrieve_node(_state(store, "attention"), _no_network(), store, index)
    assert result["retrieval_stats"]["per_source"]["library"] == 5


def test_library_fetches_deeper_when_earlier_run_copies_crowd_out_chunks(store, index, span, monkeypatch):
    """Every run indexes its library passages again (source "library" plus a
    run_id). When those copies fill the first page of hits, the leg asks for
    a deeper page instead of returning fewer than five chunks."""
    _library(store)
    copies = [{"id": f"old{i}", "text": f"Chunk {i % 3} about attention.", "score": 0.9, "rrf_score": 0.03,
               "source": "library", "run_id": f"run{i}"} for i in range(13)]
    chunks = [{"id": f"c{i}", "text": f"Chunk {i} about attention.", "score": 0.8 - i / 100,
               "rrf_score": 0.02, "source": "library", "resource_id": "res1",
               "resource_name": "Deep Learning Book", "section": f"S{i}"} for i in range(6)]
    original = index.search
    calls: list[int] = []

    def search(query, top_k=10, rrf_k=60, run_id=None, where=None):
        if where is None:
            return original(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id)
        calls.append(top_k)
        return (copies + chunks)[:top_k]

    monkeypatch.setattr(index, "search", search)
    result = retrieve_node(_state(store, "attention"), _no_network(), store, index)
    assert len(calls) == 2 and calls[1] > calls[0]
    assert result["retrieval_stats"]["library_mode"] == "hybrid"
    assert result["retrieval_stats"]["per_source"]["library"] == 5


def test_library_falls_back_to_like_when_hybrid_finds_nothing(store, index, span, monkeypatch):
    _library(store)
    _where_index(index, monkeypatch, [])
    result = retrieve_node(_state(store, "Attention"), _no_network(), store, index)
    assert [p["source"] for p in result["passages"]] == ["library"]
    assert result["retrieval_stats"]["library_mode"] == "like"


def test_library_hybrid_failure_falls_back_to_like(store, index, span, monkeypatch):
    _library(store)
    original = index.search

    def search(query, top_k=10, rrf_k=60, run_id=None, where=None):
        if where is not None:
            raise RuntimeError("where filter exploded")
        return original(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id)

    monkeypatch.setattr(index, "search", search)
    result = retrieve_node(_state(store, "Attention"), _no_network(), store, index)
    assert [p["source"] for p in result["passages"]] == ["library"]


# --- 8. retrieval_stats -----------------------------------------------------

def test_retrieval_stats_content(store, index, span, monkeypatch):
    monkeypatch.setenv("RETRIEVE_TOP_K", "3")
    scholar = StubScholar(results={
        "search_papers": RANK_PAPERS[:3] + [_paper("No abstract paper", "")],
        "search_semantic_scholar": [_paper("Semantic paper on attention", "Self-attention weights tokens.")],
        "search_arxiv": [], "search_europe_pmc": [], "search_core": [],
        "search_wikipedia": [_paper("Attention (machine learning)", "Attention is a weighting technique.")],
    })
    state = _plan_state(store, "transformer self-attention mechanism", ["attention", "transformer"],
                        ["Attention (machine learning)"])
    result = retrieve_node(state, scholar, store, index)
    stats = result["retrieval_stats"]

    assert set(stats) >= {"per_source", "per_term", "textless_dropped", "ranked"}
    # Terms 2 returns the same titles again, so dedupe credits term 1 only.
    assert stats["per_source"] == {"openalex": 4, "semantic_scholar": 1, "arxiv": 0, "europe_pmc": 0,
                                   "core": 0, "library": 0, "wikipedia": 1}
    assert stats["per_term"] == {"attention": 5, "transformer": 0, "Attention (machine learning)": 1}

    stored = {p["title"]: p["id"] for p in store.get_passages(state["run_id"])}
    assert stats["textless_dropped"] == [stored["No abstract paper"]]

    ranked = stats["ranked"]
    kept = [r for r in ranked if r["kept"]]
    assert [r["id"] for r in kept] == [p["id"] for p in result["passages"]]
    assert [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    assert [r["rank"] for r in kept] == [1, 2, 3]
    assert len(ranked) >= 3, "every text-bearing hit is recorded, not only the kept ones"
    for r in ranked:
        assert set(r) == {"id", "rank", "rrf_score", "score", "vector_rank", "vector_score",
                          "bm25_rank", "bm25_score", "kept"}
        assert isinstance(r["rrf_score"], float) and r["rrf_score"] > 0
        assert r["vector_rank"] is not None or r["bm25_rank"] is not None
    rrf = [r["rrf_score"] for r in ranked]
    assert rrf == sorted(rrf, reverse=True)
    assert json_roundtrip(stats) == stats
    assert span.output["retrieval_stats"]["per_source"] == stats["per_source"]


def test_retrieval_stats_ranked_empty_when_unranked(store, index, span, monkeypatch):
    monkeypatch.setattr(index, "search", lambda *a, **k: [])
    scholar = StubScholar(results={"search_papers": RANK_PAPERS[:2],
                                   **{t: [] for t in SOURCE_TOOL.values() if t != "search_papers"}})
    result = retrieve_node(_state(store, "anything"), scholar, store, index)
    assert result["retrieval_stats"]["ranked"] == []
    assert len(result["passages"]) == 2


def json_roundtrip(value):
    import json
    return json.loads(json.dumps(value))


# --- 9. the retrieval record (run_steps / RunView) ----------------------------

def test_retrieval_record_shape(store, index, span, monkeypatch):
    monkeypatch.setenv("RETRIEVE_TOP_K", "2")
    scholar = StubScholar(results={
        "search_papers": RANK_PAPERS[:3] + [_paper("No abstract paper", "")],
        "search_semantic_scholar": [], "search_arxiv": [], "search_europe_pmc": [],
        "search_wikipedia": [_paper("Attention (machine learning)", "Attention is a weighting technique.")],
    })  # CORE has no cassette: one tool error
    state = _plan_state(store, "transformer self-attention mechanism", ["attention"],
                        ["Attention (machine learning)"])
    result = retrieve_node(state, scholar, store, index)
    rec = result["retrieval_stats"]

    assert rec["question"] == "transformer self-attention mechanism"
    assert rec["search_terms"] == ["attention"]
    assert rec["top_k"] == 2 and rec["rrf_k"] == 60
    assert rec["retrieved_count"] == len(store.get_passages(state["run_id"])) == 5
    assert rec["textless_count"] == 1 and len(rec["textless_dropped"]) == 1
    assert rec["term_counts"]["attention"] == {"openalex": 4}
    assert rec["term_counts"]["Attention (machine learning)"] == {"wikipedia": 1}
    assert rec["tool_calls"] == 6
    assert rec["calls_by_source"] == {"openalex": 1, "semantic_scholar": 1, "arxiv": 1,
                                      "europe_pmc": 1, "core": 1, "wikipedia": 1}
    assert [e["tool"] for e in rec["tool_errors"]] == ["search_core"]
    assert rec["library_count"] == 0 and rec["skipped_sources"] == []
    assert rec["skipped_calls"] == []
    assert rec["scholar_mode"] is None  # a stub without a mode

    kept = [r["id"] for r in rec["ranked"] if r["kept"]]
    assert kept == [p["id"] for p in result["passages"]]
    ranked_ids = {r["id"] for r in rec["ranked"]}
    text_ids = {p["id"] for p in store.get_passages(state["run_id"]) if p["text"]}
    assert ranked_ids | set(rec["unranked_ids"]) == text_ids
    assert not ranked_ids & set(rec["unranked_ids"])

    sample = rec["raw_samples"]["openalex"]
    assert sample["raw"]["title"] == "Attention Is All You Need"
    assert sample["passage_id"] in {p["id"] for p in store.get_passages(state["run_id"])}
    assert set(rec["raw_samples"]) == {"openalex", "wikipedia"}
    assert json_roundtrip(rec) == rec


def test_raw_samples_cut_long_values(store, index, span):
    long_abstract = "word " * 200
    scholar = StubScholar(results={**{t: [] for t in SOURCE_TOOL.values()},
                                   "search_papers": [_paper("Long paper", long_abstract)]})
    result = retrieve_node(_state(store, "long"), scholar, store, index)
    raw = result["retrieval_stats"]["raw_samples"]["openalex"]["raw"]
    assert len(raw["abstract"]) == 300
    assert raw["publication_year"] == 2020


def test_library_binary_search_found_through_the_hybrid_index(store, index, span):
    """A library chunk indexed by ingestion (source "library", no run_id) is
    found by the question through the hybrid leg, not the LIKE fallback."""
    store.add_resource("mit6006", "MIT 6.006 Introduction to Algorithms",
                       "https://ocw.mit.edu/6-006", "course", "algorithms")
    chunk_text = ("Binary search finds an item in a sorted array by repeatedly halving "
                  "the search interval until the target is found.")
    cid = store.add_chunk("mit6006", chunk_text, section="Lecture 1")
    index.add_passages([{"id": cid, "text": chunk_text, "source": "library", "kind": "library",
                         "tier": 1, "resource_id": "mit6006",
                         "resource_name": "MIT 6.006 Introduction to Algorithms",
                         "section": "Lecture 1", "url": "https://ocw.mit.edu/6-006"}])
    result = retrieve_node(_state(store, "How does binary search work?"), _no_network(), store, index)
    lib = [p for p in result["passages"] if p["source"] == "library"]
    assert lib and lib[0]["text"] == chunk_text
    assert lib[0]["title"] == "MIT 6.006 Introduction to Algorithms"
    assert result["retrieval_stats"]["library_mode"] == "hybrid"
    assert result["retrieval_stats"]["library_count"] == 1
    assert result["retrieval_stats"]["raw_samples"]["library"]["raw"]["section"] == "Lecture 1"


def test_library_like_fallback_tries_each_search_term(store, index, span, monkeypatch):
    store.add_resource("res1", "Algorithms", "https://example.org/alg", "textbook", "algorithms")
    store.add_chunk("res1", "Quicksort partitions the array around a pivot.", section="Ch 7")
    _where_index(index, monkeypatch, [])
    queries: list[str] = []
    real_like = store.search_chunks
    monkeypatch.setattr(store, "search_chunks",
                        lambda q, limit=20: queries.append(q) or real_like(q, limit=limit))
    result = retrieve_node(_state(store, "zzz unrelated words", ["quicksort pivot"]),
                           _no_network(), store, index)
    assert queries == ["zzz unrelated words", "quicksort pivot"]
    assert [p["source"] for p in result["passages"]] == ["library"]
    assert result["retrieval_stats"]["library_mode"] == "like"


def test_run_passages_are_indexed_with_kind_run(store, index, span):
    scholar = StubScholar(results={**{t: [] for t in SOURCE_TOOL.values()},
                                   "search_papers": RANK_PAPERS[:1]})
    state = _state(store, "transformer")
    retrieve_node(state, scholar, store, index)
    hits = index.search("transformer self-attention", top_k=5, where={"kind": "run"})
    assert [h["run_id"] for h in hits] == [state["run_id"]]


def test_library_leg_is_not_crowded_by_run_copies_in_a_real_index(store, index, span):
    """Every run indexes its library passages again (kind "run"). However
    many copies earlier runs left, the library leg finds the chunk on the
    first page: retrieval does not drift as the store grows."""
    chunk_id = _library(store)
    text = "Attention lets a model focus on parts of the input."
    index.add_passages([{"id": chunk_id, "text": text, "source": "library", "tier": 1,
                         "resource_id": "res1", "resource_name": "Deep Learning Book"}])
    # A run copy is indexed as "title. text", and here it matches the
    # question better than the chunk itself.
    copy_text = f"How does attention work? Deep Learning Book. {text}"
    index.add_passages([{"id": f"copy{i}", "text": copy_text, "source": "library", "kind": "run",
                         "run_id": f"old-run-{i}", "title": "Deep Learning Book"} for i in range(120)])
    hits = _library_index_hits(index, "How does attention work?")
    assert [h["id"] for h in hits] == [chunk_id]


# --- 10. source reliability ---------------------------------------------------------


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
def live_limits(monkeypatch, tmp_path):
    """Real limiters on a fake clock; CORE's cooldown file in tmp_path."""
    from qa_agent.servers import scholar as scholar_mod

    clock = FakeLimitClock()
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
        monkeypatch.setattr(limiter, "clock", clock)
        monkeypatch.setattr(limiter, "sleep", clock.sleep)
    monkeypatch.setattr(scholar_mod, "CORE_COOLDOWN_PATH", tmp_path / "core_cooldown.json")
    monkeypatch.setenv("CORE_API_KEY", "")  # blank: load_dotenv never refills it
    for var in ("RETRIEVE_SOURCE_TIMEOUT", "RETRIEVE_MAX_QUEUE_WAIT"):
        monkeypatch.delenv(var, raising=False)
    ratelimit.clear_cooldowns()
    yield clock
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
    ratelimit.clear_cooldowns()


class LiveStub(StubScholar):
    """A stub that says it calls the network (mode "live")."""

    mode = "live"


def _all_empty() -> dict:
    return {t: [] for t in SOURCE_TOOL.values()}


class InFlightScholar(StubScholar):
    """Tracks how many calls of each tool are in flight at once."""

    def __init__(self):
        super().__init__(results=_all_empty())
        self.in_flight: dict[str, int] = {}
        self.max_per_tool: dict[str, int] = {}
        self.total = 0
        self.max_total = 0

    async def call_tool(self, name, arguments):
        self.in_flight[name] = self.in_flight.get(name, 0) + 1
        self.total += 1
        self.max_per_tool[name] = max(self.max_per_tool.get(name, 0), self.in_flight[name])
        self.max_total = max(self.max_total, self.total)
        try:
            await asyncio.sleep(0.02)
            return await super().call_tool(name, arguments)
        finally:
            self.in_flight[name] -= 1
            self.total -= 1


def test_one_sources_terms_run_one_at_a_time(store, index, span):
    """Except for the sources without a limiter of ours (OpenAlex and Europe
    PMC send their terms side by side)."""
    scholar = InFlightScholar()
    retrieve_node(_state(store, "q", ["t1", "t2", "t3"]), scholar, store, index)
    serial = {t: n for t, n in scholar.max_per_tool.items()
              if t not in ("search_papers", "search_europe_pmc")}
    assert set(serial.values()) == {1}
    assert scholar.max_per_tool["search_papers"] == 3
    assert scholar.max_per_tool["search_europe_pmc"] == 2
    assert scholar.max_total > 1  # sources still overlap


def test_term_caps_per_source():
    from qa_agent.nodes.retrieve import MAX_TERMS, _plan_calls

    assert MAX_TERMS == {"arxiv": 1, "core": 1, "semantic_scholar": 2, "europe_pmc": 2}
    enabled = {s: True for s in ALL_SOURCES}
    calls = _plan_calls("q", ["a", "b", "c", "d"], [], enabled)
    per_source: dict[str, list[str]] = {}
    for c in calls:
        per_source.setdefault(c.source, []).append(c.query)
    assert per_source == {"openalex": ["a", "b", "c", "d"], "semantic_scholar": ["a", "b"],
                          "arxiv": ["a"], "europe_pmc": ["a", "b"], "core": ["a"], "wikipedia": ["q"]}


def test_timeout_skips_the_sources_remaining_terms(store, index, span, monkeypatch):
    """A source that sends one term at a time (here Semantic Scholar, behind
    its limiter) skips its remaining terms after a timeout."""
    monkeypatch.setenv("RETRIEVE_TIMEOUT_SEMANTIC_SCHOLAR", "0.2")

    class Slow(StubScholar):
        async def call_tool(self, name, arguments):
            self.calls.append((name, dict(arguments)))
            if name == "search_semantic_scholar":
                await asyncio.sleep(3)
            return []

    scholar = Slow()
    result = retrieve_node(_state(store, "q", ["t1", "t2", "t3"]), scholar, store, index)
    assert [a["query"] for n, a in scholar.calls if n == "search_semantic_scholar"] == ["t1"]
    assert [(e["tool"], e["args"]["query"]) for e in result["tool_errors"]] == [("search_semantic_scholar", "t1")]
    stats = result["retrieval_stats"]
    skipped = [(c["tool"], c["args"]["query"]) for c in stats["skipped_calls"]]
    assert skipped == [("search_semantic_scholar", "t2")]
    assert all(c["source"] == "semantic_scholar" and "TimeoutError" in c["reason"]
               for c in stats["skipped_calls"])
    assert stats["calls_by_source"]["semantic_scholar"] == 1
    assert stats["tool_calls"] == sum(stats["calls_by_source"].values())
    assert "semantic_scholar" not in stats["skipped_sources"]  # it was called


def test_a_parallel_sources_terms_time_out_side_by_side(store, index, span, monkeypatch):
    """OpenAlex sends every term at once: each times out on its own deadline,
    together, and none is skipped."""
    import time as _time

    monkeypatch.setenv("RETRIEVE_TIMEOUT_OPENALEX", "0.2")

    class Slow(StubScholar):
        async def call_tool(self, name, arguments):
            self.calls.append((name, dict(arguments)))
            if name == "search_papers":
                await asyncio.sleep(3)
            return []

    started = _time.perf_counter()
    result = retrieve_node(_state(store, "q", ["t1", "t2", "t3"]), Slow(), store, index)
    assert _time.perf_counter() - started < 2.5
    assert [(e["tool"], e["args"]["query"]) for e in result["tool_errors"]] == [
        ("search_papers", "t1"), ("search_papers", "t2"), ("search_papers", "t3")]
    assert result["retrieval_stats"]["skipped_calls"] == []


def _timing_out_transport(monkeypatch, seen: list):
    """Every scholar request times out in httpx, as against a source that
    accepts the connection and never answers: httpx's timeout (cut to just
    under the deadline) fires before retrieve's wait_for does."""
    import httpx

    real_client = httpx.AsyncClient

    def handler(request):
        seen.append(str(request.url))
        raise httpx.ReadTimeout("timed out", request=request)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)


async def test_an_httpx_timeout_skips_the_sources_remaining_terms(live_limits, monkeypatch):
    """Review finding: the tool's httpx timeout fired first and came back as
    a plain SourceError, so every remaining term of a hanging source still
    waited out its deadline."""
    from qa_agent.nodes import retrieve as R

    seen: list = []
    _timing_out_transport(monkeypatch, seen)
    monkeypatch.setenv("RETRIEVE_TIMEOUT_SEMANTIC_SCHOLAR", "3")
    monkeypatch.setenv("RETRIEVE_CUT", "0")
    scholar = ReplayableServer(scholar_server, mode="live")
    calls = [R._Call("semantic_scholar", "search_semantic_scholar", t, 3) for t in ("t1", "t2")]

    class NoIndex:
        def search(self, *args, **kwargs):
            return []

    results, _library = await R._gather_all(
        scholar, calls, NoIndex(), "q", {"semantic_scholar": R._source_timeout("semantic_scholar")}, 30)
    assert len(seen) == 1, "the second term must not reach the hanging source"
    first, second = results
    assert R._stops_source(first)
    error, status = R._describe_error(first)
    assert error.startswith("TimeoutError: semantic_scholar: no reply within ") and status is None
    import re as _re

    waited = float(_re.search(r"within ([0-9.]+) s", error).group(1))
    assert 2.0 <= waited <= 2.5, "httpx's timeout: just under the 3 s deadline"
    assert error.endswith("(ReadTimeout)")
    assert isinstance(second, R._Skipped) and "TimeoutError" in second.reason


def test_an_httpx_timeout_is_reported_as_a_timeout(store, index, span, live_limits, monkeypatch):
    from qa_agent.evidence.source_health import source_health

    seen: list = []
    _timing_out_transport(monkeypatch, seen)
    monkeypatch.setenv("SOURCES_DISABLED", "openalex,europe_pmc,arxiv,core,wikipedia")
    monkeypatch.setenv("RETRIEVE_TIMEOUT_SEMANTIC_SCHOLAR", "3")
    scholar = ReplayableServer(scholar_server, mode="live")
    state = _state(store, "q", ["t1", "t2"])
    result = retrieve_node(state, scholar, store, index)
    assert len(seen) == 1
    [err] = result["tool_errors"]
    assert err["tool"] == "search_semantic_scholar" and err["error"].startswith("TimeoutError: semantic_scholar")
    stats = result["retrieval_stats"]
    assert [(c["tool"], c["args"]["query"]) for c in stats["skipped_calls"]] == [
        ("search_semantic_scholar", "t2")]
    assert stats["calls_by_source"]["semantic_scholar"] == 1

    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(state["run_id"], seq=2, node="retrieve", attempt=1, started_at=now,
                       finished_at=now, elapsed_s=1.0, output={**stats, "tool_errors": result["tool_errors"]})
    health = source_health(store)["semantic_scholar"]
    assert (health["calls"], health["errors"], health["timeouts"], health["skipped"]) == (1, 1, 1, 1)


def test_a_wrapped_source_timeout_stops_the_source():
    """_stops_source also recognises the tool's SourceTimeout inside the MCP
    ToolError wrapper (as a caller outside _call_one sees it)."""
    from mcp.server.mcpserver.exceptions import ToolError

    from qa_agent.nodes.retrieve import _stops_source
    from qa_agent.servers.scholar import SourceTimeout

    cause = SourceTimeout("europe_pmc", "no reply within 2.5 s (ReadTimeout)")
    try:
        raise ToolError(f"Error executing tool search_europe_pmc: {cause}") from cause
    except ToolError as exc:
        assert _stops_source(exc)


def _wrapped_source_error(tool: str, source: str, status: int):
    """What the MCP server raises for a SourceError: a ToolError wrapper whose
    __cause__ is the SourceError."""
    from mcp.server.mcpserver.exceptions import ToolError

    from qa_agent.servers.scholar import SourceError

    cause = SourceError(source, "unexpected response", status=status)
    try:
        raise ToolError(f"Error executing tool {tool}: {cause}") from cause
    except ToolError as exc:
        return exc


def test_429_skips_the_sources_remaining_terms_and_keeps_the_real_cause(store, index, span):
    scholar = StubScholar(results=_all_empty(),
                          raise_for={"search_semantic_scholar": _wrapped_source_error(
                              "search_semantic_scholar", "semantic_scholar", 429)})
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    assert [a["query"] for n, a in scholar.calls if n == "search_semantic_scholar"] == ["t1"]
    [err] = result["tool_errors"]
    assert err["status"] == 429
    assert err["error"].startswith("SourceError: semantic_scholar: unexpected response (HTTP 429)")
    assert [(c["tool"], c["args"]["query"]) for c in result["retrieval_stats"]["skipped_calls"]] == [
        ("search_semantic_scholar", "t2")]


def test_other_source_errors_do_not_skip_terms(store, index, span):
    scholar = StubScholar(results=_all_empty(),
                          raise_for={"search_papers": _wrapped_source_error("search_papers", "openalex", 503)})
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    assert [e["status"] for e in result["tool_errors"]] == [503, 503]
    assert result["retrieval_stats"]["skipped_calls"] == []


async def _raise_source_error_tool(query: str, max_results: int = 5) -> list[dict]:
    from qa_agent.servers.scholar import SourceError

    raise SourceError("openalex", "unexpected response", status=503)


def test_source_error_survives_the_real_mcp_wrapper(store, index, span, live_limits):
    from mcp.server import MCPServer

    toy = MCPServer(name="toy-scholar", description="offline")
    toy.tool(name="search_papers", description="fails")(_raise_source_error_tool)

    async def ok(query: str, max_results: int = 5) -> list[dict]:
        return []

    for tool in SOURCE_TOOL.values():
        if tool != "search_papers":
            toy.tool(name=tool, description=tool)(ok)
    scholar = ReplayableServer(toy, mode="live")
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    [err] = result["tool_errors"]
    assert err["tool"] == "search_papers" and err["status"] == 503
    assert "openalex: unexpected response (HTTP 503)" in err["error"]


def test_unexpected_tool_error_reports_its_cause(store, index, span):
    from mcp.server.mcpserver.exceptions import UnexpectedToolError

    try:
        try:
            raise KeyError("results")
        except KeyError as inner:
            raise UnexpectedToolError("Error executing tool search_papers") from inner
    except UnexpectedToolError as exc:
        wrapped = exc
    scholar = StubScholar(results=_all_empty(), raise_for={"search_papers": wrapped})
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    [err] = result["tool_errors"]
    assert err["error"].startswith("KeyError")
    assert err["status"] is None


def test_core_cooldown_skips_core_in_live_mode(store, index, span, live_limits, monkeypatch):
    from qa_agent.servers import scholar as scholar_mod

    monkeypatch.setattr(scholar_mod, "_wall_now", lambda: 1000.0)
    scholar_mod.start_core_cooldown(300.0)
    scholar = LiveStub(results=_all_empty())
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert "search_core" not in scholar.called_tools()
    stats = result["retrieval_stats"]
    assert "core" in stats["skipped_sources"]
    assert result["tool_errors"] == []
    [skip] = stats["skipped_calls"]
    assert skip["tool"] == "search_core" and "cooldown" in skip["reason"]
    assert stats["calls_by_source"]["core"] == 0
    assert stats["scholar_mode"] == "live"


def test_core_cooldown_is_ignored_in_replay(store, index, span, live_limits, monkeypatch):
    from qa_agent.servers import scholar as scholar_mod

    monkeypatch.setattr(scholar_mod, "_wall_now", lambda: 1000.0)
    scholar_mod.start_core_cooldown(300.0)

    class ReplayStub(StubScholar):
        mode = "replay"

    scholar = ReplayStub(results=_all_empty())
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert "search_core" in scholar.called_tools()
    assert "core" not in result["retrieval_stats"]["skipped_sources"]


def test_deadline_starts_after_the_rate_limit_slot(store, index, span, live_limits, monkeypatch):
    """Waiting for arXiv's slot must not eat into the call's own timeout."""
    monkeypatch.setenv("RETRIEVE_TIMEOUT_ARXIV", "0.3")
    real_acquire = ratelimit.acquire_slot

    async def slow_slot(source, max_wait=None):
        if source == "arxiv":
            await asyncio.sleep(0.5)  # longer than the arXiv timeout
        return await real_acquire(source, max_wait=max_wait)

    monkeypatch.setattr(ratelimit, "acquire_slot", slow_slot)
    seen: dict[str, float | None] = {}

    class Recording(LiveStub):
        async def call_tool(self, name, arguments):
            seen[name] = ratelimit.deadline_remaining()
            return await super().call_tool(name, arguments)

    result = retrieve_node(_state(store, "q"), Recording(results=_all_empty()), store, index)
    assert result["tool_errors"] == []
    assert 0.0 < seen["search_arxiv"] <= 0.3
    assert seen["search_papers"] == pytest.approx(25.0, abs=1.0)


def test_live_call_consumes_the_granted_slot(store, index, span, live_limits):
    """retrieve takes arXiv's slot; the tool's own acquire must not wait again."""
    class ToolLike(LiveStub):
        async def call_tool(self, name, arguments):
            if name == "search_arxiv":
                await ratelimit.ARXIV.acquire()
            return await super().call_tool(name, arguments)

    ratelimit.ARXIV.last = live_limits.now - 1.0
    retrieve_node(_state(store, "q"), ToolLike(results=_all_empty()), store, index)
    assert live_limits.sleeps == [pytest.approx(2.0)]


def test_a_slot_too_far_away_skips_the_call(store, index, span, live_limits, monkeypatch):
    monkeypatch.setenv("RETRIEVE_MAX_QUEUE_WAIT", "30")
    for _ in range(10):  # CORE's anonymous window is full for 600 s
        ratelimit.CORE.timestamps.append(live_limits.now)
    scholar = LiveStub(results=_all_empty())
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert "search_core" not in scholar.called_tools()
    [skip] = result["retrieval_stats"]["skipped_calls"]
    assert skip["tool"] == "search_core" and "rate limit" in skip["reason"]
    assert result["tool_errors"] == []
    assert live_limits.sleeps == []


def test_replay_mode_takes_no_rate_limit_slots(store, index, span, live_limits):
    ratelimit.ARXIV.last = live_limits.now  # a real call would wait 3 s

    class ReplayStub(StubScholar):
        mode = "replay"

    retrieve_node(_state(store, "q"), ReplayStub(results=_all_empty()), store, index)
    assert live_limits.sleeps == []


def test_loop_http_client_is_closed_after_the_step(store, index, span, monkeypatch):
    from qa_agent.servers import scholar as scholar_mod

    closed: list[bool] = []

    async def close():
        closed.append(True)

    monkeypatch.setattr(scholar_mod, "close_loop_client", close)
    retrieve_node(_state(store, "q"), StubScholar(results=_all_empty()), store, index)
    assert closed == [True]


@pytest.mark.parametrize("source, expected", [
    ("openalex", 25.0), ("europe_pmc", 8.0), ("semantic_scholar", 15.0),
    ("arxiv", 10.0), ("core", 10.0), ("wikipedia", 10.0),
])
def test_per_source_timeout_defaults(monkeypatch, source, expected):
    from qa_agent.nodes.retrieve import _source_timeout

    monkeypatch.delenv("RETRIEVE_SOURCE_TIMEOUT", raising=False)
    monkeypatch.delenv(f"RETRIEVE_TIMEOUT_{source.upper()}", raising=False)
    assert _source_timeout(source) == expected


def test_per_source_timeout_env_beats_the_global_one(monkeypatch):
    from qa_agent.nodes.retrieve import _source_timeout

    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", "7")
    monkeypatch.setenv("RETRIEVE_TIMEOUT_OPENALEX", "40")
    monkeypatch.delenv("RETRIEVE_TIMEOUT_ARXIV", raising=False)
    assert _source_timeout("openalex") == 40.0
    assert _source_timeout("arxiv") == 7.0
    monkeypatch.setenv("RETRIEVE_TIMEOUT_OPENALEX", "nonsense")
    assert _source_timeout("openalex") == 7.0


# --- 11. rate limits are the source's, not ours ---------------------------------------


def test_s2_rate_limit_is_not_a_tool_error_when_other_sources_answered(store, index, span):
    """Semantic Scholar answers 429 even to a keyed client at a polite pace
    (2026-12-06). When other sources returned papers the 429 is recorded in
    retrieval_stats["rate_limited_calls"], not as a tool error, so the
    tool-call gate counts only real failures."""
    results = _all_empty()
    results["search_papers"] = [_paper("Binary search", "Binary search halves the interval.")]
    scholar = StubScholar(results=results, raise_for={"search_semantic_scholar": _wrapped_source_error(
        "search_semantic_scholar", "semantic_scholar", 429)})
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    stats = result["retrieval_stats"]
    assert result["tool_errors"] == [] and stats["tool_errors"] == []
    [limited] = stats["rate_limited_calls"]
    assert limited["tool"] == "search_semantic_scholar" and limited["source"] == "semantic_scholar"
    assert limited["status"] == 429 and limited["args"]["query"] == "t1"
    assert "(HTTP 429)" in limited["error"]
    # The call was made (it counts as a call), its second term was skipped.
    assert stats["calls_by_source"]["semantic_scholar"] == 1
    assert [(c["tool"], c["args"]["query"]) for c in stats["skipped_calls"]] == [
        ("search_semantic_scholar", "t2")]
    assert span.output["rate_limited_call_count"] == 1


def test_s2_rate_limit_is_a_tool_error_when_nothing_else_answered(store, index, span):
    scholar = StubScholar(results=_all_empty(), raise_for={"search_semantic_scholar": _wrapped_source_error(
        "search_semantic_scholar", "semantic_scholar", 429)})
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    [err] = result["tool_errors"]
    assert err["status"] == 429
    assert result["retrieval_stats"]["rate_limited_calls"] == []


def test_other_sources_rate_limits_stay_tool_errors(store, index, span):
    results = _all_empty()
    results["search_papers"] = [_paper("Binary search", "Binary search halves the interval.")]
    results.pop("search_core")
    scholar = StubScholar(results=results, raise_for={"search_core": _wrapped_source_error(
        "search_core", "core", 429)})
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert [(e["tool"], e["status"]) for e in result["tool_errors"]] == [("search_core", 429)]
    assert result["retrieval_stats"]["rate_limited_calls"] == []


def test_s2_errors_other_than_429_stay_tool_errors(store, index, span):
    results = _all_empty()
    results["search_papers"] = [_paper("Binary search", "Binary search halves the interval.")]
    scholar = StubScholar(results=results, raise_for={"search_semantic_scholar": _wrapped_source_error(
        "search_semantic_scholar", "semantic_scholar", 500)})
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert [e["status"] for e in result["tool_errors"]] == [500]
    assert result["retrieval_stats"]["rate_limited_calls"] == []


def test_s2_cooldown_skips_s2_in_live_mode(store, index, span, live_limits):
    ratelimit.start_cooldown("semantic_scholar", 60.0)
    scholar = LiveStub(results=_all_empty())
    result = retrieve_node(_state(store, "q", ["t1", "t2"]), scholar, store, index)
    assert "search_semantic_scholar" not in scholar.called_tools()
    stats = result["retrieval_stats"]
    assert "semantic_scholar" in stats["skipped_sources"]
    assert result["tool_errors"] == []
    skips = [c for c in stats["skipped_calls"] if c["source"] == "semantic_scholar"]
    assert len(skips) == 2 and all("cooldown" in c["reason"] for c in skips)
    assert stats["calls_by_source"]["semantic_scholar"] == 0


def test_s2_cooldown_is_ignored_in_replay(store, index, span, live_limits):
    ratelimit.start_cooldown("semantic_scholar", 60.0)

    class ReplayStub(StubScholar):
        mode = "replay"

    scholar = ReplayStub(results=_all_empty())
    result = retrieve_node(_state(store, "q"), scholar, store, index)
    assert "search_semantic_scholar" in scholar.called_tools()
    assert "semantic_scholar" not in result["retrieval_stats"]["skipped_sources"]


def test_a_real_s2_429_reaches_retrieve_as_rate_limited(store, index, span, live_limits, monkeypatch,
                                                        tmp_path):
    """End to end through the real scholar server and MCP wrapper, httpx on a
    MockTransport: S2 answers 429, OpenAlex answers. The 429 is recorded as
    rate limited, S2 cools down, and the next run skips S2 without a request.
    Anonymous (no key, whatever .env holds): one request, never retried."""
    import httpx

    from qa_agent.servers import scholar as scholar_mod

    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.setenv("S2_COOLDOWN_PATH", str(tmp_path / "s2_cooldown.json"))
    monkeypatch.setattr(scholar_mod, "OPENALEX_BUDGET_PATH", tmp_path / "openalex_budget.json")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        seen.append(host)
        if host == "api.semanticscholar.org":
            return httpx.Response(429, json={"message": "Too Many Requests."})
        if host == "api.openalex.org":
            return httpx.Response(200, json={"results": [{
                "id": "https://openalex.org/W1", "title": "Binary search", "doi": None,
                "abstract_inverted_index": {"Binary": [0], "search": [1], "halves": [2]},
                "authorships": [], "publication_year": 2001, "primary_location": {},
                "cited_by_count": 3, "type": "article", "is_retracted": False}]})
        if host == "en.wikipedia.org":
            return httpx.Response(200, json={"query": {"search": []}})
        if host == "export.arxiv.org":
            return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"></feed>')
        if host == "api.core.ac.uk":
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"resultList": {"result": []}})

    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)
    monkeypatch.setattr(ratelimit, "backoff_sleep", live_limits.sleep)
    scholar = ReplayableServer(scholar_server, mode="live")
    first = retrieve_node(_state(store, "binary search", ["binary search"]), scholar, store, index)
    assert [e["tool"] for e in first["tool_errors"]] == []
    [limited] = first["retrieval_stats"]["rate_limited_calls"]
    assert limited["status"] == 429
    assert seen.count("api.semanticscholar.org") == 1

    second = retrieve_node(_state(store, "binary search", ["binary search"]), scholar, store, index)
    assert seen.count("api.semanticscholar.org") == 1  # cooling down: no request
    assert "semantic_scholar" in second["retrieval_stats"]["skipped_sources"]


def test_store_passage_strips_markup_from_title_and_abstract():
    """Europe PMC (and recorded or cached results) carry HTML in abstracts;
    the stored text must be plain so a quoted span can be found in it."""
    from qa_agent.nodes.retrieve import _store_passage

    paper = {
        "title": "Shell-shaped <i>condensates</i> &amp; traps",
        "abstract": '<title>Abstract</title>  <p>Shell-shaped gases form when p < 0.05 and n > 3.</p>'
                    '<h4 class="sec">Results</h4>H<sub>2</sub>O &lt;10 K. <script>x</script>',
    }
    passage = _store_passage(None, "run", "europe_pmc", paper, set())

    assert passage["title"] == "Shell-shaped condensates & traps"
    assert passage["text"] == "Abstract Shell-shaped gases form when p < 0.05 and n > 3. Results H2O <10 K. <script>x</script>"
    assert passage["_row"]["text"] == passage["text"]


def test_wikipedia_background_terms_run_side_by_side(store, index, span):
    """Wikipedia has no limiter of ours: its background terms are sent
    together, not one after another."""
    scholar = InFlightScholar()
    state = _plan_state(store, "How does attention work?", ["t1"],
                        ["Transformer (deep learning)", "Attention (machine learning)", "Softmax function"])
    retrieve_node(state, scholar, store, index)
    assert scholar.max_per_tool["search_wikipedia"] == 3


def test_stats_time_the_work_after_the_fetch(store, index, span):
    """Storing, indexing and ranking are timed too, so the step's time
    outside the network calls can be read from the run record."""
    scholar = StubScholar(results={**_all_empty(), "search_papers": [_paper("A paper", "Some abstract text.")]})
    stats = retrieve_node(_state(store, "q", ["t1"]), scholar, store, index)["retrieval_stats"]
    for key in ("fetch_seconds", "store_seconds", "rank_seconds"):
        assert isinstance(stats[key], float) and stats[key] >= 0, key
