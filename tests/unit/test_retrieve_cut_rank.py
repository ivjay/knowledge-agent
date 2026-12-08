"""Retrieve (review of 2026-12-08): the overall deadline's grace starts only
once sources have really answered (a source whose calls were all skipped,
or all failed, has not), and the draft's candidates come from the same
top_k search as before the shared ranking search (RRF over longer legs is
not prefix-stable), while the recall ranking still covers the whole run.

Offline: the scripted TimedScholar and fixtures of test_retrieve_speed.
"""

from __future__ import annotations

import time

from qa_agent.nodes import retrieve as R
from qa_agent.servers import scholar as scholar_mod
from tests.unit.test_retrieve_speed import (  # noqa: F401 - fixtures used by name
    TimedScholar,
    _state,
    index,
    live_limits,
    quiet_span,
    store,
    warm_model,
)


# --- 9. the grace starts only after real answers ------------------------------------


def test_cooldown_skipped_sources_do_not_start_the_grace(store, index, live_limits, monkeypatch):
    """S2 and CORE are skipped at once (shared cooldowns) and Wikipedia
    answers fast: that is one answer, not three, so the slower OpenAlex,
    Europe PMC and arXiv are not cut short."""
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.3")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "5")
    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", "30")
    scholar_mod.start_core_cooldown(600)
    scholar_mod.start_s2_cooldown(600)
    slow = {"search_papers": 1.0, "search_europe_pmc": 1.0, "search_arxiv": 1.0, "search_wikipedia": 0.01}
    scholar = TimedScholar(delays=slow)
    out = R.retrieve_node(_state(store), scholar, store, index)
    stats = out["retrieval_stats"]
    assert {"semantic_scholar", "core"} <= set(stats["skipped_sources"])
    assert stats["cut_short"] == {}
    assert {"search_papers", "search_europe_pmc", "search_arxiv"} <= set(scholar.finished)
    assert stats["per_source"]["openalex"] >= 1, "the main source's papers are kept"


class FailFastOpenAlex(TimedScholar):
    """OpenAlex fails at once; every other tool answers after its delay."""

    async def call_tool(self, name, arguments):
        if name == "search_papers":
            self.calls.append((name, dict(arguments)))
            raise RuntimeError("openalex budget used up")
        return await super().call_tool(name, arguments)


def test_a_fast_openalex_failure_does_not_start_the_grace(store, index, live_limits, monkeypatch):
    monkeypatch.setenv("RETRIEVE_CUT_GRACE", "0.3")
    monkeypatch.setenv("RETRIEVE_HARD_CAP", "5")
    monkeypatch.setenv("RETRIEVE_SOURCE_TIMEOUT", "30")
    slow = {t: 1.0 for t in ("search_semantic_scholar", "search_arxiv", "search_europe_pmc", "search_core")}
    scholar = FailFastOpenAlex(delays=slow)
    started = time.perf_counter()
    out = R.retrieve_node(_state(store), scholar, store, index)
    assert time.perf_counter() - started < 4
    stats = out["retrieval_stats"]
    assert stats["cut_short"] == {}
    assert set(slow) <= set(scholar.finished)


def test_enough_answered_counts_only_sources_that_returned(monkeypatch):
    """The unit rule: a done task whose results are all skips or errors is
    not an answer; library plus an answering OpenAlex still is enough."""
    import asyncio

    async def run():
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        tasks = {"openalex": done, "core": done, "semantic_scholar": done, "wikipedia": done}
        by_source = {"openalex": [(0, None)], "core": [(1, None)], "semantic_scholar": [(2, None)],
                     "wikipedia": [(3, None)]}
        skipped = R._Skipped("cooldown", cooldown=True)
        results = [RuntimeError("x"), skipped, skipped, [{"title": "w"}]]
        assert R._enough_answered(tasks, done, by_source, results) is False
        results[0] = []  # OpenAlex answered (no papers is still an answer)
        assert R._enough_answered(tasks, done, by_source, results) is True
        results[0] = RuntimeError("x")
        results[1] = [{"title": "c"}]
        results[2] = [{"title": "s"}]
        assert R._enough_answered(tasks, done, by_source, results) is True

    asyncio.run(run())


# --- 11. the draft ranking is the top_k search's ------------------------------------


def _spy_searches(index, monkeypatch) -> list[dict]:
    real_search = index.search
    searches: list[dict] = []

    def search(query, top_k=10, rrf_k=60, run_id=None, where=None, query_embedding=None):
        hits = real_search(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id, where=where,
                           query_embedding=query_embedding)
        if run_id is not None:
            searches.append({"top_k": top_k, "ids": [h["id"] for h in hits],
                             "embedding": query_embedding is not None})
        return hits

    monkeypatch.setattr(index, "search", search)
    return searches


def test_draft_candidates_come_from_the_top_k_search(store, index, monkeypatch):
    """A run of more than 2 * draft_n passages: the draft's ranking is the
    top_k = draft_n search (as before the shared search), and a second
    search over the whole run, reusing the question's vector, feeds recall."""
    monkeypatch.setenv("RETRIEVE_TOP_K", "2")
    searches = _spy_searches(index, monkeypatch)
    out = R.retrieve_node(_state(store, "q", ["t1", "t2"]), TimedScholar(mode=None), store, index)
    stats = out["retrieval_stats"]
    draft_n = stats["top_k"] + stats["textless_count"]
    assert stats["retrieved_count"] > 2 * draft_n
    [draft] = [s for s in searches if s["top_k"] == draft_n]
    [whole] = [s for s in searches if s["top_k"] >= stats["retrieved_count"]]
    assert len(searches) == 2 and draft["embedding"] and whole["embedding"]
    assert [r["id"] for r in stats["ranked"]] == draft["ids"][:draft_n]
    assert set(stats["recall_ranking"]) <= set(whole["ids"])


def test_a_small_run_still_needs_one_search(store, index, monkeypatch):
    searches = _spy_searches(index, monkeypatch)
    out = R.retrieve_node(_state(store, "q", ["t1"]), TimedScholar(mode=None), store, index)
    assert len(searches) == 1
    assert searches[0]["top_k"] >= out["retrieval_stats"]["retrieved_count"]
