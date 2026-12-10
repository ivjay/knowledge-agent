"""Retrieve node: fetches from multiple sources and indexes them.

Sources called per question:
- OpenAlex (Tier 1) -- main paper search
- Semantic Scholar (Tier 1) -- abstracts, citations
- Europe PMC (Tier 1) -- biomedical literature
- CORE (Tier 1) -- open-access research papers
- arXiv (Tier 3) -- preprints
- Wikipedia (Background) -- definitions and established concepts
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langfuse import get_client, observe

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import get_tier
from qa_agent.harness.replay import ReplayableServer


def _run_async(coro):
    """Run an async coroutine handling existing event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, coro).result()
    else:
        return asyncio.run(coro)


def _safe_call(scholar: ReplayableServer, tool: str, args: dict) -> list[dict]:
    """Call a tool and return results, returning [] on any error."""
    try:
        result = _run_async(scholar.call_tool(tool, args))
        if isinstance(result, list):
            return result
    except Exception:
        pass
    return []


def _store_passage(
    store: EvidenceStore,
    run_id: str,
    source: str,
    paper: dict,
    seen_titles: set[str],
) -> dict | None:
    """Store a paper as a passage, returning the passage dict or None if duplicate."""
    title = (paper.get("title") or "").strip()
    if not title or title.lower() in seen_titles:
        return None
    seen_titles.add(title.lower())

    text = (paper.get("abstract") or "").strip()
    tier = get_tier(source)

    pid = store.add_passage(
        run_id=run_id,
        source=source,
        tier=tier,
        title=title,
        text=text,
        doi=paper.get("doi"),
        url=paper.get("url") or paper.get("download_url") or (f"https://doi.org/{paper['doi']}" if paper.get("doi") else None),
        authors=json.dumps(paper.get("authors", [])),
        year=paper.get("publication_year"),
        cited_by_count=paper.get("cited_by_count", 0),
    )

    return {
        "id": pid,
        "source": source,
        "tier": tier,
        "title": title,
        "text": text,
        "doi": paper.get("doi"),
        "year": paper.get("publication_year"),
        "cited_by_count": paper.get("cited_by_count", 0),
    }


@observe(name="retrieve", as_type="retriever", capture_input=False, capture_output=False)
def retrieve_node(
    state: dict,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
) -> dict:
    """Fetch papers from all sources for each search term, store and index them.

    Input state: {"question": str, "search_terms": list[str], "run_id": str}
    Output: adds "passages": list[dict]
    """
    run_id = state["run_id"]
    question = state["question"]
    search_terms = state.get("search_terms", [question])
    all_passages: list[dict] = []
    seen_titles: set[str] = set()
    source_counts: dict[str, int] = {}

    for term in search_terms:
        # --- OpenAlex (Tier 1) ---
        openalex_papers = _safe_call(scholar, "search_papers", {"query": term, "max_results": 5})
        for paper in openalex_papers:
            p = _store_passage(store, run_id, "openalex", paper, seen_titles)
            if p:
                all_passages.append(p)
                source_counts["openalex"] = source_counts.get("openalex", 0) + 1

        # --- Semantic Scholar (Tier 1) ---
        s2_papers = _safe_call(scholar, "search_semantic_scholar", {"query": term, "max_results": 5})
        for paper in s2_papers:
            p = _store_passage(store, run_id, "semantic_scholar", paper, seen_titles)
            if p:
                all_passages.append(p)
                source_counts["semantic_scholar"] = source_counts.get("semantic_scholar", 0) + 1

        # --- arXiv (Tier 3) ---
        arxiv_papers = _safe_call(scholar, "search_arxiv", {"query": term, "max_results": 3})
        for paper in arxiv_papers:
            p = _store_passage(store, run_id, "arxiv", paper, seen_titles)
            if p:
                all_passages.append(p)
                source_counts["arxiv"] = source_counts.get("arxiv", 0) + 1

        # --- Europe PMC (Tier 1) ---
        epmc_papers = _safe_call(scholar, "search_europe_pmc", {"query": term, "max_results": 3})
        for paper in epmc_papers:
            p = _store_passage(store, run_id, "europe_pmc", paper, seen_titles)
            if p:
                all_passages.append(p)
                source_counts["europe_pmc"] = source_counts.get("europe_pmc", 0) + 1

        # --- CORE (Tier 1) ---
        core_papers = _safe_call(scholar, "search_core", {"query": term, "max_results": 3})
        for paper in core_papers:
            p = _store_passage(store, run_id, "core", paper, seen_titles)
            if p:
                all_passages.append(p)
                source_counts["core"] = source_counts.get("core", 0) + 1

    # --- Wikipedia (Background) -- search once with the original question ---
    wiki_articles = _safe_call(scholar, "search_wikipedia", {"query": question, "max_results": 3})
    for article in wiki_articles:
        p = _store_passage(store, run_id, "wikipedia", article, seen_titles)
        if p:
            all_passages.append(p)
            source_counts["wikipedia"] = source_counts.get("wikipedia", 0) + 1

    # Index all passages for hybrid search and rank them for the question
    index_entries = [
        {"id": p["id"], "text": f"{p['title']}. {p['text']}", "source": p["source"], "tier": p["tier"]}
        for p in all_passages if p.get("text")
    ]
    if index_entries:
        index.add_passages(index_entries)
        ranked = index.search(question, top_k=max(20, len(all_passages)))
        by_id = {p["id"]: p for p in all_passages}
        ordered: list[dict] = []
        seen_ids: set[str] = set()
        for hit in ranked:
            pid = hit.get("id")
            if pid in by_id and pid not in seen_ids:
                ordered.append(by_id[pid])
                seen_ids.add(pid)
        for p in all_passages:
            if p["id"] not in seen_ids:
                ordered.append(p)
        all_passages = ordered

    langfuse = get_client()
    langfuse.update_current_span(
        input={"search_terms": search_terms},
        output={
            "passage_count": len(all_passages),
            "source_counts": source_counts,
            "sources": list(seen_titles)[:5],
        },
    )
    return {"passages": all_passages}
