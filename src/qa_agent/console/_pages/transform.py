"""Transform page: shows how raw source responses become clean passages.

Normalise fields, strip markup, split into chunks, tag source and tier.
Also shows how a long answer becomes a short post.
"""

from __future__ import annotations

import asyncio
import json

import streamlit as st


def render() -> None:
    st.title("Transform")
    st.caption(
        "See how raw API responses from sources become clean passages "
        "with normalised fields, source tags, and tier labels."
    )

    # Input: a search query to demonstrate the transform pipeline
    query = st.text_input("Search query", value="transformer attention mechanism")

    if st.button("Fetch & Transform"):
        with st.spinner("Searching OpenAlex..."):
            try:
                from qa_agent.servers.scholar import server
                from qa_agent.harness.replay import _extract_response

                result = asyncio.run(
                    server.call_tool("search_papers", {"query": query, "max_results": 5})
                )
                raw_data = _extract_response(result)
            except Exception as e:
                st.error(f"Error fetching papers: {e}")
                return

        if not raw_data:
            st.warning("No results found.")
            return

        st.subheader("Raw API Response")
        with st.expander("Show raw JSON", expanded=False):
            st.json(raw_data)

        st.subheader("Transformed Passages")
        for i, paper in enumerate(raw_data):
            with st.expander(f"Paper {i + 1}: {paper.get('title', 'Untitled')[:80]}"):
                # Show the transform: raw -> clean passage
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Raw fields:**")
                    st.text(f"openalex_id: {paper.get('openalex_id', '')}")
                    st.text(f"title: {paper.get('title', '')}")
                    st.text(f"doi: {paper.get('doi', 'None')}")
                    st.text(f"authors: {paper.get('authors', [])}")
                    st.text(f"year: {paper.get('publication_year', 'None')}")
                    st.text(f"source: {paper.get('source', 'None')}")
                    st.text(f"type: {paper.get('type', 'None')}")
                    st.text(f"cited_by: {paper.get('cited_by_count', 0)}")

                with col2:
                    st.markdown("**Clean passage:**")
                    passage = _to_passage(paper)
                    st.json(passage)

        st.subheader("Passage Statistics")
        passages = [_to_passage(p) for p in raw_data]
        has_abstract = sum(1 for p in passages if p["text"])
        has_doi = sum(1 for p in passages if p["doi"])
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total papers", len(passages))
        with col2:
            st.metric("With abstract", has_abstract)
        with col3:
            st.metric("With DOI", has_doi)


def _to_passage(paper: dict) -> dict:
    """Transform a raw paper dict into a normalised passage record."""
    return {
        "source": "openalex",
        "tier": 1,  # Peer-reviewed literature
        "title": (paper.get("title") or "").strip(),
        "text": (paper.get("abstract") or "").strip(),
        "doi": paper.get("doi"),
        "url": f"https://doi.org/{paper['doi']}" if paper.get("doi") else None,
        "authors": paper.get("authors", []),
        "year": paper.get("publication_year"),
        "cited_by_count": paper.get("cited_by_count", 0),
    }
