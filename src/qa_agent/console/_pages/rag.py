"""RAG page: search the evidence index and inspect retrieved passages.

For any question: the passages retrieved, their scores and tiers,
and settings for chunk size and number of results.  Includes charts
for RRF score distribution, tier breakdown, and retrieval source mix.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from qa_agent.evidence.tiers import tier_label


def render() -> None:
    st.title("RAG")
    st.caption(
        "Search the evidence index with any question. See which passages "
        "are retrieved, their scores, tiers, and ranking sources."
    )

    query = st.text_input(
        "Question",
        value="How does the transformer attention mechanism work?",
    )

    col1, col2 = st.columns(2)
    with col1:
        top_k = st.slider("Top-K results", min_value=1, max_value=50, value=10)
    with col2:
        rrf_k = st.slider(
            "RRF constant (k)",
            min_value=1,
            max_value=200,
            value=60,
            help="Higher values give more weight to lower-ranked items",
        )

    if st.button("Search", type="primary"):
        try:
            from qa_agent.evidence.index import EvidenceIndex

            index = EvidenceIndex()
        except Exception as e:
            st.error(f"Could not load index: {e}")
            return

        if index.count() == 0:
            st.warning(
                "The evidence index is empty. Run a search through the "
                "Transform page or ingest some passages first."
            )
            return

        with st.spinner("Searching..."):
            results = index.search(query, top_k=top_k, rrf_k=rrf_k)

        if not results:
            st.warning("No results found.")
            return

        # ----- Summary metrics --------------------------------------------------
        st.subheader(f"Results ({len(results)} passages)")

        tiers_found: set[str] = set()
        for r in results:
            t = r.get("tier")
            if t is not None:
                tiers_found.add(tier_label(t) if isinstance(t, int) else str(t))

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Index size", index.count())
        with m2:
            st.metric("Retrieved", len(results))
        with m3:
            avg_rrf = sum(r.get("rrf_score", 0) for r in results) / len(results)
            st.metric("Avg RRF score", f"{avg_rrf:.4f}")
        with m4:
            st.metric("Tier coverage", f"{len(tiers_found)} tiers")

        st.divider()

        # ----- Charts -----------------------------------------------------------
        chart_left, chart_right = st.columns(2)

        with chart_left:
            # RRF score distribution bar chart
            score_df = pd.DataFrame(
                [
                    {
                        "rank": i + 1,
                        "rrf_score": r.get("rrf_score", 0.0),
                        "id": r["id"][:8],
                    }
                    for i, r in enumerate(results)
                ]
            )
            fig_scores = px.bar(
                score_df,
                x="rank",
                y="rrf_score",
                title="RRF Score by Rank",
                labels={"rank": "Rank", "rrf_score": "RRF Score"},
                color="rrf_score",
                color_continuous_scale="Blues",
                hover_data=["id"],
            )
            fig_scores.update_layout(
                margin=dict(t=40, b=40, l=40, r=20),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_scores, use_container_width=True)

        with chart_right:
            # Tier breakdown pie chart
            tier_counts: Counter[str] = Counter()
            for r in results:
                t = r.get("tier")
                label = tier_label(t) if isinstance(t, int) else str(t) if t else "Unknown"
                tier_counts[label] += 1
            tier_df = pd.DataFrame(
                [{"tier": t, "count": n} for t, n in tier_counts.items()]
            )
            fig_tiers = px.pie(
                tier_df,
                names="tier",
                values="count",
                title="Tier Breakdown",
                color="tier",
                color_discrete_map={
                    "Peer-reviewed": "#2ecc71",
                    "Fact-check": "#3498db",
                    "Preprint": "#f39c12",
                    "Background": "#95a5a6",
                    "Unknown": "#bdc3c7",
                },
                hole=0.4,
            )
            fig_tiers.update_traces(textinfo="label+percent+value")
            fig_tiers.update_layout(margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_tiers, use_container_width=True)

        # Retrieval source mix (vector / bm25 / both)
        source_counts: Counter[str] = Counter()
        for r in results:
            source_counts[r.get("source", "unknown")] += 1
        if source_counts:
            src_df = pd.DataFrame(
                [{"source": s, "count": n} for s, n in source_counts.items()]
            )
            fig_src = px.bar(
                src_df,
                x="source",
                y="count",
                title="Retrieval Source Mix",
                labels={"source": "Source", "count": "Passages"},
                color="source",
                color_discrete_map={
                    "vector": "#3498db",
                    "bm25": "#e67e22",
                    "both": "#2ecc71",
                    "unknown": "#95a5a6",
                },
                text="count",
            )
            fig_src.update_traces(textposition="outside")
            fig_src.update_layout(
                showlegend=False,
                margin=dict(t=40, b=40, l=40, r=20),
            )
            st.plotly_chart(fig_src, use_container_width=True)

        st.divider()

        # ----- Results table ----------------------------------------------------
        st.subheader("Results Table")
        table_rows = []
        for i, r in enumerate(results):
            t = r.get("tier")
            table_rows.append(
                {
                    "Rank": i + 1,
                    "ID": r["id"][:8],
                    "Tier": tier_label(t) if isinstance(t, int) else str(t) if t else "?",
                    "RRF Score": round(r.get("rrf_score", 0.0), 4),
                    "Source": r.get("source", "unknown"),
                    "Title": r.get("title", "")[:60],
                    "Year": r.get("year", ""),
                }
            )
        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        # ----- Passage expanders ------------------------------------------------
        st.subheader("Passage Details")
        for i, r in enumerate(results):
            tier = r.get("tier", "?")
            tier_text = tier_label(tier) if isinstance(tier, int) else str(tier)
            rrf_score = r.get("rrf_score", 0.0)
            source = r.get("source", "unknown")

            with st.expander(
                f"#{i + 1}  |  {tier_text}  |  RRF {rrf_score:.4f}  |  "
                f"{source}  |  {r['id'][:12]}"
            ):
                text = r.get("text", "")
                if len(text) > 500:
                    st.markdown(text[:500] + "...")
                    with st.expander("Full text"):
                        st.text(text)
                else:
                    st.text(text)

                meta_keys = [
                    k for k in r if k not in ("id", "text", "score", "rrf_score")
                ]
                if meta_keys:
                    st.markdown("**Metadata:**")
                    meta = {k: r[k] for k in meta_keys}
                    st.json(meta)
