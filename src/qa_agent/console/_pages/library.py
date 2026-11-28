"""Learning Library page: browse, search, and ingest educational resources.

Shows all library resources from the manifest, chunk distribution charts,
full-text search across chunks, ingestion controls, and per-resource
detail expanders with sample chunks.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MANIFEST_PATH = Path(__file__).resolve().parents[4] / "library" / "manifest.yaml"

_TOPIC_COLOURS = {
    "ai_ml": "#3498db",
    "deep_learning": "#9b59b6",
    "software_development": "#2ecc71",
    "web_development": "#e67e22",
    "multimedia": "#e74c3c",
    "hardware": "#1abc9c",
    "iot": "#f39c12",
    "robotics": "#34495e",
}

_TYPE_COLOURS = {
    "course": "#3498db",
    "book": "#2ecc71",
}


# ---------------------------------------------------------------------------
# Responsive CSS
# ---------------------------------------------------------------------------

_CSS = """\
<style>
.stTextInput > div > div > input { font-size: 1.1rem; }
.stDataFrame { border-radius: 0.4rem; }
div[data-testid="stMetric"] {
    background-color: #f8f9fa;
    border-radius: 0.4rem;
    padding: 0.6rem 0.8rem;
}
</style>
"""


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _chart_chunks_by_topic(resources: list[dict]) -> None:
    """Pie chart of chunk counts grouped by topic."""
    topic_counts: Counter[str] = Counter()
    for r in resources:
        topic_counts[r["topic"]] += r.get("chunk_count", 0)

    if not topic_counts or sum(topic_counts.values()) == 0:
        st.info("No chunks ingested yet.")
        return

    df = pd.DataFrame(
        [{"Topic": t, "Chunks": c} for t, c in topic_counts.items()]
    )
    colour_map = {t: _TOPIC_COLOURS.get(t, "#95a5a6") for t in df["Topic"]}
    fig = px.pie(
        df,
        names="Topic",
        values="Chunks",
        title="Chunks by Topic",
        color="Topic",
        color_discrete_map=colour_map,
        hole=0.4,
    )
    fig.update_traces(textinfo="label+percent+value")
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        height=400,
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True)


def _chart_chunks_by_type(resources: list[dict]) -> None:
    """Bar chart of chunk counts grouped by resource type."""
    type_counts: Counter[str] = Counter()
    for r in resources:
        type_counts[r["type"]] += r.get("chunk_count", 0)

    if not type_counts or sum(type_counts.values()) == 0:
        st.info("No chunks ingested yet.")
        return

    df = pd.DataFrame(
        [{"Type": t, "Chunks": c} for t, c in type_counts.items()]
    )
    colour_map = {t: _TYPE_COLOURS.get(t, "#95a5a6") for t in df["Type"]}
    fig = px.bar(
        df,
        x="Type",
        y="Chunks",
        title="Chunks by Resource Type",
        color="Type",
        color_discrete_map=colour_map,
        text="Chunks",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    st.title("Learning Library")
    st.caption(
        "Browse and search the library of educational resources. "
        "View resource metadata, chunk distributions, search across "
        "all ingested content, and trigger ingestion from the manifest."
    )

    st.markdown(_CSS, unsafe_allow_html=True)

    # ----- Load store ------------------------------------------------------
    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    try:
        index = EvidenceIndex()
    except Exception as e:
        st.error(f"Could not load index: {e}")
        return

    resources = store.list_resources()
    total_chunks = store.count_chunks()

    # ----- Overview metrics ------------------------------------------------
    st.subheader("Overview")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Resources", len(resources))
    with m2:
        st.metric("Total Chunks", total_chunks)
    with m3:
        topics = set(r["topic"] for r in resources) if resources else set()
        st.metric("Topics", len(topics))
    with m4:
        types = set(r["type"] for r in resources) if resources else set()
        st.metric("Types", len(types))

    st.divider()

    # ----- Resource table --------------------------------------------------
    if resources:
        st.subheader("All Resources")
        table_rows = []
        for r in resources:
            table_rows.append({
                "Name": r["name"],
                "Type": r["type"],
                "Topic": r["topic"],
                "Licence": r.get("licence", ""),
                "Chunks": r.get("chunk_count", 0),
                "URL": r.get("url", ""),
            })

        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Name": st.column_config.TextColumn("Name", width="large"),
                "Type": st.column_config.TextColumn("Type", width="small"),
                "Topic": st.column_config.TextColumn("Topic", width="medium"),
                "Licence": st.column_config.TextColumn("Licence", width="medium"),
                "Chunks": st.column_config.NumberColumn("Chunks", width="small"),
                "URL": st.column_config.LinkColumn("URL", width="medium"),
            },
        )

        st.divider()

        # ----- Charts ---------------------------------------------------------
        st.subheader("Chunk Distribution")
        chart_left, chart_right = st.columns(2)

        with chart_left:
            _chart_chunks_by_topic(resources)

        with chart_right:
            _chart_chunks_by_type(resources)

        st.divider()
    else:
        st.info(
            "No resources registered yet. Use the Ingest section below "
            "to load resources from the manifest."
        )

    # ----- Search ----------------------------------------------------------
    st.subheader("Search Library")
    query = st.text_input(
        "Search across all library chunks",
        placeholder="e.g. gradient descent, attention mechanism, binary search tree",
    )

    if query:
        results = store.search_chunks(query, limit=30)
        if results:
            st.success(f"Found {len(results)} matching chunks")
            for r in results:
                with st.expander(
                    f"{r.get('resource_name', 'Unknown')} | "
                    f"{r.get('section', 'No section')} | "
                    f"{r.get('licence', '')}"
                ):
                    st.markdown(f"**Resource:** {r.get('resource_name', 'Unknown')}")
                    st.markdown(f"**Section:** {r.get('section', 'N/A')}")
                    st.markdown(f"**Licence:** {r.get('licence', 'N/A')}")
                    st.markdown("**Text:**")
                    text = r.get("text", "")
                    if len(text) > 500:
                        st.text(text[:500] + "...")
                        with st.expander("Full text"):
                            st.text(text)
                    else:
                        st.text(text)
        else:
            st.warning("No chunks matched your query.")

    st.divider()

    # ----- Ingest controls -------------------------------------------------
    st.subheader("Ingest from Manifest")
    st.markdown(f"**Manifest path:** `{_MANIFEST_PATH}`")

    if not _MANIFEST_PATH.exists():
        st.warning(
            f"Manifest file not found at `{_MANIFEST_PATH}`. "
            "Create the manifest first."
        )
    else:
        st.caption(
            "Click below to load all resources from the manifest and "
            "ingest their content into the library store and search index."
        )

        if st.button("Run Ingestion", type="primary"):
            with st.status("Ingesting resources from manifest...", expanded=True) as status:
                try:
                    from qa_agent.library.ingest import ingest_all, load_manifest

                    st.write("Loading manifest...")
                    resources = load_manifest(_MANIFEST_PATH)
                    st.write(f"Found {len(resources)} resources in manifest")

                    st.write("Starting ingestion...")
                    summary = ingest_all(_MANIFEST_PATH, store, index)

                    status.update(
                        label="Ingestion complete",
                        state="complete",
                    )

                    st.write("**Ingestion Summary:**")
                    if isinstance(summary, dict):
                        for key, value in summary.items():
                            st.write(f"- **{key}:** {value}")
                    else:
                        st.write(summary)

                except ImportError:
                    status.update(label="Ingestion failed", state="error")
                    st.error(
                        "Could not import ingestion module. "
                        "Ensure `qa_agent.library.ingest` is available."
                    )
                except Exception as e:
                    status.update(label="Ingestion failed", state="error")
                    st.error(f"Ingestion error: {e}")

    st.divider()

    # ----- Resource detail expanders ---------------------------------------
    if resources:
        st.subheader("Resource Details")
        for r in resources:
            chunk_count = r.get("chunk_count", 0)
            with st.expander(
                f"{r['name']}  |  {r['type']}  |  {r['topic']}  |  "
                f"{chunk_count} chunks"
            ):
                st.markdown(f"**Description:** {r.get('description', 'N/A')}")
                st.markdown(f"**Licence:** {r.get('licence', 'N/A')}")
                if r.get("licence_url"):
                    st.markdown(f"**Licence URL:** [{r['licence_url']}]({r['licence_url']})")
                st.markdown(f"**URL:** [{r['url']}]({r['url']})")
                st.markdown(f"**Topic:** {r['topic']}")
                st.markdown(f"**Type:** {r['type']}")
                st.markdown(f"**Chunks:** {chunk_count}")
                if r.get("ingested_at"):
                    st.markdown(f"**Ingested at:** {r['ingested_at']}")

                # Sample chunks
                if chunk_count > 0:
                    st.markdown("---")
                    st.markdown("**Sample Chunks:**")
                    chunks = store.get_resource_chunks(r["id"])
                    sample = chunks[:5]
                    for i, chunk in enumerate(sample):
                        section = chunk.get("section", "")
                        label = f"Chunk {chunk.get('sequence', i)}"
                        if section:
                            label += f" - {section}"
                        st.markdown(f"**{label}:**")
                        text = chunk.get("text", "")
                        if len(text) > 300:
                            st.text(text[:300] + "...")
                        else:
                            st.text(text)
                    if len(chunks) > 5:
                        st.caption(
                            f"Showing 5 of {len(chunks)} chunks. "
                            "Use the search above to find specific content."
                        )
