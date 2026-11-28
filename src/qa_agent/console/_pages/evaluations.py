"""Evaluations page: metrics per question and per run, with charts and history.

Shows faithfulness, relevance, abstention accuracy, citation validity,
and other verification metrics from the eval_results table.  Includes
cross-run comparison charts and per-run breakdowns of claims, passages,
and source tiers.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import tier_label


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _faithfulness_for_run(store: EvidenceStore, run_id: str) -> float | None:
    """Return faithfulness as supported/total claims, or None if no claims."""
    claims = store.get_claims(run_id)
    if not claims:
        return None
    supported = sum(1 for c in claims if c["verdict"] == "supported")
    return supported / len(claims)


def _build_cross_run_df(
    store: EvidenceStore,
    runs: list[dict],
) -> pd.DataFrame:
    """Build a DataFrame with one row per run, including faithfulness."""
    rows: list[dict] = []
    for r in runs:
        evals = store.get_eval_results(r["id"])
        metrics = {e["metric"]: e["value"] for e in evals}
        faith = metrics.get("faithfulness") or _faithfulness_for_run(store, r["id"])
        rows.append(
            {
                "run_id": r["id"][:8],
                "full_run_id": r["id"],
                "question": r["question"][:50],
                "status": r["status"],
                "mode": r["mode"],
                "started_at": r["started_at"],
                "completed_at": r.get("completed_at"),
                "faithfulness": faith,
                "relevance": metrics.get("relevance"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _chart_cross_run_faithfulness(df: pd.DataFrame) -> None:
    """Bar chart: faithfulness per run, colored by status."""
    chart_df = df.dropna(subset=["faithfulness"]).copy()
    if chart_df.empty:
        st.info("No faithfulness data available across runs.")
        return
    fig = px.bar(
        chart_df,
        x="run_id",
        y="faithfulness",
        color="status",
        title="Cross-Run Faithfulness",
        labels={"run_id": "Run ID", "faithfulness": "Faithfulness"},
        hover_data=["question", "mode"],
        color_discrete_map={
            "done": "#2ecc71",
            "running": "#3498db",
            "failed": "#e74c3c",
            "cancelled": "#95a5a6",
        },
    )
    fig.update_layout(yaxis_range=[0, 1.05], xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)


def _chart_claim_verdicts(claims: list[dict]) -> None:
    """Pie chart of verdict distribution for a single run."""
    if not claims:
        st.info("No claims for this run.")
        return
    counts = Counter(c["verdict"] for c in claims)
    df = pd.DataFrame(
        [{"verdict": v, "count": n} for v, n in counts.items()]
    )
    fig = px.pie(
        df,
        names="verdict",
        values="count",
        title="Claim Verdicts",
        color="verdict",
        color_discrete_map={
            "supported": "#2ecc71",
            "contradicted": "#e74c3c",
            "not_found": "#f39c12",
        },
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig, use_container_width=True)


def _chart_source_coverage(passages: list[dict]) -> None:
    """Horizontal bar chart: passage count by source type."""
    if not passages:
        st.info("No passages for this run.")
        return
    counts = Counter(p["source"] for p in passages)
    df = (
        pd.DataFrame([{"source": s, "count": n} for s, n in counts.items()])
        .sort_values("count", ascending=True)
    )
    fig = px.bar(
        df,
        x="count",
        y="source",
        orientation="h",
        title="Source Coverage",
        labels={"source": "Source", "count": "Passages"},
        color="source",
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def _chart_tier_distribution(passages: list[dict]) -> None:
    """Bar chart: passage count by reliability tier."""
    if not passages:
        st.info("No passages for this run.")
        return
    tier_counts: Counter[str] = Counter()
    for p in passages:
        label = tier_label(p["tier"])
        tier_counts[label] += 1
    df = pd.DataFrame(
        [{"tier": t, "count": n} for t, n in tier_counts.items()]
    )
    tier_order = ["Peer-reviewed", "Fact-check", "Preprint", "Background", "Unknown"]
    df["tier"] = pd.Categorical(df["tier"], categories=tier_order, ordered=True)
    df = df.sort_values("tier")
    fig = px.bar(
        df,
        x="tier",
        y="count",
        title="Passage Tier Distribution",
        labels={"tier": "Tier", "count": "Passages"},
        color="tier",
        color_discrete_map={
            "Peer-reviewed": "#2ecc71",
            "Fact-check": "#3498db",
            "Preprint": "#f39c12",
            "Background": "#95a5a6",
            "Unknown": "#bdc3c7",
        },
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def _chart_run_history_timeline(df: pd.DataFrame) -> None:
    """Scatter plot: runs over time with faithfulness on y-axis."""
    chart_df = df.dropna(subset=["faithfulness", "started_at"]).copy()
    if chart_df.empty:
        st.info("No run timeline data available.")
        return
    chart_df["started_at"] = pd.to_datetime(chart_df["started_at"], errors="coerce")
    chart_df = chart_df.dropna(subset=["started_at"])
    if chart_df.empty:
        st.info("No valid timestamps for timeline.")
        return
    fig = px.scatter(
        chart_df,
        x="started_at",
        y="faithfulness",
        color="status",
        title="Run History Timeline",
        labels={
            "started_at": "Start Time",
            "faithfulness": "Faithfulness",
        },
        hover_data=["run_id", "question", "mode"],
        size_max=12,
        color_discrete_map={
            "done": "#2ecc71",
            "running": "#3498db",
            "failed": "#e74c3c",
            "cancelled": "#95a5a6",
        },
    )
    fig.update_traces(marker=dict(size=10))
    fig.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    st.title("Evaluations")
    st.caption(
        "View evaluation metrics per question and per run. "
        "Tracks faithfulness, relevance, abstention accuracy, and citation validity."
    )

    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    runs = store.list_runs(limit=100)
    if not runs:
        st.info("No runs found. Run the pipeline first to generate evaluation data.")
        return

    # ----- Cross-run overview (top of page) --------------------------------
    cross_df = _build_cross_run_df(store, runs)

    st.header("Cross-Run Overview")

    col_left, col_right = st.columns(2)
    with col_left:
        _chart_cross_run_faithfulness(cross_df)
    with col_right:
        _chart_run_history_timeline(cross_df)

    st.divider()

    # ----- Run selector ----------------------------------------------------
    st.header("Per-Run Analysis")

    run_options = {
        f"{r['id'][:8]} | {r['question'][:50]} | {r['status']}": r["id"]
        for r in runs
    }
    selected_label = st.selectbox("Select a run", list(run_options.keys()))
    if not selected_label:
        return
    run_id = run_options[selected_label]

    run = store.get_run(run_id)
    if not run:
        st.warning("Run not found.")
        return

    # ----- Run details -----------------------------------------------------
    st.subheader("Run Details")
    det1, det2, det3, det4 = st.columns(4)
    with det1:
        st.metric("Status", run["status"])
    with det2:
        st.metric("Mode", run["mode"])
    with det3:
        started = run["started_at"][:19] if run.get("started_at") else "N/A"
        st.metric("Started", started)
    with det4:
        completed = run["completed_at"][:19] if run.get("completed_at") else "N/A"
        st.metric("Completed", completed)

    st.markdown(f"**Question:** {run['question']}")

    # ----- Per-run charts --------------------------------------------------
    passages = store.get_passages(run_id)
    claims = store.get_claims(run_id)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        _chart_claim_verdicts(claims)
    with chart_col2:
        _chart_source_coverage(passages)

    _chart_tier_distribution(passages)

    st.divider()

    # ----- Claims inspection -----------------------------------------------
    st.subheader(f"Claims ({len(claims)})")
    if claims:
        supported = sum(1 for c in claims if c["verdict"] == "supported")
        contradicted = sum(1 for c in claims if c["verdict"] == "contradicted")
        not_found = sum(1 for c in claims if c["verdict"] == "not_found")
        total = len(claims)
        faithfulness = supported / total if total else 0.0

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Claims", total)
        with m2:
            st.metric("Supported", supported)
        with m3:
            st.metric("Contradicted", contradicted)
        with m4:
            st.metric("Faithfulness", f"{faithfulness:.1%}")

        for c in claims:
            verdict = c["verdict"]
            if verdict == "supported":
                icon = ":green[Supported]"
            elif verdict == "contradicted":
                icon = ":red[Contradicted]"
            else:
                icon = ":orange[Not found]"
            with st.expander(f"{icon} -- {c['text'][:90]}"):
                st.markdown(f"**Verdict:** {verdict}")
                st.markdown(f"**Evidence span:** {c['evidence_span'][:300]}")
                st.markdown(f"**Passage IDs:** {c['passage_ids']}")
    else:
        st.info("No claims recorded for this run.")

    st.divider()

    # ----- Passages list ---------------------------------------------------
    st.subheader(f"Passages ({len(passages)})")
    if passages:
        for p in passages:
            label = tier_label(p["tier"])
            year = p.get("year") or "N/A"
            cited = p.get("cited_by_count") or 0
            with st.expander(
                f"{p['source']} | {label} | {p['title'][:60]} "
                f"(year={year}, cited={cited})"
            ):
                st.markdown(f"**Title:** {p['title']}")
                st.markdown(f"**Source:** {p['source']} -- **Tier:** {label}")
                st.markdown(f"**Year:** {year} -- **Cited by:** {cited}")
                doi = p.get("doi")
                if doi:
                    st.markdown(f"**DOI:** [{doi}](https://doi.org/{doi})")
                else:
                    st.markdown("**DOI:** N/A")
                st.text_area(
                    "Passage text",
                    p["text"],
                    height=150,
                    disabled=True,
                    key=f"passage_{p['id']}",
                )
    else:
        st.info("No passages recorded for this run.")

    st.divider()

    # ----- Eval results ----------------------------------------------------
    results = store.get_eval_results(run_id)
    if results:
        st.subheader("Evaluation Metrics")
        metrics_df = pd.DataFrame(results)
        metrics_df["value"] = metrics_df["value"].round(4)
        st.dataframe(
            metrics_df[["metric", "value", "question_id"]],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # ----- Run history table -----------------------------------------------
    st.subheader("Run History")
    display_df = cross_df[
        ["run_id", "question", "status", "mode", "started_at", "faithfulness", "relevance"]
    ].copy()
    display_df.columns = [
        "Run ID",
        "Question",
        "Status",
        "Mode",
        "Started",
        "Faithfulness",
        "Relevance",
    ]
    st.dataframe(display_df, use_container_width=True, hide_index=True)
