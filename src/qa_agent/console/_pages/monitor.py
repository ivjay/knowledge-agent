"""Monitor page: real-time trends, alerts, and the kill switch.

Shows cumulative runs over time, faithfulness trend, status breakdown,
gate metric gauges, posts-by-state chart, gate alerts, and recent runs.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from qa_agent.config import get_settings
from qa_agent.evidence.store import EvidenceStore

# ---------------------------------------------------------------------------
# Gate thresholds
# ---------------------------------------------------------------------------
GATES = {
    "faithfulness": 0.95,
    "relevance": 0.85,
    "abstention_accuracy": 0.90,
    "citation_validity": 1.0,
}

# Friendly colour palette
_STATUS_COLOURS = {
    "verified": "#2ecc71",
    "abstained": "#f39c12",
    "failed_verification": "#e74c3c",
}

_POST_STATE_COLOURS = {
    "drafted": "#3498db",
    "approved": "#2ecc71",
    "published": "#9b59b6",
    "rejected": "#e74c3c",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_ts(raw: str | None) -> datetime | None:
    """Best-effort parse of a timestamp string from the store."""
    if raw is None:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt)
        except (ValueError, TypeError):
            continue
    return None


def _build_runs_df(runs: list[dict]) -> pd.DataFrame:
    """Convert raw run dicts into a tidy DataFrame with parsed timestamps."""
    df = pd.DataFrame(runs)
    if df.empty:
        return df
    df["started"] = df["started_at"].apply(_parse_ts)
    df = df.sort_values("started").reset_index(drop=True)
    df["cumulative"] = range(1, len(df) + 1)
    return df


def _build_evals_df(store: EvidenceStore, runs: list[dict]) -> pd.DataFrame:
    """Collect all eval results for the given runs into a single DataFrame."""
    rows: list[dict] = []
    for r in runs:
        started = _parse_ts(r.get("started_at"))
        evals = store.get_eval_results(r["id"])
        for e in evals:
            rows.append({
                "run_id": r["id"],
                "started": started,
                "metric": e["metric"],
                "value": e["value"],
            })
    return pd.DataFrame(rows)


def _build_posts_df(store: EvidenceStore, runs: list[dict]) -> pd.DataFrame:
    """Collect all posts for the given runs into a single DataFrame."""
    rows: list[dict] = []
    for r in runs:
        posts = store.get_posts(r["id"])
        for p in posts:
            rows.append({
                "run_id": r["id"],
                "post_id": p["id"],
                "text": p["text"],
                "state": p["state"],
                "target": p["target"],
                "published_at": p.get("published_at"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _chart_runs_over_time(runs_df: pd.DataFrame) -> go.Figure | None:
    """Area chart of cumulative runs over time."""
    df = runs_df.dropna(subset=["started"])
    if df.empty:
        return None
    fig = px.area(
        df,
        x="started",
        y="cumulative",
        labels={"started": "Time", "cumulative": "Cumulative Runs"},
        title="Runs Over Time",
    )
    fig.update_traces(
        line_color="#3498db",
        fillcolor="rgba(52, 152, 219, 0.25)",
    )
    fig.update_layout(
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
        height=350,
    )
    return fig


def _chart_faithfulness_trend(evals_df: pd.DataFrame) -> go.Figure | None:
    """Line chart showing faithfulness score per run in chronological order."""
    df = evals_df[evals_df["metric"] == "faithfulness"].dropna(subset=["started"])
    if df.empty:
        return None
    df = df.sort_values("started").reset_index(drop=True)
    fig = px.line(
        df,
        x="started",
        y="value",
        markers=True,
        labels={"started": "Time", "value": "Faithfulness"},
        title="Faithfulness Trend",
    )
    fig.add_hline(
        y=GATES["faithfulness"],
        line_dash="dash",
        line_color="red",
        annotation_text=f"threshold ({GATES['faithfulness']})",
        annotation_position="bottom right",
    )
    fig.update_traces(line_color="#2ecc71", marker_size=6)
    fig.update_layout(
        yaxis_range=[0, 1.05],
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
        height=350,
    )
    return fig


def _chart_status_breakdown(runs_df: pd.DataFrame) -> go.Figure | None:
    """Donut chart of verified / abstained / failed counts."""
    if runs_df.empty:
        return None
    counts = runs_df["status"].value_counts().reset_index()
    counts.columns = ["status", "count"]
    colour_map = {s: _STATUS_COLOURS.get(s, "#95a5a6") for s in counts["status"]}
    fig = px.pie(
        counts,
        names="status",
        values="count",
        hole=0.5,
        color="status",
        color_discrete_map=colour_map,
        title="Status Breakdown",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        height=350,
        showlegend=True,
    )
    return fig


def _chart_gate_gauges(evals_df: pd.DataFrame) -> go.Figure | None:
    """Gauge charts for each gate metric showing current average vs threshold."""
    if evals_df.empty:
        return None

    # Compute averages per metric
    avgs: dict[str, float] = {}
    for gate in GATES:
        vals = evals_df.loc[evals_df["metric"] == gate, "value"]
        if not vals.empty:
            avgs[gate] = float(vals.mean())

    if not avgs:
        return None

    n = len(avgs)
    fig = go.Figure()
    specs = list(avgs.items())

    for idx, (gate, avg) in enumerate(specs):
        threshold = GATES[gate]
        bar_color = "#2ecc71" if avg >= threshold else "#e74c3c"
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=avg,
            number={"valueformat": ".3f"},
            title={"text": gate.replace("_", " ").title()},
            gauge={
                "axis": {"range": [0, 1], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, threshold], "color": "rgba(231,76,60,0.15)"},
                    {"range": [threshold, 1], "color": "rgba(46,204,113,0.15)"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 3},
                    "thickness": 0.8,
                    "value": threshold,
                },
            },
            domain={
                "row": 0,
                "column": idx,
            },
        ))

    fig.update_layout(
        grid={"rows": 1, "columns": n, "pattern": "independent"},
        title="Gate Metrics Dashboard",
        margin=dict(l=40, r=40, t=80, b=20),
        height=300,
    )
    return fig


def _chart_posts_by_state(posts_df: pd.DataFrame) -> go.Figure | None:
    """Bar chart of post counts by state."""
    if posts_df.empty:
        return None
    counts = posts_df["state"].value_counts().reset_index()
    counts.columns = ["state", "count"]
    colour_map = {s: _POST_STATE_COLOURS.get(s, "#95a5a6") for s in counts["state"]}
    fig = px.bar(
        counts,
        x="state",
        y="count",
        color="state",
        color_discrete_map=colour_map,
        text="count",
        title="Posts Published by State",
        labels={"state": "State", "count": "Count"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
        height=350,
    )
    return fig


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    st.title("Monitor")
    st.caption(
        "Real-time agent performance monitoring. "
        "Track trends, gate metrics, posts, and alerts. "
        "Use the kill switch to halt all runs."
    )

    settings = get_settings()

    # ----- Controls --------------------------------------------------------
    st.subheader("Controls")
    col1, col2 = st.columns(2)
    with col1:
        kill_status = "ACTIVE" if settings.control.kill_switch else "OFF"
        colour = "red" if settings.control.kill_switch else "green"
        st.markdown(f"Kill switch: :{colour}[{kill_status}]")
    with col2:
        st.metric("Daily post cap", settings.control.daily_post_cap)

    st.markdown("---")

    # ----- Load data -------------------------------------------------------
    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    runs = store.list_runs(limit=200)
    if not runs:
        st.info("No runs found. Execute a run to populate monitoring data.")
        return

    runs_df = _build_runs_df(runs)
    evals_df = _build_evals_df(store, runs)
    posts_df = _build_posts_df(store, runs)

    # ----- Overview metrics ------------------------------------------------
    st.subheader("Overview")
    total = len(runs)
    by_status: dict[str, int] = {}
    for r in runs:
        s = r["status"]
        by_status[s] = by_status.get(s, 0) + 1

    mcols = st.columns(4)
    with mcols[0]:
        st.metric("Total runs", total)
    with mcols[1]:
        st.metric("Verified", by_status.get("verified", 0))
    with mcols[2]:
        st.metric("Abstained", by_status.get("abstained", 0))
    with mcols[3]:
        st.metric("Failed", by_status.get("failed_verification", 0))

    success = by_status.get("verified", 0)
    success_rate = success / total if total else 0.0
    st.metric("Success rate", f"{success_rate:.1%}")

    st.markdown("---")

    # ----- Charts row 1: Runs Over Time  |  Faithfulness Trend -------------
    st.subheader("Trends")
    chart_left, chart_right = st.columns(2)

    with chart_left:
        fig_runs = _chart_runs_over_time(runs_df)
        if fig_runs is not None:
            st.plotly_chart(fig_runs, use_container_width=True)
        else:
            st.info("No timestamp data available for runs chart.")

    with chart_right:
        fig_faith = _chart_faithfulness_trend(evals_df)
        if fig_faith is not None:
            st.plotly_chart(fig_faith, use_container_width=True)
        else:
            st.info("No faithfulness scores recorded yet.")

    st.markdown("---")

    # ----- Charts row 2: Status Breakdown  |  Posts by State ---------------
    st.subheader("Distributions")
    dist_left, dist_right = st.columns(2)

    with dist_left:
        fig_status = _chart_status_breakdown(runs_df)
        if fig_status is not None:
            st.plotly_chart(fig_status, use_container_width=True)
        else:
            st.info("No status data to display.")

    with dist_right:
        fig_posts = _chart_posts_by_state(posts_df)
        if fig_posts is not None:
            st.plotly_chart(fig_posts, use_container_width=True)
        else:
            st.info("No posts recorded yet.")

    st.markdown("---")

    # ----- Gate Metrics Dashboard (gauges) ---------------------------------
    st.subheader("Gate Metrics Dashboard")
    fig_gauges = _chart_gate_gauges(evals_df)
    if fig_gauges is not None:
        st.plotly_chart(fig_gauges, use_container_width=True)
    else:
        st.info("No evaluation results yet. Run an eval to see gate gauges.")

    st.markdown("---")

    # ----- Gate alerts -----------------------------------------------------
    st.subheader("Gate Alerts")
    recent_metrics: dict[str, list[float]] = {}
    for r in runs[:50]:
        evals = store.get_eval_results(r["id"])
        for e in evals:
            metric = e["metric"]
            if metric not in recent_metrics:
                recent_metrics[metric] = []
            recent_metrics[metric].append(e["value"])

    alerts: list[str] = []
    for gate, threshold in GATES.items():
        values = recent_metrics.get(gate, [])
        if values:
            avg = sum(values) / len(values)
            if avg < threshold:
                alerts.append(f"{gate}: {avg:.4f} < {threshold}")

    if alerts:
        for alert in alerts:
            st.error(f"Gate metric below threshold: {alert}")
    elif recent_metrics:
        st.success("All gate metrics within thresholds.")
    else:
        st.info("No evaluation results yet. Run an eval to see metrics.")

    st.markdown("---")

    # ----- Recent Runs table -----------------------------------------------
    st.subheader("Recent Runs")
    history: list[dict] = []
    for r in runs[:30]:
        evals = store.get_eval_results(r["id"])
        metrics = {e["metric"]: e["value"] for e in evals}
        faith_str = f"{metrics['faithfulness']:.3f}" if "faithfulness" in metrics else "-"
        rel_str = f"{metrics['relevance']:.3f}" if "relevance" in metrics else "-"
        history.append({
            "id": r["id"][:8],
            "question": (r["question"][:50] + "...") if len(r.get("question", "")) > 50 else r.get("question", ""),
            "status": r["status"],
            "mode": r.get("mode", "-"),
            "faithfulness": faith_str,
            "relevance": rel_str,
            "started_at": r.get("started_at", "-"),
        })

    st.dataframe(
        pd.DataFrame(history),
        use_container_width=True,
        hide_index=True,
        column_config={
            "id": st.column_config.TextColumn("Run ID", width="small"),
            "question": st.column_config.TextColumn("Question", width="large"),
            "status": st.column_config.TextColumn("Status", width="small"),
            "mode": st.column_config.TextColumn("Mode", width="small"),
            "faithfulness": st.column_config.TextColumn("Faith.", width="small"),
            "relevance": st.column_config.TextColumn("Relev.", width="small"),
            "started_at": st.column_config.TextColumn("Started", width="medium"),
        },
    )
