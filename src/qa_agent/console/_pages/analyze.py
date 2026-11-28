"""Analyze page: analytics dashboard with charts, run comparison, and drill-down.

Visualises run statuses, faithfulness scores, source-tier breakdown,
verification pass-rate trend, and claim verdicts.  Also keeps the
Compare and Drill-into features from the earlier version.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import tier_label


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_run_rows(
    runs: list[dict], store: EvidenceStore
) -> pd.DataFrame:
    """Build a DataFrame with one row per run, enriched with eval metrics."""
    rows: list[dict] = []
    for r in runs:
        evals = store.get_eval_results(r["id"])
        metrics = {e["metric"]: e["value"] for e in evals}
        rows.append(
            {
                "id": r["id"],
                "id_short": r["id"][:8],
                "question": r["question"],
                "status": r["status"],
                "mode": r["mode"],
                "started_at": r["started_at"],
                "faithfulness": metrics.get("faithfulness"),
                "relevance": metrics.get("relevance"),
            }
        )
    return pd.DataFrame(rows)


def _parse_dt(iso: str | None) -> datetime | None:
    """Best-effort ISO datetime parse, returns None on failure."""
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _chart_status_distribution(df: pd.DataFrame) -> None:
    """Pie chart of run statuses."""
    st.subheader("Status Distribution")
    counts = df["status"].value_counts().reset_index()
    counts.columns = ["status", "count"]
    color_map = {
        "verified": "#2ecc71",
        "abstained": "#f39c12",
        "failed_verification": "#e74c3c",
        "running": "#3498db",
        "pending": "#95a5a6",
    }
    fig = px.pie(
        counts,
        names="status",
        values="count",
        color="status",
        color_discrete_map=color_map,
        hole=0.4,
    )
    fig.update_traces(textinfo="label+percent+value")
    fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig, use_container_width=True)


def _chart_faithfulness(df: pd.DataFrame) -> None:
    """Histogram of faithfulness scores across runs."""
    st.subheader("Faithfulness Distribution")
    faith = df.dropna(subset=["faithfulness"])
    if faith.empty:
        st.info("No faithfulness scores recorded yet.")
        return
    fig = px.histogram(
        faith,
        x="faithfulness",
        nbins=20,
        labels={"faithfulness": "Faithfulness Score"},
        color_discrete_sequence=["#3498db"],
    )
    fig.update_layout(
        xaxis_title="Faithfulness Score",
        yaxis_title="Number of Runs",
        bargap=0.05,
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def _chart_source_tiers(runs: list[dict], store: EvidenceStore) -> None:
    """Bar chart of passage counts by tier."""
    st.subheader("Source Tier Breakdown")
    tier_counts: dict[str, int] = {}
    for r in runs:
        for p in store.get_passages(r["id"]):
            label = tier_label(p["tier"])
            tier_counts[label] = tier_counts.get(label, 0) + 1

    if not tier_counts:
        st.info("No passages found.")
        return

    tier_df = pd.DataFrame(
        [{"Tier": k, "Passages": v} for k, v in tier_counts.items()]
    )
    # Order tiers logically
    tier_order = ["Peer-reviewed", "Fact-check", "Preprint", "Background"]
    tier_df["Tier"] = pd.Categorical(
        tier_df["Tier"], categories=tier_order, ordered=True
    )
    tier_df = tier_df.sort_values("Tier")

    color_map = {
        "Peer-reviewed": "#2ecc71",
        "Fact-check": "#3498db",
        "Preprint": "#f39c12",
        "Background": "#95a5a6",
    }
    fig = px.bar(
        tier_df,
        x="Tier",
        y="Passages",
        color="Tier",
        color_discrete_map=color_map,
        text="Passages",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def _chart_pass_rate_over_time(df: pd.DataFrame) -> None:
    """Line chart of verification pass rate trend."""
    st.subheader("Verification Pass Rate Over Time")
    dated = df.copy()
    dated["date"] = dated["started_at"].apply(_parse_dt)
    dated = dated.dropna(subset=["date"])
    if dated.empty:
        st.info("No timestamped runs available.")
        return

    dated = dated.sort_values("date")
    dated["date_only"] = dated["date"].dt.date
    daily = (
        dated.groupby("date_only")
        .agg(
            total=("status", "size"),
            passed=("status", lambda s: (s == "verified").sum()),
        )
        .reset_index()
    )
    daily["pass_rate"] = (daily["passed"] / daily["total"] * 100).round(1)

    fig = px.line(
        daily,
        x="date_only",
        y="pass_rate",
        markers=True,
        labels={"date_only": "Date", "pass_rate": "Pass Rate (%)"},
        color_discrete_sequence=["#2ecc71"],
    )
    fig.update_layout(
        yaxis=dict(range=[0, 105]),
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def _chart_claims_analysis(runs: list[dict], store: EvidenceStore) -> None:
    """Stacked bar chart of supported / contradicted / not_found verdicts per run."""
    st.subheader("Claims Analysis")
    rows: list[dict] = []
    for r in runs:
        claims = store.get_claims(r["id"])
        if not claims:
            continue
        verdicts: dict[str, int] = {}
        for c in claims:
            v = c["verdict"]
            verdicts[v] = verdicts.get(v, 0) + 1
        for verdict, count in verdicts.items():
            rows.append(
                {
                    "run": r["id"][:8],
                    "verdict": verdict,
                    "count": count,
                }
            )

    if not rows:
        st.info("No claims data available.")
        return

    claims_df = pd.DataFrame(rows)
    color_map = {
        "supported": "#2ecc71",
        "contradicted": "#e74c3c",
        "not_found": "#f39c12",
        "pending": "#95a5a6",
    }
    fig = px.bar(
        claims_df,
        x="run",
        y="count",
        color="verdict",
        color_discrete_map=color_map,
        barmode="stack",
        labels={"run": "Run", "count": "Claims", "verdict": "Verdict"},
    )
    fig.update_layout(
        xaxis_title="Run (short ID)",
        yaxis_title="Number of Claims",
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    st.title("Analyze")
    st.caption(
        "Analytics dashboard: charts, run comparison, and drill-down "
        "into claims and passages."
    )

    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    runs = store.list_runs(limit=200)
    if not runs:
        st.info("No runs found.")
        return

    # ----- Filters -----
    st.subheader("Filter Runs")
    statuses = sorted(set(r["status"] for r in runs))
    status_filter = st.multiselect("Status", statuses, default=statuses)
    filtered = [r for r in runs if r["status"] in status_filter]
    st.text(f"Showing {len(filtered)} of {len(runs)} runs")

    if not filtered:
        st.warning("No runs match the current filter.")
        return

    df = _build_run_rows(filtered, store)

    # ----- KPI row -----
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Runs", len(df))
    verified = (df["status"] == "verified").sum()
    k2.metric("Verified", int(verified))
    faith_vals = df["faithfulness"].dropna()
    k3.metric(
        "Avg Faithfulness",
        f"{faith_vals.mean():.2f}" if not faith_vals.empty else "-",
    )
    pass_rate = (verified / len(df) * 100) if len(df) > 0 else 0
    k4.metric("Pass Rate", f"{pass_rate:.1f}%")

    st.divider()

    # ----- Charts -----
    col_left, col_right = st.columns(2)

    with col_left:
        _chart_status_distribution(df)

    with col_right:
        _chart_faithfulness(df)

    col_left2, col_right2 = st.columns(2)

    with col_left2:
        _chart_source_tiers(filtered, store)

    with col_right2:
        _chart_pass_rate_over_time(df)

    _chart_claims_analysis(filtered, store)

    st.divider()

    # ----- Run table -----
    st.subheader("Run Table")
    display_df = df[
        ["id_short", "question", "status", "mode", "faithfulness", "relevance"]
    ].copy()
    display_df.columns = ["ID", "Question", "Status", "Mode", "Faith", "Rel"]
    display_df["Question"] = display_df["Question"].str[:50]
    display_df["Faith"] = display_df["Faith"].apply(
        lambda v: f"{v:.2f}" if pd.notna(v) else "-"
    )
    display_df["Rel"] = display_df["Rel"].apply(
        lambda v: f"{v:.2f}" if pd.notna(v) else "-"
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()

    # ----- Compare two runs -----
    st.subheader("Compare Two Runs")
    run_options = {
        f"{r['id'][:8]} | {r['question'][:30]}": r["id"] for r in filtered
    }
    opt_list = list(run_options.keys())

    if len(opt_list) >= 2:
        col1, col2 = st.columns(2)
        with col1:
            run_a_label = st.selectbox("Run A", opt_list, index=0)
        with col2:
            run_b_label = st.selectbox(
                "Run B", opt_list, index=min(1, len(opt_list) - 1)
            )

        if run_a_label and run_b_label and st.button("Compare"):
            run_a_id = run_options[run_a_label]
            run_b_id = run_options[run_b_label]

            evals_a = store.get_eval_results(run_a_id)
            evals_b = store.get_eval_results(run_b_id)
            metrics_a = {e["metric"]: e["value"] for e in evals_a}
            metrics_b = {e["metric"]: e["value"] for e in evals_b}

            all_metrics = sorted(
                set(list(metrics_a.keys()) + list(metrics_b.keys()))
            )
            comparison = []
            for m in all_metrics:
                va = metrics_a.get(m)
                vb = metrics_b.get(m)
                comparison.append(
                    {
                        "metric": m,
                        "run_a": f"{va:.4f}" if va is not None else "-",
                        "run_b": f"{vb:.4f}" if vb is not None else "-",
                        "delta": (
                            f"{vb - va:+.4f}"
                            if va is not None and vb is not None
                            else "-"
                        ),
                    }
                )
            st.dataframe(comparison, use_container_width=True, hide_index=True)

            # Passage comparison
            pa = store.get_passages(run_a_id)
            pb = store.get_passages(run_b_id)
            mc1, mc2 = st.columns(2)
            with mc1:
                st.metric("Run A passages", len(pa))
            with mc2:
                st.metric("Run B passages", len(pb))

            # Side-by-side tier comparison chart
            tier_a: dict[str, int] = {}
            tier_b: dict[str, int] = {}
            for p in pa:
                lbl = tier_label(p["tier"])
                tier_a[lbl] = tier_a.get(lbl, 0) + 1
            for p in pb:
                lbl = tier_label(p["tier"])
                tier_b[lbl] = tier_b.get(lbl, 0) + 1
            cmp_rows = []
            for lbl in ["Peer-reviewed", "Fact-check", "Preprint", "Background"]:
                cmp_rows.append({"Tier": lbl, "Run A": tier_a.get(lbl, 0), "Run B": tier_b.get(lbl, 0)})
            cmp_df = pd.DataFrame(cmp_rows).melt(
                id_vars="Tier", var_name="Run", value_name="Passages"
            )
            fig_cmp = px.bar(
                cmp_df,
                x="Tier",
                y="Passages",
                color="Run",
                barmode="group",
                color_discrete_map={"Run A": "#3498db", "Run B": "#e74c3c"},
            )
            fig_cmp.update_layout(margin=dict(t=20, b=40, l=40, r=20))
            st.plotly_chart(fig_cmp, use_container_width=True)
    else:
        st.info("Need at least two runs to compare.")

    st.divider()

    # ----- Drill into a specific run -----
    st.subheader("Drill Into Run")
    drill_label = st.selectbox("Select run to inspect", opt_list, key="drill")
    if drill_label and st.button("Inspect"):
        run_id = run_options[drill_label]
        run = store.get_run(run_id)
        st.json(run)

        # Passages summary
        passages = store.get_passages(run_id)
        if passages:
            st.markdown(f"**Passages ({len(passages)}):**")
            p_df = pd.DataFrame(passages)[
                ["source", "tier", "title", "year", "cited_by_count"]
            ]
            p_df["tier"] = p_df["tier"].apply(tier_label)
            p_df.columns = ["Source", "Tier", "Title", "Year", "Cited By"]
            st.dataframe(p_df, use_container_width=True, hide_index=True)

        # Claims breakdown
        claims = store.get_claims(run_id)
        if claims:
            st.markdown(f"**Claims ({len(claims)}):**")
            for c in claims:
                verdict = c["verdict"]
                icon = {
                    "supported": ":green[supported]",
                    "contradicted": ":red[contradicted]",
                    "not_found": ":orange[not found]",
                }.get(verdict, verdict)
                st.markdown(f"- {icon} -- {c['text'][:100]}")

            verdict_counts = pd.Series(
                [c["verdict"] for c in claims]
            ).value_counts().reset_index()
            verdict_counts.columns = ["verdict", "count"]
            fig_v = px.pie(
                verdict_counts,
                names="verdict",
                values="count",
                hole=0.4,
                color="verdict",
                color_discrete_map={
                    "supported": "#2ecc71",
                    "contradicted": "#e74c3c",
                    "not_found": "#f39c12",
                    "pending": "#95a5a6",
                },
            )
            fig_v.update_traces(textinfo="label+percent+value")
            fig_v.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig_v, use_container_width=True)
