"""Review page: approve, edit, or reject drafted posts.

Shows KPI metrics, post-state distribution, claims with verdict badges,
source-tier breakdown, and approve/edit/reject/publish actions per post.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import tier_label

# ---------------------------------------------------------------------------
# Colour palettes (consistent with monitor / analyze pages)
# ---------------------------------------------------------------------------

_POST_STATE_COLOURS = {
    "drafted": "#3498db",
    "approved": "#2ecc71",
    "published": "#9b59b6",
    "rejected": "#e74c3c",
}

_VERDICT_COLOURS = {
    "supported": "#2ecc71",
    "contradicted": "#e74c3c",
    "not_found": "#f39c12",
    "pending": "#95a5a6",
}

_TIER_COLOURS = {
    "Peer-reviewed": "#2ecc71",
    "Fact-check": "#3498db",
    "Preprint": "#f39c12",
    "Background": "#95a5a6",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_posts(store: EvidenceStore) -> list[dict]:
    """Fetch every post across all runs."""
    conn = store._conn
    rows = conn.execute("SELECT * FROM posts ORDER BY rowid").fetchall()
    return [dict(r) for r in rows]


def _posts_for_run(store: EvidenceStore, run_id: str) -> list[dict]:
    """Fetch posts for a specific run."""
    conn = store._conn
    rows = conn.execute(
        "SELECT * FROM posts WHERE run_id = ? ORDER BY rowid", (run_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def _publish_dry_run(store: EvidenceStore, post_id: str) -> dict:
    """Call the publisher logic for a dry-run publish.

    Mirrors the publisher server's ``_publish_dry_run`` but invoked
    directly so the console does not need a running MCP server.
    """
    from qa_agent.config import get_settings

    settings = get_settings()

    # Respect kill switch
    if settings.control.kill_switch:
        return {"published": False, "reason": "Kill switch is active"}

    post = store.get_post(post_id)
    if not post:
        return {"published": False, "reason": f"Post {post_id} not found"}

    if post["state"] != "approved":
        return {
            "published": False,
            "reason": f"Post is in '{post['state']}' state, not 'approved'.",
        }

    # Daily cap check
    from datetime import datetime, timezone

    today = datetime.now(timezone.utc).date().isoformat()
    conn = store._conn
    published_today = conn.execute(
        "SELECT COUNT(*) as cnt FROM posts WHERE state = 'published' AND published_at LIKE ?",
        (f"{today}%",),
    ).fetchone()["cnt"]

    if published_today >= settings.control.daily_post_cap:
        return {
            "published": False,
            "reason": f"Daily cap ({settings.control.daily_post_cap}) reached",
        }

    store.update_post_state(post_id, "published")
    return {
        "published": True,
        "target": "dry_run",
        "post_text": post["text"],
        "note": "Dry run: post logged but not sent.",
    }


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _chart_post_state_distribution(all_posts: list[dict]) -> None:
    """Donut chart of post states across all runs."""
    if not all_posts:
        st.info("No posts recorded yet.")
        return

    state_counts: dict[str, int] = {}
    for p in all_posts:
        s = p["state"]
        state_counts[s] = state_counts.get(s, 0) + 1

    df = pd.DataFrame(
        [{"State": k, "Count": v} for k, v in state_counts.items()]
    )
    colour_map = {s: _POST_STATE_COLOURS.get(s, "#95a5a6") for s in df["State"]}
    fig = px.pie(
        df,
        names="State",
        values="Count",
        hole=0.45,
        color="State",
        color_discrete_map=colour_map,
        title="Post State Distribution",
    )
    fig.update_traces(textposition="inside", textinfo="label+percent+value")
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        height=350,
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True)


def _chart_source_tier_breakdown(passages: list[dict]) -> None:
    """Bar chart of passage counts by source tier for a single run."""
    if not passages:
        st.info("No passages for this run.")
        return

    tier_counts: dict[str, int] = {}
    for p in passages:
        label = tier_label(p["tier"])
        tier_counts[label] = tier_counts.get(label, 0) + 1

    tier_df = pd.DataFrame(
        [{"Tier": k, "Passages": v} for k, v in tier_counts.items()]
    )
    tier_order = ["Peer-reviewed", "Fact-check", "Preprint", "Background"]
    tier_df["Tier"] = pd.Categorical(
        tier_df["Tier"], categories=tier_order, ordered=True
    )
    tier_df = tier_df.sort_values("Tier").dropna(subset=["Tier"])

    fig = px.bar(
        tier_df,
        x="Tier",
        y="Passages",
        color="Tier",
        color_discrete_map=_TIER_COLOURS,
        text="Passages",
        title="Source Tier Breakdown",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        margin=dict(t=50, b=40, l=40, r=20),
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    st.title("Review")
    st.caption(
        "Review drafted posts. Approve, edit, or reject each post. "
        "Only approved posts can be published."
    )

    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    # ------------------------------------------------------------------
    # KPI metrics row
    # ------------------------------------------------------------------
    all_posts = _all_posts(store)
    total_posts = len(all_posts)
    state_counts: dict[str, int] = {}
    for p in all_posts:
        s = p["state"]
        state_counts[s] = state_counts.get(s, 0) + 1

    st.subheader("Overview")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Total Posts", total_posts)
    with k2:
        st.metric("Drafted", state_counts.get("drafted", 0))
    with k3:
        st.metric("Approved", state_counts.get("approved", 0))
    with k4:
        st.metric("Rejected", state_counts.get("rejected", 0))
    with k5:
        st.metric("Published", state_counts.get("published", 0))

    st.divider()

    # ------------------------------------------------------------------
    # Post state pie chart
    # ------------------------------------------------------------------
    _chart_post_state_distribution(all_posts)

    st.divider()

    # ------------------------------------------------------------------
    # Select a run to review
    # ------------------------------------------------------------------
    runs = store.list_runs(limit=100)
    runs_with_posts = []
    for r in runs:
        if r["status"] in ("verified", "drafted", "failed_verification"):
            runs_with_posts.append(r)

    if not runs_with_posts:
        st.info("No runs with posts to review.")
        return

    st.subheader("Select Run")
    run_options = {
        f"{r['id']} | {r['question'][:40]} | {r['status']}": r["id"]
        for r in runs_with_posts
    }
    selected = st.selectbox("Select run", list(run_options.keys()))
    if not selected:
        return
    run_id = run_options[selected]
    run = store.get_run(run_id)

    # Show question and status
    st.markdown(
        f"**Question:** {run['question']}  \n"
        f"**Status:** `{run['status']}`  |  **Mode:** `{run.get('mode', '-')}`"
    )

    st.divider()

    # ------------------------------------------------------------------
    # Source tier breakdown chart for this run
    # ------------------------------------------------------------------
    passages = store.get_passages(run_id)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        _chart_source_tier_breakdown(passages)
    with chart_right:
        # Passages detail table
        if passages:
            st.markdown(f"**Passages ({len(passages)})**")
            p_rows = []
            for p in passages:
                p_rows.append({
                    "Title": p["title"][:60],
                    "Tier": tier_label(p["tier"]),
                    "Source": p["source"],
                    "Year": p.get("year") or "-",
                    "Cited By": p.get("cited_by_count", 0),
                })
            p_df = pd.DataFrame(p_rows)
            st.dataframe(
                p_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Title": st.column_config.TextColumn("Title", width="large"),
                    "Tier": st.column_config.TextColumn("Tier", width="small"),
                    "Source": st.column_config.TextColumn("Source", width="small"),
                    "Year": st.column_config.TextColumn("Year", width="small"),
                    "Cited By": st.column_config.NumberColumn("Cited By", width="small"),
                },
            )
        else:
            st.info("No passages for this run.")

    st.divider()

    # ------------------------------------------------------------------
    # Claims table with coloured verdict badges
    # ------------------------------------------------------------------
    claims = store.get_claims(run_id)
    if claims:
        st.subheader(f"Claims ({len(claims)})")

        claim_rows = []
        for c in claims:
            verdict = c["verdict"]
            colour = _VERDICT_COLOURS.get(verdict, "#95a5a6")
            # Build a styled badge for the verdict
            badge = f":{_verdict_st_colour(verdict)}[{verdict.upper()}]"
            claim_rows.append({
                "Claim": c["text"][:120],
                "Verdict": verdict,
                "Evidence": (c.get("evidence_span") or "")[:120],
            })

        claim_df = pd.DataFrame(claim_rows)

        # Display as a styled dataframe
        def _colour_verdict(val: str) -> str:
            cmap = {
                "supported": "background-color: #d5f5e3; color: #1e8449;",
                "contradicted": "background-color: #fadbd8; color: #922b21;",
                "not_found": "background-color: #fdebd0; color: #b9770e;",
                "pending": "background-color: #eaecee; color: #566573;",
            }
            return cmap.get(val, "")

        styled = claim_df.style.applymap(
            _colour_verdict, subset=["Verdict"]
        )
        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Claim": st.column_config.TextColumn("Claim", width="large"),
                "Verdict": st.column_config.TextColumn("Verdict", width="small"),
                "Evidence": st.column_config.TextColumn("Evidence Span", width="medium"),
            },
        )

        # Verdict summary in coloured markdown below the table
        for c in claims:
            verdict = c["verdict"]
            colour = _verdict_st_colour(verdict)
            st.markdown(
                f":{colour}[{verdict.upper()}] {c['text'][:100]}"
            )
            if c.get("evidence_span"):
                st.caption(f"Evidence: {c['evidence_span'][:100]}")
    else:
        st.info("No claims for this run.")

    st.divider()

    # ------------------------------------------------------------------
    # Posts: display, approve/edit/reject/publish
    # ------------------------------------------------------------------
    posts = _posts_for_run(store, run_id)
    if not posts:
        st.info("No posts generated for this run.")
        return

    st.subheader("Posts")
    for post in posts:
        state = post["state"]
        state_colour = _POST_STATE_COLOURS.get(state, "#95a5a6")

        # Header with coloured state badge
        st.markdown(
            f"### Post `{post['id'][:8]}`  &mdash;  "
            f":{_state_st_colour(state)}[{state.upper()}]"
        )
        st.info(post["text"])

        # -- Drafted: Approve / Reject / Edit --------------------------------
        if state == "drafted":
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button(
                    "Approve",
                    key=f"approve_{post['id']}",
                    type="primary",
                ):
                    store.update_post_state(post["id"], "approved", approver="human")
                    st.success("Post approved!")
                    st.rerun()
            with col2:
                if st.button("Reject", key=f"reject_{post['id']}"):
                    store.update_post_state(post["id"], "rejected", approver="human")
                    st.warning("Post rejected.")
                    st.rerun()
            with col3:
                edit_text = st.text_area(
                    "Edit text",
                    value=post["text"],
                    key=f"edit_{post['id']}",
                    height=100,
                )
                if st.button("Save edit", key=f"save_{post['id']}"):
                    conn = store._conn
                    conn.execute(
                        "UPDATE posts SET text = ? WHERE id = ?",
                        (edit_text, post["id"]),
                    )
                    conn.commit()
                    st.success("Post text updated.")
                    st.rerun()

        # -- Approved: show approver + Publish (dry run) button ---------------
        elif state == "approved":
            st.success(f"Approved by {post.get('approver', 'unknown')}")
            if st.button(
                "Publish (dry run)",
                key=f"publish_{post['id']}",
                type="primary",
            ):
                result = _publish_dry_run(store, post["id"])
                if result.get("published"):
                    st.success(
                        f"Published (dry run)! {result.get('note', '')}"
                    )
                else:
                    st.error(
                        f"Publish failed: {result.get('reason', 'unknown error')}"
                    )
                st.rerun()

        # -- Rejected ---------------------------------------------------------
        elif state == "rejected":
            st.error(f"Rejected by {post.get('approver', 'unknown')}")

        # -- Published --------------------------------------------------------
        elif state == "published":
            st.success(f"Published at {post.get('published_at', 'unknown')}")

        st.markdown("---")


# ---------------------------------------------------------------------------
# Tiny helpers for Streamlit colour names
# ---------------------------------------------------------------------------

def _verdict_st_colour(verdict: str) -> str:
    """Map a verdict string to a Streamlit colour name."""
    return {
        "supported": "green",
        "contradicted": "red",
        "not_found": "orange",
        "pending": "gray",
    }.get(verdict, "gray")


def _state_st_colour(state: str) -> str:
    """Map a post state string to a Streamlit colour name."""
    return {
        "drafted": "blue",
        "approved": "green",
        "published": "violet",
        "rejected": "red",
    }.get(state, "gray")
