"""Review page: approve, edit, or reject drafted posts.

Shows each claim beside its passage with approve/edit/reject buttons.
"""

from __future__ import annotations

import streamlit as st

from qa_agent.evidence.store import EvidenceStore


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

    # Find runs with posts
    runs = store.list_runs(limit=100)
    runs_with_posts = []
    for r in runs:
        # Check if this run has posts by querying
        # (We'll check the run status as a proxy)
        if r["status"] in ("verified", "drafted", "failed_verification"):
            runs_with_posts.append(r)

    if not runs_with_posts:
        st.info("No runs with posts to review.")
        return

    # Select run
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
    st.subheader("Question")
    st.text(run["question"])

    # Show passages
    passages = store.get_passages(run_id)
    if passages:
        with st.expander(f"Passages ({len(passages)})"):
            for p in passages:
                st.markdown(f"**{p['title'][:60]}** (T{p['tier']}, {p['source']})")
                if p.get("text"):
                    st.text(p["text"][:200])
                st.markdown("---")

    # Show claims
    claims = store.get_claims(run_id)
    if claims:
        st.subheader("Claims")
        for c in claims:
            verdict_color = "green" if c["verdict"] == "supported" else "red"
            st.markdown(
                f":{verdict_color}[{c['verdict'].upper()}] {c['text'][:100]}"
            )
            if c.get("evidence_span"):
                st.caption(f"Evidence: {c['evidence_span'][:100]}")

    # Find posts for this run - query all posts via the store
    # We need to look for posts linked to this run
    conn = store._conn
    post_rows = conn.execute(
        "SELECT * FROM posts WHERE run_id = ? ORDER BY rowid", (run_id,)
    ).fetchall()
    posts = [dict(r) for r in post_rows]

    if not posts:
        st.info("No posts generated for this run.")
        return

    st.subheader("Posts")
    for post in posts:
        st.markdown(f"**Post {post['id'][:8]}** — State: `{post['state']}`")
        st.info(post["text"])

        if post["state"] == "drafted":
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("Approve", key=f"approve_{post['id']}", type="primary"):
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
                    conn.execute(
                        "UPDATE posts SET text = ? WHERE id = ?",
                        (edit_text, post["id"]),
                    )
                    conn.commit()
                    st.success("Post text updated.")
                    st.rerun()

        elif post["state"] == "approved":
            st.success(f"Approved by {post.get('approver', 'unknown')}")
            if st.button("Publish (dry run)", key=f"publish_{post['id']}"):
                store.update_post_state(post["id"], "published")
                st.success("Published (dry run)!")
                st.rerun()

        elif post["state"] == "rejected":
            st.error(f"Rejected by {post.get('approver', 'unknown')}")

        elif post["state"] == "published":
            st.success(f"Published at {post.get('published_at', 'unknown')}")
