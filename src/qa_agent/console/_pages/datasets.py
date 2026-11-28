"""Datasets page: links to question set, source records, and passages.

Shows the eval question set and its version for each run,
and for each answer the source records and passages behind it.
"""

from __future__ import annotations

import hashlib
import json

import streamlit as st

from qa_agent.config import PROJECT_ROOT
from qa_agent.evidence.store import EvidenceStore


QUESTIONS_FILE = PROJECT_ROOT / "evals" / "questions.jsonl"


def render() -> None:
    st.title("Datasets")
    st.caption(
        "View the evaluation question set and the source records "
        "and passages behind each answer."
    )

    # Question set
    st.subheader("Evaluation Question Set")
    if QUESTIONS_FILE.exists():
        content = QUESTIONS_FILE.read_bytes()
        ds_version = hashlib.sha256(content).hexdigest()[:12]
        st.text(f"File: evals/questions.jsonl")
        st.text(f"Dataset version: {ds_version}")

        questions = []
        with open(QUESTIONS_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    questions.append(json.loads(line))

        # Type breakdown
        types = {}
        for q in questions:
            t = q.get("type", "unknown")
            types[t] = types.get(t, 0) + 1

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total questions", len(questions))
        with col2:
            st.metric("Types", len(types))
        with col3:
            st.metric("Version", ds_version[:8])

        st.dataframe([
            {"type": t, "count": c}
            for t, c in sorted(types.items())
        ])

        # Question list
        with st.expander("All questions"):
            for q in questions:
                st.markdown(f"**{q['id']}** ({q['type']}): {q['question']}")
    else:
        st.warning("Question set not found at evals/questions.jsonl")

    # Run-linked data
    st.subheader("Run Data")
    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    runs = store.list_runs(limit=50)
    if not runs:
        st.info("No runs found.")
        return

    run_options = {
        f"{r['id']} | {r['question'][:40]} | {r['status']}": r["id"]
        for r in runs
    }
    selected = st.selectbox("Select run", list(run_options.keys()))
    if not selected:
        return
    run_id = run_options[selected]

    passages = store.get_passages(run_id)
    if passages:
        st.subheader(f"Source Records ({len(passages)} passages)")
        for p in passages:
            with st.expander(f"{p['source']} | T{p['tier']} | {p['title'][:60]}"):
                st.text(f"ID: {p['id']}")
                st.text(f"DOI: {p.get('doi', 'None')}")
                st.text(f"URL: {p.get('url', 'None')}")
                st.text(f"Year: {p.get('year', 'Unknown')}")
                if p.get("text"):
                    st.text(p["text"][:300])

    evals = store.get_eval_results(run_id)
    if evals:
        st.subheader("Linked Eval Results")
        st.dataframe([
            {"question_id": e["question_id"], "metric": e["metric"], "value": f"{e['value']:.4f}"}
            for e in evals
        ])
