"""Demo page: public-facing Q&A with streaming steps.

Type a question, watch steps appear as they finish, get a cited
answer or an abstention. Publishing is locked to dry_run.
"""

from __future__ import annotations

import os
import time

import streamlit as st
from langfuse import get_client, observe, propagate_attributes

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import MockModel, get_draft_model, get_verify_model
from qa_agent.prompts import PromptStore
from qa_agent.servers.scholar import server as scholar_server


def render() -> None:
    st.title("Ask a Question")
    st.caption(
        "Type a question about computer science. Watch each step as it finishes, "
        "then get a cited answer or a clear reason why we can't answer."
    )

    # Responsive layout hint
    st.markdown(
        "<style>"
        ".stTextInput > div > div > input { font-size: 1.1rem; }"
        ".step-box { padding: 0.5rem; border-radius: 0.3rem; margin: 0.3rem 0; }"
        "</style>",
        unsafe_allow_html=True,
    )

    question = st.text_input(
        "Your question",
        placeholder="e.g. How does the transformer attention mechanism work?",
    )

    use_mock = st.checkbox("Use mock models (offline)", value=False)
    st.caption("Live mode uses Gemini 3.5 Flash + GPT-OSS-120B via Groq for real answers")
    mode = "replay" if use_mock else "live"

    if st.button("Ask", type="primary", disabled=not question):
        _run_demo(question, mode, use_mock)


@observe(name="demo-pipeline", capture_input=False, capture_output=False)
def _run_demo(question: str, mode: str, use_mock: bool) -> None:
    """Run the pipeline with step-by-step display."""
    langfuse = get_client()
    langfuse.update_current_span(input={"question": question})

    store = EvidenceStore()
    index = EvidenceIndex()
    prompt_store = PromptStore()
    scholar = ReplayableServer(scholar_server, mode=mode)

    if use_mock:
        draft_model = MockModel("demo-draft")
        verify_model = MockModel("demo-verify")
    else:
        draft_model = get_draft_model()
        verify_model = get_verify_model()

    run_id = store.create_run(question, mode="dry_run")

    # Step 1: Plan
    with st.status("Planning search...", expanded=True) as status:
        from qa_agent.nodes.plan import plan_node
        plan_result = plan_node({"question": question}, draft_model, prompt_store)
        search_terms = plan_result["search_terms"]
        st.write(f"Search terms: {search_terms}")
        status.update(label="Planning complete", state="complete")

    # Step 2: Retrieve
    with st.status("Retrieving evidence...", expanded=True) as status:
        from qa_agent.nodes.retrieve import retrieve_node
        retrieve_state = {
            "question": question,
            "search_terms": search_terms,
            "run_id": run_id,
        }
        retrieve_result = retrieve_node(retrieve_state, scholar, store, index)
        passages = retrieve_result["passages"]
        source_counts = {}
        for p in passages:
            s = p.get("source", "unknown")
            source_counts[s] = source_counts.get(s, 0) + 1
        source_summary = ", ".join(f"{v} {k}" for k, v in source_counts.items())
        st.write(f"Found {len(passages)} passages ({source_summary})")
        for p in passages[:3]:
            st.caption(f"- [{p.get('source', '?')}] {p.get('title', 'Untitled')[:60]}")
        status.update(label=f"Retrieved {len(passages)} passages from {len(source_counts)} sources", state="complete")

    # Step 3: Draft
    with st.status("Writing cited answer...", expanded=True) as status:
        from qa_agent.nodes.draft import draft_node
        draft_state = {"question": question, "passages": passages}
        draft_result = draft_node(draft_state, draft_model, prompt_store)
        draft = draft_result["draft"]
        cited_ids = draft_result["cited_passage_ids"]
        status.update(label="Draft complete", state="complete")

    # Step 4: Verify
    with st.status("Verifying claims...", expanded=True) as status:
        from qa_agent.nodes.verify import verify_node
        verify_state = {
            "question": question,
            "draft": draft,
            "cited_passage_ids": cited_ids,
            "passages": passages,
            "run_id": run_id,
        }
        verify_result = verify_node(verify_state, verify_model, store, prompt_store)
        faithfulness = verify_result.get("faithfulness", 0.0)
        passed = verify_result.get("verification_passed", False)
        abstain = verify_result.get("abstain", False)
        st.write(f"Faithfulness: {faithfulness:.2f}")
        status.update(
            label=f"Verification {'passed' if passed else 'failed'} (faith: {faithfulness:.2f})",
            state="complete" if passed else "error",
        )

    # Step 5: Compose post
    post_text = ""
    post_id = ""
    if passed and not abstain:
        with st.status("Composing post...", expanded=True) as status:
            from qa_agent.nodes.compose import compose_node
            compose_state = {
                "question": question,
                "draft": draft,
                "passages": passages,
                "run_id": run_id,
                "verification_passed": passed,
                "abstain": abstain,
            }
            compose_result = compose_node(compose_state, draft_model, store, prompt_store)
            post_text = compose_result.get("post_text", "")
            post_id = compose_result.get("post_id", "")
            if post_text:
                st.write(f"Post ({len(post_text)} chars): {post_text[:100]}...")
            status.update(label="Post composed", state="complete")

    # Step 6: Approval gate
    with st.status("Approval gate...", expanded=True) as status:
        from qa_agent.nodes.approve import approve_node
        approve_state = {
            "run_id": run_id,
            "post_id": post_id,
            "post_text": post_text,
            "verification_passed": passed,
            "abstain": abstain,
        }
        approve_result = approve_node(approve_state, store)
        approval_status = approve_result.get("approval_status", "skipped")
        if approval_status == "awaiting_approval":
            st.write("Post queued for human review in the Review page")
            status.update(label="Awaiting human approval", state="complete")
        else:
            st.write("No post to approve")
            status.update(label="Approval skipped", state="complete")

    # Result
    st.markdown("---")
    if abstain:
        reason = verify_result.get("abstain_reason", "Insufficient evidence")
        st.warning(f"I cannot answer this question with sufficient confidence. Reason: {reason}")
    else:
        st.subheader("Answer")
        st.markdown(draft)

        if passed:
            st.success(f"Verified (faithfulness: {faithfulness:.2f})")
        else:
            st.warning(f"Verification did not fully pass (faithfulness: {faithfulness:.2f})")

        # Show the composed post
        if post_text:
            with st.expander("Composed post (awaiting approval)"):
                st.info(post_text)
                st.caption(f"{len(post_text)} characters | Go to the Review page to approve or reject")

        # Show sources grouped by type
        if passages:
            with st.expander(f"Sources ({len(passages)} passages)"):
                by_source = {}
                for p in passages:
                    s = p.get("source", "unknown")
                    if s not in by_source:
                        by_source[s] = []
                    by_source[s].append(p)
                for source, plist in by_source.items():
                    st.markdown(f"**{source.replace('_', ' ').title()}** ({len(plist)})")
                    for p in plist:
                        doi = p.get("doi", "")
                        year = p.get("year", "")
                        st.caption(
                            f"- {p.get('title', 'Untitled')[:70]} ({year}) "
                            f"{'DOI: ' + doi if doi else ''}"
                        )

    # Show Langfuse trace link if available
    trace_url = langfuse.get_trace_url()
    if trace_url:
        st.caption(f"[View trace in Langfuse]({trace_url})")

    langfuse.update_current_span(
        output={
            "faithfulness": faithfulness,
            "verification_passed": passed,
            "abstain": abstain,
            "approval_status": approval_status,
        },
    )
    langfuse.flush()
