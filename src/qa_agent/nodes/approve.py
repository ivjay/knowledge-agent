"""Approve node: marks verified posts as awaiting human approval.

This node sits between compose and the end of the pipeline. It does NOT
auto-publish. Instead, it marks the post as 'drafted' (the default from
compose_node) and records that the run is awaiting approval. The human
reviews and approves/rejects via the Review page in the workbench.
"""

from __future__ import annotations

from langfuse import get_client, observe

from qa_agent.evidence.store import EvidenceStore


@observe(name="approve", capture_input=False, capture_output=False)
def approve_node(state: dict, store: EvidenceStore) -> dict:
    """Mark a run as awaiting approval after compose.

    Input state: run_id, post_id, post_text, verification_passed, abstain
    Output: adds approval_status
    """
    run_id = state.get("run_id", "")
    post_id = state.get("post_id", "")
    abstain = state.get("abstain", False)
    verification_passed = state.get("verification_passed", False)

    if abstain or not verification_passed or not post_id:
        store.update_run_status(run_id, "not_publishable")
        langfuse = get_client()
        langfuse.update_current_span(
            output={"approval_status": "skipped", "reason": "abstain or failed verification"},
        )
        return {"approval_status": "skipped"}

    # Mark the run as awaiting approval — the post stays in 'drafted' state
    # until a human approves it via the Review page
    store.update_run_status(run_id, "awaiting_approval")

    langfuse = get_client()
    langfuse.update_current_span(
        input={"post_id": post_id},
        output={"approval_status": "awaiting_approval"},
    )
    return {"approval_status": "awaiting_approval"}
