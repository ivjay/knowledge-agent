"""LangGraph pipeline: plan -> retrieve -> draft -> verify -> compose.

The graph state flows through each node. Each node reads from and writes
to the shared state dict.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from langfuse import get_client, observe, propagate_attributes
from langgraph.graph import END, START, StateGraph

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import BaseModel
from qa_agent.nodes.approve import approve_node
from qa_agent.nodes.compose import compose_node
from qa_agent.nodes.draft import draft_node
from qa_agent.nodes.plan import plan_node
from qa_agent.nodes.retrieve import retrieve_node
from qa_agent.nodes.verify import verify_node
from qa_agent.prompts import PromptStore

logger = logging.getLogger(__name__)


class PipelineState(TypedDict, total=False):
    """State shared across all pipeline nodes."""
    question: str
    run_id: str
    search_terms: list[str]
    passages: list[dict]
    draft: str
    cited_passage_ids: list[str]
    # Verification fields (M4)
    claims: list[dict]
    faithfulness: float
    relevance_score: float
    verification_passed: bool
    abstain: bool
    abstain_reason: str
    # Compose fields (M6)
    post_text: str
    post_id: str
    # Approval fields (M6)
    approval_status: str


def build_graph(
    draft_model: BaseModel,
    verify_model: BaseModel,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
    prompt_store: PromptStore,
) -> Any:
    """Build and compile the LangGraph pipeline.

    Wires: plan -> retrieve -> draft -> verify -> compose -> approve.
    The approve node marks the run as awaiting human review.
    """

    def _plan(state: PipelineState) -> dict:
        return plan_node(state, draft_model, prompt_store)

    def _retrieve(state: PipelineState) -> dict:
        return retrieve_node(state, scholar, store, index)

    def _draft(state: PipelineState) -> dict:
        return draft_node(state, draft_model, prompt_store)

    def _verify(state: PipelineState) -> dict:
        return verify_node(state, verify_model, store, prompt_store)

    def _compose(state: PipelineState) -> dict:
        return compose_node(state, draft_model, store, prompt_store)

    def _approve(state: PipelineState) -> dict:
        return approve_node(state, store)

    graph = StateGraph(PipelineState)

    graph.add_node("plan", _plan)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("draft", _draft)
    graph.add_node("verify", _verify)
    graph.add_node("compose", _compose)
    graph.add_node("approve", _approve)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "verify")
    graph.add_edge("verify", "compose")
    graph.add_edge("compose", "approve")
    graph.add_edge("approve", END)

    return graph.compile()


@observe(name="qa-pipeline", capture_input=False, capture_output=False)
def run_pipeline(
    question: str,
    draft_model: BaseModel,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
    prompt_store: PromptStore,
    verify_model: BaseModel | None = None,
) -> PipelineState:
    """Run the full pipeline for a question. Returns the final state."""
    if verify_model is None:
        verify_model = draft_model

    run_id = store.create_run(question)
    langfuse = get_client()

    # Set trace-level attributes
    with propagate_attributes(
        tags=["qa-pipeline"],
        metadata={"run_id": run_id, "draft_model": draft_model.name()},
    ):
        langfuse.update_current_span(
            input={"question": question},
        )

        app = build_graph(draft_model, verify_model, scholar, store, index, prompt_store)
        result = app.invoke({"question": question, "run_id": run_id})

    # Update run status based on approval node result
    approval = result.get("approval_status", "")
    if result.get("abstain"):
        store.update_run_status(run_id, "abstained")
        status = "abstained"
    elif approval == "awaiting_approval":
        status = "awaiting_approval"  # Already set by approve_node
    elif result.get("verification_passed"):
        store.update_run_status(run_id, "verified")
        status = "verified"
    else:
        store.update_run_status(run_id, "failed_verification")
        status = "failed_verification"

    # Record final output on the trace
    langfuse.update_current_span(
        output={
            "status": status,
            "faithfulness": result.get("faithfulness"),
            "verification_passed": result.get("verification_passed", False),
            "post_text": result.get("post_text", ""),
        },
    )

    # Score the trace with verification metrics
    if result.get("faithfulness") is not None:
        langfuse.score_current_trace(
            name="faithfulness",
            value=result["faithfulness"],
            data_type="NUMERIC",
        )

    langfuse.flush()
    return result
