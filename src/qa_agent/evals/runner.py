"""Standalone evaluation runner.

Loads an evaluation question set, runs each question through the full pipeline
(plan -> retrieve -> draft -> verify), computes metrics, and stores results.

Usage:
    python -m qa_agent.evals.runner                    # Run with mock model
    python -m qa_agent.evals.runner --live             # Run with live Gemini model
    python -m qa_agent.evals.runner --questions path   # Custom question set
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from qa_agent.config import get_settings
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import BaseModel, GeminiModel, MockModel
from qa_agent.nodes.draft import draft_node
from qa_agent.nodes.plan import plan_node
from qa_agent.nodes.retrieve import retrieve_node
from qa_agent.nodes.verify import verify_node
from qa_agent.prompts import PromptStore
from qa_agent.servers.scholar import server as scholar_server

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default evaluation questions
# ---------------------------------------------------------------------------

EVAL_QUESTIONS: list[dict] = [
    {
        "id": "q1",
        "question": "What is gradient descent and how is it used in deep learning?",
        "expected_topics": ["optimization", "loss function", "learning rate", "backpropagation"],
        "min_passages": 3,
    },
    {
        "id": "q2",
        "question": "How do transformers use attention mechanisms?",
        "expected_topics": ["self-attention", "query", "key", "value", "multi-head"],
        "min_passages": 3,
    },
    {
        "id": "q3",
        "question": "What are the differences between supervised and unsupervised learning?",
        "expected_topics": ["labeled data", "classification", "clustering", "regression"],
        "min_passages": 2,
    },
    {
        "id": "q4",
        "question": "Explain the bias-variance tradeoff in machine learning",
        "expected_topics": ["overfitting", "underfitting", "generalization", "model complexity"],
        "min_passages": 2,
    },
    {
        "id": "q5",
        "question": "What is transfer learning and when should it be used?",
        "expected_topics": ["pretrained model", "fine-tuning", "domain adaptation", "feature extraction"],
        "min_passages": 2,
    },
]

# ---------------------------------------------------------------------------
# Question loading
# ---------------------------------------------------------------------------


def load_questions(path: Path | None = None) -> list[dict]:
    """Load questions from a JSON file, or return the built-in defaults.

    The JSON file should contain a top-level list of question dicts, each with
    keys: id, question, expected_topics, min_passages.
    """
    if path is not None:
        logger.info("Loading questions from %s", path)
        with open(path) as f:
            return json.load(f)
    logger.info("Using built-in EVAL_QUESTIONS (%d questions)", len(EVAL_QUESTIONS))
    return EVAL_QUESTIONS


# ---------------------------------------------------------------------------
# Single question evaluation
# ---------------------------------------------------------------------------


def run_single_eval(
    question: dict,
    model: BaseModel,
    store: EvidenceStore,
    index: EvidenceIndex,
    scholar: ReplayableServer,
    prompt_store: PromptStore,
) -> dict:
    """Run a single evaluation question through plan -> retrieve -> draft -> verify.

    Returns a summary dict containing all computed metrics for this question.
    """
    qid = question["id"]
    q_text = question["question"]
    min_passages = question.get("min_passages", 1)

    logger.info("[%s] Running: %s", qid, q_text)

    # Create a run in the store
    run_id = store.create_run(q_text, mode="eval")

    # --- Plan ---
    state: dict = {"question": q_text, "run_id": run_id}
    plan_result = plan_node(state, model, prompt_store)
    state.update(plan_result)
    logger.info("[%s] Search terms: %s", qid, state.get("search_terms"))

    # --- Retrieve ---
    retrieve_result = retrieve_node(state, scholar, store, index)
    state.update(retrieve_result)
    passages = state.get("passages", [])
    logger.info("[%s] Retrieved %d passages", qid, len(passages))

    # --- Draft ---
    draft_result = draft_node(state, model, prompt_store)
    state.update(draft_result)
    draft = state.get("draft", "")
    logger.info("[%s] Draft length: %d chars", qid, len(draft))

    # --- Verify ---
    verify_result = verify_node(state, model, store, prompt_store)
    state.update(verify_result)
    claims = state.get("claims", [])
    faithfulness = state.get("faithfulness", 0.0)
    logger.info("[%s] Claims: %d, Faithfulness: %.2f", qid, len(claims), faithfulness)

    # --- Compute metrics ---
    passage_count = len(passages)
    claim_count = len(claims)

    # Faithfulness: ratio of supported claims to total claims
    supported = sum(1 for c in claims if c.get("verdict") == "supported")
    computed_faithfulness = supported / claim_count if claim_count > 0 else 0.0

    # Has citations: check for citation markers like [abc123]
    has_citations = bool(re.search(r"\[[a-f0-9]+\]", draft))

    # Passage relevance: 1.0 if passage_count >= min_passages, else ratio
    if min_passages > 0:
        passage_relevance = min(1.0, passage_count / min_passages)
    else:
        passage_relevance = 1.0

    metrics = {
        "question_id": qid,
        "run_id": run_id,
        "passage_count": passage_count,
        "claim_count": claim_count,
        "faithfulness": computed_faithfulness,
        "has_citations": has_citations,
        "passage_relevance": passage_relevance,
    }

    # Store each metric in the database
    store.add_eval_result(run_id, qid, "passage_count", float(passage_count))
    store.add_eval_result(run_id, qid, "claim_count", float(claim_count))
    store.add_eval_result(run_id, qid, "faithfulness", computed_faithfulness)
    store.add_eval_result(run_id, qid, "has_citations", 1.0 if has_citations else 0.0)
    store.add_eval_result(run_id, qid, "passage_relevance", passage_relevance)

    logger.info("[%s] Metrics: %s", qid, metrics)
    return metrics


# ---------------------------------------------------------------------------
# Full suite evaluation
# ---------------------------------------------------------------------------


def run_eval_suite(
    questions: list[dict],
    model: BaseModel,
    store: EvidenceStore,
    index: EvidenceIndex,
    scholar: ReplayableServer,
    prompt_store: PromptStore,
) -> dict:
    """Run all evaluation questions and aggregate metrics.

    Returns a dict with:
        - "questions": list of per-question result dicts
        - "summary": aggregated averages across all questions
    """
    per_question_results: list[dict] = []

    for question in questions:
        try:
            result = run_single_eval(
                question=question,
                model=model,
                store=store,
                index=index,
                scholar=scholar,
                prompt_store=prompt_store,
            )
            per_question_results.append(result)
        except Exception:
            logger.exception("Error evaluating question %s", question.get("id", "?"))
            per_question_results.append({
                "question_id": question.get("id", "?"),
                "run_id": "",
                "passage_count": 0,
                "claim_count": 0,
                "faithfulness": 0.0,
                "has_citations": False,
                "passage_relevance": 0.0,
                "error": True,
            })

    # Aggregate summary
    n = len(per_question_results)
    if n == 0:
        summary = {
            "avg_faithfulness": 0.0,
            "avg_passage_count": 0.0,
            "avg_claim_count": 0.0,
            "avg_passage_relevance": 0.0,
            "citations_ratio": 0.0,
            "total_questions": 0,
        }
    else:
        summary = {
            "avg_faithfulness": sum(r["faithfulness"] for r in per_question_results) / n,
            "avg_passage_count": sum(r["passage_count"] for r in per_question_results) / n,
            "avg_claim_count": sum(r["claim_count"] for r in per_question_results) / n,
            "avg_passage_relevance": sum(r["passage_relevance"] for r in per_question_results) / n,
            "citations_ratio": sum(1 for r in per_question_results if r.get("has_citations")) / n,
            "total_questions": n,
        }

    return {"questions": per_question_results, "summary": summary}


# ---------------------------------------------------------------------------
# CLI pretty-printing
# ---------------------------------------------------------------------------


def _print_results(suite_result: dict) -> None:
    """Print the evaluation results as a formatted table."""
    questions = suite_result["questions"]
    summary = suite_result["summary"]

    # Per-question table
    header = f"{'ID':<6} {'Passages':>8} {'Claims':>7} {'Faith':>7} {'Cites':>6} {'P.Rel':>7}"
    sep = "-" * len(header)

    print("\n" + sep)
    print("EVALUATION RESULTS")
    print(sep)
    print(header)
    print(sep)

    for r in questions:
        cites = "yes" if r.get("has_citations") else "no"
        err = " ERROR" if r.get("error") else ""
        print(
            f"{r['question_id']:<6} "
            f"{r['passage_count']:>8} "
            f"{r['claim_count']:>7} "
            f"{r['faithfulness']:>7.3f} "
            f"{cites:>6} "
            f"{r['passage_relevance']:>7.3f}"
            f"{err}"
        )

    print(sep)

    # Summary
    print("\nSUMMARY")
    print(sep)
    print(f"  Total questions:       {summary['total_questions']}")
    print(f"  Avg faithfulness:      {summary['avg_faithfulness']:.4f}")
    print(f"  Avg passage count:     {summary['avg_passage_count']:.2f}")
    print(f"  Avg claim count:       {summary['avg_claim_count']:.2f}")
    print(f"  Avg passage relevance: {summary['avg_passage_relevance']:.4f}")
    print(f"  Citations ratio:       {summary['citations_ratio']:.4f}")
    print(sep)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the QA agent evaluation suite",
        prog="python -m qa_agent.evals.runner",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Use live Gemini model instead of MockModel",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Path to a JSON file with custom evaluation questions",
    )
    parser.add_argument(
        "--mode",
        choices=["live", "record", "replay"],
        default="replay",
        help="Scholar server mode: live, record, or replay (default: replay)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load questions
    questions = load_questions(args.questions)

    # Set up model
    if args.live:
        model: BaseModel = GeminiModel()
        logger.info("Using live Gemini model: %s", model.name())
    else:
        model = MockModel("eval-mock")
        logger.info("Using MockModel for evaluation")

    # Set up infrastructure
    settings = get_settings()
    store = EvidenceStore()
    index = EvidenceIndex()
    prompt_store = PromptStore()
    scholar = ReplayableServer(scholar_server, mode=args.mode)

    logger.info("Scholar mode: %s", args.mode)
    logger.info("Running %d evaluation questions...", len(questions))

    # Run the suite
    suite_result = run_eval_suite(
        questions=questions,
        model=model,
        store=store,
        index=index,
        scholar=scholar,
        prompt_store=prompt_store,
    )

    # Print results
    _print_results(suite_result)

    # Clean up
    store.close()
    prompt_store.close()
