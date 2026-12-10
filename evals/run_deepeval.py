"""DeepEval evaluation runner for the QA agent pipeline.

Supports running the QA agent with Ollama, cloud models (Gemini/Groq), or
MockModel, and scoring outputs with DeepEval metrics using either a local
Ollama judge or Google Gemini.

Usage:
    uv run python evals/run_deepeval.py --limit 3
    uv run python evals/run_deepeval.py --agent-provider ollama --judge-provider ollama --ollama-model qwen2.5:7b
    uv run python evals/run_deepeval.py --agent-provider ollama --judge-provider gemini --limit 5
    uv run python evals/run_deepeval.py --agent-provider mock --mode replay --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Disable DeepEval telemetry and dummy-satisfy local judge check before import
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("LOCAL_MODEL_API_KEY", "ollama")

# Add src/ to path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qa_agent.config import get_settings  # noqa: E402, F401 - loads .env
from qa_agent.evidence.index import EvidenceIndex  # noqa: E402
from qa_agent.evidence.store import EvidenceStore  # noqa: E402
from qa_agent.graph import run_pipeline  # noqa: E402
from qa_agent.harness.replay import ReplayableServer  # noqa: E402
from qa_agent.models import (  # noqa: E402
    BaseModel,
    GeminiModel as AgentGeminiModel,
    GroqModel as AgentGroqModel,
    MockModel,
    OllamaModel as AgentOllamaModel,
)
from qa_agent.prompts import PromptStore  # noqa: E402
from qa_agent.servers.scholar import server as scholar_server  # noqa: E402

QUESTIONS_FILE = PROJECT_ROOT / "evals" / "questions.jsonl"


def load_questions(
    types: list[str] | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Load questions from questions.jsonl, optionally filtered by type and limited."""
    allowed = set(types) if types else None
    questions: list[dict[str, Any]] = []
    with open(QUESTIONS_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if allowed and item.get("type") not in allowed:
                continue
            questions.append(item)
            if limit > 0 and len(questions) >= limit:
                break
    return questions


def build_agent_models(
    agent_provider: str,
    ollama_model: str,
    ollama_url: str,
) -> tuple[BaseModel, BaseModel]:
    """Create (draft_model, verify_model) for the QA pipeline."""
    provider = agent_provider.lower()
    if provider == "ollama":
        return (
            AgentOllamaModel(model_name=ollama_model, base_url=ollama_url),
            AgentOllamaModel(model_name=ollama_model, base_url=ollama_url),
        )
    if provider == "cloud":
        return AgentGeminiModel(), AgentGroqModel()
    if provider == "mock":
        return MockModel("eval-draft"), MockModel("eval-verify")
    raise ValueError(f"Unsupported agent provider: {agent_provider!r}")


def build_judge_model(
    judge_provider: str,
    ollama_model: str,
    ollama_url: str,
    gemini_model: str,
):
    """Create a DeepEval judge model backed by Ollama or Google Gemini."""
    provider = judge_provider.lower()
    if provider == "ollama":
        from deepeval.models import OllamaModel as DeepEvalOllamaModel

        clean_url = ollama_url.rstrip("/")
        if clean_url.endswith("/v1"):
            clean_url = clean_url[:-3]
        return DeepEvalOllamaModel(
            model=ollama_model,
            base_url=clean_url,
            temperature=0.0,
            generation_kwargs={"num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "16384"))},
        )
    if provider == "gemini":
        from deepeval.models import GeminiModel as DeepEvalGeminiModel

        api_key = os.getenv("GOOGLE_AI_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_AI_KEY (or GOOGLE_API_KEY) is required for Gemini judge")
        return DeepEvalGeminiModel(
            model=gemini_model,
            api_key=api_key,
            temperature=0.0,
        )
    raise ValueError(f"Unsupported judge provider: {judge_provider!r}")


def build_test_case(
    question_item: dict[str, Any],
    pipeline_result: dict[str, Any],
    max_context_passages: int = 10,
):
    """Convert a QA pipeline run result into a DeepEval LLMTestCase."""
    from deepeval.test_case import LLMTestCase

    # Match the top-ranked passages seen by draft_node (plus any cited IDs)
    passages = [
        p
        for p in pipeline_result.get("passages", [])
        if isinstance(p, dict) and (p.get("text") or "").strip()
    ]
    cited_ids = set(pipeline_result.get("cited_passage_ids", []))
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in passages[:max_context_passages]:
        selected.append(p)
        if p.get("id"):
            seen_ids.add(p["id"])
    for p in passages[max_context_passages:]:
        if p.get("id") in cited_ids and p.get("id") not in seen_ids:
            selected.append(p)
            seen_ids.add(p["id"])

    retrieval_context = [p["text"].strip() for p in selected]
    actual_output = pipeline_result.get("draft", "") or ""

    return LLMTestCase(
        input=question_item["question"],
        actual_output=actual_output,
        retrieval_context=retrieval_context,
        metadata={
            "id": question_item.get("id"),
            "type": question_item.get("type"),
            "abstain": pipeline_result.get("abstain", False),
            "verification_passed": pipeline_result.get("verification_passed", False),
            "pipeline_faithfulness": pipeline_result.get("faithfulness", 0.0),
        },
    )


def run_deepeval(
    mode: str = "record",
    agent_provider: str = "ollama",
    judge_provider: str = "ollama",
    ollama_model: str = "qwen2.5:7b",
    ollama_url: str = "http://localhost:11434",
    gemini_judge_model: str = "gemini-2.5-flash",
    types: list[str] | None = None,
    limit: int = 5,
    max_concurrent: int = 1,
    dry_run: bool = False,
):
    """Run the QA pipeline on eval questions and evaluate with DeepEval."""
    if types is None:
        types = ["single_paper", "multi_source"]

    questions = load_questions(types=types, limit=limit)
    print(f"Loaded {len(questions)} questions (types={types}, mode={mode})")
    print(f"Agent provider: {agent_provider} | Judge provider: {judge_provider}")

    store = EvidenceStore()
    index = EvidenceIndex()
    prompt_store = PromptStore()
    scholar = ReplayableServer(scholar_server, mode=mode)
    draft_model, verify_model = build_agent_models(agent_provider, ollama_model, ollama_url)

    test_cases = []
    skipped_empty_context = 0

    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] Running pipeline for {q['id']}: {q['question']}")
        result = run_pipeline(
            question=q["question"],
            draft_model=draft_model,
            scholar=scholar,
            store=store,
            index=index,
            prompt_store=prompt_store,
            verify_model=verify_model,
        )
        tc = build_test_case(q, result)
        print(
            f"  -> passages={len(tc.retrieval_context or [])}, "
            f"abstain={result.get('abstain')}, "
            f"pipeline_faith={result.get('faithfulness', 0.0):.2f}"
        )
        if not tc.retrieval_context:
            skipped_empty_context += 1
            print("  -> Skipping DeepEval RAG metrics (no retrieval_context returned)")
            continue
        test_cases.append(tc)

    if dry_run:
        print(f"\nDry run complete: prepared {len(test_cases)} test cases (skipped {skipped_empty_context}).")
        return None

    if not test_cases:
        print("\nNo test cases with retrieval_context available to score.")
        return None

    from deepeval import evaluate
    from deepeval.evaluate import AsyncConfig
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )

    judge = build_judge_model(
        judge_provider=judge_provider,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
        gemini_model=gemini_judge_model,
    )

    metrics = [
        FaithfulnessMetric(threshold=0.8, model=judge, include_reason=True),
        AnswerRelevancyMetric(threshold=0.7, model=judge, include_reason=True),
        ContextualRelevancyMetric(threshold=0.7, model=judge, include_reason=True),
    ]

    async_config = AsyncConfig(
        run_async=max_concurrent > 1,
        max_concurrent=max_concurrent,
    )

    return evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=async_config,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate QA agent with DeepEval")
    parser.add_argument("--mode", choices=["replay", "record", "live"], default="record")
    parser.add_argument("--agent-provider", choices=["ollama", "cloud", "mock"], default="ollama")
    parser.add_argument("--judge-provider", choices=["ollama", "gemini"], default="ollama")
    parser.add_argument(
        "--ollama-model",
        default=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        help="Ollama model name for agent/judge (default: OLLAMA_MODEL or qwen2.5:7b)",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--gemini-judge-model",
        default=os.getenv("DEEPEVAL_GEMINI_MODEL", "gemini-2.5-flash"),
        help="Gemini model name when --judge-provider=gemini",
    )
    parser.add_argument(
        "--types",
        default="single_paper,multi_source",
        help="Comma-separated question types from evals/questions.jsonl",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max number of questions to run (0 for all matching)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=1,
        help="Max concurrent DeepEval judge evaluations (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline and build LLMTestCases without calling the DeepEval judge",
    )
    args = parser.parse_args()

    types = [t.strip() for t in args.types.split(",") if t.strip()]
    run_deepeval(
        mode=args.mode,
        agent_provider=args.agent_provider,
        judge_provider=args.judge_provider,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        gemini_judge_model=args.gemini_judge_model,
        types=types,
        limit=args.limit,
        max_concurrent=args.max_concurrent,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
