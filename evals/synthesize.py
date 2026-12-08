"""Candidate eval questions from the library (DeepEval Synthesizer).

Usage:
    uv run python evals/synthesize.py [--contexts 5] [--chunks-per-context 2]
                                      [--generator gemini] [--critic groq]
                                      [--dry-run] [--db PATH] [--out evals/candidates.jsonl]

Reads library chunks read-only from the store, generates one question and
its expected answer per context with free models (Gemini flash-lite writes,
Groq GPT-OSS critiques, by default; haiku is allowed only when named), and
appends them to evals/candidates.jsonl with status "candidate". It never
writes evals/questions.jsonl: read the candidates and copy the good ones
into questions.jsonl by hand.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qa_agent.config import get_settings  # noqa: E402
from qa_agent.evals import judges as J  # noqa: E402
from qa_agent.evals import runner  # noqa: E402
from qa_agent.evals import synth as S  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "evals" / "candidates.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Synthesize candidate eval questions from the library")
    p.add_argument("--contexts", type=int, default=5)
    p.add_argument("--chunks-per-context", type=int, default=2)
    p.add_argument("--per-context", type=int, default=1, help="questions per context")
    p.add_argument("--generator", choices=J.JUDGE_KEYS, default=J.GEMINI)
    p.add_argument("--critic", choices=J.JUDGE_KEYS, default=J.GROQ)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-calls", type=int, default=60, help="cap per model for this run")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--db", type=Path, default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, generator=None, critic=None) -> dict:
    """``generator`` / ``critic`` (DeepEvalBaseLLMs) replace the named judges (tests)."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR)
    os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")
    J.prepare_deepeval_env()
    if Path(args.out).resolve() == runner.QUESTIONS_FILE.resolve():
        raise SystemExit("--out may not be questions.jsonl: candidates are approved by hand")
    gen_spec = critic_spec = None
    if generator is None or critic is None:
        gen_spec = J.judge_spec(args.generator)
        if gen_spec is None:
            raise SystemExit(f"--generator {args.generator}: no model configured")
        critic_spec = J.judge_spec(args.critic, {gen_spec.family})
        if critic_spec is None:
            raise SystemExit(f"--critic {args.critic} has no model outside the generator's family "
                             f"({gen_spec.family}): a model does not critique its own family")
    db = args.db or get_settings().db_path
    contexts = S.load_contexts(db, n_contexts=args.contexts, chunks_per_context=args.chunks_per_context,
                               seed=args.seed)
    print(f"Store (read-only): {db}")
    print(f"Contexts: {len(contexts)} from {len({c.resource_id for c in contexts})} resource(s)")
    if args.dry_run:
        for c in contexts:
            print(f"- {c.resource_name}: chunks {', '.join(c.chunk_ids)}")
        print(f"Estimated model calls: about {S.estimate_calls(len(contexts), args.per_context)} "
              f"({args.generator} writes, {args.critic} critiques); Claude: "
              f"{'yes' if J.HAIKU in (args.generator, args.critic) else 'none'}")
        return {"contexts": len(contexts)}
    if not contexts:
        raise SystemExit("No library chunks to synthesize from.")
    budget = J.JudgeBudget(max_calls={k: args.max_calls for k in J.JUDGE_KEYS})
    labels = {"generator": getattr(generator, "get_model_name", lambda: "")() if generator else "",
              "critic": ""}
    if generator is None:
        generator = J.make_judge(gen_spec, budget=budget)
        labels["generator"] = gen_spec.label
    if critic is None:
        critic = J.make_judge(critic_spec, budget=budget, forbidden_families={gen_spec.family})
        labels["critic"] = critic_spec.label
    goldens = S.generate(contexts, S.make_synthesizer(generator, critic), per_context=args.per_context)
    existing = runner.load_questions() if runner.QUESTIONS_FILE.exists() else []
    rows = S.candidate_rows(goldens, contexts, generator=labels["generator"],
                            existing=existing + S.read_jsonl(args.out))
    written = S.append_candidates(rows, args.out, questions_file=runner.QUESTIONS_FILE)
    print(f"Goldens: {len(goldens)}; new candidates written: {written} -> {args.out}")
    if budget.calls:
        print("Calls: " + ", ".join(f"{k} {v}" for k, v in sorted(budget.calls.items())))
    for key, why in budget.exhausted.items():
        print(f"Stopped {key}: {why}")
    return {"goldens": len(goldens), "written": written, "rows": rows}


if __name__ == "__main__":
    main()
