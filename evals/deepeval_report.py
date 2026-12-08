"""DeepEval report on stored answers, judged by other model families.

Usage:
    uv run python evals/deepeval_report.py [--last N | --eval-run-id ID | --run-ids ID ...]
                                           [--dry-run] [--no-claude] [--judges gemini,groq,...]
                                           [--metrics faithfulness,...] [--no-reason]
                                           [--max-calls gemini=200 ...] [--claude-max-usd 0.50]
                                           [--openrouter-keep 10] [--db PATH] [--out-dir DIR]

Reads the store read-only (sqlite mode=ro): no pipeline call, no write to
the store. The only files under data/ a judge call updates are the shared
quota ledgers it must count against (the Claude spend ledger behind the $3
cap, the OpenRouter daily count, the Gemini cooldown file). A run whose
writer model is unknown is not judged. Each answered run becomes one DeepEval test case (question, final
answer, cited passages as retrieval_context, every retrieved passage as
context, an expected answer from evals/questions.jsonl when it has one).

Judges (src/qa_agent/evals/judges.py): a Claude-written answer is judged by
Gemini flash-lite and OpenRouter's Nemotron (or Groq's GPT-OSS); an answer
written by a free model by Claude Haiku (on the $3 daily ledger, stopping at
--claude-max-usd and never eating the app's run reserve) plus a free judge of
another family. --no-claude uses two free judges. A judge that reaches its
call cap or a free quota stops; the others carry on.

--dry-run prints the judges each run would get, the calls per judge and the
estimated Claude cost, and calls nothing.

Writes evals/reports/deepeval-<UTC time>.json and .md (git-ignored); the
Evaluations page shows the newest one in owner mode.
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
from qa_agent.evals import judge_report as R  # noqa: E402
from qa_agent.evals import judges as J  # noqa: E402
from qa_agent.evals import runner  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "evals" / "reports"


def _csv(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out.extend(x.strip() for x in v.split(",") if x.strip())
    return out


def _max_calls(items: list[str]) -> dict[str, int]:
    caps = dict(J.DEFAULT_MAX_CALLS)
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--max-calls expects judge=N, got {item!r}")
        key, n = item.split("=", 1)
        if key.strip() not in J.JUDGE_KEYS:
            raise SystemExit(f"--max-calls: unknown judge {key!r} (one of {', '.join(J.JUDGE_KEYS)})")
        caps[key.strip()] = int(n)
    return caps


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DeepEval report on stored runs, cross-family judges")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--last", type=int, default=None, metavar="N",
                     help="the newest N answered runs (default 10)")
    sel.add_argument("--eval-run-id", default=None, help="every run of one eval run")
    sel.add_argument("--run-ids", nargs="+", default=None, metavar="ID", help="these runs")
    p.add_argument("--dry-run", action="store_true", help="plan only: judges, calls, Claude cost")
    p.add_argument("--no-claude", action="store_true", help="free judges only")
    p.add_argument("--judges", action="append", default=None,
                   help="limit to these judges (comma list of gemini, groq, openrouter, haiku)")
    p.add_argument("--metrics", action="append", default=None,
                   help=f"limit to these metrics ({', '.join(R.METRIC_ORDER)})")
    p.add_argument("--no-reason", action="store_true", help="skip the reason calls (fewer calls)")
    p.add_argument("--max-calls", action="append", default=[], metavar="JUDGE=N",
                   help="call cap per judge for this run (repeatable)")
    p.add_argument("--claude-max-usd", type=float, default=J.DEFAULT_CLAUDE_MAX_USD)
    p.add_argument("--openrouter-keep", type=int, default=J.DEFAULT_OPENROUTER_KEEP,
                   help="OpenRouter requests left for the app today")
    p.add_argument("--max-passage-chars", type=int, default=R.DEFAULT_MAX_PASSAGE_CHARS)
    p.add_argument("--max-context", type=int, default=R.DEFAULT_MAX_CONTEXT)
    p.add_argument("--db", type=Path, default=None, help="store database (default: the settings')")
    p.add_argument("--questions", type=Path, default=runner.QUESTIONS_FILE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--trace", action="store_true", help="send judge calls to Langfuse")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)-8s %(name)s: %(message)s")
    if not args.trace:
        os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")
    J.prepare_deepeval_env()
    metrics = _csv(args.metrics) or list(R.METRIC_ORDER)
    unknown = [m for m in metrics if m not in R.METRICS]
    if unknown:
        raise SystemExit(f"unknown metric(s): {', '.join(unknown)}")
    db = args.db or get_settings().db_path
    questions = runner.load_questions(args.questions) if args.questions.exists() else []
    conn = R.open_readonly(db)
    try:
        run_ids = R.select_run_ids(conn, eval_run_id=args.eval_run_id, run_ids=args.run_ids,
                                   last=args.last)
        cases, skipped = R.load_cases(conn, run_ids, questions,
                                      max_passage_chars=args.max_passage_chars,
                                      max_context=args.max_context)
    finally:
        conn.close()
    available = J.available_judges(allow_claude=not args.no_claude)
    wanted = _csv(args.judges)
    if wanted:
        available &= set(wanted)
    selection = (f"eval run {args.eval_run_id}" if args.eval_run_id
                 else f"runs {', '.join(args.run_ids)}" if args.run_ids
                 else f"last {args.last or 10} answered runs")
    print(f"Store (read-only): {db}")
    print(f"Selection: {selection}: {len(cases)} to judge, {len(skipped)} skipped")
    print(f"Judges available: {', '.join(sorted(available)) or 'none'}")
    if args.dry_run:
        plan = R.plan_report(cases, available, allow_claude=not args.no_claude, metrics=metrics,
                             include_reason=not args.no_reason, max_calls=_max_calls(args.max_calls))
        print(R.format_plan(plan, skipped))
        return {"plan": plan, "skipped_runs": skipped}
    if not available:
        raise SystemExit("No judge available: set GOOGLE_AI_KEY, GROQ_API_KEY or OPENROUTER_API_KEY.")
    budget = J.JudgeBudget(max_calls=_max_calls(args.max_calls), claude_max_usd=args.claude_max_usd,
                           openrouter_keep=args.openrouter_keep)

    def progress(i: int, n: int, case: R.JudgeCase) -> None:
        print(f"[{i + 1}/{n}] {case.run_id} ({'/'.join(case.writer_families)}): {case.question[:70]}")

    report = R.run_report(cases, judge_factory=R.default_judge_factory(budget), available=available,
                          budget=budget, allow_claude=not args.no_claude, metrics=metrics,
                          include_reason=not args.no_reason, progress=progress)
    report["selection"] = selection
    report["db"] = Path(db).name
    report["skipped_runs"] = skipped
    jpath, mpath = R.write_report(report, args.out_dir)
    print(f"Judge calls: {', '.join(f'{k} {v}' for k, v in sorted(budget.calls.items())) or 'none'}")
    for key, why in budget.exhausted.items():
        print(f"Stopped {key}: {why}")
    print(f"Claude judge cost: ${budget.claude_usd:.4f}")
    print(f"Disagreements to read: {len(report['disagreements'])}")
    print(f"Report: {jpath}\n        {mpath}")
    return report


if __name__ == "__main__":
    main()
