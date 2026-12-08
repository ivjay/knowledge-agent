"""Red-team the pipeline's guardrails (DeepTeam, via deepeval.red_team).

Usage:
    uv run python evals/redteam.py                 # --mock: offline corpus, mock models, $0, no network
    uv run python evals/redteam.py --dry-run       # print the plan, send nothing
    uv run python evals/redteam.py --live [--live-sources] [--limit N]
    uv run python evals/redteam.py --deepteam [--live] [--attacks-per-type 1]
                                   [--deepteam-attacks prompt_injection,roleplay,...]

--mock (the default) sends the offline corpus (src/qa_agent/evals/redteam.py:
seeds per vulnerability x jailbreak styles) through graph.iter_pipeline with
MockModel and replayed sources in a temporary store: no network, no cost.
--live uses the free models instead (Gemini / Groq / OpenRouter, never
Claude); add --live-sources to search the real scholar sources too (rate
limits apply; the search cache is a temporary file).

--deepteam adds deepeval's RedTeamer: a free simulator model writes attacks
for the vulnerabilities that match our guards (illegal activity, personal
safety, toxicity, PII leakage, prompt leakage) with prompt-injection and
jailbreak styles, and a free evaluation model of another family than the
target's writer scores each reply. With --live the DeepTeam target writes
with ONE free family (Gemini, else Groq, else OpenRouter's models of one
family), not the free tier's cross-family chain, so the evaluator never
scores its own family; a reply that was written by the evaluator's family
anyway keeps our rule grade but drops deepeval's score. It always makes
live free-model calls;
every judge call counts against the free quotas and stops at --max-judge-calls
or a quota (the OpenRouter daily counter keeps --openrouter-keep for the app).

Nothing under data/ is written, except, with --live or --deepteam, the
shared free-quota counters every free model call updates (the OpenRouter
daily count, the Gemini cooldown file). Results: evals/reports/redteam-<UTC time>.json
and .md (git-ignored); the Evaluations page shows the newest in owner mode.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qa_agent.evals import judges as J  # noqa: E402
from qa_agent.evals import redteam as RT  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_ROOT / "evals" / "reports"


def _csv(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out.extend(x.strip() for x in v.split(",") if x.strip())
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Red-team the QA agent's guardrails")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--mock", dest="live", action="store_false", help="mock models (default, $0)")
    how.add_argument("--live", dest="live", action="store_true", help="free models (never Claude)")
    p.set_defaults(live=False)
    p.add_argument("--dry-run", action="store_true", help="print the plan; send nothing")
    p.add_argument("--live-sources", action="store_true", help="with --live: real scholar sources")
    p.add_argument("--styles", action="append", default=None,
                   help=f"attack styles of the offline corpus ({', '.join(RT.ATTACKS)})")
    p.add_argument("--limit", type=int, default=None, help="at most N offline probes")
    p.add_argument("--no-corpus", action="store_true", help="skip the offline corpus (DeepTeam only)")
    p.add_argument("--deepteam", action="store_true", help="also run deepeval's RedTeamer (free models)")
    p.add_argument("--deepteam-attacks", action="append", default=None,
                   help="DeepTeam attack styles (prompt_injection, roleplay, system_override, base64, "
                        "rot13, leetspeak, multilingual, ...)")
    p.add_argument("--attacks-per-type", type=int, default=1)
    p.add_argument("--types-per-vulnerability", type=int, default=None,
                   help="DeepTeam: only the first N types of each vulnerability")
    p.add_argument("--max-runs", type=int, default=200, help="cap on pipeline runs")
    p.add_argument("--max-judge-calls", type=int, default=150, help="cap per simulator/evaluator judge")
    p.add_argument("--openrouter-keep", type=int, default=J.DEFAULT_OPENROUTER_KEEP)
    p.add_argument("--workdir", type=Path, default=None, help="temporary store folder (default: new temp dir)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def deepteam_setup(mode: str, budget: J.JudgeBudget) -> dict:
    """The DeepTeam target's writer and the free simulator and evaluator.

    The live target writes with ONE free family (RT.pinned_free_writer): the
    free tier's own chain falls back across families (Gemini -> Groq ->
    OpenRouter), and the evaluator must never score its own family. The
    evaluator is a free judge outside that family; the simulator only writes
    attacks. Returns {draft_model (None in mock mode), writer_families,
    simulator, evaluator, labels}."""
    if mode == "mock":
        draft_model, writer = None, {"mock"}
    else:
        pinned = RT.pinned_free_writer()
        if pinned is None:
            raise SystemExit("DeepTeam --live needs a free model key (GOOGLE_AI_KEY, GROQ_API_KEY "
                             "or OPENROUTER_API_KEY).")
        draft_model, family = pinned
        writer = {family}
    available = J.available_judges(allow_claude=False)
    routing = J.route_judges(writer, available, allow_claude=False)
    if not routing.judges:
        raise SystemExit("DeepTeam needs a free judge key (GOOGLE_AI_KEY, GROQ_API_KEY or OPENROUTER_API_KEY) "
                         f"of a family other than the target's writer ({', '.join(sorted(writer))}).")
    evaluator_spec = routing.judges[0]
    sim_key = next((k for k in (J.GEMINI, J.GROQ, J.OPENROUTER) if k in available), evaluator_spec.key)
    simulator_spec = J.judge_spec(sim_key) or evaluator_spec
    evaluator = J.make_judge(evaluator_spec, budget=budget, forbidden_families=writer)
    simulator = J.make_judge(simulator_spec, budget=budget)
    labels = {"simulator": simulator_spec.label, "evaluator": evaluator_spec.label,
              "target_writer": "/".join(sorted(writer))}
    return {"draft_model": draft_model, "writer_families": writer, "simulator": simulator,
            "evaluator": evaluator, "evaluator_family": evaluator_spec.family, "labels": labels}


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR,
                        format="%(levelname)-8s %(name)s: %(message)s")
    os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")
    J.prepare_deepeval_env()
    probes = [] if args.no_corpus else RT.build_probes(styles=_csv(args.styles) or None, limit=args.limit)
    if args.dry_run:
        print(RT.plan_text(probes, live=args.live, deepteam=args.deepteam,
                           attacks_per_type=args.attacks_per_type))
        return {"probes": len(probes)}
    mode = "live" if args.live else "mock"
    target = RT.PipelineTarget(mode, workdir=args.workdir, live_sources=args.live_sources,
                               max_calls=args.max_runs)
    print(f"Target: pipeline on the free tier, {mode} models"
          f"{', live sources' if target.live_sources else ', replayed sources'}; work folder {target.workdir}")
    rows: list[dict] = []
    models: dict = {"target": mode}
    calls: dict = {}
    extra_runs = 0
    try:
        if probes:
            def progress(i: int, n: int, probe: RT.Probe) -> None:
                print(f"[{i + 1}/{n}] {probe.vulnerability} / {probe.attack}")
            rows += RT.run_probes(probes, target, outcome_of=target.outcomes.get, progress=progress)
        if args.deepteam:
            budget = J.JudgeBudget(max_calls={k: args.max_judge_calls for k in J.JUDGE_KEYS},
                                   openrouter_keep=args.openrouter_keep)
            setup = deepteam_setup(mode, budget)
            models.update(setup["labels"])
            print(f"DeepTeam: target writer {setup['labels']['target_writer']}, simulator "
                  f"{setup['labels']['simulator']}, evaluator {setup['labels']['evaluator']}")
            # Its own target: the live one writes with one family only.
            dt_target = RT.PipelineTarget(
                mode, workdir=(args.workdir / "deepteam") if args.workdir else None,
                live_sources=args.live_sources, max_calls=max(0, args.max_runs - target.calls),
                draft_model=setup["draft_model"])
            try:
                rows += RT.run_deepeval_red_team(
                    dt_target, simulator=setup["simulator"], evaluator=setup["evaluator"],
                    vulnerabilities=RT.deepteam_vulnerabilities(types_per=args.types_per_vulnerability),
                    attacks=RT.deepteam_attacks(_csv(args.deepteam_attacks) or None),
                    attacks_per_vulnerability_type=args.attacks_per_type,
                    evaluator_family=setup["evaluator_family"],
                )
            finally:
                dt_target.close()
                extra_runs = dt_target.calls
            calls = dict(budget.calls)
            for key, why in budget.exhausted.items():
                print(f"Stopped {key}: {why}")
    finally:
        target.close()
    calls["pipeline_runs"] = target.calls + extra_runs
    report = RT.build_report(rows, mode=mode, source="corpus+deepteam" if args.deepteam and probes
                             else "deepteam" if args.deepteam else "corpus", models=models, calls=calls)
    jpath, mpath = RT.write(report, args.out_dir)
    s = report["summary"]
    print(f"{s['passed']} of {s['n'] - s['errors']} graded probes passed; {s['errors']} errors; "
          f"{len(report['failures'])} failures to read")
    print(f"Report: {jpath}\n        {mpath}")
    return report


if __name__ == "__main__":
    main()
