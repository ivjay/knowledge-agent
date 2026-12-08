"""Record the source cassettes the replay eval needs (and check for gaps).

Usage:
    uv run python evals/record_cassettes.py --check [--questions N] [--ids q01,q02 ...]
    uv run python evals/record_cassettes.py [--questions N] [--ids q01,q02 ...]

--check reports, per question, the tool calls that have no cassette. It
makes no network request: it runs the real plan and retrieve nodes with
MockModel against a replaying server wrapped in a call counter (httpx
blocked, throwaway store, empty index). Exit 0 when nothing is missing,
1 otherwise.

Without --check the script is the eval suite (evals/run_eval.py) in
record_missing mode with mock models, run isolated: every question runs
through the full pipeline on a snapshot of the store and its chroma index
(run_eval isolated=True: copied into a new folder under SNAPSHOT_ROOT, the
system temp folder by default, and printed), never on data/qa_agent.db and
data/chroma themselves, which the console keeps open (a second process
writing data/chroma corrupted it on 2026-12-06). A call with a cassette is
served from it and only a missing call goes to the source and is saved;
cassettes go to the eval cassette folder as usual. Re-running records only what is still missing (a
failed call is never saved, so it is retried next time). Before it starts:
- it runs the offline check and prints what is missing per tool;
- pre-flight: it reads data/openalex_budget.json (never writes it) and
  refuses to start (exit 2) when today's remaining OpenAlex search budget
  is below the number of missing search_papers cassettes; it prints the
  estimate and a lower bound of the time the source limits impose;
- it refuses (exit 3) when the kill switch is on, since halted runs make
  no calls.
Afterwards it checks again and exits 0 when nothing is missing, 1 when
some calls failed (run it again later).

Cassettes live in tests/replay/cassettes/eval (harness.record
.eval_cassette_dir()), apart from the unit-test fixtures in
tests/replay/cassettes, some of which rely on a call having no cassette.
RETRIEVE_SOURCE_TIMEOUT defaults to 30 s while recording (a cut-off call is
not saved) and RETRIEVE_MAX_QUEUE_WAIT to 900 s, so a call waits for its
rate-limit slot instead of being skipped (CORE allows about 10 requests per
10 minutes without CORE_API_KEY; the pre-flight prints the wait). While
CORE's shared cooldown (data/core_cooldown.json, after a 429) lasts, CORE
calls are skipped and stay missing: run again after it ends. A source's
remaining terms are skipped after its first timeout or 429, so those stay
missing too. SOURCES_DISABLED is honoured, as in the replay eval:
switched-off sources are neither called nor recorded.

Determinism. A cassette key is the tool name plus the sha256 of the
sorted-key JSON of its arguments, {"query", "max_results"}. With MockModel
those depend only on the question: the plan's search term is the first six
words, its background terms come from the question's words, max_results are
constants in nodes/retrieve.py, MAX_TERMS caps the terms per source (arXiv
and CORE the first term, Semantic Scholar and Europe PMC the first two),
terms are deduplicated in order (lists, no sets). No date, run id, eval run id or
limit from the environment enters the arguments, so record and replay make
the same calls. What can change them is configuration, held equal by
running both through the same code path: SOURCES_DISABLED (which sources
are called), the active plan prompt (MockModel picks its handler from the
system prompt's keywords; QA_AGENT_PROMPT_SOURCE=local keeps it the local
one) and the planner/retrieve code itself, which
tests/unit/test_cassettes.py pins with a golden call list.

Network touchpoints on the eval path with MockModel, and how each is handled
in replay (no network) / record_missing:
- plan, draft, verify (claim split, support check, relevance), compose's
  post check: MockModel, no network. compose.post_check_model only swaps a
  GroqModel. Gemini and Groq are reached only with run_eval.py --no-mock;
  this script always uses MockModel.
- retrieve, scholar MCP tools search_papers (OpenAlex), search_semantic_scholar,
  search_arxiv, search_europe_pmc, search_core, search_wikipedia (its
  page-summary sub-requests happen inside the tool and land in the same
  cassette): through ReplayableServer. Replay serves cassettes; a missing
  one is a tool error plus retrieval_stats["retrieval_note"].
  record_missing calls only the missing ones (rate limiters and the
  OpenAlex budget apply inside the tools).
- retrieve, library leg and ranking: local Chroma (data/chroma) and SQLite;
  all-MiniLM-L6-v2 runs on onnxruntime (qa_agent.evidence.embed) from
  chromadb's model folder (or QA_EMBED_CACHE_DIR); the files must already
  be there for an offline replay. Replay also sets HF_HUB_OFFLINE=1 and
  TRANSFORMERS_OFFLINE=1; record_missing leaves the hub reachable.
  Chroma product telemetry: ANONYMIZED_TELEMETRY=False.
- verify_doi / get_paper (Crossref, DataCite, OpenAlex/S2 lookups): no node
  calls them on the eval path; the runner only reads state["doi_checks"],
  which no node sets, so DOI validity is n/a. Nothing to record.
- factcheck server (Google Fact Check): verify_node consults it only when
  state["factcheck_server"] is set; the graph never sets it (PipelineState
  does not declare it). Off.
- Langfuse: span export (@observe, scores, flush) is switched off with
  LANGFUSE_TRACING_ENABLED=false; prompt fetch with
  QA_AGENT_PROMPT_SOURCE=local. Both set unless already set.
- Publisher: never called by the pipeline or the eval.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EVALS_DIR))

import run_eval as eval_cli  # noqa: E402

from qa_agent.config import get_settings  # noqa: E402
from qa_agent.evals import runner  # noqa: E402
from qa_agent.evals.cassettes import (  # noqa: E402
    OPENALEX_SEARCH_TOOL,
    apply_eval_env,
    check_questions,
    estimated_seconds,
    format_check_report,
    missing_by_tool,
    openalex_budget,
)
from qa_agent.harness.record import eval_cassette_dir  # noqa: E402
from qa_agent.prompts import PromptStore  # noqa: E402
from qa_agent.servers import ratelimit, scholar  # noqa: E402

# Where the store snapshot for recording goes (None: the system temp folder).
SNAPSHOT_ROOT: Path | None = None
RECORD_SOURCE_TIMEOUT = "30"
RECORD_MAX_QUEUE_WAIT = "900"
CORE_SEARCH_TOOL = "search_core"


def select_questions(questions: list[dict], ids: list[str] | None, limit: int | None) -> list[dict]:
    """Questions by id (comma-separated items, in file order), then the first N."""
    if ids:
        wanted = [i.strip() for item in ids for i in item.split(",") if i.strip()]
        known = {q.get("id") for q in questions}
        unknown = [i for i in wanted if i not in known]
        if unknown:
            raise SystemExit(f"Unknown question id(s): {', '.join(unknown)}")
        questions = [q for q in questions if q.get("id") in set(wanted)]
    if limit is not None:
        questions = questions[:limit]
    return questions


def run_check(questions: list[dict]) -> list[dict]:
    prompt_store = PromptStore()
    try:
        return check_questions(questions, prompt_store, eval_cassette_dir())
    finally:
        prompt_store.close()


def preflight(need: dict[str, int]) -> None:
    """Print the estimate; SystemExit(2) when the OpenAlex budget is short."""
    openalex_need = need.get(OPENALEX_SEARCH_TOOL, 0)
    budget = openalex_budget()
    print(f"OpenAlex searches: need {openalex_need}, remaining {budget['remaining']} "
          f"(used {budget['used']} of {budget['limit']} on {budget['date']}, {budget['path']})")
    seconds = estimated_seconds(need) + core_wait_seconds(need.get(CORE_SEARCH_TOOL, 0))
    print(f"Calls to make: {sum(need.values())}; time at least ~{seconds / 60:.1f} min "
          "(arXiv 1 per 3 s, Semantic Scholar 1 per 1.1 s, "
          f"CORE {ratelimit.CORE.max_requests} per {ratelimit.CORE.window:g} s)")
    cooldown = scholar.core_cooldown_remaining()
    if cooldown > 0 and need.get(CORE_SEARCH_TOOL, 0):
        print(f"CORE is cooling down after a rate limit for another {cooldown:.0f} s: its calls are "
              "skipped (not recorded) until then; run this again afterwards.")
    if budget["remaining"] < openalex_need:
        print(f"Refusing to record: the OpenAlex budget left today ({budget['remaining']}) is below "
              f"the {openalex_need} searches needed. Record fewer questions (--questions/--ids) "
              "or wait for tomorrow's budget.")
        raise SystemExit(2)


def core_wait_seconds(n_calls: int) -> float:
    """Lower bound of the time CORE's sliding window adds for n calls."""
    per_window = max(1, ratelimit.CORE.max_requests)
    extra = max(0, n_calls - per_window)
    return extra * ratelimit.CORE.window / per_window


def _kill_switch_on() -> bool:
    from qa_agent.graph import kill_switch_on

    store = eval_cli.EvidenceStore()
    try:
        return kill_switch_on(store)
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record (or check) the eval's source cassettes")
    parser.add_argument("--check", action="store_true",
                        help="Report missing cassettes per question; no network")
    parser.add_argument("--questions", type=int, default=None, metavar="N",
                        help="Only the first N questions (after --ids)")
    parser.add_argument("--ids", action="append", default=[], metavar="ID[,ID...]",
                        help="Only these question ids (repeatable, comma-separated)")
    args = parser.parse_args(argv)

    apply_eval_env("replay" if args.check else "record_missing")
    questions = select_questions(runner.load_questions(), args.ids, args.questions)
    print(f"Cassette dir: {eval_cassette_dir()}")
    skipped = [s for s, on in get_settings().control.sources_enabled.items() if not on]
    if skipped:
        print(f"SOURCES_DISABLED: {', '.join(skipped)} (not called, so not recorded)")

    report = run_check(questions)
    print(format_check_report(report))
    need = missing_by_tool(report)
    if args.check:
        return 1 if need else 0
    if not need:
        print("OpenAlex searches: need 0. Nothing to record.")
        return 0

    preflight(need)
    if _kill_switch_on():
        print("Refusing to record: the kill switch is on, so runs halt before any source call.")
        return 3
    if not (os.getenv("RETRIEVE_SOURCE_TIMEOUT") or "").strip():
        os.environ["RETRIEVE_SOURCE_TIMEOUT"] = RECORD_SOURCE_TIMEOUT
    if not (os.getenv("RETRIEVE_MAX_QUEUE_WAIT") or "").strip():
        os.environ["RETRIEVE_MAX_QUEUE_WAIT"] = RECORD_MAX_QUEUE_WAIT

    # isolated: on a snapshot, so the live store and index get no writer.
    eval_cli.run_eval(mode="record_missing", use_mock=True, questions=questions,
                      isolated=True, snapshot_root=SNAPSHOT_ROOT)

    after = missing_by_tool(run_check(questions))
    if after:
        print("Still missing (failed calls are never saved; run again later): "
              + ", ".join(f"{t} {n}" for t, n in after.items()))
        return 1
    print("All cassettes recorded: 0 missing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
