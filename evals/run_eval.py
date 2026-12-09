"""Evaluation CLI: runs the question set and prints every metric.

Usage:
    uv run python evals/run_eval.py [--mode replay|record_missing|record|live]
                                    [--mock|--no-mock] [--questions N]
                                    [--prompt-override name=version ...]
                                    [--eval-run-id ID] [--shared] [--verbose]

Modes (only the scholar server's calls are recorded or replayed):
- replay (default): every source call is served from a cassette in
  tests/replay/cassettes/eval; a call without one becomes a tool error
  and the run's retrieval record says "No recording for this question;
  switch to live or record." No network.
- record_missing: serves existing cassettes and makes (and saves) only the
  missing calls. evals/record_cassettes.py drives this mode.
- record: real calls for everything, every response saved.
- live: real calls, nothing saved.

In replay and record_missing the CLI sets LANGFUSE_TRACING_ENABLED=false,
QA_AGENT_PROMPT_SOURCE=local and ANONYMIZED_TELEMETRY=False unless they
are already set; replay also sets HF_HUB_OFFLINE=1 and
TRANSFORMERS_OFFLINE=1 (the embedding model comes from the local cache).
Except in live mode a cassette summary (hits, misses, recorded, errors,
per tool) is printed after the metrics.

Replay mode with mock models makes no network request and spends nothing.
--no-mock uses the real draft and verify models (keys from .env). Metrics
that cannot be measured in a run print as n/a.

Isolated by default: the store database is copied (sqlite backup API,
source opened read-only) with its chroma index directory into a new
temporary folder and the whole eval runs there (QA_AGENT_DB_PATH points at
the copy for the run and is restored afterwards). The live store gets no
eval runs or eval results, and the live index no passages. Chroma's
PersistentClient supports one process per directory, and two processes
adding passages to the same directory corrupt its HNSW index (seen on
2026-12-06: "Error finding id", then an access violation on open). The
snapshot folder is printed and kept for inspection. In replay and
record_missing the snapshot's prompts table is reset to the code's
defaults (the highest code version of each prompt active), so the eval
measures the prompts of the checkout. --isolated is still
accepted (it is the default); --shared runs on the live store instead,
only when nothing else (the console) has it open.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qa_agent.config import get_settings  # noqa: E402
from qa_agent.evals import runner  # noqa: E402
from qa_agent.evals.cassettes import OFFLINE_MODES, apply_eval_env  # noqa: E402
from qa_agent.evidence.index import EvidenceIndex  # noqa: E402
from qa_agent.evidence.store import EvidenceStore  # noqa: E402
from qa_agent.harness.record import eval_cassette_dir  # noqa: E402
from qa_agent.harness.replay import ReplayableServer, format_cassette_summary  # noqa: E402
from qa_agent.models import MockModel, get_draft_model, get_verify_model  # noqa: E402
from qa_agent import prompts as prompts_mod  # noqa: E402
from qa_agent.prompts import PromptStore  # noqa: E402
from qa_agent.servers.scholar import server as scholar_server  # noqa: E402

QUESTIONS_FILE = runner.QUESTIONS_FILE
MODES = ("replay", "record_missing", "record", "live")


def load_questions(path: Path | None = None) -> list[dict]:
    """Load evaluation questions from the JSONL file."""
    return runner.load_questions(path)


def dataset_version(path: Path | None = None) -> str:
    """Hash of the questions file for versioning."""
    return runner.dataset_version(path)


def parse_prompt_overrides(items: list[str] | None) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--prompt-override expects name=version, got {item!r}")
        name, version = item.split("=", 1)
        try:
            overrides[name.strip()] = int(version)
        except ValueError:
            raise SystemExit(f"--prompt-override {item!r}: version must be an integer")
    return overrides


def snapshot_store(target_dir: Path, db_path: Path | None = None, code_prompts: bool = False) -> Path:
    """Copy the store database and its chroma directory into target_dir.

    The database is copied with sqlite's backup API from a read-only
    connection (a consistent copy even while another process writes it,
    WAL included). The chroma directory next to it is copied file by file.
    With code_prompts the copy's prompts table is reset to the code's
    defaults (PromptStore.reset_to_code_defaults): a version activated in
    data/ (a newer checkout, the Prompt page) would otherwise replace the
    code's prompt and the eval would describe the database, not the
    commit. Returns the copy's database path (target_dir / <db file name>).
    """
    db_path = Path(db_path) if db_path is not None else get_settings().db_path
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    copy = target_dir / db_path.name
    if db_path.exists():
        src = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        dst = sqlite3.connect(copy)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
    chroma = db_path.parent / "chroma"
    if chroma.is_dir():
        shutil.copytree(chroma, target_dir / "chroma")
    if code_prompts:
        # The prompts module's own class: the eval's PromptStore name may be
        # stubbed by a caller, the snapshot's reset must not be.
        prompts = prompts_mod.PromptStore(db_path=copy, source="local")
        try:
            prompts.reset_to_code_defaults()
        finally:
            prompts.close()
    return copy


def run_eval(
    mode: str = "replay",
    use_mock: bool = True,
    questions: list[dict] | None = None,
    prompt_overrides: dict | None = None,
    eval_run_id: str | None = None,
    limit: int | None = None,
    cassette_dir: Path | None = None,
    isolated: bool = False,
    snapshot_root: Path | None = None,
) -> dict:
    """Run the evaluation and return the runner's result dict (also printed).

    cassette_dir defaults to tests/replay/cassettes/eval (record.eval_cassette_dir()).
    isolated=True runs on a snapshot of the store and index (see the module
    docstring) in a new folder under snapshot_root (default: the system temp
    folder); the result then carries "snapshot_db". isolated=False (the
    default for code callers, which pass their own store) writes the store
    QA_AGENT_DB_PATH names; the command line is isolated unless --shared.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if isolated:
        if snapshot_root is not None:
            Path(snapshot_root).mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="qa-eval-", dir=snapshot_root))
        # Offline modes measure the code: the snapshot serves its prompts.
        snapshot_db = snapshot_store(folder, code_prompts=mode in OFFLINE_MODES)
        previous = os.environ.get("QA_AGENT_DB_PATH")
        os.environ["QA_AGENT_DB_PATH"] = str(snapshot_db)
        print(f"Snapshot:        {snapshot_db} (the live store is not written)")
        try:
            result = run_eval(mode=mode, use_mock=use_mock, questions=questions,
                              prompt_overrides=prompt_overrides, eval_run_id=eval_run_id,
                              limit=limit, cassette_dir=cassette_dir, isolated=False)
        finally:
            if previous is None:
                os.environ.pop("QA_AGENT_DB_PATH", None)
            else:
                os.environ["QA_AGENT_DB_PATH"] = previous
        result["snapshot_db"] = str(snapshot_db)
        return result
    # Before any store, index or Langfuse client exists: they read these.
    applied = apply_eval_env(mode)
    if questions is None:
        questions = load_questions()
    if limit is not None:
        questions = questions[:limit]
    ds_version = dataset_version()
    eval_run_id = eval_run_id or runner.new_eval_run_id()
    cassette_dir = Path(cassette_dir) if cassette_dir is not None else eval_cassette_dir()

    print(f"Dataset version: {ds_version}")
    print(f"Eval run id:     {eval_run_id}")
    print(f"Questions:       {len(questions)}")
    print(f"Mode: {mode}, Mock models: {use_mock}")
    if mode != "live":
        print(f"Cassettes:       {cassette_dir}")
    if applied:
        print("Env set:         " + ", ".join(f"{k}={v}" for k, v in applied.items()))
    if prompt_overrides:
        print(f"Prompt overrides: {prompt_overrides}")
    print("=" * 60)

    store = EvidenceStore()
    index = EvidenceIndex()
    prompt_store = PromptStore()
    scholar = ReplayableServer(scholar_server, mode=mode, cassette_dir=cassette_dir)

    if use_mock:
        draft_model = MockModel("eval-draft")
        verify_model = MockModel("eval-verify")
    else:
        draft_model = get_draft_model()
        verify_model = get_verify_model()

    def progress(i: int, n: int, q: dict) -> None:
        print(f"[{i + 1}/{n}] {q.get('id')} ({q.get('type')}): {q.get('question', '')[:70]}")

    try:
        result = runner.run_eval_suite(
            questions, draft_model, verify_model, store, index, scholar, prompt_store,
            eval_run_id=eval_run_id, dataset_version=ds_version,
            prompt_overrides=prompt_overrides, progress=progress,
        )
    finally:
        store.close()
        prompt_store.close()

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(runner.format_metrics(result))
    if mode != "live":
        print("-" * 60)
        print(format_cassette_summary(scholar.stats.as_dict(), mode))
        if mode == "replay" and scholar.stats.misses:
            print("Missing cassettes became tool errors. Record them with "
                  "`uv run python evals/record_cassettes.py` (see --check).")
    print("=" * 60)
    return result


def tolerant_output(*streams) -> None:
    """Let print() survive text the console encoding cannot show (a
    Devanagari guardrail question on a cp1252 Windows console or a
    redirected stdout): such characters print as backslash escapes."""
    for stream in streams or (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="backslashreplace")
            except (ValueError, OSError):  # a detached or closed stream keeps its setting
                pass


def main(argv: list[str] | None = None) -> None:
    tolerant_output()
    parser = argparse.ArgumentParser(description="Run QA agent evaluation")
    parser.add_argument("--mode", choices=list(MODES), default="replay")
    parser.add_argument("--mock", action="store_true", default=True,
                        help="Use mock models (default: true)")
    parser.add_argument("--no-mock", action="store_true", help="Use real models")
    parser.add_argument("--questions", type=int, default=None, metavar="N",
                        help="Run only the first N questions")
    parser.add_argument("--prompt-override", action="append", default=[], metavar="NAME=VERSION",
                        help="Serve this prompt version to the nodes (repeatable)")
    parser.add_argument("--eval-run-id", default=None, help="Reuse an eval run id")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--isolated", dest="shared", action="store_false",
                       help="Run on a temporary copy of the store and index (the default)")
    where.add_argument("--shared", dest="shared", action="store_true", default=False,
                       help="Run on the live store and index (only when nothing else has them open)")
    parser.set_defaults(shared=False)
    parser.add_argument("--verbose", action="store_true", default=False)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    run_eval(
        mode=args.mode,
        use_mock=not args.no_mock,
        prompt_overrides=parse_prompt_overrides(args.prompt_override),
        eval_run_id=args.eval_run_id,
        limit=args.questions,
        isolated=not args.shared,
    )


if __name__ == "__main__":
    main()
