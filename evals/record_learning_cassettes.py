"""Record (or check) the learning server's cassettes for the roadmap topics.

Usage:
    uv run python evals/record_learning_cassettes.py --check [--topics FILE]
    uv run python evals/record_learning_cassettes.py [--topics FILE]

The calls a roadmap makes depend only on its topic (and on the OpenAlex
topics result), never on a model, so they replay exactly:
openalex_topics, openalex_top_works (top three topic ids), wikipedia_outline,
search_wikimedia (wikibooks, wikiversity) and search_open_library.

--check runs nodes.roadmap.gather_structure for every topic against the
replaying server on a throwaway store (no network) and reports the calls
with no cassette. Exit 0 when nothing is missing, 1 otherwise.

Without --check, after a pre-flight:
- the store must be a snapshot: QA_AGENT_DB_PATH (or --db) must not point at
  data/qa_agent.db, which the console keeps open (exit 4);
- the kill switch must be off (read through a read-only connection; exit 3);
- today's OpenAlex budget (data/openalex_budget.json, read only here) must
  cover two units per topic still missing an OpenAlex cassette (exit 2);
it builds each topic's roadmap with MockModel (no paid or remote model is
ever called) on that store, with the server in record_missing mode, so
only missing calls go to the sources (OpenAlex within its daily budget,
Wikimedia 0.2 s apart, Open Library 1 s apart) and are saved under
tests/replay/cassettes/learning. A failed call is never saved; run again.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qa_agent.evals.cassettes import openalex_budget  # noqa: E402

DEFAULT_TOPICS = PROJECT_ROOT / "evals" / "roadmap_topics.txt"
LIVE_DB = PROJECT_ROOT / "data" / "qa_agent.db"
OPENALEX_TOOLS = ("openalex_topics", "openalex_top_works")


def load_topics(path: Path | None = None) -> list[str]:
    """Non-empty lines of the topics file, "#" comments removed."""
    lines = Path(path or DEFAULT_TOPICS).read_text(encoding="utf-8").splitlines()
    topics = [line.split("#", 1)[0].strip() for line in lines]
    return [t for t in topics if t]


def check_topics(topics: list[str]) -> dict[str, list[tuple[str, dict]]]:
    """{topic: [(tool, arguments) with no cassette]} from a replay run."""
    from qa_agent.evidence.store import EvidenceStore
    from qa_agent.nodes.roadmap import gather_structure
    from qa_agent.servers.learning import build_learning_server

    missing: dict[str, list[tuple[str, dict]]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        store = EvidenceStore(db_path=Path(tmp) / "check.db")
        try:
            for topic in topics:
                server = build_learning_server("replay")
                gather_structure(topic, 3, server, store)
                missing[topic] = list(server.stats.missing)
        finally:
            store.close()
    return missing


def _read_only_kill_switch(db_path: Path) -> bool:
    from qa_agent.config import get_settings

    if get_settings().control.kill_switch:
        return True
    if not db_path.exists():
        return False
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT value FROM controls WHERE key = 'kill_switch'").fetchone()
    except sqlite3.OperationalError:
        row = None
    finally:
        conn.close()
    return bool(row) and str(row[0]).strip().strip('"') == "1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record (or check) the learning server's cassettes")
    parser.add_argument("--check", action="store_true", help="Report missing cassettes; no network")
    parser.add_argument("--topics", type=Path, default=DEFAULT_TOPICS, help="Topics file (one per line)")
    parser.add_argument("--db", type=Path, default=None, help="Snapshot store to build the roadmaps on")
    args = parser.parse_args(argv)

    os.environ["QA_AGENT_MOCK_MODELS"] = "1"
    os.environ.setdefault("QA_AGENT_PROMPT_SOURCE", "local")
    if args.db is not None:
        os.environ["QA_AGENT_DB_PATH"] = str(args.db)
    from qa_agent.harness.record import CASSETTE_DIR

    topics = load_topics(args.topics)
    print(f"Cassette dir: {CASSETTE_DIR / 'learning'}; topics: {', '.join(topics)}")
    missing = check_topics(topics)
    for topic, calls in missing.items():
        print(f"  {topic}: {len(calls)} missing" + (f" ({', '.join(c[0] for c in calls)})" if calls else ""))
    todo = [t for t, calls in missing.items() if calls]
    if args.check:
        return 1 if todo else 0
    if not todo:
        print("Nothing to record.")
        return 0

    from qa_agent.config import get_settings

    db_path = Path(get_settings().db_path).resolve()
    if db_path == LIVE_DB.resolve():
        print("Refusing to record on data/qa_agent.db (the console keeps it open). "
              "Copy it to a snapshot and pass --db or set QA_AGENT_DB_PATH.")
        return 4
    if _read_only_kill_switch(db_path):
        print("Refusing to record: the kill switch is on.")
        return 3
    need = 2 * sum(1 for t in todo if any(c[0] in OPENALEX_TOOLS for c in missing[t]))
    budget = openalex_budget()
    print(f"OpenAlex units: need {need}, remaining {budget['remaining']} of {budget['limit']} ({budget['date']})")
    if budget["remaining"] < need:
        print("Refusing to record: the OpenAlex budget left today is too small.")
        return 2

    from qa_agent.evidence.store import EvidenceStore
    from qa_agent.models import MockModel
    from qa_agent.nodes.roadmap import build_roadmap
    from qa_agent.prompts import PromptStore
    from qa_agent.servers.learning import build_learning_server

    store = EvidenceStore(db_path=db_path)
    prompt_store = PromptStore(db_path=db_path)
    try:
        for topic in todo:
            server = build_learning_server("record_missing")
            roadmap = build_roadmap({"topic": topic, "level": 3, "refresh": True}, MockModel("mock-draft"),
                                    server, store, prompt_store)
            print(f"  {topic}: recorded {server.stats.recorded}, errors {server.stats.errors}; "
                  f"roadmap {roadmap['status']} with {len(roadmap['steps'])} steps; sources {roadmap['sources']}")
    finally:
        prompt_store.close()
        store.close()

    after = {t: c for t, c in check_topics(topics).items() if c}
    if after:
        print("Still missing (failed calls are never saved; run again later): "
              + "; ".join(f"{t}: {', '.join(c[0] for c in calls)}" for t, calls in after.items()))
        return 1
    print("All learning cassettes recorded: 0 missing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
