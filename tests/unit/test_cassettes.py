"""Eval cassettes: record_missing mode, the replay retrieval note, the
offline --check, the OpenAlex pre-flight and the golden tool-call list.

Everything runs offline. Cassettes go to a temp directory
(monkeypatched ``qa_agent.harness.record.CASSETTE_DIR``, whose ``eval``
subdirectory holds the eval cassettes); toy MCP servers stand in for the
scholar server wherever a "real" call is made.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import date
from pathlib import Path

import httpx
import pytest
from mcp.server import MCPServer

from qa_agent.config import PROJECT_ROOT
from qa_agent.evals import cassettes as eval_cassettes
from qa_agent.evals import runner
from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness import record
from qa_agent.harness.record import cassette_path, eval_cassette_dir, save_cassette
from qa_agent.harness.replay import CassetteStats, MissingCassetteError, ReplayableServer
from qa_agent.models import MockModel
from qa_agent.nodes.retrieve import NO_RECORDING_NOTE, retrieve_node
from qa_agent.prompts import PromptStore
from qa_agent.servers import scholar
from qa_agent.servers.scholar import server as scholar_server

RUN_EVAL_PY = PROJECT_ROOT / "evals" / "run_eval.py"
RECORD_PY = PROJECT_ROOT / "evals" / "record_cassettes.py"
ENV_KEYS = (
    "LANGFUSE_TRACING_ENABLED", "QA_AGENT_PROMPT_SOURCE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "ANONYMIZED_TELEMETRY", "RETRIEVE_SOURCE_TIMEOUT", "SOURCES_DISABLED", "OPENALEX_DAILY_BUDGET",
    "KILL_SWITCH", "RETRIEVE_TOP_K", "RETRIEVE_MAX_QUEUE_WAIT",
)

SCHOLAR_TOOLS = ("search_papers", "search_semantic_scholar", "search_arxiv",
                 "search_europe_pmc", "search_core", "search_wikipedia")


def _load_by_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- fixtures ----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Restore every env key the eval CLIs may set (they write os.environ)."""
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
    os.environ["QA_AGENT_PROMPT_SOURCE"] = "local"
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(autouse=True)
def _isolated_source_limits(monkeypatch, tmp_path):
    """record_missing reaches the (toy) sources through retrieve, which takes
    real rate-limit slots and reads CORE's cooldown: start from empty
    limiters and a cooldown file of this test's own."""
    from qa_agent.servers import ratelimit

    ratelimit.reset_all()
    monkeypatch.setattr(scholar, "CORE_COOLDOWN_PATH", tmp_path / "core_cooldown.json")
    yield
    ratelimit.reset_all()


@pytest.fixture
def cassette_dir(tmp_path, monkeypatch):
    path = tmp_path / "cassettes"
    monkeypatch.setattr(record, "CASSETTE_DIR", path)
    return path


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "t.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "t.db")
    yield ps
    ps.close()


@pytest.fixture
def toy_server():
    server = MCPServer(name="toy", description="test server")

    @server.tool(name="echo", description="echo arguments")
    async def echo(query: str, max_results: int = 5) -> list[dict]:
        return [{"query": query, "n": max_results}]

    @server.tool(name="boom", description="always fails")
    async def boom(query: str) -> list[dict]:
        raise RuntimeError("upstream exploded")

    @server.tool(name="never", description="must not be called")
    async def never(query: str) -> list[dict]:
        raise AssertionError("the server was called although a cassette exists")

    return server


def fake_scholar(calls: list | None = None) -> MCPServer:
    """A scholar look-alike: every search tool answers with one paper."""
    server = MCPServer(name="fake-scholar", description="offline stand-in")

    def make(tool: str):
        async def search(query: str, max_results: int = 5) -> list[dict]:
            if calls is not None:
                calls.append((tool, query, max_results))
            return [{"title": f"{tool} result for {query}",
                     "abstract": f"An abstract about {query} from {tool}.", "doi": None,
                     "authors": ["A. Author"], "publication_year": 2020}]
        return search

    for tool in SCHOLAR_TOOLS:
        server.tool(name=tool, description=tool)(make(tool))
    return server


@pytest.fixture
def no_network(monkeypatch):
    """Any httpx request to a non-local host fails the test."""
    def deny_sync(self, request):
        raise AssertionError(f"network call attempted: {request.url}")

    async def deny_async(self, request):
        raise AssertionError(f"network call attempted: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny_sync)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", deny_async)


# --- 1. ReplayableServer: record_missing, strict replay, stats -----------------------------


async def test_record_missing_serves_an_existing_cassette_without_calling(cassette_dir, toy_server):
    args = {"query": "saved"}
    save_cassette("never", args, [{"from": "cassette"}])
    server = ReplayableServer(toy_server, mode="record_missing")

    assert await server.call_tool("never", args) == [{"from": "cassette"}]
    assert server.stats.hits == 1 and server.stats.misses == 0 and server.stats.recorded == 0
    assert server.call_log[0].from_cassette is True


async def test_record_missing_records_an_absent_cassette_then_serves_it(cassette_dir, toy_server):
    args = {"query": "new", "max_results": 2}
    server = ReplayableServer(toy_server, mode="record_missing")

    first = await server.call_tool("echo", args)
    assert first == [{"query": "new", "n": 2}]
    assert cassette_path("echo", args).exists()
    assert (server.stats.misses, server.stats.recorded, server.stats.hits) == (1, 1, 0)

    assert await server.call_tool("echo", args) == first
    assert (server.stats.misses, server.stats.recorded, server.stats.hits) == (1, 1, 1)
    assert server.stats.per_tool["echo"] == {"hits": 1, "misses": 1, "recorded": 1, "errors": 0}


async def test_record_missing_never_saves_a_failed_call(cassette_dir, toy_server):
    server = ReplayableServer(toy_server, mode="record_missing")
    with pytest.raises(Exception):
        await server.call_tool("boom", {"query": "x"})
    assert not cassette_path("boom", {"query": "x"}).exists()
    assert (server.stats.misses, server.stats.recorded, server.stats.errors) == (1, 0, 1)
    assert server.call_log == []


async def test_replay_stays_strict_and_counts_the_miss(cassette_dir, toy_server):
    server = ReplayableServer(toy_server, mode="replay")
    with pytest.raises(MissingCassetteError) as excinfo:
        await server.call_tool("echo", {"query": "nothing"})
    assert isinstance(excinfo.value, FileNotFoundError), "callers catching FileNotFoundError still work"
    assert server.stats.misses == 1 and server.stats.hits == 0
    assert server.stats.missing == [("echo", {"query": "nothing"})]


async def test_cassette_dir_argument_overrides_the_default(cassette_dir, tmp_path, toy_server):
    other = tmp_path / "elsewhere"
    server = ReplayableServer(toy_server, mode="record_missing", cassette_dir=other)
    await server.call_tool("echo", {"query": "q"})
    assert cassette_path("echo", {"query": "q"}, directory=other).exists()
    assert not cassette_path("echo", {"query": "q"}).exists()
    assert eval_cassette_dir() == cassette_dir / "eval", "the eval dir follows CASSETTE_DIR"


def test_stats_dict_and_summary_text():
    stats = CassetteStats()
    stats.bump("search_papers", "hits")
    stats.bump("search_core", "misses")
    stats.bump("search_core", "errors")
    data = stats.as_dict()
    assert data["hits"] == 1 and data["misses"] == 1 and data["errors"] == 1 and data["recorded"] == 0
    assert data["per_tool"]["search_core"]["misses"] == 1
    text = stats.summary("replay")
    assert "hits 1" in text and "misses 1" in text and "search_core" in text and "search_papers" in text


# --- 2. retrieval_note in replay ------------------------------------------------------------


def test_missing_cassette_in_replay_sets_the_retrieval_note(cassette_dir, store):
    run_id = store.create_run("binary search")
    replayer = ReplayableServer(scholar_server, mode="replay", cassette_dir=cassette_dir / "empty")
    result = retrieve_node({"question": "binary search", "search_terms": ["binary search"], "run_id": run_id},
                           replayer, store, eval_cassettes.NullIndex())
    stats = result["retrieval_stats"]
    assert stats["retrieval_note"] == "No recording for this question; switch to live or record."
    assert stats["retrieval_note"] == NO_RECORDING_NOTE
    assert len(result["tool_errors"]) == stats["tool_calls"] == replayer.stats.misses


class _RaisingScholar:
    mode = "live"

    async def call_tool(self, name, arguments):
        raise FileNotFoundError("some other missing file")


def test_other_failures_leave_no_retrieval_note(store):
    run_id = store.create_run("q")
    result = retrieve_node({"question": "q", "search_terms": ["q"], "run_id": run_id},
                           _RaisingScholar(), store, eval_cassettes.NullIndex())
    assert result["tool_errors"]
    assert "retrieval_note" not in result["retrieval_stats"]


# --- 3. golden tool-call list for one eval question -----------------------------------------

# 2026-12-06: retrieve now caps terms per source (arXiv and CORE 1, S2 and
# Europe PMC 2) and runs one source's terms in sequence. MockModel plans one
# search term per question, so q01's calls and keys are unchanged (checked
# deliberately); tests/unit/test_retrieve.py pins the caps for longer plans.
GOLDEN_QUESTION_ID = "q01"
GOLDEN_QUESTION = "How does the transformer attention mechanism work?"
_T = "How does the transformer attention mechanism"
GOLDEN_CALLS = [
    ("search_papers", {"query": _T, "max_results": 5}),
    ("search_semantic_scholar", {"query": _T, "max_results": 5}),
    ("search_arxiv", {"query": _T, "max_results": 3}),
    ("search_europe_pmc", {"query": _T, "max_results": 3}),
    ("search_core", {"query": _T, "max_results": 3}),
    ("search_wikipedia", {"query": "transformer", "max_results": 3}),
    ("search_wikipedia", {"query": "attention", "max_results": 3}),
]
GOLDEN_KEYS = [
    "search_papers_48dc10382d98",
    "search_semantic_scholar_48dc10382d98",
    "search_arxiv_efada10b3263",
    "search_europe_pmc_efada10b3263",
    "search_core_efada10b3263",
    "search_wikipedia_f595f1120c6b",
    "search_wikipedia_15a3cb8231b9",
]
RERECORD = ("The mock pipeline's tool calls for eval question {qid} changed, so every eval "
            "cassette keyed on them is now stale. Re-record: `uv run python evals/record_cassettes.py` "
            "(check first with --check), then update GOLDEN_CALLS / GOLDEN_KEYS in this test.")


def test_golden_tool_calls_for_one_eval_question(cassette_dir, prompt_store, no_network):
    question = next(q for q in runner.load_questions() if q["id"] == GOLDEN_QUESTION_ID)
    assert question["question"] == GOLDEN_QUESTION, RERECORD.format(qid=GOLDEN_QUESTION_ID)

    report = eval_cassettes.check_questions([question], prompt_store, eval_cassette_dir())
    row = report[0]
    calls = [(tool, args) for tool, args in row["calls"]]
    assert calls == GOLDEN_CALLS, RERECORD.format(qid=GOLDEN_QUESTION_ID)
    keys = [record.cassette_key(tool, args) for tool, args in calls]
    assert keys == GOLDEN_KEYS, RERECORD.format(qid=GOLDEN_QUESTION_ID)
    assert row["missing"] == calls, "an empty cassette dir misses every call"


def test_planned_calls_are_identical_across_runs(cassette_dir, prompt_store, no_network):
    questions = runner.load_questions()[:5]
    first = eval_cassettes.check_questions(questions, prompt_store, eval_cassette_dir())
    second = eval_cassettes.check_questions(questions, prompt_store, eval_cassette_dir())
    assert [r["calls"] for r in first] == [r["calls"] for r in second]


# --- 4. run_eval: record_missing then replay makes exactly the same calls ------------------


def _patch_eval_cli(module, monkeypatch, tmp_path, server):
    db = tmp_path / "cli.db"
    monkeypatch.setattr(module, "EvidenceStore", lambda: EvidenceStore(db_path=db))
    monkeypatch.setattr(module, "EvidenceIndex", lambda: eval_cassettes.NullIndex())
    monkeypatch.setattr(module, "PromptStore", lambda: PromptStore(db_path=db))
    monkeypatch.setattr(module, "scholar_server", server)
    labels = tmp_path / "labels.jsonl"
    labels.write_text("")
    monkeypatch.setattr(runner, "CLAIM_LABELS_FILE", labels)
    return db


def test_run_eval_record_missing_then_replay(cassette_dir, tmp_path, monkeypatch, capsys):
    module = _load_by_path(RUN_EVAL_PY, "run_eval_cassettes")
    calls: list = []
    db = _patch_eval_cli(module, monkeypatch, tmp_path, fake_scholar(calls))
    os.environ.pop("LANGFUSE_TRACING_ENABLED", None)
    os.environ.pop("QA_AGENT_PROMPT_SOURCE", None)
    question = {"id": "g1", "type": "single_paper", "question": GOLDEN_QUESTION}

    recorded = module.run_eval(mode="record_missing", use_mock=True, questions=[question], eval_run_id="e-rec")
    assert os.environ["LANGFUSE_TRACING_ENABLED"] == "false"
    assert os.environ["QA_AGENT_PROMPT_SOURCE"] == "local"
    assert recorded["cassettes"]["recorded"] == len(GOLDEN_CALLS) == len(calls)
    assert recorded["cassettes"]["misses"] == len(GOLDEN_CALLS)
    for tool, args in GOLDEN_CALLS:
        assert cassette_path(tool, args, directory=eval_cassette_dir()).exists()

    # Resumable: a second record_missing run records nothing new.
    again = module.run_eval(mode="record_missing", use_mock=True, questions=[question], eval_run_id="e-rec2")
    assert again["cassettes"]["recorded"] == 0 and again["cassettes"]["hits"] == len(GOLDEN_CALLS)
    assert len(calls) == len(GOLDEN_CALLS)

    replayed = module.run_eval(mode="replay", use_mock=True, questions=[question], eval_run_id="e-rep")
    assert replayed["cassettes"]["misses"] == 0
    assert replayed["cassettes"]["hits"] == len(GOLDEN_CALLS)
    assert replayed["errors"] == 0
    assert replayed["per_question"][0]["tool_call_success"] == 1.0
    out = capsys.readouterr().out
    assert "Cassettes" in out and "search_wikipedia" in out


def test_run_eval_replay_without_cassettes_notes_it_and_does_not_crash(cassette_dir, tmp_path, monkeypatch, capsys):
    module = _load_by_path(RUN_EVAL_PY, "run_eval_cassettes_missing")
    db = _patch_eval_cli(module, monkeypatch, tmp_path, fake_scholar())
    question = {"id": "g1", "type": "single_paper", "question": GOLDEN_QUESTION}

    result = module.run_eval(mode="replay", use_mock=True, questions=[question], eval_run_id="e-miss")
    assert result["errors"] == 0
    row = result["per_question"][0]
    assert row["status"] != "failed" and row["tool_call_success"] == 0.0
    assert result["cassettes"]["misses"] == len(GOLDEN_CALLS)
    assert os.environ["HF_HUB_OFFLINE"] == "1"

    s = EvidenceStore(db_path=db)
    try:
        step = s.get_run_steps(row["run_id"], node="retrieve")[0]
    finally:
        s.close()
    output = step["output"] if isinstance(step["output"], dict) else json.loads(step["output"])
    assert output["retrieval_note"] == NO_RECORDING_NOTE
    assert "misses 7" in capsys.readouterr().out


def test_eval_env_respects_values_already_set():
    env = {"QA_AGENT_PROMPT_SOURCE": "langfuse"}
    eval_cassettes.apply_eval_env("replay", env)
    assert env["QA_AGENT_PROMPT_SOURCE"] == "langfuse"
    assert env["LANGFUSE_TRACING_ENABLED"] == "false" and env["HF_HUB_OFFLINE"] == "1"
    live = {}
    eval_cassettes.apply_eval_env("live", live)
    assert live == {}
    rec = {}
    eval_cassettes.apply_eval_env("record_missing", rec)
    assert rec["LANGFUSE_TRACING_ENABLED"] == "false" and "HF_HUB_OFFLINE" not in rec


def test_run_eval_cli_accepts_record_missing(monkeypatch):
    module = _load_by_path(RUN_EVAL_PY, "run_eval_cassettes_cli")
    seen = {}
    monkeypatch.setattr(module, "run_eval", lambda **kw: seen.update(kw) or {})
    module.main(["--mode", "record_missing", "--questions", "2"])
    assert seen["mode"] == "record_missing" and seen["limit"] == 2


# --- 5. record_cassettes.py: --check and the OpenAlex pre-flight ---------------------------


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    module = _load_by_path(RECORD_PY, "record_cassettes_test")
    monkeypatch.setattr(module, "PromptStore", lambda: PromptStore(db_path=tmp_path / "rc.db"))
    return module


def test_check_reports_missing_cassettes_without_network(cassette_dir, recorder, no_network, capsys):
    assert recorder.main(["--check", "--ids", GOLDEN_QUESTION_ID]) == 1
    out = capsys.readouterr().out
    assert GOLDEN_QUESTION_ID in out and "7 of 7 missing" in out

    for tool, args in GOLDEN_CALLS[:5]:
        save_cassette(tool, args, [], directory=eval_cassette_dir())
    assert recorder.main(["--check", "--ids", GOLDEN_QUESTION_ID]) == 1
    out = capsys.readouterr().out
    assert "2 of 7 missing" in out and "search_wikipedia" in out

    for tool, args in GOLDEN_CALLS[5:]:
        save_cassette(tool, args, [], directory=eval_cassette_dir())
    assert recorder.main(["--check", "--ids", GOLDEN_QUESTION_ID]) == 0
    assert "0 missing" in capsys.readouterr().out


def _budget(tmp_path, monkeypatch, count: int, limit: int, day: str | None = None):
    path = tmp_path / "openalex_budget.json"
    path.write_text(json.dumps({"date": day or date.today().isoformat(), "count": count}))
    monkeypatch.setattr(scholar, "OPENALEX_BUDGET_PATH", path)
    os.environ["OPENALEX_DAILY_BUDGET"] = str(limit)
    return path


def test_preflight_refuses_when_the_openalex_budget_is_short(cassette_dir, recorder, tmp_path,
                                                             monkeypatch, no_network, capsys):
    path = _budget(tmp_path, monkeypatch, count=899, limit=900)
    monkeypatch.setattr(recorder.eval_cli, "run_eval",
                        lambda **kw: pytest.fail("recording started despite the budget"))
    with pytest.raises(SystemExit) as excinfo:
        recorder.main(["--ids", "q01,q02"])
    assert excinfo.value.code == 2
    out = capsys.readouterr().out
    assert "OpenAlex" in out and "need 2" in out and "remaining 1" in out
    assert json.loads(path.read_text())["count"] == 899, "the pre-flight never consumes budget"


def test_budget_of_an_earlier_day_counts_as_unused(tmp_path, monkeypatch):
    _budget(tmp_path, monkeypatch, count=899, limit=900, day="2000-01-01")
    budget = eval_cassettes.openalex_budget()
    assert budget["used"] == 0 and budget["remaining"] == 900 and budget["limit"] == 900


def test_recorder_records_on_a_snapshot_never_the_live_store(cassette_dir, recorder, tmp_path,
                                                             monkeypatch, capsys):
    """Recording runs the eval on a copy of the store and index (run_eval
    isolated=True): the console's live data/chroma must never get another
    writer (that corrupted it on 2026-12-06)."""
    _budget(tmp_path, monkeypatch, count=0, limit=900)
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(tmp_path / "live" / "qa_agent.db"))
    monkeypatch.setattr(recorder, "SNAPSHOT_ROOT", tmp_path / "snaps")
    seen: dict = {}
    monkeypatch.setattr(recorder.eval_cli, "run_eval", lambda **kw: seen.update(kw) or {})
    assert recorder.main(["--ids", GOLDEN_QUESTION_ID]) == 1  # the fake recorded nothing
    assert seen["mode"] == "record_missing" and seen["use_mock"] is True
    assert seen["isolated"] is True
    assert seen["snapshot_root"] == tmp_path / "snaps"


def test_recorder_records_only_what_is_missing(cassette_dir, recorder, tmp_path, monkeypatch, capsys):
    _budget(tmp_path, monkeypatch, count=0, limit=900)
    live_db = tmp_path / "live" / "qa_agent.db"
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(live_db))
    monkeypatch.setattr(recorder, "SNAPSHOT_ROOT", tmp_path / "snaps")
    calls: list = []
    _patch_eval_cli(recorder.eval_cli, monkeypatch, tmp_path, fake_scholar(calls))
    for tool, args in GOLDEN_CALLS[:3]:
        save_cassette(tool, args, [], directory=eval_cassette_dir())

    assert recorder.main(["--ids", GOLDEN_QUESTION_ID]) == 0
    made = sorted(record.cassette_key(t, {"query": q, "max_results": n}) for t, q, n in calls)
    assert made == sorted(record.cassette_key(t, a) for t, a in GOLDEN_CALLS[3:])
    out = capsys.readouterr().out
    assert "need 0" in out, "search_papers was already recorded"
    assert "Snapshot:" in out and not (live_db.parent / "chroma").exists()
    assert recorder.main(["--check", "--ids", GOLDEN_QUESTION_ID]) == 0


def test_core_wait_estimate_follows_the_core_window(recorder, monkeypatch):
    monkeypatch.setenv("CORE_API_KEY", "")
    assert recorder.core_wait_seconds(10) == 0
    assert recorder.core_wait_seconds(30) == pytest.approx(20 * 600 / 10)


def test_preflight_warns_while_core_cools_down(recorder, tmp_path, monkeypatch, capsys):
    _budget(tmp_path, monkeypatch, count=0, limit=900)
    scholar.start_core_cooldown(300.0)
    recorder.preflight({"search_core": 2})
    out = capsys.readouterr().out
    assert "CORE is cooling down" in out
