"""Eval cassette helpers: offline env, the offline call check, OpenAlex budget.

Used by evals/run_eval.py and evals/record_cassettes.py (whose module
docstring holds the full map of network touchpoints on the eval path).

- apply_eval_env(mode): in replay / record_missing switch Langfuse tracing
  off and serve prompts from the local store; in replay also keep the
  HuggingFace hub offline. A variable that is already set (non-blank) is
  left alone.
- check_questions(questions, prompt_store, cassette_dir): runs the real
  plan and retrieve nodes for each question with MockModel against a
  ReplayableServer in replay mode wrapped in a call counter, a throwaway
  store and a NullIndex, with httpx blocked. It returns every tool call
  the eval would make and the ones without a cassette. No network, no
  write to the real store.
- openalex_budget(): today's OpenAlex search budget from
  data/openalex_budget.json, read only (never consumes budget).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, MutableMapping

import httpx

from qa_agent.evidence.store import EvidenceStore
from qa_agent.harness.record import cassette_key
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import BaseModel, MockModel
from qa_agent.nodes.plan import plan_node
from qa_agent.nodes.retrieve import retrieve_node

# Set in replay and record_missing unless already set.
EVAL_ENV = {
    "LANGFUSE_TRACING_ENABLED": "false",  # no span export to Langfuse cloud
    "QA_AGENT_PROMPT_SOURCE": "local",  # no Langfuse prompt fetch
    "ANONYMIZED_TELEMETRY": "False",  # Chroma product telemetry
}
# Set in replay only: the embedding model must come from the local cache.
REPLAY_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
OFFLINE_MODES = ("replay", "record_missing")

# Lower bounds per call from the source limits (arXiv 1 per 3 s, S2 1 per s).
SECONDS_PER_CALL = {"search_arxiv": 3.0, "search_semantic_scholar": 1.0}
OPENALEX_SEARCH_TOOL = "search_papers"


def apply_eval_env(mode: str, environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Set the eval env defaults for this mode; returns what was set."""
    env = os.environ if environ is None else environ
    if mode not in OFFLINE_MODES:
        return {}
    wanted = dict(EVAL_ENV)
    if mode == "replay":
        wanted.update(REPLAY_ENV)
    applied: dict[str, str] = {}
    for key, value in wanted.items():
        if not (env.get(key) or "").strip():
            env[key] = value
            applied[key] = value
    return applied


class NullIndex:
    """An evidence index that holds nothing (the check needs no embeddings).

    search() has no ``where`` parameter, so retrieve uses the store's
    keyword search for the library leg (empty in a throwaway store)."""

    def search(self, query: str, top_k: int = 10, run_id: str | None = None) -> list[dict]:
        return []

    def add_passages(self, passages: list[dict]) -> None:
        return None


class _OfflineServer:
    """The server behind the check's replayer: replay never calls it."""

    async def call_tool(self, name: str, arguments: dict) -> Any:
        raise RuntimeError(f"network call attempted during an offline check: {name}")


class _CountingServer:
    """Counts every call on its way to the replayer, in call order."""

    def __init__(self, inner: ReplayableServer) -> None:
        self.inner = inner
        self.mode = inner.mode
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, arguments: dict) -> Any:
        self.calls.append((name, json.loads(json.dumps(arguments, default=str))))
        return await self.inner.call_tool(name, arguments)


@contextmanager
def no_network() -> Iterator[None]:
    """Fail every httpx request (sync and async) while the block runs."""
    sync_orig = httpx.HTTPTransport.handle_request
    async_orig = httpx.AsyncHTTPTransport.handle_async_request

    def deny_sync(self, request):
        raise RuntimeError(f"offline check: blocked {request.method} {request.url}")

    async def deny_async(self, request):
        raise RuntimeError(f"offline check: blocked {request.method} {request.url}")

    httpx.HTTPTransport.handle_request = deny_sync
    httpx.AsyncHTTPTransport.handle_async_request = deny_async
    try:
        yield
    finally:
        httpx.HTTPTransport.handle_request = sync_orig
        httpx.AsyncHTTPTransport.handle_async_request = async_orig


def check_questions(
    questions: list[dict],
    prompt_store: Any,
    cassette_dir: Path,
    model: BaseModel | None = None,
) -> list[dict]:
    """Per question: {"id", "question", "calls": [(tool, args)] in call
    order, "missing": [(tool, args)] without a cassette in cassette_dir}.

    The calls come from the real plan_node (MockModel, the given prompt
    store) and retrieve_node, so they are exactly what the eval makes. The
    guardrails apply as in graph.iter_pipeline: the question is redacted
    first, a question refused before any model call or by the plan's safety
    check makes no call (graph.route_after_plan ends it before retrieval).
    """
    from qa_agent import guardrails

    model = model or MockModel("eval-draft")
    report: list[dict] = []
    # Every missing cassette is a retrieve warning; here they are the answer.
    retrieve_log = logging.getLogger("qa_agent.nodes.retrieve")
    level = retrieve_log.level
    retrieve_log.setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, no_network():
        store = EvidenceStore(db_path=Path(tmp) / "check.db")
        try:
            for question in questions:
                text = question["question"]
                replayer = ReplayableServer(_OfflineServer(), mode="replay", cassette_dir=cassette_dir)
                counter = _CountingServer(replayer)
                screened = guardrails.screen_question(text)
                if screened.refusal is None:
                    state: dict = {"question": screened.question, "mode": "replay",
                                   "run_id": store.create_run(screened.question, mode="replay",
                                                              origin="eval")}
                    state.update(plan_node(state, model, prompt_store))
                    if not guardrails.safety_refused(state.get("plan")):
                        retrieve_node(state, counter, store, NullIndex())
                report.append({
                    "id": question.get("id"),
                    "question": text,
                    "calls": counter.calls,
                    "missing": list(replayer.stats.missing),
                })
        finally:
            store.close()
            retrieve_log.setLevel(level)
    return report


def missing_by_tool(report: list[dict]) -> dict[str, int]:
    """Unique missing cassettes per tool (a call shared by two questions counts once)."""
    keys: dict[str, set[str]] = {}
    for row in report:
        for tool, args in row["missing"]:
            keys.setdefault(tool, set()).add(cassette_key(tool, args))
    return {tool: len(k) for tool, k in sorted(keys.items())}


def estimated_seconds(need: dict[str, int]) -> float:
    """Lower bound of the recording time from the per-source rate limits."""
    return sum(SECONDS_PER_CALL.get(tool, 0.0) * n for tool, n in need.items())


def format_check_report(report: list[dict]) -> str:
    lines: list[str] = []
    for row in report:
        n_calls, n_missing = len(row["calls"]), len(row["missing"])
        if n_missing:
            names = ", ".join(f"{t}({a.get('query', a)!r})" for t, a in row["missing"])
            lines.append(f"{row['id']}  {n_calls} calls, {n_missing} of {n_calls} missing: {names}")
        else:
            lines.append(f"{row['id']}  {n_calls} calls, 0 missing")
    all_calls = {cassette_key(t, a) for row in report for t, a in row["calls"]}
    need = missing_by_tool(report)
    total_missing = sum(need.values())
    lines.append("")
    lines.append(f"Total: {len(report)} questions, {len(all_calls)} unique calls, {total_missing} missing")
    if need:
        lines.append("Missing per tool: " + ", ".join(f"{t} {n}" for t, n in need.items()))
    return "\n".join(lines)


def openalex_budget() -> dict:
    """{"date", "used", "limit", "remaining", "path"} for today's OpenAlex
    search budget. Read only; an unreadable file counts as unused, as the
    scholar server treats it."""
    from qa_agent.servers import scholar

    path = Path(scholar.OPENALEX_BUDGET_PATH)
    today = scholar._today()
    limit = scholar._openalex_daily_budget()
    used = 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("date") == today:
            used = int(data.get("count") or 0)
    except (OSError, ValueError, TypeError):
        used = 0
    return {"date": today, "used": used, "limit": limit, "remaining": max(0, limit - used), "path": str(path)}
