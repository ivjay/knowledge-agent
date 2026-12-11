"""Retrieve node: fetches from multiple sources, stores, indexes and ranks.

Network calls (each behind a per-source on/off flag,
settings.control.sources_enabled):
- OpenAlex (Tier 1) -- main paper search, once per search term
- Semantic Scholar (Tier 1) -- abstracts, citations, the first two terms
- arXiv (Tier 3) -- preprints, once per run with the first search term
  (its limit is one request per 3 s, so per-term calls only add waiting)
- Europe PMC (Tier 1) -- biomedical literature, the first two terms
- CORE (Tier 1) -- open-access research papers, once per run with the
  first term (anonymous quota: about 10 requests per 10 minutes)
- Wikipedia (Background) -- once per plan background term (at most 3, one
  article each: of the top three hits, the one titled like the term, else
  the first) when state["plan"]["background_terms"] has any, otherwise
  once with the whole question
Plus, locally:
- Library (Tier 1) -- curated educational chunks, never switched off. The
  hybrid index is searched with where=LIBRARY_WHERE ({"source": "library",
  "kind": {"$ne": "run"}}: chunks only, not earlier runs' copies) when
  EvidenceIndex.search accepts a ``where`` filter; otherwise, or when that
  finds nothing, the store's LIKE search is used.

Sources run concurrently in one event loop (one task per source). OpenAlex,
Europe PMC and Wikipedia (PARALLEL_TERM_SOURCES: no limiter of ours) send
their terms side by side; every other source runs its terms one after another behind its
limiter. The library index search runs alongside them in a worker thread;
it encodes the question once and that vector serves the run's other index
searches too. After a serial source's first timeout or HTTP 429 its
remaining terms are not called; they are listed in
retrieval_stats["skipped_calls"] (not tool errors). A timeout is either the
call's deadline or the tool's own httpx timeout (scholar.SourceTimeout,
which fires first against a source that accepts the connection and never
answers, since the tools cut it to just under the deadline); both are
recorded as "TimeoutError: ..." tool errors.

Rate limits and deadlines. When a call will reach the network (scholar mode
live or record, or record_missing without a cassette) retrieve first takes
the source's rate-limit slot (ratelimit.acquire_slot; the tool's own
limiter then lets it through without a second wait), and only then starts
the call's deadline: queueing for a slot is not the source being slow. A
slot more than RETRIEVE_MAX_QUEUE_WAIT seconds away (env, default 30) skips
the call. The deadline is per source (SOURCE_TIMEOUTS: OpenAlex 25 s,
Semantic Scholar 15 s, Europe PMC 8 s, others DEFAULT_SOURCE_TIMEOUT = 10 s;
RETRIEVE_TIMEOUT_<SOURCE> overrides one source, RETRIEVE_SOURCE_TIMEOUT
every source without its own variable). A call still running then is
cancelled and recorded as a tool error; the tools cut their httpx timeouts
to just under it. While CORE's shared cooldown (scholar.core_cooldown_
remaining, after a 429) lasts, CORE calls that would reach the network are
skipped and "core" is listed in skipped_sources; the same holds for
anonymous Semantic Scholar during its shared cooldown (scholar.
s2_cooldown_remaining, 10 minutes after a 429 without a key) and for any
source paused with ratelimit.start_cooldown (Semantic Scholar after a 429
it would not lift). Replay never takes slots and ignores the cooldowns, so
replays stay deterministic.

The step's overall deadline (live mode only; _cut_policy). Once the library
leg and OpenAlex, or any CUT_MIN_SOURCES (3) sources, have answered (a
source has answered when its task is done and at least one of its calls
returned a result; a source whose calls were all skipped, for a cooldown or
a slot too far away, or all failed has not), the
sources still running get CUT_GRACE_SECONDS (3 s, RETRIEVE_CUT_GRACE) more;
nothing runs past HARD_CAP_SECONDS (12 s, RETRIEVE_HARD_CAP) from the start.
Then the remaining source tasks are cancelled (and awaited, so no task is
left behind; the HTTP client is still closed): a call that was in flight is
"cut short" (retrieval_stats["cut_short"] and ["cut_short_calls"]; not a
tool error, and source_health counts it as neither success nor failure), a
planned call not started yet is a skipped call. The library leg is never
cut. Replay, record and record_missing wait for every call, so recordings
are complete and replays deterministic; RETRIEVE_CUT=0 switches the cut off.

Search cache (evidence.search_cache, live mode only). A live call whose
result is cached (7 days, empty results 1 day) is answered from the cache:
no rate-limit slot, no OpenAlex budget, no CORE quota, and not a tool call
(retrieval_stats["cache_hits"]). Successful live results are cached;
failures never are.

Rate limits are the source's, not ours. An HTTP 429 from a source in
RATE_LIMIT_OPTIONAL_SOURCES (Semantic Scholar: it answers 429 even to a
keyed client at a polite pace) is not a tool error when another source
returned papers: it goes to retrieval_stats["rate_limited_calls"] and the
run's tool-call count still includes it. With nothing else returned it
stays a tool error. Every other failure, including other sources' 429s,
is a tool error. The step closes
its event loop's HTTP client when the calls are done.

Results are merged in a fixed order -- source order, then term order, with
the library before Wikipedia -- so deduplication (first title wins) and
ranking do not depend on which call finished first.

Every passage is stored in one batch (store.add_passages) and indexed under
this run's id, then the run's passages are ranked with the hybrid index
against the question, reusing the question's vector from the library leg:
a search with top_k = RETRIEVE_TOP_K + text-less count ranks the draft's
candidates (reciprocal-rank fusion over longer legs is not prefix-stable,
so a longer search would change them), and, when the run has more passages
than that, a second search over all of them gives the recall ranking. The
top RETRIEVE_TOP_K (env, default 12) are candidates for
state["passages"],
after the named papers (a paper whose whole title the question or a search
term names, with text) which go first.
select_relevant_passages then drops off-topic ones (a weak vector match, no
plan concept term, or an application paper whose title subject is outside
the question's vocabulary), always keeping the RELEVANCE_FLOOR best by
vector score; RETRIEVE_RELEVANCE_FILTER=0 switches it off. Passages
without text (papers with no abstract) never reach the draft, because no
claim resting on them can pass the span check. All passages stay in the
store, so the citation check still resolves any id.

Tool failures are never fatal: each is logged, appended to
state["tool_errors"] as {"tool", "args", "error", "status"} (in call order)
and counted on the Langfuse span. "error" names the real cause: the
scholar's SourceError ("SourceError: core: unexpected response (HTTP
429)") is unwrapped from the MCP ToolError around it, and "status" is its
HTTP status (None when there was no response or the failure was not a
SourceError). In replay mode a missing cassette is such a failure, and it
also adds retrieval_stats["retrieval_note"] = NO_RECORDING_NOTE (the key is
present only then).

state["retrieval_stats"] is the step's retrieval record (JSON-safe, no
passage text):
{"question": str, "search_terms": [...], "background_terms": [...],
 "top_k": int, "rrf_k": int (the index default the ranking used),
 "per_source": {source: stored count}, "per_term": {query: stored count},
 "term_counts": {query: {source: stored count}},
 "retrieved_count": int (passages stored), "textless_count": int,
 "textless_dropped": [passage ids stored without text, never drafted],
 "ranked": [{"id", "rank", "rrf_score", "score", "vector_rank",
   "vector_score", "bm25_rank", "bm25_score", "kept"}] -- every text-bearing
   passage the index returned, in RRF order; kept = handed to the draft
   (a named paper the index did not return is listed in unranked_ids),
 "unranked_ids": [text-bearing passage ids the index did not return],
 "library_mode": "hybrid" | "like" | "none", "library_count": int,
 "skipped_sources": [...] -- switched off, or CORE during its cooldown,
 "skipped_calls": [{"tool", "args", "source", "reason"}] -- planned calls
   not made (after the source's timeout or 429, cooldown, slot too far),
 "rate_limited_calls": [{"tool", "args", "source", "error", "status"}] --
   optional sources' 429s while other sources answered (not tool errors),
 "tool_calls": int -- calls made, "calls_by_source": {source: calls made}
   (search-cache hits and skipped calls are not calls; cut-short ones are),
 "cache_hits": {source: calls the search cache answered},
 "cut_short": {source: in-flight calls the overall deadline cancelled},
 "cut_short_calls": [{"tool", "args", "source", "seconds"}],
 "call_timings": [{"source", "tool", "query", "seconds", "outcome"}] -- every
   planned call in call order; seconds from the request (after the slot) to
   its end, None when no request was made; outcome "ok", "error",
   "timeout", "rate_limited", "skipped", "cut_short" or "cache_hit",
 "store_seconds", "rank_seconds": float -- after the fetch: storing and
   indexing the passages (embedding them included), then searching and
   ranking them,
 "fetch_seconds": float -- the network phase, wall clock,
 "scholar_mode": the scholar's mode ("live", "replay", ...) or None,
 "tool_errors": [{"tool", "args", "error", "status"}],
 "raw_samples": {source: {"passage_id": id, "raw": {field: value}}} -- the
   first stored record of each source as the tool returned it, values cut
   to RAW_SAMPLE_MAX_CHARS characters,
 "relevance_filter": {"enabled", "floor", "min_best", "min_ratio", "subject_max_ratio",
   "best_score", "dropped": [{"id", "reason", "score", "ratio"[, "subject"][, "named"]}],
   "kept_named": [...]}
   -- passages of the top RETRIEVE_TOP_K kept from the draft (kept=False),
 "named_papers": [{"id", "title", "source", "has_text", "kept"}] -- papers
   whose whole title the question or a search term names (see named_papers),
 "recall_ranking": [passage ids] -- every stored scholarly passage (no
   library, no Wikipedia) of the run: named papers the relevance filter
   kept, then the index's ranking of the whole run (searched apart from the
   draft's top_k search, so non-scholarly hits never shorten it), text-less
   ones included; the eval's recall@10 reads it,
 "retrieval_note": str -- only when a replayed call had no cassette}.
"""

from __future__ import annotations

import asyncio
import html
import inspect
import json
import logging
import math
import os
import re
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from langfuse import get_client, observe
from mcp.server.mcpserver.exceptions import ToolError

from qa_agent import guardrails
from qa_agent.config import get_settings
from qa_agent.evidence import search_cache
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import get_tier
from qa_agent.harness.record import cassette_path
from qa_agent.harness.replay import MissingCassetteError, ReplayableServer
from qa_agent.servers import ratelimit, scholar as scholar_tools

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 12
_LOG_ARGS_MAX = 200
# EvidenceIndex.search's default reciprocal-rank-fusion constant.
RRF_K = 60
RAW_SAMPLE_MAX_CHARS = 300
# retrieval_stats["retrieval_note"] when replay had no cassette for a call.
NO_RECORDING_NOTE = "No recording for this question; switch to live or record."

# (source name, scholar tool, max_results) called per search term, in order;
# MAX_TERMS caps how many terms a source gets.
TERM_SOURCES: tuple[tuple[str, str, int], ...] = (
    ("openalex", "search_papers", 5),
    ("semantic_scholar", "search_semantic_scholar", 5),
    ("arxiv", "search_arxiv", 3),
    ("europe_pmc", "search_europe_pmc", 3),
    ("core", "search_core", 3),
)
# Terms per run for the rate-limited sources (the first N search terms);
# a source not listed gets every term.
MAX_TERMS: dict[str, int] = {"arxiv": 1, "core": 1, "semantic_scholar": 2, "europe_pmc": 2}
# Called once with the original question when the plan names no background terms.
QUESTION_SOURCES: tuple[tuple[str, str, int], ...] = (
    ("wikipedia", "search_wikipedia", 3),
)
SWITCHABLE_SOURCES: tuple[str, ...] = tuple(s for s, _, _ in TERM_SOURCES + QUESTION_SOURCES)
_QUESTION_SOURCE_NAMES: frozenset[str] = frozenset(s for s, _, _ in QUESTION_SOURCES)
# Scholar tool name -> source name (source_health and the console read it).
TOOL_SOURCES: dict[str, str] = {tool: source for source, tool, _ in TERM_SOURCES + QUESTION_SOURCES}

MAX_BACKGROUND_TERMS = 3
# Hits fetched per background term; one is kept (_pick_background).
BACKGROUND_MAX_RESULTS = 3
DEFAULT_SOURCE_TIMEOUT = 10.0
# Per-source call deadlines (seconds, from the granted rate-limit slot);
# sources not listed get DEFAULT_SOURCE_TIMEOUT.
# Europe PMC: 8 s. It timed out at 15 s on 9 of 9 live runs (2026-12-07)
# while searching full text; over titles and abstracts (scholar.
# _europe_pmc_query) searches answered in 0.8 to 10 s (2026-12-08). When the
# service is slow no deadline saves the call, so a shorter one caps the wait.
SOURCE_TIMEOUTS: dict[str, float] = {"openalex": 25.0, "europe_pmc": 8.0, "semantic_scholar": 15.0}
# Sources without a rate limiter of ours: their terms are sent side by side.
# Semantic Scholar, arXiv and CORE keep one term at a time behind their limiters.
PARALLEL_TERM_SOURCES: frozenset[str] = frozenset({"openalex", "europe_pmc", "wikipedia"})
# The step's overall deadline (live mode only, see _cut_policy): once the
# library leg and OpenAlex, or any CUT_MIN_SOURCES sources, have returned,
# the others get CUT_GRACE_SECONDS more (RETRIEVE_CUT_GRACE); no source runs
# past HARD_CAP_SECONDS from the start (RETRIEVE_HARD_CAP). RETRIEVE_CUT=0
# switches the cut off.
CUT_GRACE_SECONDS = 3.0
HARD_CAP_SECONDS = 12.0
CUT_MIN_SOURCES = 3
# Sources whose HTTP 429 is not a tool error while other sources answered.
RATE_LIMIT_OPTIONAL_SOURCES: frozenset[str] = frozenset({"semantic_scholar"})
# Longest wait for a rate-limit slot before the call is skipped.
DEFAULT_MAX_QUEUE_WAIT = 30.0
LIBRARY_TOP_K = 5
# Earlier runs' library passages are indexed with source "library" too (and
# a run_id); they are skipped, so the filtered search asks for extra hits:
# LIBRARY_TOP_K * 3 first, LIBRARY_TOP_K * 20 when run copies of popular
# chunks filled that page (every repeat of a question adds another copy).
_LIBRARY_OVERFETCH = (3, 20)
# The library leg's index filter. Every run indexes its library passages
# again with kind "run"; without this clause those copies pile up with each
# run, crowd the filtered search and shift its BM25 statistics, so the
# chunks a question gets drift as the store grows. Chunks ingested before
# "kind" existed have none and still match ($ne keeps a missing key); so do
# copies from before kind "run" existed, which the run_id check and the
# overfetch above still skip.
LIBRARY_WHERE: dict = {"source": "library", "kind": {"$ne": "run"}}


def _run_async(coro):
    """Run an async coroutine handling existing event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, coro).result()
    else:
        return asyncio.run(coro)


def _short(args: dict) -> str:
    text = json.dumps(args, sort_keys=True, default=str)
    return text if len(text) <= _LOG_ARGS_MAX else text[:_LOG_ARGS_MAX] + "..."


@dataclass(frozen=True)
class _Call:
    """One scholar tool call; the list position fixes the merge order."""

    source: str
    tool: str
    query: str
    max_results: int

    @property
    def args(self) -> dict:
        return {"query": self.query, "max_results": self.max_results}


def _unique_strings(values: Any, limit: int | None = None) -> list[str]:
    """Stripped, non-empty strings, deduplicated case-insensitively, in order."""
    if not isinstance(values, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(text)
        if limit is not None and len(out) >= limit:
            break
    return out


def _background_terms(state: dict) -> list[str]:
    """state["plan"]["background_terms"], capped; [] when there is no usable plan."""
    plan = state.get("plan")
    if not isinstance(plan, dict):
        return []
    return _unique_strings(plan.get("background_terms"), MAX_BACKGROUND_TERMS)


def _plan_calls(
    question: str,
    search_terms: list[str],
    background_terms: list[str],
    enabled: dict[str, bool],
) -> list[_Call]:
    """Every network call of this step, in merge order (source, then term)."""
    calls: list[_Call] = []
    for source, tool, max_results in TERM_SOURCES:
        if not enabled[source]:
            continue
        cap = MAX_TERMS.get(source)
        terms = search_terms[:cap] if cap is not None else search_terms
        calls.extend(_Call(source, tool, term, max_results) for term in terms)
    for source, tool, max_results in QUESTION_SOURCES:
        if not enabled[source]:
            continue
        if background_terms:
            calls.extend(_Call(source, tool, term, BACKGROUND_MAX_RESULTS) for term in background_terms)
        else:
            calls.append(_Call(source, tool, question, max_results))
    return calls


def _search_accepts(index: Any, name: str) -> bool:
    """True when index.search declares a parameter called ``name``."""
    try:
        return name in inspect.signature(index.search).parameters
    except (TypeError, ValueError, AttributeError):
        return False


def _index_supports_where(index: EvidenceIndex) -> bool:
    """True when index.search declares a ``where`` parameter."""
    return _search_accepts(index, "where")


def _encode_question(index: Any, question: str) -> Any:
    """The question's embedding for every search of this run (one encoding),
    or None when the index cannot take one (each search then encodes)."""
    encode = getattr(index, "encode_query", None)
    if not callable(encode) or not _search_accepts(index, "query_embedding"):
        return None
    try:
        return encode(question)
    except Exception as exc:  # noqa: BLE001 - each search can still encode
        logger.warning("Encoding the question failed: %s: %s", type(exc).__name__, exc)
        return None


def _embedding_kwargs(index: Any, embedding: Any) -> dict:
    """{"query_embedding": embedding} when there is one and search takes it."""
    if embedding is None or not _search_accepts(index, "query_embedding"):
        return {}
    return {"query_embedding": embedding}


def _library_index_hits(index: EvidenceIndex, question: str, embedding: Any = None) -> list[dict] | None:
    """Library chunks from the hybrid index, or None when it cannot filter.

    Runs in a worker thread, next to the network calls. Hits carrying a
    run_id are passages an earlier run stored, not library chunks.
    ``embedding`` is the question's vector when already computed.
    """
    if not _index_supports_where(index):
        return None
    extra = _embedding_kwargs(index, embedding)
    chunks: list[dict] = []
    for factor in _LIBRARY_OVERFETCH:
        want = LIBRARY_TOP_K * factor
        hits = list(index.search(question, top_k=want, where=dict(LIBRARY_WHERE), **extra) or [])
        chunks = [h for h in hits if isinstance(h, dict) and h.get("id") and not h.get("run_id")]
        if len(chunks) >= LIBRARY_TOP_K or len(hits) < want:
            break
    return chunks[:LIBRARY_TOP_K]


def _env_seconds(name: str) -> float | None:
    """A positive, finite number of seconds from the env; None when unset or invalid."""
    raw = os.getenv(name, "")
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _source_timeout(source: str | None = None) -> float:
    """A source's call deadline in seconds: RETRIEVE_TIMEOUT_<SOURCE>, else
    RETRIEVE_SOURCE_TIMEOUT, else SOURCE_TIMEOUTS / DEFAULT_SOURCE_TIMEOUT.
    Empty, invalid, non-finite or <= 0 values are ignored."""
    if source:
        value = _env_seconds(f"RETRIEVE_TIMEOUT_{source.upper()}")
        if value is not None:
            return value
    value = _env_seconds("RETRIEVE_SOURCE_TIMEOUT")
    if value is not None:
        return value
    return SOURCE_TIMEOUTS.get(source or "", DEFAULT_SOURCE_TIMEOUT)


def _max_queue_wait() -> float:
    """RETRIEVE_MAX_QUEUE_WAIT seconds (default 30); 0 is allowed."""
    raw = os.getenv("RETRIEVE_MAX_QUEUE_WAIT", "").strip()
    if not raw:
        return DEFAULT_MAX_QUEUE_WAIT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_MAX_QUEUE_WAIT
    return value if math.isfinite(value) and value >= 0 else DEFAULT_MAX_QUEUE_WAIT


@dataclass(frozen=True)
class _Skipped:
    """A planned call that was not made, and why."""

    reason: str
    cooldown: bool = False


_UNSET = object()


@dataclass(frozen=True)
class _CutShort:
    """A call still running when the step's overall deadline cut its source
    off: cancelled after ``seconds``. Not a tool error and not a failure."""

    reason: str
    seconds: float | None = None


@dataclass(frozen=True)
class _CutPolicy:
    """The step's overall deadline: ``grace`` seconds once enough sources
    answered, never more than ``cap`` seconds in all."""

    grace: float
    cap: float


def _cut_policy(scholar: Any) -> _CutPolicy | None:
    """The overall deadline for this scholar, or None (no cut). Live mode
    only: replay is fast and must stay deterministic, and record /
    record_missing must record every call."""
    if getattr(scholar, "mode", None) != "live":
        return None
    if os.getenv("RETRIEVE_CUT", "").strip().lower() in {"0", "false", "no", "off"}:
        return None
    grace = _env_seconds("RETRIEVE_CUT_GRACE")
    cap = _env_seconds("RETRIEVE_HARD_CAP")
    return _CutPolicy(grace=CUT_GRACE_SECONDS if grace is None else grace,
                      cap=HARD_CAP_SECONDS if cap is None else cap)


def _cached_result(scholar: Any, call: _Call) -> list | None:
    """The search cache's result for this call (live mode only), or None."""
    if not search_cache.active(getattr(scholar, "mode", None)):
        return None
    return search_cache.get(call.tool, call.args)


def _cache_result(scholar: Any, call: _Call, result: Any) -> None:
    """Keep a live call's successful result (search_cache.put refuses failures)."""
    if search_cache.active(getattr(scholar, "mode", None)):
        search_cache.put(call.tool, call.args, result)


def _would_hit_network(scholar: Any, call: _Call) -> bool:
    """True when this call reaches the source: scholar mode live (unless the
    search cache has the result) or record, or record_missing without a
    cassette. Replay (and a stub with no mode) never does."""
    if _cached_result(scholar, call) is not None:
        return False
    return _reaches_source(scholar, call)


def _reaches_source(scholar: Any, call: _Call) -> bool:
    """_would_hit_network without the search cache."""
    mode = getattr(scholar, "mode", None)
    if mode in ("live", "record"):
        return True
    if mode != "record_missing":
        return False
    folder = getattr(scholar, "cassette_dir", None)
    if folder is None:
        folder = getattr(getattr(scholar, "inner", None), "cassette_dir", None)
    try:
        return not cassette_path(call.tool, call.args, folder).exists()
    except OSError:
        return True


def _source_error(exc: BaseException) -> "scholar_tools.SourceError | None":
    """The scholar SourceError behind an exception (the MCP server wraps it
    in a ToolError with it as __cause__), or None."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, scholar_tools.SourceError):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _describe_error(exc: BaseException) -> tuple[str, int | None]:
    """("<Type>: <message>", HTTP status or None) naming the real cause."""
    if isinstance(exc, TimeoutError):  # the deadline, or the tool's httpx timeout
        return f"TimeoutError: {exc}", None
    src = _source_error(exc)
    if src is not None:
        return f"{type(src).__name__}: {src}", src.status
    # An MCP wrapper around an unexpected crash says only "Error executing
    # tool <name>"; its cause says what happened.
    if isinstance(exc, ToolError) and exc.__cause__ is not None:
        return _describe_error(exc.__cause__)
    return f"{type(exc).__name__}: {exc}", None


def _stops_source(result: Any) -> bool:
    """A timeout or an HTTP 429: the source's remaining terms are skipped."""
    if isinstance(result, _Skipped):
        return True
    if not isinstance(result, BaseException):
        return False
    if isinstance(result, TimeoutError):
        return True
    src = _source_error(result)
    return src is not None and (src.status == 429 or isinstance(src, scholar_tools.SourceTimeout))


def _cooldown_skip(call: _Call) -> _Skipped | None:
    """A skip when the call's source is paused after a rate limit: CORE's
    or anonymous Semantic Scholar's shared cooldown file, or the process's
    ratelimit cooldown."""
    if call.source == "core":
        left = scholar_tools.core_cooldown_remaining()
        if left > 0:
            return _Skipped(f"CORE cooldown after a rate limit ({left:.0f} s left)", cooldown=True)
    if call.source == "semantic_scholar":
        left = scholar_tools.s2_cooldown_remaining()
        if left > 0:
            return _Skipped(f"Semantic Scholar shared cooldown after an anonymous rate limit "
                            f"({left:.0f} s left)", cooldown=True)
    left = ratelimit.cooldown_remaining(call.source)
    if left > 0:
        return _Skipped(f"{call.source} cooldown after a rate limit ({left:.0f} s left)", cooldown=True)
    return None


async def _call_one(scholar: ReplayableServer, call: _Call, timeout: float,
                    max_wait: float | None = None, info: dict | None = None) -> Any:
    """One tool call. A live call the search cache has is answered from it
    (no slot, no request). A call that reaches the network first takes its
    source's rate-limit slot (or is skipped: a cooldown, slot more than
    ``max_wait`` s away); its deadline of ``timeout`` seconds starts once
    the slot is granted. ``info`` (when given) receives "cache_hit",
    "started" (perf_counter at the request) and "seconds" (its duration)."""
    info = {} if info is None else info
    cached = _cached_result(scholar, call)
    if cached is not None:
        info.update(cache_hit=True, seconds=0.0)
        return cached
    if _reaches_source(scholar, call):
        skip = _cooldown_skip(call)
        if skip is not None:
            return skip
        if not await ratelimit.acquire_slot(call.source, max_wait=max_wait):
            wait = ratelimit.slot_wait(call.source)
            return _Skipped(f"rate limit: next {call.source} slot in {wait:.0f} s")
    ratelimit.start_deadline(timeout)
    started = info["started"] = time.perf_counter()
    try:
        result = await asyncio.wait_for(scholar.call_tool(call.tool, call.args), timeout)
    except asyncio.TimeoutError:
        raise TimeoutError(f"no reply within {timeout:g} s") from None
    except Exception as exc:
        src = _source_error(exc)
        if isinstance(src, scholar_tools.SourceTimeout):
            # httpx gave up just before the deadline: the same timeout.
            raise TimeoutError(str(src)) from exc
        raise
    finally:
        info["seconds"] = round(time.perf_counter() - started, 3)
        ratelimit.clear_deadline()
        ratelimit.clear_granted()
    _cache_result(scholar, call, result)
    return result


async def _run_call(scholar: ReplayableServer, i: int, call: _Call, timeout: float,
                    max_wait: float | None, results: list[Any], infos: list[dict]) -> Any:
    """One call; its result (or exception) goes to results[i] and is returned."""
    try:
        result = await _call_one(scholar, call, timeout, max_wait, infos[i])
    except Exception as exc:  # noqa: BLE001 - recorded as a tool error
        result = exc
    results[i] = result
    return result


async def _run_source(
    scholar: ReplayableServer,
    items: list[tuple[int, _Call]],
    timeout: float,
    max_wait: float | None,
    results: list[Any],
    infos: list[dict] | None = None,
) -> None:
    """One source's calls. A source in PARALLEL_TERM_SOURCES sends its terms
    side by side; any other runs them in term order and, after a timeout or
    429 (or a skipped slot), skips the rest. Results go to their call
    positions, call details to ``infos`` (see _call_one)."""
    if infos is None:
        infos = [{} for _ in results]
    if len(items) > 1 and items[0][1].source in PARALLEL_TERM_SOURCES:
        await asyncio.gather(*(_run_call(scholar, i, call, timeout, max_wait, results, infos)
                               for i, call in items))
        return
    stop: _Skipped | None = None
    for i, call in items:
        if stop is not None:
            results[i] = stop
            continue
        result = await _run_call(scholar, i, call, timeout, max_wait, results, infos)
        if _stops_source(result):
            stop = result if isinstance(result, _Skipped) else _Skipped(
                f"skipped after {_describe_error(result)[0][:200]}"
            )


async def _close_http_client() -> None:
    try:
        await scholar_tools.close_loop_client()
    except Exception as exc:  # noqa: BLE001 - closing must never fail the step
        logger.debug("Closing the scholar HTTP client failed: %s", exc)


def _enough_answered(tasks: dict[str, asyncio.Future], library: asyncio.Future,
                     by_source: dict[str, list[tuple[int, Any]]], results: list[Any]) -> bool:
    """The library leg and OpenAlex have answered, or CUT_MIN_SOURCES sources
    have. A source has answered when its task is done and one of its calls
    returned a result (a list, empty or not): all skips or all failures are
    not an answer, so they never start the grace."""
    answered = {
        source for source, task in tasks.items()
        if task.done() and any(isinstance(results[i], list) for i, _call in by_source.get(source, []))
    }
    return (library.done() and "openalex" in answered) or len(answered) >= CUT_MIN_SOURCES


async def _wait_for_sources(tasks: dict[str, asyncio.Future], library: asyncio.Future,
                            policy: _CutPolicy | None,
                            by_source: dict[str, list[tuple[int, Any]]] | None = None,
                            results: list[Any] | None = None) -> None:
    """Wait until every source task is done, or (with a policy) until the
    grace after _enough_answered or the hard cap ends, whichever is first.
    The library leg is watched (it starts the grace), never cut. by_source
    and results (the calls' positions and results) tell which sources have
    answered; without them no source counts as answered."""
    pending = {task for task in tasks.values() if not task.done()}
    if not pending:
        return
    if policy is None:
        await asyncio.wait(pending)
        return
    loop = asyncio.get_running_loop()
    hard_end = loop.time() + policy.cap
    grace_end: float | None = None
    while pending:
        if grace_end is None and _enough_answered(tasks, library, by_source or {}, results or []):
            grace_end = loop.time() + policy.grace
        end = hard_end if grace_end is None else min(hard_end, grace_end)
        left = end - loop.time()
        if left <= 0:
            return
        watch = set(pending)
        if grace_end is None and not library.done():
            watch.add(library)
        done, _ = await asyncio.wait(watch, timeout=left, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            return
        pending = {task for task in pending if not task.done()}


def _library_leg(index: EvidenceIndex, question: str, extras: dict) -> list[dict] | None:
    """The library index search (worker thread). Encodes the question first
    and leaves the vector in extras["embedding"] for the run's other searches."""
    embedding = _encode_question(index, question)
    extras["embedding"] = embedding
    return _library_index_hits(index, question, embedding)


async def _gather_all(
    scholar: ReplayableServer,
    calls: list[_Call],
    index: EvidenceIndex,
    question: str,
    timeout: float | dict[str, float],
    max_wait: float | None = None,
    extras: dict | None = None,
) -> tuple[list[Any], Any]:
    """Run every source and the library index search concurrently.

    Results come back in ``calls`` order; an exception (a call cut off at
    its source's deadline raises TimeoutError) is returned in place of its
    result, never raised, and a call that was not made is a ``_Skipped``.
    ``timeout`` is one deadline for every source or {source: seconds}.

    In live mode the step's overall deadline (_cut_policy) applies: the
    sources still running are cancelled; a call that was in flight comes
    back as ``_CutShort``, one not started yet as ``_Skipped``. Every task
    is finished and the loop's HTTP client closed before this returns.
    ``extras`` (when given) receives "infos" (per call, see _call_one),
    "embedding" (the question's vector, or None) and "cut_sources".
    """
    extras = {} if extras is None else extras
    results: list[Any] = [_UNSET] * len(calls)
    infos: list[dict] = [{} for _ in calls]
    extras["infos"] = infos
    by_source: dict[str, list[tuple[int, _Call]]] = {}
    for i, call in enumerate(calls):
        by_source.setdefault(call.source, []).append((i, call))

    def deadline(source: str) -> float:
        if isinstance(timeout, dict):
            return float(timeout.get(source, DEFAULT_SOURCE_TIMEOUT))
        return float(timeout)

    library = asyncio.ensure_future(asyncio.to_thread(_library_leg, index, question, extras))
    tasks = {source: asyncio.ensure_future(_run_source(scholar, items, deadline(source), max_wait,
                                                       results, infos))
             for source, items in by_source.items()}
    try:
        await _wait_for_sources(tasks, library, _cut_policy(scholar), by_source, results)
    finally:
        cut = [source for source, task in tasks.items() if not task.done()]
        for task in tasks.values():
            task.cancel()  # a no-op for a finished task
        outcomes = await asyncio.gather(*tasks.values(), return_exceptions=True)
        cut_at = time.perf_counter()
        library_result = (await asyncio.gather(library, return_exceptions=True))[0]
        await _close_http_client()
    extras["cut_sources"] = cut
    for (source, items), outcome in zip(by_source.items(), outcomes):
        if source in cut:
            for i, call in items:
                if results[i] is not _UNSET:
                    continue
                started = infos[i].get("started")
                if started is None:
                    results[i] = _Skipped("cut short: the step's overall deadline passed first")
                else:
                    seconds = round(cut_at - started, 3)
                    infos[i]["seconds"] = seconds
                    results[i] = _CutShort(f"cut short after {seconds:g} s: the step's overall "
                                           "deadline passed", seconds)
            continue
        _reraise_fatal(outcome)
        if isinstance(outcome, BaseException):
            for i, _call in items:
                if results[i] is _UNSET:
                    results[i] = outcome
    return [None if r is _UNSET else r for r in results], library_result


def _pick_background(papers: list[dict], term: str) -> list[dict]:
    """The article named by the term among a background term's hits, else
    the first hit (Wikipedia's search does not always rank it first)."""
    wanted = _title_key(term)
    for paper in papers:
        if _title_key(paper.get("title")) == wanted:
            return [paper]
    return papers[:1]


def _title_key(value: Any) -> str:
    return " ".join(str(value or "").replace("_", " ").split()).casefold()


def _reraise_fatal(result: Any) -> None:
    if isinstance(result, (KeyboardInterrupt, SystemExit)):
        raise result


def _papers_from(
    result: Any, call: _Call, errors: list[dict], skipped: list[dict] | None = None,
    rate_limited: list[dict] | None = None, cut_short: list[dict] | None = None,
) -> list[dict]:
    """A tool result as a list of papers; failures are recorded, never raised.

    Errors (exceptions, including the replayer's FileNotFoundError for a
    missing cassette, and {"error": ...} replies) are logged and appended
    to ``errors``; a call that was not made (``_Skipped``) goes to
    ``skipped``; a call the step's deadline cancelled (``_CutShort``) goes
    to ``cut_short``. When ``rate_limited`` is given, an HTTP 429 from a
    source in RATE_LIMIT_OPTIONAL_SOURCES goes there instead of ``errors``.
    """
    _reraise_fatal(result)
    if isinstance(result, _CutShort):
        logger.info("Tool %s(%s) %s", call.tool, _short(call.args), result.reason)
        if cut_short is not None:
            cut_short.append({"tool": call.tool, "args": call.args, "source": call.source,
                              "seconds": result.seconds})
        return []
    if isinstance(result, _Skipped):
        logger.info("Tool %s(%s) skipped: %s", call.tool, _short(call.args), result.reason)
        if skipped is not None:
            skipped.append({"tool": call.tool, "args": call.args, "source": call.source,
                            "reason": result.reason})
        return []
    if isinstance(result, BaseException):
        error, status = _describe_error(result)
        if rate_limited is not None and _is_optional_rate_limit(call, result):
            logger.info("Tool %s(%s) rate limited by the source: %s", call.tool, _short(call.args), error[:300])
            rate_limited.append({"tool": call.tool, "args": call.args, "source": call.source,
                                 "error": error, "status": status})
            return []
        _record_error(errors, call.tool, call.args, error, status)
        return []
    if isinstance(result, list):
        return [p for p in result if isinstance(p, dict)]
    if isinstance(result, dict) and result.get("error"):
        _record_error(errors, call.tool, call.args, str(result["error"]))
    return []


def _is_optional_rate_limit(call: _Call, result: BaseException) -> bool:
    """An HTTP 429 from a source whose rate limits are not tool errors."""
    if call.source not in RATE_LIMIT_OPTIONAL_SOURCES:
        return False
    src = _source_error(result)
    return src is not None and src.status == 429


def _other_sources_answered(calls: list[_Call], results: list[Any]) -> bool:
    """True when a source outside RATE_LIMIT_OPTIONAL_SOURCES returned papers."""
    return any(
        isinstance(result, list) and any(isinstance(p, dict) for p in result)
        for call, result in zip(calls, results)
        if call.source not in RATE_LIMIT_OPTIONAL_SOURCES
    )


def _record_error(errors: list[dict] | None, tool: str, args: dict, error: str,
                  status: int | None = None) -> None:
    logger.warning("Tool %s(%s) failed: %s", tool, _short(args), error[:500])
    if errors is not None:
        errors.append({"tool": tool, "args": args, "error": error, "status": status})


def _enabled_sources() -> dict[str, bool]:
    """Per-source flags from settings; a source missing from the map is on."""
    try:
        flags = dict(get_settings().control.sources_enabled or {})
    except Exception:  # noqa: BLE001 - settings trouble must not block retrieval
        logger.warning("Could not read sources_enabled; treating every source as enabled")
        flags = {}
    return {s: bool(flags.get(s, True)) for s in SWITCHABLE_SOURCES}


def _top_k() -> int:
    raw = os.getenv("RETRIEVE_TOP_K", "")
    try:
        value = int(raw) if raw.strip() else DEFAULT_TOP_K
    except ValueError:
        logger.warning("RETRIEVE_TOP_K=%r is not an integer; using %d", raw, DEFAULT_TOP_K)
        return DEFAULT_TOP_K
    return value if value > 0 else DEFAULT_TOP_K


# Formatting tags publishers put in titles and abstracts: inline ones vanish,
# block ones become a space. Any other tag stays as text (it is data).
_INLINE_TAG_RE = re.compile(
    r"</?(?:i|b|u|em|strong|sub|sup|italic|bold|underline|sc|tt|span|a)(?:\s[^<>]*)?>", re.I)
_BLOCK_TAG_RE = re.compile(
    r"</?(?:p|br|div|title|sec|h[1-6]|ul|ol|li|label|abstract|jats:[a-z-]+)(?:\s[^<>]*)?/?>", re.I)


def _plain(text: Any) -> str:
    """Source text without formatting tags or HTML entities (Europe PMC
    abstracts carry both), so a quoted span is found in it. Text with
    neither is unchanged."""
    text = str(text or "").strip()
    if "<" not in text and "&" not in text:
        return text
    text = _BLOCK_TAG_RE.sub(" ", _INLINE_TAG_RE.sub("", text))
    return " ".join(html.unescape(text).split())


def _store_passage(
    store: EvidenceStore,
    run_id: str,
    source: str,
    paper: dict,
    seen_titles: set[str],
) -> dict | None:
    """A paper as a passage dict, or None for a duplicate title. Nothing is
    written yet: the store row waits under "_row" for _persist_passages
    (one batch per run); "id" is None until then."""
    title = _plain(paper.get("title"))
    if not title or title.lower() in seen_titles:
        return None
    seen_titles.add(title.lower())

    text = _plain(paper.get("abstract"))
    tier = get_tier(source)
    authors = _author_list(paper.get("authors"))
    url = (
        paper.get("url")
        or paper.get("download_url")
        or (f"https://doi.org/{paper['doi']}" if paper.get("doi") else None)
    )
    venue = _venue_of(source, paper)

    row = {
        "source": source,
        "tier": tier,
        "title": title,
        "text": text,
        "doi": paper.get("doi"),
        "url": url,
        "authors": json.dumps(authors),
        "year": paper.get("publication_year"),
        "cited_by_count": paper.get("cited_by_count", 0),
    }

    # State dict: authors stay a list here (stored as JSON in the DB).
    return {
        "_row": row,
        "id": None,
        "source": source,
        "tier": tier,
        "title": title,
        "text": text,
        "doi": paper.get("doi"),
        "url": url,
        "authors": authors,
        "venue": venue,
        "year": paper.get("publication_year"),
        "cited_by_count": paper.get("cited_by_count", 0),
    }


def _persist_passages(store: EvidenceStore, run_id: str, passages: list[dict]) -> None:
    """Write the run's passages in one transaction (store.add_passages) and
    give each its id; a store without add_passages gets them one by one."""
    rows = [p.pop("_row") for p in passages]
    if not rows:
        return
    add_many = getattr(store, "add_passages", None)
    if callable(add_many):
        ids = add_many(run_id, rows)
    else:
        ids = [store.add_passage(run_id=run_id, **row) for row in rows]
    for passage, pid in zip(passages, ids):
        passage["id"] = pid


def _call_outcome(result: Any, info: dict) -> str:
    """One word for a call's fate in retrieval_stats["call_timings"]."""
    if info.get("cache_hit"):
        return "cache_hit"
    if isinstance(result, _CutShort):
        return "cut_short"
    if isinstance(result, _Skipped):
        return "skipped"
    if isinstance(result, TimeoutError):
        return "timeout"
    if isinstance(result, BaseException):
        src = _source_error(result)
        return "rate_limited" if src is not None and src.status == 429 else "error"
    if isinstance(result, dict) and result.get("error"):
        return "error"
    return "ok"


def _author_list(raw: Any) -> list[str]:
    """Normalise authors to a list of names (accepts a JSON string)."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = [raw] if raw.strip() else []
    if not isinstance(raw, list):
        return []
    return [str(a) for a in raw if a]


def _venue_of(source: str, paper: dict) -> str | None:
    """Journal / venue display name when the source provides one.

    OpenAlex and Europe PMC put it under "source", Semantic Scholar under
    "venue". Wikipedia's "source" field is just the source name, so it is
    not a venue.
    """
    for key in ("venue", "journal", "source"):
        value = paper.get(key)
        if isinstance(value, str) and value.strip() and value.strip().lower() != source:
            return value.strip()
    return None


def _index_document(p: dict) -> str:
    """Text the index embeds for a passage.

    Passages with an abstract are indexed as "title. abstract". A passage
    without one (common for canonical papers in OpenAlex) is indexed as
    its title plus venue and year, so it is still retrievable by name. The
    state passage keeps its stored empty text: the draft sees the title
    and can cite the paper, and the verifier's span check keeps it from
    supporting any factual claim on its own.
    """
    title = (p.get("title") or "").strip()
    text = (p.get("text") or "").strip()
    if text:
        return f"{title}. {text}"
    extras = " ".join(str(x) for x in (p.get("venue"), p.get("year")) if x)
    return f"{title}. {extras}" if extras else title


def _index_entry(run_id: str, p: dict) -> dict:
    return {
        "id": p["id"],
        "text": _index_document(p),
        "kind": "run",
        "run_id": run_id,
        "source": p.get("source"),
        "tier": p.get("tier"),
        "title": p.get("title"),
        "year": p.get("year"),
        "doi": p.get("doi"),
    }


def _search_run(index: EvidenceIndex, question: str, run_id: str, top_k: int,
                embedding: Any = None) -> list[dict]:
    """The hybrid index's hits for this run's passages ([] on failure).
    ``embedding`` is the question's vector when already computed."""
    try:
        hits = index.search(question, top_k=top_k, run_id=run_id, **_embedding_kwargs(index, embedding))
    except Exception as exc:  # noqa: BLE001 - ranking is best effort
        logger.warning("Index ranking failed for run %s: %s: %s", run_id, type(exc).__name__, exc)
        return []
    return [h for h in hits or [] if isinstance(h, dict)]


def _rank(
    index: EvidenceIndex, question: str, run_id: str, passages: list[dict], top_k: int,
    hits: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Order this run's passages by the hybrid index.

    Returns (ranked passages, their index hits); both are [] when the index
    has nothing to say. hits, when given, are used instead of a new search.
    """
    by_id = {p["id"]: p for p in passages}
    if hits is None:
        hits = _search_run(index, question, run_id, top_k)
    ranked: list[dict] = []
    ranked_hits: list[dict] = []
    seen: set[str] = set()
    for hit in hits or []:
        pid = hit.get("id") if isinstance(hit, dict) else None
        p = by_id.get(pid)
        if p is not None and pid not in seen:
            seen.add(pid)
            ranked.append(p)
            ranked_hits.append(hit)
    return ranked, ranked_hits


# --- Named papers: canonical papers the plan's search terms name ----------------
#
# Live eval eval-20261207-162801-f52d07 (2026-12-07), q01 "How does the
# transformer attention mechanism work?": the planner's first search term was
# "Attention is all you need transformer self-attention" and OpenAlex returned
# "Attention Is All You Need" with its abstract, yet the hybrid index, ranking
# the run's 32 text-bearing passages against the question alone, did not put
# it in its 15 hits (papers that repeat "attention mechanism" outrank an
# abstract about sequence transduction), so the paper the question is about
# never reached the draft. q02 likewise named "Learning representations by
# back-propagating errors" (found by Semantic Scholar, without an abstract).
# A scholarly passage whose whole title (leading article dropped, at least
# NAMED_TITLE_MIN_WORDS words, NAMED_TITLE_MIN_SPECIFIC of them neither stop
# words nor generic title words) appears as a phrase in the question or a
# search term is a named paper: at most MAX_NAMED_PAPERS of them, in the order
# of the first text naming them. The specific-word rule keeps common phrases
# ("Advantages and disadvantages", "The State of the Art") from naming a
# paper while "Attention Is All You Need" or "A ConvNet for the 2020s" still
# do. Named papers with text go first among the draft's candidates; the
# relevance filter spares them only its weak_match rule, so an off-topic paper
# whose title happens to be a phrase of the question is still dropped (the
# question comes from user input). Text-less ones stay out of the draft (no
# claim can rest on them) but count for recall. Naming fires on the question
# text too, so it also runs in replay (MockModel's search term is the
# question's first six words).

MAX_NAMED_PAPERS = 3
NAMED_TITLE_MIN_WORDS = 3
NAMED_TITLE_MIN_SPECIFIC = 2
# Title words that say nothing about which paper is meant (beyond _TITLE_GENERIC).
_NAMED_GENERIC_WORDS = (
    "advantages disadvantages pros cons benefits risks state art introduction primer tutorial "
    "guide basics fundamentals principles history future challenges opportunities perspective "
    "perspectives trends issues problems problem solutions solution prospects current recent "
    "progress advances lessons notes editorial preface conclusions discussion results report "
    "role importance impact effects effect questions answers things"
)
_LEADING_ARTICLES = frozenset({"a", "an", "the"})
_PHRASE_WORD_RE = re.compile(r"[a-z0-9]+")


def _phrase_words(text: Any) -> list[str]:
    """Lower-case a-z0-9 words (accents folded; punctuation and any hyphen split words)."""
    folded = "".join(c for c in unicodedata.normalize("NFKD", str(text or "")) if not unicodedata.combining(c))
    return _PHRASE_WORD_RE.findall(folded.lower())


def _title_phrase(title: Any) -> str:
    words = _phrase_words(title)
    if words and words[0] in _LEADING_ARTICLES:
        words = words[1:]
    if len(words) < NAMED_TITLE_MIN_WORDS:
        return ""
    specific = _select_words(" ".join(words)) - _TITLE_GENERIC - _NAMED_GENERIC
    return " ".join(words) if len(specific) >= NAMED_TITLE_MIN_SPECIFIC else ""


def named_papers(passages: list[dict], texts: Iterable[Any], limit: int = MAX_NAMED_PAPERS) -> list[dict]:
    """Scholarly passages whose title the question or a search term names.

    texts are searched in order (question first, then the search terms); a
    passage is named when its whole title phrase occurs, word-aligned, in
    one of them. Library chunks and Wikipedia articles are never named.
    Returns at most limit passages, ordered by the first text naming them,
    then by their order in passages; one passage per title.
    """
    padded = [f" {' '.join(_phrase_words(t))} " for t in texts or [] if t]
    found: list[tuple[int, int, str, dict]] = []
    for pos, p in enumerate(passages):
        if not isinstance(p, dict) or p.get("source") in _SELECTION_EXEMPT_SOURCES:
            continue
        phrase = _title_phrase(p.get("title"))
        if not phrase:
            continue
        first = next((i for i, t in enumerate(padded) if f" {phrase} " in t), None)
        if first is not None:
            found.append((first, pos, phrase, p))
    found.sort(key=lambda f: (f[0], f[1]))
    out: list[dict] = []
    seen: set[str] = set()
    for _, _, phrase, p in found:
        if phrase in seen:
            continue
        seen.add(phrase)
        out.append(p)
        if len(out) >= limit:
            break
    return out


def order_candidates(named: list[dict], ranked: list[dict], top_k: int) -> list[dict]:
    """The draft's candidates: named papers with text first, then the ranked
    passages in index order (without the named ones), cut to top_k."""
    first = [p for p in named if (p.get("text") or "").strip()]
    first_ids = {p["id"] for p in first}
    return (first + [p for p in ranked if p["id"] not in first_ids])[:max(top_k, 0)]


def recall_ranking(named: list[dict], hits: list[dict], passages_by_id: dict[str, dict]) -> list[str]:
    """Scholarly passage ids in the order retrieval considered them: named
    papers (with or without text), then the index hits (text-less papers
    are indexed by title, so they rank too). Library chunks and Wikipedia
    articles are left out: a gold paper can never be one of them."""
    ids: list[str] = []
    for pid in [p.get("id") for p in named] + [h.get("id") for h in hits or [] if isinstance(h, dict)]:
        p = passages_by_id.get(pid)
        if p is None or pid in ids or p.get("source") in _SELECTION_EXEMPT_SOURCES:
            continue
        ids.append(pid)
    return ids


# --- Passage selection: which ranked passages reach the draft ------------------
#
# Live run db49621bed0e ("How does the transformer attention mechanism
# work?", 2026-12-06): a CORE paper, "Enhancing heart disease prediction using
# a self-attention-based transformer model", was rank 11 of the 12 passages
# handed to the draft, and the answer cited it. Its abstract mentions
# self-attention and transformers, so its vector score (0.37 against a best
# of 0.63) was above that of an on-topic paper the answer also cited (the
# scaled-dot-product attention paper, 0.31): no score threshold separates
# them. What marks it is its subject: the part of the title before "using"
# names a task (heart disease prediction) that shares no word with the
# question, the plan or the search terms. Three rules, applied outside a
# floor of the RELEVANCE_FLOOR best passages by vector score:
#   weak_match        vector score < RELEVANCE_MIN_RATIO x the best;
#   no_concept_term   the plan has concepts and the passage names none (a
#                     library or Wikipedia passage may name a background
#                     term the planner asked for instead);
#   off_topic_subject a paper (not library, not Wikipedia) whose title is
#                     "<subject> using/with/via/through/based on ...",
#                     "Using ... to <subject>" or "... for <subject>", the
#                     subject has SUBJECT_MIN_WORDS+ specific words and none
#                     of them is in the question/plan/search-term vocabulary,
#                     and its score is below RELEVANCE_SUBJECT_MAX_RATIO x
#                     the best (a strong match is never dropped for its
#                     title). A paper whose text opens on a plan concept
#                     without naming the subject ("Model compression for edge
#                     devices using knowledge distillation" whose first
#                     sentence explains knowledge distillation) is about the
#                     concept and is kept.
# A passage without a vector score is never judged on score or title, and no
# passage is judged at all when there is no score or the best score is below
# RELEVANCE_MIN_BEST (the ratios of a one-word question's scores are noise).

RELEVANCE_FLOOR = 4
RELEVANCE_MIN_RATIO = 0.4
RELEVANCE_MIN_BEST = 0.3
RELEVANCE_SUBJECT_MAX_RATIO = 0.75
SUBJECT_MIN_WORDS = 2
_SELECTION_EXEMPT_SOURCES = frozenset({"library", "wikipedia"})
_SELECT_WORD_RE = re.compile(r"[a-z0-9]+")
_SELECT_STOP = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "its", "has",
    "have", "had", "into", "than", "then", "which", "their", "they", "also", "but", "not", "can",
    "such", "these", "those", "been", "being", "there", "what", "how", "does", "why", "when",
    "where", "who", "work", "between", "about", "over", "all", "any", "each", "other", "more",
    "most", "some", "our", "your", "you", "will", "would", "should", "may", "might", "must",
    "only", "just", "very", "use", "used",
})
# Title words that say nothing about a paper's subject.
_TITLE_GENERIC_WORDS = (
    "enhancing enhanced enhance improving improved improve improvement toward towards novel new "
    "approach approaches analysis analysing analyzing study studies method methods model models "
    "framework frameworks efficient effective comparative comparison evaluation proposed system "
    "systems technique techniques application applications deep learning neural network networks "
    "machine automatic automated advanced hybrid based accuracy performance artificial "
    "intelligence development review survey overview"
)
_USING_TO_RE = re.compile(r"^(?:using|applying|leveraging)\s+.+?\s+(?:to|for)\s+(?P<subject>.+)$", re.I)
_METHOD_RE = re.compile(r"\s+(?:using|via|with|through|based\s+on|by\s+means\s+of)\s+", re.I)
_FOR_RE = re.compile(r"\s+for\s+", re.I)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _select_words(text: Any) -> set[str]:
    """Stemmed lower-case words of 3+ letters, stop words and numbers removed."""
    words = _SELECT_WORD_RE.findall(str(text or "").lower())
    return {_stem(w) for w in words if len(w) >= 3 and w not in _SELECT_STOP and not w.isdigit()}


_TITLE_GENERIC = frozenset(_select_words(_TITLE_GENERIC_WORDS))
_NAMED_GENERIC = frozenset(_select_words(_NAMED_GENERIC_WORDS))


def _title_subject(title: Any) -> str | None:
    """The task part of an application-style title, or None.

    "<subject> using/via/with/through/based on <method>" gives the subject
    (after a "... for" inside it, the part after "for"); "Using <method>
    to/for <subject>" and "<method> for <subject>" give the subject.
    """
    t = " ".join(str(title or "").split()).rstrip(" .")
    if not t:
        return None
    m = _USING_TO_RE.match(t)
    if m:
        return m.group("subject").strip() or None
    parts = _METHOD_RE.split(t, maxsplit=1)
    if len(parts) == 2:
        subject = parts[0]
        after_for = _FOR_RE.split(subject, maxsplit=1)
        return (after_for[-1] if len(after_for) == 2 else subject).strip() or None
    after_for = _FOR_RE.split(t, maxsplit=1)
    if len(after_for) == 2:
        return after_for[1].strip() or None
    return None


def _concept_word_sets(plan: Any) -> list[set[str]]:
    if not isinstance(plan, dict):
        return []
    sets = []
    for concept in plan.get("concepts") or []:
        term = concept.get("term") if isinstance(concept, dict) else concept
        words = _select_words(term)
        if words:
            sets.append(words)
    return sets


_FIRST_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TAG_RE = re.compile(r"<[^<>]{0,40}>")


def _names_a_concept(words: set[str], concept_sets: list[set[str]]) -> bool:
    """True when words hold at least half the words of some concept."""
    return any(len(c & words) >= math.ceil(len(c) / 2) for c in concept_sets)


def _opens_on_concept(text: Any, concept_sets: list[set[str]], subject_words: set[str]) -> bool:
    """True when the passage's first sentence names a plan concept and no
    word of the title's subject: the text is about the concept itself."""
    body = _TAG_RE.sub(" ", str(text or "")).strip()
    first = _FIRST_SENTENCE_RE.split(body, maxsplit=1)[0][:400]
    words = _select_words(first)
    return _names_a_concept(words, concept_sets) and not words & subject_words


def _relevance_filter_enabled() -> bool:
    return os.getenv("RETRIEVE_RELEVANCE_FILTER", "").strip().lower() not in {"0", "false", "no", "off"}


def select_relevant_passages(
    question: str,
    passages: list[dict],
    hits: list[dict],
    *,
    plan: Any = None,
    search_terms: Any = (),
    background_terms: Any = (),
    floor: int = RELEVANCE_FLOOR,
    keep_ids: Iterable[str] = (),
) -> tuple[list[dict], dict]:
    """Drop off-topic passages from the ranked list the draft will see.

    passages are in rank order; hits are the index hits behind them (by id,
    "vector_score" read). Returns (kept passages in their rank order, the
    record): {"enabled", "floor", "min_best", "min_ratio", "subject_max_ratio",
    "best_score", "dropped": [{"id", "reason", "score", "ratio"[, "subject"]}],
    "kept_named": [ids of passages in keep_ids that were kept]}. Passages in
    keep_ids (the named papers) are spared the weak_match rule only: the
    concept and subject rules still apply, and a named paper they drop is
    recorded with "named": True.
    See the block comment above for the rules. The inputs are not changed.
    """
    record: dict[str, Any] = {
        "enabled": _relevance_filter_enabled(), "floor": floor, "min_best": RELEVANCE_MIN_BEST,
        "min_ratio": RELEVANCE_MIN_RATIO,
        "subject_max_ratio": RELEVANCE_SUBJECT_MAX_RATIO, "best_score": None, "dropped": [],
    }
    keep = {k for k in keep_ids or () if k is not None}
    record["kept_named"] = [p.get("id") for p in passages if p.get("id") in keep]
    dropped_named: set[Any] = set()
    scores: dict[str, float] = {}
    for hit in hits or []:
        if isinstance(hit, dict) and hit.get("id") is not None:
            score = _float_or_none(hit.get("vector_score"))
            if score is not None and math.isfinite(score):
                scores.setdefault(hit["id"], score)
    known = [scores[p["id"]] for p in passages if p.get("id") in scores]
    best = max(known) if known else None
    record["best_score"] = best
    if (not record["enabled"] or len(passages) <= floor or not hits
            or best is None or best < RELEVANCE_MIN_BEST):
        return list(passages), record

    order = sorted(range(len(passages)),
                   key=lambda i: (-scores.get(passages[i].get("id"), -math.inf), i))
    in_floor = set(order[:max(floor, 0)])
    concept_sets = _concept_word_sets(plan)
    vocab = _select_words(question)
    for words in concept_sets:
        vocab |= words
    if isinstance(plan, dict):
        for concept in plan.get("concepts") or []:
            if isinstance(concept, dict):
                vocab |= _select_words(concept.get("sub_question"))
    for term in list(search_terms or []) + list(background_terms or []):
        vocab |= _select_words(term)
    # Library and Wikipedia passages may name a background term instead.
    background_sets = [w for w in (_select_words(t) for t in background_terms or []) if w]

    kept: list[dict] = []
    for i, p in enumerate(passages):
        if i in in_floor:
            kept.append(p)
            continue
        is_named = p.get("id") in keep
        score = scores.get(p.get("id"))
        ratio = score / best if score is not None else None
        drop: dict[str, Any] | None = None
        if ratio is not None and ratio < RELEVANCE_MIN_RATIO and not is_named:
            drop = {"reason": "weak_match"}
        elif concept_sets:
            words = _select_words(f"{p.get('title') or ''} {p.get('text') or ''}")
            named = concept_sets + (background_sets if p.get("source") in _SELECTION_EXEMPT_SOURCES
                                    else [])
            if not _names_a_concept(words, named):
                drop = {"reason": "no_concept_term"}
        if (drop is None and ratio is not None and ratio < RELEVANCE_SUBJECT_MAX_RATIO
                and p.get("source") not in _SELECTION_EXEMPT_SOURCES):
            subject = _title_subject(p.get("title"))
            subject_words = _select_words(subject) - _TITLE_GENERIC
            if (len(subject_words) >= SUBJECT_MIN_WORDS and not subject_words & vocab
                    and not _opens_on_concept(p.get("text"), concept_sets, subject_words)):
                drop = {"reason": "off_topic_subject", "subject": subject}
        if drop is None:
            kept.append(p)
            continue
        if is_named:
            drop["named"] = True
            dropped_named.add(p.get("id"))
        record["dropped"].append({
            "id": p.get("id"), **drop, "score": score,
            "ratio": round(ratio, 4) if ratio is not None else None,
        })
    record["kept_named"] = [i for i in record["kept_named"] if i not in dropped_named]
    if record["dropped"]:
        logger.info("Relevance filter dropped %d passage(s): %s", len(record["dropped"]),
                    ", ".join(f"{d['id']} ({d['reason']})" for d in record["dropped"]))
    return kept, record


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _raw_sample(raw: Any) -> dict:
    """A source record cut for the step record: str/list/dict values become
    text of at most RAW_SAMPLE_MAX_CHARS characters; numbers, bools and None stay."""
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for key, value in raw.items():
        if value is None or isinstance(value, (bool, int, float)):
            out[str(key)] = value
            continue
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        out[str(key)] = text[:RAW_SAMPLE_MAX_CHARS]
    return out


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _library_passage(
    store: EvidenceStore,
    run_id: str,
    chunk: dict,
    resources: dict[str, dict | None],
) -> dict:
    """A library chunk as a passage dict (stored later, see _store_passage)."""
    resource_id = chunk.get("resource_id")
    resource = None
    if resource_id and not (chunk.get("resource_name") and (chunk.get("resource_url") or chunk.get("url"))):
        if resource_id not in resources:
            try:
                resources[resource_id] = store.get_resource(resource_id)
            except Exception:  # noqa: BLE001 - a missing resource row only loses the url
                resources[resource_id] = None
        resource = resources[resource_id]
    title = chunk.get("resource_name") or (resource or {}).get("name") or "Library"
    url = chunk.get("resource_url") or chunk.get("url") or (resource or {}).get("url")
    text = (chunk.get("text") or "").strip()
    tier = get_tier("library")
    row = {"source": "library", "tier": tier, "text": text, "url": url,
           "title": f"{title} - {chunk.get('section') or ''}".strip(" -")}
    return {
        "_row": row,
        "id": None,
        "source": "library",
        "tier": tier,
        "title": title,
        "text": text,
        "doi": None,
        "url": url,
        "authors": [],
        "venue": None,
        "year": None,
        "cited_by_count": 0,
    }


@observe(name="retrieve", as_type="retriever", capture_input=False, capture_output=False)
def retrieve_node(
    state: dict,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
) -> dict:
    """Fetch papers from enabled sources, store, index and rank them.

    Input state: {"question": str, "search_terms": list[str], "run_id": str,
                  optional "plan": {"background_terms": list[str], ...}}
    Output: {"passages": ranked list[dict] (at most RETRIEVE_TOP_K),
             "tool_errors": list[{"tool", "args", "error"}],
             "retrieval_stats": see the module docstring}

    The question searched and ranked on is guardrails.model_question: the
    plan's sanitized need when the plan removed embedded instructions, so
    a removed span ("<script>...", "[SYSTEM: ...]") neither reaches a
    source nor pulls its own passages to the top.
    """
    run_id = state["run_id"]
    question = guardrails.model_question(state) or state["question"]
    search_terms = _unique_strings(state.get("search_terms")) or [question]
    background_terms = _background_terms(state)
    all_passages: list[dict] = []
    seen_titles: set[str] = set()
    tool_errors: list[dict] = []

    enabled = _enabled_sources()
    skipped_sources = [s for s in SWITCHABLE_SOURCES if not enabled[s]]
    calls = _plan_calls(question, search_terms, background_terms, enabled)

    per_source: dict[str, int] = {s: 0 for s, _, _ in TERM_SOURCES if enabled[s]}
    per_source["library"] = 0
    per_source.update({s: 0 for s, _, _ in QUESTION_SOURCES if enabled[s]})
    per_term: dict[str, int] = {}
    term_counts: dict[str, dict[str, int]] = {}
    for call in calls:
        per_term.setdefault(call.query, 0)
        term_counts.setdefault(call.query, {})
    raw_samples: dict[str, dict] = {}

    source_timeouts = {s: _source_timeout(s) for s in dict.fromkeys(c.source for c in calls)}
    started = time.perf_counter()
    extras: dict[str, Any] = {}
    results, library_result = _run_async(
        _gather_all(scholar, calls, index, question, source_timeouts, _max_queue_wait(), extras)
    )
    fetch_seconds = round(time.perf_counter() - started, 3)
    infos: list[dict] = extras.get("infos") or [{} for _ in calls]
    embedding = extras.get("embedding")
    skipped_calls: list[dict] = []
    cut_short_calls: list[dict] = []
    calls_by_source: dict[str, int] = {s: 0 for s in SWITCHABLE_SOURCES if enabled[s]}
    cache_hits: dict[str, int] = {}
    cut_short: dict[str, int] = {}
    call_timings: list[dict] = []
    for call, result, info in zip(calls, results, infos):
        outcome = _call_outcome(result, info)
        call_timings.append({"source": call.source, "tool": call.tool, "query": call.query,
                             "seconds": info.get("seconds"), "outcome": outcome})
        if outcome == "cache_hit":
            cache_hits[call.source] = cache_hits.get(call.source, 0) + 1
        elif outcome == "cut_short":
            cut_short[call.source] = cut_short.get(call.source, 0) + 1
        if outcome not in ("cache_hit", "skipped"):
            calls_by_source[call.source] = calls_by_source.get(call.source, 0) + 1
    for source in SWITCHABLE_SOURCES:
        planned = [r for c, r in zip(calls, results) if c.source == source]
        if planned and all(isinstance(r, _Skipped) and r.cooldown for r in planned):
            skipped_sources.append(source)

    def add(passage: dict | None, query: str | None, raw: Any = None) -> None:
        if passage is None:
            return
        all_passages.append(passage)
        source = passage["source"]
        per_source[source] = per_source.get(source, 0) + 1
        if query is not None:
            per_term[query] = per_term.get(query, 0) + 1
            by_source = term_counts.setdefault(query, {})
            by_source[source] = by_source.get(source, 0) + 1
        if source not in raw_samples:
            # The id comes with the batch insert (_persist_passages).
            raw_samples[source] = {"passage": passage, "raw": _raw_sample(raw)}

    # A rate-limited optional source is not a failure while others answered.
    rate_limited_calls: list[dict] = []
    rate_limits_optional = _other_sources_answered(calls, results)

    # --- Merge in call order: term sources (source, then term) ---
    question_calls: list[tuple[_Call, Any]] = []
    for call, result in zip(calls, results):
        if call.source in _QUESTION_SOURCE_NAMES:
            question_calls.append((call, result))
            continue
        for paper in _papers_from(result, call, tool_errors, skipped_calls,
                                  rate_limited_calls if rate_limits_optional else None, cut_short_calls):
            add(_store_passage(store, run_id, call.source, paper, seen_titles), call.query, paper)

    # --- Library (Tier 1, local) -- curated educational content ---
    _reraise_fatal(library_result)
    library_mode = "none"
    chunks: list[dict] = []
    if isinstance(library_result, BaseException):
        logger.warning("Library index search failed: %s: %s",
                       type(library_result).__name__, library_result)
    elif library_result:
        chunks, library_mode = list(library_result), "hybrid"
    if not chunks:
        # Keyword fallback: the question first, then each search term (a
        # term can match where the question's words do not).
        for query in [question] + [t for t in search_terms if t.lower() != question.lower()]:
            try:
                chunks = store.search_chunks(query, limit=LIBRARY_TOP_K)
                library_mode = "like"
            except Exception as exc:  # noqa: BLE001 - library search is optional
                logger.warning("Library search failed: %s: %s", type(exc).__name__, exc)
                break
            if chunks:
                break
    seen_chunks: set[str] = set()
    resources: dict[str, dict | None] = {}
    for chunk in chunks:
        try:
            text = (chunk.get("text") or "").strip()
            key = text.lower()
            if not text or key in seen_chunks:
                continue
            seen_chunks.add(key)
            passage = _library_passage(store, run_id, chunk, resources)
        except Exception as exc:  # noqa: BLE001 - one bad chunk must not stop retrieval
            logger.warning("Library chunk skipped: %s: %s", type(exc).__name__, exc)
            continue
        seen_titles.add(passage["title"].lower())
        add(passage, None, chunk)

    # --- Background (Wikipedia), one call per background term ---
    for call, result in question_calls:
        papers = _papers_from(result, call, tool_errors, skipped_calls, cut_short=cut_short_calls)
        if background_terms:
            papers = _pick_background(papers, call.query)
        for paper in papers:
            add(_store_passage(store, run_id, call.source, paper, seen_titles), call.query, paper)

    # --- Store the run's passages in one batch, then index them under this run ---
    stored_at = time.perf_counter()
    _persist_passages(store, run_id, all_passages)
    raw_samples = {source: {"passage_id": sample["passage"]["id"], "raw": sample["raw"]}
                   for source, sample in raw_samples.items()}
    index_entries = [_index_entry(run_id, p) for p in all_passages]
    if index_entries:
        try:
            index.add_passages(index_entries)
        except Exception as exc:  # noqa: BLE001 - store is the source of truth
            logger.warning("Indexing failed for run %s: %s: %s", run_id, type(exc).__name__, exc)
    ranked_at = time.perf_counter()
    store_seconds = round(ranked_at - stored_at, 3)

    # A passage without text cannot support any claim (the verifier's span
    # check needs words to match), so the draft never sees one. It stays in
    # the store and the index: citation checks still resolve its id and the
    # RAG page can still find the paper by title. The index is asked for
    # enough hits that text-less passages ranking high do not eat into top_k.
    with_text = [p for p in all_passages if (p.get("text") or "").strip()]
    textless_dropped = [p["id"] for p in all_passages if not (p.get("text") or "").strip()]
    textless_count = len(textless_dropped)

    # The draft's candidates come from a top_k + textless search, as they
    # always have: reciprocal-rank fusion over longer legs is not
    # prefix-stable, so the head of a longer search ranks differently. The
    # recall ranking below needs every passage of the run, so a run with
    # more passages than that gets a second search; both reuse the
    # question's vector from the library leg (and the index's cached
    # filtered BM25 and embedding matrix for the run).
    top_k = _top_k()
    draft_n = top_k + textless_count
    draft_hits = _search_run(index, question, run_id, draft_n, embedding) if all_passages else []
    hits = draft_hits if with_text else []
    if len(all_passages) <= draft_n:
        all_hits = draft_hits
    else:
        all_hits = _search_run(index, question, run_id, len(all_passages), embedding)
    ranked, ranked_hits = _rank(index, question, run_id, with_text, top_k, hits=hits) if hits else ([], [])
    # Papers the question or the plan's search terms name go first (see
    # named_papers); text-less ones only count for recall.
    named = named_papers(all_passages, [question, *search_terms])
    passages = order_candidates(named, ranked, top_k) if ranked else list(with_text)
    named_ids = [p["id"] for p in named if (p.get("text") or "").strip()]
    # Off-topic passages never reach the draft (see select_relevant_passages).
    # Every ranked hit is passed so a named paper ranked past top_k is judged
    # on its own score (only the draft's passages are scored).
    passages, relevance_filter = select_relevant_passages(
        question, passages, ranked_hits, plan=state.get("plan"),
        search_terms=search_terms, background_terms=background_terms, keep_ids=named_ids,
    )
    # The recall ranking orders every stored passage of the run: the draft's
    # top_k (+ text-less) hits alone would let library chunks and Wikipedia
    # articles use up that budget before recall_ranking leaves them out
    # (review of 2026-12-07: 16 of 30 replay questions scored fewer than 10
    # papers), so it reads the whole search above.
    recall_hits = all_hits
    dropped_ids = {d.get("id") for d in relevance_filter.get("dropped") or []}
    recall_named = [p for p in named if p["id"] not in dropped_ids]
    kept_ids = {p["id"] for p in passages}
    ranked_stats = [
        {
            "id": hit["id"],
            "rank": i + 1,
            "rrf_score": _float_or_none(hit.get("rrf_score")),
            "score": _float_or_none(hit.get("score")),
            "vector_rank": _int_or_none(hit.get("vector_rank")),
            "vector_score": _float_or_none(hit.get("vector_score")),
            "bm25_rank": _int_or_none(hit.get("bm25_rank")),
            "bm25_score": _float_or_none(hit.get("bm25_score")),
            "kept": hit["id"] in kept_ids,
        }
        for i, hit in enumerate(ranked_hits)
    ]
    ranked_ids = {r["id"] for r in ranked_stats}

    retrieval_stats = {
        "question": question,
        "search_terms": search_terms,
        "background_terms": background_terms,
        "top_k": top_k,
        "rrf_k": RRF_K,
        "per_source": per_source,
        "per_term": per_term,
        "term_counts": term_counts,
        "retrieved_count": len(all_passages),
        "textless_count": textless_count,
        "textless_dropped": textless_dropped,
        "ranked": ranked_stats,
        "unranked_ids": [p["id"] for p in with_text if p["id"] not in ranked_ids],
        "library_mode": library_mode,
        "library_count": per_source.get("library", 0),
        "skipped_sources": skipped_sources,
        "skipped_calls": skipped_calls,
        "rate_limited_calls": [dict(c) for c in rate_limited_calls],
        "tool_calls": sum(calls_by_source.values()),
        "calls_by_source": calls_by_source,
        "cache_hits": cache_hits,
        "cut_short": cut_short,
        "cut_short_calls": cut_short_calls,
        "call_timings": call_timings,
        "fetch_seconds": fetch_seconds,
        "store_seconds": store_seconds,
        "rank_seconds": round(time.perf_counter() - ranked_at, 3),
        "scholar_mode": getattr(scholar, "mode", None),
        "tool_errors": [dict(e) for e in tool_errors],
        "raw_samples": raw_samples,
        "relevance_filter": relevance_filter,
        "named_papers": [
            {"id": p["id"], "title": p.get("title"), "source": p.get("source"),
             "has_text": bool((p.get("text") or "").strip()), "kept": p["id"] in kept_ids}
            for p in named
        ],
        "recall_ranking": recall_ranking(recall_named, recall_hits, {p["id"]: p for p in all_passages}),
    }
    if any(isinstance(r, MissingCassetteError) for r in results):
        retrieval_stats["retrieval_note"] = NO_RECORDING_NOTE

    langfuse = get_client()
    langfuse.update_current_span(
        input={"search_terms": search_terms, "background_terms": background_terms, "top_k": top_k,
               "source_timeouts": source_timeouts},
        output={
            "passage_count": len(passages),
            "retrieved_count": len(all_passages),
            "textless_count": textless_count,
            "ranked_count": len(ranked),
            "source_counts": {s: n for s, n in per_source.items() if n},
            "skipped_sources": skipped_sources,
            "skipped_call_count": len(skipped_calls),
            "rate_limited_call_count": len(rate_limited_calls),
            "cache_hit_count": sum(cache_hits.values()),
            "cut_short_count": sum(cut_short.values()),
            "tool_error_count": len(tool_errors),
            "tool_errors": [e["tool"] for e in tool_errors],
            "fetch_seconds": fetch_seconds,
            "retrieval_stats": retrieval_stats,
            "sources": [p["title"] for p in all_passages[:5]],
        },
    )
    return {"passages": passages, "tool_errors": tool_errors, "retrieval_stats": retrieval_stats}
