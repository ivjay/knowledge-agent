"""Scholar MCP server: multi-source scholarly search and DOI verification.

Sources:
- OpenAlex (Tier 1): main paper search; free single-record lookups
- Semantic Scholar (Tier 1): abstracts, citations, similar papers
- Europe PMC (Tier 1): biomedical literature (free, no key required)
- CORE (Tier 1): open-access research papers (key optional)
- arXiv (Tier 3): preprints, always labelled as not peer-reviewed
- Wikipedia (Background): definitions, cited by exact revision
- Crossref + DataCite (Check): DOI verification

Error semantics: a tool returns ``[]`` (or ``None`` for ``get_paper``) only
for a genuine empty result. Transport errors, 5xx responses and exhausted
429 retries raise ``SourceError``; the retrieve node catches and counts them.
``SourceError`` is an MCP ``ToolError``, so its text ("core: unexpected
response (HTTP 429)") reaches MCP clients, and the original exception is
the wrapper's ``__cause__`` for in-process callers such as retrieve.

Rate limits are enforced by ``qa_agent.servers.ratelimit`` (awaited, never
``time.sleep``):
- OpenAlex: daily search budget (OPENALEX_DAILY_BUDGET, default 900) kept in
  data/openalex_budget.json; single-record lookups are free
- Crossref: 10 requests/s, mailto for the polite pool
- Semantic Scholar: one request per 1.1 s. A 429 with Retry-After is
  retried once after it (at most 30 s) unless that would pass the caller's
  deadline (ratelimit.start_deadline). A 429 without one is retried once
  only with SEMANTIC_SCHOLAR_API_KEY set, after S2_KEYED_RETRY_WAIT
  (1.2 s, then the 1 req/s limiter) and only when the caller's deadline
  leaves room: a keyed bare 429 usually means another request took this
  second's slot. An anonymous bare 429 is never retried. When it gives up it pauses S2 (ratelimit.start_cooldown: Retry-After,
  else S2_COOLDOWN_DEFAULT = 60 s, at most S2_COOLDOWN_MAX); retrieve skips
  S2 until the pause ends. Without SEMANTIC_SCHOLAR_API_KEY a 429 also
  starts a shared cooldown of S2_ANON_COOLDOWN (600 s) in a file every
  process reads (S2_COOLDOWN_PATH, default data/s2_cooldown.json):
  anonymous S2 answered 429 to the first call of 9 of 9 live runs
  (2026-12-07), so later runs skip it instead of spending a call; the file
  is ignored once a key is set. Measured 2026-12-06: with the x-api-key header
  sent, S2 answered 429 ("Too Many Requests", the same body as anonymous,
  no Retry-After) on both /paper/search and /paper/search/bulk at 4 s
  spacing, and 200 after a 60 s pause: a blind retry only spends a request.
- Europe PMC: search with synonym=false (its default MeSH synonym
  expansion widens every term and adds server work) and resultType=core
  (abstracts in the same request), over titles and abstracts only
  (``TITLE:(terms) OR ABSTRACT:(terms)``, _europe_pmc_query). A plain query
  also searches the full text of open-access articles. Measured 2026-12-08
  ("backpropagation neural network", pageSize 3, core): plain 14.2 s and
  23,243 hits, title/abstract 4.9 s and 2,280 hits with the same top
  papers; three other terms gave 8.7 s plain against 0.8 to 10 s
  title/abstract. The service stays variable (1.3 to 40 s seen on
  2026-12-06, lite no faster than core).
- arXiv: one request every 3 s
- CORE: 10 requests per 10 minutes without CORE_API_KEY (5 per 10 s with
  one). A 429 starts a cooldown of its Retry-After (default 600 s) kept in
  data/core_cooldown.json, shared by every process; until it ends
  search_core raises ``SourceCoolingDown`` without a request.
- Europe PMC, Wikipedia, DataCite: no hard limit, be polite

HTTP: one ``httpx.AsyncClient`` per event loop (``_client()``; retrieve
closes it with ``close_loop_client()`` when its step ends). Each request
gets a timeout cut to just under the caller's deadline
(``ratelimit.request_timeout``).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import threading
import time
import unicodedata
import uuid
import weakref
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from qa_agent.servers import ratelimit

logger = logging.getLogger(__name__)

server = MCPServer(
    name="scholar",
    description="Search scholarly papers, preprints, and encyclopedias; verify DOIs.",
)

OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_BASE = "https://api.crossref.org"
DATACITE_BASE = "https://api.datacite.org"
S2_BASE = "https://api.semanticscholar.org/graph/v1"
ARXIV_BASE = "https://export.arxiv.org/api/query"
EUROPEPMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CORE_BASE = "https://api.core.ac.uk/v3"
WIKIPEDIA_BASE = "https://en.wikipedia.org/api/rest_v1"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

# Wikimedia rejects generic agents with 403; keep a descriptive one.
USER_AGENT = "qa-agent/0.1 (https://github.com/knowledge-agent; research project)"

OPENALEX_SELECT = (
    "id,title,doi,abstract_inverted_index,authorships,publication_year,"
    "primary_location,cited_by_count,type,is_retracted"
)
OPENALEX_DEFAULT_DAILY_BUDGET = 900
# Repo root / data / openalex_budget.json; tests monkeypatch this.
OPENALEX_BUDGET_PATH = Path(__file__).resolve().parents[3] / "data" / "openalex_budget.json"

# DOIs registered with DataCite rather than Crossref (arXiv, Zenodo).
DATACITE_PREFIXES = ("10.48550", "10.5281")

S2_FIELDS = "title,abstract,externalIds,authors,year,venue,citationCount,publicationTypes"
S2_ATTEMPTS = 2
S2_MAX_BACKOFF = 30.0
# A keyed client's bare 429 (no Retry-After): one retry after this many
# seconds (just over the 1 req/s spacing), when the deadline allows.
S2_KEYED_RETRY_WAIT = 1.2
# Pause after S2 rate-limited us: its Retry-After, else this; never longer
# than S2_COOLDOWN_MAX. 429s lasted at least 20 s at 4 s spacing and had
# lifted after a 60 s pause (2026-12-06).
S2_COOLDOWN_DEFAULT = 60.0
S2_COOLDOWN_MAX = 600.0

# Default request timeout; each request is cut to the caller's deadline.
HTTP_TIMEOUT = 30.0

# CORE cooldown after a 429: Retry-After seconds, else this default. Kept as
# wall-clock expiry in a file every process reads; tests monkeypatch the path.
CORE_COOLDOWN_DEFAULT = 600.0
CORE_COOLDOWN_PATH = Path(
    os.getenv("CORE_COOLDOWN_PATH")
    or Path(__file__).resolve().parents[3] / "data" / "core_cooldown.json"
)
# Semantic Scholar's shared cooldown after an anonymous 429 (no key): wall-
# clock expiry in a file every process reads; S2_COOLDOWN_PATH is read on
# every use (tests point it at a temp file).
S2_ANON_COOLDOWN = 600.0
S2_COOLDOWN_DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "s2_cooldown.json"
# Retry-After values are clamped to this range (seconds).
RETRY_AFTER_MIN = 1.0
RETRY_AFTER_MAX = 3600.0

_mailto_warned = False


def _wall_now() -> float:
    """Wall-clock seconds (monkeypatchable)."""
    return time.time()


class SourceError(ToolError):
    """A source could not be queried: transport failure, 5xx, exhausted 429s,
    malformed payload or an exhausted budget. ``status`` is the HTTP status
    when there was a response, else ``None``.

    An MCP ``ToolError``: the server wraps it as ``ToolError("Error executing
    tool <name>: <this message>")`` with this exception as ``__cause__``."""

    def __init__(self, source: str, message: str, status: int | None = None) -> None:
        self.source = source
        self.status = status
        self.detail = message
        suffix = f" (HTTP {status})" if status is not None else ""
        super().__init__(f"{source}: {message}{suffix}")


class SourceTimeout(SourceError):
    """The source accepted the request but did not answer in time (an httpx
    timeout: connect, read, write or pool). The tools cut httpx's timeout to
    just under retrieve's deadline, so against a slow source this fires
    first; retrieve treats it as a timeout and skips the source's remaining
    terms. ``seconds`` is the timeout given to httpx when it was a number."""

    def __init__(self, source: str, message: str, seconds: float | None = None) -> None:
        self.seconds = seconds
        super().__init__(source, message)


class SourceCoolingDown(SourceError):
    """The source is paused after a rate limit (CORE's shared cooldown); no
    request was sent. Retrieve reports it as a skipped source, not an error."""


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[Any, httpx.AsyncClient]]" = (
    weakref.WeakKeyDictionary()
)
_clients_lock = threading.Lock()


def _client() -> httpx.AsyncClient:
    """This event loop's shared client (made on first use).

    A client is bound to the loop it was first used in, so each loop gets
    its own; one that was closed, or made by a different
    ``httpx.AsyncClient`` (tests patch it), is replaced.
    """
    loop = asyncio.get_running_loop()
    factory = httpx.AsyncClient
    with _clients_lock:
        entry = _clients.get(loop)
        if entry is not None and entry[0] is factory and getattr(entry[1], "is_closed", False) is not True:
            return entry[1]
        client = factory(timeout=HTTP_TIMEOUT)
        _clients[loop] = (factory, client)
        return client


async def close_loop_client() -> None:
    """Close and forget this event loop's client (no-op when there is none)."""
    loop = asyncio.get_running_loop()
    with _clients_lock:
        entry = _clients.pop(loop, None)
    if entry is None:
        return
    try:
        await entry[1].aclose()
    except Exception as exc:  # noqa: BLE001 - closing must never fail a step
        logger.debug("closing the scholar HTTP client failed: %s", exc)


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """The Retry-After header in seconds (delta or HTTP date), clamped to
    [RETRY_AFTER_MIN, RETRY_AFTER_MAX]; None when absent or unreadable."""
    raw = (response.headers.get("Retry-After") or "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        seconds = when.timestamp() - _wall_now()
    if seconds != seconds:  # NaN
        return None
    return min(RETRY_AFTER_MAX, max(RETRY_AFTER_MIN, seconds))


def _file_cooldown_remaining(path: Path) -> float:
    """Seconds left of a shared cooldown file; 0 when none (an unreadable
    file counts as none)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        until = float(data.get("until", 0)) if isinstance(data, dict) else 0.0
    except FileNotFoundError:
        return 0.0
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("ignoring cooldown file %s: %s", path, exc)
        return 0.0
    return max(0.0, until - _wall_now())


# os.replace onto a cooldown file another process has open for reading
# fails on Windows (PermissionError): retried this many times, sleeping
# _REPLACE_BACKOFF_S, then twice that, and so on (at most about 0.3 s).
_REPLACE_TRIES = 5
_REPLACE_BACKOFF_S = 0.02


def _replace_with_retry(tmp: Path, path: Path) -> None:
    """os.replace(tmp, path), retried while it raises PermissionError."""
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(_REPLACE_BACKOFF_S * (2 ** attempt))


def _write_file_cooldown(path: Path, seconds: float, reason: str) -> None:
    """Write a shared cooldown of ``seconds`` from now (atomically). A longer
    cooldown already in place is kept (never shortened). The replace is
    retried while another process holds the file open, and the temp file
    never stays behind."""
    path = Path(path)
    if _file_cooldown_remaining(path) >= float(seconds):
        return
    now = _wall_now()
    payload = {"until": now + float(seconds), "set_at": now, "seconds": float(seconds), "reason": reason}
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        _replace_with_retry(tmp, path)
    except OSError as exc:  # disk trouble or a held file should not block search
        logger.warning("could not write the cooldown to %s: %s", path, exc)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - nothing more to do
            logger.debug("could not remove %s: %s", tmp, exc)


def core_cooldown_remaining() -> float:
    """Seconds left of CORE's shared cooldown; 0 when none (an unreadable
    file counts as none)."""
    return _file_cooldown_remaining(Path(CORE_COOLDOWN_PATH))


def start_core_cooldown(seconds: float, reason: str = "HTTP 429") -> None:
    """Pause CORE for ``seconds`` in every process (written atomically)."""
    _write_file_cooldown(Path(CORE_COOLDOWN_PATH), seconds, reason)


def _s2_cooldown_path() -> Path:
    raw = os.getenv("S2_COOLDOWN_PATH", "").strip()
    return Path(raw) if raw else S2_COOLDOWN_DEFAULT_PATH


def _s2_has_key() -> bool:
    return bool(os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip())


def s2_cooldown_remaining() -> float:
    """Seconds left of Semantic Scholar's shared anonymous cooldown; 0 when
    none, or when a key is set (the cooldown is for anonymous calls)."""
    if _s2_has_key():
        return 0.0
    return _file_cooldown_remaining(_s2_cooldown_path())


def start_s2_cooldown(seconds: float = S2_ANON_COOLDOWN, reason: str = "HTTP 429") -> None:
    """Pause anonymous Semantic Scholar calls in every process."""
    _write_file_cooldown(_s2_cooldown_path(), seconds, reason)

async def _get(client: httpx.AsyncClient, source: str, url: str, **kwargs) -> httpx.Response:
    """GET that turns transport failures into SourceError (SourceTimeout for
    an httpx timeout)."""
    try:
        return await client.get(url, **kwargs)
    except httpx.TimeoutException as exc:
        timeout = kwargs.get("timeout")
        seconds = float(timeout) if isinstance(timeout, (int, float)) else None
        waited = f"no reply within {seconds:.3g} s" if seconds is not None else "no reply in time"
        raise SourceTimeout(source, f"{waited} ({type(exc).__name__})", seconds=seconds) from exc
    except httpx.HTTPError as exc:
        raise SourceError(source, f"request failed: {type(exc).__name__}: {exc}") from exc


def _check(response: httpx.Response, source: str, *, allow: tuple[int, ...] = ()) -> None:
    """Raise SourceError for any non-2xx status not explicitly allowed."""
    status = response.status_code
    if status in allow or 200 <= status < 300:
        return
    raise SourceError(source, "unexpected response", status=status)


def _json_body(response: httpx.Response, source: str) -> dict:
    try:
        data = response.json()
    except ValueError as exc:
        raise SourceError(source, "response was not JSON", status=response.status_code) from exc
    return data if isinstance(data, dict) else {}


def _openalex_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    key = os.getenv("OPENALEX_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    # OpenAlex also accepts email for polite pool
    mailto = os.getenv("CROSSREF_MAILTO", "")
    if mailto:
        headers["User-Agent"] = f"qa-agent/0.1 (mailto:{mailto})"
    return headers


def _openalex_params(**extra) -> dict:
    params = {"select": OPENALEX_SELECT, **extra}
    api_key = os.getenv("OPENALEX_API_KEY", "")
    if api_key:
        params["api_key"] = api_key
    return params


def _crossref_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    mailto = os.getenv("CROSSREF_MAILTO", "")
    if mailto:
        headers["User-Agent"] = f"qa-agent/0.1 (mailto:{mailto})"
    return headers


def _crossref_params() -> dict[str, str]:
    """The mailto query parameter that moves Crossref calls to the polite pool.

    Logs one warning per process when CROSSREF_MAILTO is empty.
    """
    global _mailto_warned
    mailto = os.getenv("CROSSREF_MAILTO", "").strip()
    if mailto:
        return {"mailto": mailto}
    if not _mailto_warned:
        _mailto_warned = True
        logger.warning(
            "CROSSREF_MAILTO is empty: Crossref requests use the anonymous pool "
            "(slower, stricter limits). Set it in .env."
        )
    return {}


# ---------------------------------------------------------------------------
# OpenAlex daily budget
# ---------------------------------------------------------------------------

def _today() -> str:
    return date.today().isoformat()


def _openalex_daily_budget() -> int:
    raw = os.getenv("OPENALEX_DAILY_BUDGET", "").strip()
    try:
        return int(raw) if raw else OPENALEX_DEFAULT_DAILY_BUDGET
    except ValueError:
        return OPENALEX_DEFAULT_DAILY_BUDGET


def _consume_openalex_budget() -> int:
    """Count one OpenAlex *search* against today's budget, before the request.

    Raises SourceError once the budget is reached. Single-record lookups are
    free and do not go through here.
    """
    limit = _openalex_daily_budget()
    path = Path(OPENALEX_BUDGET_PATH)
    today = _today()
    count = 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("budget file is not a JSON object")
        if data.get("date") == today:
            count = int(data.get("count", 0))
    except FileNotFoundError:
        pass  # first search of the day on this machine
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "OpenAlex budget file %s is unreadable (%s); restarting today's count at 0", path, exc
        )
        count = 0

    if count >= limit:
        raise SourceError(
            "openalex",
            f"daily search budget of {limit} reached ({path.name}); resets tomorrow",
        )

    count += 1
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"date": today, "count": count}), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - disk trouble should not block search
        logger.warning("could not persist OpenAlex budget to %s: %s", path, exc)
    return count


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------

@dataclass
class PaperResult:
    openalex_id: str
    title: str
    doi: str | None
    abstract: str | None
    authors: list[str]
    publication_year: int | None
    source: str | None
    cited_by_count: int
    type: str | None
    is_retracted: bool = False


def _parse_openalex_work(work: dict) -> dict:
    """Parse an OpenAlex work record into a clean dict."""
    # OpenAlex stores abstracts as inverted indexes; reconstruct them
    abstract = None
    abstract_inv = work.get("abstract_inverted_index")
    if abstract_inv:
        word_positions: list[tuple[int, str]] = []
        for word, positions in abstract_inv.items():
            for pos in positions:
                word_positions.append((pos, word))
        word_positions.sort()
        abstract = " ".join(w for _, w in word_positions)

    authors = []
    for authorship in work.get("authorships", []) or []:
        author = authorship.get("author", {}) or {}
        name = author.get("display_name", "")
        if name:
            authors.append(name)

    doi_raw = work.get("doi", "") or ""
    doi = doi_raw.replace("https://doi.org/", "") if doi_raw else None

    source_name = None
    primary_location = work.get("primary_location", {}) or {}
    if primary_location:
        source_obj = primary_location.get("source")
        if source_obj:
            source_name = source_obj.get("display_name")

    return {
        "openalex_id": work.get("id", ""),
        "title": work.get("title", "") or "",
        "doi": doi,
        "abstract": abstract,
        "authors": authors,
        "publication_year": work.get("publication_year"),
        "source": source_name,
        "cited_by_count": work.get("cited_by_count", 0),
        "type": work.get("type"),
        "is_retracted": bool(work.get("is_retracted", False)),
    }


@server.tool(
    name="search_papers",
    description="Search for academic papers using OpenAlex. Returns titles, abstracts, DOIs, and authors. Retracted works are dropped.",
)
async def search_papers(query: str, max_results: int = 5) -> list[dict]:
    """Search OpenAlex for papers matching the query.

    Args:
        query: Search terms for finding papers.
        max_results: Maximum number of results to return (default 5, max 25).
    """
    max_results = min(max_results, 25)
    params = _openalex_params(search=query, per_page=max_results)

    _consume_openalex_budget()

    response = await _get(
        _client(), "openalex", f"{OPENALEX_BASE}/works",
        params=params, headers=_openalex_headers(), timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "openalex")

    data = _json_body(response, "openalex")
    parsed = [_parse_openalex_work(work) for work in data.get("results", []) or []]
    kept = [p for p in parsed if not p["is_retracted"]]
    dropped = len(parsed) - len(kept)
    if dropped:
        logger.info("search_papers: dropped %d retracted work(s) for query %r", dropped, query)
    return kept


# ---------------------------------------------------------------------------
# get_paper: single-record lookup by DOI, OpenAlex id or arXiv id
# ---------------------------------------------------------------------------

_OPENALEX_ID_RE = re.compile(r"^W\d+$", re.IGNORECASE)
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
_ARXIV_NEW_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
_ARXIV_OLD_RE = re.compile(r"^[a-z\-]+(\.[A-Z]{2})?/\d{7}(v\d+)?$")


def _strip_prefix(value: str, *prefixes: str) -> tuple[str, bool]:
    lowered = value.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix.lower()):
            return value[len(prefix):], True
    return value, False


def _classify_identifier(identifier: str) -> tuple[str, str]:
    """Return ("openalex" | "doi" | "arxiv", normalised id) or raise ValueError."""
    s = (identifier or "").strip()
    s, _ = _strip_prefix(s, "https://doi.org/", "http://doi.org/", "doi:")
    s, _ = _strip_prefix(s, "https://openalex.org/", "http://openalex.org/")
    s, is_arxiv = _strip_prefix(s, "arxiv:", "https://arxiv.org/abs/", "http://arxiv.org/abs/")
    s = s.strip().strip("/")

    if _OPENALEX_ID_RE.match(s) and not is_arxiv:
        return "openalex", s.upper()
    if _DOI_RE.match(s) and not is_arxiv:
        return "doi", s
    if _ARXIV_NEW_RE.match(s) or _ARXIV_OLD_RE.match(s):
        return "arxiv", s
    raise ValueError(f"Unrecognised identifier: {identifier!r} (expected a DOI, OpenAlex W-id or arXiv id)")


async def _openalex_single(client: httpx.AsyncClient, path_id: str) -> dict | None:
    """Free OpenAlex single-record lookup; None on 404."""
    response = await _get(
        client, "openalex", f"{OPENALEX_BASE}/works/{path_id}",
        params=_openalex_params(), headers=_openalex_headers(),
        timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "openalex", allow=(404,))
    if response.status_code == 404:
        return None
    return _parse_openalex_work(_json_body(response, "openalex"))


def _parse_s2_paper(paper: dict) -> dict:
    ext_ids = paper.get("externalIds") or {}
    authors = [a.get("name", "") for a in (paper.get("authors") or []) if a.get("name")]
    return {
        "s2_id": paper.get("paperId", ""),
        "title": paper.get("title", "") or "",
        "doi": ext_ids.get("DOI"),
        "arxiv_id": ext_ids.get("ArXiv"),
        "abstract": paper.get("abstract"),
        "authors": authors,
        "publication_year": paper.get("year"),
        "venue": paper.get("venue", ""),
        "cited_by_count": paper.get("citationCount", 0),
        "publication_types": paper.get("publicationTypes", []) or [],
    }


def _s2_as_openalex_shape(paper: dict) -> dict:
    """Map a Semantic Scholar record onto the search_papers dict shape."""
    s2 = _parse_s2_paper(paper)
    types = s2["publication_types"]
    return {
        "openalex_id": "",
        "title": s2["title"],
        "doi": s2["doi"],
        "abstract": s2["abstract"],
        "authors": s2["authors"],
        "publication_year": s2["publication_year"],
        "source": s2["venue"] or None,
        "cited_by_count": s2["cited_by_count"],
        "type": types[0].lower() if types else None,
        "is_retracted": None,  # Semantic Scholar does not expose retraction status
        "s2_id": s2["s2_id"],
        "arxiv_id": s2["arxiv_id"],
    }


@server.tool(
    name="get_paper",
    description="Look up one paper by DOI, OpenAlex work id (W...) or arXiv id. Uses the free OpenAlex single-record endpoint, falling back to Semantic Scholar.",
)
async def get_paper(identifier: str) -> dict | None:
    """Resolve a single paper record.

    Args:
        identifier: A DOI (bare, doi: or https://doi.org/ form), an OpenAlex
            work id such as W2741809807, or an arXiv id such as 1706.03762.

    Returns the same normalised dict as search_papers plus ``resolved_by``
    ("openalex" or "semantic_scholar") and ``identifier``. Returns None when
    neither source knows the identifier.
    """
    kind, value = _classify_identifier(identifier)

    if kind == "openalex":
        openalex_path, s2_id = value, None
    elif kind == "doi":
        openalex_path, s2_id = f"https://doi.org/{value}", f"DOI:{value}"
    else:  # arxiv
        bare = re.sub(r"v\d+$", "", value)
        openalex_path, s2_id = f"https://doi.org/10.48550/arXiv.{bare}", f"arXiv:{bare}"

    record = await _openalex_single(_client(), openalex_path)
    if record is not None:
        return {**record, "resolved_by": "openalex", "identifier": identifier}

    if s2_id is None:
        return None

    response = await _s2_get(f"/paper/{s2_id}", {"fields": S2_FIELDS})
    _check(response, "semantic_scholar", allow=(404,))
    if response.status_code == 404:
        return None
    paper = _json_body(response, "semantic_scholar")
    if not paper.get("paperId") and not paper.get("title"):
        return None
    return {**_s2_as_openalex_shape(paper), "resolved_by": "semantic_scholar", "identifier": identifier}


# ---------------------------------------------------------------------------
# DOI verification: Crossref, then DataCite
# ---------------------------------------------------------------------------

def _clean_doi(doi: str) -> str:
    doi = (doi or "").strip()
    doi, _ = _strip_prefix(doi, "https://doi.org/", "http://doi.org/", "doi:")
    return doi.strip()


def _normalise_title(title: str) -> str:
    """Lower-case ASCII words only: HTML entities and tags, accents,
    punctuation and whitespace runs are removed."""
    text = html.unescape(title or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return text.strip()


def _titles_match(expected: str, actual: str, threshold: float = 0.8) -> bool:
    """Tolerant title comparison.

    Equal after normalisation, or one title is a (>= 3 word) prefix of the
    other (subtitle dropped), or the token-overlap ratio
    |A & B| / max(|A|, |B|) is at least ``threshold``.
    """
    a = _normalise_title(expected)
    b = _normalise_title(actual)
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if len(short) >= 3 and long_[: len(short)] == short:
        return True
    sa, sb = set(ta), set(tb)
    return len(sa & sb) / max(len(sa), len(sb)) >= threshold


async def _lookup_crossref(client: httpx.AsyncClient, doi: str) -> dict | None:
    await ratelimit.CROSSREF.acquire()
    response = await _get(
        client, "crossref", f"{CROSSREF_BASE}/works/{doi}",
        params=_crossref_params(), headers=_crossref_headers(),
        timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "crossref", allow=(404,))
    if response.status_code == 404:
        return None
    message = _json_body(response, "crossref").get("message", {}) or {}
    titles = message.get("title", []) or []
    return {
        "registry": "crossref",
        "title": titles[0] if titles else "",
        "type": message.get("type", "") or "",
        "publisher": message.get("publisher", "") or "",
    }


async def _lookup_datacite(client: httpx.AsyncClient, doi: str) -> dict | None:
    response = await _get(
        client, "datacite", f"{DATACITE_BASE}/dois/{doi}",
        headers={"Accept": "application/vnd.api+json", "User-Agent": USER_AGENT},
        timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "datacite", allow=(404,))
    if response.status_code == 404:
        return None
    attrs = (_json_body(response, "datacite").get("data", {}) or {}).get("attributes", {}) or {}
    titles = attrs.get("titles", []) or []
    title = ""
    if titles and isinstance(titles[0], dict):
        title = titles[0].get("title", "") or ""
    publisher = attrs.get("publisher", "") or ""
    if isinstance(publisher, dict):
        publisher = publisher.get("name", "") or ""
    types = attrs.get("types", {}) or {}
    return {
        "registry": "datacite",
        "title": title,
        "type": types.get("resourceTypeGeneral", "") or "",
        "publisher": publisher,
    }


@server.tool(
    name="verify_doi",
    description="Verify that a DOI exists in Crossref (or DataCite for arXiv/Zenodo DOIs) and check if its title matches.",
)
async def verify_doi(doi: str, expected_title: str = "") -> dict:
    """Verify a DOI exists in Crossref or DataCite.

    Args:
        doi: The DOI to verify (e.g. "10.1234/example").
        expected_title: Optional title to check against the registry record.
    """
    doi = _clean_doi(doi)

    record = None
    client = _client()
    if not doi.lower().startswith(DATACITE_PREFIXES):
        record = await _lookup_crossref(client, doi)
    if record is None:
        record = await _lookup_datacite(client, doi)

    if record is None:
        return {
            "valid": False,
            "doi": doi,
            "registry": None,
            "error": "DOI not found in Crossref or DataCite",
        }

    result = {
        "valid": True,
        "doi": doi,
        "registry": record["registry"],
        "title": record["title"],
        # Kept for callers written against the Crossref-only version.
        "crossref_title": record["title"],
        "type": record["type"],
        "publisher": record["publisher"],
    }
    if expected_title:
        result["title_match"] = _titles_match(expected_title, record["title"])
        result["expected_title"] = expected_title
    return result


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def _s2_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
    if key:
        headers["x-api-key"] = key
    return headers


async def _s2_get(path: str, params: dict, attempts: int = S2_ATTEMPTS) -> httpx.Response:
    """Rate-limited Semantic Scholar GET.

    Returns the response (which may be a 404 for single-paper lookups). A
    429 with Retry-After is retried after it (at most S2_MAX_BACKOFF s),
    ``attempts`` requests in all, unless the wait would pass the caller's
    deadline. A 429 without Retry-After is retried once, after
    S2_KEYED_RETRY_WAIT and the 1 req/s limiter, only with a key and only
    when the deadline leaves room (_s2_keyed_retry_fits); an anonymous one
    is never retried (its shared cooldown applies). When it gives up it
    starts S2's cooldown (_s2_cool_down) and raises SourceError(status=429).
    """
    source = "semantic_scholar"
    keyed_retried = False
    for attempt in range(attempts):
        await ratelimit.SEMANTIC_SCHOLAR.acquire()
        response = await _get(
            _client(), source, f"{S2_BASE}{path}", params=params, headers=_s2_headers(),
            timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
        )
        if response.status_code != 429:
            return response
        retry_after = _retry_after_seconds(response)
        if retry_after is None:
            if (not keyed_retried and attempt < attempts - 1 and _s2_has_key()
                    and _s2_keyed_retry_fits()):
                keyed_retried = True
                logger.info("Semantic Scholar answered 429 to a keyed request; one retry in %.1f s",
                            S2_KEYED_RETRY_WAIT)
                await ratelimit.backoff_sleep(S2_KEYED_RETRY_WAIT)
                continue
            _s2_cool_down(None)
            raise SourceError(source, "rate limited (no Retry-After)", status=429)
        if attempt == attempts - 1:
            _s2_cool_down(retry_after)
            break
        wait = min(retry_after, S2_MAX_BACKOFF)
        remaining = ratelimit.deadline_remaining()
        if remaining is not None and wait + ratelimit.MIN_REQUEST_TIMEOUT >= remaining:
            _s2_cool_down(retry_after)
            raise SourceError(
                source, f"rate limited; a retry after {wait:g} s would pass the caller's deadline",
                status=429,
            )
        await ratelimit.backoff_sleep(wait)
    raise SourceError(source, f"rate limited after {attempts} attempts", status=429)


def _s2_keyed_retry_fits() -> bool:
    """True when S2_KEYED_RETRY_WAIT plus one shortest request (and the
    limiter's spacing) still fit before the caller's deadline (always
    without one)."""
    remaining = ratelimit.deadline_remaining()
    return remaining is None or S2_KEYED_RETRY_WAIT + ratelimit.MIN_REQUEST_TIMEOUT < remaining


def _s2_cool_down(retry_after: float | None) -> None:
    """Pause S2 for its Retry-After, else S2_COOLDOWN_DEFAULT (capped); an
    anonymous client also pauses every process for S2_ANON_COOLDOWN."""
    seconds = min(retry_after if retry_after is not None else S2_COOLDOWN_DEFAULT, S2_COOLDOWN_MAX)
    ratelimit.start_cooldown("semantic_scholar", seconds)
    logger.info("Semantic Scholar rate-limited us; pausing it for %.0f s", seconds)
    if not _s2_has_key():
        start_s2_cooldown(max(S2_ANON_COOLDOWN, seconds), "HTTP 429 without an API key")


@server.tool(
    name="search_semantic_scholar",
    description="Search Semantic Scholar for papers. Returns titles, abstracts, DOIs, citations.",
)
async def search_semantic_scholar(query: str, max_results: int = 5) -> list[dict]:
    """Search Semantic Scholar for papers matching the query.

    Args:
        query: Search terms for finding papers.
        max_results: Maximum number of results (default 5, max 20).
    """
    max_results = min(max_results, 20)
    params = {"query": query, "limit": max_results, "fields": S2_FIELDS}

    response = await _s2_get("/paper/search", params)
    _check(response, "semantic_scholar")
    data = _json_body(response, "semantic_scholar")
    return [_parse_s2_paper(paper) for paper in data.get("data", []) or []]


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------

@server.tool(
    name="search_arxiv",
    description="Search arXiv for preprints. Returns titles, abstracts, authors. Tier 3 (not peer-reviewed).",
)
async def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv for preprints matching the query.

    Args:
        query: Search terms for finding preprints.
        max_results: Maximum number of results (default 5, max 10).
    """
    max_results = min(max_results, 10)

    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    # One request every 3 s; the limiter stamps before the request so a
    # failed call still delays the next one.
    await ratelimit.ARXIV.acquire()
    response = await _get(
        _client(), "arxiv", ARXIV_BASE, params=params, timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "arxiv")

    # Parse Atom XML response
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    try:
        root = ET.fromstring(response.text)
    except ET.ParseError as exc:
        raise SourceError("arxiv", f"malformed Atom feed: {exc}", status=response.status_code) from exc

    results = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        title = title_el.text.strip().replace("\n", " ") if title_el is not None and title_el.text else ""

        summary_el = entry.find("atom:summary", ns)
        abstract = summary_el.text.strip().replace("\n", " ") if summary_el is not None and summary_el.text else ""

        id_el = entry.find("atom:id", ns)
        arxiv_url = id_el.text.strip() if id_el is not None and id_el.text else ""
        arxiv_id = arxiv_url.split("/abs/")[-1] if "/abs/" in arxiv_url else arxiv_url

        authors = []
        for author_el in entry.findall("atom:author", ns):
            name_el = author_el.find("atom:name", ns)
            if name_el is not None and name_el.text:
                authors.append(name_el.text.strip())

        published_el = entry.find("atom:published", ns)
        year = None
        if published_el is not None and published_el.text:
            year = int(published_el.text[:4])

        doi = None
        doi_el = entry.find("arxiv:doi", ns)
        if doi_el is not None and doi_el.text:
            doi = doi_el.text.strip()

        results.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "doi": doi,
            "abstract": abstract,
            "authors": authors,
            "publication_year": year,
            "url": arxiv_url,
            "cited_by_count": 0,
        })

    return results


# ---------------------------------------------------------------------------
# Europe PMC
# ---------------------------------------------------------------------------

_EPMC_WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")
_EPMC_OPERATORS = frozenset({"AND", "OR", "NOT"})


def _europe_pmc_query(query: str) -> str:
    """``TITLE:(words) OR ABSTRACT:(words)`` for a free-text query.

    Only word characters (inner hyphens and apostrophes kept) reach the
    query syntax, so brackets, quotes or field names in the text cannot
    change it; the operator words AND, OR and NOT are lower-cased (plain
    words). A query without words is sent as it is.
    """
    words = [w.lower() if w in _EPMC_OPERATORS else w for w in _EPMC_WORD_RE.findall(query or "")]
    if not words:
        return query
    terms = " ".join(words)
    return f"TITLE:({terms}) OR ABSTRACT:({terms})"


@server.tool(
    name="search_europe_pmc",
    description="Search Europe PMC for biomedical literature. Free, no API key required. Tier 1 (peer-reviewed).",
)
async def search_europe_pmc(query: str, max_results: int = 5) -> list[dict]:
    """Search Europe PMC for biomedical papers matching the query.

    Args:
        query: Search terms for finding biomedical papers.
        max_results: Maximum number of results (default 5, max 15).
    """
    max_results = min(max_results, 15)

    # synonym=false: no MeSH synonym expansion (wider terms, more server
    # work); core: the abstract comes in the same request; titles and
    # abstracts only (see the module docstring).
    params = {
        "query": _europe_pmc_query(query),
        "resultType": "core",
        "synonym": "false",
        "format": "json",
        "pageSize": max_results,
    }

    response = await _get(
        _client(), "europe_pmc", f"{EUROPEPMC_BASE}/search", params=params,
        timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "europe_pmc")

    data = _json_body(response, "europe_pmc")
    papers = (data.get("resultList", {}) or {}).get("result", []) or []

    results = []
    for paper in papers:
        pmid = paper.get("pmid", "")

        authors_str = paper.get("authorString", "")
        authors = [a.strip() for a in authors_str.split(",") if a.strip()] if authors_str else []

        pub_year = paper.get("pubYear")
        if pub_year is not None:
            try:
                pub_year = int(pub_year)
            except (ValueError, TypeError):
                pub_year = None

        # PMC and preprint (PPR) records have no pmid: link by source and id.
        kind, ident = ("MED", pmid) if pmid else (paper.get("source"), paper.get("id"))
        url = f"https://europepmc.org/article/{kind}/{ident}" if kind and ident else None

        results.append({
            "title": paper.get("title", ""),
            "doi": paper.get("doi"),
            "abstract": paper.get("abstractText"),
            "authors": authors,
            "publication_year": pub_year,
            "source": paper.get("journalTitle", ""),
            "cited_by_count": paper.get("citedByCount", 0),
            "pmid": pmid,
            "url": url,
        })

    return results


# ---------------------------------------------------------------------------
# CORE (open-access research papers)
# ---------------------------------------------------------------------------

def _core_headers() -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    key = os.getenv("CORE_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


@server.tool(
    name="search_core",
    description="Search CORE for open-access research papers. Works without a key (about 10 requests per 10 minutes); CORE_API_KEY raises the limit. Tier 1 (peer-reviewed).",
)
async def search_core(query: str, max_results: int = 5) -> list[dict]:
    """Search CORE for open-access papers matching the query.

    Args:
        query: Search terms for finding papers.
        max_results: Maximum number of results (default 5, max 10).
    """
    max_results = min(max_results, 10)
    params = {"q": query, "limit": max_results}

    remaining = core_cooldown_remaining()
    if remaining > 0:
        raise SourceCoolingDown(
            "core", f"paused after a rate limit; {remaining:.0f} s of the cooldown left", status=429,
        )
    # 10 requests per 10 minutes without a key. Note the trailing slash: CORE
    # 301-redirects /search/works to /search/works/, and an unfollowed
    # redirect used to be swallowed as an empty result.
    await ratelimit.CORE.acquire()
    response = await _get(
        _client(), "core", f"{CORE_BASE}/search/works/",
        params=params, headers=_core_headers(), follow_redirects=True,
        timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    if response.status_code == 429:
        wait = _retry_after_seconds(response) or CORE_COOLDOWN_DEFAULT
        start_core_cooldown(wait)
        raise SourceError("core", f"rate limited; CORE paused for {wait:.0f} s", status=429)
    _check(response, "core")
    data = _json_body(response, "core")

    results = []
    for paper in data.get("results", []) or []:
        authors = []
        for author in paper.get("authors", []) or []:
            name = author.get("name", "")
            if name:
                authors.append(name)

        # Use abstract if available, otherwise truncate fullText
        abstract = paper.get("abstract") or ""
        if not abstract:
            full_text = paper.get("fullText") or ""
            abstract = full_text[:500] if full_text else None

        pub_year = paper.get("yearPublished")
        if pub_year is not None:
            try:
                pub_year = int(pub_year)
            except (ValueError, TypeError):
                pub_year = None

        results.append({
            "title": paper.get("title", ""),
            "doi": paper.get("doi"),
            "abstract": abstract,
            "authors": authors,
            "publication_year": pub_year,
            "download_url": paper.get("downloadUrl"),
            "cited_by_count": paper.get("citationCount", 0),
        })

    return results


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------

def _wikipedia_headers() -> dict[str, str]:
    return {"Accept": "application/json", "User-Agent": USER_AGENT}


async def _wikipedia_summary(title: str) -> tuple[str, str | None]:
    """(extract, revision) from the REST summary, which gives the extract
    and the revision it was built from in one call; ("", None) on any
    failure (the caller falls back to the search snippet)."""
    title_path = title.replace(" ", "_")
    try:
        response = await _get(
            _client(), "wikipedia",
            f"{WIKIPEDIA_BASE}/page/summary/{quote(title_path, safe='')}",
            headers=_wikipedia_headers(), timeout=ratelimit.request_timeout(15.0),
        )
        if response.status_code != 200:
            return "", None
        data = response.json()
        rev = data.get("revision")
        return data.get("extract", "") or "", str(rev) if rev else None
    except Exception:  # noqa: BLE001 - the snippet stands in
        return "", None


@server.tool(
    name="search_wikipedia",
    description="Search Wikipedia for background information on established concepts. Background tier source; cited by exact revision.",
)
async def search_wikipedia(query: str, max_results: int = 3) -> list[dict]:
    """Search Wikipedia for articles matching the query.

    Args:
        query: Search terms for finding Wikipedia articles.
        max_results: Maximum number of results (default 3, max 5).
    """
    max_results = min(max_results, 5)

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
        "srprop": "snippet|titlesnippet|size|wordcount|timestamp",
    }

    response = await _get(
        _client(), "wikipedia", WIKIPEDIA_API, params=params, headers=_wikipedia_headers(),
        timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "wikipedia")

    data = _json_body(response, "wikipedia")
    search_results = (data.get("query", {}) or {}).get("search", []) or []
    # The summaries are fetched side by side (at most 5, one per hit).
    summaries = await asyncio.gather(*(_wikipedia_summary(item.get("title", "")) for item in search_results))

    results = []
    for item, (summary, revision) in zip(search_results, summaries):
        title = item.get("title", "")
        title_path = title.replace(" ", "_")
        if not summary:
            summary = re.sub(r"<[^>]+>", "", item.get("snippet", "") or "")

        if revision:
            # Percent-encode the title as a query value: "AT&T" and "C++"
            # would otherwise break the oldid link. Parentheses stay readable.
            url = (
                "https://en.wikipedia.org/w/index.php?title="
                f"{quote(title_path, safe='()_:,!*')}&oldid={revision}"
            )
        else:
            logger.warning(
                "search_wikipedia: no revision available for %r; citing the live page instead", title
            )
            url = f"https://en.wikipedia.org/wiki/{quote(title_path, safe='()_:,!*')}"

        results.append({
            "title": title,
            "abstract": summary,
            "url": url,
            "revision": revision,
            "source": "wikipedia",
            "word_count": item.get("wordcount", 0),
            "timestamp": item.get("timestamp", ""),
        })

    return results


if __name__ == "__main__":
    import asyncio
    asyncio.run(server.run_stdio_async())
