"""Learning MCP server: structure for roadmaps from free, keyless sources.

Tools (every one returns plain JSON; source text is data and is stripped of
HTML here, escaped again by the page):

- ``openalex_topics(query, max_results=5)``: OpenAlex topics with their
  description, keywords and subfield / field / domain (1 OpenAlex unit).
- ``openalex_top_works(topic_ids, per_topic=2)``: the most cited works whose
  primary topic is one of the ids, grouped by topic (1 OpenAlex unit).
- ``wikipedia_outline(query, max_links=20)``: the best-matching article, its
  revision, and the articles its lead paragraphs link to, in reading order
  (no disambiguation pages, years or "List of" pages), each with a
  two-sentence extract and its revision. The lead is read with
  action=parse&section=0&prop=text|revid rather than prop=links, whose list
  is alphabetical and includes every sidebar and navigation-box link.
- ``search_wikimedia(project, query, max_results=3)``: Wikibooks or
  Wikiversity pages (namespace 0) with their full URL.
- ``search_open_library(query, max_results=5)``: catalogue records (title,
  authors, first year, editions, ebook access). A catalogue match, not a
  recommendation.

OpenAlex calls share scholar's daily budget (scholar._consume_openalex_budget)
and polite-pool headers. Wikimedia calls are spaced 0.2 s apart and Open
Library calls 1 s apart by this module's own limiters; every request sends a
descriptive User-Agent (with the CROSSREF_MAILTO address for Open Library
when it is set).

``build_learning_server(mode)`` wraps the server for live / replay / record
with its own cassette folder (tests/replay/cassettes/learning).
"""

from __future__ import annotations

import html
import logging
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from mcp.server import MCPServer

from qa_agent.servers import ratelimit
from qa_agent.servers.scholar import (
    HTTP_TIMEOUT,
    OPENALEX_BASE,
    USER_AGENT,
    WIKIPEDIA_API,
    SourceError,
    _check,
    _client,
    _consume_openalex_budget,
    _get,
    _json_body,
    _openalex_headers,
)

logger = logging.getLogger(__name__)

server = MCPServer(
    name="learning",
    description="Structure for learning roadmaps: OpenAlex topics and top works, Wikipedia outlines, "
                "Wikibooks / Wikiversity pages and Open Library records.",
)

WIKIMEDIA_PROJECTS = ("wikibooks", "wikiversity")
OPEN_LIBRARY_SEARCH = "https://openlibrary.org/search.json"
OPEN_LIBRARY_BASE = "https://openlibrary.org"
LEARNING_CASSETTE_SUBDIR = "learning"

# This module's own limiters (scholar's limiters are not shared).
WIKIMEDIA = ratelimit.MinIntervalLimiter(0.2, name="wikimedia")
OPEN_LIBRARY = ratelimit.MinIntervalLimiter(1.0, name="open_library")
LIMITERS = {"wikimedia": WIKIMEDIA, "open_library": OPEN_LIBRARY}

TOPIC_SELECT = "id,display_name,description,keywords,subfield,field,domain,works_count"
WORK_SELECT = "id,display_name,doi,publication_year,cited_by_count,primary_topic"
MAX_TOPIC_IDS = 5
MAX_OUTLINE_LINKS = 20

_BLOCK_TAG_RE = re.compile(r"</?(?:p|br|div|li|ul|ol|h\d|tr|td|table|section)\b[^>]*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_TOPIC_ID_RE = re.compile(r"^T\d+$", re.IGNORECASE)
_YEAR_TITLE_RE = re.compile(r"^(?:\d{1,4}s?|\d{1,4} (?:BC|BCE|AD|CE))$", re.IGNORECASE)
_SKIP_PREFIXES = ("list of ", "lists of ", "index of ", "outline of ", "timeline of ")


def strip_html(text: Any) -> str:
    """Tags removed, entities decoded, whitespace collapsed."""
    text = _TAG_RE.sub("", _BLOCK_TAG_RE.sub(" ", str(text or "")))
    return " ".join(html.unescape(text).split())


def _short_id(value: Any) -> str:
    """"https://openalex.org/T10320" -> "T10320"."""
    return str(value or "").rstrip("/").rsplit("/", 1)[-1]


def _wiki_headers() -> dict[str, str]:
    return {"Accept": "application/json", "User-Agent": USER_AGENT}


def _open_library_headers() -> dict[str, str]:
    mailto = os.getenv("CROSSREF_MAILTO", "").strip()
    agent = f"qa-agent/0.1 (mailto:{mailto})" if mailto else USER_AGENT
    return {"Accept": "application/json", "User-Agent": agent}


def wiki_url(title: str, revision: Any = None, base: str = "https://en.wikipedia.org") -> str:
    """The article's link, pinned to the revision when there is one."""
    path = str(title or "").replace(" ", "_")
    if revision:
        return f"{base}/w/index.php?title={quote(path, safe='()_:,!*')}&oldid={revision}"
    return f"{base}/wiki/{quote(path, safe='()_:,!*')}"


_PARAGRAPH_RE = re.compile(r"<p\b[^>]*>(.*?)</p>", re.IGNORECASE | re.DOTALL)
_WIKI_HREF_RE = re.compile(r"""<a\s[^>]*?href=["']/wiki/([^"'#?]+)[^"']*["']""", re.IGNORECASE)


def lead_links(text: Any) -> list[str]:
    """Article titles linked from the lead's paragraphs, in reading order.

    Only <p> paragraphs are read, so infoboxes, sidebars and navigation
    boxes (which list whole fields alphabetically) are left out; red links
    (no /wiki/ href) and other namespaces ("File:", "Help:") are skipped."""
    if isinstance(text, dict):
        text = text.get("*")
    titles: list[str] = []
    for paragraph in _PARAGRAPH_RE.findall(str(text or "")):
        for href in _WIKI_HREF_RE.findall(paragraph):
            name = unquote(href).replace("_", " ").strip()
            if name and ":" not in name and not _skip_title(name) and name not in titles:
                titles.append(name)
    return titles


def _skip_title(title: str) -> bool:
    low = title.strip().lower()
    return (not low or _YEAR_TITLE_RE.match(low) is not None or low.startswith(_SKIP_PREFIXES)
            or "(disambiguation)" in low)


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------


def parse_topic(raw: dict) -> dict:
    def _name(key: str) -> str:
        part = raw.get(key)
        return strip_html(part.get("display_name")) if isinstance(part, dict) else ""

    return {
        "id": _short_id(raw.get("id")),
        "name": strip_html(raw.get("display_name")),
        "description": strip_html(raw.get("description")),
        "keywords": [strip_html(k) for k in (raw.get("keywords") or []) if strip_html(k)][:10],
        "subfield": _name("subfield"),
        "field": _name("field"),
        "domain": _name("domain"),
        "works_count": int(raw.get("works_count") or 0),
        "url": f"https://openalex.org/{_short_id(raw.get('id'))}",
    }


@server.tool(
    name="openalex_topics",
    description="OpenAlex topics matching a query, with description, keywords and subfield/field/domain.",
)
async def openalex_topics(query: str, max_results: int = 5) -> list[dict]:
    """OpenAlex topics for the query (1 unit of the daily OpenAlex budget)."""
    max_results = max(1, min(int(max_results), 10))
    _consume_openalex_budget()
    response = await _get(
        _client(), "openalex", f"{OPENALEX_BASE}/topics",
        params={"search": query, "per-page": max_results, "select": TOPIC_SELECT},
        headers=_openalex_headers(), timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "openalex")
    results = _json_body(response, "openalex").get("results") or []
    return [parse_topic(t) for t in results if isinstance(t, dict) and t.get("id")][:max_results]


def parse_work(raw: dict) -> dict:
    doi = str(raw.get("doi") or "").replace("https://doi.org/", "").strip()
    topic = raw.get("primary_topic") if isinstance(raw.get("primary_topic"), dict) else {}
    return {
        "id": _short_id(raw.get("id")),
        "title": strip_html(raw.get("display_name") or raw.get("title")),
        "doi": doi,
        "year": raw.get("publication_year"),
        "cited_by_count": int(raw.get("cited_by_count") or 0),
        "topic_id": _short_id(topic.get("id")),
        "url": f"https://doi.org/{doi}" if doi else f"https://openalex.org/{_short_id(raw.get('id'))}",
    }


@server.tool(
    name="openalex_top_works",
    description="The most cited OpenAlex works whose primary topic is one of the given topic ids, grouped by topic.",
)
async def openalex_top_works(topic_ids: list[str], per_topic: int = 2) -> dict:
    """{topic_id: [work, ...]} for up to five topic ids (1 OpenAlex unit)."""
    ids = []
    for tid in topic_ids or []:
        short = _short_id(tid).upper()
        if _TOPIC_ID_RE.match(short) and short not in ids:
            ids.append(short)
    ids = ids[:MAX_TOPIC_IDS]
    if not ids:
        return {}
    per_topic = max(1, min(int(per_topic), 5))
    _consume_openalex_budget()
    response = await _get(
        _client(), "openalex", f"{OPENALEX_BASE}/works",
        params={"filter": f"primary_topic.id:{'|'.join(ids)},is_retracted:false",
                "sort": "cited_by_count:desc", "per-page": 25, "select": WORK_SELECT},
        headers=_openalex_headers(), timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "openalex")
    grouped: dict[str, list[dict]] = {tid: [] for tid in ids}
    for raw in _json_body(response, "openalex").get("results") or []:
        if not isinstance(raw, dict):
            continue
        work = parse_work(raw)
        bucket = grouped.get(work["topic_id"].upper())
        if bucket is not None and len(bucket) < per_topic and work["title"]:
            bucket.append(work)
    return grouped


# ---------------------------------------------------------------------------
# Wikipedia and Wikimedia
# ---------------------------------------------------------------------------


async def _wiki_get(api: str, params: dict, source: str = "wikipedia") -> dict:
    await WIKIMEDIA.acquire()
    response = await _get(_client(), source, api, params={**params, "format": "json"},
                          headers=_wiki_headers(), timeout=ratelimit.request_timeout(HTTP_TIMEOUT))
    _check(response, source)
    return _json_body(response, source)


@server.tool(
    name="wikipedia_outline",
    description="The Wikipedia article for a query, with the articles its lead links to (extracts and revisions).",
)
async def wikipedia_outline(query: str, max_links: int = 20) -> dict:
    """{"title", "revision", "url", "extract", "links": [{"title", "extract",
    "revision", "url"}]}; {} when nothing matches."""
    max_links = max(1, min(int(max_links), MAX_OUTLINE_LINKS))
    found = await _wiki_get(WIKIPEDIA_API, {"action": "query", "list": "search", "srsearch": query,
                                            "srlimit": 1, "srnamespace": 0})
    hits = (found.get("query") or {}).get("search") or []
    if not hits:
        return {}
    title = str(hits[0].get("title") or "")
    parsed = await _wiki_get(WIKIPEDIA_API, {"action": "parse", "page": title, "section": 0,
                                             "prop": "text|revid", "redirects": 1, "formatversion": 2,
                                             "disableeditsection": 1})
    parse = parsed.get("parse") or {}
    title = str(parse.get("title") or title)
    links = lead_links(parse.get("text"))
    titles = [title] + [t for t in links if t != title][: max_links]
    pages: dict[str, dict] = {}
    for start in range(0, len(titles), 20):
        batch = titles[start:start + 20]
        data = await _wiki_get(WIKIPEDIA_API, {
            "action": "query", "prop": "extracts|pageprops|revisions", "exintro": 1, "explaintext": 1,
            "exsentences": 2, "exlimit": 20, "rvprop": "ids", "redirects": 1, "titles": "|".join(batch),
            "formatversion": 2,
        })
        query_part = data.get("query") or {}
        renamed = {r.get("from"): r.get("to") for r in (query_part.get("redirects") or [])
                   + (query_part.get("normalized") or [])}
        by_title = {}
        for page in query_part.get("pages") or []:
            if page.get("missing") or "disambiguation" in (page.get("pageprops") or {}):
                continue
            revisions = page.get("revisions") or []
            rev = revisions[0].get("revid") if revisions else None
            by_title[page.get("title")] = {"title": page.get("title"), "extract": strip_html(page.get("extract")),
                                           "revision": rev, "url": wiki_url(page.get("title"), rev)}
        for asked in batch:
            once = renamed.get(asked, asked)
            page = by_title.get(renamed.get(once, once))
            if page is not None:
                pages[asked] = page
    main = pages.get(title) or {"title": title, "extract": "", "revision": parse.get("revid"),
                                "url": wiki_url(title, parse.get("revid"))}
    seen = {main["title"]}
    out_links = []
    for name in links:
        page = pages.get(name)
        if page and page["title"] not in seen and not _skip_title(page["title"]) and page["extract"]:
            seen.add(page["title"])
            out_links.append(page)
        if len(out_links) >= max_links:
            break
    return {**main, "links": out_links}


@server.tool(
    name="search_wikimedia",
    description="Search Wikibooks or Wikiversity (namespace 0) for learning pages.",
)
async def search_wikimedia(project: str, query: str, max_results: int = 3) -> list[dict]:
    """[{"title", "url", "snippet", "project"}] from en.<project>.org."""
    project = str(project or "").strip().lower()
    if project not in WIKIMEDIA_PROJECTS:
        raise SourceError(project or "wikimedia", f"project must be one of {WIKIMEDIA_PROJECTS}")
    max_results = max(1, min(int(max_results), 5))
    api = f"https://en.{project}.org/w/api.php"
    found = await _wiki_get(api, {"action": "query", "list": "search", "srsearch": query,
                                  "srnamespace": 0, "srlimit": max_results}, source=project)
    hits = [h for h in (found.get("query") or {}).get("search") or [] if h.get("title")][:max_results]
    if not hits:
        return []
    info = await _wiki_get(api, {"action": "query", "prop": "info", "inprop": "url",
                                 "titles": "|".join(h["title"] for h in hits), "formatversion": 2}, source=project)
    urls = {p.get("title"): p.get("fullurl") for p in (info.get("query") or {}).get("pages") or []}
    base = f"https://en.{project}.org"
    out = []
    for hit in hits:
        url = str(urls.get(hit["title"]) or "")
        if not url.startswith(("https://", "http://")):
            url = wiki_url(hit["title"], base=base)
        out.append({"title": strip_html(hit["title"]), "url": url, "snippet": strip_html(hit.get("snippet")),
                    "project": project})
    return out


# ---------------------------------------------------------------------------
# Open Library
# ---------------------------------------------------------------------------


@server.tool(
    name="search_open_library",
    description="Open Library catalogue records for a query (a catalogue match, not a recommendation).",
)
async def search_open_library(query: str, max_results: int = 5) -> list[dict]:
    """[{"title", "authors", "year", "edition_count", "ebook_access", "url"}]."""
    max_results = max(1, min(int(max_results), 10))
    await OPEN_LIBRARY.acquire()
    response = await _get(
        _client(), "open_library", OPEN_LIBRARY_SEARCH,
        params={"q": query, "limit": max_results,
                "fields": "key,title,author_name,first_publish_year,edition_count,ebook_access"},
        headers=_open_library_headers(), timeout=ratelimit.request_timeout(HTTP_TIMEOUT),
    )
    _check(response, "open_library")
    out = []
    for doc in _json_body(response, "open_library").get("docs") or []:
        key = str(doc.get("key") or "")
        title = strip_html(doc.get("title"))
        if not title or not key.startswith("/works/"):
            continue
        out.append({
            "title": title,
            "authors": [strip_html(a) for a in (doc.get("author_name") or [])][:3],
            "year": doc.get("first_publish_year"),
            "edition_count": int(doc.get("edition_count") or 0),
            "ebook_access": str(doc.get("ebook_access") or ""),
            "url": f"{OPEN_LIBRARY_BASE}{key}",
        })
    return out[:max_results]


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def learning_cassette_dir() -> Path:
    """tests/replay/cassettes/learning (looked up at call time)."""
    from qa_agent.harness import record

    return record.CASSETTE_DIR / LEARNING_CASSETTE_SUBDIR


def build_learning_server(mode: str = "live", cassette_dir: Path | str | None = None):
    """The learning server wrapped for live / replay / record / record_missing."""
    from qa_agent.harness.replay import ReplayableServer

    return ReplayableServer(server, mode=mode,
                            cassette_dir=cassette_dir if cassette_dir is not None else learning_cassette_dir())


if __name__ == "__main__":
    import asyncio

    asyncio.run(server.run_stdio_async())
