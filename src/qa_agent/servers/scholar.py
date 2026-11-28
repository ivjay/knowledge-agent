"""Scholar MCP server: multi-source scholarly search and DOI verification.

Sources:
- OpenAlex (Tier 1): main paper search
- Semantic Scholar (Tier 1): abstracts, citations, similar papers
- Europe PMC (Tier 1): biomedical literature (free, no key required)
- CORE (Tier 1): open-access research papers (free, no key required)
- arXiv (Tier 3): preprints, always labelled as not peer-reviewed
- Wikipedia (Background): definitions and established concepts
- Crossref (Check): DOI verification
"""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx
from mcp.server import MCPServer

server = MCPServer(
    name="scholar",
    description="Search scholarly papers, preprints, and encyclopedias; verify DOIs.",
)

OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_BASE = "https://api.crossref.org"
S2_BASE = "https://api.semanticscholar.org/graph/v1"
ARXIV_BASE = "https://export.arxiv.org/api/query"
EUROPEPMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CORE_BASE = "https://api.core.ac.uk/v3"
WIKIPEDIA_BASE = "https://en.wikipedia.org/api/rest_v1"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

# Rate limits:
# - OpenAlex: free key ~1000 searches/day
# - Crossref: mailto for polite pool (rate limit 10, 3 concurrent)
# - Semantic Scholar: 1 req/sec with key
# - arXiv: 1 req every 3 seconds
# - Europe PMC: no key required, be polite
# - CORE: free without registration, 5 requests per 10 seconds
# - Wikipedia: no hard limit, be polite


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


def _crossref_headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    mailto = os.getenv("CROSSREF_MAILTO", "")
    if mailto:
        headers["User-Agent"] = f"qa-agent/0.1 (mailto:{mailto})"
    return headers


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


def _parse_openalex_work(work: dict) -> dict:
    """Parse an OpenAlex work record into a clean dict."""
    # OpenAlex stores abstracts as inverted indexes; reconstruct them
    abstract = None
    abstract_inv = work.get("abstract_inverted_index")
    if abstract_inv:
        # Reconstruct from inverted index: {word: [positions]}
        word_positions: list[tuple[int, str]] = []
        for word, positions in abstract_inv.items():
            for pos in positions:
                word_positions.append((pos, word))
        word_positions.sort()
        abstract = " ".join(w for _, w in word_positions)

    authors = []
    for authorship in work.get("authorships", []):
        author = authorship.get("author", {})
        name = author.get("display_name", "")
        if name:
            authors.append(name)

    doi_raw = work.get("doi", "")
    doi = doi_raw.replace("https://doi.org/", "") if doi_raw else None

    source_name = None
    primary_location = work.get("primary_location", {})
    if primary_location:
        source_obj = primary_location.get("source")
        if source_obj:
            source_name = source_obj.get("display_name")

    return {
        "openalex_id": work.get("id", ""),
        "title": work.get("title", ""),
        "doi": doi,
        "abstract": abstract,
        "authors": authors,
        "publication_year": work.get("publication_year"),
        "source": source_name,
        "cited_by_count": work.get("cited_by_count", 0),
        "type": work.get("type"),
    }


@server.tool(
    name="search_papers",
    description="Search for academic papers using OpenAlex. Returns titles, abstracts, DOIs, and authors.",
)
async def search_papers(query: str, max_results: int = 5) -> list[dict]:
    """Search OpenAlex for papers matching the query.

    Args:
        query: Search terms for finding papers.
        max_results: Maximum number of results to return (default 5, max 25).
    """
    max_results = min(max_results, 25)

    params = {
        "search": query,
        "per_page": max_results,
        "select": "id,title,doi,abstract_inverted_index,authorships,publication_year,primary_location,cited_by_count,type",
    }

    api_key = os.getenv("OPENALEX_API_KEY", "")
    if api_key:
        params["api_key"] = api_key

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"{OPENALEX_BASE}/works",
            params=params,
            headers=_openalex_headers(),
        )
        response.raise_for_status()

    data = response.json()
    results = data.get("results", [])
    return [_parse_openalex_work(work) for work in results]


@server.tool(
    name="verify_doi",
    description="Verify that a DOI exists in Crossref and check if its title matches.",
)
async def verify_doi(doi: str, expected_title: str = "") -> dict:
    """Verify a DOI exists in Crossref.

    Args:
        doi: The DOI to verify (e.g. "10.1234/example").
        expected_title: Optional title to check against the Crossref record.
    """
    # Clean the DOI
    doi = doi.strip()
    if doi.startswith("https://doi.org/"):
        doi = doi[len("https://doi.org/"):]
    if doi.startswith("http://doi.org/"):
        doi = doi[len("http://doi.org/"):]

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"{CROSSREF_BASE}/works/{doi}",
            headers=_crossref_headers(),
        )

    if response.status_code == 404:
        return {
            "valid": False,
            "doi": doi,
            "error": "DOI not found in Crossref",
        }

    response.raise_for_status()
    data = response.json()
    message = data.get("message", {})

    crossref_title = ""
    titles = message.get("title", [])
    if titles:
        crossref_title = titles[0]

    result = {
        "valid": True,
        "doi": doi,
        "crossref_title": crossref_title,
        "type": message.get("type", ""),
        "publisher": message.get("publisher", ""),
    }

    if expected_title:
        # Case-insensitive comparison, strip whitespace
        title_match = expected_title.strip().lower() == crossref_title.strip().lower()
        result["title_match"] = title_match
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
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,abstract,externalIds,authors,year,venue,citationCount,publicationTypes",
    }

    # Retry with backoff for rate limits
    data = {}
    for attempt in range(3):
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                f"{S2_BASE}/paper/search",
                params=params,
                headers=_s2_headers(),
            )
        if response.status_code == 429:
            time.sleep(2 * (attempt + 1))
            continue
        response.raise_for_status()
        data = response.json()
        break

    papers = data.get("data", [])

    results = []
    for paper in papers:
        ext_ids = paper.get("externalIds") or {}
        doi = ext_ids.get("DOI")
        arxiv_id = ext_ids.get("ArXiv")

        authors = [
            a.get("name", "") for a in (paper.get("authors") or [])
            if a.get("name")
        ]

        results.append({
            "s2_id": paper.get("paperId", ""),
            "title": paper.get("title", ""),
            "doi": doi,
            "arxiv_id": arxiv_id,
            "abstract": paper.get("abstract"),
            "authors": authors,
            "publication_year": paper.get("year"),
            "venue": paper.get("venue", ""),
            "cited_by_count": paper.get("citationCount", 0),
            "publication_types": paper.get("publicationTypes", []),
        })

    return results


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------

# Track last arXiv request to enforce 3-second rate limit
_arxiv_last_request: float = 0.0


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
    global _arxiv_last_request
    max_results = min(max_results, 10)

    # Enforce 3-second rate limit
    now = time.time()
    elapsed = now - _arxiv_last_request
    if elapsed < 3.0:
        time.sleep(3.0 - elapsed)

    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(ARXIV_BASE, params=params)
        response.raise_for_status()

    _arxiv_last_request = time.time()

    # Parse Atom XML response
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(response.text)

    results = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        title = title_el.text.strip().replace("\n", " ") if title_el is not None and title_el.text else ""

        summary_el = entry.find("atom:summary", ns)
        abstract = summary_el.text.strip().replace("\n", " ") if summary_el is not None and summary_el.text else ""

        # Extract arXiv ID from the entry id URL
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

        # Extract DOI if present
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

    params = {
        "query": query,
        "resultType": "core",
        "format": "json",
        "pageSize": max_results,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"{EUROPEPMC_BASE}/search",
            params=params,
        )
        response.raise_for_status()

    data = response.json()
    papers = data.get("resultList", {}).get("result", [])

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

        # Build a URL to the Europe PMC article page
        url = f"https://europepmc.org/article/MED/{pmid}" if pmid else None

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


@server.tool(
    name="search_core",
    description="Search CORE for open-access research papers. Free, no API key required. Tier 1 (peer-reviewed).",
)
async def search_core(query: str, max_results: int = 5) -> list[dict]:
    """Search CORE for open-access papers matching the query.

    Args:
        query: Search terms for finding papers.
        max_results: Maximum number of results (default 5, max 10).
    """
    max_results = min(max_results, 10)

    params = {
        "q": query,
        "limit": max_results,
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                f"{CORE_BASE}/search/works",
                params=params,
            )
            response.raise_for_status()
    except Exception:
        return []

    try:
        data = response.json()
    except Exception:
        return []

    papers = data.get("results", [])

    results = []
    for paper in papers:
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

@server.tool(
    name="search_wikipedia",
    description="Search Wikipedia for background information on established concepts. Background tier source.",
)
async def search_wikipedia(query: str, max_results: int = 3) -> list[dict]:
    """Search Wikipedia for articles matching the query.

    Args:
        query: Search terms for finding Wikipedia articles.
        max_results: Maximum number of results (default 3, max 5).
    """
    max_results = min(max_results, 5)

    # Use the MediaWiki API for search
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
        "srprop": "snippet|titlesnippet|size|wordcount|timestamp",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            WIKIPEDIA_API,
            params=params,
            headers={"User-Agent": "qa-agent/0.1 (https://github.com/knowledge-agent; research project)"},
        )
        response.raise_for_status()

    data = response.json()
    search_results = data.get("query", {}).get("search", [])

    results = []
    for item in search_results:
        title = item.get("title", "")

        # Fetch the summary for each article using the REST API
        summary = ""
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                summary_resp = await client.get(
                    f"{WIKIPEDIA_BASE}/page/summary/{title.replace(' ', '_')}",
                    headers={"User-Agent": "qa-agent/0.1 (https://github.com/knowledge-agent; research project)"},
                )
                if summary_resp.status_code == 200:
                    summary_data = summary_resp.json()
                    summary = summary_data.get("extract", "")
        except Exception:
            # Use snippet as fallback
            snippet = item.get("snippet", "")
            # Strip HTML tags from snippet
            import re
            summary = re.sub(r"<[^>]+>", "", snippet)

        # Get the page URL with revision for citation
        page_url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

        results.append({
            "title": title,
            "abstract": summary,
            "url": page_url,
            "source": "wikipedia",
            "word_count": item.get("wordcount", 0),
            "timestamp": item.get("timestamp", ""),
        })

    return results


if __name__ == "__main__":
    import asyncio
    asyncio.run(server.run_stdio_async())
