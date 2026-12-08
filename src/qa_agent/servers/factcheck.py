"""Fact-check MCP server: claim verification via public APIs.

Sources:
- Google Fact Check Tools API: search fact-checked claims and ClaimReview markup
- Wikipedia Reliable Sources: heuristic check for source reliability

Rate limits:
- Google Fact Check Tools API: requires GOOGLE_CLOUD_API_KEY, standard Google API quotas apply
- Wikipedia API: no hard limit, be polite (include User-Agent)
"""

from __future__ import annotations

import logging
import os
import re
import urllib.parse

import httpx
from mcp.server import MCPServer

logger = logging.getLogger(__name__)

server = MCPServer(
    name="factcheck",
    description="Search fact-checked claims, ClaimReview markup, and assess source reliability.",
)

GOOGLE_FACTCHECK_BASE = "https://factchecktools.googleapis.com/v1alpha1"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

# Rate limits:
# - Google Fact Check Tools API: standard Google API quotas (10,000 queries/day free tier)
# - Wikipedia: no hard limit, be polite with User-Agent header


def _factcheck_api_key() -> str:
    """Return the Google Fact Check Tools API key from the environment.

    ``GOOGLE_CLOUD_API_KEY`` (the name used by .env.example and the plan) is
    read first; ``GOOGLE_FACTCHECK_API_KEY`` is kept as a fallback alias.
    """
    for name in ("GOOGLE_CLOUD_API_KEY", "GOOGLE_FACTCHECK_API_KEY"):
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _missing_key_error(query: str) -> dict:
    """Structured error returned by every tool that needs the Google key."""
    logger.warning("GOOGLE_CLOUD_API_KEY not set; cannot query the Fact Check Tools API")
    return {
        "results": [],
        "total": 0,
        "query": query,
        "error_code": "missing_api_key",
        "error": (
            "GOOGLE_CLOUD_API_KEY is not set (alias GOOGLE_FACTCHECK_API_KEY also accepted). "
            "Create a key at https://console.cloud.google.com/apis/credentials, enable the "
            "Fact Check Tools API, and add it to .env."
        ),
    }


def _parse_claim(claim: dict) -> dict:
    """Parse a single claim object from the Google Fact Check Tools API response.

    Args:
        claim: A claim object from the API response.

    Returns:
        A cleaned dict with claim text, claimant, date, and reviews.
    """
    claim_text = claim.get("text", "")
    claimant = claim.get("claimant", "")
    claim_date = claim.get("claimDate", "")

    reviews = []
    for review in claim.get("claimReview", []):
        publisher = review.get("publisher", {})
        reviews.append({
            "publisher": publisher.get("name", ""),
            "url": review.get("url", ""),
            "title": review.get("title", ""),
            "rating": review.get("textualRating", ""),
            "language": review.get("languageCode", ""),
        })

    return {
        "claim_text": claim_text,
        "claimant": claimant,
        "claim_date": claim_date,
        "reviews": reviews,
    }


@server.tool(
    name="check_claim",
    description=(
        "Search the Google Fact Check Tools API for fact-checked claims matching a query. "
        "Returns claim text, claimant, publisher ratings, and review URLs."
    ),
)
async def check_claim(query: str, language: str = "en") -> dict:
    """Search Google Fact Check Tools API for claims matching the query.

    Args:
        query: The claim or topic to search for.
        language: Language code for results (default "en").
    """
    api_key = _factcheck_api_key()
    if not api_key:
        return _missing_key_error(query)

    params = {
        "query": query,
        "languageCode": language,
        "key": api_key,
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                f"{GOOGLE_FACTCHECK_BASE}/claims:search",
                params=params,
            )
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.error("Fact Check API HTTP error: %s", exc.response.status_code)
        return {
            "results": [],
            "total": 0,
            "query": query,
            "error": f"HTTP {exc.response.status_code}: {exc.response.text[:200]}",
        }
    except httpx.RequestError as exc:
        logger.error("Fact Check API request error: %s", exc)
        return {
            "results": [],
            "total": 0,
            "query": query,
            "error": f"Network error: {exc}",
        }

    data = response.json()
    claims = data.get("claims", [])

    results = [_parse_claim(claim) for claim in claims]

    logger.info("check_claim query=%r returned %d results", query, len(results))

    return {
        "results": results,
        "total": len(results),
        "query": query,
    }


@server.tool(
    name="search_claimreview",
    description=(
        "Search for ClaimReview structured data via Google Fact Check Tools API. "
        "Returns fact-check markup from multiple publishers with configurable result limit."
    ),
)
async def search_claimreview(query: str, limit: int = 10) -> dict:
    """Search for ClaimReview structured data from Google's fact check markup aggregator.

    Args:
        query: The claim or topic to search for.
        limit: Maximum number of results to return (default 10, max 50).
    """
    api_key = _factcheck_api_key()
    if not api_key:
        return _missing_key_error(query)

    limit = min(max(limit, 1), 50)

    params = {
        "query": query,
        "key": api_key,
        "pageSize": limit,
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                f"{GOOGLE_FACTCHECK_BASE}/claims:search",
                params=params,
            )
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.error("ClaimReview API HTTP error: %s", exc.response.status_code)
        return {
            "results": [],
            "total": 0,
            "query": query,
            "error": f"HTTP {exc.response.status_code}: {exc.response.text[:200]}",
        }
    except httpx.RequestError as exc:
        logger.error("ClaimReview API request error: %s", exc)
        return {
            "results": [],
            "total": 0,
            "query": query,
            "error": f"Network error: {exc}",
        }

    data = response.json()
    claims = data.get("claims", [])

    results = [_parse_claim(claim) for claim in claims]

    logger.info("search_claimreview query=%r returned %d results", query, len(results))

    return {
        "results": results,
        "total": len(results),
        "query": query,
    }


@server.tool(
    name="check_wikipedia_reliability",
    description=(
        "Check whether a news source or publication appears in Wikipedia and is "
        "associated with reliability discussions. Returns a heuristic assessment."
    ),
)
async def check_wikipedia_reliability(source_name: str) -> dict:
    """Check if a source appears in Wikipedia's reliable sources context.

    Searches Wikipedia for the source name alongside 'reliable source' to
    determine whether the source has a Wikipedia article and is discussed
    in reliability contexts.

    Args:
        source_name: The name of the news source or publication to check.
    """
    search_query = f"{source_name} reliable source"

    params = {
        "action": "query",
        "list": "search",
        "srsearch": search_query,
        "format": "json",
        "srlimit": 5,
        "srprop": "snippet|titlesnippet|size|wordcount|timestamp",
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                WIKIPEDIA_API,
                params=params,
                headers={
                    "User-Agent": "qa-agent/0.1 (https://github.com/knowledge-agent; research project)",
                },
            )
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.error("Wikipedia API HTTP error: %s", exc.response.status_code)
        return {
            "source_name": source_name,
            "has_wikipedia_article": False,
            "reliability_mentions": 0,
            "assessment": "unknown",
            "details": f"HTTP error: {exc.response.status_code}",
            "articles": [],
        }
    except httpx.RequestError as exc:
        logger.error("Wikipedia API request error: %s", exc)
        return {
            "source_name": source_name,
            "has_wikipedia_article": False,
            "reliability_mentions": 0,
            "assessment": "unknown",
            "details": f"Network error: {exc}",
            "articles": [],
        }

    data = response.json()
    search_results = data.get("query", {}).get("search", [])

    # Check if any result title closely matches the source name
    source_lower = source_name.lower()
    has_article = any(
        source_lower in result.get("title", "").lower()
        for result in search_results
    )

    # Count how many results mention reliability in their snippets
    reliability_keywords = ["reliable", "reliability", "credible", "trustworthy", "reputable"]
    reliability_mentions = 0
    for result in search_results:
        snippet_text = re.sub(r"<[^>]+>", "", result.get("snippet", "")).lower()
        if any(kw in snippet_text for kw in reliability_keywords):
            reliability_mentions += 1

    # Build a simple heuristic assessment
    if has_article and reliability_mentions >= 2:
        assessment = "likely_reliable"
        details = (
            f"'{source_name}' has a Wikipedia article and is mentioned in "
            f"reliability contexts ({reliability_mentions} mentions). "
            "This suggests it is a known, discussed source."
        )
    elif has_article and reliability_mentions >= 1:
        assessment = "possibly_reliable"
        details = (
            f"'{source_name}' has a Wikipedia article with some reliability "
            f"discussion ({reliability_mentions} mention(s)). Manual review recommended."
        )
    elif has_article:
        assessment = "known_source"
        details = (
            f"'{source_name}' has a Wikipedia article but no explicit reliability "
            "mentions were found in search results. The source is known but "
            "reliability is not confirmed by this check."
        )
    elif search_results:
        assessment = "uncertain"
        details = (
            f"'{source_name}' was not directly found as a Wikipedia article title, "
            f"but {len(search_results)} related result(s) appeared. "
            "Further investigation is recommended."
        )
    else:
        assessment = "unknown"
        details = (
            f"'{source_name}' returned no Wikipedia search results. "
            "This may indicate a lesser-known or very new source."
        )

    articles = []
    for result in search_results:
        title = result.get("title", "")
        snippet_raw = result.get("snippet", "")
        snippet_clean = re.sub(r"<[^>]+>", "", snippet_raw)
        articles.append({
            "title": title,
            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            "snippet": snippet_clean,
            "word_count": result.get("wordcount", 0),
        })

    logger.info(
        "check_wikipedia_reliability source=%r assessment=%s mentions=%d",
        source_name,
        assessment,
        reliability_mentions,
    )

    return {
        "source_name": source_name,
        "has_wikipedia_article": has_article,
        "reliability_mentions": reliability_mentions,
        "assessment": assessment,
        "details": details,
        "articles": articles,
    }


if __name__ == "__main__":
    import asyncio
    asyncio.run(server.run_stdio_async())
