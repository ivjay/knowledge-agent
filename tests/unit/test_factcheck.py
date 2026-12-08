"""Tests for the factcheck MCP server.

These tests mock httpx responses to verify that the factcheck functions
correctly parse Google Fact Check API, ClaimReview, and Wikipedia API
responses without making real network calls.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from qa_agent.servers.factcheck import (
    _factcheck_api_key,
    check_claim,
    search_claimreview,
    check_wikipedia_reliability,
)


# ---------------------------------------------------------------------------
# Helpers for mocking httpx
# ---------------------------------------------------------------------------

def _mock_httpx_response(json_data=None, status_code=200):
    """Create a mock httpx.Response with the given data."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    if json_data is not None:
        resp.json.return_value = json_data
    resp.text = str(json_data)
    return resp


def _patch_httpx_client(*responses):
    """Return a monkeypatch-ready factory for httpx.AsyncClient.

    Each call to client.get() returns the next response in *responses*.
    If only one response is given, every call returns that same response.
    """
    call_index = 0

    async def _mock_get(*args, **kwargs):
        nonlocal call_index
        if len(responses) == 1:
            return responses[0]
        resp = responses[call_index]
        call_index += 1
        return resp

    mock_client = AsyncMock()
    mock_client.get = _mock_get
    mock_cls = MagicMock()
    mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
    return mock_cls


# ---------------------------------------------------------------------------
# Mock response data
# ---------------------------------------------------------------------------

GOOGLE_FACTCHECK_RESPONSE = {
    "claims": [
        {
            "text": "Earth is flat",
            "claimant": "Some Person",
            "claimDate": "2024-01-15T00:00:00Z",
            "claimReview": [
                {
                    "publisher": {"name": "FactCheck.org", "site": "factcheck.org"},
                    "url": "https://www.factcheck.org/example",
                    "title": "No, the Earth is not flat",
                    "textualRating": "False",
                    "languageCode": "en",
                }
            ],
        },
        {
            "text": "Vaccines cause autism",
            "claimant": "Another Person",
            "claimDate": "2024-02-20T00:00:00Z",
            "claimReview": [
                {
                    "publisher": {"name": "Snopes", "site": "snopes.com"},
                    "url": "https://www.snopes.com/example",
                    "title": "Vaccines do not cause autism",
                    "textualRating": "False",
                    "languageCode": "en",
                }
            ],
        },
    ]
}

GOOGLE_FACTCHECK_EMPTY_RESPONSE = {}

CLAIMREVIEW_RESPONSE = {
    "claims": [
        {
            "text": "5G causes COVID-19",
            "claimant": "Viral Post",
            "claimDate": "2023-06-10T00:00:00Z",
            "claimReview": [
                {
                    "publisher": {"name": "Full Fact", "site": "fullfact.org"},
                    "url": "https://fullfact.org/example",
                    "title": "5G does not cause COVID-19",
                    "textualRating": "False",
                    "languageCode": "en",
                }
            ],
        }
    ]
}

WIKIPEDIA_RELIABILITY_FOUND_RESPONSE = {
    "query": {
        "search": [
            {
                "title": "Reuters",
                "snippet": "Reuters is a <span>reliable</span> international news source...",
                "wordcount": 15000,
            }
        ]
    }
}

WIKIPEDIA_RELIABILITY_EMPTY_RESPONSE = {
    "query": {
        "search": []
    }
}


# ---------------------------------------------------------------------------
# Tests for check_claim
# ---------------------------------------------------------------------------

async def test_check_claim_parses_results(monkeypatch):
    """check_claim returns a dict with 'results' containing parsed claims."""
    mock_cls = _patch_httpx_client(
        _mock_httpx_response(json_data=GOOGLE_FACTCHECK_RESPONSE)
    )
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "fake-api-key-for-testing")

    result = await check_claim("Earth is flat")

    assert isinstance(result, dict)
    assert result["total"] == 2
    assert result["query"] == "Earth is flat"
    claims = result["results"]
    assert len(claims) == 2

    claim1 = claims[0]
    assert claim1["claim_text"] == "Earth is flat"
    assert claim1["claimant"] == "Some Person"
    assert len(claim1["reviews"]) == 1
    assert claim1["reviews"][0]["publisher"] == "FactCheck.org"
    assert claim1["reviews"][0]["rating"] == "False"

    claim2 = claims[1]
    assert claim2["claim_text"] == "Vaccines cause autism"
    assert claim2["reviews"][0]["publisher"] == "Snopes"


async def test_check_claim_empty_results(monkeypatch):
    """check_claim returns empty results list when no claims are found."""
    mock_cls = _patch_httpx_client(
        _mock_httpx_response(json_data=GOOGLE_FACTCHECK_EMPTY_RESPONSE)
    )
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "fake-api-key-for-testing")

    result = await check_claim("some obscure claim")

    assert isinstance(result, dict)
    assert result["total"] == 0
    assert result["results"] == []


async def test_check_claim_no_api_key(monkeypatch):
    """check_claim returns a structured error when neither key name is configured."""
    monkeypatch.delenv("GOOGLE_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_FACTCHECK_API_KEY", raising=False)

    result = await check_claim("any claim")

    assert isinstance(result, dict)
    assert result["error_code"] == "missing_api_key"
    assert "GOOGLE_CLOUD_API_KEY" in result["error"]
    assert result["total"] == 0
    assert result["results"] == []
    assert result["query"] == "any claim"


async def test_search_claimreview_no_api_key(monkeypatch):
    """search_claimreview returns the same structured error without a key."""
    monkeypatch.delenv("GOOGLE_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_FACTCHECK_API_KEY", raising=False)

    result = await search_claimreview("any claim")

    assert result["error_code"] == "missing_api_key"
    assert "GOOGLE_CLOUD_API_KEY" in result["error"]
    assert result["results"] == []


def test_api_key_prefers_google_cloud_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "cloud-key")
    monkeypatch.setenv("GOOGLE_FACTCHECK_API_KEY", "legacy-key")
    assert _factcheck_api_key() == "cloud-key"


def test_api_key_falls_back_to_legacy_alias(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "")
    monkeypatch.setenv("GOOGLE_FACTCHECK_API_KEY", "legacy-key")
    assert _factcheck_api_key() == "legacy-key"


async def test_check_claim_uses_legacy_alias_when_only_it_is_set(monkeypatch):
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=GOOGLE_FACTCHECK_EMPTY_RESPONSE))
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)
    monkeypatch.delenv("GOOGLE_CLOUD_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_FACTCHECK_API_KEY", "legacy-key")

    result = await check_claim("anything")

    assert "error" not in result
    assert result["total"] == 0


async def test_check_claim_handles_network_error(monkeypatch):
    """check_claim returns an error dict on network failure."""
    mock_client = AsyncMock()

    async def _raise_error(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    mock_client.get = _raise_error

    mock_cls = MagicMock()
    mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)

    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "fake-api-key-for-testing")

    result = await check_claim("any claim")

    assert isinstance(result, dict)
    assert "error" in result
    assert result["total"] == 0


# ---------------------------------------------------------------------------
# Tests for search_claimreview
# ---------------------------------------------------------------------------

async def test_search_claimreview_parses_results(monkeypatch):
    """search_claimreview parses ClaimReview structured data."""
    mock_cls = _patch_httpx_client(
        _mock_httpx_response(json_data=CLAIMREVIEW_RESPONSE)
    )
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "fake-api-key-for-testing")

    result = await search_claimreview("5G COVID")

    assert isinstance(result, dict)
    assert result["total"] == 1
    claims = result["results"]
    assert len(claims) == 1
    assert claims[0]["claim_text"] == "5G causes COVID-19"
    assert claims[0]["reviews"][0]["publisher"] == "Full Fact"
    assert claims[0]["reviews"][0]["rating"] == "False"


async def test_search_claimreview_empty_results(monkeypatch):
    """search_claimreview returns empty results when nothing found."""
    mock_cls = _patch_httpx_client(
        _mock_httpx_response(json_data=GOOGLE_FACTCHECK_EMPTY_RESPONSE)
    )
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)
    monkeypatch.setenv("GOOGLE_CLOUD_API_KEY", "fake-api-key-for-testing")

    result = await search_claimreview("zzz nonexistent claim zzz")

    assert isinstance(result, dict)
    assert result["total"] == 0
    assert result["results"] == []


# ---------------------------------------------------------------------------
# Tests for check_wikipedia_reliability
# ---------------------------------------------------------------------------

async def test_check_wikipedia_reliability_found(monkeypatch):
    """check_wikipedia_reliability detects a known source with reliability mentions."""
    mock_cls = _patch_httpx_client(
        _mock_httpx_response(json_data=WIKIPEDIA_RELIABILITY_FOUND_RESPONSE)
    )
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)

    result = await check_wikipedia_reliability("Reuters")

    assert isinstance(result, dict)
    assert result["source_name"] == "Reuters"
    assert result["has_wikipedia_article"] is True
    assert result["reliability_mentions"] >= 1
    assert result["assessment"] in ("likely_reliable", "possibly_reliable")
    assert len(result["articles"]) == 1
    assert result["articles"][0]["title"] == "Reuters"


async def test_check_wikipedia_reliability_not_found(monkeypatch):
    """check_wikipedia_reliability returns 'unknown' for sources with no results."""
    mock_cls = _patch_httpx_client(
        _mock_httpx_response(json_data=WIKIPEDIA_RELIABILITY_EMPTY_RESPONSE)
    )
    monkeypatch.setattr("qa_agent.servers.factcheck.httpx.AsyncClient", mock_cls)

    result = await check_wikipedia_reliability("TotallyFakeNewsSource12345")

    assert isinstance(result, dict)
    assert result["source_name"] == "TotallyFakeNewsSource12345"
    assert result["has_wikipedia_article"] is False
    assert result["assessment"] == "unknown"
    assert result["articles"] == []
