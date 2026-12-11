"""Tests for the scholar MCP server.

Milestone 1 "done when": Five sample questions return passages, and
the same tests pass with the network off (replay mode).

The tests run in two modes:
- "record": Makes real API calls and saves cassettes.
- "replay": Uses saved cassettes, no network needed.

Use --record flag or SCHOLAR_TEST_MODE=record to record cassettes.
Default is replay mode (offline).
"""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from qa_agent.servers.scholar import (
    server,
    search_semantic_scholar,
    search_arxiv,
    search_wikipedia,
    search_europe_pmc,
    search_core,
)
from qa_agent.harness.replay import ReplayableServer
from qa_agent.servers import ratelimit
from qa_agent.servers import scholar as scholar_mod
from qa_agent.servers.scholar import SourceError, get_paper, search_papers, verify_doi

# Five sample CS questions for milestone 1
SAMPLE_QUESTIONS = [
    "transformer attention mechanism neural networks",
    "backpropagation gradient descent deep learning",
    "convolutional neural networks image classification",
    "reinforcement learning policy gradient",
    "generative adversarial networks image synthesis",
]

# A known DOI for verify_doi testing
KNOWN_DOI = "10.1038/nature14539"
KNOWN_TITLE = "Deep learning"


def _get_mode() -> str:
    """Get test mode from environment. Default is replay."""
    return os.getenv("SCHOLAR_TEST_MODE", "replay")


@pytest.fixture
def scholar():
    """Create a ReplayableServer wrapping the scholar server."""
    mode = _get_mode()
    return ReplayableServer(server, mode=mode)


@pytest.mark.parametrize("query", SAMPLE_QUESTIONS)
async def test_search_papers(scholar, query):
    """Each sample question should return at least one paper with a title."""
    results = await scholar.call_tool("search_papers", {"query": query, "max_results": 5})

    assert isinstance(results, list), f"Expected list, got {type(results)}"
    assert len(results) >= 1, f"No results for query: {query}"

    for paper in results:
        assert "title" in paper, "Paper missing title"
        assert paper["title"], "Paper has empty title"
        assert "openalex_id" in paper, "Paper missing openalex_id"
        assert "authors" in paper, "Paper missing authors"


async def test_search_papers_returns_abstracts(scholar):
    """At least some papers should have abstracts."""
    results = await scholar.call_tool(
        "search_papers",
        {"query": "transformer attention mechanism neural networks", "max_results": 5},
    )
    abstracts = [p for p in results if p.get("abstract")]
    assert len(abstracts) >= 1, "Expected at least one paper with an abstract"


async def test_verify_doi_valid(scholar):
    """A known valid DOI should verify successfully."""
    result = await scholar.call_tool(
        "verify_doi",
        {"doi": KNOWN_DOI, "expected_title": KNOWN_TITLE},
    )
    assert result["valid"] is True
    assert result["doi"] == KNOWN_DOI
    assert result["title_match"] is True


async def test_verify_doi_invalid(scholar):
    """A fake DOI should not verify."""
    result = await scholar.call_tool(
        "verify_doi",
        {"doi": "10.9999/this-does-not-exist-xyz", "expected_title": ""},
    )
    assert result["valid"] is False


async def test_verify_doi_title_mismatch(scholar):
    """A valid DOI with wrong title should report mismatch."""
    result = await scholar.call_tool(
        "verify_doi",
        {"doi": KNOWN_DOI, "expected_title": "Some completely wrong title"},
    )
    assert result["valid"] is True
    assert result["title_match"] is False


# ---------------------------------------------------------------------------
# Helpers for mocking httpx
# ---------------------------------------------------------------------------

def _mock_httpx_response(json_data=None, text_data=None, status_code=200):
    """Create a mock httpx.Response with the given data."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    if json_data is not None:
        resp.json.return_value = json_data
    if text_data is not None:
        resp.text = text_data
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
    # Support async context manager (async with httpx.AsyncClient() as client)
    mock_cls = MagicMock()
    # scholar.py keeps one client per event loop and calls it directly.
    mock_cls.return_value.get = mock_client.get
    mock_cls.return_value.is_closed = False
    mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
    return mock_cls


# ---------------------------------------------------------------------------
# Tests for search_semantic_scholar
# ---------------------------------------------------------------------------

S2_MOCK_RESPONSE = {
    "total": 2,
    "offset": 0,
    "data": [
        {
            "paperId": "abc123",
            "title": "Attention Is All You Need",
            "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.",
            "externalIds": {"DOI": "10.5555/3295222.3295349", "ArXiv": "1706.03762"},
            "authors": [
                {"authorId": "1", "name": "Ashish Vaswani"},
                {"authorId": "2", "name": "Noam Shazeer"},
            ],
            "year": 2017,
            "venue": "NeurIPS",
            "citationCount": 95000,
            "publicationTypes": ["JournalArticle", "Conference"],
        },
        {
            "paperId": "def456",
            "title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "abstract": "We introduce a new language representation model called BERT.",
            "externalIds": {"DOI": "10.18653/v1/N19-1423", "ArXiv": "1810.04805"},
            "authors": [
                {"authorId": "3", "name": "Jacob Devlin"},
                {"authorId": "4", "name": "Ming-Wei Chang"},
            ],
            "year": 2019,
            "venue": "NAACL",
            "citationCount": 68000,
            "publicationTypes": ["JournalArticle"],
        },
    ],
}


async def test_search_semantic_scholar_parses_results(monkeypatch):
    """search_semantic_scholar should parse Semantic Scholar JSON into dicts."""
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=S2_MOCK_RESPONSE))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_semantic_scholar("attention transformers", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 2

    paper1 = results[0]
    assert paper1["s2_id"] == "abc123"
    assert paper1["title"] == "Attention Is All You Need"
    assert paper1["doi"] == "10.5555/3295222.3295349"
    assert paper1["arxiv_id"] == "1706.03762"
    assert paper1["abstract"].startswith("The dominant sequence")
    assert paper1["authors"] == ["Ashish Vaswani", "Noam Shazeer"]
    assert paper1["publication_year"] == 2017
    assert paper1["venue"] == "NeurIPS"
    assert paper1["cited_by_count"] == 95000
    assert paper1["publication_types"] == ["JournalArticle", "Conference"]

    paper2 = results[1]
    assert paper2["s2_id"] == "def456"
    assert paper2["title"] == "BERT: Pre-training of Deep Bidirectional Transformers"
    assert paper2["authors"] == ["Jacob Devlin", "Ming-Wei Chang"]


async def test_search_semantic_scholar_handles_missing_fields(monkeypatch):
    """search_semantic_scholar should handle papers with missing optional fields."""
    sparse_data = {
        "data": [
            {
                "paperId": "sparse1",
                "title": "A Paper With Minimal Info",
                "abstract": None,
                "externalIds": None,
                "authors": None,
                "year": None,
                "venue": "",
                "citationCount": 0,
                "publicationTypes": [],
            },
        ],
    }
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=sparse_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_semantic_scholar("sparse query", max_results=5)

    assert len(results) == 1
    paper = results[0]
    assert paper["s2_id"] == "sparse1"
    assert paper["title"] == "A Paper With Minimal Info"
    assert paper["doi"] is None
    assert paper["arxiv_id"] is None
    assert paper["abstract"] is None
    assert paper["authors"] == []
    assert paper["publication_year"] is None
    assert paper["cited_by_count"] == 0


async def test_search_semantic_scholar_empty_results(monkeypatch):
    """search_semantic_scholar should return empty list when no papers found."""
    empty_data = {"total": 0, "offset": 0, "data": []}
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=empty_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_semantic_scholar("zzz nonexistent topic zzz", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 0


# ---------------------------------------------------------------------------
# Tests for search_arxiv
# ---------------------------------------------------------------------------

ARXIV_ATOM_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query: search_query=all:attention</title>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models are based on complex recurrent
or convolutional neural networks that include an encoder and a decoder.</summary>
    <published>2017-06-12T00:00:00Z</published>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <author><name>Niki Parmar</name></author>
    <arxiv:doi>10.5555/3295222.3295349</arxiv:doi>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1409.0473v7</id>
    <title>Neural Machine Translation by Jointly Learning to Align and Translate</title>
    <summary>Neural machine translation is a recently proposed approach to machine
translation. This paper proposes a novel attention mechanism.</summary>
    <published>2014-09-01T00:00:00Z</published>
    <author><name>Dzmitry Bahdanau</name></author>
    <author><name>Kyunghyun Cho</name></author>
    <author><name>Yoshua Bengio</name></author>
  </entry>
</feed>
"""


async def test_search_arxiv_parses_atom_xml(monkeypatch):
    """search_arxiv should parse arXiv Atom XML into structured dicts."""
    mock_cls = _patch_httpx_client(_mock_httpx_response(text_data=ARXIV_ATOM_XML))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)
    # Reset rate-limit timer so the test does not sleep
    ratelimit.ARXIV.reset()

    results = await search_arxiv("attention", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 2

    paper1 = results[0]
    assert paper1["arxiv_id"] == "1706.03762v7"
    assert paper1["title"] == "Attention Is All You Need"
    assert "dominant sequence transduction" in paper1["abstract"]
    assert paper1["authors"] == ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"]
    assert paper1["publication_year"] == 2017
    assert paper1["doi"] == "10.5555/3295222.3295349"
    assert paper1["url"] == "http://arxiv.org/abs/1706.03762v7"
    assert paper1["cited_by_count"] == 0  # arXiv does not provide citation counts

    paper2 = results[1]
    assert paper2["arxiv_id"] == "1409.0473v7"
    assert paper2["title"] == "Neural Machine Translation by Jointly Learning to Align and Translate"
    assert paper2["authors"] == ["Dzmitry Bahdanau", "Kyunghyun Cho", "Yoshua Bengio"]
    assert paper2["publication_year"] == 2014
    assert paper2["doi"] is None  # Second entry has no DOI


async def test_search_arxiv_handles_empty_feed(monkeypatch):
    """search_arxiv should return empty list for an empty Atom feed."""
    empty_xml = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query: search_query=all:zzzznonexistent</title>
</feed>
"""
    mock_cls = _patch_httpx_client(_mock_httpx_response(text_data=empty_xml))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)
    ratelimit.ARXIV.reset()

    results = await search_arxiv("zzzznonexistent", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 0


async def test_search_arxiv_multiline_title_cleaned(monkeypatch):
    """search_arxiv should collapse newlines in titles and abstracts."""
    xml_with_newlines = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/9999.99999v1</id>
    <title>A Very Long Title That
Spans Multiple Lines</title>
    <summary>An abstract that also
spans multiple lines for testing.</summary>
    <published>2023-01-15T00:00:00Z</published>
    <author><name>Test Author</name></author>
  </entry>
</feed>
"""
    mock_cls = _patch_httpx_client(_mock_httpx_response(text_data=xml_with_newlines))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)
    ratelimit.ARXIV.reset()

    results = await search_arxiv("test", max_results=5)

    assert len(results) == 1
    assert "\n" not in results[0]["title"]
    assert "\n" not in results[0]["abstract"]
    assert results[0]["title"] == "A Very Long Title That Spans Multiple Lines"


# ---------------------------------------------------------------------------
# Tests for search_wikipedia
# ---------------------------------------------------------------------------

WIKIPEDIA_SEARCH_RESPONSE = {
    "batchcomplete": "",
    "query": {
        "search": [
            {
                "ns": 0,
                "title": "Transformer (deep learning architecture)",
                "pageid": 63048009,
                "size": 85432,
                "wordcount": 10234,
                "snippet": "A <span class=\"searchmatch\">transformer</span> is a deep learning architecture...",
                "timestamp": "2024-03-15T12:00:00Z",
            },
            {
                "ns": 0,
                "title": "Attention (machine learning)",
                "pageid": 61250234,
                "size": 42100,
                "wordcount": 5120,
                "snippet": "<span class=\"searchmatch\">Attention</span> is a technique used in machine learning...",
                "timestamp": "2024-02-20T08:30:00Z",
            },
        ],
    },
}

WIKIPEDIA_SUMMARY_TRANSFORMER = {
    "title": "Transformer (deep learning architecture)",
    "extract": "A transformer is a deep learning architecture based on the multi-head attention mechanism, proposed in the 2017 paper Attention Is All You Need.",
}

WIKIPEDIA_SUMMARY_ATTENTION = {
    "title": "Attention (machine learning)",
    "extract": "Attention is a technique used in machine learning that allows models to focus on specific parts of the input sequence.",
}


async def test_search_wikipedia_parses_results(monkeypatch):
    """search_wikipedia should fetch search results and summaries."""
    # Wikipedia makes multiple HTTP calls: one search + one summary per result.
    # We need to return the right response for each call in order.
    search_resp = _mock_httpx_response(json_data=WIKIPEDIA_SEARCH_RESPONSE)
    summary_resp_1 = _mock_httpx_response(json_data=WIKIPEDIA_SUMMARY_TRANSFORMER)
    summary_resp_2 = _mock_httpx_response(json_data=WIKIPEDIA_SUMMARY_ATTENTION)

    # The function creates a *new* httpx.AsyncClient for each request
    # (one for search, one per summary), so we mock at the class level.
    call_count = 0
    all_responses = [search_resp, summary_resp_1, summary_resp_2]

    async def _mock_get(*args, **kwargs):
        nonlocal call_count
        resp = all_responses[call_count]
        call_count += 1
        return resp

    mock_client = AsyncMock()
    mock_client.get = _mock_get

    mock_cls = MagicMock()
    # scholar.py keeps one client per event loop and calls it directly.
    mock_cls.return_value.get = mock_client.get
    mock_cls.return_value.is_closed = False
    mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_wikipedia("transformer attention", max_results=3)

    assert isinstance(results, list)
    assert len(results) == 2

    r1 = results[0]
    assert r1["title"] == "Transformer (deep learning architecture)"
    assert "deep learning architecture" in r1["abstract"]
    assert r1["url"] == "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)"
    assert r1["source"] == "wikipedia"
    assert r1["word_count"] == 10234
    assert r1["timestamp"] == "2024-03-15T12:00:00Z"

    r2 = results[1]
    assert r2["title"] == "Attention (machine learning)"
    assert "technique used in machine learning" in r2["abstract"]
    assert r2["source"] == "wikipedia"


async def test_search_wikipedia_summary_fallback_on_error(monkeypatch):
    """search_wikipedia should fall back to snippet when summary request fails."""
    search_data = {
        "query": {
            "search": [
                {
                    "title": "Neural network",
                    "wordcount": 8000,
                    "snippet": "A <b>neural network</b> is a computational model inspired by biological brains.",
                    "timestamp": "2024-01-10T00:00:00Z",
                },
            ],
        },
    }
    search_resp = _mock_httpx_response(json_data=search_data)
    # The summary request will raise an exception
    summary_resp = MagicMock()
    summary_resp.status_code = 500
    summary_resp.raise_for_status = MagicMock()

    call_count = 0

    async def _mock_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return search_resp
        # Raise an exception to trigger the fallback path
        raise httpx.HTTPStatusError(
            "Server error",
            request=MagicMock(),
            response=MagicMock(status_code=500),
        )

    mock_client = AsyncMock()
    mock_client.get = _mock_get

    mock_cls = MagicMock()
    # scholar.py keeps one client per event loop and calls it directly.
    mock_cls.return_value.get = mock_client.get
    mock_cls.return_value.is_closed = False
    mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_wikipedia("neural network", max_results=3)

    assert len(results) == 1
    # Fallback should strip HTML tags from the snippet
    assert "<b>" not in results[0]["abstract"]
    assert "neural network" in results[0]["abstract"]
    assert results[0]["source"] == "wikipedia"


async def test_search_wikipedia_empty_results(monkeypatch):
    """search_wikipedia should return empty list when no articles found."""
    empty_data = {"query": {"search": []}}
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=empty_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_wikipedia("zzz completely nonexistent topic zzz", max_results=3)

    assert isinstance(results, list)
    assert len(results) == 0


# ---------------------------------------------------------------------------
# Tests for search_europe_pmc
# ---------------------------------------------------------------------------

EUROPE_PMC_MOCK_RESPONSE = {
    "resultList": {
        "result": [
            {
                "pmid": "12345678",
                "title": "CRISPR-Cas9 genome editing in human cells",
                "doi": "10.1234/example.2023.001",
                "abstractText": "We demonstrate efficient genome editing using CRISPR-Cas9 in human pluripotent stem cells.",
                "authorString": "Smith J, Doe A, Johnson B",
                "pubYear": "2023",
                "journalTitle": "Nature Biotechnology",
                "citedByCount": 42,
            },
            {
                "pmid": "87654321",
                "title": "mRNA vaccine efficacy against respiratory viruses",
                "doi": "10.5678/example.2022.099",
                "abstractText": "This study evaluates the efficacy of mRNA-based vaccines against a panel of respiratory viruses in a randomized controlled trial.",
                "authorString": "Garcia M, Lee C",
                "pubYear": "2022",
                "journalTitle": "The Lancet",
                "citedByCount": 185,
            },
        ],
    },
}


async def test_search_europe_pmc_parses_results(monkeypatch):
    """search_europe_pmc should parse Europe PMC JSON into structured dicts."""
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=EUROPE_PMC_MOCK_RESPONSE))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_europe_pmc("CRISPR genome editing", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 2

    paper1 = results[0]
    assert paper1["pmid"] == "12345678"
    assert paper1["title"] == "CRISPR-Cas9 genome editing in human cells"
    assert paper1["doi"] == "10.1234/example.2023.001"
    assert "CRISPR-Cas9" in paper1["abstract"]
    assert "Smith J" in paper1["authors"]
    assert "Doe A" in paper1["authors"]
    assert "Johnson B" in paper1["authors"]
    assert len(paper1["authors"]) == 3
    assert paper1["publication_year"] == 2023
    assert paper1["source"] == "Nature Biotechnology"
    assert paper1["cited_by_count"] == 42
    assert paper1["url"] == "https://europepmc.org/article/MED/12345678"

    paper2 = results[1]
    assert paper2["pmid"] == "87654321"
    assert paper2["title"] == "mRNA vaccine efficacy against respiratory viruses"
    assert paper2["doi"] == "10.5678/example.2022.099"
    assert paper2["authors"] == ["Garcia M", "Lee C"]
    assert paper2["publication_year"] == 2022
    assert paper2["source"] == "The Lancet"
    assert paper2["cited_by_count"] == 185


async def test_search_europe_pmc_handles_missing_fields(monkeypatch):
    """search_europe_pmc should handle papers with missing optional fields."""
    sparse_data = {
        "resultList": {
            "result": [
                {
                    "pmid": "99999999",
                    "title": "A Preprint With Minimal Metadata",
                    "authorString": "Anonymous A",
                    "pubYear": "2024",
                    "journalTitle": "bioRxiv",
                    "citedByCount": 0,
                    # No doi, no abstractText
                },
            ],
        },
    }
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=sparse_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_europe_pmc("sparse metadata preprint", max_results=5)

    assert len(results) == 1
    paper = results[0]
    assert paper["pmid"] == "99999999"
    assert paper["title"] == "A Preprint With Minimal Metadata"
    assert paper["doi"] is None
    assert paper["abstract"] is None
    assert paper["authors"] == ["Anonymous A"]
    assert paper["publication_year"] == 2024
    assert paper["source"] == "bioRxiv"
    assert paper["cited_by_count"] == 0
    assert paper["url"] == "https://europepmc.org/article/MED/99999999"


async def test_search_europe_pmc_links_records_without_a_pmid(monkeypatch):
    """PMC and preprint records have no pmid; the link comes from source/id."""
    data = {"resultList": {"result": [
        {"id": "PPR123456", "source": "PPR", "title": "A preprint", "pubYear": "2024"},
        {"id": "PMC7654321", "source": "PMC", "pmcid": "PMC7654321", "title": "A PMC paper"},
        {"title": "No identifiers at all"},
    ]}}
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_europe_pmc("preprints", max_results=5)

    assert [r["url"] for r in results] == [
        "https://europepmc.org/article/PPR/PPR123456",
        "https://europepmc.org/article/PMC/PMC7654321",
        None,
    ]


async def test_search_europe_pmc_empty_results(monkeypatch):
    """search_europe_pmc should return empty list when no papers found."""
    empty_data = {"resultList": {"result": []}}
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=empty_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_europe_pmc("zzz nonexistent biomedical topic zzz", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 0


# ---------------------------------------------------------------------------
# Tests for search_core
# ---------------------------------------------------------------------------

CORE_MOCK_RESPONSE = {
    "results": [
        {
            "title": "Open Access Repository Interoperability",
            "doi": "10.1234/core.2023.001",
            "abstract": "This paper examines interoperability standards...",
            "authors": [{"name": "Chen W"}, {"name": "Patel R"}],
            "yearPublished": 2023,
            "downloadUrl": "https://core.ac.uk/download/pdf/12345.pdf",
            "citationCount": 15,
        },
        {
            "title": "Machine Learning for Document Classification",
            "doi": "10.5678/core.2022.045",
            "abstract": "We present a novel approach to document classification...",
            "authors": [{"name": "Kim S"}],
            "yearPublished": 2022,
            "downloadUrl": "https://core.ac.uk/download/pdf/67890.pdf",
            "citationCount": 28,
        },
    ],
}


async def test_search_core_parses_results(monkeypatch):
    """search_core should parse CORE API JSON into structured dicts."""
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=CORE_MOCK_RESPONSE))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_core("open access repositories", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 2

    paper1 = results[0]
    assert paper1["title"] == "Open Access Repository Interoperability"
    assert paper1["doi"] == "10.1234/core.2023.001"
    assert paper1["abstract"] == "This paper examines interoperability standards..."
    assert paper1["authors"] == ["Chen W", "Patel R"]
    assert paper1["publication_year"] == 2023
    assert paper1["download_url"] == "https://core.ac.uk/download/pdf/12345.pdf"
    assert paper1["cited_by_count"] == 15

    paper2 = results[1]
    assert paper2["title"] == "Machine Learning for Document Classification"
    assert paper2["doi"] == "10.5678/core.2022.045"
    assert paper2["abstract"] == "We present a novel approach to document classification..."
    assert paper2["authors"] == ["Kim S"]
    assert paper2["publication_year"] == 2022
    assert paper2["download_url"] == "https://core.ac.uk/download/pdf/67890.pdf"
    assert paper2["cited_by_count"] == 28


async def test_search_core_handles_missing_fields(monkeypatch):
    """search_core should handle papers with missing optional fields."""
    sparse_data = {
        "results": [
            {
                "title": "A Paper With Minimal Metadata",
                "yearPublished": 2024,
                "citationCount": 0,
                # No doi, no abstract, no authors, no downloadUrl
            },
        ],
    }
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=sparse_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_core("sparse metadata", max_results=5)

    assert len(results) == 1
    paper = results[0]
    assert paper["title"] == "A Paper With Minimal Metadata"
    assert paper["doi"] is None
    assert paper["abstract"] is None
    assert paper["authors"] == []
    assert paper["publication_year"] == 2024
    assert paper["cited_by_count"] == 0
    assert paper["download_url"] is None


async def test_search_core_empty_results(monkeypatch):
    """search_core should return empty list when no papers found."""
    empty_data = {"results": []}
    mock_cls = _patch_httpx_client(_mock_httpx_response(json_data=empty_data))
    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", mock_cls)

    results = await search_core("zzz nonexistent topic zzz", max_results=5)

    assert isinstance(results, list)
    assert len(results) == 0


# ===========================================================================
# Offline guards, fake clock and httpx.MockTransport routing for new tests
# ===========================================================================

import json
import logging
from datetime import date, timedelta


class FakeClock:
    """Monotonic clock plus async sleep that advances it without waiting."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def offline_guards(monkeypatch, tmp_path):
    """Never sleep for real, never touch data/openalex_budget.json, no env leakage.

    In record mode the real limiters stay in place so recordings honour the
    source rate limits.
    """
    clock = FakeClock()
    if _get_mode() != "record":
        for limiter in ratelimit.LIMITERS.values():
            limiter.reset()
            monkeypatch.setattr(limiter, "clock", clock)
            monkeypatch.setattr(limiter, "sleep", clock.sleep)
        monkeypatch.setattr(ratelimit, "backoff_sleep", clock.sleep)
    monkeypatch.setattr(scholar_mod, "OPENALEX_BUDGET_PATH", tmp_path / "openalex_budget.json")
    monkeypatch.setattr(scholar_mod, "CORE_COOLDOWN_PATH", tmp_path / "core_cooldown.json")
    monkeypatch.setattr(scholar_mod, "_mailto_warned", False)
    ratelimit.clear_cooldowns()
    for var in ("CROSSREF_MAILTO", "CORE_API_KEY", "OPENALEX_DAILY_BUDGET", "OPENALEX_API_KEY",
                "SEMANTIC_SCHOLAR_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    yield clock
    ratelimit.clear_cooldowns()


def _route(monkeypatch, handler):
    """Make every httpx.AsyncClient built by scholar.py use a MockTransport.

    ``handler(request) -> httpx.Response`` sees the real request (URL, params,
    headers), so tests can assert on what was sent. Returns a list that
    collects every request.
    """
    seen: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)
    return seen


def _json(status: int, payload) -> httpx.Response:
    return httpx.Response(status, json=payload)


# ===========================================================================
# 1. Rate limiters
# ===========================================================================

async def test_min_interval_limiter_spaces_requests():
    clock = FakeClock()
    limiter = ratelimit.MinIntervalLimiter(3.0, clock=clock, sleep=clock.sleep)

    await limiter.acquire()
    assert clock.sleeps == []
    assert limiter.last == 1000.0

    clock.now += 1.0
    await limiter.acquire()
    assert clock.sleeps == [pytest.approx(2.0)]
    assert limiter.last == pytest.approx(1003.0)

    clock.now += 10.0  # long idle: no sleep needed
    await limiter.acquire()
    assert len(clock.sleeps) == 1


async def test_min_interval_limiter_stamps_before_request_so_failures_count():
    """The timestamp is taken inside acquire(), i.e. before the caller sends
    anything, so a request that then fails still delays the next one."""
    clock = FakeClock()
    limiter = ratelimit.MinIntervalLimiter(3.0, clock=clock, sleep=clock.sleep)
    await limiter.acquire()
    try:
        raise httpx.ConnectError("boom")
    except httpx.ConnectError:
        pass
    await limiter.acquire()
    assert clock.sleeps == [pytest.approx(3.0)]


async def test_sliding_window_limiter_allows_burst_then_waits():
    clock = FakeClock()
    limiter = ratelimit.SlidingWindowLimiter(5, 10.0, clock=clock, sleep=clock.sleep)

    for i in range(5):
        clock.now = 1000.0 + i  # one per second
        await limiter.acquire()
    assert clock.sleeps == []

    clock.now = 1005.0
    await limiter.acquire()  # sixth within 10 s: wait until the first expires
    assert clock.sleeps == [pytest.approx(5.0)]
    assert len(limiter.timestamps) == 5

    clock.now = 1100.0
    await limiter.acquire()
    assert len(clock.sleeps) == 1
    assert len(limiter.timestamps) == 1


async def test_limiter_registry_matches_source_limits():
    assert ratelimit.ARXIV.min_interval == 3.0
    assert ratelimit.SEMANTIC_SCHOLAR.min_interval == 1.1
    assert (ratelimit.CORE.max_requests, ratelimit.CORE.window) == (10, 600.0)  # no CORE_API_KEY
    assert (ratelimit.CROSSREF.max_requests, ratelimit.CROSSREF.window) == (10, 1.0)
    assert set(ratelimit.LIMITERS) == {"arxiv", "semantic_scholar", "core", "crossref"}


def test_limiter_survives_separate_event_loops():
    """retrieve_node runs each tool call in a fresh asyncio.run(), so the
    limiter's lock must not stay bound to a finished loop."""
    import asyncio

    clock = FakeClock()
    limiter = ratelimit.MinIntervalLimiter(1.0, clock=clock, sleep=clock.sleep)

    async def contended():
        await asyncio.gather(limiter.acquire(), limiter.acquire(), limiter.acquire())

    asyncio.run(contended())
    asyncio.run(contended())
    assert len(clock.sleeps) == 5


async def test_arxiv_tool_awaits_limiter(monkeypatch, offline_guards):
    """Two arXiv searches back to back sleep 3 s via the fake clock, not time.sleep."""
    import time as _time

    def _boom(*a, **k):
        raise AssertionError("blocking time.sleep must not be used")

    monkeypatch.setattr(_time, "sleep", _boom)
    _route(monkeypatch, lambda req: httpx.Response(200, text=ARXIV_ATOM_XML))

    await search_arxiv("attention", max_results=2)
    await search_arxiv("attention", max_results=2)
    assert offline_guards.sleeps == [pytest.approx(3.0)]


# ===========================================================================
# 2. Error semantics: [] only for a genuine empty result
# ===========================================================================

def test_source_error_carries_source_and_status():
    err = SourceError("arxiv", "service unavailable", status=503)
    assert err.source == "arxiv"
    assert err.status == 503
    assert "arxiv" in str(err) and "503" in str(err)
    assert isinstance(err, Exception)


async def test_search_europe_pmc_raises_on_5xx(monkeypatch):
    _route(monkeypatch, lambda req: _json(500, {"error": "down"}))
    with pytest.raises(SourceError) as exc:
        await search_europe_pmc("CRISPR", max_results=3)
    assert exc.value.source == "europe_pmc"
    assert exc.value.status == 500


async def test_s2_429_without_retry_after_gives_up_at_once_and_cools_down(monkeypatch, offline_guards):
    """Measured 2026-12-06: S2 kept answering 429 (no Retry-After) at 4 s
    spacing, with and without the key, and answered again after 60 s. A blind
    retry only spends another request, so without Retry-After the tool gives
    up after one request and pauses S2 for S2_COOLDOWN_DEFAULT seconds."""
    now = [100.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    seen = _route(monkeypatch, lambda req: _json(429, {"message": "Too Many Requests."}))
    with pytest.raises(SourceError) as exc:
        await search_semantic_scholar("attention", max_results=3)
    assert exc.value.source == "semantic_scholar"
    assert exc.value.status == 429
    assert "rate limited" in str(exc.value) and "(HTTP 429)" in str(exc.value)
    assert len(seen) == 1
    assert offline_guards.sleeps == []
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(scholar_mod.S2_COOLDOWN_DEFAULT)


async def test_s2_two_429s_with_retry_after_cool_down_for_the_retry_after(monkeypatch, offline_guards):
    now = [100.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    seen = _route(monkeypatch, lambda req: httpx.Response(429, json={}, headers={"Retry-After": "4"}))
    with pytest.raises(SourceError) as exc:
        await search_semantic_scholar("attention", max_results=3)
    assert exc.value.status == 429
    assert len(seen) == 2
    assert 4.0 in offline_guards.sleeps
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(4.0)


async def test_s2_cooldown_is_capped(monkeypatch, offline_guards):
    now = [100.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    _route(monkeypatch, lambda req: httpx.Response(429, json={}, headers={"Retry-After": "3000"}))
    with pytest.raises(SourceError):
        await search_semantic_scholar("attention", max_results=3)
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(scholar_mod.S2_COOLDOWN_MAX)


async def test_s2_sends_the_api_key_header_when_configured(monkeypatch):
    seen = _route(monkeypatch, lambda req: _json(200, S2_MOCK_RESPONSE))
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-key-not-real")
    await search_semantic_scholar("attention", max_results=3)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY")
    await search_semantic_scholar("attention", max_results=3)
    assert seen[0].headers.get("x-api-key") == "test-key-not-real"
    assert "x-api-key" not in seen[1].headers
    assert seen[0].url.path == "/graph/v1/paper/search"


async def test_search_europe_pmc_turns_off_synonym_expansion(monkeypatch):
    """Europe PMC's default synonym expansion widens every term (MeSH) and
    adds server work; the request asks for the core result type (abstracts
    in one request) without it."""
    seen = _route(monkeypatch, lambda req: _json(200, {"resultList": {"result": []}}))
    await search_europe_pmc("gradient descent convergence", max_results=3)
    params = dict(seen[0].url.params)
    assert params["synonym"] == "false"
    assert params["resultType"] == "core"
    assert params["pageSize"] == "3"
    assert params["query"] == ("TITLE:(gradient descent convergence) OR "
                               "ABSTRACT:(gradient descent convergence)")
    assert params["format"] == "json"


@pytest.mark.parametrize("query, expected", [
    ("backpropagation neural network",
     "TITLE:(backpropagation neural network) OR ABSTRACT:(backpropagation neural network)"),
    ('self-attention (transformer) "BERT": AND OR', "TITLE:(self-attention transformer BERT and or) OR "
                                                  "ABSTRACT:(self-attention transformer BERT and or)"),
    ("Hodgkin's lymphoma", "TITLE:(Hodgkin's lymphoma) OR ABSTRACT:(Hodgkin's lymphoma)"),
    ("()", "()"),
])
def test_europe_pmc_query_searches_titles_and_abstracts(query, expected):
    """Measured 2026-12-08: a plain query also searches open-access full
    text (14 s, 23k hits); titles and abstracts gave the same top papers in
    about 5 s. Only words reach the query syntax."""
    assert scholar_mod._europe_pmc_query(query) == expected


async def test_wikipedia_summaries_are_fetched_side_by_side(monkeypatch):
    """The three hits' summaries are requested together, not one by one;
    the result keeps the search order and shape."""
    in_flight = {"now": 0, "max": 0}
    search = {"query": {"search": [{"title": f"T{i}", "snippet": "s", "wordcount": 1,
                                    "timestamp": "t"} for i in range(3)]}}

    async def handler(request):
        if request.url.path.endswith("/w/api.php"):
            return _json(200, search)
        in_flight["now"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["now"])
        await asyncio.sleep(0.05)
        in_flight["now"] -= 1
        title = request.url.path.rsplit("/", 1)[-1]
        return _json(200, {"extract": f"About {title}", "revision": 5})

    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)
    results = await search_wikipedia("t", max_results=3)
    assert in_flight["max"] == 3
    assert [r["title"] for r in results] == ["T0", "T1", "T2"]
    assert [r["abstract"] for r in results] == ["About T0", "About T1", "About T2"]
    assert set(results[0]) == {"title", "abstract", "url", "revision", "source", "word_count", "timestamp"}


async def test_search_arxiv_transport_error_raises_and_still_stamps_limiter(monkeypatch):
    def handler(req):
        raise httpx.ConnectError("no route to host", request=req)

    _route(monkeypatch, handler)
    with pytest.raises(SourceError) as exc:
        await search_arxiv("attention", max_results=2)
    assert exc.value.source == "arxiv"
    assert exc.value.status is None
    assert ratelimit.ARXIV.last is not None  # failure still counts against the 3 s limit


async def test_an_httpx_timeout_is_a_source_timeout(monkeypatch):
    """A slow source makes httpx time out (its timeout is cut to just under
    retrieve's deadline): SourceTimeout, a SourceError that says how long it
    waited, so retrieve treats it as the timeout it is."""
    from qa_agent.servers.scholar import SourceTimeout

    def handler(req):
        raise httpx.ReadTimeout("timed out", request=req)

    _route(monkeypatch, handler)
    with pytest.raises(SourceTimeout) as exc:
        await search_europe_pmc("CRISPR", max_results=3)
    assert isinstance(exc.value, SourceError)
    assert exc.value.source == "europe_pmc" and exc.value.status is None
    assert f"no reply within {scholar_mod.HTTP_TIMEOUT:g} s (ReadTimeout)" in str(exc.value)
    assert exc.value.seconds == scholar_mod.HTTP_TIMEOUT

    def connect_timeout(req):
        raise httpx.ConnectTimeout("connect timed out", request=req)

    _route(monkeypatch, connect_timeout)
    with pytest.raises(SourceTimeout):
        await search_europe_pmc("CRISPR", max_results=3)


async def test_other_transport_errors_are_not_timeouts(monkeypatch):
    from qa_agent.servers.scholar import SourceTimeout

    def handler(req):
        raise httpx.ConnectError("no route to host", request=req)

    _route(monkeypatch, handler)
    with pytest.raises(SourceError) as exc:
        await search_europe_pmc("CRISPR", max_results=3)
    assert not isinstance(exc.value, SourceTimeout)
    assert "request failed: ConnectError" in str(exc.value)


async def test_search_arxiv_raises_on_malformed_feed(monkeypatch):
    _route(monkeypatch, lambda req: httpx.Response(200, text="<html>not atom</html"))
    with pytest.raises(SourceError) as exc:
        await search_arxiv("attention", max_results=2)
    assert exc.value.source == "arxiv"


async def test_search_papers_raises_on_5xx(monkeypatch):
    _route(monkeypatch, lambda req: _json(503, {}))
    with pytest.raises(SourceError) as exc:
        await search_papers("attention", max_results=2)
    assert exc.value.source == "openalex"
    assert exc.value.status == 503


# ===========================================================================
# 7. CORE: trailing-slash path, limiter, optional bearer key, errors surfaced
# ===========================================================================

async def test_search_core_uses_v3_path_without_redirect(monkeypatch):
    """CORE 301-redirects /search/works to /search/works/; the old code tripped
    on that redirect and swallowed it, yielding 0 passages."""
    seen = _route(monkeypatch, lambda req: _json(200, CORE_MOCK_RESPONSE))
    results = await search_core("open access", max_results=2)
    assert len(results) == 2
    assert seen[0].url.path == "/v3/search/works/"
    assert seen[0].url.params["q"] == "open access"
    assert "authorization" not in {k.lower() for k in seen[0].headers}


async def test_search_core_sends_bearer_key_when_configured(monkeypatch):
    monkeypatch.setenv("CORE_API_KEY", "core-secret")
    seen = _route(monkeypatch, lambda req: _json(200, {"results": []}))
    assert await search_core("x", max_results=2) == []
    assert seen[0].headers["Authorization"] == "Bearer core-secret"


async def test_search_core_raises_source_error_instead_of_empty_list(monkeypatch):
    _route(monkeypatch, lambda req: _json(503, {"error": "maintenance"}))
    with pytest.raises(SourceError) as exc:
        await search_core("x", max_results=2)
    assert exc.value.source == "core"
    assert exc.value.status == 503


async def test_search_core_raises_on_non_json(monkeypatch):
    _route(monkeypatch, lambda req: httpx.Response(200, text="<html>challenge page</html>"))
    with pytest.raises(SourceError) as exc:
        await search_core("x", max_results=2)
    assert exc.value.source == "core"


async def test_search_core_goes_through_sliding_window_limiter(monkeypatch, offline_guards):
    """Without a key CORE allows about 10 requests per 10 minutes."""
    _route(monkeypatch, lambda req: _json(200, {"results": []}))
    for _ in range(11):
        await search_core("x", max_results=1)
    assert offline_guards.sleeps == [pytest.approx(600.0)]


# ===========================================================================
# 3. Wikipedia: exact-revision link
# ===========================================================================

WIKI_SUMMARY_BACKPROP = {
    "title": "Backpropagation",
    "extract": "In machine learning, backpropagation is a gradient computation method.",
    "revision": "1386722640",
    "timestamp": "2026-11-20T04:53:58Z",
    "pageid": 1360091,
}


async def test_search_wikipedia_links_exact_revision(monkeypatch):
    def handler(req):
        if req.url.path == "/w/api.php":
            return _json(200, {"query": {"search": [
                {"title": "Backpropagation", "wordcount": 5000, "snippet": "x", "timestamp": "2026-11-20T04:53:58Z"},
            ]}})
        assert req.url.path == "/api/rest_v1/page/summary/Backpropagation"
        return _json(200, WIKI_SUMMARY_BACKPROP)

    _route(monkeypatch, handler)
    results = await search_wikipedia("backpropagation", max_results=1)

    assert len(results) == 1
    r = results[0]
    assert r["title"] == "Backpropagation"
    assert r["abstract"] == WIKI_SUMMARY_BACKPROP["extract"]
    assert r["revision"] == "1386722640"
    assert r["url"] == "https://en.wikipedia.org/w/index.php?title=Backpropagation&oldid=1386722640"
    assert r["source"] == "wikipedia"


async def test_search_wikipedia_encodes_title_in_revision_link(monkeypatch):
    def handler(req):
        if req.url.path == "/w/api.php":
            return _json(200, {"query": {"search": [
                {"title": "Transformer (deep learning architecture)", "wordcount": 1, "snippet": "", "timestamp": ""},
            ]}})
        return _json(200, {"extract": "A transformer is...", "revision": 42})

    _route(monkeypatch, handler)
    (r,) = await search_wikipedia("transformer", max_results=1)
    assert r["revision"] == "42"
    assert r["url"] == "https://en.wikipedia.org/w/index.php?title=Transformer_(deep_learning_architecture)&oldid=42"


async def test_search_wikipedia_search_failure_raises(monkeypatch):
    _route(monkeypatch, lambda req: httpx.Response(403, text="Please respect our robot policy"))
    with pytest.raises(SourceError) as exc:
        await search_wikipedia("backpropagation", max_results=1)
    assert exc.value.source == "wikipedia"
    assert exc.value.status == 403


async def test_search_wikipedia_cassette(scholar):
    """Recorded live: the link must point at the revision that was read."""
    results = await scholar.call_tool("search_wikipedia", {"query": "backpropagation", "max_results": 2})
    assert len(results) >= 1
    for r in results:
        assert r["revision"]
        assert r["url"] == (
            f"https://en.wikipedia.org/w/index.php?title={r['title'].replace(' ', '_')}&oldid={r['revision']}"
        )
        assert r["abstract"]


# ===========================================================================
# 4. OpenAlex: is_retracted and the daily budget
# ===========================================================================

def _oa_work(wid: str, title: str, retracted: bool = False) -> dict:
    return {
        "id": f"https://openalex.org/{wid}",
        "title": title,
        "doi": f"https://doi.org/10.1000/{wid}",
        "abstract_inverted_index": {"Short": [0], "abstract.": [1]},
        "authorships": [{"author": {"display_name": "A. Author"}}],
        "publication_year": 2020,
        "primary_location": {"source": {"display_name": "Journal"}},
        "cited_by_count": 3,
        "type": "article",
        "is_retracted": retracted,
    }


async def test_search_papers_requests_and_drops_retracted(monkeypatch, caplog):
    seen = _route(monkeypatch, lambda req: _json(200, {"results": [
        _oa_work("W1", "Good paper"),
        _oa_work("W2", "Retracted paper", retracted=True),
        _oa_work("W3", "Another good paper"),
    ]}))
    with caplog.at_level(logging.INFO, logger="qa_agent.servers.scholar"):
        results = await search_papers("anything", max_results=5)

    assert "is_retracted" in seen[0].url.params["select"].split(",")
    assert [p["title"] for p in results] == ["Good paper", "Another good paper"]
    assert all(p["is_retracted"] is False for p in results)
    assert results[0]["abstract"] == "Short abstract."
    assert any("retracted" in rec.getMessage() and "1" in rec.getMessage() for rec in caplog.records)


async def test_search_papers_counts_budget_per_day(monkeypatch):
    _route(monkeypatch, lambda req: _json(200, {"results": []}))
    await search_papers("a", max_results=1)
    await search_papers("b", max_results=1)
    state = json.loads(scholar_mod.OPENALEX_BUDGET_PATH.read_text())
    assert state == {"date": date.today().isoformat(), "count": 2}


async def test_search_papers_refuses_when_budget_reached(monkeypatch):
    monkeypatch.setenv("OPENALEX_DAILY_BUDGET", "2")
    seen = _route(monkeypatch, lambda req: _json(200, {"results": []}))
    await search_papers("a", max_results=1)
    await search_papers("b", max_results=1)
    with pytest.raises(SourceError) as exc:
        await search_papers("c", max_results=1)
    assert exc.value.source == "openalex"
    assert "budget" in str(exc.value)
    assert len(seen) == 2  # the refused call never reached the network


async def test_search_papers_default_budget_is_900(monkeypatch):
    scholar_mod.OPENALEX_BUDGET_PATH.write_text(json.dumps({"date": date.today().isoformat(), "count": 900}))
    seen = _route(monkeypatch, lambda req: _json(200, {"results": []}))
    with pytest.raises(SourceError):
        await search_papers("a", max_results=1)
    assert seen == []


async def test_search_papers_budget_resets_on_new_day(monkeypatch):
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    scholar_mod.OPENALEX_BUDGET_PATH.write_text(json.dumps({"date": yesterday, "count": 900}))
    _route(monkeypatch, lambda req: _json(200, {"results": []}))
    await search_papers("a", max_results=1)
    assert json.loads(scholar_mod.OPENALEX_BUDGET_PATH.read_text()) == {"date": date.today().isoformat(), "count": 1}


async def test_search_papers_budget_counts_failed_requests(monkeypatch):
    _route(monkeypatch, lambda req: _json(500, {}))
    with pytest.raises(SourceError):
        await search_papers("a", max_results=1)
    assert json.loads(scholar_mod.OPENALEX_BUDGET_PATH.read_text())["count"] == 1


# ===========================================================================
# 5. verify_doi: tolerant titles, mailto, DataCite
# ===========================================================================

@pytest.mark.parametrize("expected, actual, match", [
    ("Deep learning", "Deep learning", True),
    ("deep   LEARNING.", "Deep Learning", True),
    ("Attention Is All You Need", "Attention is all you need", True),
    ("Attention Is All You Need", "Attention Is All You Need: Transformers for Sequence Transduction", True),  # prefix
    ("Learning &amp; memory in the hippocampus", "Learning & Memory in the Hippocampus", True),  # html entity
    ("The <i>E. coli</i> genome", "The E. coli genome", True),  # markup
    ("Scaling laws for neural language models", "Scaling laws for neural language models revisited", True),  # 5/6 overlap
    ("Deep learning", "Some completely wrong title", False),
    ("Deep learning", "Deep reinforcement learning for robotics control", False),  # 2/6 overlap
    ("", "Deep learning", False),
])
def test_titles_match_tolerant(expected, actual, match):
    assert scholar_mod._titles_match(expected, actual) is match


def test_normalise_title_strips_entities_punctuation_case():
    assert scholar_mod._normalise_title("  Caf&eacute;: A &quot;Study&quot;,  of  Things!  ") == "cafe a study of things"


CROSSREF_OK = {"message": {"title": ["Deep learning"], "type": "journal-article", "publisher": "Springer Nature"}}
DATACITE_OK = {"data": {"id": "10.48550/arxiv.1706.03762", "attributes": {
    "doi": "10.48550/arxiv.1706.03762",
    "titles": [{"title": "Attention Is All You Need"}],
    "publisher": "arXiv",
    "types": {"resourceTypeGeneral": "Preprint"},
}}}


async def test_verify_doi_crossref_sends_mailto_when_configured(monkeypatch):
    monkeypatch.setenv("CROSSREF_MAILTO", "someone@example.org")
    seen = _route(monkeypatch, lambda req: _json(200, CROSSREF_OK))
    result = await verify_doi("https://doi.org/10.1038/nature14539", expected_title="Deep Learning.")
    assert seen[0].url.host == "api.crossref.org"
    assert seen[0].url.params["mailto"] == "someone@example.org"
    assert "mailto:someone@example.org" in seen[0].headers["User-Agent"]
    assert result["valid"] is True
    assert result["registry"] == "crossref"
    assert result["doi"] == "10.1038/nature14539"
    assert result["title"] == "Deep learning"
    assert result["crossref_title"] == "Deep learning"  # backwards-compatible key
    assert result["title_match"] is True


async def test_verify_doi_warns_once_when_mailto_empty(monkeypatch, caplog):
    seen = _route(monkeypatch, lambda req: _json(200, CROSSREF_OK))
    with caplog.at_level(logging.WARNING, logger="qa_agent.servers.scholar"):
        await verify_doi("10.1038/nature14539")
        await verify_doi("10.1038/nature14539")
    warnings = [r for r in caplog.records if "CROSSREF_MAILTO" in r.getMessage()]
    assert len(warnings) == 1
    assert "mailto" not in seen[0].url.params


async def test_verify_doi_datacite_prefix_skips_crossref(monkeypatch):
    seen = _route(monkeypatch, lambda req: _json(200, DATACITE_OK))
    result = await verify_doi("10.48550/arXiv.1706.03762", expected_title="Attention is all you need")
    assert [r.url.host for r in seen] == ["api.datacite.org"]
    assert seen[0].url.path == "/dois/10.48550/arXiv.1706.03762"
    assert result == {
        "valid": True,
        "doi": "10.48550/arXiv.1706.03762",
        "registry": "datacite",
        "title": "Attention Is All You Need",
        "crossref_title": "Attention Is All You Need",
        "type": "Preprint",
        "publisher": "arXiv",
        "title_match": True,
        "expected_title": "Attention is all you need",
    }


async def test_verify_doi_zenodo_prefix_uses_datacite(monkeypatch):
    seen = _route(monkeypatch, lambda req: _json(200, {"data": {"attributes": {
        "titles": [{"title": "Dataset"}], "publisher": {"name": "Zenodo"}, "types": {"resourceTypeGeneral": "Dataset"}}}}))
    result = await verify_doi("10.5281/zenodo.123456")
    assert [r.url.host for r in seen] == ["api.datacite.org"]
    assert result["registry"] == "datacite"
    assert result["publisher"] == "Zenodo"
    assert "title_match" not in result


async def test_verify_doi_crossref_404_falls_back_to_datacite(monkeypatch):
    def handler(req):
        if req.url.host == "api.crossref.org":
            return httpx.Response(404, text="Resource not found.")
        return _json(200, DATACITE_OK)

    seen = _route(monkeypatch, handler)
    result = await verify_doi("10.5555/some.datacite.doi", expected_title="Attention Is All You Need")
    assert [r.url.host for r in seen] == ["api.crossref.org", "api.datacite.org"]
    assert result["valid"] is True
    assert result["registry"] == "datacite"
    assert result["title_match"] is True


async def test_verify_doi_not_found_in_either_registry(monkeypatch):
    _route(monkeypatch, lambda req: httpx.Response(404, text="nope"))
    result = await verify_doi("10.9999/does-not-exist", expected_title="x")
    assert result["valid"] is False
    assert result["registry"] is None
    assert "Crossref" in result["error"] and "DataCite" in result["error"]
    assert "title_match" not in result


async def test_verify_doi_crossref_5xx_raises(monkeypatch):
    _route(monkeypatch, lambda req: _json(503, {}))
    with pytest.raises(SourceError) as exc:
        await verify_doi("10.1038/nature14539")
    assert exc.value.source == "crossref"
    assert exc.value.status == 503


async def test_verify_doi_datacite_5xx_raises(monkeypatch):
    _route(monkeypatch, lambda req: _json(502, {}))
    with pytest.raises(SourceError) as exc:
        await verify_doi("10.48550/arXiv.1706.03762")
    assert exc.value.source == "datacite"


async def test_verify_doi_goes_through_crossref_limiter(monkeypatch, offline_guards):
    _route(monkeypatch, lambda req: _json(200, CROSSREF_OK))
    for _ in range(11):
        await verify_doi("10.1038/nature14539")
    assert offline_guards.sleeps == [pytest.approx(1.0)]


async def test_verify_doi_datacite_cassette(scholar):
    """Recorded live from DataCite: an arXiv DOI is valid, not 'not found'."""
    result = await scholar.call_tool(
        "verify_doi", {"doi": "10.48550/arXiv.1706.03762", "expected_title": "Attention Is All You Need"},
    )
    assert result["valid"] is True
    assert result["registry"] == "datacite"
    assert result["title_match"] is True


# ===========================================================================
# 6. get_paper
# ===========================================================================

@pytest.mark.parametrize("identifier, kind, value", [
    ("W2741809807", "openalex", "W2741809807"),
    ("w2741809807", "openalex", "W2741809807"),
    ("https://openalex.org/W2741809807", "openalex", "W2741809807"),
    ("10.1038/nature14539", "doi", "10.1038/nature14539"),
    ("https://doi.org/10.1038/nature14539", "doi", "10.1038/nature14539"),
    ("doi:10.1038/nature14539", "doi", "10.1038/nature14539"),
    ("1706.03762", "arxiv", "1706.03762"),
    ("1706.03762v5", "arxiv", "1706.03762v5"),
    ("arXiv:1706.03762", "arxiv", "1706.03762"),
    ("https://arxiv.org/abs/1706.03762v2", "arxiv", "1706.03762v2"),
    ("cs/0101001", "arxiv", "cs/0101001"),
])
def test_classify_identifier(identifier, kind, value):
    assert scholar_mod._classify_identifier(identifier) == (kind, value)


def test_classify_identifier_rejects_garbage():
    with pytest.raises(ValueError):
        scholar_mod._classify_identifier("not an identifier")


async def test_get_paper_doi_uses_free_openalex_single_record(monkeypatch):
    seen = _route(monkeypatch, lambda req: _json(200, _oa_work("W2741809807", "Deep learning")))
    result = await get_paper("https://doi.org/10.1038/nature14539")

    assert len(seen) == 1
    assert seen[0].url.host == "api.openalex.org"
    assert seen[0].url.path == "/works/https://doi.org/10.1038/nature14539"
    assert "is_retracted" in seen[0].url.params["select"]
    assert result["title"] == "Deep learning"
    assert result["openalex_id"] == "https://openalex.org/W2741809807"
    assert result["authors"] == ["A. Author"]
    assert result["resolved_by"] == "openalex"
    assert result["identifier"] == "https://doi.org/10.1038/nature14539"
    # Single-record lookups are free: no budget consumed
    assert not scholar_mod.OPENALEX_BUDGET_PATH.exists()


async def test_get_paper_openalex_id(monkeypatch):
    seen = _route(monkeypatch, lambda req: _json(200, _oa_work("W2741809807", "Deep learning")))
    result = await get_paper("W2741809807")
    assert seen[0].url.path == "/works/W2741809807"
    assert result["resolved_by"] == "openalex"


async def test_get_paper_falls_back_to_semantic_scholar(monkeypatch):
    def handler(req):
        if req.url.host == "api.openalex.org":
            return _json(404, {"error": "not found"})
        assert req.url.path == "/graph/v1/paper/DOI:10.18653/v1/N19-1423"
        return _json(200, S2_MOCK_RESPONSE["data"][1])

    seen = _route(monkeypatch, handler)
    result = await get_paper("10.18653/v1/N19-1423")

    assert [r.url.host for r in seen] == ["api.openalex.org", "api.semanticscholar.org"]
    assert result["resolved_by"] == "semantic_scholar"
    assert result["title"] == "BERT: Pre-training of Deep Bidirectional Transformers"
    assert result["doi"] == "10.18653/v1/N19-1423"
    assert result["arxiv_id"] == "1810.04805"
    assert result["s2_id"] == "def456"
    assert result["authors"] == ["Jacob Devlin", "Ming-Wei Chang"]
    assert result["publication_year"] == 2019
    assert result["source"] == "NAACL"
    assert result["cited_by_count"] == 68000
    assert result["openalex_id"] == ""
    assert result["identifier"] == "10.18653/v1/N19-1423"
    for key in ("abstract", "type"):
        assert key in result


async def test_get_paper_arxiv_id_tries_arxiv_doi_then_s2(monkeypatch):
    def handler(req):
        if req.url.host == "api.openalex.org":
            assert req.url.path == "/works/https://doi.org/10.48550/arXiv.1706.03762"
            return _json(404, {})
        assert req.url.path == "/graph/v1/paper/arXiv:1706.03762"
        return _json(200, S2_MOCK_RESPONSE["data"][0])

    _route(monkeypatch, handler)
    result = await get_paper("arXiv:1706.03762v7")
    assert result["resolved_by"] == "semantic_scholar"
    assert result["title"] == "Attention Is All You Need"


async def test_get_paper_returns_none_when_nowhere(monkeypatch):
    _route(monkeypatch, lambda req: _json(404, {}))
    assert await get_paper("10.9999/not.real") is None


async def test_get_paper_openalex_5xx_raises(monkeypatch):
    _route(monkeypatch, lambda req: _json(500, {}))
    with pytest.raises(SourceError) as exc:
        await get_paper("W1")
    assert exc.value.source == "openalex"


async def test_get_paper_rejects_unknown_identifier():
    with pytest.raises(ValueError):
        await get_paper("not an identifier")


async def test_get_paper_registered_on_server():
    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert {"search_papers", "get_paper", "verify_doi", "search_semantic_scholar", "search_arxiv",
            "search_europe_pmc", "search_core", "search_wikipedia"} <= names


async def test_get_paper_cassette(scholar):
    """Recorded live from the free OpenAlex single-record endpoint."""
    result = await scholar.call_tool("get_paper", {"identifier": "10.1038/nature14539"})
    assert result["title"].lower() == "deep learning"
    assert result["doi"] == "10.1038/nature14539"
    assert result["resolved_by"] == "openalex"
    assert result["identifier"] == "10.1038/nature14539"
    assert result["authors"]


# ===========================================================================
# 8. Review additions: concurrency, URL encoding, corrupt budget file
# ===========================================================================

async def test_limiter_serialises_concurrent_callers_on_one_source():
    """Two (here three) coroutines hitting the same source wait their turn
    and each stamp is one interval apart."""
    import asyncio

    clock = FakeClock()
    limiter = ratelimit.MinIntervalLimiter(3.0, clock=clock, sleep=clock.sleep)
    stamps: list[float] = []

    async def one():
        await limiter.acquire()
        stamps.append(clock.now)

    await asyncio.gather(one(), one(), one())
    assert stamps == [1000.0, 1003.0, 1006.0]
    assert clock.sleeps == [pytest.approx(3.0), pytest.approx(3.0)]


async def test_search_wikipedia_percent_encodes_reserved_chars_in_revision_link(monkeypatch):
    """'AT&T' and 'C++' must survive as the title query parameter."""
    def handler(req):
        if req.url.path == "/w/api.php":
            return _json(200, {"query": {"search": [
                {"title": "AT&T Corporation", "wordcount": 1, "snippet": "", "timestamp": ""},
                {"title": "C++", "wordcount": 1, "snippet": "", "timestamp": ""},
            ]}})
        return _json(200, {"extract": "x", "revision": 7})

    _route(monkeypatch, handler)
    att, cpp = await search_wikipedia("x", max_results=2)
    assert att["url"] == "https://en.wikipedia.org/w/index.php?title=AT%26T_Corporation&oldid=7"
    assert httpx.URL(att["url"]).params["title"] == "AT&T_Corporation"
    assert cpp["url"] == "https://en.wikipedia.org/w/index.php?title=C%2B%2B&oldid=7"
    assert httpx.URL(cpp["url"]).params["title"] == "C++"


async def test_search_papers_corrupt_budget_file_warns_and_restarts_count(monkeypatch, caplog):
    scholar_mod.OPENALEX_BUDGET_PATH.write_text("{not json", encoding="utf-8")
    _route(monkeypatch, lambda req: _json(200, {"results": []}))
    with caplog.at_level(logging.WARNING, logger="qa_agent.servers.scholar"):
        await search_papers("a", max_results=1)
    assert json.loads(scholar_mod.OPENALEX_BUDGET_PATH.read_text()) == {"date": date.today().isoformat(), "count": 1}
    assert any("budget" in r.getMessage().lower() for r in caplog.records)


async def test_search_papers_missing_budget_file_is_silent(monkeypatch, caplog):
    assert not scholar_mod.OPENALEX_BUDGET_PATH.exists()
    _route(monkeypatch, lambda req: _json(200, {"results": []}))
    with caplog.at_level(logging.WARNING, logger="qa_agent.servers.scholar"):
        await search_papers("a", max_results=1)
    assert not any("budget" in r.getMessage().lower() for r in caplog.records)


# ===========================================================================
# 9. Source reliability: Retry-After, deadlines, CORE cooldown, one client
#    per event loop, SourceError through the MCP wrapper
# ===========================================================================


async def test_s2_retry_honours_retry_after(monkeypatch, offline_guards):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={}, headers={"Retry-After": "5"})
        return _json(200, S2_MOCK_RESPONSE)

    _route(monkeypatch, handler)
    assert len(await search_semantic_scholar("attention", max_results=3)) == 2
    assert 5.0 in offline_guards.sleeps
    assert ratelimit.cooldown_remaining("semantic_scholar") == 0.0  # it answered


async def test_s2_gives_up_when_the_retry_would_pass_the_deadline(monkeypatch, offline_guards):
    seen = _route(monkeypatch, lambda req: httpx.Response(429, json={}, headers={"Retry-After": "30"}))
    ratelimit.start_deadline(10.0)
    try:
        with pytest.raises(SourceError) as exc:
            await search_semantic_scholar("attention", max_results=3)
    finally:
        ratelimit.clear_deadline()
    assert exc.value.status == 429
    assert len(seen) == 1
    assert "deadline" in str(exc.value)
    assert 30.0 not in offline_guards.sleeps
    assert ratelimit.cooldown_remaining("semantic_scholar") > 0


async def test_httpx_timeout_stays_below_the_callers_deadline(monkeypatch):
    timeouts: list[dict] = []

    def handler(req):
        timeouts.append(req.extensions.get("timeout") or {})
        return _json(200, {"resultList": {"result": []}})

    _route(monkeypatch, handler)
    ratelimit.start_deadline(10.0)
    try:
        await search_europe_pmc("CRISPR", max_results=3)
    finally:
        ratelimit.clear_deadline()
    read = timeouts[0].get("read")
    assert read is not None and 8.0 < read < 10.0


async def test_one_http_client_per_event_loop(monkeypatch):
    made: list[httpx.AsyncClient] = []
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda req: _json(200, {"resultList": {"result": []}}))
        client = real_client(*args, **kwargs)
        made.append(client)
        return client

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)
    await search_europe_pmc("a", max_results=1)
    await search_europe_pmc("b", max_results=1)
    assert len(made) == 1
    await scholar_mod.close_loop_client()
    assert made[0].is_closed
    await search_europe_pmc("c", max_results=1)
    assert len(made) == 2  # a closed client is replaced
    await scholar_mod.close_loop_client()


def test_http_clients_are_not_shared_between_event_loops(monkeypatch):
    import asyncio

    made: list[tuple[object, httpx.AsyncClient]] = []
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda req: _json(200, {"resultList": {"result": []}}))
        client = real_client(*args, **kwargs)
        made.append((asyncio.get_running_loop(), client))
        return client

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)

    async def one():
        await search_europe_pmc("a", max_results=1)
        await scholar_mod.close_loop_client()

    asyncio.run(one())
    asyncio.run(one())
    assert len(made) == 2 and made[0][0] is not made[1][0]


async def test_core_429_starts_a_shared_cooldown_from_retry_after(monkeypatch, tmp_path):
    seen = _route(monkeypatch, lambda req: httpx.Response(429, json={}, headers={"Retry-After": "120"}))
    monkeypatch.setattr(scholar_mod, "_wall_now", lambda: 5000.0)
    with pytest.raises(SourceError) as exc:
        await search_core("x", max_results=2)
    assert exc.value.status == 429
    data = json.loads((tmp_path / "core_cooldown.json").read_text(encoding="utf-8"))
    assert data["until"] == pytest.approx(5120.0)
    assert scholar_mod.core_cooldown_remaining() == pytest.approx(120.0)

    # While it lasts CORE is not asked at all.
    with pytest.raises(scholar_mod.SourceCoolingDown) as cooling:
        await search_core("y", max_results=2)
    assert cooling.value.source == "core"
    assert len(seen) == 1

    monkeypatch.setattr(scholar_mod, "_wall_now", lambda: 5121.0)
    assert scholar_mod.core_cooldown_remaining() == 0.0


async def test_core_429_without_retry_after_uses_the_default_cooldown(monkeypatch):
    _route(monkeypatch, lambda req: _json(429, {}))
    monkeypatch.setattr(scholar_mod, "_wall_now", lambda: 100.0)
    with pytest.raises(SourceError):
        await search_core("x", max_results=2)
    assert scholar_mod.core_cooldown_remaining() == pytest.approx(scholar_mod.CORE_COOLDOWN_DEFAULT)


def test_unreadable_core_cooldown_file_is_ignored(tmp_path):
    (tmp_path / "core_cooldown.json").write_text("{not json", encoding="utf-8")
    assert scholar_mod.core_cooldown_remaining() == 0.0


@pytest.mark.parametrize("header, expected", [
    ("7", 7.0), ("0", 1.0), ("99999", 3600.0), ("soon", None), (None, None),
])
def test_retry_after_seconds(header, expected):
    headers = {"Retry-After": header} if header is not None else {}
    response = httpx.Response(429, headers=headers)
    assert scholar_mod._retry_after_seconds(response) == expected


def test_retry_after_http_date(monkeypatch):
    monkeypatch.setattr(scholar_mod, "_wall_now", lambda: 1_700_000_000.0)
    response = httpx.Response(429, headers={"Retry-After": "Tue, 14 Nov 2023 22:14:40 GMT"})
    assert scholar_mod._retry_after_seconds(response) == pytest.approx(80.0)


def test_source_error_is_an_mcp_tool_error():
    from mcp.server.mcpserver.exceptions import ToolError

    assert issubclass(SourceError, ToolError)
    assert issubclass(scholar_mod.SourceCoolingDown, SourceError)


async def test_source_error_reaches_the_mcp_caller_with_its_status(monkeypatch):
    from mcp.server.mcpserver.exceptions import ToolError

    _route(monkeypatch, lambda req: _json(503, {"error": "maintenance"}))
    with pytest.raises(ToolError) as exc:
        await server.call_tool("search_core", {"query": "x", "max_results": 2})
    assert "HTTP 503" in str(exc.value)
    cause = exc.value.__cause__
    assert isinstance(cause, SourceError) and cause.status == 503


# ===========================================================================
# 10. Semantic Scholar with a key: one quick retry after a bare 429
# ===========================================================================
# A keyed client may send 1 request a second; a 429 without Retry-After
# usually means a request from elsewhere took this second's slot. One retry
# after S2_KEYED_RETRY_WAIT (~1.2 s, through the 1 req/s limiter) when the
# caller's deadline allows; an anonymous 429 is never retried (cooldown).


def _keyed(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-key-not-real")


def _s2_then(*responses):
    """A handler that answers the given responses in order (the last repeats),
    recording the fake clock at each request."""
    state = {"n": 0}

    def handler(req):
        i = min(state["n"], len(responses) - 1)
        state["n"] += 1
        return responses[i]()
    return handler


def _bare_429():
    return _json(429, {"message": "Too Many Requests."})


def _ok():
    return _json(200, S2_MOCK_RESPONSE)


def test_the_keyed_retry_wait_is_about_one_point_two_seconds():
    assert 1.1 <= scholar_mod.S2_KEYED_RETRY_WAIT <= 1.5


async def test_s2_keyed_bare_429_retries_once_and_answers(monkeypatch, offline_guards):
    _keyed(monkeypatch)
    times: list[float] = []

    def handler(req):
        times.append(offline_guards.now)
        return _bare_429() if len(times) == 1 else _ok()

    seen = _route(monkeypatch, handler)
    assert len(await search_semantic_scholar("attention", max_results=3)) == 2
    assert len(seen) == 2
    assert all(r.headers.get("x-api-key") == "test-key-not-real" for r in seen)
    assert scholar_mod.S2_KEYED_RETRY_WAIT in offline_guards.sleeps
    # The two requests keep S2's one-request-a-second spacing.
    assert times[1] - times[0] >= ratelimit.SEMANTIC_SCHOLAR.min_interval - 1e-9
    assert ratelimit.cooldown_remaining("semantic_scholar") == 0.0
    assert scholar_mod.s2_cooldown_remaining() == 0.0


async def test_s2_keyed_two_bare_429s_give_up_after_one_retry(monkeypatch, offline_guards, tmp_path):
    monkeypatch.setenv("S2_COOLDOWN_PATH", str(tmp_path / "s2_cooldown.json"))
    _keyed(monkeypatch)
    now = [100.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    seen = _route(monkeypatch, _s2_then(_bare_429))
    with pytest.raises(SourceError) as exc:
        await search_semantic_scholar("attention", max_results=3)
    assert exc.value.status == 429
    assert len(seen) == 2, "exactly one retry"
    assert offline_guards.sleeps.count(scholar_mod.S2_KEYED_RETRY_WAIT) == 1
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(scholar_mod.S2_COOLDOWN_DEFAULT)
    assert not (tmp_path / "s2_cooldown.json").exists(), "the shared anonymous cooldown is not used with a key"


async def test_s2_keyed_retry_happens_once_even_with_more_attempts(monkeypatch, offline_guards):
    _keyed(monkeypatch)
    seen = _route(monkeypatch, _s2_then(_bare_429))
    with pytest.raises(SourceError):
        await scholar_mod._s2_get("/paper/search", {"query": "x"}, attempts=5)
    assert len(seen) == 2
    assert offline_guards.sleeps.count(scholar_mod.S2_KEYED_RETRY_WAIT) == 1


async def test_s2_keyed_bare_429_is_not_retried_past_the_deadline(monkeypatch, offline_guards):
    _keyed(monkeypatch)
    seen = _route(monkeypatch, _s2_then(_bare_429, _ok))
    ratelimit.start_deadline(1.5)  # 1.2 s wait + the 1 s minimum request time do not fit
    try:
        with pytest.raises(SourceError) as exc:
            await search_semantic_scholar("attention", max_results=3)
    finally:
        ratelimit.clear_deadline()
    assert exc.value.status == 429
    assert len(seen) == 1
    assert scholar_mod.S2_KEYED_RETRY_WAIT not in offline_guards.sleeps
    assert ratelimit.cooldown_remaining("semantic_scholar") > 0


async def test_s2_keyed_bare_429_retries_within_a_roomy_deadline(monkeypatch, offline_guards):
    _keyed(monkeypatch)
    seen = _route(monkeypatch, _s2_then(_bare_429, _ok))
    ratelimit.start_deadline(10.0)
    try:
        assert len(await search_semantic_scholar("attention", max_results=3)) == 2
    finally:
        ratelimit.clear_deadline()
    assert len(seen) == 2


async def test_s2_anonymous_bare_429_is_never_retried(monkeypatch, offline_guards, tmp_path):
    monkeypatch.setenv("S2_COOLDOWN_PATH", str(tmp_path / "s2_cooldown.json"))
    seen = _route(monkeypatch, _s2_then(_bare_429, _ok))
    with pytest.raises(SourceError) as exc:
        await search_semantic_scholar("attention", max_results=3)
    assert exc.value.status == 429
    assert len(seen) == 1
    assert scholar_mod.S2_KEYED_RETRY_WAIT not in offline_guards.sleeps
    assert scholar_mod.s2_cooldown_remaining() > 0, "anonymous 429s use the shared cooldown"


async def test_s2_keyed_429_with_retry_after_still_uses_retry_after(monkeypatch, offline_guards):
    _keyed(monkeypatch)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429, json={}, headers={"Retry-After": "5"}) if calls["n"] == 1 else _ok()

    _route(monkeypatch, handler)
    assert len(await search_semantic_scholar("attention", max_results=3)) == 2
    assert 5.0 in offline_guards.sleeps
    assert scholar_mod.S2_KEYED_RETRY_WAIT not in offline_guards.sleeps
