"""Tests for the scholar MCP server.

Milestone 1 "done when": Five sample questions return passages, and
the same tests pass with the network off (replay mode).

The tests run in two modes:
- "record": Makes real API calls and saves cassettes.
- "replay": Uses saved cassettes, no network needed.

Use --record flag or SCHOLAR_TEST_MODE=record to record cassettes.
Default is replay mode (offline).
"""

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
    monkeypatch.setattr("qa_agent.servers.scholar._arxiv_last_request", 0.0)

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
    monkeypatch.setattr("qa_agent.servers.scholar._arxiv_last_request", 0.0)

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
    monkeypatch.setattr("qa_agent.servers.scholar._arxiv_last_request", 0.0)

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
