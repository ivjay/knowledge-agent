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

import pytest

from qa_agent.servers.scholar import server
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
