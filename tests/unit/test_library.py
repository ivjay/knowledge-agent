"""Tests for the Learning Library feature: resource store, chunks, and ingest."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.library.ingest import load_manifest, chunk_text


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    """Create a fresh store in a temp directory."""
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


# ---------------------------------------------------------------------------
# Resource CRUD tests
# ---------------------------------------------------------------------------

def test_add_and_get_resource(store):
    """Add a resource and verify it comes back with all fields."""
    rid = store.add_resource(
        resource_id="mit-6006",
        name="MIT 6.006 Introduction to Algorithms",
        url="https://ocw.mit.edu/courses/6-006/",
        resource_type="course",
        topic="software_development",
        licence="CC BY-NC-SA 4.0",
        licence_url="https://ocw.mit.edu/terms/",
        description="Foundational algorithms and data structures.",
    )
    assert rid == "mit-6006"

    resource = store.get_resource("mit-6006")
    assert resource is not None
    assert resource["id"] == "mit-6006"
    assert resource["name"] == "MIT 6.006 Introduction to Algorithms"
    assert resource["url"] == "https://ocw.mit.edu/courses/6-006/"
    assert resource["type"] == "course"
    assert resource["topic"] == "software_development"
    assert resource["licence"] == "CC BY-NC-SA 4.0"
    assert resource["licence_url"] == "https://ocw.mit.edu/terms/"
    assert resource["description"] == "Foundational algorithms and data structures."
    assert resource["chunk_count"] == 0
    assert resource["ingested_at"] is not None


def test_list_resources(store):
    """Add 3 resources and verify list returns all 3 sorted by name."""
    store.add_resource(
        resource_id="c-python",
        name="Python Data Science Handbook",
        url="https://example.com/python",
        resource_type="book",
        topic="software_development",
    )
    store.add_resource(
        resource_id="b-deep-learning",
        name="Dive into Deep Learning",
        url="https://d2l.ai/",
        resource_type="book",
        topic="deep_learning",
    )
    store.add_resource(
        resource_id="a-algorithms",
        name="Algorithms Course",
        url="https://example.com/algo",
        resource_type="course",
        topic="software_development",
    )

    resources = store.list_resources()
    assert len(resources) == 3
    names = [r["name"] for r in resources]
    assert names == sorted(names), "Resources should be sorted by name"
    assert names == ["Algorithms Course", "Dive into Deep Learning", "Python Data Science Handbook"]


# ---------------------------------------------------------------------------
# Chunk tests
# ---------------------------------------------------------------------------

def test_add_and_get_chunks(store):
    """Add chunks to a resource and verify get_resource_chunks returns them in order."""
    store.add_resource(
        resource_id="res-1",
        name="Test Resource",
        url="https://example.com",
        resource_type="book",
        topic="ai_ml",
    )

    store.add_chunk(resource_id="res-1", text="Chapter 1 content", section="ch1", sequence=0)
    store.add_chunk(resource_id="res-1", text="Chapter 2 content", section="ch2", sequence=1)
    store.add_chunk(resource_id="res-1", text="Chapter 3 content", section="ch3", sequence=2)

    chunks = store.get_resource_chunks("res-1")
    assert len(chunks) == 3
    assert chunks[0]["text"] == "Chapter 1 content"
    assert chunks[0]["section"] == "ch1"
    assert chunks[0]["sequence"] == 0
    assert chunks[1]["text"] == "Chapter 2 content"
    assert chunks[1]["sequence"] == 1
    assert chunks[2]["text"] == "Chapter 3 content"
    assert chunks[2]["sequence"] == 2


def test_count_chunks(store):
    """Add chunks to 2 resources and verify count with and without resource_id filter."""
    store.add_resource(
        resource_id="res-a",
        name="Resource A",
        url="https://example.com/a",
        resource_type="book",
        topic="ai_ml",
    )
    store.add_resource(
        resource_id="res-b",
        name="Resource B",
        url="https://example.com/b",
        resource_type="course",
        topic="deep_learning",
    )

    store.add_chunk(resource_id="res-a", text="Chunk A1", section="s1", sequence=0)
    store.add_chunk(resource_id="res-a", text="Chunk A2", section="s2", sequence=1)
    store.add_chunk(resource_id="res-b", text="Chunk B1", section="s1", sequence=0)
    store.add_chunk(resource_id="res-b", text="Chunk B2", section="s2", sequence=1)
    store.add_chunk(resource_id="res-b", text="Chunk B3", section="s3", sequence=2)

    assert store.count_chunks() == 5
    assert store.count_chunks(resource_id="res-a") == 2
    assert store.count_chunks(resource_id="res-b") == 3


def test_search_chunks(store):
    """Add chunks with specific text and verify search finds them with joined resource info."""
    store.add_resource(
        resource_id="res-ml",
        name="Machine Learning Guide",
        url="https://example.com/ml",
        resource_type="book",
        topic="ai_ml",
        licence="CC BY 4.0",
    )
    store.add_resource(
        resource_id="res-cook",
        name="Cooking Basics",
        url="https://example.com/cook",
        resource_type="book",
        topic="cooking",
        licence="Public Domain",
    )

    store.add_chunk(resource_id="res-ml", text="Gradient descent is an optimization algorithm", section="ch3", sequence=0)
    store.add_chunk(resource_id="res-ml", text="Neural networks learn through backpropagation", section="ch4", sequence=1)
    store.add_chunk(resource_id="res-cook", text="Pasta is boiled in salted water", section="ch1", sequence=0)

    # Search for ML-related content
    results = store.search_chunks("gradient descent", limit=10)
    assert len(results) >= 1
    assert results[0]["text"] == "Gradient descent is an optimization algorithm"
    assert results[0]["resource_name"] == "Machine Learning Guide"
    assert results[0]["resource_type"] == "book"
    assert results[0]["topic"] == "ai_ml"
    assert results[0]["licence"] == "CC BY 4.0"
    assert results[0]["resource_url"] == "https://example.com/ml"

    # Search should not find unrelated content
    cooking_results = store.search_chunks("gradient descent", limit=10)
    for r in cooking_results:
        assert "Pasta" not in r["text"]


def test_update_resource_chunk_count(store):
    """Add a resource, update its chunk count, and verify the update persists."""
    store.add_resource(
        resource_id="res-upd",
        name="Update Test",
        url="https://example.com/upd",
        resource_type="course",
        topic="ai_ml",
    )

    resource = store.get_resource("res-upd")
    assert resource["chunk_count"] == 0

    store.update_resource_chunk_count("res-upd", 42)

    resource = store.get_resource("res-upd")
    assert resource["chunk_count"] == 42


# ---------------------------------------------------------------------------
# chunk_text function tests
# ---------------------------------------------------------------------------

def test_chunk_text():
    """Test chunk_text with known text, verify chunk sizes and overlap."""
    # Build a text of 100 words
    words = [f"word{i}" for i in range(100)]
    text = " ".join(words)

    chunks = chunk_text(text, chunk_size=200, overlap=50)

    assert len(chunks) > 1, "Text should be split into multiple chunks"

    for chunk in chunks:
        # Each chunk should not massively exceed chunk_size (allowing for word boundaries)
        assert len(chunk) <= 200 + 50, (
            f"Chunk length {len(chunk)} exceeds chunk_size + tolerance"
        )

    # Verify overlap: the end of one chunk should share content with the start of the next
    for i in range(len(chunks) - 1):
        tail = chunks[i][-50:]  # last 50 chars of current chunk
        head = chunks[i + 1][:100]  # first 100 chars of next chunk
        # At least some words from the tail should appear in the head (overlap)
        tail_words = set(tail.split())
        head_words = set(head.split())
        shared = tail_words & head_words
        assert len(shared) > 0, (
            f"No overlap detected between chunk {i} and chunk {i + 1}"
        )


def test_chunk_text_small_text():
    """Text shorter than chunk_size should return a single chunk."""
    text = "This is a short sentence."
    chunks = chunk_text(text, chunk_size=1000, overlap=100)
    assert len(chunks) == 1
    assert chunks[0] == text


# ---------------------------------------------------------------------------
# Manifest loading tests
# ---------------------------------------------------------------------------

def test_load_manifest(tmp_path):
    """Create a temp YAML manifest and verify load_manifest parses it correctly."""
    manifest_data = {
        "resources": [
            {
                "id": "test-course-1",
                "name": "Test Course",
                "url": "https://example.com/course",
                "type": "course",
                "topic": "ai_ml",
                "licence": "CC BY 4.0",
                "licence_url": "https://example.com/licence",
                "description": "A test course.",
            },
            {
                "id": "test-book-1",
                "name": "Test Book",
                "url": "https://example.com/book",
                "type": "book",
                "topic": "deep_learning",
                "licence": "Public Domain",
                "licence_url": None,
                "description": "A test book.",
            },
        ]
    }

    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(yaml.dump(manifest_data, default_flow_style=False))

    resources = load_manifest(manifest_path)
    assert len(resources) == 2

    assert resources[0]["id"] == "test-course-1"
    assert resources[0]["name"] == "Test Course"
    assert resources[0]["url"] == "https://example.com/course"
    assert resources[0]["type"] == "course"
    assert resources[0]["topic"] == "ai_ml"
    assert resources[0]["licence"] == "CC BY 4.0"
    assert resources[0]["description"] == "A test course."

    assert resources[1]["id"] == "test-book-1"
    assert resources[1]["type"] == "book"
    assert resources[1]["topic"] == "deep_learning"


def test_load_manifest_missing_file(tmp_path):
    """load_manifest should handle a missing file gracefully (returns empty list)."""
    missing_path = tmp_path / "nonexistent.yaml"
    resources = load_manifest(missing_path)
    assert resources == []


# ---------------------------------------------------------------------------
# Ingest tests
# ---------------------------------------------------------------------------

def test_ingest_resource_skips_existing(store, index):
    """An already ingested resource (status ingested, chunks > 0) is skipped:
    nothing is fetched and its chunk count is returned."""
    from qa_agent.library.ingest import FetchResult, ingest_resource

    # Pre-add the resource so it already exists
    store.add_resource(
        resource_id="existing-res",
        name="Already Ingested",
        url="https://example.com/existing",
        resource_type="book",
        topic="ai_ml",
        licence="CC BY 4.0",
        status="ingested",
    )
    store.update_resource_chunk_count("existing-res", 3)
    fetched: list[str] = []

    def fetcher(url: str) -> FetchResult:
        fetched.append(url)
        return FetchResult(text="x", content_type="text/plain", status=200)

    resource_dict = {
        "id": "existing-res",
        "name": "Already Ingested",
        "url": "https://example.com/existing",
        "type": "book",
        "topic": "ai_ml",
        "licence": "CC BY 4.0",
        "licence_url": None,
        "description": "Should be skipped.",
    }

    chunk_count = ingest_resource(resource_dict, store, index, fetcher=fetcher)
    assert chunk_count == 3
    assert fetched == []


# ---------------------------------------------------------------------------
# Real manifest validation
# ---------------------------------------------------------------------------

def test_manifest_has_10_seed_resources():
    """Load the real manifest at library/manifest.yaml and verify 10 resources with required fields."""
    manifest_path = Path(__file__).resolve().parents[2] / "library" / "manifest.yaml"
    assert manifest_path.exists(), f"Manifest not found at {manifest_path}"

    resources = load_manifest(manifest_path)
    assert len(resources) == 10, f"Expected 10 seed resources, got {len(resources)}"

    required_fields = {"id", "name", "url", "type", "topic", "licence"}
    for r in resources:
        for field in required_fields:
            assert field in r, f"Resource {r.get('id', '?')} is missing field '{field}'"
            assert r[field] is not None and r[field] != "", (
                f"Resource {r.get('id', '?')} has empty/None value for '{field}'"
            )


def test_manifest_seed_resources_list_content_pages():
    """Every seed resource names explicit content pages (at most 25), a level
    and a type, and its prerequisites are other manifest ids."""
    from qa_agent.library.ingest import MAX_CONTENT_URLS, RESOURCE_TYPES

    manifest_path = Path(__file__).resolve().parents[2] / "library" / "manifest.yaml"
    resources = load_manifest(manifest_path)
    ids = {r["id"] for r in resources}
    for r in resources:
        assert r["type"] in RESOURCE_TYPES
        assert 1 <= r["level"] <= 5
        assert set(r["prerequisites"]) <= ids - {r["id"]}
        assert 1 <= len(r["content_urls"]) <= MAX_CONTENT_URLS, r["id"]
        assert all(u.startswith(("http://", "https://")) for u in r["content_urls"])


# ---------------------------------------------------------------------------
# PDF extraction fallback (no network)
# ---------------------------------------------------------------------------

def test_extract_text_reads_pdf_without_xref_through_fallback():
    """A PDF that pypdf rejects (no xref/startxref) still yields the text of
    its Tj/TJ operators, also from a Flate-compressed stream."""
    import zlib

    from qa_agent.library.ingest import FetchResult, extract_text

    plain = (b"%PDF-1.4\n4 0 obj << /Length 60 >> stream\n"
             b"BT /F1 12 Tf 72 712 Td (Gradient descent \\(GD\\)) Tj ET\n"
             b"endstream endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n")
    text = extract_text(FetchResult(content=plain, content_type="application/pdf", status=200), "https://x/a.pdf")
    assert text == "Gradient descent (GD)"

    body = zlib.compress(b"BT [(Back)-120(propagation)] TJ ET")
    packed = b"%PDF-1.4\n4 0 obj << /Filter /FlateDecode >> stream\n" + body + b"\nendstream endobj\n%%EOF\n"
    assert extract_text(FetchResult(content=packed, content_type="application/pdf", status=200),
                        "https://x/b.pdf") == "Backpropagation"


def test_extract_text_unreadable_pdf_is_empty():
    from qa_agent.library.ingest import FetchResult, extract_text

    junk = FetchResult(content=b"%PDF-1.4 garbage", content_type="application/pdf", status=200)
    assert extract_text(junk, "https://x/c.pdf") == ""


# ---------------------------------------------------------------------------
# Licence names written out in full on the licence page (no network)
# ---------------------------------------------------------------------------

def test_licence_mentioned_matches_spelled_out_software_licences():
    """A short licence name ("Apache 2.0", "GPL 3.0", "MIT") is confirmed by
    the long form a LICENSE page uses, and a different licence is not."""
    from qa_agent.library.ingest import licence_mentioned

    apache_page = "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/"
    gpl_page = "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007"
    assert licence_mentioned("Apache 2.0", apache_page)
    assert not licence_mentioned("Apache 2.0", gpl_page)
    assert licence_mentioned("GPL 3.0", gpl_page)
    assert not licence_mentioned("GPL 3.0", apache_page)
    assert licence_mentioned("MIT", "The MIT License\nPermission is hereby granted")
    assert not licence_mentioned("Apache 2.0", "Apache License, Version 1.1")
    # A free-text licence description is never confirmed by scattered words.
    assert not licence_mentioned("Free distribution by author", "free shipping by the author of the post")


# ---------------------------------------------------------------------------
# Findings of the live ingest run (2026-12-03), pinned offline
# ---------------------------------------------------------------------------

class _PageFetcher:
    """url -> (body, content_type); anything else is a 404. Records calls."""

    def __init__(self, pages: dict):
        self.pages = pages
        self.calls: list[str] = []

    def __call__(self, url: str):
        from qa_agent.library.ingest import FetchResult

        self.calls.append(url)
        if url not in self.pages:
            return FetchResult(status=404, error="HTTP 404")
        body, content_type = self.pages[url]
        return FetchResult(text=body, content=body.encode(), content_type=content_type, status=200)


_TAKEDOWN = "<html><body><h1>Neural Networks and Deep Learning</h1><p>This book has been taken down. " \
            "A note from the author is here.</p></body></html>"
_LONG_PAGE = "<html><body><p>" + "Dropout zeroes a random subset of activations during training. " * 20 + "</p></body></html>"


def _resource(**overrides) -> dict:
    base = {
        "id": "nn-book", "name": "NN Book", "url": "https://example.org/book/", "type": "book",
        "topic": "deep_learning", "licence": "CC BY-NC 3.0", "licence_url": None, "description": "",
        "level": 3, "prerequisites": [], "content_urls": ["https://example.org/book/chap1.html"],
    }
    base.update(overrides)
    return base


def test_ingest_short_page_is_not_content_and_marks_failed(store, index):
    """A stub or takedown page (a sentence or two) gives no chunks: the
    resource is failed with a note, and a later run with real pages ingests it."""
    from qa_agent.library.ingest import MIN_PAGE_CHARS, ingest_resource

    assert len("This book has been taken down. A note from the author is here.") < MIN_PAGE_CHARS
    fetcher = _PageFetcher({"https://example.org/book/chap1.html": (_TAKEDOWN, "text/html")})
    assert ingest_resource(_resource(), store, index, fetcher=fetcher) == 0
    row = store.get_resource("nn-book")
    assert row["status"] == "failed" and row["chunk_count"] == 0
    assert "too short" in row["status_note"]
    assert store.count_chunks("nn-book") == 0

    fetcher = _PageFetcher({"https://example.org/book/chap1.html": (_LONG_PAGE, "text/html")})
    assert ingest_resource(_resource(), store, index, fetcher=fetcher) > 0
    assert store.get_resource("nn-book")["status"] == "ingested"


def test_extract_text_reads_notebook_cells():
    """A Jupyter notebook yields its markdown and code text, not its JSON."""
    import json

    from qa_agent.library.ingest import FetchResult, extract_text

    nb = {"cells": [
        {"cell_type": "markdown", "source": ["# Lab 1\n", "A **tensor** is a multi-dimensional array.<img src='x.png'>"]},
        {"cell_type": "code", "source": "import torch\nx = torch.ones(2)", "outputs": [{"text": "SECRET OUTPUT"}]},
        {"cell_type": "raw", "source": "ignored raw cell"},
    ], "metadata": {}, "nbformat": 4}
    body = json.dumps(nb)
    for content_type in ("application/json", "text/plain; charset=utf-8"):
        text = extract_text(FetchResult(text=body, content=body.encode(), content_type=content_type, status=200),
                            "https://raw.githubusercontent.com/o/r/main/lab1/Part1.ipynb")
        assert "A **tensor** is a multi-dimensional array." in text
        assert "x = torch.ones(2)" in text
        assert "SECRET OUTPUT" not in text and "cell_type" not in text and "<img" not in text
    broken = FetchResult(text="{not json", content=b"{not json", content_type="text/plain", status=200)
    assert extract_text(broken, "https://x/y.ipynb") == ""


def test_licence_mentioned_matches_spelled_out_creative_commons():
    """A CC code is confirmed by the spelled-out licence title on the page,
    and never by a different CC licence that merely contains it."""
    from qa_agent.library.ingest import licence_mentioned

    nd3 = "Creative Commons Legal Code\n\nAttribution-NonCommercial-NoDerivs 3.0 Unported\n"
    assert licence_mentioned("CC BY-NC-ND 3.0", nd3)
    assert not licence_mentioned("CC BY-NC 3.0", nd3)
    assert not licence_mentioned("CC BY-NC-SA 4.0", nd3)
    assert licence_mentioned("CC BY-NC 3.0", "licensed under a Creative Commons Attribution-NonCommercial 3.0 Unported License")
    assert licence_mentioned("CC BY-NC-ND 4.0", "Attribution-NonCommercial-NoDerivatives 4.0 International")
    assert licence_mentioned("CC BY-SA 4.0", "Attribution-ShareAlike 4.0 International")
    assert not licence_mentioned("CC BY-SA 4.0", "Attribution-ShareAlike 3.0 Unported")
    # The short code inside a longer code is not a match either.
    assert not licence_mentioned("CC BY-NC 3.0", '<a href="https://creativecommons.org/licenses/by-nc-nd/3.0/">x</a>')


def test_recheck_licences_fetches_only_licence_pages(store, index, tmp_path):
    """recheck_licences confirms licences of resources already in the store
    without refetching their content, and keeps their status."""
    from qa_agent.library.ingest import ingest_resource, recheck_licences

    res = _resource(licence="CC BY-NC-ND 3.0", licence_url="https://example.org/LICENSE-TEXT")
    pages = {"https://example.org/book/chap1.html": (_LONG_PAGE, "text/html"),
             "https://example.org/LICENSE-TEXT": ("Some other licence", "text/plain")}
    ingest_resource(res, store, index, fetcher=_PageFetcher(pages))
    before = store.get_resource("nn-book")
    assert before["status"] == "ingested" and before["licence_confirmed"] == 0

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"resources": [res, _resource(id="not-in-store")]}))
    fetcher = _PageFetcher({"https://example.org/LICENSE-TEXT":
                            ("Attribution-NonCommercial-NoDerivs 3.0 Unported", "text/plain")})
    result = recheck_licences(manifest, store, fetcher=fetcher)
    assert result == {"nn-book": True}
    assert fetcher.calls == ["https://example.org/LICENSE-TEXT"]
    after = store.get_resource("nn-book")
    assert after["licence_confirmed"] == 1
    assert after["status"] == "ingested" and after["chunk_count"] == before["chunk_count"]
    assert after["status_note"].startswith("licence confirmed on https://example.org/LICENSE-TEXT")
    assert "NOT confirmed" not in after["status_note"]


def test_ingest_error_marks_resource_failed_and_retry_drops_leftover_chunks(store, index, tmp_path):
    """An exception mid-ingest (index down) leaves the resource "failed" with
    the error as note, not "pending"; the next run drops the half-written
    chunks before ingesting again, so nothing is stored twice."""
    from qa_agent.library.ingest import ingest_all

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"resources": [_resource()]}), encoding="utf-8")
    fetcher = _PageFetcher({"https://example.org/book/chap1.html": (_LONG_PAGE, "text/html")})

    class BrokenIndex:
        def add_passages(self, batch):
            raise RuntimeError("index unavailable")

        def delete_where(self, where):
            pass

    summary = ingest_all(manifest, store, BrokenIndex(), fetcher=fetcher)
    assert summary["status"]["nn-book"] == "error"
    row = store.get_resource("nn-book")
    assert row["status"] == "failed"
    assert "index unavailable" in row["status_note"]
    leftover = store.count_chunks("nn-book")
    assert leftover > 0, "the store rows were written before the index failed"

    summary = ingest_all(manifest, store, index, fetcher=fetcher)
    assert summary["status"]["nn-book"] == "ingested"
    row = store.get_resource("nn-book")
    assert row["status"] == "ingested"
    assert store.count_chunks("nn-book") == row["chunk_count"] == leftover
