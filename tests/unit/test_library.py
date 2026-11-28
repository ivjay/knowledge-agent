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
    """If a resource already exists in the store, ingest_resource should skip it and return 0."""
    from qa_agent.library.ingest import ingest_resource

    # Pre-add the resource so it already exists
    store.add_resource(
        resource_id="existing-res",
        name="Already Ingested",
        url="https://example.com/existing",
        resource_type="book",
        topic="ai_ml",
        licence="CC BY 4.0",
    )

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

    chunk_count = ingest_resource(resource_dict, store, index)
    assert chunk_count == 0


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
