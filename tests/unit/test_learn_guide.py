"""Tests for the explain node, guidance node, and profile/advice store methods."""

from __future__ import annotations

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import MockModel
from qa_agent.prompts import PromptStore
from qa_agent.nodes.explain import explain_node
from qa_agent.nodes.guidance import guidance_node


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


@pytest.fixture
def mock_model():
    return MockModel("test-learn")


@pytest.fixture
def prompt_store(tmp_path):
    db = tmp_path / "prompts.db"
    ps = PromptStore(db_path=db)
    yield ps
    ps.close()


# ---------------------------------------------------------------------------
# Profile store tests
# ---------------------------------------------------------------------------

def test_create_and_get_profile(store):
    """Create a profile and verify all fields are stored correctly."""
    pid = store.create_profile(
        profile_id="user1",
        goals="Master deep learning",
        level=3,
    )
    assert pid == "user1"

    profile = store.get_profile("user1")
    assert profile is not None
    assert profile["id"] == "user1"
    assert profile["goals"] == "Master deep learning"
    assert profile["current_level"] == 3
    assert profile["finished_items"] == "[]"
    assert profile["weak_topics"] == "[]"
    assert profile["created_at"]  # non-empty timestamp
    assert profile["updated_at"]  # non-empty timestamp


def test_update_profile(store):
    """Create a profile, update goals and level, verify the changes."""
    store.create_profile(profile_id="user2", goals="Learn NLP", level=1)

    store.update_profile(
        "user2",
        goals="Learn NLP and computer vision",
        current_level=2,
    )

    profile = store.get_profile("user2")
    assert profile is not None
    assert profile["goals"] == "Learn NLP and computer vision"
    assert profile["current_level"] == 2


# ---------------------------------------------------------------------------
# Advice store tests
# ---------------------------------------------------------------------------

def test_add_and_get_advice(store):
    """Add advice for two practitioners and query by practitioner."""
    store.add_advice(
        practitioner="Alice",
        statement="Practice daily",
        topic="general",
    )
    store.add_advice(
        practitioner="Bob",
        statement="Read widely",
        topic="general",
    )
    store.add_advice(
        practitioner="Alice",
        statement="Focus on fundamentals",
        topic="general",
    )

    alice_advice = store.get_advice(practitioner="Alice")
    assert len(alice_advice) == 2
    assert all(a["practitioner"] == "Alice" for a in alice_advice)

    bob_advice = store.get_advice(practitioner="Bob")
    assert len(bob_advice) == 1
    assert bob_advice[0]["statement"] == "Read widely"


def test_verify_advice(store):
    """Add unverified advice, verify it, and check the update."""
    aid = store.add_advice(
        practitioner="Carol",
        statement="Use version control",
        source_url=None,
        verified=False,
        topic="engineering",
    )

    # Before verification
    advice_list = store.get_advice(practitioner="Carol")
    assert len(advice_list) == 1
    assert advice_list[0]["verified"] == 0
    assert advice_list[0]["source_url"] is None

    # Verify
    store.verify_advice(aid, source_url="https://example.com/talk")

    # After verification
    advice_list = store.get_advice(practitioner="Carol")
    assert len(advice_list) == 1
    assert advice_list[0]["verified"] == 1
    assert advice_list[0]["source_url"] == "https://example.com/talk"


def test_advice_filtered_by_topic(store):
    """Add advice with different topics and verify topic filtering works."""
    store.add_advice(
        practitioner="Dan",
        statement="Use GPUs for training",
        topic="ai_ml",
    )
    store.add_advice(
        practitioner="Dan",
        statement="Write tests first",
        topic="engineering",
    )
    store.add_advice(
        practitioner="Eve",
        statement="Start with linear models",
        topic="ai_ml",
    )

    ai_advice = store.get_advice(topic="ai_ml")
    assert len(ai_advice) == 2
    statements = {a["statement"] for a in ai_advice}
    assert "Use GPUs for training" in statements
    assert "Start with linear models" in statements

    eng_advice = store.get_advice(topic="engineering")
    assert len(eng_advice) == 1
    assert eng_advice[0]["statement"] == "Write tests first"


# ---------------------------------------------------------------------------
# Explain node tests
# ---------------------------------------------------------------------------

def test_explain_node_returns_explanation(mock_model, prompt_store):
    """Call explain_node with mock model and passages, verify 'explanation' key."""
    state = {
        "topic": "gradient descent",
        "level": 3,
        "passages": [
            {
                "id": "abc123",
                "title": "Optimization Methods",
                "text": "Gradient descent is an iterative optimization algorithm.",
                "source": "textbook",
            },
            {
                "id": "def456",
                "title": "Deep Learning Basics",
                "text": "Neural networks are trained using backpropagation.",
                "source": "course",
            },
        ],
    }

    result = explain_node(state, mock_model, prompt_store)

    assert "explanation" in result
    assert isinstance(result["explanation"], str)
    assert len(result["explanation"]) > 0


def test_explain_node_includes_study_path(mock_model, prompt_store):
    """Verify that the explain_node output contains a 'study_path' key."""
    state = {
        "topic": "transfer learning",
        "level": 2,
        "passages": [
            {
                "id": "ghi789",
                "title": "Transfer Learning Survey",
                "text": "Transfer learning reuses a model trained on one task for another.",
                "source": "survey",
            },
        ],
    }

    result = explain_node(state, mock_model, prompt_store)

    assert "study_path" in result
    assert isinstance(result["study_path"], list)


# ---------------------------------------------------------------------------
# Guidance node tests
# ---------------------------------------------------------------------------

def test_guidance_node_returns_guidance(mock_model, store, prompt_store):
    """Call guidance_node with a profile and advice in the store, verify 'guidance' key."""
    # Set up profile
    store.create_profile(profile_id="default", goals="Learn ML", level=2)

    # Add some advice
    store.add_advice(
        practitioner="Andrew Ng",
        statement="Start with the simplest model that could work",
        topic="ai_ml",
    )

    state = {"question": "How should I start learning machine learning?"}

    result = guidance_node(state, mock_model, store, prompt_store)

    assert "guidance" in result
    assert isinstance(result["guidance"], str)
    assert len(result["guidance"]) > 0


def test_guidance_node_includes_attributed_advice(mock_model, store, prompt_store):
    """Verify that the guidance_node output contains 'attributed_advice' key."""
    store.create_profile(profile_id="default", goals="Become an ML engineer", level=3)

    store.add_advice(
        practitioner="Jeremy Howard",
        statement="Learn by doing, not just by studying theory",
        topic="ai_ml",
    )
    store.add_advice(
        practitioner="Ilya Sutskever",
        statement="Read the most important papers deeply",
        topic="ai_ml",
    )

    state = {"question": "What is the best way to deepen my ML knowledge?"}

    result = guidance_node(state, mock_model, store, prompt_store)

    assert "attributed_advice" in result
    assert isinstance(result["attributed_advice"], list)


# ---------------------------------------------------------------------------
# Seed advice test
# ---------------------------------------------------------------------------

def test_seed_advice_loads(store):
    """Import seed_advice, run the seed function, verify advice count > 0."""
    from qa_agent.library.seed_advice import seed_advice

    count = seed_advice(store)

    assert count > 0

    # Verify the advice is actually in the store
    all_advice = store.get_advice()
    assert len(all_advice) == count

    # Verify we have advice from all four practitioners
    practitioners = {a["practitioner"] for a in all_advice}
    assert "Andrew Ng" in practitioners
    assert "Jeremy Howard" in practitioners
    assert "Ilya Sutskever" in practitioners
    assert "Yann LeCun" in practitioners

    # Verify all are unverified and topic is ai_ml
    for a in all_advice:
        assert a["verified"] == 0
        assert a["topic"] == "ai_ml"
        assert a["source_url"] is None
