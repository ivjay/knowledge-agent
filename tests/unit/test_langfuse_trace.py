"""Test that a trace can be sent to Langfuse.

This is the milestone 0 "done when" check: pytest runs and one test trace
appears in Langfuse and on the Observe page.

Skips if Langfuse is not configured (no keys in .env).
"""

import time

import pytest

from qa_agent.config import get_settings


@pytest.fixture
def langfuse_client():
    settings = get_settings()
    if not settings.langfuse.is_configured:
        pytest.skip("Langfuse not configured (set keys in .env)")
    from langfuse import Langfuse

    client = Langfuse(
        public_key=settings.langfuse.public_key,
        secret_key=settings.langfuse.secret_key,
        host=settings.langfuse.host,
    )
    yield client
    client.flush()


def test_create_trace(langfuse_client):
    """Create a sample trace and verify it was accepted."""
    # SDK v5: start_observation auto-creates a trace
    span = langfuse_client.start_observation(
        name="plan",
        as_type="span",
        input={"question": "What is backpropagation?"},
        metadata={"milestone": 0, "test": True},
    )
    trace_id = span.trace_id
    span.update(
        output={"search_terms": ["backpropagation algorithm", "gradient descent neural networks"]},
    )
    span.end()

    # Add a generation to simulate an LLM call
    generation = langfuse_client.start_observation(
        trace_context={"trace_id": trace_id},
        name="draft",
        as_type="generation",
        model="test-model",
        input=[{"role": "user", "content": "Draft an answer about backpropagation."}],
        usage_details={"input": 50, "output": 20},
    )
    generation.update(
        output="Backpropagation is an algorithm for training neural networks [1].",
    )
    generation.end()

    # Flush to ensure the trace is sent
    langfuse_client.flush()

    # Retry with backoff — cloud ingestion can take a few seconds
    observations = []
    for attempt in range(5):
        time.sleep(2 * (attempt + 1))
        result = langfuse_client.api.observations.get_many(trace_id=trace_id)
        if result.data and len(result.data) >= 2:
            observations = result.data
            break

    assert len(observations) >= 2, (
        f"Expected >= 2 observations for trace {trace_id}, got {len(observations)}"
    )
    obs_names = {obs.name for obs in observations}
    assert "plan" in obs_names
    assert "draft" in obs_names
