"""Unit tests for OllamaModel and model provider resolution."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from qa_agent.models import (
    GeminiModel,
    GroqModel,
    MockModel,
    OllamaModel,
    get_draft_model,
    get_verify_model,
)


def test_ollama_model_defaults(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    model = OllamaModel()
    assert model.name() == "qwen2.5:7b"
    assert model._base_url == "http://localhost:11434"
    assert model._num_ctx == 16384


def test_ollama_model_normalizes_v1_url():
    model = OllamaModel(model_name="llama3.2:1b", base_url="http://localhost:11434/v1/", num_ctx=8192)
    assert model.name() == "llama3.2:1b"
    assert model._base_url == "http://localhost:11434"
    assert model._num_ctx == 8192


def test_ollama_model_generate_uses_native_chat_endpoint():
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "message": {"content": json.dumps({"search_terms": ["attention"]})},
        "prompt_eval_count": 12,
        "eval_count": 8,
    }
    mock_response.raise_for_status = MagicMock()

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response

    model = OllamaModel(model_name="qwen2.5:7b", num_ctx=16384)
    model._client = mock_client

    output = model.generate("Plan system prompt", "How does attention work?")
    assert json.loads(output) == {"search_terms": ["attention"]}
    mock_client.post.assert_called_once_with(
        "/api/chat",
        json={
            "model": "qwen2.5:7b",
            "messages": [
                {"role": "system", "content": "Plan system prompt"},
                {"role": "user", "content": "How does attention work?"},
            ],
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": 16384,
            },
        },
    )


def test_provider_resolution_defaults_to_cloud(monkeypatch):
    for var in (
        "QA_AGENT_MOCK_MODELS",
        "QA_AGENT_MODEL_PROVIDER",
        "QA_AGENT_DRAFT_PROVIDER",
        "QA_AGENT_VERIFY_PROVIDER",
        "QA_AGENT_USE_OLLAMA",
    ):
        monkeypatch.delenv(var, raising=False)

    assert isinstance(get_draft_model(), GeminiModel)
    assert isinstance(get_verify_model(), GroqModel)


def test_provider_resolution_mock_overrides_ollama(monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "1")
    monkeypatch.setenv("QA_AGENT_MODEL_PROVIDER", "ollama")

    assert isinstance(get_draft_model(), MockModel)
    assert isinstance(get_verify_model(), MockModel)


def test_provider_resolution_ollama_with_role_models(monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "0")
    monkeypatch.setenv("QA_AGENT_MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_DRAFT_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_VERIFY_MODEL", "llama3.2:1b")

    draft = get_draft_model()
    verify = get_verify_model()
    assert isinstance(draft, OllamaModel)
    assert isinstance(verify, OllamaModel)
    assert draft.name() == "qwen2.5:7b"
    assert verify.name() == "llama3.2:1b"


def test_provider_resolution_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "0")
    monkeypatch.setenv("QA_AGENT_MODEL_PROVIDER", "invalid-provider")

    with pytest.raises(ValueError, match="Unsupported model provider"):
        get_draft_model()
