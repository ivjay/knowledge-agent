"""Offline unit tests for the DeepEval evaluation runner."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from qa_agent.config import PROJECT_ROOT
from qa_agent.models import GeminiModel, GroqModel, MockModel, OllamaModel


def _load_deepeval_module():
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    spec = importlib.util.spec_from_file_location(
        "run_deepeval", PROJECT_ROOT / "evals" / "run_deepeval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_questions_filters_and_limits():
    mod = _load_deepeval_module()
    questions = mod.load_questions(types=["single_paper"], limit=3)
    assert len(questions) == 3
    assert all(q["type"] == "single_paper" for q in questions)


def test_build_agent_models():
    mod = _load_deepeval_module()

    draft_ol, verify_ol = mod.build_agent_models("ollama", "qwen2.5:7b", "http://localhost:11434")
    assert isinstance(draft_ol, OllamaModel)
    assert isinstance(verify_ol, OllamaModel)
    assert draft_ol.name() == "qwen2.5:7b"

    draft_cloud, verify_cloud = mod.build_agent_models("cloud", "qwen2.5:7b", "http://localhost:11434")
    assert isinstance(draft_cloud, GeminiModel)
    assert isinstance(verify_cloud, GroqModel)

    draft_mock, verify_mock = mod.build_agent_models("mock", "qwen2.5:7b", "http://localhost:11434")
    assert isinstance(draft_mock, MockModel)
    assert isinstance(verify_mock, MockModel)


def test_build_judge_model_ollama():
    mod = _load_deepeval_module()
    judge = mod.build_judge_model(
        judge_provider="ollama",
        ollama_model="qwen2.5:7b",
        ollama_url="http://localhost:11434/v1",
        gemini_model="gemini-2.5-flash",
    )
    assert judge.name == "qwen2.5:7b"
    assert judge.base_url == "http://localhost:11434"


def test_build_judge_model_gemini(monkeypatch):
    mod = _load_deepeval_module()
    monkeypatch.setenv("GOOGLE_AI_KEY", "test-key")
    judge = mod.build_judge_model(
        judge_provider="gemini",
        ollama_model="qwen2.5:7b",
        ollama_url="http://localhost:11434",
        gemini_model="gemini-2.5-flash",
    )
    assert judge.name == "gemini-2.5-flash"


def test_build_test_case_maps_passages_and_draft():
    mod = _load_deepeval_module()
    question_item = {"id": "q01", "question": "What is attention?", "type": "single_paper"}
    pipeline_result = {
        "draft": "Attention weights tokens [p1].",
        "passages": [
            {"id": "p1", "text": "Self-attention relates different positions."},
            {"id": "p2", "text": ""},
        ],
        "abstain": False,
        "verification_passed": True,
        "faithfulness": 1.0,
    }
    tc = mod.build_test_case(question_item, pipeline_result)
    assert tc.input == "What is attention?"
    assert tc.actual_output == "Attention weights tokens [p1]."
    assert tc.retrieval_context == ["Self-attention relates different positions."]
    assert tc.metadata["id"] == "q01"
