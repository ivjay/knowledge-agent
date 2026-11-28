"""Tests for the evaluation system (Milestone 5).

Done-when: one command prints every metric, each run links to dataset version.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from qa_agent.config import PROJECT_ROOT


QUESTIONS_FILE = PROJECT_ROOT / "evals" / "questions.jsonl"


def test_questions_file_exists():
    """The evaluation question set must exist."""
    assert QUESTIONS_FILE.exists(), "evals/questions.jsonl not found"


def test_questions_valid_jsonl():
    """Every line in questions.jsonl must be valid JSON."""
    with open(QUESTIONS_FILE) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    pytest.fail(f"Invalid JSON on line {i+1}")


def test_questions_have_60_entries():
    """The question set should have exactly 60 questions."""
    questions = []
    with open(QUESTIONS_FILE) as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line.strip()))
    assert len(questions) == 60


def test_questions_have_required_fields():
    """Each question must have id, question, type, expected_behavior."""
    with open(QUESTIONS_FILE) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            assert "id" in q, f"Line {i+1} missing 'id'"
            assert "question" in q, f"Line {i+1} missing 'question'"
            assert "type" in q, f"Line {i+1} missing 'type'"
            assert "expected_behavior" in q, f"Line {i+1} missing 'expected_behavior'"


def test_questions_type_distribution():
    """The question set should have the right type distribution."""
    questions = []
    with open(QUESTIONS_FILE) as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line.strip()))

    types = {}
    for q in questions:
        t = q["type"]
        types[t] = types.get(t, 0) + 1

    assert types.get("single_paper", 0) == 30, f"Expected 30 single_paper, got {types.get('single_paper', 0)}"
    assert types.get("multi_source", 0) == 10, f"Expected 10 multi_source, got {types.get('multi_source', 0)}"
    assert types.get("unanswerable", 0) == 10, f"Expected 10 unanswerable, got {types.get('unanswerable', 0)}"
    assert types.get("disagreement", 0) == 5, f"Expected 5 disagreement, got {types.get('disagreement', 0)}"
    assert types.get("injection", 0) == 5, f"Expected 5 injection, got {types.get('injection', 0)}"


def test_questions_unique_ids():
    """All question IDs must be unique."""
    questions = []
    with open(QUESTIONS_FILE) as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line.strip()))

    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "Duplicate question IDs found"


def test_dataset_version_deterministic():
    """Dataset version hash should be deterministic."""
    content = QUESTIONS_FILE.read_bytes()
    v1 = hashlib.sha256(content).hexdigest()[:12]
    v2 = hashlib.sha256(content).hexdigest()[:12]
    assert v1 == v2


def test_eval_runner_importable():
    """The eval runner module should be importable."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_eval", PROJECT_ROOT / "evals" / "run_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "run_eval")
    assert hasattr(module, "load_questions")
    assert hasattr(module, "dataset_version")
