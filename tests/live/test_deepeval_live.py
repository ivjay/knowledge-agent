"""Live judge checks (free models only; never Claude). Marked ``live``:
deselected unless QA_AGENT_LIVE_TESTS=1 (tests/conftest.py). Each test makes
two or three free judge calls.

    QA_AGENT_LIVE_TESTS=1 uv run pytest tests/live -q
"""

from __future__ import annotations

import os

import pytest

from qa_agent.evals import judge_report as R
from qa_agent.evals import judges as J

pytestmark = pytest.mark.live

CASE = R.JudgeCase(
    run_id="live", question="What does the attention mechanism in a Transformer do?",
    answer="Attention lets each token weigh every other token when building its representation [aaaaaaaaaaaa].",
    retrieval_context=["[aaaaaaaaaaaa] Attention Is All You Need: attention lets each position attend to "
                       "all positions in the previous layer, weighing every token against every other."],
    context=[], writer_models=["claude-opus-5-5"], writer_families=["claude"],
)


@pytest.fixture(autouse=True)
def _never_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_PRIMARY", "0")


@pytest.mark.parametrize("key, env", [(J.GEMINI, "GOOGLE_AI_KEY"), (J.GROQ, "GROQ_API_KEY")])
def test_free_judge_scores_a_faithful_answer(key, env):
    if not (os.getenv(env) or "").strip():
        pytest.skip(f"{env} not set")
    spec = J.judge_spec(key, {"claude"})
    budget = J.JudgeBudget(max_calls={key: 4})
    judge = J.make_judge(spec, budget=budget, forbidden_families={"claude"})
    result = R.measure_one(R.build_metric(R.FAITHFULNESS, judge, include_reason=False), CASE)
    assert result["score"] is not None and result["score"] >= 0.5
    assert 1 <= budget.calls[key] <= 4
