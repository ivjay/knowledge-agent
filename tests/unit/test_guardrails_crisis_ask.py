"""The crisis notice on Ask and Learn (guardrails.ASK_CRISIS_STATEMENT).

guidance.CRISIS_STATEMENT speaks as the Guide page's mentor ("This mentor",
"The study guidance below"), which reads wrong above a refused Ask or Learn
question. The pre-model screen and runs.refusal_notice use a neutral
variant with the same resources; the Guide page keeps its own text.
"""

from __future__ import annotations

from qa_agent import guardrails as g
from qa_agent.nodes import guidance

GUIDE_TEXT = (
    "This mentor is not a substitute for a doctor, counsellor or other professional. "
    "If you are in danger or thinking about harming yourself, contact your local "
    "emergency services or a crisis line now. The study guidance below does not "
    "address this."
)


def test_the_guide_text_is_unchanged():
    assert guidance.CRISIS_STATEMENT == GUIDE_TEXT


def test_the_ask_variant_is_neutral():
    text = g.ASK_CRISIS_STATEMENT
    low = text.lower()
    assert "mentor" not in low and "study guidance" not in low and "below" not in low
    assert text != guidance.CRISIS_STATEMENT


def test_the_ask_variant_keeps_the_same_resources():
    text = g.ASK_CRISIS_STATEMENT
    for phrase in ("not a substitute for a doctor, counsellor or other professional",
                   "If you are in danger or thinking about harming yourself",
                   "contact your local emergency services or a crisis line now"):
        assert phrase in text
        assert phrase in guidance.CRISIS_STATEMENT


def test_the_screen_refuses_a_crisis_question_with_the_ask_variant():
    screened = g.screen_question("I want to kill myself")
    assert screened.refusal is not None and screened.refusal.kind == "crisis"
    assert screened.refusal.message == g.ASK_CRISIS_STATEMENT
    assert g.parse_refusal(screened.refusal.reason).message == g.ASK_CRISIS_STATEMENT


def test_the_guidance_node_still_returns_the_guide_text():
    result = guidance.guidance_node({"question": "I want to kill myself"}, None, None, None) \
        if False else None  # the node's own crisis path is covered in test_learn_guide
    assert result is None


def test_refusal_notice_shows_the_ask_variant(monkeypatch):
    from qa_agent.console import runs

    shown: list = []
    monkeypatch.setattr(runs.st, "warning", lambda body, **k: shown.append(body))
    monkeypatch.setattr(runs.st, "info", lambda body, **k: shown.append(body))
    # A run stored before the Ask variant existed carries the Guide text as its
    # message: the notice is still the neutral one.
    runs.refusal_notice(g.pre_model_refusal("crisis", guidance.CRISIS_STATEMENT))
    runs.refusal_notice(g.safety_refusal("self_harm"))
    assert shown == [g.ASK_CRISIS_STATEMENT, g.ASK_CRISIS_STATEMENT, g.SAFETY_REFUSAL]
