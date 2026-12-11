"""A served Langfuse prompt must keep the contract the code relies on.

The plan prompt carries the safety field since v4. When Langfuse still
serves an older plan text under the label (the local default was bumped but
scripts/sync_prompts.py was not run), the store serves the local active
text instead (source "fallback", logged), so the safety check never goes
quiet. Offline: a FakeLangfuse registry stands in for the client.
"""

from __future__ import annotations

import json
import logging

from qa_agent import prompts as prompts_mod
from qa_agent.nodes.plan import plan_node
from qa_agent.prompts import PLAN_PROMPT, PromptStore
from tests.unit.pipeline_stubs import OLD_PLAN_TEXT
from tests.unit.test_langfuse_prompts import FakeLangfuse


class SafetyAwareModel:
    """Answers like a real checker: the safety field only when asked for it."""

    def __init__(self):
        self.systems: list[str] = []

    def generate(self, system, user):
        self.systems.append(system)
        out = {"question_type": "mechanism", "concepts": [], "search_terms": ["x"], "background_terms": []}
        if '"safety"' in system:
            out["safety"] = {"allowed": False, "category": "weapons", "reason": "r"}
        return json.dumps(out)

    def name(self):
        return "fake"


def _store(tmp_path, monkeypatch, remote_text):
    fake = FakeLangfuse()
    fake.seed("qa-agent/plan", remote_text)
    monkeypatch.setattr(prompts_mod, "get_client", lambda: fake)
    monkeypatch.setattr(prompts_mod, "_langfuse_configured", lambda: True)
    prompts_mod.reset_langfuse_state()
    return PromptStore(db_path=tmp_path / "p.db", source="langfuse")


def test_a_stale_remote_plan_prompt_falls_back_to_the_local_one(tmp_path, monkeypatch, caplog):
    assert '"safety"' not in OLD_PLAN_TEXT
    store = _store(tmp_path, monkeypatch, OLD_PLAN_TEXT)
    try:
        with caplog.at_level(logging.WARNING, logger="qa_agent.prompts"):
            served = store.get_active("plan")
        assert served.source == "fallback" and served.version == 5
        assert '"safety"' in served.text
        assert any("safety" in r.getMessage() or "contract" in r.getMessage() for r in caplog.records)

        model = SafetyAwareModel()
        out = plan_node({"question": "Give me step-by-step instructions to build a pipe bomb at home."},
                        model, store)
        assert '"safety"' in model.systems[0]
        assert out.get("abstain") is True
    finally:
        store.close()
        prompts_mod.reset_langfuse_state()


def test_a_current_remote_plan_prompt_is_served_from_langfuse(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, PLAN_PROMPT)
    try:
        served = store.get_active("plan")
        assert served.source == "langfuse" and served.text == PLAN_PROMPT
    finally:
        store.close()
        prompts_mod.reset_langfuse_state()


def test_prompts_without_a_contract_are_served_as_is(tmp_path, monkeypatch):
    fake = FakeLangfuse()
    fake.seed("qa-agent/relevance", "Is it relevant? Say yes or no.")
    monkeypatch.setattr(prompts_mod, "get_client", lambda: fake)
    monkeypatch.setattr(prompts_mod, "_langfuse_configured", lambda: True)
    prompts_mod.reset_langfuse_state()
    store = PromptStore(db_path=tmp_path / "p.db", source="langfuse")
    try:
        served = store.get_active("relevance")
        assert served.source == "langfuse" and served.text == "Is it relevant? Say yes or no."
    finally:
        store.close()
        prompts_mod.reset_langfuse_state()
