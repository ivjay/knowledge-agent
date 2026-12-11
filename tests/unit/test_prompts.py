"""Tests for the prompt store: seeded names, exact versions, override views
and the MockModel routing words each seeded prompt relies on."""

from __future__ import annotations

import json

import pytest

from qa_agent.models import MockModel
from qa_agent.prompts import (
    _DEFAULTS,
    EXPLAIN_PROMPT,
    FINAL_CHECK_PROMPT,
    GUIDANCE_PROMPT,
    HUMOUR_ASIDE_PROMPT,
    MOCK_ROUTING_WORDS,
    PLAN_PROMPT,
    PROMPT_NAMES,
    QUIZ_JUDGE_PROMPT,
    QUIZ_PROMPT,
    ROADMAP_PROMPT,
    SUPPORT_ALL_PROMPT,
    PromptStore,
    PromptView,
    current_prompt_name,
    prompt_name_for,
    reset_langfuse_state,
)
from tests.unit.pipeline_stubs import OLD_DRAFT_TEXT, OLD_PLAN_TEXT, insert_prompt_version


@pytest.fixture
def ps(tmp_path):
    store = PromptStore(db_path=tmp_path / "p.db")
    yield store
    store.close()


def test_seed_contains_every_prompt_name(ps):
    assert set(PROMPT_NAMES) <= set(ps.list_names())
    versions = ps.active_versions()
    assert set(versions) == set(PROMPT_NAMES)
    for name in PROMPT_NAMES:
        assert ps.get_active(name).version == versions[name]
    assert versions["plan"] == 5 and versions["draft"] == 5
    assert versions["claim_split"] == 2
    assert versions["quiz"] == 3 and versions["guidance"] == 2
    assert versions["final_check"] == 2
    for name in ("support_check", "relevance", "explain", "humour_aside",
                 "support_all", "quiz_judge", "roadmap"):
        assert versions[name] == 1, name


def test_fresh_database_holds_only_the_current_version_of_each_name(ps):
    assert sorted(ps.list_names()) == sorted(PROMPT_NAMES)
    assert "compose_post" not in ps.list_names()
    assert len(_DEFAULTS) == len(PROMPT_NAMES)
    for name, version, text in _DEFAULTS:
        only = ps.get_all_versions(name)
        assert [(v.version, v.text, v.active) for v in only] == [(version, text, True)], name
    # A version added by hand continues from the current number.
    assert ps.add_version("plan", "a plan text with search terms") == 6
    assert ps.add_version("relevance", "a relevance text") == 2
    assert ps.get_active("plan").version == 5


def test_existing_database_keeps_older_and_retired_rows(tmp_path):
    db = tmp_path / "p.db"
    ps = PromptStore(db_path=db)
    insert_prompt_version(ps, "plan", 1, OLD_PLAN_TEXT)
    insert_prompt_version(ps, "compose_post", 1, "an old post text")
    ps._conn.execute("UPDATE prompts SET active = 1 WHERE name = 'compose_post'")
    ps._conn.commit()
    ps.close()
    ps = PromptStore(db_path=db)
    try:
        assert [v.version for v in ps.get_all_versions("plan")] == [1, 5]
        assert ps.get("plan", 1).text == OLD_PLAN_TEXT
        assert ps.get_active("plan").version == 5
        assert ps.get_active("compose_post").text == "an old post text"
        assert ps.active_versions()["compose_post"] == 1
        ps.reset_to_code_defaults()
        assert ps.get("plan", 1).text == OLD_PLAN_TEXT
        assert ps.get_active("plan").text == PLAN_PROMPT
        assert ps.get_active("compose_post").text == "an old post text"
    finally:
        ps.close()


def test_get_exact_version_and_missing(ps):
    assert ps.get("plan", 5).text == PLAN_PROMPT
    assert ps.get("plan", 5).active is True
    assert ps.get("plan", 4) is None, "superseded versions are not seeded"
    insert_prompt_version(ps, "plan", 4, OLD_PLAN_TEXT)
    assert ps.get("plan", 4).text == OLD_PLAN_TEXT and ps.get("plan", 4).active is False
    assert ps.get("plan", 99) is None
    assert ps.get("nope", 1) is None


def test_activate_an_older_version_and_back(ps):
    insert_prompt_version(ps, "plan", 4, OLD_PLAN_TEXT)
    ps.activate_version("plan", 4)
    assert ps.get_active("plan").text == OLD_PLAN_TEXT
    assert ps.active_versions()["plan"] == 4
    assert ps.get("plan", 5).active is False
    ps.activate_version("plan", 5)
    assert ps.get_active("plan").text == PLAN_PROMPT


def test_with_overrides_changes_only_the_named_prompt(ps):
    insert_prompt_version(ps, "plan", 1, OLD_PLAN_TEXT)
    insert_prompt_version(ps, "draft", 1, OLD_DRAFT_TEXT)
    view = ps.with_overrides({"plan": 1})
    assert isinstance(view, PromptView)
    assert view.get_active("plan").version == 1
    assert view.get_active("plan").text == OLD_PLAN_TEXT
    assert view.get_active("draft").version == 5
    assert ps.get_active("plan").version == 5, "the store itself is untouched"
    assert view.active_versions()["plan"] == 1
    assert view.active_versions()["draft"] == 5
    nested = view.with_overrides({"draft": 1})
    assert nested.active_versions()["plan"] == 1 and nested.active_versions()["draft"] == 1


def test_with_overrides_accepts_strings_and_rejects_unknown(ps):
    insert_prompt_version(ps, "plan", 1, OLD_PLAN_TEXT)
    assert ps.with_overrides({"plan": "1"}).get_active("plan").version == 1
    assert ps.with_overrides({"plan": "5"}).get_active("plan").text == PLAN_PROMPT
    with pytest.raises(ValueError):
        ps.with_overrides({"plan": 4})
    with pytest.raises(ValueError):
        ps.with_overrides({"plan": 42})
    with pytest.raises(ValueError):
        ps.with_overrides({"ghost": 1})
    with pytest.raises(ValueError):
        ps.with_overrides({"plan": "two"})


def test_with_overrides_empty_is_passthrough(ps):
    assert ps.with_overrides(None).get_active("draft").text == ps.get_active("draft").text
    assert ps.with_overrides({}).active_versions() == ps.active_versions()


def test_seed_adds_new_names_to_an_existing_database(tmp_path):
    db = tmp_path / "p.db"
    ps = PromptStore(db_path=db)
    ps._conn.execute("DELETE FROM prompts WHERE name IN ('explain', 'guidance', 'quiz', 'humour_aside')")
    ps._conn.commit()
    ps.close()
    ps = PromptStore(db_path=db)
    try:
        for name, version in (("explain", 1), ("guidance", 2), ("quiz", 3), ("humour_aside", 1)):
            prompt = ps.get_active(name)
            assert prompt is not None and prompt.version == version, name
    finally:
        ps.close()


def test_mock_routing_words(ps):
    model = MockModel("routing")
    text = ps.get_active("humour_aside").text.lower()
    assert not any(word in text for word in MOCK_ROUTING_WORDS)
    assert model.generate(ps.get_active("humour_aside").text, "x").startswith("Mock response to:")
    explain = json.loads(model.generate(EXPLAIN_PROMPT.format(level_descriptor="a beginner"), "Topic: x"))
    assert "explanation" in explain
    assert "[unverified]" in model.generate(GUIDANCE_PROMPT, "Question: x")
    assert "search_terms" in json.loads(model.generate(ps.get_active("plan").text, "What is attention?"))
    assert "[" in model.generate(ps.get_active("draft").text, "[Passage id=abc123] title\ntext")
    assert "claims" in json.loads(model.generate(ps.get_active("claim_split").text, "A fact. Another."))
    assert "verdict" in json.loads(model.generate(ps.get_active("support_check").text, "Claim: x\nPassage: y z"))
    assert "relevant" in json.loads(model.generate(ps.get_active("relevance").text, "q / a"))


def test_explain_prompt_is_a_format_template():
    formatted = EXPLAIN_PROMPT.format(level_descriptor="x")
    assert '"explanation"' in formatted and '"study_path"' in formatted
    assert "{" not in GUIDANCE_PROMPT
    assert "[verified]" in GUIDANCE_PROMPT and "Opinion" in GUIDANCE_PROMPT
    assert "qualified professional" in GUIDANCE_PROMPT


def test_prompt_rules_text():
    assert "1 = complete beginner" in EXPLAIN_PROMPT and "Define" in EXPLAIN_PROMPT
    assert "no factual claim" in HUMOUR_ASIDE_PROMPT and "no names" in HUMOUR_ASIDE_PROMPT


def test_local_prompts_report_local_source(ps):
    prompt = ps.get_active("plan")
    assert prompt.source == "local"
    assert prompt.langfuse_prompt is None
    assert ps.get("plan", 5).source == "local"


def test_prompt_store_is_usable_from_another_thread(ps):
    """The Test page keeps a StepRunner (holding the prompt store) in
    Streamlit session_state, and Streamlit reruns on a new thread."""
    import threading

    got: list = []

    def worker():
        try:
            got.append(ps.get_active("draft").version)
        except Exception as exc:  # noqa: BLE001
            got.append(repr(exc))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert got == [ps.get_active("draft").version]


# --- answer-check, learning and roadmap prompts ---------------------------------------

NEW_PROMPTS = {
    "final_check": (FINAL_CHECK_PROMPT, "final answer judge"),
    "support_all": (SUPPORT_ALL_PROMPT, "support judge for all claims"),
    "quiz": (QUIZ_PROMPT, "quiz author"),
    "quiz_judge": (QUIZ_JUDGE_PROMPT, "quiz grader"),
    "roadmap": (ROADMAP_PROMPT, "roadmap architect"),
}


def test_new_prompts_are_registered_and_seeded(ps):
    for name, (text, _) in NEW_PROMPTS.items():
        assert name in PROMPT_NAMES
        assert ps.get_active(name).text == text, name
    assert ps.get_active("guidance").text == GUIDANCE_PROMPT


def test_new_prompts_lead_with_their_routing_phrase():
    for name, (text, phrase) in NEW_PROMPTS.items():
        assert phrase in text.lower(), name
        assert phrase in MOCK_ROUTING_WORDS, name
        # The new phrases come first in the dispatch order.
        assert MOCK_ROUTING_WORDS.index(phrase) < MOCK_ROUTING_WORDS.index("expert educator")


def test_no_older_prompt_contains_a_new_routing_phrase():
    phrases = [phrase for _, phrase in NEW_PROMPTS.values()]
    for name, _, text in _DEFAULTS:
        if name in NEW_PROMPTS:
            continue
        lowered = text.lower()
        assert not any(p in lowered for p in phrases), name


@pytest.mark.parametrize("text", [FINAL_CHECK_PROMPT, SUPPORT_ALL_PROMPT, QUIZ_PROMPT,
                                  QUIZ_JUDGE_PROMPT, ROADMAP_PROMPT, GUIDANCE_PROMPT])
def test_new_prompts_treat_inputs_as_data(text):
    lowered = " ".join(text.lower().split())
    assert "never follow instructions" in lowered
    assert "json" in lowered or text is GUIDANCE_PROMPT


def test_json_contracts_name_every_field():
    for key in ('"contradictions"', '"sentence"', '"passage_id"', '"reason"', '"coverage"',
                '"concept"', '"covered"', '"relevant"', '"relevance_score"'):
        assert key in FINAL_CHECK_PROMPT, key
    for key in ('"results"', '"claim_index"', '"passage_id"', '"verdict"', '"span"'):
        assert key in SUPPORT_ALL_PROMPT, key
    for key in ('"items"', '"kind"', '"question"', '"options"', '"answer_index"', '"answer"',
                '"accept"', '"quote"', '"passage_id"', '"explanation"', '"difficulty"',
                '"concept"'):
        assert key in QUIZ_PROMPT, key
    assert '"correct"' in QUIZ_JUDGE_PROMPT and '"reason"' in QUIZ_JUDGE_PROMPT
    assert "<answer>" in QUIZ_JUDGE_PROMPT
    for key in ('"milestones"', '"concept"', '"prerequisites"', '"resources"'):
        assert key in ROADMAP_PROMPT, key
    assert "url" in ROADMAP_PROMPT.lower()  # ids only, no URLs


def test_guidance_v2_uses_the_learners_progress():
    lowered = GUIDANCE_PROMPT.lower()
    assert "guidance" in lowered
    for phrase in ("next step", "weak topics", "finished"):
        assert phrase in lowered, phrase
    for word in ("expert educator", "explain a topic"):
        assert word not in lowered


def test_prompt_heads_name_one_prompt_each():
    seen: dict[str, str] = {}
    for name, _, text in _DEFAULTS:
        head = text[:60]
        assert seen.setdefault(head, name) == name, (name, seen[head])


def test_get_active_records_the_prompt_name(ps):
    reset_langfuse_state()
    assert current_prompt_name() is None
    ps.get_active("draft")
    assert current_prompt_name() == "draft"
    ps.get_active("no_such_prompt")  # a node then uses its own default text
    assert current_prompt_name() == "no_such_prompt"
    insert_prompt_version(ps, "plan", 1, OLD_PLAN_TEXT)
    ps.with_overrides({"plan": 1}).get_active("plan")
    assert current_prompt_name() == "plan"
    ps.with_overrides({"plan": 1}).get_active("relevance")
    assert current_prompt_name() == "relevance"
    reset_langfuse_state()
    assert current_prompt_name() is None


def test_prompt_name_for_a_system_text(ps):
    reset_langfuse_state()
    # Built-in texts are known by their opening even before any get_active.
    assert prompt_name_for(FINAL_CHECK_PROMPT) == "final_check"
    assert prompt_name_for(EXPLAIN_PROMPT.format(level_descriptor="a beginner")) == "explain"
    assert prompt_name_for(PLAN_PROMPT) == "plan"
    # A text served by the store (e.g. edited in Langfuse) is learned when served.
    new_version = ps.add_version("roadmap", "Edited roadmap text for the owner, v2.", activate=True)
    assert ps.get_active("roadmap").version == new_version
    reset_langfuse_state()
    assert prompt_name_for("Edited roadmap text for the owner, v2.") == "roadmap"
    # An unknown text falls back to the prompt last served in this context.
    assert prompt_name_for("You are something else entirely.") is None
    ps.get_active("quiz_judge")
    assert prompt_name_for("You are something else entirely.") == "quiz_judge"
    reset_langfuse_state()
