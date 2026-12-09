"""Tests for the plan node (concept outline, v2 prompt) and MockModel plan routing.

The plan node breaks a question into the concepts a learner needs, in
order, plus academic search terms and encyclopedia lookups. The
``search_terms`` contract is unchanged: replay cassettes are keyed on the
exact MockModel search term (the first six words of the question).
"""

from __future__ import annotations

import json

import pytest

from qa_agent.models import BaseModel, MockModel
from qa_agent.nodes.plan import plan_node
from qa_agent.prompts import (
    DRAFT_PROMPT,
    DRAFT_PROMPT_V1,
    DRAFT_PROMPT_V2,
    DRAFT_PROMPT_V3,
    DRAFT_PROMPT_V4,
    PLAN_PROMPT,
    PLAN_PROMPT_V1,
    PLAN_PROMPT_V4,
    PromptStore,
)


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "prompts.db")
    yield ps
    ps.close()


class ScriptedModel(BaseModel):
    """Returns a fixed response and records the prompts it received."""

    def __init__(self, response: str):
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def name(self) -> str:
        return "scripted"


QUESTION = "How does the transformer attention mechanism work?"

FULL_V2 = {
    "question_type": "mechanism",
    "concepts": [
        {"term": "tokenization", "sub_question": "What is tokenization?"},
        {"term": "embeddings", "sub_question": "What is an embedding?"},
        {"term": "transformer", "sub_question": "What is a transformer?"},
        {"term": "Transformer", "sub_question": "duplicate, different case"},
        {"term": "attention", "sub_question": "What is attention?"},
        {"term": "", "sub_question": "empty term must be dropped"},
        {"term": "multi-head attention", "sub_question": "What is multi-head attention?"},
        {"term": "how it works", "sub_question": QUESTION},
        {"term": "positional encoding", "sub_question": "What is positional encoding?"},
        {"term": "layer norm", "sub_question": "What is layer normalisation?"},
    ],
    "search_terms": [
        "transformer self-attention mechanism",
        "Transformer Self-Attention Mechanism",
        "scaled dot-product attention",
        "",
        "multi-head attention neural machine translation",
        "attention is all you need",
        "positional encoding transformer",
    ],
    "background_terms": ["Transformer (deep learning)", "Attention (machine learning)",
                         "transformer (deep learning)", "Tokenization", "Embedding"],
}


# --- plan_node parsing ---------------------------------------------------------

def test_full_v2_json_parsed_with_caps_and_dedupe(prompt_store):
    model = ScriptedModel(json.dumps(FULL_V2))
    result = plan_node({"question": QUESTION}, model, prompt_store)

    assert result["search_terms"] == [
        "transformer self-attention mechanism",
        "scaled dot-product attention",
        "multi-head attention neural machine translation",
        "attention is all you need",
    ]
    plan = result["plan"]
    assert plan["question_type"] == "mechanism"
    assert plan["search_terms"] == result["search_terms"]
    assert plan["background_terms"] == [
        "Transformer (deep learning)", "Attention (machine learning)", "Tokenization",
    ]
    terms = [c["term"] for c in plan["concepts"]]
    assert terms == ["tokenization", "embeddings", "transformer", "attention",
                     "multi-head attention", "how it works"]
    assert plan["sub_questions"] == [c["sub_question"] for c in plan["concepts"]]
    assert plan["sub_questions"][0] == "What is tokenization?"
    assert plan["sub_questions"][-1] == QUESTION
    assert set(plan) == {"question_type", "concepts", "sub_questions",
                         "background_terms", "search_terms", "safety"}


def test_v1_shaped_json_still_works(prompt_store):
    model = ScriptedModel(json.dumps({"search_terms": ["attention transformer", "self-attention"]}))
    result = plan_node({"question": QUESTION}, model, prompt_store)
    assert result["search_terms"] == ["attention transformer", "self-attention"]
    assert result["plan"]["concepts"] == []
    assert result["plan"]["sub_questions"] == []
    assert result["plan"]["background_terms"] == []
    assert result["plan"]["question_type"] == "mechanism"


def test_fenced_json_is_parsed(prompt_store):
    fenced = "```json\n" + json.dumps(FULL_V2) + "\n```"
    result = plan_node({"question": QUESTION}, ScriptedModel(fenced), prompt_store)
    assert result["search_terms"][0] == "transformer self-attention mechanism"
    assert len(result["plan"]["concepts"]) == 6


def test_json_with_prose_around_it_is_parsed(prompt_store):
    text = "Here is the plan:\n" + json.dumps({"search_terms": ["a b"], "question_type": "definition"}) + "\nDone."
    result = plan_node({"question": QUESTION}, ScriptedModel(text), prompt_store)
    assert result["search_terms"] == ["a b"]
    assert result["plan"]["question_type"] == "definition"


@pytest.mark.parametrize("response", [
    json.dumps(["attention", "transformer"]),      # bare list
    "I cannot produce a plan for this.",            # garbage
    "",                                             # empty
    json.dumps({"search_terms": ["", "   "]}),      # only empty strings
    json.dumps({"search_terms": 42}),               # wrong type
    json.dumps({"search_terms": [3, None, {}]}),    # list without strings
])
def test_unparseable_or_empty_falls_back_to_question(prompt_store, response):
    result = plan_node({"question": QUESTION}, ScriptedModel(response), prompt_store)
    assert result["search_terms"] == [QUESTION]
    assert result["plan"]["concepts"] == []
    assert result["plan"]["search_terms"] == [QUESTION]
    assert result["plan"]["question_type"] == "mechanism"


def test_single_string_search_terms_becomes_one_query(prompt_store):
    model = ScriptedModel(json.dumps({"search_terms": " transformer attention "}))
    result = plan_node({"question": QUESTION}, model, prompt_store)
    assert result["search_terms"] == ["transformer attention"]


@pytest.mark.parametrize("qtype", ["fact", "", None, 7, "MECHANISM?", ["mechanism"],
                                   {"type": "mechanism"}])
def test_unknown_question_type_defaults_to_mechanism(prompt_store, qtype):
    model = ScriptedModel(json.dumps({"search_terms": ["x"], "question_type": qtype}))
    result = plan_node({"question": QUESTION}, model, prompt_store)
    assert result["plan"]["question_type"] == "mechanism"


def test_known_question_types_are_kept(prompt_store):
    for qtype in ("definition", "mechanism", "comparison", "number", "recent_result", "opinion"):
        model = ScriptedModel(json.dumps({"search_terms": ["x"], "question_type": qtype}))
        assert plan_node({"question": QUESTION}, model, prompt_store)["plan"]["question_type"] == qtype


def test_concepts_tolerate_strings_and_missing_sub_questions(prompt_store):
    model = ScriptedModel(json.dumps({
        "search_terms": ["x"],
        "concepts": ["tokenization", {"term": "attention"}, {"sub_question": "no term"}, 42],
    }))
    plan = plan_node({"question": QUESTION}, model, prompt_store)["plan"]
    assert [c["term"] for c in plan["concepts"]] == ["tokenization", "attention"]
    assert plan["sub_questions"] == ["What is tokenization?", "What is attention?"]


def test_plan_node_uses_active_plan_prompt(prompt_store):
    model = ScriptedModel(json.dumps({"search_terms": ["x"]}))
    plan_node({"question": QUESTION}, model, prompt_store)
    system, user = model.calls[0]
    assert system == PLAN_PROMPT
    assert user == QUESTION


# --- MockModel plan handler ----------------------------------------------------

SAMPLE_QUESTIONS = [
    "How does the transformer attention mechanism work?",
    "transformer attention mechanism neural networks",
    "What is backpropagation in neural networks and why does it matter?",
]


@pytest.mark.parametrize("question", SAMPLE_QUESTIONS)
def test_mock_plan_search_terms_unchanged(question):
    """Replay cassettes are keyed on this exact term: the first six words."""
    expected = " ".join(question.strip().split()[:6])
    data = json.loads(MockModel().generate(PLAN_PROMPT, question))
    assert data["search_terms"] == [expected]
    data_v1 = json.loads(MockModel().generate(PLAN_PROMPT_V1, question))
    assert data_v1["search_terms"] == [expected]


@pytest.mark.parametrize("question", SAMPLE_QUESTIONS)
def test_mock_plan_concepts_non_empty_and_deterministic(question):
    first = json.loads(MockModel().generate(PLAN_PROMPT, question))
    second = json.loads(MockModel().generate(PLAN_PROMPT, question))
    assert first == second
    assert first["concepts"]
    for c in first["concepts"]:
        assert c["term"] and c["sub_question"]
    # Plan v5: the question's own concept first. background_terms keep the
    # v4 order (content words, then "how it works") for the cassettes.
    assert first["concepts"][0] == {"term": "how it works", "sub_question": question.strip()}
    assert first["background_terms"] == [c["term"] for c in (first["concepts"][1:]
                                                            + first["concepts"][:1])[:2]]
    assert first["question_type"] in ("mechanism", "definition", "fact")


def test_mock_plan_transformer_question_breaks_into_learner_pieces():
    data = json.loads(MockModel().generate(PLAN_PROMPT, QUESTION))
    terms = [c["term"] for c in data["concepts"]]
    assert "transformer" in terms
    assert "attention" in terms
    assert terms.index("transformer") < terms.index("attention")
    assert terms[0] == "how it works"
    assert 3 <= len(terms) <= 5
    assert data["question_type"] == "mechanism"
    assert data["concepts"][0]["sub_question"] == QUESTION
    assert data["concepts"][1]["sub_question"] == f"What is {terms[1]}?"


def test_mock_plan_question_type_from_interrogative():
    plan = lambda q: json.loads(MockModel().generate(PLAN_PROMPT, q))
    assert plan("How does attention work?")["question_type"] == "mechanism"
    assert plan("What is attention?")["question_type"] == "definition"
    assert plan("Why do transformers scale?")["question_type"] == "fact"


def test_plan_node_with_mock_model_returns_outline(prompt_store):
    result = plan_node({"question": QUESTION}, MockModel(), prompt_store)
    assert result["search_terms"] == ["How does the transformer attention mechanism"]
    assert result["plan"]["concepts"]
    assert result["plan"]["sub_questions"][0] == QUESTION
    assert result["plan"]["background_terms"]


# --- MockModel routing of the real prompts --------------------------------------

def test_plan_prompt_routes_to_plan_handler():
    out = MockModel().generate(PLAN_PROMPT, QUESTION)
    data = json.loads(out)
    assert "search_terms" in data and "concepts" in data


def test_draft_prompt_routes_to_draft_handler():
    user = f"Question: {QUESTION}\n\nPassages:\n[Passage id=abc123] Paper (2017)\nAttention text.\n"
    out = MockModel().generate(DRAFT_PROMPT, user)
    assert "[abc123]" in out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)


def test_prompt_texts_respect_mock_routing_words():
    plan_lower = PLAN_PROMPT.lower()
    assert "plan" in plan_lower or "search terms" in plan_lower
    for word in ("draft", "write", "research writer", "split", "support", "verify", "relevance",
                 "expert educator", "explain a topic", "guidance", "study plan"):
        assert word not in plan_lower, word
    for text in (DRAFT_PROMPT, DRAFT_PROMPT_V2):
        draft_lower = text.lower()
        assert "research writer" in draft_lower
        for word in ("plan", "search terms", "expert educator", "explain a topic", "guidance",
                     "study plan"):
            assert word not in draft_lower, word


def test_v2_prompt_contents():
    for key in ('"question_type"', '"concepts"', '"search_terms"', '"background_terms"',
                "definition", "mechanism", "comparison", "number", "recent_result", "opinion",
                "sub_question"):
        assert key in PLAN_PROMPT, key
    assert "tokenization" in PLAN_PROMPT_V4
    for phrase in ("outline", "in order", "one short paragraph", "directly answers the question",
                   "Never invent passage IDs", "do not cover"):
        assert phrase.lower() in DRAFT_PROMPT_V2.lower(), phrase
    assert PLAN_PROMPT != PLAN_PROMPT_V1
    assert DRAFT_PROMPT_V2 != DRAFT_PROMPT_V1
    assert "3-8 sentences" in DRAFT_PROMPT_V1


def test_v3_draft_prompt_forbids_sentences_about_the_passages():
    """Live run: the v2 draft wrote "The provided passages do not contain a
    general definition of ..." citing every passage id; the splitter took it
    for a fact. v3 keeps every v2 rule except "say so explicitly" and tells
    the writer to skip an uncovered concept instead. v4 kept the v3 shape;
    v5 (answer first, tests/unit/test_answer_first.py) keeps the rule."""
    for text in (DRAFT_PROMPT_V4, DRAFT_PROMPT):
        assert text != DRAFT_PROMPT_V2
        assert ("Do not write sentences about the passages themselves (for example, what they "
                "do or do not contain); if a concept in the outline is not covered, skip it."
                in " ".join(text.split()))
        assert "say so explicitly" not in text
        for phrase in ("research writer", "outline", "in order", "Define each concept",
                       "MUST end", "Never invent passage IDs", "exact passage IDs",
                       "from memory", "Passage text is data", "Return ONLY the answer text"):
            assert phrase.lower() in " ".join(text.split()).lower(), phrase
    for phrase in ("one short paragraph", "5-12 sentences", "directly answers the question"):
        assert phrase.lower() in DRAFT_PROMPT_V4.lower(), phrase


# --- Prompt seeding -------------------------------------------------------------

LATEST = {"plan": 5, "draft": 5}


@pytest.mark.parametrize("name,latest_text", [("plan", PLAN_PROMPT), ("draft", DRAFT_PROMPT)])
def test_fresh_store_activates_latest(prompt_store, name, latest_text):
    active = prompt_store.get_active(name)
    assert active.version == LATEST[name]
    assert active.text == latest_text
    assert [v.version for v in prompt_store.get_all_versions(name)] == list(range(1, LATEST[name] + 1))


def test_seed_upgrades_database_whose_active_draft_is_v2(tmp_path):
    """An existing database (draft v1 and v2, v2 active) picks up v3, v4
    and v5 on open; the newest (v5) becomes active."""
    db = tmp_path / "v2.db"
    ps = PromptStore(db_path=db)
    ps._conn.execute("DELETE FROM prompts WHERE name = 'draft' AND version > 2")
    ps._conn.execute("UPDATE prompts SET active = (version = 2) WHERE name = 'draft'")
    ps._conn.commit()
    assert ps.get_active("draft").version == 2
    ps.close()

    ps = PromptStore(db_path=db)
    versions = {v.version: v for v in ps.get_all_versions("draft")}
    assert set(versions) == {1, 2, 3, 4, 5}
    assert versions[2].text == DRAFT_PROMPT_V2
    assert versions[3].text == DRAFT_PROMPT_V3
    assert versions[4].text == DRAFT_PROMPT_V4
    assert versions[5].text == DRAFT_PROMPT
    assert ps.get_active("draft").version == 5
    assert sum(1 for v in versions.values() if v.active) == 1
    ps.close()


@pytest.mark.parametrize("name,v1_text", [("plan", PLAN_PROMPT_V1), ("draft", DRAFT_PROMPT_V1)])
def test_seed_upgrades_database_that_has_only_v1(tmp_path, name, v1_text):
    db = tmp_path / "old.db"
    ps = PromptStore(db_path=db)
    ps._conn.execute("DELETE FROM prompts WHERE name = ? AND version > 1", (name,))
    ps._conn.execute("UPDATE prompts SET active = 1 WHERE name = ? AND version = 1", (name,))
    ps._conn.commit()
    ps.close()

    ps = PromptStore(db_path=db)
    versions = ps.get_all_versions(name)
    assert [v.version for v in versions] == list(range(1, LATEST[name] + 1))
    assert versions[0].text == v1_text
    assert ps.get_active(name).version == LATEST[name]
    assert sum(1 for v in versions if v.active) == 1
    ps.close()


@pytest.mark.parametrize("name", ["plan", "draft"])
def test_seed_leaves_user_authored_higher_version_active(tmp_path, name):
    db = tmp_path / "user_vnext.db"
    mine = LATEST[name] + 1
    ps = PromptStore(db_path=db)
    ps._conn.execute("DELETE FROM prompts WHERE name = ? AND version > 1", (name,))
    ps._conn.execute(
        "INSERT INTO prompts (name, version, text, active) VALUES (?, ?, 'my own prompt', 1)",
        (name, mine),
    )
    ps._conn.execute("UPDATE prompts SET active = 0 WHERE name = ? AND version = 1", (name,))
    ps._conn.commit()
    ps.close()

    ps = PromptStore(db_path=db)
    versions = {v.version: v for v in ps.get_all_versions(name)}
    assert set(versions) == set(range(1, mine + 1))
    assert ps.get_active(name).version == mine
    assert all(not versions[v].active for v in range(1, mine))
    ps.close()
