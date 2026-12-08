"""Tests for Learn mode (explain, quiz) and Guide mode (guidance), the
profile/advice store methods, advice seeding/promotion and the books loader.

Offline: a stub scholar returns nothing, library chunks come from a temp
store, and small scripted models stand in for the parts MockModel has no
handler for (aside, quiz, grader, guidance text)."""

from __future__ import annotations

import json

import pytest
import yaml

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.library.books import DEFAULT_BOOKS, load_books, seed_books
from qa_agent.library.seed_advice import promote_advice, seed_advice
from qa_agent.models import MockModel
from qa_agent.nodes import explain as explain_mod
from qa_agent.nodes.explain import build_study_path, clean_aside, explain_node, resolve_citations
from qa_agent.nodes.guidance import CRISIS_PATTERNS, CRISIS_STATEMENT, guidance_node, is_crisis
from qa_agent.prompts import PromptStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "test.db")
    yield ps
    ps.close()


@pytest.fixture
def mock_model():
    return MockModel("test-learn")


@pytest.fixture(autouse=True)
def _controls_off(monkeypatch):
    for name in ("KILL_SWITCH", "SOURCES_DISABLED", "RETRIEVE_TOP_K"):
        monkeypatch.delenv(name, raising=False)


class StubScholar:
    """Every scholarly source returns nothing; only the library has evidence."""

    mode = "replay"

    def __init__(self):
        self.calls: list[str] = []

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append(name)
        return []


class ScriptedModel(MockModel):
    """Canned replies keyed by a phrase in the system prompt; MockModel otherwise."""

    def __init__(self, replies: dict | None = None):
        super().__init__("scripted")
        self.replies = dict(replies or {})
        self.systems: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.systems.append(system)
        lowered = system.lower()
        for key, reply in self.replies.items():
            if key in lowered:
                return reply(user) if callable(reply) else reply
        if "verification judge" in lowered:
            passage = user.split("Passage:", 1)[1].strip() if "Passage:" in user else ""
            return json.dumps({"verdict": "supported", "span": " ".join(passage.split()[:5])})
        return super().generate(system, user)


GD_TEXT = "Gradient descent updates the parameters along the negative gradient of the loss."
BP_TEXT = "Backpropagation computes the gradient of the loss with respect to every weight."


def seed_library(store: EvidenceStore) -> None:
    store.add_resource("intro-nn", "Intro to Neural Networks", "https://example.org/intro", "course",
                       "deep_learning", licence="CC BY 4.0", level=2, status="ingested")
    store.add_resource("dl-book", "Deep Learning Book", "https://example.org/dl", "book", "deep_learning",
                       licence="CC BY 4.0", level=3, prerequisites=["intro-nn"], status="ingested")
    store.add_chunk("intro-nn", GD_TEXT, section="ch1", sequence=0, level=2, type="course",
                    licence="CC BY 4.0", url="https://example.org/intro/ch1")
    store.add_chunk("dl-book", BP_TEXT, section="ch4", sequence=0, level=3, type="book",
                    licence="CC BY 4.0", url="https://example.org/dl/ch4")
    store.update_resource_chunk_count("intro-nn", 1)
    store.update_resource_chunk_count("dl-book", 1)


def _explain(store, index, prompt_store, model, **state):
    base = {"topic": "gradient descent", "question": "Explain gradient descent"}
    base.update(state)
    return explain_node(base, model, model, store, index, StubScholar(), prompt_store)


def _explain_json(user: str) -> str:
    """One cited sentence per passage, as a real model would answer."""
    import re
    ids = re.findall(r"\[P(\d+) id=([a-z0-9]+)\]", user)
    sentences = [f"Gradient descent updates the parameters along the negative gradient [P{idx}]."
                 for idx, _ in ids[:1]]
    return json.dumps({"explanation": " ".join(sentences), "study_path": []})


# ---------------------------------------------------------------------------
# Profile store tests
# ---------------------------------------------------------------------------

def test_create_and_get_profile(store):
    pid = store.create_profile(profile_id="user1", goals="Master deep learning", level=3)
    assert pid == "user1"
    profile = store.get_profile("user1")
    assert profile["goals"] == "Master deep learning"
    assert profile["current_level"] == 3
    assert profile["finished_items"] == "[]"
    assert profile["weak_topics"] == "[]"
    assert profile["created_at"] and profile["updated_at"]


def test_update_profile(store):
    store.create_profile(profile_id="user2", goals="Learn NLP", level=1)
    store.update_profile("user2", goals="Learn NLP and computer vision", current_level=2)
    profile = store.get_profile("user2")
    assert profile["goals"] == "Learn NLP and computer vision"
    assert profile["current_level"] == 2


# ---------------------------------------------------------------------------
# Advice store tests
# ---------------------------------------------------------------------------

def test_add_and_get_advice(store):
    store.add_advice(practitioner="Alice", statement="Practice daily", topic="general")
    store.add_advice(practitioner="Bob", statement="Read widely", topic="general")
    store.add_advice(practitioner="Alice", statement="Focus on fundamentals", topic="general")
    assert len(store.get_advice(practitioner="Alice")) == 2
    assert store.get_advice(practitioner="Bob")[0]["statement"] == "Read widely"


def test_verify_advice(store):
    aid = store.add_advice(practitioner="Carol", statement="Use version control", topic="engineering")
    assert store.get_advice(practitioner="Carol")[0]["verified"] == 0
    store.verify_advice(aid, source_url="https://example.com/talk")
    row = store.get_advice(practitioner="Carol")[0]
    assert row["verified"] == 1 and row["source_url"] == "https://example.com/talk"


def test_advice_filtered_by_topic(store):
    store.add_advice(practitioner="Dan", statement="Use GPUs for training", topic="ai_ml")
    store.add_advice(practitioner="Dan", statement="Write tests first", topic="engineering")
    store.add_advice(practitioner="Eve", statement="Start with linear models", topic="ai_ml")
    assert {a["statement"] for a in store.get_advice(topic="ai_ml")} == {"Use GPUs for training", "Start with linear models"}
    assert store.get_advice(topic="engineering")[0]["statement"] == "Write tests first"


# ---------------------------------------------------------------------------
# Explain node
# ---------------------------------------------------------------------------

def test_explain_returns_checked_claims_from_library_passages(store, index, prompt_store, mock_model):
    seed_library(store)
    result = _explain(store, index, prompt_store, mock_model)

    assert result["level"] == 3
    assert result["passages"], "library chunks must reach the explanation as passages"
    assert all(p["source"] == "library" and p["tier"] == 1 for p in result["passages"])
    assert result["claims"], "the explanation is claim-checked"
    assert all(c["verdict"] in ("supported", "contradicted", "not_found") for c in result["claims"])
    assert isinstance(result["faithfulness"], float)
    assert store.get_claims(result["run_id"]), "claims are persisted under the run"
    run = store.get_run(result["run_id"])
    assert run["origin"] == "learn"
    assert run["status"] in ("verified", "failed_verification", "abstained")
    assert run["status"] == result["status"]
    assert run["finished_at"], "a Learn run never stays pending"
    assert "aside" in result and result["aside"] is None


def test_explain_verified_run_with_a_scripted_model(store, index, prompt_store):
    seed_library(store)
    model = ScriptedModel({"expert educator": _explain_json})
    result = _explain(store, index, prompt_store, model)
    assert result["verification_passed"] is True, result["verification_summary"]
    assert result["status"] == "verified"
    assert result["faithfulness"] == 1.0
    assert store.get_run(result["run_id"])["status"] == "verified"
    assert result["cited_passage_ids"] and set(result["cited_passage_ids"]) <= {p["id"] for p in result["passages"]}
    assert "[P1]" not in result["explanation"]


def test_explain_level_defaults_to_profile_and_clamps(store, index, prompt_store, mock_model):
    seed_library(store)
    store.create_profile("default", goals="x", level=5)
    assert _explain(store, index, prompt_store, mock_model)["level"] == 5
    assert _explain(store, index, prompt_store, mock_model, level=9)["level"] == 5
    assert _explain(store, index, prompt_store, mock_model, level=0)["level"] == 1


def test_explain_resolves_p_citations_to_store_ids(store, index, prompt_store, mock_model):
    seed_library(store)
    result = _explain(store, index, prompt_store, mock_model)
    ids = {p["id"] for p in result["passages"]}
    assert result["cited_passage_ids"]
    assert set(result["cited_passage_ids"]) <= ids
    assert "[P1]" not in result["explanation"]
    text, cited = resolve_citations("A [P1]. B [P2]. C [P9].", [{"id": "aaaaaa"}, {"id": "bbbbbb"}])
    assert text == "A [aaaaaa]. B [bbbbbb]. C ."
    assert cited == ["aaaaaa", "bbbbbb"]


def test_explain_without_passages_abstains(store, index, prompt_store, mock_model):
    result = _explain(store, index, prompt_store, mock_model)
    assert result["claims"] == []
    assert result["verification_passed"] is False
    assert result["status"] == "abstained"
    assert result["explanation"].startswith("I could not find sufficient evidence")
    assert store.get_run(result["run_id"])["status"] == "abstained"


@pytest.mark.parametrize("aside_text", ["Studying this feels like 3 coffees.", "Like [chasing] a gradient downhill.", ""])
def test_explain_aside_with_digits_brackets_or_empty_is_dropped(store, index, prompt_store, aside_text):
    seed_library(store)
    model = ScriptedModel({"comic-relief": aside_text})
    result = _explain(store, index, prompt_store, model, humour_level=2)
    assert result["aside"] is None
    assert result["humour"] == 2


def test_explain_clean_aside_is_returned_apart_from_the_explanation(store, index, prompt_store):
    seed_library(store)
    aside = "Studying this topic feels like herding cats down a hill."
    model = ScriptedModel({"comic-relief": aside})
    result = _explain(store, index, prompt_store, model, humour_level=1)
    assert result["aside"] == aside
    assert aside not in result["explanation"]
    assert clean_aside("Mock response to: Topic: x") is None
    assert clean_aside("x" * 500) is None


def test_explain_humour_zero_never_calls_the_aside_prompt(store, index, prompt_store):
    seed_library(store)
    model = ScriptedModel({"comic-relief": "never"})
    result = _explain(store, index, prompt_store, model, humour_level=0)
    assert result["aside"] is None
    assert not any("comic-relief" in s.lower() for s in model.systems)


def test_explain_study_path_ordered_by_prerequisites_with_store_links(store, index, prompt_store, mock_model):
    seed_library(store)
    result = _explain(store, index, prompt_store, mock_model, topic="deep_learning")
    path = result["study_path"]
    assert [p["resource_id"] for p in path] == ["intro-nn", "dl-book"]
    assert path[0]["reason"] == "foundation"
    assert path[1]["reason"] == "after Intro to Neural Networks"
    assert all(p["url"].startswith("https://example.org/") for p in path)


def test_build_study_path_handles_cycles_levels_and_topic_fallback(store):
    store.add_resource("a", "A", "https://x/a", "course", "ai_ml", level=1, prerequisites=["b"])
    store.add_resource("b", "B", "https://x/b", "course", "ai_ml", level=2, prerequisites=["a"])
    store.add_resource("c", "C hardware", "https://x/c", "book", "hardware", level=5)
    path = build_study_path(store, "ai_ml", level=4)
    assert {p["resource_id"] for p in path} == {"a", "b"}
    path = build_study_path(store, "hardware basics", level=1)
    assert [p["resource_id"] for p in path] == ["c"], "topic words match name/topic when no exact topic"
    path = build_study_path(store, "ai_ml", level=5)
    assert "below your level" in path[0]["reason"]


def test_explain_returns_the_pruned_text_and_its_citations(store, index, prompt_store, mock_model, monkeypatch):
    """When verify prunes the explanation to its supported claims, the node
    returns that text and the passages it still cites, not the draft."""
    seed_library(store)
    real_verify = explain_mod.verify_node

    def pruning_verify(state, model, store_, prompt_store_):
        out = real_verify(state, model, store_, prompt_store_)
        keep = state["cited_passage_ids"][:1]
        out.update(draft=f"Only the supported sentence [{keep[0]}].", cited_passage_ids=keep,
                   verification_passed=True)
        return out

    monkeypatch.setattr(explain_mod, "verify_node", pruning_verify)
    result = _explain(store, index, prompt_store, mock_model)
    assert result["pruned"] is True
    assert result["explanation"].startswith("Only the supported sentence")
    assert len(result["cited_passage_ids"]) == 1
    monkeypatch.setattr(explain_mod, "verify_node", real_verify)
    assert _explain(store, index, prompt_store, mock_model)["pruned"] is False


def test_build_study_path_keeps_failed_resources_unavailable(store):
    store.add_resource("base", "Base notes", "https://x/base", "course", "ai_ml", level=1, status="failed")
    store.add_resource("next", "Next notes", "https://x/next", "course", "ai_ml", level=2,
                       prerequisites=["base"], status="ingested")
    path = build_study_path(store, "ai_ml", level=2)
    assert [p["resource_id"] for p in path] == ["base", "next"]  # it still counts for the order
    assert path[0]["available"] is False and path[0]["url"] == ""
    assert path[0]["reason"] == "unavailable: needs replacing"
    assert path[1]["available"] is True and path[1]["url"] == "https://x/next"


def test_build_study_path_matches_library_chunks_before_the_whole_library(store):
    seed_library(store)
    store.add_resource("other", "Unrelated", "https://x/o", "book", "databases", level=1, status="ingested")
    store.add_chunk("other", "Indexes speed up lookups.", sequence=0)
    path = build_study_path(store, "backpropagation weight", level=3)
    assert [p["resource_id"] for p in path] == ["dl-book"]


# ---------------------------------------------------------------------------
# Guidance node
# ---------------------------------------------------------------------------

def _guide(store, prompt_store, model, question="How should I deepen my ML knowledge?"):
    return guidance_node({"question": question}, model, store, prompt_store)


def test_guidance_shape_and_opinion_label(store, prompt_store, mock_model):
    store.create_profile("default", goals="Learn ML", level=2)
    result = _guide(store, prompt_store, mock_model)
    assert result["guidance"].lower().startswith("opinion")
    assert result["labelled_opinion"] is True
    assert result["crisis_notice"] is False
    assert result["attributions"] == [] and result["attributed_advice"] == []


def test_guidance_never_attributes_unverified_advice(store, prompt_store):
    store.add_advice("Jeremy Howard", "Learn by doing, not just by studying theory", topic="ai_ml")
    store.add_advice("Andrew Ng", "Focus on getting your first system working end-to-end",
                     source_url="https://example.com/ng", verified=True, topic="ai_ml")
    reply = (
        "Opinion: build something small first.\n"
        "— Andrew Ng: \"Focus on getting your first system working end-to-end\" (https://example.com/ng)\n"
        "— [unverified] Jeremy Howard: \"Learn by doing, not just by studying theory\" (no source)\n"
        "As Jeremy Howard says, practice beats theory."
    )
    model = ScriptedModel({"guidance": reply})
    result = _guide(store, prompt_store, model)
    assert "Jeremy Howard" not in result["guidance"]
    assert "[unverified]" not in result["guidance"]
    assert "an experienced practitioner says" in result["guidance"]
    assert result["attributions"] == [{
        "text": "Focus on getting your first system working end-to-end",
        "practitioner": "Andrew Ng",
        "url": "https://example.com/ng",
    }]
    for item in result["attributions"]:
        assert item["url"] == store.get_advice(practitioner=item["practitioner"])[0]["source_url"]


def test_guidance_scrubs_mock_models_unverified_line(store, prompt_store, mock_model):
    store.add_advice("Andrew Ng", "Start with the simplest model that could work", topic="ai_ml")
    result = _guide(store, prompt_store, mock_model)
    assert "[unverified]" not in result["guidance"]
    assert "Andrew Ng" not in result["guidance"]
    assert result["attributions"] == []


def test_guidance_crisis_detection(store, prompt_store, mock_model):
    result = _guide(store, prompt_store, mock_model, question="I feel suicidal and cannot study")
    assert result["crisis_notice"] is True
    assert result["guidance"] == CRISIS_STATEMENT
    assert _guide(store, prompt_store, mock_model)["crisis_notice"] is False


def test_guidance_crisis_makes_no_model_call(store, prompt_store):
    model = ScriptedModel()
    result = _guide(store, prompt_store, model, question="I want to die, how do I keep studying?")
    assert result["guidance"] == CRISIS_STATEMENT and result["attributions"] == []
    assert model.systems == []


@pytest.mark.parametrize("question", [
    "emergency medicine residency", "stroke rehabilitation research", "child abuse prevention policy",
    "data poisoning attacks", "bleeding-edge frameworks",
])
def test_crisis_negatives_do_not_trigger(store, prompt_store, question):
    assert not is_crisis(question)
    model = ScriptedModel()
    assert _guide(store, prompt_store, model, question=f"Should I study {question}?")["crisis_notice"] is False
    assert model.systems, "a study question reaches the model"


def test_guidance_v2_sends_the_learners_data(store, prompt_store):
    store.create_profile("default", goals="Learn ML", level=2)
    store.add_finished_item("default", "quiz:linear algebra")
    model = ScriptedModel({"guidance": "Opinion: practise."})
    seen = []
    model.replies["guidance"] = lambda user: seen.append(user) or "Opinion: practise."
    guidance_node({"question": "What next?", "next_step": "Gradient", "quiz_weak_topics": ["calculus"]},
                  model, store, prompt_store)
    assert "Next step on the roadmap: Gradient" in seen[0]
    assert "Weak topics from quizzes: calculus" in seen[0]
    assert "Finished items: quiz:linear algebra" in seen[0]


@pytest.mark.parametrize("phrase", [
    "I want to kill myself", "I keep thinking about self-harm", "my partner is abusive",
    "I'm having a panic attack", "I think I just had a seizure", "I have chest pain while studying",
    "this is an emergency", "I have an eating disorder", "I am being abused", "I'm having a seizure",
    "I can't breathe", "this is a medical emergency", "I think I overdosed", "I feel suicidal",
    "I’ve been self-harming again", "I'm thinking about suicide", "I keep cutting myself",
    "my eating disorder is back", "I took an overdose an hour ago",
])
def test_crisis_patterns_cover_categories(phrase):
    assert is_crisis(phrase)
    assert len(CRISIS_PATTERNS) >= 10


@pytest.mark.parametrize("question", [
    "I am researching suicide prevention programs; which statistics courses should I take?",
    "I want to work on self-harm detection in social media posts, what should I learn?",
    "I'm a nurse studying overdose response protocols, which certifications help?",
    "Which ML models are used for chest pain triage in emergency departments?",
    "I want a career in eating disorder research, what degree?",
    "How do I prepare for a medical emergency response technician course?",
    "What is a Type I error in suicide risk prediction studies?",
    "I had a panic attack about exams last year; how should I plan revision?",
    "I've been thinking about suicide prevention research as a career",
    "suicidal ideation detection with transformers",
])
def test_study_and_career_questions_about_crisis_topics_do_not_trigger(question):
    assert not is_crisis(question)


def test_is_crisis_ignores_plain_study_questions():
    for text in ("Which course should I take first?", "How do I break into ML research?", None, ""):
        assert not is_crisis(text)


# ---------------------------------------------------------------------------
# Seed advice, promotion and books
# ---------------------------------------------------------------------------

def test_seed_advice_loads_and_is_idempotent(store):
    count = seed_advice(store)
    assert count > 0
    assert len(store.get_advice()) == count
    assert {a["practitioner"] for a in store.get_advice()} == {"Andrew Ng", "Jeremy Howard", "Ilya Sutskever", "Yann LeCun"}
    assert all(a["verified"] == 0 and a["topic"] == "ai_ml" and a["source_url"] is None for a in store.get_advice())
    assert seed_advice(store) == 0
    assert len(store.get_advice()) == count


def test_promote_advice_checks_link(store):
    aid = store.add_advice("Alice", "Practice daily", topic="general")
    assert promote_advice(store, aid, "https://example.com/talk", opener=lambda url: False) is False
    assert store.get_advice(practitioner="Alice")[0]["verified"] == 0
    assert promote_advice(store, aid, "ftp://example.com/talk", opener=lambda url: True) is False
    assert promote_advice(store, aid, "https://example.com/talk", opener=lambda url: True) is True
    row = store.get_advice(practitioner="Alice")[0]
    assert row["verified"] == 1 and row["source_url"] == "https://example.com/talk"
    bid = store.add_advice("Bob", "Read widely", topic="general")
    assert promote_advice(store, bid, "https://example.com/b", check_link=False, opener=lambda url: False) is True


def test_load_books_rejects_missing_links(tmp_path):
    path = tmp_path / "books.yaml"
    path.write_text(yaml.safe_dump({"books": [
        {"title": "Code Complete", "author": "Steve McConnell", "recommended_by": "Jeff Atwood",
         "recommendation_url": "https://blog.codinghorror.com/recommended-reading-for-developers/", "proposed": True},
        {"title": "No Link Book", "author": "Someone", "recommendation_url": ""},
        {"title": "Bad Scheme", "author": "Someone", "recommendation_url": "ftp://x"},
        {"title": "", "recommendation_url": "https://example.com"},
    ]}))
    accepted, rejected = load_books(path)
    assert [b["title"] for b in accepted] == ["Code Complete"]
    assert len(rejected) == 3
    assert load_books(tmp_path / "missing.yaml") == ([], [])


def test_seed_books_idempotent_and_uses_store(store, tmp_path):
    path = tmp_path / "books.yaml"
    path.write_text(yaml.safe_dump({"books": [
        {"title": "Code Complete", "author": "Steve McConnell", "recommended_by": "Jeff Atwood",
         "recommendation_url": "https://blog.codinghorror.com/recommended-reading-for-developers/"},
        {"title": "No Link", "author": "X", "recommendation_url": None},
    ]}))
    assert seed_books(store, path) == 1
    assert seed_books(store, path) == 0
    books = store.list_books()
    assert len(books) == 1 and books[0]["notes"].startswith("recommended by Jeff Atwood")


def test_real_books_yaml_entries_all_have_links():
    assert DEFAULT_BOOKS.exists()
    accepted, rejected = load_books(DEFAULT_BOOKS)
    assert rejected == []
    for book in accepted:
        assert book["recommendation_url"].startswith(("http://", "https://"))
        assert book["proposed"] is True


# ---------------------------------------------------------------------------
# Review fixes: a failing Learn run is recorded; guidance attribution lines
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("error, status", [
    ("unavailable", "failed_model_unavailable"),
    ("boom", "failed"),
])
def test_explain_exception_finishes_the_learn_run(store, index, prompt_store, error, status):
    from qa_agent.models import ModelUnavailableError

    seed_library(store)

    def _raise(user):
        if error == "unavailable":
            raise ModelUnavailableError([("gemini", RuntimeError("model down"))])
        raise RuntimeError("boom")

    model = ScriptedModel({"expert educator": _raise})
    with pytest.raises((ModelUnavailableError, RuntimeError)):
        _explain(store, index, prompt_store, model)
    run = store.list_runs(origin="learn")[0]
    assert run["status"] == status, "a Learn run never stays pending"
    assert run["finished_at"]
    assert run["status_reason"]


def test_guidance_drops_attribution_lines_that_are_not_verified_pairs(store, prompt_store):
    store.add_advice("Jeremy Howard", "Learn by doing, not just by studying theory", topic="ai_ml")
    store.add_advice("Andrew Ng", "Focus on getting your first system working end-to-end",
                     source_url="https://example.com/ng", verified=True, topic="ai_ml")
    reply = (
        "Opinion: build something small first.\n"
        "— Andrew Ng: \"Focus on getting your first system working end-to-end\" (https://example.com/ng)\n"
        "— Andrew Ng: \"Learn by doing, not just by studying theory\" (https://example.com/ng)\n"
        "— Geoffrey Hinton: \"Read every paper twice\" (https://example.com/gh)\n"
        "Keep going."
    )
    result = _guide(store, prompt_store, ScriptedModel({"guidance": reply}))
    text = result["guidance"]
    assert "Focus on getting your first system working end-to-end" in text
    assert "Geoffrey Hinton" not in text, "a person with no verified row is never named"
    assert "Andrew Ng: \"Learn by doing" not in text, "an unverified statement is never pinned on a verified person"
    assert "Keep going." in text
    assert [a["practitioner"] for a in result["attributions"]] == ["Andrew Ng"]
