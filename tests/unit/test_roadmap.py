"""Roadmap: invented ids and URLs are dropped, prerequisites are ordered and
cycles broken, the fallback needs no model, a replay build for "gradient
descent" from the hand-trimmed cassettes, golden tool-call arguments,
next_step and progress. Offline (replay cassettes, MockModel)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from qa_agent.evidence import learning_store as ls
from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import MockModel, ModelUnavailableError
from qa_agent.nodes import quiz, roadmap
from qa_agent.prompts import PromptStore
from qa_agent.servers.learning import build_learning_server

TOPIC = "gradient descent"


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "roadmap.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "roadmap.db")
    yield ps
    ps.close()


def _seed_library(store):
    store.add_resource("calc", "Calculus notes", "https://example.org/calc", "course", "ai_ml", level=1,
                       status="ingested", description="Gradient descent from first principles")
    store.add_resource("gone", "Gone notes", "https://example.org/gone", "course", "ai_ml", level=1,
                       status="failed", description="gradient descent")
    store.add_book("Deep Learning", "Goodfellow", "https://example.org/rec", "recommended by Someone; gradient methods")


STRUCTURE = {
    "concepts": [
        {"id": "C1", "title": "Derivative", "extract": "Rate of change.", "url": "https://en.wikipedia.org/x",
         "source": "wikipedia", "ref": ""},
        {"id": "C2", "title": "Gradient", "extract": "Vector of partials.", "url": "javascript:alert(1)",
         "source": "wikipedia", "ref": ""},
        {"id": "C3", "title": "Loss function", "extract": "", "url": "", "source": "wikipedia", "ref": ""},
        {"id": "C4", "title": "Stochastic Gradient Optimization", "extract": "", "url": "https://openalex.org/T1",
         "source": "openalex", "ref": "T1"},
    ],
    "resources": [
        {"id": "R1", "kind": "library", "group": "Library", "title": "Calc", "url": "https://example.org/calc",
         "meta": {}},
        {"id": "R2", "kind": "paper", "group": "Papers", "title": "Adam", "url": "https://doi.org/10.1/adam",
         "meta": {"topic_id": "T1", "year": 2014, "cited_by_count": 9}},
        {"id": "R3", "kind": "wikibooks", "group": "Read", "title": "Book", "url": "ftp://bad", "meta": {}},
    ],
}


# ---------------------------------------------------------------------------
# check_roadmap and materialise
# ---------------------------------------------------------------------------


def test_invented_ids_and_urls_are_dropped():
    reply = {"milestones": [
        {"concept": "C1", "prerequisites": [], "resources": ["R1", "R9"]},
        {"concept": "C99", "prerequisites": [0], "resources": ["R1"]},          # invented concept
        {"concept": "C1", "prerequisites": [], "resources": ["R2"]},            # repeated concept
        {"concept": "C2", "prerequisites": [0], "resources": ["R77"]},          # no known resource
        {"concept": "C3", "prerequisites": [0], "resources": ["R2", "R3", "R2"],
         "url": "https://evil.example", "title": "Invented title"},
    ]}
    milestones, problems = roadmap.check_roadmap(reply, STRUCTURE)
    assert [m["concept"] for m in milestones] == ["C1", "C3"]
    assert milestones[1] == {"concept": "C3", "prerequisites": [0], "resources": ["R2", "R3"]}
    assert any("C99" in p for p in problems) and any("R9" in p for p in problems)
    steps = roadmap.materialise(milestones, STRUCTURE)
    assert [s["concept"] for s in steps] == ["Derivative", "Loss function"]
    assert steps[0]["description_url"] == "https://en.wikipedia.org/x"
    urls = [r["url"] for s in steps for r in s["resources"]]
    assert "https://evil.example" not in json.dumps(steps) and "Invented title" not in json.dumps(steps)
    assert urls == ["https://example.org/calc", "https://doi.org/10.1/adam", ""]  # ftp is never kept
    assert roadmap.materialise([{"concept": "C2", "prerequisites": [], "resources": ["R1"]}],
                               STRUCTURE)[0]["description_url"] == ""


def test_prerequisites_come_first_and_cycles_are_broken():
    reply = {"milestones": [
        {"concept": "C3", "prerequisites": [1], "resources": ["R1"]},   # needs the next one: reordered
        {"concept": "C1", "prerequisites": [], "resources": ["R1"]},
        {"concept": "C2", "prerequisites": [3], "resources": ["R2"]},   # C2 <-> C4 cycle
        {"concept": "C4", "prerequisites": [2], "resources": ["R2"]},
    ]}
    milestones, problems = roadmap.check_roadmap(reply, STRUCTURE)
    order = [m["concept"] for m in milestones]
    assert order.index("C1") < order.index("C3")
    for i, m in enumerate(milestones):
        assert all(p < i for p in m["prerequisites"])
    assert any("cycle" in p for p in problems)
    assert roadmap.check_roadmap({"nope": 1}, STRUCTURE) == ([], ["reply has no milestones list"])


def test_fallback_needs_no_model():
    milestones = roadmap.fallback_milestones(STRUCTURE)
    # the Wikipedia lead concepts first (foundations), then the OpenAlex topic
    assert milestones == [
        {"concept": "C1", "prerequisites": [], "resources": ["R1"]},
        {"concept": "C2", "prerequisites": [0], "resources": ["R1"]},
        {"concept": "C3", "prerequisites": [1], "resources": ["R1"]},
        {"concept": "C4", "prerequisites": [2], "resources": ["R1", "R2"]},
    ]


def test_fallback_keeps_only_openalex_topics_that_name_the_topic():
    structure = dict(STRUCTURE, topic="gradient descent", concepts=STRUCTURE["concepts"] + [
        {"id": "C5", "title": "Anxiety, Depression, Psychometrics", "extract": "", "url": "https://openalex.org/T9",
         "source": "openalex", "ref": "T9"}])
    concepts = [m["concept"] for m in roadmap.fallback_milestones(structure)]
    assert "C4" in concepts and "C5" not in concepts


# ---------------------------------------------------------------------------
# Replay build for "gradient descent"
# ---------------------------------------------------------------------------


def test_golden_tool_call_arguments(store):
    server = build_learning_server("replay")
    structure = roadmap.gather_structure(TOPIC, 2, server, store)
    assert structure["calls"] == [
        ["openalex_topics", {"query": TOPIC, "max_results": 5}],
        ["openalex_top_works", {"topic_ids": ["T11612"], "per_topic": 2}],
        ["wikipedia_outline", {"query": TOPIC, "max_links": 20}],
        ["search_wikimedia", {"project": "wikibooks", "query": TOPIC, "max_results": 3}],
        ["search_wikimedia", {"project": "wikiversity", "query": TOPIC, "max_results": 3}],
        ["search_open_library", {"query": TOPIC, "max_results": 5}],
    ]
    assert server.stats.misses == 0 and server.stats.hits == 6
    assert set(structure["sources"]) >= {"openalex_topics", "wikipedia_outline", "search_open_library"}


def test_replay_build_for_gradient_descent(store, prompt_store):
    _seed_library(store)
    built = roadmap.build_roadmap({"topic": TOPIC, "level": 2}, MockModel("mock-draft"),
                                  build_learning_server("replay"), store, prompt_store)
    assert built["status"] == "ready" and built["cached"] is False
    steps = built["steps"]
    assert 3 <= len(steps) <= roadmap.MAX_MILESTONES
    candidates = built["candidates"]
    known_urls = {c["url"] for c in candidates["concepts"]} | {r["url"] for r in candidates["resources"]}
    for i, step in enumerate(steps):
        assert step["resources"], "every step has a resource"
        assert all(p < i for p in step["prerequisites"])
        assert step["description_url"] in known_urls
        assert all(r["url"] in known_urls for r in step["resources"])
    titles = {r["title"] for r in candidates["resources"]}
    assert "Calculus notes" in titles and "Gone notes" not in titles  # failed resources are not offered
    kinds = {r["kind"] for r in candidates["resources"]}
    assert {"library", "wikipedia", "paper", "catalogue_book", "recommended_book"} <= kinds
    # the same topic, level and model is reused for seven days
    again = roadmap.build_roadmap({"topic": TOPIC, "level": 2}, MockModel("mock-draft"), None, store, prompt_store)
    assert again["cached"] is True and again["id"] == built["id"]


def test_model_failure_builds_the_fallback(store, prompt_store):
    class Down(MockModel):
        def generate(self, system, user):
            raise ModelUnavailableError([("claude", RuntimeError("budget"))])

    built = roadmap.build_roadmap({"topic": TOPIC, "level": 3, "refresh": True}, Down(),
                                  build_learning_server("replay"), store, prompt_store)
    assert built["status"] == "fallback" and built["model"] == ""
    concepts = [s["concept"] for s in built["steps"]]
    assert 4 <= len(concepts) <= 6, concepts
    assert concepts[-2:] == ["Gradient descent", "Stochastic Gradient Optimization Techniques"]
    assert all(s["resources"] for s in built["steps"])
    assert any("model unavailable" in p for p in built["problems"])


def test_fallback_for_attention_mechanism_stays_on_topic(store, prompt_store):
    """OpenAlex topic search also returns psychology clusters for
    "attention"; the fallback keeps only topics that name the subject."""
    built = roadmap.build_roadmap({"topic": "attention mechanism", "level": 3}, _Down(),
                                  build_learning_server("replay"), store, prompt_store)
    concepts = [s["concept"] for s in built["steps"]]
    assert built["status"] == "fallback" and len(concepts) >= 4
    assert "Attention (machine learning)" in concepts
    for off_topic in ("Anxiety, Depression, Psychometrics, Treatment, Cognitive Processes",
                      "Spatial Neglect and Hemispheric Dysfunction", "Neural and Behavioral Psychology Studies"):
        assert off_topic not in concepts


class _Down(MockModel):
    def generate(self, system, user):
        raise ModelUnavailableError([("claude-opus-5-5", RuntimeError("503 overloaded"))])


def test_a_fallback_roadmap_is_not_reused(store, prompt_store):
    """A transient model failure must not pin the model-free fallback for a
    week: the next build tries the model again."""
    first = roadmap.build_roadmap({"topic": TOPIC, "level": 3}, _Down(), build_learning_server("replay"), store,
                                  prompt_store)
    assert first["status"] == "fallback"
    second = roadmap.build_roadmap({"topic": TOPIC, "level": 3}, MockModel("mock-draft"),
                                   build_learning_server("replay"), store, prompt_store)
    assert second["cached"] is False and second["id"] != first["id"] and second["status"] == "ready"
    third = roadmap.build_roadmap({"topic": TOPIC, "level": 3}, MockModel("mock-draft"), None, store, prompt_store)
    assert third["cached"] is True and third["id"] == second["id"]


def test_an_empty_roadmap_is_not_reused(store, prompt_store, tmp_path):
    empty = build_learning_server("replay", cassette_dir=tmp_path / "none")
    first = roadmap.build_roadmap({"topic": "red-black tree", "level": 3}, MockModel(), empty, store, prompt_store)
    assert first["steps"] == []
    again = roadmap.build_roadmap({"topic": "red-black tree", "level": 3}, MockModel(), empty, store, prompt_store)
    assert again["cached"] is False


class _LiveStub:
    """A learning server in live mode whose every tool fails (no network)."""

    mode = "live"

    async def call_tool(self, name, arguments):
        raise RuntimeError("offline")


def test_a_roadmap_from_another_model_or_mode_is_not_reused(store, prompt_store):
    built = roadmap.build_roadmap({"topic": TOPIC, "level": 2}, MockModel("mock-draft"),
                                  build_learning_server("replay"), store, prompt_store)
    assert built["status"] == "ready"
    other_model = roadmap.build_roadmap({"topic": TOPIC, "level": 2}, MockModel("claude-opus-5-5"),
                                        build_learning_server("replay"), store, prompt_store)
    assert other_model["cached"] is False and other_model["id"] != built["id"]
    live = roadmap.build_roadmap({"topic": TOPIC, "level": 2}, MockModel("mock-draft"), _LiveStub(), store,
                                 prompt_store)
    assert live["cached"] is False  # a replay roadmap is never served as a live one
    assert roadmap.build_roadmap({"topic": TOPIC, "level": 2}, MockModel("mock-draft"),
                                 build_learning_server("replay"), store, prompt_store)["id"] == built["id"]


def test_daily_limit(store, prompt_store, monkeypatch):
    monkeypatch.setattr(roadmap, "ROADMAP_DAILY_LIMIT", 1)
    roadmap.build_roadmap({"topic": TOPIC, "level": 3}, None, build_learning_server("replay"), store, prompt_store)
    with pytest.raises(roadmap.RoadmapLimitReached):
        roadmap.build_roadmap({"topic": TOPIC, "level": 4}, None, build_learning_server("replay"), store,
                              prompt_store)


def test_failed_tool_is_recorded_and_skipped(store, prompt_store, tmp_path):
    empty = build_learning_server("replay", cassette_dir=tmp_path / "none")
    structure = roadmap.gather_structure(TOPIC, 3, empty, store)
    assert structure["sources"]["openalex_topics"].startswith("error: MissingCassetteError")
    assert "openalex_top_works" not in structure["sources"]  # depends on the topics result
    assert structure["concepts"] == []


# ---------------------------------------------------------------------------
# Progress and next step
# ---------------------------------------------------------------------------


def _three_steps(store):
    rid = ls.add_roadmap(store, profile_id="default", goal="GD", topic=TOPIC, level=2, status="ready", steps=[
        {"concept": "Derivative", "prerequisites": [], "resources": [{"id": "R1"}]},
        {"concept": "Gradient", "prerequisites": [0], "resources": [{"id": "R1"}]},
        {"concept": "Loss function", "prerequisites": [], "resources": [{"id": "R1"}]},
    ])
    return ls.get_roadmap(store, rid) | {"steps": ls.get_roadmap_steps(store, rid, "default")}


def test_next_step_and_progress(store):
    rm = _three_steps(store)
    progress = roadmap.roadmap_progress(store, "default", rm)
    assert progress["next"] == 0 and progress["done"] == 0  # ties: lowest mastery, then earliest
    # quiz mastery on "loss function" below the bar makes Derivative and Loss
    # function tie on eligibility; the lower mastery (Derivative, none) wins
    items = ls.add_quiz_items(store, [{"kind": "short", "question": f"q{i}", "answer": "x", "topic": "loss function"}
                                      for i in range(2)], run_id="r", topic="loss function")
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    ls.upsert_card(store, "default", items[0], box=3, due_at=ls.iso(now + timedelta(days=7)))
    ls.upsert_card(store, "default", items[1], box=1, due_at=ls.iso(now))
    progress = roadmap.roadmap_progress(store, "default", rm)
    assert progress["steps"][2]["mastery"] == pytest.approx(0.5) and progress["next"] == 0
    ls.set_step_status(store, "default", rm["steps"][0]["id"], "done")
    rm["steps"] = ls.get_roadmap_steps(store, rm["id"], "default")
    progress = roadmap.roadmap_progress(store, "default", rm)
    assert progress["next"] == 1  # Gradient (no mastery yet) before Loss function (0.5)
    assert progress["done"] == 1 and progress["average_mastery"] == pytest.approx(0.5)
    # a finished item marks a step done; mastery >= 0.8 does too
    store.add_finished_item("default", "quiz:Gradient")
    ls.upsert_card(store, "default", items[1], box=4, due_at=ls.iso(now))
    progress = roadmap.roadmap_progress(store, "default", rm)
    assert [s["done"] for s in progress["steps"]] == [True, True, True] and progress["next"] is None
    assert roadmap.next_step_title(store, "default", TOPIC) is None
    found = roadmap.find_step(store, "default", "gradient")
    assert found is not None and found[2] == 1 and found[1]["total"] == 3


def test_next_step_title_for_guidance(store):
    _three_steps(store)
    assert roadmap.next_step_title(store, "default", TOPIC) == "Derivative"
    assert roadmap.next_step_title(store, "other") is None
    assert quiz.weak_topics(store, "default") == []
