"""Tests for the FIXED EvidenceStore API added for the workbench pages:
run lifecycle fields (answer, cost), eval runs, controls, quiz
results, library status/levels, books, claim listing, metric history, and
the idempotent migrations on an old-schema database and on a copy of the
live data/qa_agent.db (never the file itself)."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from qa_agent.config import PROJECT_ROOT
from qa_agent.evidence.store import EvidenceStore, tokenize_query


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


# --- runs -------------------------------------------------------------------------

def test_create_run_records_origin_dataset_and_eval_run(store):
    rid = store.create_run("q", mode="replay", origin="eval", dataset_version="ds1", eval_run_id="e1")
    run = store.get_run(rid)
    assert run["origin"] == "eval"
    assert run["dataset_version"] == "ds1"
    assert run["eval_run_id"] == "e1"
    assert store.get_run(store.create_run("q2"))["origin"] == "manual"


def test_finish_run_sets_fields_and_keeps_them_on_none(store):
    rid = store.create_run("q")
    store.finish_run(rid, "answered", duration_s=1.5, tool_error_count=2, cost=0.0,
                     trace_id="t1", prompt_versions={"draft": 2}, draft_at="2026-01-01T00:00:00+00:00")
    run = store.get_run(rid)
    assert run["status"] == "answered"
    assert run["status_reason"] is None
    assert run["finished_at"]
    assert run["duration_s"] == 1.5
    assert run["tool_error_count"] == 2
    assert run["trace_id"] == "t1"
    assert json.loads(run["prompt_versions"]) == {"draft": 2}
    assert run["draft_at"] == "2026-01-01T00:00:00+00:00"

    store.finish_run(rid, "halted", reason="operator stop")
    run = store.get_run(rid)
    assert run["status"] == "halted"
    assert run["status_reason"] == "operator stop"
    assert run["trace_id"] == "t1" and run["duration_s"] == 1.5, "None keeps earlier values"


def test_list_runs_filters_and_list_eval_runs(store):
    a = store.create_run("q1", origin="eval", dataset_version="v1", eval_run_id="e1")
    b = store.create_run("q2", origin="eval", dataset_version="v1", eval_run_id="e1")
    c = store.create_run("q3", origin="eval", dataset_version="v2", eval_run_id="e2")
    d = store.create_run("q4")
    store.finish_run(a, "abstained")
    store.finish_run(b, "awaiting_approval")
    assert {r["id"] for r in store.list_runs(status="abstained")} == {a}
    assert {r["id"] for r in store.list_runs(eval_run_id="e1")} == {a, b}
    assert {r["id"] for r in store.list_runs(origin="manual")} == {d}
    assert len(store.list_runs(limit=2)) == 2
    eval_runs = store.list_eval_runs()
    assert {(e["eval_run_id"], e["run_count"], e["dataset_version"]) for e in eval_runs} == {("e1", 2, "v1"), ("e2", 1, "v2")}
    assert all(e["started_at"] for e in eval_runs)
    assert c in {r["id"] for r in store.list_runs(eval_run_id="e2")}


def test_controls_roundtrip_default_and_bools(store):
    assert store.get_control("kill_switch") is None
    assert store.get_control("kill_switch", "0") == "0"
    store.set_control("kill_switch", True)
    assert store.get_control("kill_switch") == "1"
    store.set_control("kill_switch", False)
    assert store.get_control("kill_switch") == "0"
    store.set_control("retrieve_top_k", 5)
    assert store.get_control("retrieve_top_k") == "5"
    store.set_control("publish_target", "dry_run")
    assert store.get_control("publish_target") == "dry_run"


# --- profile and quiz ---------------------------------------------------------------

def test_quiz_results_roundtrip(store):
    store.add_quiz_result("default", "attention", "What does attention weigh?", "tokens", True)
    store.add_quiz_result("default", "attention", "Q2", "wrong", False)
    rows = store.get_quiz_results("default")
    assert [r["correct"] for r in rows] == [1, 0]
    assert rows[0]["topic"] == "attention"
    assert store.get_quiz_results("nobody") == []


def test_add_finished_item_appends_once_and_creates_profile(store):
    store.add_finished_item("learner", "quiz:attention")
    store.add_finished_item("learner", "quiz:attention")
    store.add_finished_item("learner", "course:cs50")
    profile = store.get_profile("learner")
    assert json.loads(profile["finished_items"]) == ["quiz:attention", "course:cs50"]


def test_update_profile_accepts_lists(store):
    store.create_profile("p")
    store.update_profile("p", weak_topics=["gans"], finished_items=["a"])
    profile = store.get_profile("p")
    assert json.loads(profile["weak_topics"]) == ["gans"]
    assert json.loads(profile["finished_items"]) == ["a"]


# --- library -------------------------------------------------------------------------

def _seed_library(store):
    store.add_resource("dl", "Deep Learning Book", "https://example.com/dl", "book", "deep_learning",
                       licence="CC BY 4.0", level=3, prerequisites=["intro"], status="ingested")
    store.add_resource("intro", "Intro Course", "https://example.com/intro", "course", "software_development",
                       level=1)
    store.add_chunk("dl", "Gradient descent updates the weights along the negative gradient.",
                    sequence=0, level=3, type="book", licence="CC BY 4.0", url="https://example.com/dl/ch1")
    store.add_chunk("dl", "The gradient of the loss is computed by backpropagation.", sequence=1)
    store.add_chunk("intro", "Binary search halves the search interval each step.", sequence=0)
    store.add_chunk("intro", "A recipe for pasta needs water and salt.", sequence=1)


def test_tokenize_query_drops_stopwords_and_dedupes():
    assert tokenize_query("How does the gradient descent algorithm work?") == ["gradient", "descent", "algorithm"]
    assert tokenize_query("the the of") == []
    assert tokenize_query("AI vs ML") == ["ai", "vs", "ml"]


def test_search_chunks_matches_any_term_and_ranks_by_matches(store):
    _seed_library(store)
    rows = store.search_chunks("How does gradient descent work?")
    assert rows[0]["text"].startswith("Gradient descent updates")
    assert rows[0]["match_count"] == 2
    assert {r["text"][:8] for r in rows} == {"Gradient", "The grad"}
    assert rows[0]["resource_name"] == "Deep Learning Book"
    assert rows[0]["resource_type"] == "book"
    assert rows[0]["topic"] == "deep_learning"
    assert rows[0]["licence"] == "CC BY 4.0"
    assert rows[0]["resource_url"] == "https://example.com/dl"
    assert rows[0]["url"] == "https://example.com/dl/ch1"
    assert rows[0]["level"] == 3 and isinstance(rows[0]["level"], int)
    assert rows[1]["level"] == 3, "chunk level falls back to the resource level"
    assert "pasta" not in " ".join(r["text"] for r in rows)
    assert store.search_chunks("") == []
    assert store.search_chunks("the of") == []


def test_search_chunks_filters_topic_level_type(store):
    _seed_library(store)
    assert [r["resource_id"] for r in store.search_chunks("search gradient", topic="software_development")] == ["intro"]
    assert {r["resource_id"] for r in store.search_chunks("search gradient", level=3)} == {"dl"}
    assert {r["resource_id"] for r in store.search_chunks("search gradient", type="course")} == {"intro"}
    assert store.search_chunks("gradient", topic="hardware") == []


def test_resource_status_level_prerequisites_and_validation(store):
    _seed_library(store)
    dl = store.get_resource("dl")
    assert dl["status"] == "ingested"
    assert dl["level"] == 3
    assert json.loads(dl["prerequisites"]) == ["intro"]
    assert store.get_resource("intro")["status"] == "pending"
    store.update_resource_status("intro", "failed", note="no text from 1 url")
    intro = store.get_resource("intro")
    assert intro["status"] == "failed" and intro["status_note"] == "no text from 1 url"
    with pytest.raises(ValueError):
        store.update_resource_status("intro", "done")
    assert [r["id"] for r in store.list_resources(topic="deep_learning")] == ["dl"]
    assert len(store.list_resources()) == 2
    store.set_licence_confirmed("dl", True)
    assert store.get_resource("dl")["licence_confirmed"] == 1
    assert store.delete_resource_chunks("dl") == 2
    assert store.count_chunks("dl") == 0


def test_books(store):
    store.add_book("Zebra Book", "A. Author", "https://example.com/rec1", notes="n")
    store.add_book("Alpha Book", "B. Author", "https://example.com/rec2")
    assert [b["title"] for b in store.list_books()] == ["Alpha Book", "Zebra Book"]
    with pytest.raises(ValueError):
        store.add_book("No Link", "C", "")


# --- claims and eval ----------------------------------------------------------------

def test_list_claims_filters_by_verdict_newest_first(store):
    rid = store.create_run("why attention")
    store.add_claim(rid, "a", verdict="supported")
    store.add_claim(rid, "b", verdict="not_found")
    rows = store.list_claims()
    assert [r["text"] for r in rows] == ["b", "a"]
    assert rows[0]["question"] == "why attention"
    assert [r["text"] for r in store.list_claims(verdict="supported")] == ["a"]


def test_metric_history_and_eval_run_results(store):
    r1 = store.create_run("q1", origin="eval", dataset_version="v1", eval_run_id="e1")
    r2 = store.create_run("q2", origin="eval", dataset_version="v1", eval_run_id="e1")
    store.add_eval_result(r1, "q01", "answer_faithfulness", 0.5)
    store.add_eval_result(r2, "q02", "answer_faithfulness", 1.0)
    history = store.get_metric_history("answer_faithfulness")
    assert [h["value"] for h in history] == [0.5, 1.0]
    assert history[0]["eval_run_id"] == "e1" and history[0]["dataset_version"] == "v1"
    results = store.get_eval_run_results("e1")
    assert [(r["question_id"], r["value"]) for r in results] == [("q01", 0.5), ("q02", 1.0)]
    assert results[0]["question"] == "q1"
    with pytest.raises(ValueError):
        store.add_eval_result(r1, "q01", "x", None)


# --- migrations ----------------------------------------------------------------------

_OLD_SCHEMA = """\
CREATE TABLE runs (
    id TEXT PRIMARY KEY, question TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'dry_run',
    status TEXT NOT NULL DEFAULT 'pending', cost REAL NOT NULL DEFAULT 0.0, started_at TEXT NOT NULL
);
CREATE TABLE posts (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, text TEXT NOT NULL, target TEXT NOT NULL DEFAULT 'dry_run',
    state TEXT NOT NULL DEFAULT 'drafted', approver TEXT, published_at TEXT
);
CREATE TABLE library_resources (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, url TEXT NOT NULL, type TEXT NOT NULL, topic TEXT NOT NULL,
    licence TEXT NOT NULL DEFAULT '', licence_url TEXT, description TEXT NOT NULL DEFAULT '',
    chunk_count INTEGER NOT NULL DEFAULT 0, ingested_at TEXT
);
CREATE TABLE library_chunks (
    id TEXT PRIMARY KEY, resource_id TEXT NOT NULL, text TEXT NOT NULL, section TEXT NOT NULL DEFAULT '',
    sequence INTEGER NOT NULL DEFAULT 0, metadata_json TEXT NOT NULL DEFAULT '{}'
);
"""


def test_migration_from_old_schema_adds_columns_and_backfills_status(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(_OLD_SCHEMA)
    conn.execute("INSERT INTO runs (id, question, status, started_at) VALUES ('r1', 'old', 'verified', '2025-01-01T00:00:00+00:00')")
    conn.execute("INSERT INTO posts (id, run_id, text) VALUES ('p1', 'r1', 'old post')")
    conn.execute("INSERT INTO library_resources (id, name, url, type, topic, chunk_count) VALUES ('res', 'R', 'u', 'book', 't', 3)")
    conn.execute("INSERT INTO library_resources (id, name, url, type, topic, chunk_count) VALUES ('empty', 'E', 'u', 'book', 't', 0)")
    conn.execute("INSERT INTO library_chunks (id, resource_id, text) VALUES ('c1', 'res', 'gradient descent text')")
    conn.commit()
    conn.close()

    s = EvidenceStore(db_path=db)
    try:
        run_cols = {r[1] for r in s._conn.execute("PRAGMA table_info(runs)")}
        assert {"trace_id", "finished_at", "duration_s", "draft_at", "tool_error_count",
                "prompt_versions", "dataset_version", "eval_run_id", "origin"} <= run_cols
        post_cols = {r[1] for r in s._conn.execute("PRAGMA table_info(posts)")}
        assert {"original_text", "edited_at", "edited_by", "published_target", "remote_id"} <= post_cols
        assert s.get_run("r1")["origin"] == "manual"
        assert s.get_resource("res")["status"] == "ingested"
        assert s.get_resource("empty")["status"] == "pending"
        s.finish_run("r1", "halted", reason="x", duration_s=1.0)
        assert s.get_post("p1")["text"] == "old post" and s.get_post("p1")["original_text"] is None
        assert {"answer", "answer_passage_ids", "cost_usd"} <= run_cols
        assert s.search_chunks("gradient")[0]["id"] == "c1"
        assert s.get_control("kill_switch") is None
        s.update_resource_status("res", "failed", note="n")
    finally:
        s.close()

    # Second open: idempotent, and the backfill does not run again.
    s2 = EvidenceStore(db_path=db)
    try:
        assert s2.get_resource("res")["status"] == "failed"
        assert s2.get_run("r1")["status"] == "halted"
    finally:
        s2.close()


LIVE_DB = PROJECT_ROOT / "data" / "qa_agent.db"


@pytest.mark.skipif(not LIVE_DB.exists(), reason="no live database checked out")
def test_migration_on_a_copy_of_the_live_database(tmp_path):
    """Open the store on a copy of data/qa_agent.db (the real file is never
    touched) and check the migration leaves the data usable."""
    copy = tmp_path / "live_copy.db"
    src = sqlite3.connect(f"file:{LIVE_DB}?mode=ro", uri=True)
    dst = sqlite3.connect(str(copy))
    src.backup(dst)
    src.close()
    dst.close()

    before = sqlite3.connect(str(copy))
    counts = {t: before.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("runs", "passages", "claims", "posts", "library_resources", "library_chunks")}
    ingested_before = before.execute("SELECT COUNT(*) FROM library_resources WHERE chunk_count > 0").fetchone()[0]
    before.close()

    s = EvidenceStore(db_path=copy)
    try:
        assert len(s.list_runs(limit=10_000)) == counts["runs"]
        assert s.count_chunks() == counts["library_chunks"]
        resources = s.list_resources()
        assert len(resources) == counts["library_resources"]
        assert sum(1 for r in resources if r["status"] == "ingested") >= ingested_before
        assert all("origin" in r for r in s.list_runs(limit=5))
        assert s.get_control("kill_switch", "0") in ("0", "1")
        assert isinstance(s.get_posts("none"), list)
        assert isinstance(s.list_review_queue(include_eval=True), list)
        assert isinstance(s.list_answer_reviews(), list)
        assert isinstance(s.list_claims(), list)
        assert isinstance(s.list_eval_runs(), list)
    finally:
        s.close()
    EvidenceStore(db_path=copy).close()  # idempotent second open


# --- threads -------------------------------------------------------------------

def test_store_is_usable_from_another_thread(store):
    """Streamlit reruns a page on a new thread and the Test page keeps a
    StepRunner (holding the store) in session_state: a store opened on one
    thread must work on another."""
    import threading

    rid = store.create_run("q")
    errors: list[str] = []

    def worker():
        try:
            store.finish_run(rid, "halted", reason="from another thread")
            assert store.get_run(rid)["status"] == "halted"
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert errors == []
    assert store.get_run(rid)["status_reason"] == "from another thread"
