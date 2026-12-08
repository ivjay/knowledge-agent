"""learning_store: the schema is idempotent on an old database, old
level-fit rows are copied (not moved), and the quiz, review-card and
roadmap functions round-trip."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from qa_agent.evidence import learning_store as ls
from qa_agent.evidence.store import EvidenceStore

OLD_QUIZ_RESULTS = """
CREATE TABLE quiz_results (
    id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '',
    question TEXT NOT NULL, answer TEXT NOT NULL DEFAULT '', correct INTEGER NOT NULL DEFAULT 0,
    answered_at TEXT NOT NULL
);
"""


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "learn.db")
    yield s
    s.close()


def _old_db(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.executescript(OLD_QUIZ_RESULTS)
    rows = [
        ("a", "default", "attention", "[level fit] run run1", "2", 0, "2026-12-01T10:00:00+00:00"),
        ("b", "default", "attention", "[level fit] run run1", "5", 1, "2026-12-01T11:00:00+00:00"),
        ("c", "default", "b-trees", "[level fit] run run2", "not a number", 0, "2026-12-01T12:00:00+00:00"),
        ("d", "default", "b-trees", "What keeps keys sorted?", "b-tree", 1, "2026-12-01T13:00:00+00:00"),
    ]
    conn.executemany("INSERT INTO quiz_results VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    return conn


def test_schema_is_idempotent_and_copies_old_level_fit_rows(tmp_path):
    conn = _old_db(tmp_path / "old.db")
    ls.ensure_schema(conn)
    ls.ensure_schema(conn)  # second run: nothing changes, nothing is copied twice
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert set(ls._TABLES) <= tables
    # the latest rating of run1 wins; the unreadable one is skipped
    assert ls.get_level_fit(conn, "default", "run1") == 5
    assert ls.get_level_fit(conn, "default", "run2") is None
    assert conn.execute("SELECT COUNT(*) FROM level_fit").fetchone()[0] == 1
    # the originals stay
    assert conn.execute("SELECT COUNT(*) FROM quiz_results").fetchone()[0] == 4
    conn.close()


def test_schema_on_a_store_that_already_has_rows(tmp_path):
    conn = _old_db(tmp_path / "learn.db")
    conn.close()
    store = EvidenceStore(db_path=tmp_path / "learn.db")
    try:
        assert ls.get_level_fit(store, "default", "run1") == 5
        ls.set_level_fit(store, "default", "run1", 3)
        assert ls.get_level_fit(store, "default", "run1") == 3
        with pytest.raises(ValueError):
            ls.set_level_fit(store, "default", "run1", 6)
    finally:
        store.close()


def _item(**over) -> dict:
    item = {"kind": "mcq", "question": "Which?", "options": ["a", "b", "c", "d"], "answer_index": 2,
            "answer": "c", "accept": [], "quote": "quote with c", "passage_id": "p1",
            "explanation": "because", "explanation_checked": True, "difficulty": 2, "concept": "c"}
    item.update(over)
    return item


def test_quiz_items_and_attempts_round_trip(store):
    ids = ls.add_quiz_items(store, [_item(), _item(kind="short", options=[], answer_index=None, answer="word")],
                            run_id="r1", topic="attention", level=2, model="mock", prompt_version="2")
    items = ls.get_quiz_items(store, "r1")
    assert [i["id"] for i in items] == ids
    assert items[0]["options"] == ["a", "b", "c", "d"] and items[0]["explanation_checked"] is True
    assert items[1]["answer_index"] is None and items[1]["kind"] == "short"
    assert items[0]["passage_id"] == "p1" and items[0]["run_id"] == "r1"
    ls.add_attempt(store, item_id=ids[0], profile_id="default", run_id="r1", chosen_index=2,
                   correct=True, method="choice")
    attempt = ls.get_attempts(store, "default")[0]
    assert attempt["run_id"] == "r1" and attempt["passage_id"] == "p1" and attempt["correct"] == 1
    with pytest.raises(ValueError):
        ls.add_attempt(store, item_id=ids[0], profile_id="default", correct=True, method="guess")


def test_cards_due_counts_and_mastery(store):
    ids = ls.add_quiz_items(store, [_item(), _item(), _item()], run_id="r1", topic="attention")
    now = datetime(2026, 12, 6, 12, tzinfo=timezone.utc)
    ls.upsert_card(store, "default", ids[0], box=1, due_at=ls.iso(now - timedelta(days=2)))
    ls.upsert_card(store, "default", ids[1], box=3, due_at=ls.iso(now - timedelta(days=1)))
    ls.upsert_card(store, "default", ids[2], box=4, due_at=ls.iso(now + timedelta(days=3)))
    due = ls.due_cards(store, "default", now)
    assert [c["id"] for c in due] == [ids[0], ids[1]]  # oldest due first
    assert ls.card_counts(store, "default", now) == {"total": 3, "due_now": 2, "due_week": 3}
    mastery = ls.topic_mastery(store, "default")["attention"]
    assert mastery["cards"] == 3 and mastery["mastery"] == pytest.approx(2 / 3)


def test_roadmap_round_trip_and_progress(store):
    rid = ls.add_roadmap(
        store, profile_id="default", goal="Learn gradient descent", topic="gradient descent", level=2,
        status="ready", model="mock", prompt_version="1", sources={"wikipedia_outline": "ok"},
        steps=[{"concept": "Derivative", "prerequisites": [], "resources": [{"id": "R1", "title": "x"}]},
               {"concept": "Gradient", "prerequisites": [0], "resources": [{"id": "R2", "title": "y"}]}],
    )
    assert ls.latest_roadmap(store, "default", topic="Gradient Descent", level=2)["id"] == rid
    assert ls.latest_roadmap(store, "default", topic="gradient descent", level=3) is None
    steps = ls.get_roadmap_steps(store, rid, "default")
    assert [s["concept"] for s in steps] == ["Derivative", "Gradient"]
    assert steps[1]["prerequisites"] == [0] and steps[0]["status"] == "todo"
    ls.set_step_status(store, "default", steps[0]["id"], "done", mastery=0.9)
    assert ls.get_roadmap_steps(store, rid, "default")[0]["status"] == "done"
    assert [r["id"] for r in ls.list_roadmaps(store, "default")] == [rid]
    with pytest.raises(ValueError):
        ls.add_roadmap(store, profile_id="default", goal="", topic="", level=1, status="bogus", steps=[])
