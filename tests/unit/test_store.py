"""Tests for the SQLite evidence store."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from qa_agent.evidence.store import EvidenceStore


@pytest.fixture
def store(tmp_path):
    """Create a fresh store in a temp directory."""
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


def test_create_and_get_run(store):
    run_id = store.create_run("What is backpropagation?")
    run = store.get_run(run_id)
    assert run is not None
    assert run["question"] == "What is backpropagation?"
    assert run["mode"] == "dry_run"
    assert run["status"] == "pending"


def test_update_run_status(store):
    run_id = store.create_run("test question")
    store.update_run_status(run_id, "completed")
    run = store.get_run(run_id)
    assert run["status"] == "completed"


def test_list_runs(store):
    store.create_run("q1")
    store.create_run("q2")
    runs = store.list_runs()
    assert len(runs) == 2


def test_add_and_get_passage(store):
    run_id = store.create_run("test")
    pid = store.add_passage(
        run_id=run_id,
        source="openalex",
        tier=1,
        title="Attention Is All You Need",
        text="We propose a new architecture...",
        doi="10.5555/3295222.3295349",
        year=2017,
    )
    passages = store.get_passages(run_id)
    assert len(passages) == 1
    assert passages[0]["title"] == "Attention Is All You Need"
    assert passages[0]["tier"] == 1

    passage = store.get_passage(pid)
    assert passage is not None
    assert passage["source"] == "openalex"


def test_add_and_get_claim(store):
    run_id = store.create_run("test")
    cid = store.add_claim(
        run_id=run_id,
        text="Transformers use self-attention.",
        passage_ids='["p1", "p2"]',
        verdict="supported",
        evidence_span="self-attention mechanism",
    )
    claims = store.get_claims(run_id)
    assert len(claims) == 1
    assert claims[0]["verdict"] == "supported"


def test_eval_results(store):
    run_id = store.create_run("test")
    store.add_eval_result(run_id, "q1", "faithfulness", 0.95)
    store.add_eval_result(run_id, "q1", "relevance", 0.88)
    results = store.get_eval_results(run_id)
    assert len(results) == 2
    metrics = {r["metric"]: r["value"] for r in results}
    assert metrics["faithfulness"] == 0.95
    assert metrics["relevance"] == 0.88


def test_all_passages(store):
    r1 = store.create_run("q1")
    r2 = store.create_run("q2")
    store.add_passage(r1, "openalex", 1, "Paper 1", "text 1")
    store.add_passage(r2, "openalex", 1, "Paper 2", "text 2")
    all_p = store.all_passages()
    assert len(all_p) == 2


# --- status_reason, migration -----------------------------------------------

def test_update_run_status_writes_reason(store):
    run_id = store.create_run("q")
    store.update_run_status(run_id, "failed_verification", reason="0/3 claims supported")
    run = store.get_run(run_id)
    assert run["status"] == "failed_verification"
    assert run["status_reason"] == "0/3 claims supported"


def test_update_run_status_without_reason_keeps_working(store):
    run_id = store.create_run("q")
    store.update_run_status(run_id, "awaiting_approval")
    run = store.get_run(run_id)
    assert run["status"] == "awaiting_approval"
    assert run["status_reason"] is None


def test_new_run_has_no_status_reason(store):
    run_id = store.create_run("q", mode="replay")
    run = store.get_run(run_id)
    assert "status_reason" in run
    assert run["status_reason"] is None
    assert run["mode"] == "replay"


_OLD_RUNS_SCHEMA = """\
CREATE TABLE runs (
    id            TEXT PRIMARY KEY,
    question      TEXT NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'dry_run',
    status        TEXT NOT NULL DEFAULT 'pending',
    cost          REAL NOT NULL DEFAULT 0.0,
    started_at    TEXT NOT NULL
);
"""


def test_migration_adds_status_reason_to_old_database(tmp_path):
    """An existing database without status_reason keeps working."""
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(_OLD_RUNS_SCHEMA)
    conn.execute(
        "INSERT INTO runs (id, question, status, started_at) VALUES (?, ?, ?, ?)",
        ("old1", "old question", "verified", "2025-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    s = EvidenceStore(db_path=db)
    try:
        cols = {r[1] for r in s._conn.execute("PRAGMA table_info(runs)").fetchall()}
        assert "status_reason" in cols

        old = s.get_run("old1")
        assert old["status"] == "verified"
        assert old["status_reason"] is None

        s.update_run_status("old1", "halted", reason="Kill switch is on")
        assert s.get_run("old1")["status_reason"] == "Kill switch is on"
    finally:
        s.close()

    # Opening the same database again must not fail (idempotent migration).
    s2 = EvidenceStore(db_path=db)
    try:
        assert s2.get_run("old1")["status"] == "halted"
    finally:
        s2.close()


# --- claims -------------------------------------------------------------------

def test_delete_claims_removes_only_that_run(store):
    r1 = store.create_run("q1")
    r2 = store.create_run("q2")
    store.add_claim(r1, "claim a")
    store.add_claim(r1, "claim b")
    store.add_claim(r2, "claim c")

    store.delete_claims(r1)

    assert store.get_claims(r1) == []
    assert len(store.get_claims(r2)) == 1


def test_delete_claims_on_run_without_claims_is_a_noop(store):
    run_id = store.create_run("q")
    store.delete_claims(run_id)
    assert store.get_claims(run_id) == []


# --- posts ----------------------------------------------------------------------

def _legacy_post(store, run_id: str, text: str) -> str:
    """A posts row as the retired post pipeline wrote it (no write API left)."""
    import uuid

    pid = uuid.uuid4().hex[:12]
    store._conn.execute("INSERT INTO posts (id, run_id, text) VALUES (?, ?, ?)", (pid, run_id, text))
    store._conn.commit()
    return pid


def test_old_posts_stay_readable_newest_first(store):
    run_id = store.create_run("q")
    other = store.create_run("q2")
    first = _legacy_post(store, run_id, "first post")
    second = _legacy_post(store, run_id, "second post")
    _legacy_post(store, other, "unrelated")
    posts = store.get_posts(run_id)
    assert [p["id"] for p in posts] == [second, first]
    assert posts[0]["text"] == "second post" and posts[0]["state"] == "drafted"
    assert store.get_post(first)["text"] == "first post"
    assert store.get_posts("nope") == []


def test_post_write_api_is_gone(store):
    for name in ("add_post", "update_post_state", "edit_post", "mark_published", "list_posts"):
        assert not hasattr(store, name), name
    import qa_agent.evidence.store as store_module

    assert not hasattr(store_module, "DECISION_STATES")
    assert not hasattr(store_module, "REVIEW_QUEUE_STATUS")


# --- run_steps, claim columns, WAL ------------------------------------

def _step(store, run_id, seq, node="plan", **kw):
    return store.add_run_step(
        run_id, seq=seq, node=node, attempt=kw.pop("attempt", 1),
        started_at="2026-01-01T00:00:00+00:00", finished_at="2026-01-01T00:00:01+00:00",
        elapsed_s=kw.pop("elapsed_s", 1.0), output=kw.pop("output", {"k": "v"}), **kw,
    )


def test_add_and_get_run_steps_in_seq_order(store):
    rid = store.create_run("q")
    _step(store, rid, 2, node="retrieve", output={"ranked": [{"id": "p1", "rank": 1}]})
    _step(store, rid, 1, node="plan", model="mock")
    steps = store.get_run_steps(rid)
    assert [s["seq"] for s in steps] == [1, 2]
    assert [s["node"] for s in steps] == ["plan", "retrieve"]
    assert steps[0]["model"] == "mock" and steps[0]["status"] == "ok" and steps[0]["error"] is None
    assert steps[1]["output"] == {"ranked": [{"id": "p1", "rank": 1}]}
    assert store.get_run_steps(rid, node="retrieve")[0]["seq"] == 2
    assert store.get_run_steps("nope") == []


def test_run_step_error_is_cut_and_seq_is_unique(store):
    import sqlite3
    rid = store.create_run("q")
    _step(store, rid, 1, node="draft", status="error", error="x" * 900)
    step = store.get_run_steps(rid)[0]
    assert step["status"] == "error" and len(step["error"]) == 500
    with pytest.raises(sqlite3.IntegrityError):
        _step(store, rid, 1)
    with pytest.raises(ValueError):
        _step(store, rid, 2, status="weird")


def test_get_steps_for_runs_groups_by_run(store):
    r1, r2, r3 = store.create_run("a"), store.create_run("b"), store.create_run("c")
    _step(store, r1, 1)
    _step(store, r1, 2, node="verify")
    _step(store, r2, 1, node="verify")
    grouped = store.get_steps_for_runs([r1, r2, r3])
    assert set(grouped) == {r1, r2}
    assert [s["seq"] for s in grouped[r1]] == [1, 2]
    only_verify = store.get_steps_for_runs([r1, r2], node="verify")
    assert sorted(s["run_id"] for v in only_verify.values() for s in v) == sorted([r1, r2])
    assert [s["node"] for s in only_verify[r1]] == ["verify"]


def test_add_claim_records_kind_and_tier_columns(store):
    rid = store.create_run("q")
    store.add_claim(rid, "A number.", "[]", "supported", "span",
                    kind="number", tier_status="background_only", tier_note="needs tier 1")
    store.add_claim(rid, "Default claim.")
    rows = store.get_claims(rid)
    assert (rows[0]["kind"], rows[0]["tier_status"], rows[0]["tier_note"]) == (
        "number", "background_only", "needs tier 1")
    assert (rows[1]["kind"], rows[1]["tier_status"], rows[1]["tier_note"]) == ("fact", "", "")


def test_store_uses_wal_and_a_busy_timeout(store):
    mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    assert store._conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 5000


def test_migration_adds_claim_columns_and_run_steps_to_old_database(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        "CREATE TABLE runs (id TEXT PRIMARY KEY, question TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'dry_run',"
        " status TEXT NOT NULL DEFAULT 'pending', cost REAL NOT NULL DEFAULT 0.0, started_at TEXT NOT NULL);"
        "CREATE TABLE claims (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, text TEXT NOT NULL,"
        " passage_ids TEXT NOT NULL DEFAULT '[]', verdict TEXT NOT NULL DEFAULT 'pending',"
        " evidence_span TEXT NOT NULL DEFAULT '');"
        "INSERT INTO runs (id, question, started_at) VALUES ('r1', 'old', '2025-01-01');"
        "INSERT INTO claims (id, run_id, text) VALUES ('c1', 'r1', 'old claim');"
    )
    conn.commit()
    conn.close()

    s = EvidenceStore(db_path=db)
    try:
        claim = s.get_claims("r1")[0]
        assert (claim["kind"], claim["tier_status"], claim["tier_note"]) == ("fact", "", "")
        assert s.get_run_steps("r1") == []
        _step(s, "r1", 1)
        assert len(s.get_run_steps("r1")) == 1
    finally:
        s.close()
    EvidenceStore(db_path=db).close()  # idempotent second open


# --- review decisions and the review queue --------------------------------------


def test_add_column_tolerates_a_column_another_process_just_added(store, monkeypatch):
    """Two processes opening the database at once: the loser of the race sees
    "duplicate column name" from ALTER TABLE and must carry on."""
    monkeypatch.setattr(store, "_columns", lambda table: set())
    assert store._add_column_if_missing("posts", "decided_at", "TEXT") is False


def _answered(store, origin: str = "manual", status: str = "answered", answer: str = "An answer [p1].") -> str:
    run_id = store.create_run(f"{origin} question", origin=origin)
    store.finish_run(run_id, status, answer=answer if status == "answered" else None,
                     answer_passage_ids=["p1"] if status == "answered" else None)
    return run_id


def test_review_queue_is_answered_runs_without_a_review(store):
    manual = _answered(store, "manual")
    mention = _answered(store, "x_mention")
    evaluated = _answered(store, "eval")
    legacy = _answered(store, "manual", status="awaiting_approval")  # post pipeline: answered
    legacy_np = _answered(store, "manual", status="not_publishable")
    _answered(store, "manual", status="abstained")  # no answer
    _answered(store, "learn", status="verified")  # not an ask run
    reviewed = _answered(store, "manual")
    store.add_answer_review(reviewed, "correct")

    default = [r["id"] for r in store.list_review_queue()]
    assert set(default) == {manual, mention, legacy, legacy_np}
    assert default[0] == legacy_np, "newest first"
    assert store.count_review_queue() == 4
    assert {r["id"] for r in store.list_review_queue(include_eval=True)} == {manual, mention, legacy, legacy_np,
                                                                             evaluated}
    assert store.count_review_queue(include_eval=True) == 5
    assert [r["id"] for r in store.list_review_queue(eval_only=True)] == [evaluated]
    assert store.count_review_queue(eval_only=True) == 1
    assert len(store.list_review_queue(limit=2)) == 2
    row = next(r for r in store.list_review_queue() if r["id"] == manual)
    assert row["answer"] == "An answer [p1]." and row["question"] == "manual question"


def test_answer_reviews_keep_history_and_the_newest_counts(store):
    run_id = _answered(store)
    assert store.get_answer_review(run_id) is None
    first = store.add_answer_review(run_id, "wrong", note="missed the point")
    second = store.add_answer_review(run_id, "partly_correct", note="better on reread", reviewer="owner")
    latest = store.get_answer_review(run_id)
    assert latest["id"] == second and latest["verdict"] == "partly_correct"
    assert latest["answer_text"] == "An answer [p1]." and latest["created_at"]
    history = store.list_answer_reviews(run_id=run_id, latest_only=False)
    assert [r["id"] for r in history] == [second, first]
    assert [r["id"] for r in store.list_answer_reviews()] == [second]
    assert store.list_answer_reviews(verdict="wrong") == [], "the verdict filter reads the newest review"
    assert store.count_review_queue() == 0


def test_list_answer_reviews_filters_and_joins_the_run(store):
    a = _answered(store, "manual")
    b = _answered(store, "eval")
    c = _answered(store, "x_mention")
    store.add_answer_review(a, "correct")
    store.add_answer_review(b, "wrong")
    store.add_answer_review(c, "partly_correct", answer_text="Edited view of the answer.")
    rows = store.list_answer_reviews()
    assert [r["run_id"] for r in rows] == [c, b, a]
    assert rows[0]["answer_text"] == "Edited view of the answer."
    assert rows[1]["origin"] == "eval" and rows[1]["run_status"] == "answered"
    assert rows[2]["question"] == "manual question" and rows[2]["run_started_at"]
    assert [r["run_id"] for r in store.list_answer_reviews(verdict=("correct", "wrong"))] == [b, a]
    assert [r["run_id"] for r in store.list_answer_reviews(origin="eval")] == [b]
    assert store.list_answer_reviews(verdict=[]) == []
    assert len(store.list_answer_reviews(limit=1)) == 1


def test_add_answer_review_validates(store):
    run_id = _answered(store)
    with pytest.raises(ValueError):
        store.add_answer_review(run_id, "approved")
    with pytest.raises(ValueError):
        store.add_answer_review("no-such-run", "correct")
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):  # the table CHECK backs the API check
        store._conn.execute("INSERT INTO answer_reviews (id, run_id, verdict, created_at) "
                            "VALUES ('x', ?, 'maybe', 't')", (run_id,))


def test_finish_run_records_answer_ids_and_cost(store):
    run_id = store.create_run("q")
    store.finish_run(run_id, "answered", answer="A [p1]. B [p2].", answer_passage_ids=["p1", "p2"],
                     cost_usd=0.1234)
    run = store.get_run(run_id)
    assert run["answer"] == "A [p1]. B [p2]."
    assert json.loads(run["answer_passage_ids"]) == ["p1", "p2"]
    assert run["cost_usd"] == pytest.approx(0.1234)
    store.finish_run(run_id, "answered")
    run = store.get_run(run_id)
    assert run["answer"] == "A [p1]. B [p2]." and run["cost_usd"] == pytest.approx(0.1234), "None keeps them"
    other = store.create_run("q2")
    store.finish_run(other, "abstained")
    assert store.get_run(other)["cost_usd"] is None, "NULL means not measured"


def test_migration_adds_answer_columns_and_review_table_to_an_old_database(tmp_path):
    """A database of the post pipeline (posts, awaiting_approval runs, no
    answer columns) opens with the answer columns and answer_reviews added
    by ADD COLUMN / CREATE IF NOT EXISTS only; its rows are untouched and
    a second open changes nothing."""
    import sqlite3

    db = tmp_path / "old.db"
    s = EvidenceStore(db_path=db)
    run_id = s.create_run("old question")
    s.finish_run(run_id, "awaiting_approval")
    _legacy_post(s, run_id, "old post")
    s.close()
    conn = sqlite3.connect(str(db))
    for column in ("answer", "answer_passage_ids", "cost_usd"):
        conn.execute(f"ALTER TABLE runs DROP COLUMN {column}")
    conn.execute("DROP TABLE answer_reviews")
    conn.commit()
    conn.close()

    for _ in range(2):
        s = EvidenceStore(db_path=db)
        try:
            cols = {r[1] for r in s._conn.execute("PRAGMA table_info(runs)").fetchall()}
            assert {"answer", "answer_passage_ids", "cost_usd"} <= cols
            tables = {r[0] for r in s._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert "answer_reviews" in tables and "posts" in tables
            run = s.get_run(run_id)
            assert run["status"] == "awaiting_approval" and run["answer"] is None and run["cost_usd"] is None
            assert [p["text"] for p in s.get_posts(run_id)] == ["old post"]
            assert [r["id"] for r in s.list_review_queue()] == [run_id]
            assert s._conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        finally:
            s.close()
    s = EvidenceStore(db_path=db)
    try:
        s.add_answer_review(run_id, "correct")
        assert s.count_review_queue() == 0
    finally:
        s.close()


def test_store_creates_the_learning_tables_when_the_module_exists(store):
    try:
        from qa_agent.evidence import learning_store  # noqa: F401
    except ImportError:
        pytest.skip("evidence.learning_store not written yet")
    tables = {r[0] for r in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "quiz_items" in tables


def test_store_opens_without_the_learning_module(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_learning(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "qa_agent.evidence" and fromlist and "learning_store" in fromlist:
            raise ImportError("not written yet")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_learning)
    s = EvidenceStore(db_path=tmp_path / "plain.db")
    try:
        assert s.create_run("q")
    finally:
        s.close()
