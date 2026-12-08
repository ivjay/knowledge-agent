"""The workbench seed data must be consistent with the FIXED statuses and
cover every state a page shows."""

from __future__ import annotations

from qa_agent.evidence.runview import STATUS_ALIASES, load_run, reason_category
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import FINAL_STATUSES

from tests.unit.page_fixtures import METRIC_NAMES, seed_workbench_db


def test_seed_workbench_db_counts(tmp_path):
    db = tmp_path / "wb.db"
    ids = seed_workbench_db(db)
    store = EvidenceStore(db_path=db)
    try:
        runs = store.list_runs(limit=1000)
        assert len(runs) == 3 * 6 + 2 + 1 + 1
        statuses = {r["status"] for r in runs}
        assert statuses <= set(FINAL_STATUSES) | set(STATUS_ALIASES)
        assert statuses & set(STATUS_ALIASES) == {"awaiting_approval"}, "exactly one legacy status"
        assert {"answered", "abstained", "failed_verification", "halted", "failed", "verified"} <= statuses
        assert all(r["finished_at"] for r in runs)
        assert {r["origin"] for r in runs} == {"eval", "manual", "learn"}
        for r in runs:
            if r["status"] == "answered":
                assert r["answer"] and r["answer_passage_ids"] and r["cost_usd"] is not None
        learn_run = store.get_run(ids["learn_run_ids"][0])
        assert learn_run["status"] == "verified" and store.get_posts(learn_run["id"]) == []
        assert {c["verdict"] for c in store.get_claims(learn_run["id"])} == {"supported"}

        eval_runs = store.list_eval_runs()
        assert sorted(e["eval_run_id"] for e in eval_runs) == ["eval-001", "eval-002", "eval-003"]
        assert {e["dataset_version"] for e in eval_runs} == {"ds-2026-11-21-v1", "ds-2026-12-03-v2"}
        assert all(e["run_count"] == 6 for e in eval_runs)

        sources = {p["source"] for p in store.all_passages(limit=10_000)}
        assert len(sources) >= 6
        verdicts = {c["verdict"] for c in store.list_claims(limit=1000)}
        assert verdicts == {"supported", "contradicted", "not_found"}

        # Answer reviews: every verdict; the queue holds the unreviewed
        # manual answer and the legacy row.
        reviews = store.list_answer_reviews(limit=100)
        assert {r["verdict"] for r in reviews} == {"correct", "partly_correct", "wrong"}
        assert set(ids["review_ids"]) == {"correct", "partly_correct", "wrong"}
        assert {r["id"] for r in store.list_review_queue()} == set(ids["unreviewed_run_ids"])
        assert store.count_review_queue() == 2
        assert store.count_review_queue(include_eval=True) == 2 + 1, "eval-003's answer is unreviewed"

        legacy = load_run(store, ids["legacy_run_ids"][0])
        assert legacy.status == "awaiting_approval" and legacy.effective_status == "answered"
        assert legacy.answer and reason_category(legacy) is None
        assert store.get_post(ids["legacy_post_id"])["run_id"] == legacy.run_id

        failed_check = load_run(store, ids["final_check_failed_ids"][0])
        assert reason_category(failed_check) == "final_check_failed"

        for eval_run_id in ("eval-001", "eval-002"):
            metrics = {r["metric"] for r in store.get_eval_run_results(eval_run_id)}
            assert metrics == set(METRIC_NAMES)
        assert store.get_eval_run_results("eval-003") == []
        assert len(store.get_metric_history("answer_faithfulness")) == 12

        assert store.count_chunks() > 0
        statuses = {r["id"]: r["status"] for r in store.list_resources()}
        assert statuses == {"res-dl-book": "ingested", "res-ocw-course": "failed"}
        assert store.get_resource("res-ocw-course")["status_note"]
        assert store.search_chunks("gradient descent")[0]["resource_name"] == "Dive into Deep Learning"

        profile = store.get_profile("default")
        assert "quiz:attention" in profile["finished_items"]
        assert len(store.get_quiz_results("default")) == 3
        advice = store.get_advice()
        assert {a["verified"] for a in advice} == {0, 1}

        assert store.get_control("kill_switch") == "0"
        assert store.get_control("publish_target") is None
        assert len(store.list_books()) == 2
    finally:
        store.close()
    assert set(ids) >= {"eval_run_ids", "run_ids", "manual_run_ids", "passage_ids", "claim_ids",
                        "review_ids", "reviewed_run_ids", "unreviewed_run_ids", "legacy_run_ids",
                        "legacy_post_id", "final_check_failed_ids", "learn_run_ids", "resource_ids",
                        "chunk_ids", "profile_id", "advice_ids", "book_ids", "control_keys"}
