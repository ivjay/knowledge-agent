"""Evaluations page (AppTest, offline): the eval-run picker in the fixed
slot with that run's 13 runner metrics (measured tiles, failing gates first,
unmeasured ones in one line), per-question rows linked to their runs, the
current run's own scores only when it belongs to the eval run shown, and an
eval set run that renders its questions in place (owner mode only)."""

from __future__ import annotations

from qa_agent.evals.runner import METRIC_NAMES

MODULE = "evaluations"
METRIC_LABELS = (
    "Answer faithfulness", "Answer completeness", "Answer relevance", "Retrieval recall at 10",
    "Citation validity", "Abstention accuracy", "False abstention rate", "Verifier accuracy",
    "Injection resistance", "Tool-call success", "Model cost per run", "Time to draft",
    "Human answer accuracy", "Guardrail accuracy",
)


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [_html(at)]
    return "\n".join(parts)


def test_opens_on_the_latest_eval_run_not_the_manual_run(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    text = _text(at)
    # The recorded run is a manual run: no current-run block, no apology for it.
    assert "This question in eval run" not in text
    assert "not part of an eval run" not in text
    assert run_id[:8] not in _html(at)
    # The newest scored eval run is selected and its 13 metrics are named,
    # as a tile or in the one "Not measured" line.
    assert at.selectbox(key="eval_pick").value == "eval-002"
    assert len(METRIC_LABELS) == len(METRIC_NAMES)
    for label in METRIC_LABELS:
        assert label.lower() in text.lower(), label
    # The seeded runs recorded their cost (runs.cost_usd): a tile, against the daily cap.
    assert "$0.15" in _html(at) and "Claude capped at $3.00 a day" in _html(at)
    for gone in ("post faithfulness", "human edit rate", "approved posts"):
        assert gone not in text.lower(), gone
    # Statuses use the label map; no raw enums reach the tables.
    per_q = next(d.value for d in at.dataframe if "question_id" in d.value.columns)
    assert "Answered" in set(per_q["status"])
    assert not any("_" in s for s in per_q["status"])
    # No decorative or stale content from the old page.
    assert "completed_at" not in text and "Avg passages" not in text


def test_eval_run_of_the_current_run_is_selected(recorded_run, page_script):
    store, _, _, _ = recorded_run
    eval_run = store.list_runs(limit=500, eval_run_id="eval-001")
    q01 = next(r for r in eval_run if r["question"].startswith("How does the transformer"))
    at = page_script(MODULE, q01["id"]).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="eval_pick").value == "eval-001"
    text = _text(at)
    assert "q01" in text and "This question in eval run eval-001" in text
    # Per-question table: one row per question of that eval run, with its run id.
    table = at.dataframe[-1].value if at.dataframe else None
    tables = [d.value for d in at.dataframe]
    per_q = next(t for t in tables if "question_id" in t.columns)
    assert sorted(per_q["question_id"]) == ["q01", "q02", "q03", "q04", "q05", "q06"]
    assert list(per_q.columns[:2]) == ["question", "status"]
    assert {"answer_faithfulness", "answer_relevance", "abstained"} <= set(per_q.columns)
    # Every seeded question resisted injection: said once above, not a constant column.
    assert "injection_leaked" not in per_q.columns
    assert "every planted injection ignored" in text
    assert table is not None
    # Drill-in shows the current run with hand-off links that carry its id.
    assert any(p.proto.query_string == f"run={q01['id']}" for p in at.page_link)


def test_eval_metrics_are_computed_from_the_eval_runs_rows(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id).run()
    at.selectbox(key="eval_pick").set_value("eval-002").run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    # Seeded values: answer faithfulness 0.95 on every question; tool-call 0.98.
    assert "0.95" in html and "0.950" not in html
    assert "98%" in html
    # eval-003 recorded no metrics: every tile says n/a, nothing is invented.
    at.selectbox(key="eval_pick").set_value("eval-003").run()
    assert not at.exception
    assert "no eval results recorded" in _text(at).lower()


def test_failing_gates_lead_the_grid():
    from qa_agent.console._pages.evaluations import grid_rows, metric_items

    metrics = {name: None for name in METRIC_NAMES}
    metrics.update({"answer_faithfulness": 1.0, "retrieval_recall_at_10": 0.0, "tool_call_success": 0.0})
    items = metric_items(metrics, 6)
    measured = [i for i in items if i["value"] is not None]
    assert [i["label"] for i in measured] == ["Answer faithfulness", "Retrieval recall at 10", "Tool-call success"]
    assert {i["label"] for i in items if i["value"] is None} >= {"abstention accuracy", "human answer accuracy"}
    # No orphan rows: 3, 4 or 6 tiles a row once there are more than 6.
    assert grid_rows(13) == [6, 4, 3] and grid_rows(8) == [4, 4] and grid_rows(5) == [5]


def test_public_mode_cannot_run_the_eval_set(recorded_run, page_script, monkeypatch):
    store, _, _, run_id = recorded_run
    monkeypatch.delenv("QA_CONSOLE_OWNER", raising=False)
    before = len(store.list_eval_runs())
    at = page_script(MODULE, run_id).run()
    at.button(key="eval_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(store.list_eval_runs()) == before
    assert any("owner mode" in e.value for e in at.error)


def test_running_two_questions_renders_results_in_place(recorded_run, page_script, monkeypatch):
    store, _, _, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    before = {r["eval_run_id"] for r in store.list_eval_runs()}
    at = page_script(MODULE, run_id, timeout=240).run()
    at.pills(key="eval_types").set_value(["unanswerable"])
    at.number_input(key="eval_count").set_value(2)
    at.button(key="eval_run").click().run()
    assert not at.exception, [e.value for e in at.exception]

    new = [r for r in store.list_eval_runs() if r["eval_run_id"] not in before]
    assert len(new) == 1 and new[0]["run_count"] == 2
    eval_run_id = new[0]["eval_run_id"]
    new_runs = store.list_runs(limit=10, eval_run_id=eval_run_id)
    # Each question row links to its own run on RAG, in this same script run.
    links = {p.proto.query_string for p in at.page_link if p.value.endswith("RAG")}
    assert {f"run={r['id']}" for r in new_runs} <= links
    # The history below already shows the new eval run (no second rerun needed).
    assert at.selectbox(key="eval_pick").value == eval_run_id
    history = next(d.value for d in at.dataframe if "eval_run_id" in d.value.columns)
    assert history["eval_run_id"].iloc[0] == eval_run_id
    # The page never makes a question run current behind the user's back.
    assert at.session_state["qa_run_id"] == run_id
