"""Analyze page (AppTest, offline): outcomes of the recorded runs by group,
why runs did not answer (each row opens its run), the answers with their
human verdicts, eval runs compared."""

from __future__ import annotations

from qa_agent.evals.runner import METRIC_NAMES
from qa_agent.evidence.runview import ASK_ORIGINS
from qa_agent.nodes.verify import NO_TIER_REASON

MODULE = "analyze"


def _seed_extra(store) -> tuple[str, str]:
    """A legacy 'verified' ask run and an abstention for want of tier-1/2 evidence."""
    legacy = store.create_run("A run from before the status vocabulary", mode="live", origin="manual")
    store.finish_run(legacy, "verified")
    no_tier = store.create_run("What do blogs say about transformers?", mode="live", origin="manual")
    store.add_passage(run_id=no_tier, source="wikipedia", tier=0, title="Transformer (deep learning)",
                      text="Background only.", url="https://en.wikipedia.org/wiki/Transformer")
    store.finish_run(no_tier, "abstained", reason=NO_TIER_REASON)
    return legacy, no_tier


def _expected_counts(store) -> tuple[int, int]:
    """(answered, completed) over ask-origin runs, from the closed vocabulary
    (the retired post pipeline's statuses count as answered)."""
    answered_statuses = {"answered", "awaiting_approval", "not_publishable", "approved"}
    terminal = answered_statuses | {"failed_verification", "abstained", "failed", "failed_model_unavailable",
                                     "halted"}
    rows = [r for r in store.list_runs(limit=1000) if r["origin"] in ASK_ORIGINS]
    answered = sum(r["status"] in answered_statuses for r in rows)
    completed = sum(r["status"] in terminal - {"failed", "failed_model_unavailable", "halted"} for r in rows)
    return answered, completed


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _frame(at, column: str):
    for df in at.dataframe:
        if column in df.value.columns:
            return df.value
    raise AssertionError(f"no dataframe with a {column!r} column")


def _run_of(link: str) -> str:
    assert link.startswith("observe?run="), link
    return link.split("=", 1)[1]


def _open(page_script, run_id):
    at = page_script(MODULE, run_id=run_id)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_opens_with_filters_outcomes_and_no_drill_section(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    html = _html(at)
    assert "Outcomes" in html and "Why runs did not answer" in html and "Answers and human verdicts" in html
    for gone in ("queue", "post"):
        assert gone not in html.lower().replace("posted", ""), gone
    assert "Drill into a run" not in html
    assert [s.key for s in at.selectbox] == ["analyze_eval_a", "analyze_eval_b"]  # no run picker
    # Origin pills stay in view with display labels; status and mode sit in the popover.
    origin = at.pills(key="analyze_origin")
    assert set(origin.value) == set(ASK_ORIGINS)
    assert "X mention" in origin.options and "x_mention" not in origin.options
    assert at.pills(key="analyze_groups") and at.pills(key="analyze_modes") and at.pills(key="analyze_reviews")
    # No raw enum in a table a person reads.
    reasons = _frame(at, "Reason")
    assert not any("_" in str(v) for v in reasons["Status"]) and not any("_" in str(v) for v in reasons["Reason"])


def test_answer_rate_excludes_legacy_verified_and_reasons_name_no_tier_evidence(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    legacy, no_tier = _seed_extra(store)
    answered, completed = _expected_counts(store)
    assert answered >= 1

    at = _open(page_script, run_id)
    html = _html(at)
    assert f"{answered} answered of {completed} completed" in html

    reasons = _frame(at, "Reason")
    assert list(reasons.columns[:2]) == ["Question", "Status"]
    assert "Open" in reasons.columns
    by_run = {_run_of(link): reason for link, reason in zip(reasons["Open"], reasons["Reason"])}
    assert by_run[no_tier] == "No tier-1 or tier-2 evidence"
    assert legacy not in by_run  # legacy runs are shown, never counted
    assert run_id not in by_run  # answered runs gave an answer
    halted = recorded_run.seed["run_ids"]["halted"][0]
    assert by_run[halted] == "Halted"
    final_check = recorded_run.seed["final_check_failed_ids"][0]
    assert by_run[final_check] == "Final check failed"
    learn = recorded_run.seed["learn_run_ids"][0]
    assert learn not in by_run  # Learn runs are not ask-flow outcomes


def test_compares_two_eval_runs_metric_by_metric(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    compare = _frame(at, "Metric")
    assert len(compare) == len(METRIC_NAMES)  # 14 with guardrail_accuracy
    row = compare[compare["Metric"] == "Answer faithfulness"].iloc[0]
    assert row["A"] == 0.95 and row["B"] == 0.95 and row["B − A"] == 0.0


def test_faithfulness_comes_from_verify_steps_only(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    captions = " ".join(c.value for c in at.caption)
    # Only the recorded run has a verify step; the seeded eval runs are legacy rows.
    assert "1 run with a verify step" in captions


def test_error_share_counts_errors_of_finished_runs(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    errors = len([r for r in store.list_runs(limit=1000)
                  if r["origin"] in ASK_ORIGINS and r["status"] in ("failed", "failed_model_unavailable")])
    word = "error" if errors == 1 else "errors"
    assert f"{errors} {word} of " in _html(at)


def test_outcome_readouts_name_their_population():
    from qa_agent.console._pages.analyze import outcome_readouts

    c = {"completed": 37, "finished": 91, "answered": 10, "abstained": 3, "failed_verification": 2, "error": 1,
         "answer_rate": 10 / 37, "abstained_share": 3 / 37, "failed_verification_share": 2 / 37,
         "error_share": 1 / 91}
    items = outcome_readouts(c)
    assert [i["label"] for i in items] == ["Answer rate", "Abstained share", "Failed verification", "Error share"]
    assert items[0]["note"] == "10 answered of 37 completed"
    assert items[-1]["note"] == "1 error of 91 finished"


def test_answers_carry_the_newest_human_verdict_and_filter_by_it(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    waiting, judged = recorded_run.seed["manual_run_ids"]
    at = _open(page_script, run_id)
    answers = _frame(at, "Human review")
    by_run = {link.split("=", 1)[1]: verdict for link, verdict in zip(answers["Open"], answers["Human review"])}
    assert all(link.startswith("review?run=") for link in answers["Open"])
    assert by_run[judged] == "Wrong" and by_run[waiting] == "Not reviewed" and by_run[run_id] == "Not reviewed"
    assert "Talks about attention, not about backpropagation" in set(answers["Note"])
    assert "Human answer accuracy" in _html(at)

    at.pills(key="analyze_reviews").set_value(["wrong"]).run()
    assert not at.exception, [e.value for e in at.exception]
    answers = _frame(at, "Human review")
    assert set(answers["Human review"]) == {"Wrong"}
    assert judged in {link.split("=", 1)[1] for link in answers["Open"]}
