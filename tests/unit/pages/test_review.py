"""Answer review page: the human verdict on each answer (AppTest, offline).

The page lists the answered runs that wait for a verdict (Waiting, eval runs
left out unless "Include eval runs" is on) and the ones already marked
(Reviewed). The right pane shows one run: its answer with linked citations,
the readouts (faithfulness, relevance, completeness, all cited), the
verdict control (Correct / Partly correct / Wrong), a note and Save, then
the claims ledger and the passages. Save goes through access.require_owner
and store.add_answer_review, then moves to the next waiting answer.

Offline: conftest.recorded_run (MockModel + replay cassettes; the recorded
run ended "answered" and waits for review) plus the seeded workbench rows.
"""

from __future__ import annotations

import pytest

from qa_agent.console._pages import review
from qa_agent.evidence.store import REVIEW_ORIGINS


@pytest.fixture(autouse=True)
def _owner(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")


def _open(page_script, run_id=None):
    at = page_script("review", run_id=run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _queue(store, include_eval=False) -> list[str]:
    return [r["id"] for r in store.list_review_queue(include_eval=include_eval)]


def _reviewed(store, include_eval=False) -> list[dict]:
    origins = REVIEW_ORIGINS + (("eval",) if include_eval else ())
    return store.list_answer_reviews(origin=origins, limit=10_000)


def _table(at):
    frames = [df.value for df in at.dataframe if "Question" in df.value.columns]
    assert frames, "the list table"
    return frames[0]


def _current(at) -> str:
    value = at.query_params["run"]
    return value[0] if isinstance(value, list) else value


def test_opens_the_recorded_answer_with_readouts_and_the_verdict_form(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    page = _html(at)

    # the answer, its citations renumbered and linked
    assert "pi-prose" in page and 'href="#ref-1"' in page
    assert "This is finding 1 from the literature" in page
    assert "[77da062cc954]" not in page
    # readouts
    for label in ("Faithfulness", "Relevance", "Completeness", "All cited"):
        assert label in page, label
    # the verdict form
    verdict = at.segmented_control(key=review.verdict_key(run_id))
    assert verdict.options == ["Correct", "Partly correct", "Wrong"]
    assert verdict.value is None
    assert at.text_area(key=review.note_key(run_id)).value == ""
    assert at.button(key=review.save_key(run_id)).label == "Save and next"
    # the claims ledger and the passages the answer cites
    assert "pi-ledger" in page and "pi-ref" in page
    # no post vocabulary anywhere
    words = " ".join([page, *(c.value for c in at.caption), *(b.label for b in at.button)]).lower()
    for gone in ("approve", "publish", "galley", "post check", "posts"):
        assert gone not in words, gone
    # hand-off links carry the run
    assert all(link.proto.query_string == f"run={run_id}" for link in at.page_link)


def test_lists_count_waiting_and_reviewed(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    labels = at.segmented_control(key=review.LIST_KEY).options
    assert labels == [f"Waiting · {store.count_review_queue()}", f"Reviewed · {len(_reviewed(store))}"]
    queue = _queue(store)
    table = _table(at)
    assert list(table.columns[:3]) == ["Question", "Age", "Origin"]
    assert len(table) == len(queue)
    assert at.session_state[review.IDX_KEY] == queue.index(run_id)
    # the recorded run, the waiting manual run and the legacy post-pipeline run wait
    assert {run_id, *recorded_run.seed["unreviewed_run_ids"]} <= set(queue)


def test_save_marks_the_answer_and_moves_to_the_next(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    before = _queue(store)
    idx = before.index(run_id)
    at = _open(page_script, run_id)

    at.segmented_control(key=review.verdict_key(run_id)).set_value("partly_correct").run()
    at.text_area(key=review.note_key(run_id)).input("Misses <why> the chain rule matters").run()
    at.button(key=review.save_key(run_id)).click().run()
    assert not at.exception, [e.value for e in at.exception]

    saved = store.get_answer_review(run_id)
    assert saved["verdict"] == "partly_correct"
    assert saved["note"] == "Misses <why> the chain rule matters"
    assert saved["reviewer"] == "owner"
    assert saved["answer_text"] == store.get_run(run_id)["answer"]
    after = _queue(store)
    assert run_id not in after and len(after) == len(before) - 1
    expected = after[min(idx, len(after) - 1)]
    assert _current(at) == expected
    assert at.session_state[review.IDX_KEY] == min(idx, len(after) - 1)
    # the next answer starts with an empty form
    assert at.segmented_control(key=review.verdict_key(expected)).value is None
    assert any("Partly correct" in t.value for t in at.toast), [t.value for t in at.toast]
    assert at.segmented_control(key=review.LIST_KEY).options[0] == f"Waiting · {len(after)}"


def test_save_without_a_verdict_writes_nothing(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    at.button(key=review.save_key(run_id)).click().run()
    assert not at.exception
    assert store.get_answer_review(run_id) is None
    assert any("Pick a verdict" in e.value for e in at.error), [e.value for e in at.error]
    assert _current(at) == run_id


def test_saving_needs_owner_mode(recorded_run, page_script, monkeypatch):
    store, _, _, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "0")
    at = _open(page_script, run_id)
    at.segmented_control(key=review.verdict_key(run_id)).set_value("correct").run()
    at.button(key=review.save_key(run_id)).click().run()
    assert not at.exception
    assert store.get_answer_review(run_id) is None
    assert any("owner mode" in e.value for e in at.error), [e.value for e in at.error]


def test_next_and_previous_step_through_the_list(recorded_run, page_script):
    store, _, _, _ = recorded_run
    queue = _queue(store)
    assert len(queue) >= 2
    at = _open(page_script, queue[0])
    assert at.session_state[review.IDX_KEY] == 0
    at.button(key="review_next").click().run()
    assert not at.exception
    assert at.session_state[review.IDX_KEY] == 1 and _current(at) == queue[1]
    at.button(key="review_prev").click().run()
    assert at.session_state[review.IDX_KEY] == 0
    assert at.button(key="review_prev").disabled


def test_reviewed_list_shows_the_verdict_and_allows_a_new_one(recorded_run, page_script):
    store, _, _, _ = recorded_run
    judged = recorded_run.seed["manual_run_ids"][1]  # judged wrong in the seed
    at = _open(page_script, judged)
    assert at.segmented_control(key=review.LIST_KEY).value == "reviewed"
    table = _table(at)
    assert list(table.columns[:3]) == ["Question", "Verdict", "Reviewed"]
    assert set(table["Verdict"]) <= {"Correct", "Partly correct", "Wrong"}
    assert len(table) == len(_reviewed(store))
    page = _html(at)
    assert "Marked wrong" in page and "Talks about attention, not about backpropagation" in page
    # a second verdict is history plus the one that counts
    at.segmented_control(key=review.verdict_key(judged)).set_value("correct").run()
    at.button(key=review.save_key(judged)).click().run()
    assert not at.exception
    assert store.get_answer_review(judged)["verdict"] == "correct"
    assert len(store.list_answer_reviews(run_id=judged, latest_only=False)) == 2


def test_switching_lists_opens_the_first_row(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    at.segmented_control(key=review.LIST_KEY).set_value("reviewed").run()
    assert not at.exception
    assert at.session_state[review.IDX_KEY] == 0
    assert _current(at) == _reviewed(store)[0]["run_id"]


def test_eval_answers_are_hidden_until_the_toggle_is_on(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    queue = _queue(store)
    eval_waiting = store.list_review_queue(eval_only=True)
    assert eval_waiting
    toggle = at.toggle(key=review.INCLUDE_EVAL_KEY)
    assert toggle.value is False and toggle.label == f"Include eval runs · {len(eval_waiting)}"
    toggle.set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    table = _table(at)
    assert len(table) == len(queue) + len(eval_waiting)
    assert "Eval" in list(table["Origin"])


def test_link_to_an_eval_answer_turns_the_toggle_on(recorded_run, page_script):
    store, _, _, _ = recorded_run
    eval_run = store.list_review_queue(eval_only=True)[0]["id"]
    at = _open(page_script, eval_run)
    assert at.toggle(key=review.INCLUDE_EVAL_KEY).value is True
    assert at.button(key=review.save_key(eval_run))


def test_a_run_without_an_answer_says_why(recorded_run, page_script):
    abstained = recorded_run.seed["run_ids"]["abstained"][0]
    at = _open(page_script, abstained)
    page = _html(at)
    assert "No answer to review" in page
    assert "No evidence found for this question" in page
    assert not [b for b in at.button if (b.key or "").startswith("review_save_")]


def test_legacy_post_pipeline_run_is_reviewed_on_its_drafted_answer(recorded_run, page_script):
    store, _, _, _ = recorded_run
    legacy = recorded_run.seed["legacy_run_ids"][0]
    at = _open(page_script, legacy)
    page = _html(at)
    assert "pi-prose" in page and "Dropout drops units at random (A. Author" not in page
    at.segmented_control(key=review.verdict_key(legacy)).set_value("correct").run()
    at.button(key=review.save_key(legacy)).click().run()
    assert not at.exception
    saved = store.get_answer_review(legacy)
    assert saved["verdict"] == "correct" and "dropout" in saved["answer_text"]


def test_nav_count_and_monitor_use_the_waiting_definition(recorded_run, page_script):
    from qa_agent.console import runs

    store, _, _, _ = recorded_run
    expected = len(_queue(store))
    assert runs.review_queue_count(store) == expected == store.count_review_queue()
    at = page_script("monitor").run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [link.label for link in at.page_link]
    assert f"{expected:,} answers waiting for review" in labels, labels
