"""Ask page (url_path demo): a question starts the real pipeline; a recorded
run reopens with ?run= and shows the verdict, the linked answer with its
final-check line and cited sources, with the machinery folded into "How this
answer was checked".

Offline: conftest.recorded_run (MockModel + replay cassettes, Langfuse
unconfigured, QA_AGENT_MOCK_MODELS=1). Owner mode is set per test with
QA_CONSOLE_OWNER=1; without it the page runs in public mode.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from qa_agent.console import access, runs
from qa_agent.console._pages import demo
from tests.unit.pipeline_stubs import REPLAY_QUESTION

ASK_NODES = ["plan", "retrieve", "draft", "verify", "final_check"]


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _step(store, run_id, seq, node, output, *, attempt=1, model="mock-draft", status="ok", error=None):
    store.add_run_step(run_id, seq=seq, node=node, attempt=attempt, started_at=_now(), finished_at=_now(),
                       elapsed_s=0.5, output=output, model=model, status=status, error=error)


def _open_check(at):
    """Open "How this answer was checked" (its body renders only when open)."""
    at.session_state[demo.CHECK_KEY] = True
    return at.run()


def test_demo_reopens_a_recorded_run(owner, recorded_run, page_script):
    _store, _index, _prompts, rid = recorded_run
    at = page_script("demo", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)

    # the masthead is the page's h1; the reopened question sits in the field
    assert '<h1 class="pi-title">QA Agent</h1>' in html
    assert at.text_input(key=demo.QUESTION_KEY).value
    # the verdict row: upright seal with the one claim count, one sentence
    assert "pi-seal verified" in html
    assert "3 of 3 claims supported" in html
    assert "Each claim was checked against the passage it cites." in html
    assert "Recorded answer (offline replay)" in html
    # the answer: citations renumbered and linked to the cited sources
    assert 'href="#ref-1"' in html and 'href="#ref-2"' in html and 'href="#ref-3"' in html
    assert "[7e4ca3e4b800]" not in html
    assert "Sources cited · 3" in html
    assert html.count('class="pi-ref" id="ref-') == 3
    # the final-check line sits between the answer and its sources
    assert ("Final check: completeness 1.00 (5 of 5 concepts) · no contradictions · every sentence cited"
            in html)
    assert html.index("pi-checkline") < html.index("Sources cited")
    # operator facts are folded away: no rail, run id, tiles or ledger yet
    assert "pi-rail" not in html and rid[:8] not in html
    assert "pi-readout" not in html and "pi-ledger" not in html
    assert "pi-galley" not in html
    labels = [e.label for e in at.expander]
    assert "All passages retrieved (7)" in labels and "How this answer was checked" in labels
    # owner mode: one workbench link, carrying the run
    assert [p.value for p in at.page_link] == [demo.WORKBENCH_LABEL]
    assert at.page_link[0].proto.query_string == f"run={rid}"

    # the check: rail (ending at the final check), run header, readouts, ledger
    at = _open_check(at)
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-rail read" in html and "pi-stop verified" in html and "pi-stop done" in html
    assert "Final check: Done" in html and "Compose" not in html and "Approve" not in html
    assert rid[:8] in html
    assert "Faithfulness" in html and "Relevance" in html and "gate ≥ 0.95" in html
    assert "Completeness" in html and "gate ≥ 0.50" in html
    assert "pi-ledger" in html and "pi-galley" not in html and "pi-approval" not in html
    assert "answered" in html.lower()
    assert "Rewritten once" not in _text(at)

    # all passages, cited first with their [n] but without a second anchor
    at.session_state[demo.PASSAGES_KEY] = True
    at.run()
    html = _html(at)
    assert html.count('class="pi-ref"') == 3 + 7
    assert html.count('id="ref-') == 3


def test_demo_question_starts_the_real_process(recorded_run, page_script):
    store, _index, _prompts, rid = recorded_run
    at = page_script("demo", timeout=180).run()
    assert not at.exception
    assert not at.page_link and not at.expander  # public, nothing current: the form only
    assert at.button(key=demo.SUBMIT_KEY).label == "Get a cited answer"

    at.text_input(key=demo.QUESTION_KEY).set_value(REPLAY_QUESTION)
    at.button(key=demo.SUBMIT_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]

    new = at.session_state[runs.RUN_KEY]
    assert new and new != rid
    assert at.query_params["run"] == new
    assert new in at.session_state[access.SESSION_RUNS_KEY]  # public ?run= may reopen it
    run = store.get_run(new)
    assert run["status"] == "answered" and run["mode"] == "replay" and run["origin"] == "manual"
    assert run["answer"]
    assert [s["node"] for s in store.get_run_steps(new)] == ASK_NODES
    # no operator timeline on the public page; the rail left with the run
    assert not at.status
    html = _html(at)
    assert "pi-rail" not in html
    assert "pi-seal verified" in html and "pi-animate" in html
    assert at.text_input(key=demo.QUESTION_KEY).value == REPLAY_QUESTION
    # public mode: no run settings, no workbench link
    assert "Run settings" not in [e.label for e in at.expander]
    assert not at.toggle and not at.page_link

    # a later rerun (no click) keeps showing the same run from the store, without the set-down
    at.run()
    assert not at.exception
    html = _html(at)
    assert "pi-seal verified" in html and "pi-animate" not in html
    assert not at.status


def test_demo_empty_submit_asks_for_a_question(recorded_run, page_script):
    at = page_script("demo").run()
    at.button(key=demo.SUBMIT_KEY).click().run()
    assert not at.exception
    assert "Type a question first." in _text(at)
    assert runs.RUN_KEY not in at.session_state


def test_demo_public_mode_does_not_open_other_runs(recorded_run, page_script):
    at = page_script("demo", recorded_run.run_id).run()
    assert not at.exception
    assert "pi-seal" not in _html(at) and not at.expander and not at.page_link


def test_demo_owner_run_settings(owner, recorded_run, page_script):
    at = page_script("demo").run()
    assert not at.exception
    assert [e.label for e in at.expander] == ["Run settings"]
    toggle = at.toggle(key=demo.OFFLINE_KEY)
    assert toggle.label == demo.OFFLINE_LABEL and toggle.value is True and toggle.disabled
    assert "MockModel" in _text(at)


def test_demo_shows_an_abstention_with_its_reason(owner, recorded_run, page_script):
    abstained = recorded_run.seed["run_ids"]["abstained"][0]
    at = page_script("demo", abstained).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-seal abstained" in html and "Not enough evidence" in html
    assert "did not support an answer to this question" in html
    # no empty answer box and no empty list
    assert "pi-prose" not in html and "Sources cited" not in html
    assert "All passages retrieved" not in " ".join(e.label for e in at.expander)
    at = _open_check(at)
    assert not at.exception
    assert "No evidence found for this question" in _text(at)
    # a legacy run (no step record) says so instead of drawing a fake rail
    assert "No process record" in _html(at)
    assert [p.value for p in at.page_link] == [demo.WORKBENCH_LABEL]


def test_demo_rewrite_and_failed_step(owner, recorded_run, page_script):
    store = recorded_run.store
    rid = store.create_run("Why <b>is</b> the sky blue?", mode="replay")
    _step(store, rid, 1, "plan", {"search_terms": ["sky"], "plan": {}, "fallback": False})
    _step(store, rid, 2, "retrieve", {"passage_ids": [], "ranked": [], "retrieved_count": 0}, model=None)
    _step(store, rid, 3, "draft", {"draft": "Rayleigh scattering.", "cited_passage_ids": []})
    _step(store, rid, 4, "verify", {"claims": [{"claim": "Rayleigh", "verdict": "not_found"}],
                                    "faithfulness": 0.0, "verification_passed": False}, model="mock-verify")
    _step(store, rid, 5, "draft", {"draft": "Rayleigh scattering of <i>sunlight</i>.", "cited_passage_ids": [],
                                   "feedback_applied": True}, attempt=2)
    _step(store, rid, 6, "verify", {}, attempt=2, model="mock-verify", status="error", error="boom")
    store.finish_run(rid, "failed", reason="RuntimeError: boom", duration_s=3.0)

    at = page_script("demo", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    # no seal; a plain error that says no answer was given
    assert "pi-seal" not in _html(at)
    assert [e.proto.title for e in at.error] == ["The run stopped before an answer was ready"]
    assert "No answer was given." in at.error[0].value

    at = _open_check(at)
    assert not at.exception
    html = _html(at)
    assert "Rewritten once" in _text(at)
    assert "pi-stop failed" in html  # the verify step failed
    assert "<b>is</b>" not in html  # the question is escaped
    assert "RuntimeError: boom" in _text(at)


def test_demo_unknown_run_is_idle(owner, recorded_run, page_script):
    at = page_script("demo", "no-such-run").run()
    assert not at.exception
    assert "pi-rail" not in _html(at) and "pi-seal" not in _html(at)
    assert not at.page_link


def test_renumber_links_each_citation():
    numbering = {"aaa": 1, "bbb": 2}
    assert demo._renumber("x [aaa, bbb] y [bbb] z [ccc]", numbering) == "x [1][2] y [2] z [ccc]"


def test_demo_check_panel_names_the_models_that_answered(owner, recorded_run, page_script):
    _store, _index, _prompts, rid = recorded_run
    at = _open_check(page_script("demo", rid).run())
    assert not at.exception, [e.value for e in at.exception]
    line = next(c.value for c in at.caption if c.value.startswith("Models: "))
    assert "Draft page-test" in line and "Verify page-test" in line and "Final check page-test" in line
    assert "Post" not in line
    assert "gemini" not in line  # never the configured default


def test_demo_shows_the_retrieval_note_once(owner, recorded_run, page_script):
    store = recorded_run.store
    rid = store.create_run("A replay question with no recording", mode="replay")
    note = "No recording exists for these searches, so nothing was retrieved <offline>."
    _step(store, rid, 1, "plan", {"search_terms": ["x"], "plan": {}, "fallback": False})
    _step(store, rid, 2, "retrieve", {"passage_ids": [], "ranked": [], "retrieved_count": 0,
                                      "retrieval_note": note}, model=None)
    _step(store, rid, 3, "verify", {"claims": [], "abstain": True,
                                    "abstain_reason": "No evidence found for this question"},
          model="mock-verify")
    store.finish_run(rid, "abstained", reason="No evidence found for this question", duration_s=1.0)
    at = page_script("demo", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert html.count("No recording exists for these searches") == 1
    assert "&lt;offline&gt;" in html and "<offline>" not in html


def test_demo_final_check_failure_says_so(owner, recorded_run, page_script):
    """An answer whose claims held but whose final check failed abstains with
    its own seal line and the check's reason in the folded panel."""
    failed = recorded_run.seed["final_check_failed_ids"][0]
    at = page_script("demo", failed).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-seal abstained" in html and "Final check failed" in html
    assert "did not pass the final check" in html
    assert "pi-prose" not in html
    at = _open_check(at)
    assert not at.exception
    assert "Final answer check failed" in _text(at)


def test_demo_legacy_post_run_reads_as_answered(owner, recorded_run, page_script):
    """A run of the retired post pipeline (raw status awaiting_approval) shows
    its drafted answer as answered, with no post furniture."""
    legacy = recorded_run.seed["legacy_run_ids"][0]
    at = page_script("demo", legacy).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-seal verified" in html and "pi-prose" in html
    assert "Dropout drops units" not in html  # the old post text is never shown
    at = _open_check(at)
    html = _html(at)
    assert "pi-galley" not in html and "Awaiting approval" not in html
