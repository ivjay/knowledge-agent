"""Test page: step mode drives graph.StepRunner and records run_steps like a streamed run."""

from __future__ import annotations

from qa_agent.graph import STOPPED_REASON
from tests.unit.pipeline_stubs import REPLAY_QUESTION

STEP_KEY = "qa_step_runner"


def _start(page_script, run_id):
    at = page_script("test_page", run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    # The question and Start step run share a form: the value is sent with the submit.
    at.text_input(key="test_step_question").input(REPLAY_QUESTION)
    at.button(key="test_step_start").click().run()
    assert not at.exception, [e.value for e in at.exception]
    runner = at.session_state[STEP_KEY]
    return at, runner.run_id


def test_step_mode_start_and_next_write_run_steps(recorded_run, page_script):
    store, _, _, recorded = recorded_run
    at, run_id = _start(page_script, recorded)
    assert run_id != recorded
    assert at.session_state["qa_run_id"] == run_id
    assert store.get_run(run_id)["mode"] == "step"
    assert store.get_run_steps(run_id) == []

    at.button(key="test_step_next").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [s["node"] for s in store.get_run_steps(run_id)] == ["plan"]
    assert 'data-kind="term"' in "\n".join(h.value for h in at.html)  # runs.render_step of the plan row
    assert "search_terms" in "\n".join(str(j.value) for j in at.json)  # the state keys plan changed

    for _ in range(10):
        if at.button(key="test_step_next").disabled:
            break
        at.button(key="test_step_next").click().run()
        assert not at.exception, [e.value for e in at.exception]
    nodes = [s["node"] for s in store.get_run_steps(run_id)]
    assert nodes[:3] == ["plan", "retrieve", "draft"]
    assert nodes[-1] == "final_check"
    assert store.get_run(run_id)["status"] == "answered"
    assert store.get_run(run_id)["answer"]
    assert at.button(key="test_step_next").disabled


def test_step_mode_stop_halts_the_run(recorded_run, page_script):
    store, _, _, recorded = recorded_run
    at, run_id = _start(page_script, recorded)
    at.button(key="test_step_next").click().run()
    at.button(key="test_step_stop").click().run()
    assert not at.exception, [e.value for e in at.exception]
    run = store.get_run(run_id)
    assert run["status"] == "halted"
    assert run["status_reason"] == STOPPED_REASON
    assert [s["node"] for s in store.get_run_steps(run_id)] == ["plan"]
    assert at.button(key="test_step_next").disabled


def test_parse_report_reads_pytest_verbose_output():
    from qa_agent.console._pages.test_page import _parse_report

    out = (
        "tests/unit/test_plan.py::test_a PASSED [ 50%]\n"
        "tests/unit/test_plan.py::test_b FAILED [100%]\n"
        "=================================== FAILURES ===================================\n"
        "___________________________________ test_b ___________________________________\n"
        "assert 1 == 2\n"
        "========================= 1 failed, 1 passed in 0.12s ==========================\n"
    )
    report = _parse_report(out, "", 1)
    assert [r.status for r in report.results] == ["PASSED", "FAILED"]
    assert report.counts == {"failed": 1, "passed": 1}
    assert report.duration == 0.12
    assert report.traceback_for(report.results[1]) == "assert 1 == 2"


_PYTEST_OUT = (
    "tests/unit/test_plan.py::test_a PASSED [ 33%]\n"
    "tests/unit/test_verify.py::test_b FAILED [ 66%]\n"
    "tests/unit/test_config.py::test_c PASSED [100%]\n"
    "=================================== FAILURES ===================================\n"
    "___________________________________ test_b ___________________________________\n"
    "assert 1 == 2\n"
    "==================== 1 failed, 2 passed in 0.12s ====================\n"
)


def _page_text(at) -> str:
    parts = [h.value for h in at.html] + [c.value for c in at.caption] + [m.value for m in at.markdown]
    return "\n".join(parts)


def test_tests_page_copy_and_controls_before_a_run(recorded_run, page_script):
    _, _, _, recorded = recorded_run
    at = page_script("test_page", recorded).run()
    assert not at.exception, [e.value for e in at.exception]
    text = _page_text(at)
    assert "<h1>Tests</h1>" in text
    assert "No test run yet" in text
    for word in ("desk", "station", "rail", "StepRunner"):
        assert word not in text.replace("pi-rail", "")
    # Next and Stop appear only once a step run has started; Start is always enabled.
    keys = {b.key for b in at.button}
    assert "test_step_next" not in keys and "test_step_stop" not in keys
    assert not at.button(key="test_step_start").disabled
    at.button(key="test_step_start").click().run()
    assert [e.value for e in at.error] == ["Type a question first."]
    assert STEP_KEY not in at.session_state


def test_run_tests_needs_owner_mode(recorded_run, page_script, monkeypatch):
    import subprocess

    from qa_agent.console import access

    def no_pytest(*args, **kwargs):  # pragma: no cover - only runs when the page misbehaves
        raise AssertionError("pytest ran without owner mode")

    monkeypatch.setattr(access, "is_owner", lambda: False)
    monkeypatch.setattr(subprocess, "run", no_pytest)
    _, _, _, recorded = recorded_run
    at = page_script("test_page", recorded).run()
    at.button(key="test_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("owner mode" in e.value for e in at.error)


def test_run_tests_reports_per_stage_and_keeps_the_report(recorded_run, page_script, monkeypatch):
    import subprocess

    from qa_agent.console import access

    monkeypatch.setattr(access, "is_owner", lambda: True)
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout=_PYTEST_OUT, stderr=""))
    _, _, _, recorded = recorded_run
    at = page_script("test_page", recorded).run()
    at.button(key="test_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(e.proto.body == "pytest exited with code 1. Failing files are listed first below." for e in at.error)
    stages = next(h.value for h in at.html if "Test results per pipeline stage" in h.value)
    assert 'pi-mark contradicted">Failed<' in stages  # verify
    assert 'pi-mark supported">Passed<' in stages     # plan
    assert 'pi-mark pending">Not run<' in stages
    # The failing file opens with its traceback; the full output renders only when opened.
    assert any(c.value == "assert 1 == 2" for c in at.code)
    assert not any("1 failed, 2 passed" in c.value for c in at.code)
    # The report survives a rerun (an expander toggle reruns the page).
    at.run()
    assert any("Test results per pipeline stage" in h.value for h in at.html)


def test_stage_results_take_the_result_of_their_files():
    from qa_agent.console._pages.test_page import _parse_report, _stage_results

    rows = {r["stage"]: r for r in _stage_results(_parse_report(_PYTEST_OUT, "", 1))}
    assert (rows["plan"]["word"], rows["plan"]["counts"]) == ("Passed", "1 passed")
    assert (rows["verify"]["verdict"], rows["verify"]["counts"]) == ("contradicted", "1 failed")
    assert rows["retrieve"]["word"] == "Not run"
    assert rows["final_check"]["word"] == "Not run"
    assert set(rows) == {"plan", "retrieve", "draft", "verify", "final_check"}
