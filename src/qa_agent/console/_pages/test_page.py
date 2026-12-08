"""Tests page: run the pytest suite, and step one question through the pipeline.

Two sections:

* **Test suite.** The unit and replay tests run in a subprocess exactly as
  before (``python -m pytest --tb=short -v``, ``SCHOLAR_TEST_MODE`` taken
  from the mode control, an optional ``-k`` filter), only in owner mode.
  The verbose output is parsed into readouts, one result per pipeline stage
  (a verdict mark with its word, from the files that test that stage), and
  one expander per test file with failing tests in contradicted ink beside
  their short traceback. The report is kept in session state, so the
  expanders can render their bodies only when open.
* **Step through one question.** graph.StepRunner (LangGraph InMemorySaver,
  interrupt before every node) kept in ``st.session_state["qa_step_runner"]``:
  the form's Start step run creates the run, Next runs exactly one node, Stop
  finishes it as halted. Each stepped node is written to run_steps like a
  streamed run and rendered with ``runs.render_step``, so Observe and RAG
  open the same run. Models and source mode come from
  ``runs.model_controls``. The last node is the final answer check.

Presentation follows the Paper & Ink design system (``qa_agent.console.ui``).
Test names, tracebacks and node output are data: they reach HTML only
through the ``ui`` helpers (which escape) or :func:`html.escape`, or are
shown in ``st.code``.
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import streamlit as st

from qa_agent.config import PROJECT_ROOT
from qa_agent.console import access, runs, ui

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PYTEST_TIMEOUT = 600          # seconds: the full suite takes minutes
_FULL_OUTPUT_HEIGHT = 420      # px: the full log scrolls instead of growing the page
_PREVIEW_CHARS = 300           # strings in the state-change preview
_PREVIEW_ITEMS = 20            # list items in the state-change preview

# Which test files cover which pipeline stage. Files not listed here test
# the whole pipeline (config, env check, graph, models, eval runner,
# Langfuse tracing, monitor, learn/guide) and appear under Results by file only.
_STAGE_OF: dict[str, str] = {
    "test_plan": "plan",
    "test_scholar": "retrieve",
    "test_retrieve": "retrieve",
    "test_index": "retrieve",
    "test_store": "retrieve",
    "test_factcheck": "retrieve",
    "test_harness": "retrieve",
    "test_library": "retrieve",
    "test_draft": "draft",
    "test_verify": "verify",
    "test_support_all": "verify",
    "test_final_check": "final_check",
}

# pytest -v progress line: "tests/unit/test_x.py::test_y[param] PASSED [ 12%]"
_RESULT_RE = re.compile(
    r"^(?P<node>\S+\.py::\S.*?)\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b"
)
# Section rules: "===== FAILURES =====", "===== 120 passed, 2 skipped in 12.34s ====="
_RULE_RE = re.compile(r"^={3,}\s(?P<text>.*?)\s={3,}$")
_COUNT_RE = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?)\b")
_DURATION_RE = re.compile(r"\bin ([\d.]+)s\b")
# Traceback block header: "______ test_name ______" / "______ ERROR at setup of test_name ______"
_BLOCK_RE = re.compile(r"^_{3,}\s(?P<title>.+?)\s_{3,}$")

_BAD = ("FAILED", "ERROR")
_VERDICT_OF = {
    "PASSED": "supported",
    "FAILED": "contradicted",
    "ERROR": "contradicted",
    "SKIPPED": "pending",
    "XFAIL": "pending",
    "XPASS": "not_found",
}

_RUNNER_KEY = "qa_step_runner"  # the live graph.StepRunner (its checkpoints live in it)
_LAST_KEY = "qa_step_last"      # {node, keys, update preview} of the last Next
_ERROR_KEY = "qa_step_error"    # {node, error} when the last Next raised
_REPORT_KEY = "qa_test_report"  # {report, mode, nonce, command} of the last pytest run


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def render() -> None:
    """Draw the page.

    Self-contained on purpose: ``AppTest.from_function(render)`` copies only
    this function's source into a fresh module, so the module-level imports
    are not there. Importing the page module and delegating keeps the page
    runnable both from the shell and under that harness.
    """
    from qa_agent.console._pages.test_page import _render

    _render()


def _render() -> None:
    ui.page_header(
        "Tests",
        deck="Run pytest in replay or record mode and see results per pipeline stage, or step one "
        "question through the pipeline one node at a time.",
    )
    _render_suite_section()
    _render_step_section()


# ---------------------------------------------------------------------------
# Section 1: the test suite
# ---------------------------------------------------------------------------


def _render_suite_section() -> None:
    ui.section(
        "Test suite",
        caption="Replay reads recorded cassettes and needs no network. Record makes live calls and "
        "saves cassettes.",
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        mode = st.segmented_control(
            "Test mode",
            ["replay", "record"],
            default="replay",
            format_func=str.capitalize,
            help="Replay runs offline from cassettes; record calls the live APIs and saves cassettes.",
            key="test_mode",
        ) or "replay"
        test_filter = st.text_input(
            "Test filter (pytest -k)",
            placeholder="test_scholar or test_config",
            help="A pytest -k expression; leave empty to run every test.",
            key="test_filter",
        )
        clicked = st.button("Run tests", type="primary", icon=":material/play_arrow:", key="test_run")

    st.caption(
        "Injection resistance is scored by the eval runner on the five planted-instruction "
        "questions (Evaluations page), not by pytest."
    )

    if clicked:
        try:
            access.require_owner("Running the test suite")
        except access.OwnerRequired as exc:
            st.error(str(exc), title="Owner mode needed")
        else:
            _run_suite(mode, test_filter)

    last = st.session_state.get(_REPORT_KEY)
    if last is None:
        ui.empty_state(
            "No test run yet",
            "Results show per stage (plan, retrieve, draft…), and each test file opens to its output.",
        )
        return
    _render_report(last["report"], last["mode"], last["nonce"], last["command"])


def _run_suite(mode: str, test_filter: str) -> None:
    """Run pytest in a subprocess (as before) and keep the parsed report in session state."""
    cmd = [sys.executable, "-m", "pytest", "--tb=short", "-v"]
    if test_filter:
        cmd.extend(["-k", test_filter])
    env = {**os.environ, "SCHOLAR_TEST_MODE": mode}

    started = time.monotonic()
    with st.status(f"Running pytest · {mode} mode", type="step", expanded=False) as step:
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(PROJECT_ROOT),
                env=env,
                timeout=_PYTEST_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            step.update(label=f"pytest stopped after {_PYTEST_TIMEOUT}s", state="error")
            st.error(
                "Narrow the filter, or run `uv run pytest` in a terminal.",
                title=f"pytest did not finish within {ui.fmt_duration(_PYTEST_TIMEOUT)}",
            )
            return
        elapsed = time.monotonic() - started
        step.update(
            label=f"pytest finished · exit code {result.returncode} · {ui.fmt_duration(elapsed)}",
            state="complete" if result.returncode == 0 else "error",
        )

    previous = st.session_state.get(_REPORT_KEY) or {}
    st.session_state[_REPORT_KEY] = {
        "report": _parse_report(result.stdout, result.stderr, result.returncode),
        "mode": mode,
        "nonce": int(previous.get("nonce") or 0) + 1,  # fresh expander keys for each run
        "command": f"{' '.join(cmd[1:])} · SCHOLAR_TEST_MODE={mode} · {ui.fmt_duration(elapsed)} wall clock",
    }


@dataclass
class _TestResult:
    """One line of pytest -v output: a node id and its outcome."""

    node: str
    status: str

    @property
    def file(self) -> str:
        return self.node.split("::", 1)[0].replace("\\", "/")

    @property
    def stem(self) -> str:
        return self.file.rsplit("/", 1)[-1].removesuffix(".py")

    @property
    def name(self) -> str:
        return self.node.split("::", 1)[1] if "::" in self.node else self.node

    @property
    def short(self) -> str:
        """The last component (function[param]), as pytest titles its traceback block."""
        return self.name.rsplit("::", 1)[-1]


@dataclass
class _Report:
    """What the page reads out of one pytest run."""

    returncode: int
    stdout: str
    stderr: str
    results: list[_TestResult] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    duration: float | None = None
    summary: str = ""
    blocks: dict[str, str] = field(default_factory=dict)

    @property
    def ran(self) -> int:
        return len(self.results)

    def tally(self) -> Counter[str]:
        return Counter(r.status for r in self.results)

    def traceback_for(self, result: _TestResult) -> str | None:
        """The --tb=short block for a failing test, matched by its block title."""
        for title, text in self.blocks.items():
            if title == result.short or title.endswith(" " + result.short) or title.endswith("of " + result.short):
                return text
        return None


def _parse_report(stdout: str, stderr: str, returncode: int) -> _Report:
    """Read results, the summary line and the FAILURES / ERRORS blocks from pytest -v output."""
    report = _Report(returncode, stdout, stderr)
    in_blocks = False
    title: str | None = None
    lines: list[str] = []

    def close() -> None:
        nonlocal title, lines
        if title is not None:
            report.blocks[title] = "\n".join(lines).strip()
        title, lines = None, []

    for line in stdout.splitlines():
        rule = _RULE_RE.match(line)
        if rule:
            close()
            text = rule.group("text")
            in_blocks = text in ("FAILURES", "ERRORS")
            duration = _DURATION_RE.search(text)
            if duration:
                report.summary = text
                report.duration = float(duration.group(1))
                for m in _COUNT_RE.finditer(text):
                    key = m.group(2)
                    key = "errors" if key.startswith("error") else "warnings" if key.startswith("warning") else key
                    report.counts[key] = report.counts.get(key, 0) + int(m.group(1))
            continue
        if in_blocks:
            block = _BLOCK_RE.match(line)
            if block:
                close()
                title = block.group("title")
            elif title is not None:
                lines.append(line)
            continue
        m = _RESULT_RE.match(line)
        if m:
            report.results.append(_TestResult(m.group("node"), m.group("status")))
    close()
    return report


def _stage_results(report: _Report) -> list[dict]:
    """Each pipeline stage takes the result of the test files that cover it.

    One dict per stage: ``stage``, ``verdict`` (a verdict key for ``ui.mark``),
    ``word`` ("Passed", "Failed", "Not run") and ``counts`` ("12 passed · 1 failed").
    """
    per: dict[str, Counter[str]] = {stage: Counter() for stage in ui.STAGES}
    for r in report.results:
        stage = _STAGE_OF.get(r.stem)
        if stage:
            per[stage][r.status] += 1

    rows = []
    for stage in ui.STAGES:
        c = per[stage]
        failed = c["FAILED"] + c["ERROR"]
        passed = c["PASSED"]
        ran = sum(c.values())
        if failed:
            verdict, word = "contradicted", "Failed"
        elif ran == 0:
            verdict, word = "pending", "Not run"
        else:
            verdict, word = "supported", "Passed"
        counts = []
        if passed:
            counts.append(f"{passed:,} passed")
        if failed:
            counts.append(f"{failed:,} failed")
        if c["SKIPPED"]:
            counts.append(f"{c['SKIPPED']:,} skipped")
        rows.append({"stage": stage, "verdict": verdict, "word": word, "counts": " · ".join(counts)})
    return rows


def _stage_table(rows: list[dict]) -> str:
    """Stage, verdict mark with its word, and the counts; one row per stage (escaped here)."""
    cells = []
    for row in rows:
        cells.append(
            f'<span style="font-family:var(--sans);font-weight:600;color:var(--ink)">'
            f"{html.escape(row['stage'].replace('_', ' ').capitalize())}</span>"
            f"<span>{ui.mark(row['verdict'], row['word'])}</span>"
            f'<span style="color:var(--ink-soft);min-width:0;overflow-wrap:anywhere">'
            f"{html.escape(row['counts'])}</span>"
        )
    return (
        '<div role="table" aria-label="Test results per pipeline stage" '
        'style="display:grid;grid-template-columns:max-content max-content minmax(0,1fr);'
        "gap:0.25rem 1.5rem;align-items:baseline;font-family:var(--sans);font-size:var(--fs-small);"
        'padding:0.5rem 0;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)">'
        + "".join(cells)
        + "</div>"
    )


def _render_report(report: _Report, mode: str, nonce: int, command: str) -> None:
    t = report.tally()
    passed, failed, errors, skipped = t["PASSED"], t["FAILED"], t["ERROR"], t["SKIPPED"]

    if report.returncode == 0:
        st.success(f"pytest exited with code 0 in {mode} mode.", title="All tests passed",
                   icon=":material/check_circle:")
    elif report.returncode == 5:
        st.error("pytest exited with code 5. Check the filter expression.", title="No tests collected",
                 icon=":material/error:")
    else:
        st.error(f"pytest exited with code {report.returncode}. Failing files are listed first below.",
                 title="Tests failed", icon=":material/error:")

    ui.gate_readouts(
        [
            {"label": "Passed", "value": passed, "note": f"of {report.ran:,} run"},
            {
                "label": "Failed",
                "value": failed + errors,
                "gate": 0,
                "higher_is_better": False,
                "scale": max(report.ran, 1),
                "note": f"gate 0 · incl. {ui.fmt_count(errors, 'error')}" if errors else "gate 0",
            },
            {"label": "Skipped", "value": skipped, "note": "no result"},
            {"label": "Duration", "value": report.duration, "fmt": ui.fmt_duration, "note": f"{mode} mode"},
        ]
    )

    if not report.results:
        ui.empty_state(
            "No test results in the output",
            "pytest printed no PASSED or FAILED lines. Open Full output below to see why.",
        )
    else:
        ui.section("Results by stage")
        st.html(_stage_table(_stage_results(report)))
        st.caption(
            "A stage takes the result of the test files that cover it. Files that test the whole "
            "pipeline (config, graph, models, eval runner) are listed only under Results by file."
        )
        ui.section("Results by file")
        _file_steps(report, nonce)

    box = st.expander("Full output", icon=":material/terminal:", key=f"test_output_{nonce}", on_change="rerun")
    if box.open:
        with box:
            st.caption(command)
            st.code(report.stdout + report.stderr, language="text", height=_FULL_OUTPUT_HEIGHT)


def _slug(text: str) -> str:
    return re.sub(r"\W+", "_", text).strip("_")


def _file_steps(report: _Report, nonce: int) -> None:
    """One expander per test file, failing files first and open; bodies render only when open."""
    by_file: dict[str, list[_TestResult]] = {}
    for r in report.results:
        by_file.setdefault(r.file, []).append(r)

    def order(item: tuple[str, list[_TestResult]]) -> tuple[int, str]:
        path, results = item
        return (0 if any(r.status in _BAD for r in results) else 1, path)

    for path, results in sorted(by_file.items(), key=order):
        c = Counter(r.status for r in results)
        bad = c["FAILED"] + c["ERROR"]
        label = f"`{path.rsplit('/', 1)[-1]}` · {c['PASSED']} passed"
        if bad:
            label += f" · {bad} failed"
        if c["SKIPPED"]:
            label += f" · {c['SKIPPED']} skipped"
        box = st.expander(
            label,
            expanded=bool(bad),
            type="step",
            icon=":material/cancel:" if bad else ":material/check_circle:",
            key=f"test_file_{nonce}_{_slug(path)}",
            on_change="rerun",
        )
        if not box.open:
            continue
        with box:
            failing = [r for r in results if r.status in _BAD]
            for r in failing:
                st.html(_test_list([r]))
                tb = report.traceback_for(r)
                if tb:
                    st.code(tb, language="text", wrap_lines=True)
            rest = [r for r in results if r.status not in _BAD]
            if rest:
                st.html(_test_list(rest))


def _test_list(results: list[_TestResult]) -> str:
    """Test names in mono, each with its verdict mark and word; escaped here, not at call sites."""
    words = {"PASSED": "Passed", "FAILED": "Failed", "ERROR": "Error", "SKIPPED": "Skipped",
             "XFAIL": "Expected fail", "XPASS": "Unexpected pass"}
    items = []
    for r in results:
        verdict = _VERDICT_OF.get(r.status, "pending")
        colour = {
            "contradicted": "var(--contradicted)",
            "pending": "var(--ink-soft)",
            "not_found": "var(--not-found)",
        }.get(verdict, "var(--ink)")
        weight = "600" if verdict == "contradicted" else "400"
        name = html.escape(r.name, quote=True)
        items.append(
            '<span style="display:flex;align-items:baseline;gap:0.5rem;min-width:0">'
            f'{ui.mark(verdict, words.get(r.status, r.status.capitalize()))}'
            f'<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:var(--mono);'
            f'color:{colour};font-weight:{weight}" title="{name}">{name}</span></span>'
        )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,320px),1fr));'
        'gap:0.25rem 1rem;font-size:0.8rem;font-variant-ligatures:none">'
        + "".join(items)
        + "</div>"
    )


# ---------------------------------------------------------------------------
# Section 2: step through one question
# ---------------------------------------------------------------------------


def _render_step_section() -> None:
    ui.section("Step through one question")
    runner = st.session_state.get(_RUNNER_KEY)
    active = runner is not None and runner.status is None
    next_node = runner.next_node() if active else None

    st.caption(
        "Type a question and press Start step run. The run pauses before every node: each Run button "
        "runs the next node, and Stop run ends the run as halted. Each node is recorded like a streamed "
        "run, so Observe and RAG open it too. An answer that passes the final check waits on Answer review."
    )
    cfg = runs.model_controls("test", allow_record=True)
    with st.form("test_step_form", border=False):
        question = st.text_input(
            "Question",
            placeholder="How does dropout regularise a neural network?",
            key="test_step_question",
            disabled=active,
        )
        start = st.form_submit_button("Start step run", type="primary", icon=":material/play_arrow:",
                                      key="test_step_start")
        if start and active:
            st.error("Stop the current step run before starting another.", icon=":material/error:")
            start = False
        elif start and not (question or "").strip():
            st.error("Type a question first.", icon=":material/error:")
            start = False

    step = stop = reset = False
    if runner is not None:  # Next and Stop appear once a run has started
        with st.container(horizontal=True, vertical_alignment="center"):
            step = st.button(f"Run {next_node}" if next_node else "Run next node", icon=":material/skip_next:",
                             key="test_step_next", disabled=next_node is None)
            stop = st.button("Stop run", icon=":material/stop:", key="test_step_stop", disabled=not active)
            reset = st.button("Clear run", type="secondary", icon=":material/restart_alt:", key="test_step_reset",
                              disabled=active)

    if start:
        _start_runner(question.strip(), cfg)
        st.rerun()
    if step and active:
        _step_runner(runner, next_node)
        st.rerun()
    if stop and active:
        runner.stop()
        st.rerun()
    if reset:
        for key in (_RUNNER_KEY, _LAST_KEY, _ERROR_KEY):
            st.session_state.pop(key, None)
        st.rerun()

    if runner is not None:
        _render_runner(runner, next_node)


def _start_runner(question: str, cfg: runs.RunConfig) -> None:
    from qa_agent.graph import StepRunner

    res = runs.resources()
    draft_model, verify_model = runs.build_models(cfg)
    runner = StepRunner(question, draft_model, runs.build_scholar(cfg), res.store, res.index,
                        res.prompt_store, verify_model=verify_model, mode="step")
    st.session_state[_RUNNER_KEY] = runner
    st.session_state.pop(_LAST_KEY, None)
    st.session_state.pop(_ERROR_KEY, None)
    runs.set_current_run(runner.run_id)
    runner.start()  # None when the kill switch halted the run


def _step_runner(runner, node: str | None) -> None:
    """Run exactly one node; remember the state keys it changed, or the error."""
    try:
        with st.spinner(f"Running {node or 'the next node'}…"):
            result = runner.next()
    except Exception as exc:  # noqa: BLE001 - the run row records the failure; shown in place
        st.session_state[_ERROR_KEY] = {"node": node, "error": f"{type(exc).__name__}: {exc}"[:600]}
        return
    st.session_state.pop(_ERROR_KEY, None)
    if result is not None:
        done, update = result
        st.session_state[_LAST_KEY] = {"node": done, "keys": sorted(update or {}), "update": _preview(update or {})}


def _render_runner(runner, next_node: str | None) -> None:
    store = runs.resources().store
    run = store.get_run(runner.run_id) or {}
    status = run.get("status") or "pending"
    steps = store.get_run_steps(runner.run_id)

    meta = [ui.ident(runner.run_id, "run"), runs.status_badge(status, run.get("origin"))]
    if next_node:
        meta.append(f"<span>Next node: {html.escape(next_node)}</span>")
    st.html('<div class="pi-ref-m">' + " · ".join(meta) + "</div>")
    ui.pipeline_rail(*_rail(steps, next_node, runner.status))

    error = st.session_state.get(_ERROR_KEY)
    if error:
        st.error(error["error"], title=f"{error.get('node') or 'The node'} raised")
    if runner.status == "halted":
        st.warning(run.get("status_reason") or "The run was halted.", title="Halted")
    elif runner.status and run.get("status_reason"):
        st.caption(str(run["status_reason"]))  # the status itself is the mark in the line above

    last = st.session_state.get(_LAST_KEY)
    if last:
        st.caption(f"State keys {last['node']} changed: " + (", ".join(last["keys"]) or "none"))
        st.json(last["update"], expanded=False)

    if steps:
        total = sum(float(s.get("elapsed_s") or 0.0) for s in steps)
        st.caption(f"{_plural(len(steps), 'node')} recorded · {ui.fmt_duration(total)} of node time")
        for i, s in enumerate(steps):
            node_status = s.get("status") or "ok"
            label = runs.step_label(s["node"], int(s.get("attempt") or 1), s.get("elapsed_s"), s.get("model"),
                                    status=node_status)
            # The key carries the step count, so the newest node opens after each Next.
            box = st.expander(label, expanded=i == len(steps) - 1, type="step",
                              icon=":material/error:" if node_status == "error" else ":material/check_circle:",
                              key=f"test_node_{runner.run_id}_{len(steps)}_{i}", on_change="rerun")
            if box.open:
                with box:
                    runs.render_step(s["node"], s.get("output") or {}, attempt=int(s.get("attempt") or 1),
                                     elapsed_s=s.get("elapsed_s"), model=s.get("model"), status=node_status,
                                     error=s.get("error"))
        from qa_agent.evidence.runview import load_run

        view = load_run(store, runner.run_id)
        if view is not None:
            runs.handoff_links(view)


def _rail(steps: list[dict], next_node: str | None, final: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """Stage states from the recorded steps (latest attempt wins)."""
    states: dict[str, str] = {}
    subs: dict[str, str] = {}
    for s in steps:
        node, out = s["node"], s.get("output") or {}
        if node not in ui.STAGES:
            continue
        if (s.get("status") or "ok") == "error":
            states[node], subs[node] = "failed", "error"
            continue
        if node == "verify":
            passed = bool(out.get("verification_passed"))
            states[node] = "verified" if passed else "failed"
            faithfulness = out.get("faithfulness")
            subs[node] = f"faithfulness {float(faithfulness):.2f}" if faithfulness is not None else ""
        elif node == "final_check":
            check = out.get("final_check") or {}
            if check.get("skipped"):
                states[node], subs[node] = "skipped", "not verified"
            else:
                states[node] = "done" if check.get("passed") else "failed"
                completeness = check.get("completeness")
                subs[node] = (f"completeness {float(completeness):.2f}" if isinstance(completeness, (int, float))
                              else ("passed" if check.get("passed") else "failed"))
        else:
            states[node] = "done"
            if int(s.get("attempt") or 1) > 1:
                subs[node] = "rewrite"
    if next_node in ui.STAGES:
        states[next_node] = "active"
    if final and final != "halted":
        states.setdefault("final_check", "skipped")
    return states, subs


def _preview(value: object, depth: int = 0) -> object:
    """A JSON-safe preview of a state update: long strings and lists cut."""
    if isinstance(value, dict):
        return {str(k): _preview(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_preview(v, depth + 1) for v in list(value)[:_PREVIEW_ITEMS]]
        if len(value) > _PREVIEW_ITEMS:
            items.append(f"… {len(value) - _PREVIEW_ITEMS} more")
        return items
    if isinstance(value, str) and len(value) > _PREVIEW_CHARS:
        return value[:_PREVIEW_CHARS].rstrip() + " …"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:_PREVIEW_CHARS]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"
