"""Observe page: the recorded step timeline of one run (the same render_step
the live view uses) with a duration bar per step, and model calls from
Langfuse only for that run's trace, in pipeline order.

Offline: conftest.recorded_run (MockModel + replay cassettes, Langfuse
unconfigured, QA_AGENT_MOCK_MODELS=1).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from qa_agent.console import runs
from qa_agent.console._pages import observe
from tests.unit.pipeline_stubs import REPLAY_QUESTION

ASK_TITLES = ["Plan", "Retrieve", "Draft", "Verify", "Final check"]
ASK_NODES = ["plan", "retrieve", "draft", "verify", "final_check"]


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _captions(at) -> str:
    return " ".join(c.value for c in at.caption)


def _titles(at) -> list[str]:
    return [s.label.split(" · ")[0] for s in at.status]


def test_observe_replays_every_recorded_step(recorded_run, page_script):
    store, _index, _prompts, rid = recorded_run
    at = page_script("observe", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox[0].value == rid

    steps = store.get_run_steps(rid)
    labels = [s.label for s in at.status]
    assert _titles(at)[:5] == ASK_TITLES
    assert labels[1].startswith("Retrieve · ") and labels[1].endswith(" s")  # no model on retrieve
    assert "page-test" in labels[0]  # the model the step recorded
    assert labels[-1] == "Finished · answered"
    assert all(s.state == "complete" for s in at.status)
    assert len(at.json) >= len(steps)  # one step record per row
    # the shared renderer's per-node summaries
    captions = _captions(at)
    assert "ranked into the draft" in captions and "every sentence cited" in captions
    assert "final check passed" in _html(at)
    assert "model cost $0.00" in _html(at)  # mock models cost nothing, and that is measured
    # no tiles and no separate chart: each timeline row carries its own bar
    assert not at.metric
    assert not at.get("vega_lite_chart")
    html = _html(at)
    assert html.count("background:var(--ink)") == len(steps)
    assert "First draft after" in html
    assert "Langfuse is not configured" in captions
    assert rid[:8] in html
    # tool errors are not stated here; RAG owns them, linked without a count
    assert "tool calls failed" not in html and not at.error
    labels = [p.value for p in at.page_link]
    assert labels == ["Tool errors on RAG", "Answer review", "Datasets"]
    assert all(p.proto.query_string == f"run={rid}" for p in at.page_link)
    # the live stream is folded away under the run bar
    assert [e.label for e in at.expander][0] == "New run"
    assert not at.text_input


def test_observe_picker_switches_the_run(recorded_run, page_script):
    rid = recorded_run.run_id
    legacy = recorded_run.seed["run_ids"]["failed_verification"][0]
    at = page_script("observe", rid).run()
    at.selectbox[0].select(legacy).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state[runs.RUN_KEY] == legacy
    assert "No process record" in _html(at)  # seeded runs predate step recording
    assert not at.get("vega_lite_chart")
    assert "Verification failed after rewrite" in _captions(at)


def test_observe_new_run_starts_the_real_process(recorded_run, page_script):
    store, _index, _prompts, rid = recorded_run
    at = page_script("observe", rid, timeout=180)
    at.session_state[observe.NEW_RUN_KEY] = True  # open "New run": its body renders only when open
    at.run()
    at.button(key=observe.START_KEY).click().run()
    assert "Type a question first." in " ".join(m.value for m in at.markdown)
    at.text_input(key=observe.QUESTION_KEY).set_value(REPLAY_QUESTION)
    at.button(key=observe.START_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    new = at.session_state[runs.RUN_KEY]
    assert new != rid and at.query_params["run"] == new
    assert [s["node"] for s in store.get_run_steps(new)] == ASK_NODES
    # start_run reran the page: the timeline is the persisted record of the new run
    assert at.selectbox[0].value == new
    assert _titles(at)[:5] == ASK_TITLES


def test_observe_in_progress_run_and_error_step(recorded_run, page_script):
    store = recorded_run.store
    rid = store.create_run("A run still in progress", mode="replay")
    now = datetime.now(UTC)
    store.add_run_step(rid, seq=1, node="plan", attempt=1, started_at=now.isoformat(),
                       finished_at=now.isoformat(), elapsed_s=0.2,
                       output={"search_terms": ["a <b>term</b>"], "plan": {}}, model="mock-draft")
    store.add_run_step(rid, seq=2, node="retrieve", attempt=1, started_at=now.isoformat(),
                       finished_at=now.isoformat(), elapsed_s=1.5, status="error",
                       error="ConnectionError: <script>x</script>")
    at = page_script("observe", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    states = [s.state for s in at.status]
    assert states[:2] == ["complete", "error"]
    assert at.status[-1].label.startswith("Retrieve · running") or "running" in at.status[-1].label
    assert "<script>x</script>" in " ".join(e.value for e in at.error)  # shown as text, not html
    assert "<b>term</b>" not in _html(at)
    assert "Run in progress" in _captions(at)

    # older than an hour without finishing: shown as interrupted, no live polling
    old = store.create_run("An abandoned run", mode="replay")
    store._conn.execute("UPDATE runs SET started_at = ? WHERE id = ?",
                        ((now - timedelta(hours=2)).isoformat(), old))
    store._conn.commit()
    at = page_script("observe", old).run()
    assert not at.exception
    assert "interrupted" in _html(at)
    assert "No process record" in _html(at)


class _FakeObservations:
    def __init__(self, calls):
        self.calls = calls

    def get_many(self, **kwargs):
        self.calls.append(kwargs)
        start = datetime(2026, 12, 3, 9, 0, 0, tzinfo=UTC)
        rows = [
            SimpleNamespace(name="draft", type="GENERATION", model="gemini-3.5-flash",
                            usage_details={"input": 100, "output": 20, "total": 120},
                            start_time=start, end_time=start + timedelta(seconds=2), latency=2.0),
            SimpleNamespace(name="draft", type="GENERATION", model="gemini-3.5-flash",
                            usage_details={"input": 50, "output": 10, "total": 60},
                            start_time=start, end_time=start + timedelta(seconds=1), latency=1.0),
            SimpleNamespace(name="retrieve", type="SPAN", model=None, usage_details=None,
                            start_time=start, end_time=start + timedelta(seconds=3), latency=3.0),
            SimpleNamespace(name="qa-pipeline", type="SPAN", model=None, usage_details=None,
                            start_time=start, end_time=start + timedelta(seconds=7), latency=7.0),
        ]
        return SimpleNamespace(data=rows, meta=None)


class _FakeLangfuse:
    def __init__(self, calls):
        self.api = SimpleNamespace(observations=_FakeObservations(calls))

    def get_trace_url(self, trace_id=None):
        return f"https://langfuse.example/trace/{trace_id}"


def test_observe_langfuse_panel_reads_only_this_trace(recorded_run, page_script, monkeypatch):
    import langfuse

    calls: list[dict] = []
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setattr(langfuse, "get_client", lambda *a, **k: _FakeLangfuse(calls))
    rid = recorded_run.seed["run_ids"]["answered"][0]  # an eval run seeded with a trace id
    trace_id = recorded_run.store.get_run(rid)["trace_id"]
    assert trace_id

    at = page_script("observe", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    assert calls and all(c.get("trace_id") == trace_id for c in calls)
    # Langfuse is named as the source once
    assert (_html(at) + _captions(at)).count("Langfuse,") == 1
    frame = at.dataframe[0].value
    records = frame.to_dict("records")
    # pipeline order, the total row last
    assert [r["observation"] for r in records] == ["retrieve", "draft", "qa-pipeline"]
    by_name = {row["observation"]: row for row in records}
    assert by_name["draft"]["calls"] == 2 and by_name["draft"]["tokens"] == 180
    total = by_name["qa-pipeline"]
    assert total["tokens"] == 180 and total["calls"] == 3 and total["latency_s"] == 7.0
    assert "model" not in frame.columns
    assert "draft gemini-3.5-flash" in _captions(at)
    assert not at.metric
    assert any("langfuse.example/trace/" in m.value for m in at.markdown)


def test_observe_names_the_model_of_each_step_and_the_final_check(recorded_run, page_script):
    store, _, _, rid = recorded_run
    at = page_script("observe", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {s.label.split(" · ")[0]: s.label for s in at.status}
    assert labels["Draft"].endswith("page-test")  # the recorded run's MockModel
    assert labels["Verify"].endswith("page-test")
    assert labels["Final check"].endswith("page-test")

    bare = store.create_run("A run whose steps recorded no model", mode="live")
    now = datetime.now(UTC).isoformat()
    store.add_run_step(bare, seq=1, node="plan", attempt=1, started_at=now, finished_at=now, elapsed_s=0.1,
                       output={"search_terms": ["x"], "plan": {}})
    store.finish_run(bare, "abstained", reason="No evidence found for this question")
    at = page_script("observe", bare).run()
    assert not at.exception
    assert at.status[0].label.endswith("model not recorded")
