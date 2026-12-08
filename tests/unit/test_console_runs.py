"""The shared console layer: console/nav.py and console/runs.py.

Offline: a recorded MockModel + replay run in a temp database
(conftest.recorded_run), Langfuse unconfigured, models mocked unless a test
says otherwise. No test clicks a live model.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from qa_agent.console import nav, runs
from qa_agent.evidence import runview
from qa_agent.evidence.runview import load_run
from qa_agent.models import ModelUnavailableError
from tests.unit.pipeline_stubs import REPLAY_QUESTION

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "qa_agent" / "console" / "app.py"
ASK_NODES = ["plan", "retrieve", "draft", "verify", "final_check"]


# --- nav ----------------------------------------------------------------------------


def _nav_script():
    import streamlit as st

    from qa_agent.console import nav

    paths = [p for paths in nav.SECTION_PAGES.values() for p in paths]
    sections = nav.sections()
    registered = list(zip(paths, (p for pages in sections.values() for p in pages)))
    st.session_state["sections"] = list(sections)
    st.session_state["registered"] = {
        path: (page.url_path, page.title, page._script_hash) for path, page in registered
    }
    st.session_state["fresh"] = {
        path: (nav.page_for(path).url_path, nav.page_for(path)._script_hash) for path in paths
    }


def test_nav_registry_is_complete():
    paths = [p for paths in nav.SECTION_PAGES.values() for p in paths]
    assert len(paths) == 15 and len(set(paths)) == 15  # 14 workbench pages and FAQ
    assert set(paths) == set(nav.RUNNERS) == set(nav.TITLES) == set(nav.ICONS) == set(nav.HELP)
    assert nav.MODULES["test"] == "test_page"
    at = AppTest.from_function(_nav_script).run()  # st.Page needs a script run context
    assert not at.exception
    assert at.session_state["sections"] == list(nav.SECTION_PAGES)
    registered = at.session_state["registered"]
    assert len(registered) == 15
    assert registered["demo"][0] == ""  # the default page is served at the root
    assert registered["test"][0] == "test" and registered["rag"][:2] == ("rag", "RAG")
    # a fresh page hashes like the registered one, so links and switch_page resolve
    fresh = at.session_state["fresh"]
    assert all(fresh[path][1] == registered[path][2] for path in paths)
    with pytest.raises(KeyError):
        nav.page_for("nowhere")


# --- pure helpers -------------------------------------------------------------------


def test_step_label():
    assert runs.step_label("retrieve", 1, 2.34, None) == "Retrieve · 2.3 s"
    assert runs.step_label("draft", 2, 4.06, "gemini-3.5-flash-lite") == (
        "Draft (rewrite) · 4.1 s · gemini-3.5-flash-lite"
    )
    assert runs.step_label("verify", 1, 0.0, "mock-verify", status="error") == (
        "Verify · failed · 0.0 s · mock-verify"
    )


def test_status_vocabulary_is_runview_s():
    assert runs.STATUS_GROUPS is runview.STATUS_GROUPS
    assert runs.ASK_ORIGINS == runview.ASK_ORIGINS
    assert runs.status_group("answered") == "answered"
    assert runs.status_group("awaiting_approval") == "answered"  # the retired post statuses
    assert runs.status_group("not_publishable") == "answered"
    assert runs.status_group("verified", "learn") == "explained"
    assert runs.status_group("verified") == "legacy"


def test_status_badge_escapes_and_labels():
    html = runs.status_badge("answered")
    assert "answered" in html and "supported" in html
    assert runs.status_badge("awaiting_approval") == html  # an old row reads as answered
    assert "contradicted" in runs.status_badge("failed")
    assert "&lt;b&gt;" in runs.status_badge("<b>")


def test_trace_url_is_none_without_langfuse(recorded_run):
    view = load_run(recorded_run.store, recorded_run.run_id)
    assert runs.trace_url(view) is None
    view.run["trace_id"] = "abc123"
    assert runs.trace_url(view) is None  # keys blanked: not configured


# --- current run --------------------------------------------------------------------


def _current_script():
    import streamlit as st

    from qa_agent.console import runs

    runs.bootstrap()
    st.session_state["seen"] = runs.current_run_id()


def test_current_run_id_precedence(recorded_run):
    rid = recorded_run.run_id
    other = recorded_run.seed["manual_run_ids"][0]

    at = AppTest.from_function(_current_script)
    at.session_state[runs.RUN_KEY] = other
    at.query_params["run"] = rid
    at.run()
    assert not at.exception
    assert at.session_state["seen"] == rid  # the explicit link wins
    assert at.session_state[runs.RUN_KEY] == rid  # bootstrap adopted it

    at = AppTest.from_function(_current_script)
    at.session_state[runs.RUN_KEY] = other
    at.run()
    assert at.session_state["seen"] == other

    at = AppTest.from_function(_current_script).run()
    assert at.session_state["seen"] is None


def test_bootstrap_ignores_unknown_run(recorded_run):
    at = AppTest.from_function(_current_script)
    at.session_state[runs.RUN_KEY] = recorded_run.run_id
    at.query_params["run"] = "no-such-run"
    at.run()
    assert not at.exception
    assert at.session_state[runs.RUN_KEY] == recorded_run.run_id


def _picker_script(origin=None):
    import streamlit as st

    from qa_agent.console import runs

    runs.bootstrap()
    st.session_state["picked"] = runs.run_picker(origin=origin)


def test_run_picker_defaults_to_current_and_adopts_a_change(recorded_run):
    rid = recorded_run.run_id
    other = recorded_run.seed["manual_run_ids"][0]
    at = AppTest.from_function(_picker_script)
    at.query_params["run"] = rid
    at.run()
    assert not at.exception
    assert at.selectbox[0].value == rid
    assert at.session_state["picked"] == rid
    assert REPLAY_QUESTION[:20] in at.selectbox[0].format_func(rid)

    at.selectbox[0].select(other).run()
    assert at.session_state["picked"] == other
    assert at.session_state[runs.RUN_KEY] == other
    assert at.query_params["run"] == other


def test_run_picker_filters_by_origin(recorded_run):
    learn_id = recorded_run.seed["learn_run_ids"][0]
    at = AppTest.from_function(_picker_script, args=("learn",)).run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 1
    assert "How does gradient descent work?" in at.selectbox[0].options[0]
    assert at.session_state["picked"] == learn_id


def test_run_picker_empty_database(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(tmp_path / "empty.db"))
    at = AppTest.from_function(_picker_script).run()
    assert not at.exception
    assert at.session_state["picked"] is None
    assert any("No runs yet" in h.value for h in at.html)


def _header_script(run_id):
    from qa_agent.console import runs
    from qa_agent.evidence.runview import load_run

    view = load_run(runs.resources().store, run_id)
    runs.run_header(view)
    runs.handoff_links(view)


def test_run_header_and_handoff_links(recorded_run):
    rid = recorded_run.run_id
    at = AppTest.from_function(_header_script, args=(rid,)).run()
    assert not at.exception
    assert any(rid[:8] in h.value for h in at.html)
    labels = [p.value for p in at.page_link]
    assert labels == ["Observe", "RAG", "Answer review", "Datasets"]  # the run answered
    assert all(p.proto.query_string == f"run={rid}" for p in at.page_link)

    no_answer = recorded_run.seed["run_ids"]["abstained"][0]
    at = AppTest.from_function(_header_script, args=(no_answer,)).run()
    assert [p.value for p in at.page_link] == ["Observe", "RAG", "Datasets"]


def _link_script(run_id):
    from qa_agent.console import runs

    runs.page_link("rag", run_id)
    runs.page_link("demo", run_id, label="Open in Demo")


def test_page_link_carries_the_run_id():
    at = AppTest.from_function(_link_script, args=("run-123",)).run()
    assert not at.exception
    assert at.page_link[0].value == "RAG"
    assert at.page_link[0].proto.query_string == "run=run-123"
    assert at.page_link[1].value == "Open in Demo"


def _steps_script(run_id):
    from qa_agent.console import runs
    from qa_agent.evidence.runview import load_run

    view = load_run(runs.resources().store, run_id)
    for step in view.steps:
        runs.render_step(step.node, step.output, attempt=step.attempt, elapsed_s=step.elapsed_s,
                         model=step.model, status=step.status, error=step.error)
    runs.render_step("draft", {}, attempt=1, elapsed_s=0.1, model=None, status="error", error="boom <b>")


def test_render_step_replays_every_recorded_node(recorded_run):
    at = AppTest.from_function(_steps_script, args=(recorded_run.run_id,)).run()
    assert not at.exception
    html = " ".join(h.value for h in at.html)
    assert "final check passed" in html  # final_check: the holistic answer check
    assert 'data-kind="term"' in html  # plan: search term chips
    captions = " ".join(c.value for c in at.caption)
    assert "ranked into the draft" in captions
    assert "faithfulness" in captions
    assert "no contradictions" in captions and "every sentence cited" in captions
    assert at.error and "boom <b>" in at.error[0].value


# --- model controls -----------------------------------------------------------------


def _controls_script(allow_record=False):
    import streamlit as st

    from qa_agent.console import runs

    st.session_state["cfg"] = runs.model_controls("t", allow_record=allow_record)


def test_model_controls_mock_env_forces_offline(monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "1")
    at = AppTest.from_function(_controls_script).run()
    assert not at.exception
    assert at.toggle[0].value is True and at.toggle[0].disabled
    cfg = at.session_state["cfg"]
    assert cfg.offline and cfg.scholar_mode == "replay"
    assert cfg.forced_offline_reason and "QA_AGENT_MOCK_MODELS=1" in cfg.forced_offline_reason
    captions = " ".join(c.value for c in at.caption)
    assert "QA_AGENT_MOCK_MODELS=1 in .env: models are mocked" in captions
    assert "MockModel" in captions and "replay" in captions


def test_model_controls_missing_key_defaults_offline(monkeypatch):
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    monkeypatch.setenv("GOOGLE_AI_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = AppTest.from_function(_controls_script).run()
    assert not at.exception
    assert at.toggle[0].value is True and not at.toggle[0].disabled
    assert at.session_state["cfg"].offline
    assert "GROQ_API_KEY" in " ".join(c.value for c in at.caption)


def test_model_controls_keys_present_default_live(monkeypatch):
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    monkeypatch.setenv("GOOGLE_AI_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "y")
    at = AppTest.from_function(_controls_script).run()
    assert not at.exception
    assert at.toggle[0].value is False
    cfg = at.session_state["cfg"]
    assert not cfg.offline and cfg.scholar_mode == "live" and cfg.forced_offline_reason is None
    assert cfg.draft_name == "gemini-3.5-flash" and cfg.verify_name == "openai/gpt-oss-120b"
    captions = " ".join(c.value for c in at.caption)
    assert "gemini-3.5-flash" in captions and "openai/gpt-oss-120b" in captions and "live" in captions

    at.toggle[0].set_value(True).run()  # the reader can still go offline
    assert at.session_state["cfg"].offline


def test_model_controls_record_mode_only_where_allowed(monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "1")
    at = AppTest.from_function(_controls_script).run()
    assert not at.segmented_control
    at = AppTest.from_function(_controls_script, kwargs={"allow_record": True}).run()
    assert not at.exception
    assert at.segmented_control[0].options == ["live", "replay", "record"]
    at.segmented_control[0].set_value("record").run()
    assert at.session_state["cfg"].scholar_mode == "record"


def test_build_models_and_scholar_follow_the_config():
    cfg = runs.RunConfig(offline=True, scholar_mode="replay", draft_name="mock-draft",
                         verify_name="mock-verify", forced_offline_reason=None)
    draft, verify = runs.build_models(cfg)
    assert (draft.name(), verify.name()) == ("mock-draft", "mock-verify")
    assert runs.build_scholar(cfg).mode == "replay"


# --- start_run ----------------------------------------------------------------------


def _start_script(question, rerun, flow="ask"):
    import streamlit as st

    from qa_agent.console import runs

    runs.bootstrap()
    cfg = runs.RunConfig(offline=True, scholar_mode="replay", draft_name="mock-draft",
                         verify_name="mock-verify", forced_offline_reason=None)
    if st.button("Ask"):
        st.session_state["started"] = runs.start_run(question, page="test", cfg=cfg, rerun=rerun, flow=flow)
    st.session_state["after"] = runs.current_run_id()


def test_start_run_records_a_run_and_makes_it_current(recorded_run):
    at = AppTest.from_function(_start_script, args=(REPLAY_QUESTION, False), default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    rid = at.session_state["started"]
    assert rid and rid != recorded_run.run_id
    assert at.session_state[runs.RUN_KEY] == rid
    assert at.query_params["run"] == rid
    run = recorded_run.store.get_run(rid)
    assert run["status"] == "answered" and run["mode"] == "replay"
    assert run["answer"]
    assert [s["node"] for s in recorded_run.store.get_run_steps(rid)] == ASK_NODES
    # the live view rendered each node's recorded summary
    assert any("final check passed" in h.value for h in at.html)
    assert "ranked into the draft" in " ".join(c.value for c in at.caption)


def test_start_run_reruns_into_the_persisted_view(recorded_run):
    at = AppTest.from_function(_start_script, args=(REPLAY_QUESTION, True), default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    rid = at.session_state[runs.RUN_KEY]
    assert at.session_state["after"] == rid  # the rerun sees the new current run
    assert recorded_run.store.get_run(rid)["status"] == "answered"


def test_start_run_under_the_kill_switch(recorded_run):
    recorded_run.store.set_control("kill_switch", True)
    at = AppTest.from_function(_start_script, args=(REPLAY_QUESTION, False), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    rid = at.session_state["started"]
    assert recorded_run.store.get_run(rid)["status"] == "halted"
    assert recorded_run.store.get_run_steps(rid) == []
    assert at.warning and "Kill switch" in at.warning[0].value


class _Unavailable:
    def generate(self, system, user):
        raise ModelUnavailableError([("gemini-3.5-flash", RuntimeError("503 overloaded"))])

    def name(self):
        return "unavailable"


def test_start_run_shows_a_model_failure_without_raising(recorded_run, monkeypatch):
    monkeypatch.setattr(runs, "build_models", lambda cfg: (_Unavailable(), _Unavailable()))
    at = AppTest.from_function(_start_script, args=(REPLAY_QUESTION, False), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    rid = at.session_state["started"]
    assert recorded_run.store.get_run(rid)["status"] == "failed_model_unavailable"
    steps = recorded_run.store.get_run_steps(rid)
    assert [s["status"] for s in steps] == ["error"]
    errors = " ".join(e.value for e in at.error)
    assert "gemini-3.5-flash" in errors and "503 overloaded" in errors
    assert at.session_state[runs.RUN_KEY] == rid


# --- the shell ----------------------------------------------------------------------


def test_shell_adopts_the_run_query_param(recorded_run, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.query_params["run"] = recorded_run.run_id
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state[runs.RUN_KEY] == recorded_run.run_id


def test_public_mode_ignores_foreign_runs(recorded_run, monkeypatch):
    """No owner flag: a ?run= this session did not start (and the answer
    cache did not make public) is dropped instead of opened (DESIGN.md,
    Public and owner mode). With no password configured the sidebar holds
    no unlock box (test_console_public covers the box and the pages)."""
    monkeypatch.delenv("QA_CONSOLE_OWNER", raising=False)
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.query_params["run"] = recorded_run.run_id
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert runs.RUN_KEY not in at.session_state or at.session_state[runs.RUN_KEY] != recorded_run.run_id
    assert "run" not in at.query_params
    assert len(at.sidebar.children) == 0  # no unlock box without a password


@pytest.mark.parametrize("value", ["", "0", "true", "yes", " 2"])
def test_owner_flag_fails_closed(value, monkeypatch):
    from qa_agent.console import access

    monkeypatch.setenv("QA_CONSOLE_OWNER", value)
    assert access.is_owner() is False
    with pytest.raises(access.OwnerRequired):
        access.require_owner("Saving an answer review")
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    assert access.is_owner() is True
    access.require_owner("Saving an answer review")


# --- model truth: what answered each step, from the run steps ---------------------


def _model_step(store, run_id, seq, node, *, attempt=1, model=None, output=None, status="ok"):
    from datetime import UTC, datetime

    now = datetime.now(UTC).isoformat()
    store.add_run_step(run_id, seq=seq, node=node, attempt=attempt, started_at=now, finished_at=now,
                       elapsed_s=0.1, output=output or {}, model=model, status=status)


def test_step_label_says_when_a_model_step_did_not_record_its_model():
    assert runs.step_label("draft", 1, 1.0, None) == "Draft · 1.0 s · model not recorded"
    assert runs.step_label("retrieve", 1, 1.0, None) == "Retrieve · 1.0 s"  # no model in retrieve


def test_models_line_reads_each_step_not_the_configured_default(recorded_run):
    store = recorded_run.store
    rid = store.create_run("A fallback run", mode="live")
    _model_step(store, rid, 1, "plan", model="gemini-3.5-flash")
    _model_step(store, rid, 2, "retrieve", output={"retrieved_count": 1})
    _model_step(store, rid, 3, "draft", model="gemini-3.5-flash", output={"draft": "a"})
    _model_step(store, rid, 4, "verify", model="openai/gpt-oss-120b", output={"claims": []})
    _model_step(store, rid, 5, "draft", attempt=2, model="gemini-3.5-flash-lite", output={"draft": "b"})
    _model_step(store, rid, 6, "verify", attempt=2, model="openai/gpt-oss-120b", output={"claims": []})
    _model_step(store, rid, 7, "final_check", model="claude-opus-5-5",
                output={"final_check": {"passed": True, "skipped": False}, "answer": "b"})
    line = runs.models_line(load_run(store, rid))
    assert line == ("Models: Plan gemini-3.5-flash · Draft gemini-3.5-flash, then gemini-3.5-flash-lite · "
                    "Verify openai/gpt-oss-120b · Final check claude-opus-5-5")


def test_models_line_says_not_recorded(recorded_run):
    store = recorded_run.store
    rid = store.create_run("No model recorded", mode="live")
    _model_step(store, rid, 1, "plan")
    _model_step(store, rid, 2, "draft", output={"draft": "a"})
    _model_step(store, rid, 3, "verify", model="mock-verify", output={"claims": []})
    # a skipped final check called no model: left out of the line
    _model_step(store, rid, 4, "final_check", output={"final_check": {"passed": False, "skipped": True}})
    line = runs.models_line(load_run(store, rid))
    assert line == "Models: Plan: Not recorded · Draft: Not recorded · Verify mock-verify"
    no_steps = recorded_run.seed["run_ids"]["abstained"][0]
    assert runs.models_line(load_run(store, no_steps)) == "Models: Not recorded"
    legacy = recorded_run.seed["legacy_run_ids"][0]  # the retired post pipeline's steps
    assert runs.models_line(load_run(store, legacy)) == "Models: Draft gemini-3.5-flash · Verify: Not recorded"


@pytest.mark.parametrize("node, expected", [
    ("plan", "mock-verify"), ("verify", "mock-verify"), ("final_check", "mock-verify"),
    ("draft", "mock-draft"), ("explain", "mock-draft"),
])
def test_rail_fallback_label_names_the_model_each_node_runs_on(node, expected):
    """With no recorded step row, the rail names the model the graph runs
    that node on (StepRecorder.model_for): plan and final_check run on the
    verify (check) model, draft and explain on the writer."""
    from qa_agent.models import MockModel

    draft, verify = MockModel("mock-draft"), MockModel("mock-verify")
    assert runs.node_model_name(node, draft, verify) == expected
