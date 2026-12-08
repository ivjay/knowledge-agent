"""Monitor page (AppTest, offline): alerts over the last 24 hours (tool errors
of live runs through ui.tool_error_alert), the Claude budget plate and the
kill switch behind the owner check, answer review counts, live-only source
health, gate readouts over the last N finished ask runs, and recent runs
with Open links."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest

MODULE = "monitor"


@pytest.fixture(autouse=True)
def _owner(monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seed_low_faithfulness(store, n: int = 3, tool_errors: list[dict] | None = None, *,
                           mode: str = "live", origin: str = "manual",
                           rate_limited_calls: list[dict] | None = None) -> list[str]:
    """Finished ask runs whose verify step scored 0.5."""
    ids = []
    for i in range(n):
        run_id = store.create_run(f"Low faithfulness question {i}", mode=mode, origin=origin)
        now = _now()
        store.add_run_step(run_id, seq=1, node="retrieve", attempt=1, started_at=now, finished_at=now,
                           elapsed_s=0.1, output={"retrieved_count": 4, "tool_calls": 6,
                                                  "calls_by_source": {"semantic_scholar": 3, "core": 3},
                                                  "tool_errors": tool_errors or [],
                                                  "rate_limited_calls": rate_limited_calls or []})
        store.add_run_step(run_id, seq=2, node="verify", attempt=1, started_at=now, finished_at=now,
                           elapsed_s=0.1, output={"faithfulness": 0.5, "relevance_score": 0.9,
                                                  "claims": [{"claim": "c", "verdict": "not_found"}]})
        store.finish_run(run_id, "failed_verification", reason="1/2 claims supported",
                         duration_s=3.0, draft_at=store.get_run(run_id)["started_at"])
        ids.append(run_id)
    return ids


def _errors(at) -> str:
    return " ".join(f"{e.proto.title} {e.value}" for e in at.error)


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _open(page_script, run_id):
    at = page_script(MODULE, run_id=run_id)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_opens_in_order_with_plate_gates_and_eval_run(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    html = _html(at)
    assert "pi-lock" in html and "pi-lock killed" not in html  # the plate, unhatched
    assert "gpt-oss-120b" in html
    assert "Claude today" in html and "of $3.00" in html  # today's spend against the cap
    order = [html.index(f"<h2>{name}</h2>") for name in
             ("Alerts", "Budget and safety", "Answer review", "Source health", "Gates", "Outcomes",
              "Recent runs")]
    assert order == sorted(order)
    for gone in ("publish", "approval", "post cap", "dry run"):
        assert gone not in html.lower(), gone
    assert "Tool-call success" in html and "Median time to draft" in html
    # Eval-only gates name the eval run they come from (the newest with
    # results: eval-003 is still in progress).
    assert "eval-002" in html
    assert "faithfulness" not in _errors(at).lower()
    # No n-of-m on the tool-call tile: tool errors are counted in the alert only.
    assert not re.search(r"errors? of [0-9,]+ calls", html)


def test_tool_errors_alert_counts_the_last_24_hours(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    failures = [{"tool": "search_semantic_scholar", "args": {}, "error": "TimeoutError: no reply within 10 s"},
                {"tool": "search_core", "args": {}, "error": "TimeoutError: no reply within 10 s"}]
    _seed_low_faithfulness(store, n=2, tool_errors=failures)
    at = _open(page_script, run_id)
    titles = [e.proto.title for e in at.error]
    tool_alerts = [e for e in at.error if e.proto.title.endswith("tool calls failed")]
    assert len(tool_alerts) == 1, titles
    assert "TimeoutError (10 s) · Semantic Scholar 2, CORE 2" in tool_alerts[0].value
    assert tool_alerts[0].proto.title.startswith("4 of 12 ")  # live runs only


def test_tool_errors_of_replayed_and_eval_runs_raise_no_alert(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    failures = [{"tool": "search_core", "args": {}, "error": "TimeoutError: no reply within 10 s"}]
    _seed_low_faithfulness(store, n=2, tool_errors=failures, mode="replay")
    _seed_low_faithfulness(store, n=2, tool_errors=failures, mode="live", origin="eval")
    at = _open(page_script, run_id)
    assert not [e for e in at.error if e.proto.title.endswith("tool calls failed")]


def test_source_health_counts_live_runs_only(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    failures = [{"tool": "search_semantic_scholar", "args": {}, "error": "Semantic Scholar (HTTP 429)",
                 "status": 429}]
    _seed_low_faithfulness(store, n=2, tool_errors=failures)
    _seed_low_faithfulness(store, n=3, tool_errors=failures, mode="replay")
    at = _open(page_script, run_id)
    health = None
    for df in at.dataframe:
        if "Rate limited" in df.value.columns:
            health = df.value
    assert health is not None
    rows = {r["Source"]: r for r in health.to_dict("records")}
    assert rows["Semantic Scholar"]["Calls"] == 6 and rows["Semantic Scholar"]["Rate limited"] == 2
    assert rows["CORE"]["Calls"] == 6 and rows["CORE"]["Errors"] == 0


def test_rate_limited_calls_are_shown_apart_and_raise_no_tool_alert(recorded_run, page_script):
    """A Semantic Scholar 429 that retrieve recorded as rate limited (other
    sources answered) is the source's limit: it shows in Source health's Rate
    limited column, not as an error, and fails no tool call in the alert."""
    store, _, _, run_id = recorded_run
    limited = [{"tool": "search_semantic_scholar", "args": {}, "source": "semantic_scholar", "status": 429,
                "error": "SourceError: semantic_scholar: rate limited (HTTP 429)"}]
    _seed_low_faithfulness(store, n=2, rate_limited_calls=limited)
    at = _open(page_script, run_id)
    assert not [e for e in at.error if e.proto.title.endswith("tool calls failed")]
    health = next(df.value for df in at.dataframe if "Rate limited" in df.value.columns)
    rows = {r["Source"]: r for r in health.to_dict("records")}
    assert rows["Semantic Scholar"]["Rate limited"] == 2 and rows["Semantic Scholar"]["Errors"] == 0


def test_review_counts_link_to_answer_review(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    waiting = store.count_review_queue()
    links = [link for link in at.page_link if link.label.endswith("answers waiting for review")]
    assert [link.label for link in links] == [f"{waiting:,} answers waiting for review"]
    html = _html(at)
    assert "Human answer accuracy" in html
    # The seed's only manual verdict is "wrong": accuracy 0.00 over 1 reviewed answer.
    assert "over 1 reviewed answer" in html


def test_low_faithfulness_runs_fire_the_alert(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    _seed_low_faithfulness(store)
    at = _open(page_script, run_id)
    assert "faithfulness" in _errors(at).lower()


def test_kill_switch_toggle_writes_the_control(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    assert store.get_control("kill_switch") == "0"
    at = _open(page_script, run_id)
    toggle = at.toggle(key="monitor_kill_switch")
    assert toggle.value is False
    toggle.set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    assert store.get_control("kill_switch") == "1"
    assert "kill switch" in _errors(at).lower()
    page = _html(at)
    assert "Kill switch on" in page and "pi-lock killed" in page  # the state chip and the plate
    assert any(c.value.startswith("Effective: on") for c in at.caption)

    at.toggle(key="monitor_kill_switch").set_value(False).run()
    assert store.get_control("kill_switch") == "0"


def test_kill_switch_needs_owner_mode(recorded_run, page_script, monkeypatch):
    store, _, _, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "0")
    at = _open(page_script, run_id)
    at.toggle(key="monitor_kill_switch").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    assert store.get_control("kill_switch") == "0"
    assert any(e.proto.title == "Kill switch not changed" for e in at.error)
    assert at.toggle(key="monitor_kill_switch").value is False


def test_window_counts_only_finished_ask_runs(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    learn = recorded_run.seed["learn_run_ids"][0]
    pending = store.create_run("Still running", mode="live", origin="manual")
    at = _open(page_script, run_id)
    assert "finished ask runs" in _html(at)
    recent = None
    for df in at.dataframe:
        if "Open" in df.value.columns:
            recent = df.value
    assert recent is not None
    assert list(recent.columns[:2]) == ["Question", "Status"]
    opened = {link.split("=", 1)[1] for link in recent["Open"]}
    assert pending in opened  # recent runs list in-progress runs
    assert learn not in opened
    assert "In progress" in set(recent["Status"])


def test_plate_names_the_models_that_answered_the_last_run(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    html = _html(at)
    assert "Last run" in html
    assert "Draft page-test · Verify page-test" in html


def test_plate_says_not_recorded_without_a_recorded_run(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    store._conn.execute("DELETE FROM run_steps")
    store._conn.commit()
    at = _open(page_script, run_id)
    assert re.search(r"Last run</span><b[^>]*>Not recorded</b>", _html(at))


def _seed_newer_eval_runs(store, n: int) -> None:
    for i in range(n):
        run_id = store.create_run(f"Eval question {i}", mode="replay", origin="eval")
        store.finish_run(run_id, "abstained", reason="no passages")


def _caption_of(at, prefix: str) -> str:
    return next((c.value for c in at.caption if c.value.startswith(prefix)), "")


def test_tool_call_success_counts_live_runs_of_the_last_days_not_the_window(recorded_run, page_script):
    """A live run with failed calls, pushed out of the Last-20 window by newer
    eval runs, still sets the tile and the trend (as it sets the alert)."""
    store, _, _, run_id = recorded_run
    failures = [{"tool": "search_semantic_scholar", "args": {}, "error": "TimeoutError: no reply within 10 s"}] * 3
    _seed_low_faithfulness(store, n=1, tool_errors=failures)  # 3 of 6 calls failed
    _seed_newer_eval_runs(store, 25)
    at = _open(page_script, run_id)
    at.segmented_control(key="monitor_window").set_value(20).run()
    assert not at.exception, [e.value for e in at.exception]
    tool_alerts = [e for e in at.error if e.proto.title.endswith("tool calls failed")]
    assert tool_alerts and tool_alerts[0].proto.title.startswith("3 of 6 ")
    html = _html(at)
    assert "no live run called a source" not in html
    assert "live runs, last 7 days" in html
    tile = html[html.index("Tool-call success"):]
    assert "50%" in tile[:600]
    assert _caption_of(at, "Tool-call success").endswith("1 run")


def test_tool_call_success_leaves_out_live_runs_older_than_the_days(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    failures = [{"tool": "search_core", "args": {}, "error": "TimeoutError: no reply within 10 s"}]
    old = _seed_low_faithfulness(store, n=1, tool_errors=failures)[0]
    store._conn.execute("UPDATE runs SET started_at = ? WHERE id = ?",
                        ((datetime.now(timezone.utc) - timedelta(days=8)).isoformat(), old))
    store._conn.commit()
    at = _open(page_script, run_id)
    html = _html(at)
    assert "no live run called a source in the last 7 days" in html
    assert _caption_of(at, "Tool-call success").endswith("0 runs")
