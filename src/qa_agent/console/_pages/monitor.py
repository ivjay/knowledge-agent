"""Monitor page: alerts over the last 24 hours, the Claude budget and the
kill switch, answer review counts, source health, and the gates over recent
runs.

Every run figure is computed from the runs' own records (runview.load_run
via the Analyze page's summarise / outcome_counts, so both pages count the
same way). Ask runs only (origin manual, eval or x_mention); legacy
statuses and runs still pending are not counted.

Order (DESIGN.md, the Operate skeleton: alerts, then the decision, then the
evidence, then history):

- Alerts, last 24 hours: the kill switch; the Claude budget when today's is
  used up or the spend ledger cannot be read; failed tool calls of live
  runs through ui.tool_error_alert ("19 of 58 tool calls failed", the body
  broken down by error kind and source; replayed and eval runs never reach
  the sources, so they are left out); faithfulness, relevance and time to
  draft against their gates; and the eval-only gates of the latest scored
  eval run, which name that run.
- Budget and safety: the budget plate (Monitor is its only home): today's
  Claude spend against its cap (models.claude_spend_summary), which model
  answers first, the draft and verify chains, the models that answered the
  newest ask run with a step record (read from its steps, or "Not
  recorded") and the kill switch, hatched only when it is on. Beside it the
  kill switch toggle, which writes the store control ``kill_switch`` after
  access.require_owner(). The effective switch is the control OR
  KILL_SWITCH in .env (graph.kill_switch_on).
- Answer review: a link to Answer review with the waiting count (the same
  definition as its nav count: eval runs left out), and the newest verdict
  per run counted as correct, partly correct and wrong, with human answer
  accuracy.
- Answer cache (evidence.answer_cache.stats): unexpired entries, cache
  hits, the hit rate over live ask runs and the money saved (each entry's
  source run cost_usd times its hits), with a "Clear cache" button for the
  owner only (access.require_owner before it deletes).
- Source health: per source, calls, success, errors, rate-limited calls
  (HTTP 429, the source's limit: counted apart from errors), timeouts,
  skipped calls and the last error over the live runs of the last 7 days
  (evidence.source_health; replayed and eval runs left out). The tool-call
  gate and alert count the runs' tool errors, which leave out a Semantic
  Scholar 429 while other sources answered (nodes.retrieve).
- Source latency: per source, the median, 90th percentile and slowest call
  over the same live runs, with the calls retrieve's overall deadline cut
  short and the calls the search cache answered
  (evidence.source_health.latency_by_source).
- Gates over a window of the last 20, 50 or 200 finished ask runs (the
  Window control sits under the section head and states the window once):
  median time to draft (plan: under 60 s), tool-call success (rate and gate
  only; over the live runs of the last 7 days, as Source health counts,
  since eval and replayed runs fill the run window and never reach the
  sources), mean faithfulness and relevance of the verify steps, plus
  abstention accuracy and citation validity from the latest scored eval run.
  Failing gates lead; unmeasured ones are one "Not measured" line.
- Outcomes over the same window, then Trends (Altair, per run in start
  order, the gate as a pencil rule labelled outside the plot; tool-call
  success over the same live runs of the last 7 days), with status
  bands by day only when the window spans two or more days.
- Recent runs: question, status label and an "Open" link to the run.
- Hosting diagnostics (owner only, folded): st.context.ip_address and the
  X-Forwarded-For chain's shape (each entry as its /16 network and whether
  it is a private or public address, never the full address), which entry
  TRUSTED_PROXY_HOPS makes the visitor key (quota.visitor_key), the names
  of the forwarding headers present, the data sync state
  (console.data_sync.status) and the embedding backend (evidence.embed).
"""

from __future__ import annotations

import ipaddress
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import altair as alt
import pandas as pd
import streamlit as st

from qa_agent.config import get_settings
from qa_agent.console import access, data_sync, nav, quota, runs, ui
from qa_agent.console._pages.analyze import (
    GROUP_ORDER,
    REVIEW_SCORES,
    UNCOUNTED_GROUPS,
    group_label,
    latest_scored_eval_run,
    load_summaries,
    origin_label,
    outcome_counts,
    outcome_readouts,
    outcome_scale,
    run_link,
    status_label,
    table_height,
)
from qa_agent.evidence import answer_cache, embed
from qa_agent.evidence.runview import ASK_ORIGINS, load_run, status_group
from qa_agent.evidence.source_health import latency_by_source, source_health
from qa_agent.evidence.store import REVIEW_ORIGINS, EvidenceStore
from qa_agent.graph import kill_switch_on
from qa_agent.nodes.final_check import FINAL_COMPLETENESS_GATE
from qa_agent.nodes.verify import FAITHFULNESS_GATE

WINDOWS = (20, 50, 200)
DEFAULT_WINDOW = 50
RECENT_RUNS = 30
ALERT_HOURS = 24
HEALTH_DAYS = 7

RELEVANCE_GATE = runs.RELEVANCE_GATE
TOOL_SUCCESS_GATE = 0.98
TIME_TO_DRAFT_GATE_S = 60.0
ABSTENTION_ACCURACY_GATE = 0.90
CITATION_VALIDITY_GATE = 1.0

KILL_KEY = "monitor_kill_switch"
_WINDOW_KEY = "monitor_window"
_REFUSED_KEY = "monitor_refused"
CLEAR_CACHE_KEY = "monitor_clear_cache"
_CACHE_NOTE_KEY = "monitor_cache_note"
# Request headers that carry a client address or the proxy path (names only).
FORWARDING_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
                      "X-Real-Ip", "Cf-Connecting-Ip", "True-Client-Ip", "X-Envoy-External-Address",
                      "X-Streamlit-User")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _ask_runs(store: EvidenceStore, limit: int) -> list[dict]:
    """Newest ask-origin run rows first (list_runs filters one origin at a time)."""
    rows: dict[str, dict] = {}
    for origin in ASK_ORIGINS:
        for r in store.list_runs(limit=limit, origin=origin):
            rows[r["id"]] = r
    return sorted(rows.values(), key=lambda r: r.get("started_at") or "", reverse=True)[:limit]


def _finished(run: dict) -> bool:
    """A finished outcome of the closed vocabulary (not pending, not legacy)."""
    return status_group(run.get("status") or "pending", run.get("origin")) not in UNCOUNTED_GROUPS


def _started(run: dict) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(run.get("started_at") or ""))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _live_rows(store: EvidenceStore, since: datetime, limit: int = 1000) -> list[dict]:
    """Summaries of the live ask runs (any status) started since ``since``,
    newest first. Eval runs and replayed runs never reach the sources, so
    they are not loaded; summarise's ``live`` flag drops the rest."""
    picked: dict[str, dict] = {}
    for origin in ASK_ORIGINS:
        if origin == "eval":
            continue
        for r in store.list_runs(limit=limit, origin=origin):
            started = _started(r)
            if (r.get("mode") or "") != "replay" and started is not None and started >= since:
                picked[r["id"]] = r
    ordered = sorted(picked.values(), key=lambda r: r.get("started_at") or "", reverse=True)[:limit]
    return [r for r in load_summaries(store, ordered) if r.get("live")]


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def window_gates(rows: list[dict]) -> dict:
    """Gate figures from the summarised rows' own step records."""
    faith = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    relevance = [r["relevance"] for r in rows if r["relevance"] is not None]
    completeness = [r["completeness"] for r in rows if r.get("completeness") is not None]
    ttd = [r["time_to_draft_s"] for r in rows if r["time_to_draft_s"] is not None]
    with_retrieve = [r for r in rows if r["tool_calls"] is not None]
    calls = sum(r["tool_calls"] for r in with_retrieve)
    errors = sum(len(r["tool_errors"]) for r in with_retrieve)
    return {
        "faithfulness": _mean(faith), "faithfulness_n": len(faith),
        "relevance": _mean(relevance), "relevance_n": len(relevance),
        "completeness": _mean(completeness), "completeness_n": len(completeness),
        "time_to_draft_s": statistics.median(ttd) if ttd else None, "time_to_draft_n": len(ttd),
        "tool_success": 1 - errors / calls if calls else None,
        "tool_calls": calls, "tool_errors": errors, "tool_runs": len(with_retrieve),
    }


def tool_error_breakdown(rows: list[dict]) -> str:
    """"TimeoutError (10 s) · Semantic Scholar 9, Europe PMC 7, CORE 3", one part per error kind."""
    by_kind: dict[str, Counter] = {}
    for r in rows:
        if r["tool_calls"] is None:
            continue
        for source, kind in r.get("tool_error_detail") or []:
            by_kind.setdefault(kind, Counter())[source] += 1
    parts = []
    for kind, sources in sorted(by_kind.items(), key=lambda kv: -sum(kv[1].values())):
        listed = ", ".join(f"{ui.source_name(s)} {n:,}" for s, n in sources.most_common())
        parts.append(f"{kind} · {listed}")
    return "; ".join(parts)


def alerts(gates: dict, eval_id: str | None, eval_metrics: dict, kill_switch: bool) -> list[tuple[str, str]]:
    """(title, body) per failing gate, plus the kill switch. Tool errors are
    not here: ui.tool_error_alert owns them."""
    out: list[tuple[str, str]] = []
    if kill_switch:
        out.append(("Kill switch on",
                    "Runs halt before their first step until it is turned off."))
    f = gates["faithfulness"]
    if f is not None and f < FAITHFULNESS_GATE:
        out.append((f"Mean faithfulness {ui.fmt_score(f)}, below the {ui.fmt_score(FAITHFULNESS_GATE)} gate",
                    f"Over {ui.fmt_count(gates['faithfulness_n'], 'run')} with a verify step."))
    r = gates["relevance"]
    if r is not None and r < RELEVANCE_GATE:
        out.append((f"Mean relevance {ui.fmt_score(r)}, below the {ui.fmt_score(RELEVANCE_GATE)} gate",
                    f"Over {ui.fmt_count(gates['relevance_n'], 'run')} with a verify step."))
    t = gates["time_to_draft_s"]
    if t is not None and t > TIME_TO_DRAFT_GATE_S:
        out.append((f"Median time to draft {ui.fmt_duration(t)}, above the {TIME_TO_DRAFT_GATE_S:.0f} s gate",
                    f"Over {ui.fmt_count(gates['time_to_draft_n'], 'run')} that reached a draft."))
    a = eval_metrics.get("abstention_accuracy")
    if a is not None and a < ABSTENTION_ACCURACY_GATE:
        out.append((f"Abstention accuracy {ui.fmt_score(a)}, below the "
                    f"{ui.fmt_score(ABSTENTION_ACCURACY_GATE)} gate",
                    f"Latest scored eval run {eval_id}."))
    c = eval_metrics.get("citation_validity")
    if c is not None and c < CITATION_VALIDITY_GATE:
        out.append((f"Citation validity {ui.fmt_score(c)}, below the {ui.fmt_score(CITATION_VALIDITY_GATE)} gate",
                    f"Latest scored eval run {eval_id}."))
    return out


def _claude_spend() -> Any:
    """models.claude_spend_summary() (it never raises); None if it cannot be imported."""
    try:
        from qa_agent.models import claude_spend_summary

        return claude_spend_summary()
    except Exception:  # noqa: BLE001 - the plate shows the free models then
        return None


def _model_chains(spend: Any) -> tuple[str, str]:
    """The draft and verify chains a live run started now would use:
    "Claude Opus 5.5, then gemini-3.5-flash" while Claude answers first,
    else the free model ids (Gemini drafts, Groq verifies), each ending in
    runs.OPENROUTER_LABEL while OpenRouter is on (runs.free_model_names)."""
    gemini, groq = runs._free_names()
    if runs.OPENROUTER_LABEL in runs.free_model_names():
        gemini, groq = (f"{name}, then {runs.OPENROUTER_LABEL}" for name in (gemini, groq))
    if spend is not None and getattr(spend, "primary", False):
        claude = runs.claude_label(getattr(spend, "model", "") or "claude")
        return f"{claude}, then {gemini}", f"{claude}, then {groq}"
    return gemini, groq


def _last_run_models(store: EvidenceStore) -> str:
    """The models that answered the newest ask run with a step record
    ("Draft m · Verify m · Final check m"), or "Not recorded"."""
    for run in _ask_runs(store, 50):
        if not store.get_run_steps(run["id"]):
            continue
        view = load_run(store, run["id"])
        if view is not None:
            return runs.models_line(view, ("draft", "verify", "final_check"), prefix="")
    return runs.NOT_RECORDED


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _write_kill_switch() -> None:
    try:
        access.require_owner("Turning the kill switch on or off")
    except access.OwnerRequired as exc:
        st.session_state[_REFUSED_KEY] = str(exc)
        return
    runs.resources().store.set_control("kill_switch", bool(st.session_state.get(KILL_KEY)))


def _budget_alert(spend: Any) -> bool:
    """A warning when the Claude ledger cannot be read or today's budget is
    used up (runs then start on the free models). True when one was shown."""
    if spend is None:
        return False
    if getattr(spend, "error", None):
        st.warning(f"The spend ledger could not be read ({spend.error}). Claude calls are refused until it "
                   "can; runs use the free models.", title="Claude budget unknown", icon=":material/savings:")
        return True
    if getattr(spend, "active", False) and not getattr(spend, "primary", False):
        st.warning(f"{ui.fmt_usd(spend.spent_usd)} of {ui.fmt_usd(spend.cap_usd)} spent today. New runs use the "
                   "free models until the UTC day ends.", title="Claude budget used for today",
                   icon=":material/savings:")
        return True
    return False


def _alerts(store: EvidenceStore, kill: bool, eval_id: str | None, eval_metrics: dict, spend: Any) -> None:
    ui.section("Alerts", caption=f"Last {ALERT_HOURS} hours")
    since = datetime.now(timezone.utc) - timedelta(hours=ALERT_HOURS)
    recent = [r for r in _ask_runs(store, 1000) if (_started(r) or since) > since]
    day_rows = load_summaries(store, recent)
    finished = [r for r in day_rows if r["group"] not in UNCOUNTED_GROUPS]
    fired = alerts(window_gates(finished), eval_id, eval_metrics, kill)
    switch, gate_alerts = (fired[:1], fired[1:]) if kill else ([], fired)
    for title, body in switch:
        st.error(body, title=title, icon=":material/block:")
    budget = _budget_alert(spend)
    # Only live runs reach the sources: replayed and eval runs are left out.
    live = [r for r in day_rows if r.get("live")]
    tool = window_gates(live)
    ui.tool_error_alert(tool["tool_errors"], tool["tool_calls"], tool_error_breakdown(live))
    for title, body in gate_alerts:
        st.error(body, title=title, icon=":material/error:")
    if not fired and not tool["tool_errors"] and not budget:
        st.success("No gate failed, and the latest eval run holds its gates.", title="No alerts",
                   icon=":material/check_circle:")


def _safety(store: EvidenceStore, spend: Any) -> None:
    ui.section("Budget and safety",
               caption="Claude answers first while today's budget lasts. Kill switch = the Monitor control "
                       "OR KILL_SWITCH in .env.")
    env_on = bool(get_settings().control.kill_switch)
    control_on = store.get_control("kill_switch") == "1"
    st.session_state[KILL_KEY] = control_on  # before the widget: follows the store
    effective = kill_switch_on(store)
    draft_model, verify_model = _model_chains(spend)
    plate_col, switch_col = st.columns([3, 2], gap="large", vertical_alignment="top")
    with plate_col:
        ui.budget_plate(spend if spend is not None else {}, draft_model=draft_model, verify_model=verify_model,
                        last_run=_last_run_models(store), killed=effective)
    with switch_col:
        st.toggle(
            "Kill switch",
            key=KILL_KEY,
            on_change=_write_kill_switch,
            help="A run started while the switch is on halts before its first step.",
        )
        st.caption(
            f"Effective: {'on' if effective else 'off'} · Monitor control {'on' if control_on else 'off'} · "
            f"KILL_SWITCH in .env {'on' if env_on else 'off'}"
            + (". The .env value keeps the switch on whatever the toggle says." if env_on else "")
        )
        refused = st.session_state.pop(_REFUSED_KEY, None)
        if refused:
            st.error(refused, title="Kill switch not changed", icon=":material/lock:")


def review_counts(store: EvidenceStore) -> dict:
    """Waiting answers (eval runs left out) and the newest verdict per run
    of the manual and X-mention answers: counts and human answer accuracy
    (correct 1, partly correct 0.5, wrong 0; None without a verdict)."""
    reviews = store.list_answer_reviews(origin=REVIEW_ORIGINS, limit=10_000)
    tally = Counter(r.get("verdict") for r in reviews)
    scored = [REVIEW_SCORES[r["verdict"]] for r in reviews if r.get("verdict") in REVIEW_SCORES]
    return {
        "waiting": runs.review_queue_count(store),
        "correct": tally["correct"], "partly_correct": tally["partly_correct"], "wrong": tally["wrong"],
        "reviewed": len(scored),
        "accuracy": statistics.fmean(scored) if scored else None,
    }


def _reviews(store: EvidenceStore) -> None:
    ui.section("Answer review", caption="The newest verdict per answer; eval runs left out.")
    c = review_counts(store)
    st.page_link(nav.page_for("review"), label=f"{c['waiting']:,} answers waiting for review",
                 icon=":material/rate_review:", help="Eval runs are left out, as in Answer review's Waiting list.")
    ui.gate_readouts([
        {"label": "Human answer accuracy", "value": c["accuracy"], "fmt": ui.fmt_score,
         "note": (f"over {ui.fmt_count(c['reviewed'], 'reviewed answer')}" if c["accuracy"] is not None
                  else "no answer reviewed yet")},
        {"label": "Correct", "value": c["correct"], "fmt": "{:,}".format, "note": "answers"},
        {"label": "Partly correct", "value": c["partly_correct"], "fmt": "{:,}".format, "note": "answers"},
        {"label": "Wrong", "value": c["wrong"], "fmt": "{:,}".format, "note": "answers"},
    ])


def _clear_cache() -> None:
    """Delete every answer-cache entry (owner only)."""
    try:
        access.require_owner("Clearing the answer cache")
    except access.OwnerRequired as exc:
        st.session_state[_CACHE_NOTE_KEY] = ("error", str(exc))
        return
    removed = answer_cache.clear(runs.resources().store)
    st.session_state[_CACHE_NOTE_KEY] = ("success", f"Cleared {ui.fmt_count(removed, 'cached answer')}.")


def _answer_cache(store: EvidenceStore) -> None:
    ui.section("Answer cache", caption="A question asked again is served from the cache at no cost. "
                                       "Money saved = each answer's original cost × its cache hits.")
    s = answer_cache.stats(store)
    ui.gate_readouts([
        {"label": "Cached answers", "value": s["entries"], "fmt": "{:,}".format,
         "note": f"{s['answered']:,} answered · {s['abstained']:,} abstained · {s['pinned']:,} pinned"},
        {"label": "Cache hits", "value": s["hits"], "fmt": "{:,}".format, "note": "questions served from the cache"},
        {"label": "Hit rate", "value": s["hit_rate"], "fmt": ui.fmt_score,
         "note": (f"of {ui.fmt_count(s['live_runs'], 'live question')}" if s["hit_rate"] is not None
                  else "no live question yet")},
        {"label": "Money saved", "value": s["saved_usd"], "fmt": ui.fmt_usd, "note": "estimated"},
    ])
    if access.is_owner():
        st.button("Clear cache", key=CLEAR_CACHE_KEY, on_click=_clear_cache, icon=":material/delete_sweep:",
                  disabled=not s["entries"], help="Delete every cached answer. Later questions run again.")
    note = st.session_state.pop(_CACHE_NOTE_KEY, None)
    if note:
        kind, text = note
        (st.error if kind == "error" else st.success)(text, icon=":material/cached:")


def _source_health(store: EvidenceStore) -> None:
    ui.section("Source health", caption=f"Live runs of the last {HEALTH_DAYS} days. Replayed and eval runs "
                                        "never reach the sources, so they are left out.")
    since = datetime.now(timezone.utc) - timedelta(days=HEALTH_DAYS)
    health = source_health(store, since=since, live_only=True)
    used = {s: h for s, h in health.items() if h["calls"] or h["errors"] or h["skipped"]}
    if not used:
        ui.empty_state("No live source calls", f"No live run called a source in the last {HEALTH_DAYS} days.")
        return
    frame = pd.DataFrame({
        "Source": [ui.source_name(s) for s in used],
        "Calls": [h["calls"] for h in used.values()],
        "Success": [h["success"] for h in used.values()],
        "Errors": [h["errors"] for h in used.values()],
        "Rate limited": [h["rate_limited"] for h in used.values()],
        "Timeouts": [h["timeouts"] for h in used.values()],
        "Skipped": [h["skipped"] for h in used.values()],
        "Last error": [h["last_error"] or "" for h in used.values()],
        "When": [_parse(h["last_error_at"]) for h in used.values()],
    })
    st.dataframe(
        frame, hide_index=True, row_height=35, height=table_height(len(frame), len(frame)), placeholder="—",
        alt=f"Calls, success rate, rate-limited calls, timeouts and skipped calls of {len(frame)} sources",
        column_config={
            "Source": st.column_config.TextColumn("Source", width=130),
            "Calls": st.column_config.NumberColumn("Calls", format="%d", width="small",
                                                   help="Calls made (a replayed missing cassette is not one)."),
            "Success": st.column_config.ProgressColumn("Success", format="percent", min_value=0.0, max_value=1.0,
                                                       width="small", help="Calls that returned, of calls made."),
            "Errors": st.column_config.NumberColumn("Errors", format="%d", width="small",
                                                    help="Failed calls other than rate limits."),
            "Rate limited": st.column_config.NumberColumn(
                "Rate limited", format="%d", width=100,
                help="Calls the source refused with HTTP 429: its limit, not an error. A Semantic Scholar "
                     "429 while other sources answered does not count against the tool-call gate."),
            "Timeouts": st.column_config.NumberColumn("Timeouts", format="%d", width="small"),
            "Skipped": st.column_config.NumberColumn(
                "Skipped", format="%d", width="small",
                help="Planned calls not made: after a 429 or a timeout, during the CORE or Semantic Scholar "
                     "cooldown, or when the rate-limit slot was too far away."),
            "Last error": st.column_config.TextColumn("Last error", width="medium"),
            "When": st.column_config.DatetimeColumn("When", format="D MMM, HH:mm", width="small",
                                                    help="Start of the run with the newest error (UTC)."),
        },
    )


def latency_rows(latency: dict[str, dict]) -> list[dict]:
    """One row per source with timed, cut-short or cached calls (the Source
    latency table), in the latency map's order."""
    return [
        {"source": source, "n": row["n"], "p50": row["p50"], "p90": row["p90"], "max": row["max"],
         "cut_short": row.get("cut_short", 0), "cache_hits": row.get("cache_hits", 0)}
        for source, row in latency.items()
        if row["n"] or row.get("cut_short") or row.get("cache_hits")
    ]


def _source_latency(store: EvidenceStore) -> None:
    """Source latency: per source, how long its calls took (median, 90th
    percentile, slowest) over the live runs of the last HEALTH_DAYS days,
    with the calls retrieve's overall deadline cut short and the calls the
    search cache answered (evidence.source_health.latency_by_source)."""
    ui.section("Source latency", caption=f"Live runs of the last {HEALTH_DAYS} days. Calls that ran to the "
                                         "end; cut-short calls and cache hits are counted apart.")
    since = datetime.now(timezone.utc) - timedelta(days=HEALTH_DAYS)
    rows = latency_rows(latency_by_source(store, since=since, live_only=True))
    if not rows:
        ui.empty_state("No timed source calls", "Runs record call durations from now on; none in the "
                                                f"last {HEALTH_DAYS} days yet.")
        return
    frame = pd.DataFrame({
        "Source": [ui.source_name(r["source"]) for r in rows],
        "Calls": [r["n"] for r in rows],
        "Median": [r["p50"] for r in rows],
        "90th pct": [r["p90"] for r in rows],
        "Slowest": [r["max"] for r in rows],
        "Cut short": [r["cut_short"] for r in rows],
        "Cache hits": [r["cache_hits"] for r in rows],
    })
    seconds = {"format": "%.1f s", "width": "small"}
    st.dataframe(
        frame, hide_index=True, row_height=35, height=table_height(len(frame), len(frame)), placeholder="—",
        alt=f"Median, 90th percentile and slowest call time of {len(frame)} sources",
        column_config={
            "Source": st.column_config.TextColumn("Source", width=130),
            "Calls": st.column_config.NumberColumn("Calls", format="%d", width="small",
                                                   help="Calls that ran to the end: answered, failed, "
                                                        "timed out or rate limited."),
            "Median": st.column_config.NumberColumn("Median", **seconds),
            "90th pct": st.column_config.NumberColumn("90th pct", **seconds),
            "Slowest": st.column_config.NumberColumn("Slowest", **seconds),
            "Cut short": st.column_config.NumberColumn(
                "Cut short", format="%d", width="small",
                help="Calls still running when retrieve's overall deadline (3 s after enough sources "
                     "answered, 12 s at most) cancelled them. Not errors."),
            "Cache hits": st.column_config.NumberColumn(
                "Cache hits", format="%d", width="small",
                help="Planned calls the search cache answered without a request."),
        },
    )


def _parse(value: Any) -> datetime | None:
    return _started({"started_at": value}) if value else None


def _gates(rows: list[dict], live_rows: list[dict], eval_id: str | None, eval_metrics: dict) -> None:
    gates = window_gates(rows)
    # Tool calls count only where a run reached the sources: the live runs of
    # the last HEALTH_DAYS days (not the run window, which eval runs fill).
    live = window_gates(live_rows)
    eval_note = f"eval run {eval_id}" if eval_id else "needs a scored eval run"
    missing_note = f"no value in eval run {eval_id}" if eval_id else eval_note

    def from_eval(name: str) -> float | None:
        return eval_metrics.get(name) if eval_id else None

    ui.gate_readouts([
        {"label": "Median time to draft", "value": gates["time_to_draft_s"],
         "gate": TIME_TO_DRAFT_GATE_S, "higher_is_better": False, "scale": TIME_TO_DRAFT_GATE_S * 2,
         "fmt": ui.fmt_duration,
         "note": (f"gate < {TIME_TO_DRAFT_GATE_S:.0f} s · {ui.fmt_count(gates['time_to_draft_n'], 'run')} drafted"
                  if gates["time_to_draft_s"] is not None else "no run reached a draft")},
        {"label": "Tool-call success", "value": live["tool_success"], "gate": TOOL_SUCCESS_GATE,
         "fmt": ui.fmt_rate,
         "note": (f"gate ≥ {ui.fmt_rate(TOOL_SUCCESS_GATE)} · live runs, last {HEALTH_DAYS} days"
                  if live["tool_success"] is not None
                  else f"no live run called a source in the last {HEALTH_DAYS} days")},
        {"label": "Mean faithfulness", "value": gates["faithfulness"], "gate": FAITHFULNESS_GATE,
         "fmt": ui.fmt_score,
         "note": (f"gate ≥ {ui.fmt_score(FAITHFULNESS_GATE)} · {ui.fmt_count(gates['faithfulness_n'], 'run')} verified"
                  if gates["faithfulness"] is not None else "no verify step recorded")},
        {"label": "Mean relevance", "value": gates["relevance"], "gate": RELEVANCE_GATE, "fmt": ui.fmt_score,
         "note": (f"gate ≥ {ui.fmt_score(RELEVANCE_GATE)} · model judgement"
                  if gates["relevance"] is not None else "no verify step recorded")},
        {"label": "Mean completeness", "value": gates["completeness"], "gate": FINAL_COMPLETENESS_GATE,
         "fmt": ui.fmt_score,
         "note": (f"gate ≥ {ui.fmt_score(FINAL_COMPLETENESS_GATE)} · "
                  f"{ui.fmt_count(gates['completeness_n'], 'final check')}"
                  if gates["completeness"] is not None else "no final check measured it")},
        {"label": "Abstention accuracy", "value": from_eval("abstention_accuracy"),
         "gate": ABSTENTION_ACCURACY_GATE, "fmt": ui.fmt_score,
         "note": (f"gate ≥ {ui.fmt_score(ABSTENTION_ACCURACY_GATE)} · {eval_note}"
                  if from_eval("abstention_accuracy") is not None else missing_note)},
        {"label": "Citation validity", "value": from_eval("citation_validity"),
         "gate": CITATION_VALIDITY_GATE, "fmt": ui.fmt_score,
         "note": (f"gate = {ui.fmt_score(CITATION_VALIDITY_GATE)} · {eval_note}"
                  if from_eval("citation_validity") is not None else missing_note)},
    ])


def _trend(rows: list[dict], key: str, *, title: str, gate: float, gate_text: str,
           higher_is_better: bool = True, rate: bool = False) -> None:
    points = [(r["started"], r[key], r["id"][:8]) for r in rows
              if r[key] is not None and r["started"] is not None]
    st.caption(f"{title} · {ui.fmt_count(len(points), 'run')}")
    if len(points) < 2:
        st.caption("A trend needs two runs that recorded this figure; the gate tile has the value.")
        return
    t = ui.tokens()
    frame = pd.DataFrame(points, columns=["Started", "Value", "Run"]).sort_values("Started")
    frame["Misses"] = frame["Value"] < gate if higher_is_better else frame["Value"] > gate
    one_day = frame["Started"].dt.date.nunique() == 1
    x = alt.X("Started:T", title=None,
              axis=alt.Axis(format="%H:%M" if one_day else "%d %b", labelAngle=0, tickCount=3, grid=False))
    top = max(float(frame["Value"].max()), gate) * 1.15 if not rate else 1.0
    y = alt.Y("Value:Q", title=None, scale=alt.Scale(domain=[0, top], nice=False),
              axis=alt.Axis(tickCount=3, format=".0%" if rate else (".2f" if top <= 1.5 else "d")))
    fmt = ".0%" if rate else ".2f"
    line = alt.Chart(frame).mark_line(color=t["ink"], strokeWidth=2, point=alt.OverlayMarkDef(
        color=t["ink"], size=28, filled=True)).encode(
        x=x, y=y, tooltip=[alt.Tooltip("Run:N"), alt.Tooltip("Value:Q", title=title, format=fmt),
                           alt.Tooltip("Started:T", format="%d %b %Y, %H:%M")],
    )
    misses = alt.Chart(frame[frame["Misses"]]).mark_point(
        shape="cross", size=90, filled=True, color=t["verdict"]["contradicted"]).encode(x=x, y=y)
    chart = alt.layer(line, misses, *ui.gate_rule(gate, gate_text)).properties(padding={"right": 78, "top": 8})
    n_miss = int(frame["Misses"].sum())
    st.altair_chart(ui.style_chart(chart, height=180), width="stretch",
                    alt=f"{title} per run in start order; {n_miss} of {len(frame)} miss the gate")


def _status_bands(rows: list[dict]) -> None:
    dated = [r for r in rows if r["started"] is not None]
    days = sorted({r["started"].date() for r in dated})
    if len(days) < 2:
        return  # one day is one block: the outcome tiles already say it
    counts = Counter((r["started"].date(), r["group"]) for r in dated)
    groups = [g for g in GROUP_ORDER if any(k[1] == g for k in counts)]
    frame = pd.DataFrame([{"Day": pd.Timestamp(d), "Outcome": group_label(g), "Runs": n}
                          for (d, g), n in counts.items()])
    chart = alt.Chart(frame).mark_bar().encode(
        x=alt.X("Day:T", title=None, timeUnit="yearmonthdate",
                axis=alt.Axis(format="%d %b", labelAngle=0, grid=False)),
        y=alt.Y("sum(Runs):Q", title="Runs", axis=alt.Axis(tickCount=4, tickMinStep=1, format="d")),
        color=alt.Color("Outcome:N", scale=outcome_scale(groups),
                        legend=alt.Legend(orient="bottom", title=None, direction="horizontal")),
        order=alt.Order("Outcome:N"),
        tooltip=[alt.Tooltip("Day:T", format="%d %b %Y"), "Outcome:N", "Runs:Q"],
    )
    st.caption(f"Status bands by day · {ui.fmt_count(len(days), 'day')}")
    st.altair_chart(ui.style_chart(chart, height=220), width="stretch",
                    alt=f"Runs per day by outcome over {len(days)} days: "
                        + ", ".join(group_label(g) for g in groups))


def _trends(rows: list[dict], live_rows: list[dict]) -> None:
    ui.section("Trends", caption="Each point is one run, in start order. The dashed line is the gate.")
    left, mid, right = st.columns(3, gap="medium")
    with left:
        _trend(rows, "faithfulness", title="Faithfulness", gate=FAITHFULNESS_GATE,
               gate_text=f"gate {ui.fmt_score(FAITHFULNESS_GATE)}")
    with mid:
        _trend(rows, "time_to_draft_s", title="Time to draft (s)", gate=TIME_TO_DRAFT_GATE_S,
               gate_text=f"gate {TIME_TO_DRAFT_GATE_S:.0f} s", higher_is_better=False)
    with right:
        per_run = [dict(r, tool_success=(1 - len(r["tool_errors"]) / r["tool_calls"])
                        if r["tool_calls"] else None) for r in live_rows]
        _trend(per_run, "tool_success", title="Tool-call success", gate=TOOL_SUCCESS_GATE,
               gate_text=f"gate {ui.fmt_rate(TOOL_SUCCESS_GATE)}", rate=True)
    _status_bands(rows)


def _recent(store: EvidenceStore) -> None:
    ui.section("Recent runs", caption=f"The newest {RECENT_RUNS} ask runs, any status.")
    rows = load_summaries(store, _ask_runs(store, RECENT_RUNS))
    if not rows:
        ui.empty_state("No ask runs yet", "Ask a question on the Ask page to record one.")
        return
    frame = pd.DataFrame({
        "Question": [r["question"] for r in rows],
        "Status": [status_label(r["effective_status"], r["origin"]) for r in rows],
        "Origin": [origin_label(r["origin"]) for r in rows],
        "Duration": [r["duration_s"] for r in rows],
        "Started": [r["started"] for r in rows],
        "Open": [run_link(r["id"]) for r in rows],
    })
    st.dataframe(
        frame, hide_index=True, row_height=35, height=table_height(len(frame)), placeholder="—",
        alt=f"The {len(rows)} newest ask runs with status, origin, duration and start time",
        column_config={
            "Question": st.column_config.TextColumn("Question", width="large"),
            "Status": st.column_config.TextColumn("Status", width="medium"),
            "Origin": st.column_config.TextColumn("Origin", width="small"),
            "Duration": st.column_config.NumberColumn("Duration", format="%.1f s", width="small"),
            "Started": st.column_config.DatetimeColumn("Started", format="D MMM YYYY, HH:mm", width="medium"),
            "Open": st.column_config.LinkColumn("Open", display_text="Open", width="small",
                                                help="Open the run on Observe."),
        },
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Hosting diagnostics (owner only)
# ---------------------------------------------------------------------------


def _parse_ip(raw: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """An address from an X-Forwarded-For entry ("1.2.3.4", "1.2.3.4:5678",
    "[2001:db8::1]:443", "2001:db8::1"); None when it is not one."""
    text = (raw or "").strip()
    if text.startswith("[") and "]" in text:
        text = text[1:text.index("]")]
    elif text.count(":") == 1 and "." in text:
        text = text.split(":", 1)[0]
    try:
        return ipaddress.ip_address(text)
    except ValueError:
        return None


def mask_ip(raw: str | None) -> str:
    """The address's /16 network ("203.0.0.0/16"), or "not an IP"."""
    ip = _parse_ip(raw)
    return str(ipaddress.ip_network(f"{ip}/16", strict=False)) if ip is not None else "not an IP"


def ip_kind(raw: str | None) -> str:
    """public, private (incl. any other non-routable range), loopback,
    link-local or "not an IP"."""
    ip = _parse_ip(raw)
    if ip is None:
        return "not an IP"
    if ip.is_loopback:
        return "loopback"
    if ip.is_link_local:
        return "link-local"
    return "public" if ip.is_global else "private"


def forwarded_shape(xff: str, client_ip: str | None, hops: int) -> dict:
    """The X-Forwarded-For chain without its addresses: per entry (left to
    right) its position from the right, /16 network, kind, whether it equals
    st.context.ip_address and whether it is the visitor key under
    TRUSTED_PROXY_HOPS = ``hops`` (quota.visitor_key's rule)."""
    entries = [e.strip() for e in (xff or "").split(",") if e.strip()]
    count = len(entries)
    key_index = max(0, count - max(1, hops)) if count else None
    rows = [{
        "position": i + 1,
        "from_right": count - i,
        "network": mask_ip(entry),
        "kind": ip_kind(entry),
        "matches_ip_address": bool(client_ip) and _parse_ip(entry) == _parse_ip(client_ip),
        "visitor_key": i == key_index,
    } for i, entry in enumerate(entries)]
    return {
        "count": count,
        "trusted_proxy_hops": hops,
        "visitor_position": key_index + 1 if key_index is not None else None,
        "rows": rows,
    }


def forwarding_headers(headers: Mapping[str, Any] | None) -> list[str]:
    """Which FORWARDING_HEADERS the request carried (names only, sorted)."""
    present = {str(k).lower() for k in (headers or {}).keys()}
    return sorted(name for name in FORWARDING_HEADERS if name.lower() in present)


def _request_context() -> tuple[Mapping[str, Any], str, str | None]:
    """(headers, the joined X-Forwarded-For value(s), st.context.ip_address)."""
    try:
        headers = st.context.headers or {}
    except Exception:  # noqa: BLE001 - no request (bare mode)
        headers = {}
    try:
        ip = st.context.ip_address
    except Exception:  # noqa: BLE001
        ip = None
    return headers, quota.forwarded_for(headers), ip  # the chain quota.visitor_key reads


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _hosting_diagnostics() -> None:
    """Owner only: what the proxy and the hosted data sync look like here."""
    if not access.is_owner():
        return
    with st.expander("Hosting diagnostics", icon=":material/dns:"):
        headers, xff, ip = _request_context()
        hops = quota._proxy_hops()
        shape = forwarded_shape(xff, ip, hops)
        st.markdown("**Visitor address**")
        st.caption(f"st.context.ip_address: {mask_ip(ip) if ip else '—'} ({ip_kind(ip) if ip else 'none'}). "
                   f"X-Forwarded-For: {shape['count']} entr{'y' if shape['count'] == 1 else 'ies'}. "
                   f"Forwarding headers present: {', '.join(forwarding_headers(headers)) or 'none'}.")
        if shape["rows"]:
            st.dataframe(
                [{"From the left": r["position"], "From the right": r["from_right"],
                  "Network (/16)": r["network"], "Kind": r["kind"],
                  "= ip_address": _fmt(r["matches_ip_address"]),
                  "Visitor key": "◀ this one" if r["visitor_key"] else ""} for r in shape["rows"]],
                hide_index=True, width="stretch",
            )
            st.caption(f"TRUSTED_PROXY_HOPS = {hops}: the visitor key is entry {shape['visitor_position']} "
                       f"from the left ({hops} from the right). Set TRUSTED_PROXY_HOPS to the 'From the right' "
                       "number of the entry that changes when you open the app from another network "
                       "(a phone on mobile data), then reboot the app.")
        else:
            st.caption(f"TRUSTED_PROXY_HOPS = {hops}. No X-Forwarded-For header: every visitor shares one "
                       "hourly allowance (VISITOR_HOURLY_RUNS); PUBLIC_DAILY_RUNS still caps the free models.")

        sync = data_sync.status()
        st.markdown("**Data sync**")
        if not sync["hosted"]:
            st.caption("Not hosted: HF_DATA_REPO and HF_TOKEN plus SPACE_ID or HF_DATA_PUSH=1 are needed. "
                       "This process never pulls or pushes data/.")
        else:
            st.caption(
                f"Dataset {sync['repo']}. Start-up pull in this process: {_fmt(sync['pull_this_process'])}; "
                f"last pull {_fmt(sync.get('pull'))} at {_fmt(sync.get('pulled_at'))}; "
                f"last push {_fmt(sync.get('pushed_at'))}. Pushes blocked: {_fmt(sync.get('blocked'))}"
                f"{' (' + sync['block_reason'] + ')' if sync.get('block_reason') else ''}. "
                f"Changed since the last sync: {_fmt(sync.get('changed'))}. Background pusher: {sync['pusher']}, "
                f"every {_fmt(sync['push_every_min'])} min and soon after each run or review; last check "
                f"{_fmt(sync['last_push_check'])} ({_fmt(sync['last_push_result'])})."
            )

        info = embed.describe()
        st.markdown("**Embeddings**")
        st.caption(f"{info['model']} on {info['backend']}, {info['threads']} thread(s), "
                   f"{'loaded' if info['loaded'] else 'not loaded yet'}; model files in {info['cache_dir']}.")


def _window_rows(store: EvidenceStore, window: int) -> list[dict]:
    finished = [r for r in _ask_runs(store, max(window * 4, 1000)) if _finished(r)][:window]
    return load_summaries(store, finished)


def _render_page() -> None:
    ui.page_header("Monitor")
    store = runs.resources().store
    kill = kill_switch_on(store)
    eval_id, eval_metrics = latest_scored_eval_run(store)
    spend = _claude_spend()

    _alerts(store, kill, eval_id, eval_metrics, spend)
    _safety(store, spend)
    _reviews(store)
    _answer_cache(store)
    _source_health(store)
    _source_latency(store)

    window: Any = st.session_state.get(_WINDOW_KEY) or DEFAULT_WINDOW
    rows = _window_rows(store, int(window))
    ui.section("Gates", caption=f"The newest {ui.fmt_count(len(rows), 'finished ask run')}; "
                                "legacy and in-progress runs are not counted.")
    st.segmented_control(
        "Window", list(WINDOWS), default=DEFAULT_WINDOW, key=_WINDOW_KEY, required=True,
        format_func=lambda n: f"Last {n}", label_visibility="collapsed",
        help="How many of the newest finished ask runs Gates, Outcomes and Trends cover. Tool-call "
             f"success counts the live runs of the last {HEALTH_DAYS} days instead, as Source health does.",
    )
    if rows:
        live_rows = _live_rows(store, datetime.now(timezone.utc) - timedelta(days=HEALTH_DAYS))
        _gates(rows, live_rows, eval_id, eval_metrics)
        ui.section("Outcomes", caption="Rates over completed runs; error share over finished runs.")
        ui.gate_readouts(outcome_readouts(outcome_counts(rows)))
        _trends(rows, live_rows)
    else:
        ui.empty_state("No finished ask runs", "Ask a question on the Ask page, or run the eval set.")

    _recent(store)
    _hosting_diagnostics()


def render() -> None:
    """Draw the Monitor page (body in _render_page, reached by module path)."""
    from qa_agent.console._pages.monitor import _render_page

    _render_page()
