"""Analyze page: how the recorded runs ended, why the rest gave no answer,
and what the human verdicts say about the answers.

Every number here is computed from the runs' own records (runview.load_run:
the runs row plus the run_steps the graph wrote while the run was in
progress), grouped by the closed status vocabulary (runview.status_group;
the retired post pipeline's statuses count as answered):

- Outcomes: answer rate, abstained share, failed-verification share and
  error share, each naming its population. completed = finished runs minus
  error minus halted. Legacy statuses (``verified`` on an ask run) and runs
  still pending are shown in the distribution but never counted.
- Why runs did not answer: one row per finished run that gave no answer,
  with runview.reason_category(view) (a failed final check is its own
  category), charted by category and coloured by the same outcome map as
  the Outcomes chart. Each row opens the run on Observe through an "Open"
  link (``observe?run=<id>``).
- Answers and human verdicts: the answered runs with the newest answer
  review (Correct, Partly correct, Wrong or Not reviewed), the final
  check's completeness and an "Open" link to Answer review; human answer
  accuracy over the reviewed ones. "Human review" in More filters narrows
  every section to runs with that verdict.
- Faithfulness: a histogram over runs that have a verify step (its score,
  never eval_results for a non-eval run), with the gate as a pencil rule.
- Tool errors: the retrieve step's tool_errors counted by source, over the
  tool calls of the same runs, in neutral ink.
- Two eval runs compared metric by metric (the runner's 13 metrics).

Shared with the Monitor and Answer review pages: the display vocabulary
(STATUS_LABELS, ORIGIN_LABELS, MODE_LABELS, status_label, origin_label,
mode_label, group_label), outcome_group, summarise, load_summaries,
outcome_counts, outcome_readouts, eval_run_metrics, GROUP_ORDER, GROUP_INK
and the Altair helpers (outcome_scale, hbar_chart). Every stored string that
reaches HTML goes through the escaping ui helpers; one engine (Altair).
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timezone
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from qa_agent.console import runs, ui
from qa_agent.evals.runner import AGGREGATE_QUESTION_ID, METRIC_NAMES, REVIEW_SCORES
from qa_agent.evidence.runview import (
    ASK_ORIGINS,
    REASON_CATEGORIES,
    RunView,
    load_run,
    reason_category,
    status_group,
)
from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.retrieve import QUESTION_SOURCES, TERM_SOURCES
from qa_agent.nodes.verify import FAITHFULNESS_GATE

# ---------------------------------------------------------------------------
# Vocabulary (shared with Monitor and Review): one wording per fact
# ---------------------------------------------------------------------------

# runview groups plus "interrupted": a pending run older than an hour
# (runview's effective_status), shown apart from runs still in progress.
GROUP_ORDER = (
    "answered",
    "explained",
    "abstained",
    "failed_verification",
    "error",
    "halted",
    "in_progress",
    "interrupted",
    "legacy",
)
# Groups that are not finished outcomes of the closed vocabulary: never counted.
UNCOUNTED_GROUPS = frozenset({"in_progress", "interrupted", "legacy"})
# Group -> verdict ink: the one outcome map every chart shares (DESIGN.md, Charts).
GROUP_INK = {
    "answered": "supported",
    "explained": "supported",
    "abstained": "not_found",
    "halted": "not_found",
    "failed_verification": "contradicted",
    "error": "contradicted",
    "interrupted": "contradicted",
    "in_progress": "pending",
    "legacy": "pending",
}
GROUP_LABELS = {
    "answered": "Answered",
    "explained": "Explained",
    "abstained": "Abstained",
    "failed_verification": "Failed verification",
    "error": "Error",
    "halted": "Halted",
    "in_progress": "In progress",
    "interrupted": "Interrupted",
    "legacy": "Legacy",
}
# The status label map (DESIGN.md, Labels and vocabulary).
STATUS_LABELS = {
    "answered": "Answered",
    # The retired post pipeline's statuses read as what they mean now.
    "awaiting_approval": "Answered",
    "not_publishable": "Answered",
    "approved": "Answered",
    "failed_verification": "Failed verification",
    "abstained": "Abstained",
    "failed": "Error",
    "failed_model_unavailable": "Error: model unavailable",
    "halted": "Halted",
    "pending": "In progress",
    "interrupted": "Interrupted",
    "verified": "Explained",
    "legacy": "Legacy",
}
ORIGIN_LABELS = {"manual": "Manual", "eval": "Eval", "x_mention": "X mention", "learn": "Learn"}
MODE_LABELS = {"live": "Live", "replay": "Replay", "record": "Record", "record_missing": "Record missing",
               "": "Not recorded"}
REASON_LABELS = {
    "interrupted": "Interrupted",
    "halted": "Halted",
    "model_unavailable": "Model unavailable",
    "exception": "Error in a step",
    "guardrail": "Refused by a guardrail",
    "no_passages": "No passages found",
    "no_tier_evidence": "No tier-1 or tier-2 evidence",
    "invalid_citations": "Invalid citations",
    "unsupported_claims": "Unsupported claims",
    "tier_rule": "Tier rule not met",
    "not_relevant": "Answer not relevant",
    "final_check_failed": "Final check failed",
    "other": "Other",
}
METRIC_LABELS = {
    "retrieval_recall_at_10": "Retrieval recall at 10",
    "time_to_draft_s": "Time to draft (s)",
    "model_cost_per_run": "Model cost per run",
    "tool_call_success": "Tool-call success",
    "human_answer_accuracy": "Human answer accuracy",
}
# Human answer review: the verdict that counts per run (store.ANSWER_VERDICTS)
# plus "none" for an answer nobody has marked yet.
REVIEW_FILTERS = ("correct", "partly_correct", "wrong", "none")
REVIEW_LABELS = {**ui.REVIEW_LABELS, "none": "Not reviewed"}
# Retrieve tool name -> source key (a tool error records the tool it called).
TOOL_SOURCES = {tool: source for source, tool, _ in TERM_SOURCES + QUESTION_SOURCES}

RUN_LIMIT = 500
TABLE_ROWS = 10  # whole rows shown before a table scrolls (DESIGN.md, Tables)
_ORIGIN_KEY = "analyze_origin"
_GROUPS_KEY = "analyze_groups"
_MODES_KEY = "analyze_modes"
_DATES_KEY = "analyze_dates"
_REVIEWS_KEY = "analyze_reviews"


def _words(key: str) -> str:
    text = str(key or "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def group_label(group: str) -> str:
    return GROUP_LABELS.get(group, _words(group))


def status_label(status: str | None, origin: str | None = None) -> str:
    """The status as people read it ("Awaiting approval"); a legacy status says "Legacy"."""
    status = str(status or "pending")
    if status in ("interrupted", "legacy"):
        return STATUS_LABELS[status]
    if status_group(status, origin) == "legacy":
        return "Legacy"
    return STATUS_LABELS.get(status, _words(status))


def origin_label(origin: str | None) -> str:
    return ORIGIN_LABELS.get(str(origin or "manual"), _words(str(origin)))


def mode_label(mode: str | None) -> str:
    return MODE_LABELS.get(str(mode or ""), _words(str(mode)))


def reason_label(reason: str | None) -> str:
    return REASON_LABELS.get(str(reason or ""), _words(str(reason or "")))


def metric_label(name: str) -> str:
    return METRIC_LABELS.get(name, _words(name))


def review_label(verdict: str | None) -> str:
    return REVIEW_LABELS.get(str(verdict or "none"), _words(str(verdict)))


def table_height(rows: int, limit: int = TABLE_ROWS) -> int:
    """Whole rows only: rows * 35 + 38 px, up to ``limit`` rows."""
    return max(1, min(rows, limit)) * 35 + 38


def run_link(run_id: str, page: str = "observe") -> str:
    """The relative link a LinkColumn opens: the run on another workbench page."""
    return f"{page}?run={run_id}"


def outcome_group(view: RunView) -> str:
    """The run's group; an old pending run is "interrupted", not in progress."""
    if view.effective_status == "interrupted":
        return "interrupted"
    return status_group(view.status, view.origin)


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


_ERROR_KIND = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Timeout))\b")
_WITHIN = re.compile(r"within ([0-9.]+) s")


def error_kind(error: Any) -> str:
    """"TimeoutError (10 s)" from "TimeoutError: no reply within 10 s"; "Error" when unnamed."""
    text = str(error or "")
    match = _ERROR_KIND.match(text)
    kind = match.group(1).rsplit(".", 1)[-1] if match else "Error"
    within = _WITHIN.search(text)
    return f"{kind} ({within.group(1)} s)" if kind == "TimeoutError" and within else kind


def summarise(view: RunView) -> dict:
    """One run as the row Analyze and Monitor count: group, reason and the
    figures its own steps recorded (None where the run has no such step)."""
    group = outcome_group(view)
    verification = view.verification
    retrieval = view.retrieval
    check = view.final_check or {}
    raw_errors = [e for e in ((retrieval or {}).get("tool_errors") or []) if isinstance(e, dict)]
    tool_errors = [str(e.get("tool") or "unknown") for e in raw_errors]
    mode = view.run.get("mode") or ""
    scholar_mode = (retrieval or {}).get("scholar_mode")
    review = view.review or {}
    return {
        "id": view.run_id,
        "question": view.question,
        "origin": view.origin,
        "mode": mode,
        # True when the run reached the real sources: not replayed, not an eval run.
        "live": mode != "replay" and view.origin != "eval" and scholar_mode != "replay",
        "status": view.status,
        "effective_status": view.effective_status,
        "group": group,
        "reason": None if group in ("legacy", "answered") else reason_category(view),
        "status_reason": view.status_reason or "",
        "started_at": view.run.get("started_at") or "",
        "started": _parse_time(view.run.get("started_at")),
        "faithfulness": _number(verification.get("faithfulness")) if verification is not None else None,
        "relevance": _number(verification.get("relevance_score")) if verification is not None else None,
        "completeness": None if check.get("skipped") else _number(check.get("completeness")),
        "answered": group == "answered" and bool(view.answer),
        "review": review.get("verdict") if review else None,
        "review_note": str(review.get("note") or "") if review else "",
        "cost_usd": _number(view.cost_usd),
        "tool_calls": int(retrieval.get("tool_calls") or 0) if retrieval is not None else None,
        "tool_errors": tool_errors,
        # (source key, error kind) per failed call, for breakdowns by source.
        "tool_error_detail": [
            (TOOL_SOURCES.get(tool, tool), error_kind(e.get("error")))
            for tool, e in zip(tool_errors, raw_errors)
        ],
        "time_to_draft_s": view.time_to_draft_s,
        "duration_s": _number(view.duration_s),
        "is_legacy": view.is_legacy,
    }


def load_summaries(store: EvidenceStore, run_rows: Iterable[dict]) -> list[dict]:
    """summarise(load_run(...)) for each run row, in the given order."""
    out: list[dict] = []
    for row in run_rows:
        view = load_run(store, row["id"])
        if view is not None:
            out.append(summarise(view))
    return out


def _share(n: int, d: int) -> float | None:
    return n / d if d else None


def outcome_counts(rows: Sequence[dict]) -> dict:
    """The success definitions over summarised rows: finished = counted
    groups; completed = finished − error − halted; rates over completed,
    error share over finished."""
    g = Counter(r["group"] for r in rows)
    finished = sum(n for k, n in g.items() if k not in UNCOUNTED_GROUPS)
    error, halted = g["error"], g["halted"]
    completed = finished - error - halted
    answered = g["answered"]
    return {
        "runs": len(rows),
        "finished": finished,
        "completed": completed,
        "answered": answered,
        "abstained": g["abstained"],
        "failed_verification": g["failed_verification"],
        "error": error,
        "halted": halted,
        "legacy": g["legacy"],
        "pending": g["in_progress"] + g["interrupted"],
        "answer_rate": _share(answered, completed),
        "abstained_share": _share(g["abstained"], completed),
        "failed_verification_share": _share(g["failed_verification"], completed),
        "error_share": _share(error, finished),
    }


def outcome_readouts(c: dict) -> list[dict]:
    """gate_readouts items for outcome_counts, each naming its population."""
    of_completed = f"of {ui.fmt_count(c['completed'])} completed"
    return [
        {"label": "Answer rate", "value": c["answer_rate"], "fmt": ui.fmt_rate,
         "note": f"{ui.fmt_count(c['answered'])} answered {of_completed}"},
        {"label": "Abstained share", "value": c["abstained_share"], "fmt": ui.fmt_rate,
         "note": f"{ui.fmt_count(c['abstained'])} abstained {of_completed}"},
        {"label": "Failed verification", "value": c.get("failed_verification_share"), "fmt": ui.fmt_rate,
         "note": f"{ui.fmt_count(c.get('failed_verification', 0))} failed {of_completed}"},
        {"label": "Error share", "value": c["error_share"], "fmt": ui.fmt_rate,
         "note": f"{ui.fmt_count(c['error'], 'error')} of {ui.fmt_count(c['finished'])} finished"},
    ]


def eval_run_metrics(store: EvidenceStore, eval_run_id: str) -> dict[str, float]:
    """The runner's metrics for one eval run: its "_aggregate" rows when
    stored, else the mean (median for time_to_draft_s) of the per-question
    values. Metrics that were never measured are absent."""
    agg: dict[str, float] = {}
    per: dict[str, list[float]] = {}
    for r in store.get_eval_run_results(eval_run_id):
        value = _number(r.get("value"))
        if value is None:
            continue
        if r.get("question_id") == AGGREGATE_QUESTION_ID:
            agg[r["metric"]] = value
        else:
            per.setdefault(r["metric"], []).append(value)
    out: dict[str, float] = {}
    for name in METRIC_NAMES:
        if name in agg:
            out[name] = agg[name]
        elif per.get(name):
            values = per[name]
            out[name] = statistics.median(values) if name == "time_to_draft_s" else statistics.fmean(values)
    return out


def latest_scored_eval_run(store: EvidenceStore) -> tuple[str | None, dict[str, float]]:
    """(eval_run_id, metrics) of the newest eval run that has results."""
    for row in store.list_eval_runs():
        metrics = eval_run_metrics(store, row["eval_run_id"])
        if metrics:
            return row["eval_run_id"], metrics
    return None, {}


# ---------------------------------------------------------------------------
# Charts: Altair, one theme (ui.style_chart), one outcome map (GROUP_INK)
# ---------------------------------------------------------------------------


def outcome_scale(groups: Sequence[str]) -> alt.Scale:
    """Colour scale over group labels with the shared outcome inks."""
    t = ui.tokens()
    return alt.Scale(domain=[group_label(g) for g in groups],
                     range=[t["verdict"][GROUP_INK.get(g, "pending")] for g in groups])


def _bar_height(n: int, *, legend: bool = False) -> int:
    """Total chart height: Streamlit fits the axes (and a legend) inside it,
    so each bar keeps a 34 px band."""
    return max(180, 34 * n + 72 + (44 if legend else 0))


def hbar_chart(frame: pd.DataFrame, *, y: str, x: str, x_title: str, order: Sequence[str],
               color: alt.Color | None = None) -> alt.LayerChart:
    """Horizontal bars with the count printed at each bar's end."""
    t = ui.tokens()
    y_enc = alt.Y(f"{y}:N", sort=list(order), title=None, axis=alt.Axis(labelLimit=200))
    x_enc = alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(tickMinStep=1, format="d"))
    bars = alt.Chart(frame).mark_bar(color=t["ink"], cornerRadiusEnd=2).encode(
        y=y_enc, x=x_enc, color=color if color is not None else alt.value(t["ink"]),
        tooltip=[alt.Tooltip(f"{y}:N", title=""), alt.Tooltip(f"{x}:Q", title=x_title)],
    )
    labels = alt.Chart(frame).mark_text(align="left", dx=4, color=t["ink_soft"]).encode(
        y=y_enc, x=x_enc, text=alt.Text(f"{x}:Q", format=","),
    )
    return alt.layer(bars, labels).properties(padding={"right": 28})


def _chart_groups(rows: list[dict]) -> None:
    counts = Counter(r["group"] for r in rows)
    groups = [g for g in GROUP_ORDER if counts.get(g)]
    frame = pd.DataFrame({"Outcome": [group_label(g) for g in groups], "Runs": [counts[g] for g in groups]})
    chart = hbar_chart(frame, y="Outcome", x="Runs", x_title="Runs", order=frame["Outcome"].tolist(),
                       color=alt.Color("Outcome:N", scale=outcome_scale(groups), legend=None))
    st.altair_chart(
        ui.style_chart(chart, height=_bar_height(len(groups))), width="stretch",
        alt="Runs by outcome: " + ", ".join(f"{group_label(g)} {counts[g]}" for g in groups),
    )


def _chart_reasons(missed: list[dict]) -> None:
    """Runs per reason, each bar split by the runs' outcome, in the shared inks."""
    pairs = Counter((r["reason"], r["group"]) for r in missed)
    reasons = [c for c in REASON_CATEGORIES if any(k[0] == c for k in pairs)]
    reasons += sorted({k[0] for k in pairs} - set(reasons))
    groups = [g for g in GROUP_ORDER if any(k[1] == g for k in pairs)]
    groups += sorted({k[1] for k in pairs} - set(groups))
    # One legend entry per ink: outcomes that share a colour share an entry
    # ("Failed verification, error or interrupted"), so no two swatches match.
    ink_of = {g: GROUP_INK.get(g, "pending") for g in groups}
    inks = list(dict.fromkeys(ink_of[g] for g in groups))

    def _ink_label(ink: str) -> str:
        names = [group_label(g) for g in groups if ink_of[g] == ink]
        names = [names[0]] + [n[:1].lower() + n[1:] for n in names[1:]]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]

    ink_labels = {ink: _ink_label(ink) for ink in inks}
    frame = pd.DataFrame(
        [{"Reason": reason_label(reason), "Outcome": ink_labels[ink_of[group]], "Runs": n}
         for (reason, group), n in pairs.items()]
    )
    frame = frame.groupby(["Reason", "Outcome"], as_index=False)["Runs"].sum()
    t = ui.tokens()
    scale = alt.Scale(domain=[ink_labels[i] for i in inks], range=[t["verdict"][i] for i in inks])
    order = [reason_label(c) for c in reasons]
    totals = frame.groupby("Reason", as_index=False)["Runs"].sum()
    y_enc = alt.Y("Reason:N", sort=order, title=None, axis=alt.Axis(labelLimit=200))
    bars = alt.Chart(frame).mark_bar().encode(
        y=y_enc,
        x=alt.X("sum(Runs):Q", title="Runs", axis=alt.Axis(tickMinStep=1, format="d")),
        color=alt.Color("Outcome:N", scale=scale,
                        legend=alt.Legend(orient="bottom", title=None, direction="horizontal", labelLimit=400)),
        order=alt.Order("Outcome:N"),
        tooltip=["Reason:N", "Outcome:N", "Runs:Q"],
    )
    labels = alt.Chart(totals).mark_text(align="left", dx=4, color=t["ink_soft"]).encode(
        y=y_enc, x=alt.X("Runs:Q"), text=alt.Text("Runs:Q", format=","),
    )
    chart = alt.layer(bars, labels).properties(padding={"right": 28})
    st.altair_chart(
        ui.style_chart(chart, height=_bar_height(len(reasons), legend=True)), width="stretch",
        alt="Runs that gave no answer, by reason: "
            + ", ".join(f"{reason_label(c)} {int(totals[totals['Reason'] == reason_label(c)]['Runs'].sum())}"
                        for c in reasons),
    )


def _chart_faithfulness(values: list[float]) -> None:
    t = ui.tokens()
    step, bins = 0.05, 20
    counts = Counter(max(0, min(int(v / step), bins - 1)) for v in values)
    frame = pd.DataFrame(
        [{"from": round(i * step, 2), "to": round((i + 1) * step, 2), "Runs": n} for i, n in sorted(counts.items())]
    )
    bars = alt.Chart(frame).mark_bar(color=t["ink"], binSpacing=1).encode(
        x=alt.X("from:Q", title="Faithfulness (final verify step)", scale=alt.Scale(domain=[0, 1])),
        x2="to:Q",
        y=alt.Y("Runs:Q", title="Runs", scale=alt.Scale(zero=True),
                axis=alt.Axis(tickMinStep=1, format="d", tickCount=4)),
        y2=alt.datum(0),
        tooltip=[alt.Tooltip("from:Q", title="From", format=".2f"),
                 alt.Tooltip("to:Q", title="To", format=".2f"), "Runs:Q"],
    )
    chart = alt.layer(bars, *ui.gate_rule(FAITHFULNESS_GATE, f"gate ≥ {ui.fmt_score(FAITHFULNESS_GATE)}",
                                          axis="x")).properties(padding={"top": 22, "right": 12})
    above = sum(1 for v in values if v >= FAITHFULNESS_GATE)
    st.altair_chart(
        ui.style_chart(chart, height=220), width="stretch",
        alt=f"Faithfulness of {len(values)} runs; {above} at or above the "
            f"{ui.fmt_score(FAITHFULNESS_GATE)} gate",
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _narrowed(key: str, everything: Sequence[str]) -> bool:
    picked = st.session_state.get(key)
    return picked is not None and set(picked) != set(everything)


def _filters(all_runs: list[dict]) -> tuple[list[str], set[str], set[str], tuple[date, date] | None, set[str]]:
    """Origin pills and the date range in view; status group, mode and
    human review in a "More filters" popover. Returns (origins, groups,
    modes, dates, reviews)."""
    origins = sorted({r.get("origin") or "manual" for r in all_runs} | set(ASK_ORIGINS))
    modes = sorted({r.get("mode") or "" for r in all_runs})
    days = [d.date() for d in (_parse_time(r.get("started_at")) for r in all_runs) if d]
    hidden = sum((_narrowed(_GROUPS_KEY, GROUP_ORDER), _narrowed(_MODES_KEY, modes),
                  _narrowed(_REVIEWS_KEY, REVIEW_FILTERS)))
    dates = None
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        picked_origins = st.pills(
            "Origin", origins, default=[o for o in origins if o in ASK_ORIGINS],
            selection_mode="multi", format_func=origin_label, key=_ORIGIN_KEY,
            help="Question origins. Learn runs end in their own outcome (Explained).",
        ) or []
        if days:
            lo, hi = min(days), max(days)
            value = st.date_input("Started between", value=(lo, hi), min_value=lo, max_value=hi,
                                  key=_DATES_KEY, width=240)
            if isinstance(value, (tuple, list)) and value:
                dates = (value[0], value[-1])
            elif isinstance(value, date):
                dates = (value, value)
        with st.popover(f"More filters ({hidden})" if hidden else "More filters",
                        icon=":material/filter_list:"):
            picked_groups = st.pills(
                "Status", list(GROUP_ORDER), default=list(GROUP_ORDER),
                selection_mode="multi", format_func=group_label, key=_GROUPS_KEY,
            ) or []
            picked_modes = st.pills(
                "Mode", modes, default=modes, selection_mode="multi",
                format_func=mode_label, key=_MODES_KEY,
            ) or []
            picked_reviews = st.pills(
                "Human review", list(REVIEW_FILTERS), default=list(REVIEW_FILTERS),
                selection_mode="multi", format_func=review_label, key=_REVIEWS_KEY,
                help="The newest answer review of each run. Runs that gave no answer count as "
                     "Not reviewed.",
            ) or []
    return list(picked_origins), set(picked_groups), set(picked_modes), dates, set(picked_reviews)


def _in_filters(run: dict, origins: list[str], modes: set[str], dates: tuple[date, date] | None) -> bool:
    if (run.get("origin") or "manual") not in origins or (run.get("mode") or "") not in modes:
        return False
    if dates is None:
        return True
    started = _parse_time(run.get("started_at"))
    return started is not None and dates[0] <= started.date() <= dates[1]


def _reasons(rows: list[dict]) -> None:
    ui.section(
        "Why runs did not answer",
        caption="Finished runs that gave no answer. The reason comes from each run's own step record.",
    )
    missed = [r for r in rows if r["reason"]]
    if not missed:
        ui.empty_state("Every counted run answered", "No run here abstained, failed or halted.")
        return
    _chart_reasons(missed)
    frame = pd.DataFrame(
        {
            "Question": [r["question"] for r in missed],
            "Status": [status_label(r["effective_status"], r["origin"]) for r in missed],
            "Reason": [reason_label(r["reason"]) for r in missed],
            "Faithfulness": [r["faithfulness"] for r in missed],
            "Relevance": [r["relevance"] for r in missed],
            "Time to draft": [r["time_to_draft_s"] for r in missed],
            "Open": [run_link(r["id"]) for r in missed],
            "Started": [r["started"] for r in missed],
            "Detail": [r["status_reason"] for r in missed],
        }
    )
    st.dataframe(
        frame,
        hide_index=True,
        row_height=35,
        height=table_height(len(frame)),
        placeholder="—",
        alt=f"{len(missed)} runs that gave no answer, with status, reason and scores",
        column_config={
            "Question": st.column_config.TextColumn("Question", width=260),
            "Status": st.column_config.TextColumn("Status", width=170),
            "Reason": st.column_config.TextColumn("Reason", width=190,
                                                  help="Derived from the run's steps and status."),
            "Faithfulness": st.column_config.NumberColumn("Faithfulness", format="%.2f", width=100),
            "Relevance": st.column_config.NumberColumn("Relevance", format="%.2f", width=88),
            "Time to draft": st.column_config.NumberColumn("Time to draft", format="%.1f s", width=108),
            "Started": st.column_config.DatetimeColumn("Started", format="D MMM YYYY, HH:mm", width="medium"),
            "Detail": st.column_config.TextColumn("Detail", width="medium"),
            "Open": st.column_config.LinkColumn("Open", display_text="Open", width=64,
                                                help="Open the run on Observe."),
        },
    )


def _answers(rows: list[dict]) -> None:
    """The answered runs with their newest human verdict and final check."""
    answered = [r for r in rows if r["answered"]]
    reviewed = [r for r in answered if r["review"] in REVIEW_SCORES]
    accuracy = (statistics.fmean(REVIEW_SCORES[r["review"]] for r in reviewed) if reviewed else None)
    ui.section(
        "Answers and human verdicts",
        caption="The newest answer review of each answered run. Correct counts 1, partly correct 0.5, wrong 0.",
    )
    if not answered:
        ui.empty_state("No answers here", "Widen the filters, or ask a question on the Ask page.")
        return
    tally = Counter(r["review"] or "none" for r in answered)
    ui.gate_readouts([
        {"label": "Human answer accuracy", "value": accuracy, "fmt": ui.fmt_score,
         "note": (f"over {ui.fmt_count(len(reviewed), 'reviewed answer')}" if accuracy is not None
                  else "no answer reviewed yet")},
        {"label": "Correct", "value": tally["correct"], "fmt": "{:,}".format, "note": "answers"},
        {"label": "Partly correct", "value": tally["partly_correct"], "fmt": "{:,}".format, "note": "answers"},
        {"label": "Wrong", "value": tally["wrong"], "fmt": "{:,}".format,
         "note": f"answers · {tally['none']:,} not reviewed yet"},
    ])
    frame = pd.DataFrame(
        {
            "Question": [r["question"] for r in answered],
            "Human review": [review_label(r["review"]) for r in answered],
            "Note": [r["review_note"] for r in answered],
            "Completeness": [r["completeness"] for r in answered],
            "Faithfulness": [r["faithfulness"] for r in answered],
            "Origin": [origin_label(r["origin"]) for r in answered],
            "Started": [r["started"] for r in answered],
            "Open": [run_link(r["id"], "review") for r in answered],
        }
    )
    st.dataframe(
        frame,
        hide_index=True,
        row_height=35,
        height=table_height(len(frame)),
        placeholder="—",
        alt=f"{len(answered)} answered runs with their human verdict, completeness and faithfulness",
        column_config={
            "Question": st.column_config.TextColumn("Question", width=260),
            "Human review": st.column_config.TextColumn("Human review", width=120,
                                                        help="The newest answer review of the run."),
            "Note": st.column_config.TextColumn("Note", width="medium"),
            "Completeness": st.column_config.NumberColumn("Completeness", format="%.2f", width=110,
                                                          help="Plan concepts the final check found covered."),
            "Faithfulness": st.column_config.NumberColumn("Faithfulness", format="%.2f", width=100),
            "Origin": st.column_config.TextColumn("Origin", width="small"),
            "Started": st.column_config.DatetimeColumn("Started", format="D MMM YYYY, HH:mm", width="medium"),
            "Open": st.column_config.LinkColumn("Open", display_text="Review", width=72,
                                                help="Open the answer on Answer review."),
        },
    )


def _faithfulness_and_tools(rows: list[dict]) -> None:
    ui.section("Verification and tools", caption="From each run's verify and retrieve steps.")
    left, right = st.columns(2, gap="large")
    with left:
        values = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
        st.caption(f"Faithfulness · {ui.fmt_count(len(values), 'run')} with a verify step")
        if values:
            _chart_faithfulness(values)
        else:
            ui.empty_state("No verify steps", "Legacy runs and runs that stopped before verify record none.")
    with right:
        with_retrieve = [r for r in rows if r["tool_calls"] is not None]
        calls = sum(r["tool_calls"] for r in with_retrieve)
        errors = Counter(source for r in with_retrieve for source, _ in r["tool_error_detail"])
        failed = sum(errors.values())
        st.caption(
            f"Tool errors by source · {ui.fmt_n_of_m(failed, calls)} calls failed over "
            f"{ui.fmt_count(len(with_retrieve), 'run')} with a retrieve step"
        )
        if errors:
            sources = [s for s, _ in errors.most_common()]
            frame = pd.DataFrame({"Source": [ui.source_name(s) for s in sources],
                                  "Failed calls": [errors[s] for s in sources]})
            chart = hbar_chart(frame, y="Source", x="Failed calls", x_title="Failed calls",
                               order=frame["Source"].tolist())
            st.altair_chart(
                ui.style_chart(chart, height=_bar_height(len(sources))), width="stretch",
                alt="Failed tool calls by source: "
                    + ", ".join(f"{ui.source_name(s)} {errors[s]}" for s in sources),
            )
        elif with_retrieve:
            ui.empty_state("No tool errors", "Every source call of these runs returned.")
        else:
            ui.empty_state("No retrieve steps", "Legacy runs predate the retrieval record.")


def _eval_label(row: dict) -> str:
    return " · ".join([
        str(row["eval_run_id"]),
        str(row.get("dataset_version") or "no dataset version"),
        ui.fmt_time(row.get("started_at")),
        ui.fmt_count(row.get("run_count", 0), "run"),
    ])


def _compare_eval_runs(store: EvidenceStore) -> None:
    ui.section("Eval run comparison", caption="The difference reads B minus A.")
    eval_runs = store.list_eval_runs()
    scored = [r for r in eval_runs if eval_run_metrics(store, r["eval_run_id"])]
    if len(scored) < 2:
        ui.empty_state("Two scored eval runs needed", "Run the eval set on the Evaluations page to record another.")
        return
    labels = {r["eval_run_id"]: _eval_label(r) for r in eval_runs}
    ids = [r["eval_run_id"] for r in eval_runs]
    default_b = ids.index(scored[0]["eval_run_id"])
    default_a = ids.index(scored[1]["eval_run_id"])
    with st.container(horizontal=True):
        a = str(st.selectbox("Eval run A", ids, index=default_a, format_func=lambda i: labels.get(i, i),
                             key="analyze_eval_a"))
        b = str(st.selectbox("Eval run B", ids, index=default_b, format_func=lambda i: labels.get(i, i),
                             key="analyze_eval_b"))
    ma, mb = eval_run_metrics(store, a), eval_run_metrics(store, b)

    def cell(v: float | None) -> float | None:
        return None if v is None else round(v, 4)

    frame = pd.DataFrame(
        {
            "Metric": [metric_label(m) for m in METRIC_NAMES],
            "A": [cell(ma.get(m)) for m in METRIC_NAMES],
            "B": [cell(mb.get(m)) for m in METRIC_NAMES],
            "B − A": [
                cell(mb[m] - ma[m]) if m in ma and m in mb else None for m in METRIC_NAMES
            ],
        }
    )
    st.dataframe(
        frame,
        hide_index=True,
        row_height=35,
        height=table_height(len(frame), limit=len(frame)),
        placeholder="—",
        alt=f"The {len(METRIC_NAMES)} eval metrics of {a} and {b} with the difference",
        column_config={
            "Metric": st.column_config.TextColumn("Metric", width="medium"),
            "A": st.column_config.NumberColumn(f"A · {a}", format="%.2f", width="small"),
            "B": st.column_config.NumberColumn(f"B · {b}", format="%.2f", width="small"),
            "B − A": st.column_config.NumberColumn("B − A", format="%+.2f", width="small"),
        },
    )
    st.caption("Each value is the eval run's stored aggregate, else the mean of its questions "
               "(median for time to draft). A dash means not measured in that eval run.")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render() -> None:
    """Draw the Analyze page (body in _render, reached by module path)."""
    from qa_agent.console._pages.analyze import _render

    _render()


def _render() -> None:
    ui.page_header("Analyze", deck="How the recorded runs ended, why the rest gave no answer, "
                               "and how people judged the answers.")
    store = runs.resources().store
    all_runs = store.list_runs(limit=RUN_LIMIT)
    if not all_runs:
        ui.empty_state("No runs recorded", "Ask a question on the Ask page; every run lands here.")
        return

    origins, groups, modes, dates, reviews = _filters(all_runs)
    candidates = [r for r in all_runs if _in_filters(r, origins, modes, dates)]
    rows = [r for r in load_summaries(store, candidates)
            if r["group"] in groups and (r["review"] or "none") in reviews]
    st.caption(f"{ui.fmt_n_of_m(len(rows), len(all_runs))} recorded runs match"
               + (f" (the newest {RUN_LIMIT:,} were read)" if len(all_runs) >= RUN_LIMIT else ""))

    if rows:
        c = outcome_counts(rows)
        ui.section(
            "Outcomes",
            caption=f"{ui.fmt_count(c['finished'])} finished of {ui.fmt_count(c['runs'], 'run')}. "
                    "Completed = finished − error − halted; legacy and in-progress runs are not counted.",
        )
        ui.gate_readouts(outcome_readouts(c))
        _chart_groups(rows)
        _reasons(rows)
        _answers(rows)
        _faithfulness_and_tools(rows)
    else:
        ui.empty_state("No runs match these filters", "Widen the origin or date filters, or reset More filters.")

    _compare_eval_runs(store)
