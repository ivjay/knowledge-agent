"""Observe page: the recorded process of one run, step by step.

Skeleton (DESIGN.md, Operate): title row, the run bar (picker, then the run
header), a collapsed "New run" expander for the live step stream (its body
renders only when open), then the timeline and the model calls.

The timeline replays the run's run_steps rows through runs.render_step, the
same renderer the live view uses, so what was watched and what is reopened
later with ``?run=`` look the same; each row carries an ink bar scaled to
its elapsed time, and each step also shows its raw record (with the
step's model cost when it recorded one). The timeline's caption states the
time to the first draft and the run's model cost (runs.cost_usd). A run
still in progress (pending, started under an hour ago) refreshes every two
seconds, so a run started in another tab appears step by step.

Model calls and tokens come from Langfuse for this run's trace only, when it
is configured, sorted in pipeline order with the qa-pipeline span as the
total row. Tool errors are not stated here: the hand-off links point to RAG,
which owns them.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import streamlit as st

from qa_agent.config import get_settings
from qa_agent.console import runs, ui
from qa_agent.evidence.runview import RunStep, RunView, load_run

logger = logging.getLogger(__name__)

NEW_RUN_KEY = "observe_new_run"
QUESTION_KEY = "observe_question"
START_KEY = "observe_start"

_LIVE_EVERY_S = 2
_ERROR_STATUSES = frozenset({"failed", "failed_model_unavailable", "halted"})
_LEGACY_HINT = "This run predates step recording; its passages and claims come from the stored tables."
_PIPELINE_ORDER = ("plan", "retrieve", "draft", "explain", "verify", "final_check")
_TOTAL_SPAN = "qa-pipeline"


def render() -> None:
    ui.page_header("Observe", deck="Every recorded step of one run: its output, model and timing.")

    run_id = runs.run_picker()
    view = load_run(runs.resources().store, run_id) if run_id else None
    if run_id and view is None:
        ui.empty_state("Run not found", f"No run with id {run_id} in this database.")
    if view is not None:
        runs.run_header(view)

    _new_run()

    if view is None:
        return
    if view.status == "pending" and view.effective_status == "pending":
        _live(view.run_id)
    else:
        _record(view)
    _langfuse_panel(view)
    _handoff(view)


# ---------------------------------------------------------------------------
# New run: the live step stream, folded under the run bar
# ---------------------------------------------------------------------------


def _new_run() -> None:
    box = st.expander("New run", icon=":material/play_arrow:", key=NEW_RUN_KEY, on_change="rerun")
    if not box.open:
        return
    with box:
        with st.form("observe_new_run_form", border=False):
            question = st.text_input(
                "Question",
                placeholder="Type a question to run the pipeline and watch each step",
                key=QUESTION_KEY,
            )
            hint = st.empty()
            cfg = runs.model_controls("observe")
            start = st.form_submit_button("Start run", type="primary", width="content", key=START_KEY)
        if start:
            text = (question or "").strip()
            if not text:
                hint.markdown(":red[:material/error: Type a question first.]")
            else:
                # Draws the live timeline here, then reruns into the persisted record.
                runs.start_run(text, page="observe", cfg=cfg)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


@st.fragment(run_every=_LIVE_EVERY_S)
def _live(run_id: str) -> None:
    """A run in progress: re-read its steps every two seconds."""
    view = load_run(runs.resources().store, run_id)
    if view is None:
        return
    if view.status != "pending":
        st.rerun(scope="app")  # finished: render the closed record once, without polling
    st.caption(f"Run in progress; the timeline refreshes every {_LIVE_EVERY_S} s.")
    _record(view)


def _record(view: RunView) -> None:
    if not view.steps:
        if view.status == "halted":
            st.warning(view.status_reason or "The run was halted before its first step.", title="Halted",
                       icon=":material/pause_circle:")
        else:
            ui.empty_state("No process record", _LEGACY_HINT)
        return
    bits = []
    if view.time_to_draft_s is not None:
        bits.append(f"First draft after {ui.fmt_duration(view.time_to_draft_s)}")
    if view.cost_usd is not None:
        bits.append(f"model cost {ui.fmt_usd(view.cost_usd)}")
    ui.section("Timeline", caption=" · ".join(bits) if bits else None)
    longest = max((float(s.elapsed_s or 0.0) for s in view.steps), default=0.0)
    for step in view.steps:
        _step(step, longest)
    _closing_step(view)


def _time_bar(elapsed: float | None, longest: float) -> str:
    """An ink bar scaled to the step's share of the longest step (the label carries the seconds)."""
    share = max(0.0, min(1.0, float(elapsed or 0.0) / longest)) if longest > 0 else 0.0
    return (
        '<div aria-hidden="true" style="display:flex;align-items:center;height:2.6rem">'
        '<span style="position:relative;display:block;width:100%;height:6px;background:var(--rule)">'
        f'<i style="position:absolute;left:0;top:0;bottom:0;width:{share * 100:.1f}%;background:var(--ink)"></i>'
        "</span></div>"
    )


def _step(step: RunStep, longest: float) -> None:
    failed = step.status == "error"
    label = runs.step_label(step.node, step.attempt, step.elapsed_s, step.model, status=step.status)
    with st.container(horizontal=True, vertical_alignment="top", gap="small", wrap=False):
        with st.status(label, type="step", state="error" if failed else "complete", expanded=failed):
            runs.render_step(step.node, step.output, attempt=step.attempt, elapsed_s=step.elapsed_s,
                             model=step.model, status=step.status, error=step.error)
            with st.expander("Step record"):
                cost = (step.output or {}).get("cost_usd")
                cost_text = f" · cost {ui.fmt_usd(cost)}" if isinstance(cost, (int, float)) else ""
                st.caption(f"Step {step.seq} · attempt {step.attempt} · "
                           f"{ui.fmt_time(step.started_at)} to {ui.fmt_time(step.finished_at)} UTC{cost_text}")
                st.json(step.output, expanded=1)
        st.html(_time_bar(step.elapsed_s, longest), width=120)


def _next_node(view: RunView) -> str | None:
    """The node after the last recorded one, for a run still in progress."""
    from qa_agent.graph import NODE_ORDERS

    order = NODE_ORDERS.get(view.flow) or NODE_ORDERS["ask"]
    last = view.steps[-1].node
    if last not in order:
        return None
    i = order.index(last)
    return order[i + 1] if i + 1 < len(order) else None


def _closing_step(view: RunView) -> None:
    """The final status as the last step, or the node now running."""
    if view.effective_status == "pending":
        nxt = _next_node(view)
        label = f"{(nxt or 'next step').capitalize()} · running"
        with st.status(label, type="step", state="running", expanded=False):
            st.caption("Waiting for the next step to be recorded.")
        return
    status = view.effective_status if view.effective_status == "interrupted" else view.status
    finished = view.run.get("finished_at")
    state = "error" if status in _ERROR_STATUSES or status == "interrupted" else "complete"
    with st.status(f"Finished · {runs.status_text(status, view.origin).lower()}", type="step", state=state,
                   expanded=False):
        bits = [view.status_reason or "No reason recorded."]
        if finished:
            bits.append(f"finished {ui.fmt_time(finished)} UTC")
        st.caption(" · ".join(bits))


# ---------------------------------------------------------------------------
# Langfuse: model calls of this run's trace only
# ---------------------------------------------------------------------------


def _attr(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _tokens(usage: Any) -> int:
    if not usage:
        return 0
    usage = dict(usage) if not isinstance(usage, dict) else usage
    if usage.get("total") is not None:
        return int(usage["total"] or 0)
    return int(sum(v for k, v in usage.items() if isinstance(v, (int, float)) and k in ("input", "output")))


def _latency(obs: Any) -> float | None:
    start, end = _attr(obs, "start_time"), _attr(obs, "end_time")
    if start is not None and end is not None:
        try:
            return (end - start).total_seconds()
        except TypeError:
            pass
    latency = _attr(obs, "latency")
    return float(latency) if isinstance(latency, (int, float)) else None


@st.cache_data(show_spinner="Reading the trace from Langfuse…", ttl=60, max_entries=64)
def _trace_observations(trace_id: str) -> list[dict]:
    """This trace's observations (one page of up to 1000), as plain rows."""
    from langfuse import get_client

    result = get_client().api.observations.get_many(
        trace_id=trace_id, fields="core,basic,model,usage,metrics", limit=1000,
    )
    return [
        {
            "name": str(_attr(o, "name") or "unnamed"),
            "type": str(_attr(o, "type") or ""),
            "model": _attr(o, "model") or None,
            "tokens": _tokens(_attr(o, "usage_details")),
            "latency_s": _latency(o),
        }
        for o in (_attr(result, "data") or [])
    ]


def _pipeline_rank(name: str, position: int) -> tuple[int, int]:
    """Sort key: pipeline nodes in order, other observations as found, the total span last."""
    if name == _TOTAL_SPAN:
        return (2, 0)
    if name in _PIPELINE_ORDER:
        return (0, _PIPELINE_ORDER.index(name))
    return (1, position)


def _model_calls(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, list[str]]]]:
    """Observations grouped by name in pipeline order, with the total row last,
    and the models each name used (listed under the table, never cut off)."""
    grouped = (
        frame.groupby("name", sort=False)
        .agg(type=("type", "first"), calls=("name", "size"), tokens=("tokens", "sum"),
             latency_s=("latency_s", "mean"))
        .reset_index()
        .rename(columns={"name": "observation"})
    )
    grouped["rank"] = [_pipeline_rank(n, i) for i, n in enumerate(grouped["observation"])]
    grouped = grouped.sort_values("rank", kind="stable").drop(columns="rank").reset_index(drop=True)
    parts = grouped[grouped["observation"] != _TOTAL_SPAN]
    has_span = bool((frame["name"] == _TOTAL_SPAN).any())
    table = parts
    if has_span or len(parts) > 1:
        # The root span's latency is the run's; calls and tokens sum the rows above.
        total = {
            "observation": _TOTAL_SPAN if has_span else "Total",
            "type": "Total",
            "calls": int(parts["calls"].sum()),
            "tokens": int(parts["tokens"].sum()),
            "latency_s": float(frame.loc[frame["name"] == _TOTAL_SPAN, "latency_s"].max()) if has_span else None,
        }
        table = pd.concat([parts, pd.DataFrame([total])], ignore_index=True)
    models = []
    for name in parts["observation"]:
        used = sorted({m for m in frame.loc[frame["name"] == name, "model"] if isinstance(m, str) and m})
        if used:
            models.append((str(name), used))
    return table, models


def _langfuse_panel(view: RunView) -> None:
    ui.section("Model calls", caption="From Langfuse, this run's trace only")
    if not get_settings().langfuse.is_configured:
        st.caption("Langfuse is not configured, so model calls and tokens are not shown.")
        return
    trace_id = view.run.get("trace_id")
    if not trace_id:
        st.caption("This run has no trace id.")
        return
    try:
        rows = _trace_observations(str(trace_id))
    except Exception as exc:  # noqa: BLE001 - Langfuse is optional; the record above stands
        logger.warning("Langfuse read for trace %s failed: %s", trace_id, exc)
        st.warning(f"The trace could not be read: {exc}", title="Langfuse unavailable",
                   icon=":material/cloud_off:")
        return
    url = runs.trace_url(view)
    if url:
        st.markdown(f"[Open the trace in Langfuse]({url})")
    if not rows:
        st.caption("No observations yet; ingestion can lag a few seconds.")
        return

    table, models = _model_calls(pd.DataFrame(rows))
    st.dataframe(
        table,
        hide_index=True, row_height=35,
        column_config={
            "observation": st.column_config.TextColumn("Observation"),
            "type": "Type",
            "calls": st.column_config.NumberColumn("Calls", format="%d"),
            "tokens": st.column_config.NumberColumn("Tokens", format="localized"),
            "latency_s": st.column_config.NumberColumn("Mean latency (s)", format="%.2f"),
        },
        alt="Model calls of this run's trace by step, in pipeline order, with the total last",
    )
    if models:
        st.caption("Models: " + " · ".join(f"{name} {', '.join(used)}" for name, used in models))


# ---------------------------------------------------------------------------
# Hand-off: the pages that own the rest of this run
# ---------------------------------------------------------------------------


def _handoff(view: RunView) -> None:
    errors = len((view.retrieval or {}).get("tool_errors") or [])
    with st.container(horizontal=True):
        runs.page_link("rag", view.run_id, label="Tool errors on RAG" if errors else None)
        if view.answer and view.flow == "ask":
            runs.page_link("review", view.run_id)
        runs.page_link("datasets", view.run_id)
