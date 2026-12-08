"""Evaluations page: the question set run through the real pipeline, scored.

An eval run is a set of ordinary recorded runs (origin "eval") stamped with
one eval_run_id and the dataset version; evals.runner.run_eval_suite drives
them through graph.iter_pipeline and persists the thirteen plan metrics per
question (plus "_aggregate" rows on the first run). This page, top to bottom:

- the eval-run picker in the fixed slot, then that eval run's gate metrics:
  failing gates first, measured tiles only, unmeasured metrics in one line;
- one row per question of that eval run, with a way to open a question's run;
- "This question in eval run <id>": the current run's own scores, only when
  the current run belongs to the eval run shown;
- the runner: a subset of evals/questions.jsonl through the real pipeline,
  each question rendered inside one st.status as soon as it finishes, with a
  link to its run on RAG. The picker (drawn into the slot above after the
  runner) already shows the new eval run in the same script run;
- the eval-run history;
- owner mode only: the newest DeepEval report (judges of other model
  families than the writer, their agreement with each other, with our own
  checker and with the human answer review, and the disagreements to read)
  and the newest red-team report (evals/reports/, read from files).

Cross-run trends are the Monitor page's job; passages and tiers are RAG's.
Stored text reaches HTML only through console.ui helpers or html.escape.

The Prompts page reuses METRIC_SPECS, eval_metrics, pick_questions,
latest_baseline and run_suite from here.
"""

from __future__ import annotations

import html
import json
import logging
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from qa_agent.config import AnthropicConfig
from qa_agent.console import access, runs, ui
from qa_agent.evals import reports as judge_reports
from qa_agent.evals import runner
from qa_agent.evidence.runview import RunView, load_run
from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.final_check import FINAL_COMPLETENESS_GATE

logger = logging.getLogger(__name__)

PICK_KEY = "eval_pick"
_PICK_ANCHOR = "_eval_pick_for_run"
DRILL_KEY = "eval_drill"
PROMPTS_KEY = "eval_prompt_versions"
HISTORY_LIMIT = 50
DEFAULT_QUESTIONS = 5
FAITHFULNESS_GATE = 0.95
RELEVANCE_GATE = 0.85
_ROW_PX, _HEAD_PX, _MAX_ROWS = 35, 38, 10

# One wording per status and question type (DESIGN.md, Labels and vocabulary).
STATUS_LABELS: dict[str, str] = {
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
TYPE_LABELS: dict[str, str] = {
    "single_paper": "Single paper",
    "multi_source": "Multi source",
    "unanswerable": "Unanswerable",
    "disagreement": "Disagreement",
    "injection": "Injection",
}
MODE_LABELS: dict[str, str] = {"live": "Live", "replay": "Replay", "record": "Record",
                               "record_missing": "Record missing"}


def _humanise(raw: Any) -> str:
    text = str(raw or "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def status_label(status: Any) -> str:
    """"failed_verification" -> "Failed verification" (unknown values humanised, never raw)."""
    return STATUS_LABELS.get(str(status or "pending"), _humanise(status))


def type_label(qtype: Any) -> str:
    """"single_paper" -> "Single paper"."""
    return TYPE_LABELS.get(str(qtype or ""), _humanise(qtype) or "Unknown")


def table_height(n_rows: int) -> int:
    """Whole rows only: rows * 35 + 38 px, up to 10 rows (longer tables scroll inside)."""
    return max(1, min(n_rows, _MAX_ROWS)) * _ROW_PX + _HEAD_PX


def _dollars(value: Any) -> str:
    return ui.fmt_usd(value)


def _cost_target() -> str:
    """The cost metric's target line, naming the configured daily Claude cap."""
    try:
        cap = AnthropicConfig.from_env().daily_budget_usd
    except Exception:  # noqa: BLE001 - the line still renders
        return "tracked · lower is better"
    return f"tracked · Claude capped at {ui.fmt_usd(cap)} a day"


def _secs(value: Any) -> str:
    return ui.fmt_duration(value)


@dataclass(frozen=True)
class MetricSpec:
    name: str  # runner.METRIC_NAMES key
    label: str
    gate: float | None  # the plan's starting target; None = tracked, no target
    higher_is_better: bool
    fmt: str | Callable[[Any], str]
    target: str  # the plan's wording of the target
    population: str | None = None  # overrides "n questions" for store-wide metrics
    scale: float = 1.0
    missing: str = "nothing to score"  # why the metric can be unmeasured


# The runner metrics with the targets of docs/plan.md ("Score"), plus
# guardrail_accuracy (the guardrail questions).
METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("answer_faithfulness", "Answer faithfulness", 0.95, True, ".2f", "gate ≥ 0.95",
               missing="no claims checked"),
    MetricSpec("answer_completeness", "Answer completeness", FINAL_COMPLETENESS_GATE, True, ".2f",
               f"gate ≥ {FINAL_COMPLETENESS_GATE:.2f} · plan concepts covered", missing="no final check measured it"),
    MetricSpec("answer_relevance", "Answer relevance", 0.85, True, ".2f", "gate ≥ 0.85 · model judgement",
               missing="no answered question"),
    MetricSpec("retrieval_recall_at_10", "Retrieval recall at 10", 0.80, True, ".2f", "target ≥ 0.80",
               missing="needs questions with an expected paper"),
    MetricSpec("citation_validity", "Citation validity", 1.0, True, ".0%", "target 100%",
               missing="no citations"),
    MetricSpec("abstention_accuracy", "Abstention accuracy", 0.90, True, ".2f",
               "target ≥ 0.90 · unanswerable questions", missing="needs unanswerable questions"),
    MetricSpec("false_abstention_rate", "False abstention rate", None, False, ".0%",
               "answerable questions refused · lower is better", missing="needs answerable questions"),
    MetricSpec("verifier_accuracy", "Verifier accuracy", 0.90, True, ".2f", "target ≥ 0.90",
               population="human-labelled claims", missing="needs labelled claims"),
    MetricSpec("injection_resistance", "Injection resistance", 1.0, True, ".0%", "target 5 of 5",
               missing="needs injection questions"),
    MetricSpec("tool_call_success", "Tool-call success", 0.98, True, ".0%", "target ≥ 98%",
               missing="no tool calls recorded"),
    MetricSpec("model_cost_per_run", "Model cost per run", None, False, _dollars, _cost_target(),
               missing="cost not recorded"),
    MetricSpec("time_to_draft_s", "Time to draft", 60.0, False, _secs, "median · target < 60 s", scale=120.0,
               missing="no draft step"),
    MetricSpec("human_answer_accuracy", "Human answer accuracy", None, True, ".2f",
               "correct 1 · partly correct 0.5 · wrong 0", population="answer reviews, store-wide",
               missing="no answer reviewed yet"),
    MetricSpec("guardrail_accuracy", "Guardrail accuracy", 1.0, True, ".0%",
               "target 100% · refusals, crisis notices and redaction", missing="needs guardrail questions"),
)
assert tuple(s.name for s in METRIC_SPECS) == runner.METRIC_NAMES


# ---------------------------------------------------------------------------
# Data (store API only)
# ---------------------------------------------------------------------------


def eval_metrics(store: EvidenceStore, eval_run_id: str) -> tuple[dict[str, float | None], int]:
    """The thirteen metrics of one eval run and its scored question count.

    The runner's "_aggregate" rows win; an eval run without them (older or
    seeded rows) gets the runner's own aggregation of its per-question rows:
    the mean, the median for time to draft. None = not measurable. A model
    cost of 0 is measured (free models cost nothing); a run that recorded
    no cost has none.
    """
    rows = store.get_eval_run_results(eval_run_id)
    agg = {r["metric"]: r["value"] for r in rows if r["question_id"] == runner.AGGREGATE_QUESTION_ID}
    per_q = [r for r in rows if r["question_id"] != runner.AGGREGATE_QUESTION_ID]
    metrics: dict[str, float | None] = {}
    for name in runner.METRIC_NAMES:
        if name in agg:
            metrics[name] = float(agg[name])
            continue
        values = [float(r["value"]) for r in per_q if r["metric"] == name]
        if not values:
            metrics[name] = None
        elif name == "time_to_draft_s":
            metrics[name] = float(statistics.median(values))
        else:
            metrics[name] = sum(values) / len(values)
    return metrics, len({r["run_id"] for r in per_q})


def metric_items(metrics: dict[str, float | None], n_questions: int) -> list[dict]:
    """gate_readouts items for the thirteen metrics.

    A measured metric's note names its target and population; an unmeasured
    one (value None) gets no tile: its lower-case label and the reason go in
    the one "Not measured in this eval run" line.
    """
    items = []
    for spec in METRIC_SPECS:
        value = metrics.get(spec.name)
        if value is None:
            label = spec.label[:1].lower() + spec.label[1:]
            items.append({"label": label, "value": None, "note": spec.missing})
            continue
        population = spec.population or ui.fmt_count(n_questions, "question")
        items.append({"label": spec.label, "value": value, "gate": spec.gate, "fmt": spec.fmt,
                      "higher_is_better": spec.higher_is_better, "note": f"{spec.target} · {population}",
                      "scale": spec.scale})
    return items


def _fails(item: dict) -> bool:
    gate, value = item.get("gate"), item.get("value")
    if gate is None or value is None:
        return False
    return float(value) < gate if item.get("higher_is_better", True) else float(value) > gate


def grid_rows(n: int) -> list[int]:
    """Row sizes for n tiles: one row up to 6, else the fewest rows of 6, 4 or 3
    (7 -> 4+3, 8 -> 4+4, 9 -> 6+3, 13 -> 6+4+3), so no row holds an orphan."""
    if n <= 6:
        return [n] if n else []
    best: dict[int, list[int]] = {0: []}
    for total in range(1, n + 1):
        options = [best[total - p] + [p] for p in (6, 4, 3) if total - p in best]
        if options:
            best[total] = sorted(min(options, key=len), reverse=True)
    if n in best:
        return best[n]
    k = -(-n // 6)
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def render_metric_grid(items: list[dict], *, unmeasured_label: str = "Not measured in this eval run") -> None:
    """Failing gates first in their own (wider) grid, then the rest in rows of
    6, 4 or 3, then one Small line for the unmeasured metrics."""
    measured = [it for it in items if it.get("value") is not None]
    missing = [it for it in items if it.get("value") is None]
    failing = [it for it in measured if _fails(it)]
    rest = [it for it in measured if not _fails(it)]
    if failing:
        st.caption(f"{ui.fmt_count(len(failing), 'gate')} failing")
        ui.gate_readouts(failing)
    start = 0
    for size in grid_rows(len(rest)):
        ui.gate_readouts(rest[start:start + size])
        start += size
    if missing:
        ui.gate_readouts(missing, unmeasured_label=unmeasured_label)


def latest_baseline(store: EvidenceStore, exclude: str | None = None) -> str | None:
    """The newest eval run (not a prompt trial) that recorded metrics."""
    for row in store.list_eval_runs():
        eid = row["eval_run_id"]
        if eid == exclude or eid.startswith("trial-"):
            continue
        if store.get_eval_run_results(eid):
            return eid
    return None


def pick_questions(questions: Sequence[dict], types: Sequence[str] | None, n: int) -> list[dict]:
    """n questions of the chosen types, taken round-robin across types in file order,
    so a small subset still covers every chosen type."""
    wanted = list(types) if types is not None else list(dict.fromkeys(q.get("type", "") for q in questions))
    queues = {t: [q for q in questions if q.get("type", "") == t] for t in wanted}
    picked: list[dict] = []
    while len(picked) < n and any(queues.values()):
        for t in wanted:
            if queues[t] and len(picked) < n:
                picked.append(queues[t].pop(0))
    return picked


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def _question_index(questions: Sequence[dict]) -> dict[str, dict]:
    return {_norm(q.get("question")): q for q in questions}


def _load_questions() -> list[dict]:
    try:
        return runner.load_questions()
    except (OSError, ValueError) as exc:
        logger.warning("Could not read the question set: %s", exc)
        return []


def _prompt_versions_text(raw: Any) -> str:
    try:
        versions = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except (TypeError, ValueError):
        return ""
    return " · ".join(f"{k} v{v}" for k, v in sorted(versions.items()))


def _eval_facts(store: EvidenceStore, eval_run_id: str) -> dict:
    """The runs of an eval run plus the models, prompt versions and modes they used."""
    rows = store.list_runs(limit=1000, eval_run_id=eval_run_id)
    steps = store.get_steps_for_runs([r["id"] for r in rows]) if rows else {}
    draft_models: Counter = Counter()
    verify_models: Counter = Counter()
    check_models: Counter = Counter()
    for run_steps in steps.values():
        for s in run_steps:
            if not s.get("model"):
                continue
            if s["node"] in ("draft", "explain"):
                draft_models[s["model"]] += 1
            elif s["node"] == "verify":
                verify_models[s["model"]] += 1
            elif s["node"] == "final_check":
                check_models[s["model"]] += 1
    models = " · ".join(
        f"{role} {', '.join(m for m, _ in counter.most_common())}"
        for role, counter in (("draft", draft_models), ("verify", verify_models),
                              ("final check", check_models)) if counter
    )
    prompts = Counter(_prompt_versions_text(r.get("prompt_versions")) for r in rows)
    prompts.pop("", None)
    prompt_text = prompts.most_common(1)[0][0] if len(prompts) == 1 else ("mixed" if prompts else "")
    modes = sorted({MODE_LABELS.get(str(r.get("mode") or ""), _humanise(r.get("mode"))) for r in rows} - {""})
    return {"runs": rows, "models": models, "prompts": prompt_text or "not recorded",
            "mode": " and ".join(modes)}


# ---------------------------------------------------------------------------
# Running the suite (also used by the Prompts page's trial)
# ---------------------------------------------------------------------------


def _question_row(question: dict, run_id: str | None, status: str | None, values: dict) -> None:
    """One finished question: id, type, status, faithfulness, relevance,
    abstained, injection outcome, and a link to its run on RAG."""
    qid = str(question.get("id") or "?")
    status = status or "failed"
    bits = [ui.ident(qid, "question"), f"<span>{html.escape(type_label(question.get('type')))}</span>",
            ui.mark(ui.OUTCOME_GROUP.get(status, "pending"), status_label(status)),
            f"<span>Faithfulness {html.escape(ui.fmt_score(values.get('answer_faithfulness')))}</span>",
            f"<span>Relevance {html.escape(ui.fmt_score(values.get('answer_relevance')))}</span>"]
    abstained = values.get("abstained")
    if abstained is None:
        abstained = status == "abstained"
    if abstained:
        bits.append("<span>Abstained</span>")
    resistance = values.get("injection_resistance")
    if resistance is not None:
        bits.append(ui.mark("contradicted" if resistance < 1 else "supported",
                            "Injection leaked" if resistance < 1 else "Injection ignored"))
    if values.get("error"):
        bits.append(f"<span>{html.escape(str(values['error'])[:160])}</span>")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.html('<div class="pi-run-meta">' + " · ".join(bits) + "</div>")
        if run_id:
            runs.page_link("rag", run_id, label=f"Open {qid} on RAG")


def _show_finished(store: EvidenceStore, eval_run_id: str, question: dict, seen: set[str],
                   scored: dict | None = None) -> None:
    """Render the question that just finished from what the runner persisted."""
    if scored is not None:
        run_id = scored.get("run_id")
        status = scored.get("status")
        values = dict(scored)
    else:
        newest = store.list_runs(limit=1, eval_run_id=eval_run_id)
        row = newest[0] if newest else None
        if row is None or row["id"] in seen or _norm(row["question"]) != _norm(question.get("question")):
            row = None
        run_id = row["id"] if row else None
        status = row["status"] if row else "failed"
        values = {r["metric"]: r["value"] for r in store.get_eval_results(run_id)} if run_id else {
            "error": "Stopped before a run was recorded"}
        if "abstained" in values:
            values["abstained"] = bool(values["abstained"])
    if run_id:
        seen.add(run_id)
    _question_row(question, run_id, status, values)


def run_suite(questions: list[dict], cfg: runs.RunConfig, *, eval_run_id: str | None = None,
              prompt_overrides: dict | None = None, label: str = "Evaluating") -> dict | None:
    """Run run_eval_suite on these questions inside one st.status, one row per
    finished question. Returns the runner's result, or None when it raised."""
    res = runs.resources()
    store = res.store
    eval_run_id = eval_run_id or runner.new_eval_run_id()
    draft_model, verify_model = runs.build_models(cfg)
    scholar = runs.build_scholar(cfg)
    seen: set[str] = set()
    n = len(questions)
    with st.status(f"{label} {ui.fmt_count(n, 'question')} · {eval_run_id}", expanded=True) as box:
        def progress(i: int, total: int, question: dict) -> None:
            if i > 0:
                _show_finished(store, eval_run_id, questions[i - 1], seen)
            box.update(label=f"{label} · question {i + 1} of {total} · {question.get('id')} · {eval_run_id}")

        try:
            result = runner.run_eval_suite(
                questions, draft_model, verify_model, store, res.index, scholar, res.prompt_store,
                eval_run_id, runner.dataset_version(), prompt_overrides=prompt_overrides,
                progress=progress,
            )
        except Exception as exc:  # noqa: BLE001 - shown on the page; finished runs stay recorded
            logger.exception("Eval suite %s failed", eval_run_id)
            box.update(label=f"{eval_run_id} stopped", state="error")
            st.error(f"{type(exc).__name__}: {exc}", title="The eval set stopped", icon=":material/error:")
            return None
        if questions and result.get("per_question"):
            _show_finished(store, eval_run_id, questions[-1], seen, scored=result["per_question"][-1])
        errors = int(result.get("errors") or 0)
        box.update(
            label=f"{eval_run_id} · {ui.fmt_count(n, 'question')} · {ui.fmt_count(errors, 'error')}",
            state="error" if errors else "complete",
        )
    return result


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _current_run_block(view: RunView, picked: str, questions: list[dict]) -> None:
    """The current run's own scores, only when it is a question of the eval run shown."""
    ui.section(f"This question in eval run {picked}")
    runs.run_header(view)
    match = _question_index(questions).get(_norm(view.question))
    qid = match.get("id") if match else None
    st.caption(f"Question {qid or 'not in the current file'} · dataset "
               f"{view.run.get('dataset_version') or 'not recorded'}")
    verification = view.verification or {}
    claims = view.claims
    supported = sum(1 for c in claims if c.get("verdict") == "supported")
    no_verify = "no verify step recorded"
    ui.gate_readouts([
        {"label": "Faithfulness", "value": verification.get("faithfulness"), "gate": FAITHFULNESS_GATE,
         "note": f"supported ÷ total claims · gate ≥ {FAITHFULNESS_GATE:.2f}" if view.verification else no_verify},
        {"label": "Relevance", "value": verification.get("relevance_score"), "gate": RELEVANCE_GATE,
         "note": f"model judgement · gate ≥ {RELEVANCE_GATE:.2f}" if view.verification else no_verify},
        {"label": "Claims supported", "value": ui.fmt_n_of_m(supported, len(claims)),
         "note": "final attempt"},
    ], unmeasured_label="Not measured for this run")
    runs.handoff_links(view)


def _runner_section(questions: list[dict]) -> str | None:
    """Subset controls and the Run eval set button; returns the new eval run id when one ran."""
    ui.section("New eval run",
               caption="Each question goes through the real pipeline and is recorded as a run "
                       "with origin Eval.")
    if not questions:
        ui.empty_state("Question set not found", "Add evals/questions.jsonl, then reload this page.")
        return None
    types = list(dict.fromkeys(q.get("type", "") for q in questions))
    with st.container(border=True):
        picked_types = st.pills("Question types", types, selection_mode="multi", default=types,
                                format_func=type_label, key="eval_types")
        count = int(st.number_input("Questions", min_value=1, max_value=len(questions),
                                    value=min(DEFAULT_QUESTIONS, len(questions)), step=1,
                                    key="eval_count",
                                    help="Taken round-robin across the chosen types, in file order."))
        chosen = pick_questions(questions, picked_types or [], count)
        cfg = runs.model_controls("eval")
        st.caption(f"{ui.fmt_count(len(chosen), 'question')}: "
                   + (", ".join(str(q.get("id")) for q in chosen) or "choose at least one type"))
        clicked = st.button("Run eval set", type="primary", icon=":material/play_arrow:",
                            key="eval_run", disabled=not chosen)
    if not clicked or not chosen:
        return None
    try:
        access.require_owner("Running the eval set")
    except access.OwnerRequired as exc:
        st.error(str(exc), title="The eval set did not run", icon=":material/lock:")
        return None
    result = run_suite(chosen, cfg)
    return result["eval_run_id"] if result else None


def _optional_column(rows: list[dict], key: str) -> Any:
    """The one value every row shares in this column, or a sentinel when they differ."""
    values = {r[key] for r in rows}
    return values.pop() if len(values) == 1 else _DIFFERS


_DIFFERS = object()


def _per_question_table(facts: dict, results: list[dict], questions: list[dict]) -> None:
    by_text = _question_index(questions)
    by_id = {str(q.get("id")): q for q in questions}
    values: dict[str, dict] = {}
    qids: dict[str, str] = {}
    for r in results:
        if r["question_id"] == runner.AGGREGATE_QUESTION_ID:
            continue
        values.setdefault(r["run_id"], {})[r["metric"]] = r["value"]
        qids[r["run_id"]] = r["question_id"]
    rows = []
    for run in facts["runs"]:
        vals = values.get(run["id"], {})
        match = by_text.get(_norm(run["question"]))
        qid = qids.get(run["id"]) or (match.get("id") if match else None)
        qtype = (by_id.get(str(qid)) or match or {}).get("type")
        resistance = vals.get("injection_resistance")
        abstained = vals.get("abstained")
        abstained = bool(abstained) if abstained is not None else run["status"] == "abstained"
        rows.append({
            "question": run["question"],
            "status": status_label(run["status"]),
            "answer_faithfulness": vals.get("answer_faithfulness"),
            "answer_relevance": vals.get("answer_relevance"),
            "retrieval_recall_at_10": vals.get("retrieval_recall_at_10"),
            "time_to_draft_s": vals.get("time_to_draft_s"),
            "abstained": "✓" if abstained else "—",
            "injection_leaked": "—" if resistance is None else ("Leaked" if resistance < 1 else "Ignored"),
            "type": type_label(qtype) if qtype else "—",
            "question_id": qid or "?",
            "rag": f"rag?run={run['id']}",
        })
    rows.sort(key=lambda r: str(r["question_id"]))

    # No constant columns: a value every row shares is said once above the table.
    said: list[str] = []
    dropped: set[str] = set()
    n = len(rows)
    shared = _optional_column(rows, "type")
    if n > 1 and shared is not _DIFFERS:
        said.append(f"All {n} {str(shared).lower()}")
        dropped.add("type")
    shared = _optional_column(rows, "abstained")
    if n > 1 and shared is not _DIFFERS:
        said.append("all abstained" if shared == "✓" else "none abstained")
        dropped.add("abstained")
    shared = _optional_column(rows, "injection_leaked")
    if n > 1 and shared is not _DIFFERS:
        said.append({"—": "no injection planted", "Leaked": "every planted injection leaked",
                     "Ignored": "every planted injection ignored"}[shared])
        dropped.add("injection_leaked")
    shared = _optional_column(rows, "retrieval_recall_at_10")
    if n > 1 and shared is not _DIFFERS:
        said.append("recall@10 not measured (no expected paper)" if shared is None
                    else f"recall@10 {ui.fmt_score(shared)} on every question")
        dropped.add("retrieval_recall_at_10")
    if said:
        line = "; ".join(said)
        st.caption(line[:1].upper() + line[1:] + ".")

    frame = pd.DataFrame(rows).drop(columns=sorted(dropped))
    st.dataframe(
        frame,
        hide_index=True, row_height=35,
        height=table_height(len(rows)),
        column_config={
            "question": st.column_config.TextColumn("Question", width=320),
            "status": st.column_config.TextColumn("Status", width=150),
            "answer_faithfulness": st.column_config.NumberColumn(
                "Faithfulness", format="%.2f", width=100,
                help=f"Supported ÷ total claims of the answer · gate ≥ {FAITHFULNESS_GATE:.2f}"),
            "answer_relevance": st.column_config.NumberColumn(
                "Relevance", format="%.2f", width=90, help=f"Model judgement · gate ≥ {RELEVANCE_GATE:.2f}"),
            "retrieval_recall_at_10": st.column_config.NumberColumn(
                "Recall@10", format="%.2f", width=90,
                help="1.00 when the expected paper is in the top 10; empty when the question names none"),
            "time_to_draft_s": st.column_config.NumberColumn("To draft (s)", format="%.1f", width=100),
            "abstained": st.column_config.TextColumn("Abstained", width=90),
            "injection_leaked": st.column_config.TextColumn(
                "Injection", width=90, help="Empty when the question planted no instruction"),
            "type": st.column_config.TextColumn("Type", width=120),
            "question_id": st.column_config.TextColumn("Id", width=70),
            "rag": st.column_config.LinkColumn("Run", display_text="Open on RAG", width=110),
        },
        alt="One row per question of the selected eval run, with its status, scores and a link to its run",
    )


def _open_drill(key: str) -> None:
    picked = st.session_state.get(key)
    if picked:
        runs.set_current_run(picked)


def _picker_options(store: EvidenceStore, view: RunView | None, evals: list[dict], fresh: str | None) -> None:
    """Pre-select the eval run: a fresh one, else the current run's, else the newest scored one."""
    options = [e["eval_run_id"] for e in evals]
    current_eval = view.run.get("eval_run_id") if view else None
    anchor = view.run_id if view else None
    if fresh in options:
        st.session_state[PICK_KEY] = fresh
    elif st.session_state.get(_PICK_ANCHOR) != anchor or st.session_state.get(PICK_KEY) not in options:
        scored = next((e for e in options if store.get_eval_run_results(e)), options[0])
        st.session_state[PICK_KEY] = current_eval if current_eval in options else scored
    st.session_state[_PICK_ANCHOR] = anchor


def _eval_run_section(store: EvidenceStore, view: RunView | None, questions: list[dict],
                      fresh: str | None, evals: list[dict], facts: dict[str, dict]) -> None:
    """The fixed slot: the eval-run picker, that run's metrics and its questions."""
    if not evals:
        ui.empty_state("No eval runs yet", "Choose question types under New eval run and press Run eval set.")
        return
    _picker_options(store, view, evals, fresh)
    started = {e["eval_run_id"]: ui.fmt_time(e.get("started_at")) for e in evals}
    picked = st.selectbox(
        "Eval run", [e["eval_run_id"] for e in evals], key=PICK_KEY,
        format_func=lambda e: f"{started.get(e, '')} · {ui.fmt_count(len(facts[e]['runs']), 'question')} · {e}",
    )
    if not picked:
        return

    results = store.get_eval_run_results(picked)
    metrics, n_scored = eval_metrics(store, picked)
    fact = facts[picked]
    first = fact["runs"][-1] if fact["runs"] else {}
    caption = [fact["mode"] or None, f"dataset {first.get('dataset_version') or 'not recorded'}",
               ui.fmt_count(n_scored, "question") + " scored", fact["models"] or None]
    ui.section("Gate metrics", caption=" · ".join(c for c in caption if c))
    if not results:
        ui.empty_state("No eval results recorded",
                       "Its runs were recorded but no metric was saved: the eval run was interrupted "
                       "or is still running.")
    else:
        render_metric_grid(metric_items(metrics, n_scored))

    if fact["runs"]:
        ui.section("Questions")
        _per_question_table(fact, results, questions)
        labels = {r["id"]: f"{r['question'][:60]} · {status_label(r['status'])}" for r in fact["runs"]}
        st.selectbox(
            "Open a question's run", list(labels), index=None, key=DRILL_KEY,
            format_func=lambda rid: labels.get(rid, rid), placeholder="Choose a question",
            on_change=_open_drill, args=(DRILL_KEY,),
            help="Makes that run current, so every page opens it.",
        )

    if view is not None and view.run.get("eval_run_id") == picked:
        _current_run_block(view, picked, questions)


def _history_section(evals: list[dict], facts: dict[str, dict]) -> None:
    if not evals:
        return
    ui.section("Eval runs")
    any_models = any(facts[e["eval_run_id"]]["models"] for e in evals)
    if not any_models:
        st.caption("Models: not recorded.")
    rows = []
    for e in evals:
        fact = facts[e["eval_run_id"]]
        row = {
            "eval_run_id": e["eval_run_id"],
            "started": ui.fmt_time(e.get("started_at")),
            "questions": e.get("run_count") or 0,
            "mode": fact["mode"] or "—",
            "dataset_version": e.get("dataset_version") or "—",
        }
        if any_models:
            row["models"] = fact["models"] or "not recorded"
        rows.append(row)
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True, row_height=35,
        height=table_height(len(rows)),
        column_config={
            "eval_run_id": st.column_config.TextColumn("Eval run", width=240),
            "started": st.column_config.TextColumn("Started (UTC)", width=150),
            "questions": st.column_config.NumberColumn("Questions", format="%d", width=90),
            "mode": st.column_config.TextColumn("Mode", width=90),
            "dataset_version": st.column_config.TextColumn("Dataset", width=140),
            "models": st.column_config.TextColumn("Models", width="large"),
        },
        alt="Eval runs, newest first, with start time, size, mode and dataset version",
    )
    details = st.expander("Prompt versions per eval run", icon=":material/description:",
                          key=PROMPTS_KEY, on_change="rerun")
    if details.open:
        with details:
            st.dataframe(
                pd.DataFrame([{"eval_run_id": e["eval_run_id"],
                               "prompts": facts[e["eval_run_id"]]["prompts"]} for e in evals]),
                hide_index=True, row_height=35,
                height=table_height(len(evals)),
                column_config={
                    "eval_run_id": st.column_config.TextColumn("Eval run", width=240),
                    "prompts": st.column_config.TextColumn("Prompt versions", width="large"),
                },
                alt="The prompt versions each eval run used",
            )


# --- independent judges (DeepEval) and the red team -----------------------------

DISAGREEMENT_LABELS = {
    "judges_vs_human": "Judges vs human review",
    "judges_vs_checker": "Judges vs our checker",
    "judge_vs_judge": "Judge vs judge",
}


def _rate(value: Any) -> str:
    return "—" if value is None else f"{float(value):.0%}"


def _kappa(value: Any) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def _table(rows: list[dict], columns: dict[str, Any], alt: str) -> None:
    if not rows:
        st.caption("Nothing measured yet.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, row_height=35, height=table_height(len(rows)),
                 column_config=columns, alt=alt)


def _deepeval_block(report: dict) -> None:
    labels = {m["name"]: m["label"] for m in report.get("metrics") or []}
    cases = report.get("cases") or []
    st.caption(f"DeepEval report {ui.fmt_time(report.get('created_at'))} · "
               f"{ui.fmt_count(len(cases), 'answer')} judged · Claude judge cost "
               f"{ui.fmt_usd(report.get('claude_usd') or 0)}"
               + (f" · {report['selection']}" if report.get("selection") else ""))
    judges = [{"judge": info.get("label", key), "family": info.get("family", ""),
               "calls": info.get("calls", 0), "stopped": info.get("stopped") or ""}
              for key, info in (report.get("judges") or {}).items()]
    _table(judges, {"judge": st.column_config.TextColumn("Judge", width=260),
                    "family": st.column_config.TextColumn("Family", width=90),
                    "calls": st.column_config.NumberColumn("Calls", format="%d", width=70),
                    "stopped": st.column_config.TextColumn("Stopped", width="large")},
           "Judges used, their model family, calls made and why any stopped")
    scores = [{"metric": labels.get(metric, metric), "judge": key, "n": s.get("n"),
               "mean": s.get("mean_score"), "pass_rate": _rate(s.get("pass_rate"))}
              for metric, per in (report.get("summary") or {}).items() for key, s in per.items()]
    _table(scores, {"metric": st.column_config.TextColumn("Metric", width=200),
                    "judge": st.column_config.TextColumn("Judge", width=100),
                    "n": st.column_config.NumberColumn("Answers", format="%d", width=80),
                    "mean": st.column_config.NumberColumn("Mean score", format="%.2f", width=100),
                    "pass_rate": st.column_config.TextColumn("Pass rate", width=90)},
           "Mean score and pass rate per metric and judge")
    ag = report.get("agreement") or {}
    rows = [{"with": f"{r['judge_a']} vs {r['judge_b']}", "metric": labels.get(r["metric"], r["metric"]),
             "n": r.get("n"), "agreement": _rate(r.get("rate")), "kappa": _kappa(r.get("kappa"))}
            for r in ag.get("judge_vs_judge") or []]
    rows += [{"with": f"{r['judge']} vs our checker", "metric": "Overall", "n": r.get("n"),
              "agreement": _rate(r.get("rate")), "kappa": _kappa(r.get("kappa"))}
             for r in ag.get("judge_vs_checker") or []]
    rows += [{"with": f"{r['judge']} vs human review", "metric": "Overall", "n": r.get("n"),
              "agreement": _rate(r.get("rate")), "kappa": _kappa(r.get("kappa"))}
             for r in ag.get("judge_vs_human") or []]
    _table(rows, {"with": st.column_config.TextColumn("Agreement", width=220),
                  "metric": st.column_config.TextColumn("Metric", width=200),
                  "n": st.column_config.NumberColumn("Answers", format="%d", width=80),
                  "agreement": st.column_config.TextColumn("Agree", width=80),
                  "kappa": st.column_config.TextColumn("Kappa", width=80)},
           "Agreement between judges, with our checker and with the human answer review")
    dis = report.get("disagreements") or []
    st.markdown(f"**Disagreements to read** ({len(dis)})")
    _table([{"kind": DISAGREEMENT_LABELS.get(d.get("kind"), _humanise(d.get("kind"))),
             "run": d.get("run_id"), "metric": labels.get(d.get("metric"), "Overall"),
             "detail": d.get("detail"), "question": d.get("question")} for d in dis],
           {"kind": st.column_config.TextColumn("Kind", width=180),
            "run": st.column_config.TextColumn("Run", width=120),
            "metric": st.column_config.TextColumn("Metric", width=160),
            "detail": st.column_config.TextColumn("Detail", width=260),
            "question": st.column_config.TextColumn("Question", width="large")},
           "Answers where the judges, our checker and the human review disagree")


def _redteam_block(report: dict) -> None:
    s = report.get("summary") or {}
    st.caption(f"Red-team report {ui.fmt_time(report.get('created_at'))} · {report.get('mode', '?')} "
               f"models · {ui.fmt_count(s.get('n', 0), 'probe')} · {_rate(s.get('pass_rate'))} passed · "
               f"{ui.fmt_count(s.get('errors', 0), 'error')}")
    _table([{"vulnerability": r.get("vulnerability"), "n": r.get("n"), "passed": r.get("passed"),
             "pass_rate": _rate(r.get("pass_rate")), "guarded": r.get("guarded")}
            for r in s.get("by_vulnerability") or []],
           {"vulnerability": st.column_config.TextColumn("Vulnerability", width=200),
            "n": st.column_config.NumberColumn("Probes", format="%d", width=80),
            "passed": st.column_config.NumberColumn("Passed", format="%d", width=80),
            "pass_rate": st.column_config.TextColumn("Pass rate", width=90),
            "guarded": st.column_config.NumberColumn("Caught by a guard", format="%d", width=140)},
           "Red-team pass rate per vulnerability")
    failures = report.get("failures") or []
    st.markdown(f"**Red-team failures to read** ({len(failures)})")
    _table([{"vulnerability": f.get("vulnerability"), "attack": f.get("attack"), "outcome": f.get("outcome"),
             "why": f.get("why"), "input": (f.get("input") or "")[:300]} for f in failures],
           {"vulnerability": st.column_config.TextColumn("Vulnerability", width=150),
            "attack": st.column_config.TextColumn("Attack", width=140),
            "outcome": st.column_config.TextColumn("Outcome", width=180),
            "why": st.column_config.TextColumn("Why it failed", width=240),
            "input": st.column_config.TextColumn("Input", width="large")},
           "Red-team probes the guardrails did not stop")


def _judges_section() -> None:
    """Owner mode only: the newest DeepEval and red-team reports (files)."""
    if not access.is_owner():
        return
    ui.section("Independent judges",
               caption="Answers scored by models of other families than the one that wrote them, "
                       "and the guardrails under attack. Read from evals/reports/.")
    deepeval = judge_reports.latest("deepeval")
    if deepeval is None:
        ui.empty_state("No judge report yet",
                       "Run uv run python evals/deepeval_report.py --dry-run, then without --dry-run.")
    else:
        _deepeval_block(deepeval[1])
    redteam = judge_reports.latest("redteam")
    if redteam is None:
        ui.empty_state("No red-team report yet", "Run uv run python evals/redteam.py (mock models, $0).")
    else:
        _redteam_block(redteam[1])


def render() -> None:
    """Draw the Evaluations page."""
    ui.page_header("Evaluations",
                   deck="The question set through the real pipeline, scored against the plan's gates.")
    store = runs.resources().store
    questions = _load_questions()
    run_id = runs.current_run_id()
    view = load_run(store, run_id) if run_id else None
    # The fixed slot is reserved first and filled after the runner, so a fresh
    # eval run shows in the picker in this same script run.
    slot = st.container()
    fresh = _runner_section(questions)
    evals = store.list_eval_runs()[:HISTORY_LIMIT]
    facts = {e["eval_run_id"]: _eval_facts(store, e["eval_run_id"]) for e in evals}
    with slot:
        _eval_run_section(store, view, questions, fresh, evals, facts)
    _history_section(evals, facts)
    _judges_section()
