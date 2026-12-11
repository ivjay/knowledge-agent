"""Answer review page: a human verdict on each answer the agent gave.

A two-pane page (st.columns([2, 3]); on a phone the list comes first):

- Left: "Show" switches between Waiting (answered runs with no verdict yet,
  newest first: store.list_review_queue, the same definition as the nav
  count and Monitor's count) and Reviewed (the newest verdict per run:
  store.list_answer_reviews). Eval runs are left out of both unless
  "Include eval runs" is on; a link to an eval run turns it on. The list
  is a compact dataframe (Question pinned; Age and Origin in Waiting;
  Verdict, Reviewed and Origin in Reviewed). Selecting a row is the only
  way to pick a run: it stores ``review_idx`` and syncs ``?run=``.
  Previous and Next step through the list.
- Right: the question and run line, the answer (``view.answer``: what
  passed the final check; an old run of the retired post pipeline shows
  the draft its verify step kept) with each [n] linked to its passage,
  the readouts (faithfulness, relevance, completeness, all cited), then
  the verdict: Correct / Partly correct / Wrong, a note and Save. Under
  it the claims ledger, the passages the answer cites and the hand-off
  links. A run that gave no answer says why and offers no verdict.

Save calls access.require_owner, then store.add_answer_review with the
answer as the reviewer saw it, and moves on: in Waiting the next answer
slides into ``review_idx`` (clamped to the list), so marking a queue is
pick, note, Save, repeat. A run reviewed again keeps its older verdicts as
history; the newest counts (evals: human_answer_accuracy).

A verdict also reaches the answer cache (evidence.answer_cache): "wrong"
removes the answer from the cache (answer_cache.invalidate_run), "correct"
pins it (answer_cache.pin_run: it never expires and leads the FAQ), and
"partly correct" ends an earlier pin (answer_cache.unpin_run).

Moving the highlight from Python follows DESIGN.md (Tables): the row index
lives in ``st.session_state.review_idx`` and a nonce in the dataframe's key
is bumped, so the new widget starts on that row through
``selection_default``. Answer, note and source text reach HTML only
through the escaping ui helpers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st

from qa_agent.console import access, runs, ui
from qa_agent.console._pages.analyze import origin_label, status_label, table_height
from qa_agent.evidence import answer_cache
from qa_agent.evidence.runview import RunView, load_run
from qa_agent.evidence.store import ANSWER_VERDICTS, EVAL_ORIGIN, REVIEW_ORIGINS, EvidenceStore
from qa_agent.nodes.final_check import FINAL_COMPLETENESS_GATE
from qa_agent.nodes.verify import FAITHFULNESS_GATE

REVIEWER = "owner"
# The plan's relevance target; relevance is a model judgement, not a gate.
RELEVANCE_TARGET = runs.RELEVANCE_GATE

LIST_KEY = "review_list"
INCLUDE_EVAL_KEY = "review_include_eval"
IDX_KEY = "review_idx"
NONCE_KEY = "review_nonce"
FLASH_KEY = "review_flash"
NOTICE_KEY = "review_notice"
VIEWS = ("waiting", "reviewed")
QUEUE_ROWS = 8  # rows shown before the list scrolls
_LIMIT = 10_000
VERDICT_LABELS = ui.REVIEW_LABELS


def verdict_key(run_id: str) -> str:
    return f"review_verdict_{run_id}"


def note_key(run_id: str) -> str:
    return f"review_note_{run_id}"


def save_key(run_id: str) -> str:
    return f"review_save_{run_id}"


# --- data ---------------------------------------------------------------------------


def _include_eval() -> bool:
    return bool(st.session_state.get(INCLUDE_EVAL_KEY))


def _waiting(store: EvidenceStore) -> list[dict]:
    """Answered runs without a verdict (runs rows, newest first)."""
    return store.list_review_queue(include_eval=_include_eval(), limit=_LIMIT)


def _reviewed(store: EvidenceStore) -> list[dict]:
    """The verdict that counts per run (newest review first)."""
    origins = REVIEW_ORIGINS + ((EVAL_ORIGIN,) if _include_eval() else ())
    return store.list_answer_reviews(origin=origins, limit=_LIMIT)


def _ids(rows: list[dict], view: str) -> list[str]:
    return [str(r["id"] if view == "waiting" else r["run_id"]) for r in rows]


def _age(started_at: Any, now: datetime) -> str:
    """"12 min", "3 h", "2 d" since the run started; "—" without a time."""
    try:
        started = datetime.fromisoformat(str(started_at))
    except ValueError:
        return "—"
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    minutes = max(0, int((now - started).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 48 * 60:
        return f"{minutes // 60} h"
    return f"{minutes // (24 * 60)} d"


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _bump() -> None:
    st.session_state[NONCE_KEY] = int(st.session_state.get(NONCE_KEY, 0)) + 1


def _show(run_ids: list[str], idx: int) -> None:
    """Make row ``idx`` of the list current and move the highlight to it."""
    if not run_ids:
        return
    idx = max(0, min(idx, len(run_ids) - 1))
    st.session_state[IDX_KEY] = idx
    runs.set_current_run(run_ids[idx])
    _bump()


# --- the save action (a callback: the state changes before the page renders) -------


def _flash(run_id: str, kind: str, text: str) -> None:
    st.session_state[FLASH_KEY] = {"run_id": run_id, "kind": kind, "text": text}


def _save(run_id: str, view: str) -> None:
    try:
        access.require_owner("Saving an answer review")
    except access.OwnerRequired as exc:
        _flash(run_id, "error", str(exc))
        return
    verdict = st.session_state.get(verdict_key(run_id))
    if verdict not in ANSWER_VERDICTS:
        _flash(run_id, "error", "Pick a verdict first: Correct, Partly correct or Wrong.")
        return
    store = runs.resources().store
    shown = load_run(store, run_id)
    answer = (shown.answer if shown is not None else None) or ""
    if not answer:
        _flash(run_id, "error", "This run gave no answer, so there is nothing to mark.")
        return
    note = str(st.session_state.get(note_key(run_id)) or "").strip()
    store.add_answer_review(run_id, str(verdict), note=note, reviewer=REVIEWER, answer_text=answer)
    _update_cache(store, run_id, str(verdict))
    for key in (verdict_key(run_id), note_key(run_id)):
        st.session_state.pop(key, None)
    st.session_state[NOTICE_KEY] = f"{VERDICT_LABELS[str(verdict)]}: {_short(shown.question or '', 60)}"
    if view == "waiting":
        # Advance: the next answer slides into review_idx (clamped to the list).
        queue = _ids(_waiting(store), "waiting")
        if queue:
            _show(queue, int(st.session_state.get(IDX_KEY, 0)))
        else:
            _bump()
    else:
        # A new verdict moves the run to the top of Reviewed: follow it.
        reviewed = _ids(_reviewed(store), "reviewed")
        if run_id in reviewed:
            _show(reviewed, reviewed.index(run_id))


def _update_cache(store: EvidenceStore, run_id: str, verdict: str) -> None:
    """A wrong answer leaves the answer cache; a correct one is pinned there;
    any other verdict ends an earlier pin (the newest review counts)."""
    if verdict == "wrong":
        answer_cache.invalidate_run(store, run_id)
    elif verdict == "correct":
        answer_cache.pin_run(store, run_id)
    else:
        answer_cache.unpin_run(store, run_id)


def _view_changed() -> None:
    st.session_state[IDX_KEY] = 0
    st.session_state["review_view_changed"] = True


# --- left pane: the list ------------------------------------------------------------


def _selected_rows(key: str) -> list[int] | None:
    state = st.session_state.get(key)
    if state is None:
        return None
    try:
        return list(state.selection.rows)
    except AttributeError:
        return list((state or {}).get("selection", {}).get("rows", []))


def _sync(run_ids: list[str]) -> str | None:
    """Settle which run the pane shows and which row is highlighted.

    A row the user picked wins; then the current run (``?run=``) when it is
    in the list; a run opened by a link that is not in the list is shown
    with no row highlighted. Bumps the nonce whenever the highlight the
    widget holds differs from the row shown."""
    nonce = int(st.session_state.setdefault(NONCE_KEY, 0))
    key = f"review_list_{nonce}"
    picked = _selected_rows(key)
    idx = int(st.session_state.setdefault(IDX_KEY, 0))
    if st.session_state.pop("review_view_changed", False) and run_ids:
        _show(run_ids, 0)
        return run_ids[0]
    current = runs.current_run_id()
    if picked and 0 <= picked[0] < len(run_ids) and (picked[0] != idx or run_ids[picked[0]] != current):
        st.session_state[IDX_KEY] = picked[0]
        runs.set_current_run(run_ids[picked[0]])
        return run_ids[picked[0]]
    if current is None and run_ids:
        _show(run_ids, idx)
        return run_ids[max(0, min(idx, len(run_ids) - 1))]
    if current in run_ids:
        want = run_ids.index(current) if not (0 <= idx < len(run_ids) and run_ids[idx] == current) else idx
        st.session_state[IDX_KEY] = want
        if picked is not None and picked != [want]:
            _bump()
    elif picked:
        _bump()  # a run outside the list: no row highlighted
    return current


def _list(rows: list[dict], view: str) -> None:
    if not rows:
        if view == "waiting":
            ui.empty_state("No answers waiting",
                           "Every answered run has a verdict. New answers from the Ask page wait here.")
        else:
            ui.empty_state("No verdicts yet", "Mark a waiting answer to see it here.")
        return
    now = datetime.now(timezone.utc)
    data: dict[str, list] = {"Question": [r.get("question") or "" for r in rows]}
    if view == "waiting":
        data["Age"] = [_age(r.get("started_at"), now) for r in rows]
    else:
        data["Verdict"] = [VERDICT_LABELS.get(r.get("verdict") or "", "—") for r in rows]
        data["Reviewed"] = [ui.fmt_time(r.get("created_at")) for r in rows]
    data["Origin"] = [origin_label(r.get("origin")) for r in rows]
    current = runs.current_run_id()
    ids = _ids(rows, view)
    idx = int(st.session_state.get(IDX_KEY, 0))
    highlight = [idx] if current in ids and 0 <= idx < len(ids) and ids[idx] == current else []
    nonce = int(st.session_state.get(NONCE_KEY, 0))
    st.dataframe(
        pd.DataFrame(data),
        hide_index=True,
        row_height=35, height=table_height(len(rows), QUEUE_ROWS),
        key=f"review_list_{nonce}",
        on_select="rerun",
        selection_mode="single-row",
        selection_default={"selection": {"rows": highlight}},
        alt=f"{len(rows)} answers {'waiting for a verdict' if view == 'waiting' else 'with a verdict'}; "
            "select one to open it",
        column_config={
            "Question": st.column_config.TextColumn("Question", width=190),
            "Age": st.column_config.TextColumn("Age", width="small", help="Time since the run started."),
            "Verdict": st.column_config.TextColumn("Verdict", width="small",
                                                   help="The newest verdict; older ones stay as history."),
            "Reviewed": st.column_config.TextColumn("Reviewed", width="medium",
                                                    help="When the newest verdict was saved (UTC)."),
            "Origin": st.column_config.TextColumn("Origin", width="small"),
        },
    )
    at = highlight[0] if highlight else -1
    with st.container(horizontal=True):
        st.button("Previous", key="review_prev", icon=":material/arrow_upward:", disabled=at <= 0,
                  on_click=_show, args=(ids, at - 1))
        st.button("Next", key="review_next", icon=":material/arrow_downward:",
                  disabled=at >= len(ids) - 1, on_click=_show, args=(ids, at + 1))


# --- right pane: one run ------------------------------------------------------------


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _readouts(view: RunView) -> None:
    ver = view.verification or {}
    check = view.final_check or {}
    checked = bool(check) and not check.get("skipped")
    faith, rel = _number(ver.get("faithfulness")), _number(ver.get("relevance_score"))
    if rel is None and checked:
        rel = _number(check.get("relevance_score"))
    completeness = _number(check.get("completeness")) if checked else None
    no_verify = "no verify step recorded"
    no_check = "no final check recorded" if not checked else "the plan named no concepts"
    # One row of four in the narrow pane (paper_ink.css: .st-key-review_readouts).
    with st.container(key="review_readouts"):
        ui.gate_readouts([
            {"label": "Faithfulness", "value": faith, "gate": FAITHFULNESS_GATE, "fmt": ".2f",
             "note": None if faith is not None else no_verify},
            {"label": "Relevance", "value": rel, "gate": RELEVANCE_TARGET, "fmt": ".2f",
             "note": f"target ≥ {RELEVANCE_TARGET:.2f}" if rel is not None else no_verify},
            {"label": "Completeness", "value": completeness, "gate": FINAL_COMPLETENESS_GATE, "fmt": ".2f",
             "note": f"gate ≥ {FINAL_COMPLETENESS_GATE:.2f}" if completeness is not None else no_check},
            {"label": "All cited", "value": (1.0 if check.get("all_cited") else 0.0) if checked else None,
             "gate": 1.0, "fmt": lambda v: "Yes" if float(v) >= 1 else "No",
             "note": "every sentence" if checked else "no final check recorded"},
        ], unmeasured_label="Not recorded for this run")


def _show_flash(run_id: str) -> None:
    flash = st.session_state.get(FLASH_KEY)
    if not flash or flash.get("run_id") != run_id:
        return
    st.session_state.pop(FLASH_KEY, None)
    if flash["kind"] == "error":
        st.error(flash["text"], title="Not saved", icon=":material/error:")
    else:
        st.info(flash["text"], icon=":material/info:")


def _last_verdict(review: dict) -> None:
    who = review.get("reviewer") or "unknown"
    when = ui.fmt_time(review.get("created_at")) if review.get("created_at") else "time not recorded"
    verdict = str(review.get("verdict") or "")
    label = f"Marked {VERDICT_LABELS.get(verdict, verdict).lower()} by {who} · {when}"
    note = str(review.get("note") or "").strip()
    note_html = f'<p class="pi-note">{ui._esc(note)}</p>' if note else ""
    st.html(f'<div class="pi-run-meta">{ui.review_mark(verdict, label)}</div>{note_html}')


def _verdict_form(view: RunView, list_view: str) -> None:
    rid = view.run_id
    ui.section("Your verdict", caption="Is the answer right, judged as a whole? The note says why.")
    if view.review:
        _last_verdict(view.review)
    waiting = list_view == "waiting" and not view.review
    # A form: picking a verdict or typing the note does not rerun the page.
    with st.form(f"review_form_{rid}", border=False):
        st.segmented_control(
            "Verdict", list(ANSWER_VERDICTS), format_func=VERDICT_LABELS.get, key=verdict_key(rid),
            help="Correct counts 1, partly correct 0.5 and wrong 0 in human answer accuracy.",
        )
        st.text_area("Note", key=note_key(rid), height=90, max_chars=2000,
                     placeholder="What is right, missing or wrong (optional)")
        st.form_submit_button("Save and next" if waiting else "Save verdict", key=save_key(rid),
                              type="primary", icon=":material/check:", on_click=_save,
                              args=(rid, list_view))
    _show_flash(rid)


def _passages(view: RunView, numbering: dict[str, int]) -> None:
    cited = sorted((p for p in view.passages if p.id in numbering), key=lambda p: numbering[p.id])
    if not cited:
        return
    ui.section(f"Passages the answer cites · {len(cited):,}",
               caption="Each [n] in the answer links to its passage here.")
    st.html("".join(ui.reference(numbering[p.id], render=False, **runs.reference_args(p)) for p in cited))


def _run(store: EvidenceStore, run_id: str, list_view: str) -> None:
    view = load_run(store, run_id)
    if view is None:
        ui.empty_state("Run not found", "The run may have been removed. Pick another answer from the list.")
        return
    ui.section(view.question or "(no question)")
    status = view.effective_status
    meta = [ui.ident(view.run_id, "run"), runs.status_badge(status, view.origin),
            f"<span>{ui._esc(ui.fmt_time(view.run.get('started_at')))}</span>",
            f"<span>{ui._esc(origin_label(view.origin))}</span>"]
    st.html('<div class="pi-run-meta">' + " · ".join(meta) + "</div>")

    answer = view.answer or ""
    if not answer:
        reason = view.status_reason or f"The run ended as {status_label(status, view.origin).lower()}."
        ui.empty_state("No answer to review", reason)
        if view.review:
            _last_verdict(view.review)
        runs.handoff_links(view)
        return

    cited = [p for p in view.passages if p.cited]
    numbering = runs.citation_numbering(answer, cited)
    ui.prose(runs.renumber_citations(answer, numbering))
    pruned = (view.final_check or {}).get("pruned") or []
    if pruned:
        st.caption(f"The final check removed {ui.fmt_count(len(pruned), 'sentence')} before this answer was "
                   "stored.")
    _readouts(view)
    _verdict_form(view, list_view)
    ui.verdict_ledger(runs.ledger_rows(view.claims, numbering), title="Claims")
    _passages(view, numbering)
    st.caption(runs.models_line(view))
    runs.handoff_links(view)


def render() -> None:
    ui.page_header("Answer review", deck="Mark each answer correct, partly correct or wrong, with a note.")
    store = runs.resources().store
    current = runs.current_run_id()
    if INCLUDE_EVAL_KEY not in st.session_state:
        # A link to an eval run shows eval runs.
        run = store.get_run(current) if current else None
        st.session_state[INCLUDE_EVAL_KEY] = bool(run) and run.get("origin") == EVAL_ORIGIN
    waiting, reviewed = _waiting(store), _reviewed(store)
    lists = {"waiting": waiting, "reviewed": reviewed}

    if LIST_KEY not in st.session_state:
        # A link to a reviewed run opens the Reviewed list.
        st.session_state[LIST_KEY] = (
            "reviewed" if current and current in _ids(reviewed, "reviewed")
            and current not in _ids(waiting, "waiting") else "waiting"
        )
    labels = {"waiting": f"Waiting · {len(waiting):,}", "reviewed": f"Reviewed · {len(reviewed):,}"}
    eval_waiting = store.count_review_queue(eval_only=True)
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        view = st.segmented_control("Show", list(VIEWS), key=LIST_KEY, required=True,
                                    format_func=labels.get, on_change=_view_changed) or "waiting"
        st.toggle(f"Include eval runs · {eval_waiting:,}", key=INCLUDE_EVAL_KEY, on_change=_view_changed,
                  help="Answers from eval runs are left out by default. The count is how many wait.")
    rows = lists[view]
    run_id = _sync(_ids(rows, view))

    notice = st.session_state.pop(NOTICE_KEY, None)
    if notice:
        st.toast(f"Saved · {notice}", icon=":material/task_alt:")

    left, right = st.columns([2, 3], gap="large")
    with left:
        _list(rows, view)
    with right:
        if run_id:
            _run(store, run_id, view)
        else:
            ui.empty_state("No answer open", "Select an answer in the list to review it.")
