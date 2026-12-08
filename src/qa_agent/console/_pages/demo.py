"""Ask page (url_path ``demo``): the public reading surface. Ask a question, read a cited answer.

A question typed here starts the real process (graph.iter_pipeline, the
same generator runs.start_run drives), but a reader sees only the pipeline
rail (plan, retrieve, draft, verify, final check) with status words while it
runs. When the run ends, the result is a projection of that run's persisted
record (evidence.runview.load_run):

1. the verdict row: the seal ("Verified", "Abstained", "Not verified"), the
   only place on the screen that counts claims, and one plain sentence;
2. the answer (``view.answer``: what passed the final check), with each [n]
   linked to its entry in "Sources cited", one line on what the final
   check found (completeness, contradictions, every sentence cited), and
   the run's retrieval note (one plain sentence) when retrieve wrote one;
3. "All passages retrieved (n)", collapsed;
4. "How this answer was checked", collapsed: the rail, the run header, the
   models that answered each step (read from the step rows, "Not recorded"
   when a step did not record one), the faithfulness, relevance and
   completeness readouts, the final check and the claims ledger.

Collapsed bodies render only when open. Run settings (offline replay, the
model line with today's Claude spend) and the workbench link exist only in
owner mode; in public mode ``?run=<id>`` opens only runs started in this
browser session.

The shell sets the page in the 48rem Read measure (ui.read_column()). Model
and source text reaches the page only through the escaping ui helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import streamlit as st

from qa_agent.console import access, runs, ui
from qa_agent.evidence.runview import PassageView, RunView, load_run
from qa_agent.nodes.final_check import FINAL_CHECK_FAILED, FINAL_COMPLETENESS_GATE
from qa_agent.nodes.verify import FAITHFULNESS_GATE

logger = logging.getLogger(__name__)

# The plan's relevance target; relevance is a model judgement, not a gate
# the verify node applies, so the readout says so.
RELEVANCE_TARGET = 0.85

QUESTION_KEY = "demo_question"
SUBMIT_KEY = "demo_submit"
OFFLINE_KEY = "demo_offline"
CHECK_KEY = "demo_check"
PASSAGES_KEY = "demo_passages"
OFFLINE_LABEL = "Use recorded answers (offline, no live models)"
WORKBENCH_LABEL = "Open this run in the workbench"

# Rail steps fed by step rows (Learn's explain step is the draft step).
_RAIL_NODES = ui.STAGES
_ANSWERED = frozenset({"answered", "verified"})
_LEGACY_HINT = "This run predates step recording; its passages and claims come from the stored tables."


def render() -> None:
    owner = access.is_owner()
    ui.masthead()

    run_id = runs.current_run_id()
    if run_id and not access.allow_run(run_id):
        run_id = None  # public mode: only runs started in this session
    shown = load_run(runs.resources().store, run_id) if run_id else None
    if shown is not None and QUESTION_KEY not in st.session_state:
        # A reopened run keeps its question in the field, so the reader
        # sees what was asked and a retry is one tap.
        st.session_state[QUESTION_KEY] = shown.question

    with st.form("demo_form", border=False):
        question = st.text_input(
            "Your question",
            placeholder="How does binary search find a value in a sorted list?",
            key=QUESTION_KEY,
        )
        hint = st.empty()
        cfg = _run_settings(owner)
        submitted = st.form_submit_button(
            "Get a cited answer", type="primary", width="content", key=SUBMIT_KEY,
        )

    animate = False
    if submitted:
        text = (question or "").strip()
        if not text:
            hint.markdown(":red[:material/error: Type a question first.]")
        else:
            new_id = _run_with_rail(text, cfg)
            if new_id:
                shown = load_run(runs.resources().store, new_id)
                animate = True

    if shown is None:
        return
    _render_result(shown, owner=owner, animate=animate)


# ---------------------------------------------------------------------------
# The form: run settings (owner only) and the run itself
# ---------------------------------------------------------------------------


def _run_settings(owner: bool) -> runs.RunConfig:
    """What a run started here uses. Visitors get the deployment's default
    (mock models when QA_AGENT_MOCK_MODELS=1, or when a free model key is
    missing and Claude cannot answer first); the owner gets a collapsed "Run
    settings" with the offline switch and the model line (Claude first with
    today's spend, or the free models)."""
    forced = runs._mock_env()
    offline = runs.default_offline()
    if owner:
        if forced or OFFLINE_KEY not in st.session_state:
            st.session_state[OFFLINE_KEY] = offline
        with st.expander("Run settings", icon=":material/tune:"):
            offline = bool(st.toggle(
                OFFLINE_LABEL,
                key=OFFLINE_KEY,
                disabled=forced,
                help="Recorded answers use deterministic mock models and recorded source "
                     "responses: no model or source is called.",
            ))
            cfg = runs.config_for(offline)
            st.caption(runs.controls_caption(cfg, runs._missing_keys()))
            return cfg
    return runs.config_for(offline)


def _run_with_rail(question: str, cfg: runs.RunConfig) -> str | None:
    """Run the real pipeline, showing only the rail with status words.

    The run is recorded exactly as runs.start_run records it (same
    generator, same store); only the progress display differs. A failure
    is already written to the run row, so it is logged, not shown here:
    the result block states it in plain words.
    """
    from qa_agent.graph import iter_pipeline

    res = runs.resources()
    draft_model, verify_model = runs.build_models(cfg)
    scholar = runs.build_scholar(cfg)
    store = runs._WatchedStore(res.store)
    states: dict[str, str] = {"plan": "active"}
    slot = st.empty()
    slot.html(ui.pipeline_rail(states, mode="read", render=False))
    folded: dict = {"question": question}
    events = iter_pipeline(
        question, draft_model, scholar, store, res.index, res.prompt_store,
        verify_model=verify_model, origin="manual", flow="ask",
    )
    try:
        for event in events:
            if event[0] != "node":
                continue
            _, node, update, _elapsed = event
            folded.update(update or {})
            states[node] = "done"
            nxt = runs._next_node("ask", node, folded)
            if nxt in ui.STAGES:
                # A rewrite sends the run back to draft: later steps wait again.
                for later in ui.STAGES[ui.STAGES.index(nxt) + 1:]:
                    states.pop(later, None)
                states[nxt] = "active"
            slot.html(ui.pipeline_rail(states, mode="read", render=False))
    except Exception as exc:  # noqa: BLE001 - the run row records the failure
        logger.warning("Demo run for %r failed: %s", question, exc)
    finally:
        close = getattr(events, "close", None)
        if callable(close):
            close()  # a stopped script leaves the run "interrupted", never pending
    slot.empty()

    run_id = store.run_id
    if run_id is None:
        return None
    runs.set_current_run(run_id)
    st.session_state[runs.LAST_STARTED_KEY] = {"run_id": run_id, "page": "demo"}
    access.remember_run(run_id)
    return run_id


# ---------------------------------------------------------------------------
# The rail, from the run's steps
# ---------------------------------------------------------------------------


def _rail_states(view: RunView) -> dict[str, str]:
    """Step statuses from the recorded steps (status words only on this page)."""
    states: dict[str, str] = {}
    running = view.effective_status == "pending"
    for node in _RAIL_NODES:
        rows = view.steps_by_node.get(node) or (view.steps_by_node.get("explain") if node == "draft" else None)
        step = rows[-1] if rows else None
        if step is None:
            if running and "active" not in states.values():
                states[node] = "active"
            elif not running:
                states[node] = "skipped"
            continue
        if step.status == "error":
            states[node] = "failed"
            continue
        out = step.output
        states[node] = "done"
        if node == "verify":
            states[node] = "verified" if out.get("verification_passed") else "failed"
        elif node == "final_check":
            check = out.get("final_check") or {}
            states[node] = ("skipped" if check.get("skipped")
                            else "done" if check.get("passed") else "failed")
    return states


# ---------------------------------------------------------------------------
# Citations: passage ids -> [n] of the Sources list
# ---------------------------------------------------------------------------


_numbering = runs.citation_numbering
_renumber = runs.renumber_citations
_ledger_rows = runs.ledger_rows
_reference_args = runs.reference_args


def _searched(view: RunView) -> list[str]:
    """The sources retrieve queried, for the abstention line ("Searched …")."""
    retrieval = view.retrieval or {}
    per_source = retrieval.get("per_source") or {}
    library_on = (retrieval.get("library_mode") or "none") != "none"
    return [str(s) for s in per_source if s != "library" or library_on or per_source.get(s)]


def _is_replay(view: RunView) -> bool:
    """True when recorded responses or mock models produced the run."""
    if str((view.run or {}).get("mode") or "") == "replay":
        return True
    return any("mock" in str(m or "").lower() for m in (view.models or {}).values())


# ---------------------------------------------------------------------------
# The result of one run
# ---------------------------------------------------------------------------


def _outcome(view: RunView) -> str:
    """The answer_block status for this run: "answered" for an answer (the
    retired post pipeline's statuses included), "final_check_failed" for an
    abstention of the final check, else the status."""
    status = view.effective_status
    if status in ("pending", "interrupted"):
        return status
    verification = view.verification or {}
    if view.status == "abstained" or verification.get("abstain"):
        reason = view.status_reason or ""
        return "final_check_failed" if reason.startswith(FINAL_CHECK_FAILED) else "abstained"
    if status in _ANSWERED or status in ("failed_verification", "failed", "failed_model_unavailable", "halted"):
        return status
    # legacy and any other recorded status: judge by the verification record
    return "answered" if verification.get("verification_passed") else "failed_verification"


def _answer_text(view: RunView) -> str:
    """The answer shown: runs.answer (what passed the final check), else the
    draft verify kept (older runs)."""
    return view.answer or view.draft or ""


def _render_result(view: RunView, *, owner: bool, animate: bool) -> None:
    outcome = _outcome(view)
    cited = [p for p in view.passages if p.cited]
    text = _answer_text(view)
    numbering = _numbering(text, cited)

    if outcome == "pending":
        # A run reopened while it is still going: the rail is the result for now.
        ui.pipeline_rail(_rail_states(view), mode="read")
        st.caption("This answer is still being checked. Reload the page in a moment to read it.")
        return

    claims = view.claims
    supported = sum(1 for c in claims if c.get("verdict") == "supported")
    references = [
        {"n": numbering[p.id], **_reference_args(p)}
        for p in sorted(cited, key=lambda p: numbering[p.id])
    ]
    ui.answer_block(
        outcome,
        _renumber(text, numbering),
        supported=supported if claims else None,
        total=len(claims) if claims else None,
        references=references,
        searched=_searched(view) if outcome in ("abstained", "failed_verification") else (),
        replay=_is_replay(view),
        animate=animate,
        check_line=_check_line(view) if outcome in _ANSWERED else None,
    )
    runs.show_retrieval_note(view)

    if view.passages and outcome in _ANSWERED:
        passages = st.expander(
            f"All passages retrieved ({len(view.passages):,})",
            icon=":material/library_books:", key=PASSAGES_KEY, on_change="rerun",
        )
        if passages.open:
            with passages:
                _all_passages(view.passages, numbering)

    check = st.expander("How this answer was checked", icon=":material/fact_check:",
                        key=CHECK_KEY, on_change="rerun")
    if check.open:
        with check:
            _how_checked(view, numbering, outcome)

    if owner:
        runs.page_link("observe", view.run_id, label=WORKBENCH_LABEL)


def _all_passages(passages: list[PassageView], numbering: Mapping[str, int]) -> None:
    """Every stored passage: cited ones first with their [n] (no anchor: the
    list above owns the anchors), then the rest unnumbered."""
    cited = sorted((p for p in passages if p.id in numbering), key=lambda p: numbering[p.id])
    others = [p for p in passages if p.id not in numbering]
    rows = [ui.reference(f"[{numbering[p.id]}]", render=False, **_reference_args(p)) for p in cited]
    rows += [ui.reference("–", render=False, **_reference_args(p)) for p in others]
    st.html("".join(rows))


def _check_line(view: RunView) -> str | None:
    """"Final check: completeness 1.00 (5 of 5 concepts) · no contradictions
    · every sentence cited" (the first three facts), None without a record."""
    check = view.final_check or {}
    if not check or check.get("skipped"):
        return None
    return "Final check: " + " · ".join(runs.final_check_bits(check)[:3])


def _how_checked(view: RunView, numbering: Mapping[str, int], outcome: str) -> None:
    """The machinery, folded away: rail, run header, readouts, final check, claims."""
    if view.steps:
        ui.pipeline_rail(_rail_states(view), mode="read")
    elif view.status != "halted":
        ui.empty_state("No process record", _LEGACY_HINT)
    runs.run_header(view)
    st.caption(runs.models_line(view))

    verification = view.verification or {}
    abstain_reason = verification.get("abstain_reason")
    if outcome == "abstained" and abstain_reason and abstain_reason != view.status_reason:
        st.caption(f"Reason recorded: {abstain_reason}")

    if verification:
        faithfulness = verification.get("faithfulness")
        relevance = verification.get("relevance_score")
        check = view.final_check or {}
        completeness = check.get("completeness")
        items = [
            {"label": "Faithfulness", "value": faithfulness if isinstance(faithfulness, (int, float)) else None,
             "gate": FAITHFULNESS_GATE, "fmt": ".2f", "note": None},
            {"label": "Relevance", "value": relevance if isinstance(relevance, (int, float)) else None,
             "gate": RELEVANCE_TARGET, "fmt": ".2f",
             "note": f"model judgement · target ≥ {RELEVANCE_TARGET:.2f}"},
        ]
        if check and not check.get("skipped"):
            items.append({"label": "Completeness",
                          "value": completeness if isinstance(completeness, (int, float)) else None,
                          "gate": FINAL_COMPLETENESS_GATE, "fmt": ".2f",
                          "note": (f"gate ≥ {FINAL_COMPLETENESS_GATE:.2f} · plan concepts covered"
                                   if isinstance(completeness, (int, float)) else "not measured")})
        ui.gate_readouts(items)
    check = view.final_check or {}
    if check:
        st.caption("Final check: " + " · ".join(runs.final_check_bits(check)))
    if len(view.drafts) == 2:
        st.caption("Rewritten once: the first draft failed verification and was rewritten with its feedback.")

    if view.claims:
        ui.verdict_ledger(_ledger_rows(view.claims, numbering), title="Claims")
