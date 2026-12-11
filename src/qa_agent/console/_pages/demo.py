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
owner mode; in public mode ``?run=<id>`` opens runs started in this browser
session (an exact cache hit's served run included: load_run reads its
source's record through it) and the sources of pinned cache rows
(access.can_view_run).

Answer cache (evidence.answer_cache), for live runs (the scholar's mode is
"live"; offline replay never uses it). Before a run starts the page calls
answer_cache.lookup:

- exact hit: the run is started anyway and iter_pipeline serves it (a new
  run with runs.cached_from, cost 0, no model call); no quota is checked
  or counted;
- near hit: no run starts; "Answered before: <question>" offers "Show that
  answer" (opens the cached source run, counts a hit) and "Ask anyway" (a
  new run);
- miss: access.quota_status() must allow it, access.record_new_question()
  counts it, and the run uses runs.build_models(access.current_tier()).

Guardrails (qa_agent.guardrails): a question the pre-model screen refuses
(crisis, over QUESTION_MAX_CHARS, not English) skips the cache and starts
its $0 run at once (iter_pipeline refuses it with no model call). Too long
and not English count against the visitor's hourly quota
(access.input_refusal_status / record_input_refusal, shared with real
questions, never the free models' day); a crisis question has its own cap
(quota.REFUSALS_PER_HOUR, access.refusal_allowed / record_refusal) and
never waits for the quota. Past a limit the notice shows with no run
row. A passing question is redacted (emails, phones, ID numbers) before
the cache lookup, and a visitor's near hits are pinned answers only
(answer_cache.lookup pinned_only). A refused run (pre-model, the plan's
safety check, an output check) shows only its notice: the crisis one with the
Guide page's st.warning and the neutral guardrails.ASK_CRISIS_STATEMENT
(Guide's own text speaks as its mentor), the others with
what to change or why nothing is answered. Under an answer, the
health / legal / financial notice of the final check
(final_check["advice_notice"], kept out of the answer text) is a caption,
and a redacted question gets a caption saying so.

A cached answer carries "Answered earlier on <date> · from cache" and an
"Ask again fresh" button (iter_pipeline fresh=True, a counted new run);
on the Claude tier a free-tier cached answer also offers "Re-answer with
Claude". Those buttons queue the run in session state (PENDING_KEY) and
the next rerun starts it.

The shell sets the page in the 48rem Read measure (ui.read_column()). Model
and source text reaches the page only through the escaping ui helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import streamlit as st

from qa_agent import guardrails
from qa_agent.console import access, runs, ui
from qa_agent.evidence import answer_cache
from qa_agent.evidence.runview import PassageView, RunView, load_run
from qa_agent.nodes.final_check import FINAL_CHECK_FAILED, FINAL_COMPLETENESS_GATE
from qa_agent.nodes.verify import FAITHFULNESS_GATE

logger = logging.getLogger(__name__)

# The plan's relevance target; relevance is a model judgement, not a gate
# the verify node applies, so the readout says so.
RELEVANCE_TARGET = runs.RELEVANCE_GATE

QUESTION_KEY = "demo_question"
SUBMIT_KEY = "demo_submit"
OFFLINE_KEY = "demo_offline"
CHECK_KEY = "demo_check"
PASSAGES_KEY = "demo_passages"
OFFLINE_LABEL = "Use recorded answers (offline, no live models)"
WORKBENCH_LABEL = "Open this run in the workbench"

# Answer cache: a queued run ({question, fresh, skip_near}), the near-hit
# suggestion ({asked, question, run_id, similarity, created_at}), the source
# run opened from a suggestion, and the buttons.
PENDING_KEY = "demo_pending"
SUGGEST_KEY = "demo_suggest"
FROM_CACHE_KEY = "demo_from_cache"
FRESH_KEY = "demo_fresh"
CLAUDE_KEY = "demo_reanswer_claude"
SHOW_KEY = "demo_show_cached"
ANYWAY_KEY = "demo_ask_anyway"
# Set when a refused question past the refusal cap showed its notice with no run.
INLINE_REFUSAL_KEY = "demo_inline_refusal"
# Guardrails (qa_agent.guardrails): the notice a refused run shows, the
# note under an answer whose question was redacted.
CRISIS_TITLE = runs.CRISIS_TITLE
REFUSED_TITLE = runs.REFUSED_TITLE
SAFETY_TITLE = runs.SAFETY_TITLE
WITHHELD_TITLE = runs.WITHHELD_TITLE
REDACTED_NOTE = ("Personal details in the question (an email, phone or ID number) were removed "
                 "before it was processed.")
FRESH_LABEL = "Ask again fresh"
CLAUDE_LABEL = "Re-answer with Claude"
SHOW_LABEL = "Show that answer"
ANYWAY_LABEL = "Ask anyway"

# Rail steps fed by step rows (Learn's explain step is the draft step).
_RAIL_NODES = ui.STAGES
_ANSWERED = frozenset({"answered", "verified"})
_LEGACY_HINT = "This run predates step recording; its passages and claims come from the stored tables."


def render() -> None:
    owner = access.is_owner()
    ui.masthead()
    store = runs.resources().store

    run_id = runs.current_run_id()
    if run_id and not access.can_view_run(store, run_id):
        run_id = None  # public mode: runs of this session and public cached answers only
    shown = load_run(store, run_id) if run_id else None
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

    tier = access.current_tier()
    pending = st.session_state.pop(PENDING_KEY, None)
    new_id: str | None = None
    if submitted:
        text = (question or "").strip()
        st.session_state.pop(SUGGEST_KEY, None)
        if not text:
            hint.markdown(":red[:material/error: Type a question first.]")
        else:
            new_id = _ask(text, cfg, tier, hint)
    elif pending:
        new_id = _ask(str(pending.get("question") or ""), cfg, tier, hint,
                      fresh=bool(pending.get("fresh")), skip_near=bool(pending.get("skip_near")))

    animate = False
    if new_id:
        shown = load_run(store, new_id)
        animate = True
    if st.session_state.pop(INLINE_REFUSAL_KEY, False):
        return  # the refusal notice is shown above; no run behind it

    if _suggestion():
        return
    if shown is None:
        return
    _render_result(shown, owner=owner, animate=animate)
    _cache_actions(store, shown, tier)


# ---------------------------------------------------------------------------
# Asking: the answer cache first, then the quota, then the run
# ---------------------------------------------------------------------------


def _ask(question: str, cfg: runs.RunConfig, tier: str, hint: Any, *, fresh: bool = False,
         skip_near: bool = False) -> str | None:
    """Answer ``question``: from the cache (exact hit), as a suggestion (near
    hit, no run: returns None) or as a new run the quota allows. Returns
    the run id shown next."""
    if not question:
        return None
    store = runs.resources().store
    scholar = runs.build_scholar(cfg)
    screened = guardrails.screen_question(question)
    if screened.refusal is not None:
        # A guardrail refusal (crisis, too long, not English) is a $0 run
        # with no model call and no cache lookup. Too long and not English
        # use the visitor's hourly quota (shared with real questions); a
        # crisis question has its own cap (quota.REFUSALS_PER_HOUR) and
        # never waits for the quota. Past a limit no run row is created and
        # the notice is shown here (the crisis one always).
        if screened.refusal.kind in access.INPUT_REFUSAL_KINDS:
            status = access.input_refusal_status()
            if not getattr(status, "allowed", True):
                runs.refusal_notice(screened.refusal)
                reason = getattr(status, "reason", None) or "The question limit is reached for now."
                hint.markdown(f":red[:material/block: {reason}]")
                st.session_state[INLINE_REFUSAL_KEY] = True
                return None
            access.record_input_refusal()
        else:
            if not access.refusal_allowed():
                runs.refusal_notice(screened.refusal)
                st.session_state[INLINE_REFUSAL_KEY] = True
                return None
            access.record_refusal()
        draft_model, verify_model = runs.build_models(cfg) if cfg.offline else runs.build_models(tier)
        return _run_with_rail(question, draft_model, verify_model, scholar, tier=tier, fresh=fresh)
    question = screened.question  # personal data redacted before the cache sees it
    cached = False
    if _cache_on(scholar) and not fresh:
        # A visitor is offered only pinned (reviewed, public) answers as near
        # hits, as on the FAQ: never another visitor's unreviewed question.
        found = answer_cache.lookup(store, question, embed=False if skip_near else None,
                                    pinned_only=not access.is_owner())
        if found.kind == "near" and found.entry is not None:
            st.session_state[SUGGEST_KEY] = {
                "asked": question, "question": found.entry.get("question") or "",
                "run_id": found.entry["run_id"], "key": found.entry["key"],
                "similarity": found.similarity, "created_at": found.entry.get("created_at"),
            }
            return None
        cached = found.kind == "exact"
    if not cached:
        quota = access.quota_status()
        if not getattr(quota, "allowed", True):
            reason = getattr(quota, "reason", None) or "The question limit is reached for now."
            hint.markdown(f":red[:material/block: {reason}]")
            return None
        access.record_new_question()
    draft_model, verify_model = runs.build_models(cfg) if cfg.offline else runs.build_models(tier)
    return _run_with_rail(question, draft_model, verify_model, scholar, tier=tier, fresh=fresh)


def _cache_on(scholar: Any) -> bool:
    """The cache serves live runs only (iter_pipeline applies the same rule)."""
    return getattr(scholar, "mode", None) == answer_cache.LIVE_MODE and answer_cache.enabled()


def _suggestion() -> bool:
    """The near-hit box ("Answered before: ...", Show that answer / Ask
    anyway); True when it was shown (the page shows nothing else below)."""
    suggest = st.session_state.get(SUGGEST_KEY)
    if not suggest:
        return False
    with st.container(border=True, key="demo_suggestion"):
        st.markdown("**Answered before**")
        st.text(suggest.get("question") or "")
        bits = []
        if isinstance(suggest.get("similarity"), (int, float)):
            bits.append(f"{suggest['similarity']:.0%} similar to your question")
        if suggest.get("created_at"):
            bits.append(f"answered on {_day(suggest['created_at'])}")
        if bits:
            st.caption(" · ".join(bits))
        show_col, ask_col = st.columns(2)
        with show_col:
            st.button(SHOW_LABEL, key=SHOW_KEY, type="primary", on_click=_show_suggested,
                      icon=":material/history:", width="stretch")
        with ask_col:
            st.button(ANYWAY_LABEL, key=ANYWAY_KEY, on_click=_ask_anyway,
                      icon=":material/send:", width="stretch")
    return True


def _show_suggested() -> None:
    """Open the suggested cached answer (its source run): free, no quota."""
    suggest = st.session_state.pop(SUGGEST_KEY, None) or {}
    run_id = suggest.get("run_id")
    if not run_id:
        return
    answer_cache.record_hit(runs.resources().store, suggest.get("key") or "")
    access.remember_run(run_id)
    runs.set_current_run(run_id)
    st.session_state[FROM_CACHE_KEY] = run_id
    st.session_state[QUESTION_KEY] = suggest.get("question") or st.session_state.get(QUESTION_KEY, "")


def _ask_anyway() -> None:
    suggest = st.session_state.pop(SUGGEST_KEY, None) or {}
    st.session_state[PENDING_KEY] = {"question": suggest.get("asked") or "", "skip_near": True}


def _queue_fresh(question: str) -> None:
    st.session_state.pop(FROM_CACHE_KEY, None)
    st.session_state[PENDING_KEY] = {"question": question, "fresh": True}


def _day(value: Any) -> str:
    """"8 Dec 2026" from an ISO time."""
    return ui.fmt_time(value).split(",")[0]


def _cache_actions(store: Any, view: RunView, tier: str) -> None:
    """For a cached answer: when it was answered, Ask again fresh and, on
    the Claude tier for a free-tier answer, Re-answer with Claude."""
    source_id = view.cached_from or (view.run_id if st.session_state.get(FROM_CACHE_KEY) == view.run_id else None)
    if not source_id:
        return
    source = store.get_run(source_id) or {}
    st.caption(f"Answered earlier on {_day(source.get('finished_at') or source.get('started_at'))} · from cache")
    entry = answer_cache.entry_for_run(store, source_id) or {}
    claude = tier == "claude" and entry.get("model_tier") == "free"
    cols = st.columns(2 if claude else 1)
    with cols[0]:
        st.button(FRESH_LABEL, key=FRESH_KEY, on_click=_queue_fresh, args=(view.question,),
                  icon=":material/refresh:", width="stretch" if claude else "content")
    if claude:
        with cols[1]:
            st.button(CLAUDE_LABEL, key=CLAUDE_KEY, on_click=_queue_fresh, args=(view.question,),
                      icon=":material/auto_awesome:", width="stretch")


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


def _run_with_rail(question: str, draft_model: Any, verify_model: Any, scholar: Any, *,
                   tier: str | None = None, fresh: bool = False) -> str | None:
    """Run the real pipeline, showing only the rail with status words.

    The run is recorded exactly as runs.start_run records it (same
    generator, same store); only the progress display differs. A failure
    is already written to the run row, so it is logged, not shown here:
    the result block states it in plain words. Only a failure before the
    run row exists is shown here. An exact cache hit ends with one final
    event and no rail step.
    """
    from qa_agent.graph import iter_pipeline

    res = runs.resources()
    store = runs._WatchedStore(res.store)
    states: dict[str, str] = {"plan": "active"}
    slot = st.empty()
    slot.html(ui.pipeline_rail(states, mode="read", render=False))
    folded: dict = {"question": question}
    events = iter_pipeline(
        question, draft_model, scholar, store, res.index, res.prompt_store,
        verify_model=verify_model, origin="manual", flow="ask", fresh=fresh, model_tier=tier,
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
        if store.run_id is None:
            st.error("The question could not be started. Please try again.", icon=":material/error:")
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
    st.session_state.pop(FROM_CACHE_KEY, None)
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

    if _guardrail_notice(view):
        if owner:
            runs.page_link("observe", view.run_id, label=WORKBENCH_LABEL)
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
    notice = (view.final_check or {}).get("advice_notice")
    if outcome in _ANSWERED and notice:
        st.caption(str(notice))
    if guardrails.has_redactions(view.question):
        st.caption(REDACTED_NOTE)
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


def _guardrail_notice(view: RunView) -> bool:
    """A run a guardrail refused: the notice alone (runs.guardrail_notice,
    shared with the Learn page), nothing of the machinery below. True when
    shown."""
    return runs.guardrail_notice(view)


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
