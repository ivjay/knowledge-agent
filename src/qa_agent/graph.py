"""LangGraph pipeline: plan -> retrieve -> draft -> verify -> final_check.

Two flows share the graph builder: "ask" (above, the question-answering
pipeline) and "learn" (plan -> retrieve -> explain -> verify, nodes.explain's
explain_step_node drafts the explanation; the run ends "verified",
"failed_verification" or "abstained" with origin "learn").

Every node execution is recorded as one run_steps row while the run is in
progress (StepRecorder wraps each node inside build_graph): timing, the
model used, status ok/error and a compact JSON of the node's output
(compact_update: passage texts stripped, ids kept). Pages rebuild a run
from those rows with evidence.runview.load_run.

The graph state flows through each node. Each node reads from and writes
to the shared state dict. The draft model (the writer) only drafts or
explains; the plan, every verify check and the final check run on the
verify model (the cheaper check model). After verify the graph branches:
verify prunes a failing draft itself when enough verified claims remain
(the attempt then passes, so no rewrite); a failed verification goes back
to draft once (the single rewrite the plan allows), then on to
final_check, which checks the whole answer (contradictions, coverage of the
plan's concepts, relevance, every sentence cited) and skips a run that
abstained or failed verification. A run that passes ends "answered" with
the answer stored on the runs row (runs.answer, runs.answer_passage_ids); a
failed final check abstains.

Every run is wrapped in models.track_run_cost: each step records the
Claude spend of its own calls as output["cost_usd"] and finish_run stores
the run's total as runs.cost_usd.

Three ways to run it:

- ``iter_pipeline(...)`` is a generator that yields one
  ``("node", node_name, update_dict, elapsed_s)`` event per completed node
  (``draft`` and ``verify`` appear twice when the rewrite happens) and
  finally ``("final", state, run_status)``. Pages stream it.
- ``run_pipeline(...)`` consumes iter_pipeline and returns the final state.
- ``StepRunner`` pauses before every node (LangGraph checkpointer +
  interrupt_before) so the Test page can step, inspect, edit and stop.

Every path records the run's end exactly once with ``store.finish_run``:
a normal finish, a kill-switch halt, an exception (``failed`` /
``failed_model_unavailable``), a consumer that stops reading the generator
(``failed``, "interrupted: run abandoned after <node>") or
``StepRunner.stop()``.

iter_pipeline reads and writes the answer cache (evidence.answer_cache) for
live ask runs that are not evals: an exact hit of an earlier question is
served as a new run (runs.cached_from, cost 0, no model or source call),
and a finished run is offered to answer_cache.maybe_store.

Guardrails (qa_agent.guardrails):

- pre-model: iter_pipeline (and StepRunner) screen the question first
  (guardrails.screen_question). Personal data is redacted before the run
  row, Langfuse or any model sees it; an empty, crisis, over-long or
  non-English question ends at once as "abstained" with a
  "Refused before any model call [<kind>]: <message>" reason, cost 0, no
  graph, model or source, nothing cached (before the kill switch and the
  answer cache);
- safety: the plan's safety field (plan prompt v4) may refuse; the plan
  node then sets abstain and route_after_plan ends the run before
  retrieval ("Refused by the safety check [<category>]: ...");
- output: after a passed final check, guardrails.apply_output_checks
  strips URLs that are not a cited passage's, abstains on secret-like text
  or prompt leakage ("Output check failed [<kind>]: ...") and records the
  health / legal / financial notice as final_check["advice_notice"].

No guardrail refusal is ever stored in the answer cache.

LangGraph silently drops any key a node returns that is not declared in
PipelineState, so every state key the nodes use is declared there.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Literal, TypedDict

from langfuse import get_client, observe, propagate_attributes
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from qa_agent import guardrails
from qa_agent.config import get_settings
from qa_agent.evidence import answer_cache
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import TIER_1, TIER_2
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import BaseModel, ModelUnavailableError, RunCost, track_run_cost
from qa_agent.nodes.draft import draft_node
from qa_agent.nodes.explain import explain_step_node
from qa_agent.nodes.final_check import final_check_node
from qa_agent.nodes.plan import plan_node
from qa_agent.nodes.retrieve import retrieve_node
from qa_agent.nodes.verify import verify_node
from qa_agent.prompts import PromptStore

logger = logging.getLogger(__name__)

KILL_SWITCH_REASON = "Kill switch is on"
STOPPED_REASON = "stopped in step mode"
# Reason prefix of a run whose consumer stopped reading the stream (the run
# is finished "failed"; the reason ends with " after <last finished node>").
ABANDONED_REASON = "interrupted: run abandoned"

NODE_ORDER = ("plan", "retrieve", "draft", "verify", "final_check")
LEARN_NODE_ORDER = ("plan", "retrieve", "explain", "verify")
FLOWS = ("ask", "learn")
NODE_ORDERS = {"ask": NODE_ORDER, "learn": LEARN_NODE_ORDER}
# State keys iter_pipeline's extra_state may not set (the run's identity).
_RESERVED_STATE_KEYS = frozenset({"question", "run_id", "mode"})
# Characters of a claim span kept in a step record.
_SPAN_MAX_CHARS = 300

# Final statuses a run can end with (runs.status). The ask flow produces the
# first six; "verified" is the Learn-mode outcome (nodes.explain): the
# explanation passed the claim check. Rows written before the answer-only
# pipeline may still say awaiting_approval / not_publishable / approved
# (evidence.runview.STATUS_ALIASES shows them as answered); no run ends
# with those any more.
FINAL_STATUSES = (
    "answered",
    "abstained",
    "failed_verification",
    "failed",
    "failed_model_unavailable",
    "halted",
    "verified",
)

# Statuses set outside the graph (an operator halted or failed the run while
# it ran) that the final status mapping never overwrites.
PROTECTED_STATUSES = frozenset({"halted", "failed", "failed_model_unavailable"})

# Passages from these tiers count as evidence a rewrite could lean on.
_EVIDENCE_TIERS = (TIER_1, TIER_2)

# How many characters of an exception message are kept as the run's reason.
_REASON_MAX_CHARS = 500

PipelineEvent = tuple  # ("node", name, update, elapsed_s) | ("final", state, status)


class PipelineState(TypedDict, total=False):
    """State shared across all pipeline nodes (every key optional)."""
    # Run identity
    question: str
    run_id: str
    mode: str
    # Plan / retrieve
    plan: dict
    search_terms: list[str]
    passages: list[dict]
    tool_errors: list[dict]
    retrieval_stats: dict
    # Draft
    draft: str
    cited_passage_ids: list[str]
    rewrite_count: int
    # Verify
    claims: list[dict]
    faithfulness: float
    relevance_score: float
    verification_passed: bool
    verification_feedback: list[dict]
    verification_summary: str
    verification_checks: dict
    verified_text: str
    abstain: bool
    abstain_reason: str
    # Learn flow (explain step)
    topic: str
    level: int
    humour_level: int
    profile_id: str
    explanation: str
    study_path: list[dict]
    aside: str | None
    humour: int
    # Final check
    final_check: dict
    answer: str
    answer_passage_ids: list[str]
    # Guardrails: {"redactions": {...}} and, on a pre-model refusal,
    # stage / kind / message (guardrails.Screened.record)
    guardrail: dict


# --- controls -------------------------------------------------------------------


def _control(store: Any, key: str) -> str | None:
    """A store control value, or None when the store has none (or no controls)."""
    get_control = getattr(store, "get_control", None)
    if not callable(get_control):
        return None
    try:
        value = get_control(key)
    except Exception as exc:  # noqa: BLE001 - a broken controls table must not block a run
        logger.warning("Could not read control %r: %s", key, exc)
        return None
    return None if value is None else str(value)


def kill_switch_on(store: Any) -> bool:
    """True when the store control kill_switch is "1" OR the env KILL_SWITCH is on."""
    if _control(store, "kill_switch") == "1":
        return True
    return bool(get_settings().control.kill_switch)


# --- step records -----------------------------------------------------------------


def model_name(model: Any) -> str | None:
    """The model actually used: last_model_used (fallback chains) or name()."""
    if model is None:
        return None
    used = getattr(model, "last_model_used", None)
    if used:
        return str(used)
    try:
        return str(model.name())
    except Exception:  # noqa: BLE001 - a name is informative only
        return None


def _strip_passage_texts(value: Any) -> Any:
    """Drop "text" from every dict that also has an "id" (a passage), recursively."""
    if isinstance(value, dict):
        has_id = "id" in value
        return {k: _strip_passage_texts(v) for k, v in value.items() if not (has_id and k == "text")}
    if isinstance(value, (list, tuple)):
        return [_strip_passage_texts(v) for v in value]
    return value


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _claim_records(claims: Any) -> list[dict]:
    """Claims with every field kept, spans cut to _SPAN_MAX_CHARS."""
    out: list[dict] = []
    for claim in claims or []:
        if not isinstance(claim, dict):
            continue
        record = dict(claim)
        if isinstance(record.get("span"), str):
            record["span"] = record["span"][:_SPAN_MAX_CHARS]
        out.append(record)
    return out


def compact_update(
    node: str,
    update: dict,
    state: dict,
    store: Any = None,
    run_id: str | None = None,
) -> dict:
    """The run_steps output record of one node execution (JSON-safe).

    ``state`` is the state the node received, ``update`` what it returned.
    Passage texts never enter a record (only ids); drafts, explanations and
    answers do. StepRecorder adds cost_usd (the step's Claude spend).

    - plan: search_terms, plan, fallback (search_terms == [question])
    - retrieve: the retrieval record (retrieve_node's retrieval_stats) plus
      passage_ids (handed to the draft, in rank order) and tool_errors
    - draft: draft, cited_passage_ids, rewrite_count, feedback_applied,
      feedback (the {claim, reason} list acted on), outline_used,
      passage_count, chars
    - verify: claims (every field), faithfulness, relevance_score,
      verification_passed, verification_feedback, verification_summary,
      verification_checks, abstain, abstain_reason, claim_count,
      supported_count, verified_text; plus draft and cited_passage_ids
      when verify answered with the verified claims only (the pruned
      answer the final check then gets)
    - final_check: final_check (the node's record, recheck claims with
      spans cut), answer, answer_passage_ids, abstain, abstain_reason,
      chars
    - explain: explanation, cited_passage_ids, study_path, aside, humour,
      level, topic, passage_count, chars
    """
    update = dict(update or {})
    state = state or {}
    if node == "plan":
        terms = list(update.get("search_terms") or [])
        out: dict = {
            "search_terms": terms,
            "plan": update.get("plan") or {},
            "fallback": terms == [state.get("question")],
        }
    elif node == "retrieve":
        out = dict(update.get("retrieval_stats") or {})
        out["passage_ids"] = [p.get("id") for p in update.get("passages") or [] if isinstance(p, dict)]
        out["tool_errors"] = list(update.get("tool_errors") or [])
    elif node == "draft":
        before = int(state.get("rewrite_count") or 0)
        after = int(update.get("rewrite_count") or before)
        applied = after > before
        draft = update.get("draft") or ""
        out = {
            "draft": draft,
            "cited_passage_ids": list(update.get("cited_passage_ids") or []),
            "rewrite_count": after,
            "feedback_applied": applied,
            "feedback": list(state.get("verification_feedback") or []) if applied else [],
            "outline_used": bool((state.get("plan") or {}).get("concepts")),
            "passage_count": len(state.get("passages") or []),
            "chars": len(draft),
        }
    elif node == "verify":
        claims = _claim_records(update.get("claims"))
        out = {
            "claims": claims,
            "faithfulness": update.get("faithfulness"),
            "relevance_score": update.get("relevance_score"),
            "verification_passed": bool(update.get("verification_passed")),
            "verification_feedback": list(update.get("verification_feedback") or []),
            "verification_summary": update.get("verification_summary") or "",
            "verification_checks": dict(update.get("verification_checks") or {}),
            "abstain": bool(update.get("abstain")),
            "abstain_reason": update.get("abstain_reason") or "",
            "claim_count": len(claims),
            "supported_count": sum(1 for c in claims if c.get("verdict") == "supported"),
            "verified_text": update.get("verified_text") or "",
        }
        if "draft" in update:
            out["draft"] = update.get("draft") or ""
            out["cited_passage_ids"] = list(update.get("cited_passage_ids") or [])
    elif node == "final_check":
        check = dict(update.get("final_check") or {})
        recheck = check.get("recheck")
        if isinstance(recheck, dict) and "claims" in recheck:
            check["recheck"] = dict(recheck, claims=_claim_records(recheck.get("claims")))
        answer = update.get("answer") or ""
        out = {
            "final_check": check,
            "answer": answer,
            "answer_passage_ids": list(update.get("answer_passage_ids") or []),
            "abstain": bool(update.get("abstain", state.get("abstain"))),
            "abstain_reason": update.get("abstain_reason", state.get("abstain_reason")) or "",
            "chars": len(answer),
        }
    elif node == "explain":
        explanation = update.get("explanation") or ""
        out = {
            "explanation": explanation,
            "cited_passage_ids": list(update.get("cited_passage_ids") or []),
            "study_path": list(update.get("study_path") or []),
            "aside": update.get("aside"),
            "humour": update.get("humour"),
            "level": update.get("level"),
            "topic": update.get("topic") or "",
            "passage_count": len(state.get("passages") or []),
            "chars": len(explanation),
        }
    else:
        out = {k: v for k, v in update.items() if k != "passages"}
    return _json_safe(_strip_passage_texts(out))


class StepRecorder:
    """Times every node and writes one run_steps row per execution.

    build_graph(recorder=...) wraps each node with ``wrap``; the row is
    written as the node finishes (status "error" with the message when it
    raises, the exception is re-raised). A failed write is logged and never
    stops the run.

    Attributes: seq (last sequence number written, 1-based), counts
    ({node: executions so far}, so attempt 2 is the rewrite), last
    ((node, attempt, elapsed_s) of the latest execution, None before any).

    Each node runs inside its own models.track_run_cost scope (nested in the
    run's, so the run total still adds up); the step's Claude spend is
    written as output["cost_usd"].
    """

    def __init__(self, store: Any, run_id: str, draft_model: Any = None, verify_model: Any = None) -> None:
        self.store = store
        self.run_id = run_id
        self.draft_model = draft_model
        self.verify_model = verify_model
        self.seq = 0
        self.counts: dict[str, int] = {}
        self.last: tuple[str, int, float] | None = None

    def model_for(self, node: str) -> str | None:
        if node in ("plan", "verify", "final_check"):
            return model_name(self.verify_model)
        if node in ("draft", "explain"):
            return model_name(self.draft_model)
        return None

    def wrap(self, name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        def recorded(state: dict) -> dict:
            self.seq += 1
            seq = self.seq
            attempt = self.counts[name] = self.counts.get(name, 0) + 1
            started_at = _now_iso()
            t0 = time.perf_counter()
            with track_run_cost() as step_cost:
                try:
                    update = fn(state)
                except BaseException as exc:
                    elapsed = time.perf_counter() - t0
                    self.last = (name, attempt, elapsed)
                    self._write(seq, name, attempt, started_at, elapsed,
                                {"cost_usd": _usd(step_cost.usd)}, status="error",
                                error=(str(exc) or type(exc).__name__)[:_REASON_MAX_CHARS])
                    raise
            elapsed = time.perf_counter() - t0
            self.last = (name, attempt, elapsed)
            try:
                output = compact_update(name, update or {}, dict(state or {}), self.store, self.run_id)
            except Exception as exc:  # noqa: BLE001 - never break a run over its record
                logger.warning("Step record of %s failed: %s", name, exc)
                output = {"record_error": str(exc)[:_REASON_MAX_CHARS]}
            output["cost_usd"] = _usd(step_cost.usd)
            model = self.model_for(name)
            if name == "final_check" and ((update or {}).get("final_check") or {}).get("skipped"):
                model = None  # a skipped final check called no model
            self._write(seq, name, attempt, started_at, elapsed, output, model=model)
            return update
        recorded.__name__ = f"recorded_{name}"
        return recorded

    def _write(self, seq: int, node: str, attempt: int, started_at: str, elapsed: float,
               output: dict, status: str = "ok", error: str | None = None, *,
               model: Any = ...) -> None:
        add = getattr(self.store, "add_run_step", None)
        if not callable(add):
            return
        try:
            add(self.run_id, seq=seq, node=node, attempt=attempt, started_at=started_at,
                finished_at=_now_iso(), elapsed_s=elapsed, output=output,
                model=self.model_for(node) if model is ... else model, status=status, error=error)
        except Exception as exc:  # noqa: BLE001 - the record is best effort
            logger.warning("Could not record step %s of run %s: %s", node, self.run_id, exc)


# --- graph ------------------------------------------------------------------------


def route_after_plan(state: dict) -> Literal["retrieve", "end"]:
    """After plan: a question the plan's safety field refused ends the run
    (no retrieval, no draft); everything else goes on to retrieve."""
    if state.get("abstain") and guardrails.safety_refused(state.get("plan")):
        return "end"
    return "retrieve"


def route_after_verify(state: dict) -> Literal["draft", "final_check"]:
    """Decide where the graph goes after verify.

    - verification passed -> final_check; this includes a first attempt
      that verify pruned (prune first: verification_checks["pruned"]), so
      a prunable draft is never rewritten
    - first failure that pruning could not save, with feedback to act on
      and at least one tier-1 or tier-2 passage in the run -> draft (the
      single rewrite)
    - otherwise -> final_check, which skips a failed run
    """
    if state.get("verification_passed"):
        return "final_check"
    rewrite_count = state.get("rewrite_count") or 0
    feedback = state.get("verification_feedback") or []
    has_evidence = any(
        p.get("tier") in _EVIDENCE_TIERS for p in (state.get("passages") or [])
    )
    if rewrite_count < 1 and feedback and has_evidence:
        return "draft"
    return "final_check"


def build_graph(
    draft_model: BaseModel,
    verify_model: BaseModel,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
    prompt_store: PromptStore,
    checkpointer: Any = None,
    interrupt_before: list[str] | tuple[str, ...] | None = None,
    *,
    recorder: StepRecorder | None = None,
    flow: str = "ask",
) -> Any:
    """Build and compile the LangGraph pipeline.

    flow "ask" wires: plan -> retrieve -> draft -> verify -> (draft once |
    final_check) -> END. flow "learn" wires: plan -> retrieve -> explain ->
    verify. ``draft_model`` (the writer) runs draft and explain only;
    ``verify_model`` (the check model) runs plan, verify and final_check.
    A checkpointer plus interrupt_before=NODE_ORDER gives step mode. With a
    recorder every node execution is written to run_steps.
    """
    if flow not in FLOWS:
        raise ValueError(f"flow must be one of {FLOWS}, got {flow!r}")

    def _add(graph: StateGraph, name: str, fn: Callable[[dict], dict]) -> None:
        graph.add_node(name, recorder.wrap(name, fn) if recorder is not None else fn)

    def _plan(state: PipelineState) -> dict:
        return plan_node(state, verify_model, prompt_store)

    def _retrieve(state: PipelineState) -> dict:
        return retrieve_node(state, scholar, store, index)

    def _draft(state: PipelineState) -> dict:
        return draft_node(state, draft_model, prompt_store)

    def _verify(state: PipelineState) -> dict:
        return verify_node(state, verify_model, store, prompt_store)

    def _final_check(state: PipelineState) -> dict:
        # The output checks run on a passed final check, in the same step.
        update = final_check_node(state, verify_model, store, prompt_store)
        return guardrails.apply_output_checks(dict(state), update, store)

    def _explain(state: PipelineState) -> dict:
        return explain_step_node(state, draft_model, store, prompt_store)

    graph = StateGraph(PipelineState)

    if flow == "learn":
        for name, fn in (("plan", _plan), ("retrieve", _retrieve), ("explain", _explain),
                         ("verify", _verify)):
            _add(graph, name, fn)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", route_after_plan, {"retrieve": "retrieve", "end": END})
        graph.add_edge("retrieve", "explain")
        graph.add_edge("explain", "verify")
        graph.add_edge("verify", END)
        return graph.compile(
            checkpointer=checkpointer,
            interrupt_before=list(interrupt_before) if interrupt_before else None,
        )

    for name, fn in (("plan", _plan), ("retrieve", _retrieve), ("draft", _draft),
                     ("verify", _verify), ("final_check", _final_check)):
        _add(graph, name, fn)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan, {"retrieve": "retrieve", "end": END})
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "verify")
    graph.add_conditional_edges(
        "verify", route_after_verify, {"draft": "draft", "final_check": "final_check"}
    )
    graph.add_edge("final_check", END)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=list(interrupt_before) if interrupt_before else None,
    )


def _final_status(result: dict) -> tuple[str, str | None]:
    """Map the graph's final state to a run status and its reason.

    abstain -> abstained (a failed final check abstains too: "Final answer
    check failed: ..."); a passed final check -> answered (the reason says
    what pruning removed, None otherwise); anything else ->
    failed_verification. A status other than answered always carries a
    non-empty reason (_non_answer_reason).
    """
    if result.get("abstain"):
        return "abstained", _non_answer_reason(result, "abstained")
    check = result.get("final_check") or {}
    if check.get("passed"):
        return "answered", check.get("reason") or None
    return "failed_verification", _non_answer_reason(result, "failed_verification")


def _final_status_learn(result: dict) -> tuple[str, str | None]:
    """Learn flow: verified (the explanation passed the claim check),
    abstained or failed_verification (both with a non-empty reason)."""
    if result.get("verification_passed"):
        return "verified", None
    if result.get("abstain"):
        return "abstained", _non_answer_reason(result, "abstained")
    return "failed_verification", _non_answer_reason(result, "failed_verification")


# Last resort when no node left a reason (runs.status_reason must not be empty).
NO_REASON_ABSTAINED = "Abstained: the pipeline gave no reason"
NO_REASON_FAILED_VERIFICATION = "Verification did not pass: the pipeline gave no reason"
_FINAL_CHECK_FAILED = "Final answer check failed"


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _non_answer_reason(result: dict, status: str) -> str:
    """The reason an abstained / failed_verification run records, never empty.

    For an abstention: abstain_reason; else the failed final check's reason
    ("Final answer check failed: ..."); else the verification summary.
    For a failed verification the summary comes first. A generic sentence
    is the last resort.
    """
    check = result.get("final_check") or {}
    check_reason = _text(check.get("reason")) if isinstance(check, dict) else ""
    if check_reason and (check.get("skipped") or check_reason == "skipped" or check.get("passed")):
        check_reason = ""
    if check_reason and not check_reason.startswith(_FINAL_CHECK_FAILED):
        check_reason = f"{_FINAL_CHECK_FAILED}: {check_reason}"
    summary = _text(result.get("verification_summary"))
    if status == "abstained":
        candidates = (_text(result.get("abstain_reason")), check_reason, summary, NO_REASON_ABSTAINED)
    else:
        candidates = (summary, check_reason, _text(result.get("abstain_reason")),
                      NO_REASON_FAILED_VERIFICATION)
    return next(c for c in candidates if c)


def _graph_complete(state: dict, flow: str) -> bool:
    """True when the flow's last node already ran (a safety refusal ends
    the run after plan)."""
    if state.get("abstain") and guardrails.safety_refused(state.get("plan")):
        return True
    if flow == "learn":
        return "explanation" in state and "verification_passed" in state
    return "final_check" in state


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mode_for(scholar: Any, mode: str | None) -> str:
    return mode or getattr(scholar, "mode", None) or "live"


def _resolve_prompt_store(prompt_store: Any, prompt_overrides: dict | None) -> Any:
    """The prompt store, or a view with the overrides applied."""
    if not prompt_overrides:
        return prompt_store
    with_overrides = getattr(prompt_store, "with_overrides", None)
    if not callable(with_overrides):
        logger.warning("Prompt store has no with_overrides; ignoring %s", prompt_overrides)
        return prompt_store
    return with_overrides(prompt_overrides)


def _prompt_versions(prompt_store: Any, prompt_overrides: dict | None) -> dict[str, int]:
    """{prompt name: version} the run used."""
    active_versions = getattr(prompt_store, "active_versions", None)
    if callable(active_versions):
        versions = dict(active_versions())
    else:
        versions = {}
        for name in prompt_store.list_names():
            prompt = prompt_store.get_active(name)
            if prompt is not None:
                versions[name] = prompt.version
    for name, version in (prompt_overrides or {}).items():
        try:
            versions[name] = int(version)
        except (TypeError, ValueError):
            versions[name] = version
    return versions


def _trace_id(langfuse: Any) -> str | None:
    try:
        return langfuse.get_current_trace_id()
    except Exception:  # noqa: BLE001 - tracing is best effort
        return None


def _tool_error_count(state: dict) -> int:
    return len(state.get("tool_errors") or [])


def _usd(value: float | None) -> float:
    return round(float(value or 0.0), 6)


def _halted_state(question: str, run_id: str, mode: str, reason: str) -> dict:
    return {
        "question": question,
        "run_id": run_id,
        "mode": mode,
        "abstain": True,
        "abstain_reason": reason,
    }


class _RunRecorder:
    """Calls store.finish_run exactly once per run, whatever path ends it."""

    def __init__(self, store: Any, run_id: str, prompt_versions: dict, flow: str = "ask",
                 started: float | None = None, cost: RunCost | None = None) -> None:
        self.store = store
        self.run_id = run_id
        self.prompt_versions = prompt_versions
        self.flow = flow
        # The run's Claude spend (models.track_run_cost), stored as cost_usd.
        self.cost = cost if cost is not None else RunCost()
        # perf_counter() taken before create_run, so duration_s covers the
        # same span as runs.started_at -> finished_at (and time to draft).
        self.started = time.perf_counter() if started is None else started
        self.draft_at: str | None = None
        self.status: str | None = None
        self.reason: str | None = None

    @property
    def finished(self) -> bool:
        return self.status is not None

    def saw_node(self, node: str) -> None:
        # The first draft (Learn: the explanation) is the one "time to
        # draft" measures.
        if node in ("draft", "explain") and self.draft_at is None:
            self.draft_at = _now_iso()

    def finish(self, status: str, reason: str | None, state: dict, trace_id: str | None = None) -> None:
        if self.finished:
            return
        self.status, self.reason = status, reason
        answered = status == "answered"
        self.store.finish_run(
            self.run_id,
            status,
            reason=reason,
            duration_s=time.perf_counter() - self.started,
            tool_error_count=_tool_error_count(state),
            trace_id=trace_id,
            prompt_versions=self.prompt_versions,
            draft_at=self.draft_at,
            answer=(state.get("answer") or None) if answered else None,
            answer_passage_ids=list(state.get("answer_passage_ids") or []) if answered else None,
            cost_usd=_usd(self.cost.usd),
        )

    def finish_final(self, state: dict, trace_id: str | None = None) -> tuple[str, str | None]:
        """Map the final state to a status, keep a protected status set mid-run."""
        status, reason = (_final_status_learn if self.flow == "learn" else _final_status)(state)
        current = self.store.get_run(self.run_id) or {}
        if current.get("status") in PROTECTED_STATUSES:
            # Halted or failed while the graph ran (an operator stopped it):
            # this mapping leaves that status alone.
            status = current["status"]
            reason = current.get("status_reason") or f"Run {status} while the graph ran"
            logger.warning("Run %s already %s; keeping that status", self.run_id, status)
        self.finish(status, reason, state, trace_id)
        return status, reason

    def fail(self, exc: BaseException, state: dict, trace_id: str | None = None) -> str:
        status = "failed_model_unavailable" if isinstance(exc, ModelUnavailableError) else "failed"
        # An exception with an empty message still leaves a reason: its type.
        reason = (str(exc).strip() or type(exc).__name__)[:_REASON_MAX_CHARS]
        logger.error("Run %s %s: %s", self.run_id, status, reason)
        self.finish(status, reason, state, trace_id)
        return status


def _flush_soon(langfuse: Any) -> None:
    """Send the buffered trace from a background thread, so the caller gets
    its answer without waiting for the upload. The SDK also flushes at exit."""

    def send() -> None:
        try:
            langfuse.flush()
        except Exception as exc:  # noqa: BLE001 - tracing never fails a run
            logger.warning("Langfuse flush failed: %s", exc)

    threading.Thread(target=send, name="langfuse-flush", daemon=True).start()


def _span_output(langfuse: Any, state: dict, status: str, reason: str | None,
                 cost_usd: float | None = None) -> None:
    check = state.get("final_check") or {}
    langfuse.update_current_span(
        output={
            "status": status,
            "reason": reason,
            "faithfulness": state.get("faithfulness"),
            "verification_passed": state.get("verification_passed", False),
            "verification_summary": state.get("verification_summary", ""),
            "answer": state.get("answer", ""),
            "final_check_passed": check.get("passed"),
            "completeness": check.get("completeness"),
            "rewrite_count": state.get("rewrite_count", 0) or 0,
            "tool_error_count": _tool_error_count(state),
            "cost_usd": cost_usd,
        },
    )
    if state.get("faithfulness") is not None:
        langfuse.score_current_trace(
            name="faithfulness",
            value=state["faithfulness"],
            data_type="NUMERIC",
        )
    _flush_soon(langfuse)


def _cache_applies(flow: str, origin: str, mode: str) -> bool:
    """The answer cache serves and stores live ask runs that are not evals."""
    return (flow == "ask" and (origin or "manual") not in answer_cache.EXCLUDED_ORIGINS
            and mode == answer_cache.LIVE_MODE)


def _exact_cache_entry(store: Any, question: str, flow: str, origin: str, mode: str,
                       fresh: bool) -> dict | None:
    """The exact answer-cache entry this run is served from, None when it computes."""
    if fresh or not _cache_applies(flow, origin, mode):
        return None
    result = answer_cache.lookup(store, question, embed=False)
    return result.entry if result.kind == "exact" else None


def _served_state(store: Any, run_id: str, entry: dict, state: dict) -> tuple[dict, str, str | None]:
    """(final state, status, reason) of a run served from the cache entry."""
    served = answer_cache.serve(store, run_id, entry, finish=False)
    status = served["status"]
    abstained = status != "answered"
    out = dict(state)
    out.update({
        "answer": served["answer"],
        "answer_passage_ids": list(served["answer_passage_ids"]),
        "abstain": abstained,
        "abstain_reason": (served["reason"] or "") if abstained else "",
        "cached_from": served["source_run_id"],
        "cache_hit": {"question": entry.get("question"), "run_id": entry.get("run_id"), "similarity": 1.0,
                      "created_at": entry.get("created_at"), "model_tier": entry.get("model_tier")},
    })
    return out, status, served["reason"]


@observe(name="qa-pipeline", capture_input=False, capture_output=False)
def iter_pipeline(
    question: str,
    draft_model: BaseModel,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
    prompt_store: PromptStore,
    verify_model: BaseModel | None = None,
    mode: str | None = None,
    origin: str = "manual",
    dataset_version: str | None = None,
    eval_run_id: str | None = None,
    prompt_overrides: dict | None = None,
    *,
    flow: str = "ask",
    extra_state: dict | None = None,
    fresh: bool = False,
    model_tier: str | None = None,
) -> Iterator[PipelineEvent]:
    """Run the pipeline for a question, yielding an event per completed node.

    Events: ``("node", node_name, update_dict, elapsed_s)`` for each node as
    it finishes (draft and verify twice when the rewrite happens), then
    ``("final", state, run_status)`` exactly once. The final state is the
    fold of every update over {"question", "run_id", "mode"}.

    mode is recorded on the run; it defaults to the scholar server's mode
    (live / record / replay) and to "live" when the server has none.
    origin, dataset_version and eval_run_id are recorded on the run so eval
    runs can be told apart from manual ones. prompt_overrides ({name:
    version}) are served to the nodes through prompt_store.with_overrides.

    flow "ask" (default) runs the answer pipeline; flow "learn" runs
    plan -> retrieve -> explain -> verify, records the run with origin
    "learn" (whatever origin says) and finishes it verified /
    failed_verification / abstained. extra_state adds keys to the initial
    state (Learn: topic, level, humour_level, profile_id); it cannot set
    question, run_id or mode.

    Every node execution is written to run_steps as it finishes (see
    StepRecorder); elapsed_s in a node event is that node's own time. The
    graph runs inside models.track_run_cost (set only while a node runs,
    never across a yield); the total is stored as runs.cost_usd.

    Guardrails come first (guardrails.screen_question): the question is
    redacted (emails, phones, card / ID numbers) before the run row is
    created, and an empty, crisis, over-long or non-English question is
    finished "abstained" with a "Refused before any model call [<kind>]:
    <message>" reason and a single final event whose state carries
    abstain, abstain_reason, answer "" and guardrail ({stage, kind,
    message, redactions}); no graph, model or source is touched, cost 0,
    nothing cached, and this happens before the kill switch so a crisis
    notice always shows.

    When the kill switch is on (store control "kill_switch" == "1" or env
    KILL_SWITCH) the run is created, finished as halted and a single final
    event with an abstaining state is yielded; no graph, model or source is
    touched.

    Answer cache (evidence.answer_cache), for a live ask run whose origin
    is not eval: unless fresh=True, an unexpired exact entry for the
    question (normalized) is served after the kill-switch check: the new
    run gets runs.cached_from = the source run, the source's status,
    reason, answer and answer_passage_ids, cost_usd 0, and a single final
    event is yielded whose state carries answer, answer_passage_ids,
    abstain, abstain_reason, cached_from and cache_hit ({question, run_id,
    similarity, created_at, model_tier}); no graph, model or source is
    touched. Near hits are not looked up here: a page calls
    answer_cache.lookup before it starts a run and offers the suggestion.
    A run that finishes normally is offered to answer_cache.maybe_store
    with model_tier ("claude" | "free"; None: judged from the model names).

    A ModelUnavailableError finishes the run failed_model_unavailable, any
    other exception finishes it failed with the error as reason; both are
    re-raised. A consumer that stops iterating early leaves the run failed
    ("interrupted: run abandoned after <node>") instead of pending; the
    steps of the nodes that finished stay.
    """
    if flow not in FLOWS:
        raise ValueError(f"flow must be one of {FLOWS}, got {flow!r}")
    if flow == "learn":
        origin = "learn"
    if verify_model is None:
        verify_model = draft_model
    mode = _mode_for(scholar, mode)
    ps = _resolve_prompt_store(prompt_store, prompt_overrides)
    versions = _prompt_versions(ps, prompt_overrides)

    # Guardrails first: from here on the question is the redacted one (the
    # run row, Langfuse, the models and the answer cache never see the
    # personal data it carried).
    screened = guardrails.screen_question(question)
    question = screened.question

    run_started = time.perf_counter()
    run_id = store.create_run(
        question, mode=mode, origin=origin, dataset_version=dataset_version, eval_run_id=eval_run_id
    )
    run_cost = RunCost()
    recorder = _RunRecorder(store, run_id, versions, flow=flow, started=run_started, cost=run_cost)
    steps = StepRecorder(store, run_id, draft_model, verify_model)
    langfuse = get_client()
    state: dict = {
        k: v for k, v in (extra_state or {}).items() if k not in _RESERVED_STATE_KEYS
    }
    state.update({"question": question, "run_id": run_id, "mode": mode})
    if screened.redactions:
        state["guardrail"] = screened.record()

    with propagate_attributes(
        tags=["qa-pipeline"] if flow == "ask" else ["qa-pipeline", "learn"],
        metadata={"run_id": run_id, "mode": mode, "origin": origin, "flow": flow,
                  "draft_model": draft_model.name()},
    ):
        langfuse.update_current_span(input={"question": question, "mode": mode})

        if screened.refusal is not None:
            refusal = screened.refusal
            logger.info("Run %s refused before any model call (%s)", run_id, refusal.kind)
            refused = _halted_state(question, run_id, mode, refusal.reason)
            refused.update(answer="", answer_passage_ids=[], guardrail=screened.record())
            recorder.finish("abstained", refusal.reason, refused, _trace_id(langfuse))
            langfuse.update_current_span(output={"status": "abstained", "reason": refusal.reason,
                                                 "guardrail": refusal.kind, "cost_usd": 0.0})
            _flush_soon(langfuse)
            yield ("final", refused, "abstained")
            return

        if kill_switch_on(store):
            logger.warning("Run %s halted: %s", run_id, KILL_SWITCH_REASON)
            halted = _halted_state(question, run_id, mode, KILL_SWITCH_REASON)
            recorder.finish("halted", KILL_SWITCH_REASON, halted, _trace_id(langfuse))
            langfuse.update_current_span(
                output={"status": "halted", "reason": KILL_SWITCH_REASON},
                level="WARNING",
                status_message=KILL_SWITCH_REASON,
            )
            _flush_soon(langfuse)
            yield ("final", halted, "halted")
            return

        entry = _exact_cache_entry(store, question, flow, origin, mode, fresh)
        if entry is not None:
            served, status, reason = _served_state(store, run_id, entry, state)
            recorder.finish(status, reason, served, _trace_id(langfuse))
            langfuse.update_current_span(output={"status": status, "reason": reason, "cost_usd": 0.0,
                                                 "cached_from": served["cached_from"]})
            _flush_soon(langfuse)
            yield ("final", served, status)
            return

        app = build_graph(draft_model, verify_model, scholar, store, index, ps,
                          recorder=steps, flow=flow)
        last_node: str | None = None
        try:
            stream = app.stream(dict(state), stream_mode="updates")
            t0 = time.perf_counter()
            while True:
                # The cost scope is entered only while the graph computes the
                # next chunk, so it never leaks into the consumer's context
                # while this generator is suspended at a yield.
                with track_run_cost(run_cost):
                    chunk = next(stream, None)
                if chunk is None:
                    break
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        continue
                    elapsed = time.perf_counter() - t0
                    if steps.last is not None and steps.last[0] == node:
                        elapsed = steps.last[2]
                    update = dict(update or {})
                    state.update(update)
                    recorder.saw_node(node)
                    last_node = node
                    yield ("node", node, update, elapsed)
                    t0 = time.perf_counter()
        except GeneratorExit:
            # The consumer stopped reading (a page was closed): never leave
            # the run pending.
            if not recorder.finished:
                if _graph_complete(state, flow):
                    # The last node already ran: the run is complete, only
                    # the final event went unread; record its real status.
                    recorder.finish_final(state, _trace_id(langfuse))
                else:
                    logger.warning("Run %s abandoned by its consumer", run_id)
                    reason = f"{ABANDONED_REASON} after {last_node}" if last_node else ABANDONED_REASON
                    recorder.finish("failed", reason, state, _trace_id(langfuse))
            raise
        except Exception as exc:
            status = recorder.fail(exc, state, _trace_id(langfuse))
            langfuse.update_current_span(
                output={"status": status, "error": recorder.reason},
                level="ERROR",
                status_message=recorder.reason,
            )
            _flush_soon(langfuse)
            raise

        status, reason = recorder.finish_final(state, _trace_id(langfuse))
        # A guardrail refusal (safety, output check) is never cached.
        if _cache_applies(flow, origin, mode) and not guardrails.is_guardrail_reason(reason):
            answer_cache.maybe_store(store, run_id, state=state, model_tier=model_tier,
                                     model_names=[model_name(draft_model), model_name(verify_model)])
        _span_output(langfuse, state, status, reason, _usd(run_cost.usd))

    yield ("final", state, status)


def run_pipeline(
    question: str,
    draft_model: BaseModel,
    scholar: ReplayableServer,
    store: EvidenceStore,
    index: EvidenceIndex,
    prompt_store: PromptStore,
    verify_model: BaseModel | None = None,
    mode: str | None = None,
    origin: str = "manual",
    dataset_version: str | None = None,
    eval_run_id: str | None = None,
    prompt_overrides: dict | None = None,
    *,
    flow: str = "ask",
    extra_state: dict | None = None,
    fresh: bool = False,
    model_tier: str | None = None,
) -> PipelineState:
    """Run the full pipeline for a question. Returns the final state.

    Implemented on iter_pipeline; see it for the mode, kill switch and
    failure behaviour (exceptions propagate after the run is recorded).
    """
    final: dict | None = None
    for event in iter_pipeline(
        question, draft_model, scholar, store, index, prompt_store,
        verify_model=verify_model, mode=mode, origin=origin,
        dataset_version=dataset_version, eval_run_id=eval_run_id,
        prompt_overrides=prompt_overrides, flow=flow, extra_state=extra_state,
        fresh=fresh, model_tier=model_tier,
    ):
        if event[0] == "final":
            final = event[1]
    if final is None:  # pragma: no cover - iter_pipeline always yields a final event
        raise RuntimeError("pipeline ended without a final event")
    return final  # type: ignore[return-value]


class StepRunner:
    """Step mode: the graph pauses before every node.

    Built on a LangGraph InMemorySaver checkpointer with interrupt_before
    every node and thread_id = run_id. Keep the runner object alive between
    steps (for Streamlit: in st.session_state), the checkpoints live in it.

    - start() -> name of the first node to run (None when the kill switch
      halted the run or a pre-model guardrail refused it: "abstained")
    - next() -> (node_name, update) after running exactly one node; None
      when the run is already complete
    - next_node() -> the node that would run next, None when finished
    - state() -> the current folded state
    - edit(values, as_node=None) -> change the state before the next node
    - stop() -> finish the run as halted ("stopped in step mode")

    The run's final status (same mapping as iter_pipeline) is recorded with
    store.finish_run when the last node completes; exceptions record failed
    / failed_model_unavailable and are re-raised. StepRunner records no
    run-level trace_id (there is no span across the steps). Every stepped
    node is written to run_steps like a streamed run (``recorder``). Each
    step runs inside track_run_cost(self.cost), whatever thread calls it,
    so runs.cost_usd adds up the whole run.

    Editing "draft" after verify (before final_check) makes the final check
    run the claim checks again on the edited answer.
    """

    def __init__(
        self,
        question: str,
        draft_model: BaseModel,
        scholar: ReplayableServer,
        store: EvidenceStore,
        index: EvidenceIndex,
        prompt_store: PromptStore,
        verify_model: BaseModel | None = None,
        mode: str | None = None,
        origin: str = "manual",
        dataset_version: str | None = None,
        eval_run_id: str | None = None,
        prompt_overrides: dict | None = None,
    ) -> None:
        # Guardrails as in iter_pipeline: the run row gets the redacted
        # question; a refusal finishes the run in start().
        self.screened = guardrails.screen_question(question)
        question = self.screened.question
        self.question = question
        self.mode = mode or "step"
        self.store = store
        self.prompt_store = _resolve_prompt_store(prompt_store, prompt_overrides)
        self.prompt_versions = _prompt_versions(self.prompt_store, prompt_overrides)
        run_started = time.perf_counter()
        self.run_id = store.create_run(
            question, mode=self.mode, origin=origin,
            dataset_version=dataset_version, eval_run_id=eval_run_id,
        )
        self.config = {"configurable": {"thread_id": self.run_id}}
        self.cost = RunCost()
        self.recorder = StepRecorder(store, self.run_id, draft_model, verify_model or draft_model)
        self.app = build_graph(
            draft_model, verify_model or draft_model, scholar, store, index, self.prompt_store,
            checkpointer=InMemorySaver(), interrupt_before=list(NODE_ORDER),
            recorder=self.recorder,
        )
        self._recorder = _RunRecorder(store, self.run_id, self.prompt_versions, started=run_started,
                                      cost=self.cost)
        self._state: dict = {"question": question, "run_id": self.run_id, "mode": self.mode}
        self._started = False
        self.events: list[tuple[str, dict, float]] = []

    @property
    def status(self) -> str | None:
        """The recorded final status, None while the run is in progress."""
        return self._recorder.status

    def start(self) -> str | None:
        """Create the checkpoint; returns the first node's name, or None when halted."""
        if self._started:
            return self.next_node()
        self._started = True
        refusal = self.screened.refusal
        if refusal is not None:
            logger.info("Run %s refused before any model call (%s)", self.run_id, refusal.kind)
            refused = _halted_state(self.question, self.run_id, self.mode, refusal.reason)
            refused.update(answer="", answer_passage_ids=[], guardrail=self.screened.record())
            self._state.update(refused)
            self._recorder.finish("abstained", refusal.reason, self._state)
            return None
        if kill_switch_on(self.store):
            logger.warning("Run %s halted: %s", self.run_id, KILL_SWITCH_REASON)
            halted = _halted_state(self.question, self.run_id, self.mode, KILL_SWITCH_REASON)
            self._state.update(halted)
            self._recorder.finish("halted", KILL_SWITCH_REASON, self._state)
            return None
        with track_run_cost(self.cost):
            for _ in self.app.stream(dict(self._state), self.config, stream_mode="updates"):
                pass  # only the __interrupt__ before the first node
        return self.next_node()

    def next_node(self) -> str | None:
        if self._recorder.finished:
            return None
        snapshot = self.app.get_state(self.config)
        return snapshot.next[0] if snapshot.next else None

    def state(self) -> dict:
        if self._recorder.finished or not self._started:
            return dict(self._state)
        values = self.app.get_state(self.config).values or {}
        return dict(values) if values else dict(self._state)

    def next(self) -> tuple[str, dict] | None:
        """Run exactly one node. Returns (node_name, update), or None when done."""
        if self._recorder.finished:
            raise RuntimeError(f"run {self.run_id} already finished ({self._recorder.status})")
        if not self._started:
            self.start()
            if self._recorder.finished:
                return None
        if self.next_node() is None:
            return None
        t0 = time.perf_counter()
        try:
            result: tuple[str, dict] | None = None
            with track_run_cost(self.cost):
                for chunk in self.app.stream(None, self.config, stream_mode="updates"):
                    for node, update in chunk.items():
                        if node == "__interrupt__":
                            continue
                        result = (node, dict(update or {}))
        except Exception as exc:
            self._state = self.state()
            self._recorder.fail(exc, self._state)
            raise
        if result is None:  # pragma: no cover - a step always runs one node
            return None
        node, update = result
        self._recorder.saw_node(node)
        elapsed = time.perf_counter() - t0
        if self.recorder.last is not None and self.recorder.last[0] == node:
            elapsed = self.recorder.last[2]
        self.events.append((node, update, elapsed))
        self._state = self.state()
        if self.next_node() is None:
            self._recorder.finish_final(self._state)
        return node, update

    def edit(self, values: dict, as_node: str | None = None) -> None:
        """Change state keys before the next node runs (step mode editing)."""
        if self._recorder.finished:
            raise RuntimeError(f"run {self.run_id} already finished ({self._recorder.status})")
        if not self._started:
            self._state.update(values)
            return
        if as_node is None:
            as_node = self.events[-1][0] if self.events else START
        self.app.update_state(self.config, dict(values), as_node=as_node)
        self._state = self.state()

    def stop(self) -> None:
        """Finish the run as halted; a no-op once the run has finished."""
        if self._recorder.finished:
            return
        self._state = self.state()
        self._recorder.finish("halted", STOPPED_REASON, self._state)
