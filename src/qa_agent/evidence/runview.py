"""One run, reassembled: the loader every console page projects.

``load_run(store, run_id)`` joins the runs row, its run_steps (the per-node
process record written while the run was in progress, see
graph.StepRecorder), passages, claims and its answer review into a
``RunView``. A run recorded before step recording existed has no steps:
``is_legacy`` is True, passages / claims come from their tables and the
process parts (plan, retrieval, drafts, verification, final_check) are
None or empty.

Runs of the retired post pipeline keep their raw status
(awaiting_approval, not_publishable, approved); ``STATUS_ALIASES`` maps
them to "answered" for display (``view.effective_status``) and their
answer is the pruned draft verify kept, else the last draft.

A run served from the answer cache (evidence.answer_cache) has
``runs.cached_from`` set: its own row (status, answer, cost 0, review) is
kept, and its steps, passages and claims are read from that source run, so
it renders fully; ``view.cached_from`` names the source run.

``reason_category(view)`` names why a run gave no answer (Analyze and
Monitor); ``status_group(status, origin)`` maps a status to the closed
vocabulary's groups.

Nothing here calls a model, a source or Streamlit.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from qa_agent.evidence.store import ANSWERED_STATUSES, EvidenceStore  # noqa: F401 - re-exported

# A pending run older than this is shown as "interrupted" (never written back).
INTERRUPTED_AFTER_S = 3600

# Origins of the ask flow (pages filter Learn runs out with these).
ASK_ORIGINS = ("manual", "eval", "x_mention")
LEARN_ORIGIN = "learn"

# Statuses of the retired post pipeline, shown as the status they mean now.
# The raw value stays in runs.status (old rows are never rewritten).
STATUS_ALIASES: dict[str, str] = {
    "awaiting_approval": "answered",
    "not_publishable": "answered",
    "approved": "answered",
}

# Closed status vocabulary, grouped for Analyze / Monitor.
STATUS_GROUPS: dict[str, tuple[str, ...]] = {
    "answered": ("answered", *STATUS_ALIASES),
    "failed_verification": ("failed_verification",),
    "abstained": ("abstained",),
    "error": ("failed", "failed_model_unavailable"),
    "halted": ("halted",),
    "in_progress": ("pending",),
}
GROUP_LABELS: dict[str, str] = {
    "answered": "answered",
    "failed_verification": "failed verification",
    "abstained": "abstained",
    "error": "error",
    "halted": "halted",
    "in_progress": "in progress",
    "explained": "explained (Learn)",
    "legacy": "legacy",
}
KNOWN_STATUSES = frozenset(s for statuses in STATUS_GROUPS.values() for s in statuses)

# reason_category values, in the order they are tested.
REASON_CATEGORIES = (
    "interrupted",
    "halted",
    "model_unavailable",
    "exception",
    "guardrail",
    "no_passages",
    "no_tier_evidence",
    "invalid_citations",
    "unsupported_claims",
    "tier_rule",
    "not_relevant",
    "final_check_failed",
    "other",
)

# Tier statuses that fail the tier rule (verify.rules).
_TIER_FAIL_STATUSES = frozenset({"background_only", "insufficient", "none", "unattributed"})
# graph.ABANDONED_REASON (a consumer stopped reading the stream): runs are
# finished "failed" with "interrupted: run abandoned after <node>"; runs
# recorded before that change are "halted" with "run abandoned ...".
_INTERRUPTED_PREFIX = "interrupted"
_LEGACY_ABANDONED_PREFIX = "run abandoned"
_NO_EVIDENCE_REASON = "No evidence found for this question"
# nodes.final_check.FINAL_CHECK_FAILED (kept literal: this module stays light).
_FINAL_CHECK_FAILED = "Final answer check failed"


@dataclass
class RunStep:
    """One run_steps row: one execution of one node."""

    seq: int
    node: str
    attempt: int
    started_at: str
    finished_at: str
    elapsed_s: float
    status: str
    error: str | None
    model: str | None
    output: dict


@dataclass
class PassageView:
    """One passages-table row of the run with what the process did with it."""

    id: str
    source: str
    tier: int
    title: str
    text: str
    url: str | None
    doi: str | None
    authors: list[str]
    year: int | None
    cited_by_count: int
    venue: str | None  # not stored in the passages table: always None today
    textless: bool
    rank: int | None = None
    rrf_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    kept: bool = False  # handed to the draft (top-k)
    cited: bool = False  # in the final draft's cited_passage_ids
    supports: int = 0  # supported claims (final verify) whose passage_ids include it


@dataclass
class DraftAttempt:
    """One draft (Learn: the explanation) and the verify step of the same attempt."""

    attempt: int
    text: str
    cited_passage_ids: list[str]
    feedback: list[dict]
    model: str | None
    verification: dict | None


@dataclass
class RunView:
    run: dict
    steps: list[RunStep]
    steps_by_node: dict[str, list[RunStep]]
    plan: dict | None
    retrieval: dict | None
    passages: list[PassageView]
    drafts: list[DraftAttempt]
    draft: str | None
    claims: list[dict]
    verification: dict | None
    final_check: dict | None
    answer: str | None
    status: str
    status_reason: str | None
    effective_status: str
    models: dict[str, str | None]
    duration_s: float | None
    time_to_draft_s: float | None
    is_legacy: bool
    flow: str = "ask"
    explanation: dict | None = None
    origin: str = "manual"
    review: dict | None = None
    cost_usd: float | None = None
    answer_passage_ids: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    cached_from: str | None = None  # the source run of a run served from the answer cache

    @property
    def run_id(self) -> str:
        return self.run["id"]

    @property
    def question(self) -> str:
        return self.run.get("question") or ""

    @property
    def cited_ids(self) -> list[str]:
        return [p.id for p in self.passages if p.cited]

    @property
    def kept_ids(self) -> list[str]:
        return [p.id for p in self.passages if p.kept]

    def step(self, node: str, attempt: int | None = None) -> RunStep | None:
        """The node's step of that attempt, or its latest step; None when absent."""
        rows = self.steps_by_node.get(node) or []
        if attempt is None:
            return rows[-1] if rows else None
        return next((s for s in rows if s.attempt == attempt), None)

    def to_json(self) -> dict:
        """A JSON-safe record of the run (passage texts included, nothing else re-fetched)."""
        data = {
            "run": self.run,
            "flow": self.flow,
            "origin": self.origin,
            "status": self.status,
            "status_reason": self.status_reason,
            "effective_status": self.effective_status,
            "is_legacy": self.is_legacy,
            "models": self.models,
            "duration_s": self.duration_s,
            "time_to_draft_s": self.time_to_draft_s,
            "steps": [asdict(s) for s in self.steps],
            "plan": self.plan,
            "retrieval": self.retrieval,
            "passages": [asdict(p) for p in self.passages],
            "drafts": [asdict(d) for d in self.drafts],
            "draft": self.draft,
            "explanation": self.explanation,
            "claims": self.claims,
            "verification": self.verification,
            "final_check": self.final_check,
            "answer": self.answer,
            "answer_passage_ids": self.answer_passage_ids,
            "review": self.review,
            "cost_usd": self.cost_usd,
            "cached_from": self.cached_from,
        }
        return json.loads(json.dumps(data, default=str))


# --- helpers -----------------------------------------------------------------


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _json_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _effective_status(run: dict, now: datetime | None = None) -> str:
    status = run.get("status") or "pending"
    status = STATUS_ALIASES.get(status, status)
    if status == "pending":
        started = _parse_time(run.get("started_at"))
        now = now or datetime.now(timezone.utc)
        if started is not None and (now - started).total_seconds() > INTERRUPTED_AFTER_S:
            return "interrupted"
        return status
    if status == "verified":
        return status if (run.get("origin") or "manual") == LEARN_ORIGIN else "legacy"
    return status if status in KNOWN_STATUSES else "legacy"


def status_group(status: str, origin: str | None = None) -> str:
    """Group key of a status (STATUS_GROUPS, aliases included); "verified"
    is "explained" for a Learn run and "legacy" otherwise; anything unknown
    is "legacy"."""
    if status == "verified":
        return "explained" if origin == LEARN_ORIGIN else "legacy"
    for group, statuses in STATUS_GROUPS.items():
        if status in statuses:
            return group
    return "legacy"


def _legacy_claims(rows: list[dict]) -> list[dict]:
    return [
        {
            "claim": r.get("text") or "",
            "passage_ids": _json_list(r.get("passage_ids")),
            "verdict": r.get("verdict") or "pending",
            "span": r.get("evidence_span") or "",
            "kind": r.get("kind") or "fact",
            "tier_status": r.get("tier_status") or "",
            "tier_note": r.get("tier_note") or "",
        }
        for r in rows
    ]


def _claim_ids(claim: dict) -> set[str]:
    ids = set(claim.get("passage_ids") or [])
    ids.update(claim.get("supporting_ids") or [])
    return {str(i) for i in ids}


def _passage_view(row: dict) -> PassageView:
    text = row.get("text") or ""
    return PassageView(
        id=row["id"],
        source=row.get("source") or "",
        tier=int(row.get("tier") or 0),
        title=row.get("title") or "",
        text=text,
        url=row.get("url"),
        doi=row.get("doi"),
        authors=[str(a) for a in _json_list(row.get("authors"))],
        year=row.get("year"),
        cited_by_count=int(row.get("cited_by_count") or 0),
        venue=None,
        textless=not text.strip(),
    )


def _order_passages(views: list[PassageView]) -> list[PassageView]:
    ranked = sorted((p for p in views if p.rank is not None), key=lambda p: p.rank)
    unranked = [p for p in views if p.rank is None and not p.textless]
    textless = [p for p in views if p.rank is None and p.textless]
    return ranked + unranked + textless


# --- loader ------------------------------------------------------------------


def load_run(store: EvidenceStore, run_id: str, now: datetime | None = None) -> RunView | None:
    """Everything recorded about one run; None for an unknown id.

    now (UTC) only matters for the derived "interrupted" label of an old
    pending run; tests pass it.
    """
    if not run_id:
        return None
    run = store.get_run(run_id)
    if run is None:
        return None
    cached_from = run.get("cached_from") or None
    # A served run's process record is its source run's (when that still exists).
    record_id = cached_from if cached_from and store.get_run(cached_from) is not None else run_id

    steps = [
        RunStep(
            seq=int(r["seq"]), node=r["node"], attempt=int(r.get("attempt") or 1),
            started_at=r.get("started_at") or "", finished_at=r.get("finished_at") or "",
            elapsed_s=float(r.get("elapsed_s") or 0.0), status=r.get("status") or "ok",
            error=r.get("error"), model=r.get("model"), output=dict(r.get("output") or {}),
        )
        for r in store.get_run_steps(record_id)
    ]
    by_node: dict[str, list[RunStep]] = {}
    for s in steps:
        by_node.setdefault(s.node, []).append(s)

    def last_ok(node: str) -> RunStep | None:
        rows = [s for s in by_node.get(node, []) if s.status == "ok"]
        return rows[-1] if rows else None

    plan_step, retrieve_step = last_ok("plan"), last_ok("retrieve")
    verify_step, final_step = last_ok("verify"), last_ok("final_check")
    explain_step = last_ok("explain")
    plan = (plan_step.output.get("plan") or None) if plan_step else None
    retrieval = retrieve_step.output if retrieve_step else None
    verification = verify_step.output if verify_step else None
    final_check = (final_step.output.get("final_check") or None) if final_step else None
    origin = run.get("origin") or "manual"
    flow = "learn" if (explain_step is not None or origin == LEARN_ORIGIN) else "ask"

    # Drafts: each draft (or explain) step with the verify step of the same attempt.
    verify_by_attempt = {s.attempt: s.output for s in by_node.get("verify", []) if s.status == "ok"}
    drafts: list[DraftAttempt] = []
    for s in by_node.get("draft", []):
        if s.status != "ok":
            continue
        drafts.append(DraftAttempt(
            attempt=s.attempt, text=s.output.get("draft") or "",
            cited_passage_ids=list(s.output.get("cited_passage_ids") or []),
            feedback=list(s.output.get("feedback") or []), model=s.model,
            verification=verify_by_attempt.get(s.attempt),
        ))
    if explain_step is not None:
        drafts.append(DraftAttempt(
            attempt=explain_step.attempt, text=explain_step.output.get("explanation") or "",
            cited_passage_ids=list(explain_step.output.get("cited_passage_ids") or []),
            feedback=[], model=explain_step.model, verification=verify_by_attempt.get(explain_step.attempt),
        ))
    draft = drafts[-1].text if drafts else None
    final_cited: list[str] | None = list(drafts[-1].cited_passage_ids) if drafts else None
    if verification is not None and "draft" in verification:
        # Verify answered with the verified claims only (after the rewrite):
        # that pruned answer, not the draft it came from, went on.
        draft = verification.get("draft") or None
        final_cited = list(verification.get("cited_passage_ids") or [])

    if verification is not None:
        claims = [dict(c) for c in verification.get("claims") or []]
    else:
        claims = _legacy_claims(store.get_claims(record_id))

    # The answer: runs.answer, else what the final check let through; a run
    # of the post pipeline that answered (STATUS_ALIASES) answered with its
    # (pruned) draft.
    effective = _effective_status(run, now)
    answer_ids = [str(i) for i in _json_list(run.get("answer_passage_ids"))]
    answer = run.get("answer") or None
    if answer is None and final_step is not None:
        answer = final_step.output.get("answer") or None
        answer_ids = answer_ids or list(final_step.output.get("answer_passage_ids") or [])
    if answer is None and final_step is None and effective == "answered" and flow == "ask":
        answer = draft
        answer_ids = answer_ids or list(final_cited or [])
    if answer and answer_ids:
        final_cited = answer_ids

    # Passages with what the process did with them.
    views = [_passage_view(r) for r in store.get_passages(record_id)]
    ranks = {r.get("id"): r for r in (retrieval or {}).get("ranked") or [] if isinstance(r, dict)}
    kept_ids = set((retrieval or {}).get("passage_ids") or [])
    if final_cited is not None:
        cited_ids = set(final_cited)
    else:  # legacy: anything a stored claim cites
        cited_ids = {pid for c in claims for pid in c.get("passage_ids") or []}
    supported_ids: dict[str, int] = {}
    for c in claims:
        if c.get("verdict") == "supported":
            for pid in _claim_ids(c):
                supported_ids[pid] = supported_ids.get(pid, 0) + 1
    for p in views:
        hit = ranks.get(p.id)
        if hit:
            p.rank = hit.get("rank")
            p.rrf_score = hit.get("rrf_score")
            p.vector_rank = hit.get("vector_rank")
            p.vector_score = hit.get("vector_score")
            p.bm25_rank = hit.get("bm25_rank")
            p.bm25_score = hit.get("bm25_score")
        p.kept = p.id in kept_ids
        p.cited = p.id in cited_ids
        p.supports = supported_ids.get(p.id, 0)

    # Models and timings.
    draft_model = next((s.model for s in reversed(steps) if s.node in ("draft", "explain") and s.model), None)
    draft_model = draft_model or (plan_step.model if plan_step else None)
    models = {
        "draft": draft_model,
        "verify": verify_step.model if verify_step else None,
        "final_check": final_step.model if final_step else None,
    }
    started = _parse_time(run.get("started_at"))
    drafted = _parse_time(run.get("draft_at"))
    time_to_draft = (drafted - started).total_seconds() if started and drafted else None

    return RunView(
        run=run,
        steps=steps,
        steps_by_node=by_node,
        plan=plan,
        retrieval=retrieval,
        passages=_order_passages(views),
        drafts=drafts,
        draft=draft,
        claims=claims,
        verification=verification,
        final_check=final_check,
        answer=answer,
        status=run.get("status") or "pending",
        status_reason=run.get("status_reason"),
        effective_status=effective,
        models=models,
        duration_s=run.get("duration_s"),
        time_to_draft_s=time_to_draft,
        is_legacy=not steps,
        flow=flow,
        explanation=explain_step.output if explain_step else None,
        origin=origin,
        review=_review(store, run_id),
        cost_usd=run.get("cost_usd"),
        answer_passage_ids=answer_ids if answer else [],
        cached_from=cached_from,
    )


def _review(store: Any, run_id: str) -> dict | None:
    """The newest answer review of the run (None without one, or when the
    store has no answer reviews)."""
    get = getattr(store, "get_answer_review", None)
    if not callable(get):
        return None
    try:
        return get(run_id)
    except Exception:  # noqa: BLE001 - a view without its review still renders
        return None


def _fails_tier_rule(claim: dict) -> bool:
    """tier_ok when the claim carries it (step records); legacy claim rows
    only have tier_status."""
    if "tier_ok" in claim:
        return claim.get("tier_ok") is False
    return claim.get("tier_status") in _TIER_FAIL_STATUSES


def reason_category(view: RunView) -> str | None:
    """Why the run gave no answer (one of REASON_CATEGORIES), None when it
    answered (answered, or a STATUS_ALIASES status of the post pipeline) or
    when a Learn run's explanation passed (verified). A pending run that is
    not yet interrupted is None too (still running)."""
    status = view.status
    reason = view.status_reason or ""
    if STATUS_ALIASES.get(status, status) == "answered" or (status == "verified" and view.flow == "learn"):
        return None
    if status == "halted":
        return "interrupted" if reason.startswith(_LEGACY_ABANDONED_PREFIX) else "halted"
    if status == "failed" and reason.startswith(_INTERRUPTED_PREFIX):
        return "interrupted"
    if view.effective_status == "interrupted":
        return "interrupted"
    if status == "pending":
        return None
    if status == "failed_model_unavailable":
        return "model_unavailable"
    if status == "failed":
        return "exception"
    from qa_agent.guardrails import parse_refusal  # local: keeps this module light

    if parse_refusal(reason) is not None:
        # Refused by a guardrail (pre-model screen, plan safety check, output
        # check): not a retrieval or verification failure.
        return "guardrail"

    if reason.startswith(_FINAL_CHECK_FAILED):
        return "final_check_failed"
    verification = view.verification or {}
    abstain_reason = verification.get("abstain_reason") or ""
    retrieved = (view.retrieval or {}).get("retrieved_count")
    if retrieved == 0 or (view.retrieval is None and not view.passages and view.is_legacy):
        return "no_passages"
    if _NO_EVIDENCE_REASON in (abstain_reason, reason):
        return "no_passages"
    from qa_agent.nodes.verify import NO_TIER_REASON  # local: keeps this module light

    if NO_TIER_REASON in (abstain_reason, reason):
        return "no_tier_evidence"
    checks = verification.get("verification_checks") or {}
    if checks.get("citations_ok") is False:
        return "invalid_citations"
    claims = view.claims or []
    if any(c.get("verdict") != "supported" for c in claims):
        return "unsupported_claims"
    if any(_fails_tier_rule(c) for c in claims):
        return "tier_rule"
    if checks.get("relevant") is False:
        return "not_relevant"
    return "other"
