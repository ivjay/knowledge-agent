"""The shared console layer: one current run, one way to start a run.

Every page is a projection of one recorded run (evidence.runview.load_run).
This module owns what the pages share around that:

- resources(): the store, index and prompt store for the configured
  database (QA_AGENT_DB_PATH), cached per database path.
- The current run: ``?run=<id>`` (an explicit link) wins over
  ``st.session_state["qa_run_id"]`` (sticky across pages, because sidebar
  navigation drops query parameters). bootstrap() runs in app.py before the
  page; set_current_run() writes both; run_picker() is the selectbox pages
  start with.
- model_controls() / RunConfig / build_models() / build_scholar(): one
  "Offline" toggle with a caption that states which models and source mode
  a run will really use. The session's tier (access.current_tier: "free"
  for visitors, "claude" for the owner and Claude-unlocked sessions) picks
  the chain: Claude first while today's budget lasts with Gemini / Groq
  (then OpenRouter's free models, when its key is set) as its fallback, or
  the free models only (models.get_draft_model /
  get_verify_model with that tier).
- start_run(): drives graph.iter_pipeline for a question typed on any page,
  one ``st.status(type="step")`` per node, each filled by render_step() with
  the exact record the graph wrote to run_steps. Observe replays the same
  rows through the same render_step(), so the live view and a run reopened
  months later look the same.
- page_link() / handoff_links(): deep links that carry ``?run=``.
- The closed status vocabulary (re-exported from runview), status_badge()
  and trace_url().

Every string from a source, a model or a user reaches HTML only through the
escaping helpers in console.ui (or html.escape here).
"""

from __future__ import annotations

import html
import logging
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from qa_agent.config import get_settings
from qa_agent.console import nav, ui
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.runview import (
    ASK_ORIGINS,
    GROUP_LABELS,
    STATUS_GROUPS,
    RunView,
    status_group,
)
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import get_tier
from qa_agent.prompts import PromptStore

logger = logging.getLogger(__name__)

__all__ = [
    "ASK_ORIGINS",
    "GROUP_LABELS",
    "MOCK_REASON",
    "OFFLINE_LABEL",
    "PENDING_KEY",
    "PICKER_KEY",
    "RUN_KEY",
    "STATUS_GROUPS",
    "Resources",
    "RunConfig",
    "bootstrap",
    "build_models",
    "build_scholar",
    "tier_models",
    "citation_numbering",
    "claude_label",
    "current_run_id",
    "final_check_bits",
    "handoff_links",
    "ledger_rows",
    "model_controls",
    "models_line",
    "page_link",
    "reference_args",
    "renumber_citations",
    "render_step",
    "resources",
    "retrieval_note",
    "review_queue_count",
    "run_header",
    "run_picker",
    "set_current_run",
    "start_run",
    "status_badge",
    "status_group",
    "step_label",
    "trace_url",
]

RUN_KEY = "qa_run_id"
# A run id to adopt as current on the next script run (bootstrap pops it):
# for code that learns of a run where it cannot write the query parameter.
PENDING_KEY = "qa_pending_run"
PICKER_KEY = "qa_run_picker"
# {"run_id", "page"} of the last run start_run started in this session.
LAST_STARTED_KEY = "qa_last_started"

OFFLINE_LABEL = "Offline (mock models, replay cassettes)"
MOCK_REASON = "QA_AGENT_MOCK_MODELS=1 in .env: models are mocked"
SCHOLAR_MODES = ("live", "replay", "record")
# The free fallback models' keys (Claude's key is read through models).
_MODEL_KEYS = ("GOOGLE_AI_KEY", "GROQ_API_KEY")
_TRUE_WORDS = ("1", "true", "yes")
_QUESTION_CHARS = 48

_NODE_TITLES = {
    "plan": "Plan",
    "retrieve": "Retrieve",
    "draft": "Draft",
    "verify": "Verify",
    "final_check": "Final check",
    "explain": "Explain",
}
# Status group -> ui.mark colour class.
_BADGE_KEYS = {
    "answered": "supported",
    "explained": "supported",
    "abstained": "not_found",
    "halted": "not_found",
    "failed_verification": "contradicted",
    "error": "contradicted",
    "in_progress": "pending",
    "legacy": "pending",
}
# The relevance score the pages show as the target (a display gate: the
# pipeline's own relevance check is a yes or no).
RELEVANCE_GATE = 0.85
# One wording per run status on every page (DESIGN.md, Labels and vocabulary).
STATUS_TEXT = {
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


def status_text(status: Any, origin: str | None = None) -> str:
    """The status as people read it ("failed_verification" -> "Failed verification")."""
    key = str(status or "pending")
    if key not in ("interrupted", "legacy") and key in STATUS_TEXT and status_group(key, origin) == "legacy":
        return "Legacy"
    if key in STATUS_TEXT:
        return STATUS_TEXT[key]
    text = key.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


ERROR_STATUSES = frozenset({"failed", "failed_model_unavailable", "halted"})

# Nodes whose step row names the model that answered it (graph.StepRecorder).
_MODEL_NODES = ("plan", "draft", "explain", "verify", "final_check")
NOT_RECORDED = "Not recorded"


# --- resources ----------------------------------------------------------------------


@st.cache_resource(show_spinner=False, max_entries=8)
def _store(db_path: str) -> EvidenceStore:
    # Opening runs the store's add-column migrations (runs.answer, ...).
    return EvidenceStore(db_path=Path(db_path))


@st.cache_resource(show_spinner=False, max_entries=8)
def _index(db_path: str) -> EvidenceIndex:
    return EvidenceIndex(persist_dir=Path(db_path).parent / "chroma")


@st.cache_resource(show_spinner=False, max_entries=8)
def _prompt_store(db_path: str) -> PromptStore:
    return PromptStore(db_path=Path(db_path))


class Resources:
    """The store, index and prompt store of one database file.

    Each is opened on first use and cached per database path (the store and
    prompt store connections are thread-safe; Streamlit runs every rerun on
    a new thread), so a page that never searches never opens the index.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @property
    def store(self) -> EvidenceStore:
        return _store(str(self.db_path))

    @property
    def index(self) -> EvidenceIndex:
        return _index(str(self.db_path))

    @property
    def prompt_store(self) -> PromptStore:
        return _prompt_store(str(self.db_path))


def resources() -> Resources:
    """Resources for the database the settings name right now (QA_AGENT_DB_PATH)."""
    return Resources(get_settings().db_path)


def review_queue_count(store: EvidenceStore | None = None) -> int:
    """Answers waiting for a human verdict, eval runs left out: the Answer
    review page's default Waiting list, its nav count and Monitor's count."""
    return (store or resources().store).count_review_queue()


# --- current run --------------------------------------------------------------------


def _query_run() -> str | None:
    value = st.query_params.get("run")
    return str(value).strip() or None if value else None


def bootstrap() -> None:
    """app.py, before the page: adopt ``?run=`` when that run exists, then a
    pending run id. An unknown ``?run=`` leaves the current run alone."""
    pending = st.session_state.pop(PENDING_KEY, None)
    if pending:
        set_current_run(str(pending))
        return
    qp = _query_run()
    if qp and qp != st.session_state.get(RUN_KEY):
        try:
            exists = resources().store.get_run(qp) is not None
        except Exception as exc:  # noqa: BLE001 - a broken database must not break the shell
            logger.warning("Could not look up run %s: %s", qp, exc)
            exists = False
        if exists:
            st.session_state[RUN_KEY] = qp


def current_run_id() -> str | None:
    """The run the page shows: ``?run=`` (an explicit link) > session state > None."""
    return _query_run() or st.session_state.get(RUN_KEY) or None


def set_current_run(run_id: str) -> None:
    """Make run_id current in this session and in the URL (?run=)."""
    st.session_state[RUN_KEY] = run_id
    st.query_params["run"] = run_id


def _runs_for(store: EvidenceStore, origin: str | Sequence[str] | None,
              statuses: str | Sequence[str] | None, limit: int) -> list[dict]:
    def values(v: str | Sequence[str] | None) -> list[str | None]:
        if v is None:
            return [None]
        return [v] if isinstance(v, str) else list(v)

    rows: dict[str, dict] = {}
    for o in values(origin):
        for s in values(statuses):
            for r in store.list_runs(limit=limit, status=s, origin=o):
                rows[r["id"]] = r
    ordered = sorted(rows.values(), key=lambda r: r.get("started_at") or "", reverse=True)
    return ordered[:limit]


def _run_option(run: dict) -> str:
    started = ui.fmt_time(run.get("started_at"))
    question = " ".join((run.get("question") or "").split())
    if len(question) > _QUESTION_CHARS:
        question = question[: _QUESTION_CHARS - 1].rstrip() + "…"
    return f"{started} · {question} · {status_text(run.get('status'), run.get('origin'))}"


def _adopt_picked(key: str) -> None:
    picked = st.session_state.get(key)
    if picked:
        set_current_run(picked)


def run_picker(
    label: str = "Run",
    *,
    origin: str | Sequence[str] | None = None,
    statuses: str | Sequence[str] | None = None,
    limit: int = 100,
    key: str = PICKER_KEY,
) -> str | None:
    """Selectbox of recorded runs (newest first); returns the run id shown.

    It shows the current run when it passes the filters (or was opened with
    an explicit ``?run=`` link), else the newest matching run. Picking
    another run makes it current (session state and ``?run=``). No runs:
    an empty state and None.
    """
    store = resources().store
    runs = _runs_for(store, origin, statuses, limit)
    ids = [r["id"] for r in runs]
    current = current_run_id()
    if current and current not in ids and current == _query_run():
        run = store.get_run(current)
        if run is not None:
            runs.insert(0, run)
            ids.insert(0, current)
    if not ids:
        ui.empty_state("No runs yet", "Ask a question on the Ask page to record one.")
        return None
    labels = {r["id"]: _run_option(r) for r in runs}
    shown = current if current in ids else ids[0]
    if not current:
        st.session_state[RUN_KEY] = shown
    st.session_state[key] = shown  # before the widget: allowed, and keeps it on the current run
    return st.selectbox(
        label,
        ids,
        format_func=lambda rid: labels.get(rid, rid),
        key=key,
        on_change=_adopt_picked,
        args=(key,),
        help="Every page shows its own stage of this run. Links carry it as ?run=.",
    )


def status_badge(status: str, origin: str | None = None) -> str:
    """The status as a coloured proofreader's mark (HTML, escaped)."""
    key = "contradicted" if status == "interrupted" else _BADGE_KEYS.get(status_group(status, origin), "pending")
    # The same words as every table and picker, set in the mark's lower case.
    return ui.mark(key, status_text(status, origin).lower())


@st.cache_data(show_spinner=False, max_entries=512, ttl=3600)
def _trace_url_for(trace_id: str) -> str | None:
    try:
        from langfuse import get_client

        return get_client().get_trace_url(trace_id=trace_id)
    except Exception as exc:  # noqa: BLE001 - a link is optional
        logger.info("No Langfuse trace url for %s: %s", trace_id, exc)
        return None


def trace_url(view: RunView) -> str | None:
    """The run's Langfuse trace link; None without a trace id or Langfuse keys."""
    trace_id = (view.run or {}).get("trace_id")
    if not trace_id or not get_settings().langfuse.is_configured:
        return None
    return _trace_url_for(str(trace_id))


def _seconds(value: Any) -> str | None:
    try:
        return f"{float(value):.1f} s"
    except (TypeError, ValueError):
        return None


def run_header(view: RunView) -> None:
    """Question, run id, status, origin/mode, start, duration and trace link."""
    run = view.run or {}
    ui.section(view.question or "(no question)",
               caption=f"{view.flow} flow · {view.origin} · {run.get('mode') or '—'}")
    started = (run.get("started_at") or "")[:19].replace("T", " ")
    bits = [ui.ident(view.run_id, "run"), status_badge(view.effective_status, view.origin)]
    if started:
        bits.append(f"<span>started {html.escape(started)} UTC</span>")
    duration = _seconds(view.duration_s)
    if duration:
        bits.append(f"<span>took {html.escape(duration)}</span>")
    url = trace_url(view)
    if url:
        bits.append(ui.ident(run.get("trace_id"), "trace", href=url))
    st.html('<div class="pi-run-meta">' + " · ".join(bits) + "</div>")
    if view.status_reason:
        st.caption(view.status_reason)


def models_line(view: RunView, nodes: Sequence[str] = _MODEL_NODES, *, prefix: str = "Models: ") -> str:
    """The models that answered each step, read from the run's step rows
    (never the configured default): "Models: Plan m · Draft m1, then m2 ·
    Verify m · Final check m". A step that recorded no model says "Not
    recorded"; a final check that skipped (no model call) and steps that
    never ran are left out; a run with no step record is "Not recorded" as
    a whole."""
    parts: list[str] = []
    for node in nodes:
        rows = [s for s in view.steps_by_node.get(node) or [] if s.status == "ok"]
        if node == "final_check":
            rows = [s for s in rows if not ((s.output or {}).get("final_check") or {}).get("skipped")]
        if not rows:
            continue
        names: list[str] = []
        for s in rows:
            name = str(s.model) if s.model else NOT_RECORDED
            if name not in names:
                names.append(name)
        title = _NODE_TITLES.get(node, node.capitalize())
        parts.append(f"{title}: {NOT_RECORDED}" if names == [NOT_RECORDED] else f"{title} {', then '.join(names)}")
    return prefix + (" · ".join(parts) if parts else NOT_RECORDED)


def retrieval_note(view: RunView | None) -> str | None:
    """retrieval_stats["retrieval_note"] of the run's retrieve step, when written."""
    note = ((view.retrieval if view else None) or {}).get("retrieval_note")
    return str(note).strip() or None if note else None


def show_retrieval_note(view: RunView | None) -> None:
    """The retrieval note as one plain sentence (escaped), when present."""
    note = retrieval_note(view)
    if note:
        st.html(f'<p class="pi-note">{html.escape(note)}</p>')


# --- citations ----------------------------------------------------------------------

_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,200})\]")


def citation_numbering(text: str, cited: Iterable[Any]) -> dict[str, int]:
    """Cited passage id -> n, in order of first appearance in the answer, then
    any cited passage (anything with an ``id``) the text does not mention."""
    cited_ids = [str(p.id) for p in cited]
    known = set(cited_ids)
    numbering: dict[str, int] = {}
    for match in _BRACKET_RE.finditer(text or ""):
        for part in re.split(r"[,;]", match.group(1)):
            pid = part.strip()
            if pid in known and pid not in numbering:
                numbering[pid] = len(numbering) + 1
    for pid in cited_ids:
        numbering.setdefault(pid, len(numbering) + 1)
    return numbering


def renumber_citations(text: str, numbering: Mapping[str, int]) -> str:
    """Replace [passage-id] (or [id, id]) citations with [n] (or [n][m], so
    each number links to its source) when every id resolves."""
    if not numbering:
        return text

    def _sub(match: re.Match[str]) -> str:
        parts = [p.strip() for p in re.split(r"[,;]", match.group(1))]
        if parts and all(p in numbering for p in parts):
            return "".join(f"[{numbering[p]}]" for p in parts)
        return match.group(0)

    return _BRACKET_RE.sub(_sub, text)


def ledger_rows(claims: Iterable[Mapping[str, Any]], numbering: Mapping[str, int]) -> list[dict]:
    """Claims as ui.verdict_ledger rows; the passage chip shows the [n] of
    the answer's source list when the claim's passage is numbered, and the
    claim's own [passage-id] citations read as those [n] too."""
    rows = []
    for c in claims:
        pids = [str(p) for p in (c.get("passage_ids") or [])]
        ref = next((f"[{numbering[p]}]" for p in pids if p in numbering), None)
        rows.append({
            "claim": renumber_citations(str(c.get("claim") or ""), numbering),
            "verdict": c.get("verdict", "pending"),
            "span": c.get("span") or "",
            "passage_id": ref or (pids[0] if pids else None),
        })
    return rows


def reference_args(p: Any) -> dict[str, Any]:
    """ui.reference keyword arguments for one PassageView (raw text: the helper escapes)."""
    return {
        "title": p.title or "Untitled",
        "tier": p.tier,
        "venue": p.venue or None,
        "year": p.year or None,
        "doi": p.doi or None,
        "cited_by": p.cited_by_count if p.cited_by_count > 0 else None,
        "source": p.source,
        "url": p.url or None,
    }


# --- links --------------------------------------------------------------------------


def page_link(target: str, run_id: str, *, label: str | None = None) -> None:
    """st.page_link to a workbench page with ?run=<run_id>."""
    st.page_link(
        nav.page_for(target),
        label=label or nav.TITLES[target],
        icon=nav.ICONS[target],
        query_params={"run": run_id},
    )


def handoff_links(view: RunView) -> None:
    """Open this run on Observe, RAG, Answer review (only when it answered)
    and Datasets."""
    answered = view.effective_status == "answered" and view.flow == "ask"
    targets = ["observe", "rag"] + (["review"] if answered else []) + ["datasets"]
    with st.container(horizontal=True):
        for target in targets:
            page_link(target, view.run_id)


# --- models and modes ---------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    """What a run started from this page will use (model_controls)."""

    offline: bool  # mock models
    scholar_mode: str  # live | replay | record
    draft_name: str
    verify_name: str
    forced_offline_reason: str | None  # set when the environment forces mock models
    # "free" or "claude"; None: the session's tier when the models are built.
    tier: str | None = None


def _mock_env() -> bool:
    return (os.getenv("QA_AGENT_MOCK_MODELS") or "").strip().lower() in _TRUE_WORDS


def _missing_keys() -> list[str]:
    """The free models' keys that are not set (Claude's key is not listed:
    without it the free models answer alone)."""
    return [k for k in _MODEL_KEYS if not (os.getenv(k) or "").strip()]


def _claude_ready() -> bool:
    """True when a run started now would put Claude first (key set, Claude
    on, today's headroom at least the run reserve)."""
    try:
        from qa_agent.models import claude_primary_ready

        return bool(claude_primary_ready())
    except Exception as exc:  # noqa: BLE001 - a broken ledger means no Claude
        logger.info("Claude readiness unknown: %s", exc)
        return False


def _claude_spend() -> Any:
    try:
        from qa_agent.models import claude_spend_summary

        return claude_spend_summary()
    except Exception as exc:  # noqa: BLE001 - the caption still renders
        logger.info("Claude spend unknown: %s", exc)
        return None


def session_tier() -> str:
    """The session's model tier (access.current_tier); "free" when unknown."""
    try:
        from qa_agent.console import access

        return access.current_tier()
    except Exception as exc:  # noqa: BLE001 - any doubt means the free models
        logger.info("Session tier unknown: %s", exc)
        return "free"


def tier_models(tier: str) -> tuple[Any, Any]:
    """The live chains for a tier: models.get_draft_model(tier) /
    get_verify_model(tier). "free" never builds a Claude model."""
    from qa_agent.models import get_draft_model, get_verify_model

    return get_draft_model(tier), get_verify_model(tier)


def _chain_models(tier: str | None = None) -> tuple[Any, Any]:
    """The live chains for ``tier`` (default: the session's tier)."""
    return tier_models(tier or session_tier())


def _mock_models() -> tuple[Any, Any]:
    from qa_agent.models import MockModel

    return MockModel("mock-draft"), MockModel("mock-verify")


def build_models(cfg: RunConfig | str | None = None, *, tier: str | None = None) -> tuple[Any, Any]:
    """(draft model, verify model) for a RunConfig or a tier.

    ``build_models("free")`` / ``build_models("claude")`` (C2), or
    ``build_models(cfg)``: MockModels when the config is offline or
    QA_AGENT_MOCK_MODELS=1, else tier_models() for ``tier``, the config's
    tier, or the session's tier (access.current_tier), in that order.
    """
    if isinstance(cfg, str):
        cfg, tier = None, cfg
    if _mock_env() or (cfg is not None and cfg.offline):
        return _mock_models()
    return tier_models(tier or (cfg.tier if cfg is not None else None) or session_tier())


@st.cache_resource(show_spinner=False)
def warm_embeddings() -> bool:
    """Load the embedding model once per process, in a background thread, so
    the first live question does not wait for it (the onnxruntime encoder of
    evidence.embed; on a fresh host this includes chromadb's ~80 MB model
    download). evidence.index.warm_up when it exists, else one tiny encode.
    Mock mode skips it."""
    if _mock_env():
        return False
    import threading

    def _warm() -> None:
        try:
            from qa_agent.evidence import index as index_mod

            warm = getattr(index_mod, "warm_up", None)
            if callable(warm):
                warm()
            else:
                index_mod._get_embed_model().encode(["warm up"])
        except Exception as exc:  # noqa: BLE001 - a cold model only costs time
            logger.info("Embedding warm-up failed: %s", exc)

    threading.Thread(target=_warm, name="qa-embed-warmup", daemon=True).start()
    return True


def build_scholar(cfg: RunConfig) -> Any:
    """The scholar MCP server wrapped for the config's source mode."""
    from qa_agent.harness.replay import ReplayableServer
    from qa_agent.servers.scholar import server

    return ReplayableServer(server, mode=cfg.scholar_mode)


def default_offline(tier: str | None = None) -> bool:
    """Offline unless a live run can answer: mock models forced, or a free
    model key missing while Claude cannot answer first (Claude answers
    first only on the "claude" tier; default: the session's tier)."""
    if _mock_env():
        return True
    if not _missing_keys():
        return False
    return (tier or session_tier()) != "claude" or not _claude_ready()


def model_controls(key_prefix: str, *, allow_record: bool = False) -> RunConfig:
    """One "Offline" toggle (plus a live/replay/record control when
    allow_record) and a caption that states what a run will really use.

    QA_AGENT_MOCK_MODELS=1 forces offline (toggle on and disabled); a
    missing GOOGLE_AI_KEY or GROQ_API_KEY makes offline the default (unless
    Claude answers first) and is named in the caption; otherwise live is
    the default.
    """
    forced = _mock_env()
    missing = _missing_keys()
    toggle_key = f"{key_prefix}_offline"
    if forced or toggle_key not in st.session_state:
        st.session_state[toggle_key] = default_offline()
    offline = bool(st.toggle(
        OFFLINE_LABEL,
        key=toggle_key,
        disabled=forced,
        help="Offline runs use deterministic mock models and recorded source responses: "
             "no model or source is called.",
    ))
    default_mode = "replay" if offline else "live"
    if allow_record:
        mode_key = f"{key_prefix}_scholar_mode"
        if mode_key not in st.session_state:
            st.session_state[mode_key] = default_mode
        scholar_mode = st.segmented_control(
            "Sources",
            list(SCHOLAR_MODES),
            key=mode_key,
            help="live calls the sources; replay reads recorded cassettes; "
                 "record calls the sources and saves cassettes.",
        ) or default_mode
    else:
        scholar_mode = default_mode

    cfg = config_for(offline or forced)
    cfg = RunConfig(cfg.offline, scholar_mode, cfg.draft_name, cfg.verify_name, cfg.forced_offline_reason,
                    cfg.tier)
    st.caption(controls_caption(cfg, missing))
    return cfg


def config_for(offline: bool, tier: str | None = None) -> RunConfig:
    """The RunConfig a run started now would use, without a widget. The
    tier defaults to the session's (access.current_tier)."""
    forced = _mock_env()
    offline = offline or forced
    tier = tier or session_tier()
    draft, verify = _mock_models() if offline else _chain_models(tier)
    return RunConfig(
        offline=offline,
        scholar_mode="replay" if offline else "live",
        draft_name=draft.name(),
        verify_name=verify.name(),
        forced_offline_reason=MOCK_REASON if forced else None,
        tier=tier,
    )


def claude_label(model_id: Any) -> str:
    """"claude-opus-5-5" -> "Claude Opus 5.5"; other ids unchanged."""
    text = str(model_id or "")
    parts = text.split("-")
    if len(parts) < 3 or parts[0] != "claude":
        return text
    family = parts[1].capitalize()
    version = ".".join(p for p in parts[2:] if p.isdigit() and len(p) <= 2)
    return f"Claude {family} {version}".strip()


OPENROUTER_LABEL = "OpenRouter free models"


def _free_names() -> tuple[str, str]:
    """The Gemini (draft) and Groq (verify) model ids, the free chain's first two."""
    try:
        from qa_agent.models import GeminiModel, GroqModel

        return GeminiModel().name(), GroqModel().name()
    except Exception:  # noqa: BLE001
        return "gemini-3.5-flash", "openai/gpt-oss-120b"


def _openrouter_on() -> bool:
    """OpenRouter is in the free chain: its key is set and its daily limit
    is above zero (config.OpenRouterConfig.available, as models uses)."""
    try:
        from qa_agent.config import OpenRouterConfig

        return OpenRouterConfig.from_env().available
    except Exception:  # noqa: BLE001 - any doubt: not listed
        return False


def free_model_names() -> list[str]:
    """The free models in fallback order: Gemini, Groq, then
    OPENROUTER_LABEL when OpenRouter's key is set (the last fallback)."""
    names = list(_free_names())
    if _openrouter_on():
        names.append(OPENROUTER_LABEL)
    return names


def controls_caption(cfg: RunConfig, missing: Sequence[str] = ()) -> str:
    """What a run started with ``cfg`` uses, in one line.

    Offline: the mock models and the source mode. Live with Claude first:
    "Claude Opus 5.5 primary (Gemini / Groq / OpenRouter free models
    fallback) · Claude spend today $0.42 of $3.00 · sources live". Live on
    the free models: their ids, OpenRouter as the last fallback, and why
    Claude is not first. OpenRouter is named only while its key is set.
    """
    sources = {"live": "sources live", "replay": "sources replay (recorded cassettes)",
               "record": "sources live, recording cassettes"}[cfg.scholar_mode]
    spend = None if cfg.offline else _claude_spend()
    if cfg.offline:
        parts = [f"Draft MockModel ({cfg.draft_name}) · Verify MockModel ({cfg.verify_name}) · {sources}"]
    elif cfg.draft_name.startswith("claude"):
        parts = [f"{claude_label(cfg.draft_name)} primary ({' / '.join(free_model_names())} fallback)"]
        if spend is not None:
            parts.append(f"Claude spend today {ui.fmt_usd(spend.spent_usd)} of {ui.fmt_usd(spend.cap_usd)}")
        parts.append(sources)
    else:
        parts = [f"Draft {cfg.draft_name} · Verify {cfg.verify_name} · {sources}"]
        if _openrouter_on():
            parts.append(f"{OPENROUTER_LABEL} as the last fallback")
        if cfg.tier == "free":
            parts.append("free models (the Claude password unlocks Claude)")
        elif spend is not None and spend.active:
            parts.append(f"Claude not used: {ui.fmt_usd(spend.spent_usd)} of {ui.fmt_usd(spend.cap_usd)} "
                         "spent today")
    if cfg.forced_offline_reason:
        parts.append(cfg.forced_offline_reason)
    elif missing:
        names = " and ".join(missing)
        verb = "is" if len(missing) == 1 else "are"
        if cfg.offline:
            parts.append(f"{names} {verb} not set: offline by default")
        elif cfg.draft_name.startswith("claude"):
            parts.append(f"{names} {verb} not set: no fallback if Claude fails")
        else:
            parts.append(f"{names} {verb} not set: the first model call will fail")
    return " · ".join(parts)


# --- step rendering -----------------------------------------------------------------


def step_label(node: str, attempt: int, elapsed_s: float | None, model: str | None,
               *, status: str = "ok") -> str:
    """"Retrieve · 2.3 s", "Draft (rewrite) · 4.1 s · gemini-3.5-flash-lite"."""
    name = _NODE_TITLES.get(node, node.replace("_", " ").capitalize())
    if attempt == 2:
        name += " (rewrite)"
    elif attempt and attempt > 2:
        name += f" (attempt {attempt})"
    parts = [name]
    if status == "error":
        parts.append("failed")
    parts.append(f"{float(elapsed_s or 0.0):.1f} s")
    if model:
        parts.append(str(model))
    elif status == "ok" and node in _MODEL_NODES and node != "final_check":  # a skipped check calls none
        parts.append("model not recorded")
    return " · ".join(parts)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _render_plan(out: dict) -> None:
    terms = [str(t) for t in out.get("search_terms") or []]
    if terms:
        st.html(" ".join(ui.ident(t, "term") for t in terms))
    plan = out.get("plan") or {}
    bits = []
    if plan.get("question_type"):
        bits.append(f"{str(plan['question_type']).replace('_', ' ')} question")
    bits.append(_plural(len(plan.get("concepts") or []), "concept"))
    bits.append(_plural(len(terms), "search term"))
    if out.get("fallback"):
        bits.append("the planner fell back to the question itself")
    st.caption(" · ".join(bits))


def _render_retrieve(out: dict) -> None:
    per_source = {str(k): int(v or 0) for k, v in (out.get("per_source") or {}).items()}
    stamps = [ui.stamp(get_tier(src), src, compact=True, label=str(n))
              for src, n in sorted(per_source.items(), key=lambda kv: (-kv[1], kv[0])) if n]
    if stamps:
        st.html(" ".join(stamps))
    kept = len(out.get("passage_ids") or [])
    ranked = len(out.get("ranked") or [])
    errors = len(out.get("tool_errors") or [])
    calls = out.get("tool_calls")
    bits = [
        f"{kept} of {ranked} ranked into the draft",
        f"{int(out.get('retrieved_count') or 0)} retrieved",
        f"{int(out.get('textless_count') or 0)} textless dropped",
        f"{errors} tool errors" + (f" of {calls} calls" if calls is not None else ""),
    ]
    st.caption(" · ".join(bits))
    extra = []
    mode = out.get("library_mode")
    if mode and mode != "none":
        extra.append(f"library {mode} search · {_plural(int(out.get('library_count') or 0), 'chunk')}")
    skipped = out.get("skipped_sources") or []
    if skipped:
        extra.append("skipped: " + ", ".join(str(s) for s in skipped))
    if extra:
        st.caption(" · ".join(extra))


def _render_draft(out: dict, attempt: int) -> None:
    cited = len(out.get("cited_passage_ids") or [])
    bits = [f"attempt {attempt}",
            f"cites {cited} of {_plural(int(out.get('passage_count') or 0), 'passage')}",
            f"{int(out.get('chars') or 0)} characters"]
    if out.get("feedback_applied"):
        bits.append(f"rewritten with feedback on {_plural(len(out.get('feedback') or []), 'claim')}")
    st.caption(" · ".join(bits))
    text = out.get("draft") or ""
    if text:
        with st.expander("Draft text"):
            st.markdown(text)


def _render_verify(out: dict) -> None:
    from qa_agent.nodes.verify import FAITHFULNESS_GATE

    claims = out.get("claims") or []
    tally: dict[str, int] = {}
    for c in claims:
        verdict = str(c.get("verdict") or "pending")
        tally[verdict] = tally.get(verdict, 0) + 1
    marks = [ui.mark(v, f"{tally.get(v, 0)} {v.replace('_', ' ')}")
             for v in ("supported", "contradicted", "not_found") if tally.get(v) or v == "supported"]
    st.html(" ".join(marks))
    bits = []
    faith = out.get("faithfulness")
    if isinstance(faith, (int, float)):
        bits.append(f"faithfulness {faith:.2f} (gate ≥ {FAITHFULNESS_GATE:.2f})")
    else:
        bits.append("faithfulness not computed")
    relevance = out.get("relevance_score")
    if isinstance(relevance, (int, float)):
        bits.append(f"relevance {relevance:.2f} (model judgement)")
    bits.append("passed" if out.get("verification_passed") else "failed")
    st.caption(" · ".join(bits))
    checks = out.get("verification_checks") or {}
    if checks.get("citations_ok") is False:
        st.caption("invalid citations: " + ", ".join(str(i) for i in checks.get("missing_ids") or []))
    if checks.get("relevant") is False and checks.get("relevance_note"):
        st.caption(f"not relevant: {checks['relevance_note']}")
    if out.get("abstain"):
        st.caption(f"abstained: {out.get('abstain_reason') or 'no reason recorded'}")
    elif out.get("verification_summary"):
        st.caption(str(out["verification_summary"]))
    if "draft" in out and out.get("verification_passed"):
        st.caption("the answer was cut to the sentences whose claims were supported")
    path = checks.get("support_path")
    if path:
        st.caption({"single": "support judged in one call",
                    "single_unavailable": "one-call support judge unavailable: judged claim by claim",
                    "batched": "support judged claim by claim"}.get(str(path), f"support path {path}"))


def final_check_bits(check: dict | None) -> list[str]:
    """The final check as short facts: "completeness 0.75 (3 of 4 concepts)",
    "no contradictions", "every sentence cited", "relevance 0.92",
    "2 sentences removed". Empty for no record; one fact for a skip."""
    check = check or {}
    if not check:
        return []
    if check.get("skipped"):
        return ["skipped: the answer did not pass verification"]
    bits: list[str] = []
    completeness = check.get("completeness")
    total = check.get("concept_count")
    if isinstance(completeness, (int, float)):
        of = f" ({check.get('covered', 0)} of {_plural(int(total), 'concept')})" if total else ""
        bits.append(f"completeness {completeness:.2f}{of}")
    elif check.get("malformed"):
        bits.append("completeness not judged (malformed reply)")
    else:
        bits.append("completeness not measured (the plan named no concepts)")
    # After a passing prune, the contradicted and uncited sentences the
    # record names (numbered in the answer before pruning) are gone.
    removed = bool(check.get("pruned")) and bool(check.get("passed"))
    contradictions = check.get("contradictions") or []
    if contradictions:
        bits.append(_plural(len(contradictions), "contradiction") + (" removed" if removed else ""))
    else:
        bits.append("no contradictions")
    if check.get("all_cited"):
        bits.append("every sentence cited")
    elif removed and check.get("uncited"):
        bits.append(f"{_plural(len(check['uncited']), 'uncited sentence')} removed")
    else:
        uncited = [f"S{n}" for n in check.get("uncited") or []]
        bits.append("uncited: " + ", ".join(uncited) if uncited else "not every sentence cited")
    if check.get("invalid_ids"):
        bits.append("unknown ids: " + ", ".join(str(i) for i in check["invalid_ids"]))
    score = check.get("relevance_score")
    if isinstance(score, (int, float)):
        bits.append(f"relevance {score:.2f}" + ("" if check.get("relevant", True) else " (not relevant)"))
    elif check.get("relevant") is False:
        bits.append("not relevant")
    pruned = check.get("pruned") or []
    if pruned:
        bits.append(f"{_plural(len(pruned), 'sentence')} removed" + (", then judged again" if check.get("rejudged")
                                                                     else ""))
    if check.get("rechecked"):
        recheck = check.get("recheck") or {}
        bits.append("edited answer rechecked: " + ("passed" if recheck.get("passed") else "failed"))
    return bits


def _render_final_check(out: dict) -> None:
    check = out.get("final_check") or {}
    if not check:
        st.caption("no final check recorded")
        return
    if check.get("skipped"):
        st.caption("skipped: the answer did not pass verification, so no model was called")
        return
    passed = bool(check.get("passed"))
    st.html(ui.mark("supported" if passed else "contradicted",
                    "final check passed" if passed else "final check failed"))
    st.caption(" · ".join(final_check_bits(check)))
    if not passed:
        reason = out.get("abstain_reason") or check.get("reason")
        if reason:
            st.caption(str(reason))
    elif check.get("reason"):
        st.caption(str(check["reason"]))
    contradictions = check.get("contradictions") or []
    if contradictions:
        ui.verdict_ledger(
            [{"claim": c.get("text") or c.get("sentence") or "", "verdict": "contradicted",
              "span": c.get("reason") or "", "passage_id": c.get("passage_id")} for c in contradictions],
            title="Contradicted sentences",
        )
    text = out.get("answer") or ""
    if text:
        with st.expander("Final answer"):
            st.markdown(text)


def _render_explain(out: dict) -> None:
    path = out.get("study_path") or []
    bits = []
    if out.get("level") is not None:
        bits.append(f"level {out['level']}")
    bits.append(f"cites {len(out.get('cited_passage_ids') or [])} of "
                f"{_plural(int(out.get('passage_count') or 0), 'passage')}")
    bits.append(_plural(len(path), "study step"))
    st.caption(" · ".join(bits))
    names = [str(p.get("title") or p.get("name") or p.get("resource_id") or "")
             for p in path if isinstance(p, dict)]
    if names:
        st.caption("Study path: " + " → ".join(n for n in names if n))
    if out.get("aside"):
        ui.aside(str(out["aside"]), humour=int(out.get("humour") or 0))
    text = out.get("explanation") or ""
    if text:
        with st.expander("Explanation text"):
            st.markdown(text)


def render_step(node: str, output: dict, *, attempt: int = 1, elapsed_s: float | None = None,
                model: str | None = None, status: str = "ok", error: str | None = None) -> None:
    """The summary of one recorded node execution (a run_steps row).

    Shared by start_run (live, inside each step's st.status) and Observe
    (replaying view.steps). The label (step_label) carries the timing and
    model; this renders the body.
    """
    output = output or {}
    if status == "error":
        st.error(error or "the node raised without a message",
                 title=f"{_NODE_TITLES.get(node, node)} raised")
        return
    renderers = {
        "plan": _render_plan,
        "retrieve": _render_retrieve,
        "verify": _render_verify,
        "final_check": _render_final_check,
        "explain": _render_explain,
    }
    if node == "draft":
        _render_draft(output, attempt)
    elif node in renderers:
        renderers[node](output)
    else:
        st.json(output, expanded=False)


# --- starting a run -----------------------------------------------------------------


class _WatchedStore:
    """The page's store as iter_pipeline sees it, remembering the run id it
    created and the last step row the graph wrote (exactly what run_steps
    holds), so the live view renders the persisted record."""

    def __init__(self, store: EvidenceStore) -> None:
        self._store = store
        self.run_id: str | None = None
        self.last_step: dict | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def create_run(self, *args: Any, **kwargs: Any) -> str:
        run_id = self._store.create_run(*args, **kwargs)
        if self.run_id is None:
            self.run_id = run_id
        return run_id

    def add_run_step(self, run_id: str, **kwargs: Any) -> int:
        row = self._store.add_run_step(run_id, **kwargs)
        self.last_step = dict(kwargs)
        return row


def _running_label(node: str | None) -> str:
    return f"{_NODE_TITLES.get(node or '', 'Next step')} · running" if node else "Running"


def _next_node(flow: str, node: str, state: dict) -> str | None:
    from qa_agent.graph import NODE_ORDERS, route_after_verify

    order = NODE_ORDERS[flow]
    if flow == "ask" and node == "verify":
        return route_after_verify(state)
    if node not in order:
        return None
    i = order.index(node)
    return order[i + 1] if i + 1 < len(order) else None


def _final_label(status: str) -> str:
    return f"Finished · {status.replace('_', ' ')}"


def _render_final(status: str, reason: str | None) -> None:
    if status == "halted":
        st.warning(reason or "The run was halted.", title="Halted")
        return
    text = {
        "answered": "Answered: the answer passed verification and the final check.",
        "verified": "The explanation passed the claim check.",
        "abstained": "The agent abstained.",
        "failed_verification": "Verification failed after the rewrite.",
    }.get(status, status.replace("_", " "))
    st.caption(f"{text} {reason}" if reason else text)


def start_run(
    question: str,
    *,
    page: str,
    cfg: RunConfig,
    flow: str = "ask",
    origin: str = "manual",
    extra_state: dict | None = None,
    rerun: bool = True,
) -> str | None:
    """Run the real pipeline for ``question`` and make it the current run.

    One ``st.status(type="step")`` per node, filled by render_step with the
    row the graph wrote to run_steps; a last step states the final status.
    A failure is shown in place (the run row already says failed) and never
    re-raised. rerun=True then reruns the page so it renders the persisted
    run (load_run); Demo passes rerun=False and renders it below.

    Returns the run id, or None when no run could be created.
    """
    from qa_agent.graph import compact_update, iter_pipeline
    from qa_agent.models import ModelUnavailableError

    res = resources()
    draft_model, verify_model = build_models(cfg)
    scholar = build_scholar(cfg)
    store = _WatchedStore(res.store)
    order_first = "plan"
    box: Any = st.status(_running_label(order_first), type="step", expanded=True)
    running = order_first
    folded: dict = {"question": question}
    events = iter_pipeline(
        question, draft_model, scholar, store, res.index, res.prompt_store,
        verify_model=verify_model, origin=origin, flow=flow, extra_state=extra_state,
    )
    try:
        for event in events:
            if event[0] == "node":
                _, node, update, elapsed = event
                step = store.last_step if store.last_step and store.last_step.get("node") == node else None
                if step is not None:
                    output, attempt = step.get("output") or {}, int(step.get("attempt") or 1)
                    model = step.get("model")
                else:  # the row could not be written: summarise the update itself
                    output = compact_update(node, update, folded)
                    attempt = 1
                    model = node_model_name(node, draft_model, verify_model)
                folded.update(update or {})
                with box:
                    render_step(node, output, attempt=attempt, elapsed_s=elapsed, model=model)
                box.update(label=step_label(node, attempt, elapsed, model), state="complete")
                running = _next_node(flow, node, folded)
                box = st.status(_running_label(running), type="step", expanded=True) if running else None
            elif event[0] == "final":
                _, _state, status = event
                run = store.get_run(store.run_id) if store.run_id else None
                reason = (run or {}).get("status_reason")
                target = box or st.status(_final_label(status), type="step", expanded=True)
                with target:
                    _render_final(status, reason)
                target.update(label=_final_label(status),
                              state="error" if status in ERROR_STATUSES else "complete")
                box = None
    except ModelUnavailableError as exc:
        _show_failure(box, store, running, draft_model, verify_model,
                      "Every model in the chain failed",
                      [f"{name}: {type(err).__name__}: {err}" for name, err in exc.attempts] or [str(exc)])
    except Exception as exc:  # the run row records the failure; show it in place
        logger.exception("Run for %r failed", question)
        _show_failure(box, store, running, draft_model, verify_model, type(exc).__name__, [str(exc)])
    finally:
        close = getattr(events, "close", None)
        if callable(close):
            close()  # a stopped script (BaseException) leaves the run "interrupted", never pending

    run_id = store.run_id
    if run_id is None:
        return None
    set_current_run(run_id)
    st.session_state[LAST_STARTED_KEY] = {"run_id": run_id, "page": page}
    if rerun:
        st.rerun()
    return run_id


# Nodes the graph runs on the verify (check) model (graph.StepRecorder.model_for).
_VERIFY_MODEL_NODES = frozenset({"plan", "verify", "final_check"})


def node_model_name(node: str, draft_model: Any, verify_model: Any) -> str | None:
    """The name of the model ``node`` runs on, for a rail step with no
    recorded row: plan, verify and final_check on the verify model, the
    rest on the draft model."""
    from qa_agent.graph import model_name

    return model_name(verify_model if node in _VERIFY_MODEL_NODES else draft_model)


def _show_failure(box: Any, store: _WatchedStore, running: str | None, draft_model: Any,
                  verify_model: Any, title: str, lines: list[str]) -> None:

    step = store.last_step if store.last_step and store.last_step.get("status") == "error" else None
    node = (step or {}).get("node") or running or "run"
    attempt = int((step or {}).get("attempt") or 1)
    elapsed = (step or {}).get("elapsed_s")
    model = (step or {}).get("model") or node_model_name(node, draft_model, verify_model)
    target = box or st.status(_NODE_TITLES.get(node, node), type="step", expanded=True)
    with target:
        st.error("\n\n".join(lines), title=title)
    target.update(label=step_label(node, attempt, elapsed, model, status="error"), state="error")


# ---------------------------------------------------------------------------
# Guardrail refusals: one notice for the Ask and Learn pages
# ---------------------------------------------------------------------------

CRISIS_TITLE = "Not a substitute for professional help"
REFUSED_TITLE = "This question was not sent"
SAFETY_TITLE = "Not answered"
WITHHELD_TITLE = "Answer withheld"


def refusal_notice(refusal: Any) -> None:
    """The notice for a guardrails.Refusal:

    - crisis (and a safety refusal in the self_harm category): the Guide
      page's crisis warning (title and icon) with the neutral Ask text,
      guardrails.ASK_CRISIS_STATEMENT (also for runs stored with the Guide
      text);
    - too long, empty, not English: what to change;
    - safety: the neutral refusal;
    - output check: the answer was withheld.
    """
    from qa_agent import guardrails

    if refusal.kind == "crisis" or (refusal.stage == "safety" and refusal.kind == "self_harm"):
        st.warning(guardrails.ASK_CRISIS_STATEMENT, title=CRISIS_TITLE, icon=":material/support:")
        if refusal.stage == "safety":
            st.info(guardrails.SAFETY_REFUSAL, icon=":material/block:")
        return
    if refusal.stage == "pre_model":
        st.warning(refusal.message, title=REFUSED_TITLE, icon=":material/edit_note:")
    elif refusal.stage == "safety":
        st.info(refusal.message, title=SAFETY_TITLE, icon=":material/block:")
    else:
        st.warning(f"The answer was withheld: {refusal.message}.", title=WITHHELD_TITLE,
                   icon=":material/shield:")


def guardrail_notice(view: RunView | None) -> bool:
    """A run a guardrail refused (guardrails.parse_refusal of its reason):
    refusal_notice alone, nothing of the machinery a page would show below.
    True when shown."""
    from qa_agent import guardrails

    if view is None or view.status != "abstained":
        return False
    refusal = guardrails.parse_refusal(view.status_reason)
    if refusal is None:
        return False
    refusal_notice(refusal)
    return True
