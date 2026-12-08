"""Paper & Ink: the design system of the QA Agent workbench and Demo.

DESIGN.md is the authority for every value; this module is its Python half.
The look lives in three files: ``.streamlit/config.toml`` (large surfaces,
widgets, alerts, tables, chart palettes), ``assets/paper_ink.css`` (the
``.pi-*`` classes and a few verified ``data-testid`` hooks, injected once per
run by :func:`inject_css`) and this module (tokens, one helper per
component, number formats and the Altair chart theme).

Conventions
-----------
* **All data is escaped here.** Every string that could come from a source,
  a model or a user passes through :func:`html.escape` inside the helper.
  Call sites pass raw text and never pre-escape. Text is truncated before it
  is escaped, never after.
* **Inline pieces return HTML strings** so they can be embedded in lists and
  other components: :func:`stamp`, :func:`tier_badge`, :func:`tier_pill`,
  :func:`mark`, :func:`verdict_badge`, :func:`ident`, :func:`state_chip`.
* **Block components render** with ``st.html`` and also return the HTML they
  rendered. Pass ``render=False`` to get the string only (for example to put
  it into an ``st.empty()`` placeholder with ``placeholder.html(...)``).
* Tiers are ``1``, ``2``, ``3`` or ``0``/``"bg"`` (Wikipedia background), the
  same integers as :mod:`qa_agent.evidence.tiers`. Verdicts are
  ``"supported"``, ``"contradicted"``, ``"not_found"`` (``"not found"`` is
  accepted) or ``"pending"``.
* Copy follows DESIGN.md, Labels and vocabulary: sentence case, uppercase
  only inside stamps, no metaphor words ("desk", "rail", "galley") in text a
  person reads.

Quick example::

    from qa_agent.console import ui

    ui.page_header("Answer review", deck="Mark each answer correct, partly correct or wrong.")
    ui.section("Claims", caption="Each claim is checked against the passage it cites.")
    ui.verdict_ledger(claims, run_id=run["id"])
    ui.budget_plate(models.claude_spend_summary())
"""

from __future__ import annotations

import html
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import streamlit as st

logger = logging.getLogger(__name__)

__all__ = [
    "ASSETS",
    "NIGHT_TOKENS",
    "OUTCOME_GROUP",
    "STAGES",
    "TOKENS",
    "altair_theme",
    "answer_block",
    "aside",
    "budget_plate",
    "claim_row",
    "empty_state",
    "evidence_mix",
    "fmt_count",
    "fmt_duration",
    "fmt_n_of_m",
    "fmt_rate",
    "fmt_retrieval_score",
    "fmt_score",
    "fmt_time",
    "fmt_usd",
    "gate_readouts",
    "gate_rule",
    "ident",
    "inject_css",
    "inject_theme",
    "is_night",
    "kicker",
    "logo_paths",
    "mark",
    "masthead",
    "metric_row",
    "outcome_ink",
    "page_header",
    "passage_card",
    "pipeline_rail",
    "plotly_layout",
    "prose",
    "read_column",
    "reference",
    "review_mark",
    "run_state",
    "seal",
    "section",
    "sidebar_brand",
    "source_name",
    "stamp",
    "stat_tile",
    "state_chip",
    "style_chart",
    "tier_badge",
    "tier_label",
    "tier_pill",
    "tokens",
    "tool_error_alert",
    "verdict_badge",
    "verdict_ledger",
]

ASSETS = Path(__file__).parent / "assets"
"""Folder holding ``paper_ink.css`` and the logo SVGs."""

STAGES: tuple[str, ...] = ("plan", "retrieve", "draft", "verify", "final_check")
"""The five pipeline steps of an answer, in order."""

STAGE_LABELS: dict[str, str] = {"final_check": "Final check"}
"""Rail labels that are not the step name capitalised."""

READ_KEY = "pi-read"
"""Key of the Read pages' measure container (``.st-key-pi-read`` in the CSS)."""

_STAGE_STATUSES = {"pending", "done", "active", "verified", "failed", "skipped", "locked"}
_DEFAULT_SUBS: dict[str, str] = {}
# Read pages print status words only, no counts (DESIGN.md, Pipeline rail).
_STATUS_WORDS = {
    "pending": "Waiting",
    "done": "Done",
    "active": "Running",
    "verified": "Done",
    "failed": "Failed",
    "skipped": "Skipped",
    "locked": "Locked",
}

# ---------------------------------------------------------------------------
# Tokens: the same hexes as DESIGN.md and the stylesheet, for charts and any
# code that cannot read CSS custom properties.
# ---------------------------------------------------------------------------

_DAY: dict[str, Any] = {
    "paper": "#F6F1E7",
    "manila": "#ECE4D4",
    "paper_2": "#ECE4D4",  # old name for manila
    "manila_deep": "#E2D8C3",
    "ink": "#1E1A15",
    "ink_press": "#221E19",
    "ink_soft": "#6A6056",
    "ink_disabled": "#8A8073",
    "rule": "rgba(128,112,88,.30)",
    "rule_strong": "rgba(128,112,88,.55)",
    "rule_control": "#93887A",
    "link": "#2A5A86",
    "pencil": "#C8502E",
    "pencil_text": "#A33D1C",
    "chart_neutral_2": "#8C8275",
    "on_solid": "#F6F1E7",
    "tier": {1: "#2E5E8C", 2: "#6B4C93", 3: "#9C4626", 0: "#6F665C", "bg": "#6F665C"},
    "verdict": {
        "supported": "#2A6F47",
        "contradicted": "#B33A26",
        "not_found": "#8F5A0E",
        "pending": "#6F665C",
    },
    # Answer review verdicts (Review, Analyze): the verdict inks.
    "review": {
        "correct": "#2A6F47",
        "partly_correct": "#8F5A0E",
        "wrong": "#B33A26",
    },
    "stage": {"done": "#1E1A15", "active": "#2E5E8C", "failed": "#B33A26", "locked": "#6F665C"},
    # Plain series: ink, then chart-neutral-2 (The Encoding-Only Rule).
    "categorical": ["#1E1A15", "#8C8275", "#4A4239", "#B3A894", "#6A6056", "#D2C7B2"],
    "sidebar": "#1C1915",
}

_NIGHT: dict[str, Any] = {
    "paper": "#1A1712",
    "manila": "#262118",
    "paper_2": "#262118",
    "manila_deep": "#302A1F",
    "ink": "#EDE5D6",
    "ink_press": "#3F74A8",
    "ink_soft": "#A89C8C",
    "ink_disabled": "#7A7062",
    "rule": "rgba(128,112,88,.30)",
    "rule_strong": "rgba(128,112,88,.55)",
    "rule_control": "#756A5A",
    "link": "#8DB4DC",
    "pencil": "#E07A5A",
    "pencil_text": "#E07A5A",
    "chart_neutral_2": "#8F8576",
    "on_solid": "#1A1712",
    "tier": {1: "#7FA9D4", 2: "#B39AD6", 3: "#E08A66", 0: "#A69B8D", "bg": "#A69B8D"},
    "verdict": {
        "supported": "#6FBF8A",
        "contradicted": "#E0735F",
        "not_found": "#D9A441",
        "pending": "#A69B8D",
    },
    "review": {
        "correct": "#6FBF8A",
        "partly_correct": "#D9A54A",
        "wrong": "#E07A66",
    },
    "stage": {"done": "#EDE5D6", "active": "#7FA9D4", "failed": "#E0735F", "locked": "#A69B8D"},
    "categorical": ["#EDE5D6", "#8F8576", "#C6BDA8", "#5E5547", "#A89C8C", "#4A4239"],
    "sidebar": "#121009",
}

TOKENS: dict[str, Any] = {"day": _DAY, "night": _NIGHT, **_DAY}
"""Design tokens as hex strings.

Top-level keys are the **day** values (``TOKENS["ink"]``, ``TOKENS["tier"][1]``,
``TOKENS["verdict"]["supported"]``); the night set is ``TOKENS["night"]``. Use
:func:`tokens` for the set of the active theme.
"""

NIGHT_TOKENS = """
/* Night tokens: appended only when st.context.theme.type is dark. */
:root {
  --paper: #1A1712; --manila: #262118; --manila-deep: #302A1F;
  --ink: #EDE5D6; --ink-press: #3F74A8; --ink-soft: #A89C8C; --ink-disabled: #7A7062;
  --rule-control: #756A5A; --link: #8DB4DC;
  --pencil: #E07A5A; --pencil-text: #E07A5A; --pencil-soft: rgba(224, 122, 90, 0.28);
  --tier-1: #7FA9D4; --tier-2: #B39AD6; --tier-3: #E08A66; --tier-bg: #A69B8D;
  --supported: #6FBF8A; --contradicted: #E0735F; --not-found: #D9A441; --pending: #A69B8D;
  --on-solid: #1A1712; --focus: #EDE5D6;
}
"""
"""CSS block that switches every token to its night value."""

OUTCOME_GROUP: dict[str, str] = {
    "answered": "supported",
    # Statuses of the retired post pipeline (runview.STATUS_ALIASES): answered.
    "awaiting_approval": "supported",
    "not_publishable": "supported",
    "approved": "supported",
    "verified": "supported",
    "abstained": "not_found",
    "halted": "not_found",
    "failed_verification": "contradicted",
    "failed": "contradicted",
    "failed_model_unavailable": "contradicted",
    "interrupted": "contradicted",
    "pending": "pending",
    "legacy": "pending",
}
"""Run status -> verdict ink key: the one outcome map every chart shares."""

_SOURCE_NAMES = {
    "openalex": "OpenAlex",
    "semantic_scholar": "Semantic Scholar",
    "semanticscholar": "Semantic Scholar",
    "s2": "Semantic Scholar",
    "europe_pmc": "Europe PMC",
    "europepmc": "Europe PMC",
    "core": "CORE",
    "arxiv": "arXiv",
    "wikipedia": "Wikipedia",
    "crossref": "Crossref",
    "library": "Library",
    "factcheck": "Fact Check Tools",
    "google_factcheck": "Fact Check Tools",
    "zenodo": "Zenodo",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    """Escape anything for HTML text or attribute context. ``None`` -> ''."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _emit(markup: str, render: bool) -> str:
    """Render ``markup`` with st.html when asked, and always return it."""
    if render:
        st.html(markup)
    return markup


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present key/attribute among ``names`` from a dict or object."""
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        elif hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _safe_href(url: Any) -> str | None:
    """``url`` when it is an http(s) URL or a same-page anchor, else None."""
    text = str(url or "").strip()
    if text.startswith("#"):
        return text
    if urlsplit(text).scheme.lower() in ("http", "https"):
        return text
    return None


def _cut(text: str, limit: int) -> str:
    """Shorten raw text at a word boundary and end it with an ellipsis."""
    if not limit or len(text) <= limit:
        return text
    head = text[: max(1, limit - 1)]
    space = head.rfind(" ")
    if space > limit * 0.6:
        head = head[:space]
    return head.rstrip(" ,;:.") + "…"


def _join_names(names: Sequence[str]) -> str:
    """"A", "A and B", "A, B and C"."""
    names = [n for n in names if n]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _tier_key(tier: Any) -> str:
    """Normalise a tier to one of the CSS classes ``t1``, ``t2``, ``t3``, ``bg``."""
    if isinstance(tier, bool) or tier is None:
        return "bg"
    if isinstance(tier, int):
        return {1: "t1", 2: "t2", 3: "t3"}.get(tier, "bg")
    text = str(tier).strip().lower().replace("tier", "").replace("-", "").replace(" ", "")
    if text in {"1", "t1", "peerreviewed", "peer", "scholarly", "textbook"}:
        return "t1"
    if text in {"2", "t2", "factcheck"}:
        return "t2"
    if text in {"3", "t3", "preprint"}:
        return "t3"
    return "bg"


_TIER_WORDS = {"t1": "T1 · Scholarly", "t2": "T2 · Fact-check", "t3": "T3 · Preprint", "bg": "Background"}
_TIER_SHORT = {"t1": "T1", "t2": "T2", "t3": "T3", "bg": "BG"}


def _verdict_key(verdict: Any) -> str:
    """Normalise a verdict to ``supported`` / ``contradicted`` / ``not_found`` / ``pending``."""
    text = str(verdict or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"supported", "support", "pass", "passed", "true"}:
        return "supported"
    if text in {"contradicted", "contradict", "refuted", "fail", "failed", "false"}:
        return "contradicted"
    if text in {"not_found", "notfound", "unknown", "unsupported", "abstain", "abstained"}:
        return "not_found"
    return "pending"


_VERDICT_LABEL = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "not_found": "Not found",
    "pending": "Pending",
}

_SIG = '<span class="pi-sig" aria-hidden="true"><i></i><i></i><i></i></span>'


def _fmt(value: Any, fmt: str | Callable[[Any], str] | None) -> str:
    """Format a readout value; fmt may be a format spec, a callable or None.

    Without ``fmt``: ratios (floats within [-1, 1]) as 2-decimal scores,
    other floats with a thousands separator and 2 decimals, ints with a
    thousands separator.
    """
    if value is None:
        return "—"
    try:
        if callable(fmt):
            return str(fmt(value))
        if fmt:
            return format(value, fmt)
        if isinstance(value, bool):
            return "✓" if value else "—"
        if isinstance(value, float):
            return f"{value:.2f}" if abs(value) <= 1 else f"{value:,.2f}"
        if isinstance(value, int):
            return f"{value:,}"
    except (TypeError, ValueError):
        pass
    return str(value)


# ---------------------------------------------------------------------------
# Number and text formats (DESIGN.md, Number and text formats)
# ---------------------------------------------------------------------------


def fmt_score(value: Any) -> str:
    """A quality score with 2 decimals ("0.96"); ``None`` -> "—"."""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def fmt_retrieval_score(value: Any) -> str:
    """A ranking score (RRF, BM25, cosine) to 3 significant figures ("0.0303")."""
    try:
        return f"{float(value):.3g}"
    except (TypeError, ValueError):
        return "—"


def fmt_rate(value: Any, total: Any = None) -> str:
    """A rate as a whole percent: ``fmt_rate(0.62)`` or ``fmt_rate(10, 16)`` -> "62%"."""
    try:
        ratio = float(value) / float(total) if total is not None else float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return "—"
    return f"{round(ratio * 100):d}%"


def fmt_count(n: Any, word: str | None = None, plural: str | None = None) -> str:
    """A count with a thousands separator, optionally with a pluralised noun.

    ``fmt_count(18393)`` -> "18,393"; ``fmt_count(1, "error")`` -> "1 error";
    ``fmt_count(6, "error")`` -> "6 errors"; ``fmt_count(2, "query", "queries")``.
    """
    try:
        number = int(n)
    except (TypeError, ValueError):
        return "—"
    text = f"{number:,}"
    if word:
        text += " " + (word if number == 1 else (plural or word + "s"))
    return text


def fmt_n_of_m(n: Any, m: Any, verb: str | None = None) -> str:
    """"10 of 16" or, with a verb, "10 of 16 succeeded"."""
    text = f"{fmt_count(n)} of {fmt_count(m)}"
    return f"{text} {verb}" if verb else text


def fmt_duration(seconds: Any) -> str:
    """"59.6 s"; over 120 s "2 min 5 s"; ``None`` -> "—"."""
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if s > 120:
        minutes, rest = divmod(int(round(s)), 60)
        return f"{minutes} min {rest} s" if rest else f"{minutes} min"
    return f"{s:.1f} s"


def fmt_time(value: Any) -> str:
    """"3 Dec 2026, 10:01" from a datetime, a date or an ISO string (shown in UTC)."""
    if value in (None, ""):
        return "—"
    dt: datetime | None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        return f"{value.day} {value:%b %Y}"
    else:
        try:
            dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return str(value)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return f"{dt.day} {dt:%b %Y, %H:%M}"


_LIB_PART_WORDS = {
    "lec": "Lecture", "lecture": "Lecture", "lesson": "Lesson", "lab": "Lab", "chapter": "Chapter",
    "ch": "Chapter", "note": "Notes", "notes": "Notes", "week": "Week", "part": "Part", "unit": "Unit",
}
_LIB_PART_RE = re.compile(r"(lecture|lesson|chapter|notes?|week|part|unit|lec|lab|ch)[\s_-]*(\d+)$", re.I)
_LIB_HASH_RE = re.compile(r"^[0-9a-f]{16,}_", re.I)
_LIB_EXT_RE = re.compile(r"\.(pdf|html?|ipynb|md|txt)$", re.I)


def readable_title(title: Any, source: Any = None) -> str:
    """A library passage's stored title without its file name.

    "MIT 6.006 Introduction to Algorithms - 6d1ae…_MIT6_006S20_lec3.pdf"
    -> "MIT 6.006 Introduction to Algorithms · Lecture 3". Titles from other
    sources, and library titles whose section is not a file name, come back
    unchanged.
    """
    text = str(title or "")
    if str(source or "").strip().lower() != "library":
        return text
    name, sep, section = text.rpartition(" - ")
    if not sep or not name.strip():
        return text
    raw = section.strip()
    stem = _LIB_EXT_RE.sub("", raw)
    is_file = stem != raw or bool(_LIB_HASH_RE.match(stem))
    stem = _LIB_HASH_RE.sub("", stem)
    m = _LIB_PART_RE.search(stem)
    if m:
        return f"{name.strip()} · {_LIB_PART_WORDS[m.group(1).lower()]} {int(m.group(2))}"
    if is_file:
        words = re.sub(r"[_\-]+", " ", stem).strip()
        return f"{name.strip()} · {words[:1].upper() + words[1:]}" if words else name.strip()
    return text


def source_name(source: Any) -> str:
    """The display name of a source key ("semantic_scholar" -> "Semantic Scholar")."""
    raw = str(source or "").strip()
    return _SOURCE_NAMES.get(raw.lower(), raw)


def tier_label(tier: Any, source: Any = None) -> str:
    """The one tier wording: "T1 · Scholarly", "T1 · Textbook", "T2 · Fact-check",
    "T3 · Preprint" or "Background". Stamp text = table text = legend text."""
    key = _tier_key(tier)
    if key == "t1" and str(source or "").strip().lower() == "library":
        return "T1 · Textbook"
    return _TIER_WORDS[key]


# ---------------------------------------------------------------------------
# Theme plumbing
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_css() -> str:
    return (ASSETS / "paper_ink.css").read_text(encoding="utf-8")


def is_night() -> bool:
    """True when the active Streamlit theme is dark.

    ``st.context.theme.type`` can be ``None`` on a session's first run and
    one rerun stale after a Settings toggle; both resolve to the day theme.
    """
    try:
        return st.context.theme.type == "dark"
    except Exception:  # bare mode, tests, or a very old runtime
        return False


def tokens() -> dict[str, Any]:
    """The token set for the active theme (``TOKENS["night"]`` or ``TOKENS["day"]``)."""
    return _NIGHT if is_night() else _DAY


def logo_paths() -> tuple[str, str]:
    """``(image, icon_image)`` for ``st.logo``.

    The full logo sits in the ink sidebar, so it is always cream. The small
    mark shows in the header on paper when the sidebar is closed (and is the
    only logo in public mode), so it is ink by day and cream at night.
    """
    mark = "seal_mark.svg" if is_night() else "seal_mark_ink.svg"
    return str(ASSETS / "seal.svg"), str(ASSETS / mark)


def inject_css() -> None:
    """Load the Paper & Ink stylesheet once per script run.

    Reads ``assets/paper_ink.css`` (cached per process), appends
    :data:`NIGHT_TOKENS` when the active theme is dark, and emits one
    style-only ``st.html`` (it takes no space). Idempotent per run, so a
    page may call it defensively when it runs outside the shell.
    """
    if _already_injected_this_run():
        return
    css = _load_css() + (NIGHT_TOKENS if is_night() else "")
    # The browser-side sanitizer drops the whole block when the CSS holds a
    # literal opening style tag, and a closing one would end it early. "\\3c "
    # is the CSS escape for "<": inert in comments, valid inside strings.
    css = css.replace("<", "\\3c ")
    st.html("<style>" + css + "</style>")


inject_theme = inject_css
"""Alias of :func:`inject_css`."""


def _already_injected_this_run() -> bool:
    """Per-run guard: marks the run on the script-run context and reports a repeat."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx(suppress_warning=True)
        if ctx is None:
            return False
        if getattr(ctx, "_pi_css_run", None) is ctx.cursors:
            return True
        ctx._pi_css_run = ctx.cursors  # type: ignore[attr-defined]
        return False
    except Exception:
        return False


def read_column() -> Any:
    """The Read pages' measure: ``st.container(key="pi-read")``, 48rem wide and centred.

    The shell wraps Demo, Learn and Guide in it, so a page needs it only
    when it renders outside the shell.

    Example::

        with ui.read_column():
            page.run()
    """
    return st.container(key=READ_KEY)


# ---------------------------------------------------------------------------
# Charts: Altair is the one engine (DESIGN.md, Charts)
# ---------------------------------------------------------------------------


def altair_theme() -> dict[str, Any]:
    """The shared Altair config for the active theme, as a Vega-Lite ``config`` dict.

    Transparent background; axis labels and titles in Fira Sans 12 px
    ``ink-soft``; gridlines ``rule``; no domain line; at most 6 ticks on a
    quantitative axis; plain series in ink, then chart-neutral-2.
    """
    t = tokens()
    axis = {
        "labelFont": "Fira Sans", "titleFont": "Fira Sans",
        "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 600,
        "labelColor": t["ink_soft"], "titleColor": t["ink_soft"],
        "gridColor": t["rule"], "tickColor": t["rule"], "domain": False,
        "labelLimit": 180, "tickCount": 6,
    }
    return {
        "background": "transparent",
        "font": "Fira Sans",
        "view": {"stroke": None},
        "axis": axis,
        "legend": {"labelFont": "Fira Sans", "titleFont": "Fira Sans", "labelFontSize": 12,
                   "titleFontSize": 12, "labelColor": t["ink_soft"], "titleColor": t["ink_soft"],
                   "labelLimit": 220},
        "title": {"font": "Fira Sans", "fontSize": 13, "fontWeight": 600, "color": t["ink"], "anchor": "start"},
        "range": {"category": list(t["categorical"])},
        "mark": {"color": t["ink"]},
        "bar": {"color": t["ink"]},
        "line": {"color": t["ink"], "strokeWidth": 2},
        "point": {"color": t["ink"], "filled": True},
        "text": {"font": "Fira Sans", "fontSize": 12, "color": t["ink"]},
    }


def style_chart(chart: Any, *, height: int = 220) -> Any:
    """Apply :func:`altair_theme` and a minimum height of 180 px to an Altair chart.

    Example::

        chart = alt.Chart(df).mark_bar().encode(x="day:T", y="runs:Q")
        st.altair_chart(ui.style_chart(chart), width="stretch")
    """
    theme = altair_theme()
    chart = chart.properties(height=max(180, int(height)))
    return (
        chart.configure(background=theme["background"], font=theme["font"])
        .configure_axis(**theme["axis"])
        .configure_legend(**theme["legend"])
        .configure_title(**theme["title"])
        .configure_view(**theme["view"])
        .configure_range(category=theme["range"]["category"])
        .configure_mark(**theme["mark"])
        .configure_bar(**theme["bar"])
        .configure_line(**theme["line"])
        .configure_point(**theme["point"])
        .configure_text(**theme["text"])
    )


def gate_rule(value: float, label: str | None = None, *, axis: str = "y") -> Any:
    """A dashed red-pencil gate line with its label at the right end, outside the data.

    Layer it over a chart before :func:`style_chart`::

        base = alt.Chart(df).mark_line().encode(x="day:T", y="faithfulness:Q")
        st.altair_chart(ui.style_chart(alt.layer(base, *ui.gate_rule(0.95, "gate 0.95"))))

    Returns a list of Altair layers (the rule, and the label when given).
    """
    import altair as alt
    import pandas as pd

    t = tokens()
    data = pd.DataFrame({"gate": [float(value)], "label": [label or ""]})
    enc = {axis: alt.Y("gate:Q") if axis == "y" else alt.X("gate:Q")}
    rule = alt.Chart(data).mark_rule(color=t["pencil"], strokeDash=[4, 3], strokeWidth=1.5).encode(**enc)
    layers = [rule]
    if label:
        if axis == "y":
            text = alt.Chart(data).mark_text(align="left", dx=6, baseline="middle", color=t["pencil_text"],
                                             fontSize=12, font="Fira Sans").encode(
                y=alt.Y("gate:Q"), x=alt.XValue(alt.ExprRef("width")), text="label:N")
        else:
            text = alt.Chart(data).mark_text(align="center", dy=-6, baseline="bottom", color=t["pencil_text"],
                                             fontSize=12, font="Fira Sans").encode(
                x=alt.X("gate:Q"), y=alt.YValue(0), text="label:N")
        layers.append(text)
    return layers


def outcome_ink(status: Any) -> str:
    """The verdict ink (hex, active theme) for a run status, via :data:`OUTCOME_GROUP`."""
    key = OUTCOME_GROUP.get(str(status or "").strip().lower(), "pending")
    return tokens()["verdict"][key]


def plotly_layout(**overrides: Any) -> dict[str, Any]:
    """Deprecated: Altair is the one chart engine (use :func:`style_chart`).

    Kept so existing Plotly figures still sit on the paper until they move.
    """
    t = tokens()
    layout: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Fira Sans, Segoe UI, system-ui, sans-serif", "color": t["ink"], "size": 12},
        "title_font": {"family": "Fira Sans, Segoe UI, system-ui, sans-serif", "color": t["ink"], "size": 13},
        "colorway": t["categorical"],
        "margin": {"l": 8, "r": 8, "t": 36, "b": 8},
        "xaxis": {"gridcolor": t["rule"], "linecolor": t["rule"], "zerolinecolor": t["rule"],
                  "tickfont": {"color": t["ink_soft"], "size": 12}},
        "yaxis": {"gridcolor": t["rule"], "linecolor": t["rule"], "zerolinecolor": t["rule"],
                  "tickfont": {"color": t["ink_soft"], "size": 12}, "nticks": 6},
        "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"color": t["ink_soft"], "size": 12}},
    }
    layout.update(overrides)
    return layout


# ---------------------------------------------------------------------------
# Inline pieces (return HTML)
# ---------------------------------------------------------------------------


def stamp(
    tier: Any,
    source: str | None = None,
    year: int | str | None = None,
    *,
    compact: bool = False,
    tilt: str | None = None,
    label: str | None = None,
    peer_reviewed: bool = False,
) -> str:
    """Provenance stamp for a record; returns HTML.

    Tier is encoded by fill, border style and signal bars as well as colour:
    T1 a solid stamp with three bars, T2 an outlined double rule with two,
    T3 dashed with one, Background dotted with none. The words are
    :func:`tier_label`'s ("T1 · Scholarly", "T1 · Textbook" for the library,
    "T2 · Fact-check", "T3 · Preprint", "Background"). ``peer_reviewed=True``
    adds a "Peer-reviewed" second line; pass it only when the record's type or
    venue says so, never from the tier alone. ``source`` and ``year`` sit
    beside the stamp in Small ("OpenAlex · 2017"). ``compact=True`` gives the
    one-line tier pill for dense lists. ``label`` replaces the tier words (a
    count in a legend). ``tilt`` is accepted and ignored: nothing is rotated.

    Example::

        st.html(ui.stamp(1, "openalex", 2017))
        st.html(" ".join(ui.stamp(p.tier, p.source, compact=True) for p in passages))
    """
    del tilt  # The Upright Rule
    key = _tier_key(tier)
    words = label if label is not None else tier_label(key, source)
    title = tier_label(key, source) + (" · Peer-reviewed" if peer_reviewed else "")
    classes = f"pi-stamp {key}" + (" compact" if compact else "")
    second = "<small>Peer-reviewed</small>" if peer_reviewed and not compact else ""
    body = (f'<span class="{classes}" title="{_esc(title)}">'
            f'<span class="pi-stamp-l">{_SIG}{_esc(words)}</span>{second}</span>')
    beside = " · ".join(_esc(x) for x in (source_name(source) if source else None, year) if x not in (None, ""))
    if not beside:
        return body
    return f'<span class="pi-prov">{body}<span class="pi-src">{beside}</span></span>'


def tier_pill(tier: Any, source: str | None = None) -> str:
    """The compact one-line tier pill (on paper only); returns HTML."""
    return stamp(tier, source, compact=True)


def tier_badge(tier: Any, source: str | None = None) -> str:
    """Alias of :func:`tier_pill`, kept for existing callers."""
    return tier_pill(tier, source)


def mark(verdict: Any, text: str | None = None) -> str:
    """Proofreader's mark: a glyph (✓ ✕ ? …) and a word in the verdict ink; returns HTML.

    The glyph and the word always appear together, so colour is never the
    only signal. ``text`` replaces the verdict word ("Used in draft", a count).

    Example::

        st.html(ui.mark("supported") + " " + ui.mark("not_found"))
    """
    key = _verdict_key(verdict)
    body = _esc(text) if text is not None else _esc(_VERDICT_LABEL[key])
    return f'<span class="pi-mark {key}">{body}</span>'


def verdict_badge(verdict: Any) -> str:
    """Alias of :func:`mark` with the verdict's own word."""
    return mark(verdict)


_KIND_LABEL = {
    "doi": "DOI", "run": "Run", "trace": "Trace", "passage": "Passage", "session": "Session",
    "resource": "Resource", "link": "Link", "url": "Link", "v": "v", "eval": "Eval run",
    "post": "Post", "claim": "Claim", "chunk": "Chunk", "dataset": "Dataset",
}
_KIND_SHORT = {"run": 8, "trace": 8, "session": 8, "passage": 12}


def _link_text(url: str) -> str:
    """"en.wikipedia.org › Binary_search" for a URL."""
    parts = urlsplit(url)
    path = parts.path.strip("/")
    host = parts.netloc or url
    return f"{host} › {path}" if path else host


def ident(value: Any, kind: str = "doi", *, href: str | None = None, short: int | None = None) -> str:
    """Mono identifier chip with a sentence-case kind prefix; returns HTML.

    ``kind``: ``doi`` (links to doi.org), ``run``/``trace`` (8 characters),
    ``passage`` (12), ``link`` (shows "host › path" and links to the URL),
    or any other word, shown capitalised. The full value is in ``title``;
    the chip truncates with an ellipsis rather than widen its row.

    Example::

        st.html(ui.ident("10.48550/arXiv.1706.03762"))
        st.html(ui.ident(run_id, "run"))
        st.html(ui.ident("https://en.wikipedia.org/wiki/Binary_search", "link"))
    """
    raw = "" if value is None else str(value).strip()
    kind_l = kind.strip().lower()
    if short is None:
        short = _KIND_SHORT.get(kind_l)
    shown = raw[:short] if short and len(raw) > short else raw
    if kind_l == "doi" and raw:
        doi = raw
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:", "DOI:"):
            if doi.startswith(prefix):
                doi = doi[len(prefix):]
        shown = doi
        href = href or "https://doi.org/" + doi
    elif kind_l in ("link", "url") and _safe_href(raw):
        shown = _link_text(raw)
        href = href or raw
    label = _KIND_LABEL.get(kind_l, kind.strip().capitalize())
    inner = f'<span class="pi-kind">{_esc(label)}</span>{_esc(shown)}'
    attrs = f'class="pi-id" data-kind="{_esc(kind_l)}" title="{_esc(raw)}"'
    safe = _safe_href(href) if href else None
    if safe:
        target = "" if safe.startswith("#") else ' target="_blank" rel="noopener"'
        return f'<a {attrs} href="{_esc(safe)}"{target}>{inner}</a>'
    return f"<span {attrs}>{inner}</span>"


# ---------------------------------------------------------------------------
# Run state and the title row
# ---------------------------------------------------------------------------


def run_state() -> dict[str, Any]:
    """What a run started now would meet: ``{"killed": bool, "claude": ClaudeSpend | None}``.

    ``killed`` is the Monitor control OR KILL_SWITCH in .env
    (``graph.kill_switch_on``), falling back to the environment alone when
    the store cannot be read. ``claude`` is ``models.claude_spend_summary()``
    (today's Claude spend, cap and headroom; it never raises), None only if
    the models module cannot be imported.
    """
    from qa_agent.config import get_settings

    state: dict[str, Any] = {"killed": bool(get_settings().control.kill_switch), "claude": None}
    try:
        from qa_agent.console.runs import resources
        from qa_agent.graph import kill_switch_on

        state["killed"] = kill_switch_on(resources().store)
    except Exception as exc:  # noqa: BLE001 - the chip must never break a page
        logger.debug("run_state fell back to the environment: %s", exc)
    try:
        from qa_agent.models import claude_spend_summary

        state["claude"] = claude_spend_summary()
    except Exception as exc:  # noqa: BLE001
        logger.debug("run_state could not read the Claude budget: %s", exc)
    return state


def fmt_usd(value: Any) -> str:
    """"$0.42"; "$0.004" under a cent; "—" when not a number."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"${v:,.3f}" if 0 < abs(v) < 0.01 else f"${v:,.2f}"


def state_chip(state: Mapping[str, Any] | None = None) -> str:
    """The one state chip of a screen; returns HTML.

    "Kill switch on" as a solid contradicted chip when the kill switch is
    on. Otherwise the Claude budget in pencil: "Claude $0.42 of $3.00"
    while Claude answers first; "Claude budget used · free models" (in
    not-found ink) once today's headroom is below the run reserve; "Free
    models" when Claude is off; "Offline models" when mock models are on.
    ``state`` defaults to :func:`run_state`.
    """
    state = state if state is not None else run_state()
    if state.get("killed"):
        return '<span class="pi-chip killed" role="status">Kill switch on</span>'
    spend = state.get("claude")
    if spend is None:
        return '<span class="pi-chip" role="status">Free models</span>'
    spent, cap = _get(spend, "spent_usd", default=0.0), _get(spend, "cap_usd", default=0.0)
    title = f' title="Claude spend today (UTC): {_esc(fmt_usd(spent))} of {_esc(fmt_usd(cap))}"'
    if _get(spend, "primary", default=False):
        return (f'<span class="pi-chip" role="status"{title}>Claude {_esc(fmt_usd(spent))} '
                f'of {_esc(fmt_usd(cap))}</span>')
    if _get(spend, "active", default=False):
        return f'<span class="pi-chip low" role="status"{title}>Claude budget used · free models</span>'
    if (os.getenv("QA_AGENT_MOCK_MODELS") or "").strip().lower() in ("1", "true", "yes"):
        return '<span class="pi-chip" role="status">Offline models</span>'
    return '<span class="pi-chip" role="status">Free models</span>'


def page_header(
    title: str,
    subtitle: str | None = None,
    eyebrow: str | None = None,
    *,
    deck: str | None = None,
    chip: bool | str = True,
    render: bool = True,
) -> str:
    """The title row of an Operate (and Learn, Guide) page.

    The h1 in Headline at left, the state chip right-aligned on the same row,
    the 3 px double rule under both, then the optional deck: one sentence,
    only where it adds what the title does not say. ``subtitle`` is the old
    name of ``deck``. ``eyebrow`` is accepted and ignored: no label sits above
    a heading. ``chip=True`` shows :func:`state_chip`; ``False`` hides it;
    a string is used as the chip HTML.

    Example::

        ui.page_header("Answer review", deck="Mark each answer correct, partly correct or wrong.")
    """
    del eyebrow  # no eyebrow above a heading (DESIGN.md, Title row)
    deck = deck if deck is not None else subtitle
    if chip is True:
        chip_html = state_chip()
    elif chip:
        chip_html = str(chip)
    else:
        chip_html = ""
    deck_html = f'<p class="pi-deck">{_esc(deck)}</p>' if deck else ""
    markup = (f'<header class="pi-header"><div class="pi-titlerow"><h1>{_esc(title)}</h1>{chip_html}</div>'
              f"{deck_html}</header>")
    return _emit(markup, render)


def kicker(section: str, page: str, note: str | None = None, alert: bool = False, *, render: bool = True) -> str:
    """Deprecated: the eyebrow above a title is gone (DESIGN.md, change 3).

    The run state it carried is now :func:`state_chip` on the title row
    (:func:`page_header`). Renders nothing and returns "".
    """
    del section, page, note, alert, render
    return ""


_MASTHEAD_SUB = ("Answers research questions from cited papers and textbooks. "
                 "Every claim is checked against the passage it cites.")


def masthead(mode: str | None = None, *, title: str = "QA Agent", subtitle: str = _MASTHEAD_SUB,
             strap: str | None = None, render: bool = True) -> str:
    """The Demo page's h1 in Display, the double rule and one plain sub-line.

    The sub-line is the one place on Ask that states the checking rule.
    ``mode`` and ``strap`` are accepted and ignored (no strap of capitals, no
    run state on the public page).

    Example::

        ui.masthead()
    """
    del mode, strap
    markup = (f'<header class="pi-masthead"><h1 class="pi-title">{_esc(title)}</h1>'
              f'<p class="pi-sub">{_esc(subtitle)}</p></header>')
    return _emit(markup, render)


def section(title: str, caption: str | None = None, *, render: bool = True) -> str:
    """Section head: an h2 in Title on a hairline, with an optional caption.

    A caption states a rule the reader needs (a gate, a formula, a filter, a
    window); it never describes layout or sort order.

    Example::

        ui.section("Gate metrics", caption="Gates are set in evals/gates.yaml.")
    """
    cap = f'<span class="pi-cap">{_esc(caption)}</span>' if caption else ""
    markup = f'<div class="pi-section"><h2>{_esc(title)}</h2>{cap}</div>'
    return _emit(markup, render)


def empty_state(title: str, hint: str | None = None, *, render: bool = True) -> str:
    """A dashed box with a serif title naming what is missing and one line on the next step.

    Example::

        ui.empty_state("No explanations yet", "Pick a topic above and press Explain topic.")
    """
    hint_html = f'<span class="pi-empty-h">{_esc(hint)}</span>' if hint else ""
    markup = f'<div class="pi-empty"><span class="pi-empty-t">{_esc(title)}</span>{hint_html}</div>'
    return _emit(markup, render)


def sidebar_brand(name: str = "QA Agent",
                  purpose: str = "Answers that cite stored passages and verify every claim.",
                  safety: str | None = None, *, render: bool = False) -> str:
    """Deprecated: the sidebar holds the logo and the nav only (DESIGN.md, Navigation).

    Returns a plain name-and-purpose block; it renders only when a caller
    passes ``render=True``. ``safety`` is ignored (the state chip owns it).
    """
    del safety
    markup = (f'<div class="pi-empty"><span class="pi-empty-t">{_esc(name)}</span>'
              f'<span class="pi-empty-h">{_esc(purpose)}</span></div>')
    return _emit(markup, render)


# ---------------------------------------------------------------------------
# Evidence and verdicts
# ---------------------------------------------------------------------------


def evidence_mix(counts: Mapping[Any, int], *, label: str = "Evidence", render: bool = True) -> str:
    """Deprecated on Demo (the seal replaced it). A one-line count of cited passages per tier."""
    order = ["t1", "t2", "t3", "bg"]
    merged: dict[str, int] = {}
    for tier, n in counts.items():
        key = _tier_key(tier)
        merged[key] = merged.get(key, 0) + int(n or 0)
    parts = [f"<span>{_esc(label)}</span>"]
    for key in order:
        n = merged.get(key, 0)
        if n:
            parts.append(stamp(key, compact=True))
            parts.append(f'<span class="pi-n">{n:,}</span>')
    if len(parts) == 1:
        parts.append('<span class="pi-n">0</span>')
    return _emit(f'<div class="pi-mix">{"".join(parts)}</div>', render)


def passage_card(
    text: str,
    source: str | None = None,
    tier: Any = None,
    *,
    score: float | None = None,
    passage_id: str | None = None,
    title: str | None = None,
    year: int | str | None = None,
    used: bool = False,
    max_chars: int = 420,
    score_label: str = "score",
    peer_reviewed: bool = False,
    render: bool = True,
) -> str:
    """A retrieved passage: header line, serif title, italic quote, score at right.

    The header holds the tier pill, the source (and year), the passage id
    chip and, with ``used=True``, a "Used in draft" mark. The score is a
    ranking internal: 3 significant figures in Mono Small; without one the
    cell reads "—" / "not ranked", so every card keeps the same grid. Long
    text is cut at a word boundary at ``max_chars``.

    Example::

        ui.passage_card(p.text, p.source, p.tier, score=p.rrf_score,
                        passage_id=p.id, title=p.title, year=p.year, used=p.cited)
    """
    # Some sources (library HTML pages) store entities such as "&lt;"; decode
    # them once so the escape below shows "<" rather than the literal entity.
    body = _cut(html.unescape(str(text or "")), max_chars)
    head = [stamp(tier if tier is not None else "bg", source, year, compact=True, peer_reviewed=peer_reviewed)]
    if passage_id:
        head.append(ident(passage_id, "passage"))
    if used:
        head.append(mark("supported", "Used in draft"))
    title_html = f'<div class="pi-passage-t">{_esc(title)}</div>' if title else ""
    if score is None:
        score_html = '<div class="pi-score">—<small>not ranked</small></div>'
    else:
        score_html = f'<div class="pi-score">{_esc(fmt_retrieval_score(score))}<small>{_esc(score_label)}</small></div>'
    markup = (
        f'<div class="pi-passage{" used" if used else ""}">'
        f'<div class="pi-passage-h">{"".join(head)}</div>{score_html}{title_html}'
        f'<div class="pi-q">“{_esc(body)}”</div></div>'
    )
    return _emit(markup, render)


def _evidence_cell(evidence: Any, passage_id: Any, tag: str) -> str:
    """An evidence span in real quotation marks, or the dashed "No evidence span" box."""
    if evidence:
        chip = f" {ident(passage_id, 'passage')}" if passage_id else ""
        return f'<{tag} class="ev">“{_esc(evidence)}”{chip}</{tag}>'
    return f'<{tag} class="ev none"><span class="pi-none">No evidence span</span></{tag}>'


def claim_row(
    claim: str,
    verdict: Any,
    evidence: str | None = None,
    passage_id: str | None = None,
    *,
    n: int | None = None,
    render: bool = True,
) -> str:
    """One claims-ledger row outside a table: number, serif claim, verdict mark, evidence span.

    Use for a handful of claims inline; use :func:`verdict_ledger` for a run.
    """
    num = f"{n:02d}" if isinstance(n, int) else (_esc(n) if n is not None else "")
    markup = (
        '<div class="pi-claim">'
        f'<span class="n">{num}</span><span class="claim">{_esc(claim)}</span>{mark(verdict)}'
        f"{_evidence_cell(evidence, passage_id, 'span')}</div>"
    )
    return _emit(markup, render)


def verdict_ledger(claims: Iterable[Any], run_id: str | None = None, *, title: str = "Claims",
                   render: bool = True) -> str:
    """The claims ledger: a tally at the head, then numbered rows under a 2 px ink rule.

    Each claim may be a dict or an object; fields are read from the first
    present of ``claim``/``text``/``statement``, ``verdict``/``status``,
    ``evidence``/``evidence_span``/``span``/``quote`` and
    ``passage_id``/``source_id``/``passage``. The tally reads
    "4 supported · 0 contradicted · 0 not found". Rows become cards under
    640 px.

    Example::

        ui.verdict_ledger(run["claims"], run_id=run["id"])
    """
    rows: list[str] = []
    tally = {"supported": 0, "contradicted": 0, "not_found": 0, "pending": 0}
    for i, c in enumerate(claims, 1):
        text = _get(c, "claim", "text", "statement", default=c if isinstance(c, str) else "")
        key = _verdict_key(_get(c, "verdict", "status", default="pending"))
        tally[key] += 1
        evidence = _get(c, "evidence", "evidence_span", "span", "quote")
        pid = _get(c, "passage_id", "source_id", "passage")
        rows.append(
            f'<tr><td class="n">{i:02d}</td><td class="claim">{_esc(text)}</td>'
            f"<td>{mark(key)}</td>{_evidence_cell(evidence, pid, 'td')}</tr>"
        )
    head_id = f" {ident(run_id, 'run')}" if run_id else ""
    words = [f"{tally['supported']:,} supported", f"{tally['contradicted']:,} contradicted",
             f"{tally['not_found']:,} not found"]
    if tally["pending"]:
        words.append(f"{tally['pending']:,} pending")
    if not rows:
        rows.append('<tr><td class="n"></td><td class="claim" colspan="3">No claims recorded.</td></tr>')
    markup = (
        f'<div class="pi-ledger-head"><span>{_esc(title)}{head_id}</span>'
        f'<span class="pi-tally">{" · ".join(words)}</span></div>'
        '<table class="pi-ledger"><thead><tr><th scope="col">#</th><th scope="col">Claim</th>'
        '<th scope="col">Verdict</th><th scope="col">Evidence span</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )
    return _emit(markup, render)


def reference(
    n: int | str,
    title: str,
    tier: Any,
    *,
    venue: str | None = None,
    year: int | str | None = None,
    doi: str | None = None,
    cited_by: int | None = None,
    source: str | None = None,
    url: str | None = None,
    peer_reviewed: bool = False,
    render: bool = True,
) -> str:
    """A numbered bibliography entry: [n] in Mono, the title in serif, then
    tier pill · source · venue · year · DOI (or link) chip · citation count.

    A numeric ``n`` gives the row the anchor ``ref-n``, so an "[n]" in the
    answer links to it (:func:`answer_block` writes those links).

    Example::

        ui.reference(3, "Attention is all you need", 1, venue="NeurIPS", year=2017,
                     doi="10.48550/arXiv.1706.03762", cited_by=120431, source="openalex")
    """
    meta = [stamp(tier, source, compact=True, peer_reviewed=peer_reviewed)]
    where = " · ".join(_esc(x) for x in (venue, year) if x not in (None, ""))
    if where:
        meta.append(f"<span>{where}</span>")
    if doi:
        meta.append(ident(doi, "doi"))
    elif url and _safe_href(url):
        meta.append(ident(url, "link"))
    if cited_by is not None:
        try:
            meta.append(f"<span>Cited by {int(cited_by):,}</span>")
        except (TypeError, ValueError):
            pass
    is_num = str(n).strip().isdigit()
    num = f"[{_esc(n)}]" if is_num else _esc(n)
    anchor = f' id="ref-{_esc(str(n).strip())}"' if is_num else ""
    markup = (
        f'<div class="pi-ref"{anchor}><div class="pi-ref-n">{num}</div>'
        f'<div class="pi-ref-t">{_esc(readable_title(title, source))}</div>'
        f'<div class="pi-ref-m">{"".join(meta)}</div></div>'
    )
    return _emit(markup, render)


# ---------------------------------------------------------------------------
# Pipeline and gates
# ---------------------------------------------------------------------------


def pipeline_rail(
    stages: Mapping[str, str] | Sequence[str] | None = None,
    current: str | None = None,
    subs: Mapping[str, str] | None = None,
    *,
    mode: str = "operate",
    render: bool = True,
) -> str:
    """The five pipeline steps of an answer joined by a hairline.

    Drive it with ``stages`` as a mapping of step -> status (``pending``,
    ``done``, ``active``, ``verified``, ``failed``, ``skipped``,
    ``locked``), or with ``current`` (earlier steps done, it active, later
    ones pending; a sequence in ``stages`` lists steps already done).

    ``mode="operate"``: each sub-line says one fact from ``subs`` that no
    tile or table on the same screen repeats ("12 kept of 34").
    ``mode="read"`` (Ask,
    Learn): the sub-lines are status words only ("Done", "Running",
    "Waiting", "Skipped", "Failed", "Locked") and ``subs`` is ignored.
    Becomes a vertical list under 640 px.

    Example::

        slot = st.empty()
        slot.html(ui.pipeline_rail(current="retrieve", mode="read", render=False))
    """
    states: dict[str, str] = {s: "pending" for s in STAGES}
    if isinstance(stages, Mapping):
        for name, status in stages.items():
            name_l = str(name).lower()
            status_l = str(status).lower()
            if name_l in states and status_l in _STAGE_STATUSES:
                states[name_l] = status_l
    else:
        done = {str(s).lower() for s in (stages or ())}
        if current:
            cur = str(current).lower()
            if cur in STAGES:
                idx = STAGES.index(cur)
                done.update(STAGES[:idx])
                states[cur] = "active"
        for name in done:
            if name in states:
                states[name] = "done"
    read = str(mode).lower() == "read"
    sub_map = {} if read else {**_DEFAULT_SUBS, **{str(k).lower(): v for k, v in (subs or {}).items()}}
    stops = []
    for name in STAGES:
        status = states[name]
        word = _STATUS_WORDS[status]
        sub = word if read else sub_map.get(name)
        sub_html = f'<span class="pi-sub">{_esc(sub)}</span>' if sub else ""
        cls = f" {status}" if status != "pending" else ""
        label = STAGE_LABELS.get(name, name.capitalize())
        stops.append(f'<li class="pi-stop{cls}" aria-label="{_esc(label)}: {_esc(word)}">{_esc(label)}{sub_html}</li>')
    markup = f'<ol class="pi-rail{" read" if read else ""}" aria-label="Pipeline steps">{"".join(stops)}</ol>'
    return _emit(markup, render)


def _gate_result(value: Any, gate: Any, higher_is_better: bool) -> bool | None:
    """True (pass), False (fail) or None (no gate or no numeric value)."""
    if gate is None or value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v >= gate if higher_is_better else v <= gate


def stat_tile(
    label: str,
    value: Any,
    *,
    gate: float | None = None,
    higher_is_better: bool = True,
    fmt: str | Callable[[Any], str] | None = None,
    note: str | None = None,
    scale: float = 1.0,
) -> str:
    """One readout tile as HTML: 2 px ink rule, Label, Figure value, gauge, gate line.

    With ``gate`` the value and a 3 px gauge (tick at the gate) turn
    supported green on a pass and contradicted red on a fail, and the gate
    line reads "gate ≥ 0.95" unless ``note`` says otherwise. ``scale`` is the
    gauge's full width (1.0 for ratios). Compose with :func:`gate_readouts`.
    """
    cls = "pi-readout"
    gauge = ""
    gate_text = note
    result = _gate_result(value, gate, higher_is_better)
    if result is not None and gate is not None:
        v = float(value)
        cls += " pass" if result else " fail"
        width = max(0.0, min(100.0, v / scale * 100)) if scale else 0.0
        tick = max(0.0, min(100.0, gate / scale * 100)) if scale else 0.0
        gauge = (f'<span class="pi-gauge" aria-hidden="true"><i style="width:{width:.1f}%"></i>'
                 f'<b style="left:{tick:.1f}%"></b></span>')
        if gate_text is None:
            sym = "≥" if higher_is_better else "≤"
            gate_text = f"gate {sym} {_fmt(gate, fmt)}"
    gate_html = f'<span class="pi-gate">{_esc(gate_text)}</span>' if gate_text else ""
    return (
        f'<div class="{cls}"><span class="pi-label">{_esc(label)}</span>'
        f'<span class="pi-value">{_esc(_fmt(value, fmt))}</span>{gauge}{gate_html}</div>'
    )


def gate_readouts(items: Iterable[Mapping[str, Any]], *, unmeasured_label: str = "Not measured",
                  render: bool = True) -> str:
    """A grid of readout tiles (two across on a phone), failing gates first.

    Each item is a dict with ``label`` and ``value`` plus optional ``gate``,
    ``higher_is_better`` (default True), ``fmt`` (format spec or callable),
    ``note`` and ``scale``. Tiles show measured values only: an item whose
    value is ``None`` gets no tile and is listed, with its ``note`` as the
    reason, in one Small line under the grid ("Not measured: Abstention
    accuracy (no abstain questions)"); pass ``unmeasured_label`` to say
    where ("Not measured in this eval run"). Show 3, 4 or 6 tiles.

    Example::

        ui.gate_readouts([
            {"label": "Faithfulness", "value": 0.97, "gate": 0.95},
            {"label": "Relevance", "value": 0.81, "gate": 0.85},
            {"label": "Abstention accuracy", "value": None},
        ], unmeasured_label="Not measured in this eval run")
    """
    measured: list[Mapping[str, Any]] = []
    missing: list[str] = []
    for it in items:
        if it.get("value") is None:
            label = str(it.get("label", ""))
            reason = it.get("note")
            missing.append(f"{label} ({reason})" if reason else label)
        else:
            measured.append(it)
    # Stable sort: failing gates lead the row, everything else keeps its order.
    measured.sort(key=lambda it: 0 if _gate_result(it.get("value"), it.get("gate"),
                                                    bool(it.get("higher_is_better", True))) is False else 1)
    tiles = "".join(
        stat_tile(
            str(it.get("label", "")),
            it.get("value"),
            gate=it.get("gate"),
            higher_is_better=bool(it.get("higher_is_better", True)),
            fmt=it.get("fmt"),
            note=it.get("note"),
            scale=float(it.get("scale", 1.0) or 1.0),
        )
        for it in measured
    )
    markup = f'<div class="pi-readouts">{tiles}</div>' if tiles else ""
    if missing:
        names = "; ".join(_esc(m) for m in missing if m)
        markup += f'<p class="pi-unmeasured">{_esc(unmeasured_label)}: {names}.</p>'
    return _emit(markup, render) if markup else ""


def metric_row(items: Iterable[Mapping[str, Any] | tuple[str, Any] | tuple[str, Any, Any]]) -> None:
    """A row of native ``st.metric`` tiles (rule above, Label, Figure value).

    Each item is ``(label, value)``, ``(label, value, delta)`` or a dict with
    ``label``, ``value`` and optional ``delta``/``help``. Wraps on narrow
    screens. Use :func:`gate_readouts` when values have gates.
    """
    with st.container(horizontal=True):
        for it in items:
            if isinstance(it, Mapping):
                st.metric(str(it.get("label", "")), it.get("value"), delta=it.get("delta"), help=it.get("help"))
            else:
                label, value, *rest = it
                st.metric(str(label), value, delta=rest[0] if rest else None)


def tool_error_alert(failed: int, total: int, breakdown: str | None = None) -> None:
    """``st.error`` titled "6 of 16 tool calls failed", only when ``failed`` > 0.

    The body is the breakdown ("TimeoutError (10 s) · Semantic Scholar 2,
    Europe PMC 3, CORE 1"). Used on RAG (one run) and Monitor (24 hours).
    """
    try:
        failed_n, total_n = int(failed), int(total)
    except (TypeError, ValueError):
        return
    if failed_n <= 0:
        return
    st.error(breakdown or "See the step list for each failed call.",
             title=f"{failed_n:,} of {total_n:,} tool calls failed", icon=":material/error:")


# ---------------------------------------------------------------------------
# Answer, seal, aside, budget plate
# ---------------------------------------------------------------------------


def aside(text: str, humour: int = 0, who: str = "Observant", *, label: str | None = None,
          render: bool = True) -> str:
    """A marginal note in serif italic, indented, with a byline in Label.

    The mentor's asides carry "Observant · aside, not evidence" (the label in
    pencil), so wry text stays apart from cited text. ``humour`` (0-3) must
    come from the node payload, never be inferred; it adds the ``wry`` class.
    Guide reuses the shape with a practitioner's name as ``who`` (no label
    unless one is passed).
    """
    level = max(0, min(3, int(humour or 0)))
    if label is None and (level or who == "Observant"):
        label = "aside, not evidence"
    label_html = f' · <span class="pi-not-ev">{_esc(label)}</span>' if label else ""
    title = f' title="humour {level} of 3"' if level else ""
    markup = (
        f'<blockquote class="pi-aside{" wry" if level else ""}">{_esc(text)}'
        f'<span class="pi-by"{title}>{_esc(who)}{label_html}</span></blockquote>'
    )
    return _emit(markup, render)


_SEAL_WORD = {"verified": "Verified", "abstained": "Abstained", "failed": "Not verified"}
_SEAL_LINE = {"verified": "Every claim supported", "abstained": "Not enough evidence",
              "failed": "Claims did not hold up"}


def seal(kind: str, score: float | str | None = None, note: str | None = None, *,
         supported: int | None = None, total: int | None = None, render: bool = True) -> str:
    """The Demo verdict seal: an upright double ring, one word and one line.

    ``kind`` is ``"verified"``, ``"abstained"`` or ``"failed"`` (shown as
    "Not verified"). With ``supported`` and ``total`` the line counts claims
    ("4 of 4 claims supported"); it is the only place on the screen that
    does. Otherwise ``note`` is the line, or the kind's default. ``score``
    is accepted and ignored: no score sits inside the seal. Wrap the first
    render of a result in ``<div class="pi-animate">`` for the 200 ms set-down.
    """
    del score
    key = str(kind or "").lower()
    if key not in _SEAL_WORD:
        key = "failed"
    if supported is not None and total is not None:
        line = f"{int(supported):,} of {int(total):,} claims supported"
    elif note and note.strip().lower() not in ("faithfulness", "score"):
        line = "Not enough evidence" if note.strip().lower() == "insufficient evidence" else note.strip()
        line = line[:1].upper() + line[1:]
    else:
        line = _SEAL_LINE[key]
    word = _SEAL_WORD[key]
    markup = (f'<div class="pi-seal {key}" role="img" aria-label="{_esc(word)}: {_esc(line)}">'
              f'<span class="pi-seal-w">{_esc(word)}</span><span class="pi-seal-l">{_esc(line)}</span></div>')
    return _emit(markup, render)


# "answered", the retired post pipeline's statuses (runview.STATUS_ALIASES)
# and a Learn run's "verified".
_ANSWERED = {"answered", "awaiting_approval", "not_publishable", "approved", "verified"}
NO_ANSWER = "No answer was given."
_ERROR_COPY = {
    "failed_model_unavailable": ("The answer could not be written",
                                 f"The drafting model did not respond. {NO_ANSWER} "
                                 "Try again in a few minutes.", ":material/cloud_off:"),
    "failed": ("The run stopped before an answer was ready", NO_ANSWER, ":material/error:"),
    "interrupted": ("The run stopped before an answer was ready", NO_ANSWER, ":material/error:"),
    "halted": ("Answering is paused", NO_ANSWER, ":material/pause_circle:"),
}
_CITE = re.compile(r"\[(\d{1,3})\]")


def _prose(answer: str) -> str:
    """Escaped answer paragraphs with each "[n]" linked to its ``ref-n`` entry."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", str(answer or "")) if p.strip()]
    out = []
    for p in paras:
        safe = _esc(p).replace("\n", "<br>")
        out.append("<p>" + _inline_marks(safe) + "</p>")
    return "".join(out)


_CODE_SPAN = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(\S(?:.*?\S)?)\*\*")


def _inline_marks(safe: str) -> str:
    """On already escaped text: `code` -> <code> (left as is inside), then
    **bold** -> <strong> and each "[n]" linked to its ``ref-n`` entry."""
    parts = []
    for i, piece in enumerate(_CODE_SPAN.split(safe)):
        if i % 2:
            parts.append(f"<code>{piece}</code>")
            continue
        piece = _BOLD.sub(r"<strong>\1</strong>", piece)
        parts.append(_CITE.sub(lambda m: f'<a class="pi-cite" href="#ref-{m.group(1)}">[{m.group(1)}]</a>', piece))
    return "".join(parts)


def prose(answer: str, *, render: bool = True) -> str:
    """An answer in Reading (escaped), each "[n]" linked to its ``ref-n``
    entry (:func:`reference` with a numeric n). No seal, no sources: the
    page places those (Answer review)."""
    return _emit(f'<div class="pi-prose">{_prose(answer)}</div>', render)


# Answer review verdicts: label and the verdict ink they borrow.
REVIEW_LABELS = {"correct": "Correct", "partly_correct": "Partly correct", "wrong": "Wrong"}
_REVIEW_INK = {"correct": "supported", "partly_correct": "not_found", "wrong": "contradicted"}


def review_mark(verdict: Any, text: str | None = None) -> str:
    """A human answer verdict as a proofreader's mark ("correct" in supported
    ink, "partly correct" in not-found ink, "wrong" in contradicted ink);
    returns HTML. ``text`` replaces the default lower-case label."""
    key = str(verdict or "")
    label = text if text is not None else REVIEW_LABELS.get(key, key.replace("_", " ")).lower()
    return mark(_REVIEW_INK.get(key, "pending"), label)


def answer_block(
    status: str,
    answer: str | None = None,
    *,
    supported: int | None = None,
    total: int | None = None,
    references: Sequence[Mapping[str, Any]] = (),
    searched: Sequence[str] = (),
    replay: bool = False,
    animate: bool = False,
    check_line: str | None = None,
    render: bool = True,
) -> str:
    """The Ask result under the form: verdict row, answer, numbered sources.

    By ``status`` (DESIGN.md, Ask answer block):

    * answered (``answered``; the old ``awaiting_approval``,
      ``not_publishable`` and ``approved``; a Learn run's ``verified``): the
      seal and "Each claim was checked against the passage it cites.", the
      answer in Reading with "[n]" linked to its source, then
      "Sources cited · n" as a reference list of ``references`` (each a dict
      of :func:`reference` keyword arguments plus ``n``, ``title``, ``tier``).
    * ``abstained`` / ``failed_verification``: the seal and the reason in
      plain words, then one Small line naming ``searched`` sources. No empty
      answer box, no empty list.
    * ``failed_model_unavailable``, ``failed``, ``interrupted``, ``halted``:
      no seal; a native ``st.error`` (``st.warning`` for halted) with a title
      naming what happened and "No answer was given.". Returns "".

    ``check_line`` (answered only) is one Small line between the answer and
    its sources: what the final check found ("Final check: completeness
    1.00 · no contradictions · every sentence cited").
    ``replay=True`` starts the verdict row with "Recorded answer (offline
    replay)". The expanders ("All passages retrieved", "How this answer was
    checked") stay on the page, which renders their bodies only when open.
    """
    key = str(status or "").strip().lower()
    if key in _ERROR_COPY:
        title, body, icon = _ERROR_COPY[key]
        if render:
            (st.warning if key == "halted" else st.error)(body, title=title, icon=icon)
        return ""
    replay_html = '<span class="pi-replay">Recorded answer (offline replay)</span>' if replay else ""
    parts: list[str] = []
    if key in _ANSWERED:
        seal_html = seal("verified", supported=supported, total=total, render=False)
        sentence = "Each claim was checked against the passage it cites."
    elif key == "abstained":
        seal_html = seal("abstained", note="Not enough evidence", render=False)
        sentence = "The passages found did not support an answer to this question."
    elif key == "final_check_failed":
        seal_html = seal("abstained", note="Final check failed", render=False)
        sentence = ("Every claim was supported, but the answer as a whole did not pass the final check, "
                    "so it is not shown.")
    else:
        seal_html = seal("failed", note="Claims did not hold up", render=False)
        sentence = ("The answer was rewritten once and its sources still did not support every claim, "
                    "so it is not shown.")
    if animate:
        seal_html = f'<div class="pi-animate">{seal_html}</div>'
    parts.append(f'{replay_html}<div class="pi-verdict">{seal_html}<p class="pi-verdict-s">{_esc(sentence)}</p></div>')
    if key in _ANSWERED and answer:
        parts.append(f'<div class="pi-prose">{_prose(answer)}</div>')
        if check_line:
            parts.append(f'<p class="pi-checkline">{_esc(check_line)}</p>')
        refs = list(references)
        if refs:
            heading = f'<div class="pi-section"><h2>Sources cited · {len(refs):,}</h2></div>'
            entries = []
            for i, r in enumerate(refs, 1):
                kwargs = {k: r.get(k) for k in ("venue", "year", "doi", "cited_by", "source", "url")}
                entries.append(reference(r.get("n", i), str(r.get("title") or "Untitled"), r.get("tier"),
                                         peer_reviewed=bool(r.get("peer_reviewed")), render=False, **kwargs))
            parts.append(heading + "".join(entries))
    elif searched:
        listed = _join_names([source_name(s) for s in searched if s])
        if listed:
            parts.append(f'<p class="pi-searched">Searched {_esc(listed)}.</p>')
    return _emit(f'<section class="pi-answer">{"".join(parts)}</section>', render)


def budget_plate(spend: Any, *, draft_model: str | None = None, verify_model: str | None = None,
                 last_run: str | None = None, killed: bool = False, render: bool = True) -> str:
    """The model plate (Monitor only): today's Claude spend against its cap,
    which model answers first, and the kill switch.

    ``spend`` is ``models.claude_spend_summary()`` (or any object or dict
    with ``spent_usd``, ``pending_usd``, ``cap_usd``, ``headroom_usd``,
    ``active``, ``primary``, ``model`` and ``error``). ``draft_model`` /
    ``verify_model`` are the chains a run started now would use;
    ``last_run`` (when given) is what answered the newest recorded run,
    read from its steps. A meter under the figures shows spent (ink) and in
    flight (pencil) against the cap. Hatching appears only when the kill
    switch is on, inside a contradicted border.
    """
    spent = float(_get(spend, "spent_usd", default=0.0) or 0.0)
    pending = float(_get(spend, "pending_usd", default=0.0) or 0.0)
    cap = float(_get(spend, "cap_usd", default=0.0) or 0.0)
    headroom = float(_get(spend, "headroom_usd", default=0.0) or 0.0)
    active = bool(_get(spend, "active", default=False))
    primary = bool(_get(spend, "primary", default=False))
    model = str(_get(spend, "model", default="") or "claude")
    error = _get(spend, "error", default=None)
    if primary:
        first = f"{model}, then the free model"
    elif active:
        first = "Free models: today's Claude budget is used"
    else:
        first = "Free models: Claude is off"
    used = min(1.0, spent / cap) if cap > 0 else 0.0
    flight = min(1.0 - used, pending / cap) if cap > 0 else 0.0
    meter = (f'<span class="pi-meter" role="img" aria-label="{_esc(fmt_usd(spent))} of {_esc(fmt_usd(cap))} '
             f'spent today"><i style="width:{used * 100:.1f}%"></i>'
             f'<i class="flight" style="width:{flight * 100:.1f}%"></i></span>')
    rows = [
        ("Claude today", f"{fmt_usd(spent)} of {fmt_usd(cap)}", "spend"),
        ("In flight", fmt_usd(pending), None),
        ("Left today", fmt_usd(headroom), None),
        ("Answers first", first, None),
    ]
    if draft_model:
        rows.append(("Draft model", draft_model, None))
    if verify_model:
        rows.append(("Verify model", verify_model, None))
    if last_run is not None:
        rows.append(("Last run", last_run, None))
    rows.append(("Kill switch", "On" if killed else "Off", "state"))
    cells = "".join(f'<span>{_esc(k)}</span><b{f" class={chr(34)}{c}{chr(34)}" if c else ""}>{_esc(v)}</b>'
                    for k, v, c in rows)
    note = (f"The spend ledger could not be read ({error}); Claude calls are refused until it can."
            if error else "Spend is the UTC day's total; a run starts on Claude only while enough is left.")
    markup = (f'<div class="pi-lock{" killed" if killed else ""}">{cells}'
              f'<span class="pi-rule">{meter}{_esc(note)}</span></div>')
    return _emit(markup, render)
