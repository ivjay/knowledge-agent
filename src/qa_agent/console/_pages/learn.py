"""Learn page: a topic explained at your level, cited, claim-checked, with a
verified quiz, spaced review and its place on your roadmap.

A Read surface (DESIGN.md, The page skeleton (Read)); the shell sets it in
the ``pi-read`` measure. Top to bottom:

1. the title row;
2. the request form (topic, prefilled from ``?topic=``; level, defaulting to
   the profile's level; focused question; humour; a collapsed "Run
   settings" expander last), submitted by an always-enabled "Explain topic"
   button; an empty topic is answered with an inline error under the field;
3. the history slot: "Earlier explanations", the page's one run picker,
   filtered to Learn runs (origin "learn"), newest first. A new explanation
   becomes its value. With no Learn run there is no picker, only an empty
   state that invites the first topic;
4. while a run is in progress, the real Learn flow through
   ``runs.start_run`` (plan -> retrieve -> explain -> verify), one step
   per node; the step list is cleared once the run is recorded;
5. the result, a projection of ONE recorded Learn run
   (``evidence.runview.load_run``), so a run reopened later with ``?run=``
   looks the same: the claim-check verdict, the explanation in the Reading
   serif with [n] links (verify's pruned text when it pruned the draft,
   captioned "Pruned to the supported claims"), the numbered cited sources,
   and Observant's aside (from the explain step's payload);
6. a panel switch (``st.segmented_control``) with three views:
   - Quiz: offered only for a verified explanation, built from its CITED
     passages by ``nodes.quiz.quiz_node`` and saved with the run, so
     reopening the run shows the same quiz. MCQ items are radios with no
     default, short items text inputs, each with a difficulty chip. "Check
     my answers" marks every item, shows the right answer and the
     explanation when it passed its claim check, else the passage's own
     words with their [n] link;
   - Review due (n): one due card at a time (Leitner boxes); after an answer,
     its next box and due date and "n due today · m this week";
   - Roadmap: "Step k of N in <goal>", the step's mastery and links to the
     previous and next step; a topic in no roadmap links to Guide;
7. the learner's level-fit stars (stored in the level_fit table);
8. the study path from the library (a failed resource reads "unavailable:
   needs replacing" and is never linked);
9. collapsed, rendered only when open: "How this explanation was checked"
   with the run header, the pipeline rail, the measured readouts, the claims
   ledger, the passages retrieved but not cited, and the hand-off links.

Rendering writes nothing; only the buttons (Explain topic, Make a quiz,
Check my answers, Check) and the level-fit stars write. Every string from a
source, a model or a user reaches HTML through html.escape or the helpers in
console.ui, and widget labels and options built from model text are
Markdown-escaped.
"""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from typing import Any

import streamlit as st

from qa_agent.console import nav, runs, ui
from qa_agent.evidence import learning_store as ls
from qa_agent.evidence.runview import LEARN_ORIGIN, PassageView, RunView, load_run
from qa_agent.nodes.verify import FAITHFULNESS_GATE

PROFILE_ID = "default"
PICKER_KEY = "learn_run_picker"
CHECKED_KEY = "learn_checked"
PANEL_KEY = "learn_panel"
PANELS = ("quiz", "review", "roadmap")

_LEVEL_LABELS = {1: "Beginner", 2: "Familiar", 3: "Intermediate", 4: "Advanced", 5: "Expert"}
_LEVEL_HELP = (
    "1 Beginner: plain words and analogies, every term defined. "
    "2 Familiar: basic terms, briefly defined. "
    "3 Intermediate: undergraduate depth. "
    "4 Advanced: precise terms, nuances and method. "
    "5 Expert: research depth, limitations and open questions."
)
_HUMOUR_LABELS = {0: "Off", 1: "1", 2: "2", 3: "3"}
# The status label map (DESIGN.md, Labels and vocabulary); a Learn run's
# "verified" reads "Explained".
_STATUS_LABELS = {
    "awaiting_approval": "Awaiting approval",
    "not_publishable": "Answered, no post",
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
_ERROR_STATUSES = frozenset({"failed", "failed_model_unavailable"})
_OPTION_CHARS = 60
# A citation is anything in square brackets: [abc123], [P2], [abc123, def456].
_CITE_RE = re.compile(r"\[([^\[\]\n]{1,200})\]")
# After renumbering (and escaping): [1] or [1, 3].
_NUM_CITE_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_CODE_RE = re.compile(r"`([^`\n]+)`")
_LIST_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_MD_SPECIAL_RE = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")
_LEGACY_HINT = "This run predates step recording; passages and claims come from the tables."
# Rail stages of the Learn flow: the explain step fills the draft stage.
_RAIL_NODES = (("plan", "plan"), ("retrieve", "retrieve"), ("draft", "explain"), ("verify", "verify"))

# Scoped to this page's study path list and quiz chips; tokens only (DESIGN.md, Colors).
_PATH_STYLE = (
    "<style>"
    ".pi-path{margin:var(--s-2xs) 0 var(--s-sm);padding-left:1.4rem;max-width:68ch;}"
    ".pi-path a{color:var(--link);}.pi-path li{margin:0 0 var(--s-2xs);font-family:var(--serif);font-size:1rem;line-height:1.4;color:var(--ink);}"
    ".pi-path .pi-path-m{display:block;font-family:var(--sans);font-size:var(--fs-small);line-height:1.45;"
    "color:var(--ink-soft);}"
    ".pi-path li.pi-gone{color:var(--ink-soft);}"
    "</style>"
)
_QUIZ_STYLE = (
    "<style>"
    ".pi-q{margin:var(--s-sm) 0 var(--s-2xs);max-width:68ch;font-family:var(--serif);font-size:1rem;"
    "line-height:1.4;color:var(--ink);overflow-wrap:anywhere;}"
    ".pi-q .pi-n{font-family:var(--mono);font-size:var(--fs-small);color:var(--ink-soft);margin-right:0.4rem;}"
    ".pi-chip{display:inline-block;margin-left:0.4rem;padding:0 0.4rem;border:1px solid var(--rule-strong);"
    "border-radius:2px;background:var(--manila);font-family:var(--sans);font-size:var(--fs-small);"
    "color:var(--ink);white-space:nowrap;}"
    ".pi-qr{margin:0 0 var(--s-xs);max-width:68ch;font-family:var(--sans);font-size:var(--fs-small);"
    "line-height:1.45;color:var(--ink);overflow-wrap:anywhere;}"
    ".pi-qr .pi-quote{font-family:var(--serif);font-style:italic;}"
    "</style>"
)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render() -> None:
    """Draw the Learn page (the body lives in _render; see the note there)."""
    from qa_agent.console._pages.learn import _render

    _render()


def _profile_level() -> int:
    profile = runs.resources().store.get_profile(PROFILE_ID) or {}
    try:
        return max(1, min(5, int(profile.get("current_level") or 2)))
    except (TypeError, ValueError):
        return 2


def _render() -> None:
    ui.page_header(
        "Learn",
        deck="A computer-science topic explained at your level. Every sentence cites a stored "
             "passage and is checked claim by claim.",
    )

    # ?topic= (from Guide's "Explain in Learn" and the roadmap links) fills
    # the field once; the learner's edits win afterwards.
    wanted_topic = str(st.query_params.get("topic") or "").strip()
    if wanted_topic and st.session_state.get("learn_topic_from_link") != wanted_topic:
        st.session_state["learn_topic"] = wanted_topic
        st.session_state["learn_topic_from_link"] = wanted_topic

    with st.form("learn_form", border=False):
        topic = st.text_input(
            "Topic",
            placeholder="e.g. transformer attention, B-trees, TCP congestion control",
            key="learn_topic",
        )
        topic_error = st.empty()
        level = st.slider("Your level", min_value=1, max_value=5, value=_profile_level(), key="learn_level",
                          help=_LEVEL_HELP)
        st.caption(" · ".join(f"{n} {label}" for n, label in _LEVEL_LABELS.items()))  # never split "5 Expert"
        question = st.text_input(
            "Focused question (optional)",
            placeholder="e.g. Why is multi-head attention better than single-head?",
            key="learn_question",
        )
        humour = st.segmented_control(
            "Humour", list(_HUMOUR_LABELS), format_func=lambda h: _HUMOUR_LABELS[h],
            default=0, key="learn_humour",
            help="An uncited aside from Observant, set apart from the cited explanation.",
        ) or 0
        with st.expander("Run settings"):
            cfg = runs.model_controls("learn")
        explain = st.form_submit_button(
            "Explain topic", type="primary", icon=":material/school:", key="learn_explain", width="content",
        )

    # The history slot sits directly under the form; it is filled once the
    # run (if one was started) is recorded, so a new explanation is its value.
    history = st.container()

    new_run: str | None = None
    if explain:
        if not topic.strip():
            topic_error.error("Type a topic first", icon=":material/error:")
        else:
            topic_clean = topic.strip()
            progress = st.empty()
            with progress.container():
                new_run = runs.start_run(
                    question.strip() or f"Explain {topic_clean}",
                    page="learn",
                    cfg=cfg,
                    flow="learn",
                    origin="learn",
                    extra_state={"topic": topic_clean, "level": int(level), "humour_level": int(humour),
                                 "profile_id": PROFILE_ID},
                    rerun=False,
                )
            if new_run:
                progress.empty()  # the recorded run below replaces the step list

    with history:
        run_id = _history_picker(new_run)
    view = load_run(runs.resources().store, run_id) if run_id else None
    if view is not None:
        _render_run(view, cfg)


# ---------------------------------------------------------------------------
# History slot: Learn runs only
# ---------------------------------------------------------------------------


def status_label(status: str | None) -> str:
    """The display label of a run status ("verified" -> "Explained")."""
    key = str(status or "pending")
    return _STATUS_LABELS.get(key, key.replace("_", " ").capitalize())


def option_label(run: Mapping) -> str:
    """"3 Dec 2026, 10:01 · Explain attention · Explained"."""
    question = " ".join(str(run.get("question") or "").split()) or "Untitled"
    if len(question) > _OPTION_CHARS:
        question = question[: _OPTION_CHARS - 1].rstrip() + "…"
    return " · ".join((ui.fmt_time(run.get("started_at")), question, status_label(run.get("status"))))


def _adopt_picked() -> None:
    picked = st.session_state.get(PICKER_KEY)
    if picked:
        runs.set_current_run(str(picked))


def _history_picker(new_run: str | None) -> str | None:
    """"Earlier explanations": Learn runs, newest first; returns the run shown.

    The value is the run just started, else the current run when it is a
    Learn run, else the newest Learn run. No Learn run: an empty state.
    """
    store = runs.resources().store
    rows = list(store.list_runs(limit=100, origin=LEARN_ORIGIN))
    ids = [r["id"] for r in rows]
    wanted = new_run or runs.current_run_id()
    if wanted and wanted not in ids:
        run = store.get_run(wanted)
        if run is not None and run.get("origin") == LEARN_ORIGIN:
            rows.insert(0, run)
            ids.insert(0, wanted)
    if not ids:
        ui.empty_state("No explanations yet", "Pick a topic above and press Explain topic.")
        return None
    labels = {r["id"]: option_label(r) for r in rows}
    st.session_state[PICKER_KEY] = wanted if wanted in ids else ids[0]  # before the widget
    return st.selectbox(
        "Earlier explanations",
        ids,
        format_func=lambda rid: labels.get(rid, rid),
        key=PICKER_KEY,
        on_change=_adopt_picked,
        help="Picking one makes it the current run, so the other pages open it too.",
    )


# ---------------------------------------------------------------------------
# Helpers (pure)
# ---------------------------------------------------------------------------


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _http(url: object) -> str | None:
    """The url when it is an http(s) link; anything else is never linked."""
    value = str(url or "").strip()
    return value if value.lower().startswith(("http://", "https://")) else None


def _numbers(view: RunView) -> dict[str, int]:
    """Passage id -> its number: the kept passages in rank order (what the
    explain step saw as P1, P2, ...); a legacy run numbers every passage."""
    order = [p for p in view.passages if p.kept] or ([] if view.retrieval else list(view.passages))
    return {p.id: i for i, p in enumerate(order, 1)}


def _citation_map(text: str, numbers: Mapping[str, int]) -> dict[str, int]:
    """Citation token -> number, for tokens that are kept passage ids or P<n>."""
    out: dict[str, int] = {}
    for match in _CITE_RE.finditer(text or ""):
        for token in (t.strip() for t in re.split(r"[,;]", match.group(1))):
            if not token or token in out:
                continue
            if token in numbers:
                out[token] = numbers[token]
                continue
            pos = re.fullmatch(r"[Pp](\d{1,3})", token)
            if pos and 1 <= int(pos.group(1)) <= len(numbers):
                out[token] = int(pos.group(1))
    return out


def _renumber(text: str, citations: Mapping[str, int]) -> str:
    """Replace [id] / [id, id] / [P2] citations with [n] when every token resolves."""

    def _sub(match: re.Match[str]) -> str:
        tokens = [t.strip() for t in re.split(r"[,;]", match.group(1))]
        if tokens and all(t in citations for t in tokens):
            return "[" + ", ".join(str(citations[t]) for t in tokens) + "]"
        return match.group(0)

    return _CITE_RE.sub(_sub, text or "")


def _strip_lead_heading(text: str) -> str:
    """Drop a leading "## Explanation" heading; the section head already says it."""
    lines = (text or "").lstrip().splitlines()
    if lines and re.fullmatch(r"#{1,3}\s*explanation\s*", lines[0], flags=re.IGNORECASE):
        return "\n".join(lines[1:]).lstrip()
    return text or ""


def _inline(text: str, linked: frozenset[int]) -> str:
    """One line of model text as escaped HTML: **bold**, `code`, and each
    [n] whose source is listed on the page linked to its ``ref-n`` row."""
    safe = html.escape(text)
    safe = _CODE_RE.sub(lambda m: f"<code>{m.group(1)}</code>", safe)
    safe = _BOLD_RE.sub(lambda m: f"<strong>{m.group(1)}</strong>", safe)

    def _cite(match: re.Match[str]) -> str:
        nums = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        if not all(n in linked for n in nums):
            return match.group(0)
        return "".join(f'<a class="pi-cite" href="#ref-{n}">[{n}]</a>' for n in nums)

    return _NUM_CITE_RE.sub(_cite, safe)


def reading_html(text: str, linked: frozenset[int] = frozenset()) -> str:
    """Model prose in the Reading serif (``pi-prose``): paragraphs, simple
    lists and headings, every string escaped, [n] linked to the sources."""
    blocks = [b for b in re.split(r"\n\s*\n", str(text or "").strip()) if b.strip()]
    out: list[str] = []
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if all(_LIST_RE.match(ln) for ln in lines):
            ordered = bool(re.match(r"^\s*\d", lines[0]))
            items = "".join(f"<li>{_inline(_LIST_RE.sub('', ln, count=1), linked)}</li>" for ln in lines)
            out.append(f"<{'ol' if ordered else 'ul'}>{items}</{'ol' if ordered else 'ul'}>")
            continue
        heading = re.fullmatch(r"#{1,6}\s*(.+?)\s*#*", lines[0].strip())
        if heading:
            out.append(f"<p><strong>{_inline(heading.group(1), linked)}</strong></p>")
            lines = lines[1:]
        if lines:
            out.append("<p>" + "<br>".join(_inline(ln.strip(), linked) for ln in lines) + "</p>")
    return f'<div class="pi-prose">{"".join(out)}</div>'


def _reference_html(n: int | str, p: PassageView) -> str:
    return ui.reference(
        n, p.title or "Untitled", p.tier,
        venue=p.venue or None, year=p.year or None, doi=p.doi or None,
        cited_by=p.cited_by_count if p.cited_by_count > 0 else None,
        source=ui.source_name(p.source), url=_http(p.url), render=False,
    )


def _ledger_rows(claims: list[dict], numbers: Mapping[str, int]) -> list[dict]:
    rows = []
    for c in claims:
        pids = [str(p) for p in (c.get("passage_ids") or [])]
        ref = next((f"[{numbers[p]}]" for p in pids if p in numbers), None)
        rows.append({"claim": c.get("claim", ""), "verdict": c.get("verdict", "pending"),
                     "span": c.get("span") or "", "passage_id": ref or (pids[0] if pids else None)})
    return rows


def _study_path_html(path: list) -> str:
    items = []
    for step in path:
        if not isinstance(step, Mapping):
            continue
        title = html.escape(str(step.get("title") or step.get("resource_id") or "Untitled"))
        available = step.get("available", step.get("status") != "failed")
        url = _http(step.get("url")) if available else None
        head = (f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{title}</a>' if url else title)
        bits = [str(step.get("type") or "").capitalize()]
        if isinstance(step.get("level"), int):
            bits.append(f"level {step['level']}")
        bits.append(str(step.get("reason") or "") if available else "unavailable: needs replacing")
        meta = " · ".join(html.escape(b) for b in bits if b)
        meta_html = f'<span class="pi-path-m">{meta}</span>' if meta else ""
        cls = "" if available else ' class="pi-gone"'
        items.append(f"<li{cls}>{head}{meta_html}</li>")
    return f'{_PATH_STYLE}<ol class="pi-path">{"".join(items)}</ol>' if items else ""


def _cited_ids(view: RunView) -> list[str]:
    """The passages the shown text cites: verify's pruned text when it
    pruned the explanation, else the explain step's (RunView resolves it)."""
    return list(view.cited_ids)


def _pruned(view: RunView) -> bool:
    return "draft" in (view.verification or {})


def _md(text: object) -> str:
    """Model or source text made safe for a widget label or option (Markdown escaped)."""
    return _MD_SPECIAL_RE.sub(r"\\\1", " ".join(str(text or "").split()))


def _rail_states(view: RunView) -> dict[str, str]:
    """Rail states of a Learn run from its steps; compose and approve never run."""
    running = view.effective_status == "pending"
    states: dict[str, str] = {}
    for stage, node in _RAIL_NODES:
        rows = view.steps_by_node.get(node)
        step = rows[-1] if rows else None
        if step is None:
            if running and "active" not in states.values():
                states[stage] = "active"
            else:
                states[stage] = "pending" if running else "skipped"
        elif step.status == "error":
            states[stage] = "failed"
        elif stage == "verify":
            states[stage] = "verified" if (step.output or {}).get("verification_passed") else "failed"
        else:
            states[stage] = "done"
    states["compose"] = states["approve"] = "skipped"
    return states


# ---------------------------------------------------------------------------
# Level fit (the learner's own rating, in the level_fit table)
# ---------------------------------------------------------------------------


def _level_fit(run_id: str) -> int | None:
    return ls.get_level_fit(runs.resources().store, PROFILE_ID, run_id)


def _save_fit(run_id: str, key: str) -> None:
    value = st.session_state.get(key)
    if value is None:
        return
    ls.set_level_fit(runs.resources().store, PROFILE_ID, run_id, int(value) + 1)  # stars: 0..4 -> 1..5


# ---------------------------------------------------------------------------
# One Learn run
# ---------------------------------------------------------------------------


def _render_run(view: RunView, cfg: runs.RunConfig) -> None:
    out = view.explanation or {}
    topic = str(out.get("topic") or view.question)
    numbers = _numbers(view)
    cited_ids = set(_cited_ids(view))
    cited = sorted((p for p in view.passages if p.id in cited_ids and p.id in numbers),
                   key=lambda p: numbers[p.id])

    if runs.guardrail_notice(view):
        # Refused by a guardrail (pre-model screen, plan safety check, output
        # check): the Ask page's notice, not the legacy hint or a blank page.
        return
    if view.is_legacy and view.status != "halted":
        ui.empty_state("No process record", _LEGACY_HINT)
    if view.effective_status == "pending":
        st.caption("This explanation is still being written. Its steps appear on the Observe page as they finish.")
    elif view.status == "halted":
        st.warning(view.status_reason or "The run was halted.", title="Halted", icon=":material/pause_circle:")
    elif view.status in _ERROR_STATUSES or view.effective_status == "interrupted":
        st.error(view.status_reason or "The run stopped before it finished.",
                 title="The explanation could not be written", icon=":material/error:")
    elif out:
        _render_explanation(view, out, numbers, frozenset(numbers[p.id] for p in cited))

    if cited:
        ui.section("Sources cited")
        st.html("".join(_reference_html(numbers[p.id], p) for p in cited))

    if out:
        aside = str(out.get("aside") or "").strip()
        if aside:
            try:
                humour = int(out.get("humour") or 0)
            except (TypeError, ValueError):
                humour = 0
            ui.aside(aside, humour=humour)
        _render_panels(view, out, topic, numbers, cited, cfg)
        _render_fit(view)
        ui.section("Study path", caption="From the library, prerequisites first.")
        markup = _study_path_html(list(out.get("study_path") or []))
        if markup:
            st.html(markup)
        else:
            ui.empty_state("No study path", "The library has no resource for this topic yet.")

    _render_checked(view, out, numbers, cited)


def _render_explanation(view: RunView, out: dict, numbers: Mapping[str, int], linked: frozenset[int]) -> None:
    verification = view.verification or {}
    text = view.draft if view.draft is not None else str(out.get("explanation") or "")
    level = out.get("level")
    label = _LEVEL_LABELS.get(level, "") if isinstance(level, int) else ""
    caption = f"Level {level} · {label}" if label else None
    if _pruned(view):
        caption = " · ".join(c for c in (caption, "Pruned to the supported claims") if c)
    ui.section("Explanation", caption=caption)

    abstained = view.status == "abstained" or bool(verification.get("abstain"))
    if abstained:
        reason = verification.get("abstain_reason") or view.status_reason or "insufficient evidence"
        st.warning(f"The kept passages did not support this explanation. Reason: {reason}",
                   title="Abstained", icon=":material/help:")
    elif verification:
        claims = view.claims
        supported = sum(1 for c in claims if c.get("verdict") == "supported")
        count = f"{supported} of {_plural(len(claims), 'claim')} supported" if claims else None
        if verification.get("verification_passed"):
            st.html(ui.mark("supported", f"Checked: {count}" if count else "Checked against its passages"))
        else:
            st.html(ui.mark("contradicted", f"Not verified: {count}" if count else "Not verified"))
            summary = verification.get("verification_summary")
            if summary:
                st.caption(str(summary))

    if text.strip():
        st.html(reading_html(_renumber(_strip_lead_heading(text), _citation_map(text, numbers)), linked))
    elif not abstained:
        ui.empty_state("No explanation recorded", "The explain step returned no text.")


def _render_fit(view: RunView) -> None:
    """The learner's own 1-5 rating of how well the level fitted."""
    fit = _level_fit(view.run_id)
    key = f"learn_fit_{view.run_id}"
    if key not in st.session_state and fit:
        st.session_state[key] = fit - 1
    st.caption("How well did the level fit you? One star: far off. Five stars: just right.")
    st.feedback("stars", key=key, on_change=_save_fit, args=(view.run_id, key))


def _render_checked(view: RunView, out: dict, numbers: Mapping[str, int], cited: list[PassageView]) -> None:
    """"How this explanation was checked": rendered only while it is open."""
    box = st.expander("How this explanation was checked", key=CHECKED_KEY, on_change="rerun")
    if not box.open:
        return
    with box:
        runs.run_header(view)
        if view.steps:
            ui.pipeline_rail(_rail_states(view), mode="read")

        verification = view.verification or {}
        kept = len(view.kept_ids)
        fit = _level_fit(view.run_id)
        items: list[dict] = []
        if out:
            items.append({"label": "Cited", "value": f"{len(_cited_ids(view))}/{kept}",
                          "note": "cited of kept passages"})
        if verification:
            items.append({"label": "Faithfulness", "value": float(verification.get("faithfulness") or 0.0),
                          "gate": FAITHFULNESS_GATE, "fmt": ".2f"})
        if fit:
            items.append({"label": "Level fit", "value": f"{fit}/5", "note": "your rating"})
        if items:
            ui.gate_readouts(items)

        if view.claims:
            ui.verdict_ledger(_ledger_rows(view.claims, numbers), run_id=view.run_id)

        rest = [p for p in view.passages if p not in cited]
        if rest:
            ui.section(f"Retrieved, not cited · {len(rest)}")
            st.html("".join(_reference_html(numbers.get(p.id, "–"), p) for p in rest))

        runs.handoff_links(view)


# ---------------------------------------------------------------------------
# Practice panels: Quiz, Review due (n), Roadmap
# ---------------------------------------------------------------------------


def _render_panels(view: RunView, out: dict, topic: str, numbers: Mapping[str, int],
                   cited: list[PassageView], cfg: runs.RunConfig) -> None:
    store = runs.resources().store
    due = ls.card_counts(store, PROFILE_ID)["due_now"]
    labels = {"quiz": "Quiz", "review": f"Review due ({due})", "roadmap": "Roadmap"}
    panel = st.segmented_control("Practise", PANELS, format_func=lambda k: labels[k], default="quiz",
                                 key=PANEL_KEY, label_visibility="collapsed") or "quiz"
    st.html(_QUIZ_STYLE)
    if panel == "quiz":
        _render_quiz(view, out, topic, numbers, cited, cfg)
    elif panel == "review":
        _render_review(cfg)
    else:
        _render_roadmap(topic)


def _question_html(n: int, item: Mapping) -> str:
    kind = "Choose one" if item.get("kind") == "mcq" else "Short answer"
    return (f'<p class="pi-q"><span class="pi-n">{n}.</span>{html.escape(str(item.get("question") or ""))}'
            f'<span class="pi-chip">{kind}</span>'
            f'<span class="pi-chip">Difficulty {int(item.get("difficulty") or 3)} of 5</span></p>')


def _answer_widget(item: Mapping, key: str, label: str) -> None:
    if item.get("kind") == "mcq":
        options = list(item.get("options") or [])
        st.radio(label, list(range(len(options))), index=None, key=key, label_visibility="collapsed",
                 format_func=lambda k, o=options: _md(o[k]))
    else:
        st.text_input(label, key=key, label_visibility="collapsed", placeholder="Your answer")


def _grade(item: Mapping, value: Any, judge: Any) -> dict:
    """grade_answer for a widget value; a judge failure marks the answer wrong."""
    from qa_agent.nodes import quiz

    prompt_store = runs.resources().prompt_store
    chosen = value if item.get("kind") == "mcq" else None
    given = (item["options"][value] if isinstance(value, int) and item.get("kind") == "mcq"
             else str(value or ""))
    try:
        result = quiz.grade_answer(dict(item), given, chosen, judge, prompt_store)
    except Exception as exc:  # noqa: BLE001 - the grader failed: shown as not graded right
        result = {"correct": False, "method": "model", "expected": str(item.get("answer") or ""),
                  "reason": f"the grader failed ({type(exc).__name__})"}
    return {"item": dict(item), "given": given, "chosen_index": chosen, **result}


def _feedback_html(item: Mapping, graded: Mapping, numbers: Mapping[str, int]) -> str:
    """Right or not, the right answer, and the checked explanation or the
    passage's own words with their [n] link."""
    verdict = ui.mark("supported", "Correct") if graded.get("correct") else ui.mark("contradicted", "Not quite")
    parts = [verdict, f' Answer: <strong>{html.escape(str(graded.get("expected") or ""))}</strong>']
    if item.get("explanation_checked") and item.get("explanation"):
        parts.append(f'<br>{ui.mark("supported", "checked")} {html.escape(str(item["explanation"]))}')
    else:
        n = numbers.get(str(item.get("passage_id") or ""))
        ref = f' <a class="pi-cite" href="#ref-{n}">[{n}]</a>' if n else ""
        parts.append(f'<br>From the passage{ref}: <span class="pi-quote">'
                     f'“{html.escape(str(item.get("quote") or ""))}”</span>')
    return f'<p class="pi-qr">{"".join(parts)}</p>'


def _render_quiz(view: RunView, out: dict, topic: str, numbers: Mapping[str, int],
                 cited: list[PassageView], cfg: runs.RunConfig) -> None:
    from qa_agent.nodes import quiz

    ui.section("Quiz", caption="Every item quotes one of this explanation's cited sources.")
    if view.status != "verified":
        ui.empty_state("No quiz for this explanation",
                       "A quiz is offered only when the explanation passed its claim check.")
        return
    res = runs.resources()
    run_id = view.run_id
    r_key, empty_key = f"learn_quiz_result_{run_id}", f"learn_quiz_empty_{run_id}"
    items = quiz.load_quiz(res.store, run_id)
    if not items:
        if st.button("Make a quiz", icon=":material/quiz:", key="learn_quiz_make"):
            passages = [{"id": p.id, "title": p.title, "text": p.text} for p in cited if not p.textless]
            draft_model, verify_model = runs.build_models(cfg)
            state = {"topic": topic, "level": out.get("level") or 3, "run_id": run_id,
                     "profile_id": PROFILE_ID, "passages": passages}
            try:
                with st.spinner("Writing and checking the quiz…"):
                    made = quiz.quiz_node(state, draft_model, verify_model, res.prompt_store, store=res.store)
            except Exception as exc:  # noqa: BLE001 - a model failure is shown, not raised
                st.error(str(exc), title="The quiz could not be made", icon=":material/error:")
                return
            items = list(made.get("items") or [])
            st.session_state[empty_key] = not items
        if not items:
            if st.session_state.get(empty_key):
                ui.empty_state("No grounded items",
                               "Every item the model wrote failed a grounding check against the cited "
                               "passages. Press Make a quiz to try again.")
            return

    # A quiz the checks left short says so (the saved items carry the level).
    short_by = max(0, sum(quiz.quiz_mix(items[0].get("level") or out.get("level") or 3)) - len(items))
    if short_by:
        st.caption(f"{short_by} item{'s' if short_by != 1 else ''} could not be grounded in the cited "
                   f"passages, so this quiz has {len(items)}.")
    result = st.session_state.get(r_key)
    if result:
        # Graded: the quiz is locked (no form, no second press), so the same
        # answers cannot move the review cards again.
        st.html(ui.mark("supported" if result["score"] == result["total"] else "not_found",
                        f"{result['score']} of {result['total']} correct"))
        st.caption("Graded. Each item comes back under Review when it is due.")
        for i, item in enumerate(items, 1):
            st.html(_question_html(i, item))
            graded = (result.get("graded") or {}).get(item["id"])
            if graded:
                given = str(graded.get("given") or "").strip() or "no answer"
                st.html(f'<p class="pi-qr">Your answer: {html.escape(given)}</p>')
                st.html(_feedback_html(item, graded, numbers))
        return
    with st.form(f"learn_quiz_form_{run_id}", border=False):
        for i, item in enumerate(items, 1):
            st.html(_question_html(i, item))
            _answer_widget(item, f"learn_quiz_a_{item['id']}", f"Answer to question {i}")
        st.form_submit_button("Check my answers", key="learn_quiz_submit", width="content",
                              on_click=_check_quiz, args=(run_id, items, cfg))


def _check_quiz(run_id: str, items: list[dict], cfg: runs.RunConfig) -> None:
    """Grade every answer, record the attempts and move the review cards
    (runs before the page is redrawn, so the marks sit under each item)."""
    from qa_agent.nodes import quiz

    res = runs.resources()
    _, judge = runs.build_models(cfg)
    graded = [_grade(item, st.session_state.get(f"learn_quiz_a_{item['id']}"), judge) for item in items]
    summary = quiz.record_answers(res.store, PROFILE_ID, run_id, graded)
    st.session_state[f"learn_quiz_result_{run_id}"] = {
        "score": summary["score"], "total": summary["total"],
        "graded": {g["item"]["id"]: {k: g[k] for k in ("correct", "method", "expected", "given")} for g in graded},
    }


def _render_review(cfg: runs.RunConfig) -> None:
    from qa_agent.nodes import quiz

    res = runs.resources()
    ui.section("Review", caption="Cards come back after 1, 3, 7, 16 and 35 days; a miss starts again at 1.")
    last = st.session_state.get("learn_review_last")
    if last:
        verdict = ui.mark("supported", "Correct") if last["correct"] else ui.mark("contradicted", "Not quite")
        st.html(f'<p class="pi-qr">{verdict} Answer: <strong>{html.escape(last["expected"])}</strong>'
                f'<br>Next: box {int(last["box"])}, due {html.escape(ui.fmt_time(last["due_at"]))}</p>')
    counts = ls.card_counts(res.store, PROFILE_ID)
    st.caption(f"{counts['due_now']} due today · {counts['due_week']} this week")
    queue = quiz.review_queue(res.store, PROFILE_ID, limit=1)
    if not queue:
        ui.empty_state("Nothing due", "Answer a quiz and its items come back here when they are due.")
        return
    card = queue[0]
    key = f"learn_review_a_{card['id']}_{card.get('reviews') or 0}"
    with st.form(f"learn_review_form_{card['id']}", border=False):
        st.html(_question_html(1, card))
        _answer_widget(card, key, "Your answer")
        st.form_submit_button("Check", key="learn_review_submit", width="content",
                              on_click=_check_review, args=(card, key, cfg))


def _check_review(card: dict, key: str, cfg: runs.RunConfig) -> None:
    """Grade one review card and move it (runs before the page is redrawn)."""
    from qa_agent.nodes import quiz

    _, judge = runs.build_models(cfg)
    graded = _grade(card, st.session_state.get(key), judge)
    summary = quiz.record_answers(runs.resources().store, PROFILE_ID, str(card.get("run_id") or ""), [graded],
                                  context="review")
    moved = summary["cards"].get(card["id"]) or {}
    st.session_state["learn_review_last"] = {"correct": graded["correct"], "expected": graded["expected"],
                                             "box": moved.get("box", 1), "due_at": moved.get("due_at")}


def _render_roadmap(topic: str) -> None:
    from qa_agent.nodes import roadmap

    ui.section("Roadmap")
    found = roadmap.find_step(runs.resources().store, PROFILE_ID, topic)
    if found is None:
        ui.empty_state("Not on a roadmap yet", "Build a roadmap on Guide to see where this topic fits.")
        st.page_link(nav.page_for("guide"), label="Build a roadmap on Guide", icon=nav.ICONS["guide"],
                     query_params={"topic": topic})
        return
    plan, progress, index = found
    step = progress["steps"][index]
    mastery = step.get("mastery")
    mastery_text = f"mastery {mastery:.0%}" if mastery is not None else "not quizzed yet"
    state = "done" if step.get("done") else ("next" if progress["next"] == index else "to do")
    st.html(f'<p class="pi-qr">Step {index + 1} of {progress["total"]} in '
            f'<strong>{html.escape(str(plan.get("goal") or plan.get("topic") or ""))}</strong>'
            f' · {html.escape(state)} · {html.escape(mastery_text)}</p>')
    with st.container(horizontal=True):
        if index > 0:
            prev = progress["steps"][index - 1]["concept"]
            st.page_link(nav.page_for("learn"), label=f"Previous: {_md(prev)}", icon=":material/arrow_back:",
                         query_params={"topic": prev})
        if index + 1 < progress["total"]:
            nxt = progress["steps"][index + 1]["concept"]
            st.page_link(nav.page_for("learn"), label=f"Next: {_md(nxt)}", icon=":material/arrow_forward:",
                         query_params={"topic": nxt})
        st.page_link(nav.page_for("guide"), label="Whole roadmap on Guide", icon=nav.ICONS["guide"])
