"""Guide page: a roadmap built from retrieved structure, and study and
career suggestions from your profile, your quizzes and attributed advice.

A Read surface (DESIGN.md, The page skeleton (Read)) with no history slot.
Top to bottom:

1. the title row and the deck;
2. the profile: the level and up to five weak topics as chips, with an
   "Edit profile" button beside them that opens the profile form (its save
   calls ``access.require_owner()``), and the weak topics measured by the
   quizzes, labelled "from your quizzes";
3. a panel switch (``st.segmented_control``) with two views, each with one
   primary button:
   - Roadmap: a form (goal or topic, level, Run settings) and "Build
     roadmap" (owner mode). ``nodes.roadmap.build_roadmap`` calls the
     learning tools (replay cassettes offline) and the model, which returns
     ids only; every title, extract and URL shown comes from the retrieved
     records. Then a next-best-step callout with an "Explain in Learn" link
     (``learn?topic=``), three readouts (steps done, average mastery,
     reviews due), the ordered milestones (concept and status chip, the
     Wikipedia extract with its revision link, resources grouped as Library,
     Read, Papers ("Most cited in OpenAlex": year, citations, DOI) and Book),
     the books (a recommended_books row reads "Recommended by X" with its
     link; an Open Library row reads "Catalogue match, not a
     recommendation"), and "Earlier roadmaps", collapsed;
   - Ask: the question form and the answer from
     ``nodes.guidance.guidance_node``, which is given the roadmap's next
     step, the weak topics from the quizzes and the finished items. Its
     rules are enforced in code: every suggestion is labelled opinion, only
     verified advice rows with a source link may be attributed to a person,
     and a crisis question is answered with a fixed pointer to professional
     help and no model call. Each attributed line reads "Opinion · <person>"
     with its source link; the attribution-validity readout is about THIS
     answer.

The "Run settings" caption names Claude (the primary model) and what it
falls back to. Rendering writes nothing; only the buttons (Build roadmap,
Get guidance, Save profile) and the "Done" boxes write. Every string from
the store, a source, a model or a user reaches HTML through html.escape or
the helpers in console.ui.
"""

from __future__ import annotations

import dataclasses
import html
import json
import logging
import os
import re

import streamlit as st

from qa_agent.console import access, nav, runs, ui
from qa_agent.evidence import learning_store as ls

logger = logging.getLogger(__name__)

PROFILE_ID = "default"
RESULT_KEY = "guide_result"
EDIT_KEY = "guide_editing"
PANEL_KEY = "guide_panel"
ROADMAP_KEY = "guide_roadmap_id"
STEP_ERROR_KEY = "guide_step_error"
EARLIER_KEY = "guide_earlier"
MAX_WEAK = 5
PANELS = {"roadmap": "Roadmap", "ask": "Ask"}
_ROADMAP_STATUS = {
    "ready": "Ready",
    "partial": "Partial: fewer than three steps passed the checks",
    "fallback": "Fallback: built from the library order and OpenAlex topics, without a model",
}
_GROUPS = ("Library", "Read", "Papers", "Book")

_LEVEL_LABELS = {1: "Beginner", 2: "Familiar", 3: "Intermediate", 4: "Advanced", 5: "Expert"}
_CS_TOPICS = [
    "Algorithms", "Data Structures", "Operating Systems", "Computer Networks", "Databases",
    "Machine Learning", "Deep Learning", "Natural Language Processing", "Computer Vision",
    "Distributed Systems", "Software Engineering", "Web Development", "Cybersecurity",
    "Theory of Computation", "Computer Architecture", "Compiler Design", "Cloud Computing",
    "DevOps", "Mobile Development", "Human-Computer Interaction",
]
_OFFLINE_LABEL = "Offline (mock model)"
_TRUE_WORDS = ("1", "true", "yes")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_LIST_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
_DISCLAIMER = (
    "Not professional career or academic advice. Read the linked source before you act on an "
    "attributed line."
)

# Scoped to this page's profile chips and roadmap; tokens only (DESIGN.md, Colors and Shapes).
_PROFILE_STYLE = (
    "<style>"
    ".pi-steps{margin:0;padding:0;list-style:none;max-width:68ch;}"
    ".pi-step{margin:0 0 var(--s-sm);font-family:var(--sans);font-size:var(--fs-small);line-height:1.45;"
    "color:var(--ink);overflow-wrap:anywhere;}"
    ".pi-step .pi-step-h{font-family:var(--serif);font-size:1.05rem;}"
    ".pi-step .pi-ex{font-family:var(--serif);font-size:1rem;margin:var(--s-2xs) 0;}"
    ".pi-step .pi-g{font-weight:600;color:var(--ink-soft);margin-right:0.3rem;}"
    ".pi-step a,.pi-books a{color:var(--link);}"
    ".pi-books{margin:0;padding-left:1.2rem;max-width:68ch;font-family:var(--sans);font-size:var(--fs-small);"
    "line-height:1.45;color:var(--ink);overflow-wrap:anywhere;}"
    ".pi-books .pi-why{color:var(--ink-soft);}"
    ".pi-profile{display:flex;flex-wrap:wrap;align-items:center;gap:var(--s-2xs);margin:0;"
    "font-family:var(--sans);font-size:var(--fs-small);line-height:1.45;color:var(--ink);}"
    ".pi-profile .pi-topic{display:inline-block;max-width:100%;overflow-wrap:anywhere;padding:0.1rem 0.5rem;"
    "border:1px solid var(--rule-strong);border-radius:2px;background:var(--manila);color:var(--ink);}"
    ".pi-profile .pi-level{font-weight:600;}"
    ".pi-profile .pi-none,.pi-profile .pi-more{color:var(--ink-soft);}"
    ".pi-goal{margin:var(--s-2xs) 0 0;max-width:68ch;font-family:var(--serif);font-size:1rem;"
    "line-height:1.4;color:var(--ink);}"
    ".pi-goal .pi-goal-l{font-family:var(--sans);font-size:var(--fs-label);font-weight:600;color:var(--ink-soft);"
    "margin-right:0.4rem;}"
    "</style>"
)


def _http(url: object) -> str | None:
    """The url when it is an http(s) link; anything else is never linked."""
    value = str(url or "").strip()
    return value if value.lower().startswith(("http://", "https://")) else None


def attribution_validity(attributions: list[dict]) -> float | None:
    """Share of this answer's attributed lines that carry an http(s) source
    link; None when the answer attributes nothing."""
    if not attributions:
        return None
    linked = sum(1 for a in attributions if _http(a.get("url")))
    return linked / len(attributions)


def _weak_topics(profile: dict) -> list[str]:
    raw = profile.get("weak_topics", "[]")
    if isinstance(raw, list):
        return [str(x) for x in raw]
    try:
        parsed = json.loads(raw or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    return [str(x) for x in parsed] if isinstance(parsed, list) else []


def every_topic_weak(weak: list[str]) -> bool:
    """True when the profile marks every listed topic weak (nothing to focus on)."""
    lowered = {w.strip().lower() for w in weak}
    return all(t.lower() in lowered for t in _CS_TOPICS)


def _level(profile: dict) -> int | None:
    if not profile:
        return None
    try:
        return max(1, min(5, int(profile.get("current_level") or 1)))
    except (TypeError, ValueError):
        return 1


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render() -> None:
    """Draw the Guide page (the body lives in _render)."""
    from qa_agent.console._pages.guide import _render

    _render()


def _render() -> None:
    ui.page_header(
        "Guide",
        deck="A roadmap built from retrieved sources, and study suggestions from your profile, your quizzes "
             "and attributed practitioner advice. The suggestions are opinions, not checked against sources.",
    )
    profile = runs.resources().store.get_profile(PROFILE_ID) or {}
    _render_profile(profile)
    panel = st.segmented_control("View", list(PANELS), format_func=lambda k: PANELS[k], default="roadmap",
                                 key=PANEL_KEY, label_visibility="collapsed") or "roadmap"
    if panel == "roadmap":
        _render_roadmap_view(profile)
        return
    _render_ask()
    result = st.session_state.get(RESULT_KEY)
    if result:
        _render_result(result)
    else:
        ui.empty_state(
            "No guidance yet",
            "Ask about your next step, for example: What should I study before system-design interviews?",
        )


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def profile_html(profile: dict) -> str:
    """The level and up to five weak topics as chips, then the goal (escaped)."""
    level = _level(profile)
    weak = _weak_topics(profile)
    parts = [f'<span class="pi-level">Level {level} · {_LEVEL_LABELS[level]}</span>' if level
             else '<span class="pi-level">Level not set</span>']
    if not weak:
        parts.append('<span class="pi-none">No weak topics set</span>')
    elif every_topic_weak(weak):
        parts.append(f'<span class="pi-none">All {len(weak)} topics marked weak</span>')
    else:
        parts.extend(f'<span class="pi-topic">{html.escape(t)}</span>' for t in weak[:MAX_WEAK])
        if len(weak) > MAX_WEAK:
            parts.append(f'<span class="pi-more">and {len(weak) - MAX_WEAK} more</span>')
    goals = str(profile.get("goals") or "").strip()
    goal_html = (f'<p class="pi-goal"><span class="pi-goal-l">Goal</span>{html.escape(goals)}</p>'
                 if goals else "")
    return f'{_PROFILE_STYLE}<div class="pi-profile">{"".join(parts)}</div>{goal_html}'


def _quiz_weak() -> list[str]:
    from qa_agent.nodes import quiz

    return quiz.weak_topics(runs.resources().store, PROFILE_ID)


def quiz_weak_html(topics: list[str]) -> str:
    """Weak topics measured by the quizzes, as chips (escaped)."""
    chips = "".join(f'<span class="pi-topic">{html.escape(t)}</span>' for t in topics[:MAX_WEAK])
    more = f'<span class="pi-more">and {len(topics) - MAX_WEAK} more</span>' if len(topics) > MAX_WEAK else ""
    return (f'{_PROFILE_STYLE}<div class="pi-profile"><span class="pi-level">Weak from your quizzes</span>'
            f"{chips}{more}</div>")


def _open_editor() -> None:
    st.session_state[EDIT_KEY] = True


def _render_profile(profile: dict) -> None:
    weak = _weak_topics(profile)
    editing = bool(st.session_state.get(EDIT_KEY))
    ui.section("Your profile")
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.html(profile_html(profile), width="stretch")
        if not editing:  # the open form has its own Save profile and Cancel
            st.button("Edit profile", key="guide_edit_profile", icon=":material/edit:", on_click=_open_editor,
                      width="content")
    quiz_weak = _quiz_weak()
    if quiz_weak:
        st.html(quiz_weak_html(quiz_weak))
    if every_topic_weak(weak):
        st.warning("Every topic is marked weak, so the guidance cannot focus. Press Edit profile and "
                   "keep the three that matter most.", title="Pick your top 3 weak topics",
                   icon=":material/filter_list:")
    if st.session_state.get(EDIT_KEY):
        _render_profile_form(profile, weak)


def _render_profile_form(profile: dict, weak: list[str]) -> None:
    goals = str(profile.get("goals") or "")
    level = _level(profile) or 1
    many = len(weak) > MAX_WEAK
    with st.form("guide_profile_form", border=False):
        new_goals = st.text_area(
            "Goals", value=goals, height=100, key="guide_goals",
            placeholder="e.g. Land a backend engineering role within 6 months",
        )
        new_level = st.slider(
            "Your level", min_value=1, max_value=5, value=level, key="guide_level",
            help="1 Beginner · 2 Familiar · 3 Intermediate · 4 Advanced · 5 Expert",
        )
        options = sorted(set(_CS_TOPICS) | set(weak))
        new_weak = st.multiselect(
            "Weak topics", options=options, default=[] if many else weak, key="guide_weak",
            max_selections=MAX_WEAK,
            help="Up to 5 topics you find hardest. The guidance focuses on these.",
        )
        if many:
            st.caption(f"{len(weak)} topics were marked weak. Pick your top 3.")
        with st.container(horizontal=True, gap="small"):
            saved = st.form_submit_button("Save profile", key="guide_save", width="content")
            cancelled = st.form_submit_button("Cancel", type="tertiary", key="guide_cancel", width="content")
    if cancelled:
        st.session_state[EDIT_KEY] = False
        st.rerun()
    if saved:
        try:
            access.require_owner("Saving the profile")
        except access.OwnerRequired as exc:
            st.error(str(exc), title="Profile not saved", icon=":material/lock:")
            return
        store = runs.resources().store
        if store.get_profile(PROFILE_ID) is None:
            store.create_profile(PROFILE_ID)
        store.update_profile(PROFILE_ID, goals=new_goals, current_level=int(new_level),
                             weak_topics=json.dumps(list(new_weak)))
        st.session_state[EDIT_KEY] = False
        st.toast("Profile saved.")
        st.rerun()


# ---------------------------------------------------------------------------
# Question
# ---------------------------------------------------------------------------


def _env_true(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in _TRUE_WORDS


def _claude_line(draft: object) -> str:
    """What the draft-type calls will use, naming Claude first."""
    from qa_agent.models import claude_spend_summary

    name = draft.name() if hasattr(draft, "name") else str(draft)
    spend = claude_spend_summary()
    budget = f"${spend.spent_usd:.2f} of ${spend.cap_usd:.2f} spent today"
    if getattr(draft, "prefers_single_call", False):
        fallbacks = [m for m in getattr(draft, "fallback_models", []) or [] if m != name]
        then = f", falls back to {', '.join(fallbacks)}" if fallbacks else ""
        return f"Claude ({name}) first{then} · {budget}"
    if spend.active and not spend.primary:
        return f"Draft {name} · Claude is paused: {budget}"
    if spend.active:
        return f"Draft {name} · Claude is on but not used by this page's models"
    return f"Draft {name} · Claude is off (ANTHROPIC_API_KEY or ANTHROPIC_PRIMARY)"


def _model_settings(prefix: str = "guide") -> runs.RunConfig:
    """"Run settings": one offline toggle and a line naming the model the
    calls will use (Claude first when it is on and today's budget allows).

    QA_AGENT_MOCK_MODELS=1 forces offline (mock model, replay cassettes for
    the roadmap's sources).
    """
    forced = _env_true("QA_AGENT_MOCK_MODELS")
    key = f"{prefix}_offline"
    if forced or key not in st.session_state:
        st.session_state[key] = forced
    offline = bool(st.toggle(_OFFLINE_LABEL, key=key, disabled=forced,
                             help="Offline uses a deterministic mock model and recorded source responses: "
                                  "no model or source is called."))
    probe = runs.RunConfig(offline=offline or forced, scholar_mode="replay" if offline or forced else "live",
                           draft_name="", verify_name="",
                           forced_offline_reason=runs.MOCK_REASON if forced else None)
    draft, verify = runs.build_models(probe)
    cfg = dataclasses.replace(probe, draft_name=draft.name(), verify_name=verify.name())
    line = f"Draft MockModel ({cfg.draft_name})" if cfg.offline else _claude_line(draft)
    if forced:
        line += f" · {runs.MOCK_REASON}"
    st.caption(line)
    return cfg


def _render_ask() -> None:
    ui.section("Question")
    with st.form("guide_form", border=False):
        question = st.text_input(
            "Your question",
            placeholder="e.g. What should I study next to prepare for system-design interviews?",
            key="guide_question",
        )
        question_error = st.empty()
        with st.expander("Run settings"):
            cfg = _model_settings("guide")
        asked = st.form_submit_button("Get guidance", type="primary", icon=":material/explore:",
                                      key="guide_ask", width="content")
    if asked:
        if not question.strip():
            question_error.error("Type a question first", icon=":material/error:")
        else:
            st.session_state[RESULT_KEY] = _ask(question.strip(), cfg)


def _learner_data() -> dict:
    """The next step of the newest roadmap and the weak topics from the quizzes."""
    from qa_agent.nodes import roadmap

    store = runs.resources().store
    return {"next_step": roadmap.next_step_title(store, PROFILE_ID), "quiz_weak_topics": _quiz_weak()}


def _ask(question: str, cfg: runs.RunConfig) -> dict:
    """Call the guidance node; returns what the page shows (never raises)."""
    from qa_agent.library.seed_advice import seed_advice
    from qa_agent.nodes.guidance import guidance_node

    res = runs.resources()
    draft_model, _ = runs.build_models(cfg)
    model = getattr(draft_model, "last_model_used", None) or draft_model.name()
    with st.spinner("Writing guidance…"):
        try:
            seed_advice(res.store)  # curated, unverified seed rows (idempotent)
            out = guidance_node({"question": question, "profile_id": PROFILE_ID, **_learner_data()},
                                draft_model, res.store, res.prompt_store)
        except Exception as exc:  # shown in place
            logger.exception("Guidance failed for %r", question)
            return {"question": question, "error": f"{type(exc).__name__}: {exc}", "model": model}
    model = getattr(draft_model, "last_model_used", None) or model
    return {"question": question, "model": model, **out}


# ---------------------------------------------------------------------------
# Roadmap
# ---------------------------------------------------------------------------


def _current_roadmap() -> dict | None:
    store = runs.resources().store
    rid = st.session_state.get(ROADMAP_KEY)
    roadmap = ls.get_roadmap(store, rid) if rid else None
    roadmap = roadmap or ls.latest_roadmap(store, PROFILE_ID)
    if roadmap is not None:
        roadmap["steps"] = ls.get_roadmap_steps(store, roadmap["id"], PROFILE_ID)
    return roadmap


def _render_roadmap_view(profile: dict) -> None:
    ui.section("Roadmap")
    with st.form("guide_roadmap_form", border=False):
        topic = st.text_input("Goal or topic", key="guide_roadmap_topic",
                              placeholder="e.g. gradient descent, B-trees, TCP congestion control")
        topic_error = st.empty()
        level = st.slider("Your level", min_value=1, max_value=5, value=_level(profile) or 2,
                          key="guide_roadmap_level",
                          help="1 Beginner · 2 Familiar · 3 Intermediate · 4 Advanced · 5 Expert")
        with st.expander("Run settings"):
            cfg = _model_settings("guide_roadmap")
            refresh = st.checkbox("Rebuild even if a roadmap from the last 7 days exists",
                                  key="guide_roadmap_refresh",
                                  help="A ready roadmap built by the same model is reused for 7 days. "
                                       "A fallback or partial roadmap is always rebuilt.")
        build = st.form_submit_button("Build roadmap", type="primary", icon=":material/route:",
                                      key="guide_build", width="content")
    if build:
        if not topic.strip():
            topic_error.error("Type a goal or topic first", icon=":material/error:")
        else:
            _build(topic.strip(), int(level), cfg, refresh=bool(refresh))

    error = st.session_state.pop(STEP_ERROR_KEY, None)
    if error:
        st.error(error, title="Progress not saved", icon=":material/lock:")
    roadmap = _current_roadmap()
    if roadmap is None:
        ui.empty_state("No roadmap yet", "Type a goal or topic above and press Build roadmap.")
        return
    _render_roadmap(roadmap)
    _render_earlier(roadmap["id"])


def _build(topic: str, level: int, cfg: runs.RunConfig, refresh: bool = False) -> None:
    """Build (or reuse, unless ``refresh``) the roadmap; errors are shown in place."""
    from qa_agent.nodes import roadmap as roadmap_node
    from qa_agent.servers.learning import build_learning_server

    try:
        access.require_owner("Building a roadmap")
    except access.OwnerRequired as exc:
        st.error(str(exc), title="Roadmap not built", icon=":material/lock:")
        return
    res = runs.resources()
    draft_model, _ = runs.build_models(cfg)
    learning = build_learning_server(cfg.scholar_mode if cfg.scholar_mode in ("live", "replay") else "live")
    with st.spinner("Gathering the structure and ordering the steps…"):
        try:
            built = roadmap_node.build_roadmap({"topic": topic, "goal": topic, "level": level,
                                                "profile_id": PROFILE_ID, "refresh": refresh},
                                               draft_model, learning, res.store, res.prompt_store)
        except Exception as exc:  # noqa: BLE001 - shown in place
            logger.exception("Roadmap failed for %r", topic)
            st.error(f"{type(exc).__name__}: {exc}", title="The roadmap could not be built",
                     icon=":material/error:")
            return
    st.session_state[ROADMAP_KEY] = built["id"]
    if built.get("cached"):
        st.toast("Reused the roadmap built for this topic and level in the last 7 days. "
                 "Tick Rebuild under Run settings to build a new one.")


def _link(url: object, text: object) -> str:
    href = _http(url)
    label = html.escape(str(text or ""))
    return f'<a href="{html.escape(href)}" target="_blank" rel="noopener">{label}</a>' if href else label


def _recommender(notes: object) -> str:
    match = re.search(r"recommended by ([^;]+)", str(notes or ""), flags=re.IGNORECASE)
    return match.group(1).strip() if match else "a named practitioner"


def resource_html(r: dict) -> str:
    """One resource line: a link from the retrieved record and its facts."""
    meta = r.get("meta") or {}
    kind = r.get("kind")
    bits: list[str] = []
    if kind == "paper":
        bits.append("Most cited in OpenAlex")
        if meta.get("year"):
            bits.append(str(meta["year"]))
        if meta.get("cited_by_count") is not None:
            bits.append(f"{ui.fmt_count(meta['cited_by_count'])} citations")
    elif kind == "recommended_book":
        bits.append(f"Recommended by {_recommender(meta.get('notes'))}")
    elif kind == "catalogue_book":
        bits.append("Catalogue match, not a recommendation")
        if meta.get("authors"):
            bits.append(str(meta["authors"]))
        if meta.get("year"):
            bits.append(str(meta["year"]))
    elif kind in ("wikibooks", "wikiversity"):
        bits.append(kind.capitalize())
    elif kind == "wikipedia":
        bits.append("Wikipedia")
    elif kind == "library":
        bits.append("Library")
    doi = ui.ident(meta["doi"]) if kind == "paper" and meta.get("doi") else ""
    facts = " · ".join(html.escape(b) for b in bits)
    return f'{_link(r.get("url"), r.get("title"))} <span class="pi-why">{facts}</span> {doi}'.rstrip()


def step_html(i: int, step: dict, is_next: bool) -> str:
    state = "Done" if step.get("done") else ("Next" if is_next else "To do")
    mark = ui.mark("supported" if step.get("done") else ("not_found" if is_next else "pending"), state)
    mastery = step.get("mastery")
    mastery_text = f" · mastery {mastery:.0%}" if mastery is not None else ""
    parts = [f'<p class="pi-step-h">{i}. {html.escape(str(step.get("concept") or ""))} {mark}'
             f'<span class="pi-why">{html.escape(mastery_text)}</span></p>']
    if step.get("description"):
        source = (f' {ui.ident(step["description_url"], "link", href=step["description_url"])}'
                  if _http(step.get("description_url")) else "")
        parts.append(f'<p class="pi-ex">{html.escape(str(step["description"]))}{source}</p>')
    groups: dict[str, list[str]] = {}
    for r in step.get("resources") or []:
        groups.setdefault(str(r.get("group") or "Read"), []).append(resource_html(r))
    for group in _GROUPS:
        for line in groups.get(group, []):
            parts.append(f'<div><span class="pi-g">{group}</span>{line}</div>')
    return f'<li class="pi-step">{"".join(parts)}</li>'


def _toggle_step(step_id: str, key: str) -> None:
    done = bool(st.session_state.get(key))
    try:
        access.require_owner("Marking a roadmap step")
    except access.OwnerRequired as exc:
        st.session_state[key] = not done
        st.session_state[STEP_ERROR_KEY] = str(exc)
        return
    ls.set_step_status(runs.resources().store, PROFILE_ID, step_id, "done" if done else "todo")


def _render_roadmap(roadmap: dict) -> None:
    from qa_agent.nodes import roadmap as roadmap_node

    store = runs.resources().store
    progress = roadmap_node.roadmap_progress(store, PROFILE_ID, roadmap)
    steps = progress["steps"]
    status = _ROADMAP_STATUS.get(roadmap.get("status"), str(roadmap.get("status") or ""))
    st.caption(f"{roadmap.get('goal') or roadmap.get('topic')} · level {roadmap.get('level')} · {status} · "
               f"built {ui.fmt_time(roadmap.get('created_at'))}")
    nxt = progress["next"]
    if nxt is not None:
        concept = str(steps[nxt]["concept"])
        with st.container(border=True):
            st.html(f'<p class="pi-goal"><span class="pi-goal-l">Next best step</span>{html.escape(concept)}</p>')
            st.page_link(nav.page_for("learn"), label="Explain in Learn", icon=nav.ICONS["learn"],
                         query_params={"topic": concept})
    elif steps:
        st.success("Every step is done.", icon=":material/check_circle:")
    due = ls.card_counts(store, PROFILE_ID)["due_now"]
    ui.gate_readouts([
        {"label": "Steps done", "value": f"{progress['done']}/{progress['total']}"},
        {"label": "Average mastery", "value": progress["average_mastery"], "fmt": ".0%",
         "note": "no step quizzed yet"},
        {"label": "Reviews due", "value": str(due)},
    ])
    if not steps:
        ui.empty_state("No steps", "No candidate concept had a resource. Try a broader topic.")
        return
    st.html(f'{_PROFILE_STYLE}<ol class="pi-steps">'
            + "".join(step_html(i, s, i - 1 == nxt) for i, s in enumerate(steps, 1)) + "</ol>")
    with st.container(horizontal=True):
        for i, step in enumerate(steps, 1):
            key = f"guide_done_{step['id']}"
            if key not in st.session_state:
                st.session_state[key] = step.get("status") in ("done", "skipped")
            st.checkbox(f"{i} done", key=key, on_change=_toggle_step, args=(step["id"], key))
    _render_books(roadmap)


def _render_books(roadmap: dict) -> None:
    resources = list((roadmap.get("candidates") or {}).get("resources") or [])
    books = [r for r in resources if r.get("kind") == "recommended_book"] + \
            [r for r in resources if r.get("kind") == "catalogue_book"]
    if not books:
        return
    ui.section("Books", caption="Recommendations carry the recommender's link; catalogue matches are not advice.")
    st.html(f'{_PROFILE_STYLE}<ul class="pi-books">' + "".join(f"<li>{resource_html(b)}</li>" for b in books)
            + "</ul>")


def _open_earlier() -> None:
    picked = st.session_state.get("guide_earlier_pick")
    if picked:
        st.session_state[ROADMAP_KEY] = picked


def _render_earlier(current: str) -> None:
    box = st.expander("Earlier roadmaps", key=EARLIER_KEY, on_change="rerun")
    if not box.open:
        return
    with box:
        rows = ls.list_roadmaps(runs.resources().store, PROFILE_ID, limit=20)
        labels = {r["id"]: f"{ui.fmt_time(r.get('created_at'))} · {r.get('goal') or r.get('topic')} · "
                           f"level {r.get('level')} · {r.get('status')}" for r in rows}
        st.session_state["guide_earlier_pick"] = current if current in labels else None
        st.selectbox("Open a roadmap", list(labels), format_func=lambda rid: labels.get(rid, rid),
                     key="guide_earlier_pick", on_change=_open_earlier)


# ---------------------------------------------------------------------------
# Answer
# ---------------------------------------------------------------------------


def _inline(text: str) -> str:
    safe = html.escape(text)
    return _BOLD_RE.sub(lambda m: f"<strong>{m.group(1)}</strong>", safe)


def guidance_html(text: str) -> str:
    """The guidance in the Reading serif (``pi-prose``): paragraphs and simple
    lists, every string escaped."""
    blocks = [b for b in re.split(r"\n\s*\n", str(text or "").strip()) if b.strip()]
    out: list[str] = []
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        if all(_LIST_RE.match(ln) for ln in lines) and not lines[0].lstrip().startswith(("—", "–")):
            items = "".join(f"<li>{_inline(_LIST_RE.sub('', ln, count=1))}</li>" for ln in lines)
            out.append(f"<ul>{items}</ul>")
        else:
            out.append("<p>" + "<br>".join(_inline(ln.strip()) for ln in lines) + "</p>")
    return f'<div class="pi-prose">{"".join(out)}</div>'


def _advice_html(a: dict) -> str:
    """One attributed line: "Opinion · <person>" with its source link; without
    a link it reads "Unverified: no source link" and names nobody."""
    text = str(a.get("text") or "")
    url = _http(a.get("url"))
    if url:
        person = str(a.get("practitioner") or "").strip() or "Unnamed practitioner"
        quote = ui.aside(text, who=f"Opinion · {person}", render=False)
        return f'{quote}<div>{ui.ident(url, "link", href=url)}</div>'
    quote = ui.aside(text, who="Opinion", render=False)
    return f'{quote}<div>{ui.mark("not_found", "Unverified: no source link")}</div>'


def _render_result(result: dict) -> None:
    from qa_agent.nodes.guidance import CRISIS_STATEMENT

    ui.section("Guidance", caption=f"Opinion, drafted by {result.get('model') or 'the model'}.")
    if result.get("error"):
        st.error(result["error"], title="The guidance could not be written", icon=":material/error:")
        return
    text = str(result.get("guidance") or "")
    if result.get("crisis_notice"):
        st.warning(CRISIS_STATEMENT, title="Not a substitute for professional help", icon=":material/support:")
        text = text.replace(CRISIS_STATEMENT, "").strip()
    st.html(guidance_html(text))

    attributions = list(result.get("attributions") or [])
    if attributions:
        ui.section("Attributed advice", caption="Verified advice rows the guidance quotes.")
        st.html("".join(_advice_html(a) for a in attributions))

    validity = attribution_validity(attributions)
    linked = sum(1 for a in attributions if _http(a.get("url")))
    note = (f"{linked} of {len(attributions)} attributed lines link a source · target 100%"
            if attributions else "no attributed lines in this answer")
    ui.gate_readouts([{"label": "Attribution validity", "value": validity, "gate": 1.0,
                       "fmt": ".0%", "note": note}])
    st.caption(_DISCLAIMER)
