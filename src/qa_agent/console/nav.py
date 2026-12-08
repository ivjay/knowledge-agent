"""The workbench page registry, shared by the shell and every deep link.

``app.py`` passes :func:`sections` (owner mode) or :func:`public_pages`
(public mode: Ask and FAQ; see ``console/access.py``) to ``st.navigation``.
The Ask page keeps the url_path ``demo`` so old links still open it.
Any page links to
any other with :func:`page_for` (``runs.page_link`` wraps it with the run
id): Streamlit hashes a page by its ``url_path`` alone, so a fresh
``st.Page(RUNNERS[url_path], url_path=url_path)`` resolves to the page the
shell registered.

Each page module in ``_pages/`` exposes ``render()``; its runner imports the
module only when the page is open, so plotly and langfuse still load on
demand.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

import streamlit as st

# The page served at the root URL.
DEFAULT = "demo"

# url_path -> module in qa_agent.console._pages (the Test page's module is
# test_page, served at /test).
MODULES: dict[str, str] = {
    "demo": "demo",
    "faq": "faq",
    "learn": "learn",
    "guide": "guide",
    "observe": "observe",
    "transform": "transform",
    "rag": "rag",
    "prompt": "prompt",
    "evaluations": "evaluations",
    "datasets": "datasets",
    "analyze": "analyze",
    "review": "review",
    "monitor": "monitor",
    "library": "library",
    "test": "test_page",
}

TITLES: dict[str, str] = {
    "demo": "Ask",
    "faq": "FAQ",
    "learn": "Learn",
    "guide": "Guide",
    "observe": "Observe",
    "transform": "Transform",
    "rag": "RAG",
    "prompt": "Prompts",
    "evaluations": "Evaluations",
    "datasets": "Datasets",
    "analyze": "Analyze",
    "review": "Answer review",
    "monitor": "Monitor",
    "library": "Library",
    "test": "Tests",
}

ICONS: dict[str, str] = {
    "demo": ":material/forum:",
    "faq": ":material/quiz:",
    "learn": ":material/school:",
    "guide": ":material/explore:",
    "observe": ":material/visibility:",
    "transform": ":material/transform:",
    "rag": ":material/manage_search:",
    "prompt": ":material/edit_note:",
    "evaluations": ":material/grading:",
    "datasets": ":material/dataset:",
    "analyze": ":material/query_stats:",
    "review": ":material/rate_review:",
    "monitor": ":material/monitor_heart:",
    "library": ":material/local_library:",
    "test": ":material/science:",
}

HELP: dict[str, str] = {
    "demo": "Ask a question: steps appear as they finish, then a cited answer that passed "
            "verification and the final check, or an honest abstention.",
    "faq": "Questions answered before, with their checked answers.",
    "learn": "A topic explained at your level with citations, a study path and quizzes.",
    "guide": "Study and career guidance from your profile and attributed practitioner advice.",
    "observe": "One run step by step: each node's timing, model and recorded output.",
    "transform": "How raw source responses become clean, tiered passages for the draft.",
    "rag": "Retrieved passages with ranks and scores; which ones the draft kept and cited.",
    "prompt": "Versioned prompts for plan, draft, verify, the final check and Learn.",
    "evaluations": "Every gate metric per question and per run, with history and the eval runner.",
    "datasets": "The eval question set and the source records behind each answer.",
    "analyze": "Why runs failed; compare two eval runs side by side.",
    "review": "Mark each answer correct, partly correct or wrong, with a note.",
    "monitor": "Alerts, the Claude budget, source health, review counts and the kill switch.",
    "library": "The standing CS library: manifest, ingest status, licences and chunk counts.",
    "test": "Run unit, replay and injection tests, or step through one question.",
}

# Section name -> url_paths, in sidebar order ("" is the unlabelled top group).
# Owner mode only; public mode registers PUBLIC_PAGES (public_pages()).
SECTION_PAGES: dict[str, tuple[str, ...]] = {
    "": ("demo", "faq"),
    "Answer review": ("review", "monitor"),
    "Run stages": ("observe", "transform", "rag", "prompt"),
    "Evaluation": ("evaluations", "datasets", "analyze"),
    "Learning": ("learn", "guide"),
    "Sources and tests": ("library", "test"),
}

# url_path -> section name.
SECTION_OF: dict[str, str] = {
    path: section for section, paths in SECTION_PAGES.items() for path in paths
}

# The pages a visitor sees, in order.
PUBLIC_PAGES: tuple[str, ...] = ("demo", "faq")

# Read pages: the shell sets them in the 48rem measure (ui.read_column()).
READING: frozenset[str] = frozenset({"demo", "faq", "learn", "guide"})


def _runner(module: str) -> Callable[[], None]:
    def run() -> None:
        importlib.import_module(f"qa_agent.console._pages.{module}").render()

    run.__name__ = f"render_{module}"
    return run


# url_path -> function that imports the page module and calls its render().
RUNNERS: dict[str, Callable[[], None]] = {path: _runner(mod) for path, mod in MODULES.items()}


def page_for(url_path: str, *, title: str | None = None) -> st.Page:
    """A fresh st.Page for a registered url_path (KeyError for an unknown one).

    It hashes like the page the shell registered (Streamlit hashes a page by
    its url_path), so st.page_link and st.switch_page resolve to it.
    ``title`` overrides the nav title (Answer review's queue count).
    """
    if url_path not in RUNNERS:
        raise KeyError(f"unknown page {url_path!r}; known: {sorted(RUNNERS)}")
    return st.Page(
        RUNNERS[url_path],
        title=title or TITLES[url_path],
        icon=ICONS[url_path],
        help=HELP[url_path],
        url_path=url_path,
        default=url_path == DEFAULT,
    )


def nav_title(url_path: str, counts: dict[str, int] | None = None) -> str:
    """The nav title, with a count when one is given and non-zero ("Answer review · 24")."""
    n = (counts or {}).get(url_path) or 0
    return f"{TITLES[url_path]} · {n:,}" if n > 0 else TITLES[url_path]


def sections(counts: dict[str, int] | None = None) -> dict[str, list[st.Page]]:
    """Owner mode: what app.py passes to st.navigation, {section: [st.Page, ...]}.

    ``counts`` maps url_path -> a count for its nav title (the review queue).
    """
    return {
        section: [page_for(path, title=nav_title(path, counts)) for path in paths]
        for section, paths in SECTION_PAGES.items()
    }


def public_pages() -> list[st.Page]:
    """Public mode: Ask and FAQ. Every other URL falls back to Ask."""
    return [page_for(path) for path in PUBLIC_PAGES]
