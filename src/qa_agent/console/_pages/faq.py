"""FAQ page (url_path ``faq``, public): answers given earlier, free to read.

The list is answer_cache.faq_entries: unexpired answered cache entries,
pinned first (an answer a person marked correct: "Checked by a person"),
then the most asked, then the newest, with a search box over the
questions. Privacy: a visitor sees only the pinned entries (answers the
owner reviewed correct); unpinned entries, other people's unreviewed
questions, are listed and opened in owner mode only. Opening one shows that cached answer in full, rendered by the
Ask page's result block (demo._render_result) from the source run's record
(evidence.runview.load_run), with "Answered earlier on <date> · from
cache". Opening an answer starts no run, calls no model and never touches
the visitor quota; it is not counted as a cache hit either (only a served
question is).

Question and answer text reach HTML only through the escaping ui helpers.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from qa_agent.console import access, runs, ui
from qa_agent.evidence import answer_cache
from qa_agent.evidence.runview import load_run

SEARCH_KEY = "faq_search"
OPEN_KEY = "faq_open"
OPEN_PREFIX = "faq_open_"
BACK_KEY = "faq_back"
LIMIT = 50


def open_key(run_id: str) -> str:
    return f"{OPEN_PREFIX}{run_id}"


def _open(run_id: str) -> None:
    st.session_state[OPEN_KEY] = run_id


def _close() -> None:
    st.session_state.pop(OPEN_KEY, None)


def _day(value: Any) -> str:
    return ui.fmt_time(value).split(",")[0]


def _meta(entry: dict) -> str:
    """"Checked by a person · Asked 3 times · Answered 8 Dec 2026"."""
    bits = []
    if entry.get("pinned"):
        bits.append("Checked by a person")
    hits = int(entry.get("hits") or 0)
    if hits:
        bits.append(f"Asked {hits + 1} times" if hits > 1 else "Asked twice")
    bits.append(f"Answered {_day(entry.get('finished_at') or entry.get('created_at'))}")
    return " · ".join(bits)


def _render_open(store: Any, run_id: str) -> bool:
    """The opened answer; False when it is no longer public (the list shows instead)."""
    if not answer_cache.is_public_run(store, run_id, pinned_only=not access.is_owner()):
        _close()
        return False
    view = load_run(store, run_id)
    if view is None:
        _close()
        return False
    from qa_agent.console._pages import demo

    st.button("All answers", key=BACK_KEY, on_click=_close, icon=":material/arrow_back:", type="tertiary")
    st.subheader(view.question, anchor=False)
    run = view.run or {}
    st.caption(f"Answered earlier on {_day(run.get('finished_at') or run.get('started_at'))} · from cache")
    demo._render_result(view, owner=access.is_owner(), animate=False)
    return True


def _render_list(store: Any) -> None:
    query = st.text_input("Search the answers", key=SEARCH_KEY, placeholder="binary search",
                          icon=":material/search:")
    owner = access.is_owner()
    entries = answer_cache.faq_entries(store, query=query or None, limit=LIMIT, pinned_only=not owner)
    if not entries:
        if (query or "").strip():
            ui.empty_state("No answer matches", "Try fewer words, or ask the question on the Ask page.")
        elif owner:
            ui.empty_state("No answers yet", "Answers appear here once questions have been asked and checked.")
        else:
            ui.empty_state("No answers yet", "Answers appear here once a person has checked them.")
        return
    for entry in entries:
        with st.container(border=True):
            st.button(entry["question"] or entry["key"], key=open_key(entry["run_id"]), type="tertiary",
                      on_click=_open, args=(entry["run_id"],))
            st.caption(_meta(entry))


def render() -> None:
    ui.page_header("Asked before", deck="Answers given earlier, each one checked against its sources. "
                                        "Reading them is free.", chip=False)
    store = runs.resources().store
    opened = st.session_state.get(OPEN_KEY)
    if opened and _render_open(store, str(opened)):
        return
    _render_list(store)
