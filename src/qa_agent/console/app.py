"""Console entry point: the Paper & Ink shell.

Run with: streamlit run src/qa_agent/console/app.py

The shell owns the page registry, the stylesheet, the logo, the Claude
unlock box and the Read measure. The run state lives in the state chip on
each page's title row (ui.page_header: the kill switch, else today's Claude
budget).

* Public mode (the default; see console/access.py): st.navigation registers
  Ask and FAQ only, answers come from the free models, and the sidebar
  holds the Claude unlock box (access.render_claude_unlock). ``?run=<id>``
  opens only runs started in this session or runs the answer cache made
  public (access.can_view_run).
* Owner mode (``QA_CONSOLE_OWNER=1`` in .env, or the owner password typed
  into the unlock box): every page, grouped as DESIGN.md lists them, with
  the answer review queue count (eval runs left out) in its nav title.
  ``expanded=True`` lists every page (no "View more" fold); each section
  header still folds its own pages. The unlock box's callback runs before
  the script, so the rerun after Unlock or Lock rebuilds the navigation.

Each module in ``_pages/`` exposes ``render()``; console.nav registers them
(a lazy runner imports a page only when it is open). runs.bootstrap()
adopts ``?run=<id>`` as the current run before the page renders, so a link
opens the same run on every page.

On a Hugging Face Space, data_sync.start_background_pusher() starts (once
per process) the thread that copies data/ to the private dataset; it is a
no-op everywhere else (docs/deploy.md).
"""

from __future__ import annotations

import logging

import streamlit as st

from qa_agent.console import access, data_sync, nav, runs, ui

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="QA Agent",
    page_icon=":material/fact_check:",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, a closed drawer on phones
)


def _review_queue_count() -> int:
    """Answer review's default Waiting list (eval runs left out):
    runs.review_queue_count, the same count Answer review and Monitor show."""
    try:
        return runs.review_queue_count()
    except Exception as exc:  # noqa: BLE001 - a broken database must not break the shell
        logger.warning("Could not count the review queue: %s", exc)
        return 0


def _store() -> object | None:
    try:
        return runs.resources().store
    except Exception as exc:  # noqa: BLE001 - no store: only this session's runs open
        logger.warning("Could not open the store: %s", exc)
        return None


def _guard_public_run() -> None:
    """Public mode: drop a ``?run=`` this session may not open (not started
    here and not made public by the answer cache)."""
    started = st.session_state.get(runs.LAST_STARTED_KEY)
    if isinstance(started, dict):
        access.remember_run(started.get("run_id"))
    access.remember_run(st.session_state.get(runs.PENDING_KEY))
    requested = st.query_params.get("run")
    if requested and not access.can_view_run(_store(), requested):
        del st.query_params["run"]
        if st.session_state.get(runs.RUN_KEY) == requested:
            del st.session_state[runs.RUN_KEY]


owner = access.is_owner()
if owner:
    # expanded=True: with 14 pages, 1.67 would otherwise fold the menu to ten
    # entries behind a "View more" link.
    page = st.navigation(nav.sections({"review": _review_queue_count()}), position="sidebar", expanded=True)
else:
    page = st.navigation(nav.public_pages(), position="sidebar")

# The default page reports url_path "" (it is served at the root).
page_key = page.url_path or nav.DEFAULT

ui.inject_css()

sidebar_logo, paper_mark = ui.logo_paths()
st.logo(sidebar_logo, size="large", icon_image=paper_mark)
access.render_claude_unlock()
runs.warm_embeddings()
data_sync.start_background_pusher()

if not owner:
    _guard_public_run()
runs.bootstrap()

if page_key in nav.READING:
    with ui.read_column():
        page.run()
else:
    page.run()
