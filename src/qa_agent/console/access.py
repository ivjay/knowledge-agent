"""Public mode and owner mode for the console (DESIGN.md, Navigation).

The Demo page and the workbench are one app with no login. The app starts
in public mode and opens the workbench only when the owner flag is set:
``QA_CONSOLE_OWNER=1`` in ``.env``, read through ``config.get_settings()``.
Anything else means public, so the app fails closed.

* Public mode: ``st.navigation`` registers Demo only, the sidebar holds no
  page list, and ``?run=<id>`` opens only runs started in the same browser
  session (:func:`allow_run`).
* Owner mode: every page is registered. Every write handler still calls
  :func:`require_owner` before it acts, so a page registered by mistake
  cannot write.

``st.login`` with an owner check on ``st.user`` is the later route for a
deployed workbench; it needs the ``streamlit[auth]`` extra (a new
dependency, the owner's call).
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from qa_agent.config import get_settings

SESSION_RUNS_KEY = "qa_session_runs"
"""Session state: the run ids started in this browser session (public mode)."""


class OwnerRequired(PermissionError):
    """Raised by :func:`require_owner` when the console is in public mode."""


def is_owner() -> bool:
    """True only when ``QA_CONSOLE_OWNER=1`` comes through the settings."""
    try:
        return bool(get_settings().console_owner)
    except Exception:  # noqa: BLE001 - any doubt means public
        return False


def require_owner(action: str = "This action") -> None:
    """Raise :class:`OwnerRequired` unless the console is in owner mode.

    Call it first in every write handler (save an answer review, the kill
    switch, save or promote a prompt, run the eval set, ingest, run tests,
    save the profile, build a roadmap)::

        def _save_review(run_id: str) -> None:
            access.require_owner("Saving an answer review")
            ...
    """
    if not is_owner():
        raise OwnerRequired(f"{action} needs owner mode (QA_CONSOLE_OWNER=1 in .env).")


def remember_run(run_id: Any) -> None:
    """Record a run id as started in this session, so public ``?run=`` may open it."""
    if not run_id:
        return
    runs = st.session_state.setdefault(SESSION_RUNS_KEY, [])
    if str(run_id) not in runs:
        runs.append(str(run_id))


def allow_run(run_id: Any) -> bool:
    """Whether this session may open ``run_id``: always for the owner, and in
    public mode only for a run started in this session."""
    if is_owner():
        return True
    return bool(run_id) and str(run_id) in st.session_state.get(SESSION_RUNS_KEY, [])
