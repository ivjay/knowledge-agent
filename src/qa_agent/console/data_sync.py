"""Keep the hosted app's data/ in the private dataset (qa_agent.hf_sync).

Everything here is a no-op unless hf_sync.hosted(): HF_DATA_REPO and
HF_TOKEN set, and SPACE_ID (the Docker Space) or HF_DATA_PUSH=1 (Streamlit
Community Cloud secrets). A laptop has neither, so it never pulls over its
local data and never pushes. Errors are logged, never raised: the console
must render.

- pull_hosted_data(): once per process, before anything opens data/ (app.py
  calls it first, inside st.cache_resource, so other first sessions wait for
  it). Streamlit Community Cloud runs no entrypoint script, so this is its
  start-up pull; the Docker Space's scripts/space_start.py pulls before
  Streamlit starts and sets HF_DATA_PULLED=1, so the console skips it there.
  A failed or unverified pull blocks every push of this data folder (hf_sync).
- start_background_pusher(): app.py calls it on every script run; only the
  first call starts the thread that pushes data/ every HF_DATA_PUSH_MINUTES
  (default 30, at least 5) when it changed.
- request_push(): app.py calls it after every script run (a finished run and
  a saved review each end in one); the pusher pushes once things are quiet
  (hf_sync.BackgroundPusher.nudge, debounced). It only sets a flag: no
  Streamlit call ever runs in the pusher thread.
- status(): what the owner's Hosting diagnostics show (no token).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Mapping

from qa_agent import hf_sync
from qa_agent.hf_sync import (
    BackgroundPusher,
    SyncPaths,
    enabled,
    hosted,
    on_space,
    push_interval_s,
    repo_id,
    token,
)

logger = logging.getLogger(__name__)

# Set by scripts/space_start.py for the Streamlit child once it has pulled.
PULLED_ENV = "HF_DATA_PULLED"

_lock = threading.Lock()
_pusher: BackgroundPusher | None = None
_pull_lock = threading.Lock()
_pull_status: str | None = None


def _paths() -> SyncPaths:
    return SyncPaths.from_settings()


def _pull(paths: SyncPaths, repo: str, hf_token: str, **kwargs: Any) -> hf_sync.PullResult:
    return hf_sync.pull(paths, repo, hf_token, **kwargs)


def _values(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def pull_hosted_data(env: Mapping[str, str] | None = None) -> str:
    """Restore data/ from the dataset once per process when hosted.

    Returns "skipped" (not hosted: a laptop, tests), "entrypoint" (the
    Space's start script already pulled), or the pull status (restored,
    kept, unverified, empty, failed). Later calls return the first call's
    result; a call made while the first is running waits for it."""
    global _pull_status
    values = _values(env)
    with _pull_lock:
        if _pull_status is not None:
            return _pull_status
        if not hosted(values):
            status = "skipped"
        elif (values.get(PULLED_ENV) or "").strip() == "1":
            status = "entrypoint"
        else:
            try:
                status = _pull(_paths(), repo_id(values), token(values)).status
            except Exception as exc:  # noqa: BLE001 - the console must still render
                logger.error("Start-up data pull failed: %s", type(exc).__name__)
                status = "failed"
        logger.info("Start-up data pull: %s", status)
        _pull_status = status
        return status


def start_background_pusher(env: Mapping[str, str] | None = None) -> bool:
    """Start the pusher thread; True only for the call that started it."""
    global _pusher
    values = _values(env)
    if not (on_space(values) and enabled(values)):
        return False
    with _lock:
        if _pusher is not None:
            return False
        try:
            pusher = BackgroundPusher(_paths(), repo_id(values), token(values), push_interval_s(values))
            pusher.start()
        except Exception as exc:  # noqa: BLE001 - the console must still render
            logger.error("Could not start the data pusher: %s", type(exc).__name__)
            return False
        _pusher = pusher
    logger.info("Data pusher started for %s", pusher.repo)
    return True


def request_push() -> bool:
    """Ask the running pusher for a push soon (debounced); False when no
    pusher runs in this process (never hosted, or not started)."""
    pusher = _pusher
    if pusher is None:
        return False
    try:
        pusher.nudge()
    except Exception as exc:  # noqa: BLE001 - a missed nudge waits for the next tick
        logger.warning("Could not request a data push: %s", type(exc).__name__)
        return False
    return True


def status(env: Mapping[str, str] | None = None) -> dict:
    """The data sync as the owner's diagnostics show it. Never the token."""
    values = _values(env)
    pusher = _pusher
    out: dict[str, Any] = {
        "hosted": hosted(values),
        "repo": repo_id(values) or None,
        "pull_this_process": _pull_status,
        "pusher": "off" if pusher is None else ("running" if getattr(pusher, "running", False) else "stopped"),
        "push_every_min": round(push_interval_s(values) / 60) if on_space(values) else None,
        "last_push_check": getattr(pusher, "last_tick_at", None),
        "last_push_result": getattr(pusher, "last_result", None) or None,
    }
    if out["hosted"]:
        try:
            out.update(hf_sync.sync_status(_paths()))
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            out["state_error"] = type(exc).__name__
    return out
