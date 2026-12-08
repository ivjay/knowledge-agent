"""Start the background data pusher (qa_agent.hf_sync) once per process.

app.py calls start_background_pusher() on every script run; only the first
call on a Space with HF_DATA_REPO and HF_TOKEN set starts the thread, which
pushes data/ to the private dataset every HF_DATA_PUSH_MINUTES when it
changed. Everywhere else (local runs, tests) it is a no-op, so a laptop
never overwrites the hosted copy. Errors are logged, never raised.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Mapping

from qa_agent.hf_sync import (
    BackgroundPusher,
    SyncPaths,
    enabled,
    on_space,
    push_interval_s,
    repo_id,
    token,
)

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_pusher: BackgroundPusher | None = None


def _paths() -> SyncPaths:
    return SyncPaths.from_settings()


def start_background_pusher(env: Mapping[str, str] | None = None) -> bool:
    """Start the pusher thread; True only for the call that started it."""
    global _pusher
    values = os.environ if env is None else env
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
