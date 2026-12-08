"""Container entrypoint for the Hugging Face Space.

1. Pull data/ from the private dataset HF_DATA_REPO (qa_agent.hf_sync; a
   no-op without HF_DATA_REPO and HF_TOKEN, and a failed pull never stops
   the app), then set HF_DATA_PULLED=1 so the console's own start-up pull
   (console/data_sync.pull_hosted_data, for Streamlit Community Cloud,
   which runs no start script) does not download the dataset again.
2. Run the Streamlit console on PORT (default 7860, the Space's app_port).
3. On SIGTERM (a Space restart or rebuild) stop Streamlit, then push data/
   once more if it changed (only on a Space; see hf_sync.on_space).

Usage (the Dockerfile's CMD): python scripts/space_start.py
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

APP = "src/qa_agent/console/app.py"
DEFAULT_PORT = "7860"

logger = logging.getLogger("space_start")


def streamlit_command(env: Mapping[str, str] | None = None) -> list[str]:
    """The streamlit command line. XSRF protection stays on (the default):
    the console has no file upload, the one feature that needs it off
    inside the Space's iframe."""
    values = os.environ if env is None else env
    port = (values.get("PORT") or DEFAULT_PORT).strip() or DEFAULT_PORT
    return [
        sys.executable, "-m", "streamlit", "run", APP,
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",
    ]


def pull_data() -> None:
    from qa_agent import hf_sync
    from qa_agent.console.data_sync import PULLED_ENV

    result = hf_sync.pull_from_env()
    logger.info("Data pull: %s", result.status)
    os.environ[PULLED_ENV] = "1"  # inherited by the Streamlit child


def launch(cmd: list[str]) -> subprocess.Popen:
    return subprocess.Popen(cmd, cwd=ROOT)


def install_signal_handlers(proc: subprocess.Popen) -> None:
    """Forward SIGTERM / SIGINT to Streamlit so main() can push after it exits."""

    def forward(signum, _frame):
        if proc.poll() is None:
            proc.send_signal(signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, forward)


def final_push() -> None:
    """Push data/ once more when it changed (Space only); errors are logged."""
    from qa_agent import hf_sync

    if not (hf_sync.on_space() and hf_sync.enabled()):
        return
    try:
        hf_sync.push_if_changed(hf_sync.SyncPaths.from_settings(), hf_sync.repo_id(), hf_sync.token())
    except Exception as exc:  # noqa: BLE001 - shutting down anyway
        logger.error("Final push failed: %s", type(exc).__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    pull_data()
    proc = launch(streamlit_command())
    install_signal_handlers(proc)
    code = proc.wait()
    final_push()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
