"""The newest DeepEval and red-team reports, for the Evaluations page.

Reads JSON files only (evals/reports/deepeval-*.json, redteam-*.json, or
QA_AGENT_EVAL_REPORTS_DIR); never imports deepeval, so the console works
where the dev dependency is not installed (the Hugging Face image).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from qa_agent.config import PROJECT_ROOT

KINDS = ("deepeval", "redteam")
# <kind>-<YYYYmmdd>-<HHMMSS>[-<n>].json (judge_report.write_report).
_NAME_RE = re.compile(r"-(\d{8})-(\d{6})(?:-(\d+))?\.json$")


def _newest_first(path: Path) -> tuple:
    """Sort key: the UTC stamp, then the same-second suffix (none = 1)."""
    m = _NAME_RE.search(path.name)
    if not m:
        return ("", "", 0, path.name)
    return (m.group(1), m.group(2), int(m.group(3) or 1), path.name)


def reports_dir() -> Path:
    raw = (os.getenv("QA_AGENT_EVAL_REPORTS_DIR") or "").strip()
    return Path(raw) if raw else PROJECT_ROOT / "evals" / "reports"


def latest(kind: str, folder: Path | None = None) -> tuple[Path, dict] | None:
    """(path, report) of the newest readable ``kind`` report, or None."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    folder = Path(folder) if folder is not None else reports_dir()
    if not folder.is_dir():
        return None
    for path in sorted(folder.glob(f"{kind}-*.json"), key=_newest_first, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("kind") == kind:
            return path, data
    return None
