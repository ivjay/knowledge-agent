"""Rebuild data/chroma from data/qa_agent.db, then swap it in.

Usage: uv run python scripts/rebuild_index.py
Stop the Streamlit server first. The old folder is moved to data/backups/,
never deleted.
"""

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qa_agent.config import get_settings  # noqa: E402
from qa_agent.evidence.rebuild import rebuild_index  # noqa: E402
from qa_agent.evidence.store import EvidenceStore  # noqa: E402


def main() -> int:
    data = get_settings().db_path.parent
    live = data / "chroma"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    fresh = data / f"chroma_rebuild_{stamp}"
    store = EvidenceStore()
    counts = rebuild_index(store, fresh)
    store.close()
    print(f"Rebuilt into {fresh}: {counts}")
    if live.exists():
        aside = data / "backups" / f"chroma_replaced_{stamp}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(live), str(aside))
        print(f"Old index moved to {aside}")
    shutil.move(str(fresh), str(live))
    print(f"New index is live at {live}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
