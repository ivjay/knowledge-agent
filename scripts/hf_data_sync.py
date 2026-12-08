"""Sync data/ with the private Hugging Face dataset HF_DATA_REPO.

Usage:
    uv run python scripts/hf_data_sync.py create            # make the private dataset (no upload)
    uv run python scripts/hf_data_sync.py push              # snapshot data/ and upload it
    uv run python scripts/hf_data_sync.py push --if-changed # only when data/ changed since the last sync
    uv run python scripts/hf_data_sync.py pull              # restore what is missing from data/
    uv run python scripts/hf_data_sync.py pull --force      # overwrite local files (stop the app first)

Reads HF_DATA_REPO and HF_TOKEN from the environment or .env; the token is
never printed. The work is done by qa_agent.hf_sync (see its docstring).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qa_agent.hf_sync import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
