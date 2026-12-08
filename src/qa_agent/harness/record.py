"""Recorder: saves MCP tool call responses to cassette files.

Each call is saved as a JSON file keyed by tool name + argument hash,
so the same call always produces the same filename.

CASSETTE_DIR holds the hand-made fixture cassettes the unit tests replay.
The eval suite keeps its own cassettes in eval_cassette_dir()
(CASSETTE_DIR / "eval"), so recording the 60 eval questions never changes
what the unit tests see (several of them rely on a call having no
cassette). Every function takes an optional ``directory``; None means
CASSETTE_DIR, looked up at call time so tests can monkeypatch it.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

CASSETTE_DIR = Path(__file__).resolve().parent.parent.parent.parent / "tests" / "replay" / "cassettes"
EVAL_SUBDIR = "eval"


def eval_cassette_dir() -> Path:
    """Where the eval suite (evals/run_eval.py, evals/record_cassettes.py)
    reads and writes its cassettes."""
    return CASSETTE_DIR / EVAL_SUBDIR


def cassette_key(tool_name: str, arguments: dict) -> str:
    """Deterministic key from tool name and arguments (sorted-key JSON)."""
    arg_str = json.dumps(arguments, sort_keys=True, default=str)
    arg_hash = hashlib.sha256(arg_str.encode()).hexdigest()[:12]
    return f"{tool_name}_{arg_hash}"


_cassette_key = cassette_key  # older name, kept for callers and tests


def _dir(directory: Path | str | None) -> Path:
    return Path(directory) if directory is not None else CASSETTE_DIR


def cassette_path(tool_name: str, arguments: dict, directory: Path | str | None = None) -> Path:
    """Return the path where a cassette for this call would be stored."""
    return _dir(directory) / f"{cassette_key(tool_name, arguments)}.json"


def save_cassette(
    tool_name: str, arguments: dict, response: object, directory: Path | str | None = None
) -> Path:
    """Save a tool call response as a cassette file.

    The file is written to a temporary name and renamed into place, so an
    interrupted recording never leaves a half-written cassette behind.
    Returns the path to the saved cassette.
    """
    folder = _dir(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = cassette_path(tool_name, arguments, folder)

    cassette = {
        "tool_name": tool_name,
        "arguments": arguments,
        "response": response,
    }

    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(cassette, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_cassette(tool_name: str, arguments: dict, directory: Path | str | None = None) -> object | None:
    """Load a cassette if it exists, else return None."""
    path = cassette_path(tool_name, arguments, directory)
    if not path.exists():
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("response")
