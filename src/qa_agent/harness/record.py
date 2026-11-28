"""Recorder: saves MCP tool call responses to cassette files.

Each call is saved as a JSON file keyed by tool name + argument hash,
so the same call always produces the same filename.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CASSETTE_DIR = Path(__file__).resolve().parent.parent.parent.parent / "tests" / "replay" / "cassettes"


def _cassette_key(tool_name: str, arguments: dict) -> str:
    """Deterministic key from tool name and arguments."""
    arg_str = json.dumps(arguments, sort_keys=True, default=str)
    arg_hash = hashlib.sha256(arg_str.encode()).hexdigest()[:12]
    return f"{tool_name}_{arg_hash}"


def cassette_path(tool_name: str, arguments: dict) -> Path:
    """Return the path where a cassette for this call would be stored."""
    key = _cassette_key(tool_name, arguments)
    return CASSETTE_DIR / f"{key}.json"


def save_cassette(tool_name: str, arguments: dict, response: object) -> Path:
    """Save a tool call response as a cassette file.

    Returns the path to the saved cassette.
    """
    CASSETTE_DIR.mkdir(parents=True, exist_ok=True)
    path = cassette_path(tool_name, arguments)

    cassette = {
        "tool_name": tool_name,
        "arguments": arguments,
        "response": response,
    }

    path.write_text(json.dumps(cassette, indent=2, default=str), encoding="utf-8")
    return path


def load_cassette(tool_name: str, arguments: dict) -> object | None:
    """Load a cassette if it exists, else return None."""
    path = cassette_path(tool_name, arguments)
    if not path.exists():
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("response")
