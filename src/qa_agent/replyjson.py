"""JSON out of a model reply: code fences removed, and optionally the
outermost {...} span when the reply wraps its object in prose."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def strip_fence(text: str) -> str:
    """``text`` without a surrounding code fence (a fence never closed
    loses its opening line)."""
    text = text.strip()
    fenced = _FENCE_RE.match(text)
    if fenced:
        return fenced.group(1).strip()
    if text.startswith("```"):
        return (text.split("\n", 1)[1] if "\n" in text else text[3:]).strip()
    return text


def parse_json(reply: Any, *, salvage: bool = False) -> Any:
    """The JSON value in a model reply, or None when there is none.
    ``salvage`` also tries the outermost {...} span of a reply that does
    not parse as a whole."""
    if not isinstance(reply, str):
        return None
    text = strip_fence(reply)
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if salvage and 0 <= start < end:
        try:
            return json.loads(text[start:end + 1])
        except ValueError:
            pass
    return None


def parse_json_object(reply: Any, *, salvage: bool = False) -> dict | None:
    """As parse_json, but only a JSON object counts."""
    data = parse_json(reply, salvage=salvage)
    return data if isinstance(data, dict) else None


def clamp_int(value: Any, low: int, high: int, default: int) -> int:
    """``value`` as an integer held within low..high; ``default`` when it is not a number."""
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default
