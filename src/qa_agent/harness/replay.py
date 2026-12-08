"""Replayer: wraps an MCP server's call_tool to serve recorded responses.

In replay mode, tool calls return saved cassette data instead of making
real network requests. This lets tests run offline and deterministically.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from qa_agent.harness.record import cassette_path, load_cassette, save_cassette

MODES = ("live", "record", "replay", "record_missing")
STAT_FIELDS = ("hits", "misses", "recorded", "errors")


class MissingCassetteError(FileNotFoundError):
    """Replay mode found no cassette for a call (a FileNotFoundError, so
    callers that catch that keep working)."""

    def __init__(self, tool_name: str, arguments: dict) -> None:
        super().__init__(
            f"No cassette found for {tool_name}({arguments}). "
            "Run in record (or record_missing) mode first."
        )
        self.tool_name = tool_name
        self.arguments = arguments


@dataclass
class CallRecord:
    """A single recorded tool call with its result."""
    tool_name: str
    arguments: dict
    response: Any
    from_cassette: bool


@dataclass
class CassetteStats:
    """Counts of what a ReplayableServer did, overall and per tool.

    - hits: served from a cassette (replay, record_missing)
    - misses: no cassette existed (replay: the call failed with
      MissingCassetteError; record_missing: a real call was made)
    - recorded: cassettes written (record, record_missing)
    - errors: real calls that raised or returned an error result
    ``missing`` lists every (tool, arguments) that had no cassette, in
    call order.
    """

    hits: int = 0
    misses: int = 0
    recorded: int = 0
    errors: int = 0
    per_tool: dict[str, dict[str, int]] = field(default_factory=dict)
    missing: list[tuple[str, dict]] = field(default_factory=list)

    def bump(self, tool: str, what: str) -> None:
        setattr(self, what, getattr(self, what) + 1)
        row = self.per_tool.setdefault(tool, {name: 0 for name in STAT_FIELDS})
        row[what] += 1

    def as_dict(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "recorded": self.recorded,
            "errors": self.errors,
            "per_tool": {tool: dict(row) for tool, row in sorted(self.per_tool.items())},
        }

    def summary(self, mode: str) -> str:
        return format_cassette_summary(self.as_dict(), mode)


def format_cassette_summary(stats: dict, mode: str) -> str:
    """Printable cassette summary: totals, then one line per tool."""
    lines = [
        f"Cassettes ({mode}): hits {stats.get('hits', 0)}, misses {stats.get('misses', 0)}, "
        f"recorded {stats.get('recorded', 0)}, errors {stats.get('errors', 0)}"
    ]
    per_tool = stats.get("per_tool") or {}
    width = max((len(t) for t in per_tool), default=0)
    for tool, row in sorted(per_tool.items()):
        lines.append(
            f"  {tool:<{width}}  hits {row.get('hits', 0):>4}  misses {row.get('misses', 0):>4}  "
            f"recorded {row.get('recorded', 0):>4}  errors {row.get('errors', 0):>4}"
        )
    return "\n".join(lines)


class ReplayableServer:
    """Wraps an MCPServer to support record and replay modes.

    Modes:
    - "live": Real calls, no recording.
    - "record": Real calls, saves responses to cassettes (only successful
      calls: a raised exception or error result is never recorded).
    - "replay": Uses saved cassettes; a missing cassette raises
      MissingCassetteError (a FileNotFoundError) and nothing else happens.
    - "record_missing": Serves the cassette when it exists, otherwise makes
      the real call and saves it (same no-save-on-error rule as record).
      Re-running records only what is still missing.

    Cassette keys hash the JSON of the arguments with sorted keys, so the
    key is the same regardless of argument order. ``cassette_dir`` (None =
    record.CASSETTE_DIR) is where cassettes are read and written.
    ``stats`` counts hits, misses, recordings and errors (CassetteStats).
    """

    def __init__(self, server: MCPServer, mode: str = "live", cassette_dir: Path | str | None = None):
        assert mode in MODES, f"Invalid mode: {mode}"
        self.server = server
        self.mode = mode
        self.cassette_dir = Path(cassette_dir) if cassette_dir is not None else None
        self.call_log: list[CallRecord] = []
        self.stats = CassetteStats()

    async def call_tool(self, name: str, arguments: dict) -> Any:
        """Call a tool, respecting the current mode."""
        if self.mode in ("replay", "record_missing"):
            # Test for the file, not for a None response: a tool such as
            # get_paper legitimately records None for an unknown identifier.
            if cassette_path(name, arguments, self.cassette_dir).exists():
                response = load_cassette(name, arguments, self.cassette_dir)
                self.stats.bump(name, "hits")
                self.call_log.append(CallRecord(name, arguments, response, from_cassette=True))
                return response
            self.stats.bump(name, "misses")
            self.stats.missing.append((name, json.loads(json.dumps(arguments, default=str))))
            if self.mode == "replay":
                raise MissingCassetteError(name, arguments)

        # Live, record or record_missing: make the real call. A tool that
        # raises (the MCP SDK re-raises it as ToolError / UnexpectedToolError)
        # propagates and nothing is saved, so a swallowed failure never
        # becomes a cassette. A call cancelled by a timeout is an error too.
        try:
            result = await self.server.call_tool(name, arguments)
        except (Exception, asyncio.CancelledError):
            self.stats.bump(name, "errors")
            raise
        if getattr(result, "is_error", False) or getattr(result, "isError", False):
            self.stats.bump(name, "errors")
            raise RuntimeError(f"{name}({arguments}) returned an error result; not recorded")

        # Extract the content from CallToolResult
        response = _extract_response(result)

        if self.mode in ("record", "record_missing"):
            save_cassette(name, arguments, response, self.cassette_dir)
            self.stats.bump(name, "recorded")

        self.call_log.append(CallRecord(name, arguments, response, from_cassette=False))
        return response

    def reset_log(self) -> None:
        self.call_log.clear()

    def reset_stats(self) -> None:
        self.stats = CassetteStats()


def _extract_response(result: Any) -> Any:
    """Extract plain data from an MCP CallToolResult.

    The SDK's structured_content is preferred: it keeps the tool's return
    value intact (a one-item list stays a list, None stays None), while the
    content blocks hold one block per list item and so lose the shape.
    Non-object returns arrive wrapped as {"result": value}.
    """
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    # CallToolResult has .content which is a list of content blocks
    if hasattr(result, "content"):
        contents = result.content
        if len(contents) == 1:
            block = contents[0]
            if hasattr(block, "text"):
                # Try to parse as JSON
                try:
                    return json.loads(block.text)
                except (json.JSONDecodeError, TypeError):
                    return block.text
        return [_extract_block(b) for b in contents]
    return result


def _extract_block(block: Any) -> Any:
    """Extract data from a single content block."""
    if hasattr(block, "text"):
        try:
            return json.loads(block.text)
        except (json.JSONDecodeError, TypeError):
            return block.text
    return str(block)
