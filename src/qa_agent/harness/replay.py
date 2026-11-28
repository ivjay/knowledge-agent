"""Replayer: wraps an MCP server's call_tool to serve recorded responses.

In replay mode, tool calls return saved cassette data instead of making
real network requests. This lets tests run offline and deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcp.server import MCPServer

from qa_agent.harness.record import load_cassette, save_cassette


@dataclass
class CallRecord:
    """A single recorded tool call with its result."""
    tool_name: str
    arguments: dict
    response: Any
    from_cassette: bool


class ReplayableServer:
    """Wraps an MCPServer to support record and replay modes.

    Modes:
    - "live": Real calls, no recording.
    - "record": Real calls, saves responses to cassettes.
    - "replay": Uses saved cassettes, fails if cassette is missing.
    """

    def __init__(self, server: MCPServer, mode: str = "live"):
        assert mode in ("live", "record", "replay"), f"Invalid mode: {mode}"
        self.server = server
        self.mode = mode
        self.call_log: list[CallRecord] = []

    async def call_tool(self, name: str, arguments: dict) -> Any:
        """Call a tool, respecting the current mode."""
        if self.mode == "replay":
            response = load_cassette(name, arguments)
            if response is None:
                raise FileNotFoundError(
                    f"No cassette found for {name}({arguments}). "
                    "Run tests in record mode first."
                )
            self.call_log.append(CallRecord(name, arguments, response, from_cassette=True))
            return response

        # Live or record: make the real call
        result = await self.server.call_tool(name, arguments)

        # Extract the content from CallToolResult
        response = _extract_response(result)

        if self.mode == "record":
            save_cassette(name, arguments, response)

        self.call_log.append(CallRecord(name, arguments, response, from_cassette=False))
        return response

    def reset_log(self) -> None:
        self.call_log.clear()


def _extract_response(result: Any) -> Any:
    """Extract plain data from an MCP CallToolResult."""
    # CallToolResult has .content which is a list of content blocks
    if hasattr(result, "content"):
        contents = result.content
        if len(contents) == 1:
            block = contents[0]
            if hasattr(block, "text"):
                # Try to parse as JSON
                import json
                try:
                    return json.loads(block.text)
                except (json.JSONDecodeError, TypeError):
                    return block.text
        return [_extract_block(b) for b in contents]
    return result


def _extract_block(block: Any) -> Any:
    """Extract data from a single content block."""
    if hasattr(block, "text"):
        import json
        try:
            return json.loads(block.text)
        except (json.JSONDecodeError, TypeError):
            return block.text
    return str(block)
