"""Tests for the record/replay harness (qa_agent.harness).

All tests run offline. Cassettes are written to a tmp directory by
monkeypatching ``qa_agent.harness.record.CASSETTE_DIR``.
"""

from __future__ import annotations

import json

import pytest
from mcp.server import MCPServer

from qa_agent.harness import record
from qa_agent.harness.record import _cassette_key, cassette_path, load_cassette, save_cassette
from qa_agent.harness.replay import ReplayableServer


@pytest.fixture
def cassette_dir(tmp_path, monkeypatch):
    path = tmp_path / "cassettes"
    monkeypatch.setattr(record, "CASSETTE_DIR", path)
    return path


@pytest.fixture
def toy_server():
    server = MCPServer(name="toy", description="test server")

    @server.tool(name="echo", description="echo arguments")
    async def echo(query: str, max_results: int = 5) -> list[dict]:
        return [{"query": query, "n": max_results}]

    @server.tool(name="boom", description="always fails")
    async def boom(query: str) -> list[dict]:
        raise RuntimeError("upstream exploded")

    return server


# ---------------------------------------------------------------------------
# Cassette keys
# ---------------------------------------------------------------------------

def test_cassette_key_ignores_argument_order():
    a = _cassette_key("search_papers", {"query": "attention", "max_results": 5, "opts": {"x": 1, "y": 2}})
    b = _cassette_key("search_papers", {"opts": {"y": 2, "x": 1}, "max_results": 5, "query": "attention"})
    assert a == b
    assert a.startswith("search_papers_")


def test_cassette_key_changes_with_arguments_or_tool():
    base = _cassette_key("search_papers", {"query": "attention", "max_results": 5})
    assert base != _cassette_key("search_papers", {"query": "attention", "max_results": 6})
    assert base != _cassette_key("verify_doi", {"query": "attention", "max_results": 5})


def test_cassette_key_matches_existing_cassette_naming():
    # The committed cassette for this call is search_papers_f281734f3858.json
    key = _cassette_key("search_papers", {"query": "transformer attention mechanism neural networks", "max_results": 5})
    assert key == "search_papers_f281734f3858"


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def test_save_and_load_round_trip(cassette_dir):
    args = {"query": "q", "max_results": 2}
    response = [{"title": "A", "authors": ["X", "Y"], "n": 1.5, "flag": None}]

    path = save_cassette("echo", args, response)

    assert path.parent == cassette_dir
    assert path == cassette_path("echo", args)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == {"tool_name": "echo", "arguments": args, "response": response}
    assert load_cassette("echo", args) == response
    assert load_cassette("echo", {"query": "other", "max_results": 2}) is None


# ---------------------------------------------------------------------------
# ReplayableServer modes
# ---------------------------------------------------------------------------

async def test_replay_missing_cassette_raises_file_not_found(cassette_dir, toy_server):
    replayer = ReplayableServer(toy_server, mode="replay")
    with pytest.raises(FileNotFoundError):
        await replayer.call_tool("echo", {"query": "nothing recorded", "max_results": 1})
    assert replayer.call_log == []


async def test_replay_serves_saved_response(cassette_dir, toy_server):
    args = {"query": "saved", "max_results": 1}
    save_cassette("echo", args, [{"query": "saved", "n": 1}])

    replayer = ReplayableServer(toy_server, mode="replay")
    result = await replayer.call_tool("echo", args)

    assert result == [{"query": "saved", "n": 1}]
    assert len(replayer.call_log) == 1
    assert replayer.call_log[0].from_cassette is True


async def test_record_mode_writes_cassette_on_success(cassette_dir, toy_server):
    args = {"query": "hello", "max_results": 3}
    recorder = ReplayableServer(toy_server, mode="record")

    result = await recorder.call_tool("echo", args)

    assert result == [{"query": "hello", "n": 3}]
    path = cassette_path("echo", args)
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["response"] == result
    assert recorder.call_log[0].from_cassette is False

    # And the recording replays
    replayer = ReplayableServer(toy_server, mode="replay")
    assert await replayer.call_tool("echo", args) == result


async def test_record_mode_writes_nothing_when_tool_raises(cassette_dir, toy_server):
    args = {"query": "fail"}
    recorder = ReplayableServer(toy_server, mode="record")

    with pytest.raises(Exception) as excinfo:
        await recorder.call_tool("boom", args)

    assert "upstream exploded" in str(excinfo.value) or "upstream exploded" in str(excinfo.value.__cause__)
    assert not cassette_path("boom", args).exists()
    assert not cassette_dir.exists() or list(cassette_dir.iterdir()) == []
    assert recorder.call_log == []


async def test_live_mode_does_not_write_cassettes(cassette_dir, toy_server):
    live = ReplayableServer(toy_server, mode="live")
    result = await live.call_tool("echo", {"query": "live", "max_results": 1})
    assert result == [{"query": "live", "n": 1}]
    assert not cassette_dir.exists()


def test_invalid_mode_rejected(toy_server):
    with pytest.raises(AssertionError):
        ReplayableServer(toy_server, mode="bogus")


async def test_record_and_replay_round_trip_none_response(cassette_dir):
    """A tool that legitimately returns None (get_paper for an unknown id)
    must replay as None, not as a missing cassette."""
    server = MCPServer(name="toy2", description="test server")

    @server.tool(name="lookup", description="None when unknown")
    async def lookup(identifier: str) -> dict | None:
        return None

    args = {"identifier": "10.9999/nowhere"}
    recorder = ReplayableServer(server, mode="record")
    assert await recorder.call_tool("lookup", args) is None
    assert cassette_path("lookup", args).exists()

    replayer = ReplayableServer(server, mode="replay")
    assert await replayer.call_tool("lookup", args) is None
    assert replayer.call_log[0].from_cassette is True
