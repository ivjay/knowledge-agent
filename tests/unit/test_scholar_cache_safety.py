"""Scholar cache safety (review of 2026-12-08): a Wikipedia result whose
summary fetch failed (snippet only, no revision) is never kept in the
search cache, and a shared cooldown file is written even while another
process holds it open (Windows refuses os.replace then), never shortens a
longer cooldown and never leaves its temp file behind.

Offline: the search cache and cooldown files are temp files.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from qa_agent.evidence import search_cache
from qa_agent.nodes import retrieve as R
from qa_agent.servers import scholar as scholar_mod

ARGS = {"query": "backpropagation", "max_results": 3}
GOOD = {"title": "Backpropagation", "abstract": "Backpropagation computes gradients.",
        "url": "https://en.wikipedia.org/w/index.php?title=Backpropagation&oldid=123",
        "revision": "123", "source": "wikipedia", "word_count": 10, "timestamp": ""}
DEGRADED = {**GOOD, "abstract": "Backprop is ...", "revision": None,
            "url": "https://en.wikipedia.org/wiki/Backpropagation"}


# --- 10. a degraded Wikipedia result is not cached ----------------------------------


def test_a_wikipedia_result_without_a_revision_is_not_cached():
    assert search_cache.put("search_wikipedia", ARGS, [DEGRADED]) is False
    assert search_cache.get("search_wikipedia", ARGS) is None
    # one degraded item spoils the whole result
    assert search_cache.put("search_wikipedia", ARGS, [GOOD, DEGRADED]) is False
    assert search_cache.get("search_wikipedia", ARGS) is None


def test_a_complete_wikipedia_result_is_cached():
    assert search_cache.put("search_wikipedia", ARGS, [GOOD]) is True
    assert search_cache.get("search_wikipedia", ARGS) == [GOOD]
    assert search_cache.put("search_wikipedia", {"query": "zzz", "max_results": 3}, []) is True


def test_the_live_call_path_does_not_cache_a_degraded_result():
    """R._call_one in live mode keeps successful results; the snippet-only
    one (summary failed) is left for the next run to fetch again."""

    class Live:
        mode = "live"

        async def call_tool(self, name, arguments):
            return [dict(DEGRADED)]

    call = R._Call("wikipedia", "search_wikipedia", ARGS["query"], ARGS["max_results"])
    result = asyncio.run(R._call_one(Live(), call, 10.0, None, {}))
    assert result[0]["revision"] is None
    assert search_cache.get("search_wikipedia", ARGS) is None


def test_search_wikipedia_with_a_failing_summary_gives_no_revision(monkeypatch):
    """The scholar side of it: a failed summary is a snippet with no revision."""

    async def no_summary(title):
        return "", None

    class Resp:
        status_code = 200
        headers: dict = {}

        def json(self):
            return {"query": {"search": [{"title": "Backpropagation", "snippet": "<b>Backprop</b> is ...",
                                          "wordcount": 10, "timestamp": ""}]}}

    async def fake_get(client, source, url, **kwargs):
        return Resp()

    monkeypatch.setattr(scholar_mod, "_wikipedia_summary", no_summary)
    monkeypatch.setattr(scholar_mod, "_get", fake_get)
    monkeypatch.setattr(scholar_mod, "_check", lambda response, source: None)
    monkeypatch.setattr(scholar_mod, "_json_body", lambda response, source: response.json())
    monkeypatch.setattr(scholar_mod, "_client", lambda: None)
    [item] = asyncio.run(scholar_mod.search_wikipedia("backpropagation", max_results=1))
    assert item["revision"] is None
    assert search_cache.put("search_wikipedia", ARGS, [item]) is False


# --- 12. the shared cooldown write --------------------------------------------------


@pytest.fixture
def s2_path(tmp_path, monkeypatch):
    path = tmp_path / "s2_cooldown.json"
    monkeypatch.setenv("S2_COOLDOWN_PATH", str(path))
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "")
    return path


def _tmp_files(path) -> list[str]:
    return sorted(p.name for p in path.parent.iterdir() if p.name.endswith(".tmp"))


def test_a_shorter_cooldown_never_shortens_a_longer_one(s2_path):
    scholar_mod.start_s2_cooldown(600)
    scholar_mod.start_s2_cooldown(5)
    assert scholar_mod.s2_cooldown_remaining() > 590
    scholar_mod.start_s2_cooldown(900)
    assert scholar_mod.s2_cooldown_remaining() > 890


def test_the_replace_is_retried_while_the_file_is_held(s2_path, monkeypatch):
    real_replace = scholar_mod.os.replace
    refusals = [2]

    def flaky_replace(src, dst):
        if refusals[0] > 0:
            refusals[0] -= 1
            raise PermissionError(13, "The process cannot access the file")
        return real_replace(src, dst)

    monkeypatch.setattr(scholar_mod.os, "replace", flaky_replace)
    scholar_mod.start_s2_cooldown(5)
    scholar_mod.start_s2_cooldown(600)
    assert scholar_mod.s2_cooldown_remaining() > 590
    assert _tmp_files(s2_path) == []


def test_a_write_that_keeps_failing_leaves_no_temp_file(s2_path, monkeypatch):
    def refuse(src, dst):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(scholar_mod.os, "replace", refuse)
    scholar_mod.start_s2_cooldown(600)  # logged, never raised
    assert scholar_mod.s2_cooldown_remaining() == 0.0
    assert _tmp_files(s2_path) == []


def test_a_reader_holding_the_file_open_does_not_lose_the_cooldown(s2_path):
    """The real race: another process reads the file while this one writes
    (on Windows os.replace fails until the reader closes it)."""
    scholar_mod.start_s2_cooldown(5)
    handle = open(s2_path, encoding="utf-8")  # noqa: SIM115 - held open on purpose
    released = threading.Event()

    def release():
        time.sleep(0.05)
        handle.close()
        released.set()

    threading.Thread(target=release, daemon=True).start()
    try:
        scholar_mod.start_s2_cooldown(600)
    finally:
        released.wait(2)
    assert scholar_mod.s2_cooldown_remaining() > 590
    assert json.loads(s2_path.read_text(encoding="utf-8"))["until"] > time.time() + 590
    assert _tmp_files(s2_path) == []
