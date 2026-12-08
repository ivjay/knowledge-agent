"""Shared pytest configuration.

Markers (registered in pyproject.toml): unit, replay, injection, live.

Live tests (``LIVE_TEST_NODE_IDS``) need network and real keys. They are
marked ``live`` here and deselected unless QA_AGENT_LIVE_TESTS=1, so the
default run stays offline and the summary line shows them as deselected,
never silently skipped.

Network guard (opt in with QA_AGENT_NETWORK_GUARD=1): every httpx (and
httpx2, used by the anthropic SDK) request to a host other than localhost
raises RuntimeError before a socket opens.
Off by default because the Langfuse client exports spans in a background
thread (with keys in .env the guard would only produce error logs), the
sentence-transformers model must already be in the local cache, and live
tests fail under it by design.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import httpx
import pytest

try:  # anthropic 1.x sends through httpx2, not httpx
    import httpx2
except ImportError:  # pragma: no cover - httpx2 comes with anthropic
    httpx2 = None

# Keep the default session away from Langfuse. Set before any test module
# imports qa_agent (whose langfuse client reads these when first created):
# no span export (otherwise every @observe call tries to export and logs
# "Failed to export spans batch" without valid keys) and prompts served from
# the local SQLite store. QA_AGENT_LIVE_TESTS=1 leaves both to the .env, so
# the live trace test still reaches Langfuse.
if os.environ.get("QA_AGENT_LIVE_TESTS") != "1":
    os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
    os.environ["QA_AGENT_PROMPT_SOURCE"] = "local"

# Claude is a paid model: no default test may spend money. The key and any
# auth token are blanked rather than deleted, because qa_agent.config (and
# check_env) call load_dotenv, which refills a deleted variable from .env but
# never overrides one that exists. ANTHROPIC_PRIMARY=0 (and the older
# ANTHROPIC_FALLBACK=0) switches the wiring
# off on top of that, and the spend ledger points at a temp file so a test
# never reads or writes data/anthropic_spend.json.
if os.environ.get("QA_AGENT_LIVE_TESTS") != "1":
    os.environ["ANTHROPIC_API_KEY"] = ""
    os.environ["ANTHROPIC_AUTH_TOKEN"] = ""
    os.environ["ANTHROPIC_PRIMARY"] = "0"
    os.environ["ANTHROPIC_FALLBACK"] = "0"
    os.environ["ANTHROPIC_SPEND_PATH"] = str(
        Path(tempfile.gettempdir()) / f"qa_agent_test_anthropic_spend_{os.getpid()}.json"
    )

LIVE_TEST_NODE_IDS = frozenset({
    "tests/unit/test_langfuse_trace.py::test_create_trace",
})

_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_originals: dict[str, object] = {}


def _is_allowed_host(host: str | None) -> bool:
    return (host or "").strip("[]").lower() in _ALLOWED_HOSTS


def install_network_guard() -> None:
    """Block httpx requests to non-local hosts (sync and async transports)."""
    if _originals:
        return
    _originals["sync"] = httpx.HTTPTransport.handle_request
    _originals["async"] = httpx.AsyncHTTPTransport.handle_async_request

    def guarded_sync(self, request):
        if not _is_allowed_host(request.url.host):
            raise RuntimeError(f"Network guard: blocked {request.method} {request.url}")
        return _originals["sync"](self, request)

    async def guarded_async(self, request):
        if not _is_allowed_host(request.url.host):
            raise RuntimeError(f"Network guard: blocked {request.method} {request.url}")
        return await _originals["async"](self, request)

    httpx.HTTPTransport.handle_request = guarded_sync
    httpx.AsyncHTTPTransport.handle_async_request = guarded_async
    if httpx2 is not None:
        _originals["sync2"] = httpx2.HTTPTransport.handle_request
        _originals["async2"] = httpx2.AsyncHTTPTransport.handle_async_request

        def guarded_sync2(self, request):
            if not _is_allowed_host(request.url.host):
                raise RuntimeError(f"Network guard: blocked {request.method} {request.url}")
            return _originals["sync2"](self, request)

        async def guarded_async2(self, request):
            if not _is_allowed_host(request.url.host):
                raise RuntimeError(f"Network guard: blocked {request.method} {request.url}")
            return await _originals["async2"](self, request)

        httpx2.HTTPTransport.handle_request = guarded_sync2
        httpx2.AsyncHTTPTransport.handle_async_request = guarded_async2


def uninstall_network_guard() -> None:
    if not _originals:
        return
    httpx.HTTPTransport.handle_request = _originals.pop("sync")
    httpx.AsyncHTTPTransport.handle_async_request = _originals.pop("async")
    if httpx2 is not None and "sync2" in _originals:
        httpx2.HTTPTransport.handle_request = _originals.pop("sync2")
        httpx2.AsyncHTTPTransport.handle_async_request = _originals.pop("async2")


def pytest_configure(config):
    if os.environ.get("QA_AGENT_NETWORK_GUARD") == "1":
        install_network_guard()


def pytest_unconfigure(config):
    uninstall_network_guard()


def pytest_collection_modifyitems(config, items):
    live_marker = pytest.mark.live
    for item in items:
        nodeid = item.nodeid.replace("\\", "/")
        if nodeid in LIVE_TEST_NODE_IDS:
            item.add_marker(live_marker)
    if os.environ.get("QA_AGENT_LIVE_TESTS") == "1":
        return
    kept, deselected = [], []
    for item in items:
        (deselected if item.get_closest_marker("live") else kept).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
