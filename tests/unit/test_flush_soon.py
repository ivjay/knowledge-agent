"""A run does not wait for the trace upload: graph._flush_soon sends it from
a background thread, and a failed upload never reaches the caller."""

from __future__ import annotations

import threading

from qa_agent import graph


class _SlowClient:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.done = threading.Event()

    def flush(self) -> None:
        self.release.wait(5)
        self.done.set()


def test_flush_soon_returns_before_the_upload_ends():
    client = _SlowClient()
    graph._flush_soon(client)
    assert not client.done.is_set()
    client.release.set()
    assert client.done.wait(5)


def test_flush_soon_swallows_an_upload_error():
    failed = threading.Event()

    class _Broken:
        def flush(self) -> None:
            failed.set()
            raise RuntimeError("network down")

    graph._flush_soon(_Broken())
    assert failed.wait(5)
