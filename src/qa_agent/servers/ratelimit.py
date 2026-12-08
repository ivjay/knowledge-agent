"""Async per-source rate limiters for the scholar tools.

Two shapes cover every source limit in docs/plan.md:

- ``MinIntervalLimiter``: at least *n* seconds between consecutive requests
  (arXiv: one request every 3 s; Semantic Scholar: one per 1.1 s).
- ``SlidingWindowLimiter``: at most *k* requests in any *w*-second window
  (CORE: 10 per 600 s without a key, 5 per 10 s with CORE_API_KEY; Crossref
  polite pool: 10 per second).

Slots are reserved. ``acquire()`` takes the earliest free slot under a
``threading.Lock``, records it, then sleeps until it comes, so requests from
overlapping Streamlit runs (each in its own thread and event loop) are
spaced as one stream. The slot is recorded before the caller sends
anything, so a request that then fails still counts against the limit.
Inside one event loop an ``asyncio.Lock`` (one per loop, made lazily:
``retrieve_node`` runs every step in its own ``asyncio.run()``) queues the
callers, so each waits its turn in order. ``acquire(max_wait=...)`` refuses
(returns False, reserving nothing) when the slot is further away than that.

Granted slots. ``retrieve_node`` takes the slot itself with
``acquire_slot(source)`` before calling a tool, so the call's deadline only
starts once the slot is granted (queueing is not the source being slow).
The grant is kept in a context variable of the calling task; the tool's own
``acquire()`` on that limiter then returns at once and consumes it, so the
request is not spaced twice. ``clear_granted()`` drops an unused grant.

Call deadlines. ``start_deadline(seconds)`` records, in the same task
context, when the caller will give up on the call. ``request_timeout()``
gives httpx a timeout slightly below what is left, and Semantic Scholar's
retry gives up when its wait would pass the deadline.

Cooldowns. ``start_cooldown(source, seconds)`` pauses a source after it
rate-limited us (Semantic Scholar after a 429 it would not lift); retrieve
skips the source's live calls while ``cooldown_remaining(source)`` is above
zero. Process-local, on the monotonic clock; a shorter cooldown never cuts
a longer one. ``reset_all()`` and ``clear_cooldowns()`` end them.

The clock and the sleep are injectable (``clock`` returns monotonic seconds,
``sleep`` is an async callable) so tests can advance a fake clock instead of
waiting. When they are ``None`` the module-level ``monotonic`` and
``async_sleep`` are used, which tests may also monkeypatch.
"""

from __future__ import annotations

import asyncio
import contextvars
import os
import threading
import time
import weakref
from collections import deque
from typing import Awaitable, Callable

monotonic: Callable[[], float] = time.monotonic
async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

# httpx gets the time left before the deadline minus this margin, but never
# less than MIN_REQUEST_TIMEOUT.
DEADLINE_MARGIN = 0.5
MIN_REQUEST_TIMEOUT = 1.0

_granted: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "qa_agent_ratelimit_granted", default=frozenset()
)
_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "qa_agent_ratelimit_deadline", default=None
)


async def backoff_sleep(seconds: float) -> None:
    """Sleep used for retry back-off (e.g. after a 429). Monkeypatchable."""
    await async_sleep(seconds)


class _BaseLimiter:
    def __init__(
        self,
        *,
        name: str = "",
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.name = name
        self.clock = clock
        self.sleep = sleep
        self._state_lock = threading.Lock()
        self._loop_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
            weakref.WeakKeyDictionary()
        )

    def _now(self) -> float:
        return (self.clock or monotonic)()

    async def _sleep(self, seconds: float) -> None:
        await (self.sleep or async_sleep)(seconds)

    def _get_lock(self) -> asyncio.Lock:
        """This event loop's queue lock (each running loop has its own)."""
        loop = asyncio.get_running_loop()
        with self._state_lock:
            lock = self._loop_locks.get(loop)
            if lock is None:
                lock = asyncio.Lock()
                self._loop_locks[loop] = lock
            return lock

    def wait_needed(self) -> float:
        """Seconds until the next free slot (0 when one is free now)."""
        with self._state_lock:
            now = self._now()
            return max(0.0, self._slot(now) - now)

    async def acquire(self, max_wait: float | None = None) -> bool:
        """Wait for and take the next slot; True when taken.

        A slot granted earlier in this task by ``acquire_slot`` is consumed
        instead (no wait, nothing recorded). With ``max_wait`` the call
        returns False, reserving nothing, when the slot is further away.
        """
        granted = _granted.get()
        if self.name and self.name in granted:
            _granted.set(granted - {self.name})
            return True
        async with self._get_lock():
            with self._state_lock:
                now = self._now()
                slot = self._slot(now)
                wait = max(0.0, slot - now)
                if max_wait is not None and wait > max_wait:
                    return False
                self._stamp(max(slot, now))
            if wait > 0:
                await self._sleep(wait)
        return True

    def _slot(self, now: float) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def _stamp(self, at: float) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def reset(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


class MinIntervalLimiter(_BaseLimiter):
    """At least ``min_interval`` seconds between consecutive requests."""

    def __init__(self, min_interval: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.min_interval = float(min_interval)
        self.last: float | None = None

    def _slot(self, now: float) -> float:
        if self.last is None:
            return now
        return max(now, self.last + self.min_interval)

    def _stamp(self, at: float) -> None:
        self.last = at

    def reset(self) -> None:
        with self._state_lock:
            self.last = None


class SlidingWindowLimiter(_BaseLimiter):
    """At most ``max_requests`` requests in any ``window`` seconds.

    Reserved slots never go backwards (a later caller never gets an earlier
    slot), so ``timestamps`` stays sorted.
    """

    def __init__(self, max_requests: int, window: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self._max_requests = int(max_requests)
        self._window = float(window)
        self.timestamps: deque[float] = deque()

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def window(self) -> float:
        return self._window

    def _purge(self, now: float) -> None:
        cutoff = now - self.window
        while self.timestamps and self.timestamps[0] <= cutoff:
            self.timestamps.popleft()

    def _slot(self, now: float) -> float:
        self._purge(now)
        slot = now
        if self.timestamps:
            slot = max(slot, self.timestamps[-1])
        n = len(self.timestamps)
        if n >= self.max_requests:
            slot = max(slot, self.timestamps[n - self.max_requests] + self.window)
        return slot

    def _stamp(self, at: float) -> None:
        # Every later slot is >= at, so stamps at or before at - window can
        # never matter again.
        self._purge(at)
        self.timestamps.append(at)

    def reset(self) -> None:
        with self._state_lock:
            self.timestamps.clear()


class KeyAwareWindowLimiter(SlidingWindowLimiter):
    """A sliding window whose size depends on whether an API key env var is
    set, read on every use (the key may arrive from .env after import)."""

    def __init__(
        self,
        *,
        key_env: str,
        keyed: tuple[int, float],
        anonymous: tuple[int, float],
        **kwargs,
    ) -> None:
        super().__init__(anonymous[0], anonymous[1], **kwargs)
        self.key_env = key_env
        self.keyed = (int(keyed[0]), float(keyed[1]))
        self.anonymous = (int(anonymous[0]), float(anonymous[1]))

    def _limits(self) -> tuple[int, float]:
        return self.keyed if (os.getenv(self.key_env) or "").strip() else self.anonymous

    @property
    def max_requests(self) -> int:
        return self._limits()[0]

    @property
    def window(self) -> float:
        return self._limits()[1]


ARXIV = MinIntervalLimiter(3.0, name="arxiv")
SEMANTIC_SCHOLAR = MinIntervalLimiter(1.1, name="semantic_scholar")
# CORE's anonymous quota is about 10 requests per 10 minutes; a registered
# key allows far more.
CORE = KeyAwareWindowLimiter(
    name="core", key_env="CORE_API_KEY", keyed=(5, 10.0), anonymous=(10, 600.0)
)
CROSSREF = SlidingWindowLimiter(10, 1.0, name="crossref")

LIMITERS: dict[str, _BaseLimiter] = {
    "arxiv": ARXIV,
    "semantic_scholar": SEMANTIC_SCHOLAR,
    "core": CORE,
    "crossref": CROSSREF,
}


def reset_all() -> None:
    for limiter in LIMITERS.values():
        limiter.reset()
    clear_cooldowns()


# --- cooldowns after a rate limit ----------------------------------------------------

_cooldowns: dict[str, float] = {}
_cooldowns_lock = threading.Lock()


def start_cooldown(source: str, seconds: float) -> None:
    """Pause ``source`` for ``seconds`` from now (a longer pause is kept)."""
    until = monotonic() + max(0.0, float(seconds))
    with _cooldowns_lock:
        _cooldowns[source] = max(until, _cooldowns.get(source, until))


def cooldown_remaining(source: str) -> float:
    """Seconds left of ``source``'s cooldown; 0 when there is none."""
    with _cooldowns_lock:
        until = _cooldowns.get(source)
    return 0.0 if until is None else max(0.0, until - monotonic())


def clear_cooldowns() -> None:
    with _cooldowns_lock:
        _cooldowns.clear()


# --- slots granted by the caller ---------------------------------------------------


def slot_wait(source: str) -> float:
    """Seconds until ``source``'s limiter has a free slot (0 without a limiter)."""
    limiter = LIMITERS.get(source)
    return limiter.wait_needed() if limiter is not None else 0.0


async def acquire_slot(source: str, max_wait: float | None = None) -> bool:
    """Take ``source``'s next slot for a tool call made from this task.

    The tool's own ``acquire()`` on the same limiter then returns at once.
    A source without a limiter is always free. False (nothing reserved)
    when the slot is more than ``max_wait`` seconds away.
    """
    limiter = LIMITERS.get(source)
    if limiter is None:
        return True
    if not await limiter.acquire(max_wait=max_wait):
        return False
    _granted.set(_granted.get() | {limiter.name})
    return True


def clear_granted() -> None:
    """Drop grants this task did not use (the tool never reached its limiter)."""
    _granted.set(frozenset())


# --- call deadlines -----------------------------------------------------------------


def start_deadline(seconds: float) -> None:
    """The caller gives up ``seconds`` from now (in this task context)."""
    _deadline.set(monotonic() + float(seconds))


def clear_deadline() -> None:
    _deadline.set(None)


def deadline_remaining() -> float | None:
    """Seconds left before the caller's deadline; None when there is none."""
    deadline = _deadline.get()
    if deadline is None:
        return None
    return deadline - monotonic()


def request_timeout(default: float) -> float:
    """An httpx timeout: ``default``, cut to just under the time left before
    the caller's deadline (never below MIN_REQUEST_TIMEOUT)."""
    remaining = deadline_remaining()
    if remaining is None:
        return float(default)
    return max(MIN_REQUEST_TIMEOUT, min(float(default), remaining - DEADLINE_MARGIN))
