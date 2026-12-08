"""Rate limiters: slot reservation across threads and event loops, the
source registry, slots granted by the caller (retrieve) and call deadlines.

All offline. Fake clocks advance without waiting; the cross-thread tests
use the real clock with intervals of a few tens of milliseconds.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from qa_agent.servers import ratelimit


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _fresh_limiters(monkeypatch):
    clock = FakeClock()
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()
        monkeypatch.setattr(limiter, "clock", clock)
        monkeypatch.setattr(limiter, "sleep", clock.sleep)
    monkeypatch.delenv("CORE_API_KEY", raising=False)
    yield clock
    for limiter in ratelimit.LIMITERS.values():
        limiter.reset()


# --- registry ------------------------------------------------------------------------


def test_registry_limits():
    assert ratelimit.ARXIV.min_interval == 3.0
    assert ratelimit.SEMANTIC_SCHOLAR.min_interval == 1.1
    assert (ratelimit.CROSSREF.max_requests, ratelimit.CROSSREF.window) == (10, 1.0)
    assert set(ratelimit.LIMITERS) == {"arxiv", "semantic_scholar", "core", "crossref"}
    assert all(lim.name == name for name, lim in ratelimit.LIMITERS.items())


def test_core_limit_is_ten_per_ten_minutes_without_a_key(monkeypatch):
    monkeypatch.delenv("CORE_API_KEY", raising=False)
    assert (ratelimit.CORE.max_requests, ratelimit.CORE.window) == (10, 600.0)


def test_core_limit_is_generous_with_a_key(monkeypatch):
    monkeypatch.setenv("CORE_API_KEY", "k")
    assert (ratelimit.CORE.max_requests, ratelimit.CORE.window) == (5, 10.0)


async def test_core_eleventh_anonymous_request_waits_for_the_window(_fresh_limiters):
    clock = _fresh_limiters
    for _ in range(10):
        await ratelimit.CORE.acquire()
    assert clock.sleeps == []
    await ratelimit.CORE.acquire()
    assert clock.sleeps == [pytest.approx(600.0)]


# --- max_wait ------------------------------------------------------------------------


async def test_acquire_with_max_wait_refuses_without_reserving():
    clock = FakeClock()
    limiter = ratelimit.MinIntervalLimiter(3.0, clock=clock, sleep=clock.sleep)
    assert await limiter.acquire() is True
    assert await limiter.acquire(max_wait=1.0) is False
    assert clock.sleeps == []
    assert limiter.last == 1000.0  # nothing reserved by the refused call
    assert await limiter.acquire(max_wait=5.0) is True
    assert clock.sleeps == [pytest.approx(3.0)]


# --- threads and loops ---------------------------------------------------------------


def test_reservations_hold_across_threads_with_their_own_loops():
    """Two Streamlit runs overlap: each thread runs its own event loop. Grants
    from both threads together are still one interval apart."""
    interval = 0.1  # Windows timers tick every ~16 ms
    limiter = ratelimit.MinIntervalLimiter(interval, clock=time.monotonic, sleep=asyncio.sleep)
    grants: list[float] = []
    lock = threading.Lock()
    errors: list[BaseException] = []

    def worker():
        async def run():
            for _ in range(3):
                await limiter.acquire()
                with lock:
                    grants.append(time.monotonic())
        try:
            asyncio.run(run())
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    grants.sort()
    assert len(grants) == 6
    gaps = [b - a for a, b in zip(grants, grants[1:])]
    assert min(gaps) >= interval * 0.6, gaps


def test_each_event_loop_gets_its_own_asyncio_lock():
    """A lock made for one running loop must never be handed to another
    loop running at the same time in a second thread."""
    limiter = ratelimit.SlidingWindowLimiter(100, 1.0, clock=time.monotonic, sleep=asyncio.sleep)
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def worker():
        async def run():
            barrier.wait(5)
            await asyncio.gather(*(limiter.acquire() for _ in range(20)))
        try:
            asyncio.run(run())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert len(limiter.timestamps) == 40


# --- slots granted by the caller -------------------------------------------------------


async def test_acquire_slot_grants_the_tools_own_next_acquire(_fresh_limiters):
    clock = _fresh_limiters
    ratelimit.ARXIV.last = clock.now - 1.0  # a request one second ago
    assert await ratelimit.acquire_slot("arxiv") is True
    assert clock.sleeps == [pytest.approx(2.0)]
    # The tool's own acquire is the granted slot: no second wait, no stamp.
    stamped = ratelimit.ARXIV.last
    assert await ratelimit.ARXIV.acquire() is True
    assert clock.sleeps == [pytest.approx(2.0)]
    assert ratelimit.ARXIV.last == stamped
    # Only once: the next acquire waits a full interval again.
    await ratelimit.ARXIV.acquire()
    assert clock.sleeps == [pytest.approx(2.0), pytest.approx(3.0)]


async def test_acquire_slot_for_a_source_without_limiter_is_free():
    assert await ratelimit.acquire_slot("openalex") is True
    assert await ratelimit.acquire_slot("wikipedia", max_wait=0.0) is True


async def test_acquire_slot_refuses_when_the_wait_is_too_long(_fresh_limiters):
    for _ in range(10):
        await ratelimit.CORE.acquire()
    assert await ratelimit.acquire_slot("core", max_wait=30.0) is False
    assert ratelimit.slot_wait("core") == pytest.approx(600.0)


async def test_clear_granted_drops_an_unused_grant(_fresh_limiters):
    clock = _fresh_limiters
    await ratelimit.acquire_slot("arxiv")
    ratelimit.clear_granted()
    await ratelimit.ARXIV.acquire()
    assert clock.sleeps == [pytest.approx(3.0)]


async def test_a_grant_stays_inside_its_task(_fresh_limiters):
    clock = _fresh_limiters

    async def grant():
        await ratelimit.acquire_slot("arxiv")

    await asyncio.create_task(grant())
    # This task never received the grant: its acquire waits.
    await ratelimit.ARXIV.acquire()
    assert clock.sleeps == [pytest.approx(3.0)]


# --- call deadlines ------------------------------------------------------------------


async def test_deadline_remaining_and_request_timeout(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    assert ratelimit.deadline_remaining() is None
    assert ratelimit.request_timeout(30.0) == 30.0

    ratelimit.start_deadline(10.0)
    assert ratelimit.deadline_remaining() == pytest.approx(10.0)
    # httpx gets slightly less than what is left, never more than its default.
    assert ratelimit.request_timeout(30.0) == pytest.approx(10.0 - ratelimit.DEADLINE_MARGIN)
    assert ratelimit.request_timeout(5.0) == 5.0
    now[0] = 109.9
    assert ratelimit.request_timeout(30.0) == ratelimit.MIN_REQUEST_TIMEOUT
    ratelimit.clear_deadline()
    assert ratelimit.deadline_remaining() is None


# --- per-source cooldowns (after a rate limit) -------------------------------------


def test_cooldown_counts_down_and_ends(monkeypatch):
    now = [500.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    ratelimit.clear_cooldowns()
    assert ratelimit.cooldown_remaining("semantic_scholar") == 0.0
    ratelimit.start_cooldown("semantic_scholar", 60.0)
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(60.0)
    assert ratelimit.cooldown_remaining("arxiv") == 0.0  # per source
    now[0] = 530.0
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(30.0)
    now[0] = 561.0
    assert ratelimit.cooldown_remaining("semantic_scholar") == 0.0


def test_a_shorter_cooldown_never_cuts_a_longer_one(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(ratelimit, "monotonic", lambda: now[0])
    ratelimit.clear_cooldowns()
    ratelimit.start_cooldown("semantic_scholar", 120.0)
    ratelimit.start_cooldown("semantic_scholar", 5.0)
    assert ratelimit.cooldown_remaining("semantic_scholar") == pytest.approx(120.0)


def test_reset_all_clears_cooldowns(monkeypatch):
    ratelimit.start_cooldown("semantic_scholar", 60.0)
    ratelimit.reset_all()
    assert ratelimit.cooldown_remaining("semantic_scholar") == 0.0
