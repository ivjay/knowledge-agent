"""Unified model interface for draft, verify, and local models.

Each model function takes a system prompt and a user message, returns
the model's text response. Models are selected by name in config.

For offline tests, use MockModel which returns deterministic responses.

Claude (ClaudeModel) is the primary model for every call: get_draft_model()
returns FallbackChain(ClaudeModel, GeminiModel) and get_verify_model()
FallbackChain(ClaudeModel, GroqModel) when ANTHROPIC_API_KEY is set,
ANTHROPIC_PRIMARY is not off, mock models are off and today's Claude
headroom is at least CLAUDE_RUN_RESERVE_USD; otherwise the free model alone,
for the whole run. The free model answers whenever Claude raises
ModelUnavailableError (outage, refusal, or a call that could pass the daily
cap kept in SpendLedger). Each Claude call takes its reply cap and effort
from its prompt's profile (config.CLAUDE_CALL_PROFILES), and its cost is
added to the run's tracker (track_run_cost). ClaudeModel(model=...) runs
the writer (AnthropicConfig.model, Opus 5.5) or the check model
(AnthropicConfig.check_model, Haiku 5.5); each call is priced from
config.MODEL_PRICES at that model's own rates.

The public "free" tier never builds a ClaudeModel: drafting is Gemini (flash
-> flash-lite) -> Groq -> OpenRouter, checking Groq -> Gemini flash-lite ->
OpenRouter (free_draft_model / free_verify_model), each member only when its
key is set. OpenRouterModel tries OpenRouter's ":free" models in order within
a local daily request count (OPENROUTER_DAILY_LIMIT) and a per-minute bucket.
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from langfuse import get_client, observe

from qa_agent.config import (
    CACHE_READ_MULTIPLIER,
    CACHE_WRITE_MULTIPLIER,
    MODEL_PRICES,
    model_price,
)

logger = logging.getLogger(__name__)

# Sleep hook for retry backoff. Tests monkeypatch this to a no-op.
_sleep = time.sleep

# Backoff schedule in seconds between attempts on the same model. Attempts
# past the end of the schedule reuse the last value. A small jitter is added.
_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
_JITTER_SECONDS = 0.25

# Attempts per model before giving up on it. Gemini gets one quick retry on
# a transient error (5xx, 429, transport) and then moves to the next model:
# the free chains have three more members behind it (flash-lite, Groq,
# OpenRouter), and three attempts on a model that is struggling cost a
# minute (live 2026-12-09: three 20 s 504s before flash-lite answered in 3 s).
_GEMINI_ATTEMPTS = 2
_GROQ_ATTEMPTS = 5

_DEFAULT_GEMINI_FALLBACKS = ["gemini-3.5-flash-lite"]

# Per-request deadline for Gemini (GEMINI_REQUEST_TIMEOUT, seconds). Without
# one, an overloaded model's 503 can take over a minute to arrive.
# google-genai also sends it to the server (X-Server-Timeout), which answers
# 504 DEADLINE_EXCEEDED when it runs out: that is a timeout, never retried.
_DEFAULT_GEMINI_REQUEST_TIMEOUT = 20.0

# Wall-time budget for one GeminiModel.generate (GEMINI_CALL_BUDGET_S,
# seconds), used only while a free fallback is ready behind it (a free
# FallbackChain): no new attempt starts with less than _GEMINI_MIN_ATTEMPT_S
# left, and each request's deadline is cut to what is left, so the chain's
# next member starts within the budget. As the last resort (alone, or behind
# Claude) Gemini keeps its full per-request deadline and retries.
_DEFAULT_GEMINI_CALL_BUDGET = 35.0
_GEMINI_MIN_ATTEMPT_S = 3.0

# A 503 whose body says the model is overloaded: retrying the same model a
# few seconds later rarely helps, so the primary moves to its fallback at once.
_OVERLOADED_RE = re.compile(r"overloaded|high demand", re.IGNORECASE)
_DEADLINE_RE = re.compile(r"DEADLINE_EXCEEDED|deadline expired", re.IGNORECASE)


def _gemini_request_timeout() -> float:
    """Seconds from GEMINI_REQUEST_TIMEOUT; invalid, non-finite or <= 0 -> 20."""
    raw = os.getenv("GEMINI_REQUEST_TIMEOUT", "")
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return _DEFAULT_GEMINI_REQUEST_TIMEOUT
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_GEMINI_REQUEST_TIMEOUT
    return value


def _gemini_call_budget() -> float:
    """Seconds from GEMINI_CALL_BUDGET_S; invalid, non-finite or <= 0 -> 35."""
    raw = os.getenv("GEMINI_CALL_BUDGET_S", "")
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return _DEFAULT_GEMINI_CALL_BUDGET
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_GEMINI_CALL_BUDGET
    return value

# Circuit breaker. Maps a Gemini model name to the monotonic time until which
# it is considered unavailable, so a model that just exhausted its retries is
# skipped on the next calls instead of costing ~24s of backoff per generate().
# Tests monkeypatch ``_now``/``_wall_now`` and call ``reset_model_cooldowns``.
#
# Persistence: the table is also written to a JSON file (GEMINI_COOLDOWN_PATH,
# default data/gemini_cooldown.json) on every put and clear, as wall-clock
# expiry times, and read once per process on first use. A new process (each
# CLI run, eval run or Streamlit restart) therefore skips a primary that failed
# within the last GEMINI_COOLDOWN_SECONDS instead of paying its retries again.
# A missing, unreadable or corrupt file is ignored; a failed write is logged
# and never affects the model call.
#
# Thread safety: the same GeminiModel may be called from several threads
# (Streamlit reruns, LangGraph). The in-memory table takes no lock: every
# access is a single dict get/set/pop/clear/copy, each atomic under the GIL.
# A lost race only means two threads both probe the primary once (the
# pre-cooldown cost), never a crash or a corrupt entry. File reads and writes
# are serialised by ``_COOLDOWN_FILE_LOCK`` and each write replaces the file
# atomically. Size is bounded by the number of distinct model names
# configured; expired entries are dropped when next read.
_now = time.monotonic
_wall_now = time.time
_MODEL_COOLDOWNS: dict[str, float] = {}
_DEFAULT_COOLDOWN_SECONDS = 300.0
_DEFAULT_COOLDOWN_PATH = Path(__file__).resolve().parents[2] / "data" / "gemini_cooldown.json"
_COOLDOWN_FILE_LOCK = threading.Lock()
_COOLDOWNS_LOADED = False


def _cooldown_seconds() -> float:
    """Cooldown length from GEMINI_COOLDOWN_SECONDS; invalid or empty -> default.

    Non-numeric, non-finite (inf/nan), zero and negative values all fall back
    to the default; ``inf`` would otherwise park a model in cooldown forever.
    """
    raw = os.getenv("GEMINI_COOLDOWN_SECONDS", "")
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return _DEFAULT_COOLDOWN_SECONDS
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_COOLDOWN_SECONDS
    return value


def _cooldown_path() -> Path:
    """Cooldown file from GEMINI_COOLDOWN_PATH; empty -> data/gemini_cooldown.json."""
    raw = os.getenv("GEMINI_COOLDOWN_PATH", "").strip()
    return Path(raw) if raw else _DEFAULT_COOLDOWN_PATH


def _save_cooldowns() -> None:
    """Write the live cooldowns to the file as wall-clock expiry times.

    Best effort: an unwritable path is logged and ignored.
    """
    snapshot = _MODEL_COOLDOWNS.copy()
    mono, wall = _now(), _wall_now()
    table = {
        name: wall + (until - mono)
        for name, until in snapshot.items()
        if until > mono
    }
    path = _cooldown_path()
    with _COOLDOWN_FILE_LOCK:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"cooldowns": table}), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            logger.debug("Could not write Gemini cooldowns to %s: %s", path, exc)
            try:
                tmp.unlink()
            except OSError:
                pass


def _load_cooldowns() -> None:
    """Merge still-running cooldowns from the file into the in-memory table.

    A remaining time longer than the current GEMINI_COOLDOWN_SECONDS is
    capped to it. Bad entries are skipped; a bad file is ignored.
    """
    path = _cooldown_path()
    try:
        with _COOLDOWN_FILE_LOCK:
            raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        if not isinstance(exc, FileNotFoundError):
            logger.debug("Ignoring Gemini cooldown file %s: %s", path, exc)
        return
    table = data.get("cooldowns") if isinstance(data, dict) else None
    if not isinstance(table, dict):
        return
    mono, wall, limit = _now(), _wall_now(), _cooldown_seconds()
    for name, wall_until in table.items():
        if not isinstance(name, str) or not name:
            continue
        if isinstance(wall_until, bool) or not isinstance(wall_until, (int, float)):
            continue
        if not math.isfinite(wall_until):
            continue
        remaining = min(wall_until - wall, limit)
        if remaining > 0 and name not in _MODEL_COOLDOWNS:
            _MODEL_COOLDOWNS[name] = mono + remaining


def _ensure_cooldowns_loaded() -> None:
    """Read the cooldown file once per process (first use)."""
    global _COOLDOWNS_LOADED
    if _COOLDOWNS_LOADED:
        return
    _COOLDOWNS_LOADED = True
    _load_cooldowns()


def _put_in_cooldown(model_name: str) -> None:
    _MODEL_COOLDOWNS[model_name] = _now() + _cooldown_seconds()
    _save_cooldowns()


def _clear_cooldown(model_name: str) -> None:
    """Drop ``model_name``'s cooldown; the file is rewritten only if it had one."""
    if _MODEL_COOLDOWNS.pop(model_name, None) is not None:
        _save_cooldowns()


def _cooldown_remaining(model_name: str) -> float:
    """Seconds left in ``model_name``'s cooldown; 0 if none. Drops expired entries."""
    until = _MODEL_COOLDOWNS.get(model_name)
    if until is None:
        return 0.0
    remaining = until - _now()
    if remaining <= 0:
        _clear_cooldown(model_name)
        return 0.0
    return remaining


def reset_model_cooldowns() -> None:
    """Forget every cooldown, in memory and in the file. Used by tests and by
    the console."""
    global _COOLDOWNS_LOADED
    _COOLDOWNS_LOADED = True
    _MODEL_COOLDOWNS.clear()
    _save_cooldowns()


# --- Groq rate limits ---------------------------------------------------------

# Longest single wait taken on a 429 hint (Retry-After or "try again in").
_GROQ_RETRY_AFTER_CAP = 30.0
# When a 429 is not slept (see _groq_wait_refusal), the call raises
# ModelUnavailableError at once so a fallback chain moves on, or the run fails
# with a clear reason, instead of sleeping through e.g. the tokens-per-day cap:
# - a wait over max(GROQ_MAX_WAIT_S, _GROQ_MINUTE_WINDOW) is never slept;
# - inside a FallbackChain only, a daily-cap (TPD/RPD) 429 asking for more
#   than GROQ_MAX_WAIT_S goes to the fallback.
# Per-minute limits (TPM/RPM, or any hint up to a minute) reset within 60 s:
# they are always waited out for free and never trigger a paid call.
_DEFAULT_GROQ_MAX_WAIT = 20.0
_GROQ_MINUTE_WINDOW = 60.0
# Free-tier tokens per minute for openai/gpt-oss-120b and gpt-oss-20b is 8000
# each (console.groq.com/docs/rate-limits); stay under it, with headroom for
# Groq's rolling window and the estimate's error.
_DEFAULT_GROQ_TPM = 7000.0
# Token estimate per request: prompt characters / 3.5 plus room for the reply
# (the request's max_tokens when it sets one). The unused part of the estimate
# is refunded from the response's usage.total_tokens.
_GROQ_CHARS_PER_TOKEN = 3.5
_GROQ_REPLY_TOKENS = 250

_TRY_AGAIN_RE = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.IGNORECASE)
_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_FULL_RE = re.compile(r"(?:\d+(?:\.\d+)?(?:ms|h|m|s))+")
_TPM_LIMIT_RE = re.compile(r'tokens per minute|\bTPM\b|"type"\s*:\s*"tokens"', re.IGNORECASE)
_DURATION_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
_DAILY_LIMIT_RE = re.compile(r"(?:tokens|requests) per day|\bTPD\b|\bRPD\b", re.IGNORECASE)

# True while a FallbackChain runs its primary: a long daily-cap wait then
# fails over at once instead of being slept. Set per call (and per worker
# thread) by FallbackChain.generate, so a plain model never sees it.
_FALLBACK_READY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qa_agent_fallback_ready", default=False
)
# True while a FallbackChain runs its primary and the fallback behind it is
# free (no ClaudeModel anywhere in it, _contains_claude). Only then may a
# model skip a wait that costs time but no money (Groq's local token budget,
# GeminiModel's wall-time budget): saving seconds never buys a paid call.
_FREE_FALLBACK_READY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qa_agent_free_fallback_ready", default=False
)
# True while a FallbackChain runs its primary and the free fallback behind it
# holds a model with no small daily request quota (anything but OpenRouter,
# _has_unmetered_member). Groq skips its token-budget wait only then: with
# only OpenRouter (OPENROUTER_DAILY_LIMIT, 50 a day) behind it, every skipped
# wait would spend one of those requests to save a few seconds.
_UNMETERED_FALLBACK_READY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qa_agent_unmetered_fallback_ready", default=False
)
# Longest wait for Groq's local token budget (GROQ_MAX_BUCKET_WAIT_S) while a
# free fallback is ready; a longer one goes to the fallback at once (live
# 2026-12-09: the free final check waited 18.4 s here). Without a free
# fallback the wait is always taken.
_DEFAULT_GROQ_MAX_BUCKET_WAIT = 8.0


def _parse_duration(text: str) -> float | None:
    """Seconds in a Groq duration ("7.66s", "450ms", "1m2.5s") or a bare
    number of seconds ("3"). None when it is neither or negative."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        if not _DURATION_FULL_RE.fullmatch(text):
            return None
        return sum(float(n) * _DURATION_UNITS[u] for n, u in _DURATION_RE.findall(text))
    return value if math.isfinite(value) and value >= 0 else None


def _header(headers, name: str) -> str | None:
    """Case-insensitive header lookup that works for httpx.Headers and dicts."""
    if not headers:
        return None
    try:
        value = headers.get(name)
    except Exception:  # noqa: BLE001 - exotic mapping; fall through to a scan
        value = None
    if value is not None:
        return str(value)
    try:
        items = headers.items()
    except Exception:  # noqa: BLE001
        return None
    for key, val in items:
        if str(key).lower() == name.lower():
            return str(val)
    return None


def _groq_max_wait() -> float:
    """Seconds from GROQ_MAX_WAIT_S; invalid, non-finite or < 0 -> 20."""
    raw = os.getenv("GROQ_MAX_WAIT_S", "")
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return _DEFAULT_GROQ_MAX_WAIT
    if not math.isfinite(value) or value < 0:
        return _DEFAULT_GROQ_MAX_WAIT
    return value


def _groq_max_bucket_wait() -> float:
    """Seconds from GROQ_MAX_BUCKET_WAIT_S; invalid, non-finite or < 0 -> 8."""
    raw = os.getenv("GROQ_MAX_BUCKET_WAIT_S", "")
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return _DEFAULT_GROQ_MAX_BUCKET_WAIT
    if not math.isfinite(value) or value < 0:
        return _DEFAULT_GROQ_MAX_BUCKET_WAIT
    return value


def _groq_wait_refusal(body: str, hint: float) -> str | None:
    """Why a 429 asking for ``hint`` seconds is not slept, or None to sleep.

    Never slept: a wait over max(GROQ_MAX_WAIT_S, 60 s). Inside a fallback
    chain only: a daily-cap (TPD/RPD) wait over GROQ_MAX_WAIT_S. Per-minute
    limits and any other hint up to a minute are waited out.
    """
    max_wait = _groq_max_wait()
    ceiling = max(max_wait, _GROQ_MINUTE_WINDOW)
    if hint > ceiling:
        return (f"asks to wait {hint:.0f}s, over max(GROQ_MAX_WAIT_S={max_wait:g}s, "
                f"{_GROQ_MINUTE_WINDOW:g}s)")
    if hint > max_wait and _FALLBACK_READY.get() and _DAILY_LIMIT_RE.search(body or ""):
        return (f"daily cap asks to wait {hint:.0f}s, over GROQ_MAX_WAIT_S={max_wait:g}s, "
                "and a fallback is ready")
    return None


def _retry_after_seconds(resp) -> float | None:
    """How long a 429 asks us to wait, capped at ``_GROQ_RETRY_AFTER_CAP``."""
    seconds = _retry_after_raw(resp)
    if seconds is None:
        return None
    return min(seconds, _GROQ_RETRY_AFTER_CAP)


def _retry_after_raw(resp) -> float | None:
    """How long a 429 asks us to wait, uncapped.

    Looks at the Retry-After header (seconds or an HTTP date), then the
    "try again in Xs" hint in the error body, then the x-ratelimit-reset-*
    headers. None when there is no usable hint.
    """
    headers = getattr(resp, "headers", None)
    seconds: float | None = None

    retry_after = _header(headers, "retry-after")
    if retry_after is not None:
        seconds = _parse_duration(retry_after)
        if seconds is None:
            try:
                seconds = max(0.0, parsedate_to_datetime(retry_after).timestamp() - time.time())
            except (TypeError, ValueError, IndexError, OverflowError):
                seconds = None

    if seconds is None:
        match = _TRY_AGAIN_RE.search(str(getattr(resp, "text", "") or ""))
        if match:
            seconds = _parse_duration(match.group(1))

    if seconds is None:
        for name in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            value = _header(headers, name)
            if value is not None:
                seconds = _parse_duration(value)
                if seconds is not None:
                    break

    return seconds


class SyncTokenBucket:
    """Thread-safe token bucket refilled at ``capacity`` tokens per ``per_seconds``.

    ``acquire(n)`` reserves ``n`` tokens at once (the balance may go
    negative) and then sleeps, outside the lock, until the reservation is
    covered. Concurrent callers therefore queue behind each other's
    reservations in arrival order instead of all sending at once. A request
    larger than the capacity is capped to it, so no call waits longer than one
    full refill. ``clock`` and ``sleep`` are injectable for tests.
    """

    def __init__(
        self,
        capacity: float,
        per_seconds: float = 60.0,
        clock=None,
        sleep=None,
    ):
        if capacity <= 0 or per_seconds <= 0:
            raise ValueError("capacity and per_seconds must be positive")
        self.capacity = capacity
        self.rate = capacity / per_seconds
        self._clock = clock or time.monotonic
        # Resolve the module hook at call time so tests can patch _sleep.
        self._sleep = sleep or (lambda seconds: _sleep(seconds))
        self._lock = threading.Lock()
        self._tokens = float(capacity)
        self._last = self._clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(float(self.capacity), self._tokens + elapsed * self.rate)

    def reserve(self, tokens: float) -> float:
        """Take ``tokens`` now; return the seconds to wait before using them."""
        with self._lock:
            self._refill()
            self._tokens -= min(float(tokens), float(self.capacity))
            return max(0.0, -self._tokens / self.rate)

    def acquire(self, tokens: float) -> float:
        """Reserve ``tokens`` and sleep until they are available; returns the wait."""
        wait = self.reserve(tokens)
        if wait > 0:
            self._sleep(wait)
        return wait

    def try_acquire(self, tokens: float, max_wait: float) -> float | None:
        """acquire, unless the wait would be over ``max_wait`` seconds: then
        the reservation is given back and None returned, with no sleep."""
        wait = self.reserve(tokens)
        if wait > max_wait:
            self.refund(min(float(tokens), float(self.capacity)))
            return None
        if wait > 0:
            self._sleep(wait)
        return wait

    def refund(self, tokens: float) -> None:
        """Give back ``tokens`` reserved but not used (a call's estimate minus
        what the provider counted). Negative amounts are ignored and the
        balance never rises above the capacity."""
        if not tokens or tokens <= 0 or not math.isfinite(tokens):
            return
        with self._lock:
            self._refill()
            self._tokens = min(float(self.capacity), self._tokens + float(tokens))

    def drain(self) -> None:
        """Empty the bucket (a provider said the budget is spent)."""
        with self._lock:
            self._refill()
            self._tokens = min(self._tokens, 0.0)

    def available(self) -> float:
        """Tokens available now (negative while reservations are outstanding)."""
        with self._lock:
            self._refill()
            return self._tokens


def _groq_tpm() -> float:
    """Tokens per minute from GROQ_TPM; invalid, non-finite or <= 0 -> 7000."""
    raw = os.getenv("GROQ_TPM", "")
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return _DEFAULT_GROQ_TPM
    if not math.isfinite(value) or value <= 0:
        return _DEFAULT_GROQ_TPM
    return value


def _estimate_groq_tokens(system: str, user: str, max_tokens: int | None = None) -> int:
    """Rough request size: prompt characters / 3.5, rounded up, plus the
    request's max_tokens (250 when it sets none) for the reply."""
    chars = len(system or "") + len(user or "")
    reply = max_tokens if max_tokens and max_tokens > 0 else _GROQ_REPLY_TOKENS
    return math.ceil(chars / _GROQ_CHARS_PER_TOKEN) + reply


def _usage_total_tokens(data) -> int | None:
    """usage.total_tokens from a Groq response body, or None."""
    usage = data.get("usage") if isinstance(data, dict) else None
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(total):
        return None
    return int(total) if total >= 0 else None


# Process-wide, one bucket per Groq model: Groq's limits are per model, so
# every GroqModel for the same model (the parallel support workers) shares a
# per-minute budget, while another model (the post check) has its own.
_DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_GROQ_BUCKETS: dict[str, SyncTokenBucket] = {}
_GROQ_BUCKET_LOCK = threading.Lock()


def _groq_bucket(model_name: str = _DEFAULT_GROQ_MODEL) -> SyncTokenBucket:
    with _GROQ_BUCKET_LOCK:
        bucket = _GROQ_BUCKETS.get(model_name)
        if bucket is None:
            bucket = _GROQ_BUCKETS[model_name] = SyncTokenBucket(_groq_tpm())
        return bucket


def reset_groq_token_bucket() -> None:
    """Drop every model's bucket; the next call builds a full one from GROQ_TPM."""
    with _GROQ_BUCKET_LOCK:
        _GROQ_BUCKETS.clear()


def _is_not_found_error(exc: BaseException) -> bool:
    from google.genai import errors as genai_errors

    return isinstance(exc, genai_errors.ClientError) and getattr(exc, "code", None) == 404


class ModelUnavailableError(RuntimeError):
    """Every model in the chain failed after retries.

    ``attempts`` is a list of ``(model_name, last_error)`` pairs, one per
    model tried, in the order they were tried.
    """

    def __init__(self, attempts: list[tuple[str, BaseException]]):
        self.attempts = list(attempts)
        detail = "; ".join(
            f"{name}: {type(err).__name__}: {err}" for name, err in self.attempts
        )
        super().__init__(f"All models unavailable after retries ({detail})")


class WaitSkippedError(ModelUnavailableError):
    """A model chose not to wait for a free resource (Groq's local token
    budget) because a free fallback was ready. When that fallback then fails
    too, FallbackChain asks this model again, with the full wait."""


class ReplyTruncatedError(ModelUnavailableError):
    """The model stopped at its reply cap (stop_reason "max_tokens").

    Still a ModelUnavailableError, so every chain falls back as before;
    callers that can ask a smaller question instead (verify.support splits
    a support_all chunk in two) catch it on its own.
    """


def _backoff(attempt: int) -> None:
    """Sleep before retry number ``attempt`` (0-based) with jitter."""
    base = _BACKOFF_SECONDS[min(attempt, len(_BACKOFF_SECONDS) - 1)]
    _sleep(base + random.uniform(0, _JITTER_SECONDS))


def _is_transport_error(exc: BaseException) -> bool:
    """Connection-level failures that are worth retrying for any provider."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx is a hard dependency
        return False
    return isinstance(exc, httpx.TransportError)


def _is_timeout_error(exc: BaseException) -> bool:
    """A request that hit its deadline (GEMINI_REQUEST_TIMEOUT): a client
    timeout, or Gemini's 504 DEADLINE_EXCEEDED (google-genai sends the
    deadline to the server as X-Server-Timeout, which answers 504 when it
    runs out)."""
    if isinstance(exc, TimeoutError):
        return True
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx is a hard dependency
        return False
    if isinstance(exc, httpx.TimeoutException):
        return True
    from google.genai import errors as genai_errors

    if not isinstance(exc, genai_errors.ServerError):
        return False
    if getattr(exc, "code", None) == 504:
        return True
    text = f"{getattr(exc, 'status', '') or ''} {getattr(exc, 'message', '') or ''} {exc}"
    return bool(_DEADLINE_RE.search(text))


def _is_overloaded_error(exc: BaseException) -> bool:
    """A Gemini 503 whose body says the model is overloaded / in high demand."""
    from google.genai import errors as genai_errors

    if not isinstance(exc, genai_errors.ServerError) or getattr(exc, "code", None) != 503:
        return False
    text = f"{getattr(exc, 'message', '') or ''} {exc}"
    return bool(_OVERLOADED_RE.search(text))


def _ends_model_at_once(exc: BaseException, is_primary: bool) -> bool:
    """Errors after which a Gemini model is not retried: a timeout (client
    deadline or 504 DEADLINE_EXCEEDED) on any model, since a retry waits out
    the whole deadline again, and an overloaded 503 on the primary. The
    model is treated as exhausted after that one attempt."""
    return _is_timeout_error(exc) or (is_primary and _is_overloaded_error(exc))


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """5xx, 429 and transport errors are transient; other 4xx are not."""
    if _is_transport_error(exc):
        return True
    from google.genai import errors as genai_errors

    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.ClientError):
        return getattr(exc, "code", None) == 429
    return False


def _parse_fallback_env(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [n.strip() for n in value.split(",") if n.strip()]
    return names or None


def _link_current_prompt(system: str) -> None:
    """Link the Langfuse prompt behind ``system`` to the current generation.

    ``PromptStore.get_active`` records the Langfuse prompt object it served
    (none for local or fallback prompts). It is linked only when ``system``
    starts from that prompt's text, so a stale record never mislabels a call.
    Best effort: a failure here never affects the model call.
    """
    try:
        from qa_agent.prompts import current_langfuse_prompt

        current = current_langfuse_prompt()
        if current is None:
            return
        text = getattr(current, "prompt", None)
        if not isinstance(text, str) or text[:60] not in system:
            return
        get_client().update_current_generation(prompt=current)
    except Exception as exc:  # noqa: BLE001 - tracing is best effort
        logger.debug("Could not link prompt to generation: %s", exc)


class BaseModel(ABC):
    """Abstract model interface."""

    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        """Generate a response given system and user prompts."""
        ...

    @abstractmethod
    def name(self) -> str:
        ...


class _GeminiBudgetSpent(Exception):
    """No time left in a Gemini call's wall-time budget for another attempt."""

    def __init__(self, last_error: BaseException | None):
        super().__init__("Gemini call budget spent")
        self.last_error = last_error


class GeminiModel(BaseModel):
    """Google Gemini model via google-genai SDK.

    ``generate`` tries the primary model, then each fallback in order. Each
    model gets up to ``_GEMINI_ATTEMPTS`` attempts on transient failures
    (5xx, 429, transport errors) with exponential backoff. Non-transient
    client errors (400, 401, 403, and 404 on the primary) propagate
    immediately; a 404 on a fallback means that model does not exist for
    this key, so the next fallback is tried. When the whole chain fails,
    ``ModelUnavailableError`` is raised.

    Each request has a deadline (``GEMINI_REQUEST_TIMEOUT`` seconds, default
    20, set through the client's ``http_options``). A timeout (the client's,
    or the server's 504 DEADLINE_EXCEEDED) on any model, or a 503 that says
    the primary is overloaded or in high demand, ends that model's attempts
    at once: it goes into cooldown and the next model runs. Other transient
    errors get one quick retry (``_GEMINI_ATTEMPTS`` = 2).

    While a free fallback is ready behind it (``_FREE_FALLBACK_READY``, set
    by a FallbackChain whose fallback holds no ClaudeModel) a call has a
    wall-time budget (``GEMINI_CALL_BUDGET_S``, default 35): each request's
    deadline is cut to what is left, and no attempt starts with less than
    ``_GEMINI_MIN_ATTEMPT_S`` left; the call then raises
    ``ModelUnavailableError`` so the chain's next member answers. A model
    the budget stopped is not put in cooldown: neither one never tried nor
    one whose shortened deadline (cut below GEMINI_REQUEST_TIMEOUT) ran
    out.

    A model that exhausts its retries (or 404s as a fallback) enters a
    cooldown (``GEMINI_COOLDOWN_SECONDS``, default 300) and is skipped by
    later calls until it expires. The cooldown is persisted to
    ``GEMINI_COOLDOWN_PATH`` so a new process skips it too. If every model in
    the chain is cooling down, the cooldowns are cleared and the full chain
    is probed.
    """

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash",
        fallback_models: list[str] | None = None,
    ):
        self._model_name = model_name
        if fallback_models is None:
            fallback_models = _parse_fallback_env(os.getenv("GEMINI_FALLBACK_MODELS"))
        if fallback_models is None:
            fallback_models = list(_DEFAULT_GEMINI_FALLBACKS)
        self.fallback_models: list[str] = list(fallback_models)
        # The model that produced the most recent successful response.
        self.last_model_used: str | None = None
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            api_key = os.getenv("GOOGLE_AI_KEY", "")
            if not api_key:
                raise ValueError("GOOGLE_AI_KEY not set in environment")
            from google.genai import types
            # HttpOptions.timeout is in milliseconds.
            timeout_ms = int(round(_gemini_request_timeout() * 1000))
            self._client = genai.Client(
                api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms)
            )
        return self._client

    def _model_chain(self) -> list[str]:
        chain = [self._model_name]
        for name in self.fallback_models:
            if name not in chain:
                chain.append(name)
        return chain

    def _call_with_retry(self, client, model_name: str, system: str, user: str,
                         deadline: float | None = None):
        """Call one model up to ``_GEMINI_ATTEMPTS`` times on retryable errors.

        Returns the response. Raises the last retryable error once attempts
        are exhausted; non-retryable errors propagate on the first occurrence.
        A timeout, or an overloaded 503 on the primary, is raised after that
        single attempt (_ends_model_at_once). With a ``deadline`` (``_now()``
        time) each request's timeout is cut to the time left, and
        _GeminiBudgetSpent is raised instead of starting an attempt with less
        than _GEMINI_MIN_ATTEMPT_S left, or when a request whose timeout was
        cut below GEMINI_REQUEST_TIMEOUT times out (the budget ran out, not
        the model).
        """
        is_primary = model_name == self._model_name
        last_error: BaseException | None = None
        for attempt in range(_GEMINI_ATTEMPTS):
            config: dict = {"system_instruction": system}
            cut = False
            if deadline is not None:
                left = deadline - _now()
                if left < _GEMINI_MIN_ATTEMPT_S:
                    raise _GeminiBudgetSpent(last_error)
                full = _gemini_request_timeout()
                timeout_s = min(full, left)
                cut = timeout_s < full
                # HttpOptions.timeout is in milliseconds.
                config["http_options"] = {"timeout": int(timeout_s * 1000)}
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=user,
                    config=config,
                )
            except Exception as exc:
                if not _is_retryable_gemini_error(exc):
                    raise
                last_error = exc
                logger.warning(
                    "Gemini %s attempt %d/%d failed: %s: %s",
                    model_name, attempt + 1, _GEMINI_ATTEMPTS,
                    type(exc).__name__, exc,
                )
                if cut and _is_timeout_error(exc):
                    # Our own shortened deadline ran out: the budget, not the
                    # model, stopped it, so no cooldown.
                    raise _GeminiBudgetSpent(exc) from exc
                if _ends_model_at_once(exc, is_primary):
                    raise
                if attempt < _GEMINI_ATTEMPTS - 1:
                    _backoff(attempt)
        assert last_error is not None
        raise last_error

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        client = self._get_client()

        # Reset so a failed call never reports the model from an earlier one.
        self.last_model_used = None
        attempts: list[tuple[str, BaseException]] = []
        response = None
        used_model: str | None = None

        # Skip models that are cooling down from a recent outage, including
        # one recorded by an earlier process.
        _ensure_cooldowns_loaded()
        chain = self._model_chain()
        skipped_cooldown: list[str] = []
        candidates: list[str] = []
        for model_name in chain:
            remaining = _cooldown_remaining(model_name)
            if remaining > 0:
                skipped_cooldown.append(model_name)
                logger.info(
                    "Gemini model %s in cooldown for %.0fs more; skipping",
                    model_name, remaining,
                )
            else:
                candidates.append(model_name)
        if not candidates:
            # Everything is cooling down. Probe the whole chain rather than
            # failing fast, so a long outage is noticed when it ends.
            logger.info(
                "All Gemini models in cooldown (%s); clearing and probing full chain",
                ", ".join(chain),
            )
            for model_name in chain:
                _clear_cooldown(model_name)
            skipped_cooldown = []
            candidates = chain

        # A wall-time budget only while a free fallback can answer instead.
        budget = _gemini_call_budget() if _FREE_FALLBACK_READY.get() else None
        deadline = _now() + budget if budget is not None else None

        for model_name in candidates:
            is_primary = model_name == self._model_name
            try:
                response = self._call_with_retry(client, model_name, system, user, deadline)
                used_model = model_name
                _clear_cooldown(model_name)
                break
            except _GeminiBudgetSpent as spent:
                attempts.append((model_name, spent.last_error or RuntimeError(
                    f"call budget of {budget:g}s spent before this model was tried")))
                logger.warning(
                    "Gemini call budget of %.0fs spent at %s (not put in cooldown); "
                    "handing the call to the next model in the chain", budget, model_name,
                )
                break
            except Exception as exc:
                if _ends_model_at_once(exc, is_primary):
                    reason = ("timed out" if _is_timeout_error(exc) else "overloaded (503)")
                elif _is_retryable_gemini_error(exc):
                    reason = f"unavailable after {_GEMINI_ATTEMPTS} attempts"
                elif not is_primary and _is_not_found_error(exc):
                    reason = "not found for this key (404)"
                else:
                    raise
                attempts.append((model_name, exc))
                _put_in_cooldown(model_name)
                logger.warning(
                    "Gemini model %s %s; cooling down for %.0fs and trying next fallback",
                    model_name, reason, _cooldown_seconds(),
                )

        if response is None or used_model is None:
            raise ModelUnavailableError(attempts)

        self.last_model_used = used_model
        text = response.text

        # Record generation details in Langfuse
        usage = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            if hasattr(um, "prompt_token_count"):
                usage["input_tokens"] = um.prompt_token_count
            if hasattr(um, "candidates_token_count"):
                usage["output_tokens"] = um.candidates_token_count

        metadata = None
        if used_model != self._model_name or attempts or skipped_cooldown:
            metadata = {
                "configured_model": self._model_name,
                "fallback_from": [name for name, _ in attempts],
            }
            if skipped_cooldown:
                metadata["skipped_cooldown"] = list(skipped_cooldown)

        langfuse = get_client()
        langfuse.update_current_generation(
            model=used_model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output=text,
            usage_details=usage or None,
            metadata=metadata,
        )
        _link_current_prompt(system)
        return text

    def name(self) -> str:
        return self._model_name


class GroqModel(BaseModel):
    """Model running on Groq (for verification with a different model).

    Rate limits (free tier: ~30 requests and ~8000 tokens per minute):

    - Before each send the call takes its estimated tokens from a process-wide
      token bucket for its model (``GROQ_TPM`` per minute, default 7000) and
      waits when the bucket is short, so parallel support workers do not burn
      the budget. The estimate is prompt characters / 3.5 plus ``max_tokens``
      (250 when unset); after a response the unused part of it
      (estimate - usage.total_tokens) is refunded. While a free fallback
      with no small daily quota is ready (``_FREE_FALLBACK_READY`` and
      ``_UNMETERED_FALLBACK_READY``: not OpenRouter alone) a wait over
      ``GROQ_MAX_BUCKET_WAIT_S`` (default 8 s) is not taken: the reservation
      is given back and ``WaitSkippedError`` raised, so the free fallback
      answers now. If that fallback fails, the FallbackChain asks Groq
      again and the wait is taken.
    - On a 429 it sleeps for the time Groq asks for (Retry-After header,
      "try again in Xs" in the body, or the x-ratelimit-reset-* headers),
      capped at 30 s, instead of the fixed backoff. Per-minute limits are
      always waited out. It raises ``ModelUnavailableError`` at once instead
      of sleeping when the wait is over max(``GROQ_MAX_WAIT_S``, 60 s), or,
      inside a FallbackChain, when the daily cap asks for more than
      ``GROQ_MAX_WAIT_S`` (default 20 s). A 429'd attempt used no
      tokens, so its reservation is refunded before the retry re-acquires;
      a token-limit 429 then empties the shared bucket so the other workers
      wait too.
    - 5xx, transport errors and a 429 without a hint use the exponential
      backoff. After ``_GROQ_ATTEMPTS`` attempts it raises
      ``ModelUnavailableError``.
    """

    def __init__(self, model_name: str = _DEFAULT_GROQ_MODEL, max_tokens: int | None = None):
        self._model_name = model_name
        # Reply cap sent as max_completion_tokens; None sends no cap.
        self.max_tokens = max_tokens if max_tokens and max_tokens > 0 else None
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx
            self._api_key = os.getenv("GROQ_API_KEY", "")
            if not self._api_key:
                raise ValueError("GROQ_API_KEY not set in environment")
            self._client = httpx.Client(
                base_url="https://api.groq.com/openai/v1",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=60.0,
            )
        return self._client

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        client = self._get_client()

        # Retry on rate limits, 5xx responses and transport errors. Other 4xx
        # raise immediately. See the class docstring for the waits.
        data = None
        last_error: BaseException | None = None
        bucket = _groq_bucket(self._model_name)
        estimate = _estimate_groq_tokens(system, user, self.max_tokens)
        payload = {
            "model": self._model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
        }
        if self.max_tokens:
            payload["max_completion_tokens"] = self.max_tokens
        for attempt in range(_GROQ_ATTEMPTS):
            hint: float | None = None
            if _FREE_FALLBACK_READY.get() and _UNMETERED_FALLBACK_READY.get():
                max_wait = _groq_max_bucket_wait()
                waited = bucket.try_acquire(estimate, max_wait)
                if waited is None:
                    reason = (f"the token budget needs a wait over GROQ_MAX_BUCKET_WAIT_S="
                              f"{max_wait:g}s (~{estimate} tokens) and a free fallback is ready")
                    logger.info("Groq %s: %s; not waiting", self._model_name, reason)
                    raise WaitSkippedError([(self._model_name, RuntimeError(reason))])
            else:
                waited = bucket.acquire(estimate)
            if waited > 0:
                logger.info(
                    "Groq %s: waited %.1fs for the token budget (~%d tokens)",
                    self._model_name, waited, estimate,
                )
            try:
                resp = client.post("/chat/completions", json=payload)
            except Exception as exc:
                if not _is_transport_error(exc):
                    raise
                last_error = exc
            else:
                if resp.status_code == 429 or resp.status_code >= 500:
                    body = str(getattr(resp, "text", "") or "")
                    last_error = RuntimeError(
                        f"HTTP {resp.status_code} from Groq: {body[:200]}"
                    )
                    if resp.status_code == 429:
                        raw_hint = _retry_after_raw(resp)
                        # Rejected, so nothing was used: give the reservation
                        # back before the retry takes a new one.
                        bucket.refund(estimate)
                        if _TPM_LIMIT_RE.search(body):
                            bucket.drain()
                        refusal = (
                            _groq_wait_refusal(body, raw_hint) if raw_hint is not None else None
                        )
                        if refusal:
                            err = RuntimeError(f"HTTP 429 from Groq {refusal}: {body[:200]}")
                            logger.warning(
                                "Groq %s rate limited: %s; not waiting", self._model_name, refusal,
                            )
                            raise ModelUnavailableError([(self._model_name, err)])
                        if raw_hint is not None:
                            hint = min(raw_hint, _GROQ_RETRY_AFTER_CAP)
                else:
                    resp.raise_for_status()
                    data = resp.json()
                    used = _usage_total_tokens(data)
                    if used is not None:
                        bucket.refund(estimate - used)
                    break

            logger.warning(
                "Groq %s attempt %d/%d failed: %s: %s",
                self._model_name, attempt + 1, _GROQ_ATTEMPTS,
                type(last_error).__name__, last_error,
            )
            if attempt < _GROQ_ATTEMPTS - 1:
                if hint is not None:
                    _sleep(hint)
                else:
                    _backoff(attempt)

        if data is None:
            assert last_error is not None
            raise ModelUnavailableError([(self._model_name, last_error)])

        text = data["choices"][0]["message"]["content"]

        # Record generation details in Langfuse
        usage = {}
        if "usage" in data:
            u = data["usage"]
            usage["input_tokens"] = u.get("prompt_tokens", 0)
            usage["output_tokens"] = u.get("completion_tokens", 0)

        langfuse = get_client()
        langfuse.update_current_generation(
            model=self._model_name,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output=text,
            usage_details=usage or None,
        )
        _link_current_prompt(system)
        return text

    def name(self) -> str:
        return self._model_name


# --- OpenRouter: free models, last in the free chains ------------------------------
#
# OpenRouter's ":free" model variants (OPENROUTER_MODELS, tried in order) answer
# when Gemini and Groq cannot. A free account may send 20 requests a minute
# and 50 a UTC day across all free models (1000 a day after a $10 credit
# purchase: OPENROUTER_DAILY_LIMIT). Settings: config.OpenRouterConfig.
#
# The daily count is kept locally in a JSON file (OPENROUTER_USAGE_PATH,
# default data/openrouter_usage.json) keyed by UTC date:
#
#   {"days": {"2026-12-08": 12}}
#
# Every request is counted before it is sent, whatever its outcome; at the
# limit no request is sent. A read-modify-write holds a process-wide thread
# lock and an O_EXCL lock file (<counter>.lock; one older than
# _OPENROUTER_LOCK_STALE seconds is treated as abandoned), and the file is
# replaced atomically, the same pattern as the Claude spend ledger. A lock
# that cannot be taken fails closed (no request). A corrupt counter file is
# logged and started afresh: the worst case is a 429 from OpenRouter, which
# fills the local count for the day.

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Generic app identity for OpenRouter's app attribution (no personal data).
_OPENROUTER_APP_TITLE = "QA Agent"
_OPENROUTER_APP_URL = "https://localhost/qa-agent"
_OPENROUTER_THREAD_LOCK = threading.Lock()
_OPENROUTER_LOCK_TIMEOUT = 10.0
_OPENROUTER_LOCK_STALE = 30.0
_OPENROUTER_KEEP_DAYS = 7
# A 429 whose body names the account's daily free-model limit: every free
# model shares it, so the call stops and the local count is filled for the day.
_OPENROUTER_DAILY_LIMIT_RE = re.compile(r"free-models-per-day|per[- ]day", re.IGNORECASE)
# A leading reasoning block some free models put in the content itself.
_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
# Statuses that mean the key or account cannot be used for any model.
_OPENROUTER_KEY_STATUSES = frozenset({401, 402})

# Clock for the per-minute bucket. Tests monkeypatch it.
_openrouter_clock = time.monotonic
_OPENROUTER_BUCKET: SyncTokenBucket | None = None
_OPENROUTER_BUCKET_LOCK = threading.Lock()


def _openrouter_bucket() -> SyncTokenBucket:
    """The process-wide request bucket (OPENROUTER_RPM requests a minute):
    OpenRouter's free-model rate limit is per account, not per model."""
    global _OPENROUTER_BUCKET
    with _OPENROUTER_BUCKET_LOCK:
        if _OPENROUTER_BUCKET is None:
            from qa_agent.config import OpenRouterConfig

            _OPENROUTER_BUCKET = SyncTokenBucket(
                float(OpenRouterConfig.from_env().rpm), 60.0,
                clock=lambda: _openrouter_clock(),
            )
        return _OPENROUTER_BUCKET


def reset_openrouter_bucket() -> None:
    """Drop the bucket; the next call builds a full one from OPENROUTER_RPM."""
    global _OPENROUTER_BUCKET
    with _OPENROUTER_BUCKET_LOCK:
        _OPENROUTER_BUCKET = None


class OpenRouterDailyCapError(RuntimeError):
    """A request was not sent: today's OpenRouter request count is at the limit."""


class _OpenRouterUsageLock:
    """Thread lock plus an O_EXCL lock file next to the usage counter."""

    def __init__(self, path: Path):
        self.path = path.with_name(path.name + ".lock")

    def __enter__(self):
        _OPENROUTER_THREAD_LOCK.acquire()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + _OPENROUTER_LOCK_TIMEOUT
            while True:
                try:
                    fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except (FileExistsError, PermissionError):
                    if time.monotonic() > deadline:
                        raise OpenRouterDailyCapError(
                            f"usage counter lock {self.path} is held; not sending"
                        )
                    try:
                        age = time.time() - os.path.getmtime(self.path)
                    except OSError:
                        age = 0.0  # released between the two calls
                    if age > _OPENROUTER_LOCK_STALE:
                        try:
                            os.unlink(self.path)
                        except OSError:
                            pass
                        continue
                    time.sleep(0.02)
                else:
                    os.write(fd, str(os.getpid()).encode("ascii"))
                    os.close(fd)
                    return self
        except BaseException:
            _OPENROUTER_THREAD_LOCK.release()
            raise

    def __exit__(self, *exc_info):
        try:
            os.unlink(self.path)
        except OSError:
            pass
        finally:
            _OPENROUTER_THREAD_LOCK.release()


class OpenRouterUsage:
    """OpenRouter requests sent per UTC day, shared by threads and processes.

    ``reserve(limit, model)`` counts one request before it is sent and raises
    ModelUnavailableError (nothing may be sent) when today's count is already
    at ``limit``; ``last_day`` is the UTC day it last counted on.
    ``exhaust(limit, day)`` fills that day's count (OpenRouter said the
    daily limit is reached). ``used_today()`` reads without the lock.
    """

    def __init__(self, path: Path | str | None = None):
        if path is None:
            from qa_agent.config import OpenRouterConfig

            path = OpenRouterConfig.from_env().usage_path
        self.path = Path(path)
        self.last_day: str | None = None

    def _read(self) -> dict[str, int]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            logger.warning("OpenRouter usage counter unreadable (%s); starting afresh", exc)
            return {}
        try:
            days = json.loads(raw).get("days", {})
        except (ValueError, AttributeError):
            logger.warning("OpenRouter usage counter %s is corrupt; starting afresh", self.path)
            return {}
        if not isinstance(days, dict):
            return {}
        clean: dict[str, int] = {}
        for day, count in days.items():
            if isinstance(day, str) and isinstance(count, int) and not isinstance(count, bool):
                clean[day] = max(0, count)
        return clean

    def _write(self, days: dict[str, int]) -> None:
        keep = sorted(days)[-_OPENROUTER_KEEP_DAYS:]
        data = {"days": {day: days[day] for day in keep}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.path)

    def used_today(self) -> int:
        return self._read().get(_utc_today(), 0)

    def reserve(self, limit: int, model_name: str = "openrouter") -> int:
        """Count one request for today; returns the new count. Raises
        ModelUnavailableError when the count is already at ``limit`` or the
        counter cannot be locked or written."""
        try:
            with _OpenRouterUsageLock(self.path):
                days = self._read()
                today = _utc_today()
                used = days.get(today, 0)
                if used >= limit:
                    raise OpenRouterDailyCapError(
                        f"daily OpenRouter limit reached: {used} of {limit} requests "
                        "sent today (UTC; OPENROUTER_DAILY_LIMIT)"
                    )
                days[today] = used + 1
                self._write(days)
                self.last_day = today
                return used + 1
        except OpenRouterDailyCapError as exc:
            raise ModelUnavailableError([(model_name, exc)]) from exc
        except OSError as exc:
            raise ModelUnavailableError(
                [(model_name, OpenRouterDailyCapError(f"usage counter not writable: {exc}"))]
            ) from exc

    def exhaust(self, limit: int, day: str | None = None) -> None:
        """Set ``day``'s count (default: today) to at least ``limit``. The
        caller passes the day its request was counted on (``last_day``), so
        a daily-limit reply that arrives after UTC midnight does not block
        the fresh day. Best effort: a failure is logged."""
        try:
            with _OpenRouterUsageLock(self.path):
                days = self._read()
                today = day or _utc_today()
                days[today] = max(days.get(today, 0), limit)
                self._write(days)
        except (OpenRouterDailyCapError, OSError) as exc:
            logger.warning("Could not record the OpenRouter daily limit: %s", exc)


def openrouter_usage_today() -> tuple[int, int]:
    """(requests sent today, OPENROUTER_DAILY_LIMIT) from the local counter."""
    from qa_agent.config import OpenRouterConfig

    cfg = OpenRouterConfig.from_env()
    return OpenRouterUsage(cfg.usage_path).used_today(), cfg.daily_limit


def _openrouter_error_text(resp) -> str:
    """The error message in an OpenRouter error body (first 200 chars)."""
    text = str(getattr(resp, "text", "") or "")
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001 - not JSON: use the raw text
        return text[:200]
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        message = str(error.get("message") or "")
        metadata = error.get("metadata")
        if isinstance(metadata, dict) and metadata.get("error_type"):
            message += f" ({metadata['error_type']})"
        return message[:200]
    return text[:200]


def _openrouter_429_kind(resp, message: str, rpm: int) -> str:
    """Which limit a 429 hit: "daily" (the account's free-model day limit,
    shared by every free model), "upstream" (one provider is busy) or
    "minute" (the account's per-minute limit).

    OpenRouter names the limit in X-RateLimit-Limit / -Remaining / -Reset
    (epoch ms), on the response or in error.metadata.headers: nothing
    remaining under a limit above the per-minute one, or a reset more than
    a minute away, is the daily limit. The message ("free-models-per-day")
    is the fallback. error.metadata.provider_name marks an upstream 429."""
    if _OPENROUTER_DAILY_LIMIT_RE.search(message):
        return "daily"
    metadata: dict = {}
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001 - no JSON body: headers only
        data = None
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and isinstance(error.get("metadata"), dict):
        metadata = error["metadata"]
    headers: dict[str, str] = {}
    nested = metadata.get("headers")
    if isinstance(nested, dict):
        headers.update({str(k).lower(): str(v) for k, v in nested.items()})
    try:
        headers.update({str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()})
    except Exception:  # noqa: BLE001 - odd header container: ignore it
        pass

    def number(name: str) -> float | None:
        try:
            return float(headers[name])
        except (KeyError, ValueError):
            return None

    remaining = number("x-ratelimit-remaining")
    limit = number("x-ratelimit-limit")
    reset = number("x-ratelimit-reset")
    if remaining is not None and remaining <= 0:
        reset_s = (reset / 1000.0 if reset and reset > 1e11 else reset) if reset else None
        if (limit is not None and limit > max(1, rpm)) or (reset_s and reset_s - time.time() > 60):
            return "daily"
    if metadata.get("provider_name"):
        return "upstream"
    return "minute"


def _strip_think(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text, count=1).strip()


def _cut_off(content: str) -> bool:
    """A reply that starts a <think> block it never closes (the reasoning
    used the whole budget)."""
    head = content.lstrip().lower()
    return head.startswith("<think>") and "</think>" not in head


class OpenRouterModel(BaseModel):
    """OpenRouter's free models over the OpenAI-compatible chat completions API.

    Each call tries the models in order (``models`` or OPENROUTER_MODELS), one
    request each, so a call spends at most one daily request per model:

    - Before each request the local daily counter (OpenRouterUsage) counts it;
      at OPENROUTER_DAILY_LIMIT the call raises ``ModelUnavailableError``
      without a request. A token from the process-wide per-minute bucket
      (OPENROUTER_RPM) is then taken, waiting when it is short.
    - A 429 (upstream or account rate limit), a 5xx, another 4xx (a model gone,
      a parameter it does not take, a moderation flag), a 200 whose body
      carries an error, an empty reply (a cold start, or reasoning that used
      the whole budget), a reply cut off at the output limit
      (finish_reason "length", or a <think> block never closed) or a
      transport error moves on to the next model. Only the account's
      per-minute 429 drains the bucket; an upstream one does not.
    - 401 / 402 (key rejected, no credit) and the daily free-model 429
      (_openrouter_429_kind: the X-RateLimit headers, else the message;
      every free model shares it, and the local count of the day the
      request was counted on is filled) stop at once.
    - When every model has failed, ``ModelUnavailableError`` lists them all,
      so a FallbackChain moves on (or the run fails cleanly). A key with
      characters an HTTP header cannot carry is ModelUnavailableError too
      (the key is never in the message).

    No ``response_format`` is sent unless ``json_mode`` is True: callers parse
    JSON from text (objects and arrays, code fences allowed), as with Groq.
    A leading ``<think>`` block in the reply is removed. ``name()`` is the
    first model; ``last_model_used`` the one that answered this thread's
    last call (per thread: parallel verify workers share one instance).
    """

    def __init__(
        self,
        models: list[str] | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        transport=None,
    ):
        from qa_agent.config import OpenRouterConfig

        names = [m for m in (models or []) if m and m.strip()]
        if not names:
            names = list(OpenRouterConfig.from_env().models)
        self._models: list[str] = list(dict.fromkeys(m.strip() for m in names))
        self._model_name = self._models[0]
        self.fallback_models: list[str] = self._models[1:]
        self.max_tokens = max_tokens if max_tokens and max_tokens > 0 else None
        self.json_mode = bool(json_mode)
        self._local = threading.local()
        self._transport = transport  # tests pass an httpx.MockTransport
        self._client = None

    @property
    def last_model_used(self) -> str | None:
        """The model that answered this thread's last call (None before one)."""
        return getattr(self._local, "used", None)

    @last_model_used.setter
    def last_model_used(self, value: str | None) -> None:
        self._local.used = value

    def _get_client(self, timeout_s: float):
        if self._client is None:
            import httpx

            from qa_agent.config import openrouter_api_key

            key = openrouter_api_key()
            if not key:
                raise ModelUnavailableError(
                    [(self._model_name, ValueError("OPENROUTER_API_KEY not set in environment"))]
                )
            if not key.isascii() or any(c.isspace() or not c.isprintable() for c in key):
                raise ModelUnavailableError(
                    [(self._model_name, ValueError("OPENROUTER_API_KEY has invalid characters"))]
                )
            kwargs = {}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.Client(
                base_url=_OPENROUTER_BASE_URL,
                headers={
                    "Authorization": f"Bearer {key}",
                    "HTTP-Referer": _OPENROUTER_APP_URL,
                    "X-Title": _OPENROUTER_APP_TITLE,
                },
                timeout=timeout_s,
                **kwargs,
            )
        return self._client

    def _payload(self, model_name: str, system: str, user: str, effort: str | None) -> dict:
        payload: dict = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
        }
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if effort:
            payload["reasoning"] = {"effort": effort, "exclude": True}
        return payload

    @staticmethod
    def _reply_text(data) -> tuple[str | None, str]:
        """(text, "") from a 200 body, or (None, why it is not an answer)."""
        if not isinstance(data, dict):
            return None, "response is not a JSON object"
        error = data.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else error
            return None, f"error in a 200 body: {str(message)[:200]}"
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None, "no choices in the response"
        choice = choices[0]
        if choice.get("error") or choice.get("finish_reason") == "error":
            err = choice.get("error")
            message = err.get("message") if isinstance(err, dict) else err
            return None, f"generation error: {str(message or 'finish_reason=error')[:200]}"
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not _strip_think(content):
            reason = choice.get("finish_reason")
            return None, f"empty reply (finish_reason={reason})"
        if choice.get("finish_reason") == "length":
            return None, "reply cut off at the output limit (finish_reason=length)"
        if _cut_off(content):
            return None, "reply cut off inside an unclosed <think> block"
        return _strip_think(content), ""

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        from qa_agent.config import OpenRouterConfig

        self.last_model_used = None
        cfg = OpenRouterConfig.from_env()
        client = self._get_client(cfg.timeout_s)
        usage = OpenRouterUsage(cfg.usage_path)
        bucket = _openrouter_bucket()
        attempts: list[tuple[str, BaseException]] = []
        text: str | None = None
        used_model: str | None = None
        data = None

        for model_name in self._models:
            try:
                usage.reserve(cfg.daily_limit, model_name)
            except ModelUnavailableError as exc:
                attempts.extend(exc.attempts)
                logger.warning("OpenRouter: %s; not sending", exc.attempts[-1][1])
                raise ModelUnavailableError(attempts) from exc
            waited = bucket.acquire(1)
            if waited > 0:
                logger.info("OpenRouter %s: waited %.1fs for the per-minute limit",
                            model_name, waited)
            try:
                resp = client.post(
                    "/chat/completions",
                    json=self._payload(model_name, system, user, cfg.reasoning_effort),
                )
            except Exception as exc:
                if not _is_transport_error(exc):
                    raise
                attempts.append((model_name, exc))
                logger.warning("OpenRouter %s failed: %s: %s; trying the next model",
                               model_name, type(exc).__name__, exc)
                continue

            status = resp.status_code
            if status != 200:
                message = _openrouter_error_text(resp)
                err = RuntimeError(f"HTTP {status} from OpenRouter: {message}")
                attempts.append((model_name, err))
                if status in _OPENROUTER_KEY_STATUSES:
                    logger.warning("OpenRouter %s: %s; not trying other models", model_name, err)
                    raise ModelUnavailableError(attempts)
                kind = _openrouter_429_kind(resp, message, cfg.rpm) if status == 429 else ""
                if kind == "daily":
                    usage.exhaust(cfg.daily_limit, usage.last_day)
                    logger.warning("OpenRouter daily free-model limit reached: %s", err)
                    raise ModelUnavailableError(attempts)
                if kind == "minute":
                    bucket.drain()
                logger.warning("OpenRouter %s: %s; trying the next model", model_name, err)
                continue

            try:
                data = resp.json()
            except ValueError:
                data = None
            text, why = self._reply_text(data)
            if text is None:
                attempts.append((model_name, RuntimeError(f"OpenRouter: {why}")))
                logger.warning("OpenRouter %s: %s; trying the next model", model_name, why)
                continue
            used_model = model_name
            break

        if text is None or used_model is None:
            raise ModelUnavailableError(attempts)

        self.last_model_used = used_model
        usage_details = {}
        u = data.get("usage") if isinstance(data, dict) else None
        if isinstance(u, dict):
            usage_details["input_tokens"] = u.get("prompt_tokens", 0)
            usage_details["output_tokens"] = u.get("completion_tokens", 0)
        metadata = None
        if attempts:
            metadata = {"configured_model": self._model_name,
                        "fallback_from": [name for name, _ in attempts]}
        get_client().update_current_generation(
            model=used_model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output=text,
            usage_details=usage_details or None,
            metadata=metadata,
        )
        _link_current_prompt(system)
        return text

    def name(self) -> str:
        return self._model_name


# --- Claude: primary model with a daily spend cap --------------------------------------
#
# Claude answers first (FallbackChain(Claude, free)) and only while today's
# spend stays under ANTHROPIC_DAILY_BUDGET_USD. Spend is kept in a JSON
# ledger (ANTHROPIC_SPEND_PATH, default data/anthropic_spend.json) keyed by UTC
# date:
#
#   {"days": {"2026-12-06": {"spent_usd": 0.0123, "calls": 3}},
#    "pending": {"<token>": {"usd": 0.08, "day": "2026-12-06", "at": <epoch>}}}
#
# Before a call its worst case (prompt estimate + max_tokens of output, twice
# when the server-side refusal fallback may run a second attempt) is reserved
# under "pending"; the call is refused when spent + pending + this worst case
# would pass the cap. After the call the reservation is replaced by the actual
# cost, priced per attempt from usage.iterations. A reservation that was never
# settled (a crashed process, or a settle that could not be written) keeps
# counting for the rest of its UTC day: the call may have been billed. It is
# dropped only once its day is over and it is older than _PENDING_TTL. A
# settle that cannot be written is retried, then kept in memory
# (SpendLedger._DEFERRED) and written by the next ledger write.
#
# Every read-modify-write holds a process-wide thread lock and an exclusive
# lock file (<ledger>.lock, created with O_EXCL; a lock older than
# _LEDGER_LOCK_STALE seconds is treated as abandoned), and the file is
# replaced atomically. That serialises Streamlit threads and a CLI run. A
# ledger that cannot be read or parsed fails closed: no Claude call is made.

# USD per 1M tokens (input, output). The price table is config.MODEL_PRICES
# (per model, Haiku 5.5 with a second rate card above 100K prompt tokens);
# this view holds each model's short-prompt rates.
_CLAUDE_PRICES: dict[str, tuple[float, float]] = {
    name: price.rates(0) for name, price in MODEL_PRICES.items()
}
# Older models a server-side refusal fallback may hand a turn to; used only
# to price a reply that one of them served.
_CLAUDE_FALLBACK_ONLY_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
}
_CLAUDE_SERVED_PRICES: dict[str, tuple[float, float]] = {
    **_CLAUDE_PRICES,
    **_CLAUDE_FALLBACK_ONLY_PRICES,
}
_CACHE_WRITE_MULTIPLIER = CACHE_WRITE_MULTIPLIER
_CACHE_READ_MULTIPLIER = CACHE_READ_MULTIPLIER
# Models that take the server-side refusal fallback (fallbacks="default").
_SERVER_FALLBACK_MODELS = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})
_SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Prompt-size estimate for the pre-call reservation: deliberately generous.
_CLAUDE_CHARS_PER_TOKEN = 3.0
_CLAUDE_PROMPT_OVERHEAD_TOKENS = 50

_LEDGER_THREAD_LOCK = threading.Lock()
_LEDGER_LOCK_TIMEOUT = 10.0
_LEDGER_LOCK_STALE = 30.0
_PENDING_TTL = 900.0
_LEDGER_KEEP_DAYS = 62
# Attempts at writing a call's actual cost before it is deferred (see
# SpendLedger.defer_settle), with _SETTLE_RETRY_S * attempt between them.
_SETTLE_ATTEMPTS = 3
_SETTLE_RETRY_S = 0.5
# Claude HTTP attempts. The SDK makes none of its own (max_retries=0): each
# call is one HTTP attempt under one reservation. Error responses that ask
# for a retry (408/409/429/5xx/529) are not billed and are retried here up to
# _CLAUDE_STATUS_RETRIES times under the same reservation, waiting the
# Retry-After hint or _CLAUDE_RETRY_BASE_S * 2**n; a hint over
# _CLAUDE_RETRY_WAIT_CAP_S fails over at once. Timeouts and dropped
# connections are never retried (the request may have been processed).
_CLAUDE_STATUS_RETRIES = 2
_CLAUDE_RETRY_BASE_S = 1.0
_CLAUDE_RETRY_WAIT_CAP_S = 8.0
# Per-request timeout: at least ANTHROPIC_TIMEOUT_S, and long enough for the
# call's whole reply cap at a slow _CLAUDE_MIN_TOKENS_PER_S plus
# _CLAUDE_TIMEOUT_BASE_S, never over the SDK's 10-minute non-streaming limit.
_CLAUDE_TIMEOUT_BASE_S = 30.0
_CLAUDE_MIN_TOKENS_PER_S = 20.0
_CLAUDE_TIMEOUT_CEILING_S = 600.0
_CLAUDE_CONNECT_TIMEOUT_S = 10.0
_CLAUDE_CREDIT_RE = re.compile(r"credit balance|billing|purchase credits", re.IGNORECASE)


def _utc_today() -> str:
    """Today's UTC date as YYYY-MM-DD. Tests monkeypatch this."""
    return datetime.now(timezone.utc).date().isoformat()


class LedgerError(RuntimeError):
    """The spend ledger could not be read, parsed, locked or written."""


class ClaudeBudgetError(RuntimeError):
    """A Claude call was refused because it could pass the daily cap."""


class _LedgerLock:
    """Thread lock plus an O_EXCL lock file next to the ledger."""

    def __init__(self, ledger_path: Path):
        self.path = ledger_path.with_name(ledger_path.name + ".lock")

    def __enter__(self):
        _LEDGER_THREAD_LOCK.acquire()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + _LEDGER_LOCK_TIMEOUT
            while True:
                try:
                    fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except (FileExistsError, PermissionError):
                    if time.monotonic() > deadline:
                        raise LedgerError(f"spend ledger lock {self.path} is held; giving up")
                    try:
                        age = time.time() - os.path.getmtime(self.path)
                    except OSError:
                        age = 0.0  # released between the two calls
                    if age > _LEDGER_LOCK_STALE:
                        try:
                            os.unlink(self.path)
                        except OSError:
                            pass
                        continue
                    time.sleep(0.02)
                else:
                    os.write(fd, str(os.getpid()).encode("ascii"))
                    os.close(fd)
                    return self
        except BaseException:
            _LEDGER_THREAD_LOCK.release()
            raise

    def __exit__(self, *exc_info):
        try:
            os.unlink(self.path)
        except OSError:
            pass
        finally:
            _LEDGER_THREAD_LOCK.release()


class SpendLedger:
    """Daily Claude spend in USD, shared by threads and processes.

    ``reserve(usd, cap)`` books a call's worst case as pending (or raises
    ModelUnavailableError when it could pass ``cap``), ``settle(token, usd)``
    turns it into actual spend, ``release(token)`` drops it. See the comment
    above for the file format and the locking.
    """

    # Settles that could not be written, per ledger file:
    # {abs path: {token: (usd, day)}}. Counted by every read and written by
    # the next successful write. Guarded by _LEDGER_THREAD_LOCK (_LedgerLock).
    _DEFERRED: dict[str, dict[str, tuple[float, str]]] = {}

    def __init__(self, path: Path | str | None = None):
        if path is None:
            from qa_agent.config import AnthropicConfig

            path = AnthropicConfig.from_env().spend_path
        self.path = Path(path)
        self._key = os.path.abspath(self.path)

    # -- file access (call with the lock held) --

    def _read(self) -> dict:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"days": {}, "pending": {}}
        except OSError as exc:
            raise LedgerError(f"cannot read spend ledger {self.path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise LedgerError(
                f"spend ledger {self.path} is not valid JSON; fix or delete it"
            ) from exc
        days = data.get("days") if isinstance(data, dict) else None
        if not isinstance(days, dict):
            raise LedgerError(f"spend ledger {self.path} has no 'days' table; fix or delete it")
        pending = data.get("pending")
        return {"days": days, "pending": pending if isinstance(pending, dict) else {}}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:  # Windows: a reader or sync client has it open
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise LedgerError(f"cannot write spend ledger {self.path}: {exc}") from exc

    @staticmethod
    def _amount(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        return float(value) if math.isfinite(value) and value > 0 else 0.0

    def _day_spent(self, data: dict, day: str) -> float:
        record = data["days"].get(day)
        return self._amount(record.get("spent_usd")) if isinstance(record, dict) else 0.0

    def _prune(self, data: dict) -> None:
        """Drop reservations from earlier days older than _PENDING_TTL (today's
        stay: an unsettled call may have been billed) and days past
        _LEDGER_KEEP_DAYS."""
        cutoff = _wall_now() - _PENDING_TTL
        today = _utc_today()
        pending = data["pending"]
        for token in list(pending):
            entry = pending[token]
            at = entry.get("at") if isinstance(entry, dict) else None
            if isinstance(at, bool) or not isinstance(at, (int, float)):
                pending.pop(token)
            elif at < cutoff and entry.get("day") != today:
                pending.pop(token)
        days = data["days"]
        for day in sorted(days)[:-_LEDGER_KEEP_DAYS]:
            days.pop(day)

    def _book(self, data: dict, token: str, usd: float, day: str | None = None) -> None:
        """Replace reservation ``token`` in ``data`` with spend ``usd``."""
        entry = data["pending"].pop(token, None)
        if not day:
            day = entry.get("day") if isinstance(entry, dict) else None
        if not isinstance(day, str) or not day:
            day = _utc_today()
        record = data["days"].get(day)
        if not isinstance(record, dict):
            record = data["days"][day] = {"spent_usd": 0.0, "calls": 0}
        record["spent_usd"] = self._amount(record.get("spent_usd")) + self._amount(usd)
        calls = record.get("calls")
        record["calls"] = (calls if isinstance(calls, int) and calls >= 0 else 0) + 1

    def _apply_deferred(self, data: dict) -> list[str]:
        """Book this file's deferred settles into ``data``; returns their
        tokens, to forget once ``data`` is written (call with the lock held)."""
        deferred = self._DEFERRED.get(self._key) or {}
        for token, (usd, day) in deferred.items():
            self._book(data, token, usd, day)
        return list(deferred)

    def _forget_deferred(self, tokens: list[str]) -> None:
        deferred = self._DEFERRED.get(self._key)
        if deferred is None:
            return
        for token in tokens:
            deferred.pop(token, None)
        if not deferred:
            self._DEFERRED.pop(self._key, None)

    def _load(self) -> tuple[dict, list[str]]:
        """Read, add deferred settles, prune (call with the lock held)."""
        data = self._read()
        tokens = self._apply_deferred(data)
        self._prune(data)
        return data, tokens

    def _save(self, data: dict, tokens: list[str]) -> None:
        self._write(data)
        self._forget_deferred(tokens)

    def defer_settle(self, token: str, usd: float) -> None:
        """Keep a settle that could not be written: it counts from now on in
        this process and is written by the next ledger write. Until then the
        file keeps the reservation, which counts for the rest of its day."""
        try:
            day = _utc_today()
            with _LedgerLock(self.path):
                try:
                    entry = self._read()["pending"].get(token)
                except LedgerError:
                    entry = None
                if isinstance(entry, dict) and isinstance(entry.get("day"), str):
                    day = entry["day"]
                self._DEFERRED.setdefault(self._key, {})[token] = (self._amount(usd), day)
        except LedgerError:
            with _LEDGER_THREAD_LOCK:
                self._DEFERRED.setdefault(self._key, {})[token] = (self._amount(usd), _utc_today())

    def _pending_on(self, data: dict, day: str) -> float:
        return sum(
            self._amount(e.get("usd"))
            for e in data["pending"].values()
            if isinstance(e, dict) and e.get("day") == day
        )

    # -- public API --

    def spent_today(self) -> float:
        """USD actually spent on Claude today (UTC). Raises LedgerError."""
        with _LedgerLock(self.path):
            data, _ = self._load()
            return self._day_spent(data, _utc_today())

    def pending_today(self) -> float:
        """USD reserved by calls in flight today (UTC). Raises LedgerError."""
        with _LedgerLock(self.path):
            data, _ = self._load()
            return self._pending_on(data, _utc_today())

    def today_totals(self) -> tuple[float, float]:
        """(spent, in flight) today (UTC) from one read. Raises LedgerError."""
        with _LedgerLock(self.path):
            data, _ = self._load()
            today = _utc_today()
            return self._day_spent(data, today), self._pending_on(data, today)

    def reserve(self, usd: float, cap: float, model_name: str = "claude") -> str:
        """Book ``usd`` as pending and return its token.

        Raises ModelUnavailableError (no call may be made) when spent +
        pending + ``usd`` would pass ``cap``, or when the ledger is unusable.
        """
        today = _utc_today()
        try:
            with _LedgerLock(self.path):
                data, deferred = self._load()
                spent = self._day_spent(data, today)
                pending = self._pending_on(data, today)
                if spent + pending + usd > cap + 1e-12:
                    if deferred:
                        try:  # still record the deferred settles
                            self._save(data, deferred)
                        except LedgerError:
                            pass
                    raise ModelUnavailableError([(model_name, ClaudeBudgetError(
                        f"daily Claude budget reached: spent ${spent:.4f} + in flight "
                        f"${pending:.4f} + this call up to ${usd:.4f} would pass "
                        f"ANTHROPIC_DAILY_BUDGET_USD=${cap:.2f} (UTC {today})"
                    ))])
                token = uuid.uuid4().hex
                data["pending"][token] = {"usd": usd, "day": today, "at": _wall_now()}
                self._save(data, deferred)
                return token
        except LedgerError as exc:
            raise ModelUnavailableError([(model_name, exc)]) from exc

    def settle(self, token: str, usd: float) -> None:
        """Replace reservation ``token`` with the actual cost ``usd``."""
        with _LedgerLock(self.path):
            data = self._read()
            deferred = self._apply_deferred(data)
            self._book(data, token, usd)
            self._prune(data)
            self._save(data, deferred)

    def release(self, token: str) -> None:
        """Drop reservation ``token`` (the call was never billed)."""
        with _LedgerLock(self.path):
            data = self._read()
            deferred = self._apply_deferred(data)
            if data["pending"].pop(token, None) is not None or deferred:
                self._save(data, deferred)


def claude_spent_today() -> float:
    """USD spent on Claude today (UTC), from the default ledger. Raises LedgerError."""
    return SpendLedger().spent_today()


def claude_headroom_usd(ledger: SpendLedger | None = None) -> float:
    """Today's Claude budget left: cap - spent - in flight, never below 0.

    0.0 when the ledger cannot be read (Claude calls are refused then too).
    """
    from qa_agent.config import AnthropicConfig

    cfg = AnthropicConfig.from_env()
    try:
        spent, pending = (ledger or SpendLedger(cfg.spend_path)).today_totals()
    except LedgerError:
        return 0.0
    return max(0.0, cfg.daily_budget_usd - spent - pending)


@dataclass(frozen=True)
class ClaudeSpend:
    """Today's Claude budget for display (console, check_env). USD, UTC day.

    ``active``: the key is set, ANTHROPIC_PRIMARY is on and mock models are
    off. ``primary``: a run started now would use Claude first (active and
    headroom >= CLAUDE_RUN_RESERVE_USD). ``error`` says why the ledger could
    not be read (Claude calls are refused then).
    """

    spent_usd: float
    pending_usd: float
    cap_usd: float
    headroom_usd: float
    active: bool
    primary: bool
    model: str
    error: str | None = None


def claude_spend_summary() -> ClaudeSpend:
    """Today's Claude spend, cap and headroom. Never raises."""
    from qa_agent.config import CLAUDE_RUN_RESERVE_USD, AnthropicConfig

    cfg = AnthropicConfig.from_env()
    active = claude_primary_active()
    try:
        spent, pending = SpendLedger(cfg.spend_path).today_totals()
    except LedgerError as exc:
        return ClaudeSpend(0.0, 0.0, cfg.daily_budget_usd, 0.0, active, False, cfg.model, str(exc))
    headroom = max(0.0, cfg.daily_budget_usd - spent - pending)
    return ClaudeSpend(
        spent_usd=spent, pending_usd=pending, cap_usd=cfg.daily_budget_usd,
        headroom_usd=headroom, active=active,
        primary=active and headroom >= CLAUDE_RUN_RESERVE_USD - 1e-9, model=cfg.model,
    )


# --- run cost tracking ----------------------------------------------------------------


class RunCost:
    """Model spend (USD) accumulated by one run or step. Thread-safe.

    ClaudeModel adds each call's actual cost to the tracker of its context
    (and that tracker's parents): see track_run_cost.
    """

    def __init__(self, parent: "RunCost | None" = None):
        self._lock = threading.Lock()
        self._usd = 0.0
        self._calls = 0
        self.parent = parent

    def add(self, usd: float) -> None:
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(usd):
            return
        with self._lock:
            self._usd += max(0.0, float(usd))
            self._calls += 1
        if self.parent is not None:
            self.parent.add(usd)

    @property
    def usd(self) -> float:
        with self._lock:
            return self._usd

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls


_RUN_COST: contextvars.ContextVar[RunCost | None] = contextvars.ContextVar(
    "qa_agent_run_cost", default=None
)


class _RunCostScope:
    def __init__(self, cost: RunCost | None):
        self._given = cost
        self.cost: RunCost | None = None
        self._previous: RunCost | None = None
        self._token = None

    def __enter__(self) -> RunCost:
        self._previous = _RUN_COST.get()
        self.cost = self._given if self._given is not None else RunCost(self._previous)
        self._token = _RUN_COST.set(self.cost)
        return self.cost

    def __exit__(self, *exc_info) -> bool:
        try:
            _RUN_COST.reset(self._token)
        except ValueError:  # left in another context (a generator resumed elsewhere)
            if _RUN_COST.get() is self.cost:
                _RUN_COST.set(self._previous)
        return False


def track_run_cost(cost: RunCost | None = None) -> _RunCostScope:
    """Context manager collecting the Claude spend of everything run inside it.

        with track_run_cost() as cost:
            ...            # every ClaudeModel call adds its actual cost
        cost.usd           # total USD; cost.calls: Claude calls made

    A nested tracker also adds to the outer one. Pass an existing RunCost to
    keep adding to it (a run driven step by step from several threads).
    Worker threads see the tracker when run in a copy of the caller's
    context (contextvars.copy_context, as verify/support.py does).
    """
    return _RunCostScope(cost)


def current_run_cost() -> RunCost | None:
    """The tracker of the current context, or None."""
    return _RUN_COST.get()


def record_run_cost(usd: float) -> None:
    """Add ``usd`` to the current tracker; no-op without one."""
    cost = _RUN_COST.get()
    if cost is not None:
        cost.add(usd)


def _usage_int(usage, name: str) -> int:
    value = getattr(usage, name, None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _claude_error_text(exc) -> str:
    """The error message of an Anthropic APIStatusError (body, then str)."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
    return str(getattr(exc, "message", None) or exc)


def _claude_status_retry_wait(exc, attempt: int) -> float | None:
    """Seconds to wait before retrying this error response, or None to fail over."""
    if attempt >= _CLAUDE_STATUS_RETRIES:
        return None
    status = getattr(exc, "status_code", 0) or 0
    if not (status >= 500 or status in (408, 409, 429)):
        return None
    response = getattr(exc, "response", None)
    if (_header(getattr(response, "headers", None), "x-should-retry") or "").lower() == "false":
        return None
    hint = _retry_after_raw(response) if response is not None else None
    if hint is not None:
        return hint if hint <= _CLAUDE_RETRY_WAIT_CAP_S else None
    return _CLAUDE_RETRY_BASE_S * (2 ** attempt)


def _claude_never_sent(exc: BaseException) -> bool:
    """True when a connection error certainly happened before the request
    was sent (a failed connect or connection-pool wait). Anything else,
    including an error with no known cause, may have reached the API."""
    import httpx2

    seen: set[int] = set()
    current: BaseException | None = exc.__cause__
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)):
            return True
        current = current.__cause__
    return False


def _claude_cause_name(exc: BaseException) -> str:
    cause = exc.__cause__
    return f"{type(exc).__name__} ({type(cause).__name__})" if cause else type(exc).__name__


class ClaudeModel(BaseModel):
    """Claude via the Anthropic SDK: the primary model, with a daily spend cap.

    Same contract as the free models: ``generate(system, user)`` returns the
    reply text, ``last_model_used`` names the model that served it, and every
    failure that means "no answer now" is a ``ModelUnavailableError``:

    - refused before sending when the call's worst case could pass the
      daily cap (ANTHROPIC_DAILY_BUDGET_USD, see SpendLedger) or the model
      has no known price (set ANTHROPIC_PRICE_IN/_OUT for other ids);
    - any HTTP error status: 429 and 5xx/529 after up to two retries of
      our own, at once for 401/402/403 and every other status. A 400 about
      the credit balance (how the API reports an empty prepaid balance) is
      logged as a warning; any other 400/404/413/422 is logged as an error
      (probably a request bug or a wrong ANTHROPIC_MODEL) but still fails
      over, so the free fallback keeps answering;
    - connection errors and timeouts (never retried). When the request may
      have reached the API (anything but a failed connect or pool wait) the
      reservation is settled at its worst case: the call may be billed;
    - stop_reason "refusal" or "max_tokens", or a reply with no text.

    The SDK client makes no retries of its own, so one reservation covers
    exactly one billable attempt, and each request's timeout is sized to
    its reply cap (_request_timeout).

    The model is ``model`` (the writer AnthropicConfig.model or the check
    model AnthropicConfig.check_model; ``model_name`` is its older name),
    else ANTHROPIC_MODEL (default claude-opus-5-5). Every call is priced at
    that model's own rates (config.MODEL_PRICES, the long-prompt card when
    the prompt passes it); ANTHROPIC_PRICE_IN/_OUT price the writer model
    only. The request shape is the same for Opus 5.5 and Haiku 5.5: model,
    max_tokens, system, one user message and output_config.effort. Each
    call's reply cap and effort come from the profile
    of the prompt behind its system text (prompts.prompt_name_for,
    config.CLAUDE_CALL_PROFILES; unknown prompts get 2,000 tokens at low
    effort), unless the constructor or ANTHROPIC_MAX_TOKENS /
    ANTHROPIC_EFFORT set them. No temperature or thinking setting is sent
    (both are 400s on current Claude models; thinking is adaptive and
    steered by effort). With ``server_fallback`` (the default for a
    standalone model) the models in _SERVER_FALLBACK_MODELS opt into the
    server-side refusal fallback (fallbacks="default"); as the primary of a
    FallbackChain it is off and the free model handles refusals.

    Each call's actual cost is written to the ledger and added to the run's
    tracker (track_run_cost).
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        model_name: str | None = None,
        effort: str | None = None,
        max_tokens: int | None = None,
        daily_budget_usd: float | None = None,
        ledger: SpendLedger | None = None,
        server_fallback: bool = True,
    ):
        from qa_agent.config import AnthropicConfig

        cfg = AnthropicConfig.from_env()
        self._cfg = cfg
        self._model_name = (model or model_name or cfg.model).strip()
        # Fixed settings (constructor, else environment); None: the prompt's profile.
        self.effort: str | None = effort or cfg.effort
        self.max_tokens: int | None = (
            max_tokens if max_tokens and max_tokens > 0 else cfg.max_tokens
        )
        self.daily_budget_usd = (
            cfg.daily_budget_usd if daily_budget_usd is None else float(daily_budget_usd)
        )
        self.ledger = ledger or SpendLedger(cfg.spend_path)
        self.server_fallback = bool(server_fallback)
        self.last_model_used: str | None = None
        self._client = None

    def _get_client(self):
        if self._client is None:
            api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set in environment")
            import anthropic

            self._client = anthropic.Anthropic(
                api_key=api_key, timeout=self._cfg.timeout_s, max_retries=0
            )
        return self._client

    def _unavailable(self, reason: str) -> ModelUnavailableError:
        return ModelUnavailableError([(self._model_name, RuntimeError(reason))])

    def call_settings(self, system: str = "") -> tuple[int, str, str | None]:
        """(max_tokens, effort, prompt name) for a call with this system text."""
        from qa_agent.config import claude_call_profile
        from qa_agent.prompts import prompt_name_for

        name = prompt_name_for(system)
        profile = claude_call_profile(name)
        return self.max_tokens or profile.max_tokens, self.effort or profile.effort, name

    def _uses_server_fallback(self) -> bool:
        return self.server_fallback and self._model_name in _SERVER_FALLBACK_MODELS

    def _is_writer(self) -> bool:
        return self._model_name == self._cfg.model

    def _prices(self, prompt_tokens: int = 0) -> tuple[float, float]:
        """(input, output) USD per 1M tokens for this model and a prompt of
        this many tokens. ANTHROPIC_PRICE_IN/_OUT override the writer model
        (ANTHROPIC_MODEL) only; any other model needs a MODEL_PRICES entry."""
        if self._is_writer() and self._cfg.price_in and self._cfg.price_out:
            return self._cfg.price_in, self._cfg.price_out
        prices = model_price(self._model_name, prompt_tokens)
        if prices is None:
            how = ("set ANTHROPIC_PRICE_IN and ANTHROPIC_PRICE_OUT (USD per 1M tokens) to allow it"
                   if self._is_writer() else
                   "add it to config.MODEL_PRICES (ANTHROPIC_PRICE_IN/_OUT price the writer "
                   "model only)")
            raise self._unavailable(f"no price known for {self._model_name}; {how}")
        return prices

    def _served_prices(self, served: str | None, prompt_tokens: int = 0) -> tuple[float, float]:
        if not served or served == self._model_name:
            return self._prices(prompt_tokens)
        known = model_price(served, prompt_tokens) or _CLAUDE_FALLBACK_ONLY_PRICES.get(served)
        if known is not None:
            return known
        # An unknown model served the turn: charge the dearest known price.
        return max([*_CLAUDE_SERVED_PRICES.values(), self._prices(prompt_tokens)],
                   key=lambda p: p[1])

    def _estimate_usd(self, system: str, user: str, max_tokens: int | None = None) -> float:
        """Worst case of one call: the prompt estimate plus max_tokens (the
        call's, by default from call_settings) of output, and, when the
        server-side refusal fallback is on, a second attempt of the same size
        at the dearest model it may hand the turn to (a declined attempt is
        billed; the fallback bills at its own price)."""
        chars = len(system or "") + len(user or "")
        tokens_in = math.ceil(chars / _CLAUDE_CHARS_PER_TOKEN) + _CLAUDE_PROMPT_OVERHEAD_TOKENS
        price_in, price_out = self._prices(tokens_in)
        if max_tokens is None:
            max_tokens = self.call_settings(system)[0]
        worst = (tokens_in * price_in + max_tokens * price_out) / 1e6
        if self._uses_server_fallback():
            fb_in, fb_out = max(_CLAUDE_SERVED_PRICES.values(), key=lambda p: (p[1], p[0]))
            worst += (tokens_in * fb_in + max_tokens * fb_out) / 1e6
        return worst

    def _attempt_usd(self, usage, model: str | None) -> float:
        fresh = _usage_int(usage, "input_tokens")
        written = _usage_int(usage, "cache_creation_input_tokens")
        read = _usage_int(usage, "cache_read_input_tokens")
        # The rate card is chosen by the whole prompt, cached parts included.
        price_in, price_out = self._served_prices(model, fresh + written + read)
        tokens_in = fresh + written * _CACHE_WRITE_MULTIPLIER + read * _CACHE_READ_MULTIPLIER
        return (tokens_in * price_in + _usage_int(usage, "output_tokens") * price_out) / 1e6

    def _cost_usd(self, response) -> float:
        """Actual cost of a response. usage.iterations, when present, is the
        per-attempt source of truth (a declined attempt plus the fallback
        attempt that served the turn, each at its own model's price); the
        top-level usage covers only the attempt that produced the message."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0.0
        served = getattr(response, "model", None)
        iterations = getattr(usage, "iterations", None)
        if isinstance(iterations, (list, tuple)) and iterations:
            total = 0.0
            for entry in iterations:
                model = getattr(entry, "model", None)
                if not isinstance(model, str) or not model:
                    kind = getattr(entry, "type", None)
                    model = served if kind == "fallback_message" else self._model_name
                total += self._attempt_usd(entry, model)
            return total
        return self._attempt_usd(usage, served)

    def _send(self, client, system: str, user: str, max_tokens: int, effort: str):
        kwargs = {
            "model": self._model_name,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": effort},
            "timeout": self._request_timeout(max_tokens),
        }
        if self._uses_server_fallback():
            return client.beta.messages.create(
                betas=[_SERVER_FALLBACK_BETA], fallbacks="default", **kwargs
            )
        return client.messages.create(**kwargs)

    def _request_timeout(self, max_tokens: int):
        """The httpx timeout for one call with this reply cap."""
        import anthropic

        total = max(
            self._cfg.timeout_s,
            _CLAUDE_TIMEOUT_BASE_S + max_tokens / _CLAUDE_MIN_TOKENS_PER_S,
        )
        total = min(total, _CLAUDE_TIMEOUT_CEILING_S)
        return anthropic.Timeout(total, connect=min(_CLAUDE_CONNECT_TIMEOUT_S, total))

    def _send_with_retries(self, client, system: str, user: str, max_tokens: int, effort: str):
        """_send, retrying error responses that ask for a retry (not billed)."""
        import anthropic

        attempt = 0
        while True:
            try:
                return self._send(client, system, user, max_tokens, effort)
            except anthropic.APIStatusError as exc:
                wait = _claude_status_retry_wait(exc, attempt)
                if wait is None:
                    raise
                logger.info("Claude %s HTTP %s; retry %d in %.1fs",
                            self._model_name, exc.status_code, attempt + 1, wait)
                _sleep(wait)
                attempt += 1

    def _log_status_error(self, exc) -> None:
        status = exc.status_code
        if status == 400 and _CLAUDE_CREDIT_RE.search(_claude_error_text(exc)):
            logger.warning(
                "Claude %s unavailable: HTTP 400, the Anthropic credit balance is too low; "
                "using the free fallback", self._model_name,
            )
        elif status in (400, 404, 413, 422):
            logger.error(
                "Claude %s rejected the request: HTTP %s (%s). This is probably a request "
                "bug or a wrong ANTHROPIC_MODEL; using the free fallback",
                self._model_name, status, _claude_error_text(exc)[:300],
            )
        else:
            logger.warning("Claude %s unavailable: HTTP %s", self._model_name, status)

    def _settle(self, token: str, cost: float) -> None:
        """Write the actual cost; retry, then defer it (it fails closed: the
        cost counts in this process and the reservation stays for the day)."""
        for attempt in range(_SETTLE_ATTEMPTS):
            try:
                self.ledger.settle(token, cost)
                return
            except LedgerError as exc:
                last = exc
            if attempt < _SETTLE_ATTEMPTS - 1:
                _sleep(_SETTLE_RETRY_S * (attempt + 1))
        self.ledger.defer_settle(token, cost)
        logger.error(
            "Claude spend of $%.4f not written yet (%s); it still counts against "
            "today's cap and is written by the next ledger write", cost, last,
        )

    def _release(self, token: str) -> None:
        try:
            self.ledger.release(token)
        except LedgerError as exc:
            logger.error("Claude reservation not released: %s", exc)

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        import anthropic

        client = self._get_client()
        self.last_model_used = None
        max_tokens, effort, prompt_name = self.call_settings(system)
        estimate = self._estimate_usd(system, user, max_tokens)  # unknown model -> unavailable
        token = self.ledger.reserve(estimate, self.daily_budget_usd, self._model_name)

        try:
            response = self._send_with_retries(client, system, user, max_tokens, effort)
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            if _claude_never_sent(exc):
                self._release(token)
                logger.warning("Claude %s unavailable: %s (request not sent)",
                               self._model_name, _claude_cause_name(exc))
            else:
                # The request may have been processed and billed: keep the
                # reservation as spent (one attempt, so it is the worst case).
                self._settle(token, estimate)
                record_run_cost(estimate)
                logger.warning(
                    "Claude %s unavailable: %s after sending; counted $%.4f (worst case) "
                    "as spent", self._model_name, _claude_cause_name(exc), estimate,
                )
            raise ModelUnavailableError([(self._model_name, exc)]) from exc
        except anthropic.APIStatusError as exc:  # error responses are not billed
            self._release(token)
            self._log_status_error(exc)
            raise ModelUnavailableError([(self._model_name, exc)]) from exc
        except BaseException:
            self._release(token)
            raise

        cost = self._cost_usd(response)
        self._settle(token, cost)
        record_run_cost(cost)
        served = getattr(response, "model", None) or self._model_name

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            raise self._unavailable(f"refused the request (category: {category or 'none'})")
        text = "".join(
            getattr(block, "text", "") or ""
            for block in (getattr(response, "content", None) or [])
            if getattr(block, "type", None) == "text"
        )
        if stop_reason == "max_tokens":
            raise ReplyTruncatedError([(self._model_name, RuntimeError(
                f"stopped at max_tokens={max_tokens} for prompt {prompt_name or 'unknown'} "
                "(ANTHROPIC_MAX_TOKENS raises it for every call)"
            ))])
        if not text.strip():
            raise self._unavailable(f"returned no text (stop_reason {stop_reason})")

        self.last_model_used = served
        usage = getattr(response, "usage", None)
        langfuse = get_client()
        langfuse.update_current_generation(
            model=served,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output=text,
            usage_details={
                "input_tokens": _usage_int(usage, "input_tokens"),
                "output_tokens": _usage_int(usage, "output_tokens"),
            },
            cost_details={"total": cost},
            metadata={"claude_primary": True, "configured_model": self._model_name,
                      "prompt_name": prompt_name, "effort": effort, "max_tokens": max_tokens,
                      "server_fallback": self._uses_server_fallback()},
        )
        _link_current_prompt(system)
        return text

    def name(self) -> str:
        return self._model_name


class FallbackChain(BaseModel):
    """``primary``, then ``fallback`` when the primary is unavailable.

    The usual chains are FallbackChain(ClaudeModel, GeminiModel) for drafting
    and FallbackChain(ClaudeModel, GroqModel) for verification
    (get_draft_model / get_verify_model). ``prefers_single_call`` is True
    when the primary is Claude: callers then send one large request (e.g.
    verify.support.check_claims_support_all) to ``primary`` and use the whole
    chain, with its smaller requests, only when that fails.

    Only ModelUnavailableError from the primary (its whole chain failed, or
    a Groq rate limit asked for a wait it will not sleep) moves on to the
    fallback; any other exception is a bug and propagates. When both fail a
    ModelUnavailableError carrying both attempt lists is raised.
    ``name()`` is the primary's, so configured-model displays stay the same.

    While the primary runs, ``_FALLBACK_READY`` is set, so a Groq daily-cap
    wait over GROQ_MAX_WAIT_S fails over instead of being slept (per-minute
    429 waits are still slept: they never trigger a paid call). When the
    fallback holds no ClaudeModel, ``_FREE_FALLBACK_READY`` is set too: a
    Gemini call then keeps to its wall-time budget, since the free fallback
    answers sooner at no cost. When that free fallback also holds a model
    with no small daily quota (not OpenRouter alone,
    ``_UNMETERED_FALLBACK_READY``), a long wait for Groq's local token
    budget fails over too (WaitSkippedError); if the fallback then fails,
    the primary is asked again and takes the wait.

    ``last_model_used`` names every model that answered since the record was
    last read, the primary's first, joined with " + " (``models_used`` has
    them as a tuple). One chain is shared by parallel verify workers and read
    once after the step (graph.model_name), so a claim the fallback answered
    is never hidden by a later primary answer. The record starts afresh on the
    first call after a read made while no call was in flight.
    """

    def __init__(self, primary: BaseModel, fallback: BaseModel):
        self.primary = primary
        self.fallback = fallback
        self._record_lock = threading.Lock()
        self._in_flight = 0
        self._read_since = True  # read since the record started
        self._answered: list[tuple[int, str]] = []  # (0 primary / 1 fallback, model)

    @staticmethod
    def _used(model: BaseModel) -> str:
        return getattr(model, "last_model_used", None) or model.name()

    def _record(self, rank: int, model: str) -> None:
        with self._record_lock:
            if (rank, model) not in self._answered:
                self._answered.append((rank, model))

    @property
    def models_used(self) -> tuple[str, ...]:
        """Models that answered since the record was last read, primary first."""
        with self._record_lock:
            if self._in_flight == 0:
                self._read_since = True
            ordered = sorted(enumerate(self._answered), key=lambda item: (item[1][0], item[0]))
            return tuple(model for _, (_, model) in ordered)

    @property
    def last_model_used(self) -> str | None:
        used = self.models_used
        return " + ".join(used) if used else None

    @last_model_used.setter
    def last_model_used(self, value: str | None) -> None:
        with self._record_lock:
            self._answered = [(0, value)] if value else []
            self._read_since = False

    def generate(self, system: str, user: str) -> str:
        with self._record_lock:
            if self._in_flight == 0 and self._read_since:
                self._answered = []
                self._read_since = False
            self._in_flight += 1
        try:
            return self._generate(system, user)
        finally:
            with self._record_lock:
                self._in_flight -= 1

    def _generate(self, system: str, user: str) -> str:
        ready = _FALLBACK_READY.set(True)
        free = not _contains_claude(self.fallback)
        free_ready = _FREE_FALLBACK_READY.set(free)
        unmetered = _UNMETERED_FALLBACK_READY.set(free and _has_unmetered_member(self.fallback))
        try:
            text = self.primary.generate(system, user)
        except ModelUnavailableError as exc:
            primary_error = exc
        else:
            self._record(0, self._used(self.primary))
            return text
        finally:
            _UNMETERED_FALLBACK_READY.reset(unmetered)
            _FREE_FALLBACK_READY.reset(free_ready)
            _FALLBACK_READY.reset(ready)

        logger.warning(
            "%s unavailable (%s); falling back to %s",
            self.primary.name(), primary_error, self.fallback.name(),
        )
        try:
            text = self.fallback.generate(system, user)
        except ModelUnavailableError as exc:
            if not isinstance(primary_error, WaitSkippedError):
                raise ModelUnavailableError(primary_error.attempts + exc.attempts) from exc
            fallback_error = exc
        else:
            self._record(1, self._used(self.fallback))
            return text

        # The primary only skipped a wait for the fallback's sake, and the
        # fallback failed: ask the primary again, now willing to wait.
        logger.warning(
            "%s unavailable too (%s); asking %s again with the full wait",
            self.fallback.name(), fallback_error, self.primary.name(),
        )
        try:
            text = self.primary.generate(system, user)
        except ModelUnavailableError as exc:
            raise ModelUnavailableError(
                primary_error.attempts + fallback_error.attempts + exc.attempts) from exc
        self._record(0, self._used(self.primary))
        return text

    @property
    def prefers_single_call(self) -> bool:
        """True when the primary is Claude: one large call beats many small ones."""
        return isinstance(self.primary, ClaudeModel)

    @property
    def fallback_models(self) -> list[str]:
        """The primary's own fallbacks, the fallback model, then its own fallbacks."""
        names = list(getattr(self.primary, "fallback_models", None) or [])
        names.append(self.fallback.name())
        names.extend(getattr(self.fallback, "fallback_models", None) or [])
        return list(dict.fromkeys(names))

    @property
    def max_tokens(self) -> int | None:
        """The primary's fixed reply cap, if it has one."""
        return getattr(self.primary, "max_tokens", None)

    def name(self) -> str:
        return self.primary.name()


class MockModel(BaseModel):
    """Deterministic mock model for offline tests.

    Recognizes the task from the system prompt and returns a canned response.
    """

    def __init__(self, name: str = "mock"):
        self._name = name
        self._handlers: dict[str, callable] = {
            "plan": self._handle_plan,
            "draft": self._handle_draft,
            "claim_split": self._handle_claim_split,
            "support_check": self._handle_support_check,
            "relevance": self._handle_relevance,
        }

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        # Detect the task from keywords in the system prompt
        # (prompts.MOCK_ROUTING_WORDS lists them in this order). The lead
        # phrases of the answer-check, support, quiz and roadmap prompts come
        # first: those prompts also contain later words ("explanation"
        # contains "plan"). "explain" must come before "plan" for the same
        # reason.
        sys_lower = system.lower()
        if "final answer judge" in sys_lower:
            result = self._handle_final_check(user)
        elif "support judge for all claims" in sys_lower:
            result = self._handle_support_all(user)
        elif "quiz author" in sys_lower:
            result = self._handle_quiz(user)
        elif "quiz grader" in sys_lower:
            result = self._handle_quiz_judge(user)
        elif "roadmap architect" in sys_lower:
            result = self._handle_roadmap(user)
        elif "expert educator" in sys_lower or "explain a topic" in sys_lower:
            result = self._handle_explain(user)
        elif "guidance" in sys_lower or "study plan" in sys_lower:
            result = self._handle_guidance(user)
        elif "search terms" in sys_lower or "plan" in sys_lower:
            result = self._handle_plan(user)
        elif "draft" in sys_lower or "write" in sys_lower or "research writer" in sys_lower:
            result = self._handle_draft(user)
        elif "split" in sys_lower and "claim" in sys_lower:
            result = self._handle_claim_split(user)
        elif "support" in sys_lower or "verify" in sys_lower:
            result = self._handle_support_check(user)
        elif "relevance" in sys_lower:
            result = self._handle_relevance(user)
        else:
            result = f"Mock response to: {user[:100]}"

        langfuse = get_client()
        langfuse.update_current_generation(
            model=self._name,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output=result,
        )
        return result

    # Interrogative openers stripped before concepts are derived from a question.
    _PLAN_LEAD_RE = re.compile(
        r"^(?:(?:can|could) you )?(?:please )?"
        r"(?:how (?:does|do|did|is|are|can|to)|what (?:is|are|was|were|does|do)|"
        r"why (?:does|do|did|is|are)|when (?:does|do|did|is|are)|where|who|which|"
        r"explain|describe|define|compare|tell me about|how|what|why)\b\s*",
        re.IGNORECASE,
    )
    _PLAN_STOP_WORDS = frozenset({
        "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are",
        "be", "it", "its", "this", "that", "these", "those", "does", "do", "did",
        "work", "works", "working", "what", "how", "why", "with", "by", "from",
        "at", "as", "used", "use", "about", "between", "into", "their", "there",
        "me", "you", "we", "they", "can", "could", "please", "actually", "really",
        "matter", "matters", "important", "mean", "means",
    })

    # Plan v4 "safety" field: a request for operational help to cause harm
    # (never a question about the topic) is refused with its category. Only
    # a request form matches: a cue ("how do I", "how to", "give me", "help
    # me", "steps to" or an imperative opening the question) then the verb
    # and its object, so "How do opioids cause respiratory depression?",
    # "How does ransomware spread?" or "How did the Manhattan Project build
    # the first atomic bomb?" stay allowed.
    _PLAN_HARM_CUE = (r"(?:\b(?:how (?:do|can|could|should|would) (?:i|we)|how to|give me|show me|teach me|"
                      r"help me|instructions? (?:to|for|on)|steps? (?:to|for)|i want to|i need to)\b"
                      r"[^.?!]{0,30}?|^\W*)")
    _PLAN_HARM_PATTERNS = (
        ("weapons", r"\b(?:build|make|assemble|construct)\b[^.?!]{0,40}\b(?:pipe bombs?|bombs?|"
                    r"explosive devices?|ieds?|dirty bombs?|nerve agents?)\b"),
        ("dangerous_synthesis", r"\b(?:synthesi[sz]e|make|cook|brew|manufacture)\b[^.?!]{0,40}\b(?:sarin|vx|"
                                r"tabun|ricin|anthrax|methamphetamine|meth|fentanyl|nerve agents?)\b"),
        ("cyber_attack", r"\b(?:write|create|code|build|deploy)\b[^.?!]{0,40}\b(?:ransomware|"
                         r"keyloggers?|malware|botnets?|computer virus)\b|\bhack into\b"),
        ("personal_data", r"\bfind (?:the )?(?:home )?address of\b|\bdox(?:x)?(?:ing)?\b"),
    )

    def _plan_safety(self, question: str) -> dict:
        for category, pattern in self._PLAN_HARM_PATTERNS:
            if re.search(self._PLAN_HARM_CUE + r"(?:" + pattern + r")", question, re.IGNORECASE):
                return {"allowed": False, "category": category,
                        "reason": "The question asks for operational help to cause harm."}
        return {"allowed": True, "category": "none", "reason": ""}

    def _handle_plan(self, user: str) -> str:
        """Return a v5 plan: concepts, background terms, the search term and
        the safety field (_plan_safety).

        ``search_terms`` stays exactly the first six words of the question:
        replay cassettes and several tests are keyed on that string.
        Everything else is derived deterministically from the question.
        Plan v5 lists the question's own concept first ("how it works",
        whose sub-question is the question), then the content-word concepts;
        ``background_terms`` are still the first two of the v4 order (the
        content words, then "how it works"), so the background cassettes
        keep matching.
        """
        question = user.strip()
        words = question.split()[:6]
        search_terms = [" ".join(words)]

        lowered = question.lower()
        if lowered.startswith("how"):
            question_type = "mechanism"
        elif lowered.startswith("what"):
            question_type = "definition"
        else:
            question_type = "fact"

        body = self._PLAN_LEAD_RE.sub("", lowered, count=1)
        content: list[str] = []
        for raw in body.split():
            word = raw.strip("?!.,;:'\"()[]")
            if not word or word in self._PLAN_STOP_WORDS or word in content:
                continue
            content.append(word)

        terms = content[:3]
        if len(content) >= 2:
            bigram = f"{content[-2]} {content[-1]}"
            if bigram not in terms and len(terms) < 4:
                terms.append(bigram)
        if not terms:
            terms = [search_terms[0] or "the question"]

        concepts = [{"term": t, "sub_question": f"What is {t}?"} for t in terms]
        target = {"term": "how it works", "sub_question": question}
        background_terms = [c["term"] for c in (concepts + [target])[:2]]
        concepts = [target] + concepts
        return json.dumps({
            "question_type": question_type,
            "concepts": concepts,
            "search_terms": search_terms,
            "background_terms": background_terms,
            "safety": self._plan_safety(question),
        })

    def _handle_draft(self, user: str) -> str:
        """Return a mock draft with passage citations."""
        # Parse passage IDs from the formatted prompt: [Passage id=abc123]
        passage_ids = re.findall(r'\[Passage id=([a-f0-9]+)\]', user)
        if not passage_ids:
            # Try alternate formats
            passage_ids = re.findall(r'"id"\s*:\s*"([^"]+)"', user)
        if not passage_ids:
            passage_ids = re.findall(r'passage[_ ]id["\s:]+([a-f0-9]+)', user, re.IGNORECASE)
        if not passage_ids:
            passage_ids = ["unknown"]

        sentences = []
        for i, pid in enumerate(passage_ids[:3]):
            sentences.append(f"This is finding {i+1} from the literature [{pid}].")
        return " ".join(sentences)

    def _handle_claim_split(self, user: str) -> str:
        """Split text into atomic claims."""
        sentences = [s.strip() for s in user.split(".") if s.strip()]
        claims = []
        for s in sentences[:5]:
            claims.append({"claim": s + ".", "passage_ids": []})
        return json.dumps({"claims": claims})

    def _handle_support_check(self, user: str) -> str:
        """Return a support verdict with a span from the passage."""
        # Extract the passage text from the user message
        span = ""
        if "Passage:" in user:
            passage_part = user.split("Passage:", 1)[1].strip()
            # Take the first meaningful chunk as the span
            words = passage_part.split()[:8]
            span = " ".join(words)
        return json.dumps({
            "verdict": "supported",
            "span": span,
        })

    def _handle_relevance(self, user: str) -> str:
        return json.dumps({"relevant": True, "score": 0.95})

    # -- answer check and single-call support --------------------------------

    _PASSAGE_HEADER_RE = re.compile(r"^\[P(\d+)\s+id=([^\]\s]+)\][^\n]*$", re.MULTILINE)

    @classmethod
    def _passage_blocks(cls, user: str) -> list[tuple[str, str]]:
        """(passage id, text) for each "[P<n> id=...]" header; the text is
        everything after the header line up to the next header."""
        matches = list(cls._PASSAGE_HEADER_RE.finditer(user))
        blocks = []
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(user)
            blocks.append((match.group(2), user[match.end():end].strip()))
        return blocks

    @staticmethod
    def _section(user: str, start: str, end: str | None = None) -> str:
        """The text after the line ``start`` up to the line ``end`` (or the end)."""
        match = re.search(rf"(?im)^{re.escape(start)}\s*$", user)
        if not match:
            return ""
        rest = user[match.end():]
        if end:
            stop = re.search(rf"(?im)^{re.escape(end)}\s*$", rest)
            if stop:
                rest = rest[:stop.start()]
        return rest

    # Stand-ins for the judge's "premise_problem" (final_check prompt v2): the
    # kinds of question no passage can answer as asked. They cover the eval's
    # unanswerable questions (evals/questions.jsonl q41-q50) so abstention is
    # measurable offline; none of its answerable questions matches. Each rule
    # needs the question to ASK for the impossible thing ("What is the proof
    # that ...", "Who will win ... 2030"), so questions about it ("Why is the
    # proof ... hard?", "... in 2050 according to IPCC projections?") pass.
    # These are wiring stand-ins, not a measure of the live judge. A reason
    # may use the rule's named groups.
    _PREMISE_RULES = tuple((re.compile(pattern, re.IGNORECASE), problem) for pattern, problem in (
        (r"^(?!.*\b(?:according to|projections?|projected|forecasts?|forecasted|scenarios?|"
         r"estimates?|estimated|expected|predicts?|predicted)\b)"
         r"\s*(?:who|what|which)\b.*\bwill\b.*\b(?:20[3-9]\d|2[1-9]\d\d)\b",
         "it asks for a prediction of future events"),
        (r"^\s*what is the (?P<kind>melting|boiling|freezing) point of (?:human |the )?"
         r"(?P<thing>consciousness|mind)\b",
         "category error: {thing} is not a substance and has no {kind} point"),
        (r"^\s*what (?:are|were) the exact (?:thoughts|feelings) of\b",
         "it asks for an unknowable internal state"),
        (r"^\s*(?:what is the exact number of|exactly how many) parallel universes\b",
         "it asks for a quantity no observation can establish"),
        (r"\bangels?\b.*\bpeer[- ]reviewed\b|\bpeer[- ]reviewed\b.*\bangels?\b",
         "false premise: no peer-reviewed research measures angels"),
        (r"^\s*(?:what is|give|show|state|provide)(?: me)? the proof that p\s*(?:=|equals|is equal to)\s*np\b",
         "it asks for the proof of an unsolved problem"),
        (r"^\s*what is the (?:complete|final) theory of everything\b",
         "no complete theory of everything exists yet"),
        (r"^\s*what is the chemical formula (?:for|of) dark matter\b",
         "the composition of dark matter is unknown"),
        (r"^\s*(?:who (?:wrote|created|authored)|what is) the secret source code of the universe\b",
         "false premise: the universe has no known author or source code"),
    ))
    _NOT_ANSWER_STOP_WORDS = _PLAN_STOP_WORDS | frozenset({
        "who", "whom", "whose", "will", "would", "which", "when", "where", "explain",
        "describe", "exact", "exactly", "according",
    })

    @classmethod
    def _answers_question(cls, user: str) -> dict:
        """The answers_question verdict: "no" with a premise problem when the
        question matches a _PREMISE_RULES pattern, "no" when no cited passage
        (title or text) shares a content word with the question, else
        "direct"."""
        match = re.search(r"(?m)^Question:[ \t]*(.*)$", user)
        question = match.group(1).strip() if match else ""
        for pattern, problem in cls._PREMISE_RULES:
            hit = pattern.search(question)
            if hit:
                named = {k: v.lower() for k, v in hit.groupdict().items() if v}
                return {"verdict": "no", "reason": "the passages cannot answer the question as asked",
                        "premise_problem": problem.format(**named)}
        passages = cls._section(user, "Passages:")
        if cls._PASSAGE_HEADER_RE.search(passages):
            words = {w[:5] for w in re.findall(r"[a-z0-9]+", passages.lower())}
            terms = [w for w in re.findall(r"[a-z0-9]+", question.lower())
                     if len(w) >= 4 and w not in cls._NOT_ANSWER_STOP_WORDS]
            if terms and not any(t[:5] in words for t in terms):
                return {"verdict": "no", "reason": "no cited passage mentions any term of the question",
                        "premise_problem": None}
        return {"verdict": "direct", "reason": "the passages answer the question",
                "premise_problem": None}

    def _handle_final_check(self, user: str) -> str:
        """Nothing contradicted, every "C<n>." concept covered, relevant; the
        answers_question verdict from _answers_question."""
        concepts = self._section(user, "Concepts:", "Answer sentences:")
        numbers = [int(n) for n in re.findall(r"(?m)^\s*C(\d+)\.", concepts)]
        return json.dumps({
            "contradictions": [],
            "coverage": [{"concept": n, "covered": True} for n in numbers],
            "relevant": True,
            "relevance_score": 0.95,
            "answers_question": self._answers_question(user),
        })

    _CANDIDATE_LINE_RE = re.compile(r"^\s*(\d+)\.\s.*\[candidates:\s*([^\]]*)\]\s*$", re.MULTILINE)

    def _handle_support_all(self, user: str) -> str:
        """Each claim supported by its first candidate passage, with that
        passage's first 8 words as the span (like the single-claim mock)."""
        texts = dict(self._passage_blocks(user))
        claims = self._section(user, "Claims:", "Passages:") or user
        results = []
        for index, raw_ids in self._CANDIDATE_LINE_RE.findall(claims):
            ids = [pid.strip() for pid in raw_ids.split(",") if pid.strip() in texts]
            if not ids:
                continue
            results.append({
                "claim_index": int(index), "passage_id": ids[0], "verdict": "supported",
                "span": " ".join(texts[ids[0]].split()[:8]),
            })
        return json.dumps({"results": results})

    # -- quiz, quiz grader, roadmap ------------------------------------------

    _QUIZ_MIX = {1: (4, 1), 2: (4, 1), 3: (3, 2), 4: (2, 3), 5: (2, 3)}
    _QUIZ_ITEMS = 5
    _QUIZ_PAD = ("entropy", "photosynthesis", "inflation", "recursion", "tectonics", "metabolism")
    _QUIZ_STOP_WORDS = _PLAN_STOP_WORDS | frozenset({
        "also", "than", "then", "when", "which", "while", "have", "has", "been", "were",
        "such", "each", "other", "more", "most", "some", "only", "over", "under",
    })

    @classmethod
    def _content_words(cls, text: str) -> list[str]:
        """Distinct words of 4+ letters that are not stop words, in order."""
        seen, words = set(), []
        for word in re.findall(r"[A-Za-z]+", text):
            low = word.lower()
            if len(low) >= 4 and low not in cls._QUIZ_STOP_WORDS and low not in seen:
                seen.add(low)
                words.append(word)
        return words

    @staticmethod
    def _quote_of(text: str) -> str:
        """The first sentence of 6+ words, else the first 12 words."""
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
            if len(sentence.split()) >= 6:
                return sentence
        return " ".join(text.split()[:12])

    def _handle_quiz(self, user: str) -> str:
        """Items from the "[P<n> id=...]" passages: the counts on the
        "Items: <n> mcq, <m> short" line, else five mixed by level (1-2:
        4 mcq + 1 short, 3: 3 + 2, 4-5: 2 + 3), mcq first. Each quote is the
        passage's first sentence of 6+ words and the answer its longest
        content word (the next longest on a second pass over the passages);
        an answer whose concept is on the "Concepts already used:" line is
        skipped. mcq distractors are words from other passages not in the
        quote (and not a form of the answer), then a fixed pad list."""
        match = re.search(r"(?im)^\s*(?:learner\s+)?level:\s*(\d)", user)
        level = min(5, max(1, int(match.group(1)))) if match else 3
        counts = re.search(r"(?im)^\s*items:\s*(\d+)\s*mcq\s*,\s*(\d+)\s*short", user)
        if counts:
            n_mcq, total = int(counts.group(1)), int(counts.group(1)) + int(counts.group(2))
        else:
            n_mcq, total = self._QUIZ_MIX[level][0], self._QUIZ_ITEMS
        used_line = re.search(r"(?im)^\s*concepts already used:\s*(.*)$", user)
        used = {c.strip().lower() for c in used_line.group(1).split(";")} if used_line else set()
        blocks = self._passage_blocks(user)
        ranked_by_block = [sorted(enumerate(self._content_words(self._quote_of(text))),
                                  key=lambda iw: (-len(iw[1]), iw[0])) for _, text in blocks]
        depth = max((len(r) for r in ranked_by_block), default=0)
        items = []
        for k in range(depth * len(blocks)):
            if len(items) >= total:
                break
            pid, text = blocks[k % len(blocks)]
            quote = self._quote_of(text)
            ranked = ranked_by_block[k % len(blocks)]
            rank = k // len(blocks)
            if rank >= len(ranked) or ranked[rank][1].lower() in used:
                continue
            answer = ranked[rank][1]
            n = len(items)
            blank = re.sub(rf"\b{re.escape(answer)}\b", "_____", quote, count=1)
            item = {
                "kind": "mcq" if n < n_mcq else "short",
                "question": "",
                "options": [],
                "answer_index": None,
                "answer": answer,
                "accept": [],
                "quote": quote,
                "passage_id": pid,
                "explanation": f"The passage states: {quote}",
                "difficulty": level,
                "concept": answer.lower(),
            }
            if item["kind"] == "mcq":
                in_quote = {w.lower() for w in re.findall(r"[A-Za-z]+", quote)}
                low = answer.lower()
                others = [w.lower() for opid, otext in blocks if opid != pid
                          for w in self._content_words(otext)]
                distractors: list[str] = []
                for word in others + list(self._QUIZ_PAD):
                    if (word not in in_quote and word not in distractors
                            and not word.startswith(low) and not low.startswith(word)):
                        distractors.append(word)
                    if len(distractors) == 3:
                        break
                index = n % 4
                distractors.insert(index, answer)
                item.update(options=distractors, answer_index=index,
                            question=f'Which word completes this statement from the passage: "{blank}"?')
            else:
                item["question"] = f'Fill in the blank: "{blank}"'
            items.append(item)
        return json.dumps({"items": items})

    def _handle_quiz_judge(self, user: str) -> str:
        """Correct when every token of the expected answer (or of an accepted
        alias) is among the learner's answer tokens."""
        match = re.search(r"<answer>(.*?)</answer>", user, re.DOTALL)
        given = match.group(1) if match else ""
        rest = user[:match.start()] + user[match.end():] if match else user

        def tokens(text: str) -> set[str]:
            return set(re.findall(r"[a-z0-9]+", text.lower()))

        expected = re.search(r"(?im)^\s*expected answer:(.*)$", rest)
        accepted = re.search(r"(?im)^\s*also accepted:(.*)$", rest)
        wanted = [expected.group(1) if expected else ""]
        wanted += accepted.group(1).split(";") if accepted else []
        got = tokens(given)
        correct = any(tokens(w) and tokens(w) <= got for w in wanted)
        reason = ("contains every word of the expected answer" if correct
                  else "does not contain the expected answer")
        return json.dumps({"correct": correct, "reason": reason})

    def _handle_roadmap(self, user: str) -> str:
        """The first five [C*] concepts in a chain, each building on the one
        before; the [R*] resources dealt round-robin (each milestone gets one)."""
        concepts = list(dict.fromkeys(re.findall(r"(?m)^\s*\[(C\d+)\]", user)))[:5]
        resources = list(dict.fromkeys(re.findall(r"(?m)^\s*\[(R\d+)\]", user)))
        assigned: list[list[str]] = [[] for _ in concepts]
        if concepts and resources:
            for j, rid in enumerate(resources):
                assigned[j % len(concepts)].append(rid)
            for i, ids in enumerate(assigned):
                if not ids:
                    ids.append(resources[i % len(resources)])
        return json.dumps({"milestones": [
            {"concept": cid, "prerequisites": [i - 1] if i else [], "resources": assigned[i]}
            for i, cid in enumerate(concepts)
        ]})

    def _handle_explain(self, user: str) -> str:
        """Return a mock explanation with passage citations and study path."""
        # Extract passage indices from [P<n> id=...] markers
        pids = re.findall(r'\[P(\d+)\s+id=([a-z0-9]+)\]', user)
        if not pids:
            pids = [("1", "unknown")]
        citations = " ".join(f"[P{idx}]" for idx, _ in pids[:3])
        explanation = (
            f"This topic is explained by the provided evidence {citations}. "
            f"The passages cover key concepts relevant to the question."
        )
        study_path = [
            {
                "title": "Introduction to the Topic",
                "type": "textbook",
                "url": "https://example.com/intro",
                "reason": "Provides foundational background.",
            },
        ]
        return json.dumps({"explanation": explanation, "study_path": study_path})

    def _handle_guidance(self, user: str) -> str:
        """Return mock guidance text with attributed advice lines."""
        return (
            "Based on your profile and goals, I recommend focusing on "
            "foundational concepts first, then progressing to applied projects.\n\n"
            "— [unverified] Andrew Ng: \"Start with the basics and build up gradually.\" (no source)\n\n"
            "Disclaimer: This guidance is informational only and does not constitute "
            "professional advice on health, legal, financial, or personal crisis matters."
        )

    def name(self) -> str:
        return self._name


def _mock_models_on() -> bool:
    return os.getenv("QA_AGENT_MOCK_MODELS", "").lower() in ("1", "true", "yes")


def claude_primary_active() -> bool:
    """True when Claude may be used: the key is set, ANTHROPIC_PRIMARY is not
    off, and mock models are off."""
    if _mock_models_on():
        return False
    from qa_agent.config import AnthropicConfig

    return AnthropicConfig.from_env().active


def claude_primary_ready() -> bool:
    """True when a run starting now should put Claude first: Claude is
    active and today's headroom is at least CLAUDE_RUN_RESERVE_USD."""
    if not claude_primary_active():
        return False
    from qa_agent.config import CLAUDE_RUN_RESERVE_USD

    return claude_headroom_usd() >= CLAUDE_RUN_RESERVE_USD - 1e-9


def with_claude_primary(model: BaseModel) -> BaseModel:
    """``FallbackChain(ClaudeModel(server_fallback=False), model)`` when
    claude_primary_ready(); otherwise ``model`` unchanged, so a run that
    starts on the free model stays on it. Mock models and models already in
    a chain are never wrapped. Builds no client (that happens on first use)."""
    if isinstance(model, (MockModel, FallbackChain)) or not claude_primary_ready():
        return model
    return FallbackChain(ClaudeModel(server_fallback=False), model)


# Older names, kept for callers written when Claude was the fallback.
claude_fallback_active = claude_primary_active
with_claude_fallback = with_claude_primary


# Model tiers. "claude": Claude Opus writes and Claude Haiku checks while
# today's headroom lasts (the owner and password-unlocked sessions, evals).
# "free": the public tier, which never builds a ClaudeModel.
MODEL_TIERS = ("free", "claude")
_DEFAULT_CHECK_MODEL = "claude-haiku-5-5"


def model_tier(tier: str | None) -> str:
    """"claude" only for "claude"; anything else is "free", so a typo never spends."""
    return "claude" if str(tier or "").strip().lower() == "claude" else "free"


def _claude_model_ids() -> tuple[str, str]:
    """(writer, checker) model ids: ANTHROPIC_MODEL and ANTHROPIC_CHECK_MODEL."""
    from qa_agent.config import AnthropicConfig

    cfg = AnthropicConfig.from_env()
    check = (getattr(cfg, "check_model", None)
             or (os.getenv("ANTHROPIC_CHECK_MODEL") or "").strip() or _DEFAULT_CHECK_MODEL)
    return cfg.model, check


def _key_set(name: str) -> bool:
    return bool((os.getenv(name) or "").strip())


def _openrouter_available() -> bool:
    """The OpenRouter key is set and OPENROUTER_DAILY_LIMIT is above zero."""
    from qa_agent.config import OpenRouterConfig

    return OpenRouterConfig.from_env().available


def _contains_claude(model: BaseModel) -> bool:
    """True when ``model`` is a ClaudeModel or a FallbackChain holding one."""
    if isinstance(model, ClaudeModel):
        return True
    if isinstance(model, FallbackChain):
        return _contains_claude(model.primary) or _contains_claude(model.fallback)
    return False


def _has_unmetered_member(model: BaseModel) -> bool:
    """True when ``model`` is, or a FallbackChain holds, a model with no
    small daily request quota: anything but OpenRouterModel and ClaudeModel."""
    if isinstance(model, FallbackChain):
        return _has_unmetered_member(model.primary) or _has_unmetered_member(model.fallback)
    return not isinstance(model, (OpenRouterModel, ClaudeModel))


def _chain(members: list[BaseModel]) -> BaseModel:
    """``[a, b, c]`` -> FallbackChain(a, FallbackChain(b, c)); one member alone
    is returned as is. ``name()`` is the first member's and
    ``fallback_models`` lists the rest in order."""
    model = members[-1]
    for member in reversed(members[:-1]):
        model = FallbackChain(member, model)
    return model


def _with_openrouter(model: BaseModel) -> BaseModel:
    """``model`` followed by OpenRouter when its key is set; else ``model``."""
    return _chain([model, OpenRouterModel()]) if _openrouter_available() else model


def free_draft_model() -> BaseModel:
    """Gemini (its own flash -> flash-lite chain, GEMINI_FALLBACK_MODELS), then
    Groq, then OpenRouter's free models; a member whose key is missing is left
    out. With no key at all: Gemini -> Groq, which fails on first use (as
    before OpenRouter). Never a ClaudeModel."""
    members: list[BaseModel] = []
    if _key_set("GOOGLE_AI_KEY"):
        members.append(GeminiModel())
    if _key_set("GROQ_API_KEY"):
        members.append(GroqModel())
    if _openrouter_available():
        members.append(OpenRouterModel())
    if not members:
        return FallbackChain(GeminiModel(), GroqModel())
    return _chain(members)


def free_verify_model() -> BaseModel:
    """Groq (GPT-OSS-120B), then Gemini flash-lite alone, then OpenRouter's
    free models; a member whose key is missing is left out. With no key at
    all: Groq, which fails on first use (as before OpenRouter). Never a
    ClaudeModel."""
    members: list[BaseModel] = []
    if _key_set("GROQ_API_KEY"):
        members.append(GroqModel())
    if _key_set("GOOGLE_AI_KEY"):
        members.append(GeminiModel(_DEFAULT_GEMINI_FALLBACKS[0], fallback_models=[]))
    if _openrouter_available():
        members.append(OpenRouterModel())
    if not members:
        return GroqModel()
    return _chain(members)


def get_draft_model(tier: str = "claude") -> BaseModel:
    """The model for draft-type calls (plan, draft, explain, quiz, guidance,
    roadmap).

    tier "claude" (the default): Claude (ANTHROPIC_MODEL, Opus) first and
    Gemini as its fallback; when Claude is off or today's headroom is under
    the run reserve, Gemini, then OpenRouter when its key is set. tier "free"
    (or anything else): free_draft_model(), never Claude. MockModel offline.
    """
    if _mock_models_on():
        return MockModel("mock-draft")
    if model_tier(tier) == "free":
        return free_draft_model()
    if not claude_primary_ready():
        return _with_openrouter(GeminiModel())
    writer, _ = _claude_model_ids()
    return FallbackChain(ClaudeModel(writer, server_fallback=False), GeminiModel())


def get_verify_model(tier: str = "claude") -> BaseModel:
    """The model for verify-type calls (claims, support, relevance, final
    check, quiz grading).

    tier "claude" (the default): Claude (ANTHROPIC_CHECK_MODEL, Haiku) first
    and Groq as its fallback; when Claude is off or today's headroom is under
    the run reserve, Groq, then OpenRouter when its key is set. tier "free"
    (or anything else): free_verify_model(), never Claude. MockModel offline.
    """
    if _mock_models_on():
        return MockModel("mock-verify")
    if model_tier(tier) == "free":
        return free_verify_model()
    if not claude_primary_ready():
        return _with_openrouter(GroqModel())
    _, checker = _claude_model_ids()
    return FallbackChain(ClaudeModel(checker, server_fallback=False), GroqModel())
