"""OpenRouterModel review fixes (Dec 8), offline with httpx.MockTransport.

- the daily free-model 429 is told apart by its X-RateLimit headers (in
  the response or in error.metadata.headers), not only by the message;
  an upstream 429 (error.metadata.provider_name) does not drain the
  account's per-minute bucket;
- a cut-off reply (finish_reason "length", or a <think> block with no
  closing tag) is not an answer: the next model is tried;
- a daily-limit 429 that arrives after UTC midnight fills the day the
  request was counted on, not the fresh day;
- last_model_used is per thread, so parallel callers of one shared
  instance each read the model that answered them;
- a key with a non-ASCII character is ModelUnavailableError, not a crash,
  and the key is never in the message.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from qa_agent import models as models_mod
from qa_agent.models import FallbackChain, MockModel, ModelUnavailableError, OpenRouterModel, OpenRouterUsage
from tests.unit.test_openrouter_model import M1, M2, Recorder, _err, _model, _ok, env  # noqa: F401

DAILY_BODY = {"error": {"code": 429, "message": "Rate limit exceeded",
                        "metadata": {"error_type": "rate_limit_exceeded"}}}


class HeaderRecorder(Recorder):
    """Recorder whose outcomes may carry response headers: (status, body, headers)."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        status, body, headers = outcome if len(outcome) == 3 else (*outcome, None)
        return httpx.Response(status, json=body, headers=headers or {})


def _bucket_drains(env) -> list:
    calls: list = []
    bucket = models_mod._openrouter_bucket()
    original = bucket.drain
    env.setattr(bucket, "drain", lambda *a, **k: (calls.append(1), original(*a, **k))[1])
    return calls


# --- the daily-limit 429 -------------------------------------------------------------------


def test_documented_daily_429_headers_stop_at_once_and_fill_the_counter(env):
    reset_ms = str(int((time.time() + 6 * 3600) * 1000))
    headers = {"X-RateLimit-Limit": "50", "X-RateLimit-Remaining": "0", "X-RateLimit-Reset": reset_ms}
    rec = HeaderRecorder([(429, DAILY_BODY, headers)])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.models == [M1], "every free model shares the daily limit"
    assert OpenRouterUsage().used_today() == 50


def test_daily_429_headers_inside_error_metadata_are_read(env):
    body = {"error": {"code": 429, "message": "Rate limit exceeded",
                      "metadata": {"headers": {"X-RateLimit-Limit": "1000", "X-RateLimit-Remaining": "0",
                                               "X-RateLimit-Reset": str(int((time.time() + 3600) * 1000))}}}}
    rec = HeaderRecorder([(429, body)])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.models == [M1]
    assert OpenRouterUsage().used_today() == 50


def test_minute_limit_429_drains_the_bucket_and_moves_on(env):
    drains = _bucket_drains(env)
    headers = {"X-RateLimit-Limit": "20", "X-RateLimit-Remaining": "0",
               "X-RateLimit-Reset": str(int((time.time() + 30) * 1000))}
    rec = HeaderRecorder([(429, DAILY_BODY, headers), (200, _ok("from two"))])
    assert _model(rec).generate("s", "u") == "from two"
    assert rec.models == [M1, M2]
    assert drains == [1]
    assert OpenRouterUsage().used_today() == 2


def test_upstream_429_moves_on_without_draining_the_bucket(env):
    drains = _bucket_drains(env)
    rec = HeaderRecorder([
        (429, _err(429, "vendor/one:free is temporarily rate-limited upstream", provider_name="Chutes")),
        (200, _ok("from two")),
    ])
    assert _model(rec).generate("s", "u") == "from two"
    assert drains == []


def test_message_naming_the_daily_limit_still_stops(env):
    rec = HeaderRecorder([(429, _err(429, "Rate limit exceeded: free-models-per-day"))])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.models == [M1] and OpenRouterUsage().used_today() == 50


# --- cut-off replies -----------------------------------------------------------------------


def _reply(text: str, finish: str) -> dict:
    body = _ok(text)
    body["choices"][0]["finish_reason"] = finish
    return body


def test_length_cut_reply_moves_to_the_next_model(env):
    rec = Recorder([(200, _reply('{"verdict": "suppo', "length")),
                    (200, _ok('{"verdict": "supported"}'))])
    model = _model(rec)
    assert model.generate("s", "u") == '{"verdict": "supported"}'
    assert rec.models == [M1, M2] and model.last_model_used == M2


def test_unclosed_think_block_moves_to_the_next_model(env):
    rec = Recorder([(200, _reply("<think>Let me consider the passage... the claim", "stop")),
                    (200, _ok('{"verdict": "supported"}'))])
    assert _model(rec).generate("s", "u") == '{"verdict": "supported"}'
    assert rec.models == [M1, M2]


def test_every_model_cut_off_is_model_unavailable(env):
    rec = Recorder([(200, _reply("partial", "length"))] * 3)
    with pytest.raises(ModelUnavailableError) as info:
        _model(rec).generate("s", "u")
    assert "length" in str(info.value)


# --- the day a daily-limit 429 fills ---------------------------------------------------------


def test_daily_429_after_midnight_fills_the_day_the_request_was_counted(env):
    day = {"d": "2026-12-08"}
    env.setattr(models_mod, "_utc_today", lambda: day["d"])

    def handler(request):
        day["d"] = "2026-12-09"  # the reply arrives after UTC midnight
        return httpx.Response(429, json=_err(429, "Rate limit exceeded: free-models-per-day"))

    with pytest.raises(ModelUnavailableError):
        OpenRouterModel(transport=httpx.MockTransport(handler)).generate("s", "u")
    days = json.loads(OpenRouterUsage().path.read_text())["days"]
    assert days["2026-12-08"] == 50
    assert days.get("2026-12-09", 0) == 0, "the fresh day stays open"


# --- last_model_used under parallel callers --------------------------------------------------


def test_last_model_used_is_per_thread(env):
    a_answered = threading.Event()
    b_started = threading.Event()

    def handler(request):
        model = json.loads(request.content)["model"]
        if threading.current_thread().name == "A":
            if model == M1:
                return httpx.Response(503, json=_err(503, "down"))
            return httpx.Response(200, json=_ok("from two"))
        b_started.set()
        a_answered.wait(5)
        return httpx.Response(200, json=_ok("from one"))

    shared = OpenRouterModel(transport=httpx.MockTransport(handler))
    seen: dict = {}

    def run_a():
        shared.generate("s", "u")
        # B enters generate (and would reset a shared attribute) before A reads it.
        threading.Thread(target=run_b, name="B").start()
        b_started.wait(5)
        seen["A"] = shared.last_model_used
        a_answered.set()

    def run_b():
        shared.generate("s", "u")
        seen["B"] = shared.last_model_used

    t = threading.Thread(target=run_a, name="A")
    t.start()
    t.join(10)
    for _ in range(200):
        if "B" in seen:
            break
        time.sleep(0.01)
    assert seen == {"A": M2, "B": M1}


def test_a_fallback_chain_records_the_model_that_answered(env):
    class Down(MockModel):
        def generate(self, system, user):
            raise ModelUnavailableError([("down", RuntimeError("x"))])

    rec = Recorder([(503, _err(503, "down")), (200, _ok("from two"))])
    chain = FallbackChain(Down(), _model(rec))
    assert chain.generate("s", "u") == "from two"
    assert chain.models_used == (M2,)


# --- a bad key ---------------------------------------------------------------------------------


def test_non_ascii_key_is_model_unavailable_without_the_key(env):
    bad = "sk-or-v1-placeholder’zz"
    env.setenv("OPENROUTER_API_KEY", bad)
    rec = Recorder([])
    with pytest.raises(ModelUnavailableError) as info:
        _model(rec).generate("s", "u")
    assert rec.requests == []
    assert "placeholder" not in str(info.value) and "invalid characters" in str(info.value)


def test_non_ascii_key_lets_a_fallback_chain_fail_cleanly(env):
    env.setenv("OPENROUTER_API_KEY", "sk-or-v1-placeholder’zz")

    class Down(MockModel):
        def generate(self, system, user):
            raise ModelUnavailableError([("down", RuntimeError("x"))])

    with pytest.raises(ModelUnavailableError):
        FallbackChain(Down(), _model(Recorder([]))).generate("s", "u")

