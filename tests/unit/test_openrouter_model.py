"""OpenRouterModel: free OpenRouter models, last link of the free chains.

Offline: every request goes to an httpx.MockTransport, the usage counter is a
temp file and qa_agent.models._sleep is a no-op.

Behaviour under test:
- request shape: POST /api/v1/chat/completions, Bearer key, generic
  HTTP-Referer / X-Title headers, system + user messages, no
  response_format unless json_mode;
- one attempt per model, in OPENROUTER_MODELS order; a 429, 5xx, 4xx other
  than 401/402, a 200 carrying an error, an empty reply or a transport error
  moves to the next model; 401 / 402 and the daily cap stop at once; when
  every model fails, ModelUnavailableError;
- a local daily counter (OPENROUTER_USAGE_PATH, UTC day) counts every
  request sent; at OPENROUTER_DAILY_LIMIT no request is sent;
- a 20 per minute request bucket.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path

import httpx
import pytest

from qa_agent import models as models_mod
from qa_agent.models import (
    ModelUnavailableError,
    OpenRouterModel,
    OpenRouterUsage,
)

# Safety net, set at collection: no OpenRouter usage count ever lands in data/.
os.environ["OPENROUTER_USAGE_PATH"] = str(
    Path(tempfile.gettempdir()) / f"qa_agent_test_openrouter_usage_{os.getpid()}.json"
)

SECRET = "sk-or-test-placeholder-0000000000"
M1, M2, M3 = "vendor/one:free", "vendor/two:free", "vendor/three:free"
DAY = "2026-12-08"


# --- fixtures and helpers ------------------------------------------------------------


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A fake key, three models, a temp counter, a fixed UTC day, no sleeping."""
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)
    monkeypatch.setenv("OPENROUTER_MODELS", f"{M1},{M2},{M3}")
    monkeypatch.setenv("OPENROUTER_USAGE_PATH", str(tmp_path / "openrouter_usage.json"))
    for name in ("OPENROUTER_DAILY_LIMIT", "OPENROUTER_RPM", "OPENROUTER_TIMEOUT_S",
                 "OPENROUTER_REASONING_EFFORT"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(models_mod, "_utc_today", lambda: DAY)
    sleeps: list[float] = []
    monkeypatch.setattr(models_mod, "_sleep", lambda s: sleeps.append(s))
    models_mod.reset_openrouter_bucket()
    yield monkeypatch
    models_mod.reset_openrouter_bucket()


def _usage_file(env_unused=None) -> Path:
    return Path(os.environ["OPENROUTER_USAGE_PATH"])


def _ok(text: str = "the answer", model: str | None = None) -> dict:
    body = {
        "id": "gen-1",
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }
    if model:
        body["model"] = model
    return body


class Recorder:
    """MockTransport handler: one scripted outcome per model, in call order."""

    def __init__(self, outcomes):
        # outcomes: list of (status, body) or an Exception, consumed per request
        self.outcomes = list(outcomes)
        self.requests: list[httpx.Request] = []

    @property
    def models(self) -> list[str]:
        return [json.loads(r.content)["model"] for r in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.outcomes:
            raise AssertionError("unexpected extra request")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        status, body = outcome
        if isinstance(body, (dict, list)):
            return httpx.Response(status, json=body)
        return httpx.Response(status, text=body)


def _model(rec: Recorder, **kwargs) -> OpenRouterModel:
    return OpenRouterModel(transport=httpx.MockTransport(rec), **kwargs)


def _err(code: int, message: str = "boom", **metadata) -> dict:
    body = {"error": {"code": code, "message": message}}
    if metadata:
        body["error"]["metadata"] = metadata
    return body


# --- request shape -----------------------------------------------------------------


def test_request_shape(env):
    rec = Recorder([(200, _ok("hello", model=M1))])
    model = _model(rec)
    assert model.generate("be brief", "say hello") == "hello"

    (req,) = rec.requests
    assert req.method == "POST"
    assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    assert req.headers["content-type"].startswith("application/json")
    # generic app identity, no personal data
    assert req.headers["x-title"] == "QA Agent"
    assert req.headers["http-referer"]
    body = json.loads(req.content)
    assert body["model"] == M1
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "say hello"},
    ]
    assert body["temperature"] == 0.0
    assert body.get("stream") in (None, False)
    assert "response_format" not in body
    assert "max_tokens" not in body
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    assert model.last_model_used == M1
    assert model.name() == M1
    assert model.fallback_models == [M2, M3]


def test_json_mode_and_reply_cap(env):
    rec = Recorder([(200, _ok('{"verdict": "supported"}'))])
    model = _model(rec, json_mode=True, max_tokens=300)
    assert model.generate("s", "u") == '{"verdict": "supported"}'
    body = json.loads(rec.requests[0].content)
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 300


def test_reasoning_effort_setting(env):
    env.setenv("OPENROUTER_REASONING_EFFORT", "off")
    rec = Recorder([(200, _ok())])
    _model(rec).generate("s", "u")
    assert "reasoning" not in json.loads(rec.requests[0].content)

    env.setenv("OPENROUTER_REASONING_EFFORT", "medium")
    rec = Recorder([(200, _ok())])
    _model(rec).generate("s", "u")
    assert json.loads(rec.requests[0].content)["reasoning"] == {"effort": "medium", "exclude": True}


def test_explicit_model_list_overrides_env(env):
    rec = Recorder([(200, _ok())])
    model = _model(rec, models=["x/y:free"])
    model.generate("s", "u")
    assert rec.models == ["x/y:free"] and model.fallback_models == []


def test_think_block_is_stripped_from_the_reply(env):
    rec = Recorder([(200, _ok('<think>let me see</think>\n{"verdict": "supported"}'))])
    assert _model(rec).generate("s", "u") == '{"verdict": "supported"}'


# --- model fallback order -------------------------------------------------------------


def test_429_moves_to_the_next_model(env):
    rec = Recorder([
        (429, _err(429, "vendor/one:free is temporarily rate-limited upstream")),
        (200, _ok("from two")),
    ])
    model = _model(rec)
    assert model.generate("s", "u") == "from two"
    assert rec.models == [M1, M2]
    assert model.last_model_used == M2


def test_5xx_and_provider_errors_move_on_in_order(env):
    rec = Recorder([
        (502, _err(502, "model down")),
        (503, "no provider"),
        (200, _ok("from three")),
    ])
    model = _model(rec)
    assert model.generate("s", "u") == "from three"
    assert rec.models == [M1, M2, M3]
    assert model.last_model_used == M3


def test_200_with_an_error_body_moves_on(env):
    rec = Recorder([
        (200, _err(429, "Rate limit exceeded", error_type="rate_limit_exceeded")),
        (200, {"choices": [{"finish_reason": "error", "error": {"code": 502, "message": "x"},
                            "message": {"role": "assistant", "content": "partial"}}]}),
        (200, _ok("clean")),
    ])
    assert _model(rec).generate("s", "u") == "clean"
    assert rec.models == [M1, M2, M3]


@pytest.mark.parametrize("bad", [
    _ok(""),
    _ok("   "),
    {"choices": []},
    {"choices": [{"message": {"role": "assistant", "content": None}}]},
    {"unexpected": True},
])
def test_empty_or_malformed_reply_moves_on(env, bad):
    rec = Recorder([(200, bad), (200, _ok("fine"))])
    assert _model(rec).generate("s", "u") == "fine"
    assert rec.models == [M1, M2]


def test_non_json_200_moves_on(env):
    rec = Recorder([(200, "<html>gateway</html>"), (200, _ok("fine"))])
    assert _model(rec).generate("s", "u") == "fine"


@pytest.mark.parametrize("status", [400, 403, 404, 408, 413])
def test_model_level_4xx_moves_on(env, status):
    rec = Recorder([(status, _err(status)), (200, _ok("fine"))])
    assert _model(rec).generate("s", "u") == "fine"
    assert rec.models == [M1, M2]


def test_transport_error_moves_on(env):
    rec = Recorder([httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), (200, _ok("ok"))])
    assert _model(rec).generate("s", "u") == "ok"
    assert rec.models == [M1, M2, M3]


def test_all_models_fail_raises_model_unavailable(env):
    rec = Recorder([(429, _err(429)), (500, _err(500)), (502, _err(502))])
    model = _model(rec)
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    assert [name for name, _ in excinfo.value.attempts] == [M1, M2, M3]
    assert model.last_model_used is None
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("status", [401, 402])
def test_key_level_errors_stop_at_once(env, status):
    rec = Recorder([(status, _err(status, "bad key or no credits"))])
    with pytest.raises(ModelUnavailableError) as excinfo:
        _model(rec).generate("s", "u")
    assert rec.models == [M1]
    assert excinfo.value.attempts[0][0] == M1


def test_a_bug_is_not_swallowed(env):
    rec = Recorder([ValueError("not a transport error")])
    with pytest.raises(ValueError):
        _model(rec).generate("s", "u")


def test_missing_key_is_model_unavailable_without_a_request(env):
    env.setenv("OPENROUTER_API_KEY", "")
    env.setenv("Openrouter_API_KEY", "")
    rec = Recorder([])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.requests == []


def test_works_inside_a_fallback_chain(env):
    from qa_agent.models import FallbackChain

    class Down(models_mod.BaseModel):
        def generate(self, system, user):
            raise ModelUnavailableError([("down", RuntimeError("x"))])

        def name(self):
            return "down"

    rec = Recorder([(429, _err(429)), (200, _ok("rescued"))])
    chain = FallbackChain(Down(), _model(rec))
    assert chain.generate("s", "u") == "rescued"
    assert chain.last_model_used == M2


# --- the daily counter ------------------------------------------------------------------


def test_every_request_sent_is_counted(env):
    rec = Recorder([(429, _err(429)), (503, "x"), (200, _ok())])
    _model(rec).generate("s", "u")
    assert OpenRouterUsage().used_today() == 3
    data = json.loads(_usage_file().read_text(encoding="utf-8"))
    assert data["days"][DAY] == 3


def test_daily_cap_blocks_with_no_network(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "2")
    rec = Recorder([(200, _ok("a")), (200, _ok("b"))])
    model = _model(rec)
    assert model.generate("s", "u") == "a"
    assert model.generate("s", "u") == "b"
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    assert len(rec.requests) == 2
    assert "daily" in str(excinfo.value).lower()
    assert OpenRouterUsage().used_today() == 2


def test_cap_reached_mid_call_stops_trying_models(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "1")
    rec = Recorder([(429, _err(429))])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.models == [M1]


def test_counter_persists_across_instances_and_processes(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "3")
    _model(Recorder([(200, _ok())])).generate("s", "u")
    _model(Recorder([(200, _ok())])).generate("s", "u")
    # a fresh object reading the same file (a new process would do the same)
    assert OpenRouterUsage(_usage_file()).used_today() == 2
    _model(Recorder([(200, _ok())])).generate("s", "u")
    rec = Recorder([])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.requests == []


def test_counter_starts_afresh_on_a_new_utc_day(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "1")
    _model(Recorder([(200, _ok())])).generate("s", "u")
    env.setattr(models_mod, "_utc_today", lambda: "2026-12-09")
    assert OpenRouterUsage().used_today() == 0
    assert _model(Recorder([(200, _ok("new day"))])).generate("s", "u") == "new day"


def test_zero_limit_never_sends(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "0")
    rec = Recorder([])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.requests == []


def test_daily_limit_429_from_openrouter_fills_the_local_counter(env):
    rec = Recorder([(429, _err(
        429, "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model "
             "requests per day"))])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.models == [M1]  # every free model shares the daily limit
    assert OpenRouterUsage().used_today() == 50
    rec2 = Recorder([])
    with pytest.raises(ModelUnavailableError):
        _model(rec2).generate("s", "u")
    assert rec2.requests == []


def test_corrupt_counter_file_is_reset_not_fatal(env):
    path = _usage_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert _model(Recorder([(200, _ok("ok"))])).generate("s", "u") == "ok"
    assert OpenRouterUsage().used_today() == 1


def test_old_days_are_pruned(env):
    path = _usage_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    old = {f"2025-01-{d:02d}": 5 for d in range(1, 29)}
    path.write_text(json.dumps({"days": old}), encoding="utf-8")
    _model(Recorder([(200, _ok())])).generate("s", "u")
    days = json.loads(path.read_text(encoding="utf-8"))["days"]
    assert DAY in days and len(days) <= 8


def test_counter_is_thread_safe(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "1000")
    usage = OpenRouterUsage()
    errors: list[BaseException] = []

    def work():
        try:
            for _ in range(10):
                usage.reserve(1000, "m")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert usage.used_today() == 80


def test_unreadable_lock_fails_closed(env):
    env.setattr(models_mod, "_OPENROUTER_LOCK_TIMEOUT", 0.05)
    env.setattr(models_mod, "_OPENROUTER_LOCK_STALE", 3600.0)
    lock = _usage_file().with_name(_usage_file().name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("123", encoding="utf-8")  # held by "another process"
    rec = Recorder([])
    with pytest.raises(ModelUnavailableError):
        _model(rec).generate("s", "u")
    assert rec.requests == []


def test_usage_summary_for_reports(env):
    env.setenv("OPENROUTER_DAILY_LIMIT", "7")
    _model(Recorder([(200, _ok())])).generate("s", "u")
    assert models_mod.openrouter_usage_today() == (1, 7)


# --- the per-minute bucket ------------------------------------------------------------


def test_every_request_takes_a_token_from_the_minute_bucket(env):
    env.setenv("OPENROUTER_RPM", "2")
    models_mod.reset_openrouter_bucket()
    clock = {"t": 0.0}
    sleeps: list[float] = []
    env.setattr(models_mod, "_openrouter_clock", lambda: clock["t"])
    env.setattr(models_mod, "_sleep", lambda s: sleeps.append(s))
    rec = Recorder([(200, _ok())] * 3)
    model = _model(rec)
    model.generate("s", "u")
    model.generate("s", "u")
    assert sleeps == []
    model.generate("s", "u")  # the third request inside the minute waits
    assert len(sleeps) == 1 and sleeps[0] == pytest.approx(30.0)


def test_the_bucket_is_shared_across_instances(env):
    a = models_mod._openrouter_bucket()
    b = models_mod._openrouter_bucket()
    assert a is b and a.capacity == 20
