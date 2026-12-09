"""Claude as the capped primary model, Gemini / Groq as its fallback.

Covers ClaudeModel (request shape, per-prompt call profiles, text
extraction, refusals, errors), the daily spend ledger (cap check before a
call, actual cost after it, UTC date rollover, locking), FallbackChain, the
Groq long-wait fast failure inside a chain, and the wiring in
get_draft_model / get_verify_model (Claude primary only while today's
headroom covers a run).

Everything is offline: the Anthropic client is replaced by an in-memory fake
and no test reads the real ANTHROPIC_API_KEY (tests/conftest.py blanks it).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from qa_agent import models as models_mod
from qa_agent.config import AnthropicConfig
from qa_agent.models import (
    BaseModel,
    ClaudeModel,
    FallbackChain,
    GeminiModel,
    GroqModel,
    MockModel,
    ModelUnavailableError,
    SpendLedger,
    get_draft_model,
    get_verify_model,
)
from qa_agent.prompts import (
    DRAFT_PROMPT,
    FINAL_CHECK_PROMPT,
    PromptStore,
    reset_langfuse_state,
)

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
FAKE_KEY = "test-placeholder-not-a-real-key"


# --- fakes -----------------------------------------------------------------------


def _usage(input_tokens=1000, output_tokens=500, cache_write=None, cache_read=None):
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )


def _reply(text="hello", *, stop_reason="end_turn", model=OPUS, usage=None, blocks=None):
    content = blocks if blocks is not None else [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text=text),
    ]
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        stop_details=None,
        model=model,
        usage=usage or _usage(),
    )


class _FakeMessages:
    def __init__(self, outcomes: list, calls: list):
        self._outcomes = outcomes
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeAnthropic:
    """Stands in for anthropic.Anthropic: ``messages`` and ``beta.messages``
    share one outcome queue but record their calls separately."""

    def __init__(self, outcomes: list):
        self._outcomes = list(outcomes)
        self.plain_calls: list[dict] = []
        self.beta_calls: list[dict] = []
        self.messages = _FakeMessages(self._outcomes, self.plain_calls)
        self.beta = SimpleNamespace(messages=_FakeMessages(self._outcomes, self.beta_calls))

    @property
    def calls(self) -> list[dict]:
        return self.plain_calls + self.beta_calls


def _http_response(status: int) -> httpx2.Response:
    request = httpx2.Request("POST", "https://api.anthropic.test/v1/messages")
    return httpx2.Response(status, request=request)


def _rate_limit_error() -> anthropic.RateLimitError:
    return anthropic.RateLimitError("rate limited", response=_http_response(429), body=None)


def _bad_request_error() -> anthropic.BadRequestError:
    return anthropic.BadRequestError("bad request", response=_http_response(400), body=None)


def _overloaded_error() -> anthropic.APIStatusError:
    return anthropic.APIStatusError("overloaded", response=_http_response(529), body=None)


def _connection_error() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.test/v1/messages")
    )


class StubModel(BaseModel):
    """A model that returns a fixed text or raises a fixed error."""

    def __init__(self, name: str, result=None, used: str | None = None):
        self._name = name
        self._result = result
        self._used = used
        self.calls = 0
        self.last_model_used: str | None = None

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        self.last_model_used = None
        if isinstance(self._result, BaseException):
            raise self._result
        self.last_model_used = self._used or self._name
        return self._result

    def name(self) -> str:
        return self._name


def _unavailable(name: str) -> ModelUnavailableError:
    return ModelUnavailableError([(name, RuntimeError(f"{name} down"))])


# --- fixtures --------------------------------------------------------------------


@pytest.fixture(autouse=True)
def claude_env(monkeypatch, tmp_path):
    """A clean Claude environment with the ledger in a temp file."""
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_CHECK_MODEL", "ANTHROPIC_EFFORT", "ANTHROPIC_DAILY_BUDGET_USD",
                 "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_PRICE_IN", "ANTHROPIC_PRICE_OUT",
                 "GROQ_MAX_WAIT_S"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "anthropic_spend.json"))
    monkeypatch.setattr(models_mod, "_sleep", lambda s: None)
    reset_langfuse_state()  # no prompt name left over from another test
    yield monkeypatch
    reset_langfuse_state()


@pytest.fixture
def day(monkeypatch):
    """Controls the UTC date the ledger books spend under."""
    state = {"today": "2026-12-06"}
    monkeypatch.setattr(models_mod, "_utc_today", lambda: state["today"])
    return state


def _claude(outcomes: list, **kwargs) -> tuple[ClaudeModel, FakeAnthropic]:
    model = ClaudeModel(**kwargs)
    fake = FakeAnthropic(outcomes)
    model._client = fake
    return model, fake


# --- conftest guarantee --------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("QA_AGENT_LIVE_TESTS") == "1", reason="live run keeps the key")
def test_conftest_removes_the_key_and_turns_claude_off():
    assert not (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    assert not (os.environ.get("ANTHROPIC_AUTH_TOKEN") or "").strip()
    assert os.environ.get("ANTHROPIC_PRIMARY") == "0"
    assert os.environ.get("ANTHROPIC_FALLBACK") == "0"
    assert AnthropicConfig.from_env().active is False


@pytest.mark.skipif(os.environ.get("QA_AGENT_LIVE_TESTS") == "1", reason="live run keeps the key")
def test_conftest_blanks_the_openrouter_key_and_moves_its_counter():
    """No default test may use the real OpenRouter daily allowance, and the
    local counter never lands under data/."""
    from pathlib import Path

    from qa_agent.config import OpenRouterConfig

    assert not (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    assert not (os.environ.get("Openrouter_API_KEY") or "").strip()
    assert OpenRouterConfig.from_env().available is False
    usage = Path(os.environ.get("OPENROUTER_USAGE_PATH") or "")
    repo_data = Path(__file__).resolve().parents[2] / "data"
    assert usage.name and not usage.resolve().is_relative_to(repo_data)


# --- config ------------------------------------------------------------------------


def test_anthropic_config_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.delenv("ANTHROPIC_PRIMARY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FALLBACK", raising=False)
    cfg = AnthropicConfig.from_env()
    assert cfg.key_present is True
    assert cfg.primary_enabled is True  # on by default when the key is present
    assert cfg.fallback_enabled is True  # older name
    assert cfg.active is True
    assert cfg.model == OPUS
    assert cfg.effort is None and cfg.max_tokens is None  # per-prompt profiles
    assert cfg.daily_budget_usd == pytest.approx(3.00)
    assert cfg.timeout_s == pytest.approx(60.0)
    assert FAKE_KEY not in repr(cfg)


@pytest.mark.parametrize("raw, enabled", [
    ("0", False), ("off", False), ("false", False), ("no", False), ("OFF", False),
    ("1", True), ("on", True), ("", True), ("garbage", True),
])
def test_anthropic_legacy_fallback_flag(monkeypatch, raw, enabled):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.delenv("ANTHROPIC_PRIMARY", raising=False)
    monkeypatch.setenv("ANTHROPIC_FALLBACK", raw)
    assert AnthropicConfig.from_env().active is enabled


def test_anthropic_config_without_key_is_inactive_even_when_flag_on(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  ")
    monkeypatch.setenv("ANTHROPIC_PRIMARY", "1")
    cfg = AnthropicConfig.from_env()
    assert cfg.key_present is False
    assert cfg.active is False


@pytest.mark.parametrize("raw, expected", [
    ("2.5", 2.5), ("0", 0.0), ("-1", 3.0), ("abc", 3.0), ("inf", 3.0), ("nan", 3.0), ("", 3.0),
])
def test_anthropic_daily_budget_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("ANTHROPIC_DAILY_BUDGET_USD", raw)
    assert AnthropicConfig.from_env().daily_budget_usd == pytest.approx(expected)


@pytest.mark.parametrize("raw, expected", [
    ("medium", "medium"), ("HIGH", "high"), ("max", "max"), ("bogus", None), ("", None),
])
def test_anthropic_effort_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("ANTHROPIC_EFFORT", raw)
    assert AnthropicConfig.from_env().effort == expected


# --- ClaudeModel: request and response ---------------------------------------------------


def test_claude_sends_effort_and_server_side_fallback_and_extracts_text(day):
    model, fake = _claude([_reply("the answer", blocks=[
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text="the "),
        SimpleNamespace(type="text", text="answer"),
    ])])

    assert model.generate("be brief", "what?") == "the answer"
    assert model.last_model_used == OPUS
    assert model.name() == OPUS

    assert fake.plain_calls == []
    (call,) = fake.beta_calls
    assert call["model"] == OPUS
    assert call["system"] == "be brief"
    assert call["messages"] == [{"role": "user", "content": "what?"}]
    assert call["output_config"] == {"effort": "low"}
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["fallbacks"] == "default"
    assert call["max_tokens"] >= 1024
    # Sampling and thinking settings are never sent (400 on these models).
    for banned in ("temperature", "top_p", "top_k", "thinking"):
        assert banned not in call


def test_claude_model_without_server_fallback_uses_plain_messages(day):
    model, fake = _claude([_reply("ok", model=HAIKU)], model_name=HAIKU, effort="medium")
    assert model.generate("s", "u") == "ok"
    assert fake.beta_calls == []
    (call,) = fake.plain_calls
    assert call["model"] == HAIKU
    assert call["output_config"] == {"effort": "medium"}
    assert "fallbacks" not in call and "betas" not in call


def test_claude_reports_the_model_that_served_the_reply(day):
    model, _ = _claude([_reply("ok", model="claude-opus-4-8")])
    model.generate("s", "u")
    assert model.last_model_used == "claude-opus-4-8"


def test_claude_refusal_is_unavailable(day):
    model, _ = _claude([_reply("", stop_reason="refusal", blocks=[])])
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    name, err = excinfo.value.attempts[0]
    assert name == OPUS
    assert "refus" in str(err).lower()
    assert model.last_model_used is None


def test_claude_hitting_max_tokens_is_unavailable(day):
    model, _ = _claude([_reply("cut of", stop_reason="max_tokens")])
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    assert "max_tokens" in str(excinfo.value)


def test_claude_empty_text_is_unavailable(day):
    model, _ = _claude([_reply(blocks=[SimpleNamespace(type="thinking", thinking="")])])
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")


def _status_error(status: int, message: str = "error", headers: dict | None = None,
                  error_type: str = "api_error") -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.test/v1/messages")
    body = {"type": "error", "error": {"type": error_type, "message": message}}
    response = httpx2.Response(status, request=request, headers=headers or {}, json=body)
    cls = {400: anthropic.BadRequestError, 404: anthropic.NotFoundError,
           429: anthropic.RateLimitError}.get(status, anthropic.APIStatusError)
    return cls(message, response=response, body=body)


_CREDIT_MESSAGE = ("Your credit balance is too low to access the Anthropic API. "
                   "Please go to Plans & Billing to upgrade or purchase credits.")


def _transport_client(monkeypatch, handler) -> list:
    """Make ClaudeModel._get_client build a real SDK client (with the
    settings _get_client chooses) whose HTTP goes to ``handler``. Returns
    the list of requests the transport saw."""
    seen: list = []
    real = anthropic.Anthropic

    def recording(request):
        seen.append(request)
        return handler(request)

    def build(**kwargs):
        kwargs["http_client"] = anthropic.DefaultHttpxClient(
            transport=httpx2.MockTransport(recording))
        return real(**kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", build)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    return seen


def _raise(exc_type, message="simulated"):
    def handler(request):
        raise exc_type(message, request=request)
    return handler


_LONG_USER = "Question: x\n" + "p" * 12000


def test_claude_client_never_retries_inside_the_sdk(monkeypatch):
    # Retries the SDK makes all sit under one reservation, so it makes none.
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    assert ClaudeModel()._get_client().max_retries == 0


@pytest.mark.parametrize("exc_type", [httpx2.ReadTimeout, httpx2.WriteTimeout,
                                      httpx2.RemoteProtocolError, httpx2.ReadError])
def test_claude_call_lost_after_sending_counts_its_worst_case_as_spent(day, monkeypatch, exc_type):
    # The request may have reached the API and been billed: fail closed.
    seen = _transport_client(monkeypatch, _raise(exc_type))
    model = ClaudeModel(server_fallback=False)
    estimate = model._estimate_usd(DRAFT_PROMPT, _LONG_USER)
    with models_mod.track_run_cost() as cost:
        with pytest.raises(ModelUnavailableError):
            model.generate(DRAFT_PROMPT, _LONG_USER)
    assert len(seen) == 1  # one HTTP attempt, the one the reservation covers
    ledger = SpendLedger()
    assert ledger.spent_today() == pytest.approx(estimate)
    assert ledger.pending_today() == 0.0
    assert cost.usd == pytest.approx(estimate)


@pytest.mark.parametrize("exc_type", [httpx2.ConnectError, httpx2.ConnectTimeout,
                                      httpx2.PoolTimeout])
def test_claude_call_never_sent_releases_the_reservation(day, monkeypatch, exc_type):
    seen = _transport_client(monkeypatch, _raise(exc_type))
    model = ClaudeModel(server_fallback=False)
    with pytest.raises(ModelUnavailableError):
        model.generate(DRAFT_PROMPT, _LONG_USER)
    assert len(seen) == 1
    ledger = SpendLedger()
    assert ledger.spent_today() == 0.0
    assert ledger.pending_today() == 0.0


def test_claude_connection_error_of_unknown_cause_counts_as_spent(day):
    model, fake = _claude([_connection_error()], daily_budget_usd=1.0)
    estimate = model._estimate_usd("s", "u")
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert len(fake.calls) == 1
    assert SpendLedger().spent_today() == pytest.approx(estimate)
    assert SpendLedger().pending_today() == 0.0


def test_claude_request_timeout_is_sized_to_the_reply_cap(day):
    from qa_agent.config import CLAUDE_CALL_PROFILES

    small, fake_small = _claude([_reply("ok")], max_tokens=500)
    small.generate("s", "u")
    big, fake_big = _claude([_reply("ok")], max_tokens=CLAUDE_CALL_PROFILES["draft"].max_tokens)
    big.generate("s", "u")
    t_small = fake_small.calls[0]["timeout"]
    t_big = fake_big.calls[0]["timeout"]
    floor = AnthropicConfig.from_env().timeout_s
    assert t_small.read >= floor
    # 3,000 tokens at a slow 20 tokens/s still fits.
    assert t_big.read >= CLAUDE_CALL_PROFILES["draft"].max_tokens / 20
    assert t_big.read > t_small.read
    assert t_big.read <= 600  # the SDK's non-streaming ceiling
    assert t_big.connect is not None and t_big.connect <= 10


def test_claude_request_timeout_never_passes_the_non_streaming_ceiling(day):
    model, fake = _claude([_reply("ok")], max_tokens=64000)
    model.generate("s", "u")
    assert fake.calls[0]["timeout"].read <= 600


@pytest.mark.parametrize("error_factory", [_rate_limit_error, _overloaded_error])
def test_claude_overload_and_rate_limits_are_retried_then_unavailable(day, error_factory):
    # Error responses are not billed: retried under the one reservation,
    # then released.
    model, fake = _claude([error_factory(), error_factory(), error_factory()],
                          daily_budget_usd=1.0)
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert len(fake.calls) == 3
    ledger = SpendLedger()
    assert ledger.spent_today() == 0.0
    assert ledger.pending_today() == 0.0


def test_claude_overload_then_success_answers(day):
    model, fake = _claude([_overloaded_error(), _reply("ok", usage=_usage(1000, 500))])
    assert model.generate("s", "u") == "ok"
    assert len(fake.calls) == 2
    assert SpendLedger().spent_today() == pytest.approx(1000 * 4 / 1e6 + 500 * 20 / 1e6)


def test_claude_long_retry_after_fails_over_at_once(day):
    model, fake = _claude([_status_error(429, "rate limited", {"retry-after": "120"}),
                           _reply("never")])
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert len(fake.calls) == 1


def test_claude_should_retry_false_fails_over_at_once(day):
    model, fake = _claude([_status_error(529, "overloaded", {"x-should-retry": "false"}),
                           _reply("never")])
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert len(fake.calls) == 1


def test_claude_out_of_credit_falls_back_to_the_free_model(day, monkeypatch, caplog):
    # The API answers 400 invalid_request_error (not 402) when the prepaid
    # credit runs out; the free model must still answer.
    def handler(request):
        return httpx2.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": _CREDIT_MESSAGE}})

    seen = _transport_client(monkeypatch, handler)
    free = StubModel("gemini-test", "free answer")
    chain = FallbackChain(ClaudeModel(server_fallback=False), free)
    with caplog.at_level(logging.WARNING, logger="qa_agent.models"):
        assert chain.generate(DRAFT_PROMPT, "Question: x") == "free answer"
    assert len(seen) == 1
    assert free.calls == 1
    assert "credit" in caplog.text.lower()
    assert SpendLedger().pending_today() == 0.0
    assert SpendLedger().spent_today() == 0.0


@pytest.mark.parametrize("status", [400, 404, 413, 422])
def test_claude_client_errors_are_unavailable_and_logged_loudly(day, status, caplog):
    model, fake = _claude([_status_error(status, "something is wrong with the request",
                                         error_type="invalid_request_error")])
    with caplog.at_level(logging.WARNING, logger="qa_agent.models"):
        with pytest.raises(ModelUnavailableError):
            model.generate("s", "u")
    assert len(fake.calls) == 1  # never retried
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors and str(status) in errors[0].getMessage()
    assert SpendLedger().pending_today() == 0.0
    assert SpendLedger().spent_today() == 0.0


def test_claude_bad_request_in_a_chain_falls_back(day):
    model, _ = _claude([_bad_request_error()], server_fallback=False)
    free = StubModel("groq-test", "free answer")
    assert FallbackChain(model, free).generate("s", "u") == "free answer"


def test_claude_without_key_does_not_build_a_client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ClaudeModel()._get_client()


# --- spend ledger ------------------------------------------------------------------------


def test_usage_is_recorded_in_the_ledger(day):
    model, _ = _claude([_reply("ok", usage=_usage(1000, 500))])
    model.generate("s", "u")
    # Opus 5.5: $4 in / $20 out per 1M tokens.
    expected = 1000 * 4 / 1e6 + 500 * 20 / 1e6
    assert SpendLedger().spent_today() == pytest.approx(expected)
    assert models_mod.claude_spent_today() == pytest.approx(expected)
    assert SpendLedger().pending_today() == 0.0


def test_cache_tokens_are_priced(day):
    model, _ = _claude([_reply("ok", usage=_usage(0, 0, cache_write=1000, cache_read=1000))])
    model.generate("s", "u")
    expected = 1000 * 4 * 1.25 / 1e6 + 1000 * 4 * 0.1 / 1e6
    assert SpendLedger().spent_today() == pytest.approx(expected)


def test_refusal_cost_is_still_recorded(day):
    model, _ = _claude([_reply("", stop_reason="refusal", blocks=[], usage=_usage(2000, 0))])
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert SpendLedger().spent_today() == pytest.approx(2000 * 4 / 1e6)


def test_cap_refuses_before_calling(day):
    model, fake = _claude([_reply("never")], daily_budget_usd=0.001)
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    assert "daily Claude budget reached" in str(excinfo.value)
    assert fake.calls == []


def test_cap_counts_what_was_already_spent_today(day):
    ledger = SpendLedger()
    token = ledger.reserve(0.95, cap=1.0)
    ledger.settle(token, 0.95)
    model, fake = _claude([_reply("never")], daily_budget_usd=1.0)
    with pytest.raises(ModelUnavailableError, match="daily Claude budget reached"):
        model.generate("s", "u")
    assert fake.calls == []


def test_zero_budget_never_calls(day):
    model, fake = _claude([_reply("never")], daily_budget_usd=0.0)
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert fake.calls == []


def test_unknown_model_is_refused_without_prices(day):
    model, fake = _claude([_reply("never")], model_name="claude-unknown-9")
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    assert "ANTHROPIC_PRICE_IN" in str(excinfo.value)
    assert fake.calls == []


def test_unknown_model_is_allowed_with_env_prices(day, monkeypatch):
    # ANTHROPIC_PRICE_IN/_OUT price the writer model (ANTHROPIC_MODEL) only.
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-unknown-9")
    monkeypatch.setenv("ANTHROPIC_PRICE_IN", "1.0")
    monkeypatch.setenv("ANTHROPIC_PRICE_OUT", "2.0")
    model, fake = _claude([_reply("ok", model="claude-unknown-9", usage=_usage(1000, 1000))],
                          model_name="claude-unknown-9")
    assert model.generate("s", "u") == "ok"
    assert len(fake.calls) == 1
    assert SpendLedger().spent_today() == pytest.approx(1000 * 1.0 / 1e6 + 1000 * 2.0 / 1e6)


def test_ledger_rolls_over_at_the_utc_date(day):
    ledger = SpendLedger()
    ledger.settle(ledger.reserve(0.4, cap=1.0), 0.4)
    assert ledger.spent_today() == pytest.approx(0.4)

    day["today"] = "2026-12-07"
    assert ledger.spent_today() == 0.0
    # The new day has the full budget again.
    ledger.settle(ledger.reserve(0.9, cap=1.0), 0.9)
    assert ledger.spent_today() == pytest.approx(0.9)

    data = json.loads(ledger.path.read_text(encoding="utf-8"))
    assert data["days"]["2026-12-06"]["spent_usd"] == pytest.approx(0.4)
    assert data["days"]["2026-12-07"]["spent_usd"] == pytest.approx(0.9)


def test_pending_reservations_count_against_the_cap(day):
    ledger = SpendLedger()
    ledger.reserve(0.7, cap=1.0)
    with pytest.raises(ModelUnavailableError, match="daily Claude budget reached"):
        ledger.reserve(0.4, cap=1.0)


def test_unsettled_reservation_keeps_counting_for_its_day(day, monkeypatch):
    # Fails closed: an unsettled call may have been billed, so its
    # reservation counts until its UTC day is over (the expiry of an
    # earlier day's reservation is covered in test_paid_fallback_guards).
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(models_mod, "_wall_now", lambda: clock["t"])
    ledger = SpendLedger()
    ledger.reserve(0.7, cap=1.0)  # a crashed process never settles this
    clock["t"] += 3600
    with pytest.raises(ModelUnavailableError, match="daily Claude budget reached"):
        ledger.reserve(0.4, cap=1.0)


def test_release_returns_the_reservation(day):
    ledger = SpendLedger()
    token = ledger.reserve(0.7, cap=1.0)
    ledger.release(token)
    assert ledger.pending_today() == 0.0
    ledger.reserve(0.9, cap=1.0)


def test_corrupt_ledger_fails_closed(day):
    ledger = SpendLedger()
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text("{not json", encoding="utf-8")
    model, fake = _claude([_reply("never")])
    with pytest.raises(ModelUnavailableError):
        model.generate("s", "u")
    assert fake.calls == []


def test_ledger_is_safe_across_threads_and_instances(day):
    def worker():
        ledger = SpendLedger()  # separate instances share the file and lock
        for _ in range(10):
            ledger.settle(ledger.reserve(0.01, cap=100.0), 0.01)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    data = json.loads(SpendLedger().path.read_text(encoding="utf-8"))
    assert data["days"]["2026-12-06"]["spent_usd"] == pytest.approx(0.5)
    assert data["days"]["2026-12-06"]["calls"] == 50
    assert SpendLedger().pending_today() == 0.0


# --- FallbackChain --------------------------------------------------------------------


def test_chain_uses_the_primary_when_it_answers():
    primary = StubModel("gemini-3.5-flash", "free answer", used="gemini-3.5-flash-lite")
    fallback = StubModel(OPUS, "paid answer")
    chain = FallbackChain(primary, fallback)
    assert chain.generate("s", "u") == "free answer"
    assert fallback.calls == 0
    assert chain.last_model_used == "gemini-3.5-flash-lite"
    assert chain.name() == "gemini-3.5-flash"


def test_chain_falls_back_when_the_primary_is_unavailable(caplog):
    primary = StubModel("gemini-3.5-flash", _unavailable("gemini-3.5-flash"))
    fallback = StubModel(OPUS, "paid answer")
    chain = FallbackChain(primary, fallback)
    with caplog.at_level(logging.WARNING, logger="qa_agent.models"):
        assert chain.generate("s", "u") == "paid answer"
    assert chain.last_model_used == OPUS
    assert any("falling back" in r.getMessage() for r in caplog.records)


def test_chain_raises_both_attempt_lists_when_both_fail():
    primary = StubModel("gemini-3.5-flash", ModelUnavailableError([
        ("gemini-3.5-flash", RuntimeError("503")), ("gemini-3.5-flash-lite", RuntimeError("503")),
    ]))
    fallback = StubModel(OPUS, _unavailable(OPUS))
    chain = FallbackChain(primary, fallback)
    with pytest.raises(ModelUnavailableError) as excinfo:
        chain.generate("s", "u")
    assert [name for name, _ in excinfo.value.attempts] == [
        "gemini-3.5-flash", "gemini-3.5-flash-lite", OPUS,
    ]
    assert chain.last_model_used is None


@pytest.mark.parametrize("bug", [ValueError("bad key"), json.JSONDecodeError("x", "doc", 0),
                                 KeyError("choices")])
def test_chain_does_not_swallow_bugs(bug):
    primary = StubModel("gemini-3.5-flash", bug)
    fallback = StubModel(OPUS, "paid answer")
    with pytest.raises(type(bug)):
        FallbackChain(primary, fallback).generate("s", "u")
    assert fallback.calls == 0


def test_chain_last_model_used_resets_between_calls():
    primary = StubModel("p", "one")
    fallback = StubModel(OPUS, _unavailable(OPUS))
    chain = FallbackChain(primary, fallback)
    chain.generate("s", "u")
    assert chain.last_model_used == "p"
    primary._result = _unavailable("p")
    with pytest.raises(ModelUnavailableError):
        chain.generate("s", "u")
    assert chain.last_model_used is None


def test_chain_exposes_the_fallback_list_and_max_tokens():
    gemini = GeminiModel(fallback_models=["gemini-3.5-flash-lite"])
    chain = FallbackChain(gemini, StubModel(OPUS, "x"))
    assert chain.fallback_models == ["gemini-3.5-flash-lite", OPUS]
    groq_chain = FallbackChain(GroqModel(max_tokens=300), StubModel(OPUS, "x"))
    assert groq_chain.max_tokens == 300


def test_groq_long_wait_falls_back_fast_in_a_chain():
    from tests.unit.test_models import TPD_BODY, FakeGroqClient, _groq_429

    groq = GroqModel()
    fake = FakeGroqClient([_groq_429(text=TPD_BODY), _groq_429(text=TPD_BODY)])
    groq._client = fake
    fallback = StubModel(OPUS, "paid answer")
    chain = FallbackChain(groq, fallback)
    assert chain.generate("s", "u") == "paid answer"
    assert fake.calls == 1
    assert chain.last_model_used == OPUS


# --- wiring ------------------------------------------------------------------------


@pytest.fixture
def live_env(monkeypatch):
    """Key present, Claude on, mock models off, empty ledger. No client is built."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.delenv("ANTHROPIC_PRIMARY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FALLBACK", raising=False)
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    return monkeypatch


def test_wiring_puts_claude_first_for_draft_and_verify(live_env):
    draft = get_draft_model()
    assert isinstance(draft, FallbackChain)
    assert isinstance(draft.primary, ClaudeModel)
    assert isinstance(draft.fallback, GeminiModel)
    assert draft.primary._client is None  # lazily built, never in tests
    assert draft.primary.server_fallback is False  # the client chain handles refusals
    assert draft.prefers_single_call is True
    verify = get_verify_model()
    assert isinstance(verify, FallbackChain)
    assert isinstance(verify.primary, ClaudeModel)
    assert isinstance(verify.fallback, GroqModel)
    assert verify.primary.server_fallback is False
    assert verify.prefers_single_call is True
    assert draft.name() == OPUS and verify.name() == HAIKU  # Opus writes, Haiku checks


def test_wiring_flag_off_returns_the_free_models(live_env):
    live_env.setenv("ANTHROPIC_PRIMARY", "off")
    assert isinstance(get_draft_model(), GeminiModel)
    assert isinstance(get_verify_model(), GroqModel)


def test_wiring_without_key_returns_the_free_models(live_env):
    live_env.setenv("ANTHROPIC_API_KEY", "")
    assert isinstance(get_draft_model(), GeminiModel)
    assert isinstance(get_verify_model(), GroqModel)


def test_wiring_uses_the_free_models_for_the_whole_run_when_headroom_is_low(live_env, day):
    ledger = SpendLedger()
    ledger.settle(ledger.reserve(2.8, cap=3.0), 2.8)  # $0.20 left, under the $0.25 reserve
    assert models_mod.claude_headroom_usd() == pytest.approx(0.20)
    assert isinstance(get_draft_model(), GeminiModel)
    assert isinstance(get_verify_model(), GroqModel)
    live_env.setenv("ANTHROPIC_DAILY_BUDGET_USD", "3.05")  # $0.25 left: enough again
    assert isinstance(get_draft_model(), FallbackChain)


def test_wiring_with_a_zero_budget_never_puts_claude_first(live_env):
    live_env.setenv("ANTHROPIC_DAILY_BUDGET_USD", "0")
    assert isinstance(get_draft_model(), GeminiModel)
    assert isinstance(get_verify_model(), GroqModel)


def test_wiring_never_wraps_mock_models(live_env, monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "1")
    built: list = []
    monkeypatch.setattr(models_mod.ClaudeModel, "__init__",
                        lambda self, *a, **k: built.append(1) or None)
    assert isinstance(get_draft_model(), MockModel)
    assert isinstance(get_verify_model(), MockModel)
    assert isinstance(models_mod.with_claude_fallback(MockModel()), MockModel)
    assert built == []


def test_default_test_env_is_never_wrapped(monkeypatch):
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    assert isinstance(get_draft_model(), GeminiModel)
    assert isinstance(get_verify_model(), GroqModel)


def test_older_wrapper_names_are_aliases(live_env):
    assert models_mod.claude_fallback_active is models_mod.claude_primary_active
    assert models_mod.with_claude_fallback is models_mod.with_claude_primary
    chain = models_mod.with_claude_primary(GroqModel())
    assert isinstance(chain, FallbackChain) and isinstance(chain.primary, ClaudeModel)
    assert models_mod.with_claude_primary(chain) is chain  # never wrapped twice
    live_env.setenv("ANTHROPIC_PRIMARY", "0")
    plain = GroqModel()
    assert models_mod.with_claude_primary(plain) is plain


def test_chain_prefers_a_single_call_only_with_claude_first():
    assert FallbackChain(ClaudeModel(), StubModel("g", "x")).prefers_single_call is True
    assert FallbackChain(StubModel("g", "x"), ClaudeModel()).prefers_single_call is False


def test_chain_fallback_list_includes_the_fallbacks_own_models():
    chain = FallbackChain(ClaudeModel(), GeminiModel(fallback_models=["gemini-3.5-flash-lite"]))
    assert chain.fallback_models == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]


def test_chain_log_says_fallback_not_paid(caplog):
    chain = FallbackChain(StubModel(OPUS, _unavailable(OPUS)), StubModel("gemini-3.5-flash", "free"))
    with caplog.at_level(logging.WARNING, logger="qa_agent.models"):
        assert chain.generate("s", "u") == "free"
    message = next(r.getMessage() for r in caplog.records if "falling back" in r.getMessage())
    assert "paid" not in message
    assert chain.last_model_used == "gemini-3.5-flash"


# --- per-prompt call profiles ------------------------------------------------------------


def test_claude_uses_the_profile_of_the_prompt_served(day, tmp_path):
    ps = PromptStore(db_path=tmp_path / "p.db")
    try:
        model, fake = _claude([_reply("ok"), _reply("ok"), _reply("ok")], server_fallback=False)
        draft = ps.get_active("draft").text
        model.generate(draft, "question and passages")
        # Known by its text, even with no get_active in this context.
        reset_langfuse_state()
        model.generate(FINAL_CHECK_PROMPT, "answer")
        model.generate("You are something no prompt knows.", "x")
    finally:
        ps.close()
    from qa_agent.config import CLAUDE_CALL_PROFILES

    first, second, third = fake.plain_calls
    assert (first["max_tokens"], first["output_config"]) == (3000, {"effort": "medium"})
    final = CLAUDE_CALL_PROFILES["final_check"]
    assert (second["max_tokens"], second["output_config"]) == (final.max_tokens, {"effort": "low"})
    assert (third["max_tokens"], third["output_config"]) == (2000, {"effort": "low"})
    assert DRAFT_PROMPT[:60] == draft[:60]


def test_claude_env_settings_override_the_profile_only_when_set(day, claude_env):
    claude_env.setenv("ANTHROPIC_EFFORT", "high")
    claude_env.setenv("ANTHROPIC_MAX_TOKENS", "5000")
    model, fake = _claude([_reply("ok")], server_fallback=False)
    model.generate(DRAFT_PROMPT, "u")
    (call,) = fake.plain_calls
    assert (call["max_tokens"], call["output_config"]) == (5000, {"effort": "high"})


def test_claude_constructor_settings_override_everything(day, claude_env):
    claude_env.setenv("ANTHROPIC_EFFORT", "high")
    model, fake = _claude([_reply("ok")], server_fallback=False, effort="max", max_tokens=1500)
    model.generate(DRAFT_PROMPT, "u")
    (call,) = fake.plain_calls
    assert (call["max_tokens"], call["output_config"]) == (1500, {"effort": "max"})


def test_claude_primary_sends_no_server_fallback(day):
    model, fake = _claude([_reply("ok")], server_fallback=False)
    assert model.generate("s", "u") == "ok"
    assert fake.beta_calls == []
    (call,) = fake.plain_calls
    assert "fallbacks" not in call and "betas" not in call


def test_reservation_is_one_attempt_and_under_ten_cents_per_call(day):
    """Writer prompts priced on the writer (Opus), check prompts on the
    check model (Haiku) that runs them."""
    from qa_agent.config import CHECK_PROMPT_NAMES, CLAUDE_CALL_PROFILES

    writer = ClaudeModel(server_fallback=False)
    checker = ClaudeModel(model=HAIKU, server_fallback=False)
    system = "x" * 3000
    user = "y" * 18000  # a question plus about twelve 1,500-character passages
    for name in CLAUDE_CALL_PROFILES:
        model, cap = (checker, 0.01) if name in CHECK_PROMPT_NAMES else (writer, 0.10)
        estimate = model._estimate_usd(system, user, CLAUDE_CALL_PROFILES[name].max_tokens)
        assert estimate <= cap, (name, estimate)


def test_claude_records_claude_primary_in_langfuse(day, monkeypatch):
    generations: list[dict] = []
    monkeypatch.setattr(models_mod, "get_client",
                        lambda: SimpleNamespace(update_current_generation=lambda **k: generations.append(k)))
    model, _ = _claude([_reply("ok")], server_fallback=False)
    model.generate(FINAL_CHECK_PROMPT, "u")
    (gen,) = generations
    assert gen["metadata"]["claude_primary"] is True
    assert "paid_fallback" not in gen["metadata"]
    assert gen["metadata"]["prompt_name"] == "final_check"
    from qa_agent.config import CLAUDE_CALL_PROFILES

    assert gen["metadata"]["max_tokens"] == CLAUDE_CALL_PROFILES["final_check"].max_tokens
    assert gen["metadata"]["effort"] == "low"
