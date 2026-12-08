"""Guards that keep Claude's spend honest and the free models' rate limits
cheap (review findings on the Claude chain).

- Groq per-minute 429s (TPM/RPM, or any hint up to 60 s) are waited out for
  free, with or without a fallback; only a daily-cap 429 inside a fallback
  chain (or any wait over max(GROQ_MAX_WAIT_S, 60 s)) fails over at once.
- Spend is priced per attempt from usage.iterations when the server-side
  refusal fallback ran, and the pre-call reservation covers both attempts.
- A settle that cannot be written is retried, then kept in memory and as a
  non-expiring reservation for the day, so the daily cap still counts it.
- Run records name every model that answered: a chain reports every model
  that answered since it was last read (parallel verify calls included).

Offline: fake Groq and Anthropic clients only; tests/conftest.py blanks the key.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from qa_agent import models as models_mod
from qa_agent.graph import model_name
from qa_agent.models import (
    ClaudeModel,
    FallbackChain,
    GroqModel,
    LedgerError,
    ModelUnavailableError,
    SpendLedger,
)
from tests.unit.test_claude_fallback import (
    OPUS,
    FakeAnthropic,
    StubModel,
    _reply,
    _unavailable,
    _usage,
)
from tests.unit.test_models import TPD_BODY, FakeGroqClient, _groq_429, _groq_ok

GROQ_VERIFY = "openai/gpt-oss-120b"

# A Groq tokens-per-minute 429 asking for longer than GROQ_MAX_WAIT_S (20 s).
TPM_LONG_BODY = (
    '{"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization '
    'org_x service tier on_demand on tokens per minute (TPM): Limit 8000, Used 7900, '
    'Requested 4200. Please try again in 31.5s. Need more tokens?","type":"tokens",'
    '"code":"rate_limit_exceeded"}}'
)
# The daily cap with a short-ish hint (over 20 s, under 60 s).
TPD_SHORT_BODY = (
    '{"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization '
    'org_x service tier on_demand on tokens per day (TPD): Limit 200000, Used 199900, '
    'Requested 1212. Please try again in 40s. Need more tokens?","type":"tokens",'
    '"code":"rate_limit_exceeded"}}'
)


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_EFFORT", "ANTHROPIC_DAILY_BUDGET_USD",
                 "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_PRICE_IN", "ANTHROPIC_PRICE_OUT",
                 "GROQ_MAX_WAIT_S", "GROQ_POST_CHECK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "anthropic_spend.json"))
    monkeypatch.setattr(models_mod, "_utc_today", lambda: "2026-12-06")
    sleeps: list[float] = []
    monkeypatch.setattr(models_mod, "_sleep", lambda s: sleeps.append(s))
    models_mod.reset_groq_token_bucket()  # a full bucket: the only sleeps are 429 waits
    models_mod.SpendLedger._DEFERRED.clear()
    yield sleeps
    models_mod.SpendLedger._DEFERRED.clear()
    models_mod.reset_groq_token_bucket()


def _groq(outcomes: list) -> tuple[GroqModel, FakeGroqClient]:
    model = GroqModel()
    fake = FakeGroqClient(outcomes)
    model._client = fake
    return model, fake


# --- Groq: per-minute limits are waited out for free -----------------------------


def test_plain_groq_waits_out_a_long_per_minute_429(env, monkeypatch):
    """No Claude configured: a 31.5 s TPM hint is slept (capped at 30 s) and
    retried, as before the fallback existed; it never fails the run."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_FALLBACK", "0")
    model, fake = _groq([_groq_429(text=TPM_LONG_BODY), _groq_ok("ok")])
    assert model.generate("system", "user") == "ok"
    assert fake.calls == 2
    assert env[0] == pytest.approx(30.0)


def test_chain_waits_out_a_per_minute_429_instead_of_paying(env):
    groq, fake = _groq([_groq_429({"retry-after": "26"}, text=TPM_LONG_BODY), _groq_ok("free")])
    paid = StubModel(OPUS, "paid answer")
    chain = FallbackChain(groq, paid)
    assert chain.generate("s", "u") == "free"
    assert paid.calls == 0
    assert fake.calls == 2
    assert env[0] == pytest.approx(26.0)
    assert chain.last_model_used == GROQ_VERIFY


@pytest.mark.parametrize("hint", ["21", "45", "60"])
def test_chain_waits_out_an_unclassified_429_up_to_a_minute(env, hint):
    groq, _ = _groq([_groq_429({"retry-after": hint}), _groq_ok("free")])
    paid = StubModel(OPUS, "paid answer")
    assert FallbackChain(groq, paid).generate("s", "u") == "free"
    assert paid.calls == 0


def test_chain_requests_per_minute_429_is_waited_out(env):
    body = "Rate limit reached on requests per minute (RPM): Limit 30. Please try again in 35s."
    groq, _ = _groq([_groq_429(text=body), _groq_ok("free")])
    paid = StubModel(OPUS, "paid answer")
    assert FallbackChain(groq, paid).generate("s", "u") == "free"
    assert paid.calls == 0


def test_chain_daily_cap_over_max_wait_goes_to_the_fallback_at_once(env):
    groq, fake = _groq([_groq_429(text=TPD_SHORT_BODY), _groq_ok("never")])
    paid = StubModel(OPUS, "paid answer")
    chain = FallbackChain(groq, paid)
    assert chain.generate("s", "u") == "paid answer"
    assert fake.calls == 1
    assert env == []


def test_plain_groq_waits_out_a_short_daily_cap_hint(env):
    """Without a fallback, failing is worse than a 40 s wait."""
    model, fake = _groq([_groq_429(text=TPD_SHORT_BODY), _groq_ok("ok")])
    assert model.generate("system", "user") == "ok"
    assert fake.calls == 2


def test_plain_groq_still_fails_fast_on_a_long_daily_cap(env):
    model, fake = _groq([_groq_429(text=TPD_BODY), _groq_ok("never")])
    with pytest.raises(ModelUnavailableError, match="GROQ_MAX_WAIT_S"):
        model.generate("system", "user")
    assert fake.calls == 1


def test_fallback_flag_does_not_leak_out_of_the_chain(env):
    """After a chain call returns, a plain Groq call is plain again."""
    groq, _ = _groq([_groq_ok("free")])
    FallbackChain(groq, StubModel(OPUS, "paid")).generate("s", "u")
    plain, fake = _groq([_groq_429(text=TPD_SHORT_BODY), _groq_ok("ok")])
    assert plain.generate("s", "u") == "ok"
    assert fake.calls == 2


def test_chain_flag_reaches_worker_threads_through_the_chain(env):
    """Each worker calls the chain itself, so the flag is set in its thread."""
    groq, fake = _groq([_groq_429(text=TPD_SHORT_BODY)])
    paid = StubModel(OPUS, "paid")
    chain = FallbackChain(groq, paid)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(chain.generate, "s", "u").result() == "paid"
    assert fake.calls == 1


# --- Claude spend: per-attempt pricing and a two-attempt reservation ----------------------


def _iteration(kind: str, model: str | None, tokens_in: int, tokens_out: int):
    return SimpleNamespace(type=kind, model=model, input_tokens=tokens_in,
                           output_tokens=tokens_out, cache_creation_input_tokens=0,
                           cache_read_input_tokens=0)


def _claude(outcomes: list, **kwargs) -> tuple[ClaudeModel, FakeAnthropic]:
    model = ClaudeModel(**kwargs)
    fake = FakeAnthropic(outcomes)
    model._client = fake
    return model, fake


def test_server_fallback_reply_is_priced_per_attempt(env):
    usage = _usage(1000, 200)
    usage.iterations = [
        _iteration("message", OPUS, 1000, 4000),                  # declined mid-stream
        _iteration("fallback_message", "claude-opus-4-8", 1000, 200),
    ]
    model, _ = _claude([_reply("ok", model="claude-opus-4-8", usage=usage)])
    assert model.generate("s", "u") == "ok"
    expected = (1000 * 4 + 4000 * 20) / 1e6 + (1000 * 5 + 200 * 25) / 1e6
    assert SpendLedger().spent_today() == pytest.approx(expected)
    assert model.last_model_used == "claude-opus-4-8"


def test_iteration_without_a_model_is_priced_at_the_configured_model(env):
    usage = _usage(1000, 500)
    usage.iterations = [_iteration("message", None, 1000, 500)]
    model, _ = _claude([_reply("ok", usage=usage)])
    model.generate("s", "u")
    assert SpendLedger().spent_today() == pytest.approx((1000 * 4 + 500 * 20) / 1e6)


def test_empty_iterations_fall_back_to_top_level_usage(env):
    usage = _usage(1000, 500)
    usage.iterations = []
    model, _ = _claude([_reply("ok", usage=usage)])
    model.generate("s", "u")
    assert SpendLedger().spent_today() == pytest.approx((1000 * 4 + 500 * 20) / 1e6)


def test_reservation_covers_a_fallback_attempt_at_the_dearest_price(env):
    model = ClaudeModel(max_tokens=4000)
    tokens_in = models_mod._CLAUDE_PROMPT_OVERHEAD_TOKENS
    own = (tokens_in * 4 + 4000 * 20) / 1e6
    fallback = (tokens_in * 5 + 4000 * 25) / 1e6
    assert model._estimate_usd("", "") == pytest.approx(own + fallback)


def test_reservation_without_server_fallback_is_one_attempt(env):
    model = ClaudeModel("claude-haiku-5-5", max_tokens=4000)
    tokens_in = models_mod._CLAUDE_PROMPT_OVERHEAD_TOKENS
    assert model._estimate_usd("", "") == pytest.approx((tokens_in * 0.1 + 4000 * 0.5) / 1e6)


# --- Claude spend: a failed settle still counts against the cap ----------------------------


def _break_settle(monkeypatch) -> list[int]:
    attempts: list[int] = []

    def broken(self, token, usd):
        attempts.append(1)
        raise LedgerError("simulated OneDrive lock / PermissionError on replace")

    monkeypatch.setattr(SpendLedger, "settle", broken)
    return attempts


def test_failed_settle_is_retried_then_still_counted(env, monkeypatch, caplog):
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(models_mod, "_wall_now", lambda: clock["t"])
    real_settle = SpendLedger.settle
    attempts = _break_settle(monkeypatch)
    model, _ = _claude([_reply("ok", usage=_usage(1000, 2000))],
                       daily_budget_usd=0.30, max_tokens=2000)
    cost = (1000 * 4 + 2000 * 20) / 1e6  # $0.044

    assert model.generate("s", "u") == "ok"
    assert len(attempts) >= 2  # retried before giving up
    ledger = SpendLedger()
    assert ledger.spent_today() + ledger.pending_today() >= cost - 1e-12

    clock["t"] += 16 * 60  # past the old 15-minute reservation expiry
    assert ledger.spent_today() + ledger.pending_today() >= cost - 1e-12
    with pytest.raises(ModelUnavailableError, match="daily Claude budget reached"):
        ledger.reserve(0.30 - cost + 0.001, cap=0.30)

    # The next ledger write records the actual cost and drops the reservation.
    monkeypatch.setattr(SpendLedger, "settle", real_settle)
    token = ledger.reserve(0.01, cap=0.30)
    ledger.release(token)
    data = json.loads(ledger.path.read_text(encoding="utf-8"))
    assert data["days"]["2026-12-06"]["spent_usd"] == pytest.approx(cost)
    assert data["days"]["2026-12-06"]["calls"] == 1
    assert data["pending"] == {}
    assert ledger.pending_today() == 0.0
    assert not models_mod.SpendLedger._DEFERRED


def test_unsettled_reservation_survives_a_restart_for_the_rest_of_the_day(env, monkeypatch):
    """Another process sees no in-memory record, only the reservation: it
    must not expire while the day lasts."""
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(models_mod, "_wall_now", lambda: clock["t"])
    _break_settle(monkeypatch)
    model, _ = _claude([_reply("ok", usage=_usage(1000, 2000))],
                       daily_budget_usd=0.30, max_tokens=2000)
    model.generate("s", "u")
    models_mod.SpendLedger._DEFERRED.clear()  # a new process

    clock["t"] += 3 * 3600
    ledger = SpendLedger()
    reserved = ledger.pending_today()
    assert reserved > 0.044
    with pytest.raises(ModelUnavailableError, match="daily Claude budget reached"):
        ledger.reserve(0.30 - reserved + 0.001, cap=0.30)


def test_pending_from_an_earlier_day_still_expires(env, monkeypatch):
    clock = {"t": 1_000_000.0}
    today = {"d": "2026-12-06"}
    monkeypatch.setattr(models_mod, "_wall_now", lambda: clock["t"])
    monkeypatch.setattr(models_mod, "_utc_today", lambda: today["d"])
    ledger = SpendLedger()
    ledger.reserve(0.7, cap=1.0)  # a crashed process never settles this
    today["d"] = "2026-12-07"
    clock["t"] += 3600
    ledger.reserve(0.9, cap=1.0)
    data = json.loads(ledger.path.read_text(encoding="utf-8"))
    assert [e["day"] for e in data["pending"].values()] == ["2026-12-07"]


# --- run records name the model that answered ---------------------------------------------


class _Router(StubModel):
    """Free primary that is unavailable for users starting with "paid"."""

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        if user.startswith("paid"):
            raise _unavailable(self._name)
        return "free"


def test_chain_reports_every_model_that_answered_in_a_burst():
    chain = FallbackChain(_Router(GROQ_VERIFY), StubModel(OPUS, "paid"))
    chain.generate("s", "paid claim 1")
    chain.generate("s", "free claim 2")
    recorded = model_name(chain)
    assert GROQ_VERIFY in recorded and OPUS in recorded
    assert chain.models_used == (GROQ_VERIFY, OPUS)


def test_chain_window_resets_after_it_was_read():
    chain = FallbackChain(_Router(GROQ_VERIFY), StubModel(OPUS, "paid"))
    chain.generate("s", "paid claim")
    assert chain.last_model_used == OPUS
    chain.generate("s", "free claim")
    assert chain.last_model_used == GROQ_VERIFY


def test_parallel_calls_on_one_chain_keep_the_paid_model_in_the_record():
    chain = FallbackChain(_Router(GROQ_VERIFY), StubModel(OPUS, "paid"))
    users = ["paid 0"] + [f"free {i}" for i in range(1, 12)]
    barrier = threading.Barrier(4)

    def work(user: str) -> str:
        try:
            barrier.wait(timeout=1)
        except threading.BrokenBarrierError:
            pass
        return chain.generate("s", user)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(work, users))
    assert results.count("paid") == 1
    assert OPUS in model_name(chain)
    assert GROQ_VERIFY in model_name(chain)


def test_failed_call_alone_records_no_model():
    chain = FallbackChain(StubModel("p", _unavailable("p")), StubModel(OPUS, _unavailable(OPUS)))
    with pytest.raises(ModelUnavailableError):
        chain.generate("s", "u")
    assert chain.last_model_used is None
