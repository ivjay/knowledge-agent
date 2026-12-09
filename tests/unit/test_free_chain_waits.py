"""Free-chain waits and retries (review of 2026-12-09).

- Groq skips a long wait for its local token budget only when a free
  fallback with no small daily quota is behind it: with only OpenRouter
  (50 requests a day) behind it, Groq waits, so saving seconds never spends
  OpenRouter's daily requests. When Groq did skip its wait and the free
  fallback then fails, the chain asks Groq again with the full wait instead
  of failing the run.
- A Gemini request whose deadline the call budget cut short is not put in
  the 300 s cooldown when it times out: the budget stopped it, not the model.
- A support_all chunk that keeps hitting its reply cap is split once; a half
  that truncates again goes to the batched path, so an always-truncating
  model costs a few billed calls, not one per tree node.

Offline: fake clients, fake clocks and scripted models only.
"""

from __future__ import annotations

import json

import pytest

from qa_agent import models as models_mod
from qa_agent.models import (
    FallbackChain,
    GeminiModel,
    GroqModel,
    ModelUnavailableError,
    OpenRouterModel,
    SyncTokenBucket,
    _utc_today,
)
from qa_agent.prompts import PromptStore, reset_langfuse_state
from qa_agent.verify.support import check_claims_support_all
from tests.unit.test_claude_fallback import StubModel
from tests.unit.test_models import FakeGroqClient, _GroqResponse, _groq_ok
from tests.unit.test_speed_limits import (
    LITE,
    PRIMARY,
    Scripted,
    TimedGenai,
    _Clock,
    _claims_in,
    _deadline,
    _items,
    _passages,
    _timeout_ms,
    _truncated,
)

GROQ = "openai/gpt-oss-120b"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for name in ("GROQ_MAX_BUCKET_WAIT_S", "GROQ_TPM", "OPENROUTER_DAILY_LIMIT", "GEMINI_FALLBACK_MODELS",
                 "GEMINI_REQUEST_TIMEOUT", "GEMINI_CALL_BUDGET_S", "GEMINI_COOLDOWN_SECONDS",
                 "SUPPORT_CHECK_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder")
    monkeypatch.setenv("GROQ_API_KEY", "test-placeholder")
    usage = tmp_path / "or_usage.json"
    monkeypatch.setenv("OPENROUTER_USAGE_PATH", str(usage))
    monkeypatch.setenv("GEMINI_COOLDOWN_PATH", str(tmp_path / "cooldown.json"))
    monkeypatch.setattr(models_mod, "_sleep", lambda s: None)
    models_mod.reset_model_cooldowns()
    models_mod.reset_groq_token_bucket()
    reset_langfuse_state()
    yield usage
    models_mod.reset_model_cooldowns()
    models_mod.reset_groq_token_bucket()
    reset_langfuse_state()


class _SleepClock:
    def __init__(self, t: float = 100.0):
        self.t = t
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def _drained(monkeypatch, short_by_s: float) -> _SleepClock:
    """Groq's bucket (60 tokens/s) ``short_by_s`` seconds short of a
    1,450-token call (a 4,200-character prompt)."""
    c = _SleepClock()
    bucket = SyncTokenBucket(3600, clock=c.now, sleep=c.sleep)
    bucket.reserve(3600 - 1450 + short_by_s * 60)
    monkeypatch.setitem(models_mod._GROQ_BUCKETS, GROQ, bucket)
    return c


class _ORClient:
    """OpenRouter HTTP stand-in: counts the requests actually sent."""

    def __init__(self):
        self.sent = 0

    def post(self, *args, **kwargs):
        self.sent += 1

        class _OK:
            status_code = 200
            headers: dict = {}
            text = ""

            def json(self):
                return {"choices": [{"message": {"content": "or answer"}, "finish_reason": "stop"}]}

        return _OK()


def _openrouter(monkeypatch) -> tuple[OpenRouterModel, _ORClient]:
    model = OpenRouterModel()
    client = _ORClient()
    monkeypatch.setattr(model, "_get_client", lambda *a, **k: client)
    return model, client


def _used_today(usage_path) -> int:
    if not usage_path.exists():
        return 0
    return json.loads(usage_path.read_text(encoding="utf-8"))["days"].get(_utc_today(), 0)


# --- Groq's token-budget wait -------------------------------------------------------


def test_groq_waits_instead_of_spending_openrouter_daily_requests(monkeypatch, env):
    """_with_openrouter(GroqModel()) (claude tier under the run reserve) and
    free_draft_model's inner Groq -> OpenRouter."""
    c = _drained(monkeypatch, 18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok(f"groq {i}") for i in range(10)])
    router, client = _openrouter(monkeypatch)
    chain = FallbackChain(groq, router)
    for i in range(10):
        assert chain.generate("s" * 4200, "") == f"groq {i}"
    assert client.sent == 0 and _used_today(env) == 0
    assert c.sleeps and c.sleeps[0] == pytest.approx(18.4)


def test_groq_waits_when_openrouter_is_at_its_daily_cap(monkeypatch, env):
    from qa_agent.config import OpenRouterConfig

    limit = OpenRouterConfig.from_env().daily_limit
    env.write_text(json.dumps({"days": {_utc_today(): limit}}), encoding="utf-8")
    c = _drained(monkeypatch, 18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq answer")])
    router, client = _openrouter(monkeypatch)
    assert FallbackChain(groq, router).generate("s" * 4200, "") == "groq answer"
    assert client.sent == 0
    assert c.sleeps == [pytest.approx(18.4)]


def test_groq_is_asked_again_with_the_full_wait_when_the_free_fallback_fails(monkeypatch, env):
    """free_verify_model's shape, flash-lite down and OpenRouter capped."""
    c = _drained(monkeypatch, 18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq answer")])
    lite = StubModel(LITE, ModelUnavailableError([(LITE, RuntimeError("lite down"))]))
    capped = StubModel("openrouter", ModelUnavailableError([("openrouter", RuntimeError("daily cap"))]))
    chain = FallbackChain(groq, FallbackChain(lite, capped))
    assert chain.generate("s" * 4200, "") == "groq answer"
    assert lite.calls == 1 and capped.calls == 1
    assert c.sleeps == [pytest.approx(18.4)]
    assert chain.last_model_used == GROQ


def test_groq_still_hands_a_long_wait_to_gemini(monkeypatch, env):
    c = _drained(monkeypatch, 18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([])
    lite = StubModel(LITE, "lite answer")
    router, client = _openrouter(monkeypatch)
    chain = FallbackChain(groq, FallbackChain(lite, router))
    assert chain.generate("s" * 4200, "") == "lite answer"
    assert c.sleeps == [] and client.sent == 0


def test_a_retried_groq_failure_reports_every_attempt(monkeypatch, env):
    _drained(monkeypatch, 18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([_GroqResponse(503, {"error": "down"})] * 5)
    lite = StubModel(LITE, ModelUnavailableError([(LITE, RuntimeError("lite down"))]))
    with pytest.raises(ModelUnavailableError) as excinfo:
        FallbackChain(groq, lite).generate("s" * 4200, "")
    assert [name for name, _ in excinfo.value.attempts] == [GROQ, LITE, GROQ]
    assert groq._client.calls == 5


# --- Gemini's cut deadline ----------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(models_mod, "_now", c)
    return c


def test_a_deadline_cut_by_the_budget_does_not_cool_the_model(clock):
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())],
                                        LITE: [(15.0, _deadline())]})
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq draft")])
    chain = FallbackChain(gemini, groq)
    assert chain.generate("s", "u") == "groq draft"
    assert _timeout_ms(gemini._client.calls[1][1]) == 15000
    assert PRIMARY in models_mod._MODEL_COOLDOWNS  # its full 20 s deadline ran out
    assert LITE not in models_mod._MODEL_COOLDOWNS

    # A minute later flash is still cooling, so flash-lite answers first.
    clock.t += 60
    gemini._client = TimedGenai(clock, {LITE: [(3.0, None)]})
    assert chain.generate("s", "u") == f"answer from {LITE}"
    assert [m for m, _ in gemini._client.calls] == [LITE]


def test_a_full_deadline_timeout_still_cools_the_model(clock):
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())], LITE: [(20.0, _deadline())]})
    with pytest.raises(ModelUnavailableError):
        gemini.generate("s", "u")  # no free fallback: no budget, full deadlines
    assert PRIMARY in models_mod._MODEL_COOLDOWNS and LITE in models_mod._MODEL_COOLDOWNS


# --- support_all truncation fan-out -------------------------------------------------


@pytest.fixture
def ps(tmp_path):
    store = PromptStore(db_path=tmp_path / "p.db")
    yield store
    store.close()


def _not_found_batched(system, user):
    if user.startswith("Claims:"):
        count = len([line for line in user.split("Passage:")[0].splitlines() if line[:1].isdigit()])
        return json.dumps({"results": [{"claim_index": i, "verdict": "not_found", "span": ""}
                                       for i in range(1, count + 1)]})
    return json.dumps({"verdict": "not_found", "span": ""})


def test_always_truncating_model_makes_few_support_all_calls(ps):
    model = Scripted(lambda s, u: _truncated())
    fallback = Scripted(_not_found_batched, name="fallback")
    out = check_claims_support_all(_items(30, 12), _passages(12), model, ps, fallback_model=fallback)
    sizes = sorted(len(_claims_in(u)) for _, u in model.calls)
    assert len(model.calls) <= 6, sizes
    assert sizes == [7, 7, 8, 8, 15, 15]
    assert [r["verdict"] for r in out] == ["not_found"] * 30
    assert fallback.calls  # every claim went to the batched path


def test_a_half_that_fits_is_still_answered_after_one_split(ps):
    def reply(system, user):
        n = len(_claims_in(user))
        if n > 4:
            return _truncated()
        rows = [{"claim_index": k, "passage_id": c[0], "verdict": "supported",
                 "span": f"states fact {c[0][1:]} clearly"} for k, c in _claims_in(user)]
        return json.dumps({"results": rows})

    model = Scripted(reply)
    fallback = Scripted(_not_found_batched, name="fallback")
    out = check_claims_support_all(_items(8, 4), _passages(4), model, ps, fallback_model=fallback)
    assert sorted(len(_claims_in(u)) for _, u in model.calls) == [4, 4, 8]
    assert [r["verdict"] for r in out] == ["supported"] * 8
    assert fallback.calls == []
