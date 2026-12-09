"""Per-model Claude pricing: the writer (Opus 5.5) and the checker (Haiku 5.5).

Covers config.MODEL_PRICES (Haiku's two rate cards split at 100K prompt
tokens), AnthropicConfig.check_model, ClaudeModel(model=...) sending the
given id with the same request shape, per-model cost and reservation,
ANTHROPIC_PRICE_IN/_OUT applying to the writer model only, and the run
reserve covering one new-style run. Offline: the Anthropic client is a fake.
"""

from __future__ import annotations

import pytest

from qa_agent import models as models_mod
from qa_agent.config import (
    CLAUDE_CALL_PROFILES,
    CLAUDE_RUN_RESERVE_USD,
    DEFAULT_ANTHROPIC_CHECK_MODEL,
    DEFAULT_ANTHROPIC_MODEL,
    MODEL_PRICES,
    AnthropicConfig,
    model_price,
)
from qa_agent.models import ClaudeModel, SpendLedger
from qa_agent.prompts import reset_langfuse_state
from tests.unit.test_claude_fallback import FakeAnthropic, _reply, _usage

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_CHECK_MODEL", "ANTHROPIC_EFFORT",
                 "ANTHROPIC_DAILY_BUDGET_USD", "ANTHROPIC_MAX_TOKENS",
                 "ANTHROPIC_PRICE_IN", "ANTHROPIC_PRICE_OUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "anthropic_spend.json"))
    monkeypatch.setattr(models_mod, "_sleep", lambda s: None)
    monkeypatch.setattr(models_mod, "_utc_today", lambda: "2026-12-08")
    reset_langfuse_state()
    yield monkeypatch
    reset_langfuse_state()


def _claude(outcomes: list, **kwargs) -> tuple[ClaudeModel, FakeAnthropic]:
    model = ClaudeModel(**kwargs)
    fake = FakeAnthropic(outcomes)
    model._client = fake
    return model, fake


# --- config -----------------------------------------------------------------------


def test_writer_and_check_model_defaults():
    cfg = AnthropicConfig.from_env()
    assert cfg.model == DEFAULT_ANTHROPIC_MODEL == OPUS
    assert cfg.check_model == DEFAULT_ANTHROPIC_CHECK_MODEL == HAIKU
    assert AnthropicConfig().check_model == HAIKU


def test_check_model_comes_from_the_environment(env):
    env.setenv("ANTHROPIC_CHECK_MODEL", "  claude-sonnet-5-5 ")
    assert AnthropicConfig.from_env().check_model == SONNET
    env.setenv("ANTHROPIC_CHECK_MODEL", "  ")
    assert AnthropicConfig.from_env().check_model == HAIKU


def test_price_table_has_the_three_current_models():
    assert model_price(OPUS, 1_000) == (4.00, 20.00)
    assert model_price(SONNET, 1_000) == (2.00, 10.00)
    assert model_price(HAIKU, 1_000) == (0.10, 0.50)
    assert set(MODEL_PRICES) >= {OPUS, SONNET, HAIKU}
    assert model_price("claude-unknown-9", 10) is None


def test_haiku_switches_rate_card_above_100k_prompt_tokens():
    assert model_price(HAIKU, 100_000) == (0.10, 0.50)
    assert model_price(HAIKU, 100_001) == (0.50, 2.50)
    # Opus and Sonnet have one rate card at any prompt length.
    assert model_price(OPUS, 500_000) == (4.00, 20.00)
    assert model_price(SONNET, 500_000) == (2.00, 10.00)


# --- ClaudeModel -------------------------------------------------------------------


def test_claude_model_sends_the_given_model_id_with_the_same_request_shape():
    model, fake = _claude([_reply("ok", model=HAIKU)], model=HAIKU)
    assert model.name() == HAIKU
    assert model.generate("s", "u") == "ok"
    (call,) = fake.calls
    assert call["model"] == HAIKU
    assert call["output_config"] == {"effort": "low"}
    # Haiku 5.5 rejects budget_tokens, sampling params and prefill: none sent.
    for key in ("thinking", "temperature", "top_p", "top_k"):
        assert key not in call
    assert call["messages"] == [{"role": "user", "content": "u"}]
    # Haiku has no server-side refusal fallback.
    assert fake.beta_calls == [] and "fallbacks" not in call
    assert model.last_model_used == HAIKU


def test_model_name_keyword_and_positional_still_work():
    assert ClaudeModel(model_name=HAIKU).name() == HAIKU
    assert ClaudeModel(HAIKU).name() == HAIKU
    assert ClaudeModel().name() == OPUS


def test_check_model_from_config_builds():
    cfg = AnthropicConfig.from_env()
    assert ClaudeModel(model=cfg.check_model, server_fallback=False).name() == HAIKU


def test_haiku_call_is_priced_at_haiku_rates():
    model, _ = _claude([_reply("ok", model=HAIKU, usage=_usage(1000, 500))], model=HAIKU)
    model.generate("s", "u")
    assert SpendLedger().spent_today() == pytest.approx((1000 * 0.10 + 500 * 0.50) / 1e6)


def test_long_haiku_prompt_is_priced_at_the_long_rate_card():
    usage = _usage(90_000, 1_000, cache_read=20_000)  # 110K prompt tokens in all
    model, _ = _claude([_reply("ok", model=HAIKU, usage=usage)], model=HAIKU)
    model.generate("s", "u")
    expected = ((90_000 + 20_000 * 0.10) * 0.50 + 1_000 * 2.50) / 1e6
    assert SpendLedger().spent_today() == pytest.approx(expected)


def test_haiku_reservation_uses_its_own_price_and_tier():
    model = ClaudeModel(model=HAIKU, max_tokens=2000)
    tokens_in = models_mod._CLAUDE_PROMPT_OVERHEAD_TOKENS
    assert model._estimate_usd("", "") == pytest.approx((tokens_in * 0.10 + 2000 * 0.50) / 1e6)

    long_user = "x" * 330_000  # about 110K tokens at 3 chars a token
    long_in = (len(long_user) + 2) // 3 + tokens_in
    assert model._estimate_usd("", long_user) == pytest.approx(
        (long_in * 0.50 + 2000 * 2.50) / 1e6)


def test_env_prices_apply_to_the_writer_model_only(env):
    env.setenv("ANTHROPIC_PRICE_IN", "1.0")
    env.setenv("ANTHROPIC_PRICE_OUT", "2.0")
    writer, _ = _claude([_reply("ok", usage=_usage(1000, 1000))], server_fallback=False)
    writer.generate("s", "u")
    assert SpendLedger().spent_today() == pytest.approx((1000 * 1.0 + 1000 * 2.0) / 1e6)

    checker, _ = _claude([_reply("ok", model=HAIKU, usage=_usage(1000, 1000))], model=HAIKU)
    before = SpendLedger().spent_today()
    checker.generate("s", "u")
    assert SpendLedger().spent_today() - before == pytest.approx((1000 * 0.10 + 1000 * 0.50) / 1e6)


def test_unknown_check_model_is_refused_even_with_writer_prices(env):
    env.setenv("ANTHROPIC_PRICE_IN", "1.0")
    env.setenv("ANTHROPIC_PRICE_OUT", "2.0")
    model, fake = _claude([_reply("never")], model="claude-unknown-9")
    with pytest.raises(models_mod.ModelUnavailableError, match="no price known"):
        model.generate("s", "u")
    assert fake.calls == []


# --- run reserve ---------------------------------------------------------------------


def _run_reservations() -> tuple[float, float, float]:
    """(draft, checks without a rewrite, checks of the rewrite) worst cases:
    each call reserved at its full reply cap over twelve passages of
    PASSAGE_TEXT_CHARS, the draft on the writer, every check (plan, claim
    split, support, relevance twice, final check) on the check model.
    support_all counts once per chunk of a 30-claim answer, each chunk
    (conservatively) sent every passage."""
    from qa_agent.verify.support import SUPPORT_ALL_CHUNK_CLAIMS
    from qa_agent.verify.text import PASSAGE_TEXT_CHARS

    writer = ClaudeModel(server_fallback=False)
    checker = ClaudeModel(model=HAIKU, server_fallback=False)
    system = "x" * 4000
    passages = "y" * (12 * (PASSAGE_TEXT_CHARS + 200))

    def check(name: str) -> float:
        return checker._estimate_usd(system, passages, CLAUDE_CALL_PROFILES[name].max_tokens)

    chunks = -(-30 // SUPPORT_ALL_CHUNK_CLAIMS)
    draft = writer._estimate_usd(system, passages, CLAUDE_CALL_PROFILES["draft"].max_tokens)
    first = sum(check(n) for n in ("plan", "claim_split", *["support_all"] * chunks, "relevance",
                                   "relevance", "final_check"))
    rewrite = sum(check(n) for n in ("claim_split", *["support_all"] * chunks, "relevance",
                                     "relevance"))
    return draft, first, rewrite


def test_run_reserve_covers_one_new_style_run_with_margin():
    draft, checks, _ = _run_reservations()
    # Every call of a run without a rewrite reserved at its worst case at once.
    assert draft + checks <= 0.75 * CLAUDE_RUN_RESERVE_USD
    # The reserve no longer holds back two old-style (all-Opus) runs.
    assert CLAUDE_RUN_RESERVE_USD < 0.30


def test_run_reserve_covers_a_rewrite_after_a_typical_first_draft():
    """A rewrite reserves the second draft after the first settled at its
    actual cost (about $0.05; $0.08 allowed here)."""
    draft, checks, rewrite = _run_reservations()
    assert 0.08 + draft + checks + rewrite <= CLAUDE_RUN_RESERVE_USD
