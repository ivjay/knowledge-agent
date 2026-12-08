"""Model tiers (models.get_draft_model / get_verify_model, C2).

"free": the public tier. It never builds a ClaudeModel. Drafting is Gemini
(its own flash -> flash-lite chain), then Groq, then OpenRouter's free
models; checking is Groq, then Gemini flash-lite, then OpenRouter. A member
whose key is missing is left out; with no key at all the chains are the
ones used before OpenRouter (Gemini -> Groq to draft, Groq to check), which
fail on first use.
"claude": Claude Opus writes (cfg.model) and Claude Haiku checks
(cfg.check_model) while today's headroom lasts; below the reserve, or with
Claude off, the free models answer as before (Gemini to draft, Groq to
check), each followed by OpenRouter when its key is set. Mock mode is
unchanged.

No client is ever built: every model builds its client on first use.
"""

from __future__ import annotations

import pytest

from qa_agent import models as models_mod
from qa_agent.models import (
    BaseModel,
    ClaudeModel,
    FallbackChain,
    GeminiModel,
    GroqModel,
    MockModel,
    OpenRouterModel,
    SpendLedger,
    get_draft_model,
    get_verify_model,
)

OPUS = "claude-opus-5-5"
HAIKU = "claude-haiku-5-5"
FAKE_KEY = "test-placeholder-not-a-real-key"
KEY_NAMES = ("GOOGLE_AI_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "Openrouter_API_KEY")


def _set_keys(monkeypatch, gemini=True, groq=True, openrouter=True) -> None:
    """Blank (never delete: load_dotenv would refill it) or fake each free key."""
    for name in KEY_NAMES:
        monkeypatch.setenv(name, "")
    if gemini:
        monkeypatch.setenv("GOOGLE_AI_KEY", FAKE_KEY)
    if groq:
        monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    if openrouter:
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPENROUTER_DAILY_LIMIT", "")
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)


@pytest.fixture
def claude_on(monkeypatch, tmp_path):
    """Key present, Claude on, mock models off, an empty ledger of its own,
    every free key set (fake values)."""
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "spend.json"))
    monkeypatch.setenv("ANTHROPIC_DAILY_BUDGET_USD", "3")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.delenv("ANTHROPIC_PRIMARY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FALLBACK", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_CHECK_MODEL", raising=False)
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    _set_keys(monkeypatch)
    return monkeypatch


@pytest.fixture
def no_claude_allowed(monkeypatch):
    """Building a ClaudeModel fails the test."""
    def _refuse(self, *args, **kwargs):
        raise AssertionError("the free tier built a ClaudeModel")

    monkeypatch.setattr(models_mod.ClaudeModel, "__init__", _refuse)


def _members(model: BaseModel) -> list[BaseModel]:
    """A right-nested chain flattened: FallbackChain(a, FallbackChain(b, c)) -> [a, b, c]."""
    if isinstance(model, FallbackChain):
        return _members(model.primary) + _members(model.fallback)
    return [model]


def _kinds(model: BaseModel) -> list[str]:
    return [type(m).__name__ for m in _members(model)]


def test_free_tier_draft_is_gemini_then_groq_then_openrouter(claude_on, no_claude_allowed):
    draft = get_draft_model("free")
    assert _kinds(draft) == ["GeminiModel", "GroqModel", "OpenRouterModel"]
    assert draft.prefers_single_call is False
    gemini, groq, openrouter = _members(draft)
    assert gemini.name() == "gemini-3.5-flash"
    # Gemini's own chain (flash -> flash-lite) comes first, then Groq, then OpenRouter's models
    assert draft.fallback_models == (
        ["gemini-3.5-flash-lite", GroqModel().name(), openrouter.name(), *openrouter.fallback_models]
    )
    assert draft.name() == "gemini-3.5-flash"


def test_free_tier_verify_is_groq_then_flash_lite_then_openrouter(claude_on, no_claude_allowed):
    verify = get_verify_model("free")
    assert _kinds(verify) == ["GroqModel", "GeminiModel", "OpenRouterModel"]
    groq, lite, _ = _members(verify)
    assert groq.name() == "openai/gpt-oss-120b"
    assert lite.name() == "gemini-3.5-flash-lite" and lite.fallback_models == []
    assert verify.name() == "openai/gpt-oss-120b"
    assert verify.prefers_single_call is False


def test_free_tier_without_groq_key(claude_on, no_claude_allowed):
    _set_keys(claude_on, groq=False)
    assert _kinds(get_draft_model("free")) == ["GeminiModel", "OpenRouterModel"]
    verify = get_verify_model("free")
    assert _kinds(verify) == ["GeminiModel", "OpenRouterModel"]
    assert verify.name() == "gemini-3.5-flash-lite"


def test_free_tier_without_openrouter_key(claude_on, no_claude_allowed):
    _set_keys(claude_on, openrouter=False)
    assert _kinds(get_draft_model("free")) == ["GeminiModel", "GroqModel"]
    assert _kinds(get_verify_model("free")) == ["GroqModel", "GeminiModel"]


def test_free_tier_without_gemini_key(claude_on, no_claude_allowed):
    _set_keys(claude_on, gemini=False)
    assert _kinds(get_draft_model("free")) == ["GroqModel", "OpenRouterModel"]
    assert _kinds(get_verify_model("free")) == ["GroqModel", "OpenRouterModel"]


def test_free_tier_with_openrouter_alone(claude_on, no_claude_allowed):
    _set_keys(claude_on, gemini=False, groq=False)
    assert isinstance(get_draft_model("free"), OpenRouterModel)
    assert isinstance(get_verify_model("free"), OpenRouterModel)


def test_openrouter_key_under_the_env_file_name_counts(claude_on, no_claude_allowed):
    _set_keys(claude_on, openrouter=False)
    claude_on.setenv("Openrouter_API_KEY", FAKE_KEY)
    assert _kinds(get_draft_model("free"))[-1] == "OpenRouterModel"


def test_openrouter_daily_limit_zero_leaves_it_out(claude_on, no_claude_allowed):
    claude_on.setenv("OPENROUTER_DAILY_LIMIT", "0")
    assert "OpenRouterModel" not in _kinds(get_draft_model("free"))
    assert "OpenRouterModel" not in _kinds(get_verify_model("free"))


def test_free_tier_with_no_keys_keeps_the_old_chains(claude_on, no_claude_allowed):
    _set_keys(claude_on, gemini=False, groq=False, openrouter=False)
    assert _kinds(get_draft_model("free")) == ["GeminiModel", "GroqModel"]
    assert isinstance(get_verify_model("free"), GroqModel)


@pytest.mark.parametrize("keys", [
    dict(), dict(groq=False), dict(gemini=False), dict(openrouter=False),
    dict(gemini=False, groq=False), dict(gemini=False, groq=False, openrouter=False),
])
def test_free_chains_never_contain_claude(keys, claude_on):
    """With Claude fully on, the free tier still never holds a ClaudeModel."""
    _set_keys(claude_on, **keys)
    for model in (get_draft_model("free"), get_verify_model("free")):
        assert not any(isinstance(m, ClaudeModel) for m in _members(model))
        assert not any("claude" in n for n in [model.name(), *getattr(model, "fallback_models", [])])


def test_free_tier_honours_gemini_fallback_env(claude_on, no_claude_allowed):
    claude_on.setenv("GEMINI_FALLBACK_MODELS", "gemini-x-lite")
    draft = get_draft_model("free")
    assert _members(draft)[0].fallback_models == ["gemini-x-lite"]


@pytest.mark.parametrize("tier", ["free", "FREE", "", None, "opus", "claud"])
def test_anything_but_claude_is_the_free_tier(tier, claude_on, no_claude_allowed):
    """A typo never spends money: only "claude" picks Claude."""
    assert _kinds(get_draft_model(tier))[0] == "GeminiModel"
    assert _kinds(get_verify_model(tier))[0] == "GroqModel"


def test_claude_tier_writes_with_opus_and_checks_with_haiku(claude_on):
    draft = get_draft_model("claude")
    assert isinstance(draft, FallbackChain)
    assert isinstance(draft.primary, ClaudeModel) and isinstance(draft.fallback, GeminiModel)
    assert draft.primary.name() == OPUS
    assert draft.primary.server_fallback is False and draft.primary._client is None
    verify = get_verify_model("claude")
    assert isinstance(verify, FallbackChain)
    assert isinstance(verify.primary, ClaudeModel) and isinstance(verify.fallback, GroqModel)
    assert verify.primary.name() == HAIKU
    assert verify.primary.server_fallback is False and verify.primary._client is None


def test_claude_tier_is_the_default(claude_on):
    assert get_draft_model().primary.name() == OPUS
    assert get_verify_model().primary.name() == HAIKU


def test_check_model_follows_the_environment(claude_on):
    claude_on.setenv("ANTHROPIC_CHECK_MODEL", "claude-sonnet-5-5")
    claude_on.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    assert get_verify_model("claude").primary.name() == "claude-sonnet-5-5"
    assert get_draft_model("claude").primary.name() == OPUS


def test_claude_tier_below_the_reserve_uses_the_free_models(claude_on, no_claude_allowed, monkeypatch):
    monkeypatch.setattr(models_mod, "_utc_today", lambda: "2026-12-08")
    ledger = SpendLedger()
    ledger.settle(ledger.reserve(2.95, cap=3.0), 2.95)  # $0.05 left, under the run reserve
    assert _kinds(get_draft_model("claude")) == ["GeminiModel", "OpenRouterModel"]
    assert _kinds(get_verify_model("claude")) == ["GroqModel", "OpenRouterModel"]


def test_claude_tier_with_claude_off_uses_the_free_models(claude_on, no_claude_allowed):
    claude_on.setenv("ANTHROPIC_PRIMARY", "0")
    assert _kinds(get_draft_model("claude")) == ["GeminiModel", "OpenRouterModel"]
    assert _kinds(get_verify_model("claude")) == ["GroqModel", "OpenRouterModel"]


def test_claude_tier_with_claude_off_and_no_openrouter_key_is_unchanged(claude_on, no_claude_allowed):
    claude_on.setenv("ANTHROPIC_PRIMARY", "0")
    _set_keys(claude_on, openrouter=False)
    assert isinstance(get_draft_model("claude"), GeminiModel)
    assert isinstance(get_verify_model("claude"), GroqModel)


def test_claude_tier_with_claude_ready_has_no_openrouter(claude_on):
    """Claude first, then exactly the fallback it had before (unchanged)."""
    assert _kinds(get_draft_model("claude")) == ["ClaudeModel", "GeminiModel"]
    assert _kinds(get_verify_model("claude")) == ["ClaudeModel", "GroqModel"]


@pytest.mark.parametrize("tier", ["free", "claude"])
def test_mock_mode_is_unchanged(tier, claude_on, no_claude_allowed):
    claude_on.setenv("QA_AGENT_MOCK_MODELS", "1")
    assert isinstance(get_draft_model(tier), MockModel)
    assert isinstance(get_verify_model(tier), MockModel)
