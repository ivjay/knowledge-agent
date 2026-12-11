"""After a Claude call fails on a timeout, a dropped connection or an HTTP
429/5xx that outlived its retries, that model is skipped for a short while:
the run's remaining calls go straight to the fallback instead of each
waiting on Claude again. Offline: the Anthropic client is a fake."""

from __future__ import annotations

import pytest

from qa_agent import models as models_mod
from qa_agent.models import ClaudeModel, ModelUnavailableError, SpendLedger

from .test_claude_fallback import (
    FAKE_KEY,
    HAIKU,
    OPUS,
    _bad_request_error,
    _claude,
    _connection_error,
    _overloaded_error,
    _reply,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def claude(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setattr(models_mod, "_sleep", lambda s: None)
    clock = {"t": 1000.0}
    monkeypatch.setattr(models_mod, "_now", lambda: clock["t"])

    def build(outcomes, model=OPUS):
        return _claude(outcomes, model=model, ledger=SpendLedger(tmp_path / "spend.json"))

    build.clock = clock
    return build


@pytest.mark.parametrize("failure", [
    lambda: [_connection_error()],
    lambda: [_overloaded_error()] * (models_mod._CLAUDE_STATUS_RETRIES + 1),
])
def test_a_failed_call_skips_the_model_for_a_while(claude, failure):
    model, fake = claude(failure() + [_reply("late")])
    with pytest.raises(ModelUnavailableError):
        model.generate("system", "user")
    sent = len(fake.calls)

    with pytest.raises(ModelUnavailableError, match="cooling down"):
        model.generate("system", "user")
    assert len(fake.calls) == sent, "no request while cooling down"
    assert model.ledger.pending_today() == pytest.approx(0.0), "and nothing reserved"

    claude.clock["t"] += models_mod._CLAUDE_COOLDOWN_S + 1
    assert model.generate("system", "user") == "late"


def test_the_cooldown_is_per_model(claude):
    opus, _ = claude([_connection_error()])
    with pytest.raises(ModelUnavailableError):
        opus.generate("system", "user")
    haiku, _ = claude([_reply("ok", model=HAIKU)], model=HAIKU)
    assert haiku.generate("system", "user") == "ok"


def test_a_rejected_request_starts_no_cooldown(claude):
    """HTTP 400 is about the request, not the service: the next call is sent."""
    model, _ = claude([_bad_request_error(), _reply("ok")])
    with pytest.raises(ModelUnavailableError):
        model.generate("system", "user")
    assert model.generate("system", "user") == "ok"


def test_reset_model_cooldowns_clears_it(claude):
    model, _ = claude([_connection_error(), _reply("ok")])
    with pytest.raises(ModelUnavailableError):
        model.generate("system", "user")
    models_mod.reset_model_cooldowns()
    assert model.generate("system", "user") == "ok"


def test_clients_are_shared_between_models(monkeypatch):
    """One Anthropic client (one connection pool) per key and timeout."""
    import anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    built = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: built.append(kw) or object())
    monkeypatch.setattr(models_mod, "_CLAUDE_CLIENTS", {})
    first, second = ClaudeModel(model=OPUS), ClaudeModel(model=HAIKU)
    assert first._get_client() is second._get_client()
    assert len(built) == 1
