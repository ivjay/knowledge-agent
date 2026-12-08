"""check_env's Claude section (primary model): presence only, never the key.

The .env loader is stubbed and the ledger points at a temp file. The live
auth check runs against a fake client (models.retrieve only).
"""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import pytest

from qa_agent import check_env as ce
from qa_agent import models as models_mod
from qa_agent.models import SpendLedger

SECRET = "sk-test-placeholder-value-1234567890"


@pytest.fixture
def env(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_CHECK_MODEL", "ANTHROPIC_EFFORT", "ANTHROPIC_DAILY_BUDGET_USD",
                 "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_PRICE_IN", "ANTHROPIC_PRICE_OUT",
                 "ANTHROPIC_PRIMARY", "ANTHROPIC_FALLBACK", "QA_AGENT_MOCK_MODELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "spend.json"))
    monkeypatch.setattr(ce, "_load_project_env", lambda: None)
    monkeypatch.setattr(models_mod, "_utc_today", lambda: "2026-12-06")
    return monkeypatch


def _claude_lines(out: str) -> list[str]:
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if "Claude (primary model" in ln)
    return lines[start:]


def test_key_absent_is_reported_and_does_not_fail(env, capsys):
    ce.check_env()
    out = capsys.readouterr().out
    lines = _claude_lines(out)
    key_line = next(ln for ln in lines if "ANTHROPIC_API_KEY" in ln)
    assert "[WARN]" in key_line and "not set" in key_line
    assert "inactive (no key)" in out


def test_key_present_shows_presence_settings_and_spend_never_the_value(env, capsys):
    env.setenv("ANTHROPIC_API_KEY", SECRET)
    env.setenv("ANTHROPIC_DAILY_BUDGET_USD", "2.5")
    ledger = SpendLedger()
    ledger.settle(ledger.reserve(0.0123, cap=10.0), 0.0123)

    ce.check_env()
    out = capsys.readouterr().out

    assert SECRET not in out
    assert SECRET[:12] not in out
    lines = _claude_lines(out)
    assert "[OK]" in next(ln for ln in lines if "ANTHROPIC_API_KEY" in ln)
    assert "ANTHROPIC_PRIMARY  on" in out
    assert "ANTHROPIC_MODEL=claude-opus-5-5" in out
    assert "per-prompt profiles" in out
    assert "$2.50" in out
    assert "$0.0123 of $2.50" in out
    assert "new runs put Claude first" in out


def test_default_budget_is_three_dollars(env, capsys):
    ce.check_env()
    assert "ANTHROPIC_DAILY_BUDGET_USD=$3.00" in capsys.readouterr().out


def test_effort_and_max_tokens_overrides_are_shown(env, capsys):
    env.setenv("ANTHROPIC_EFFORT", "high")
    env.setenv("ANTHROPIC_MAX_TOKENS", "5000")
    ce.check_env()
    out = capsys.readouterr().out
    assert "ANTHROPIC_EFFORT=high" in out and "ANTHROPIC_MAX_TOKENS=5000" in out


def test_low_headroom_says_runs_use_the_free_models(env, capsys):
    env.setenv("ANTHROPIC_API_KEY", SECRET)
    ledger = SpendLedger()
    ledger.settle(ledger.reserve(2.8, cap=3.0), 2.8)
    ce.check_env()
    out = capsys.readouterr().out
    assert "$2.8000 of $3.00" in out
    assert "new runs use the free models" in out


def test_primary_off_and_mock_mode_are_reported(env, capsys):
    env.setenv("ANTHROPIC_API_KEY", SECRET)
    env.setenv("ANTHROPIC_PRIMARY", "0")
    ce.check_env()
    assert "off (ANTHROPIC_PRIMARY)" in capsys.readouterr().out

    env.setenv("QA_AGENT_MOCK_MODELS", "1")
    ce.check_env()
    assert "inactive (mock models forced)" in capsys.readouterr().out


def test_unknown_model_without_prices_warns(env, capsys):
    env.setenv("ANTHROPIC_MODEL", "claude-unknown-9")
    ce.check_env()
    out = capsys.readouterr().out
    assert "No price known for claude-unknown-9" in out


def test_writer_and_check_models_are_both_reported_with_their_prices(env, capsys):
    ce.check_env()
    lines = _claude_lines(capsys.readouterr().out)
    writer = next(ln for ln in lines if "ANTHROPIC_MODEL=" in ln)
    checker = next(ln for ln in lines if "ANTHROPIC_CHECK_MODEL=" in ln)
    assert "claude-opus-5-5" in writer and "writes answers" in writer
    assert "claude-haiku-5-5" in checker and "plan" in checker and "final check" in checker
    out = "\n".join(lines)
    assert "Price claude-opus-5-5: $4 in / $20 out per 1M tokens" in out
    assert "Price claude-haiku-5-5: $0.1 in / $0.5 out per 1M tokens" in out
    assert "$0.5 / $2.5 above 100K prompt tokens" in out


def test_check_model_from_the_environment_is_reported(env, capsys):
    env.setenv("ANTHROPIC_CHECK_MODEL", "claude-sonnet-5-5")
    ce.check_env()
    out = capsys.readouterr().out
    assert "ANTHROPIC_CHECK_MODEL=claude-sonnet-5-5" in out
    assert "claude-sonnet-5-5: $2 in / $10 out per 1M tokens" in out


def test_env_prices_are_shown_for_the_writer_only(env, capsys):
    env.setenv("ANTHROPIC_MODEL", "claude-unknown-9")
    env.setenv("ANTHROPIC_CHECK_MODEL", "claude-unknown-8")
    env.setenv("ANTHROPIC_PRICE_IN", "1")
    env.setenv("ANTHROPIC_PRICE_OUT", "2")
    ce.check_env()
    out = capsys.readouterr().out
    assert "claude-unknown-9: $1 in / $2 out per 1M tokens (ANTHROPIC_PRICE_IN/_OUT)" in out
    assert "No price known for claude-unknown-8" in out
    assert "No price known for claude-unknown-9" not in out


def test_corrupt_ledger_warns(env, capsys, tmp_path):
    (tmp_path / "spend.json").write_text("{nope", encoding="utf-8")
    ce.check_env()
    assert "ledger unusable" in capsys.readouterr().out


def test_claude_section_never_changes_the_exit_code(env):
    for name in ce.REQUIRED_KEYS:
        env.setenv(name[0], "x")
    env.setenv("ANTHROPIC_MODEL", "claude-unknown-9")
    assert ce.main([]) == 0


class _FakeModels:
    def __init__(self, calls, error=None):
        self.calls = calls
        self.error = error

    def retrieve(self, model):
        self.calls.append(model)
        if self.error:
            raise self.error
        return SimpleNamespace(id=model)


def _fake_client_factory(calls, error=None):
    def factory(**kwargs):
        assert "api_key" in kwargs
        return SimpleNamespace(
            models=_FakeModels(calls, error),
            messages=SimpleNamespace(create=lambda **k: pytest.fail("no tokens may be spent")),
        )
    return factory


def test_live_check_uses_models_retrieve_only(env, capsys):
    env.setenv("ANTHROPIC_API_KEY", SECRET)
    calls: list = []
    env.setattr(anthropic, "Anthropic", _fake_client_factory(calls))
    ce.check_env(live=True)
    out = capsys.readouterr().out
    assert calls == ["claude-opus-5-5", "claude-haiku-5-5"], "writer and check model"
    assert "auth check passed" in out
    assert SECRET not in out


def test_live_check_reports_a_rejected_key(env, capsys):
    import httpx2

    env.setenv("ANTHROPIC_API_KEY", SECRET)
    request = httpx2.Request("GET", "https://api.anthropic.test/v1/models/x")
    err = anthropic.AuthenticationError(
        "invalid key", response=httpx2.Response(401, request=request), body=None
    )
    env.setattr(anthropic, "Anthropic", _fake_client_factory([], err))
    ce.check_env(live=True)
    out = capsys.readouterr().out
    assert "rejected (401)" in out
    assert SECRET not in out


def test_live_check_is_skipped_without_flag_or_key(env, capsys):
    env.setattr(anthropic, "Anthropic", lambda **k: pytest.fail("no client without --live"))
    ce.check_env()
    ce.check_env(live=True)  # no key: skipped
    assert "auth check skipped (no key)" in capsys.readouterr().out
