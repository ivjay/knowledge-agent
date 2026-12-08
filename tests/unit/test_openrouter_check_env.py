"""check_env's OpenRouter section: presence only, never the key.

The .env loader is stubbed, the usage counter is a temp file and the live
check (GET /api/v1/key, no model request) runs against an httpx.MockTransport.
"""

from __future__ import annotations

import json

import httpx
import pytest

from qa_agent import check_env as ce
from qa_agent import models as models_mod

SECRET = "sk-or-test-placeholder-1234567890"
DAY = "2026-12-08"


@pytest.fixture
def env(monkeypatch, tmp_path):
    for name in ("OPENROUTER_API_KEY", "Openrouter_API_KEY", "OPENROUTER_MODELS",
                 "OPENROUTER_DAILY_LIMIT", "OPENROUTER_RPM", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("OPENROUTER_USAGE_PATH", str(tmp_path / "openrouter_usage.json"))
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "spend.json"))
    monkeypatch.setattr(ce, "_load_project_env", lambda: None)
    monkeypatch.setattr(models_mod, "_utc_today", lambda: DAY)
    monkeypatch.setattr(ce, "_OPENROUTER_TRANSPORT",
                        httpx.MockTransport(lambda r: pytest.fail("no request without --live")))
    return monkeypatch


def _section(out: str) -> list[str]:
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("OpenRouter") or "OpenRouter (" in ln)
    end = next((i for i in range(start + 2, len(lines)) if lines[i] and not lines[i].startswith(" ")),
               len(lines))
    return lines[start:end]


def test_key_absent_is_a_warning_and_never_fails_the_check(env, capsys):
    ce._report_openrouter(live=False)
    section = "\n".join(_section(capsys.readouterr().out))
    assert "[WARN]" in section and "OPENROUTER_API_KEY" in section
    assert "not set" in section


def test_key_present_shows_presence_models_and_usage_never_the_value(env, capsys, tmp_path):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    env.setenv("OPENROUTER_DAILY_LIMIT", "1000")
    (tmp_path / "openrouter_usage.json").write_text(json.dumps({"days": {DAY: 7}}), encoding="utf-8")
    ce.check_env()
    out = capsys.readouterr().out
    assert SECRET not in out
    section = "\n".join(_section(out))
    assert "[OK]" in section and "value not shown" in section
    for model in ("nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3-ultra-550b-a55b:free",
                  "google/gemma-4-31b-it:free"):
        assert model in section
    assert "7 of 1000" in section
    assert "20 per minute" in section


def test_env_file_key_name_is_accepted(env, capsys):
    env.setenv("Openrouter_API_KEY", SECRET)
    ce._report_openrouter(live=False)
    out = capsys.readouterr().out
    assert "[OK]" in "\n".join(_section(out))
    assert SECRET not in out


def test_check_env_exit_code_ignores_openrouter(env, monkeypatch):
    for name in ("GOOGLE_AI_KEY", "GROQ_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                 "LANGFUSE_HOST"):
        monkeypatch.setenv(name, "v")
    assert ce.check_env() is True


def _key_info(used=3, limit=50) -> dict:
    return {"data": {"label": "x", "is_free_tier": True, "limit": None, "usage": 0,
                     "free_model_daily_requests": {"used": used, "limit": limit,
                                                   "remaining": limit - used}}}


def test_live_check_reads_the_key_endpoint_only(env, capsys):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=_key_info(3, 50))

    env.setattr(ce, "_OPENROUTER_TRANSPORT", httpx.MockTransport(handler))
    ce._report_openrouter(live=True)
    out = capsys.readouterr().out
    assert [(r.method, str(r.url)) for r in seen] == [("GET", "https://openrouter.ai/api/v1/key")]
    assert seen[0].headers["authorization"] == f"Bearer {SECRET}"
    assert "key check passed" in out
    assert "3 of 50" in out
    assert SECRET not in out
    # the check is not a model request: the local counter is untouched
    assert models_mod.openrouter_usage_today()[0] == 0


def test_live_check_reports_a_rejected_key(env, capsys):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    env.setattr(ce, "_OPENROUTER_TRANSPORT", httpx.MockTransport(
        lambda r: httpx.Response(401, json={"error": {"code": 401, "message": "No auth"}})))
    ce._report_openrouter(live=True)
    out = capsys.readouterr().out
    assert "rejected (401)" in out
    assert SECRET not in out


def test_live_check_reports_a_connection_failure(env, capsys):
    env.setenv("OPENROUTER_API_KEY", SECRET)

    def handler(request):
        raise httpx.ConnectError(f"refused {SECRET}")  # even an echoed key is never shown

    env.setattr(ce, "_OPENROUTER_TRANSPORT", httpx.MockTransport(handler))
    ce._report_openrouter(live=True)
    out = capsys.readouterr().out
    assert "could not connect" in out
    assert SECRET not in out


def test_live_check_is_skipped_without_a_key(env, capsys):
    ce._report_openrouter(live=True)
    assert "key check skipped (no key)" in capsys.readouterr().out


def test_live_flag_checks_claude_and_openrouter(env, monkeypatch):
    seen: list[tuple[bool, bool]] = []
    monkeypatch.setattr(ce, "check_env",
                        lambda live=False, openrouter_live=False:
                        seen.append((live, openrouter_live)) or True)
    assert ce.main(["--live"]) == 0
    assert ce.main([]) == 0
    assert seen == [(True, True), (False, False)]


def test_check_env_live_reaches_openrouter_only_when_asked(env, capsys):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    calls: list = []
    env.setattr(ce, "_OPENROUTER_TRANSPORT", httpx.MockTransport(
        lambda r: calls.append(r) or httpx.Response(200, json=_key_info())))
    ce.check_env(live=True)  # the Claude check only (its key is blank here)
    assert calls == []
    ce.check_env(openrouter_live=True)
    assert len(calls) == 1
    assert SECRET not in capsys.readouterr().out
