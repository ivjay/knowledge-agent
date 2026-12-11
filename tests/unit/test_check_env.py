"""Tests for ``qa_agent.check_env`` against a controlled environment.

The .env loader is stubbed so the report reflects only what the test sets.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qa_agent import check_env as ce

REQUIRED = ["GOOGLE_AI_KEY", "GROQ_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"]
TRACKED = REQUIRED + [
    "OPENALEX_API_KEY",
    "OPENALEX_DAILY_BUDGET",
    "SEMANTIC_SCHOLAR_API_KEY",
    "CORE_API_KEY",
    "CROSSREF_MAILTO",
    "QA_AGENT_MOCK_MODELS",
    "GEMINI_FALLBACK_MODELS",
    "GEMINI_COOLDOWN_SECONDS",
]


@pytest.fixture
def clean_env(monkeypatch):
    """Empty every tracked variable and disable the .env loader."""
    for name in TRACKED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ce, "_load_project_env", lambda: None)
    return monkeypatch


def _set_required(monkeypatch):
    for name in REQUIRED:
        monkeypatch.setenv(name, f"value-for-{name}")


def _lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def _line_for(lines: list[str], key: str) -> str:
    matches = [ln for ln in lines if key in ln]
    assert matches, f"no report line mentions {key}"
    return matches[0]


# ---------------------------------------------------------------------------
# Loader location
# ---------------------------------------------------------------------------


def test_loader_reads_env_from_project_root_not_cwd(monkeypatch, tmp_path):
    seen: list[Path] = []
    monkeypatch.setattr(ce, "load_dotenv", lambda path, **kw: seen.append(Path(path)) or True)
    # A stand-in project root with its own .env: a checkout has none (CI).
    root, cwd = tmp_path / "project", tmp_path / "elsewhere"
    root.mkdir()
    cwd.mkdir()
    (root / ".env").write_text("", encoding="utf-8")
    (cwd / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(ce, "PROJECT_ROOT", root)
    monkeypatch.chdir(cwd)

    ce._load_project_env()

    assert seen == [root / ".env"]


# ---------------------------------------------------------------------------
# Report content and exit code
# ---------------------------------------------------------------------------


def test_all_required_present_reports_ok_and_exit_zero(clean_env, capsys):
    _set_required(clean_env)
    clean_env.setenv("CROSSREF_MAILTO", "someone@example.org")

    ok = ce.check_env()
    lines = _lines(capsys)

    assert ok is True
    for key in REQUIRED:
        assert "[OK]" in _line_for(lines, key)
    assert "[OK]" in _line_for(lines, "CROSSREF_MAILTO")
    assert "[MISSING]" not in "\n".join(lines)
    assert ce.main() == 0


def test_missing_required_key_reports_missing_and_exit_one(clean_env, capsys):
    _set_required(clean_env)
    clean_env.delenv("GROQ_API_KEY")

    ok = ce.check_env()
    lines = _lines(capsys)

    assert ok is False
    assert "[MISSING]" in _line_for(lines, "GROQ_API_KEY")
    assert "[OK]" in _line_for(lines, "GOOGLE_AI_KEY")
    assert ce.main() == 1


def test_optional_sources_listed_as_warn_when_absent(clean_env, capsys):
    _set_required(clean_env)

    ce.check_env()
    lines = _lines(capsys)

    for key in ("CORE_API_KEY", "OPENALEX_DAILY_BUDGET"):
        assert "[WARN]" in _line_for(lines, key), key


def test_optional_sources_listed_as_ok_when_set(clean_env, capsys):
    _set_required(clean_env)
    clean_env.setenv("CORE_API_KEY", "k")
    clean_env.setenv("OPENALEX_DAILY_BUDGET", "900")

    ce.check_env()
    lines = _lines(capsys)

    for key in ("CORE_API_KEY", "OPENALEX_DAILY_BUDGET"):
        assert "[OK]" in _line_for(lines, key), key


def test_empty_crossref_mailto_warns_loudly_but_does_not_fail(clean_env, capsys):
    _set_required(clean_env)
    clean_env.setenv("CROSSREF_MAILTO", "   ")

    ok = ce.check_env()
    out = capsys.readouterr().out

    assert ok is True
    line = next(ln for ln in out.splitlines() if "CROSSREF_MAILTO" in ln)
    assert "[WARN]" in line
    assert "polite pool" in out
    assert "CLAUDE.md" in out


def test_mock_models_flag_reported_as_info(clean_env, capsys):
    _set_required(clean_env)
    clean_env.setenv("QA_AGENT_MOCK_MODELS", "1")

    ce.check_env()
    lines = _lines(capsys)

    line = _line_for(lines, "QA_AGENT_MOCK_MODELS")
    assert "[INFO]" in line
    assert "mock" in line.lower()


def test_mock_models_unset_reported_as_live(clean_env, capsys):
    _set_required(clean_env)

    ce.check_env()
    lines = _lines(capsys)

    line = _line_for(lines, "QA_AGENT_MOCK_MODELS")
    assert "[INFO]" in line
    assert "live" in line.lower()


def test_gemini_settings_reported_as_info_with_defaults(clean_env, capsys):
    _set_required(clean_env)
    clean_env.setenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash")

    ce.check_env()
    lines = _lines(capsys)

    fallback = _line_for(lines, "GEMINI_FALLBACK_MODELS")
    assert "[INFO]" in fallback
    assert "gemini-3.5-flash-lite,gemini-2.5-flash" in fallback
    cooldown = _line_for(lines, "GEMINI_COOLDOWN_SECONDS")
    assert "[INFO]" in cooldown
    assert "300" in cooldown  # default when unset


def test_check_env_runs_loader_once(clean_env, capsys):
    calls = []
    clean_env.setattr(ce, "_load_project_env", lambda: calls.append(1))
    _set_required(clean_env)

    ce.check_env()

    assert calls == [1]


def test_no_publishing_keys_are_checked(clean_env, capsys):
    """Pure question answering: nothing is posted, so no Bluesky or X keys."""
    _set_required(clean_env)
    ce.check_env()
    out = capsys.readouterr().out
    import re

    for key in ("BLUESKY_HANDLE", "X_API_KEY", "X_ACCESS_TOKEN"):
        assert not re.search(rf"{key}", out), key
