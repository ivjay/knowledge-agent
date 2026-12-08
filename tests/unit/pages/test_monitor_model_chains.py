"""Monitor's model lines name OpenRouter as the last free fallback.

monitor._model_chains shows the draft and verify chains a live run started
now would use. Its free part comes from runs.free_model_names() (the same
list the Ask caption uses), so OpenRouter's free models appear last only
while its key is set and its daily limit is above zero.
"""

from __future__ import annotations

from types import SimpleNamespace

from qa_agent.console import runs
from qa_agent.console._pages import monitor


def _openrouter(monkeypatch, on: bool):
    # One name only: Windows environment names ignore case.
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-not-real" if on else "")
    monkeypatch.setenv("OPENROUTER_DAILY_LIMIT", "50")


def _claude_first():
    return SimpleNamespace(primary=True, model="claude-opus-5-5")


def test_free_chains_end_with_openrouter_when_its_key_is_set(monkeypatch):
    _openrouter(monkeypatch, True)
    gemini, groq = runs._free_names()
    draft, verify = monitor._model_chains(None)
    assert draft == f"{gemini}, then {runs.OPENROUTER_LABEL}"
    assert verify == f"{groq}, then {runs.OPENROUTER_LABEL}"


def test_free_chains_leave_openrouter_out_without_its_key(monkeypatch):
    _openrouter(monkeypatch, False)
    gemini, groq = runs._free_names()
    assert monitor._model_chains(None) == (gemini, groq)


def test_claude_chains_end_with_openrouter_when_its_key_is_set(monkeypatch):
    _openrouter(monkeypatch, True)
    gemini, groq = runs._free_names()
    claude = runs.claude_label("claude-opus-5-5")
    draft, verify = monitor._model_chains(_claude_first())
    assert draft == f"{claude}, then {gemini}, then {runs.OPENROUTER_LABEL}"
    assert verify == f"{claude}, then {groq}, then {runs.OPENROUTER_LABEL}"


def test_claude_chains_unchanged_without_openrouter(monkeypatch):
    _openrouter(monkeypatch, False)
    gemini, groq = runs._free_names()
    claude = runs.claude_label("claude-opus-5-5")
    assert monitor._model_chains(_claude_first()) == (f"{claude}, then {gemini}", f"{claude}, then {groq}")


def test_zero_daily_limit_leaves_openrouter_out(monkeypatch):
    _openrouter(monkeypatch, True)
    monkeypatch.setenv("OPENROUTER_DAILY_LIMIT", "0")
    gemini, groq = runs._free_names()
    assert monitor._model_chains(None) == (gemini, groq)
