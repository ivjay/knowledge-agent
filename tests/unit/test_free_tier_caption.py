"""The free-tier model captions name OpenRouter as the last fallback.

runs.controls_caption (the Ask page's owner caption and every page's model
controls) lists the free models: Gemini drafts, Groq checks, and, only when
its key is set, OpenRouter's free models as the last fallback
(models.free_draft_model / free_verify_model add it the same way).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from qa_agent.console import runs


@pytest.fixture
def no_spend(monkeypatch):
    monkeypatch.setattr(runs, "_claude_spend", lambda: SimpleNamespace(
        spent_usd=0.42, cap_usd=3.0, active=True, primary=True, model="claude-opus-5-5"))


def _openrouter(monkeypatch, on: bool):
    # One name only: Windows environment names ignore case, so setting the
    # .env spelling Openrouter_API_KEY would overwrite this one.
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-not-real" if on else "")
    monkeypatch.setenv("OPENROUTER_DAILY_LIMIT", "50")


def _free_cfg():
    return runs.RunConfig(False, "live", "gemini-3.5-flash", "openai/gpt-oss-120b", None, "free")


def _claude_cfg():
    return runs.RunConfig(False, "live", "claude-opus-5-5", "claude-haiku-5-5", None, "claude")


def test_free_caption_names_openrouter_last_when_its_key_is_set(monkeypatch, no_spend):
    _openrouter(monkeypatch, True)
    text = runs.controls_caption(_free_cfg())
    assert "OpenRouter" in text
    assert text.index("gemini-3.5-flash") < text.index("openai/gpt-oss-120b") < text.index("OpenRouter")
    assert "or-test-not-real" not in text


def test_free_caption_leaves_openrouter_out_without_its_key(monkeypatch, no_spend):
    _openrouter(monkeypatch, False)
    assert "OpenRouter" not in runs.controls_caption(_free_cfg())


def test_free_caption_leaves_openrouter_out_when_its_daily_limit_is_zero(monkeypatch, no_spend):
    _openrouter(monkeypatch, True)
    monkeypatch.setenv("OPENROUTER_DAILY_LIMIT", "0")
    assert "OpenRouter" not in runs.controls_caption(_free_cfg())


def test_claude_caption_lists_openrouter_after_gemini_and_groq(monkeypatch, no_spend):
    _openrouter(monkeypatch, True)
    text = runs.controls_caption(_claude_cfg())
    assert text.startswith("Claude Opus 5.5 primary (")
    fallback = text.split("(", 1)[1].split(")", 1)[0]
    names = [n.strip() for n in fallback.removesuffix(" fallback").split("/")]
    assert names[-1].startswith("OpenRouter")
    assert len(names) >= 3


def test_claude_caption_without_openrouter_is_unchanged(monkeypatch, no_spend):
    _openrouter(monkeypatch, False)
    gemini, groq = runs._free_names()
    text = runs.controls_caption(_claude_cfg())
    assert f"({gemini} / {groq} fallback)" in text and "OpenRouter" not in text


def test_free_names_stay_a_pair_and_the_full_chain_adds_openrouter(monkeypatch):
    _openrouter(monkeypatch, True)
    assert len(runs._free_names()) == 2
    chain = runs.free_model_names()
    assert chain[-1] == runs.OPENROUTER_LABEL and len(chain) == 3
    _openrouter(monkeypatch, False)
    assert runs.OPENROUTER_LABEL not in runs.free_model_names()


def test_offline_caption_never_names_openrouter(monkeypatch, no_spend):
    _openrouter(monkeypatch, True)
    cfg = runs.RunConfig(True, "replay", "mock", "mock", None, "free")
    assert "OpenRouter" not in runs.controls_caption(cfg)
