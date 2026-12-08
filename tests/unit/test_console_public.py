"""The fully public app (C2, C5): navigation for visitors and the owner,
the Claude unlock box in the sidebar, the owner password on a host without
the env flag, and the free tier as the default for a visitor's runs.

Offline: conftest.recorded_run (temp database, mock models unless a test
turns them off; no model client is ever built, and no network is called).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from qa_agent.console import access, nav, runs
from qa_agent.models import MockModel

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "qa_agent" / "console" / "app.py"
CLAUDE_PW = "claude-test-placeholder"
OWNER_PW = "owner-test-placeholder"
NEW_QUESTION = "How do free-tier public answers get checked in this test?"


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A hosted app: no owner flag, both passwords set, a temp quota file."""
    monkeypatch.setenv("QA_CONSOLE_OWNER", "")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", CLAUDE_PW)
    monkeypatch.setenv("QA_OWNER_PASSWORD", OWNER_PW)
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(tmp_path / "quota.db"))


@pytest.fixture
def nav_spy(monkeypatch):
    """Records which navigation app.py built: "public" or "owner"."""
    calls: list[str] = []
    public, sections = nav.public_pages, nav.sections
    monkeypatch.setattr(nav, "public_pages", lambda *a, **k: calls.append("public") or public(*a, **k))
    monkeypatch.setattr(nav, "sections", lambda *a, **k: calls.append("owner") or sections(*a, **k))
    return calls


# --- the registry -------------------------------------------------------------------


def test_public_pages_are_ask_and_faq(monkeypatch):
    built: list[str] = []
    monkeypatch.setattr(nav, "page_for", lambda path, **k: built.append(path) or path)
    assert nav.public_pages() == ["demo", "faq"]
    assert nav.PUBLIC_PAGES == ("demo", "faq")


def test_owner_sections_include_faq():
    paths = [p for pages in nav.SECTION_PAGES.values() for p in pages]
    assert "faq" in paths and "demo" in paths and "review" in paths
    assert sorted(paths) == sorted(nav.MODULES)  # every page once


def test_faq_is_a_registered_page():
    assert nav.MODULES["faq"] == "faq"
    assert nav.TITLES["faq"] == "FAQ" and nav.ICONS["faq"] and nav.HELP["faq"]
    assert "faq" in nav.RUNNERS and "faq" in nav.READING


# --- the shell ----------------------------------------------------------------------


def test_public_shell_has_the_unlock_box(recorded_run, host, nav_spy):
    at = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert nav_spy[-1] == "public"
    assert at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).value == ""


def test_owner_password_opens_the_workbench_on_the_host(recorded_run, host, nav_spy):
    at = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
    at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).set_value(OWNER_PW)
    at.sidebar.button(key=access.UNLOCK_BUTTON_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert nav_spy[-1] == "owner"
    assert at.sidebar.button(key=access.LOCK_BUTTON_KEY)
    at.sidebar.button(key=access.LOCK_BUTTON_KEY).click().run()
    assert nav_spy[-1] == "public"


def test_claude_password_keeps_public_navigation(recorded_run, host, nav_spy):
    at = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
    at.sidebar.text_input(key=access.UNLOCK_INPUT_KEY).set_value(CLAUDE_PW)
    at.sidebar.button(key=access.UNLOCK_BUTTON_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert nav_spy[-1] == "public"
    assert "Using Claude" in " ".join(c.value for c in at.sidebar.caption)


def test_env_owner_gets_every_page(recorded_run, host, nav_spy, monkeypatch):
    # local use: QA_CONSOLE_OWNER=1 counts only while no password is configured
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert nav_spy[-1] == "owner"


# --- the visitor's tier -------------------------------------------------------------


def _tier_spy(monkeypatch) -> list[str]:
    """runs.tier_models records each tier asked for and returns mock models."""
    tiers: list[str] = []

    def fake(tier):
        tiers.append(tier)
        return MockModel("mock-draft"), MockModel("mock-verify")

    monkeypatch.setattr(runs, "tier_models", fake)
    return tiers


@pytest.fixture
def live_keys(monkeypatch):
    """Free model keys present and mock models off, so a live run is the default.
    Sources stay on replay (no network)."""
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    monkeypatch.setenv("GOOGLE_AI_KEY", "test-placeholder")
    monkeypatch.setenv("GROQ_API_KEY", "test-placeholder")
    from qa_agent.harness.replay import ReplayableServer
    from qa_agent.servers.scholar import server

    monkeypatch.setattr(runs, "build_scholar", lambda cfg: ReplayableServer(server, mode="replay"))


def test_demo_uses_the_free_tier_in_public_mode(recorded_run, host, live_keys, page_script, monkeypatch):
    tiers = _tier_spy(monkeypatch)
    at = page_script("demo", timeout=120).run()
    at.text_input(key="demo_question").set_value(NEW_QUESTION)
    at.button(key="demo_submit").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert tiers and set(tiers) == {"free"}


def test_env_owner_flag_is_ignored_on_a_host_with_passwords(recorded_run, host, nav_spy, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert nav_spy[-1] == "public"


def test_demo_uses_claude_for_the_env_owner(recorded_run, host, live_keys, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    monkeypatch.setenv("CLAUDE_ACCESS_PASSWORD", "")
    monkeypatch.setenv("QA_OWNER_PASSWORD", "")
    tiers = _tier_spy(monkeypatch)
    at = page_script("demo", timeout=120).run()
    at.text_input(key="demo_question").set_value(NEW_QUESTION)
    at.button(key="demo_submit").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert tiers and set(tiers) == {"claude"}


# --- runs.build_models --------------------------------------------------------------


def test_build_models_takes_a_tier(monkeypatch):
    monkeypatch.setenv("QA_AGENT_MOCK_MODELS", "1")
    draft, verify = runs.build_models("free")
    assert (draft.name(), verify.name()) == ("mock-draft", "mock-verify")


def test_build_models_free_tier_never_builds_claude(monkeypatch):
    from qa_agent import models as models_mod

    def _refuse(self, *a, **k):
        raise AssertionError("ClaudeModel built for the free tier")

    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    monkeypatch.setattr(models_mod.ClaudeModel, "__init__", _refuse)
    draft, verify = runs.build_models("free")
    assert draft.name() == "gemini-3.5-flash" and verify.name() == "openai/gpt-oss-120b"
    cfg = runs.RunConfig(offline=False, scholar_mode="replay", draft_name="", verify_name="",
                         forced_offline_reason=None, tier="free")
    assert runs.build_models(cfg)[1].name() == "openai/gpt-oss-120b"


def test_build_models_resolves_the_session_tier(monkeypatch):
    tiers = _tier_spy(monkeypatch)
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    monkeypatch.setattr(access, "current_tier", lambda state=None: "free")
    cfg = runs.RunConfig(offline=False, scholar_mode="replay", draft_name="", verify_name="",
                         forced_offline_reason=None)
    runs.build_models(cfg)
    assert tiers == ["free"]


def test_offline_config_never_asks_for_a_tier(monkeypatch):
    tiers = _tier_spy(monkeypatch)
    cfg = runs.RunConfig(offline=True, scholar_mode="replay", draft_name="", verify_name="",
                         forced_offline_reason=None, tier="claude")
    draft, _ = runs.build_models(cfg)
    assert draft.name() == "mock-draft" and tiers == []
