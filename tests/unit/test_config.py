"""Tests for configuration loading."""

from qa_agent.config import get_settings, LangfuseConfig, ControlConfig, Settings


def test_settings_loads():
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert isinstance(settings.langfuse, LangfuseConfig)
    assert isinstance(settings.control, ControlConfig)


def test_publishing_settings_are_only_a_transitional_shim():
    """Pure question answering: nothing is ever posted. The publish settings
    stay only until graph.publish_target() is removed (engineer B); once it
    is, this test fails and the TRANSITIONAL block in config.py goes too."""
    import qa_agent.graph as graph

    if hasattr(graph, "publish_target"):
        return
    import qa_agent.config as config

    assert not hasattr(config, "PUBLISH_TARGETS"), "delete config.py's TRANSITIONAL block"
    assert not hasattr(get_settings().control, "publish_target")


def test_kill_switch_defaults_off():
    settings = get_settings()
    assert settings.control.kill_switch is False


def test_all_sources_enabled_by_default():
    settings = get_settings()
    for source, enabled in settings.control.sources_enabled.items():
        assert enabled is True, f"Source {source} should be enabled by default"


# --- environment-driven controls ----------------------------------------------

import pytest

_CONTROL_VARS = ("KILL_SWITCH", "SOURCES_DISABLED", "RETRIEVE_TOP_K")


@pytest.fixture(autouse=True)
def _clean_control_env(monkeypatch):
    for name in _CONTROL_VARS:
        monkeypatch.delenv(name, raising=False)


def test_control_defaults_are_safe():
    control = get_settings().control
    assert control.kill_switch is False
    assert control.retrieve_top_k == 12
    assert all(control.sources_enabled.values())


def test_control_config_plain_constructor_still_gives_defaults():
    control = ControlConfig()
    assert control.kill_switch is False
    assert control.retrieve_top_k == 12


def test_kill_switch_from_env(monkeypatch):
    monkeypatch.setenv("KILL_SWITCH", "1")
    assert get_settings().control.kill_switch is True
    monkeypatch.setenv("KILL_SWITCH", "true")
    assert get_settings().control.kill_switch is True
    monkeypatch.setenv("KILL_SWITCH", "0")
    assert get_settings().control.kill_switch is False
    monkeypatch.setenv("KILL_SWITCH", "banana")
    assert get_settings().control.kill_switch is False


def test_get_settings_reflects_env_at_call_time(monkeypatch):
    assert get_settings().control.kill_switch is False
    monkeypatch.setenv("KILL_SWITCH", "1")
    assert get_settings().control.kill_switch is True
    monkeypatch.delenv("KILL_SWITCH")
    assert get_settings().control.kill_switch is False


def test_retrieve_top_k_from_env(monkeypatch):
    monkeypatch.setenv("RETRIEVE_TOP_K", "7")
    assert get_settings().control.retrieve_top_k == 7
    monkeypatch.setenv("RETRIEVE_TOP_K", "0")
    assert get_settings().control.retrieve_top_k == 12
    monkeypatch.setenv("RETRIEVE_TOP_K", "lots")
    assert get_settings().control.retrieve_top_k == 12


def test_sources_disabled_parsing(monkeypatch):
    monkeypatch.setenv("SOURCES_DISABLED", " arxiv, Wikipedia ,,core ")
    enabled = get_settings().control.sources_enabled
    assert enabled["arxiv"] is False
    assert enabled["wikipedia"] is False
    assert enabled["core"] is False
    assert enabled["openalex"] is True
    assert enabled["semantic_scholar"] is True
    assert enabled["europe_pmc"] is True
    assert enabled["crossref"] is True
    assert enabled["google_factcheck"] is True


def test_sources_disabled_unknown_names_are_ignored(monkeypatch):
    monkeypatch.setenv("SOURCES_DISABLED", "nonsense,arxiv")
    enabled = get_settings().control.sources_enabled
    assert "nonsense" not in enabled
    assert enabled["arxiv"] is False
    assert sum(1 for v in enabled.values() if not v) == 1


def test_sources_disabled_empty_means_all_enabled(monkeypatch):
    monkeypatch.setenv("SOURCES_DISABLED", "")
    assert all(get_settings().control.sources_enabled.values())


def test_db_path_from_qa_agent_db_path(monkeypatch, tmp_path):
    from qa_agent.config import PROJECT_ROOT, get_settings
    target = tmp_path / "other" / "qa.db"
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(target))
    assert get_settings().db_path == target
    monkeypatch.setenv("QA_AGENT_DB_PATH", "  ")
    assert get_settings().db_path == PROJECT_ROOT / "data" / "qa_agent.db"
    monkeypatch.delenv("QA_AGENT_DB_PATH")
    assert get_settings().db_path == PROJECT_ROOT / "data" / "qa_agent.db"


def test_store_and_index_follow_qa_agent_db_path(monkeypatch, tmp_path):
    from qa_agent.evidence.store import EvidenceStore
    target = tmp_path / "moved" / "qa.db"
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(target))
    store = EvidenceStore()
    try:
        store.create_run("q")
    finally:
        store.close()
    assert target.exists()


# --- Claude primary: budget, flag and per-prompt call profiles -----------------------

from qa_agent.config import (  # noqa: E402
    CLAUDE_CALL_PROFILES,
    CLAUDE_RUN_RESERVE_USD,
    DEFAULT_CLAUDE_PROFILE,
    AnthropicConfig,
    claude_call_profile,
)

_CLAUDE_VARS = ("ANTHROPIC_PRIMARY", "ANTHROPIC_FALLBACK", "ANTHROPIC_EFFORT",
                "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_DAILY_BUDGET_USD")


@pytest.fixture
def claude_env(monkeypatch):
    for name in _CLAUDE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-placeholder-not-a-real-key")
    return monkeypatch


def test_claude_budget_defaults_to_three_dollars(claude_env):
    assert AnthropicConfig.from_env().daily_budget_usd == pytest.approx(3.00)
    assert AnthropicConfig().daily_budget_usd == pytest.approx(3.00)
    assert CLAUDE_RUN_RESERVE_USD == pytest.approx(0.25)


@pytest.mark.parametrize("raw, enabled", [
    ("0", False), ("off", False), ("false", False), ("no", False),
    ("1", True), ("on", True), ("", True), ("garbage", True),
])
def test_anthropic_primary_flag(claude_env, raw, enabled):
    claude_env.setenv("ANTHROPIC_PRIMARY", raw)
    cfg = AnthropicConfig.from_env()
    assert cfg.primary_enabled is enabled
    assert cfg.active is enabled


def test_primary_is_on_by_default_when_the_key_is_set(claude_env):
    cfg = AnthropicConfig.from_env()
    assert cfg.primary_enabled is True and cfg.active is True


def test_legacy_fallback_flag_still_switches_claude_off(claude_env):
    claude_env.setenv("ANTHROPIC_FALLBACK", "0")
    assert AnthropicConfig.from_env().active is False
    # ANTHROPIC_PRIMARY wins when both are set.
    claude_env.setenv("ANTHROPIC_PRIMARY", "1")
    assert AnthropicConfig.from_env().active is True


def test_effort_and_max_tokens_override_only_when_set(claude_env):
    cfg = AnthropicConfig.from_env()
    assert cfg.effort is None and cfg.max_tokens is None
    claude_env.setenv("ANTHROPIC_EFFORT", "HIGH")
    claude_env.setenv("ANTHROPIC_MAX_TOKENS", "5000")
    cfg = AnthropicConfig.from_env()
    assert cfg.effort == "high" and cfg.max_tokens == 5000
    claude_env.setenv("ANTHROPIC_EFFORT", "bogus")
    claude_env.setenv("ANTHROPIC_MAX_TOKENS", "100")  # below 1024
    cfg = AnthropicConfig.from_env()
    assert cfg.effort is None and cfg.max_tokens is None


def test_call_profiles_match_the_cost_model():
    # Check caps (Haiku) at least twice the largest replies seen live on
    # 2026-12-09, thinking included (tests/unit/test_speed_limits.py).
    expected = {
        "plan": (3000, "low"), "draft": (3000, "medium"), "claim_split": (6000, "low"),
        "support_check": (3000, "low"), "support_batch": (4000, "low"),
        "support_all": (8000, "low"), "relevance": (2000, "low"), "final_check": (3000, "low"),
        "explain": (3000, "low"), "quiz": (2500, "low"), "guidance": (2000, "low"),
        "roadmap": (1500, "low"), "quiz_judge": (1500, "low"),
    }
    for name, (max_tokens, effort) in expected.items():
        profile = CLAUDE_CALL_PROFILES[name]
        assert (profile.max_tokens, profile.effort) == (max_tokens, effort), name
        assert claude_call_profile(name) == profile


def test_unknown_prompt_names_get_the_default_profile():
    assert (DEFAULT_CLAUDE_PROFILE.max_tokens, DEFAULT_CLAUDE_PROFILE.effort) == (2000, "low")
    assert claude_call_profile("no_such_prompt") == DEFAULT_CLAUDE_PROFILE
    assert claude_call_profile(None) == DEFAULT_CLAUDE_PROFILE
