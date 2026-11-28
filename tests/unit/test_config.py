"""Tests for configuration loading."""

from qa_agent.config import get_settings, LangfuseConfig, ControlConfig, Settings


def test_settings_loads():
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert isinstance(settings.langfuse, LangfuseConfig)
    assert isinstance(settings.control, ControlConfig)


def test_default_publish_target_is_dry_run():
    settings = get_settings()
    assert settings.control.publish_target == "dry_run"


def test_kill_switch_defaults_off():
    settings = get_settings()
    assert settings.control.kill_switch is False


def test_all_sources_enabled_by_default():
    settings = get_settings()
    for source, enabled in settings.control.sources_enabled.items():
        assert enabled is True, f"Source {source} should be enabled by default"
