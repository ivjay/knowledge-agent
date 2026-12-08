"""OpenRouter settings (config.OpenRouterConfig, config.openrouter_api_key).

The key is read from OPENROUTER_API_KEY or, failing that, the name the .env
uses (Openrouter_API_KEY). The config holds presence only, never the value.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qa_agent import config as cfg_mod
from qa_agent.config import (
    DEFAULT_OPENROUTER_DAILY_LIMIT,
    DEFAULT_OPENROUTER_MODELS,
    OpenRouterConfig,
    openrouter_api_key,
)

SECRET = "sk-or-test-placeholder-0000000000"
ENV_NAMES = (
    "OPENROUTER_API_KEY", "Openrouter_API_KEY", "OPENROUTER_MODELS", "OPENROUTER_DAILY_LIMIT",
    "OPENROUTER_RPM", "OPENROUTER_USAGE_PATH", "OPENROUTER_TIMEOUT_S",
    "OPENROUTER_REASONING_EFFORT",
)


@pytest.fixture
def env(monkeypatch):
    # Blank rather than delete: a later load_dotenv never overrides a set variable.
    for name in ENV_NAMES:
        monkeypatch.setenv(name, "")
    return monkeypatch


def test_defaults(env):
    cfg = OpenRouterConfig.from_env()
    assert cfg.key_present is False
    assert cfg.models == DEFAULT_OPENROUTER_MODELS == (
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "google/gemma-4-31b-it:free",
    )
    assert cfg.daily_limit == DEFAULT_OPENROUTER_DAILY_LIMIT == 50
    assert cfg.rpm == 20
    assert cfg.usage_path == cfg_mod.PROJECT_ROOT / "data" / "openrouter_usage.json"
    assert cfg.timeout_s > 0
    assert cfg.available is False


def test_env_overrides(env, tmp_path):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    env.setenv("OPENROUTER_MODELS", " a/b:free , ,c/d:free,a/b:free ")
    env.setenv("OPENROUTER_DAILY_LIMIT", "1000")
    env.setenv("OPENROUTER_RPM", "10")
    env.setenv("OPENROUTER_USAGE_PATH", str(tmp_path / "u.json"))
    env.setenv("OPENROUTER_TIMEOUT_S", "15")
    cfg = OpenRouterConfig.from_env()
    assert cfg.key_present is True and cfg.available is True
    assert cfg.models == ("a/b:free", "c/d:free")  # trimmed, blanks and repeats dropped
    assert cfg.daily_limit == 1000
    assert cfg.rpm == 10
    assert cfg.usage_path == Path(tmp_path / "u.json")
    assert cfg.timeout_s == 15.0


@pytest.mark.parametrize("raw", ["-1", "lots", "1.5"])
def test_invalid_daily_limit_falls_back_to_the_default(env, raw):
    env.setenv("OPENROUTER_DAILY_LIMIT", raw)
    assert OpenRouterConfig.from_env().daily_limit == 50


def test_zero_daily_limit_turns_openrouter_off(env):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    env.setenv("OPENROUTER_DAILY_LIMIT", "0")
    cfg = OpenRouterConfig.from_env()
    assert cfg.daily_limit == 0 and cfg.available is False


@pytest.mark.parametrize("raw", ["0", "-3", "x", "inf"])
def test_invalid_rpm_and_timeout_fall_back(env, raw):
    env.setenv("OPENROUTER_RPM", raw)
    env.setenv("OPENROUTER_TIMEOUT_S", raw)
    cfg = OpenRouterConfig.from_env()
    assert cfg.rpm == 20
    assert cfg.timeout_s == cfg_mod.DEFAULT_OPENROUTER_TIMEOUT_S


def test_blank_models_env_keeps_the_defaults(env):
    env.setenv("OPENROUTER_MODELS", " , ")
    assert OpenRouterConfig.from_env().models == DEFAULT_OPENROUTER_MODELS


def test_repr_never_holds_the_key(env):
    env.setenv("OPENROUTER_API_KEY", SECRET)
    assert SECRET not in repr(OpenRouterConfig.from_env())


# --- key aliasing (a mapping stands in for the environment: Windows env names
# are case-insensitive, so both spellings cannot be set there at once) --------


def test_key_upper_case_name():
    assert openrouter_api_key({"OPENROUTER_API_KEY": f" {SECRET} "}) == SECRET


def test_key_env_file_name():
    assert openrouter_api_key({"Openrouter_API_KEY": SECRET}) == SECRET


def test_upper_case_name_wins_when_both_are_set():
    env = {"OPENROUTER_API_KEY": "upper-key", "Openrouter_API_KEY": "mixed-key"}
    assert openrouter_api_key(env) == "upper-key"


def test_blank_upper_case_name_falls_through_to_the_other():
    env = {"OPENROUTER_API_KEY": "  ", "Openrouter_API_KEY": "mixed-key"}
    assert openrouter_api_key(env) == "mixed-key"


def test_no_key():
    assert openrouter_api_key({}) == ""


def test_key_from_the_process_environment(env):
    env.setenv("Openrouter_API_KEY", SECRET)
    assert openrouter_api_key() == SECRET
    assert OpenRouterConfig.from_env().key_present is True
