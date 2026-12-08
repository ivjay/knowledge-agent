"""Configuration loaded from environment variables.

The control switches (plan, "Test environment > Control") live here, outside
the model's reach, and are read from the environment every time
get_settings() is called:

- KILL_SWITCH       1/true/yes/on or 0/false/no/off (default off)
- SOURCES_DISABLED  comma-separated source names   (default none)
- RETRIEVE_TOP_K    positive integer               (default 12)

QA_AGENT_DB_PATH (optional) moves the SQLite database (and the chroma
directory beside it); page tests point the console at a temp database.

Claude (AnthropicConfig) is the primary model for every call, with Gemini
(draft-type calls) or Groq (verify-type calls) as the fallback, within a
daily spend cap:

- ANTHROPIC_API_KEY           presence only is read here (never stored)
- ANTHROPIC_PRIMARY           default on when the key is set; 0/off/false/no
                              disables (the older name ANTHROPIC_FALLBACK is
                              read when ANTHROPIC_PRIMARY is unset)
- ANTHROPIC_MODEL             default claude-opus-5-5
- ANTHROPIC_EFFORT            low | medium | high | xhigh | max; overrides the
                              per-prompt profile only when set
- ANTHROPIC_DAILY_BUDGET_USD  non-negative float (default 3.00; 0 = never call)
- ANTHROPIC_MAX_TOKENS        reply cap incl. thinking, >= 1024; overrides the
                              per-prompt profile only when set
- ANTHROPIC_PRICE_IN/_OUT     USD per 1M tokens; needed for a model id the
                              built-in price table does not know
- ANTHROPIC_SPEND_PATH        spend ledger (default data/anthropic_spend.json)

An invalid value falls back to the safe default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_env() -> None:
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)

    # Langfuse SDK reads LANGFUSE_HOST; map LANGFUSE_BASE_URL if set
    if not os.getenv("LANGFUSE_HOST") and os.getenv("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL")


_load_env()


@dataclass(frozen=True)
class LangfuseConfig:
    public_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    secret_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    host: str = field(default_factory=lambda: os.getenv("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000")))

    @property
    def is_configured(self) -> bool:
        return bool(self.public_key and self.secret_key)


# --- control switches -----------------------------------------------------------


DEFAULT_KILL_SWITCH = False
DEFAULT_RETRIEVE_TOP_K = 12

# Every source the pipeline knows, all enabled unless SOURCES_DISABLED lists them.
SOURCE_NAMES = (
    "openalex",
    "semantic_scholar",
    "europe_pmc",
    "core",
    "crossref",
    "google_factcheck",
    "arxiv",
    "wikipedia",
)

_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off", ""})


def _default_sources_enabled() -> dict[str, bool]:
    return {name: True for name in SOURCE_NAMES}


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = (os.getenv(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE_WORDS:
        return True
    if value in _FALSE_WORDS:
        return False
    return default


def parse_sources_disabled(raw: str | None) -> dict[str, bool]:
    """Turn a comma-separated SOURCES_DISABLED value into the enabled map.

    Names are trimmed and lower-cased; empty items and unknown names are
    ignored, so a typo can never disable a source by accident.
    """
    enabled = _default_sources_enabled()
    for item in (raw or "").split(","):
        name = item.strip().lower()
        if name in enabled:
            enabled[name] = False
    return enabled


@dataclass(frozen=True)
class ControlConfig:
    """Safety switches outside the model's reach.

    ControlConfig() gives the safe defaults; ControlConfig.from_env() reads
    the environment (what get_settings() uses).
    """

    kill_switch: bool = DEFAULT_KILL_SWITCH  # halts all runs when True
    retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K  # passages handed to the drafter

    # Per-source on/off flags
    sources_enabled: dict[str, bool] = field(default_factory=_default_sources_enabled)

    @classmethod
    def from_env(cls) -> "ControlConfig":
        return cls(
            kill_switch=_env_bool("KILL_SWITCH", DEFAULT_KILL_SWITCH),
            retrieve_top_k=_env_int("RETRIEVE_TOP_K", DEFAULT_RETRIEVE_TOP_K, minimum=1),
            sources_enabled=parse_sources_disabled(os.getenv("SOURCES_DISABLED")),
        )


# --- Claude primary ----------------------------------------------------------------

ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_ANTHROPIC_DAILY_BUDGET_USD = 3.00
ANTHROPIC_TIMEOUT_S = 60.0

# A run starts on Claude only while today's headroom (cap - spent - in
# flight) is at least this much: about two questions with a rewrite. Below
# it the whole run uses the free models, so a run never switches models
# halfway because the cap ran out.
CLAUDE_RUN_RESERVE_USD = 0.30


@dataclass(frozen=True)
class ClaudeCallProfile:
    """Reply cap (max_tokens, thinking included) and effort for one prompt."""

    max_tokens: int
    effort: str


# Per-prompt Claude settings, keyed by prompt name (prompts.PROMPT_NAMES).
# Opus 5.5 at $4 in / $20 out per 1M tokens; about $0.15 per question.
CLAUDE_CALL_PROFILES: dict[str, ClaudeCallProfile] = {
    "plan": ClaudeCallProfile(1500, "low"),
    "draft": ClaudeCallProfile(3000, "medium"),
    "claim_split": ClaudeCallProfile(2000, "low"),
    "support_all": ClaudeCallProfile(3000, "low"),
    "relevance": ClaudeCallProfile(1024, "low"),
    "final_check": ClaudeCallProfile(2000, "low"),
    "explain": ClaudeCallProfile(3000, "low"),
    "quiz": ClaudeCallProfile(2500, "low"),  # 5 items plus 3 spares
    "guidance": ClaudeCallProfile(2000, "low"),
    "roadmap": ClaudeCallProfile(1500, "low"),
    "quiz_judge": ClaudeCallProfile(300, "low"),
}
# Any other prompt (or a system text no prompt name is known for).
DEFAULT_CLAUDE_PROFILE = ClaudeCallProfile(2000, "low")


def claude_call_profile(prompt_name: str | None) -> ClaudeCallProfile:
    """The Claude call profile for a prompt name; unknown names get the default."""
    return CLAUDE_CALL_PROFILES.get(prompt_name or "", DEFAULT_CLAUDE_PROFILE)


def _env_float(name: str, default: float, minimum: float) -> float:
    """A finite float >= minimum from the environment; anything else -> default."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    if value != value or value in (float("inf"), float("-inf")) or value < minimum:
        return default
    return value


def _env_price(name: str) -> float | None:
    """A positive finite USD-per-1M-tokens price, or None."""
    value = _env_float(name, -1.0, minimum=0.0)
    return value if value > 0 else None


def _env_override_choice(name: str, choices: tuple[str, ...]) -> str | None:
    """A valid choice from the environment, or None when unset or invalid."""
    value = (os.getenv(name) or "").strip().lower()
    return value if value in choices else None


def _env_override_int(name: str, minimum: int) -> int | None:
    """An integer >= minimum from the environment, or None when unset or invalid."""
    value = _env_int(name, -1, minimum)
    return value if value >= minimum else None


def _primary_flag() -> bool:
    """ANTHROPIC_PRIMARY, else the older ANTHROPIC_FALLBACK; on unless an
    explicit "off" word is given (empty or unknown keeps it on)."""
    raw = os.getenv("ANTHROPIC_PRIMARY")
    if raw is None:
        raw = os.getenv("ANTHROPIC_FALLBACK")
    return (raw or "").strip().lower() not in (_FALSE_WORDS - {""})


def _spend_path_from_env() -> Path:
    raw = (os.getenv("ANTHROPIC_SPEND_PATH") or "").strip()
    return Path(raw) if raw else PROJECT_ROOT / "data" / "anthropic_spend.json"


@dataclass(frozen=True)
class AnthropicConfig:
    """Claude as the primary model, Gemini / Groq as its fallback.

    Holds whether ANTHROPIC_API_KEY is present, never its value, so the
    config can be printed or logged safely. ``active`` is True only when the
    key is present and ANTHROPIC_PRIMARY is not switched off. ``effort`` and
    ``max_tokens`` are None unless set in the environment: then every call
    uses its prompt's profile (CLAUDE_CALL_PROFILES).
    """

    key_present: bool = False
    primary_enabled: bool = False
    model: str = DEFAULT_ANTHROPIC_MODEL
    effort: str | None = None
    daily_budget_usd: float = DEFAULT_ANTHROPIC_DAILY_BUDGET_USD
    max_tokens: int | None = None
    price_in: float | None = None
    price_out: float | None = None
    spend_path: Path = field(default_factory=_spend_path_from_env)
    timeout_s: float = ANTHROPIC_TIMEOUT_S

    @property
    def active(self) -> bool:
        return self.key_present and self.primary_enabled

    @property
    def fallback_enabled(self) -> bool:
        """Older name of ``primary_enabled``."""
        return self.primary_enabled

    @classmethod
    def from_env(cls) -> "AnthropicConfig":
        return cls(
            key_present=bool((os.getenv("ANTHROPIC_API_KEY") or "").strip()),
            primary_enabled=_primary_flag(),
            model=(os.getenv("ANTHROPIC_MODEL") or "").strip() or DEFAULT_ANTHROPIC_MODEL,
            effort=_env_override_choice("ANTHROPIC_EFFORT", ANTHROPIC_EFFORTS),
            daily_budget_usd=_env_float(
                "ANTHROPIC_DAILY_BUDGET_USD", DEFAULT_ANTHROPIC_DAILY_BUDGET_USD, minimum=0.0
            ),
            max_tokens=_env_override_int("ANTHROPIC_MAX_TOKENS", minimum=1024),
            price_in=_env_price("ANTHROPIC_PRICE_IN"),
            price_out=_env_price("ANTHROPIC_PRICE_OUT"),
            spend_path=_spend_path_from_env(),
        )


def _db_path_from_env() -> Path:
    """QA_AGENT_DB_PATH when set (blank counts as unset), else data/qa_agent.db."""
    raw = (os.getenv("QA_AGENT_DB_PATH") or "").strip()
    return Path(raw) if raw else PROJECT_ROOT / "data" / "qa_agent.db"


@dataclass(frozen=True)
class Settings:
    langfuse: LangfuseConfig = field(default_factory=LangfuseConfig)
    control: ControlConfig = field(default_factory=ControlConfig.from_env)
    anthropic: AnthropicConfig = field(default_factory=AnthropicConfig.from_env)
    # QA_AGENT_DB_PATH points the store, prompt store and index (its chroma
    # directory sits next to the database) at another database file.
    db_path: Path = field(default_factory=lambda: _db_path_from_env())
    # QA_CONSOLE_OWNER=1 opens the full workbench; anything else (absent,
    # empty, "true", "yes") is public mode, where the console registers the
    # Demo page only. It fails closed.
    console_owner: bool = field(default_factory=lambda: (os.getenv("QA_CONSOLE_OWNER") or "").strip() == "1")


def get_settings() -> Settings:
    """Build Settings from the environment as it is right now (no caching)."""
    return Settings()
