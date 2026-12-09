"""Configuration loaded from environment variables.

The control switches (plan, "Test environment > Control") live here, outside
the model's reach, and are read from the environment every time
get_settings() is called:

- KILL_SWITCH       1/true/yes/on or 0/false/no/off (default off)
- SOURCES_DISABLED  comma-separated source names   (default none)
- RETRIEVE_TOP_K    positive integer               (default 12)

QA_AGENT_DB_PATH (optional) moves the SQLite database (and the chroma
directory beside it); page tests point the console at a temp database.

Claude (AnthropicConfig) is the primary model, with Gemini (draft-type
calls) or Groq (verify-type calls) as the fallback, within a daily spend
cap. Two Claude models share the cap: the writer (ANTHROPIC_MODEL, Opus
5.5) drafts the answer; the check model (ANTHROPIC_CHECK_MODEL, Haiku 5.5)
plans and runs every check (claim split, support, relevance, final check):

- ANTHROPIC_API_KEY           presence only is read here (never stored)
- ANTHROPIC_PRIMARY           default on when the key is set; 0/off/false/no
                              disables (the older name ANTHROPIC_FALLBACK is
                              read when ANTHROPIC_PRIMARY is unset)
- ANTHROPIC_MODEL             the writer; default claude-opus-5-5
- ANTHROPIC_CHECK_MODEL       the check model; default claude-haiku-5-5
- ANTHROPIC_EFFORT            low | medium | high | xhigh | max; overrides the
                              per-prompt profile only when set
- ANTHROPIC_DAILY_BUDGET_USD  non-negative float (default 3.00; 0 = never call)
- ANTHROPIC_MAX_TOKENS        reply cap incl. thinking, >= 1024; overrides the
                              per-prompt profile only when set
- ANTHROPIC_PRICE_IN/_OUT     USD per 1M tokens for the WRITER model only
                              (both must be set); overrides MODEL_PRICES for
                              it and is needed for a writer id the table does
                              not know. The check model is always priced from
                              MODEL_PRICES (an unknown id is refused)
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
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"  # the writer: drafts answers
DEFAULT_ANTHROPIC_CHECK_MODEL = "claude-haiku-5-5"  # plan and every check
DEFAULT_ANTHROPIC_DAILY_BUDGET_USD = 3.00
ANTHROPIC_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens for one Claude model.

    A model with two rate cards (Haiku 5.5) has ``long_input`` /
    ``long_output`` for prompts over ``long_after_tokens`` prompt tokens
    (input plus cache write plus cache read tokens).
    """

    input: float
    output: float
    long_input: float | None = None
    long_output: float | None = None
    long_after_tokens: int | None = None

    def rates(self, prompt_tokens: int) -> tuple[float, float]:
        """(input, output) USD per 1M tokens for a prompt of this size."""
        if (self.long_after_tokens is not None and prompt_tokens > self.long_after_tokens
                and self.long_input is not None and self.long_output is not None):
            return self.long_input, self.long_output
        return self.input, self.output


# Claude API first-party prices (claude-api skill, Dec 2026). Cache writes
# cost CACHE_WRITE_MULTIPLIER and cache reads CACHE_READ_MULTIPLIER times
# the input price (0.1x is Haiku's rate and errs high for Opus and Sonnet,
# whose cache reads are 0.05x).
MODEL_PRICES: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(4.00, 20.00),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, long_input=0.50, long_output=2.50,
                                   long_after_tokens=100_000),
}
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10


def model_price(model: str, prompt_tokens: int = 0) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens of a known model for a prompt of
    this size, or None for a model MODEL_PRICES does not know."""
    price = MODEL_PRICES.get(model)
    return price.rates(prompt_tokens) if price is not None else None


# A run starts on Claude only while today's headroom (cap - spent - in
# flight) is at least this much; below it the whole run uses the free
# models, so a run never switches models halfway because the cap ran out.
# Each call reserves its worst case (prompt estimate at 3 characters a
# token plus its full reply cap) and settles at its actual cost. With
# twelve passages of up to 3,000 characters, a run without a rewrite
# reserves at most about $0.15: the Opus draft about $0.12 (14K prompt
# tokens at $4 plus 3,000 reply tokens at $20 per 1M) and the Haiku plan
# and checks about $0.03 (support_all as two parallel chunks, each at its
# 8,000-token cap). A rewrite reserves a second draft and its checks after
# the first draft settled at its actual cost (about $0.05), about $0.24 in
# all. $0.25 covers both (two all-Opus runs needed $0.30 before).
CLAUDE_RUN_RESERVE_USD = 0.25


@dataclass(frozen=True)
class ClaudeCallProfile:
    """Reply cap (max_tokens, thinking included) and effort for one prompt."""

    max_tokens: int
    effort: str


# Prompts the check model (ANTHROPIC_CHECK_MODEL, Haiku 5.5) runs; every
# other prompt is the writer's (get_draft_model).
CHECK_PROMPT_NAMES = frozenset({
    "plan", "claim_split", "support_check", "support_batch", "support_all",
    "relevance", "final_check", "quiz_judge",
})

# Per-prompt Claude settings, keyed by prompt name (prompts.PROMPT_NAMES),
# for whichever Claude model makes the call. A question costs about $0.06:
# one Opus 5.5 draft (about $0.05) plus the Haiku 5.5 plan and checks
# (under $0.01). max_tokens covers thinking too, and Haiku 5.5 thinks even
# at low effort: the 2026-12-09 Langfuse traces showed support_all at 612
# text + 2,388 thinking tokens and at 1,476 + 1,524, both stopped at the old
# 3,000 cap, while claim_split wrote up to 1,712 tokens for 22 claims and
# final_check up to about 1,000. The check caps below are at least twice
# what was seen (Haiku output costs $0.50 per 1M, so 8,000 tokens is $0.004
# reserved); support_all is per chunk of at most
# verify.support.SUPPORT_ALL_CHUNK_CLAIMS claims.
CLAUDE_CALL_PROFILES: dict[str, ClaudeCallProfile] = {
    "plan": ClaudeCallProfile(3000, "low"),
    "draft": ClaudeCallProfile(3000, "medium"),
    "claim_split": ClaudeCallProfile(6000, "low"),
    "support_check": ClaudeCallProfile(3000, "low"),
    "support_batch": ClaudeCallProfile(4000, "low"),
    "support_all": ClaudeCallProfile(8000, "low"),
    "relevance": ClaudeCallProfile(2000, "low"),
    "final_check": ClaudeCallProfile(3000, "low"),
    "explain": ClaudeCallProfile(3000, "low"),
    "quiz": ClaudeCallProfile(2500, "low"),  # 5 items plus 3 spares
    "guidance": ClaudeCallProfile(2000, "low"),
    "roadmap": ClaudeCallProfile(1500, "low"),
    "quiz_judge": ClaudeCallProfile(1500, "low"),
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

    ``model`` is the writer (drafts answers), ``check_model`` the model for
    the plan and every check. ``price_in`` / ``price_out`` override the
    price of the writer only. Holds whether ANTHROPIC_API_KEY is present,
    never its value, so the config can be printed or logged safely. ``active`` is True only when the
    key is present and ANTHROPIC_PRIMARY is not switched off. ``effort`` and
    ``max_tokens`` are None unless set in the environment: then every call
    uses its prompt's profile (CLAUDE_CALL_PROFILES).
    """

    key_present: bool = False
    primary_enabled: bool = False
    model: str = DEFAULT_ANTHROPIC_MODEL
    check_model: str = DEFAULT_ANTHROPIC_CHECK_MODEL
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
            check_model=((os.getenv("ANTHROPIC_CHECK_MODEL") or "").strip()
                         or DEFAULT_ANTHROPIC_CHECK_MODEL),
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


# --- Public access (console/access.py, console/quota.py) ---------------------------

DEFAULT_VISITOR_HOURLY_RUNS = 5
DEFAULT_PUBLIC_DAILY_RUNS = 150
# Wrong passwords a session may type before the unlock box locks, and for how long.
UNLOCK_MAX_TRIES = 5
UNLOCK_LOCKOUT_S = 15 * 60


def _env_count(name: str, default: int) -> int:
    """A whole number >= 0 from the environment; unset, blank or invalid gives the default."""
    try:
        value = int((os.getenv(name) or "").strip())
    except ValueError:
        return default
    return value if value >= 0 else default


def _quota_db_from_env() -> Path:
    """QA_AGENT_QUOTA_DB when set, else visitor_quota.db next to the database
    (data/visitor_quota.db by default)."""
    raw = (os.getenv("QA_AGENT_QUOTA_DB") or "").strip()
    return Path(raw) if raw else _db_path_from_env().parent / "visitor_quota.db"


@dataclass(frozen=True)
class AccessConfig:
    """Who may use what on the hosted app.

    Visitors get the free models. CLAUDE_ACCESS_PASSWORD unlocks Claude for a
    browser session; QA_OWNER_PASSWORD unlocks owner mode (and Claude). A
    blank password unlocks nothing. Each visitor may start
    VISITOR_HOURLY_RUNS new questions an hour (default 5) and the free
    models answer at most PUBLIC_DAILY_RUNS new questions a UTC day
    (default 150); the counters live in QA_AGENT_QUOTA_DB. The passwords
    never appear in repr().
    """

    claude_password: str = field(default="", repr=False)
    owner_password: str = field(default="", repr=False)
    visitor_hourly_runs: int = DEFAULT_VISITOR_HOURLY_RUNS
    public_daily_runs: int = DEFAULT_PUBLIC_DAILY_RUNS
    quota_db: Path = field(default_factory=_quota_db_from_env)

    @classmethod
    def from_env(cls) -> "AccessConfig":
        return cls(
            claude_password=(os.getenv("CLAUDE_ACCESS_PASSWORD") or "").strip(),
            owner_password=(os.getenv("QA_OWNER_PASSWORD") or "").strip(),
            visitor_hourly_runs=_env_count("VISITOR_HOURLY_RUNS", DEFAULT_VISITOR_HOURLY_RUNS),
            public_daily_runs=_env_count("PUBLIC_DAILY_RUNS", DEFAULT_PUBLIC_DAILY_RUNS),
            quota_db=_quota_db_from_env(),
        )


# --- OpenRouter (free models; last in the free chains) -------------------------------
#
# OpenRouter's ":free" model variants answer when Gemini and Groq cannot
# (models.OpenRouterModel). A free account may send 20 requests a minute and
# 50 a day (1000 a day once $10 of credit has been bought), counted across
# every free model:
#
# - OPENROUTER_API_KEY           presence only is read here (never stored); the
#                                .env name Openrouter_API_KEY is read when the
#                                upper-case name is unset or blank
# - OPENROUTER_MODELS            comma list, tried in order (default below)
# - OPENROUTER_DAILY_LIMIT       requests per UTC day, counted locally
#                                (default 50; 0 = never call)
# - OPENROUTER_RPM               requests per minute (default 20)
# - OPENROUTER_USAGE_PATH        the local daily counter
#                                (default data/openrouter_usage.json)
# - OPENROUTER_TIMEOUT_S         per-request timeout in seconds (default 60)
# - OPENROUTER_REASONING_EFFORT  reasoning effort sent to reasoning models:
#                                none | minimal | low | medium | high
#                                (default low); "off" sends no setting

OPENROUTER_KEY_NAMES = ("OPENROUTER_API_KEY", "Openrouter_API_KEY")
DEFAULT_OPENROUTER_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
)
DEFAULT_OPENROUTER_DAILY_LIMIT = 50
DEFAULT_OPENROUTER_RPM = 20
DEFAULT_OPENROUTER_TIMEOUT_S = 60.0
DEFAULT_OPENROUTER_REASONING_EFFORT = "low"
OPENROUTER_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")


def openrouter_api_key(environ=None) -> str:
    """The OpenRouter key: OPENROUTER_API_KEY, else Openrouter_API_KEY
    (stripped); "" when neither is set. ``environ`` defaults to os.environ.
    Callers must never print or log the value."""
    env = os.environ if environ is None else environ
    for name in OPENROUTER_KEY_NAMES:
        value = (env.get(name) or "").strip()
        if value:
            return value
    return ""


def _openrouter_models_from_env() -> tuple[str, ...]:
    """OPENROUTER_MODELS trimmed, blanks and repeats dropped; the defaults when empty."""
    names = [n.strip() for n in (os.getenv("OPENROUTER_MODELS") or "").split(",") if n.strip()]
    return tuple(dict.fromkeys(names)) or DEFAULT_OPENROUTER_MODELS


def _openrouter_usage_path_from_env() -> Path:
    raw = (os.getenv("OPENROUTER_USAGE_PATH") or "").strip()
    return Path(raw) if raw else PROJECT_ROOT / "data" / "openrouter_usage.json"


def _openrouter_reasoning_effort() -> str | None:
    """OPENROUTER_REASONING_EFFORT; "off" -> None, unset or invalid -> "low"."""
    value = (os.getenv("OPENROUTER_REASONING_EFFORT") or "").strip().lower()
    if value == "off":
        return None
    return value if value in OPENROUTER_REASONING_EFFORTS else DEFAULT_OPENROUTER_REASONING_EFFORT


@dataclass(frozen=True)
class OpenRouterConfig:
    """OpenRouter settings. Holds whether the key is present, never its value,
    so the config can be printed or logged safely. ``available`` is True when
    the key is set and the daily limit is above zero."""

    key_present: bool = False
    models: tuple[str, ...] = DEFAULT_OPENROUTER_MODELS
    daily_limit: int = DEFAULT_OPENROUTER_DAILY_LIMIT
    rpm: int = DEFAULT_OPENROUTER_RPM
    timeout_s: float = DEFAULT_OPENROUTER_TIMEOUT_S
    reasoning_effort: str | None = DEFAULT_OPENROUTER_REASONING_EFFORT
    usage_path: Path = field(default_factory=_openrouter_usage_path_from_env)

    @property
    def available(self) -> bool:
        return self.key_present and self.daily_limit > 0 and bool(self.models)

    @classmethod
    def from_env(cls) -> "OpenRouterConfig":
        return cls(
            key_present=bool(openrouter_api_key()),
            models=_openrouter_models_from_env(),
            daily_limit=_env_count("OPENROUTER_DAILY_LIMIT", DEFAULT_OPENROUTER_DAILY_LIMIT),
            rpm=_env_int("OPENROUTER_RPM", DEFAULT_OPENROUTER_RPM, minimum=1),
            timeout_s=_env_float("OPENROUTER_TIMEOUT_S", DEFAULT_OPENROUTER_TIMEOUT_S,
                                 minimum=1e-9),
            reasoning_effort=_openrouter_reasoning_effort(),
            usage_path=_openrouter_usage_path_from_env(),
        )
