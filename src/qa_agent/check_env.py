"""Validate that the required (and optional) environment variables are set.

Run with:
    python -m qa_agent.check_env
    uv run python -m qa_agent.check_env
    uv run python -m qa_agent.check_env --live   # also a free Claude auth check

Key values are never printed, only whether each key is set. ``--live`` asks
the Anthropic Models API for the configured model (client.models.retrieve),
which checks the key without spending tokens.

The .env file is read from the project root (the same file ``qa_agent.config``
loads), so the check gives the same answer from any working directory.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from qa_agent.config import PROJECT_ROOT

# ---------------------------------------------------------------------------
# ANSI helpers (gracefully degrade on terminals that don't support colour)
# ---------------------------------------------------------------------------
_SUPPORTS_COLOUR = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

GREEN = "\033[32m" if _SUPPORTS_COLOUR else ""
RED = "\033[31m" if _SUPPORTS_COLOUR else ""
YELLOW = "\033[33m" if _SUPPORTS_COLOUR else ""
CYAN = "\033[36m" if _SUPPORTS_COLOUR else ""
BOLD = "\033[1m" if _SUPPORTS_COLOUR else ""
RESET = "\033[0m" if _SUPPORTS_COLOUR else ""

OK = f"{GREEN}[OK]{RESET}     "
MISSING = f"{RED}[MISSING]{RESET}"
WARN = f"{YELLOW}[WARN]{RESET}   "
INFO = f"{CYAN}[INFO]{RESET}   "

# ---------------------------------------------------------------------------
# Key definitions
# ---------------------------------------------------------------------------

REQUIRED_KEYS: list[tuple[str, str]] = [
    ("GOOGLE_AI_KEY", "required: drafting when Claude is off or unavailable"),
    ("GROQ_API_KEY", "required: verification when Claude is off or unavailable"),
    ("LANGFUSE_PUBLIC_KEY", "required for tracing"),
    ("LANGFUSE_SECRET_KEY", "required for tracing"),
    ("LANGFUSE_HOST", "required for tracing"),
]

# Optional keys are grouped: every key in a group must be set for the
# feature to work, but the whole group is optional.
OPTIONAL_GROUPS: list[tuple[list[str], str]] = [
    (["OPENALEX_API_KEY"], "optional, improves rate limits"),
    (["OPENALEX_DAILY_BUDGET"], "optional, caps OpenAlex searches per day (default 900)"),
    (["SEMANTIC_SCHOLAR_API_KEY"], "optional, improves rate limits"),
    (["CORE_API_KEY"], "optional, CORE open-access full text"),
    (["GOOGLE_CLOUD_API_KEY"], "optional, Google Fact Check Tools (tier 2 verdicts)"),
]

# Informational settings: (name, default shown when unset, description)
INFO_KEYS: list[tuple[str, str, str]] = [
    ("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite", "models tried when gemini-3.5-flash fails"),
    ("GEMINI_COOLDOWN_SECONDS", "300", "seconds a failed Gemini model is skipped"),
    ("GROQ_MAX_WAIT_S", "20", "longest Groq rate-limit wait before the call fails over"),
]


def _load_project_env() -> None:
    """Load PROJECT_ROOT/.env (never the cwd) without overriding exported vars."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)


def _is_set(name: str) -> bool:
    """Return True when the environment variable exists and is non-empty."""
    return bool(os.environ.get(name, "").strip())


def _mock_models_on() -> bool:
    return os.environ.get("QA_AGENT_MOCK_MODELS", "").strip().lower() in ("1", "true", "yes")


def _claude_live_check(model: str) -> None:
    """Free auth check: retrieve the model's metadata (no tokens spent)."""
    import anthropic

    try:
        client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", "").strip(), timeout=20.0, max_retries=0
        )
        client.models.retrieve(model)
    except anthropic.AuthenticationError:
        print(f"  {WARN}  Claude auth check failed: the key was rejected (401)")
    except anthropic.NotFoundError:
        print(f"  {WARN}  Claude auth check: model {model} not found for this key (404)")
    except anthropic.APIStatusError as exc:
        print(f"  {WARN}  Claude auth check failed: HTTP {exc.status_code}")
    except anthropic.APIConnectionError as exc:
        print(f"  {WARN}  Claude auth check could not connect: {type(exc).__name__}")
    else:
        print(f"  {OK}  Claude auth check passed (models.retrieve {model}; no tokens spent)")


def _report_claude(live: bool) -> None:
    """The Claude section (primary model, Gemini / Groq fallback). Never prints the key."""
    from qa_agent.config import CLAUDE_RUN_RESERVE_USD, AnthropicConfig
    from qa_agent.models import _CLAUDE_PRICES, claude_spend_summary

    cfg = AnthropicConfig.from_env()
    print(f"\n{BOLD}Claude (primary model; Gemini / Groq answer when it is off or unavailable){RESET}")
    print("-" * 50)
    if cfg.key_present:
        print(f"  {OK}  ANTHROPIC_API_KEY  (set; value not shown)")
    else:
        print(f"  {WARN}  ANTHROPIC_API_KEY  (not set: the free models answer every call)")

    if _mock_models_on():
        state = "inactive (mock models forced)"
    elif not cfg.key_present:
        state = "inactive (no key)"
    elif not cfg.primary_enabled:
        state = "off (ANTHROPIC_PRIMARY)"
    else:
        state = "on"
    print(f"  {INFO}  ANTHROPIC_PRIMARY  {state}")
    if cfg.effort is None and cfg.max_tokens is None:
        tuning = "reply cap and effort: per-prompt profiles"
    else:
        tuning = (f"ANTHROPIC_EFFORT={cfg.effort or 'per prompt'}  "
                  f"ANTHROPIC_MAX_TOKENS={cfg.max_tokens or 'per prompt'}")
    print(f"  {INFO}  ANTHROPIC_MODEL={cfg.model}  {tuning}")
    print(f"  {INFO}  ANTHROPIC_DAILY_BUDGET_USD=${cfg.daily_budget_usd:.2f}  (hard daily cap)")

    if cfg.price_in and cfg.price_out:
        print(f"  {INFO}  Price ${cfg.price_in:g} in / ${cfg.price_out:g} out per 1M tokens "
              "(ANTHROPIC_PRICE_IN/_OUT)")
    elif cfg.model in _CLAUDE_PRICES:
        price_in, price_out = _CLAUDE_PRICES[cfg.model]
        print(f"  {INFO}  Price ${price_in:g} in / ${price_out:g} out per 1M tokens")
    else:
        print(f"  {WARN}  No price known for {cfg.model}: Claude calls are refused until "
              "ANTHROPIC_PRICE_IN and ANTHROPIC_PRICE_OUT are set")

    spend = claude_spend_summary()
    if spend.error:
        print(f"  {WARN}  Claude spend ledger unusable (calls are refused): {spend.error}")
    else:
        if spend.headroom_usd >= CLAUDE_RUN_RESERVE_USD - 1e-9:
            runs = "new runs put Claude first"
        else:
            runs = (f"under the ${CLAUDE_RUN_RESERVE_USD:.2f} run reserve: "
                    "new runs use the free models")
        print(f"  {INFO}  Claude spent today (UTC): ${spend.spent_usd:.4f} of "
              f"${spend.cap_usd:.2f}; ${spend.headroom_usd:.2f} left, {runs}")

    if live:
        if cfg.key_present:
            _claude_live_check(cfg.model)
        else:
            print(f"  {INFO}  Claude auth check skipped (no key)")


def check_env(live: bool = False) -> bool:
    """Print a formatted environment report and return True if all required keys are present.

    ``live`` adds the free Claude auth check (no tokens spent). The Claude
    section is informational: it never makes the check fail.
    """
    _load_project_env()
    missing_required = 0

    # --- Required keys -------------------------------------------------------
    print(f"\n{BOLD}Required environment variables{RESET}")
    print("-" * 50)
    for key, description in REQUIRED_KEYS:
        if _is_set(key):
            print(f"  {OK}  {key}  ({description})")
        else:
            missing_required += 1
            print(f"  {MISSING}  {key}  ({description})")

    # --- Crossref polite pool -------------------------------------------------
    print(f"\n{BOLD}Source etiquette{RESET}")
    print("-" * 50)
    if _is_set("CROSSREF_MAILTO"):
        print(f"  {OK}  CROSSREF_MAILTO  (Crossref polite pool)")
    else:
        print(
            f"  {WARN}  CROSSREF_MAILTO is empty: Crossref requests leave the polite pool. "
            f"{YELLOW}CLAUDE.md requires a mailto address for Crossref.{RESET} Set it in .env."
        )

    # --- Optional keys -------------------------------------------------------
    print(f"\n{BOLD}Optional environment variables{RESET}")
    print("-" * 50)
    for keys, description in OPTIONAL_GROUPS:
        present = [k for k in keys if _is_set(k)]
        missing = [k for k in keys if not _is_set(k)]
        if not missing:
            print(f"  {OK}  {', '.join(keys)}  ({description})")
        elif not present:
            print(f"  {WARN}  {', '.join(keys)}  ({description})")
        else:
            for k in keys:
                if _is_set(k):
                    print(f"  {OK}  {k}  ({description})")
                else:
                    print(f"  {WARN}  {k}  ({description} - missing)")

    # --- Informational -------------------------------------------------------
    print(f"\n{BOLD}Runtime settings{RESET}")
    print("-" * 50)
    if _mock_models_on():
        print(f"  {INFO}  QA_AGENT_MOCK_MODELS=1  (offline mock models forced; no model API calls)")
    else:
        print(f"  {INFO}  QA_AGENT_MOCK_MODELS unset  "
              "(live models: Claude primary, Gemini draft / Groq verify fallback)")
    for key, default, description in INFO_KEYS:
        raw = os.environ.get(key, "").strip()
        shown = raw if raw else f"{default} (default)"
        print(f"  {INFO}  {key}={shown}  ({description})")

    # --- Claude (primary) ------------------------------------------------------
    _report_claude(live)

    # --- Summary -------------------------------------------------------------
    print()
    if missing_required:
        print(
            f"{RED}{BOLD}{missing_required} required variable(s) missing.{RESET} "
            "Please set them before running the agent."
        )
    else:
        print(f"{GREEN}{BOLD}All required variables are set.{RESET}")
    print()
    return missing_required == 0


def main(argv: list[str] | None = None) -> int:
    live = "--live" in (argv or [])
    return 0 if check_env(live=live) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
