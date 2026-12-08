"""Validate that the required (and optional) environment variables are set.

Run with:
    python -m qa_agent.check_env
    uv run python -m qa_agent.check_env
    uv run python -m qa_agent.check_env --live   # also free Claude / OpenRouter key checks

Key values are never printed, only whether each key is set. ``--live`` asks
the Anthropic Models API for the configured model (client.models.retrieve),
which checks the key without spending tokens, and OpenRouter's key endpoint
(GET /api/v1/key), which is not a model request and does not count toward
the free daily limit.

The .env file is read from the project root (the same file ``qa_agent.config``
loads), so the check gives the same answer from any working directory.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from qa_agent.config import PROJECT_ROOT

# httpx transport for the OpenRouter key check; tests set an httpx.MockTransport.
_OPENROUTER_TRANSPORT = None
_OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"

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


def _claude_live_check(model: str) -> bool:
    """Free auth check: retrieve the model's metadata (no tokens spent).
    True when it passed."""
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
        return True  # the key works; the next model is still worth checking
    except anthropic.APIStatusError as exc:
        print(f"  {WARN}  Claude auth check failed: HTTP {exc.status_code}")
    except anthropic.APIConnectionError as exc:
        print(f"  {WARN}  Claude auth check could not connect: {type(exc).__name__}")
    else:
        print(f"  {OK}  Claude auth check passed (models.retrieve {model}; no tokens spent)")
        return True
    return False


def _claude_price_line(model: str, cfg, writer: bool) -> None:
    """One model's price per 1M tokens, or a warning when none is known.
    ANTHROPIC_PRICE_IN/_OUT price the writer only."""
    from qa_agent.config import MODEL_PRICES

    if writer and cfg.price_in and cfg.price_out:
        print(f"  {INFO}  Price {model}: ${cfg.price_in:g} in / ${cfg.price_out:g} out per 1M tokens "
              "(ANTHROPIC_PRICE_IN/_OUT)")
        return
    price = MODEL_PRICES.get(model)
    if price is None:
        how = ("ANTHROPIC_PRICE_IN and ANTHROPIC_PRICE_OUT are set" if writer
               else "it is added to config.MODEL_PRICES")
        print(f"  {WARN}  No price known for {model}: Claude calls are refused until {how}")
        return
    line = f"  {INFO}  Price {model}: ${price.input:g} in / ${price.output:g} out per 1M tokens"
    if price.long_after_tokens is not None and price.long_input and price.long_output:
        line += (f"; ${price.long_input:g} / ${price.long_output:g} above "
                 f"{price.long_after_tokens // 1000}K prompt tokens")
    print(line)


def _report_claude(live: bool) -> None:
    """The Claude section (primary model, Gemini / Groq fallback). Never prints the key."""
    from qa_agent.config import CLAUDE_RUN_RESERVE_USD, AnthropicConfig
    from qa_agent.models import claude_spend_summary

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
    print(f"  {INFO}  ANTHROPIC_MODEL={cfg.model}  (writes answers)  {tuning}")
    print(f"  {INFO}  ANTHROPIC_CHECK_MODEL={cfg.check_model}  "
          "(plan, claim split, support, relevance, final check)")
    print(f"  {INFO}  ANTHROPIC_DAILY_BUDGET_USD=${cfg.daily_budget_usd:.2f}  (hard daily cap)")

    _claude_price_line(cfg.model, cfg, writer=True)
    if cfg.check_model != cfg.model:
        _claude_price_line(cfg.check_model, cfg, writer=False)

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
            if _claude_live_check(cfg.model) and cfg.check_model != cfg.model:
                _claude_live_check(cfg.check_model)
        else:
            print(f"  {INFO}  Claude auth check skipped (no key)")


def _openrouter_live_check(key: str) -> None:
    """GET /api/v1/key: checks the key and shows OpenRouter's own count of
    today's free-model requests. Not a model request. Never prints the key."""
    import httpx

    kwargs = {"transport": _OPENROUTER_TRANSPORT} if _OPENROUTER_TRANSPORT is not None else {}
    try:
        with httpx.Client(timeout=20.0, **kwargs) as client:
            resp = client.get(_OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {key}"})
    except httpx.TransportError as exc:
        print(f"  {WARN}  OpenRouter key check could not connect: {type(exc).__name__}")
        return
    except Exception as exc:  # noqa: BLE001 - a report line, never a crash
        print(f"  {WARN}  OpenRouter key check failed: {type(exc).__name__}")
        return
    if resp.status_code == 401:
        print(f"  {WARN}  OpenRouter key check failed: the key was rejected (401)")
        return
    if resp.status_code != 200:
        print(f"  {WARN}  OpenRouter key check failed: HTTP {resp.status_code}")
        return
    detail = ""
    try:
        data = resp.json().get("data") or {}
        free = data.get("free_model_daily_requests") or {}
        if "used" in free and "limit" in free:
            detail = (f"; OpenRouter counts {int(free['used'])} of {int(free['limit'])} "
                      "free-model requests today (UTC)")
    except Exception:  # noqa: BLE001 - the detail is optional
        detail = ""
    print(f"  {OK}  OpenRouter key check passed (GET /api/v1/key; no model request){detail}")


def _report_openrouter(live: bool) -> None:
    """The OpenRouter section (free models, last in the free chains). Never
    prints the key."""
    from qa_agent.config import DEFAULT_OPENROUTER_MODELS, OpenRouterConfig, openrouter_api_key
    from qa_agent.models import openrouter_usage_today

    cfg = OpenRouterConfig.from_env()
    print(f"\n{BOLD}OpenRouter (free models; last fallback of the free chains){RESET}")
    print("-" * 50)
    if cfg.key_present:
        print(f"  {OK}  OPENROUTER_API_KEY  (set; value not shown)")
    else:
        print(f"  {WARN}  OPENROUTER_API_KEY  (not set: OpenRouter is left out of the free chains)")
    default = "  (default)" if cfg.models == DEFAULT_OPENROUTER_MODELS else ""
    print(f"  {INFO}  OPENROUTER_MODELS={','.join(cfg.models)}{default}  (tried in order)")
    try:
        used, limit = openrouter_usage_today()
    except Exception as exc:  # noqa: BLE001 - a report line, never a crash
        print(f"  {WARN}  OpenRouter usage counter unreadable: {type(exc).__name__}")
    else:
        state = "OpenRouter is off" if limit == 0 else (
            "limit reached: no request is sent until the next UTC day" if used >= limit else
            f"{limit - used} left")
        print(f"  {INFO}  OpenRouter requests today (UTC): {used} of {limit} "
              f"(OPENROUTER_DAILY_LIMIT; {state}); {cfg.rpm} per minute (OPENROUTER_RPM)")
    if live:
        key = openrouter_api_key()
        if key:
            _openrouter_live_check(key)
        else:
            print(f"  {INFO}  OpenRouter key check skipped (no key)")


def check_env(live: bool = False, openrouter_live: bool = False) -> bool:
    """Print a formatted environment report and return True if all required keys are present.

    ``live`` adds the free Claude auth check (no tokens spent) and
    ``openrouter_live`` the OpenRouter key check (no model request); the
    ``--live`` flag turns on both. The Claude and OpenRouter sections are
    informational: they never make the check fail.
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
              "(live models: Claude primary, Gemini draft / Groq verify fallback, "
              "OpenRouter last)")
    for key, default, description in INFO_KEYS:
        raw = os.environ.get(key, "").strip()
        shown = raw if raw else f"{default} (default)"
        print(f"  {INFO}  {key}={shown}  ({description})")

    # --- Claude (primary) ------------------------------------------------------
    _report_claude(live)

    # --- OpenRouter (last free fallback) ---------------------------------------
    _report_openrouter(openrouter_live)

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
    return 0 if check_env(live=live, openrouter_live=live) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
