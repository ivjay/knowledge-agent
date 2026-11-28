"""Validate that the required (and optional) environment variables are set.

Run with:
    python -m qa_agent.check_env
    uv run python -m qa_agent.check_env
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Try to load a .env file so users don't have to export everything manually.
# python-dotenv is *not* a hard dependency of this check script.
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# ANSI helpers (gracefully degrade on terminals that don't support colour)
# ---------------------------------------------------------------------------
_SUPPORTS_COLOUR = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

GREEN = "\033[32m" if _SUPPORTS_COLOUR else ""
RED = "\033[31m" if _SUPPORTS_COLOUR else ""
YELLOW = "\033[33m" if _SUPPORTS_COLOUR else ""
BOLD = "\033[1m" if _SUPPORTS_COLOUR else ""
RESET = "\033[0m" if _SUPPORTS_COLOUR else ""

# ---------------------------------------------------------------------------
# Key definitions
# ---------------------------------------------------------------------------

REQUIRED_KEYS: list[tuple[str, str]] = [
    ("GOOGLE_AI_KEY", "required for drafting"),
    ("GROQ_API_KEY", "required for verification"),
    ("LANGFUSE_PUBLIC_KEY", "required for tracing"),
    ("LANGFUSE_SECRET_KEY", "required for tracing"),
    ("LANGFUSE_HOST", "required for tracing"),
]

# Optional keys are grouped – every key in a group must be set for the
# feature to work, but the whole group is optional.
OPTIONAL_GROUPS: list[tuple[list[str], str]] = [
    (["OPENALEX_API_KEY"], "optional, improves rate limits"),
    (["SEMANTIC_SCHOLAR_API_KEY"], "optional, improves rate limits"),
    (["CROSSREF_MAILTO"], "optional, enables polite pool"),
    (
        ["BLUESKY_HANDLE", "BLUESKY_APP_PASSWORD"],
        "optional, needed for Bluesky publishing",
    ),
    (
        ["X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_SECRET"],
        "optional, needed for X publishing",
    ),
]


def _is_set(name: str) -> bool:
    """Return True when the environment variable exists and is non-empty."""
    return bool(os.environ.get(name, "").strip())


def check_env() -> bool:
    """Print a formatted environment report and return True if all required keys are present."""

    missing_required = 0

    # --- Required keys -------------------------------------------------------
    print(f"\n{BOLD}Required environment variables{RESET}")
    print("-" * 50)

    for key, description in REQUIRED_KEYS:
        if _is_set(key):
            print(f"  {GREEN}[OK]{RESET}      {key}  ({description})")
        else:
            missing_required += 1
            print(f"  {RED}[MISSING]{RESET}  {key}  ({description})")

    # --- Optional keys -------------------------------------------------------
    print(f"\n{BOLD}Optional environment variables{RESET}")
    print("-" * 50)

    for keys, description in OPTIONAL_GROUPS:
        present = [k for k in keys if _is_set(k)]
        missing = [k for k in keys if not _is_set(k)]

        if not missing:
            # All keys in the group are set.
            label = ", ".join(keys)
            print(f"  {GREEN}[OK]{RESET}      {label}  ({description})")
        elif not present:
            # None of the keys are set – simple warning.
            label = ", ".join(keys)
            print(f"  {YELLOW}[WARN]{RESET}    {label}  ({description})")
        else:
            # Partial – some set, some not.  Flag each individually.
            for k in keys:
                if _is_set(k):
                    print(f"  {GREEN}[OK]{RESET}      {k}  ({description})")
                else:
                    print(f"  {YELLOW}[WARN]{RESET}    {k}  ({description} – missing)")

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


if __name__ == "__main__":
    ok = check_env()
    raise SystemExit(0 if ok else 1)
