"""Write the Streamlit Community Cloud secrets TOML from .env.

Usage:
    uv run python scripts/scc_secrets.py            # .env -> .streamlit/secrets.scc.toml
    uv run python scripts/scc_secrets.py --env other.env --out some/file.toml

Open the written file, copy everything into the app's Secrets box
(share.streamlit.io: Advanced settings at deploy time, or App settings >
Secrets), then delete the file. It is gitignored and the Docker build
ignores it, but it holds every key.

What it writes (Streamlit exports root-level string secrets as environment
variables, so the app reads them exactly as it reads .env):
- every .env key at root level, every value a quoted TOML string;
- Openrouter_API_KEY renamed OPENROUTER_API_KEY (an existing
  OPENROUTER_API_KEY wins);
- HF_DATA_PUSH = "1" (the switch that makes the app pull data/ from
  HF_DATA_REPO at start and push it back) and HF_DATA_PUSH_MINUTES (the
  .env value, at least 5; "5" when unset).

Left out: QA_CONSOLE_OWNER (it would open every owner page to every
visitor; owners type QA_OWNER_PASSWORD instead), QA_AGENT_MOCK_MODELS,
local file paths (*_PATH, *_DIR, QA_AGENT_QUOTA_DB: the hosted app keeps
data/ in the checkout), Docker-Space-only and test-only settings, platform
names (SPACE_ID ...) and blank values.

Values are never printed: the output names keys only, and warns when
CLAUDE_ACCESS_PASSWORD, QA_OWNER_PASSWORD, HF_TOKEN or HF_DATA_REPO is blank.
A line that is not NAME=value (no "=", as when a key is pasted on the line
after its name, or a name that is not an environment variable name) is
neither written nor named: only how many there were.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV = ROOT / ".env"
DEFAULT_OUT = ROOT / ".streamlit" / "secrets.scc.toml"

RENAMES = {"Openrouter_API_KEY": "OPENROUTER_API_KEY"}
OMIT = {
    "QA_CONSOLE_OWNER": "never on a public host (owners unlock with QA_OWNER_PASSWORD)",
    "QA_AGENT_MOCK_MODELS": "offline test switch",
    "QA_AGENT_QUOTA_DB": "a local path",
    "HF_SPACE": "Docker Space deploy only",
    "HF_DATA_PULLED": "set by the Space start script",
    "SPACE_ID": "set by the Hugging Face runtime",
    "HF_SPACE_ID": "set by the Hugging Face runtime",
    "QA_AGENT_LIVE_TESTS": "test switch",
    "QA_AGENT_NETWORK_GUARD": "test switch",
    "SCHOLAR_TEST_MODE": "test switch",
}
REQUIRED = ("CLAUDE_ACCESS_PASSWORD", "QA_OWNER_PASSWORD", "HF_TOKEN", "HF_DATA_REPO")
PUSH_MINUTES = "HF_DATA_PUSH_MINUTES"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MIN_PUSH_MINUTES = 5


def _omit_reason(name: str) -> str | None:
    if name in OMIT:
        return OMIT[name]
    if name.endswith(("_PATH", "_DIR")):
        return "a local path"
    return None


def _toml_string(value: str) -> str:
    """A TOML basic string: quotes, backslashes and control characters escaped."""
    out = []
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _push_minutes(raw: str | None) -> str:
    try:
        minutes = float((raw or "").strip())
    except ValueError:
        return str(MIN_PUSH_MINUTES)
    if minutes != minutes or minutes < MIN_PUSH_MINUTES:  # NaN or below the floor
        return str(MIN_PUSH_MINUTES)
    return str(int(minutes)) if minutes.is_integer() else str(minutes)


def is_setting(name: str, raw: str | None) -> bool:
    """A NAME=value line. python-dotenv reads a line with no "=" (a key
    pasted on its own line) as a name whose value is None: that "name" may
    be a secret, so it is never written or printed."""
    return raw is not None and bool(_ENV_NAME.match(name))


def build(values: dict[str, str | None]) -> tuple[dict[str, str], dict[str, str]]:
    """(secrets, left out {name: reason}) from the .env values. Lines that
    are not settings (is_setting) appear in neither."""
    secrets: dict[str, str] = {}
    left_out: dict[str, str] = {}
    for name, raw in values.items():
        if not is_setting(name, raw):
            continue
        target = RENAMES.get(name, name)
        reason = _omit_reason(target)
        if reason:
            left_out[name] = reason
            continue
        value = (raw or "").strip()
        if not value:
            left_out[name] = "blank"
            continue
        if name in RENAMES and (values.get(target) or "").strip():
            left_out[name] = f"{target} is set"
            continue
        secrets[target] = value
    secrets["HF_DATA_PUSH"] = "1"
    secrets[PUSH_MINUTES] = _push_minutes(values.get(PUSH_MINUTES))
    return secrets, left_out


def render(secrets: dict[str, str]) -> str:
    lines = [
        "# Streamlit Community Cloud secrets, written by scripts/scc_secrets.py from .env.",
        "# Paste all of this into the app's Secrets box, then delete this file.",
        "# Root-level string values become environment variables. Reboot the app after a change.",
    ]
    lines += [f"{name} = {_toml_string(value)}" for name, value in secrets.items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the Streamlit Community Cloud secrets TOML from .env.")
    parser.add_argument("--env", default=str(DEFAULT_ENV), help="the .env file to read")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="where to write the TOML")
    args = parser.parse_args(argv)

    from dotenv import dotenv_values

    env_path, out_path = Path(args.env), Path(args.out)
    if not env_path.is_file():
        print(f"No .env file at {env_path}.", file=sys.stderr)
        return 2
    values = dict(dotenv_values(env_path))
    secrets, left_out = build(values)
    text = render(secrets)

    import tomllib

    if tomllib.loads(text) != secrets:  # never hand over a file that parses differently
        print("Internal error: the TOML does not round-trip; nothing written.", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    try:
        os.chmod(out_path, 0o600)
    except OSError:
        pass

    print(f"Wrote {len(secrets)} secrets to {out_path} (values not shown):")
    print("  " + ", ".join(secrets))
    if left_out:
        print("Left out:")
        for name, reason in left_out.items():
            print(f"  {name}: {reason}")
    stray = sum(not is_setting(name, raw) for name, raw in values.items())
    if stray:
        print(f"Skipped {stray} line(s) that are not KEY=value (not shown: one may hold a key); "
              f"check {env_path.name}.")
    for name in REQUIRED:
        if name not in secrets:
            print(f"WARNING: {name} is blank or missing in {env_path.name}; set it before deploying "
                  "(docs/deploy.md).")
    print("Paste the whole file into the Secrets box, then delete it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
