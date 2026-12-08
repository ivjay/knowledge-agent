"""Upload the active local prompts to Langfuse as text prompts.

Every default prompt name (``prompts._DEFAULTS``) is uploaded as
``qa-agent/<name>`` with the active SQLite text and a label (default
``production``). Idempotent: a new Langfuse version is created only when the
local text differs from the latest Langfuse version; when the text matches
but the label sits elsewhere, the label is moved to the latest version.

Usage:
    uv run python scripts/sync_prompts.py [--dry-run] [--label staging]
        [--names final_check,support_all,quiz,quiz_judge,roadmap,guidance]

``--names`` limits the upload to those prompts (e.g. only the answer check,
single-call support, quiz v2, quiz grader, roadmap and guidance v2 prompts).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from qa_agent.prompts import _DEFAULTS, PromptStore, remote_prompt_name


def _is_not_found(exc: BaseException) -> bool:
    return getattr(exc, "status_code", None) == 404 or type(exc).__name__ == "NotFoundError"


def _latest_remote(client: Any, remote: str) -> Any | None:
    """The latest Langfuse version of ``remote``, or None when it does not exist."""
    try:
        return client.get_prompt(
            remote, label="latest", type="text", cache_ttl_seconds=0, max_retries=0
        )
    except Exception as exc:  # noqa: BLE001 - only 404 means "absent"
        if _is_not_found(exc):
            return None
        raise


def default_names() -> list[str]:
    names: list[str] = []
    for name, _, _ in _DEFAULTS:
        if name not in names:
            names.append(name)
    return names


def parse_names(raw: str | None) -> list[str] | None:
    """The --names value as a list (None when empty); unknown names exit."""
    names = list(dict.fromkeys(n.strip() for n in (raw or "").split(",") if n.strip()))
    unknown = [n for n in names if n not in default_names()]
    if unknown:
        raise SystemExit(f"unknown prompt name(s): {', '.join(unknown)}; "
                         f"known: {', '.join(default_names())}")
    return names or None


def sync(
    client: Any,
    store: PromptStore,
    label: str = "production",
    dry_run: bool = False,
    names: list[str] | None = None,
) -> list[dict]:
    """Plan and (unless ``dry_run``) apply the upload; returns one action per name.

    Actions: "create" (no remote prompt yet), "update" (text differs from the
    latest version), "label" (text matches, label moved to the latest
    version), "unchanged".
    """
    actions: list[dict] = []
    for name in names or default_names():
        local = store.get_local_active(name)
        if local is None:
            continue
        remote = remote_prompt_name(name)
        latest = None if dry_run and client is None else _latest_remote(client, remote)
        if latest is None:
            action = "create"
        elif latest.prompt != local.text:
            action = "update"
        elif label not in (getattr(latest, "labels", None) or []):
            action = "label"
        else:
            action = "unchanged"

        entry = {
            "name": name,
            "remote": remote,
            "action": action,
            "local_version": local.version,
            "remote_version": int(latest.version) if latest is not None else None,
        }
        if not dry_run:
            if action in ("create", "update"):
                created = client.create_prompt(
                    name=remote,
                    type="text",
                    prompt=local.text,
                    labels=[label],
                    commit_message=f"sync from local {name} v{local.version}",
                )
                entry["remote_version"] = int(created.version)
            elif action == "label":
                client.update_prompt(name=remote, version=int(latest.version), new_labels=[label])
        actions.append(entry)
    return actions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    parser.add_argument("--label", default="production", help="label for new versions (default production)")
    parser.add_argument("--names", default="", help="comma-separated prompt names (default: all)")
    args = parser.parse_args(argv)

    import logging

    from langfuse import get_client

    from qa_agent.config import get_settings

    # A missing prompt is expected on the first sync; keep the SDK quiet about it.
    logging.getLogger("langfuse").setLevel(logging.ERROR)

    configured = get_settings().langfuse.is_configured
    if not configured and not args.dry_run:
        print("Langfuse is not configured: set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY "
              "and LANGFUSE_HOST in .env", file=sys.stderr)
        return 2

    store = PromptStore(source="local")
    try:
        client = get_client() if configured else None
        actions = sync(client, store, label=args.label, dry_run=args.dry_run,
                       names=parse_names(args.names))
    finally:
        store.close()

    verb = "would" if args.dry_run else "did"
    for a in actions:
        remote_v = a["remote_version"] if a["remote_version"] is not None else "-"
        print(f"{a['remote']:<26} {verb} {a['action']:<9} local v{a['local_version']}  "
              f"remote v{remote_v}  label={args.label}")
    changed = sum(1 for a in actions if a["action"] != "unchanged")
    print(f"{len(actions)} prompts, {changed} {'to change' if args.dry_run else 'changed'}")
    if client is not None:
        client.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
