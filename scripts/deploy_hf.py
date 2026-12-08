"""Upload this repository to a Hugging Face Space (Docker SDK).

Usage:
    uv run python scripts/deploy_hf.py --dry-run     # list the files, no token needed
    uv run python scripts/deploy_hf.py --create --no-upload  # create the Space and the data repo only
    uv run python scripts/deploy_hf.py --create      # create both (no-op if they exist), then upload
    uv run python scripts/deploy_hf.py               # upload (the Space rebuilds on every upload)

Reads HF_TOKEN, HF_SPACE (owner/name) and HF_DATA_REPO (owner/name, the
private dataset that keeps data/) from the environment or .env. The token is
handed to the hub client only; it is never printed. EXCLUDE_PATTERNS keeps
secrets (.env), data/, local tool folders and caches out of the upload, on
top of the .gitignore that upload_folder also honours. --create makes the
Space with the docker SDK (public unless --private-space) and the dataset
private; both calls are no-ops when the repo exists. Space secrets are set
by hand in the Space settings (docs/deploy.md), never by this script.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]

# fnmatch patterns on POSIX paths relative to the root ("*" also matches "/").
EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".env",
    "*/.env",
    ".env.local",
    ".streamlit/secrets*.toml",  # scripts/scc_secrets.py output, Streamlit secrets
    "data/*",
    "chroma_data/*",
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite",
    "*.sqlite3",
    ".claude/*",
    ".agents/*",
    ".venv/*",
    "venv/*",
    "__pycache__/*",
    "*/__pycache__/*",
    "*.py[cod]",
    ".pytest_cache/*",
    ".ruff_cache/*",
    ".mypy_cache/*",
    ".vscode/*",
    ".idea/*",
    ".git/*",
    "*.egg-info/*",
    "dist/*",
    "build/*",
    "tests/replay/*",
    ".python-version",
    "*.log",
    "*.swp",
    "*.swo",
    ".DS_Store",
    "Thumbs.db",
)

_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def _excluded(rel: str) -> bool:
    return any(fnmatch.fnmatchcase(rel, pattern) for pattern in EXCLUDE_PATTERNS)


def files_to_upload(root: Path) -> list[str]:
    """POSIX paths under ``root`` that the upload sends, sorted."""
    root = Path(root)
    found: list[str] = []
    for folder, dirs, files in os.walk(root):
        rel_dir = Path(folder).relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        dirs[:] = [d for d in dirs if not _excluded(f"{prefix}{d}/x")]
        found.extend(f"{prefix}{name}" for name in files if not _excluded(f"{prefix}{name}"))
    return sorted(found)


def _git_head(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def _hf_api(token: str) -> Any:
    from huggingface_hub import HfApi

    return HfApi(token=token)


def _load_env(root: Path) -> None:
    from dotenv import load_dotenv

    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(env_file)  # never overrides a variable that is already set


def _dry_run(root: Path) -> int:
    files = files_to_upload(root)
    total = sum((root / name).stat().st_size for name in files)
    for name in files:
        print(name)
    print(f"{len(files)} files, {total / 1_000_000:.1f} MB would be uploaded.")
    return 0


def main(argv: list[str] | None = None, api_factory: Callable[[str], Any] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload the repo to the Hugging Face Space HF_SPACE.")
    parser.add_argument("--create", action="store_true",
                        help="create the Space (docker SDK) and the private dataset HF_DATA_REPO first")
    parser.add_argument("--dry-run", action="store_true", help="list the files that would be uploaded")
    parser.add_argument("--private-space", action="store_true", help="with --create: make the Space private")
    parser.add_argument("--no-upload", action="store_true",
                        help="with --create: create the repos but upload nothing (push data/ first)")
    parser.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    _load_env(root)

    if args.dry_run:
        return _dry_run(root)

    space = (os.getenv("HF_SPACE") or "").strip()
    data_repo = (os.getenv("HF_DATA_REPO") or "").strip()
    token = (os.getenv("HF_TOKEN") or "").strip()
    if not _REPO_ID.match(space):
        print("Set HF_SPACE to owner/space-name (in .env or the environment).", file=sys.stderr)
        return 2
    if data_repo and not _REPO_ID.match(data_repo):
        print("HF_DATA_REPO must be owner/dataset-name.", file=sys.stderr)
        return 2
    if not token:
        print("Set HF_TOKEN (a write token) in .env.", file=sys.stderr)
        return 2

    api = (api_factory or _hf_api)(token)
    if args.create:
        api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True,
                        private=args.private_space)
        print(f"Space ready: https://huggingface.co/spaces/{space}")
        if data_repo:
            api.create_repo(data_repo, repo_type="dataset", private=True, exist_ok=True)
            print(f"Private data repo ready: https://huggingface.co/datasets/{data_repo}")
        else:
            print("HF_DATA_REPO is not set: no data repo created (data/ will not survive restarts).")

    if args.no_upload:
        print("--no-upload: nothing uploaded.")
        return 0
    head = _git_head(root)
    api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=str(root),
        ignore_patterns=list(EXCLUDE_PATTERNS),
        commit_message=f"Deploy {head}" if head else "Deploy",
    )
    print(f"Uploaded. The Space rebuilds now: https://huggingface.co/spaces/{space}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
