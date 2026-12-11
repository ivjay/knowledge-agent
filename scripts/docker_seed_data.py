"""Copy a local data/ folder into the Docker Compose data volume.

Run through Compose (compose.yaml, profile "seed"), with the app stopped:

    docker compose run --rm seed            # first time
    docker compose run --rm seed --force    # replace what the volume holds

The host's data/ is mounted read-only at /seed. The SQLite databases are
copied with SQLite's backup API (a consistent copy, WAL included); the
Chroma index and the small JSON state files are copied as files. Backups
(data/backups), lock files and data/chroma.owner are left out: the
container names itself the index owner on first use.

Stop the local Streamlit app first: the Chroma files are copied as they
are, without the index lock.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

DATABASES = ("qa_agent.db", "search_cache.db")
INDEX_DIR = "chroma"
SKIP_SUFFIXES = (".owner", ".lock", "-wal", "-shm", "-journal")


class SeedError(RuntimeError):
    """The copy cannot start (no source, or the volume already has data)."""


def _backup(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    with sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True) as source:
        target = sqlite3.connect(dst)
        try:
            source.backup(target)
        finally:
            target.close()


def seed(source: Path | str, target: Path | str, *, force: bool = False) -> list[str]:
    """Copy source (a data/ folder) into target; return the names copied."""
    source, target = Path(source), Path(target)
    if not (source / "qa_agent.db").is_file():
        raise SeedError(f"No qa_agent.db in {source}: mount the local data/ folder there.")
    if (target / "qa_agent.db").exists() and not force:
        raise SeedError("The volume already holds qa_agent.db; pass --force to replace it.")
    target.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in DATABASES:
        if (source / name).is_file():
            for suffix in ("-wal", "-shm"):
                (target / f"{name}{suffix}").unlink(missing_ok=True)
            _backup(source / name, target / name)
            copied.append(name)
    if (source / INDEX_DIR).is_dir():
        shutil.rmtree(target / INDEX_DIR, ignore_errors=True)
        shutil.copytree(source / INDEX_DIR, target / INDEX_DIR)
        copied.append(INDEX_DIR)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix == ".json" and not path.name.endswith(SKIP_SUFFIXES):
            shutil.copy2(path, target / path.name)
            copied.append(path.name)
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="/seed", help="the local data/ folder (default /seed)")
    parser.add_argument("--target", default="data", help="the volume's data folder (default data)")
    parser.add_argument("--force", action="store_true", help="replace data already in the volume")
    args = parser.parse_args(argv)
    try:
        copied = seed(args.source, args.target, force=args.force)
    except SeedError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Copied: " + ", ".join(copied))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
