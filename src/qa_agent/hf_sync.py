"""Keep data/ in a private Hugging Face dataset between Space restarts.

A Space's disk is wiped on every restart and rebuild, so the hosted app
keeps its state in a private dataset repo (HF_DATA_REPO, read and written
with HF_TOKEN):

- pull: at container start (scripts/space_start.py), snapshot_download the
  dataset into a temp folder and restore what is missing from data/: the
  SQLite database, the visitor quota database, the JSON ledgers and the
  Chroma index (chroma.tar.gz). An existing local file is kept unless
  ``force``; a replaced index is moved to data/backups/, never deleted. A
  missing or empty repo is a first boot. A failed pull (network, bad
  archive) is logged, never raised, so the app still starts, and it blocks
  pushes for this data folder: pushing an empty data/ would overwrite the
  good copy in the dataset. ``push --force`` lifts the block.
- push: a consistent snapshot in a temp folder, uploaded with
  upload_folder (never deleting remote files): the SQLite databases through
  the sqlite3 backup API (WAL rows included), chroma.tar.gz written while
  holding the evidence index's file lock (no write lands half way through),
  and copies of the JSON ledgers.
- BackgroundPusher: a daemon thread that pushes every HF_DATA_PUSH_MINUTES
  (default 30, at least 5) when the files changed since the last sync. The
  console starts one per process (console/data_sync.py), only on a Space.

What was synced last is kept in data/.hf_sync_state.json (pull status and a
fingerprint of sizes and modification times). The token is passed to the
hub client and never printed or logged.

CLI: ``python scripts/hf_data_sync.py pull|push [--force] [--if-changed]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tarfile
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterator, Mapping

logger = logging.getLogger(__name__)

DB_NAME = "qa_agent.db"
QUOTA_NAME = "visitor_quota.db"
CHROMA_ARCHIVE = "chroma.tar.gz"
STATE_NAME = ".hf_sync_state.json"
DEFAULT_PUSH_MINUTES = 30
MIN_PUSH_MINUTES = 5

IndexLock = Callable[[Path], ContextManager[Any]]


class SyncRefused(RuntimeError):
    """A push would overwrite the dataset with data from a failed pull."""


# --- settings ------------------------------------------------------------------


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def repo_id(env: Mapping[str, str] | None = None) -> str:
    """HF_DATA_REPO (owner/name), stripped; empty when unset."""
    return (_env(env).get("HF_DATA_REPO") or "").strip()


def token(env: Mapping[str, str] | None = None) -> str:
    """HF_TOKEN, stripped; empty when unset. Never print it."""
    return (_env(env).get("HF_TOKEN") or "").strip()


def enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when both HF_DATA_REPO and HF_TOKEN are set."""
    return bool(repo_id(env) and token(env))


def on_space(env: Mapping[str, str] | None = None) -> bool:
    """True inside a Space (SPACE_ID / HF_SPACE_ID are set by the Space
    runtime), or when HF_DATA_PUSH=1 asks for pushes elsewhere."""
    values = _env(env)
    if (values.get("HF_DATA_PUSH") or "").strip() == "1":
        return True
    return bool((values.get("SPACE_ID") or values.get("HF_SPACE_ID") or "").strip())


def push_interval_s(env: Mapping[str, str] | None = None) -> float:
    """HF_DATA_PUSH_MINUTES in seconds; default 30 minutes, at least 5."""
    try:
        minutes = float((_env(env).get("HF_DATA_PUSH_MINUTES") or "").strip())
    except ValueError:
        minutes = DEFAULT_PUSH_MINUTES
    if minutes != minutes:  # NaN
        minutes = DEFAULT_PUSH_MINUTES
    return max(minutes, MIN_PUSH_MINUTES) * 60


@dataclass(frozen=True)
class SyncPaths:
    """The local files that are synced. Remote names: qa_agent.db,
    visitor_quota.db, chroma.tar.gz and each JSON file's own name."""

    data_dir: Path
    db: Path
    quota_db: Path
    chroma: Path
    json_files: tuple[Path, ...] = field(default_factory=tuple)

    @property
    def state_file(self) -> Path:
        return self.data_dir / STATE_NAME

    @classmethod
    def from_settings(cls) -> "SyncPaths":
        """The paths the app uses (QA_AGENT_DB_PATH, QA_AGENT_QUOTA_DB,
        ANTHROPIC_SPEND_PATH honoured)."""
        from qa_agent.config import PROJECT_ROOT, AccessConfig, get_settings

        settings = get_settings()
        data_dir = settings.db_path.parent
        return cls(
            data_dir=data_dir,
            db=settings.db_path,
            quota_db=AccessConfig.from_env().quota_db,
            chroma=data_dir / "chroma",
            json_files=(
                settings.anthropic.spend_path,
                PROJECT_ROOT / "data" / "openalex_budget.json",
            ),
        )

    def sqlite_targets(self) -> dict[str, Path]:
        return {DB_NAME: self.db, QUOTA_NAME: self.quota_db}

    def json_targets(self) -> dict[str, Path]:
        return {path.name: path for path in self.json_files}


# --- state ---------------------------------------------------------------------


def read_state(paths: SyncPaths) -> dict:
    """data/.hf_sync_state.json, or {} when absent or unreadable."""
    try:
        return json.loads(paths.state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_state(paths: SyncPaths, **updates: Any) -> None:
    state = read_state(paths)
    state.update(updates)
    state["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, paths.state_file)


def _tracked_files(paths: SyncPaths) -> Iterator[Path]:
    for db in paths.sqlite_targets().values():
        yield db
        yield db.with_name(db.name + "-wal")
    yield from paths.json_targets().values()
    if paths.chroma.is_dir():
        yield from sorted(p for p in paths.chroma.rglob("*") if p.is_file())


def fingerprint(paths: SyncPaths) -> str:
    """A hash of the name, size and modification time of every synced file."""
    digest = hashlib.sha256()
    for path in _tracked_files(paths):
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


# --- index lock ----------------------------------------------------------------


def index_lock(chroma: Path) -> ContextManager[Any]:
    """The evidence index's cross-process file lock (data/chroma.lock), the
    same one every EvidenceIndex call holds. Opens no Chroma client."""
    from qa_agent.evidence.index import _handle_for

    return _handle_for(Path(chroma).resolve()).locked()


# --- pull ----------------------------------------------------------------------


@dataclass
class PullResult:
    """status: restored | kept (all present locally) | empty (first boot) |
    failed | skipped (not configured)."""

    status: str
    restored: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    error: str = ""


def _snapshot_download(**kwargs: Any) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def _missing_repo(exc: Exception) -> bool:
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    return isinstance(exc, (RepositoryNotFoundError, RevisionNotFoundError))


def _copy_in(source: Path, target: Path) -> None:
    """Copy ``source`` over ``target`` through a temp file (atomic rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".pull-tmp")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)


def _restore_sqlite(source: Path, target: Path) -> None:
    for suffix in ("-wal", "-shm"):
        stale = target.with_name(target.name + suffix)
        if stale.exists():
            stale.unlink()
    _copy_in(source, target)


def _extract_chroma(archive: Path, data_dir: Path) -> Path:
    """Extract chroma.tar.gz into a fresh folder under data/ and return the
    extracted chroma/ folder. tarfile's "data" filter refuses members that
    leave the folder, links outside it and special files."""
    work = Path(tempfile.mkdtemp(prefix=".chroma_pull_", dir=data_dir))
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(work, filter="data")
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    extracted = work / "chroma"
    if not extracted.is_dir():
        shutil.rmtree(work, ignore_errors=True)
        raise ValueError(f"{CHROMA_ARCHIVE} has no chroma/ folder")
    return extracted


def _has_files(folder: Path) -> bool:
    return folder.is_dir() and any(folder.iterdir())


def _restore_chroma(archive: Path, paths: SyncPaths, force: bool, lock: IndexLock) -> bool:
    """Put the archived index at data/chroma. False when a local index is
    kept (present and not ``force``)."""
    if _has_files(paths.chroma) and not force:
        return False
    extracted = _extract_chroma(archive, paths.data_dir)
    try:
        if _has_files(paths.chroma):
            with lock(paths.chroma):
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                aside = paths.data_dir / "backups" / f"chroma_replaced_{stamp}"
                aside.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(paths.chroma), str(aside))
                logger.info("Moved the local index aside to %s", aside)
                shutil.move(str(extracted), str(paths.chroma))
        else:
            if paths.chroma.exists():
                paths.chroma.rmdir()  # empty folder
            shutil.move(str(extracted), str(paths.chroma))
    finally:
        shutil.rmtree(extracted.parent, ignore_errors=True)
    return True


def _restore(staging: Path, paths: SyncPaths, force: bool, lock: IndexLock) -> PullResult:
    result = PullResult(status="empty")
    targets: dict[str, tuple[Path, Callable[[Path, Path], None]]] = {}
    for name, target in paths.sqlite_targets().items():
        targets[name] = (target, _restore_sqlite)
    for name, target in paths.json_targets().items():
        targets[name] = (target, _copy_in)
    for name, (target, restore) in targets.items():
        source = staging / name
        if not source.is_file():
            continue
        if target.exists() and not force:
            result.skipped.append(name)
            continue
        restore(source, target)
        result.restored.append(name)
    archive = staging / CHROMA_ARCHIVE
    if archive.is_file():
        if _restore_chroma(archive, paths, force, lock):
            result.restored.append("chroma")
        else:
            result.skipped.append("chroma")
    if result.restored:
        result.status = "restored"
    elif result.skipped:
        result.status = "kept"
    return result


def pull(
    paths: SyncPaths,
    repo: str,
    hf_token: str,
    *,
    force: bool = False,
    download: Callable[..., Any] | None = None,
    index_lock: IndexLock = index_lock,
) -> PullResult:
    """Restore data/ from the dataset ``repo``. Never raises: a failure is
    logged and returned as status "failed" (and blocks later pushes)."""
    download = download or _snapshot_download
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="hf_pull_") as tmp:
            staging = Path(tmp) / "snapshot"
            try:
                download(repo_id=repo, repo_type="dataset", local_dir=staging, token=hf_token)
            except Exception as exc:  # noqa: BLE001 - classified below
                if not _missing_repo(exc):
                    raise
                logger.info("Data repo %s not found or empty: first boot, nothing to restore", repo)
                result = PullResult(status="empty")
            else:
                result = _restore(staging, paths, force, index_lock)
    except Exception as exc:  # noqa: BLE001 - the app must start anyway
        logger.error("Pull from %s failed (pushes stay off until a forced push): %s",
                     repo, type(exc).__name__)
        result = PullResult(status="failed", error=f"{type(exc).__name__}: {exc}")
        _write_state(paths, pull=result.status)
        return result
    logger.info("Pull from %s: %s (restored %s, kept %s)", repo, result.status,
                ", ".join(result.restored) or "nothing", ", ".join(result.skipped) or "nothing")
    _write_state(paths, pull=result.status, synced=fingerprint(paths))
    return result


# --- push ----------------------------------------------------------------------


def _backup_sqlite(source: Path, target: Path) -> None:
    """A consistent copy of a live SQLite database (WAL rows included)."""
    src = sqlite3.connect(source, timeout=30)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def snapshot(paths: SyncPaths, out_dir: Path, lock: IndexLock = index_lock) -> list[str]:
    """Write the push snapshot into ``out_dir``; return the file names."""
    written: list[str] = []
    for name, source in paths.sqlite_targets().items():
        if source.is_file():
            _backup_sqlite(source, out_dir / name)
            written.append(name)
    for name, source in paths.json_targets().items():
        if source.is_file():
            shutil.copy2(source, out_dir / name)
            written.append(name)
    if _has_files(paths.chroma):
        with lock(paths.chroma):
            with tarfile.open(out_dir / CHROMA_ARCHIVE, "w:gz") as tar:
                tar.add(paths.chroma, arcname="chroma")
        written.append(CHROMA_ARCHIVE)
    return written


def _hf_api(hf_token: str) -> Any:
    from huggingface_hub import HfApi

    return HfApi(token=hf_token)


def push(
    paths: SyncPaths,
    repo: str,
    hf_token: str,
    *,
    api: Any = None,
    force: bool = False,
    index_lock: IndexLock = index_lock,
) -> bool:
    """Upload a snapshot of data/ to the dataset ``repo``. False when there
    is nothing to send. SyncRefused after a failed pull unless ``force``."""
    if read_state(paths).get("pull") == "failed" and not force:
        raise SyncRefused(
            "The last pull failed, so data/ may be empty or stale; pushing it would overwrite "
            "the dataset. Pull again, or push with --force if data/ is the copy to keep."
        )
    seen = fingerprint(paths)
    with tempfile.TemporaryDirectory(prefix="hf_push_") as tmp:
        staging = Path(tmp)
        names = snapshot(paths, staging, index_lock)
        if not names:
            logger.info("Nothing to push from %s", paths.data_dir)
            return False
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        (api or _hf_api(hf_token)).upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=str(staging),
            commit_message=f"Data snapshot {stamp}",
            token=hf_token,
        )
    state = {"synced": seen}
    if force:
        state["pull"] = "overridden"
    _write_state(paths, **state)
    logger.info("Pushed %s to %s", ", ".join(names), repo)
    return True


def push_if_changed(
    paths: SyncPaths,
    repo: str,
    hf_token: str,
    *,
    api: Any = None,
    index_lock: IndexLock = index_lock,
) -> bool:
    """Push when the files changed since the last sync; False otherwise and
    after a failed pull (logged)."""
    state = read_state(paths)
    if state.get("pull") == "failed":
        logger.warning("Push skipped: the last pull failed (see scripts/hf_data_sync.py push --force)")
        return False
    if state.get("synced") == fingerprint(paths):
        return False
    return push(paths, repo, hf_token, api=api, index_lock=index_lock)


class BackgroundPusher:
    """A daemon thread that calls push_if_changed every ``every_s`` seconds."""

    def __init__(
        self,
        paths: SyncPaths,
        repo: str,
        hf_token: str,
        every_s: float,
        *,
        api: Any = None,
        index_lock: IndexLock = index_lock,
    ) -> None:
        self.paths = paths
        self.repo = repo
        self._token = hf_token
        self.every_s = every_s
        self._api = api
        self._lock = index_lock
        self._stop = threading.Event()
        self.thread: threading.Thread | None = None

    def __repr__(self) -> str:  # never shows the token
        return f"BackgroundPusher(repo={self.repo!r}, every_s={self.every_s})"

    def tick(self) -> bool:
        """One check-and-push; errors are logged, never raised."""
        try:
            return push_if_changed(self.paths, self.repo, self._token, api=self._api,
                                   index_lock=self._lock)
        except Exception as exc:  # noqa: BLE001 - retried at the next tick
            logger.error("Background push to %s failed: %s", self.repo, type(exc).__name__)
            return False

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            self.tick()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="hf-data-pusher", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()


# --- CLI -----------------------------------------------------------------------


def pull_from_env(force: bool = False) -> PullResult:
    """pull() with HF_DATA_REPO / HF_TOKEN; "skipped" when either is unset."""
    if not enabled():
        return PullResult(status="skipped")
    return pull(SyncPaths.from_settings(), repo_id(), token(), force=force,
                download=_snapshot_download)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync data/ with the private HF dataset (HF_DATA_REPO).")
    parser.add_argument("action", choices=("pull", "push"))
    parser.add_argument("--force", action="store_true",
                        help="pull: overwrite local files; push: push even after a failed pull")
    parser.add_argument("--if-changed", action="store_true",
                        help="push only when data/ changed since the last sync")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from qa_agent import config  # noqa: F401 - loads .env

    if not enabled():
        print("HF_DATA_REPO or HF_TOKEN is not set: nothing to sync.")
        return 0
    paths = SyncPaths.from_settings()
    if args.action == "pull":
        result = pull(paths, repo_id(), token(), force=args.force, download=_snapshot_download)
        print(f"pull: {result.status}; restored: {', '.join(result.restored) or 'nothing'}; "
              f"kept local: {', '.join(result.skipped) or 'nothing'}")
        return 0
    try:
        if args.if_changed:
            sent = push_if_changed(paths, repo_id(), token())
        else:
            sent = push(paths, repo_id(), token(), force=args.force)
    except SyncRefused as exc:
        print(f"push refused: {exc}")
        return 1
    print("push: uploaded" if sent else "push: nothing to upload")
    return 0

