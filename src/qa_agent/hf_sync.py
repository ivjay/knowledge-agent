"""Keep data/ in a private Hugging Face dataset between Space restarts.

A Space's (or a Streamlit Community Cloud app's) disk is wiped on every
restart and rebuild, so the hosted app keeps its state in a private dataset
repo (HF_DATA_REPO, read and written with HF_TOKEN). ``hosted()`` is the
switch: HF_DATA_REPO and HF_TOKEN set, and either SPACE_ID (set by the Space
runtime) or HF_DATA_PUSH=1 (set in the Streamlit Community Cloud secrets).
A laptop has neither, so it never pulls or pushes on its own.

- pull: once per process before anything opens data/ (scripts/space_start.py
  in the Docker Space; console/data_sync.pull_hosted_data on Streamlit
  Community Cloud, which runs no entrypoint script), snapshot_download the
  dataset into a temp folder and restore what is missing from data/: the
  SQLite database, the visitor quota database (so visitor limits survive a
  restart), the JSON ledgers (Claude spend, OpenAlex budget, OpenRouter
  usage) and the Chroma index (chroma.tar.gz). data/search_cache.db is not
  synced: it is a 7-day cache that changes on every live run and refills
  itself. An existing local file is kept unless
  ``force``; a replaced index is moved to data/backups/, never deleted. A
  missing or empty repo is a first boot. A failed pull (network, bad
  archive) is logged, never raised, so the app still starts, and it blocks
  pushes for this data folder: pushing an empty data/ would overwrite the
  good copy in the dataset. The pull records the dataset's head commit
  (remote_sha) and downloads exactly that commit. A pull that keeps local
  files is "unverified" (pushes stay blocked) unless this folder last
  synced with that same head: nothing else proves the kept files hold the
  dataset's rows. ``pull --force`` (take the dataset's copy) or ``push
  --force`` (keep data/) lifts a block.
- push: a consistent snapshot in a temp folder, uploaded with
  upload_folder (never deleting remote files): the SQLite databases through
  the sqlite3 backup API (WAL rows included), chroma.tar.gz written while
  holding the evidence index's file lock (no write lands half way through),
  and copies of the JSON ledgers. Each push names the commit data/ was
  synced with (upload_folder parent_commit), so the Hub refuses it when
  someone else pushed in between (an overlapping old container's final
  push, a laptop): the push is blocked ("the dataset changed") instead of
  silently dropping the other writer's rows. A forced push skips the check.
- BackgroundPusher: a daemon thread that pushes every HF_DATA_PUSH_MINUTES
  (default 30, at least 5) when the files changed since the last sync, and
  soon after a nudge (a finished run, a saved review): once nothing has
  nudged it for ``debounce_s`` (30 s), at most ``max_wait_s`` (120 s) after
  the first nudge, and never sooner than ``min_gap_s`` (120 s) after the
  previous push. The console starts one per process (console/data_sync.py),
  only when hosted().

What was synced last is kept in data/.hf_sync_state.json (pull status and
time, last push time, the dataset commit data/ matches (remote_sha), a
conflict flag and a fingerprint of sizes and modification times;
sync_status() reads it). The token is passed to the hub client and never
printed or logged.

CLI: ``python scripts/hf_data_sync.py pull|push|create [--force] [--if-changed]``
(create: make the private dataset HF_DATA_REPO, no upload).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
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
# Nudged pushes (after a run or a review): quiet time after the last nudge,
# the longest a busy console delays one, and the least time between two.
DEFAULT_DEBOUNCE_S = 30.0
DEFAULT_MAX_WAIT_S = 120.0
DEFAULT_MIN_GAP_S = 120.0
_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")

IndexLock = Callable[[Path], ContextManager[Any]]


class SyncRefused(RuntimeError):
    """A push would overwrite the dataset with data that never saw its
    current copy (a failed or unverified pull, or a conflicting push)."""

_LIFT = "Run `hf_data_sync.py pull --force` to take the dataset's copy, or `push --force` if data/ is the copy to keep."


def block_reason(state: Mapping[str, Any]) -> str:
    """Why pushes of this data folder are blocked; empty when they are not."""
    if state.get("conflict"):
        return ("The dataset changed since data/ was last synced (another writer pushed), so a push "
                "would drop those rows. " + _LIFT)
    if state.get("pull") == "failed":
        return "The last pull failed, so data/ may be empty or stale; pushing it would overwrite the dataset. " + _LIFT
    if state.get("pull") == "unverified":
        return ("The last pull kept local files that may be older than the dataset's copy; pushing them "
                "could overwrite newer rows. " + _LIFT)
    return ""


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


def hosted(env: Mapping[str, str] | None = None) -> bool:
    """True when this process is the hosted app and owns the dataset:
    enabled() and on_space() (SPACE_ID / HF_SPACE_ID, or HF_DATA_PUSH=1).
    Only then does the console pull at start and push in the background."""
    return enabled(env) and on_space(env)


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
        from qa_agent.config import PROJECT_ROOT, AccessConfig, OpenRouterConfig, get_settings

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
                OpenRouterConfig.from_env().usage_path,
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_state(paths: SyncPaths, **updates: Any) -> None:
    state = read_state(paths)
    state.update(updates)
    state["updated"] = _now_iso()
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
    """status: restored | kept (all present locally, same head as the last
    sync) | unverified (kept local files with no proof they match the
    dataset's head; pushes stay blocked) | empty (first boot) | failed |
    skipped (not configured)."""

    status: str
    restored: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    error: str = ""


def _snapshot_download(**kwargs: Any) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def _remote_head(repo: str, hf_token: str) -> str | None:
    """The dataset's current head commit sha (raises when the repo is missing)."""
    return getattr(_hf_api(hf_token).repo_info(repo, repo_type="dataset"), "sha", None) or None


def _is_conflict(exc: Exception) -> bool:
    """The Hub refused a commit whose parent_commit is no longer the head."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in (409, 412)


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
    head: Callable[[str, str], str | None] | None = None,
) -> PullResult:
    """Restore data/ from the dataset ``repo``. Never raises: a failure is
    logged and returned as status "failed" (and blocks later pushes). A pull
    that keeps local files is "unverified" (pushes stay blocked) unless this
    folder last synced with the same dataset head. ``head`` looks up the
    dataset's head commit (default: HfApi.repo_info)."""
    download = download or _snapshot_download
    head = head or _remote_head
    before = read_state(paths)
    sha: str | None = None
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="hf_pull_") as tmp:
            staging = Path(tmp) / "snapshot"
            try:
                sha = head(repo, hf_token)
                kwargs: dict[str, Any] = {"repo_id": repo, "repo_type": "dataset",
                                          "local_dir": staging, "token": hf_token}
                if sha:
                    kwargs["revision"] = sha  # the files match the commit recorded below
                download(**kwargs)
            except Exception as exc:  # noqa: BLE001 - classified below
                if not _missing_repo(exc):
                    raise
                logger.info("Data repo %s not found or empty: first boot, nothing to restore", repo)
                sha = None
                result = PullResult(status="empty")
            else:
                result = _restore(staging, paths, force, index_lock)
    except Exception as exc:  # noqa: BLE001 - the app must start anyway
        logger.error("Pull from %s failed (pushes stay off until a forced push): %s",
                     repo, type(exc).__name__)
        result = PullResult(status="failed", error=f"{type(exc).__name__}: {exc}")
        _write_state(paths, pull=result.status, pulled_at=_now_iso())
        return result
    if result.skipped and not (sha and before.get("remote_sha") == sha and not block_reason(before)):
        # Kept local files with no proof they hold the dataset's rows (a
        # failed pull before, another writer since, or no sync on record).
        result.status = "unverified"
        logger.warning("Pull from %s kept local files (%s) that may be older than the dataset: pushes "
                       "stay off until pull --force or push --force", repo, ", ".join(result.skipped))
        _write_state(paths, pull=result.status, pulled_at=_now_iso())
        return result
    logger.info("Pull from %s: %s (restored %s, kept %s)", repo, result.status,
                ", ".join(result.restored) or "nothing", ", ".join(result.skipped) or "nothing")
    _write_state(paths, pull=result.status, pulled_at=_now_iso(), synced=fingerprint(paths),
                 remote_sha=sha, conflict=False)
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
        # Copy under the index lock, compress after it: a question that
        # needs the index waits for the copy only.
        with tempfile.TemporaryDirectory(prefix="qa-chroma-") as tmp:
            copy = Path(tmp) / "chroma"
            with lock(paths.chroma):
                shutil.copytree(paths.chroma, copy)
            with tarfile.open(out_dir / CHROMA_ARCHIVE, "w:gz") as tar:
                tar.add(copy, arcname="chroma")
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
    is nothing to send. SyncRefused when pushes are blocked (block_reason)
    unless ``force``, and when the Hub reports that the dataset moved since
    the recorded commit (then pushes stay blocked). ``force`` skips both."""
    state = read_state(paths)
    reason = block_reason(state)
    if reason and not force:
        raise SyncRefused(reason)
    parent = None if force else state.get("remote_sha")
    seen = fingerprint(paths)
    with tempfile.TemporaryDirectory(prefix="hf_push_") as tmp:
        staging = Path(tmp)
        names = snapshot(paths, staging, index_lock)
        if not names:
            logger.info("Nothing to push from %s", paths.data_dir)
            return False
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        upload: dict[str, Any] = {
            "repo_id": repo,
            "repo_type": "dataset",
            "folder_path": str(staging),
            "commit_message": f"Data snapshot {stamp}",
            "token": hf_token,
        }
        if parent:
            upload["parent_commit"] = parent  # the Hub refuses it when someone else pushed since
        try:
            commit = (api or _hf_api(hf_token)).upload_folder(**upload)
        except Exception as exc:
            if parent and _is_conflict(exc):
                _write_state(paths, conflict=True)
                logger.error("Push to %s refused: the dataset changed since data/ was synced; "
                             "pushes are blocked", repo)
                raise SyncRefused(block_reason(read_state(paths))) from None
            raise
    # The commit this folder now matches; unknown when the client returns none.
    update: dict[str, Any] = {"synced": seen, "pushed_at": _now_iso(),
                              "remote_sha": getattr(commit, "oid", None) or None, "conflict": False}
    if force:
        update["pull"] = "overridden"
    _write_state(paths, **update)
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
    while pushes are blocked (logged)."""
    state = read_state(paths)
    if block_reason(state):
        logger.warning("Push skipped: %s", block_reason(state))
        return False
    if state.get("synced") == fingerprint(paths):
        return False
    return push(paths, repo, hf_token, api=api, index_lock=index_lock)


def sync_status(paths: SyncPaths) -> dict:
    """What the state file says about this data folder: last pull status and
    time, last push time, whether pushes are blocked and why (a failed or
    unverified pull, or another writer) and whether the files changed since
    the last sync."""
    state = read_state(paths)
    synced = state.get("synced")
    reason = block_reason(state)
    return {
        "pull": state.get("pull"),
        "pulled_at": state.get("pulled_at"),
        "pushed_at": state.get("pushed_at"),
        "blocked": bool(reason),
        "block_reason": reason or None,
        "changed": synced != fingerprint(paths) if synced else None,
    }


class BackgroundPusher:
    """A daemon thread that calls push_if_changed every ``every_s`` seconds
    and soon after nudge() (debounced; see the module docstring). Never
    calls Streamlit; errors are logged and kept in ``last_result``."""

    def __init__(
        self,
        paths: SyncPaths,
        repo: str,
        hf_token: str,
        every_s: float,
        *,
        api: Any = None,
        index_lock: IndexLock = index_lock,
        debounce_s: float = DEFAULT_DEBOUNCE_S,
        max_wait_s: float = DEFAULT_MAX_WAIT_S,
        min_gap_s: float = DEFAULT_MIN_GAP_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.paths = paths
        self.repo = repo
        self._token = hf_token
        self.every_s = every_s
        self.debounce_s = debounce_s
        self.max_wait_s = max(max_wait_s, debounce_s)
        self.min_gap_s = min_gap_s
        self._api = api
        self._lock = index_lock
        self._clock = clock
        self._state = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._first_nudge: float | None = None
        self._last_nudge: float | None = None
        self._last_attempt: float | None = None
        self._next_periodic = clock() + every_s
        self.thread: threading.Thread | None = None
        self.last_result = ""
        self.last_tick_at: str | None = None
        self.nudges = 0

    def __repr__(self) -> str:  # never shows the token
        return f"BackgroundPusher(repo={self.repo!r}, every_s={self.every_s})"

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive() and not self._stop.is_set()

    def nudge(self) -> None:
        """Ask for a push soon (data probably changed). Cheap; any thread."""
        with self._state:
            now = self._clock()
            if self._first_nudge is None:
                self._first_nudge = now
            self._last_nudge = now
            self.nudges += 1
        self._wake.set()

    def due_at(self) -> float:
        """When the next check-and-push is due (the clock's time scale)."""
        with self._state:
            due = self._next_periodic
            if self._first_nudge is not None and self._last_nudge is not None:
                nudged = min(self._last_nudge + self.debounce_s, self._first_nudge + self.max_wait_s)
                if self._last_attempt is not None:
                    nudged = max(nudged, self._last_attempt + self.min_gap_s)
                due = min(due, nudged)
            return due

    def step(self) -> bool | None:
        """Push now if due: True pushed, False nothing sent, None not due."""
        now = self._clock()
        if self.due_at() > now:
            return None
        with self._state:
            self._first_nudge = self._last_nudge = None
            self._last_attempt = now
            self._next_periodic = now + self.every_s
        return self.tick()

    def tick(self) -> bool:
        """One check-and-push; errors are logged, never raised."""
        self.last_tick_at = _now_iso()
        try:
            reason = block_reason(read_state(self.paths))
            if reason:
                logger.warning("Push skipped: %s", reason)
                self.last_result = "blocked"
                return False
            sent = push_if_changed(self.paths, self.repo, self._token, api=self._api,
                                   index_lock=self._lock)
        except SyncRefused:  # another writer pushed: blocked from now on
            self.last_result = "blocked"
            return False
        except Exception as exc:  # noqa: BLE001 - retried at the next tick
            logger.error("Background push to %s failed: %s", self.repo, type(exc).__name__)
            self.last_result = f"error: {type(exc).__name__}"
            return False
        self.last_result = "pushed" if sent else "unchanged"
        return sent

    def _run(self) -> None:
        while not self._stop.is_set():
            wait = self.due_at() - self._clock()
            if wait > 0:
                self._wake.wait(timeout=min(wait, 60.0))
                self._wake.clear()
                continue
            self.step()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="hf-data-pusher", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()


# --- CLI -----------------------------------------------------------------------


def pull_from_env(force: bool = False) -> PullResult:
    """pull() with HF_DATA_REPO / HF_TOKEN; "skipped" when either is unset."""
    if not enabled():
        return PullResult(status="skipped")
    return pull(SyncPaths.from_settings(), repo_id(), token(), force=force,
                download=_snapshot_download)


def create_dataset(repo: str, hf_token: str, *, api: Any = None) -> None:
    """Create the private dataset ``repo`` (a no-op when it exists)."""
    (api or _hf_api(hf_token)).create_repo(repo, repo_type="dataset", private=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync data/ with the private HF dataset (HF_DATA_REPO).")
    parser.add_argument("action", choices=("pull", "push", "create"),
                        help="create: make the private dataset HF_DATA_REPO (no upload)")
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
    if args.action == "create":
        if not _REPO_ID.match(repo_id()):
            print("HF_DATA_REPO must be owner/dataset-name.")
            return 2
        create_dataset(repo_id(), token())
        print(f"Private data repo ready: https://huggingface.co/datasets/{repo_id()}")
        return 0
    paths = SyncPaths.from_settings()
    if args.action == "pull":
        result = pull(paths, repo_id(), token(), force=args.force, download=_snapshot_download)
        print(f"pull: {result.status}; restored: {', '.join(result.restored) or 'nothing'}; "
              f"kept local: {', '.join(result.skipped) or 'nothing'}")
        reason = block_reason(read_state(paths))
        if reason:
            print(f"pushes blocked: {reason}")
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

