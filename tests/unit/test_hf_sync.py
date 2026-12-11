"""Data sync between data/ and a private Hugging Face dataset (offline).

No test reaches the network: snapshot_download and HfApi are fakes, and
every path lives under tmp_path.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import tarfile
from pathlib import Path

import httpx2
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from qa_agent import hf_sync

REPO = "owner/qa-data"
TOKEN = "hf_test_token_never_printed"


# --- helpers -------------------------------------------------------------------


def _paths(root: Path) -> hf_sync.SyncPaths:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    return hf_sync.SyncPaths(
        data_dir=data,
        db=data / "qa_agent.db",
        quota_db=data / "visitor_quota.db",
        chroma=data / "chroma",
        json_files=(data / "anthropic_spend.json", data / "openalex_budget.json"),
    )


def _make_db(path: Path, rows: int = 3, wal: bool = True) -> None:
    con = sqlite3.connect(path)
    if wal:
        con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS t (n INTEGER)")
    con.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
    con.commit()
    con.close()


def _count(path: Path) -> int:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    finally:
        con.close()


def _make_chroma(folder: Path) -> None:
    (folder / "seg").mkdir(parents=True, exist_ok=True)
    (folder / "chroma.sqlite3").write_bytes(b"sqlite-bytes")
    (folder / "seg" / "data_level0.bin").write_bytes(b"\x00" * 64)


def _not_found() -> RepositoryNotFoundError:
    request = httpx2.Request("GET", "https://huggingface.co/api/datasets/owner/qa-data")
    return RepositoryNotFoundError("Repository Not Found", response=httpx2.Response(404, request=request))


class FakeApi:
    """Records upload_folder calls and keeps a copy of each uploaded folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[dict] = []

    def upload_folder(self, **kwargs):
        copy = self.root / f"upload_{len(self.calls)}"
        shutil.copytree(kwargs["folder_path"], copy)
        self.calls.append({**kwargs, "copy": copy})
        return "commit"


def _remote(tmp_path: Path) -> Path:
    """A folder shaped like the dataset after a push."""
    remote = tmp_path / "remote"
    remote.mkdir()
    _make_db(remote / "qa_agent.db", rows=5, wal=False)
    _make_db(remote / "visitor_quota.db", rows=2, wal=False)
    (remote / "anthropic_spend.json").write_text(json.dumps({"2026-12-08": 0.5}), encoding="utf-8")
    chroma = tmp_path / "chroma_src"
    _make_chroma(chroma)
    with tarfile.open(remote / hf_sync.CHROMA_ARCHIVE, "w:gz") as tar:
        tar.add(chroma, arcname="chroma")
    (remote / ".gitattributes").write_text("*.db filter=lfs\n", encoding="utf-8")
    return remote


def _fake_download(remote: Path | None = None, error: Exception | None = None, seen: list | None = None):
    def download(**kwargs):
        if seen is not None:
            seen.append(kwargs)
        if error is not None:
            raise error
        shutil.copytree(remote, kwargs["local_dir"], dirs_exist_ok=True)
        return str(kwargs["local_dir"])

    return download


@contextlib.contextmanager
def _no_lock(_chroma):
    yield


HEAD = "a" * 40


@pytest.fixture(autouse=True)
def _offline_head(monkeypatch):
    """The dataset's head commit, looked up by pull(); never the network."""
    monkeypatch.setattr(hf_sync, "_remote_head", lambda repo, tok: HEAD)


# --- env guards ----------------------------------------------------------------


def test_enabled_needs_repo_and_token():
    assert not hf_sync.enabled({})
    assert not hf_sync.enabled({"HF_DATA_REPO": REPO})
    assert not hf_sync.enabled({"HF_TOKEN": TOKEN})
    assert not hf_sync.enabled({"HF_DATA_REPO": " ", "HF_TOKEN": TOKEN})
    assert hf_sync.enabled({"HF_DATA_REPO": REPO, "HF_TOKEN": TOKEN})


def test_on_space_reads_the_space_runtime_variables():
    assert not hf_sync.on_space({})
    assert hf_sync.on_space({"SPACE_ID": "owner/qa"})
    assert hf_sync.on_space({"HF_SPACE_ID": "owner/qa"})
    assert hf_sync.on_space({"HF_DATA_PUSH": "1"})


def test_push_interval_has_a_floor():
    assert hf_sync.push_interval_s({}) == 30 * 60
    assert hf_sync.push_interval_s({"HF_DATA_PUSH_MINUTES": "10"}) == 600
    assert hf_sync.push_interval_s({"HF_DATA_PUSH_MINUTES": "1"}) == 5 * 60
    assert hf_sync.push_interval_s({"HF_DATA_PUSH_MINUTES": "x"}) == 30 * 60


# --- pull ----------------------------------------------------------------------


def test_pull_restores_databases_json_and_chroma(tmp_path):
    paths = _paths(tmp_path)
    seen: list = []
    result = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(_remote(tmp_path), seen=seen))

    assert result.status == "restored"
    assert _count(paths.db) == 5
    assert _count(paths.quota_db) == 2
    assert json.loads((paths.data_dir / "anthropic_spend.json").read_text()) == {"2026-12-08": 0.5}
    assert (paths.chroma / "chroma.sqlite3").read_bytes() == b"sqlite-bytes"
    assert (paths.chroma / "seg" / "data_level0.bin").exists()
    # The dataset's own files and HF metadata never land in data/.
    assert not (paths.data_dir / ".gitattributes").exists()
    assert not (paths.data_dir / ".cache").exists()
    assert not (paths.data_dir / hf_sync.CHROMA_ARCHIVE).exists()
    assert seen[0]["repo_id"] == REPO and seen[0]["repo_type"] == "dataset"
    assert seen[0]["token"] == TOKEN
    assert hf_sync.read_state(paths)["pull"] == "restored"


def test_pull_of_a_missing_repo_is_a_first_boot(tmp_path):
    paths = _paths(tmp_path)
    result = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(error=_not_found()))
    assert result.status == "empty"
    assert not paths.db.exists()
    assert hf_sync.read_state(paths)["pull"] == "empty"


def test_pull_of_an_empty_repo_is_a_first_boot(tmp_path):
    paths = _paths(tmp_path)
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / ".gitattributes").write_text("", encoding="utf-8")
    result = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(remote))
    assert result.status == "empty"
    assert result.restored == []


def test_pull_network_failure_is_logged_not_raised(tmp_path):
    paths = _paths(tmp_path)
    result = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(error=OSError("no route")))
    assert result.status == "failed"
    assert hf_sync.read_state(paths)["pull"] == "failed"


def test_pull_keeps_existing_files_unless_forced(tmp_path):
    paths = _paths(tmp_path)
    _make_db(paths.db, rows=1)
    _make_chroma(paths.chroma)
    (paths.chroma / "chroma.sqlite3").write_bytes(b"local")
    remote = _remote(tmp_path)

    result = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(remote))
    assert _count(paths.db) == 1
    assert (paths.chroma / "chroma.sqlite3").read_bytes() == b"local"
    assert "qa_agent.db" in result.skipped and "chroma" in result.skipped
    assert _count(paths.quota_db) == 2  # absent locally: restored

    forced = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(remote), force=True,
                          index_lock=_no_lock)
    assert forced.status == "restored"
    assert _count(paths.db) == 5
    assert (paths.chroma / "chroma.sqlite3").read_bytes() == b"sqlite-bytes"
    # The replaced index is moved aside, never deleted.
    backups = list((paths.data_dir / "backups").glob("chroma_replaced_*"))
    assert backups and (backups[0] / "chroma.sqlite3").read_bytes() == b"local"


def test_pull_refuses_an_archive_that_escapes_data(tmp_path):
    paths = _paths(tmp_path)
    remote = tmp_path / "remote"
    remote.mkdir()
    evil = tmp_path / "evil.txt"
    evil.write_text("x", encoding="utf-8")
    with tarfile.open(remote / hf_sync.CHROMA_ARCHIVE, "w:gz") as tar:
        tar.add(evil, arcname="../../escaped.txt")
    result = hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(remote))
    assert not (tmp_path / "escaped.txt").exists()
    assert not (paths.data_dir.parent / "escaped.txt").exists()
    assert result.status == "failed"


# --- push ----------------------------------------------------------------------


def test_push_uploads_a_consistent_snapshot(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    _make_db(paths.db, rows=4)
    _make_db(paths.quota_db, rows=1)
    (paths.data_dir / "anthropic_spend.json").write_text("{}", encoding="utf-8")
    _make_chroma(paths.chroma)
    api = FakeApi(tmp_path)

    events: list[str] = []

    @contextlib.contextmanager
    def lock(chroma):
        assert Path(chroma) == paths.chroma
        events.append("lock")
        yield
        events.append("unlock")

    real_open = tarfile.open

    def spy_open(*args, **kwargs):
        events.append("tar")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(hf_sync.tarfile, "open", spy_open)

    assert hf_sync.push(paths, REPO, TOKEN, api=api, index_lock=lock) is True
    # The index is copied under the lock and compressed after it.
    assert events == ["lock", "unlock", "tar"]

    call = api.calls[0]
    assert call["repo_id"] == REPO and call["repo_type"] == "dataset"
    assert call["token"] == TOKEN
    assert "delete_patterns" not in call  # a push never deletes remote files
    copy = call["copy"]
    names = sorted(p.name for p in copy.iterdir())
    assert names == sorted(["qa_agent.db", "visitor_quota.db", "anthropic_spend.json", hf_sync.CHROMA_ARCHIVE])
    assert _count(copy / "qa_agent.db") == 4  # the backup holds WAL rows too
    with real_open(copy / hf_sync.CHROMA_ARCHIVE, "r:gz") as tar:
        members = tar.getnames()
    assert "chroma/chroma.sqlite3" in members and "chroma/seg/data_level0.bin" in members
    assert hf_sync.read_state(paths)["synced"] == hf_sync.fingerprint(paths)


def test_push_with_nothing_to_send_uploads_nothing(tmp_path):
    paths = _paths(tmp_path)
    api = FakeApi(tmp_path)
    assert hf_sync.push(paths, REPO, TOKEN, api=api, index_lock=_no_lock) is False
    assert api.calls == []


def test_push_if_changed_skips_an_unchanged_folder(tmp_path):
    paths = _paths(tmp_path)
    _make_db(paths.db, rows=2)
    api = FakeApi(tmp_path)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=api, index_lock=_no_lock) is True
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=api, index_lock=_no_lock) is False
    _make_db(paths.db, rows=1)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=api, index_lock=_no_lock) is True
    assert len(api.calls) == 2


def test_pull_records_a_baseline_so_boot_does_not_push(tmp_path):
    paths = _paths(tmp_path)
    hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(_remote(tmp_path)))
    api = FakeApi(tmp_path)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=api, index_lock=_no_lock) is False
    assert api.calls == []


def test_push_refuses_after_a_failed_pull(tmp_path):
    """A failed pull leaves an empty or stale data/: pushing it would
    overwrite the good copy in the dataset."""
    paths = _paths(tmp_path)
    hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(error=OSError("timeout")))
    _make_db(paths.db, rows=1)
    api = FakeApi(tmp_path)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=api, index_lock=_no_lock) is False
    assert api.calls == []
    with pytest.raises(hf_sync.SyncRefused):
        hf_sync.push(paths, REPO, TOKEN, api=api, index_lock=_no_lock)
    assert hf_sync.push(paths, REPO, TOKEN, api=api, index_lock=_no_lock, force=True) is True


def test_background_pusher_tick_pushes_only_changes(tmp_path):
    paths = _paths(tmp_path)
    _make_db(paths.db, rows=2)
    api = FakeApi(tmp_path)
    pusher = hf_sync.BackgroundPusher(paths, REPO, TOKEN, every_s=600, api=api, index_lock=_no_lock)
    assert pusher.tick() is True
    assert pusher.tick() is False
    assert len(api.calls) == 1


def test_background_pusher_tick_survives_an_upload_error(tmp_path):
    paths = _paths(tmp_path)
    _make_db(paths.db, rows=2)

    class Broken:
        def upload_folder(self, **kwargs):
            raise OSError("hub down")

    pusher = hf_sync.BackgroundPusher(paths, REPO, TOKEN, every_s=600, api=Broken(), index_lock=_no_lock)
    assert pusher.tick() is False


def test_cli_never_prints_the_token(tmp_path, monkeypatch, capsys):
    paths = _paths(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HF_DATA_REPO", REPO)
    monkeypatch.setattr(hf_sync, "SyncPaths", type("P", (), {"from_settings": staticmethod(lambda: paths)}))
    monkeypatch.setattr(hf_sync, "_snapshot_download", _fake_download(error=_not_found()))
    assert hf_sync.main(["pull"]) == 0
    out = capsys.readouterr()
    assert TOKEN not in out.out and TOKEN not in out.err


def test_cli_without_settings_is_a_no_op(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HF_DATA_REPO", "")
    assert hf_sync.main(["pull"]) == 0
    assert "not set" in capsys.readouterr().out


def test_default_index_lock_is_the_evidence_index_lock(tmp_path, monkeypatch):
    """push holds the same file lock as every EvidenceIndex call."""
    from filelock import FileLock, Timeout

    monkeypatch.setenv("INDEX_LOCK_TIMEOUT", "5")
    chroma = tmp_path / "data" / "chroma"
    chroma.mkdir(parents=True)
    with hf_sync.index_lock(chroma):
        other = FileLock(str(chroma.parent / "chroma.lock"))
        with pytest.raises(Timeout):
            other.acquire(timeout=0.1)
    other.acquire(timeout=1)
    other.release()


# --- hosted flag, sync set, status (Streamlit Community Cloud) -------------------


def test_hosted_needs_repo_token_and_a_space_or_the_push_switch():
    both = {"HF_DATA_REPO": REPO, "HF_TOKEN": TOKEN}
    assert not hf_sync.hosted({})
    assert not hf_sync.hosted(both)  # a laptop with deploy settings in .env
    assert not hf_sync.hosted({"HF_DATA_PUSH": "1", "HF_DATA_REPO": REPO})
    assert not hf_sync.hosted({**both, "HF_DATA_PUSH": "0"})
    assert hf_sync.hosted({**both, "HF_DATA_PUSH": "1"})  # Streamlit Community Cloud
    assert hf_sync.hosted({**both, "SPACE_ID": "owner/qa"})  # HF Space


def test_sync_set_from_settings_has_the_quota_db_and_usage_ledgers(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_AGENT_DB_PATH", str(tmp_path / "d" / "qa_agent.db"))
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(tmp_path / "d" / "visitor_quota.db"))
    monkeypatch.setenv("OPENROUTER_USAGE_PATH", str(tmp_path / "d" / "openrouter_usage.json"))
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "d" / "anthropic_spend.json"))
    paths = hf_sync.SyncPaths.from_settings()
    assert paths.quota_db == tmp_path / "d" / "visitor_quota.db"
    names = set(paths.json_targets())
    assert {"anthropic_spend.json", "openalex_budget.json", "openrouter_usage.json"} <= names
    assert "search_cache.db" not in names and "search_cache.db" not in paths.sqlite_targets()


def test_status_reports_pull_push_times_and_the_block(tmp_path):
    paths = _paths(tmp_path)
    assert hf_sync.sync_status(paths)["pull"] is None
    hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(_remote(tmp_path)))
    status = hf_sync.sync_status(paths)
    assert status["pull"] == "restored" and status["pulled_at"] and not status["blocked"]
    assert status["pushed_at"] is None and status["changed"] is False
    _make_db(paths.db, rows=1)
    assert hf_sync.sync_status(paths)["changed"] is True
    hf_sync.push(paths, REPO, TOKEN, api=FakeApi(tmp_path), index_lock=_no_lock)
    status = hf_sync.sync_status(paths)
    assert status["pushed_at"] and status["changed"] is False


def test_status_after_a_failed_pull_is_blocked(tmp_path):
    paths = _paths(tmp_path)
    hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(error=OSError("timeout")))
    status = hf_sync.sync_status(paths)
    assert status["pull"] == "failed" and status["blocked"] is True and status["pulled_at"]


# --- background pusher: periodic and nudged (debounced) pushes ---------------------


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _pusher(tmp_path, clock, api=None, **kw):
    paths = _paths(tmp_path)
    return hf_sync.BackgroundPusher(paths, REPO, TOKEN, every_s=600, api=api or FakeApi(tmp_path),
                                    index_lock=_no_lock, clock=clock, **kw)


def test_periodic_push_is_due_every_interval(tmp_path):
    clock = _Clock()
    pusher = _pusher(tmp_path, clock)
    assert pusher.due_at() == 1600.0
    assert pusher.step() is None  # not due yet
    clock.t = 1600.0
    _make_db(pusher.paths.db, rows=1)
    assert pusher.step() is True
    assert pusher.due_at() == 2200.0
    assert pusher.last_result == "pushed"


def test_a_nudge_pushes_after_a_quiet_debounce(tmp_path):
    clock = _Clock()
    pusher = _pusher(tmp_path, clock, debounce_s=30, max_wait_s=120, min_gap_s=0)
    _make_db(pusher.paths.db, rows=1)
    pusher.nudge()
    assert pusher.due_at() == 1030.0
    clock.t = 1020.0
    pusher.nudge()  # more activity restarts the quiet period
    assert pusher.due_at() == 1050.0
    assert pusher.step() is None
    clock.t = 1050.0
    assert pusher.step() is True
    assert pusher.due_at() == 1650.0  # back to the periodic schedule


def test_constant_nudges_still_push_within_the_max_wait(tmp_path):
    clock = _Clock()
    pusher = _pusher(tmp_path, clock, debounce_s=30, max_wait_s=120, min_gap_s=0)
    for t in range(1000, 1200, 10):
        clock.t = float(t)
        pusher.nudge()
    assert pusher.due_at() == 1120.0


def test_nudged_pushes_keep_a_minimum_gap(tmp_path):
    clock = _Clock()
    pusher = _pusher(tmp_path, clock, debounce_s=10, max_wait_s=60, min_gap_s=300)
    _make_db(pusher.paths.db, rows=1)
    pusher.nudge()
    clock.t = 1010.0
    assert pusher.step() is True
    clock.t = 1020.0
    pusher.nudge()
    assert pusher.due_at() == 1310.0  # 300 s after the last push, not 1030


def test_a_nudge_with_nothing_changed_uploads_nothing(tmp_path):
    clock = _Clock()
    api = FakeApi(tmp_path)
    pusher = _pusher(tmp_path, clock, api=api, debounce_s=5, min_gap_s=0)
    _make_db(pusher.paths.db, rows=1)
    pusher.nudge()
    clock.t = 1005.0
    assert pusher.step() is True
    pusher.nudge()
    clock.t = 1010.0
    assert pusher.step() is False
    assert len(api.calls) == 1 and pusher.last_result == "unchanged"


def test_the_pusher_thread_pushes_soon_after_a_nudge(tmp_path):
    import time

    api = FakeApi(tmp_path)
    paths = _paths(tmp_path)
    pusher = hf_sync.BackgroundPusher(paths, REPO, TOKEN, every_s=3600, api=api, index_lock=_no_lock,
                                      debounce_s=0.05, max_wait_s=1, min_gap_s=0)
    _make_db(paths.db, rows=1)
    pusher.start()
    try:
        pusher.nudge()
        deadline = time.monotonic() + 10
        while not api.calls and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(api.calls) == 1
    finally:
        pusher.stop()
        pusher.thread.join(timeout=5)
    assert not pusher.thread.is_alive()


def test_pusher_records_an_error_without_the_token(tmp_path):
    class Broken:
        def upload_folder(self, **kwargs):
            raise OSError(f"hub down {TOKEN}")

    clock = _Clock()
    pusher = _pusher(tmp_path, clock, api=Broken())
    _make_db(pusher.paths.db, rows=1)
    assert pusher.tick() is False
    assert pusher.last_result == "error: OSError" and TOKEN not in repr(pusher)


def test_pusher_respects_a_failed_pull(tmp_path):
    clock = _Clock()
    api = FakeApi(tmp_path)
    pusher = _pusher(tmp_path, clock, api=api, debounce_s=1, min_gap_s=0)
    hf_sync.pull(pusher.paths, REPO, TOKEN, download=_fake_download(error=OSError("timeout")))
    _make_db(pusher.paths.db, rows=1)
    pusher.nudge()
    clock.t = 1001.0
    assert pusher.step() is False
    assert api.calls == [] and pusher.last_result == "blocked"


# --- CLI: create the dataset only --------------------------------------------------


def test_cli_create_makes_only_the_private_dataset(monkeypatch, capsys):
    calls: list = []

    class Api:
        def create_repo(self, repo, **kwargs):
            calls.append((repo, kwargs))

    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HF_DATA_REPO", REPO)
    monkeypatch.setattr(hf_sync, "_hf_api", lambda tok: Api())
    assert hf_sync.main(["create"]) == 0
    assert calls == [(REPO, {"repo_type": "dataset", "private": True, "exist_ok": True})]
    out = capsys.readouterr()
    assert REPO in out.out and TOKEN not in out.out + out.err


def test_cli_create_rejects_a_bad_repo_id(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HF_DATA_REPO", "no-slash")
    monkeypatch.setattr(hf_sync, "_hf_api", lambda tok: pytest.fail("must not call the hub"))
    assert hf_sync.main(["create"]) == 2


# --- optimistic concurrency: a push never overwrites a dataset it did not see -----


class _Commit:
    def __init__(self, oid: str) -> None:
        self.oid = oid


def _conflict() -> Exception:
    from huggingface_hub.errors import HfHubHTTPError

    request = httpx2.Request("POST", "https://huggingface.co/api/datasets/owner/qa-data/commit/main")
    return HfHubHTTPError("Precondition Failed", response=httpx2.Response(412, request=request))


class FakeHub:
    """A dataset whose head is a folder. upload_folder copies over it (no
    deletes) and, like the Hub, refuses a parent_commit that is not the head."""

    def __init__(self, root: Path) -> None:
        self.folder = root / "hub_head"
        self.folder.mkdir(parents=True)
        self.commits = 0
        self.calls: list[dict] = []

    @property
    def sha(self) -> str:
        return f"{self.commits:040x}"

    def head(self, repo, tok):
        return self.sha

    def download(self, **kwargs):
        assert kwargs.get("revision") == self.sha  # the files match the recorded head
        shutil.copytree(self.folder, kwargs["local_dir"], dirs_exist_ok=True)

    def upload_folder(self, **kwargs):
        self.calls.append(kwargs)
        parent = kwargs.get("parent_commit")
        if parent is not None and parent != self.sha:
            raise _conflict()
        shutil.copytree(kwargs["folder_path"], self.folder, dirs_exist_ok=True)
        self.commits += 1
        return _Commit(self.sha)


def test_pull_downloads_the_head_it_records(tmp_path):
    hub = FakeHub(tmp_path)
    _make_db(hub.folder / "qa_agent.db", rows=5, wal=False)
    paths = _paths(tmp_path / "box")
    assert hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head).status == "restored"
    assert hf_sync.read_state(paths)["remote_sha"] == hub.sha


def test_a_plain_pull_after_a_failed_pull_does_not_lift_the_block(tmp_path):
    """Failed pull, local writes, then a pull that keeps the local files:
    nothing proves data/ holds the dataset's rows, so pushes stay off."""
    hub = FakeHub(tmp_path)
    _make_db(hub.folder / "qa_agent.db", rows=500, wal=False)
    paths = _paths(tmp_path / "box")
    assert hf_sync.pull(paths, REPO, TOKEN, download=_fake_download(error=OSError("timeout"))).status == "failed"
    _make_db(paths.db, rows=1)
    again = hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head)
    assert again.status == "unverified" and "qa_agent.db" in again.skipped
    assert hf_sync.sync_status(paths)["blocked"] is True
    _make_db(paths.db, rows=1)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=hub, index_lock=_no_lock) is False
    with pytest.raises(hf_sync.SyncRefused, match="pull --force"):
        hf_sync.push(paths, REPO, TOKEN, api=hub, index_lock=_no_lock)
    assert hub.calls == [] and _count(hub.folder / "qa_agent.db") == 500
    # Taking the dataset's copy lifts the block.
    forced = hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head, force=True,
                          index_lock=_no_lock)
    assert forced.status == "restored" and hf_sync.sync_status(paths)["blocked"] is False


def test_a_kept_pull_on_the_head_this_folder_pushed_is_trusted(tmp_path):
    hub = FakeHub(tmp_path)
    paths = _paths(tmp_path / "laptop")
    assert hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head).status == "empty"
    _make_db(paths.db, rows=2)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=hub, index_lock=_no_lock) is True
    assert hf_sync.read_state(paths)["remote_sha"] == hub.sha
    kept = hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head)
    assert kept.status == "kept" and hf_sync.sync_status(paths)["blocked"] is False
    _make_db(paths.db, rows=1)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=hub, index_lock=_no_lock) is True
    assert _count(hub.folder / "qa_agent.db") == 3


def test_pushes_name_the_commit_they_build_on(tmp_path):
    hub = FakeHub(tmp_path)
    _make_db(hub.folder / "qa_agent.db", rows=5, wal=False)
    paths = _paths(tmp_path / "box")
    hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head)
    first = hub.sha
    _make_db(paths.db, rows=1)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=hub, index_lock=_no_lock) is True
    _make_db(paths.db, rows=1)
    assert hf_sync.push_if_changed(paths, REPO, TOKEN, api=hub, index_lock=_no_lock) is True
    assert [c["parent_commit"] for c in hub.calls] == [first, f"{1:040x}"]


def test_a_second_writer_is_refused_not_overwritten(tmp_path):
    """Old and new containers overlap (a redeploy): the old one's final push
    lands after the new one pulled. The new one's push must not drop it."""
    hub = FakeHub(tmp_path)
    _make_db(hub.folder / "qa_agent.db", rows=100, wal=False)
    old = _paths(tmp_path / "old")
    new = _paths(tmp_path / "new")
    hf_sync.pull(old, REPO, TOKEN, download=hub.download, head=hub.head)
    _make_db(old.db, rows=3)
    hf_sync.pull(new, REPO, TOKEN, download=hub.download, head=hub.head)
    assert hf_sync.push_if_changed(old, REPO, TOKEN, api=hub, index_lock=_no_lock) is True
    assert _count(hub.folder / "qa_agent.db") == 103
    _make_db(new.db, rows=1)
    with pytest.raises(hf_sync.SyncRefused):
        hf_sync.push_if_changed(new, REPO, TOKEN, api=hub, index_lock=_no_lock)
    assert _count(hub.folder / "qa_agent.db") == 103
    status = hf_sync.sync_status(new)
    assert status["blocked"] is True and "changed" in status["block_reason"]
    # Blocked from now on: no retry overwrites it either.
    assert hf_sync.push_if_changed(new, REPO, TOKEN, api=hub, index_lock=_no_lock) is False
    # The background pusher reports it as blocked.
    pusher = hf_sync.BackgroundPusher(new, REPO, TOKEN, 300, api=hub, index_lock=_no_lock)
    assert pusher.tick() is False and pusher.last_result == "blocked"
    assert _count(hub.folder / "qa_agent.db") == 103
    # A forced push is the owner's explicit choice: no parent check.
    assert hf_sync.push(new, REPO, TOKEN, api=hub, index_lock=_no_lock, force=True) is True
    assert hub.calls[-1].get("parent_commit") is None
    assert hf_sync.sync_status(new)["blocked"] is False


def test_the_background_pusher_blocks_on_a_conflict(tmp_path):
    hub = FakeHub(tmp_path)
    paths = _paths(tmp_path / "box")
    hf_sync.pull(paths, REPO, TOKEN, download=hub.download, head=hub.head)
    hub.commits += 1  # someone else pushed
    _make_db(paths.db, rows=1)
    pusher = hf_sync.BackgroundPusher(paths, REPO, TOKEN, 300, api=hub, index_lock=_no_lock)
    assert pusher.tick() is False and pusher.last_result == "blocked"
    assert TOKEN not in pusher.last_result
