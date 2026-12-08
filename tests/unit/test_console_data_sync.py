"""The console's background data pusher starter (offline, no thread runs)."""

from __future__ import annotations

import pytest

from qa_agent import hf_sync
from qa_agent.console import data_sync

SPACE_ENV = {"SPACE_ID": "owner/qa", "HF_DATA_REPO": "owner/qa-data", "HF_TOKEN": "hf_x"}


SCC_ENV = {"HF_DATA_PUSH": "1", "HF_DATA_REPO": "owner/qa-data", "HF_TOKEN": "hf_x"}
LAPTOP_ENV = {"HF_DATA_REPO": "owner/qa-data", "HF_TOKEN": "hf_x"}


class FakePusher:
    started = 0

    def __init__(self, paths, repo, token, every_s, **kwargs):
        self.repo, self.every_s = repo, every_s
        self.nudged = 0
        self.running = True
        self.last_result = ""
        self.last_tick_at = None

    def start(self):
        FakePusher.started += 1

    def nudge(self):
        self.nudged += 1


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(data_sync, "_pusher", None)
    monkeypatch.setattr(data_sync, "_pull_status", None)
    monkeypatch.setattr(data_sync, "BackgroundPusher", FakePusher)
    monkeypatch.setattr(data_sync, "_paths", lambda: hf_sync.SyncPaths(
        data_dir=tmp_path, db=tmp_path / "qa_agent.db", quota_db=tmp_path / "q.db",
        chroma=tmp_path / "chroma"))
    FakePusher.started = 0


def test_no_op_without_settings():
    assert data_sync.start_background_pusher({}) is False
    assert FakePusher.started == 0


def test_no_op_locally_even_with_repo_and_token():
    env = {"HF_DATA_REPO": "owner/qa-data", "HF_TOKEN": "hf_x"}
    assert data_sync.start_background_pusher(env) is False
    assert FakePusher.started == 0


def test_no_op_on_a_space_without_token():
    assert data_sync.start_background_pusher({"SPACE_ID": "owner/qa", "HF_DATA_REPO": "o/d"}) is False


def test_starts_once_per_process_on_a_space():
    assert data_sync.start_background_pusher(SPACE_ENV) is True
    assert data_sync.start_background_pusher(SPACE_ENV) is False
    assert FakePusher.started == 1
    assert data_sync._pusher.every_s == 30 * 60


def test_starter_errors_never_break_the_console(monkeypatch):
    def boom():
        raise OSError("disk")

    monkeypatch.setattr(data_sync, "_paths", boom)
    assert data_sync.start_background_pusher(SPACE_ENV) is False


def test_app_calls_the_starter():
    from pathlib import Path

    app = Path(data_sync.__file__).with_name("app.py").read_text(encoding="utf-8")
    assert "data_sync.start_background_pusher()" in app


def test_starts_on_streamlit_cloud_with_the_push_switch():
    assert data_sync.start_background_pusher({**SCC_ENV, "HF_DATA_PUSH_MINUTES": "5"}) is True
    assert data_sync._pusher.every_s == 5 * 60


# --- the start-up pull (Streamlit Community Cloud runs no entrypoint) -------------


class _Pulls:
    def __init__(self, status="restored"):
        self.calls: list = []
        self.status = status

    def __call__(self, paths, repo, token, **kwargs):
        self.calls.append((repo, token))
        return hf_sync.PullResult(status=self.status)


def test_pull_runs_once_per_process_when_hosted(monkeypatch):
    pulls = _Pulls()
    monkeypatch.setattr(data_sync, "_pull", pulls)
    assert data_sync.pull_hosted_data(SCC_ENV) == "restored"
    assert data_sync.pull_hosted_data(SCC_ENV) == "restored"
    assert pulls.calls == [("owner/qa-data", "hf_x")]


def test_a_laptop_never_pulls(monkeypatch):
    monkeypatch.setattr(data_sync, "_pull", lambda *a, **k: pytest.fail("a laptop must not pull"))
    assert data_sync.pull_hosted_data(LAPTOP_ENV) == "skipped"
    assert data_sync.pull_hosted_data({}) == "skipped"


def test_no_pull_when_the_space_entrypoint_already_pulled(monkeypatch):
    monkeypatch.setattr(data_sync, "_pull", lambda *a, **k: pytest.fail("pulled twice"))
    env = {"SPACE_ID": "owner/qa", "HF_DATA_REPO": "o/d", "HF_TOKEN": "t", data_sync.PULLED_ENV: "1"}
    assert data_sync.pull_hosted_data(env) == "entrypoint"


def test_pull_is_serialised_across_first_sessions(monkeypatch):
    import threading
    import time

    pulls = _Pulls()

    def slow(*a, **k):
        time.sleep(0.05)
        return pulls(*a, **k)

    monkeypatch.setattr(data_sync, "_pull", slow)
    results: list = []
    threads = [threading.Thread(target=lambda: results.append(data_sync.pull_hosted_data(SCC_ENV)))
               for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(pulls.calls) == 1 and results == ["restored"] * 6


def test_a_pull_error_never_breaks_the_console(monkeypatch):
    def boom():
        raise OSError("disk")

    monkeypatch.setattr(data_sync, "_paths", boom)
    assert data_sync.pull_hosted_data(SCC_ENV) == "failed"


def test_pull_status_failed_is_returned(monkeypatch):
    monkeypatch.setattr(data_sync, "_pull", _Pulls("failed"))
    assert data_sync.pull_hosted_data(SCC_ENV) == "failed"


# --- pushes soon after a run or a review ---------------------------------------------


def test_request_push_nudges_the_running_pusher():
    assert data_sync.request_push() is False  # no pusher: a laptop
    data_sync.start_background_pusher(SCC_ENV)
    assert data_sync.request_push() is True
    assert data_sync._pusher.nudged == 1


def test_request_push_never_raises(monkeypatch):
    class Broken:
        def nudge(self):
            raise RuntimeError("x")

    monkeypatch.setattr(data_sync, "_pusher", Broken())
    assert data_sync.request_push() is False


# --- status for the owner's diagnostics ----------------------------------------------


def test_status_on_a_laptop_says_not_hosted():
    status = data_sync.status(LAPTOP_ENV)
    assert status["hosted"] is False and status["pusher"] == "off"
    assert status["pull_this_process"] is None
    assert "hf_x" not in repr(status)


def test_status_when_hosted_reads_the_sync_state(monkeypatch):
    monkeypatch.setattr(data_sync, "_pull", _Pulls())
    data_sync.pull_hosted_data(SCC_ENV)
    data_sync.start_background_pusher(SCC_ENV)
    status = data_sync.status(SCC_ENV)
    assert status["hosted"] is True and status["pull_this_process"] == "restored"
    assert status["pusher"] == "running" and status["push_every_min"] == 30
    assert status["repo"] == "owner/qa-data" and "blocked" in status
    assert "hf_x" not in repr(status)


def test_app_pulls_before_anything_opens_the_store_and_nudges_after_each_run():
    from pathlib import Path

    app = Path(data_sync.__file__).with_name("app.py").read_text(encoding="utf-8").split('"""', 2)[2]
    pull = app.index("data_sync.pull_hosted_data()")
    assert "st.cache_resource" in app[:pull + 200]
    for opener in ("access.is_owner()", "runs.resources()", "runs.warm_embeddings()",
                   "data_sync.start_background_pusher()", "runs.bootstrap()"):
        assert pull < app.index(opener), opener
    assert app.index("data_sync.start_background_pusher()") < app.index("data_sync.request_push()")
    assert "finally:" in app[app.index("page.run()") - 400:app.index("data_sync.request_push()")]
