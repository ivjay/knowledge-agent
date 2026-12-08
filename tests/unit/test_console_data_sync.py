"""The console's background data pusher starter (offline, no thread runs)."""

from __future__ import annotations

import pytest

from qa_agent import hf_sync
from qa_agent.console import data_sync

SPACE_ENV = {"SPACE_ID": "owner/qa", "HF_DATA_REPO": "owner/qa-data", "HF_TOKEN": "hf_x"}


class FakePusher:
    started = 0

    def __init__(self, paths, repo, token, every_s, **kwargs):
        self.repo, self.every_s = repo, every_s

    def start(self):
        FakePusher.started += 1


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(data_sync, "_pusher", None)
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
