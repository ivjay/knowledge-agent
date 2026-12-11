"""scripts/docker_seed_data.py: copy a local data/ into the Docker volume
(offline, temp folders only)."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("_test_docker_seed", ROOT / "scripts" / "docker_seed_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


seed = _load()


def _make_source(root: Path) -> Path:
    src = root / "src"
    (src / "chroma" / "seg").mkdir(parents=True)
    (src / "chroma" / "chroma.sqlite3").write_bytes(b"index")
    (src / "chroma" / "seg" / "data.bin").write_bytes(b"vectors")
    (src / "backups" / "old").mkdir(parents=True)
    (src / "backups" / "old" / "x.db").write_bytes(b"big")
    (src / "chroma.owner").write_text("token", encoding="utf-8")
    (src / "chroma.lock").write_text("", encoding="utf-8")
    (src / "anthropic_spend.json").write_text("{}", encoding="utf-8")
    with sqlite3.connect(src / "qa_agent.db") as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE runs (id TEXT)")
        db.execute("INSERT INTO runs VALUES ('r1')")
    return src


def test_copies_databases_index_and_state(tmp_path):
    src = _make_source(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    copied = seed.seed(src, dst)
    with sqlite3.connect(dst / "qa_agent.db") as db:
        assert db.execute("SELECT id FROM runs").fetchall() == [("r1",)]
    assert (dst / "chroma" / "seg" / "data.bin").read_bytes() == b"vectors"
    assert (dst / "anthropic_spend.json").exists()
    assert "qa_agent.db" in copied and "chroma" in copied


def test_skips_backups_lock_and_owner_files(tmp_path):
    src = _make_source(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    seed.seed(src, dst)
    assert not (dst / "backups").exists()
    assert not (dst / "chroma.owner").exists()
    assert not (dst / "chroma.lock").exists()
    assert not list(dst.glob("*-wal")) and not list(dst.glob("*-shm"))


def test_refuses_a_volume_that_already_has_data(tmp_path):
    src = _make_source(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "qa_agent.db").write_bytes(b"existing")
    with pytest.raises(seed.SeedError):
        seed.seed(src, dst)
    assert (dst / "qa_agent.db").read_bytes() == b"existing"


def test_force_replaces_existing_data(tmp_path):
    src = _make_source(tmp_path)
    dst = tmp_path / "dst"
    (dst / "chroma").mkdir(parents=True)
    (dst / "chroma" / "stale.bin").write_bytes(b"old")
    (dst / "qa_agent.db").write_bytes(b"existing")
    seed.seed(src, dst, force=True)
    assert not (dst / "chroma" / "stale.bin").exists()
    with sqlite3.connect(dst / "qa_agent.db") as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone() == (1,)


def test_missing_source_is_an_error(tmp_path):
    with pytest.raises(seed.SeedError):
        seed.seed(tmp_path / "nope", tmp_path / "dst")
