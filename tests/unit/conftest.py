"""Fixtures shared by the unit tests (tests/unit and tests/unit/pages).

- ``store`` -> an empty EvidenceStore, ``prompt_store`` -> a PromptStore
  seeded with the code's prompts (both on tmp_path / "test.db", one database
  as in the app), ``index`` -> an empty EvidenceIndex. A test file that needs
  a different one (seeded, another source) defines its own under the same
  name, which replaces these.
- ``_controls_off`` (autouse): KILL_SWITCH and SOURCES_DISABLED are unset,
  so no test depends on the developer's environment.

Console test fixtures: a recorded run in a temp database, and page scripts.

- ``recorded_run`` -> RecordedRun(store, index, prompt_store, run_id,
  db_path, seed). The database is seeded once per session with
  page_fixtures.seed_workbench_db, then one real iter_pipeline run is
  recorded on it (MockModel + replay cassettes, no network; it ends
  "answered" with every step written, plan to final_check). Each test gets its own copy
  (shutil.copytree), QA_AGENT_DB_PATH points at the copy, models are mocked
  (QA_AGENT_MOCK_MODELS=1), Langfuse keys are blanked and the env controls
  are cleared, so a page under AppTest reads exactly that copy.
- ``page_script`` -> make(module, run_id=None, timeout=60) -> AppTest: a
  from_function script that runs runs.bootstrap() (as app.py does) and the
  page's render(), with ?run=<run_id> seeded. Call ``.run()`` on it.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.prompts import PromptStore
from tests.unit.page_fixtures import seed_workbench_db
from tests.unit.pipeline_stubs import record_replay_run

DB_NAME = "qa_agent.db"
_ENV_CLEARED = ("KILL_SWITCH", "SOURCES_DISABLED", "RETRIEVE_TOP_K", "PUBLISH_TARGET", "DAILY_POST_CAP")


@dataclass
class RecordedRun:
    store: EvidenceStore
    index: EvidenceIndex
    prompt_store: PromptStore
    run_id: str
    db_path: Path
    seed: dict = field(default_factory=dict)

    def __iter__(self):  # store, index, prompt_store, run_id = recorded_run
        return iter((self.store, self.index, self.prompt_store, self.run_id))


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "test.db")
    yield ps
    ps.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture(autouse=True)
def _controls_off(monkeypatch):
    """Tests must not depend on whatever the developer has in .env."""
    for name in ("KILL_SWITCH", "SOURCES_DISABLED"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _public_by_default(monkeypatch):
    """Pages start in public mode whatever the developer's .env says
    (QA_CONSOLE_OWNER=1 there opens the workbench locally). An empty value
    wins over .env (load_dotenv never overrides a set variable); a test's own
    owner fixture runs after this one and sets "1"."""
    monkeypatch.setenv("QA_CONSOLE_OWNER", "")


def _offline_env(mp: pytest.MonkeyPatch, db_path: Path) -> None:
    mp.setenv("QA_AGENT_DB_PATH", str(db_path))
    mp.setenv("QA_AGENT_MOCK_MODELS", "1")
    mp.setenv("LANGFUSE_PUBLIC_KEY", "")
    mp.setenv("LANGFUSE_SECRET_KEY", "")
    for name in _ENV_CLEARED:
        mp.delenv(name, raising=False)


@pytest.fixture(scope="session")
def _recorded_base(tmp_path_factory) -> tuple[Path, str, dict]:
    """Seed + one recorded replay run, built once per session."""
    base = tmp_path_factory.mktemp("recorded_run")
    db_path = base / DB_NAME
    with pytest.MonkeyPatch.context() as mp:
        _offline_env(mp, db_path)
        seed = seed_workbench_db(db_path)
        store = EvidenceStore(db_path=db_path)
        prompt_store = PromptStore(db_path=db_path)
        index = EvidenceIndex(persist_dir=base / "chroma")
        try:
            run_id = record_replay_run(store, index, prompt_store)
        finally:
            prompt_store.close()
            store.close()
    return base, run_id, seed


@pytest.fixture
def recorded_run(_recorded_base, tmp_path, monkeypatch) -> Any:
    """A private copy of the recorded database; the console reads it."""
    base, run_id, seed = _recorded_base
    data = tmp_path / "data"
    shutil.copytree(base, data)
    db_path = data / DB_NAME
    _offline_env(monkeypatch, db_path)
    store = EvidenceStore(db_path=db_path)
    prompt_store = PromptStore(db_path=db_path)
    index = EvidenceIndex(persist_dir=data / "chroma")
    yield RecordedRun(store, index, prompt_store, run_id, db_path, dict(seed))
    prompt_store.close()
    store.close()


def _page_script(module: str) -> None:
    """AppTest script: what app.py does around one page."""
    import importlib

    from qa_agent.console import runs

    runs.bootstrap()
    importlib.import_module(f"qa_agent.console._pages.{module}").render()


@pytest.fixture
def page_script():
    """make(module, run_id=None, timeout=60) -> an AppTest of that page (not yet run)."""
    from streamlit.testing.v1 import AppTest

    def make(module: str, run_id: str | None = None, timeout: float = 60) -> AppTest:
        at = AppTest.from_function(_page_script, args=(module,), default_timeout=timeout)
        if run_id:
            at.query_params["run"] = run_id
        return at

    return make
