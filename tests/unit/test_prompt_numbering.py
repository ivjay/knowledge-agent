"""Prompt version numbers mean one text, whatever the source (review of 2026-12-09).

- Langfuse numbers its versions on its own (remote v4 held local draft v5),
  so a run recorded under the Langfuse source now records the LOCAL version
  whose text Langfuse served ("langfuse:<n>" when no local version has that
  text), and a prompt override names a local version and serves its local
  text under either source. "draft=4" then means one text everywhere.
- The replay eval's snapshot copies data/qa_agent.db; its prompts table is
  reset to the code's defaults (the highest code version of each name
  active, code texts restored) so an offline eval measures the commit, not
  whatever was activated in data/.

Offline: an in-memory Langfuse stand-in (tests/unit/test_langfuse_prompts.py).
"""

from __future__ import annotations

import importlib.util
import sqlite3

import pytest

from qa_agent import prompts as prompts_mod
from qa_agent.config import PROJECT_ROOT
from qa_agent.prompts import PromptStore
from tests.unit.pipeline_stubs import OLD_DRAFT_TEXT, insert_prompt_version
from tests.unit.test_langfuse_prompts import fake, store  # noqa: F401 - fixtures

RUN_EVAL_PY = PROJECT_ROOT / "evals" / "run_eval.py"


def _code_highest(name: str) -> tuple[int, str]:
    best = max((v, t) for n, v, t in prompts_mod._DEFAULTS if n == name)
    return best


# --- recorded versions and overrides under the Langfuse source ---------------------


def test_langfuse_served_text_is_recorded_by_its_local_version(store, fake):  # noqa: F811
    v5, v5_text = _code_highest("draft")
    fake.seed("qa-agent/draft", "an old text no local version has", labels=[])
    fake.seed("qa-agent/draft", OLD_DRAFT_TEXT, labels=[])
    fake.seed("qa-agent/draft", v5_text)  # remote v3 holds local v5 text
    assert store.get_active("draft").version == 3  # what Langfuse calls it
    assert store.active_versions()["draft"] == v5


def test_langfuse_text_with_no_local_version_is_marked(store, fake):  # noqa: F811
    fake.seed("qa-agent/plan", "a", labels=[])
    fake.seed("qa-agent/plan", "b", labels=[])
    fake.seed("qa-agent/plan", "plan edited only in Langfuse")
    assert store.active_versions()["plan"] == "langfuse:3"
    # Names missing remotely report the local version they fell back to.
    assert store.active_versions()["draft"] == store.get_local_active("draft").version


def test_override_names_a_local_version_under_the_langfuse_source(store, fake):  # noqa: F811
    _, v5_text = _code_highest("draft")
    insert_prompt_version(store, "draft", 4, OLD_DRAFT_TEXT)  # local v4, as an older database holds it
    fake.seed("qa-agent/draft", OLD_DRAFT_TEXT, labels=[])
    fake.seed("qa-agent/draft", "remote v2 text", labels=[])
    fake.seed("qa-agent/draft", "remote v3 text", labels=[])
    fake.seed("qa-agent/draft", v5_text)  # remote v4 = local v5
    calls_before = len(fake.get_calls)
    view = store.with_overrides({"draft": 4})
    prompt = view.get_active("draft")
    assert prompt.text == OLD_DRAFT_TEXT and prompt.version == 4
    assert all(c["version"] is None for c in fake.get_calls[calls_before:])
    assert view.active_versions()["draft"] == 4
    assert store.with_overrides({"draft": 5}).get_active("draft").text == v5_text


def test_override_of_a_version_only_langfuse_has_is_rejected(store, fake):  # noqa: F811
    for i in range(9):
        fake.seed("qa-agent/plan", f"plan {i}")
    with pytest.raises(ValueError):
        store.with_overrides({"plan": 9})


# --- the eval snapshot serves the code's prompts ------------------------------------


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval_prompts", RUN_EVAL_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_db_with_a_newer_active_prompt(path) -> int:
    ps = PromptStore(db_path=path, source="local")
    try:
        newer = ps.add_version("draft", "a draft text activated by hand in data/", activate=True)
        code_v, _ = _code_highest("draft")
        # A code version whose text drifted from the code, and an older
        # version the code no longer defines.
        ps._conn.execute("UPDATE prompts SET text = ? WHERE name = 'plan' AND version = ?",
                         ("drifted plan text", _code_highest("plan")[0]))
        ps._conn.commit()
        insert_prompt_version(ps, "plan", 1, "an older plan text the code no longer defines")
        assert ps.get_local_active("draft").version == newer > code_v
        return newer
    finally:
        ps.close()


def test_offline_snapshot_serves_the_code_prompts(tmp_path):
    live = tmp_path / "live" / "qa_agent.db"
    live.parent.mkdir()
    newer = _seed_db_with_a_newer_active_prompt(live)
    module = _load_run_eval()

    copy = module.snapshot_store(tmp_path / "snap", db_path=live, code_prompts=True)
    ps = PromptStore(db_path=copy, source="local")
    try:
        code_v, code_text = _code_highest("draft")
        assert ps.get_local_active("draft").version == code_v
        assert ps.get_local_active("draft").text == code_text
        assert ps.get_local_active("plan").text == prompts_mod.PLAN_PROMPT
        assert ps.get_local("plan", 1).text == "an older plan text the code no longer defines"
        # The hand-made version stays for --prompt-override, inactive.
        assert ps.get_local("draft", newer) is not None
        for name in {n for n, _, _ in prompts_mod._DEFAULTS}:
            assert ps.get_local_active(name).version == _code_highest(name)[0]
    finally:
        ps.close()

    # The live database is untouched.
    conn = sqlite3.connect(live)
    try:
        active = conn.execute("SELECT version FROM prompts WHERE name='draft' AND active=1").fetchone()[0]
    finally:
        conn.close()
    assert active == newer


def test_snapshot_keeps_the_db_prompts_unless_asked(tmp_path):
    live = tmp_path / "live" / "qa_agent.db"
    live.parent.mkdir()
    newer = _seed_db_with_a_newer_active_prompt(live)
    copy = _load_run_eval().snapshot_store(tmp_path / "snap", db_path=live)
    ps = PromptStore(db_path=copy, source="local")
    try:
        assert ps.get_local_active("draft").version == newer
    finally:
        ps.close()


def test_reset_to_code_defaults(tmp_path):
    path = tmp_path / "p.db"
    newer = _seed_db_with_a_newer_active_prompt(path)
    ps = PromptStore(db_path=path, source="local")
    try:
        ps.reset_to_code_defaults()
        assert ps.get_local_active("draft").version == _code_highest("draft")[0]
        assert ps.get_local("draft", newer).active is False
        assert ps.get_local_active("plan").text == prompts_mod.PLAN_PROMPT
        # A version the code does not define stays as it is, inactive.
        old = ps.get_local("plan", 1)
        assert old.text == "an older plan text the code no longer defines" and old.active is False
    finally:
        ps.close()
