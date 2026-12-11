"""Prompts page (AppTest, offline): the run bar, the versions the current
run used (one line when all match, else only the rows that differ) with a
diff against the active one, the versions table with the local store and
Langfuse as columns, owner-only writes (save, activate, trial), and a trial
of one version against the dataset compared with the latest baseline."""

from __future__ import annotations

import json

MODULE = "prompt"


def _text(at) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption]
                     + [h.value for h in at.html])


def _run_versions(store, run_id) -> dict:
    return json.loads(store.get_run(run_id)["prompt_versions"] or "{}")


def test_all_matching_versions_are_one_line(recorded_run, page_script):
    store, _, prompt_store, run_id = recorded_run
    used = _run_versions(store, run_id)
    assert used and all(prompt_store.active_versions().get(n) == v for n, v in used.items())
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="qa_run_picker").value == run_id
    text = _text(at)
    assert f"All {len(used)} prompts match the active versions." in text
    assert not any("run_version" in d.value.columns for d in at.dataframe)
    assert "Langfuse is not configured" in text
    # Writes are guarded: activate defaults off and the button names the action.
    assert at.checkbox(key=f"new_activate_{at.selectbox(key='prompt_name').value}").value is False
    assert any(b.label == "Save version" for b in at.button)


def test_only_differing_versions_are_listed(recorded_run, page_script):
    store, _, prompt_store, run_id = recorded_run
    used = _run_versions(store, run_id)
    name = sorted(used)[0]
    new_version = prompt_store.add_version(name, prompt_store.get_active(name).text + "\nBe brief.", activate=True)
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    table = next(d.value for d in at.dataframe if "run_version" in d.value.columns)
    assert list(table["prompt"]) == [name]
    assert list(table["run_version"]) == [f"v{used[name]}"]
    assert list(table["active_version"]) == [f"v{new_version}"]
    assert f"1 of {len(used)} prompts differ from the active versions." in _text(at)


def test_diff_against_the_active_version(recorded_run, page_script):
    store, _, prompt_store, run_id = recorded_run
    name = sorted(_run_versions(store, run_id))[0]
    old = prompt_store.get_active(name)
    new_version = prompt_store.add_version(name, old.text + "\nAlways be brief.", activate=True)
    at = page_script(MODULE, run_id).run()
    at.selectbox(key="prompt_name").set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    diffs = [c.value for c in at.code if c.language == "diff"]
    assert diffs and "+Always be brief." in diffs[0]
    assert f"{name} v{new_version} (active)" in diffs[0]
    versions = next(d.value for d in at.dataframe if "local" in d.value.columns)
    assert versions["version"].iloc[0] == f"v{new_version}"
    assert dict(zip(versions["version"], versions["local"]))[f"v{new_version}"] == "Active"


def test_activate_a_version(recorded_run, page_script, monkeypatch):
    store, _, prompt_store, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    name = sorted(_run_versions(store, run_id))[0]
    active = prompt_store.get_active(name).version
    added = prompt_store.add_version(name, "A candidate text.", activate=False)
    at = page_script(MODULE, run_id).run()
    at.selectbox(key="prompt_name").set_value(name).run()
    at.button(key=f"activate_{name}_{added}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert prompt_store.get_active(name).version == added != active


def test_public_mode_cannot_write(recorded_run, page_script, monkeypatch):
    store, _, prompt_store, run_id = recorded_run
    monkeypatch.delenv("QA_CONSOLE_OWNER", raising=False)
    name = sorted(_run_versions(store, run_id))[0]
    active = prompt_store.get_active(name).version
    added = prompt_store.add_version(name, "A candidate text.", activate=False)
    at = page_script(MODULE, run_id).run()
    at.selectbox(key="prompt_name").set_value(name).run()
    at.button(key=f"activate_{name}_{added}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert prompt_store.get_active(name).version == active
    assert any("owner mode" in e.value for e in at.error)
    count = len(prompt_store.get_all_versions(name))
    at.button(key=f"save_{name}").click().run()
    assert len(prompt_store.get_all_versions(name)) == count


def test_save_and_activate(recorded_run, page_script, monkeypatch):
    store, _, prompt_store, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    name = sorted(_run_versions(store, run_id))[0]
    at = page_script(MODULE, run_id).run()
    at.selectbox(key="prompt_name").set_value(name).run()
    at.text_area(key=f"new_{name}").set_value("A new prompt text.")
    at.checkbox(key=f"new_activate_{name}").check().run()
    assert any(b.label == "Save and activate" for b in at.button)
    at.button(key=f"save_{name}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    active = prompt_store.get_active(name)
    assert active.text == "A new prompt text."


def test_trial_runs_the_dataset_with_the_override(recorded_run, page_script, monkeypatch):
    store, _, prompt_store, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    name = "draft"
    candidate = prompt_store.add_version(name, prompt_store.get_active(name).text, activate=False)
    before = {r["eval_run_id"] for r in store.list_eval_runs()}
    at = page_script(MODULE, run_id, timeout=240).run()
    at.selectbox(key="prompt_name").set_value(name).run()
    at.selectbox(key="prompt_trial_version").set_value(candidate)
    at.number_input(key="prompt_trial_n").set_value(1)
    at.button(key="prompt_trial_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    new = [r for r in store.list_eval_runs() if r["eval_run_id"] not in before]
    assert len(new) == 1 and new[0]["eval_run_id"].startswith("trial-")
    trial_run = store.list_runs(limit=5, eval_run_id=new[0]["eval_run_id"])[0]
    assert _run_versions(store, trial_run["id"])[name] == candidate
    # Trial metrics beside the latest baseline eval run.
    table = next(d.value for d in at.dataframe if "trial" in d.value.columns)
    assert "baseline" in table.columns and len(table) == 14  # the 13 plan metrics plus guardrail_accuracy
    assert "eval-003" in _text(at) or "eval-002" in _text(at)


def test_promote_is_a_two_step_confirm(recorded_run, page_script, monkeypatch):
    from qa_agent.prompts import PromptStore

    store, _, prompt_store, run_id = recorded_run
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    name = sorted(_run_versions(store, run_id))[0]
    remote = [
        {"version": 2, "labels": ["latest"], "created_at": "2026-12-03T07:42:00+00:00", "text": "two"},
        {"version": 1, "labels": ["production"], "created_at": "2026-12-01T09:00:00+00:00", "text": "one"},
    ]
    promoted: list[tuple] = []
    monkeypatch.setattr(PromptStore, "remote_versions", lambda self, n: remote)
    monkeypatch.setattr(PromptStore, "promote", lambda self, n, v, label="production": promoted.append((n, v, label)))
    at = page_script(MODULE, run_id).run()
    at.selectbox(key="prompt_name").set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    versions = next(d.value for d in at.dataframe if "local" in d.value.columns)
    assert "langfuse" in versions.columns and "3 Dec 2026, 07:42" in set(versions["created"])
    at.selectbox(key=f"promote_v_{name}").set_value(2)
    at.button(key=f"promote_{name}").click().run()
    assert not promoted  # step one only asks
    assert f"Move production from v1 to v2 for qa-agent/{name}?" in _text(at)
    at.button(key=f"promote_confirm_{name}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert promoted == [(name, 2, "production")]


def test_rows_of_an_older_database_do_not_break_the_page(recorded_run, page_script):
    """An existing database still holds prompts the code no longer seeds: the
    retired compose_post and older versions. The retired name is not listed;
    an older version is listed with the current one."""
    from qa_agent.prompts import PROMPT_NAMES
    from tests.unit.pipeline_stubs import OLD_PLAN_TEXT, insert_prompt_version

    _, _, prompt_store, run_id = recorded_run
    insert_prompt_version(prompt_store, "compose_post", 1, "an old post text")
    insert_prompt_version(prompt_store, "compose_post", 2, "a later post text")
    prompt_store._conn.execute("UPDATE prompts SET active = 1 WHERE name = 'compose_post' AND version = 2")
    prompt_store._conn.commit()
    insert_prompt_version(prompt_store, "plan", 1, OLD_PLAN_TEXT)
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    options = list(at.selectbox(key="prompt_name").options)
    assert "compose_post" not in options
    assert sorted(options) == sorted(PROMPT_NAMES)
    at.selectbox(key="prompt_name").set_value("plan").run()
    assert not at.exception, [e.value for e in at.exception]
    versions = next(d.value for d in at.dataframe if "local" in d.value.columns)
    assert len(versions) == 2
