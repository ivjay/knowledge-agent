"""Tests for the Langfuse prompt backend of PromptStore.

All offline: ``qa_agent.prompts.get_client`` (and ``qa_agent.models.get_client``)
are replaced with an in-memory fake, so nothing reaches Langfuse.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from qa_agent import models as models_mod, prompts as prompts_mod
from qa_agent.models import GeminiModel, GroqModel, MockModel
from qa_agent.prompts import (
    LangfuseNotConfiguredError,
    Prompt,
    PromptStore,
    current_langfuse_prompt,
    remote_prompt_name,
)
from tests.unit.pipeline_stubs import OLD_PLAN_TEXT, insert_prompt_version

ROOT = Path(__file__).resolve().parents[2]


# --- fakes -------------------------------------------------------------------


class NotFound(Exception):
    """Stands in for the SDK's NotFoundError."""

    status_code = 404


class FakeLangfuse:
    """In-memory Langfuse prompt registry with the 5.2.0 method names.

    ``versions`` maps a remote name to a list of dicts
    {version, prompt, labels, created_at}; version numbers start at 1.
    """

    def __init__(self, fail: Exception | None = None):
        self.versions: dict[str, list[dict]] = {}
        self.fail = fail
        self.get_calls: list[dict] = []
        self.created: list[dict] = []
        self.updated: list[dict] = []
        self.generations: list[dict] = []
        self.api = SimpleNamespace(prompts=SimpleNamespace(list=self._api_list, get=self._api_get))

    # helpers
    def seed(self, name: str, text: str, labels=("production",)) -> int:
        return self.create_prompt(name=name, prompt=text, labels=list(labels), type="text").version

    def _obj(self, entry: dict, name: str, is_fallback: bool = False):
        return SimpleNamespace(
            name=name,
            version=entry["version"],
            prompt=entry["prompt"],
            labels=list(entry["labels"]),
            created_at=entry.get("created_at"),
            is_fallback=is_fallback,
        )

    # SDK surface
    def get_prompt(self, name, *, version=None, label=None, type="text",
                   cache_ttl_seconds=None, fallback=None, **_):
        self.get_calls.append({"name": name, "version": version, "label": label,
                               "type": type, "cache_ttl_seconds": cache_ttl_seconds,
                               "fallback": fallback})
        try:
            if self.fail is not None:
                raise self.fail
            entries = self.versions.get(name)
            if not entries:
                raise NotFound(name)
            if version is not None:
                match = [e for e in entries if e["version"] == version]
            else:
                wanted = label or "production"
                if wanted == "latest":
                    match = [entries[-1]]
                else:
                    match = [e for e in entries if wanted in e["labels"]]
            if not match:
                raise NotFound(name)
            return self._obj(match[0], name)
        except Exception:
            if fallback:
                return SimpleNamespace(name=name, version=version or 0, prompt=fallback,
                                       labels=[label] if label else [], is_fallback=True)
            raise

    def create_prompt(self, *, name, prompt, labels=(), type="text", commit_message=None, **_):
        if self.fail is not None:
            raise self.fail
        entries = self.versions.setdefault(name, [])
        for label in labels:
            for e in entries:
                if label in e["labels"]:
                    e["labels"].remove(label)
        entry = {"version": len(entries) + 1, "prompt": prompt, "labels": list(labels),
                 "created_at": f"2026-12-0{len(entries) + 1}"}
        entries.append(entry)
        self.created.append({"name": name, "prompt": prompt, "labels": list(labels),
                             "commit_message": commit_message})
        return self._obj(entry, name)

    def update_prompt(self, *, name, version, new_labels=()):
        if self.fail is not None:
            raise self.fail
        self.updated.append({"name": name, "version": version, "new_labels": list(new_labels)})
        entries = self.versions[name]
        for label in new_labels:
            for e in entries:
                if label in e["labels"]:
                    e["labels"].remove(label)
        target = next(e for e in entries if e["version"] == version)
        target["labels"].extend(new_labels)
        return self._obj(target, name)

    def update_current_generation(self, **kwargs):
        self.generations.append(kwargs)

    # public API client surface used by remote_versions
    def _api_list(self, *, name=None, **_):
        entries = self.versions.get(name, [])
        data = []
        if entries:
            labels = sorted({l for e in entries for l in e["labels"]})
            data.append(SimpleNamespace(name=name, versions=[e["version"] for e in entries],
                                        labels=labels))
        return SimpleNamespace(data=data)

    def _api_get(self, prompt_name, *, version=None, label=None, **_):
        from urllib.parse import unquote

        name = unquote(prompt_name)
        entry = next(e for e in self.versions[name] if e["version"] == version)
        return self._obj(entry, name)


@pytest.fixture
def fake(monkeypatch):
    client = FakeLangfuse()
    monkeypatch.setattr(prompts_mod, "get_client", lambda: client)
    monkeypatch.setattr(models_mod, "get_client", lambda: client)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.delenv("QA_AGENT_PROMPT_SOURCE", raising=False)
    monkeypatch.delenv("QA_AGENT_PROMPT_LABEL", raising=False)
    # These tests seed placeholder texts ("plan one"); the contract check
    # (a served plan must ask for "safety") is tested in test_prompt_contract.py.
    monkeypatch.setattr(prompts_mod, "PROMPT_CONTRACTS", {})
    prompts_mod.reset_langfuse_state()
    yield client
    prompts_mod.reset_langfuse_state()


@pytest.fixture
def store(tmp_path, fake):
    ps = PromptStore(db_path=tmp_path / "p.db", source="langfuse")
    yield ps
    ps.close()


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("QA_AGENT_PROMPT_SOURCE", raising=False)
    ps = PromptStore(db_path=tmp_path / "local.db")
    yield ps
    ps.close()


# --- source selection -----------------------------------------------------------


def test_remote_names_are_namespaced():
    assert remote_prompt_name("plan") == "qa-agent/plan"


def test_source_defaults_to_local_without_keys(local_store):
    assert local_store.source == "local"
    prompt = local_store.get_active("plan")
    assert prompt.source == "local" and prompt.langfuse_prompt is None


def test_source_defaults_to_langfuse_with_keys(tmp_path, fake):
    ps = PromptStore(db_path=tmp_path / "p.db")
    try:
        assert ps.source == "langfuse"
    finally:
        ps.close()


def test_source_env_override_to_local(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("QA_AGENT_PROMPT_SOURCE", "local")
    ps = PromptStore(db_path=tmp_path / "p.db")
    try:
        assert ps.source == "local"
        assert ps.get_active("plan").source == "local"
        assert fake.get_calls == []
    finally:
        ps.close()


def test_langfuse_source_without_keys_acts_local(tmp_path, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    ps = PromptStore(db_path=tmp_path / "p.db", source="langfuse")
    try:
        assert ps.source == "local"
        assert ps.get_active("plan").source == "local"
    finally:
        ps.close()


# --- fetching -----------------------------------------------------------------------


def test_get_active_fetches_production_label(store, fake):
    fake.seed("qa-agent/plan", "remote plan text")
    prompt = store.get_active("plan")
    assert isinstance(prompt, Prompt)
    assert prompt.name == "plan"
    assert prompt.text == "remote plan text"
    assert prompt.version == 1
    assert prompt.active is True
    assert prompt.source == "langfuse"
    assert prompt.langfuse_prompt is not None
    call = fake.get_calls[-1]
    assert call["name"] == "qa-agent/plan"
    assert call["label"] == "production"
    assert call["version"] is None
    assert call["type"] == "text"
    assert call["cache_ttl_seconds"] == 300
    assert call["fallback"] == store.get_local_active("plan").text


def test_get_active_uses_label_from_env(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("QA_AGENT_PROMPT_LABEL", "staging")
    fake.seed("qa-agent/draft", "staging draft", labels=["staging"])
    ps = PromptStore(db_path=tmp_path / "p.db", source="langfuse")
    try:
        assert ps.get_active("draft").text == "staging draft"
        assert fake.get_calls[-1]["label"] == "staging"
    finally:
        ps.close()


def test_sdk_fallback_reports_local_version(store, fake):
    # Nothing in the fake registry: the SDK returns the fallback text.
    local = store.get_local_active("plan")
    prompt = store.get_active("plan")
    assert prompt.source == "fallback"
    assert prompt.text == local.text
    assert prompt.version == local.version
    assert prompt.langfuse_prompt is None


def test_exception_falls_back_to_local_with_one_warning(store, fake, caplog):
    fake.fail = RuntimeError("boom")
    # A raising client with no fallback handling at all.
    fake.get_prompt = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    with caplog.at_level(logging.WARNING, logger="qa_agent.prompts"):
        first = store.get_active("plan")
        second = store.get_active("draft")
    assert first.source == "fallback" and second.source == "fallback"
    assert first.text == store.get_local_active("plan").text
    warnings = [r for r in caplog.records if r.name == "qa_agent.prompts" and r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_unknown_name_returns_none_without_remote_call(store, fake):
    assert store.get_active("no_such_prompt") is None
    assert fake.get_calls == []


def test_override_by_version_serves_that_local_version(store, fake):
    """Overrides name local versions (Langfuse numbers its own; see
    test_prompt_numbering.py): no Langfuse fetch by version."""
    fake.seed("qa-agent/plan", "plan one")
    fake.seed("qa-agent/plan", "plan two")
    insert_prompt_version(store, "plan", 1, OLD_PLAN_TEXT)
    view = store.with_overrides({"plan": 1})
    prompt = view.get_active("plan")
    assert prompt.text == OLD_PLAN_TEXT and prompt.version == 1
    assert prompt.source == "local"
    assert all(call["version"] is None for call in fake.get_calls)
    assert store.get_active("plan").text == "plan two"
    assert view.active_versions()["plan"] == 1


def test_override_unknown_version_rejected(store, fake):
    fake.seed("qa-agent/plan", "plan one")
    with pytest.raises(ValueError):
        store.with_overrides({"plan": 42})


def test_active_versions_reports_local_numbers_for_langfuse_texts(store, fake):
    fake.seed("qa-agent/plan", "a")
    insert_prompt_version(store, "plan", 2, OLD_PLAN_TEXT)
    fake.seed("qa-agent/plan", store.get_local("plan", 2).text)
    versions = store.active_versions()
    assert versions["plan"] == 2  # Langfuse v2 holds local v2's text
    # Names missing remotely report the local version they fell back to.
    assert versions["draft"] == store.get_local_active("draft").version


# --- remote management --------------------------------------------------------------


def test_remote_versions_lists_versions_labels_and_text(store, fake):
    fake.seed("qa-agent/plan", "one", labels=[])
    fake.seed("qa-agent/plan", "two", labels=["production"])
    versions = store.remote_versions("plan")
    assert [v["version"] for v in versions] == [2, 1]
    assert versions[0]["labels"] == ["production"] and versions[0]["text"] == "two"
    assert versions[1]["text"] == "one"
    assert "created_at" in versions[0]


def test_create_remote_version_and_promote(store, fake):
    fake.seed("qa-agent/plan", "one")
    version = store.create_remote_version("plan", "two")
    assert version == 2
    assert fake.created[-1]["labels"] == ["staging"]
    assert store.get_active("plan").text == "one"
    store.promote("plan", 2)
    assert fake.updated[-1] == {"name": "qa-agent/plan", "version": 2, "new_labels": ["production"]}
    store_obj = fake.get_prompt("qa-agent/plan", label="production")
    assert store_obj.prompt == "two"


def test_remote_methods_raise_when_not_configured(local_store):
    with pytest.raises(LangfuseNotConfiguredError):
        local_store.remote_versions("plan")
    with pytest.raises(LangfuseNotConfiguredError):
        local_store.create_remote_version("plan", "x")
    with pytest.raises(LangfuseNotConfiguredError):
        local_store.promote("plan", 1)


def test_local_methods_still_work_in_langfuse_mode(store, fake):
    new_version = store.add_version("plan", "local only", activate=True)
    assert store.get_local_active("plan").version == new_version
    insert_prompt_version(store, "plan", 1, OLD_PLAN_TEXT)
    store.activate_version("plan", 1)
    assert store.get_local_active("plan").version == 1


# --- linking -----------------------------------------------------------------------


def test_contextvar_set_for_langfuse_prompt_and_cleared_for_fallback(store, fake):
    fake.seed("qa-agent/plan", "remote plan")
    prompt = store.get_active("plan")
    assert current_langfuse_prompt() is prompt.langfuse_prompt
    store.get_active("draft")  # not in registry -> fallback
    assert current_langfuse_prompt() is None


def test_gemini_links_current_prompt(store, fake):
    from tests.unit.test_models import FakeGenaiClient

    fake.seed("qa-agent/plan", "remote plan text")
    prompt = store.get_active("plan")
    model = GeminiModel(fallback_models=[])
    model._client = FakeGenaiClient()
    model.generate(prompt.text, "question")
    linked = [g for g in fake.generations if g.get("prompt") is not None]
    assert len(linked) == 1 and linked[0]["prompt"] is prompt.langfuse_prompt


def test_groq_links_current_prompt(store, fake):
    from tests.unit.test_models import FakeGroqClient, _groq_ok

    fake.seed("qa-agent/support_check", "remote support text")
    prompt = store.get_active("support_check")
    model = GroqModel()
    model._client = FakeGroqClient([_groq_ok()])
    model.generate(prompt.text, "claim")
    linked = [g for g in fake.generations if g.get("prompt") is not None]
    assert len(linked) == 1 and linked[0]["prompt"] is prompt.langfuse_prompt


def test_no_link_for_fallback_prompt(store, fake):
    from tests.unit.test_models import FakeGenaiClient

    prompt = store.get_active("plan")  # fallback
    assert prompt.source == "fallback"
    model = GeminiModel(fallback_models=[])
    model._client = FakeGenaiClient()
    model.generate(prompt.text, "question")
    assert all(g.get("prompt") is None for g in fake.generations)


def test_no_link_when_system_is_not_the_current_prompt(store, fake):
    from tests.unit.test_models import FakeGenaiClient

    fake.seed("qa-agent/plan", "remote plan text")
    store.get_active("plan")
    model = GeminiModel(fallback_models=[])
    model._client = FakeGenaiClient()
    model.generate("an unrelated system prompt", "question")
    assert all(g.get("prompt") is None for g in fake.generations)


def test_link_failure_never_breaks_generate(store, fake, monkeypatch):
    from tests.unit.test_models import FakeGenaiClient

    fake.seed("qa-agent/plan", "remote plan text")
    prompt = store.get_active("plan")
    calls = {"n": 0}
    original = fake.update_current_generation

    def flaky(**kwargs):
        if "prompt" in kwargs:
            raise RuntimeError("link failed")
        calls["n"] += 1
        return original(**kwargs)

    fake.update_current_generation = flaky
    model = GeminiModel(fallback_models=[])
    model._client = FakeGenaiClient()
    assert model.generate(prompt.text, "q") == "answer from gemini-3.5-flash"


def test_mock_model_routing_unaffected_by_langfuse_source(store, fake):
    model = MockModel("routing")
    plan = store.get_active("plan")  # fallback to the local text
    assert "search_terms" in json.loads(model.generate(plan.text, "What is attention?"))
    fake.seed("qa-agent/relevance", prompts_mod.RELEVANCE_PROMPT)
    relevance = store.get_active("relevance")
    assert relevance.source == "langfuse"
    assert "relevant" in json.loads(model.generate(relevance.text, "q / a"))
    assert all(g.get("prompt") is None for g in fake.generations)


# --- sync script ---------------------------------------------------------------------


def _load_sync():
    spec = importlib.util.spec_from_file_location("sync_prompts", ROOT / "scripts" / "sync_prompts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sync_creates_then_is_idempotent(tmp_path, fake):
    sync = _load_sync()
    ps = PromptStore(db_path=tmp_path / "p.db", source="local")
    try:
        names = sorted({n for n, _, _ in prompts_mod._DEFAULTS})
        actions = sync.sync(fake, ps, label="production")
        assert {a["name"] for a in actions} == set(names)
        assert all(a["action"] == "create" for a in actions)
        assert len(fake.created) == len(names)
        for name in names:
            entry = fake.versions[f"qa-agent/{name}"][-1]
            assert entry["prompt"] == ps.get_active(name).text
            assert entry["labels"] == ["production"]
        again = sync.sync(fake, ps, label="production")
        assert all(a["action"] == "unchanged" for a in again)
        assert len(fake.created) == len(names)
    finally:
        ps.close()


def test_sync_uploads_only_changed_text(tmp_path, fake):
    sync = _load_sync()
    ps = PromptStore(db_path=tmp_path / "p.db", source="local")
    try:
        sync.sync(fake, ps, label="production")
        ps.add_version("plan", "edited plan text", activate=True)
        actions = {a["name"]: a["action"] for a in sync.sync(fake, ps, label="production")}
        assert actions["plan"] == "update"
        assert sum(1 for a in actions.values() if a != "unchanged") == 1
        assert fake.versions["qa-agent/plan"][-1]["prompt"] == "edited plan text"
    finally:
        ps.close()


def test_sync_dry_run_writes_nothing(tmp_path, fake):
    sync = _load_sync()
    ps = PromptStore(db_path=tmp_path / "p.db", source="local")
    try:
        actions = sync.sync(fake, ps, label="staging", dry_run=True)
        assert all(a["action"] == "create" for a in actions)
        assert fake.created == [] and fake.updated == []
    finally:
        ps.close()


def test_sync_adds_missing_label_without_new_version(tmp_path, fake):
    sync = _load_sync()
    ps = PromptStore(db_path=tmp_path / "p.db", source="local")
    try:
        sync.sync(fake, ps, label="staging")
        actions = {a["name"]: a["action"] for a in sync.sync(fake, ps, label="production")}
        assert set(actions.values()) == {"label"}
        assert fake.versions["qa-agent/plan"][-1]["labels"] == ["staging", "production"]
        assert len(fake.versions["qa-agent/plan"]) == 1
    finally:
        ps.close()


def test_sync_pushes_the_new_prompts_and_can_be_limited_by_name(tmp_path, fake):
    sync = _load_sync()
    new = ["final_check", "support_all", "quiz", "quiz_judge", "roadmap", "guidance"]
    assert set(new) <= set(sync.default_names())
    assert sync.parse_names(" final_check, roadmap ,,") == ["final_check", "roadmap"]
    with pytest.raises(SystemExit):
        sync.parse_names("final_check,nope")
    ps = PromptStore(db_path=tmp_path / "p.db", source="local")
    try:
        actions = sync.sync(fake, ps, label="production", names=new)
        assert [a["name"] for a in actions] == new
        assert fake.versions["qa-agent/quiz"][-1]["prompt"] == prompts_mod.QUIZ_PROMPT
        assert fake.versions["qa-agent/guidance"][-1]["prompt"] == prompts_mod.GUIDANCE_PROMPT
        assert "qa-agent/plan" not in fake.versions
    finally:
        ps.close()
