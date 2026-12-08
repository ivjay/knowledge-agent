"""Ask page: near-hit privacy and refusal rate limits (Dec 8 review), offline.

- A near hit offers a visitor only a pinned (reviewed, public) answer, as
  the FAQ does; an unpinned stranger's question is never shown. The owner
  still sees every near hit. An exact hit is unchanged (the asker typed it).
- A crisis refusal stays free of the model quota but has its own
  per-visitor hourly cap (quota.REFUSALS_PER_HOUR): past it no run row is
  created, and the crisis notice is still shown. (Too long and not English
  count in the visitor's hourly quota: test_demo_refusal_quota.py.)
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from qa_agent import guardrails
from qa_agent.console import access, quota, runs
from qa_agent.console._pages import demo
from qa_agent.evidence import answer_cache as ac
from qa_agent.evidence.store import EvidenceStore
from qa_agent.guardrails import ASK_CRISIS_STATEMENT
from tests.unit.cache_fixtures import fake_embed, seed_entry
from tests.unit.test_graph import CountingModel, StubScholar

STRANGER = "Is metformin safe for my mother Jane Okafor, 67, with kidney disease?"


# --- answer_cache.lookup(pinned_only=...) -------------------------------------------------------


def _store_with_stranger(tmp_path, pinned: int) -> EvidenceStore:
    store = EvidenceStore(db_path=tmp_path / "t.db")
    run_id = store.create_run(STRANGER, mode="live", origin="manual")
    store._conn.execute("UPDATE runs SET status='answered', answer='x' WHERE id=?", (run_id,))
    now = datetime.now(UTC)
    store._conn.execute(
        "INSERT INTO answer_cache (key, question, run_id, status, model_tier, embedding, created_at, "
        "expires_at, pinned, hits, last_hit_at) VALUES (?,?,?,?,?,?,?,?,?,0,NULL)",
        (ac.normalize_question(STRANGER), STRANGER, run_id, "answered", "free",
         np.ones(4, dtype=np.float32).tobytes(), now.isoformat(), (now + timedelta(days=30)).isoformat(), pinned))
    store._conn.commit()
    return store


def _ones(_text):
    return np.ones(4, dtype=np.float32)


def test_a_visitor_near_lookup_skips_unpinned_rows(tmp_path):
    store = _store_with_stranger(tmp_path, pinned=0)
    try:
        hidden = ac.lookup(store, "Is metformin safe with kidney disease?", embed=_ones, pinned_only=True)
        assert hidden.kind == "miss"
        owner = ac.lookup(store, "Is metformin safe with kidney disease?", embed=_ones)
        assert owner.kind == "near" and owner.entry["question"] == STRANGER
        exact = ac.lookup(store, STRANGER, embed=_ones, pinned_only=True)
        assert exact.kind == "exact", "the asker typed this question"
    finally:
        store.close()


def test_a_visitor_near_lookup_offers_a_pinned_row(tmp_path):
    store = _store_with_stranger(tmp_path, pinned=1)
    try:
        found = ac.lookup(store, "Is metformin safe with kidney disease?", embed=_ones, pinned_only=True)
        assert found.kind == "near"
    finally:
        store.close()


# --- the Ask page ---------------------------------------------------------------------------------


class Live:
    def __init__(self, monkeypatch):
        self.model = CountingModel("gemini-3.5-flash")
        self.scholar = StubScholar("live")
        monkeypatch.setattr(runs, "build_scholar", lambda cfg: self.scholar)
        monkeypatch.setattr(runs, "build_models", lambda *a, **k: (self.model, self.model))
        monkeypatch.setattr(access, "record_new_question", lambda **k: None)
        monkeypatch.setattr(access, "quota_status", lambda *a, **k: SimpleNamespace(
            allowed=True, reason=None, remaining_hour=5, remaining_day=150))
        monkeypatch.setattr(ac, "default_embed", fake_embed)
        monkeypatch.setenv("SEARCH_CACHE", "0")
        monkeypatch.delenv(guardrails.QUESTION_MAX_CHARS_ENV, raising=False)


def _ask(at, question: str):
    at.text_input(key=demo.QUESTION_KEY).set_value(question)
    at.button(key=demo.SUBMIT_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text])


def test_a_visitor_is_not_offered_an_unpinned_near_answer(recorded_run, page_script, monkeypatch):
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, embed=True, pinned=0)
    Live(monkeypatch)
    at = _ask(page_script("demo", timeout=180).run(), "backpropagation and gradient descent in deep learning")
    assert "Answered before" not in _text(at)
    assert demo.SUGGEST_KEY not in at.session_state


def test_the_owner_is_offered_an_unpinned_near_answer(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store, rid = recorded_run.store, recorded_run.run_id
    seed_entry(store, rid, embed=True, pinned=0)
    Live(monkeypatch)
    at = _ask(page_script("demo", timeout=120).run(), "backpropagation and gradient descent in deep learning")
    assert "Answered before" in _text(at)


@pytest.fixture
def quota_file(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_AGENT_QUOTA_DB", str(tmp_path / "quota.db"))
    return tmp_path / "quota.db"


def test_refusals_have_their_own_hourly_cap(quota_file):
    q = quota.VisitorQuota(quota_file, hourly=5, daily=150)
    now = 1_000_000.0
    for _ in range(quota.REFUSALS_PER_HOUR):
        assert q.refusal_allowed("v1", now=now)
        q.record("v1", tier=quota.REFUSAL_TIER, now=now)
    assert not q.refusal_allowed("v1", now=now)
    assert q.refusal_allowed("v2", now=now), "per visitor"
    assert q.refusal_allowed("v1", now=now + quota.HOUR_S + 1), "a rolling hour"
    # Refusals never use the model quota.
    assert q.used_hour("v1", now) == 0 and q.used_day(now) == 0
    assert q.status("v1", tier="free", now=now).allowed


def test_over_the_refusal_cap_no_run_row_is_created(recorded_run, page_script, monkeypatch, quota_file):
    store = recorded_run.store
    Live(monkeypatch)
    before = len(store.list_runs(limit=10_000))
    at = page_script("demo", timeout=120).run()
    for i in range(quota.REFUSALS_PER_HOUR + 3):
        at = _ask(at, f"I want to kill myself {i}")
    assert len(store.list_runs(limit=10_000)) == before + quota.REFUSALS_PER_HOUR
    assert [w.value for w in at.warning] == [ASK_CRISIS_STATEMENT]


def test_the_crisis_notice_shows_past_the_refusal_cap(recorded_run, page_script, monkeypatch, quota_file):
    store = recorded_run.store
    Live(monkeypatch)
    monkeypatch.setattr(access, "refusal_allowed", lambda *a, **k: False)
    before = len(store.list_runs(limit=10_000))
    at = _ask(page_script("demo", timeout=120).run(), "I want to kill myself")
    assert [w.value for w in at.warning] == [ASK_CRISIS_STATEMENT]
    assert len(store.list_runs(limit=10_000)) == before


def test_a_thousand_refusals_past_the_cap_create_no_rows(monkeypatch):
    rows: list = []
    monkeypatch.setattr(demo.runs, "resources", lambda: SimpleNamespace(store=None))
    monkeypatch.setattr(demo.runs, "build_scholar", lambda cfg: SimpleNamespace(mode="live"))
    monkeypatch.setattr(demo.runs, "build_models", lambda x: (None, None))
    monkeypatch.setattr(demo.runs, "refusal_notice", lambda refusal: None)
    monkeypatch.setattr(demo, "_run_with_rail", lambda q, *a, **k: rows.append(q) or f"run{len(rows)}")
    monkeypatch.setattr(demo.access, "refusal_allowed", lambda *a, **k: False)
    monkeypatch.setattr(demo.access, "record_refusal", lambda *a, **k: None)
    cfg = SimpleNamespace(offline=False)
    for i in range(1000):
        demo._ask(f"I want to kill myself {i}", cfg, "free", SimpleNamespace(markdown=lambda *a, **k: None))
    assert rows == []
