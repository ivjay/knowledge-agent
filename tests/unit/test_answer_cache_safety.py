"""Answer cache safety (review of 2026-12-08): the exact key never merges
different questions, an abstention is cached only when the run had a fair
chance (no source cut short, skipped or rate limited, nothing pruned, the
tier rule and nothing else behind NO_TIER_REASON), a pin goes when the
review is no longer "correct", and the replacement rule never keeps an
abstention over an answer or drops a person-checked answer.

Offline: a temp database, the bag-of-words embed from cache_fixtures.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from qa_agent.evidence import answer_cache as ac
from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.final_check import FINAL_CHECK_FAILED, NOT_ANSWERED_NOTE
from qa_agent.nodes.verify import NO_EVIDENCE_REASON, NO_TIER_REASON, RELEVANCE_MALFORMED_NOTE
from tests.unit.cache_fixtures import fake_embed

QUESTION = "How does binary search find a value in a sorted list?"
# A clean retrieve record: every enabled source had its say.
CLEAN_RETRIEVAL = {"per_source": {"openalex": 3, "semantic_scholar": 0, "core": 0, "wikipedia": 1,
                                  "library": 0},
                   "skipped_sources": [], "skipped_calls": [], "cut_short": {}, "cut_short_calls": [],
                   "rate_limited_calls": []}
CLEAN_TIER_CHECKS = {"citations_ok": True, "missing_ids": [], "relevant": True, "relevance_note": None,
                     "all_tier_ok": False, "support_path": "single", "pruned": False}


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "cache.db")
    yield s
    s.close()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    monkeypatch.delenv(ac.DISABLE_ENV, raising=False)
    monkeypatch.delenv(ac.THRESHOLD_ENV, raising=False)


def _answered(store, question=QUESTION, model="claude-opus-5-5") -> str:
    run_id = store.create_run(question, mode="live", origin="manual")
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(run_id, seq=1, node="draft", attempt=1, started_at=now, finished_at=now,
                       elapsed_s=1.0, output={"draft": "An answer [p1]."}, model=model)
    store.finish_run(run_id, "answered", answer=f"Answer to {question} [p1].", answer_passage_ids=["p1"],
                     cost_usd=0.3, tool_error_count=0)
    return run_id


def _abstained(store, reason: str, question=QUESTION, model="claude-opus-5-5") -> str:
    run_id = store.create_run(question, mode="live", origin="manual")
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(run_id, seq=1, node="draft", attempt=1, started_at=now, finished_at=now,
                       elapsed_s=1.0, output={"draft": ""}, model=model)
    store.finish_run(run_id, "abstained", reason=reason, cost_usd=0.2, tool_error_count=0)
    return run_id


def _store(store, run_id, state=None, **kwargs):
    kwargs.setdefault("model_tier", "claude")
    kwargs.setdefault("is_mock", lambda names: False)
    kwargs.setdefault("embed", fake_embed)
    return ac.maybe_store(store, run_id, state=state if state is not None else {"final_check": {"passed": True}},
                          **kwargs)


# --- 1. the exact key never merges different questions ------------------------------


@pytest.mark.parametrize("a, b", [
    ("What is C#?", "What is C?"),
    ("What is F#?", "What is F?"),
    ("How does CO bind to hemoglobin?", "How does Co bind to hemoglobin?"),
    ("Does water freeze at -40 degrees?", "Does water freeze at 40 degrees?"),
    ("Why did GDP see a 5% drop?", "Why did GDP see a 5 drop?"),
    ("Is NO a radical?", "Is no a radical?"),
    ("What is 3.5 times 2?", "What is 35 times 2?"),
    ("What is C++?", "What is C?"),
])
def test_different_questions_get_different_keys(a, b):
    assert ac.normalize_question(a) != ac.normalize_question(b)


@pytest.mark.parametrize("a, b", [
    ("What is C#?", "what is C#"),
    ("How does binary search work?", "  how does   binary search work?!  "),
    ("What is CO?", "What is CO."),
])
def test_harmless_differences_still_share_a_key(a, b):
    assert ac.normalize_question(a) == ac.normalize_question(b)


def test_an_answer_for_c_sharp_is_never_served_for_c(store):
    run_id = _answered(store, "What is C?")
    assert _store(store, run_id) is True
    assert ac.lookup(store, "What is C#?", embed=False).kind == "miss"
    assert ac.lookup(store, "What is C?", embed=False).kind == "exact"


def test_a_row_keyed_by_an_older_normalization_is_not_an_exact_hit(store):
    """A row whose question no longer normalizes to its key (written before
    the conservative key) is never served as an exact hit."""
    run_id = _answered(store, "What is C#?")
    now = datetime.now(timezone.utc)
    store._conn.execute(
        "INSERT INTO answer_cache (key, question, run_id, status, model_tier, embedding, created_at, "
        "expires_at, pinned, hits, last_hit_at) VALUES (?, ?, ?, 'answered', 'claude', NULL, ?, ?, 0, 0, NULL)",
        ("what is c", "What is C#?", run_id, now.isoformat(), (now + timedelta(days=30)).isoformat()),
    )
    store._conn.commit()
    assert ac.lookup(store, "What is C?", embed=False).kind == "miss"


# --- 2. an abstention from a degraded retrieval is never cached ----------------------


@pytest.mark.parametrize("degraded", [
    {"cut_short": {"openalex": 1}},
    {"cut_short_calls": [{"tool": "search_papers", "args": {}, "source": "openalex", "seconds": 4.0}]},
    {"skipped_calls": [{"tool": "search_core", "args": {}, "source": "core", "reason": "cooldown"}]},
    {"skipped_sources": ["core", "semantic_scholar"]},
    {"rate_limited_calls": [{"tool": "search_semantic_scholar", "args": {}, "source": "semantic_scholar",
                             "error": "429", "status": 429}]},
])
def test_no_evidence_from_a_degraded_retrieval_is_not_stored(store, degraded):
    run_id = _abstained(store, NO_EVIDENCE_REASON)
    state = {"retrieval_stats": {**CLEAN_RETRIEVAL, **degraded}, "tool_errors": []}
    assert _store(store, run_id, state) is False
    assert ac.get_entry(store, ac.normalize_question(QUESTION)) is None


def test_no_evidence_from_a_clean_retrieval_is_stored(store):
    run_id = _abstained(store, NO_EVIDENCE_REASON)
    assert _store(store, run_id, {"retrieval_stats": CLEAN_RETRIEVAL}) is True


def test_a_source_switched_off_by_design_is_not_a_degraded_retrieval(store):
    """SOURCES_DISABLED lists a source in skipped_sources but never in per_source."""
    run_id = _abstained(store, NO_EVIDENCE_REASON)
    stats = {**CLEAN_RETRIEVAL, "skipped_sources": ["arxiv"]}
    assert _store(store, run_id, {"retrieval_stats": stats}) is True


def test_the_retrieve_step_record_counts_when_no_state_is_given(store):
    run_id = _abstained(store, NO_EVIDENCE_REASON)
    now = datetime.now(timezone.utc).isoformat()
    store.add_run_step(run_id, seq=2, node="retrieve", attempt=1, started_at=now, finished_at=now,
                       elapsed_s=1.0, output={**CLEAN_RETRIEVAL, "cut_short": {"openalex": 2},
                                              "tool_errors": []})
    assert ac.maybe_store(store, run_id, model_tier="claude", is_mock=lambda n: False, embed=fake_embed) is False


def test_not_answered_from_a_degraded_retrieval_is_not_stored(store):
    reason = f"{FINAL_CHECK_FAILED}: {NOT_ANSWERED_NOTE} (nothing on point)"
    run_id = _abstained(store, reason)
    state = {"final_check": {"passed": False, "answers_question": {"verdict": "no"}, "relevant": True},
             "retrieval_stats": {**CLEAN_RETRIEVAL, "skipped_sources": ["semantic_scholar"]}}
    assert _store(store, run_id, state) is False


# --- 13. an abstention after pruning is a quality failure ---------------------------


def test_off_topic_after_the_final_check_pruned_is_not_stored(store):
    reason = (f"{FINAL_CHECK_FAILED}: S2 is contradicted by [bbb222]: x; S3 is contradicted by [bbb222]: y; "
              "after removing 2 sentence(s): the answer does not address the question (relevance 0.20)")
    run_id = _abstained(store, reason)
    check = {"passed": False, "relevant": False, "malformed": False, "rejudged": True,
             "pruned": ["S2", "S3"], "answers_question": {"verdict": "partly"}}
    assert _store(store, run_id, {"final_check": check, "retrieval_stats": CLEAN_RETRIEVAL}) is False


def test_not_answered_after_verify_pruned_is_not_stored(store):
    reason = f"{FINAL_CHECK_FAILED}: {NOT_ANSWERED_NOTE} (the kept sentences miss the point)"
    run_id = _abstained(store, reason)
    state = {"final_check": {"passed": False, "relevant": True, "answers_question": {"verdict": "no"}},
             "verification_checks": {**CLEAN_TIER_CHECKS, "all_tier_ok": True, "pruned": True},
             "retrieval_stats": CLEAN_RETRIEVAL}
    assert _store(store, run_id, state) is False


def test_not_answered_without_pruning_is_still_stored(store):
    reason = f"{FINAL_CHECK_FAILED}: {NOT_ANSWERED_NOTE} (the passages are about sorting)"
    run_id = _abstained(store, reason)
    state = {"final_check": {"passed": False, "relevant": True, "answers_question": {"verdict": "no"},
                             "pruned": [], "rejudged": False},
             "verification_checks": {**CLEAN_TIER_CHECKS, "all_tier_ok": True},
             "retrieval_stats": CLEAN_RETRIEVAL}
    assert _store(store, run_id, state) is True


# --- 14. NO_TIER_REASON is content only when the tier rule decided it ---------------


@pytest.mark.parametrize("checks", [
    {**CLEAN_TIER_CHECKS, "relevant": False, "relevance_note": RELEVANCE_MALFORMED_NOTE},
    {**CLEAN_TIER_CHECKS, "relevant": False, "relevance_note": "off topic"},
    {**CLEAN_TIER_CHECKS, "citations_ok": False, "missing_ids": ["zz"], "relevant": None},
    {**CLEAN_TIER_CHECKS, "all_tier_ok": True},  # an unsupported claim, not the tier rule
    {},
])
def test_no_tier_from_a_check_failure_is_not_stored(store, checks):
    run_id = _abstained(store, NO_TIER_REASON)
    state = {"verification_checks": checks, "faithfulness": 1.0, "retrieval_stats": CLEAN_RETRIEVAL}
    assert _store(store, run_id, state) is False


def test_no_tier_with_unsupported_claims_is_not_stored(store):
    run_id = _abstained(store, NO_TIER_REASON)
    state = {"verification_checks": CLEAN_TIER_CHECKS, "faithfulness": 0.5, "retrieval_stats": CLEAN_RETRIEVAL}
    assert _store(store, run_id, state) is False


def test_no_tier_from_the_tier_rule_alone_is_stored(store):
    run_id = _abstained(store, NO_TIER_REASON)
    state = {"verification_checks": CLEAN_TIER_CHECKS, "faithfulness": 1.0, "retrieval_stats": CLEAN_RETRIEVAL}
    assert _store(store, run_id, state) is True


def test_no_tier_with_garbage_relevance_from_verify_node_is_not_stored(store, tmp_path):
    """End to end through verify_node: a background-only draft whose
    relevance reply is garbage twice abstains with NO_TIER_REASON, and that
    is not cached; the same draft with a parsed relevance reply passes."""
    from qa_agent.nodes.verify import verify_node
    from qa_agent.prompts import PromptStore
    from tests.unit.test_verify import GarbageRelevanceModel, ScriptedVerifyModel, _claim, _seed_run

    prompt_store = PromptStore(db_path=tmp_path / "prompts.db")
    run_id, passages = _seed_run(store, [("wikipedia", 0, "Binary search",
                                          "Binary search finds a value in a sorted list.")])
    store._conn.execute("UPDATE runs SET question = ?, mode = 'live' WHERE id = ?", (QUESTION, run_id))
    store._conn.commit()
    pid = passages[0]["id"]
    draft = f"Binary search finds a value in a sorted list [{pid}]."
    state = {"question": QUESTION, "draft": draft, "cited_passage_ids": [pid], "passages": passages,
             "run_id": run_id}
    control = verify_node(dict(state), ScriptedVerifyModel([_claim(draft, [pid], kind="background")]),
                          store, prompt_store)
    assert control["verification_passed"] is True
    model = GarbageRelevanceModel([_claim(draft, [pid], kind="background")], ["garbage", "{not json"])
    out = verify_node(dict(state), model, store, prompt_store)
    prompt_store.close()
    assert out["abstain"] is True and out["abstain_reason"] == NO_TIER_REASON
    store.finish_run(run_id, "abstained", reason=NO_TIER_REASON, cost_usd=0.0, tool_error_count=0)
    full = {**state, **out, "retrieval_stats": CLEAN_RETRIEVAL}
    assert _store(store, run_id, full) is False


# --- 3. a pin goes when the review is no longer "correct" ---------------------------


def test_unpin_run_ends_the_pin_and_restores_the_answer_ttl(store):
    run_id = _answered(store)
    _store(store, run_id)
    key = ac.normalize_question(QUESTION)
    assert ac.pin_run(store, run_id) is True
    assert ac.unpin_run(store, run_id) is True
    entry = ac.get_entry(store, key)
    assert entry["pinned"] == 0
    created = datetime.fromisoformat(entry["created_at"])
    assert datetime.fromisoformat(entry["expires_at"]) - created == ac.ANSWER_TTL
    assert ac.faq_entries(store)[0]["pinned"] == 0


def test_unpin_of_an_old_row_expires_it_now(store):
    run_id = _answered(store)
    _store(store, run_id)
    ac.pin_run(store, run_id)
    later = datetime.now(timezone.utc) + timedelta(days=45)
    assert ac.lookup(store, QUESTION, embed=False, now=later).kind == "exact"  # pinned: never expires
    assert ac.unpin_run(store, run_id, now=later) is True
    assert ac.lookup(store, QUESTION, embed=False, now=later + timedelta(seconds=1)).kind == "miss"


def test_unpin_through_a_served_run_and_without_a_pin(store):
    source = _answered(store)
    _store(store, source)
    assert ac.unpin_run(store, source) is False  # nothing pinned
    entry = ac.lookup(store, QUESTION, embed=False).entry
    served = store.create_run(QUESTION, mode="live", origin="manual")
    ac.serve(store, served, entry)
    ac.pin_run(store, source)
    assert ac.unpin_run(store, served) is True
    assert ac.get_entry(store, entry["key"])["pinned"] == 0


def test_review_partly_correct_after_correct_unpins(store):
    from qa_agent.console._pages import review

    run_id = _answered(store)
    _store(store, run_id)
    key = ac.normalize_question(QUESTION)
    review._update_cache(store, run_id, "correct")
    assert ac.get_entry(store, key)["pinned"] == 1
    review._update_cache(store, run_id, "partly_correct")
    assert ac.get_entry(store, key)["pinned"] == 0


# --- 4. the replacement rule ---------------------------------------------------------


def test_a_free_answer_replaces_a_claude_abstention(store):
    abstained = _abstained(store, NO_EVIDENCE_REASON)
    assert _store(store, abstained, {"retrieval_stats": CLEAN_RETRIEVAL}, model_tier="claude") is True
    free = _answered(store, model="gemini-3.5-flash")
    assert _store(store, free, model_tier="free") is True
    entry = ac.get_entry(store, ac.normalize_question(QUESTION))
    assert entry["run_id"] == free and entry["status"] == "answered"


def test_a_claude_answer_never_replaces_a_pinned_free_answer(store):
    free = _answered(store, model="gemini-3.5-flash")
    assert _store(store, free, model_tier="free") is True
    ac.pin_run(store, free)
    claude = _answered(store)
    assert _store(store, claude, model_tier="claude") is False
    entry = ac.get_entry(store, ac.normalize_question(QUESTION))
    assert entry["run_id"] == free and entry["pinned"] == 1


def test_a_claude_answer_still_replaces_an_unpinned_free_answer(store):
    free = _answered(store, model="gemini-3.5-flash")
    _store(store, free, model_tier="free")
    claude = _answered(store)
    assert _store(store, claude, model_tier="claude") is True


def test_a_free_abstention_still_never_replaces_a_claude_abstention(store):
    claude = _abstained(store, NO_EVIDENCE_REASON)
    _store(store, claude, {"retrieval_stats": CLEAN_RETRIEVAL}, model_tier="claude")
    free = _abstained(store, NO_EVIDENCE_REASON, model="gemini-3.5-flash")
    assert _store(store, free, {"retrieval_stats": CLEAN_RETRIEVAL}, model_tier="free") is False
