"""The final answer check (nodes/final_check.py), the shared sentence helpers
(verify/text.py) and the support path choice and text recheck
(verify/recheck.py).

Offline: scripted models and MockModel only; the store is a temp SQLite file.
"""

from __future__ import annotations

import json
import re

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import TIER_1, TIER_BG
from qa_agent.models import BaseModel, MockModel, ModelUnavailableError
from qa_agent.nodes.final_check import (
    FINAL_CHECK_FAILED,
    FINAL_CHECK_PASSAGE_CHARS,
    FINAL_COMPLETENESS_GATE,
    MALFORMED_NOTE,
    final_check_node,
)
from qa_agent.prompts import PromptStore
from qa_agent.verify import recheck as recheck_mod
from qa_agent.verify.recheck import check_support, recheck_text
from qa_agent.verify.text import (
    PASSAGE_TEXT_CHARS,
    is_content_sentence,
    join_pieces,
    short_sentence,
    split_sentences,
)

PAPER = "Self-attention weighs every token against every other token in the sequence."
WIKI = "Attention is a machine learning method that weighs parts of the input."


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "fc.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "fc.db")
    yield ps
    ps.close()


class Judge(BaseModel):
    """Answers the final answer judge with ``replies`` in order (dicts are
    sent as JSON, strings as they are; the last one repeats)."""

    def __init__(self, *replies):
        self.replies = list(replies) or [None]
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        assert "final answer judge" in system.lower(), system[:60]
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if reply is None:
            concepts = re.findall(r"(?m)^C(\d+)\. ", user)
            reply = {"contradictions": [], "relevant": True, "relevance_score": 0.9,
                     "coverage": [{"concept": int(n), "covered": True} for n in concepts]}
        return reply if isinstance(reply, str) else json.dumps(reply)

    def name(self) -> str:
        return "judge"


def _passages() -> list[dict]:
    return [
        {"id": "aaa111", "source": "openalex", "tier": TIER_1, "title": "Attention paper", "text": PAPER},
        {"id": "bbb222", "source": "wikipedia", "tier": TIER_BG, "title": "Attention", "text": WIKI},
        {"id": "ccc333", "source": "openalex", "tier": TIER_1, "title": "Never cited", "text": "Unused."},
    ]


PLAN = {"concepts": [{"term": "self-attention", "sub_question": "What does self-attention weigh?"},
                     {"term": "tokens", "sub_question": "What is a token?"}]}
ANSWER = ("Self-attention weighs every token against every other token [aaa111]. "
          "Attention weighs the parts of an input [bbb222].")


def _claims(*texts_and_ids) -> list[dict]:
    return [{"claim": t, "passage_ids": [pid], "verdict": "supported", "tier_ok": True}
            for t, pid in texts_and_ids]


CLAIMS = _claims(("Self-attention weighs every token against every other token.", "aaa111"),
                 ("Attention weighs the parts of an input.", "bbb222"))


def _state(**overrides) -> dict:
    state = {
        "question": "What does attention do in a transformer?",
        "run_id": "",
        "plan": PLAN,
        "draft": ANSWER,
        "verified_text": ANSWER,
        "passages": _passages(),
        "claims": CLAIMS,
        "verification_passed": True,
        "abstain": False,
    }
    state.update(overrides)
    return state


# --- skip and pass -------------------------------------------------------------


@pytest.mark.parametrize("state", [{"abstain": True, "abstain_reason": "x"}, {"verification_passed": False}])
def test_skips_without_a_model_call_when_the_run_did_not_verify(store, prompt_store, state):
    judge = Judge()
    out = final_check_node(_state(**state), judge, store, prompt_store)
    assert judge.calls == []
    assert out["final_check"]["skipped"] is True
    assert out["final_check"]["passed"] is False
    assert out["answer"] == "" and out["answer_passage_ids"] == []
    assert "abstain" not in out, "a skip leaves the earlier outcome alone"


def test_passes_and_returns_the_answer_with_its_ids(store, prompt_store):
    judge = Judge()
    out = final_check_node(_state(), judge, store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True and check["skipped"] is False
    assert check["all_cited"] is True and check["uncited"] == []
    assert check["completeness"] == 1.0 and check["covered"] == 2 and check["concept_count"] == 2
    assert check["relevant"] is True and check["relevance_score"] == 0.9
    assert check["sentence_count"] == 2 and check["rechecked"] is False
    assert out["answer"] == ANSWER
    assert out["answer_passage_ids"] == ["aaa111", "bbb222"]
    assert "abstain" not in out
    assert len(judge.calls) == 1


def test_user_message_follows_the_contract(store, prompt_store):
    long_text = "word " * 1200  # 6,000 characters, over the shared passage cap
    passages = _passages()
    passages[0]["text"] = long_text
    judge = Judge()
    final_check_node(_state(passages=passages), judge, store, prompt_store)
    user = judge.calls[0][1]
    assert user.startswith("Question: What does attention do in a transformer?\nConcepts:\n")
    assert "C1. self-attention: What does self-attention weigh?\nC2. tokens: What is a token?\n" in user
    assert "Answer sentences:\nS1. Self-attention weighs" in user
    assert "\nS2. Attention weighs the parts of an input [bbb222]." in user
    assert "[P1 id=aaa111] Attention paper\n" in user and "[P2 id=bbb222] Attention\n" in user
    assert "ccc333" not in user, "only cited passages are sent"
    body = user.split("[P1 id=aaa111] Attention paper\n", 1)[1].split("\n", 1)[0]
    assert body == " ".join(long_text[:FINAL_CHECK_PASSAGE_CHARS].split())
    assert FINAL_CHECK_PASSAGE_CHARS == PASSAGE_TEXT_CHARS


def test_no_concepts_sends_none_and_completeness_is_not_measured(store, prompt_store):
    judge = Judge()
    out = final_check_node(_state(plan={}), judge, store, prompt_store)
    assert "Concepts:\n- none\nAnswer sentences:" in judge.calls[0][1]
    assert out["final_check"]["passed"] is True
    assert out["final_check"]["completeness"] is None


def test_mock_model_passes_the_final_check(store, prompt_store):
    out = final_check_node(_state(), MockModel("mock-verify"), store, prompt_store)
    assert out["final_check"]["passed"] is True
    assert out["final_check"]["completeness"] == 1.0


def test_headings_and_lead_ins_need_no_citation(store, prompt_store):
    text = "## Overview\nIn short:\n- " + ANSWER
    out = final_check_node(_state(draft=text, verified_text=text), Judge(), store, prompt_store)
    assert out["final_check"]["passed"] is True, out["final_check"]
    assert out["final_check"]["uncited"] == []


# --- failures and pruning --------------------------------------------------------


def test_not_relevant_fails_without_pruning(store, prompt_store):
    judge = Judge({"contradictions": [], "coverage": [{"concept": 1, "covered": True},
                                                      {"concept": 2, "covered": True}],
                   "relevant": False, "relevance_score": 0.2})
    out = final_check_node(_state(), judge, store, prompt_store)
    assert out["abstain"] is True
    assert out["abstain_reason"].startswith(f"{FINAL_CHECK_FAILED}: the answer does not address")
    assert out["answer"] == "" and out["final_check"]["passed"] is False


def test_incomplete_answer_fails_below_the_gate(store, prompt_store):
    assert FINAL_COMPLETENESS_GATE == 0.5
    plan = {"concepts": PLAN["concepts"] + [{"term": "softmax", "sub_question": "What is softmax?"}]}
    judge = Judge({"contradictions": [], "relevant": True, "relevance_score": 0.9,
                   "coverage": [{"concept": 1, "covered": True}, {"concept": 2, "covered": False},
                                {"concept": "C3", "covered": False}]})
    out = final_check_node(_state(plan=plan), judge, store, prompt_store)
    check = out["final_check"]
    assert check["completeness"] == pytest.approx(1 / 3)
    assert [c["covered"] for c in check["coverage"]] == [True, False, False]
    assert out["abstain"] is True and "missing: tokens, softmax" in out["abstain_reason"]


def test_half_covered_meets_the_gate(store, prompt_store):
    judge = Judge({"contradictions": [], "relevant": True, "relevance_score": 0.9,
                   "coverage": [{"concept": 1, "covered": True}]})  # C2 missing -> not covered
    out = final_check_node(_state(), judge, store, prompt_store)
    assert out["final_check"]["completeness"] == 0.5
    assert out["final_check"]["passed"] is True


THREE = ("Self-attention weighs every token against every other token [aaa111]. "
         "Attention weighs the parts of an input [bbb222]. "
         "Self-attention compares each token with the others in the sequence [aaa111].")
THREE_CLAIMS = CLAIMS + _claims(("Self-attention compares each token with the others in the sequence.",
                                 "aaa111"))


def test_uncited_sentence_is_pruned_when_enough_claims_remain(store, prompt_store):
    text = THREE + " Many people find this fascinating and worth studying."
    out = final_check_node(_state(draft=text, verified_text=text, claims=THREE_CLAIMS), Judge(),
                           store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True
    assert check["uncited"] == [4]
    assert check["pruned"] == ["Many people find this fascinating and worth studying."]
    assert check["kept_claims"] == 3
    assert check["reason"].startswith("Answered after removing 1 sentence(s)")
    assert out["answer"] == THREE
    assert "abstain" not in out


def test_uncited_sentence_with_too_few_claims_left_abstains(store, prompt_store):
    text = ANSWER + " Many people find this fascinating and worth studying."
    out = final_check_node(_state(draft=text, verified_text=text,
                                  claims=CLAIMS[:1] + _claims(("Unrelated claim nowhere.", "bbb222"))),
                           Judge(), store, prompt_store)
    assert out["abstain"] is True
    assert "1 sentence(s) cite no passage: S3" in out["abstain_reason"]


def test_contradicted_sentence_is_pruned(store, prompt_store):
    judge = Judge({"contradictions": [{"sentence": "S2", "passage_id": "bbb222", "reason": "says otherwise"}],
                   "coverage": [{"concept": 1, "covered": True}, {"concept": 2, "covered": True}],
                   "relevant": True, "relevance_score": 0.9},
                  None)  # the pruned answer is judged again: clean
    out = final_check_node(_state(draft=THREE, verified_text=THREE, claims=THREE_CLAIMS), judge,
                           store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True
    assert check["contradictions"] == [{"sentence": 2, "passage_id": "bbb222", "reason": "says otherwise",
                                        "text": "Attention weighs the parts of an input."}]
    assert "[bbb222]" not in out["answer"]
    assert out["answer_passage_ids"] == ["aaa111"]
    assert check["rejudged"] is True and len(judge.calls) == 2


# --- the pruned answer is judged again ----------------------------------------

FIVE_PLAN = {"concepts": [{"term": "alpha"}, {"term": "delta"}, {"term": "omega"}]}
FIVE = ["Self-attention weighs every token against every other token [aaa111].",
        "Attention weighs the parts of an input [bbb222].",
        "Attention is a machine learning method for inputs [bbb222].",
        "Self-attention compares each token with the others in the sequence [aaa111].",
        "Self-attention looks at every token of the sequence at once [aaa111]."]
FIVE_TEXT = " ".join(FIVE)
FIVE_CLAIMS = _claims(*[(s.split(" [")[0] + ".", s[-8:-2]) for s in FIVE])
ALL_COVERED_S2_S3_CONTRADICTED = {
    "contradictions": [{"sentence": 2, "passage_id": "bbb222", "reason": "x"},
                       {"sentence": 3, "passage_id": "bbb222", "reason": "y"}],
    "coverage": [{"concept": n, "covered": True} for n in (1, 2, 3)],
    "relevant": True, "relevance_score": 0.9}


def _five_state(**overrides):
    return _state(plan=FIVE_PLAN, draft=FIVE_TEXT, verified_text=FIVE_TEXT, claims=FIVE_CLAIMS, **overrides)


def test_pruning_that_loses_the_only_sentences_of_concepts_abstains(store, prompt_store):
    """The review probe: S2 and S3 alone covered delta and omega; after they
    are removed the answer covers 1 of 3 concepts, below the gate."""
    judge = Judge(ALL_COVERED_S2_S3_CONTRADICTED,
                  {"contradictions": [], "relevant": True, "relevance_score": 0.8,
                   "coverage": [{"concept": 1, "covered": True}, {"concept": 2, "covered": False},
                                {"concept": 3, "covered": False}]})
    out = final_check_node(_five_state(), judge, store, prompt_store)
    check = out["final_check"]
    assert len(judge.calls) == 2
    second = judge.calls[1][1]
    assert "S3. " + FIVE[4] in second and "S4. " not in second
    assert FIVE[1] not in second and FIVE[2] not in second
    assert out["abstain"] is True and out["answer"] == "" and out["answer_passage_ids"] == []
    assert check["passed"] is False and check["rejudged"] is True
    assert check["completeness"] == pytest.approx(1 / 3) and check["covered"] == 1
    assert [c["covered"] for c in check["coverage"]] == [True, False, False]
    assert len(check["pruned"]) == 2
    assert "after removing 2 sentence(s): covers 1 of 3 concepts" in out["abstain_reason"]
    assert "missing: delta, omega" in out["abstain_reason"]


def test_pruned_answer_record_holds_the_rejudged_scores(store, prompt_store):
    judge = Judge(ALL_COVERED_S2_S3_CONTRADICTED,
                  {"contradictions": [], "relevant": True, "relevance_score": 0.7,
                   "coverage": [{"concept": 1, "covered": True}, {"concept": 2, "covered": True},
                                {"concept": 3, "covered": False}]})
    out = final_check_node(_five_state(), judge, store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True and "abstain" not in out
    assert check["completeness"] == pytest.approx(2 / 3) and check["covered"] == 2
    assert check["relevance_score"] == 0.7
    assert out["answer"] == " ".join([FIVE[0], FIVE[3], FIVE[4]])
    assert check["reason"].startswith("Answered after removing 2 sentence(s)")


def test_pruned_answer_that_is_no_longer_relevant_abstains(store, prompt_store):
    judge = Judge(ALL_COVERED_S2_S3_CONTRADICTED,
                  {"contradictions": [], "relevant": False, "relevance_score": 0.2,
                   "coverage": [{"concept": n, "covered": True} for n in (1, 2, 3)]})
    out = final_check_node(_five_state(), judge, store, prompt_store)
    assert out["abstain"] is True
    assert out["final_check"]["relevant"] is False and out["final_check"]["relevance_score"] == 0.2
    assert "after removing 2 sentence(s): the answer does not address the question (relevance 0.20)" \
        in out["abstain_reason"]


def test_pruned_answer_with_a_new_contradiction_abstains(store, prompt_store):
    judge = Judge(ALL_COVERED_S2_S3_CONTRADICTED,
                  {"contradictions": [{"sentence": 2, "passage_id": "aaa111", "reason": "z"}],
                   "relevant": True, "relevance_score": 0.9,
                   "coverage": [{"concept": n, "covered": True} for n in (1, 2, 3)]})
    out = final_check_node(_five_state(), judge, store, prompt_store)
    check = out["final_check"]
    assert out["abstain"] is True and len(judge.calls) == 2
    assert check["pruned_contradictions"] == [{"sentence": 2, "passage_id": "aaa111", "reason": "z",
                                               "text": short_sentence(FIVE[3])}]
    assert "after removing 2 sentence(s): S2 is contradicted by [aaa111]: z" in out["abstain_reason"]


def test_malformed_rejudge_abstains(store, prompt_store):
    judge = Judge(ALL_COVERED_S2_S3_CONTRADICTED, "not json", "still not json")
    out = final_check_node(_five_state(), judge, store, prompt_store)
    assert len(judge.calls) == 3
    assert out["abstain"] is True and out["final_check"]["malformed"] is True
    assert out["final_check"]["completeness"] is None
    assert f"after removing 2 sentence(s): {MALFORMED_NOTE}" in out["abstain_reason"]


def test_an_answer_that_needs_no_pruning_is_judged_once(store, prompt_store):
    judge = Judge()
    out = final_check_node(_state(), judge, store, prompt_store)
    assert out["final_check"]["passed"] is True
    assert out["final_check"]["rejudged"] is False and out["final_check"]["pruned_contradictions"] == []
    assert len(judge.calls) == 1


def test_contradiction_without_enough_claims_abstains_with_the_reason(store, prompt_store):
    judge = Judge({"contradictions": [{"sentence": 1, "passage_id": "aaa111", "reason": "wrong"}],
                   "coverage": [], "relevant": True})
    out = final_check_node(_state(), judge, store, prompt_store)
    assert out["abstain"] is True
    assert out["abstain_reason"] == f"{FINAL_CHECK_FAILED}: S1 is contradicted by [aaa111]: wrong; " \
        "covers 0 of 2 concepts (completeness 0.00, needs 0.5); missing: self-attention, tokens"


def test_sentence_citing_an_id_outside_the_run_is_pruned(store, prompt_store):
    text = ANSWER + " Tokens are compared in parallel across the sequence [fff999]."
    out = final_check_node(_state(draft=text, verified_text=text), Judge(), store, prompt_store)
    check = out["final_check"]
    assert check["invalid_ids"] == ["fff999"] and check["all_cited"] is False
    assert check["passed"] is True, "both supported claims stay (PRUNE_MIN_SHARE)"
    assert "not in this run" in check["reason"]
    assert out["answer"] == ANSWER


def test_id_outside_the_run_without_enough_claims_abstains(store, prompt_store):
    text = "Tokens are compared in parallel across the sequence [fff999]. " + ANSWER
    out = final_check_node(_state(draft=text, verified_text=text, claims=[]), Judge(),
                           store, prompt_store)
    assert out["abstain"] is True
    assert "cites passage ids that are not in this run: ['fff999']" in out["abstain_reason"]


def test_ids_of_the_run_in_the_store_count(store, prompt_store):
    run_id = store.create_run("q")
    pid = store.add_passage(run_id, "openalex", TIER_1, "Stored", "Stored text about tokens.")
    text = ANSWER + f" Stored passages describe tokens in detail here [{pid}]."
    out = final_check_node(_state(run_id=run_id, draft=text, verified_text=text), Judge(), store, prompt_store)
    assert out["final_check"]["invalid_ids"] == []
    assert out["final_check"]["passed"] is True


def test_malformed_reply_is_retried_once_then_fails(store, prompt_store):
    judge = Judge("not json", "still not json")
    out = final_check_node(_state(), judge, store, prompt_store)
    assert len(judge.calls) == 2
    assert "not valid JSON" in judge.calls[1][1]
    assert out["final_check"]["malformed"] is True
    assert out["abstain_reason"] == f"{FINAL_CHECK_FAILED}: {MALFORMED_NOTE}"


def test_malformed_then_valid_reply_passes(store, prompt_store):
    judge = Judge("```json\n{oops", None)
    out = final_check_node(_state(), judge, store, prompt_store)
    assert len(judge.calls) == 2
    assert out["final_check"]["passed"] is True


def test_fenced_json_reply_is_read(store, prompt_store):
    reply = "```json\n" + json.dumps({"contradictions": [], "relevant": "yes", "relevance_score": "0.7",
                                      "coverage": [{"concept": 1, "covered": "true"},
                                                   {"concept": 2, "covered": True}]}) + "\n```"
    out = final_check_node(_state(), Judge(reply), store, prompt_store)
    assert out["final_check"]["passed"] is True
    assert out["final_check"]["relevance_score"] == 0.7


# --- the edited answer -------------------------------------------------------------


class RecheckModel(Judge):
    """Claim split and support verdicts for the recheck, then the judge."""

    def __init__(self, verdict: str):
        super().__init__()
        self.verdict = verdict
        self.systems: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.systems.append(system)
        s = system.lower()
        if "claim splitter" in s:
            sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", user) if x.strip()]
            return json.dumps({"claims": [
                {"claim": x, "passage_ids": re.findall(r"\[([a-f0-9]+)\]", x), "kind": "fact"}
                for x in sentences]})
        if "final answer judge" in s:
            return super().generate(system, user)
        # single or batched support judge: every claim gets self.verdict
        if "Claims:" in user or "claim_index" in s:
            n = len(re.findall(r"(?m)^\s*\d+\.\s", user.split("Passages:")[0]))
            return json.dumps({"results": [
                {"claim_index": i, "verdict": self.verdict, "span": PAPER[:30] if self.verdict == "supported" else ""}
                for i in range(1, n + 1)]})
        passage = user.split("Passage:", 1)[-1].strip()
        span = " ".join(passage.split()[:5]) if self.verdict == "supported" else ""
        return json.dumps({"verdict": self.verdict, "span": span})


def test_edited_answer_that_fails_the_claim_check_fails(store, prompt_store):
    edited = "Self-attention was invented in 1850 by telegraph operators [aaa111]."
    model = RecheckModel("not_found")
    out = final_check_node(_state(draft=edited), model, store, prompt_store)
    check = out["final_check"]
    assert check["rechecked"] is True and check["recheck"]["passed"] is False
    assert out["abstain"] is True
    assert out["abstain_reason"].startswith(
        f"{FINAL_CHECK_FAILED}: the edited answer did not pass the claim check")
    assert not any("final answer judge" in s.lower() for s in model.systems), "no judge call after a failed recheck"


def test_edited_answer_that_passes_the_claim_check_is_judged(store, prompt_store):
    edited = "Self-attention weighs every token against every other token in the sequence [aaa111]."
    model = RecheckModel("supported")
    out = final_check_node(_state(draft=edited, claims=[]), model, store, prompt_store)
    check = out["final_check"]
    assert check["rechecked"] is True and check["recheck"]["passed"] is True
    assert check["passed"] is True
    assert out["answer"] == edited


def test_no_verified_text_means_no_recheck(store, prompt_store):
    state = _state()
    state.pop("verified_text")
    out = final_check_node(state, Judge(), store, prompt_store)
    assert out["final_check"]["rechecked"] is False


# --- verify/text.py -----------------------------------------------------------------


def test_split_and_join_round_trip():
    text = "First claim [a1]. Second, e.g. this one [b2].\n- A bullet [c3].\n\nLast one."
    pieces = split_sentences(text)
    assert "".join(s + sep for s, sep in pieces) == text
    assert [s for s, _ in pieces] == ["First claim [a1].", "Second, e.g. this one [b2].",
                                      "- A bullet [c3].", "Last one."]
    assert join_pieces(pieces, {2}) == "First claim [a1]. Second, e.g. this one [b2].\n\nLast one."


@pytest.mark.parametrize("sentence,expected", [
    ("## Background", False),
    ("In short:", False),
    ("Key points of the method: [a1]", True),
    ("Yes.", False),
    ("- Attention weighs every token.", True),
    ("Self-attention weighs every token [a1].", True),
])
def test_is_content_sentence(sentence, expected):
    assert is_content_sentence(sentence) is expected


def test_verify_node_keeps_its_old_helper_names():
    from qa_agent.nodes import verify

    assert verify._split_sentences is split_sentences
    assert verify._join_pieces is join_pieces


# --- verify/recheck.py: which support path runs -------------------------------------


class Primary(BaseModel):
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = 0

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        raise ModelUnavailableError([("claude", RuntimeError("down"))])

    def name(self) -> str:
        return "primary"


class Chain(BaseModel):
    """Duck-typed FallbackChain with Claude first."""

    prefers_single_call = True

    def __init__(self):
        self.primary = Primary()
        self.calls = 0

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        return "{}"

    def name(self) -> str:
        return "chain"


PBI = {p["id"]: p for p in _passages()}
ITEMS = [("Self-attention weighs every token.", ["aaa111"])]


def test_single_call_goes_to_the_primary_with_the_chain_as_fallback(monkeypatch, prompt_store):
    seen = {}

    def fake_all(items, passages_by_id, model, ps, *, fallback_model=None, workers=None):
        seen.update(model=model, fallback=fallback_model)
        return [{"verdict": "supported"}]

    monkeypatch.setattr(recheck_mod, "check_claims_support_all", fake_all)
    chain = Chain()
    results, path = check_support(ITEMS, PBI, chain, prompt_store)
    assert path == "single" and results == [{"verdict": "supported"}]
    assert seen == {"model": chain.primary, "fallback": chain}


def test_unavailable_single_call_falls_back_to_batches_on_the_chain(monkeypatch, prompt_store):
    seen = {}

    def fake_batched(items, passages_by_id, model, ps, workers=None):
        seen["model"] = model
        return [{"verdict": "not_found"}]

    monkeypatch.setattr(recheck_mod, "check_claims_support_batched", fake_batched)
    chain = Chain()
    results, path = check_support(ITEMS, PBI, chain, prompt_store)
    assert chain.primary.calls == 1
    assert path == "single_unavailable" and seen["model"] is chain
    assert results == [{"verdict": "not_found"}]


def test_a_free_model_uses_the_batched_path(monkeypatch, prompt_store):
    called = []
    monkeypatch.setattr(recheck_mod, "check_claims_support_all", lambda *a, **k: called.append(1))
    results, path = check_support(ITEMS, PBI, MockModel("mock-verify"), prompt_store)
    assert path == "batched" and called == []
    assert results[0]["verdict"] == "supported"


def test_recheck_text_attributes_unmarked_claims_to_a_candidate(prompt_store):
    out = recheck_text("Self-attention weighs every token against every other token.", PBI,
                       RecheckModel("supported"), prompt_store, candidate_ids=["aaa111"])
    assert out["passed"] is True
    assert out["claims"][0]["passage_ids"] == ["aaa111"]
    assert out["support_path"] == "batched"


def test_recheck_text_empty_fails():
    assert recheck_text("  ", PBI, MockModel("m"), None)["passed"] is False


class MockChain(BaseModel):
    """Duck-typed FallbackChain with a "Claude" primary: every call goes to
    MockModel; the primary is a MockModel too, so the single support call
    is answered by MockModel's support_all handler."""

    prefers_single_call = True

    def __init__(self):
        self.primary = SpyMock("mock-claude")
        self.inner = SpyMock("mock-chain")

    def generate(self, system: str, user: str) -> str:
        return self.inner.generate(system, user)

    def name(self) -> str:
        return "mock-chain"


class SpyMock(MockModel):
    def __init__(self, name: str):
        super().__init__(name)
        self.systems: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.systems.append(system)
        return super().generate(system, user)


def test_verify_node_uses_one_support_call_when_claude_is_first(store, prompt_store):
    from qa_agent.nodes.verify import verify_node

    run_id = store.create_run("What does attention do?")
    ids = [store.add_passage(run_id, "openalex", TIER_1, "Attention paper", PAPER) for _ in range(2)]
    passages = [dict(store.get_passage(pid)) for pid in ids]
    draft = f"Self-attention weighs every token [{ids[0]}]. Tokens are compared in sequence [{ids[1]}]."
    chain = MockChain()
    out = verify_node({"question": "What does attention do?", "run_id": run_id, "draft": draft,
                       "cited_passage_ids": ids, "passages": passages}, chain, store, prompt_store)
    assert out["verification_checks"]["support_path"] == "single"
    assert out["verified_text"] == draft
    assert len(chain.primary.systems) == 1, "one support call for every claim, on the primary"
    assert "support judge for all claims" in chain.primary.systems[0].lower()
    assert not any("verification judge" in s.lower() for s in chain.inner.systems), \
        "no per-claim support calls through the chain"
    assert all(c["verdict"] == "supported" for c in out["claims"])
