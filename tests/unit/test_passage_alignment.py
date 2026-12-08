"""The drafter and every checker see the same passage text.

verify.text.passage_text caps a passage at PASSAGE_TEXT_CHARS; the draft
prompt, the single and batched support checks, the single support call
(support_all) and the final answer check all use it, so an answer can only
cite what the checker will read, and the checker reads all of it.
"""

from __future__ import annotations

import json

from qa_agent.evidence.tiers import TIER_1
from qa_agent.models import BaseModel
from qa_agent.nodes import final_check as fc
from qa_agent.nodes.draft import _format_passages
from qa_agent.verify import support
from qa_agent.verify.support import (
    check_claim_support,
    check_claims_batch,
    check_claims_support_all,
)
from qa_agent.verify.text import PASSAGE_TEXT_CHARS, passage_text


def _long_passage(pid: str = "p1", chars: int = 5000) -> dict:
    words = " ".join(f"w{i}" for i in range(chars))  # unique words, far over the cap
    return {"id": pid, "title": "Long", "text": words[:chars], "tier": TIER_1, "source": "openalex"}


class Recorder(BaseModel):
    """Records every call and answers with a fixed reply."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply

    def name(self) -> str:
        return "recorder"


_NOT_FOUND_P1 = json.dumps({"results": [{"claim_index": 1, "passage_id": "p1",
                                          "verdict": "not_found", "span": ""}]})


def _norm(text: str) -> str:
    return " ".join(text.split())


def test_cap_keeps_bounded_prompts_and_covers_typical_passages():
    assert PASSAGE_TEXT_CHARS == 3000
    p = _long_passage()
    assert passage_text(p) == p["text"][:PASSAGE_TEXT_CHARS]
    short = {"text": "x" * 2500}
    assert passage_text(short) == short["text"], "abstracts and chunks under the cap are whole"
    assert passage_text({}) == "" and passage_text({"text": None}) == ""
    assert passage_text("raw text") == "raw text"


def test_draft_prompt_carries_exactly_the_capped_text():
    p = _long_passage()
    block = _format_passages([p])
    assert passage_text(p) in block
    assert p["text"][PASSAGE_TEXT_CHARS:PASSAGE_TEXT_CHARS + 20] not in block


def test_support_all_sees_what_the_drafter_saw():
    p = _long_passage()
    model = Recorder(_NOT_FOUND_P1)
    check_claims_support_all([("A claim.", ["p1"])], {"p1": p}, model, None)
    _, user = model.calls[0]
    body = user.split("[P1 id=p1]", 1)[1].split("\n", 1)[1]
    assert _norm(body) == _norm(passage_text(p))
    assert support.SUPPORT_ALL_PASSAGE_CHARS == PASSAGE_TEXT_CHARS


def test_support_all_no_longer_cuts_a_passage_under_the_cap_at_1500():
    p = dict(_long_passage(), text=" ".join(f"w{i}" for i in range(2400))[:2800])
    model = Recorder(_NOT_FOUND_P1)
    check_claims_support_all([("A claim.", ["p1"])], {"p1": p}, model, None)
    assert _norm(p["text"]) in model.calls[0][1]


def test_single_and_batched_support_calls_see_the_capped_text():
    p = _long_passage()
    single = Recorder(json.dumps({"verdict": "not_found", "span": ""}))
    check_claim_support("A claim.", ["p1"], {"p1": p}, single, None, system_text="judge")
    assert single.calls[0][1] == f"Claim: A claim.\n\nPassage: {passage_text(p)}"

    batch = Recorder(json.dumps({"results": [{"claim_index": 1, "verdict": "not_found", "span": ""},
                                             {"claim_index": 2, "verdict": "not_found", "span": ""}]}))
    check_claims_batch(["One.", "Two."], p, batch, system_text="batch", single_text="judge")
    assert batch.calls[0][1].endswith(f"Passage: {passage_text(p)}")


def test_a_span_past_the_cap_is_not_evidence():
    """The checker never saw text past the cap, so a span from there is
    downgraded like any span that is not in the passage."""
    p = _long_passage()
    beyond = " ".join(p["text"][PASSAGE_TEXT_CHARS + 100:].split()[1:6])
    single = Recorder(json.dumps({"verdict": "supported", "span": beyond}))
    result = check_claim_support("A claim.", ["p1"], {"p1": p}, single, None, system_text="judge")
    assert result["verdict"] == "not_found"

    inside = " ".join(p["text"][:200].split()[1:6])
    single = Recorder(json.dumps({"verdict": "supported", "span": inside}))
    result = check_claim_support("A claim.", ["p1"], {"p1": p}, single, None, system_text="judge")
    assert result["verdict"] == "supported"


def test_final_check_sees_what_the_drafter_saw():
    p = _long_passage()
    user = fc._user_message("q", [], [(0, "S [p1].")], ["p1"], {"p1": p})
    body = user.split("[P1 id=p1] Long\n", 1)[1]
    assert _norm(body) == _norm(passage_text(p))
    assert fc.FINAL_CHECK_PASSAGE_CHARS == PASSAGE_TEXT_CHARS
