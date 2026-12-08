"""Final check: headings and bold labels are not uncited sentences; every
factual sentence and list item still needs an [id].

Live run 2bbce728c664 ("How does binary search work?", 2026-12-06): the final
check removed 5 uncited sentences: one uncited definition ("An array is a
collection whose elements are referred to by position.") and the four items
of a pseudocode list whose lead-in carried the only citation ("CS50
expresses the steps in pseudocode [dff54ca6a7e0]:"). The removals were right
(the draft prompt now asks for a citation on every list item), but the
lead-in was left dangling before an empty list. Other live answers open each
paragraph with a bold label ("**Tokenization.** ..."); a label of four or
more words on its own line was counted as an uncited sentence and pruned.

Review of that fix: a label is exempt only when it states nothing. A bold,
italic or one-line sentence counts as a label when it opens with
how/why/what/... or when it only names plan concepts ("**Self-attention over
tokens.**" for a plan with the concepts self-attention and tokens). A short
bold or one-line claim whose verb is not a common one ("**Smoking causes
lung cancer.**", "Vaccines prevent measles outbreaks") is a claim, needs an
[id], and is pruned without one.
"""

from __future__ import annotations

import pytest

from qa_agent.nodes.final_check import _is_label, _label_vocab, final_check_node
from tests.unit.test_final_check import PLAN, THREE, THREE_CLAIMS, Judge, _state


@pytest.fixture
def store(tmp_path):
    from qa_agent.evidence.store import EvidenceStore
    s = EvidenceStore(db_path=tmp_path / "fcl.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    from qa_agent.prompts import PromptStore
    ps = PromptStore(db_path=tmp_path / "fcl.db")
    yield ps
    ps.close()


def _check(text, store, prompt_store, judge=None):
    return final_check_node(_state(draft=text, verified_text=text, claims=THREE_CLAIMS),
                            judge or Judge(), store, prompt_store)


@pytest.mark.parametrize("text", [
    "**How the mechanism works overall.**\n" + THREE,
    "**How the mechanism works overall**.\n" + THREE,
    "**How the mechanism works overall**. " + THREE,
    "__Self-attention over the tokens__\n" + THREE,
    "Self-attention and tokens\n" + THREE,
    "**Self-attention over tokens.** " + THREE,
    "How self-attention compares tokens\n" + THREE,
    "### How self-attention compares every token with the others\n" + THREE,
    "**Tokenization.** " + THREE,
])
def test_headings_and_bold_labels_are_not_pruned(text, store, prompt_store):
    out = _check(text, store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True, check
    assert check["uncited"] == [] and check["all_cited"] is True
    assert out["answer"] == text, "nothing was removed"


ATTENTION_PLAN = {"concepts": [{"term": "scaled dot-product attention"},
                             {"term": "multi-head attention"}, {"term": "tokenization"},
                             {"term": "binary search"}, "smoking", "lung cancer"]}


@pytest.mark.parametrize("sentence,whole_line,expected", [
    ("**Tokenization.**", True, True),
    ("**How the mechanism works overall.**", True, True),
    ("**Multi-head attention**:", True, True),
    ("Scaled dot-product attention", True, True),
    ("**1. Scaled dot-product attention.**", True, True),
    ("**Multi-head and scaled dot-product attention**", True, True),
    ("Scaled dot-product attention", False, False),  # a fragment after a sentence on its line
    ("**Self-attention is the most important idea in modern AI.**", True, False),
    ("**Binary search runs in logarithmic time.**", True, False),
    ("Binary search is fast", True, False),
    ("- If no doors are left, return false.", True, False),
    ("**Tokenization [a1].**", True, False),
    ("**A label that goes on far too long to be a heading at all**", True, False),
    # Claims whose verb is not a common one: words outside the concept names.
    ("**Smoking causes lung cancer.**", True, False),
    ("**Smoking and lung cancer**", True, True),
    ("**Transformers replaced recurrent networks in 2017.**", True, False),
    ("*Aspirin reduces heart attack risk by 25%.*", True, False),
    ("Self-attention costs grow quadratically", True, False),
    ("Vaccines prevent measles outbreaks", True, False),
    ("**Scaled dot-product attention with several heads**", True, False),
])
def test_is_label(sentence, whole_line, expected):
    assert _is_label(sentence, whole_line, _label_vocab(ATTENTION_PLAN)) is expected


@pytest.mark.parametrize("sentence", [
    "**Smoking causes lung cancer.**", "**Self-attention over tokens.**",
    "Scaled dot-product attention",
])
def test_without_plan_concepts_only_how_why_labels_are_exempt(sentence):
    assert _is_label(sentence, True, _label_vocab(None)) is False
    assert _is_label(sentence, True) is False
    assert _is_label("**How the mechanism works overall.**", True) is True


def test_label_vocab_uses_concept_terms_not_sub_questions():
    vocab = _label_vocab({"concepts": [{"term": "self-attention",
                                        "sub_question": "Why does attention cause gains?"}],
                          "sub_questions": ["How do vaccines prevent outbreaks?"]})
    assert "self" in vocab and "attention" in vocab
    assert not {"cause", "prevent", "vaccine", "outbreak"} & vocab


# The reviewer's probe: THREE plus one short uncited claim that a bold or
# one-line shape used to exempt. Each is a claim and must be pruned.
SHORT_UNCITED_CLAIMS = [
    "\n**Smoking causes lung cancer.**",
    "\n**Transformers replaced recurrent networks in 2017.**",
    "\n*Aspirin reduces heart attack risk by 25%.*",
    "\nSelf-attention costs grow quadratically",
    "\nVaccines prevent measles outbreaks",
    "\n**Self-attention tokens prevent measles outbreaks.**",
]


@pytest.mark.parametrize("extra", SHORT_UNCITED_CLAIMS)
def test_short_bold_or_one_line_claims_are_uncited_and_pruned(extra, store, prompt_store):
    out = _check(THREE + extra, store, prompt_store)
    check = out["final_check"]
    assert check["all_cited"] is False and check["uncited"] == [4], check
    assert check["passed"] is True and len(check["pruned"]) == 1
    assert out["answer"] == THREE


def test_bold_claim_opening_the_answer_on_its_own_line_is_pruned(store, prompt_store):
    text = "**Smoking causes lung cancer.**\n" + THREE
    out = _check(text, store, prompt_store)
    assert out["final_check"]["uncited"] == [1]
    assert out["answer"] == THREE


def test_owner_edited_answer_gets_the_same_label_rule(store, prompt_store, monkeypatch):
    """Step mode: an edited answer is rechecked; a bold claim in it is still uncited."""
    from qa_agent.nodes import final_check as fc
    monkeypatch.setattr(fc, "recheck_text", lambda text, *a, **k: {
        "passed": True, "reason": "", "claims": THREE_CLAIMS})
    edited = THREE + "\n**Vaccines prevent measles outbreaks.**"
    out = final_check_node(_state(draft=edited, verified_text=THREE, claims=THREE_CLAIMS),
                           Judge(), store, prompt_store)
    assert out["final_check"]["uncited"] == [4]
    assert out["answer"] == THREE


def test_uncited_factual_sentence_is_still_pruned(store, prompt_store):
    text = THREE + "\nAn array is a collection whose elements are referred to by position."
    out = _check(text, store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True
    assert check["uncited"] == [4]
    assert check["pruned"] == ["An array is a collection whose elements are referred to b..."]
    assert out["answer"] == THREE


def test_bold_factual_sentence_without_citation_is_pruned(store, prompt_store):
    text = THREE + "\n**Self-attention is the most important idea in modern AI.**"
    out = _check(text, store, prompt_store)
    assert out["final_check"]["uncited"] == [4]
    assert out["answer"] == THREE


def test_uncited_list_items_are_pruned_with_their_dangling_lead_in(store, prompt_store):
    """The live binary-search shape: a cited lead-in and uncited items."""
    lead = "CS50 expresses the steps in pseudocode [aaa111]:"
    items = ["- If no doors are left, return false.",
             "- If the target is at doors[middle], return true.",
             "- If it is larger, search the right half."]
    text = THREE + "\n\n" + lead + "\n" + "\n".join(items)
    out = _check(text, store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True, check
    assert check["uncited"] == [5, 6, 7]
    assert len(check["pruned"]) == 3, "the report names the uncited items only"
    assert lead not in out["answer"], "a lead-in whose list was emptied goes too"
    assert out["answer"] == THREE


def test_cited_list_items_keep_their_lead_in(store, prompt_store):
    text = (THREE + "\n\nThe steps are [aaa111]:\n"
            "- Self-attention weighs every token against every other token [aaa111].\n"
            "- Attention weighs the parts of an input [bbb222].")
    out = _check(text, store, prompt_store)
    assert out["final_check"]["uncited"] == []
    assert out["answer"] == text


def test_label_whose_paragraph_was_pruned_goes_too(store, prompt_store):
    text = (THREE + "\n\n**Arrays and indexing.**\n"
            "An array is a collection whose elements are referred to by position.")
    out = _check(text, store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True
    assert check["uncited"] == [5]
    assert "**Arrays and indexing.**" not in out["answer"]
    assert out["answer"] == THREE


def test_label_with_a_surviving_paragraph_stays(store, prompt_store):
    text = ("**Self-attention.**\n" + THREE
            + " An array is a collection whose elements are referred to by position.")
    out = _check(text, store, prompt_store)
    assert out["final_check"]["uncited"] == [5]
    assert out["answer"] == "**Self-attention.**\n" + THREE
