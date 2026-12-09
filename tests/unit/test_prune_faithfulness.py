"""Faithfulness of pruning and of the sentence splitter (review of 2026-12-09).

- A removed sentence's bold label may head the kept sentence after it only
  when every word in it is vouched for: by the question, the plan's concept
  names or a kept verified claim. "**Bias correction unnecessary in
  practice.**" sums up a removed, unsupported claim; kept, it read as an
  assertion carrying the next sentence's citation.
- A sentence opening with a connective and a pronoun ("As a result, they
  ...", "However, it ...") points back just as "They ..." does, and "The
  method ..." at the start of a sentence does too.
- A single capital letter before "." ends a sentence after a lower-case
  noun ("matrix K.", "model B.", "vitamin D."): only a name keeps it as an
  initial ("Stephen E. Robertson", "by J. R. R. Tolkien"). Otherwise an
  uncited sentence merged with the cited one after it and the final check's
  citation check never saw it.

Offline: scripted models only.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.final_check import final_check_node
from qa_agent.nodes.verify import _label_reads_as_heading, verify_node
from qa_agent.prompts import PromptStore
from qa_agent.verify.text import content_words, opens_with_reference, split_sentences
from tests.unit.test_final_check import THREE, THREE_CLAIMS, Judge, _state
from tests.unit.test_prune_coherence import DROPOUT_ROWS, _node_case
from tests.unit.test_verify import _ensure_delete_claims


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "t.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "t.db")
    yield ps
    ps.close()


# --- 1. labels of removed sentences ------------------------------------------------

ADAM_Q = "What problem does Adam's bias correction solve?"
ADAM_ROWS = [
    [("", "Adam's bias correction divides each moment estimate by one minus beta to the power t",
      "Adam's bias correction divides each moment estimate by one minus beta to the power t."),
     ("", "The moment estimates start at zero", "Adam's moment estimates start at zero."),
     ("", "Adam keeps running averages of the gradient and its square",
      "Adam keeps running averages of the gradient and its square.")],
    [("**Bias correction unnecessary in practice.** ",
      "Once training passes the warmup steps the corrected and raw estimates differ very little",
      "Once training passes the warmup steps the corrected and raw estimates differ very little."),
     ("", "Adam keeps one learning rate per parameter", "Adam keeps one learning rate per parameter.")],
]


def test_label_summing_up_an_unsupported_claim_goes_with_it(store, prompt_store):
    _ensure_delete_claims(store)
    state, model, ids = _node_case(store, ADAM_ROWS, bad={3}, question=ADAM_Q)
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    draft = result["draft"]
    assert "unnecessary" not in draft
    assert "warmup" not in draft
    assert draft.endswith(f"Adam keeps one learning rate per parameter [{ids[4]}].")


@pytest.mark.parametrize("label, claim, kept", [
    ("**Faster than SGD.** ", "Adam converges faster than SGD when training transformer language models",
     ["Adam keeps running averages of the gradient"]),
    ("**Not needed for large datasets.** ", "Dropout does not help when the training set is very large",
     ["Dropout randomly sets the outputs of neurons to zero during training"]),
    ("**Bias correction unnecessary in practice.** ",
     "Once training passes the warmup steps the corrected and raw estimates differ very little",
     ["Adam's bias correction divides each moment estimate by one minus beta"]),
])
def test_assertive_label_without_vouched_words_is_refused(label, claim, kept):
    vocab = set().union(*(content_words(k) for k in kept))
    assert _label_reads_as_heading(label, [content_words(claim)], vocab) is False


@pytest.mark.parametrize("label, kept, question", [
    ("**Overfitting.** ", ["The core difficulty is building a model that performs well"],
     "How does dropout reduce overfitting?"),
    ("**Adam bias correction.** ", ["The default correction can make Adam take larger updates"],
     ADAM_Q),
    ("**How dropout trains.** ", ["Each unit is dropped with a probability p"], "What is dropout?"),
    ("**Moment estimates.** ", ["Adam's moment estimates start at zero"], ADAM_Q),
])
def test_naming_label_with_vouched_words_is_kept(label, kept, question):
    vocab = content_words(question).union(*(content_words(k) for k in kept))
    assert _label_reads_as_heading(label, [], vocab) is True


def test_negated_label_is_refused_even_with_vouched_words():
    vocab = content_words("Adam bias correction moment estimates")
    assert _label_reads_as_heading("**No bias correction.** ", [], vocab) is False


def test_live_dropout_label_still_stays(store, prompt_store):
    _ensure_delete_claims(store)
    state, model, _ = _node_case(store, DROPOUT_ROWS, bad={0})
    result = verify_node(state, model, store, prompt_store)
    assert result["draft"].startswith("**Overfitting.** The core difficulty is building a model")


def test_plan_concepts_vouch_for_a_label(store, prompt_store):
    """A label naming a plan concept stays even when no kept claim or the
    question uses its words."""
    _ensure_delete_claims(store)
    rows = [
        [("**Co-adaptation.** ", "Units learn to rely on particular other units being present",
          "Units learn to rely on particular other units being present."),
         ("", "Dropout randomly sets the outputs of neurons to zero during training",
          "Dropout randomly sets the outputs of neurons to zero during training.")],
        [("", "Each unit is dropped with a probability p during the training stage",
          "Each unit is dropped with a probability p during the training stage."),
         ("", "At test time the full network runs deterministically",
          "At test time the full network runs deterministically.")],
    ]
    state, model, _ = _node_case(store, rows, bad={0}, question="How does dropout work?")
    state["plan"] = {"concepts": [{"term": "co-adaptation"}, {"term": "dropout"}]}
    result = verify_node(state, model, store, prompt_store)
    assert result["draft"].startswith("**Co-adaptation.** Dropout randomly sets")
    state2, model2, _ = _node_case(store, rows, bad={0}, question="How does dropout work?")
    result2 = verify_node(state2, model2, store, prompt_store)
    assert result2["draft"].startswith("Dropout randomly sets")


# --- 2. connective + pronoun openers -------------------------------------------------

@pytest.mark.parametrize("s", [
    "In practice, this makes each unit learn features useful on their own [aa02].",
    "However, it does not help on large datasets [aa02].",
    "As a result, they are biased toward zero early in training [aa02].",
    "Thus, it needs less tuning [aa02].",
    "Thus it needs less tuning [aa02].",
    "In particular, these estimates are too small [aa02].",
    "Instead, it rescales them [aa02].",
    "Consequently, its updates are too large [aa02].",
    "- Moreover, they share one learning rate [aa02].",
    "The method also works for convolutional layers [aa02].",
    "The approach needs no labels [aa02].",
    "The correction matters most early on [aa02].",
])
def test_connective_and_pronoun_or_definite_method_points_back(s):
    assert opens_with_reference(s) is True


@pytest.mark.parametrize("s", [
    "However, dense retrievers need training data [aa02].",
    "As a result, Adam takes smaller steps [aa02].",
    "In practice, BM25 is hard to beat [aa02].",
    "Thesis work by Robertson introduced it [aa02].",
    "In short, the correction counteracts the bias [aa02].",
    "The default correction can make Adam take larger updates [aa02].",
    "**However, it.** Dropout masks units [aa02].",
])
def test_other_openers_do_not_point_back(s):
    assert opens_with_reference(s) is False


def test_pruned_answer_never_opens_with_an_orphan(store, prompt_store):
    _ensure_delete_claims(store)
    rows = [[
        ("", "Bias correction offsets the zero initialisation of Adam's moment estimates",
         "Bias correction offsets the zero initialisation of Adam's moment estimates."),
        ("", "As a result, they are biased toward zero in the first steps",
         "Without bias correction, Adam's moment estimates are biased toward zero in the first steps."),
        ("", "Adam keeps running averages of the gradient and its square",
         "Adam keeps running averages of the gradient and its square."),
        ("", "Adam keeps one learning rate per parameter", "Adam keeps one learning rate per parameter."),
        ("", "Adam was introduced by Kingma and Ba", "Adam was introduced by Kingma and Ba."),
    ]]
    state, model, _ = _node_case(store, rows, bad={0}, question=ADAM_Q)
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    first = split_sentences(result["draft"])[0][0]
    assert first.startswith("Adam keeps running averages")
    assert not opens_with_reference(first)


# --- 3. the splitter and the final check's citation check ----------------------------

@pytest.mark.parametrize("text, first", [
    ("Attention scores come from the query matrix Q and key matrix K. "
     "The scores are scaled by the square root of the key dimension [aaa111].",
     "Attention scores come from the query matrix Q and key matrix K."),
    ("Many people find this the key idea behind model B. Attention weighs the parts of an input [bbb222].",
     "Many people find this the key idea behind model B."),
    ("Low levels are linked to a lack of vitamin D. Sunlight helps the skin make it [aa11].",
     "Low levels are linked to a lack of vitamin D."),
    ("The vaccine protects against hepatitis B. Three doses are given [aa11].",
     "The vaccine protects against hepatitis B."),
    ("This was first shown by Smith et al. The result held on larger data [aa11].",
     "This was first shown by Smith et al."),
    ("The data came from the U.S. The study ran for two years [aa11].",
     "The data came from the U.S."),
])
def test_uncited_sentence_ending_in_a_capital_or_abbreviation_is_its_own(text, first):
    pieces = split_sentences(text)
    assert len(pieces) == 2
    assert pieces[0][0] == first


@pytest.mark.parametrize("text", [
    "It comes from work in the 1970s by Stephen E. Robertson, Karen Spärck Jones and others [aa11].",
    "The trilogy was written by J. R. R. Tolkien in the 1950s [aa11].",
    "The method was proposed by G. Hinton and colleagues [aa11].",
    "Vaswani et al. Showed that attention alone suffices [aa11].",
    "Pretrained encoders, e.g. The BERT family, map text to vectors [aa11].",
    "The U.S. National Library of Medicine runs PubMed [aa11].",
])
def test_names_and_abbreviations_still_do_not_end_a_sentence(text):
    assert [s for s, _ in split_sentences(text)] == [text]


def test_final_check_catches_an_uncited_sentence_ending_in_a_capital(store, prompt_store):
    text = THREE + " Many people find this the key idea behind model B. Attention weighs the parts of an input [bbb222]."
    out = final_check_node(_state(draft=text, verified_text=text, claims=THREE_CLAIMS),
                           Judge(), store, prompt_store)
    check = out["final_check"]
    assert check["uncited"] == [4]
    assert "Many people find this" not in (out.get("answer") or "")
