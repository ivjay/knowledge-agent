"""Sentence splitting and coherent pruning (verify/text.py, verify node).

Live check 2026-12-09:
- run f2d3df0e15bf (BM25 vs dense): the splitter cut "... by Stephen E.
  Robertson, Karen Sparck Jones and others [id]." at the initial "E.", the
  final check removed the uncited first half and the answer kept the
  fragment "Robertson, Karen Sparck Jones and others [id]."
- run 6129b16a666f (dropout): pruning removed "**Overfitting.** Overfitting
  is when ..." (bold label and all) and the answer opened with the dangling
  "It is especially common when ...".
- run 8e52278e8e2a (Adam): pruning removed the sentence carrying the
  "**Adam bias correction.**" label, so its section lost its heading, and
  kept "For this reason, AdamD ..." after its reason was removed.

Pruning only removes text: every sentence of a pruned answer is a sentence
of the draft (a kept bold label is the draft's own label), and no
unverified claim stays.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes import verify as verify_mod
from qa_agent.nodes.verify import verify_node
from qa_agent.prompts import PromptStore
from qa_agent.verify.text import (
    cohere_removed,
    join_pieces,
    leading_label,
    opens_with_reference,
    split_sentences,
)
from tests.unit.test_verify import (
    _BS_SENTENCES,
    ScriptedVerifyModel,
    _claim,
    _ensure_delete_claims,
    _prune_setup,
    _seed_run,
)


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


def _sentences(text: str) -> list[str]:
    pieces = split_sentences(text)
    assert "".join(s + sep for s, sep in pieces) == text, "split pieces join back to the text"
    return [s for s, _ in pieces]


# --- split_sentences ------------------------------------------------------------------

BM25_PARAGRAPH = (
    "**TF-IDF and BM25 scoring.** Okapi BM25 is a ranking function that search engines use "
    "to estimate the relevance of documents to a search query [50eb30984ab1]. It comes from "
    "the probabilistic retrieval framework developed in the 1970s and 1980s by Stephen E. "
    "Robertson, Karen Spärck Jones and others [50eb30984ab1]. BM25 has tunable parameters, "
    "k1 and b, which one study set to 1.6 and 0.4 [51f3b610be6f]."
)


def test_live_bm25_initial_does_not_split_a_sentence():
    parts = _sentences(BM25_PARAGRAPH)
    assert len(parts) == 3
    assert parts[1].startswith("It comes from")
    assert parts[1].endswith("Robertson, Karen Spärck Jones and others [50eb30984ab1].")
    assert parts[2].endswith("1.6 and 0.4 [51f3b610be6f].")


@pytest.mark.parametrize("text", [
    "The trilogy was written by J. R. R. Tolkien in the 1950s [aa11].",
    "Pretrained encoders, e.g. BERT and RoBERTa, map text to vectors [aa11].",
    "Some losses are convex, i.e. Every local minimum is global [aa11].",
    "Vaswani et al. (2017) introduced the Transformer [aa11].",
    "Vaswani et al. Showed that attention alone suffices [aa11].",
    "The loss curve in Fig. 3 flattens after 2,000 steps [aa11].",
    "The update in Eq. 2 divides by the RMS of past gradients [aa11].",
    "BM25 vs. Dense retrieval is a common comparison [aa11].",
    "The model has approx. 110 million parameters [aa11].",
    "Earlier work, cf. Robertson and Zaragoza, derives BM25 [aa11].",
    "The U.S. National Library of Medicine runs PubMed [aa11].",
    "The method was proposed by Dr. Hinton and colleagues [aa11].",
    "Results are listed in Table No. 4 of the paper [aa11].",
    "The proof is in Sec. 4 and the data in Ref. 12 [aa11].",
    "Version 3.5 of the library improved recall from 0.71 to 0.78 [aa11].",
    "Inputs x_1, x_2, ... X_n are processed in order [aa11].",
    "The sequence continues… Each element is a token [aa11].",
    "The Ph.D. Thesis of Spärck Jones introduced IDF [aa11].",
])
def test_abbreviations_initials_numbers_and_ellipses_do_not_end_a_sentence(text):
    assert _sentences(text) == [text]


@pytest.mark.parametrize("text,expected", [
    ("BM25 set k1 to 1.6 [aa11]. Dense models learn embeddings [bb22].",
     ["BM25 set k1 to 1.6 [aa11].", "Dense models learn embeddings [bb22]."]),
    ("It was trained on v2.0. The next release added data [aa11].",
     ["It was trained on v2.0.", "The next release added data [aa11]."]),
    ('The authors call it "dropout." Dropout masks units [aa11].',
     ['The authors call it "dropout."', "Dropout masks units [aa11]."]),
    ("Dropout masks units. [aa11] Each unit is dropped with probability p [bb22].",
     ["Dropout masks units. [aa11]", "Each unit is dropped with probability p [bb22]."]),
    ("This was shown by Srivastava et al. [aa11]. Later work extended it [bb22].",
     ["This was shown by Srivastava et al. [aa11].", "Later work extended it [bb22]."]),
    ("Does dropout help? Yes, on small data sets [aa11]. Really!",
     ["Does dropout help?", "Yes, on small data sets [aa11].", "Really!"]),
    ("The answer is no. It depends on the data [aa11].",
     ["The answer is no.", "It depends on the data [aa11]."]),
    ("Each unit is dropped with probability p. During testing all units run [aa11].",
     ["Each unit is dropped with probability p.", "During testing all units run [aa11]."]),
    ("(See the appendix.) The bound holds for all n [aa11].",
     ["(See the appendix.)", "The bound holds for all n [aa11]."]),
])
def test_real_sentence_ends_still_split(text, expected):
    assert _sentences(text) == expected


def test_old_round_trip_cases_still_hold():
    text = "First, e.g. this one [ab12]. Second ends here. [cd34]\n\n- Third point! Fourth?"
    assert _sentences(text) == ["First, e.g. this one [ab12].", "Second ends here. [cd34]",
                                "- Third point!", "Fourth?"]


# --- helpers: labels and referential openers -------------------------------------------

@pytest.mark.parametrize("sentence,label", [
    ("**Overfitting.** Overfitting is when a model fits noise [aa11].", "**Overfitting.** "),
    ("- **Adam bias correction:** Bias correction adjusts m_t [aa11].", "- **Adam bias correction:** "),
    ("__Dense retrieval.__ Dense retrieval uses embeddings [aa11].", "__Dense retrieval.__ "),
    ("**Overfitting.**", ""),
    ("Overfitting is when a model fits noise [aa11].", ""),
    ("**Smoking** causes lung cancer [aa11].", ""),
])
def test_leading_label(sentence, label):
    assert leading_label(sentence) == label


@pytest.mark.parametrize("sentence", [
    "It is especially common when a large network is trained on a small set [aa11].",
    "Its key difference from BM25 is what gets matched [aa11].",
    "This prevents co-adaptation of features [aa11].",
    "These embeddings can be learned from few questions [aa11].",
    "That is, the bias shrinks as t grows [aa11].",
    "Those detectors can be averaged at test time [aa11].",
    "Such units learn features that depend on partners [aa11].",
    "They typically use a dual-encoder architecture [aa11].",
    "Their effects matter most in early steps [aa11].",
    "He later extended the framework [aa11].",
    "She introduced inverse document frequency [aa11].",
    "His model assumes term independence [aa11].",
    "Her weighting scheme is still used [aa11].",
    "Both methods use exponential moving averages [aa11].",
    "Both of them use exponential moving averages [aa11].",
    "The latter is faster at query time [aa11].",
    "The former needs training data [aa11].",
    "Here, v_t is the second-moment estimate [aa11].",
    "For this reason, AdamD keeps only the correction of v_t [aa11].",
    "In this way, each unit learns a useful feature [aa11].",
    "Because of this, the first updates are too large [aa11].",
    "Each of these detectors is averaged at test time [aa11].",
    "- It is also very fast [aa11].",
])
def test_referential_openers(sentence):
    assert opens_with_reference(sentence) is True


@pytest.mark.parametrize("sentence", [
    "Italy funds several retrieval labs [aa11].",
    "Items are ranked by score [aa11].",
    "Thesis work on IDF began in 1972 [aa11].",
    "Theme detection is a separate task [aa11].",
    "Both SGD with momentum and Adam use EMAs [aa11].",
    "Dropout is a regularization technique [aa11].",
    "However, dense retrievers transfer poorly [aa11].",
    "Thus the update has magnitude about eta [aa11].",
    "Hebbian learning is unrelated [aa11].",
    "The core difficulty is generalization [aa11].",
    "**Overfitting.** It is common on small data [aa11].",
])
def test_non_referential_openers(sentence):
    assert opens_with_reference(sentence) is False


# --- cohere_removed / join_pieces --------------------------------------------------------

DROPOUT_DRAFT = (
    "**Overfitting.** Overfitting is when a model works well on its training data but poorly "
    "on held-out test data [aa01]. It is especially common when a large feedforward neural "
    "network is trained on a small training set [aa02]. The core difficulty is building a model "
    "that performs well on the validation set as well as on the learning set [aa03].\n\n"
    "**Dropout training.** Dropout randomly sets the outputs of neurons to zero during "
    "training [aa04]. This prevents co-adaptation of features [aa05]."
)


def _prune_text(text: str, removed_texts: list[str], label_ok=None) -> tuple[str, list[str]]:
    pieces = split_sentences(text)
    removed = {i for i, (s, _) in enumerate(pieces) if any(r in s for r in removed_texts)}
    assert len(removed) == len(removed_texts)
    removed_all, labels = cohere_removed(pieces, removed, label_ok=label_ok)
    assert removed <= removed_all, "coherence only ever removes more"
    gone = [pieces[i][0] for i in sorted(removed_all - removed)]
    return join_pieces(pieces, removed_all, labels), gone


def test_dangling_pronoun_goes_with_its_antecedent_and_the_label_stays():
    text, gone = _prune_text(DROPOUT_DRAFT, ["Overfitting is when"])
    assert text.startswith("**Overfitting.** The core difficulty is building a model")
    assert "It is especially common" not in text
    assert gone == [s for s in _sentences(DROPOUT_DRAFT) if s.startswith("It is especially")]
    assert "**Dropout training.** Dropout randomly" in text


def test_pronoun_after_a_kept_sentence_stays():
    text, gone = _prune_text(DROPOUT_DRAFT, ["The core difficulty"])
    assert gone == []
    assert "It is especially common" in text


def test_pronoun_chain_is_removed_in_turn():
    draft = ("Adam keeps moment estimates [aa01]. They start at zero [aa02]. "
             "This biases them toward zero [aa03]. Adam corrects the bias [aa04].")
    text, gone = _prune_text(draft, ["Adam keeps moment"])
    assert text == "Adam corrects the bias [aa04]."
    assert len(gone) == 2


def test_pronoun_opening_a_paragraph_follows_the_previous_paragraph():
    draft = "BM25 needs no training data [aa01].\n\nIt is also very fast [aa02].\n\nDense models learn [aa03]."
    text, _ = _prune_text(draft, ["BM25 needs"])
    assert text == "Dense models learn [aa03]."


def test_pronoun_that_opened_the_draft_stays():
    draft = "It is a ranking function [aa01]. BM25 is unsupervised [aa02]. Dense models learn [aa03]."
    text, gone = _prune_text(draft, ["BM25 is unsupervised"])
    assert gone == [] and text == "It is a ranking function [aa01]. Dense models learn [aa03]."


def test_pronoun_after_a_heading_is_not_tied_to_the_previous_section():
    draft = "BM25 needs no training data [aa01].\n\n## Dense retrieval\n\nIt learns embeddings [aa02]."
    text, gone = _prune_text(draft, ["BM25 needs"])
    assert gone == []
    assert text == "## Dense retrieval\n\nIt learns embeddings [aa02]."


def test_for_this_reason_goes_with_its_reason():
    draft = ("**Adam bias correction.** Bias correction adjusts m_t and v_t [aa01]. The default "
             "correction can make Adam take larger updates early in training [aa02]. It may also "
             "explain Adam's sensitivity to beta [aa03]. For this reason, AdamD keeps only the "
             "correction of v_t [aa04].")
    text, gone = _prune_text(draft, ["Bias correction adjusts", "It may also"])
    assert text == ("**Adam bias correction.** The default correction can make Adam take larger "
                    "updates early in training [aa02].")
    assert [g[:15] for g in gone] == ["For this reason"]


def test_section_with_empty_body_loses_its_heading():
    draft = ("## Background\n\nBM25 is a bag-of-words model [aa01].\n\n"
             "## Method\n\nDense models learn embeddings [aa02].\n\n"
             "**Evaluation**\n\nRecall at 20 is reported [aa03].")
    text, gone = _prune_text(draft, ["BM25 is a bag", "Recall at 20"])
    assert text == "## Method\n\nDense models learn embeddings [aa02]."
    assert gone == ["## Background", "**Evaluation**"]


def test_parent_heading_stays_while_a_subsection_has_content():
    draft = ("## Retrieval\n\n### Sparse\n\nBM25 counts terms [aa01].\n\n"
             "### Dense\n\nDense models learn embeddings [aa02].")
    text, _ = _prune_text(draft, ["BM25 counts"])
    assert text == "## Retrieval\n\n### Dense\n\nDense models learn embeddings [aa02]."
    text, _ = _prune_text(draft, ["BM25 counts", "Dense models learn"])
    assert text == ""


def test_inline_label_of_a_fully_removed_paragraph_goes():
    text, _ = _prune_text(DROPOUT_DRAFT, ["Dropout randomly sets", "This prevents"])
    assert "Dropout training" not in text
    assert text.endswith("learning set [aa03].")


def test_label_is_not_kept_when_label_ok_refuses_it():
    text, _ = _prune_text(DROPOUT_DRAFT, ["Overfitting is when"], label_ok=lambda label: False)
    assert text.startswith("The core difficulty")


def test_lead_in_whose_list_items_all_went_is_removed():
    draft = ("Dropout has two effects [aa01]:\n- It masks units at random [aa02].\n"
             "- It averages thinned networks [aa03].\n\nDense models learn embeddings [aa04].")
    text, gone = _prune_text(draft, ["masks units", "averages thinned"])
    assert text == "Dense models learn embeddings [aa04]."
    assert gone == ["Dropout has two effects [aa01]:"]


def test_lead_in_with_a_kept_item_stays():
    draft = ("Dropout has two effects [aa01]:\n- Units are masked at random [aa02].\n"
             "- Thinned networks are averaged [aa03].")
    text, gone = _prune_text(draft, ["Units are masked"])
    assert gone == []
    assert text == "Dropout has two effects [aa01]:\n- Thinned networks are averaged [aa03]."


def test_join_pieces_default_is_unchanged_for_the_final_check():
    pieces = split_sentences(DROPOUT_DRAFT)
    assert join_pieces(pieces, {0}).startswith("It is especially common")


# --- the verify node ---------------------------------------------------------------------

UNCITED = object()


def _node_case(store, rows, bad, question="How does dropout reduce overfitting?", rewrite_count=0):
    """rows: list of paragraphs; each paragraph a list of (prefix, sentence,
    claim) where prefix is an inline label or "", sentence the text without
    its citation and claim the claim text (None: no claim for it; UNCITED:
    no claim and no citation). One tier-1 passage per sentence; sentences
    whose index is in ``bad`` get not_found."""
    flat = [item for para in rows for item in para]
    run_id, passages = _seed_run(store, [("openalex", 1, f"P{i}", f"Paper {i}.") for i in range(len(flat))])
    ids = [p["id"] for p in passages]
    paragraphs, claims, k = [], [], 0
    for para in rows:
        out = []
        for prefix, sentence, claim in para:
            if claim is UNCITED:
                out.append(f"{prefix}{sentence}.")
            else:
                out.append(f"{prefix}{sentence} [{ids[k]}].")
            if isinstance(claim, str):
                claims.append(_claim(claim, [ids[k]]))
            k += 1
        paragraphs.append(" ".join(out))
    draft = "\n\n".join(paragraphs)
    model = ScriptedVerifyModel(claims, verdicts={ids[i]: "not_found" for i in bad})
    state = {"question": question, "draft": draft, "cited_passage_ids": ids, "passages": passages,
             "run_id": run_id, "rewrite_count": rewrite_count}
    return state, model, ids


def _only_draft_text(pruned: str, draft: str) -> None:
    """Pruning never adds text: each sentence is the draft's, or a draft
    label followed by a draft sentence."""
    for sentence in _sentences(pruned):
        label = leading_label(sentence)
        assert sentence in draft or (label and label.strip() in draft and sentence[len(label):] in draft), sentence


DROPOUT_ROWS = [
    [("**Overfitting.** ", "Overfitting is when a model works well on its training data but poorly on test data",
      "Overfitting is when a model works well on its training data but poorly on test data."),
     ("", "It is especially common when a large feedforward neural network is trained on a small training set",
      "Overfitting is especially common when a large feedforward neural network is trained on a small training set."),
     ("", "The core difficulty is building a model that performs well on the validation set as well as on the learning set",
      "The core difficulty is building a model that performs well on the validation set as well as on the learning set.")],
    [("**Dropout training.** ", "Dropout randomly sets the outputs of neurons to zero during training",
      "Dropout randomly sets the outputs of neurons to zero during training."),
     ("", "Each unit is dropped with a probability p during the training stage",
      "Each unit is dropped with a probability p during the training stage."),
     ("", "At test time the full network runs deterministically",
      "At test time the full network runs deterministically.")],
]


def test_live_dropout_answer_no_longer_opens_with_a_dangling_pronoun(store, prompt_store):
    _ensure_delete_claims(store)
    state, model, ids = _node_case(store, DROPOUT_ROWS, bad={0})
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["verification_checks"]["pruned"] is True
    draft = result["draft"]
    assert draft.startswith("**Overfitting.** The core difficulty is building a model")
    assert "It is especially common" not in draft
    _only_draft_text(draft, state["draft"])
    # The pronoun sentence's claim went with it; only claims in kept sentences remain.
    kept = [c["claim"] for c in result["claims"]]
    assert len(kept) == 4 and not any("especially common" in c for c in kept)
    assert ids[1] not in result["cited_passage_ids"] and ids[0] not in result["cited_passage_ids"]
    summary = result["verification_summary"]
    assert summary.startswith("Answered with verified claims only; removed 1 unsupported sentence(s): ")
    assert "1 more that depended on" in summary
    assert result["verified_text"] == draft


def test_coherence_removal_still_respects_the_prune_limits(store, prompt_store):
    """4 claims, 1 unsupported and its pronoun follower removed: 2 left, under
    PRUNE_MIN_CLAIMS and under PRUNE_MIN_SHARE, so the rewrite runs."""
    state, model, _, _ = _prune_setup(store, n=4, bad=(0,))
    state["rewrite_count"] = 0
    assert _BS_SENTENCES[1].startswith("It ")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is False
    assert "draft" not in result
    assert result["verification_checks"]["pruned"] is False
    assert result["verification_feedback"]


def test_pronoun_follower_is_pruned_with_its_antecedent(store, prompt_store):
    _ensure_delete_claims(store)
    state, model, ids, sentences = _prune_setup(store, n=5, bad=(0,))
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["draft"] == " ".join(sentences[2:])
    assert result["cited_passage_ids"] == ids[2:]
    assert [c["claim"] for c in result["claims"]] == [s + "." for s in _BS_SENTENCES[2:]]


def test_section_left_without_a_body_loses_its_heading(store, prompt_store):
    rows = [
        [("**Initialization bias.** ", "Adam's moment estimates inherit the bias that EMA estimation carries",
          "Adam's moment estimates inherit the bias that EMA estimation carries.")],
        [("**Adam bias correction.** ", "Bias correction adjusts the EMA estimates m_t and v_t",
          "Bias correction adjusts the EMA estimates m_t and v_t."),
         ("", "The default correction can make Adam take larger-than-requested updates early in training",
          "The default correction can make Adam take larger-than-requested updates early in training."),
         ("", "It may also partly explain Adam's sensitivity to the hyperparameters beta1 and beta2",
          "The default correction may partly explain Adam's sensitivity to the hyperparameters beta1 and beta2."),
         ("", "For this reason, AdamD keeps only the correction of v_t",
          "AdamD keeps only the correction of v_t.")],
        [("**Learning-rate warmup.** ", "Warmup schedules ramp the learning rate up over the first steps",
          "Warmup schedules ramp the learning rate up over the first steps.")],
        [("", "In short, the correction counteracts the bias of the moment estimates in early steps",
          "The correction counteracts the bias of the moment estimates in early steps.")],
    ]
    state, model, ids = _node_case(store, rows, bad={1, 3, 5},
                                   question="What problem does Adam's bias correction solve?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    draft = result["draft"]
    assert draft == (
        f"**Initialization bias.** Adam's moment estimates inherit the bias that EMA estimation carries [{ids[0]}].\n\n"
        f"**Adam bias correction.** The default correction can make Adam take larger-than-requested updates "
        f"early in training [{ids[2]}].\n\n"
        f"In short, the correction counteracts the bias of the moment estimates in early steps [{ids[6]}]."
    )
    assert "Learning-rate warmup" not in draft and "For this reason" not in draft
    assert len(result["claims"]) == 3
    _only_draft_text(draft, state["draft"])


def test_uncited_sentence_holding_no_verified_claim_is_pruned_too(store, prompt_store):
    """Live run f2d3df0e15bf: "The two approaches also tend to complement
    each other." cited nothing and no claim covered it; pruning removes it
    with the unsupported sentences (the final check would have dropped it
    alone, leaving whatever follows it dangling)."""
    rows = [[
        ("", "BM25 scores documents by exact term overlap", "BM25 scores documents by exact term overlap."),
        ("", "The two approaches also tend to complement each other", UNCITED),
        ("", "Dense retrieval matches queries and documents by meaning",
         "Dense retrieval matches queries and documents by meaning."),
        ("", "Hybrid systems combine sparse and dense scores", "Hybrid systems combine sparse and dense scores."),
        ("", "Learned sparse models expand documents with predicted terms",
         "Learned sparse models expand documents with predicted terms."),
    ]]
    state, model, ids = _node_case(store, rows, bad={4}, question="BM25 vs dense retrieval?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert "complement each other" not in result["draft"]
    assert "Learned sparse" not in result["draft"]
    assert len(result["claims"]) == 3


def test_cited_summary_the_splitter_gave_no_claim_stays(store, prompt_store):
    """Live run 1d7e776933b9: a cited "In short, ..." restatement got no
    claim of its own; it is not removed for that alone."""
    rows = [[
        ("", "BM25 scores documents by exact term overlap", "BM25 scores documents by exact term overlap."),
        ("", "Dense retrieval matches queries and documents by meaning",
         "Dense retrieval matches queries and documents by meaning."),
        ("", "Hybrid systems combine sparse and dense scores", "Hybrid systems combine sparse and dense scores."),
        ("", "Learned sparse models expand documents with predicted terms",
         "Learned sparse models expand documents with predicted terms."),
    ], [
        ("", "In short, lexical and semantic matching trade precision for recall", None),
    ]]
    state, model, _ = _node_case(store, rows, bad={3}, question="BM25 vs dense retrieval?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert "Learned sparse" not in result["draft"]
    assert "In short, lexical and semantic matching" in result["draft"]


def test_uncited_heading_line_is_not_taken_for_a_claimless_statement(store, prompt_store):
    rows = [[("", "How the two retrievers are compared in practice", UNCITED)]] + [[
        ("", "BM25 scores documents by exact term overlap", "BM25 scores documents by exact term overlap."),
        ("", "Dense retrieval matches queries and documents by meaning",
         "Dense retrieval matches queries and documents by meaning."),
        ("", "Hybrid systems combine sparse and dense scores", "Hybrid systems combine sparse and dense scores."),
        ("", "Learned sparse models expand documents with predicted terms",
         "Learned sparse models expand documents with predicted terms."),
    ]]
    state, model, _ = _node_case(store, rows, bad={4}, question="BM25 vs dense retrieval?")
    state["draft"] = state["draft"].replace("How the two retrievers are compared in practice.",
                                            "How the two retrievers are compared in practice")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["draft"].startswith("How the two retrievers are compared in practice\n\nBM25 scores")


def test_answer_that_passes_is_not_touched(store, prompt_store):
    rows = [[
        ("", "BM25 scores documents by exact term overlap", "BM25 scores documents by exact term overlap."),
        ("", "Dense retrieval matches queries and documents by meaning",
         "Dense retrieval matches queries and documents by meaning."),
    ]]
    state, model, _ = _node_case(store, rows, bad=set(), question="BM25 vs dense retrieval?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert result["verification_checks"]["pruned"] is False
    assert result["verified_text"] == state["draft"]


def test_label_that_states_an_unsupported_claim_is_not_kept(store, prompt_store):
    rows = [[
        ("**Dropout prevents all overfitting.** ", "Dropout prevents all overfitting in every network",
         "Dropout prevents all overfitting."),
        ("", "Each unit is dropped with a probability p during the training stage",
         "Each unit is dropped with a probability p during the training stage."),
        ("", "At test time the full network runs deterministically",
         "At test time the full network runs deterministically."),
        ("", "Dropout averages an ensemble of thinned networks",
         "Dropout averages an ensemble of thinned networks."),
    ]]
    state, model, _ = _node_case(store, rows, bad={0})
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert "prevents all overfitting" not in result["draft"]
    assert result["draft"].startswith("Each unit is dropped")


def test_live_bm25_sentence_is_pruned_or_kept_whole(store, prompt_store):
    """The Robertson sentence is one sentence: no fragment survives."""
    rows = [[
        ("**TF-IDF and BM25 scoring.** ",
         "Okapi BM25 is a ranking function that search engines use to estimate the relevance of documents",
         "Okapi BM25 is a ranking function that search engines use to estimate the relevance of documents."),
        ("", "It comes from the probabilistic retrieval framework developed in the 1970s and 1980s by "
             "Stephen E. Robertson, Karen Spärck Jones and others",
         "BM25 comes from the probabilistic retrieval framework developed in the 1970s and 1980s by "
         "Stephen E. Robertson, Karen Spärck Jones and others."),
        ("", "BM25 is unsupervised and needs no training data", "BM25 is unsupervised and needs no training data."),
        ("", "BM25 has tunable parameters k1 and b, which one study set to 1.6 and 0.4",
         "BM25 has tunable parameters k1 and b, which one study set to 1.6 and 0.4."),
        ("", "Dense retrievers use neural networks as an alternative to term-frequency methods",
         "Dense retrievers use neural networks as an alternative to term-frequency methods."),
    ]]
    state, model, ids = _node_case(store, rows, bad={2}, question="BM25 vs dense retrieval?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert ("by Stephen E. Robertson, Karen Spärck Jones and others [" + ids[1] + "].") in result["draft"]
    assert not any(s.startswith("Robertson") for s in _sentences(result["draft"]))
    assert len(result["claims"]) == 4


def test_verify_uses_the_text_helpers():
    assert verify_mod._split_sentences is split_sentences


SPANNING_CLAIM = ("When a coordinate's gradient has roughly steady magnitude, the RMS denominator tracks the "
                  "gradient, so the update magnitude is about the learning rate however small the gradient becomes.")
SPANNING_ROWS = [[
    ("", "When a coordinate's gradient has roughly steady magnitude, the RMS denominator tracks the gradient",
     SPANNING_CLAIM),
    ("", "The update then has magnitude about the learning rate, however small the gradient becomes", None),
    ("", "Adam combines momentum with an RMS preconditioner", "Adam combines momentum with an RMS preconditioner."),
    ("", "Adam keeps an EMA of the first and second moments", "Adam keeps an EMA of the first and second moments."),
    ("", "Bias correction divides each EMA by one minus beta to the power t",
     "Bias correction divides each EMA by one minus beta to the power t."),
    ("", "AdamW decouples weight decay from the gradient step", "AdamW decouples weight decay from the gradient step."),
]]


def test_second_half_of_a_kept_claim_stays(store, prompt_store):
    """Live run 8e52278e8e2a: one claim covered "When ... |g_t|." and "The
    update then has magnitude ...", and was placed in the first only. The
    second half is verified by that claim, so it stays."""
    state, model, _ = _node_case(store, SPANNING_ROWS, bad={5}, question="What does Adam's RMS step do?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert "The update then has magnitude" in result["draft"]
    assert "AdamW" not in result["draft"]


def test_second_half_of_an_unverified_claim_goes(store, prompt_store):
    state, model, _ = _node_case(store, SPANNING_ROWS, bad={0}, question="What does Adam's RMS step do?")
    result = verify_node(state, model, store, prompt_store)
    assert result["verification_passed"] is True
    assert "roughly steady" not in result["draft"]
    assert "The update then has magnitude" not in result["draft"]
    assert result["draft"].startswith("Adam combines momentum")
