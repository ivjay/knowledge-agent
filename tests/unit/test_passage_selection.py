"""Passage selection after ranking (retrieve.select_relevant_passages).

Live run db49621bed0e (2026-12-06), "How does the transformer attention
mechanism work?": a CORE paper, "Enhancing heart disease prediction using a
self-attention-based transformer model", was rank 11 of the 12 passages the
draft saw (vector score 0.368 against a best of 0.626, BM25 rank 12) and the
answer cited it ("The authors of a heart-disease prediction study argue
..."). Its abstract mentions self-attention and transformers, so neither the
embedding score nor a concept-term match sets it apart from relevant papers
(the scaled-dot-product attention paper the answer also cited scored 0.310);
what sets it apart is its subject: the title's task part ("heart disease
prediction") shares no word with the question, the plan or the search terms.

The fixture holds the run's question, plan, search terms and the 14 passages
the hybrid index ranked, with their index scores, as the snapshot recorded
them. Everything here is offline: no model, no index, no network.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from qa_agent.nodes import retrieve as retrieve_mod
from qa_agent.nodes.retrieve import (
    RELEVANCE_FLOOR,
    RELEVANCE_MIN_BEST,
    RELEVANCE_MIN_RATIO,
    select_relevant_passages,
)

FIXTURE = Path(__file__).parent / "fixtures" / "offtopic_transformer_run.json"
HEART = "34809aa1a3b8"
# The passages the live answer cited, apart from the heart-disease paper.
CITED_ON_TOPIC = ["d0b27555c9bc", "7d601b8a88a0", "34097847f928", "09ea65099dd2",
                  "a2964c40cf20", "ea04448ac17d", "fc87a5848cd9", "d24ab02201dd"]


@pytest.fixture
def run() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _split(run: dict, top_k: int | None = None) -> tuple[list[dict], list[dict]]:
    """(passages, hits) for the run's kept top_k, in rank order."""
    top_k = top_k or run["top_k"]
    rows = run["ranked"][:top_k]
    passages = [{k: r[k] for k in ("id", "source", "tier", "title", "text", "doi", "year")} for r in rows]
    hits = [{"id": r["id"], **r["hit"]} for r in rows]
    return passages, hits


def _select(run: dict, passages: list[dict], hits: list[dict], **kw):
    return select_relevant_passages(
        run["question"], passages, hits, plan=kw.pop("plan", run["plan"]),
        search_terms=kw.pop("search_terms", run["search_terms"]),
        background_terms=kw.pop("background_terms", run["background_terms"]), **kw)


def test_fixture_reproduces_the_live_selection(run):
    passages, _ = _split(run)
    assert len(passages) == 12
    assert HEART in [p["id"] for p in passages], "the live run handed the heart paper to the draft"
    assert [r["id"] for r in run["ranked"] if r["kept_live"]] == [p["id"] for p in passages]


def test_off_topic_application_paper_is_filtered(run):
    passages, hits = _split(run)
    kept, record = _select(run, passages, hits)
    kept_ids = [p["id"] for p in kept]

    assert HEART not in kept_ids
    assert [d["id"] for d in record["dropped"]] == [HEART], record["dropped"]
    (drop,) = record["dropped"]
    assert drop["reason"] == "off_topic_subject"
    assert drop["subject"] == "Enhancing heart disease prediction"
    # Every on-topic passage the answer cited still reaches the draft, in rank order.
    assert set(CITED_ON_TOPIC) <= set(kept_ids)
    assert kept_ids == [p["id"] for p in passages if p["id"] != HEART]
    assert record["best_score"] == pytest.approx(0.6263078451156616)
    assert record["floor"] == RELEVANCE_FLOOR
    json.dumps(record)  # JSON-safe for the step record


def test_a_strong_match_is_never_dropped_for_its_title(run):
    """An application-style title alone is not enough: a passage scoring at
    least RELEVANCE_SUBJECT_MAX_RATIO of the best stays."""
    passages, hits = _split(run)
    for h in hits:
        if h["id"] == HEART:
            h["vector_score"] = 0.6
    kept, record = _select(run, passages, hits)
    assert HEART in [p["id"] for p in kept]
    assert record["dropped"] == []


def test_weak_match_is_dropped_relative_to_the_best(run):
    passages, hits = _split(run)
    weak = hits[8]["id"]  # d3c20d43fce1, an on-topic NMT paper
    hits[8]["vector_score"] = RELEVANCE_MIN_RATIO * hits[2]["vector_score"] - 0.01
    kept, record = _select(run, passages, hits)
    assert weak not in [p["id"] for p in kept]
    assert {"id": weak, "reason": "weak_match"}.items() <= next(
        d for d in record["dropped"] if d["id"] == weak).items()


def test_scores_are_not_judged_when_even_the_best_match_is_weak(run):
    """When the best vector score is below RELEVANCE_MIN_BEST (a one-word
    question, stub text) the ratios are noise: no passage is dropped on score
    or title."""
    passages, hits = _split(run)
    for h in hits:
        h["vector_score"] = h["vector_score"] * (RELEVANCE_MIN_BEST - 0.01) / 0.6263078451156616
    hits[8]["vector_score"] = 0.01
    kept, record = _select(run, passages, hits)
    assert kept == passages and record["dropped"] == []


def test_passage_without_a_plan_concept_term_is_dropped(run):
    passages, hits = _split(run)
    passages[8] = {**passages[8], "title": "Crop rotation in the Nile delta",
                   "text": "Farmers rotate wheat and clover every second season."}
    kept, record = _select(run, passages, hits)
    dropped = {d["id"]: d["reason"] for d in record["dropped"]}
    assert dropped[passages[8]["id"]] == "no_concept_term"


def test_floor_keeps_the_best_passages_when_everything_looks_off_topic(run):
    """A plan whose concepts no passage names would drop every passage; the
    RELEVANCE_FLOOR best by score always stay, so the draft has evidence."""
    passages, hits = _split(run)
    plan = {"concepts": [{"term": "photosynthesis", "sub_question": "What is photosynthesis?"}]}
    # No background terms either: a library chunk naming one would be kept.
    kept, record = _select(run, passages, hits, plan=plan, background_terms=[])
    assert len(kept) == RELEVANCE_FLOOR
    by_score = sorted(hits, key=lambda h: -h["vector_score"])[:RELEVANCE_FLOOR]
    assert {p["id"] for p in kept} == {h["id"] for h in by_score}
    # Kept passages keep their rank order.
    order = [p["id"] for p in passages]
    assert [p["id"] for p in kept] == sorted((p["id"] for p in kept), key=order.index)
    assert len(record["dropped"]) == len(passages) - RELEVANCE_FLOOR


def test_floor_covers_short_lists(run):
    passages, hits = _split(run, top_k=RELEVANCE_FLOOR)
    plan = {"concepts": [{"term": "photosynthesis", "sub_question": ""}]}
    kept, record = _select(run, passages, hits, plan=plan)
    assert kept == passages and record["dropped"] == []


def test_without_scores_or_plan_nothing_is_dropped(run):
    """Index hits without a vector score (BM25-only) are never judged on score
    or title, and no plan means no concept-term check."""
    passages, hits = _split(run)
    for h in hits:
        h["vector_score"] = None
    kept, record = _select(run, passages, hits, plan=None)
    assert kept == passages
    assert record["dropped"] == []
    assert record["best_score"] is None


def test_library_and_wikipedia_are_exempt_from_the_title_rule(run):
    passages, hits = _split(run)
    i = next(i for i, p in enumerate(passages) if p["id"] == HEART)
    passages[i] = {**passages[i], "source": "library"}
    kept, _ = _select(run, passages, hits)
    assert HEART in [p["id"] for p in kept]


@pytest.mark.parametrize("title,subject", [
    ("Enhancing heart disease prediction using a self-attention-based transformer model",
     "Enhancing heart disease prediction"),
    ("Using Variational Autoencoders to Generate 4D Synthetic Flight Tracks",
     "Generate 4D Synthetic Flight Tracks"),
    ("A Deep Learning Approach for Prediction of Stock Price Based on LSTM",
     "Prediction of Stock Price"),
    ("One Vector Is All You Need for O(1) Self-Attention: The Ocean State",
     "O(1) Self-Attention: The Ocean State"),
    ("Music genre classification with parallel convolutional neural networks",
     "Music genre classification"),
    ("Attention Is All You Need", None),
    ("On The Alignment Problem In Multi-Head Attention-Based Neural Machine Translation", None),
])
def test_title_subject(title, subject):
    assert retrieve_mod._title_subject(title) == subject


def test_single_word_subjects_are_not_judged(run):
    """"Dynamic Dropout: ... for Neural Network Regularization" names one
    subject word; one word is too little to call a paper off-topic."""
    passages, hits = _split(run)
    i = next(i for i, p in enumerate(passages) if p["id"] == HEART)
    passages[i] = {**passages[i], "title": "Self-attention transformers for regularization"}
    kept, _ = _select(run, passages, hits)
    assert HEART in [p["id"] for p in kept]


def test_filter_can_be_switched_off(run, monkeypatch):
    monkeypatch.setenv("RETRIEVE_RELEVANCE_FILTER", "0")
    passages, hits = _split(run)
    kept, record = _select(run, passages, hits)
    assert kept == passages and record["dropped"] == [] and record["enabled"] is False


def test_inputs_are_not_mutated(run):
    passages, hits = _split(run)
    before = copy.deepcopy((passages, hits))
    _select(run, passages, hits)
    assert (passages, hits) == before


# --- retrieve_node: the filter sits between ranking and the draft ---------------


class _Stub:
    """Scholar stub: OpenAlex returns the given papers, every other tool nothing."""

    def __init__(self, papers: list[dict]):
        self.papers = papers

    async def call_tool(self, name: str, arguments: dict):
        return self.papers if name == "search_papers" else []


class _Span:
    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update_current_span(self, **kwargs) -> None:
        self.updates.append(kwargs)


def test_retrieve_node_keeps_the_off_topic_paper_from_the_draft(run, tmp_path, monkeypatch):
    from qa_agent.evidence.index import EvidenceIndex
    from qa_agent.evidence.store import EvidenceStore
    from qa_agent.nodes.retrieve import retrieve_node

    monkeypatch.setattr("qa_agent.nodes.retrieve.get_client", lambda: _Span())
    # Distinct titles: the store keeps one passage per title.
    wanted = ["d0b27555c9bc", "7d601b8a88a0", "a2964c40cf20", "40ce9811ed3f", "fc87a5848cd9",
              "d3c20d43fce1", "d24ab02201dd", HEART]
    rows = {r["id"]: r for r in run["ranked"]}
    papers = [{"title": rows[i]["title"], "abstract": rows[i]["text"], "doi": None,
               "authors": ["A. Author"], "publication_year": 2020, "source": "Some Journal",
               "cited_by_count": 1} for i in wanted]
    store = EvidenceStore(db_path=tmp_path / "sel.db")
    try:
        index = EvidenceIndex(persist_dir=tmp_path / "chroma_sel")
        state = {"question": run["question"], "search_terms": run["search_terms"],
                 "run_id": store.create_run(run["question"]),
                 "plan": {**run["plan"], "background_terms": []}}
        result = retrieve_node(state, _Stub(papers), store, index)
    finally:
        store.close()

    titles = [p["title"] for p in result["passages"]]
    heart_title = rows[HEART]["title"]
    assert heart_title not in titles
    assert len(titles) == len(wanted) - 1
    stats = result["retrieval_stats"]
    rf = stats["relevance_filter"]
    assert [d["reason"] for d in rf["dropped"]] == ["off_topic_subject"]
    dropped_id = rf["dropped"][0]["id"]
    kept = [r["id"] for r in stats["ranked"] if r["kept"]]
    assert kept == [p["id"] for p in result["passages"]]
    assert dropped_id not in kept and dropped_id in {r["id"] for r in stats["ranked"]}


# --- review fixes ----------------------------------------------------------------


def _synthetic(scores, titles, texts, sources=None):
    passages, hits = [], []
    for i, score in enumerate(scores):
        pid = f"p{i:02d}"
        passages.append({"id": pid, "source": (sources or ["openalex"] * len(scores))[i],
                         "title": titles[i], "text": texts[i]})
        hits.append({"id": pid, "vector_score": score})
    return passages, hits


GD_PLAN = {"concepts": [{"term": "gradient descent", "sub_question": "What is gradient descent?"},
                        {"term": "learning rate", "sub_question": "What is the learning rate?"}]}
GD_TEXT = "Gradient descent minimizes a loss by stepping along the negative gradient."
DERIVATIVE_TEXT = ("In mathematics, the derivative quantifies the sensitivity of change of a "
                   "function's output with respect to its input.")


def test_wikipedia_article_for_a_background_term_is_kept():
    """The planner asked for "Derivative" as background; the article names no
    plan concept, but it is the definition the planner chose."""
    passages, hits = _synthetic(
        [0.7, 0.68, 0.66, 0.65, 0.6, 0.55],
        [f"Gradient descent study {i}" for i in range(5)] + ["Derivative"],
        [GD_TEXT] * 5 + [DERIVATIVE_TEXT], sources=["openalex"] * 5 + ["wikipedia"])
    kept, record = select_relevant_passages(
        "How does gradient descent work?", passages, hits, plan=GD_PLAN,
        search_terms=["gradient descent optimization"],
        background_terms=["Derivative", "Gradient descent"])
    assert record["dropped"] == []
    assert [p["id"] for p in kept] == [p["id"] for p in passages]


def test_a_paper_naming_only_a_background_term_still_needs_a_concept():
    passages, hits = _synthetic(
        [0.7, 0.68, 0.66, 0.65, 0.6, 0.55],
        [f"Gradient descent study {i}" for i in range(5)] + ["Fractional derivative operators"],
        [GD_TEXT] * 5 + ["The fractional derivative generalises the derivative to real orders."])
    _, record = select_relevant_passages(
        "How does gradient descent work?", passages, hits, plan=GD_PLAN,
        background_terms=["Derivative"])
    assert [(d["id"], d["reason"]) for d in record["dropped"]] == [("p05", "no_concept_term")]


def test_nothing_is_judged_when_the_best_score_is_below_the_minimum():
    """Below RELEVANCE_MIN_BEST no rule runs, including no_concept_term."""
    passages, hits = _synthetic(
        [0.25, 0.24, 0.23, 0.22, 0.21, 0.2], ["t"] * 6,
        ["Gradient descent minimizes a loss."] * 5
        + ["Step sizes along slopes shrink as iterates approach a minimum."])
    kept, record = select_relevant_passages(
        "How does gradient descent work?", passages, hits, plan=GD_PLAN)
    assert record["dropped"] == [] and kept == passages


KD_PLAN = {"concepts": [{"term": "knowledge distillation",
                         "sub_question": "What is knowledge distillation?"},
                        {"term": "teacher model", "sub_question": "What is a teacher model?"}]}
KD_TEXT = "Knowledge distillation trains a small student model to match a larger teacher model's outputs."


def test_application_titled_paper_whose_text_explains_the_concept_is_kept():
    """'Y using X' on a 'What is X?' question: the text opens on X itself."""
    passages, hits = _synthetic(
        [0.8, 0.78, 0.77, 0.76, 0.55],
        [f"Knowledge distillation {i}" for i in range(4)]
        + ["Model compression for edge devices using knowledge distillation"],
        [KD_TEXT] * 5)
    kept, record = select_relevant_passages(
        "What is knowledge distillation?", passages, hits, plan=KD_PLAN,
        search_terms=["knowledge distillation teacher student"])
    assert record["dropped"] == []
    assert "p04" in [p["id"] for p in kept]


@pytest.mark.parametrize("text", [
    "Edge devices have little memory, so models must be compressed before deployment. " + KD_TEXT,
    "Knowledge distillation lets edge devices run compact models for sensor monitoring.",
])
def test_application_paper_about_its_own_subject_is_still_dropped(text):
    """The text opens on the application (or names it with the concept)."""
    passages, hits = _synthetic(
        [0.8, 0.78, 0.77, 0.76, 0.55],
        [f"Knowledge distillation {i}" for i in range(4)]
        + ["Model compression for edge devices using knowledge distillation"],
        [KD_TEXT] * 4 + [text])
    _, record = select_relevant_passages(
        "What is knowledge distillation?", passages, hits, plan=KD_PLAN,
        search_terms=["knowledge distillation teacher student"])
    assert [(d["id"], d["reason"]) for d in record["dropped"]] == [("p04", "off_topic_subject")]
