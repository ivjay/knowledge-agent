"""Tests for the hybrid search index (Chroma + BM25).

Milestone 2 done-when: retrieval recall@10 >= 0.80 on 30 single-paper
questions. Each question has one known relevant paper. Recall@10 means
the relevant paper appears in the top 10 results.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.index import EvidenceIndex, _build_where
from qa_agent.evidence.tiers import (
    TIER_1,
    get_tier,
    is_library_source,
    is_recent_claim_kind,
    passage_label,
    tier_label,
)

# 30 single-paper questions. Each tuple is (query, paper_id, paper_title, paper_text).
# The paper_text is a realistic abstract or description.
SINGLE_PAPER_QUESTIONS = [
    (
        "transformer attention mechanism",
        "p01",
        "Attention Is All You Need",
        "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. The Transformer uses multi-head self-attention to compute representations of its input and output.",
    ),
    (
        "backpropagation algorithm neural networks",
        "p02",
        "Learning representations by back-propagating errors",
        "We describe a new learning procedure, back-propagation, for networks of neurone-like units. The procedure repeatedly adjusts the weights of the connections in the network so as to minimize a measure of the difference between the actual output vector and the desired output vector.",
    ),
    (
        "convolutional neural network image recognition",
        "p03",
        "ImageNet Classification with Deep Convolutional Neural Networks",
        "We trained a large, deep convolutional neural network to classify the 1.2 million images in the ImageNet LSVRC-2010 contest into the 1000 different classes. On the test data, we achieved top-1 and top-5 error rates that are considerably better than the previous state-of-the-art.",
    ),
    (
        "generative adversarial network",
        "p04",
        "Generative Adversarial Nets",
        "We propose a new framework for estimating generative models via an adversarial process, in which we simultaneously train two models: a generative model G that captures the data distribution, and a discriminative model D that estimates the probability that a sample came from the training data.",
    ),
    (
        "recurrent neural network long short term memory",
        "p05",
        "Long Short-Term Memory",
        "Learning to store information over extended time intervals by recurrent backpropagation takes a very long time, mostly because of insufficient, decaying error backflow. We present Long Short-Term Memory, a novel recurrent network architecture with a gradient-based learning algorithm.",
    ),
    (
        "word embeddings distributed representations",
        "p06",
        "Efficient Estimation of Word Representations in Vector Space",
        "We propose two novel model architectures for computing continuous vector representations of words from very large data sets. The quality of these representations is measured in a word similarity task, showing that these vectors provide state-of-the-art performance.",
    ),
    (
        "batch normalization training deep networks",
        "p07",
        "Batch Normalization: Accelerating Deep Network Training",
        "Training Deep Neural Networks is complicated by the fact that the distribution of each layer's inputs changes during training, as the parameters of the previous layers change. We refer to this phenomenon as internal covariate shift and address it by normalizing layer inputs through batch normalization.",
    ),
    (
        "dropout regularization neural networks",
        "p08",
        "Dropout: A Simple Way to Prevent Neural Networks from Overfitting",
        "Deep neural nets with a large number of parameters are very powerful machine learning systems. However, overfitting is a serious problem. We propose dropout, a technique for addressing this problem. The key idea is to randomly drop units along with their connections during training.",
    ),
    (
        "residual learning deep neural networks",
        "p09",
        "Deep Residual Learning for Image Recognition",
        "Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper. We reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions.",
    ),
    (
        "reinforcement learning Atari games deep Q-network",
        "p10",
        "Playing Atari with Deep Reinforcement Learning",
        "We present the first deep learning model to successfully learn control policies directly from high-dimensional sensory input using reinforcement learning. The model is a deep Q-network trained with a variant of Q-learning on raw pixels from Atari 2600 games.",
    ),
    (
        "BERT pre-training language representations",
        "p11",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context.",
    ),
    (
        "variational autoencoder latent representations",
        "p12",
        "Auto-Encoding Variational Bayes",
        "We introduce a stochastic variational inference and learning algorithm that scales to large datasets. We show that a reparameterization of the variational lower bound yields a lower bound estimator that can be optimized using standard stochastic gradient methods.",
    ),
    (
        "graph neural network node classification",
        "p13",
        "Semi-Supervised Classification with Graph Convolutional Networks",
        "We present a scalable approach for semi-supervised learning on graph-structured data based on a variant of convolutional neural networks which operate directly on graphs. We introduce a first-order approximation of spectral graph convolutions for fast and scalable node classification.",
    ),
    (
        "object detection region convolutional neural network",
        "p14",
        "Rich feature hierarchies for accurate object detection",
        "Object detection performance has plateaued in the last few years. We propose a simple and scalable detection algorithm based on applying high-capacity convolutional neural networks to bottom-up region proposals. We call this method R-CNN for Regions with CNN features.",
    ),
    (
        "neural machine translation sequence to sequence",
        "p15",
        "Sequence to Sequence Learning with Neural Networks",
        "Deep Neural Networks are powerful models that have achieved excellent performance on difficult learning tasks. We present a general end-to-end approach to sequence learning using a multilayered Long Short-Term Memory to map the input sequence to a fixed-length vector.",
    ),
    (
        "policy gradient reinforcement learning REINFORCE",
        "p16",
        "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning",
        "This article presents a general class of associative reinforcement learning algorithms for connectionist networks containing stochastic units. These algorithms, called REINFORCE algorithms, are shown to make weight adjustments in a direction that lies along the gradient of expected reinforcement.",
    ),
    (
        "support vector machine kernel classification",
        "p17",
        "A Tutorial on Support Vector Machines for Pattern Recognition",
        "The tutorial starts with an overview of the concepts of VC dimension and structural risk minimization. We then describe linear Support Vector Machines for separable and non-separable data, working through a non-trivial example in detail. We describe a mechanical analogy.",
    ),
    (
        "random forest ensemble learning",
        "p18",
        "Random Forests",
        "Random forests are a combination of tree predictors such that each tree depends on the values of a random vector sampled independently and with the same distribution for all trees in the forest. The generalization error converges to a limit as the number of trees increases.",
    ),
    (
        "Adam optimizer adaptive learning rate",
        "p19",
        "Adam: A Method for Stochastic Optimization",
        "We introduce Adam, an algorithm for first-order gradient-based optimization of stochastic objective functions, based on adaptive estimates of lower-order moments. The method is straightforward to implement, is computationally efficient, has little memory requirements.",
    ),
    (
        "neural style transfer artistic",
        "p20",
        "A Neural Algorithm of Artistic Style",
        "We present an artificial system based on a Deep Neural Network that creates artistic images of high perceptual quality. The system uses neural representations to separate and recombine content and style of arbitrary images, providing a neural algorithm for the creation of artistic images.",
    ),
    (
        "diffusion models denoising image generation",
        "p21",
        "Denoising Diffusion Probabilistic Models",
        "We present high quality image synthesis results using diffusion probabilistic models, a class of latent variable models inspired by considerations from nonequilibrium thermodynamics. We show that diffusion models are capable of generating samples that rival the best existing generation models.",
    ),
    (
        "contrastive learning self-supervised representation",
        "p22",
        "A Simple Framework for Contrastive Learning of Visual Representations",
        "This paper presents SimCLR: a simple framework for contrastive learning of visual representations. We simplify recently proposed contrastive self-supervised learning algorithms without requiring specialized architectures. We show that composition of data augmentations plays a critical role.",
    ),
    (
        "knowledge distillation model compression",
        "p23",
        "Distilling the Knowledge in a Neural Network",
        "A very simple way to improve the performance of almost any machine learning algorithm is to train many different models on the same data and then average their predictions. We show that it is possible to compress the knowledge in an ensemble into a single model through distillation.",
    ),
    (
        "federated learning distributed privacy preserving",
        "p24",
        "Communication-Efficient Learning of Deep Networks from Decentralized Data",
        "We advocate an alternative that leaves the training data distributed on the mobile devices, and learns a shared model by aggregating locally-computed updates. We call this approach Federated Learning. We present a practical method for the federated learning of deep networks.",
    ),
    (
        "neural architecture search automated machine learning",
        "p25",
        "Neural Architecture Search with Reinforcement Learning",
        "Neural networks are powerful and flexible models that work well for many difficult learning tasks in image, speech and natural language understanding. We use a recurrent network to generate the model descriptions of neural networks and train this RNN with reinforcement learning.",
    ),
    (
        "vision transformer image patches",
        "p26",
        "An Image is Worth 16x16 Words: Transformers for Image Recognition",
        "While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. We show that a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks.",
    ),
    (
        "mixture of experts sparse gating",
        "p27",
        "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer",
        "The capacity of a neural network to absorb information is limited by its number of parameters. We describe a Sparsely-Gated Mixture-of-Experts layer, consisting of up to thousands of feed-forward sub-networks with a trainable gating network to select a sparse combination of experts.",
    ),
    (
        "language model scaling laws",
        "p28",
        "Scaling Laws for Neural Language Models",
        "We study empirical scaling laws for language model performance on the cross-entropy loss. The loss scales as a power-law with model size, dataset size, and the amount of compute used for training, with some trends spanning more than seven orders of magnitude.",
    ),
    (
        "reward model alignment human feedback",
        "p29",
        "Training language models to follow instructions with human feedback",
        "Making language models bigger does not inherently make them better at following a user's intent. We show an avenue for aligning language models with user intent through fine-tuning with human feedback. We call the resulting models InstructGPT.",
    ),
    (
        "retrieval augmented generation knowledge grounding",
        "p30",
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "Large pre-trained language models have been shown to store factual knowledge in their parameters. We explore a general-purpose fine-tuning recipe for retrieval-augmented generation, models which combine pre-trained parametric and non-parametric memory for language generation.",
    ),
]


@pytest.fixture
def populated_index(tmp_path):
    """Create an index populated with all 30 papers plus some distractors."""
    idx = EvidenceIndex(persist_dir=tmp_path / "chroma_test")

    # Index the 30 target papers
    passages = []
    for _, pid, title, text in SINGLE_PAPER_QUESTIONS:
        passages.append({
            "id": pid,
            "text": f"{title}. {text}",
            "source": "openalex",
            "tier": 1,
        })

    # Add some distractor passages
    distractors = [
        ("d01", "Introduction to Cooking Italian Cuisine", "This book covers the fundamentals of Italian cooking, including pasta, risotto, and traditional sauces."),
        ("d02", "History of Ancient Roman Architecture", "The Romans developed advanced architectural techniques including the arch, the dome, and concrete construction."),
        ("d03", "Modern Jazz Piano Techniques", "Jazz piano encompasses a wide range of techniques including stride, bebop, and modal playing styles."),
        ("d04", "Garden Design for Small Spaces", "Even small gardens can be productive and beautiful with careful planning of container plants and vertical growing."),
        ("d05", "Introduction to Marine Biology", "Marine biology studies organisms in the ocean, from microscopic plankton to the largest whales."),
    ]
    for did, title, text in distractors:
        passages.append({"id": did, "text": f"{title}. {text}", "source": "wikipedia", "tier": 0})

    idx.add_passages(passages)
    return idx


def test_index_count(populated_index):
    """The index should contain all 35 passages (30 papers + 5 distractors)."""
    assert populated_index.count() == 35


def test_single_paper_retrieval(populated_index):
    """Each query should retrieve its target paper in the top 10."""
    query, expected_id, _, _ = SINGLE_PAPER_QUESTIONS[0]
    results = populated_index.search(query, top_k=10)
    result_ids = [r["id"] for r in results]
    assert expected_id in result_ids, (
        f"Paper {expected_id} not found in top 10 for query '{query}'. "
        f"Got: {result_ids}"
    )


def test_retrieval_recall_at_10(populated_index):
    """Recall@10 across all 30 questions must be >= 0.80.

    This is the M2 done-when metric.
    """
    hits = 0
    misses = []

    for query, expected_id, title, _ in SINGLE_PAPER_QUESTIONS:
        results = populated_index.search(query, top_k=10)
        result_ids = [r["id"] for r in results]
        if expected_id in result_ids:
            hits += 1
        else:
            misses.append(f"  MISS: '{query}' -> expected {expected_id} ({title})")

    recall = hits / len(SINGLE_PAPER_QUESTIONS)
    miss_report = "\n".join(misses) if misses else "none"
    assert recall >= 0.80, (
        f"Recall@10 = {recall:.2f} ({hits}/{len(SINGLE_PAPER_QUESTIONS)}), "
        f"need >= 0.80.\nMisses:\n{miss_report}"
    )


def test_vector_search_returns_results(populated_index):
    """Vector search alone should return results."""
    results = populated_index._vector_search("attention mechanism transformer", top_k=5)
    assert len(results) > 0
    assert all("id" in r for r in results)


def test_bm25_search_returns_results(populated_index):
    """BM25 search alone should return results."""
    results = populated_index._bm25_search("attention mechanism transformer", top_k=5)
    assert len(results) > 0
    assert all("id" in r for r in results)


def test_empty_query_returns_empty(populated_index):
    """An empty query should return an empty list."""
    assert populated_index.search("") == []
    assert populated_index.search("   ") == []


def test_clear_index(tmp_path):
    """Clearing the index should remove all documents."""
    idx = EvidenceIndex(persist_dir=tmp_path / "chroma_clear")
    idx.add_passage("test1", "Some test text about machine learning")
    assert idx.count() == 1
    idx.clear()
    assert idx.count() == 0


# --- per-run metadata and filtering -----------------------------------------

RUN_A = [
    {"id": "a1", "run_id": "run-a", "title": "Attention Is All You Need", "year": 2017,
     "doi": "10.5555/attention", "source": "openalex", "tier": 1,
     "text": "Attention Is All You Need. The Transformer uses multi-head self-attention."},
    {"id": "a2", "run_id": "run-a", "title": "Roman Architecture", "year": 1999, "doi": None,
     "source": "wikipedia", "tier": 0,
     "text": "Roman Architecture. The Romans developed the arch and the dome."},
]
RUN_B = [
    {"id": "b1", "run_id": "run-b", "title": "Attention in Vision Transformers", "year": 2021,
     "doi": "10.5555/vit", "source": "openalex", "tier": 1,
     "text": "Attention in Vision Transformers. Self-attention over image patches."},
    {"id": "b2", "run_id": "run-b", "title": "Jazz Piano", "year": 2005, "doi": None,
     "source": "wikipedia", "tier": 0,
     "text": "Jazz Piano. Stride, bebop and modal playing styles."},
]


@pytest.fixture
def two_run_index(tmp_path):
    idx = EvidenceIndex(persist_dir=tmp_path / "chroma_runs")
    idx.add_passages(RUN_A)
    idx.add_passages(RUN_B)
    return idx


def test_add_passages_stores_run_title_year_doi_metadata(two_run_index):
    got = two_run_index._collection.get(ids=["a1", "a2"], include=["metadatas"])
    metas = dict(zip(got["ids"], got["metadatas"]))
    assert metas["a1"]["run_id"] == "run-a"
    assert metas["a1"]["title"] == "Attention Is All You Need"
    assert metas["a1"]["year"] == 2017
    assert metas["a1"]["doi"] == "10.5555/attention"
    assert metas["a1"]["source"] == "openalex"
    assert metas["a1"]["tier"] == 1
    # None values are dropped (Chroma rejects them) rather than failing the upsert.
    assert "doi" not in metas["a2"]
    assert metas["a2"]["run_id"] == "run-a"


def test_search_results_carry_title_and_year(two_run_index):
    results = two_run_index.search("self-attention transformer", top_k=4)
    top = results[0]
    assert "title" in top and "year" in top and "run_id" in top


def test_search_with_run_id_filters_both_legs(two_run_index):
    query = "self-attention transformer"
    vec = two_run_index._vector_search(query, top_k=10, run_id="run-a")
    assert vec, "vector leg should return the run's documents"
    assert {r["id"] for r in vec} == {"a1", "a2"}

    bm = two_run_index._bm25_search(query, top_k=10, run_id="run-a")
    assert {r["id"] for r in bm} <= {"a1", "a2"}
    assert all(r["run_id"] == "run-a" for r in bm)

    merged = two_run_index.search(query, top_k=10, run_id="run-a")
    assert {r["id"] for r in merged} == {"a1", "a2"}
    assert merged[0]["id"] == "a1"

    other = two_run_index.search(query, top_k=10, run_id="run-b")
    assert {r["id"] for r in other} == {"b1", "b2"}
    assert other[0]["id"] == "b1"


def test_search_without_run_id_spans_all_runs(two_run_index):
    results = two_run_index.search("self-attention transformer", top_k=10)
    assert {r["id"] for r in results} == {"a1", "a2", "b1", "b2"}


def test_search_unknown_run_returns_empty(two_run_index):
    assert two_run_index.search("self-attention transformer", top_k=10, run_id="nope") == []
    assert two_run_index._vector_search("attention", top_k=10, run_id="nope") == []
    assert two_run_index._bm25_search("attention", top_k=10, run_id="nope") == []


def test_bm25_run_filter_ranks_within_run_only(two_run_index):
    """A keyword that only the other run contains must not surface anything."""
    assert two_run_index._bm25_search("bebop", top_k=10, run_id="run-a") == []
    hits = two_run_index._bm25_search("bebop", top_k=10, run_id="run-b")
    assert [r["id"] for r in hits] == ["b2"]


def test_add_passages_without_metadata_still_works(tmp_path):
    """Callers that pass only id and text (older call sites) keep working."""
    idx = EvidenceIndex(persist_dir=tmp_path / "chroma_plain")
    idx.add_passages([{"id": "x1", "text": "plain text about gardens"}])
    assert idx.count() == 1
    assert idx.search("gardens", top_k=1)[0]["id"] == "x1"


# --- metadata filters (library topic/level/type, combined with run_id) ---------------

DL = "Gradient descent updates the parameters along the negative gradient of the loss."
WEB = "Gradient descent is mentioned on this web development page about CSS layout."


@pytest.fixture
def idx(tmp_path):
    index = EvidenceIndex(persist_dir=tmp_path / "chroma")
    index.add_passages([
        {"id": "dl1", "text": DL, "source": "library", "tier": 1, "resource_id": "d2l",
         "topic": "deep_learning", "level": 4, "type": "book", "kind": "textbook"},
        {"id": "dl2", "text": "Backpropagation computes the gradient of the loss for every weight.",
         "source": "library", "tier": 1, "resource_id": "nndl", "topic": "deep_learning", "level": 3, "type": "book"},
        {"id": "web1", "text": WEB, "source": "library", "tier": 1, "resource_id": "mdn",
         "topic": "web_dev", "level": 1, "type": "course"},
        {"id": "run1", "text": "A paper about gradient descent convergence.", "source": "openalex",
         "tier": 1, "run_id": "r1", "title": "Convergence of gradient descent"},
        {"id": "run2", "text": "A paper about gradient boosting trees.", "source": "openalex",
         "tier": 1, "run_id": "r2", "title": "Gradient boosting"},
    ])
    return index


def test_add_passages_stores_library_metadata(idx):
    got = idx._collection.get(ids=["dl1"], include=["metadatas"])
    meta = got["metadatas"][0]
    assert meta["resource_id"] == "d2l" and meta["topic"] == "deep_learning"
    assert meta["level"] == 4 and meta["type"] == "book" and meta["kind"] == "textbook"


def test_search_where_filters_both_legs(idx):
    hits = idx.search("gradient descent", top_k=10, where={"topic": "deep_learning"})
    assert hits and {h["topic"] for h in hits} == {"deep_learning"}
    assert {h["id"] for h in idx._vector_search("gradient descent", where={"topic": "deep_learning"})} == {"dl1", "dl2"}
    assert {h["id"] for h in idx._bm25_search("gradient descent", where={"topic": "deep_learning"})} <= {"dl1", "dl2"}
    assert "web1" not in {h["id"] for h in hits}


def test_search_where_with_two_keys_uses_and(idx):
    hits = idx.search("gradient", top_k=10, where={"topic": "deep_learning", "type": "book"})
    assert {h["id"] for h in hits} == {"dl1", "dl2"}
    hits = idx.search("gradient", top_k=10, where={"topic": "deep_learning", "type": "course"})
    assert hits == []


def test_search_where_list_value_means_in(idx):
    hits = idx.search("gradient", top_k=10, where={"level": [1, 3]})
    assert {h["id"] for h in hits} == {"dl2", "web1"}


def test_search_where_and_run_id_combine(idx):
    hits = idx.search("gradient", top_k=10, run_id="r1", where={"source": "openalex"})
    assert [h["id"] for h in hits] == ["run1"]
    assert idx.search("gradient", top_k=10, run_id="r1", where={"source": "wikipedia"}) == []


def test_search_where_unknown_value_returns_empty(idx):
    assert idx.search("gradient", top_k=10, where={"topic": "robotics"}) == []
    assert idx._bm25_search("gradient", where={"topic": "robotics"}) == []


def test_search_where_rejects_unsupported_value(idx):
    with pytest.raises(ValueError):
        idx.search("gradient", where={"topic": {"nested": 1}})
    with pytest.raises(ValueError):
        idx.search("gradient", where={"level": []})


def test_build_where_shapes():
    assert _build_where(None, None) is None
    assert _build_where("r1", None) == {"run_id": "r1"}
    assert _build_where(None, {"topic": "x"}) == {"topic": "x"}
    assert _build_where("r1", {"level": [1, 2]}) == {"$and": [{"run_id": "r1"}, {"level": {"$in": [1, 2]}}]}
    assert _build_where(None, {"kind": {"$ne": "run"}}) == {"kind": {"$ne": "run"}}
    with pytest.raises(ValueError):
        _build_where(None, {"kind": {"$ne": ["run"]}})
    with pytest.raises(ValueError):
        _build_where(None, {"kind": {"$ne": "run", "$eq": "x"}})


def test_search_where_not_equal_skips_run_copies_and_keeps_chunks_without_kind(tmp_path):
    """Library chunks ingested before "kind" existed carry no kind; every
    run's copy of a library passage carries kind "run". {"$ne": "run"}
    keeps the first and drops the second in both legs, so run copies never
    crowd the library search (or shift its BM25 statistics)."""
    index = EvidenceIndex(persist_dir=tmp_path / "chroma_ne")
    index.add_passages([{"id": "chunk", "text": "Backpropagation computes gradients layer by layer.",
                         "source": "library", "tier": 1, "resource_id": "d2l"}])
    index.add_passages([{"id": f"copy{i}", "text": "Backpropagation computes gradients layer by layer.",
                         "source": "library", "kind": "run", "run_id": f"r{i}"} for i in range(5)])
    where = {"source": "library", "kind": {"$ne": "run"}}
    assert [h["id"] for h in index.search("backpropagation gradients", top_k=10, where=where)] == ["chunk"]
    assert [h["id"] for h in index._bm25_search("backpropagation gradients", where=where)] == ["chunk"]
    assert len(index.search("backpropagation gradients", top_k=10, where={"source": "library"})) == 6


def test_bm25_filtered_leg_fetches_only_filtered_docs_and_caches(idx, monkeypatch):
    calls: list[dict] = []
    real_get = idx._collection.get

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_get(*args, **kwargs)

    monkeypatch.setattr(idx._collection, "get", spy)
    idx._bm25_search("gradient", where={"topic": "deep_learning"})
    assert calls and all("where" in c for c in calls), "never an unfiltered get"
    seen = len(calls)
    idx._bm25_search("gradient", where={"topic": "deep_learning"})
    assert len(calls) == seen, "second identical filter is served from the cache"
    idx.add_passages([{"id": "dl3", "text": "More gradient text.", "source": "library", "tier": 1, "topic": "deep_learning"}])
    idx._bm25_search("gradient", where={"topic": "deep_learning"})
    assert len(calls) > seen, "a write invalidates the cache"


def test_delete_where_removes_a_resource(idx):
    idx.delete_where({"resource_id": "d2l"})
    assert "dl1" not in {h["id"] for h in idx.search("gradient descent", top_k=10)}
    assert idx.count() == 4
    with pytest.raises(ValueError):
        idx.delete_where({})


# --- tiers ----------------------------------------------------------------------------

def test_tier_labels_for_library_sources():
    assert tier_label(1) == "Peer-reviewed"
    assert tier_label(1, source="openalex") == "Peer-reviewed"
    for source in ("library", "open_courses", "free_books"):
        assert tier_label(1, source=source) == "Textbook (tier 1)"
        assert is_library_source(source)
    assert tier_label(0, source="library") == "Background"
    assert passage_label({"tier": 1, "source": "library"}) == "Textbook (tier 1)"
    assert passage_label({"tier": 3, "source": "arxiv"}) == "Preprint"
    assert get_tier("library") == TIER_1


def test_is_recent_claim_kind():
    for kind in ("recent_result", "Recent Result", "recent-result", " RECENT_RESULT "):
        assert is_recent_claim_kind(kind)
    for kind in ("fact", "definition", "number", "opinion", None, ""):
        assert not is_recent_claim_kind(kind)


def test_bm25_ignores_punctuation_in_queries_and_documents(idx):
    """A question ends with "?" and a sentence with ".": the keyword leg must
    still match "convergence?" to "convergence." (tokens are alphanumeric)."""
    hits = idx._bm25_search("What about convergence?", run_id="r1")
    assert [h["id"] for h in hits] == ["run1"]
    hits = idx._bm25_search("trees?", top_k=5, where={"source": "openalex"})
    assert [h["id"] for h in hits] == ["run2"]


# --- per-leg ranks (RAG page "which leg found it") ----------------------------------

def test_rrf_merge_emits_per_leg_ranks_and_scores():
    vector = [{"id": "a", "text": "A", "score": 0.9}, {"id": "b", "text": "B", "score": 0.5}]
    bm25 = [{"id": "b", "text": "B", "score": 7.0}, {"id": "c", "text": "C", "score": 3.0}]
    merged = {r["id"]: r for r in EvidenceIndex._rrf_merge(vector, bm25, top_k=10, k=60)}

    assert merged["a"]["vector_rank"] == 1 and merged["a"]["vector_score"] == 0.9
    assert merged["a"]["bm25_rank"] is None and merged["a"]["bm25_score"] is None
    assert merged["b"]["vector_rank"] == 2 and merged["b"]["bm25_rank"] == 1
    assert merged["b"]["vector_score"] == 0.5 and merged["b"]["bm25_score"] == 7.0
    assert merged["b"]["score"] == 0.5, "score stays the vector score when both legs found it"
    assert merged["c"]["vector_rank"] is None and merged["c"]["bm25_rank"] == 2
    assert merged["b"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    order = [r["id"] for r in EvidenceIndex._rrf_merge(vector, bm25, top_k=10, k=60)]
    assert order[0] == "b"


def test_search_results_carry_per_leg_ranks(idx):
    hits = idx.search("gradient descent", top_k=5)
    assert hits
    for h in hits:
        assert {"vector_rank", "vector_score", "bm25_rank", "bm25_score", "rrf_score"} <= set(h)
        assert h["vector_rank"] is not None or h["bm25_rank"] is not None


def test_search_where_kind_library(tmp_path):
    index = EvidenceIndex(persist_dir=tmp_path / "chroma_kind")
    index.add_passages([
        {"id": "lib1", "text": "Binary search halves a sorted array each step.", "source": "library",
         "kind": "library", "resource_id": "mit6006"},
        {"id": "run1", "text": "Binary search trees store keys in order.", "source": "openalex",
         "kind": "run", "run_id": "r1"},
    ])
    hits = index.search("binary search", top_k=5, where={"kind": "library"})
    assert [h["id"] for h in hits] == ["lib1"]
    assert [h["id"] for h in index.search("binary search", top_k=5, where={"kind": "run"})] == ["run1"]


def test_filtered_vector_search_is_exact_and_ignores_hnsw_state(idx, monkeypatch):
    """A filtered vector search ranks every matching document by exact
    cosine similarity (ties by id) instead of Chroma's approximate HNSW
    query, whose filtered results changed as unrelated passages were added
    (2026-12-06: the same library query returned a different fifth chunk
    after 60 more runs were indexed)."""
    import numpy as np

    from qa_agent.evidence.index import _get_embed_model

    def no_ann(*args, **kwargs):
        raise AssertionError("filtered search must not use the approximate HNSW query")

    monkeypatch.setattr(idx._collection, "query", no_ann)
    where = {"topic": "deep_learning"}
    hits = idx._vector_search("gradient descent", top_k=10, where=where)

    got = idx._collection.get(where=_build_where(None, where), include=["embeddings"])
    matrix = np.asarray(got["embeddings"], dtype=float)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    q = np.asarray(_get_embed_model().encode("gradient descent"), dtype=float)
    sims = matrix @ (q / np.linalg.norm(q))
    expected = sorted(zip(got["ids"], sims), key=lambda t: (-t[1], t[0]))
    assert [h["id"] for h in hits] == [i for i, _ in expected]
    assert [round(h["score"], 6) for h in hits] == [round(float(s), 6) for _, s in expected]
    assert all(h["topic"] == "deep_learning" and h["text"] for h in hits)
    assert idx._vector_search("gradient descent", top_k=1, where=where)[0]["id"] == expected[0][0]
    assert idx._vector_search("gradient", where={"topic": "robotics"}) == []


# --- cross-process lock ---------------------------------------------------------------
# data/chroma was corrupted by several processes using it at once (the console,
# an eval and a script on 2026-12-06). Chroma 1.5 in local mode writes on reads
# too (count, query and get run a log backfill that rewrites the HNSW files and
# chroma.sqlite3), and a long-lived client keeps its own in-memory HNSW state.
# So every Chroma call, the client's opening included, holds a file lock next
# to the index directory, and a process reopens its client when another
# process used the index since its own last call (the owner file says who).

import os as _os
import random as _random
import subprocess as _subprocess
import sys as _sys
import threading as _threading

FAKE_DIM = 16

_FAKE_EMBEDDER = r"""
import random
import numpy as np
from qa_agent.evidence import index as index_mod

class FakeEmbedder:
    def encode(self, texts):
        one = isinstance(texts, str)
        rows = []
        for text in ([texts] if one else texts):
            rng = random.Random((text.split() or [text])[0])  # the first word: the id
            rows.append([rng.uniform(-1, 1) for _ in range(16)])
        return np.asarray(rows[0] if one else rows, dtype=np.float32)

index_mod._embed_model = FakeEmbedder()
"""

# A long-lived writer: opens the index, then on each stdin line R adds N
# passages "<prefix><R>_<i>" in batches of 300 (like a console process that
# stays open while others write) and answers "done".
_WRITER = _FAKE_EMBEDDER + r"""
import sys
path, prefix, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
idx = index_mod.EvidenceIndex(persist_dir=path)
idx.count()
print("ready", flush=True)
for line in sys.stdin:
    rnd = line.strip()
    ids = [f"{prefix}{rnd}_{i}" for i in range(n)]
    for j in range(0, n, 300):
        idx.add_passages([{"id": x, "text": f"{x} zebra{prefix}", "run_id": prefix} for x in ids[j:j + 300]])
    idx.count()
    idx.search(ids[0], top_k=3)
    print("done", flush=True)
"""


class _FakeEmbedder:
    def encode(self, texts):
        import numpy as np

        one = isinstance(texts, str)
        rows = []
        for text in ([texts] if one else texts):
            rng = _random.Random((text.split() or [text])[0])
            rows.append([rng.uniform(-1, 1) for _ in range(FAKE_DIM)])
        return np.asarray(rows[0] if one else rows, dtype=np.float32)


@pytest.fixture
def fake_embedder(monkeypatch):
    from qa_agent.evidence import index as index_mod

    monkeypatch.setattr(index_mod, "_embed_model", _FakeEmbedder())


def _child_env() -> dict:
    return dict(_os.environ, ANONYMIZED_TELEMETRY="False", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1")


def _start_writer(path, prefix: str, n: int) -> _subprocess.Popen:
    return _subprocess.Popen([_sys.executable, "-c", _WRITER, str(path), prefix, str(n)],
                             stdin=_subprocess.PIPE, stdout=_subprocess.PIPE, text=True,
                             env=_child_env())


def _turn(proc: _subprocess.Popen, rnd: int) -> None:
    proc.stdin.write(f"{rnd}\n")
    proc.stdin.flush()
    assert proc.stdout.readline().strip() == "done"


def _stop(proc: _subprocess.Popen) -> int:
    if proc.stdin and not proc.stdin.closed:
        proc.stdin.close()
    try:
        return proc.wait(60)
    except _subprocess.TimeoutExpired:
        proc.kill()
        raise


class _HeldLock:
    """Holds the index lock from another thread (its own lock handle)."""

    def __init__(self, lock_path):
        from filelock import FileLock

        self.lock = FileLock(str(lock_path))
        self.held, self.release = _threading.Event(), _threading.Event()
        self.thread = _threading.Thread(target=self._hold)

    def _hold(self):
        with self.lock:
            self.held.set()
            self.release.wait(20)

    def __enter__(self):
        self.thread.start()
        assert self.held.wait(5)
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.thread.join(10)


def test_lock_and_owner_files_live_next_to_the_index_directory(tmp_path):
    index = EvidenceIndex(persist_dir=tmp_path / "chroma")
    assert index.lock_path == tmp_path / "chroma.lock"
    assert index.owner_path == tmp_path / "chroma.owner"
    assert index.owner_path.read_text(encoding="utf-8").strip()  # opening claims it


def test_opening_the_index_waits_for_the_lock(tmp_path, monkeypatch):
    from qa_agent.evidence.index import IndexLockTimeout

    monkeypatch.setenv("INDEX_LOCK_TIMEOUT", "0.3")
    with _HeldLock(tmp_path / "chroma.lock"):
        with pytest.raises(IndexLockTimeout) as exc:
            EvidenceIndex(persist_dir=tmp_path / "chroma")
        assert "chroma.lock" in str(exc.value) and "0.3" in str(exc.value)
        assert not (tmp_path / "chroma" / "chroma.sqlite3").exists()  # Chroma never opened
    assert EvidenceIndex(persist_dir=tmp_path / "chroma").count() == 0


def test_every_read_and_write_waits_for_the_lock(tmp_path, monkeypatch, fake_embedder):
    """Reads write in Chroma 1.5 (log backfill), so they hold the lock too."""
    from qa_agent.evidence.index import IndexLockTimeout

    index = EvidenceIndex(persist_dir=tmp_path / "chroma")
    index.add_passages([{"id": "a", "text": "alpha text", "run_id": "r1", "topic": "t"}])
    monkeypatch.setenv("INDEX_LOCK_TIMEOUT", "0.3")
    calls = {
        "count": lambda: index.count(),
        "search": lambda: index.search("alpha", top_k=3),
        "search_run": lambda: index.search("alpha", top_k=3, run_id="r1"),
        "search_where": lambda: index.search("alpha", top_k=3, where={"topic": "t"}),
        "get_documents": lambda: index.get_documents(["a"]),
        "add_passage": lambda: index.add_passage("b", "beta text"),
        "add_passages": lambda: index.add_passages([{"id": "c", "text": "gamma text"}]),
        "update_documents": lambda: index.update_documents({"a": "alpha again"}),
        "delete_where": lambda: index.delete_where({"run_id": "r1"}),
        "clear": lambda: index.clear(),
    }
    with _HeldLock(index.lock_path):
        for name, call in calls.items():
            with pytest.raises(IndexLockTimeout, match="chroma.lock"):
                call()
    assert index.count() == 1
    assert [h["id"] for h in index.search("alpha", top_k=3)] == ["a"]


def test_a_held_lock_times_out_with_a_clear_error(tmp_path, monkeypatch):
    from qa_agent.evidence.index import IndexLockTimeout

    monkeypatch.setenv("INDEX_LOCK_TIMEOUT", "0.3")
    index = EvidenceIndex(persist_dir=tmp_path / "chroma")
    with _HeldLock(index.lock_path):
        with pytest.raises(IndexLockTimeout) as exc:
            index.add_passages([{"id": "x", "text": "some text"}])
        message = str(exc.value)
        assert "chroma.lock" in message and "0.3" in message
    assert index.count() == 0
    index.add_passages([{"id": "x", "text": "some text"}])
    assert index.count() == 1


def test_index_calls_are_reentrant_and_shared_within_a_process(tmp_path, fake_embedder):
    """Two EvidenceIndex objects on one directory share this process's client
    (Chroma shares one System per path anyway) and see each other's writes,
    the cached keyword leg included."""
    first = EvidenceIndex(persist_dir=tmp_path / "chroma")
    second = EvidenceIndex(persist_dir=tmp_path / "chroma")
    first.add_passages([{"id": "a", "text": "alpha zebra"}])
    assert [h["id"] for h in second.search("zebra", top_k=3)] == ["a"]
    first.add_passages([{"id": "b", "text": "beta zebra"}])
    assert sorted(h["id"] for h in second.search("zebra", top_k=3)) == ["a", "b"]
    assert second.count() == 2
    second.clear()
    assert first.count() == 0 and first.search("zebra") == []


def test_another_process_using_the_index_makes_this_one_reopen(tmp_path, fake_embedder):
    path = tmp_path / "chroma"
    index = EvidenceIndex(persist_dir=path)
    index.add_passages([{"id": "mine", "text": "local zebra", "run_id": "p"}]
                       + [{"id": f"f{i}", "text": f"f{i} filler words", "run_id": "p"} for i in range(5)])
    assert [h["id"] for h in index._bm25_search("zebra", top_k=5)] == ["mine"]  # keyword leg cached
    opened = index._handle.opens
    my_token = index.owner_path.read_text(encoding="utf-8").strip()

    writer = _start_writer(path, "w", 5)
    try:
        assert writer.stdout.readline().strip() == "ready"
        _turn(writer, 0)
    finally:
        assert _stop(writer) == 0
    assert index.owner_path.read_text(encoding="utf-8").strip() != my_token

    assert index.count() == 11
    assert index._handle.opens == opened + 1  # a fresh client, not the stale one
    hits = {h["id"] for h in index._bm25_search("zebraw", top_k=10)}
    assert hits == {f"w0_{i}" for i in range(5)}  # the cached keyword leg was dropped
    assert index.owner_path.read_text(encoding="utf-8").strip() != my_token  # claimed anew
    index.count()
    assert index._handle.opens == opened + 1  # no reopen while nobody else used it


def test_long_lived_processes_taking_turns_keep_the_index_healthy(tmp_path, fake_embedder):
    """The 2026-12-06 corruption: processes that each keep the index open
    take turns writing. Before every call reopened a client another process
    had made stale, one batch went missing (N=300) or the index could no
    longer be read ("Error loading hnsw index", N=1200)."""
    path, n, rounds = tmp_path / "chroma", 300, 2
    writers = {k: _start_writer(path, k, n) for k in "abc"}
    try:
        for proc in writers.values():
            assert proc.stdout.readline().strip() == "ready"
        for rnd in range(rounds):
            for proc in writers.values():
                _turn(proc, rnd)
    finally:
        codes = [_stop(proc) for proc in writers.values()]
    assert codes == [0, 0, 0]

    check = _FAKE_EMBEDDER + r"""
import sys
idx = index_mod.EvidenceIndex(persist_dir=sys.argv[1])
n, rounds = int(sys.argv[2]), int(sys.argv[3])
missing = []
for p in "abc":
    for r in range(rounds):
        for i in range(0, n, 15):
            pid = f"{p}{r}_{i}"
            hits = idx._vector_search(pid, top_k=1)
            if not hits or hits[0]["id"] != pid:
                missing.append(pid)
print(idx.count(), len(missing), missing[:5])
"""
    out = _subprocess.run([_sys.executable, "-c", check, str(path), str(n), str(rounds)],
                          capture_output=True, text=True, env=_child_env(), timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[:2] == [str(3 * n * rounds), "0"], out.stdout


def test_copy_index_dir_copies_under_the_lock(tmp_path, monkeypatch, fake_embedder):
    """A snapshot copy holds the lock, so no Chroma call changes the files
    half way through the copy."""
    from qa_agent.evidence.index import IndexLockTimeout, copy_index_dir

    index = EvidenceIndex(persist_dir=tmp_path / "chroma")
    index.add_passages([{"id": f"p{i}", "text": f"p{i} text"} for i in range(20)])
    monkeypatch.setenv("INDEX_LOCK_TIMEOUT", "0.3")
    with _HeldLock(index.lock_path):
        with pytest.raises(IndexLockTimeout):
            copy_index_dir(tmp_path / "chroma", tmp_path / "copy" / "chroma")
    assert not (tmp_path / "copy" / "chroma").exists()
    assert copy_index_dir(tmp_path / "chroma", tmp_path / "copy" / "chroma") == tmp_path / "copy" / "chroma"
    copy = EvidenceIndex(persist_dir=tmp_path / "copy" / "chroma")
    assert copy.count() == 20
    assert copy._vector_search("p3", top_k=1)[0]["id"] == "p3"
    assert index.count() == 20


def test_lock_timeout_env(monkeypatch):
    from qa_agent.evidence.index import DEFAULT_LOCK_TIMEOUT, _lock_timeout

    monkeypatch.delenv("INDEX_LOCK_TIMEOUT", raising=False)
    assert _lock_timeout() == DEFAULT_LOCK_TIMEOUT == 120.0
    for raw in ("abc", "-1", "0", "nan"):
        monkeypatch.setenv("INDEX_LOCK_TIMEOUT", raw)
        assert _lock_timeout() == DEFAULT_LOCK_TIMEOUT
    monkeypatch.setenv("INDEX_LOCK_TIMEOUT", "5")
    assert _lock_timeout() == 5.0
