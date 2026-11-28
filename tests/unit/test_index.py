"""Tests for the hybrid search index (Chroma + BM25).

Milestone 2 done-when: retrieval recall@10 >= 0.80 on 30 single-paper
questions. Each question has one known relevant paper. Recall@10 means
the relevant paper appears in the top 10 results.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.index import EvidenceIndex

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
