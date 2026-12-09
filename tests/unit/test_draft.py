"""Tests for the cited draft pipeline (Milestone 3).

Done-when: every sentence in a draft carries a passage ID,
and citation validity is 100% (all cited IDs exist in the store).
"""

from __future__ import annotations

import json
import os
import re

import pytest

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import run_pipeline
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import MockModel
from qa_agent.prompts import PromptStore
from qa_agent.servers.scholar import server


@pytest.fixture
def mock_model():
    return MockModel("test-draft")


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test.db"
    s = EvidenceStore(db_path=db)
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


@pytest.fixture
def prompt_store(tmp_path):
    db = tmp_path / "test.db"
    ps = PromptStore(db_path=db)
    yield ps
    ps.close()


@pytest.fixture
def scholar():
    mode = os.getenv("SCHOLAR_TEST_MODE", "replay")
    return ReplayableServer(server, mode=mode)


def test_plan_node_returns_search_terms(mock_model, prompt_store):
    """Plan node should produce a list of search terms."""
    from qa_agent.nodes.plan import plan_node
    state = {"question": "What is the transformer attention mechanism?"}
    result = plan_node(state, mock_model, prompt_store)
    assert "search_terms" in result
    assert isinstance(result["search_terms"], list)
    assert len(result["search_terms"]) >= 1


def test_draft_node_cites_passages(mock_model, prompt_store):
    """Draft node should cite passage IDs in brackets."""
    from qa_agent.nodes.draft import draft_node

    passages = [
        {"id": "abc123", "title": "Test Paper", "text": "Some finding about attention.", "year": 2020},
        {"id": "def456", "title": "Other Paper", "text": "Another finding.", "year": 2021},
    ]
    state = {"question": "What is attention?", "passages": passages}
    result = draft_node(state, mock_model, prompt_store)

    assert "draft" in result
    assert "cited_passage_ids" in result
    # The mock model should produce citations
    assert len(result["cited_passage_ids"]) >= 1


def test_draft_all_sentences_have_citations(mock_model, prompt_store):
    """Every factual sentence in the draft should carry a passage ID citation."""
    from qa_agent.nodes.draft import draft_node

    passages = [
        {"id": "aaa111", "title": "Paper A", "text": "Finding A about transformers.", "year": 2020},
        {"id": "bbb222", "title": "Paper B", "text": "Finding B about attention.", "year": 2021},
        {"id": "ccc333", "title": "Paper C", "text": "Finding C about BERT.", "year": 2019},
    ]
    state = {"question": "How do transformers work?", "passages": passages}
    result = draft_node(state, mock_model, prompt_store)
    draft = result["draft"]

    # Split into sentences
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', draft) if s.strip()]

    # Every sentence should have at least one [id] citation
    for sentence in sentences:
        citations = re.findall(r'\[[a-f0-9]+\]', sentence)
        assert len(citations) >= 1, (
            f"Sentence missing citation: '{sentence}'"
        )


def test_citation_validity_100_percent(mock_model, prompt_store):
    """All cited passage IDs in the draft must exist in the provided passages."""
    from qa_agent.nodes.draft import draft_node

    passages = [
        {"id": "abc123", "title": "Paper A", "text": "Finding about topic A.", "year": 2020},
        {"id": "def456", "title": "Paper B", "text": "Finding about topic B.", "year": 2021},
    ]
    state = {"question": "What about topics?", "passages": passages}
    result = draft_node(state, mock_model, prompt_store)

    passage_ids = {p["id"] for p in passages}
    cited_ids = result["cited_passage_ids"]

    for cid in cited_ids:
        assert cid in passage_ids, (
            f"Draft cites passage '{cid}' which does not exist in the store. "
            f"Available: {passage_ids}"
        )


def test_full_pipeline_with_mock(mock_model, store, index, prompt_store, scholar):
    """Run the full plan->retrieve->draft pipeline with mock model and replay scholar."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
    )

    assert "draft" in result
    assert "passages" in result
    assert "search_terms" in result
    assert len(result["passages"]) >= 1
    assert result["draft"]  # Non-empty draft


def test_pipeline_citation_validity(mock_model, store, index, prompt_store, scholar):
    """In the full pipeline, all cited IDs should exist as stored passages."""
    result = run_pipeline(
        question="transformer attention mechanism neural networks",
        draft_model=mock_model,
        scholar=scholar,
        store=store,
        index=index,
        prompt_store=prompt_store,
    )

    # Get all passage IDs from the store
    run_id = result["run_id"]
    stored_passages = store.get_passages(run_id)
    stored_ids = {p["id"] for p in stored_passages}

    # Check every cited ID exists
    for cid in result.get("cited_passage_ids", []):
        assert cid in stored_ids, (
            f"Draft cites '{cid}' which is not in the store. "
            f"Stored IDs: {stored_ids}"
        )


def test_prompt_store_seed(prompt_store):
    """Prompt store should have all default prompts seeded."""
    names = prompt_store.list_names()
    assert "plan" in names
    assert "draft" in names
    assert "claim_split" in names
    assert "support_check" in names
    assert "relevance" in names
    assert "compose_post" in names


def test_prompt_versioning(prompt_store):
    """Should be able to add and activate new prompt versions."""
    highest = max(v.version for v in prompt_store.get_all_versions("plan"))
    new_ver = prompt_store.add_version("plan", "New plan prompt vN", activate=True)
    assert new_ver == highest + 1

    active = prompt_store.get_active("plan")
    assert active.version == new_ver
    assert "New plan prompt vN" in active.text

    # Activate v1 again
    prompt_store.activate_version("plan", 1)
    active = prompt_store.get_active("plan")
    assert active.version == 1


# ---------------------------------------------------------------------------
# Rewrite feedback (plan, Verification step 8) and passage dict metadata
# ---------------------------------------------------------------------------

from qa_agent.models import BaseModel as _BaseModel


class RecordingDraftModel(_BaseModel):
    """Records the prompt it received and cites the first passage id."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        ids = re.findall(r'\[Passage id=([a-f0-9]+)\]', user)
        return f"Finding [{ids[0]}]." if ids else "No evidence."

    def name(self) -> str:
        return "recording-draft"


_PASSAGES = [
    {"id": "aaa111", "title": "Paper A", "text": "Finding A.", "year": 2020, "tier": 1, "source": "openalex"},
    {"id": "bbb222", "title": "Wiki B", "text": "Finding B.", "year": None, "tier": 0, "source": "wikipedia"},
]


def test_draft_rewrite_includes_feedback_and_increments_count(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    feedback = [
        {"claim": "Attention uses softmax [bbb222].",
         "reason": "cited only Wikipedia; cite a tier-1 passage such as [aaa111]"},
        {"claim": "It has nine heads [aaa111].", "reason": "contradicted by the cited passage"},
    ]
    state = {"question": "How does attention work?", "passages": _PASSAGES,
             "verification_feedback": feedback}
    result = draft_node(state, model, prompt_store)

    assert result["rewrite_count"] == 1
    assert result["draft"] and result["cited_passage_ids"] == ["aaa111"]
    user = model.calls[0][1]
    assert "Your previous draft failed verification. Fix these problems:" in user
    for fb in feedback:
        assert fb["claim"] in user
        assert fb["reason"] in user
    assert "tier-1" in user.lower()


def test_draft_rewrite_count_accumulates(prompt_store):
    from qa_agent.nodes.draft import draft_node

    state = {"question": "q", "passages": _PASSAGES, "rewrite_count": 1,
             "verification_feedback": [{"claim": "c", "reason": "r"}]}
    result = draft_node(state, RecordingDraftModel(), prompt_store)
    assert result["rewrite_count"] == 2


def test_draft_without_feedback_unchanged(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    result = draft_node({"question": "q", "passages": _PASSAGES}, model, prompt_store)
    assert result["rewrite_count"] == 0
    assert "failed verification" not in model.calls[0][1]

    model2 = RecordingDraftModel()
    result2 = draft_node({"question": "q", "passages": _PASSAGES, "rewrite_count": 3,
                          "verification_feedback": []}, model2, prompt_store)
    assert result2["rewrite_count"] == 3
    assert "failed verification" not in model2.calls[0][1]


def test_draft_prompt_marks_passage_tiers(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    draft_node({"question": "q", "passages": _PASSAGES}, model, prompt_store)
    user = model.calls[0][1]
    assert "[Passage id=aaa111]" in user  # header format unchanged for MockModel
    assert "Peer-reviewed" in user and "Background" in user


# --- retrieve passage dicts carry authors, url and venue ---

class StubScholar:
    """Minimal stand-in for ReplayableServer with canned tool results."""

    def __init__(self, results: dict[str, list[dict]]):
        self.results = results

    async def call_tool(self, name: str, arguments: dict):
        if name in self.results:
            return self.results[name]
        raise FileNotFoundError(name)


def test_retrieve_state_dicts_carry_authors_url_venue(store, index):
    from qa_agent.nodes.retrieve import retrieve_node

    scholar = StubScholar({
        "search_papers": [{
            "title": "Attention Is All You Need", "doi": "10.5555/3295222",
            "abstract": "Scaled dot-product attention.", "authors": ["Ashish Vaswani", "Noam Shazeer"],
            "publication_year": 2017, "source": "NeurIPS", "cited_by_count": 100000,
        }],
        "search_semantic_scholar": [{
            "title": "Another paper", "doi": None, "abstract": "More attention.",
            "authors": ["Jane Doe"], "publication_year": 2020, "venue": "Nature", "cited_by_count": 5,
        }],
        "search_wikipedia": [{
            "title": "Attention (machine learning)", "abstract": "Attention is a weighting.",
            "url": "https://en.wikipedia.org/wiki/Attention_(machine_learning)", "source": "wikipedia",
        }],
    })
    run_id = store.create_run("q")
    result = retrieve_node({"question": "attention", "search_terms": ["attention"], "run_id": run_id},
                           scholar, store, index)
    by_source = {p["source"]: p for p in result["passages"]}

    oa = by_source["openalex"]
    assert oa["authors"] == ["Ashish Vaswani", "Noam Shazeer"]
    assert oa["url"] == "https://doi.org/10.5555/3295222"
    assert oa["venue"] == "NeurIPS"

    s2 = by_source["semantic_scholar"]
    assert s2["authors"] == ["Jane Doe"]
    assert s2["venue"] == "Nature"
    assert "url" in s2

    wiki = by_source["wikipedia"]
    assert wiki["authors"] == []
    assert wiki["url"] == "https://en.wikipedia.org/wiki/Attention_(machine_learning)"
    assert wiki["tier"] == 0

    # Stored rows keep authors as JSON; state keeps a list
    stored = {p["source"]: p for p in store.get_passages(run_id)}
    assert json.loads(stored["openalex"]["authors"]) == oa["authors"]
    assert stored["openalex"]["url"] == oa["url"]
    assert json.dumps(result["passages"])  # state dicts are JSON serialisable


def test_retrieve_replay_cassette_passages_carry_metadata(store, index, scholar):
    from qa_agent.nodes.retrieve import retrieve_node

    run_id = store.create_run("q")
    result = retrieve_node(
        {"question": "transformer attention mechanism neural networks",
         "search_terms": ["transformer attention mechanism neural networks"], "run_id": run_id},
        scholar, store, index,
    )
    assert result["passages"]
    for p in result["passages"]:
        assert isinstance(p["authors"], list)
        assert "url" in p and "venue" in p


def test_retrieve_library_passage_has_url_and_empty_authors(store, index):
    from qa_agent.nodes.retrieve import retrieve_node

    store.add_resource("res1", "Deep Learning Book", "https://www.deeplearningbook.org/", "textbook", "ml")
    store.add_chunk("res1", "Attention lets a model focus on parts of the input.", section="Ch 10")
    run_id = store.create_run("q")
    result = retrieve_node({"question": "Attention", "search_terms": ["Attention"], "run_id": run_id},
                           StubScholar({}), store, index)
    lib = [p for p in result["passages"] if p["source"] == "library"]
    assert lib, "library passage expected"
    assert lib[0]["authors"] == []
    assert lib[0]["url"] == "https://www.deeplearningbook.org/"
    assert lib[0]["tier"] == 1


# ---------------------------------------------------------------------------
# Concept outline from the plan node
# ---------------------------------------------------------------------------

_PLAN = {
    "question_type": "mechanism",
    "concepts": [
        {"term": "tokenization", "sub_question": "What is tokenization?"},
        {"term": "transformer", "sub_question": "What is a transformer?"},
        {"term": "attention", "sub_question": "What is attention?"},
        {"term": "how it works", "sub_question": "How does the transformer attention mechanism work?"},
    ],
    "sub_questions": ["What is tokenization?", "What is a transformer?", "What is attention?",
                      "How does the transformer attention mechanism work?"],
    "background_terms": ["tokenization", "transformer"],
    "search_terms": ["transformer attention mechanism"],
}


def test_draft_message_has_outline_in_concept_order_when_plan_present(prompt_store):
    """A v4-shape plan (question last): the question's concept moves first,
    the rest keep their order, and the instruction is answer first (draft
    v5, tests/unit/test_answer_first.py)."""
    from qa_agent.nodes.draft import OUTLINE_INSTRUCTION, draft_node

    model = RecordingDraftModel()
    state = {"question": "How does the transformer attention mechanism work?",
             "passages": _PASSAGES, "plan": _PLAN}
    result = draft_node(state, model, prompt_store)
    assert result["cited_passage_ids"] == ["aaa111"]

    user = model.calls[0][1]
    assert user.startswith("Question: How does the transformer attention mechanism work?\n\n")
    assert "Outline:\n" in user
    lines = [
        "1. how it works: How does the transformer attention mechanism work?",
        "2. tokenization: What is tokenization?",
        "3. transformer: What is a transformer?",
        "4. attention: What is attention?",
    ]
    positions = [user.index(line) for line in lines]
    assert positions == sorted(positions)
    assert OUTLINE_INSTRUCTION in user
    assert "Answer in this order" not in user
    # Outline sits between the question and the passages; passage header unchanged
    assert user.index("Outline:") < user.index("Passages:\n")
    assert user.index(OUTLINE_INSTRUCTION) < user.index("Passages:\n")
    assert "[Passage id=aaa111]" in user and "[Passage id=bbb222]" in user


def test_draft_message_identical_without_plan(prompt_store):
    """Without an outline the message is question, steering line, passages.

    Updated deliberately for the tier steering: one line before the
    passages tells the writer to prefer textbook and peer-reviewed passages.
    """
    from qa_agent.nodes.draft import DRAFT_STEERING_LINE, _format_passages, draft_node

    question = "How does attention work?"
    expected = f"Question: {question}\n\n{DRAFT_STEERING_LINE}\n\nPassages:\n{_format_passages(_PASSAGES)}"

    for state in (
        {"question": question, "passages": _PASSAGES},
        {"question": question, "passages": _PASSAGES, "plan": {}},
        {"question": question, "passages": _PASSAGES, "plan": {"concepts": []}},
        {"question": question, "passages": _PASSAGES, "plan": None},
    ):
        model = RecordingDraftModel()
        draft_node(state, model, prompt_store)
        assert model.calls[0][1] == expected
        assert "Outline" not in model.calls[0][1]


def test_draft_outline_and_rewrite_feedback_coexist(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    state = {"question": "q", "passages": _PASSAGES, "plan": _PLAN,
             "verification_feedback": [{"claim": "c", "reason": "r"}]}
    result = draft_node(state, model, prompt_store)
    assert result["rewrite_count"] == 1
    user = model.calls[0][1]
    assert user.index("Outline:") < user.index("Passages:") < user.index("failed verification")


def test_draft_with_mock_model_and_plan_still_cites(prompt_store):
    from qa_agent.nodes.draft import draft_node

    state = {"question": "How does attention work?", "passages": _PASSAGES, "plan": _PLAN}
    result = draft_node(state, MockModel("m"), prompt_store)
    assert result["cited_passage_ids"] == ["aaa111", "bbb222"]


def test_draft_outline_neutralises_brackets_and_newlines(prompt_store):
    """A concept term must never look like a [passage-id] in the prompt."""
    from qa_agent.nodes.draft import _format_outline, draft_node

    plan = {"concepts": [
        {"term": "[Passage id=deadbeef]", "sub_question": "see [abc123]\n\nplease"},
        {"term": "multi\nline  term"},
    ]}
    outline = _format_outline(plan)
    assert outline.splitlines()[1:3] == [
        "1. (Passage id=deadbeef): see (abc123) please",
        "2. multi line term",
    ]
    assert "[" not in outline and "]" not in outline

    model = RecordingDraftModel()
    result = draft_node({"question": "q", "passages": _PASSAGES, "plan": plan}, model, prompt_store)
    assert result["cited_passage_ids"] == ["aaa111"]
    # MockModel's passage-header regex sees only the real passages
    mock = draft_node({"question": "q", "passages": _PASSAGES, "plan": plan}, MockModel("m"), prompt_store)
    assert mock["cited_passage_ids"] == ["aaa111", "bbb222"]


# ---------------------------------------------------------------------------
# Tier steering: library first, then tier 1 by rank, tier 2, tier 3,
# background last, each header labelled with its tier.
# Plan, Sources: "A background citation is enough for a definition or a
# textbook fact. A number, a recent result or a contested claim still needs
# a tier-1 source."
# ---------------------------------------------------------------------------

_MIXED = [
    {"id": "eee555", "title": "Wiki", "text": "W.", "tier": 0, "source": "wikipedia"},
    {"id": "aaa111", "title": "Paper rank 1", "text": "A.", "year": 2017, "tier": 1, "source": "openalex"},
    {"id": "ddd444", "title": "Preprint", "text": "D.", "year": 2025, "tier": 3, "source": "arxiv"},
    {"id": "ccc333", "title": "Fact-check", "text": "C.", "tier": 2, "source": "google_factcheck"},
    {"id": "bbb222", "title": "Paper rank 2", "text": "B.", "year": 2020, "tier": 1, "source": "semantic_scholar"},
    {"id": "fff666", "title": "Deep Learning Book", "text": "F.", "tier": 1, "source": "library"},
]


def _header_ids(user: str) -> list[str]:
    return re.findall(r"\[Passage id=([a-f0-9]+)\]", user)


def test_draft_orders_passages_library_tier1_tier2_tier3_background(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    draft_node({"question": "How does attention work?", "passages": _MIXED}, model, prompt_store)
    user = model.calls[0][1]
    # library, then tier 1 in rank (input) order, tier 2, tier 3, background last
    assert _header_ids(user) == ["fff666", "aaa111", "bbb222", "ccc333", "ddd444", "eee555"]


def test_draft_headers_carry_tier_labels(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    draft_node({"question": "q", "passages": _MIXED}, model, prompt_store)
    lines = {re.match(r"\[Passage id=([a-f0-9]+)\]", line).group(1): line
             for line in model.calls[0][1].splitlines() if line.startswith("[Passage id=")}
    assert "Textbook" in lines["fff666"]
    assert "Peer-reviewed" in lines["aaa111"] and "Peer-reviewed" in lines["bbb222"]
    assert "Fact-check" in lines["ccc333"]
    assert "Preprint" in lines["ddd444"]
    assert "Background (Wikipedia: cite for definitions only)" in lines["eee555"]
    assert "Paper rank 1 (2017)" in lines["aaa111"]


def test_draft_steering_line_sits_before_the_passages(prompt_store):
    from qa_agent.nodes.draft import DRAFT_STEERING_LINE, draft_node

    assert DRAFT_STEERING_LINE == (
        "Prefer textbook and peer-reviewed passages; cite background passages only for definitions."
    )
    model = RecordingDraftModel()
    draft_node({"question": "q", "passages": _MIXED, "plan": _PLAN}, model, prompt_store)
    user = model.calls[0][1]
    assert user.count(DRAFT_STEERING_LINE) == 1
    assert user.index("Outline:") < user.index(DRAFT_STEERING_LINE) < user.index("Passages:\n")


def test_draft_rewrite_feedback_reflects_the_tier_rule(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    draft_node({"question": "q", "passages": _MIXED,
                "verification_feedback": [{"claim": "c", "reason": "r"}]}, model, prompt_store)
    tail = model.calls[0][1].split("failed verification", 1)[1].lower()
    assert "tier-1" in tail
    assert "number" in tail and "recent result" in tail


def test_mock_model_cites_ids_from_reordered_context(prompt_store):
    """MockModel cites the first three headers: textbook and papers, not Wikipedia."""
    from qa_agent.nodes.draft import draft_node

    result = draft_node({"question": "How does attention work?", "passages": _MIXED},
                        MockModel("m"), prompt_store)
    assert result["cited_passage_ids"] == ["fff666", "aaa111", "bbb222"]
    assert set(result["cited_passage_ids"]) <= {p["id"] for p in _MIXED}


def test_draft_keeps_passages_without_tier(prompt_store):
    from qa_agent.nodes.draft import draft_node

    model = RecordingDraftModel()
    passages = [{"id": "abc123", "title": "No tier", "text": "x"}, *_PASSAGES]
    draft_node({"question": "q", "passages": passages}, model, prompt_store)
    assert sorted(_header_ids(model.calls[0][1])) == sorted(["abc123", "aaa111", "bbb222"])
    assert _header_ids(model.calls[0][1])[-1] == "bbb222"  # background still last


# ---------------------------------------------------------------------------
# Citation extraction: a bracket may list several passage ids
# ---------------------------------------------------------------------------

class _FixedDraftModel(_BaseModel):
    def __init__(self, text: str):
        self.text = text

    def generate(self, system: str, user: str) -> str:
        return self.text

    def name(self) -> str:
        return "fixed-draft"


def test_draft_extracts_every_id_from_multi_id_brackets(prompt_store):
    """Live Gemini drafts cite "[id1, id2, ...]"; every id must reach
    cited_passage_ids so the citation check (plan, Verification step 1)
    sees it. Order of first appearance, no duplicates."""
    from qa_agent.nodes.draft import draft_node

    text = ("Binary search halves the interval [aaa111, bbb222]. "
            "It needs a sorted array [bbb222;ccc333] [aaa111]. See [note].")
    result = draft_node({"question": "q", "passages": _PASSAGES}, _FixedDraftModel(text), prompt_store)
    assert result["cited_passage_ids"] == ["aaa111", "bbb222", "ccc333"]


# --- draft prompt v4: every sentence and list item carries its own [id] ---------


def test_v4_draft_prompt_asks_for_a_citation_on_every_list_item(tmp_path):
    """Live run 2bbce728c664: the draft cited a pseudocode lead-in ("... in
    pseudocode [id]:") but none of its four list items, and wrote one
    definition from memory; the final check removed all five. v4 says that
    every sentence and every list item needs its own citation, that a lead-in's
    citation does not cover its items, and that a label is the concept's name
    only. It keeps every v3 rule and the v3 opening (prompt_name_for reads
    the first 60 characters)."""
    from qa_agent.prompts import DRAFT_PROMPT, DRAFT_PROMPT_V3
    from qa_agent.prompts import DRAFT_PROMPT_V4 as V4

    # Draft v5 (answer first) keeps these v4 rules: tests/unit/test_answer_first.py.
    text = " ".join(V4.split())
    assert V4 != DRAFT_PROMPT_V3
    assert V4[:60] == DRAFT_PROMPT_V3[:60] == DRAFT_PROMPT[:60]
    for phrase in ("every list item", "its own citation",
                   "does not cover the items under it",
                   "is deleted", "concept's name"):
        assert phrase.lower() in text.lower(), phrase
    v3_rules = [line.strip() for line in DRAFT_PROMPT_V3.splitlines() if line.strip().startswith("- ")]
    for rule in v3_rules:
        if "MUST end with a citation" in rule:
            continue  # v4 rewrites this rule
        assert rule in V4, rule

    ps = PromptStore(db_path=tmp_path / "p.db")
    try:
        active = ps.get_active("draft")
        assert active.version == 5 and active.text == DRAFT_PROMPT
        assert ps.get_local("draft", 4).text == V4
        assert ps.get_local("draft", 3).text == DRAFT_PROMPT_V3
    finally:
        ps.close()


def test_v4_draft_prompt_routes_to_the_mock_draft_handler():
    from qa_agent.prompts import DRAFT_PROMPT

    lower = DRAFT_PROMPT.lower()
    assert "research writer" in lower
    for word in ("plan", "search terms", "expert educator", "explain a topic", "guidance",
                 "study plan", "final answer judge", "support judge for all claims",
                 "quiz author", "quiz grader", "roadmap architect"):
        assert word not in lower, word
    user = "Question: q\n\nPassages:\n[Passage id=abc123] T\nSome text.\n"
    assert "[abc123]" in MockModel().generate(DRAFT_PROMPT, user)
