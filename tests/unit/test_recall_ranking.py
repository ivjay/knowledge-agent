"""Retrieval recall@10 and the ranking behind it (live eval 2026-12-07).

Live eval eval-20261207-162801-f52d07 scored retrieval_recall_at_10 = 0.0 on
both questions with a gold paper (q01, q02) although both gold papers were
retrieved and stored:

- q01 "How does the transformer attention mechanism work?": OpenAlex returned
  "Attention Is All You Need" (DOI 10.48550/arxiv.1706.03762, with abstract)
  for the plan's first search term "Attention is all you need transformer
  self-attention", but the hybrid index, ranking against the question alone,
  did not return it in its 15 hits (it is in unranked_ids), so it never
  reached the draft and was not in the runner's top 10.
- q02 "What is the backpropagation algorithm?": Semantic Scholar returned
  "Learning representations by back-propagating errors" (DOI
  10.1038/323533a0) for the term "backpropagation learning representations
  by back-propagating errors", but without an abstract; indexed by title, it
  shares no token with the question ("back-propagating" vs
  "backpropagation"), and the runner's top 10 was half library chunks and
  Wikipedia articles, which can never match a gold paper.

So it is a ranking problem plus a metric that counted non-scholarly slots.
The fixture holds the three runs' plans, retrieve records and stored
passages (text cut to 600 characters). Everything here is offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qa_agent.evals import runner
from qa_agent.evals.runner import normalise_doi, recall_at_10
from qa_agent.nodes import retrieve as retrieve_mod
from qa_agent.nodes.retrieve import (
    MAX_NAMED_PAPERS,
    named_papers,
    order_candidates,
    recall_ranking,
    select_relevant_passages,
)

FIXTURE = Path(__file__).parent / "fixtures" / "live_recall_runs.json"
Q01_GOLD = "aa9b05cd3779"   # Attention Is All You Need (OpenAlex, with abstract)
Q02_GOLD = "44a8890a6069"   # Learning representations by back-propagating errors (S2, no abstract)
Q31_VIT = "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"


@pytest.fixture(scope="module")
def runs() -> dict[str, dict]:
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {r["question_id"]: r for r in doc["runs"]}


def _texts(run: dict) -> list[str]:
    return [run["question"], *run["search_terms"]]


def _by_id(run: dict) -> dict[str, dict]:
    return {p["id"]: p for p in run["passages"]}


def _hits(run: dict) -> list[dict]:
    return [{"id": r["id"], "vector_score": r["vector_score"], "rrf_score": r["rrf_score"]}
            for r in run["ranked"]]


# --- the live failure, reproduced from the snapshot rows ------------------------------

def test_fixture_reproduces_the_live_zero_recall(runs):
    q01, q02 = runs["q01"], runs["q02"]
    assert q01["live_recall_at_10"] == 0.0 and q02["live_recall_at_10"] == 0.0
    # Both gold papers were retrieved and stored ...
    assert _by_id(q01)[Q01_GOLD]["title"] == "Attention Is All You Need"
    assert normalise_doi(_by_id(q02)[Q02_GOLD]["doi"]) == normalise_doi(q02["gold"]["expected_doi"])
    # ... q01's was never among the index's hits, q02's had no abstract.
    assert Q01_GOLD in q01["unranked_ids"]
    assert Q01_GOLD not in {r["id"] for r in q01["ranked"]}
    assert Q02_GOLD in q02["textless_dropped"]
    # The live top 10 of the ranking held library chunks and Wikipedia articles.
    top = [_by_id(q02)[r["id"]]["source"] for r in q02["ranked"][:10]]
    assert {"library", "wikipedia"} & set(top)


# --- named papers: the plan's search terms name the canonical paper -------------------

def test_named_papers_finds_the_paper_a_search_term_names(runs):
    q01 = runs["q01"]
    named = named_papers(q01["passages"], _texts(q01))
    assert [p["id"] for p in named] == [Q01_GOLD]
    # Look-alike titles are not named: neither is the whole title a phrase of a term.
    titles = {p["title"] for p in named}
    assert "Attention is all you need for Videos: Self-attention based Video Summarization using Universal Transformers" not in titles
    assert "Is Attention All You Need?" not in titles


def test_named_papers_include_textless_canonical_papers(runs):
    q02 = runs["q02"]
    named = named_papers(q02["passages"], _texts(q02))
    assert [p["id"] for p in named] == [Q02_GOLD]
    assert not named[0]["text"], "S2 gave no abstract; named_papers does not filter on text"


def test_named_papers_ignores_leading_article_and_keeps_term_order(runs):
    q31 = runs["q31"]
    titles = [p["title"] for p in named_papers(q31["passages"], _texts(q31))]
    assert titles == [Q31_VIT, "A ConvNet for the 2020s"]


def test_named_papers_never_names_library_or_wikipedia_or_short_titles():
    passages = [
        {"id": "w", "source": "wikipedia", "title": "Backpropagation algorithm explained", "text": "x"},
        {"id": "l", "source": "library", "title": "Backpropagation algorithm explained", "text": "x"},
        {"id": "s", "source": "openalex", "title": "Deep learning", "text": "x"},
        {"id": "e", "source": "openalex", "title": "", "text": "x"},
    ]
    assert named_papers(passages, ["backpropagation algorithm explained deep learning"]) == []


def test_named_papers_caps_the_count():
    passages = [{"id": str(i), "source": "openalex", "title": f"Study of topic number {i}", "text": "t"}
                for i in range(MAX_NAMED_PAPERS + 3)]
    term = " ".join(f"study of topic number {i}" for i in range(MAX_NAMED_PAPERS + 3))
    named = named_papers(passages, [term])
    assert len(named) == MAX_NAMED_PAPERS


# --- candidates for the draft ---------------------------------------------------------

def test_order_candidates_puts_a_named_paper_with_text_first(runs):
    q01 = runs["q01"]
    by_id = _by_id(q01)
    ranked = [by_id[r["id"]] for r in q01["ranked"]]
    named = named_papers(q01["passages"], _texts(q01))
    top_k = q01["top_k"]
    out = order_candidates(named, ranked, top_k)
    assert len(out) == top_k
    assert out[0]["id"] == Q01_GOLD
    # The rest keeps the index order, one ranked passage making room.
    assert [p["id"] for p in out[1:]] == [p["id"] for p in ranked[:top_k - 1]]


def test_order_candidates_never_hands_a_textless_named_paper_to_the_draft(runs):
    q02 = runs["q02"]
    by_id = _by_id(q02)
    ranked = [by_id[r["id"]] for r in q02["ranked"]]
    named = named_papers(q02["passages"], _texts(q02))
    out = order_candidates(named, ranked, q02["top_k"])
    assert Q02_GOLD not in [p["id"] for p in out]
    assert [p["id"] for p in out] == [p["id"] for p in ranked[:q02["top_k"]]]


def test_order_candidates_does_not_duplicate_a_named_paper_already_ranked():
    a = {"id": "a", "source": "openalex", "title": "A", "text": "t"}
    b = {"id": "b", "source": "openalex", "title": "B", "text": "t"}
    c = {"id": "c", "source": "openalex", "title": "C", "text": "t"}
    assert [p["id"] for p in order_candidates([c], [a, b, c], 3)] == ["c", "a", "b"]
    assert [p["id"] for p in order_candidates([], [a, b, c], 2)] == ["a", "b"]


def test_relevance_filter_keeps_named_papers(runs):
    """A named paper with a weak vector score is not dropped as weak_match."""
    q01 = runs["q01"]
    by_id = _by_id(q01)
    ranked = [by_id[r["id"]] for r in q01["ranked"][:q01["top_k"] - 1]]
    hits = _hits(q01)[:q01["top_k"] - 1]
    gold = by_id[Q01_GOLD]
    best = max(h["vector_score"] for h in hits)
    passages = [*ranked, gold]
    hits = [*hits, {"id": Q01_GOLD, "vector_score": best * 0.1}]
    kw = dict(plan=q01["plan"], search_terms=q01["search_terms"],
              background_terms=q01["background_terms"])
    _, without = select_relevant_passages(q01["question"], passages, hits, **kw)
    assert Q01_GOLD in [d["id"] for d in without["dropped"]], "the setup must provoke a drop"
    kept, record = select_relevant_passages(q01["question"], passages, hits, keep_ids={Q01_GOLD}, **kw)
    assert Q01_GOLD in [p["id"] for p in kept]
    assert Q01_GOLD not in [d["id"] for d in record["dropped"]]
    assert record["kept_named"] == [Q01_GOLD]


# --- the ranking recall is measured on ------------------------------------------------

def test_recall_ranking_is_scholarly_named_first(runs):
    q02 = runs["q02"]
    by_id = _by_id(q02)
    named = named_papers(q02["passages"], _texts(q02))
    ids = recall_ranking(named, _hits(q02), by_id)
    assert ids[0] == Q02_GOLD
    assert all(by_id[i]["source"] not in {"library", "wikipedia"} for i in ids)
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("qid", ["q01", "q02"])
def test_live_runs_reach_recall_one_on_the_new_ranking(runs, qid):
    run = runs[qid]
    by_id = _by_id(run)
    ids = recall_ranking(named_papers(run["passages"], _texts(run)), _hits(run), by_id)
    question = {"expected_title": run["gold"]["expected_title"], "expected_doi": run["gold"]["expected_doi"]}
    assert recall_at_10(question, [by_id[i] for i in ids]) == 1.0
    # Without the named papers the index ranking alone still misses them.
    assert recall_at_10(question, [by_id[i] for i in recall_ranking([], _hits(run), by_id)]) == 0.0


# --- identifier normalisation ---------------------------------------------------------

def test_recall_matches_arxiv_ids_across_doi_and_url():
    gold = {"expected_title": "Something else", "expected_doi": "10.48550/arXiv.1706.03762"}
    arxiv_url = {"title": "Attention is all you need", "doi": None, "url": "http://arxiv.org/abs/1706.03762v7"}
    assert recall_at_10(gold, [arxiv_url]) == 1.0
    pdf_url = {"title": "x", "doi": None, "url": "https://arxiv.org/pdf/1706.03762v5.pdf"}
    assert recall_at_10(gold, [pdf_url]) == 1.0
    assert recall_at_10(gold, [{"title": "x", "doi": "10.48550/ARXIV.1706.03762"}]) == 1.0
    assert recall_at_10(gold, [{"title": "x", "doi": None, "url": "http://arxiv.org/abs/1706.03763v1"}]) == 0.0
    # An arXiv gold id may also be given directly.
    assert recall_at_10({"expected_arxiv_id": "arXiv:1706.03762"}, [arxiv_url]) == 1.0


def test_recall_normalises_doi_prefixes_and_title_accents():
    assert normalise_doi("https://www.doi.org/10.1038/323533A0") == "10.1038/323533a0"
    assert normalise_doi("doi.org/10.1038/323533a0") == "10.1038/323533a0"
    assert normalise_doi("DOI: 10.1038/323533a0") == "10.1038/323533a0"
    q = {"expected_title": "Régularisation des réseaux"}
    assert recall_at_10(q, [{"title": "Regularisation des reseaux", "doi": None}]) == 1.0
    q2 = {"expected_title": "Learning representations by back-propagating errors"}
    assert recall_at_10(q2, [{"title": "Learning representations by back‐propagating errors."}]) == 1.0


# --- the runner reads the retriever's ranking -----------------------------------------

class _NoIndex:
    def search(self, *a, **k):  # pragma: no cover - must not be called
        raise AssertionError("the runner must use the retriever's recall ranking")


class _Store:
    def __init__(self, passages):
        self.passages = passages

    def get_passages(self, run_id):
        return list(self.passages)


def test_runner_scores_the_retrievers_recall_ranking(runs):
    q01 = runs["q01"]
    by_id = _by_id(q01)
    ids = recall_ranking(named_papers(q01["passages"], _texts(q01)), _hits(q01), by_id)
    state = {"passages": [], "retrieval_stats": {"recall_ranking": ids}}
    ranked = runner._ranked_passages(_NoIndex(), _Store(q01["passages"]), q01["question"], "r1", state)
    assert [p["id"] for p in ranked] == ids
    assert recall_at_10(dict(q01["gold"]), ranked) == 1.0


def test_runner_fallback_skips_library_and_wikipedia(runs):
    """Runs without a recall ranking (older retrieve records) fall back to the
    index, scholarly passages only: a library chunk never takes a slot."""
    q02 = runs["q02"]
    by_id = _by_id(q02)

    class _Index:
        def search(self, question, top_k=10, run_id=None, **kw):
            return [{"id": r["id"]} for r in q02["ranked"]] + [{"id": Q02_GOLD}]

    ranked = runner._ranked_passages(_Index(), _Store(q02["passages"]), q02["question"], "r1",
                                     {"passages": []})
    assert all(p["source"] not in {"library", "wikipedia"} for p in ranked)
    assert Q02_GOLD in [p["id"] for p in ranked[:10]]


# --- end to end through retrieve_node (stub scholar, real local index) -----------------

class _StubScholar:
    def __init__(self, results):
        self.results = results

    async def call_tool(self, name, arguments):
        return self.results.get(name, [])


class _Span:
    def update_current_span(self, **kwargs):
        pass


def _paper(p: dict) -> dict:
    return {"title": p["title"], "abstract": p["text"], "doi": p["doi"], "authors": ["A"],
            "publication_year": p["year"], "cited_by_count": p["cited_by_count"], "url": p["url"]}


def test_retrieve_node_hands_the_named_paper_to_the_draft(runs, tmp_path, monkeypatch):
    from qa_agent.evidence.index import EvidenceIndex
    from qa_agent.evidence.store import EvidenceStore

    monkeypatch.setattr(retrieve_mod, "get_client", lambda: _Span())
    monkeypatch.delenv("RETRIEVE_TOP_K", raising=False)
    monkeypatch.delenv("RETRIEVE_RELEVANCE_FILTER", raising=False)
    q01 = runs["q01"]
    papers = [_paper(p) for p in q01["passages"] if p["source"] == "openalex"]
    store = EvidenceStore(db_path=tmp_path / "r.db")
    try:
        index = EvidenceIndex(persist_dir=tmp_path / "chroma")
        state = {"question": q01["question"], "search_terms": q01["search_terms"],
                 "run_id": store.create_run(q01["question"]),
                 "plan": {**q01["plan"], "background_terms": []}}
        result = retrieve_mod.retrieve_node(state, _StubScholar({"search_papers": papers}), store, index)
    finally:
        store.close()
    titles = [p["title"] for p in result["passages"]]
    assert titles[0] == "Attention Is All You Need"
    stats = result["retrieval_stats"]
    assert [n["title"] for n in stats["named_papers"]] == ["Attention Is All You Need"]
    gold_id = result["passages"][0]["id"]
    assert stats["recall_ranking"][0] == gold_id
    assert any(r["id"] == gold_id and r["kept"] for r in stats["ranked"]) or gold_id in stats["unranked_ids"]



# --- review fixes (2026-12-07) --------------------------------------------------------

class _MixedIndex:
    """A stand-in index that ranks every library and Wikipedia passage above
    the papers (as in replay q29: 7 of 13 hits) and returns top_k hits.
    It declares no ``where`` parameter, so retrieve skips the library leg."""

    def __init__(self):
        self.entries: list[dict] = []
        self.calls: list[int] = []

    def add_passages(self, entries):
        self.entries.extend(entries)

    def search(self, query, top_k=10, run_id=None):
        self.calls.append(top_k)
        rows = [e for e in self.entries if e.get("run_id") == run_id]
        rows.sort(key=lambda e: e.get("source") not in {"library", "wikipedia"})
        n = len(rows)
        return [{**e, "vector_score": 0.9 - i / (2 * n), "rrf_score": 1.0 / (60 + i)}
                for i, e in enumerate(rows[:top_k])]


class _ByQueryScholar:
    """Answers search_papers with the papers and search_wikipedia with one
    article named after the queried background term."""

    def __init__(self, papers):
        self.papers = papers

    async def call_tool(self, name, arguments):
        if name == "search_papers":
            return self.papers
        if name == "search_wikipedia":
            q = arguments["query"]
            return [{"title": q, "abstract": f"{q} is a topic in optimisation.", "url": f"https://w/{q}"}]
        return []


def test_recall_ranking_holds_ten_scholarly_ids_when_wikipedia_ranks_first(tmp_path, monkeypatch):
    """Review finding: recall_ranking came from the draft's top_k search over
    the mixed index, so library and Wikipedia hits used up the budget and
    fewer than 10 scholarly ids were scored although more were stored."""
    from qa_agent.evidence.store import EvidenceStore

    monkeypatch.setattr(retrieve_mod, "get_client", lambda: _Span())
    monkeypatch.setenv("RETRIEVE_TOP_K", "6")
    monkeypatch.setenv("RETRIEVE_RELEVANCE_FILTER", "off")
    papers = [{"title": f"Convergence of stochastic gradient descent variant {i}",
               "abstract": f"We study gradient descent variant {i} and its convergence.",
               "doi": f"10.1/{i}", "authors": ["A"], "publication_year": 2020,
               "cited_by_count": 1, "url": f"https://x/{i}"} for i in range(12)]
    index = _MixedIndex()
    store = EvidenceStore(db_path=tmp_path / "r.db")
    try:
        state = {"question": "How does gradient descent converge?",
                 "search_terms": ["gradient descent convergence"],
                 "run_id": store.create_run("How does gradient descent converge?"),
                 "plan": {"background_terms": ["Gradient descent", "Learning rate", "Convex function"]}}
        result = retrieve_mod.retrieve_node(state, _ByQueryScholar(papers), store, index)
    finally:
        store.close()
    stats = result["retrieval_stats"]
    sources = {p["id"]: p["source"] for p in index.entries}
    assert sum(1 for s in sources.values() if s == "wikipedia") == 3
    ids = stats["recall_ranking"]
    assert all(sources[i] not in {"library", "wikipedia"} for i in ids)
    assert len(ids) == 12, "every stored paper ranks; none loses its slot to Wikipedia"
    # The draft's own search is unchanged (top_k hits: RRF over longer legs
    # is not prefix-stable); a second search covers every stored passage
    # (12 papers and 3 articles) for the recall ranking.
    assert index.calls == [6, 15]
    assert len(result["passages"]) <= 6


def test_named_papers_ignore_generic_titles():
    """Review finding: a 3-word minimum that counted stop words named any
    paper titled with a common phrase from the question."""
    laparoscopy = {"id": "g1", "source": "core", "title": "Advantages and disadvantages",
                   "text": "Laparoscopic surgery reduces recovery time."}
    soa = {"id": "g2", "source": "openalex", "title": "The State of the Art", "text": "x"}
    assert named_papers([laparoscopy], ["What are the advantages and disadvantages of nuclear power?"]) == []
    assert named_papers([soa], ["What is the state of the art in machine translation?"]) == []
    # Distinctive titles, short or long, still count.
    for title in ["Attention Is All You Need", "A ConvNet for the 2020s",
                  "Generative Adversarial Networks", "Learning representations by back-propagating errors"]:
        p = {"id": "c", "source": "openalex", "title": title, "text": "t"}
        assert named_papers([p], [f"about {title} today"]) == [p], title


def test_relevance_filter_judges_named_papers_on_topic():
    """A named paper is spared only the weak_match rule (the index can rank a
    canonical abstract low against the bare question); an off-topic one is
    still dropped, so naming a title never bypasses the topic rules."""
    plan = {"concepts": [{"term": "nuclear power"}]}
    question = "What are the advantages and disadvantages of nuclear power plants?"
    on_topic = [{"id": f"n{i}", "source": "openalex", "title": f"Nuclear power study {i}",
                 "text": "Nuclear power plants generate electricity."} for i in range(4)]
    off = {"id": "off", "source": "core", "title": "Advantages and disadvantages of laparoscopic surgery",
           "text": "Laparoscopic surgery reduces recovery time."}
    weak = {"id": "weak", "source": "openalex", "title": "Nuclear power economics revisited",
            "text": "Nuclear power costs are discussed."}
    passages = [*on_topic, off, weak]
    hits = [{"id": p["id"], "vector_score": 0.6} for p in on_topic] + [
        {"id": "off", "vector_score": 0.05}, {"id": "weak", "vector_score": 0.05}]
    kept, record = select_relevant_passages(question, passages, hits, plan=plan,
                                            keep_ids={"off", "weak"})
    kept_ids = [p["id"] for p in kept]
    assert "weak" in kept_ids, "a named on-topic paper is not dropped for its score"
    assert "off" not in kept_ids
    drop = next(d for d in record["dropped"] if d["id"] == "off")
    assert drop["reason"] == "no_concept_term" and drop["named"] is True
    assert record["kept_named"] == ["weak"]
