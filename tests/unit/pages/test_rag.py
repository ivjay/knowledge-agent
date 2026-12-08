"""RAG page: the retrieval stage of ONE run, from its persisted record.

Offline: the page reads the recorded replay run (MockModel + cassettes) in
a private database copy; every number asserted here is recomputed from that
run's retrieve step and passages rows.
"""

from __future__ import annotations

import html as html_lib
import re

import pytest

from qa_agent.console._pages import rag
from qa_agent.evidence.runview import load_run

pytestmark = pytest.mark.unit

RANKED_COLUMNS = {"rank", "title", "source", "tier", "year", "vector_rank", "vector_score",
                  "bm25_rank", "bm25_score", "rrf_score", "kept", "cited", "supports"}
_CARD = re.compile(r'class="pi-passage( used)?"')


def _html(at) -> str:
    return "\n".join(str(h.value) for h in at.html)


def _captions(at) -> str:
    return "\n".join(str(c.value) for c in at.caption)


def _open(page_script, run_id):
    at = page_script("rag", run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _panel(at, name):
    at.segmented_control(key=rag.PANEL_KEY).set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_ranked_table_is_the_runs_retrieval_record(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    at = _open(page_script, run_id)

    assert len(at.dataframe) == 1  # Ranking is the default panel and the only one rendered
    df = at.dataframe[0].value
    assert RANKED_COLUMNS <= set(df.columns)
    assert list(df.columns)[:5] == ["title", "kept", "cited", "supports", "rrf_score"]
    ranked = [p for p in view.passages if p.rank is not None]
    assert list(df["id"])[: len(ranked)] == [p.id for p in ranked]
    assert list(df["rank"])[: len(ranked)] == [p.rank for p in ranked]
    assert list(df["kept"])[: len(ranked)] == ["✓" if p.kept else "—" for p in ranked]
    assert list(df["cited"])[: len(ranked)] == ["✓" if p.cited else "—" for p in ranked]
    # Textless passages are never in the ranked table; Transform owns their list.
    textless = [p for p in view.passages if p.textless]
    assert textless and not set(df["id"]) & {p.id for p in textless}
    assert html_lib.escape(textless[0].title) not in _html(at)
    link = next(p for p in at.page_link if "textless" in p.proto.label)
    assert link.proto.label == f"{len(textless)} textless record{'s' if len(textless) != 1 else ''} (see Transform)"
    assert link.proto.query_string == f"run={run_id}"


def test_detail_pane_opens_the_top_passage_by_default(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    at = _open(page_script, run_id)
    top = next(p for p in view.passages if not p.textless)
    page = _html(at)
    assert len(_CARD.findall(page)) == 1  # one detail pane, never a card stack
    assert html_lib.escape(top.id[:12]) in page
    assert "Top passage shown" in _captions(at)


def test_funnel_and_tool_error_alert_are_counts_on_this_run(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    retrieval = view.retrieval
    at = _open(page_script, run_id)
    page = _html(at)

    calls = retrieval["tool_calls"]
    errors = len(retrieval["tool_errors"])
    assert calls and errors
    alert = next(e for e in at.error if "tool calls failed" in e.proto.title)
    assert alert.proto.title == f"{errors} of {calls} tool calls failed"
    assert "Semantic Scholar" in alert.proto.body
    # Six funnel tiles, no tool-call tile beside them.
    readouts = next(h.value for h in at.html if "pi-readouts" in h.value)
    assert readouts.count('class="pi-label"') == 6
    for label in ("Retrieved", "With text", "Ranked", "Kept", "Cited", "Supporting"):
        assert label in readouts
    assert "Tool-call success" not in page
    # Retrieved is the passages rows of the run, never top_k.
    assert f">{retrieval['retrieved_count']}<" in readouts
    # The global figures the page used to show are gone.
    assert "Index size" not in page and "Avg RRF" not in page and "Tier coverage" not in page
    # Search terms of the run appear as chips.
    for term in retrieval["search_terms"]:
        assert term in page


def test_only_the_chosen_panel_renders(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)

    _panel(at, "Sources")
    assert not any("rrf_score" in d.value.columns for d in at.dataframe)
    assert at.get("arrow_vega_lite_chart") or at.get("vega_lite_chart")
    assert not any(_CARD.search(h.value) for h in at.html)

    _panel(at, "Tool errors")
    frame = next(d.value for d in at.dataframe if "Error" in d.value.columns)
    assert list(frame.columns)[0] == "Source"
    assert "Semantic Scholar" in set(frame["Source"])
    # The count lives in the alert only.
    assert "tool calls failed" not in _captions(at)


def test_rerank_form_reranks_into_an_experiment_table(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    at = _open(page_script, run_id)
    _panel(at, "Re-rank")
    assert not any("change" in d.value.columns for d in at.dataframe)

    # Moving a slider alone runs nothing: the form waits for its submit.
    at.slider(key=f"rag_topk_{run_id}").set_value(2)
    at.button(key=f"rag_rerank_go_{run_id}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    experiment = next(d.value for d in at.dataframe if "change" in d.value.columns)
    assert len(experiment) == 2
    leaving = set(view.kept_ids) - set(experiment["id"])
    assert len(leaving) == len(view.kept_ids) - 2
    assert f"{len(leaving)} leave the kept set" in _captions(at)


def test_no_ask_box_on_rag(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    keys = {t.key for t in at.text_input}
    assert "rag_question" not in keys
    assert not any(b.key == "rag_ask" for b in at.button)


def test_library_scope_shows_no_run_metrics(recorded_run, page_script):
    _, index, _, run_id = recorded_run
    index.add_passages([{
        "id": "lib-binsearch-1", "source": "library", "kind": "library", "tier": 1,
        "text": "Binary search halves a sorted interval at every step until the key is found.",
        "title": "MIT 6.006 Introduction to Algorithms", "resource_name": "MIT 6.006 Introduction to Algorithms",
        "section": "lecture 1", "licence": "CC BY-NC-SA 4.0", "url": "https://ocw.mit.edu/6-006/",
    }])
    at = _open(page_script, run_id)
    at.segmented_control(key="rag_scope").set_value("Library").run()
    at.text_input(key="rag_library_query").input("binary search sorted interval").run()
    assert not at.exception, [e.value for e in at.exception]

    page = _html(at)
    assert "Searches the standing library, not this run" in _captions(at)
    assert "MIT 6.006 Introduction to Algorithms" in page
    assert "CC BY-NC-SA 4.0" in page
    assert "pi-readouts" not in page
    assert not at.metric
    assert not any("vector_rank" in d.value.columns for d in at.dataframe)


def test_all_runs_scope_links_each_hit_to_its_run(recorded_run, page_script):
    _, _, _, run_id = recorded_run
    at = _open(page_script, run_id)
    at.segmented_control(key="rag_scope").set_value("All runs").run()
    at.text_input(key="rag_all_query").input("backpropagation gradient descent").run()
    assert not at.exception, [e.value for e in at.exception]

    assert "Every run's passages" in _captions(at)
    links = [p for p in at.page_link if p.proto.query_string == f"run={run_id}"]
    assert links


def test_legacy_run_has_no_retrieval_record(recorded_run, page_script):
    seed = recorded_run.seed
    legacy = seed["legacy_run_ids"][0]  # the retired post pipeline recorded no retrieve step
    at = _open(page_script, legacy)
    page = _html(at)
    assert "No retrieval record" in page
    assert "tool calls failed" not in "\n".join(e.proto.title for e in at.error)


def test_tool_errors_group_by_kind_and_source():
    errors = [
        {"tool": "search_semantic_scholar", "error": "TimeoutError: no reply within 10 s"},
        {"tool": "search_europe_pmc", "error": "TimeoutError: no reply within 10 s"},
        {"tool": "search_europe_pmc", "error": "TimeoutError: no reply within 10 s"},
        {"tool": "search_core", "error": "HTTPError: 503"},
    ]
    assert rag._error_breakdown(errors) == (
        "TimeoutError (10 s) · Europe PMC 2, Semantic Scholar 1; HTTPError · CORE 1")


def test_which_leg_is_one_sentence():
    both = {"ranked": [{"vector_rank": 1, "bm25_rank": 2}, {"vector_rank": 2, "bm25_rank": 1}]}
    assert rag._legs_sentence(both) == "Both searches, vector and BM25, found all 2 ranked passages."
    mixed = {"ranked": [{"vector_rank": 1, "bm25_rank": 2}, {"vector_rank": 2, "bm25_rank": None}]}
    assert rag._legs_sentence(mixed) == (
        "Of 2 ranked passages, both searches found 1, the vector search alone 1 and the BM25 search alone 0.")
    assert rag._legs_sentence({}) is None


def test_retrieval_note_is_one_plain_sentence(recorded_run, page_script):
    store = recorded_run.store
    now = "2026-12-06T10:00:00+00:00"
    plain = store.create_run("A run whose retrieve wrote no note", mode="replay")
    store.add_run_step(plain, seq=1, node="retrieve", attempt=1, started_at=now, finished_at=now, elapsed_s=0.1,
                       output={"passage_ids": [], "ranked": [], "retrieved_count": 0})
    store.finish_run(plain, "abstained", reason="No evidence found for this question")
    assert "pi-note" not in _html(_open(page_script, plain))  # absent: nothing rendered

    rid = store.create_run("A replay question with no recording", mode="replay")
    store.add_run_step(rid, seq=1, node="retrieve", attempt=1, started_at=now, finished_at=now, elapsed_s=0.1,
                       output={"passage_ids": [], "ranked": [], "retrieved_count": 0,
                               "retrieval_note": "No recording exists for these searches <b>yet</b>."})
    store.finish_run(rid, "abstained", reason="No evidence found for this question")
    at = _open(page_script, rid)
    page = _html(at)
    assert page.count("No recording exists for these searches") == 1
    assert "&lt;b&gt;yet&lt;/b&gt;" in page
