"""Local retrieve work: the library-filter keyword cache survives writes of
run passages, a precomputed query embedding is used as given, warm_up loads
the embedding model, and the store inserts a run's passages in one batch."""

from __future__ import annotations

import sqlite3

import pytest

from qa_agent.evidence import index as index_mod
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.retrieve import LIBRARY_WHERE


@pytest.fixture
def index(tmp_path):
    idx = EvidenceIndex(persist_dir=tmp_path / "chroma")
    idx.add_passages([
        {"id": "lib1", "text": "Backpropagation computes gradients layer by layer.", "source": "library"},
        {"id": "lib2", "text": "Gradient descent updates weights against the gradient.", "source": "library"},
    ])
    return idx


def _library_key(idx) -> str:
    import json

    from qa_agent.evidence.index import _build_where

    return json.dumps(_build_where(None, dict(LIBRARY_WHERE)), sort_keys=True, default=str)


def test_run_writes_keep_the_library_filter_cache(index):
    index.search("backpropagation", top_k=2, where=dict(LIBRARY_WHERE))
    key = _library_key(index)
    assert key in index._bm25_filter_cache
    index.add_passages([{"id": "r1", "text": "A run copy of a paper.", "kind": "run", "run_id": "run1",
                         "source": "openalex"},
                        {"id": "r2", "text": "A run copy of a library chunk.", "kind": "run",
                         "run_id": "run1", "source": "library"}])
    assert key in index._bm25_filter_cache, "run passages never match the library filter"
    hits = index.search("backpropagation", top_k=5, where=dict(LIBRARY_WHERE))
    assert {h["id"] for h in hits} <= {"lib1", "lib2"}


def test_library_writes_drop_the_library_filter_cache(index):
    index.search("backpropagation", top_k=2, where=dict(LIBRARY_WHERE))
    key = _library_key(index)
    index.add_passages([{"id": "lib3", "text": "Backpropagation through time unrolls a network.",
                         "source": "library"}])
    assert key not in index._bm25_filter_cache
    hits = index.search("backpropagation through time", top_k=3, where=dict(LIBRARY_WHERE))
    assert "lib3" in {h["id"] for h in hits}


def test_a_run_write_drops_that_runs_filter_cache(index):
    index.add_passages([{"id": "r1", "text": "Attention weighs tokens.", "kind": "run", "run_id": "run1"}])
    index.search("attention", top_k=2, run_id="run1")
    assert len(index._bm25_filter_cache) == 1
    index.add_passages([{"id": "r2", "text": "Attention heads.", "kind": "run", "run_id": "run1"}])
    assert len(index._bm25_filter_cache) == 0
    assert {h["id"] for h in index.search("attention", top_k=5, run_id="run1")} == {"r1", "r2"}


@pytest.mark.parametrize("where, meta, matches", [
    ({"run_id": "a"}, {"run_id": "a"}, True),
    ({"run_id": "a"}, {"run_id": "b"}, False),
    ({"kind": {"$ne": "run"}}, {"kind": "run"}, False),
    ({"kind": {"$ne": "run"}}, {}, True),
    ({"source": {"$in": ["library", "x"]}}, {"source": "library"}, True),
    ({"$and": [{"source": "library"}, {"kind": {"$ne": "run"}}]}, {"source": "library", "kind": "run"}, False),
    ({"$and": [{"source": "library"}, {"kind": {"$ne": "run"}}]}, {"source": "library"}, True),
    ({"$or": [{"a": 1}]}, {"a": 2}, True),  # unknown operator: assume it matches
])
def test_where_matches(where, meta, matches):
    assert index_mod._where_matches(where, meta) is matches


def test_search_uses_a_given_query_embedding(index, monkeypatch):
    embedding = index.encode_query("backpropagation")
    monkeypatch.setattr(index_mod, "_get_embed_model",
                        lambda: pytest.fail("the query was encoded again"))
    hits = index.search("backpropagation", top_k=2, where=dict(LIBRARY_WHERE), query_embedding=embedding)
    assert hits and hits[0]["id"] == "lib1"


def test_warm_up_loads_the_model(monkeypatch):
    loaded: list[str] = []

    class Model:
        def encode(self, text, *a, **k):
            loaded.append(text)
            return [0.0]

    monkeypatch.setattr(index_mod, "_get_embed_model", lambda: Model())
    assert index_mod.warm_up() is True
    assert loaded


def test_warm_up_never_raises(monkeypatch):
    def broken():
        raise RuntimeError("no model")

    monkeypatch.setattr(index_mod, "_get_embed_model", broken)
    assert index_mod.warm_up() is False


# --- store.add_passages -----------------------------------------------------


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


def test_add_passages_inserts_in_order_and_returns_ids(store):
    rid = store.create_run("q")
    ids = store.add_passages(rid, [
        {"source": "openalex", "tier": 1, "title": "P1", "text": "t1", "doi": "10.1/x",
         "url": "https://doi.org/10.1/x", "authors": '["A"]', "year": 2020, "cited_by_count": 3},
        {"source": "library", "tier": 1, "title": "L1", "text": "t2"},
    ])
    assert len(ids) == 2 and len(set(ids)) == 2
    rows = store.get_passages(rid)
    assert [r["id"] for r in rows] == ids
    assert rows[0]["doi"] == "10.1/x" and rows[0]["year"] == 2020 and rows[0]["cited_by_count"] == 3
    assert rows[1]["authors"] == "[]" and rows[1]["cited_by_count"] == 0
    assert store.add_passages(rid, []) == []


def test_add_passages_is_one_transaction(store, monkeypatch):
    rid = store.create_run("q")
    with pytest.raises(sqlite3.Error):
        store.add_passages(rid, [
            {"source": "openalex", "tier": 1, "title": "ok", "text": "t"},
            {"source": "openalex", "tier": 1, "title": None, "text": "t"},  # title is NOT NULL
        ])
    assert store.get_passages(rid) == []
