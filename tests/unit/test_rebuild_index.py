"""Rebuilding the Chroma index from the SQLite store (offline)."""

import json

import pytest

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.rebuild import rebuild_index
from qa_agent.evidence.store import EvidenceStore


def test_rebuild_restores_library_and_run_passages(tmp_path):
    store = EvidenceStore(tmp_path / "qa.db")
    store.add_resource("mit-6006", "MIT 6.006", "https://ocw.mit.edu", "course", "software_development", level=2)
    store.add_chunk("mit-6006", "Binary search halves the sorted array each step.", sequence=0,
                    metadata_json=json.dumps({"resource_id": "mit-6006", "level": 2, "url": "https://ocw.mit.edu/l3"}))
    run_id = store.create_run("How does binary search work?")
    store.add_passage(run_id, "openalex", 1, "Binary search algorithm", "Binary search compares the target to the middle element.")

    counts = rebuild_index(store, tmp_path / "chroma_new")
    assert counts == {"library": 1, "run": 1, "indexed": 2}

    index = EvidenceIndex(persist_dir=tmp_path / "chroma_new")
    lib = index.search("binary search sorted array", top_k=3, where={"source": "library"})
    assert lib and lib[0]["source"] == "library" and lib[0]["level"] == 2
    run_hits = index.search("middle element", top_k=3, run_id=run_id)
    assert run_hits and run_hits[0]["run_id"] == run_id


def test_rebuild_refuses_existing_folder(tmp_path):
    store = EvidenceStore(tmp_path / "qa.db")
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        rebuild_index(store, tmp_path / "exists")
