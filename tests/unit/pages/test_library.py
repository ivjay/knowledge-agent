"""Library page: hybrid index search of the standing library, and the library's stage of a run."""

from __future__ import annotations

import html

from qa_agent.evidence.runview import load_run

CHUNK_TEXT = "Binary search halves the sorted interval at every comparison until the key is found."


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def test_library_search_uses_the_hybrid_index(recorded_run, page_script, monkeypatch):
    store, index, _, run_id = recorded_run
    index.add_passages([{
        "id": "chunk-binary-search", "text": CHUNK_TEXT, "source": "library", "kind": "library",
        "tier": 1, "resource_id": "res-ocw-course", "resource_name": "MIT 6.006 Introduction to Algorithms",
        "licence": "CC BY-NC-SA 4.0", "section": "lecture 1", "url": "https://ocw.mit.edu/lecture-1",
        "title": "MIT 6.006 Introduction to Algorithms",
    }])

    from qa_agent.evidence.store import EvidenceStore

    def no_like(*args, **kwargs):  # pragma: no cover - only runs when the page misbehaves
        raise AssertionError("the Library page searches the hybrid index, not LIKE")

    monkeypatch.setattr(EvidenceStore, "search_chunks", no_like)

    at = page_script("library", run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    at.text_input(key="library_query").input("binary search").run()
    assert not at.exception, [e.value for e in at.exception]
    page_html = _html(at)
    assert html.escape(CHUNK_TEXT[:40]) in page_html
    assert "MIT 6.006" in page_html
    assert "CC BY-NC-SA 4.0" in page_html
    # Passages earlier runs stored under source "library" are not library chunks.
    view = load_run(store, run_id)
    run_library_ids = [p.id for p in view.passages if p.source == "library"]
    assert run_library_ids
    hits = next(h.value for h in at.html if "chunk-binary-search" in h.value)
    assert all(rid not in hits for rid in run_library_ids)
    captions = "\n".join(c.value for c in at.caption)
    assert "standing library" in captions


def test_library_shows_its_stage_of_the_current_run(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    lib = [p for p in view.passages if p.source == "library"]
    assert lib, "the recorded run retrieves library chunks"

    at = page_script("library", run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    page_html = _html(at)
    for p in lib:
        assert html.escape(p.id) in page_html
    readouts = next(h.value for h in at.html if "pi-readouts" in h.value and "Library passages" in h.value)
    assert f'pi-value">{len(lib)}<' in readouts
    assert f'pi-value">{sum(p.kept for p in lib)}<' in readouts
    assert f'pi-value">{sum(p.cited for p in lib)}<' in readouts
    captions = "\n".join(c.value for c in at.caption)
    assert view.retrieval["library_mode"] in captions


def test_library_resources_table_and_counts(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = page_script("library", run_id).run()
    assert not at.exception
    tables = [d.value for d in at.dataframe]
    resources = next(t for t in tables if "Status" in t.columns)
    resources = getattr(resources, "data", resources)  # a pandas Styler carries its frame as .data
    assert set(resources["Name"]) >= {"Dive into Deep Learning", "MIT 6.006 Introduction to Algorithms"}
    assert {"Level", "Prerequisites", "Licence", "Terms"} <= set(resources.columns)
    # Status and licence are labels; problem rows (failed, unconfirmed licence) sort first.
    assert list(resources.columns[:3]) == ["Name", "Status", "Licence"]
    assert set(resources["Licence"]) <= {"Confirmed", "Not confirmed"}
    assert resources.iloc[0]["Name"] == "MIT 6.006 Introduction to Algorithms"
    assert resources.iloc[0]["Status"] == "Failed"
    assert resources.iloc[-1]["Status"] == "Ingested" and resources.iloc[-1]["Licence"] == "Confirmed"
    assert "Note" not in resources.columns and "Link" not in resources.columns
    # One summary line replaces the four tiles; the chunk total heads the chart section.
    resources_in_store = store.list_resources()
    markdown = " ".join(m.value for m in at.markdown)
    assert f"{len(resources_in_store)} resources" in markdown
    assert "· 1 ingested · 1 failed · 2 topics" in markdown
    assert not any("pi-readouts" in h.value and "Topics" in h.value for h in at.html)
    assert f"{store.count_chunks():,} chunks stored and indexed" in _html(at)
    assert not at.get("plotly_chart")


def test_library_shows_paths_repo_relative():
    from qa_agent.console._pages import library

    assert library._MANIFEST_LABEL == "library/manifest.yaml"
    assert library._scrub(f"bad YAML in {library._MANIFEST_PATH}") == "bad YAML in library/manifest.yaml"


def test_library_display_titles_come_from_the_manifest_name():
    from qa_agent.console._pages.library import _display_title

    name = "MIT 6.006 Introduction to Algorithms"
    assert _display_title(name, "6d1ae5278d02bbecb5c4428928b24194_MIT6_006S20_lec3.pdf") == "MIT 6.006 · Lecture 3"
    assert _display_title("Dive into Deep Learning", "index.html",
                          "https://d2l.ai/chapter_introduction/index.html") == "Dive into Deep Learning · Introduction"
    assert _display_title("Harvard CS50 Introduction to Computer Science", "2",
                          "https://cs50.harvard.edu/x/notes/2/") == "Harvard CS50 · Notes 2"
    assert _display_title(name) == "MIT 6.006"


def test_library_ingest_needs_owner_mode(recorded_run, page_script, monkeypatch):
    from qa_agent.library import ingest

    def no_ingest(*args, **kwargs):  # pragma: no cover - only runs when the page misbehaves
        raise AssertionError("ingest ran without owner mode")

    from qa_agent.console import access

    monkeypatch.setattr(ingest, "ingest_all", no_ingest)
    monkeypatch.setattr(access, "is_owner", lambda: False)
    _, _, _, run_id = recorded_run
    at = page_script("library", run_id).run()
    at.button(key="library_ingest").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("owner mode" in e.value for e in at.error)
