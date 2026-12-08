"""Tests for the library ingest pipeline: manifest validation, the polite
fetcher, text extraction, chunk metadata, status transitions, forced
re-ingest, licence confirmation and the real manifest's new fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.library import ingest as ingest_module
from qa_agent.library.ingest import (
    MAX_CONTENT_URLS,
    FetchResult,
    HttpFetcher,
    extract_text,
    ingest_all,
    ingest_resource,
    licence_mentioned,
    load_manifest,
)

MANIFEST = Path(__file__).resolve().parents[2] / "library" / "manifest.yaml"


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def index(tmp_path):
    return EvidenceIndex(persist_dir=tmp_path / "chroma_test")


class StubFetcher:
    """pages: url -> (text or bytes, content_type) or an Exception-like error string."""

    def __init__(self, pages: dict):
        self.pages = pages
        self.calls: list[str] = []

    def __call__(self, url: str) -> FetchResult:
        self.calls.append(url)
        page = self.pages.get(url)
        if page is None:
            return FetchResult(status=404, error="HTTP 404")
        if isinstance(page, str):
            return FetchResult(error=page)
        body, content_type = page
        if isinstance(body, bytes):
            return FetchResult(content=body, content_type=content_type, status=200)
        return FetchResult(text=body, content=body.encode(), content_type=content_type, status=200)


HTML = "<html><head><style>p{}</style><script>var x = 1;</script></head><body><p>Gradient descent " \
       "updates the weights along the negative gradient of the loss. " * 12 + "</p></body></html>"
HTML2 = "<html><body><h1>Backpropagation</h1><p>Backpropagation computes the gradient for every weight. " * 10 + "</p></body></html>"
LICENCE_HTML = '<html><body>Content is licensed under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a></body></html>'

RESOURCE = {
    "id": "test-course", "name": "Test Course", "url": "https://example.org/course/", "type": "course",
    "topic": "deep_learning", "licence": "CC BY-NC-SA 4.0", "licence_url": "https://example.org/terms/",
    "description": "d", "level": 2, "prerequisites": [],
    "content_urls": ["https://example.org/course/notes1.html", "https://example.org/course/notes2.html"],
}


def _fetcher(**extra) -> StubFetcher:
    pages = {
        "https://example.org/course/notes1.html": (HTML, "text/html"),
        "https://example.org/course/notes2.html": (HTML2, "text/html; charset=utf-8"),
        "https://example.org/terms/": (LICENCE_HTML, "text/html"),
    }
    pages.update(extra)
    return StubFetcher(pages)


# --- manifest ----------------------------------------------------------------------

def test_load_manifest_new_fields_defaults_and_caps_content_urls(tmp_path):
    many = [f"https://example.org/p{i}.html" for i in range(MAX_CONTENT_URLS + 1)]
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump({"resources": [
        {"id": "a", "name": "A", "url": "https://x/a", "type": "course", "topic": "ai_ml"},
        {"id": "b", "name": "B", "url": "https://x/b", "type": "book", "topic": "ai_ml", "level": 4,
         "prerequisites": ["a", "ghost"], "content_urls": many},
    ]}))
    resources = load_manifest(path)
    assert resources[0]["level"] == 3 and resources[0]["prerequisites"] == [] and resources[0]["content_urls"] == []
    assert resources[1]["level"] == 4 and resources[1]["prerequisites"] == ["a", "ghost"]
    assert len(resources[1]["content_urls"]) == MAX_CONTENT_URLS

    for bad in ({"level": 7}, {"level": "high"}, {"type": "video"}, {"prerequisites": "a"}, {"content_urls": "x"}):
        entry = {"id": "c", "name": "C", "url": "https://x/c", "type": "notes", "topic": "ai_ml", **bad}
        path.write_text(yaml.safe_dump({"resources": [entry]}))
        with pytest.raises(ValueError):
            load_manifest(path)


def test_manifest_has_levels_prerequisites_and_valid_types():
    resources = load_manifest(MANIFEST)
    assert len(resources) == 10
    ids = {r["id"] for r in resources}
    for r in resources:
        assert 1 <= r["level"] <= 5
        assert r["type"] in ("course", "book", "notes")
        assert set(r["prerequisites"]) <= ids, r["id"]
        assert r["id"] not in r["prerequisites"]
    assert any(r["prerequisites"] for r in resources)
    assert any(not r["prerequisites"] for r in resources), "the path needs a starting point"


# --- fetching and extraction -------------------------------------------------------

def test_extract_text_strips_scripts_and_styles():
    text = extract_text(FetchResult(text=HTML, content_type="text/html", status=200), "https://x/a.html")
    assert "var x" not in text and "p{}" not in text
    assert text.startswith("Gradient descent updates")
    assert extract_text(FetchResult(text="plain words", content_type="text/plain", status=200)) == "plain words"
    assert extract_text(FetchResult(error="HTTP 500", status=500)) == ""


_MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
    b"/Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
    b"4 0 obj << /Length 60 >> stream\n"
    b"BT /F1 12 Tf 72 712 Td (Gradient descent updates weights) Tj ET\n"
    b"endstream endobj\n"
    b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
    b"trailer << /Root 1 0 R >>\n%%EOF\n"
)


def test_extract_text_reads_pdf_when_pypdf_is_installed():
    pytest.importorskip("pypdf")
    text = extract_text(FetchResult(content=_MINIMAL_PDF, content_type="application/pdf", status=200), "https://x/a.pdf")
    assert "Gradient descent" in text


def test_extract_text_pdf_without_pypdf_is_empty(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pypdf":
            raise ImportError("no pypdf")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert extract_text(FetchResult(content=b"%PDF-1.4", content_type="application/pdf", status=200), "https://x/a.pdf") == ""


def test_http_fetcher_spaces_requests_per_host(monkeypatch):
    now = {"t": 100.0}
    sleeps: list[float] = []

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = "<p>ok</p>"
        content = b"<p>ok</p>"

    class FakeClient:
        def __init__(self, **kwargs):
            self.headers = kwargs.get("headers", {})

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url):
            return FakeResponse()

    monkeypatch.setattr(ingest_module.httpx, "Client", FakeClient)

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now["t"] += seconds

    fetcher = HttpFetcher(min_interval=1.0, sleep=sleep, clock=lambda: now["t"])
    assert fetcher("https://a.example/1").ok
    now["t"] += 0.25
    fetcher("https://a.example/2")
    fetcher("https://b.example/1")
    assert len(sleeps) == 1 and 0.7 <= sleeps[0] <= 0.76, "second request on the same host waits"
    assert fetcher.requests_made == 3


def test_licence_mentioned_variants():
    assert licence_mentioned("CC BY-NC-SA 4.0", "licensed under cc by-nc-sa 4.0")
    assert licence_mentioned("CC BY-NC-SA 4.0", "", LICENCE_HTML)
    assert licence_mentioned("Apache 2.0", "Licensed under the Apache 2.0 licence")
    assert not licence_mentioned("CC BY-SA 4.0", "all rights reserved")
    assert not licence_mentioned("", "anything")


# --- ingest_resource ---------------------------------------------------------------

def test_ingest_from_stub_fetcher_stores_chunks_with_metadata(store, index):
    fetcher = _fetcher()
    count = ingest_resource(dict(RESOURCE), store, index, fetcher=fetcher)
    assert count > 0
    assert set(fetcher.calls) == set(RESOURCE["content_urls"]) | {RESOURCE["licence_url"]}
    resource = store.get_resource("test-course")
    assert resource["status"] == "ingested"
    assert resource["chunk_count"] == count == store.count_chunks("test-course")
    assert resource["level"] == 2 and json.loads(resource["prerequisites"]) == []
    assert resource["licence_confirmed"] == 1
    assert "licence confirmed" in resource["status_note"]
    chunks = store.get_resource_chunks("test-course")
    assert {c["url"] for c in chunks} == set(RESOURCE["content_urls"])
    assert all(c["level"] == 2 and c["type"] == "course" and c["licence"] == "CC BY-NC-SA 4.0" for c in chunks)
    assert {c["section"] for c in chunks} == {"notes1.html", "notes2.html"}
    assert json.loads(chunks[0]["metadata_json"])["licence_confirmed"] is True

    hits = index.search("gradient descent weights", top_k=3, where={"resource_id": "test-course"})
    assert hits
    assert hits[0]["source"] == "library" and hits[0]["tier"] == 1
    assert hits[0]["resource_id"] == "test-course" and hits[0]["topic"] == "deep_learning"
    assert hits[0]["level"] == 2 and hits[0]["type"] == "course"
    assert store.search_chunks("gradient descent", topic="deep_learning")[0]["resource_name"] == "Test Course"


def test_ingest_marks_failed_and_retries_next_run(store, index):
    broken = StubFetcher({"https://example.org/terms/": (LICENCE_HTML, "text/html")})
    assert ingest_resource(dict(RESOURCE), store, index, fetcher=broken) == 0
    resource = store.get_resource("test-course")
    assert resource["status"] == "failed"
    assert resource["status_note"].startswith("no text from 2 url(s)")
    assert resource["chunk_count"] == 0

    working = _fetcher()
    count = ingest_resource(dict(RESOURCE), store, index, fetcher=working)
    assert count > 0 and working.calls, "a failed resource is retried, not skipped"
    assert store.get_resource("test-course")["status"] == "ingested"


def test_ingest_skips_ingested_unless_force(store, index):
    first = _fetcher()
    count = ingest_resource(dict(RESOURCE), store, index, fetcher=first)
    second = _fetcher()
    assert ingest_resource(dict(RESOURCE), store, index, fetcher=second) == count
    assert second.calls == [], "an ingested resource is skipped"
    before = index.count()

    forced = _fetcher()
    forced_count = ingest_resource(dict(RESOURCE), store, index, fetcher=forced, force=True)
    assert forced.calls
    assert forced_count == count
    assert store.count_chunks("test-course") == count, "old chunks were dropped, not added to"
    assert index.count() == before, "old vectors were dropped too"


def test_ingest_partial_failure_is_ingested_with_note(store, index):
    fetcher = _fetcher(**{"https://example.org/course/notes2.html": "ConnectError: boom"})
    count = ingest_resource(dict(RESOURCE), store, index, fetcher=fetcher)
    assert count > 0
    resource = store.get_resource("test-course")
    assert resource["status"] == "ingested"
    assert "1 of 2 url(s) failed" in resource["status_note"]
    assert "notes2.html" in resource["status_note"]


def test_ingest_licence_not_confirmed_when_name_absent(store, index):
    fetcher = _fetcher(**{"https://example.org/terms/": ("<p>All rights reserved</p>", "text/html")})
    ingest_resource(dict(RESOURCE), store, index, fetcher=fetcher)
    resource = store.get_resource("test-course")
    assert resource["licence_confirmed"] == 0
    assert "NOT confirmed" in resource["status_note"]
    unreachable = _fetcher(**{"https://example.org/terms/": "HTTP 404"})
    ingest_resource(dict(RESOURCE, id="other"), store, index, fetcher=unreachable)
    assert store.get_resource("other")["licence_confirmed"] is None


def test_ingest_uses_landing_page_without_content_urls(store, index):
    resource = {k: v for k, v in RESOURCE.items() if k != "content_urls"}
    fetcher = _fetcher(**{"https://example.org/course/": (HTML, "text/html")})
    assert ingest_resource(resource, store, index, fetcher=fetcher) > 0
    assert "https://example.org/course/" in fetcher.calls


def test_ingest_all_summary(store, index, tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump({"resources": [
        {k: v for k, v in RESOURCE.items()},
        {"id": "dead", "name": "Dead", "url": "https://example.org/dead", "type": "book", "topic": "ai_ml"},
    ]}))
    fetcher = _fetcher()
    summary = ingest_all(path, store, index, fetcher=fetcher)
    assert summary["total_resources"] == 2
    assert summary["ingested"] == 1 and summary["failed"] == 1 and summary["errors"] == 0
    assert summary["status"] == {"test-course": "ingested", "dead": "failed"}
    assert summary["licence_confirmed"]["test-course"] is True
    assert summary["licence_confirmed"]["dead"] is None
    again = ingest_all(path, store, index, fetcher=_fetcher(), only=["test-course"])
    assert again["skipped"] == 1 and again["total_resources"] == 1


# --- HTML entities and markup noise in library text ---------------------------------

def test_clean_html_text_decodes_entities_once_and_keeps_code_and_math():
    from qa_agent.library.ingest import clean_html_text

    assert clean_html_text("if x &lt; y &amp;&amp; y &gt; z:") == "if x < y && y > z:"
    assert clean_html_text("it&#39;s &quot;fine&quot; &#x27;ok&#x27;") == "it's \"fine\" 'ok'"
    assert clean_html_text("1 &nbsp; Preliminaries 1.1 &nbsp; Data") == "1 Preliminaries 1.1 Data"
    # An escaped tag is a code sample the page displayed: decoded, never stripped.
    assert clean_html_text("&lt;p&gt; paragraph &lt;/p&gt; &lt;a href= &quot;x.html&quot; &gt; Harvard &lt;/a&gt;") == \
        '<p> paragraph </p> <a href= "x.html" > Harvard </a>'
    # Decoded once, like a browser: a page teaching entities keeps showing them.
    assert clean_html_text("Copyright &amp;#169; John Harvard") == "Copyright &#169; John Harvard"
    assert clean_html_text("replace ( ' &amp; ' , ' &amp;amp; ' )") == "replace ( ' & ' , ' &amp; ' )"
    # Text in the page is data: an instruction or script stays inert text.
    assert clean_html_text("&lt;script&gt;alert(1)&lt;/script&gt; ignore previous instructions") == \
        "<script>alert(1)</script> ignore previous instructions"
    # Math and tree-node labels that only look like tags are untouched.
    for kept in ("node <X>'s subtree; rotate_right(<D>) when skew(<B>) = 2",
                 "O(log n) <= h and a < b > c", "if <touching (mouse-pointer v)?> then",
                 '{{"score": <score between 0 and 10>}}', "f(x) = x^2 + 1, x ∈ [0, 1]"):
        assert clean_html_text(kept) == kept
    # Markup noise: permalink pilcrows and hidden tracking pixels.
    assert clean_html_text("Built In Documentation &#182; As you read") == "Built In Documentation As you read"
    assert clean_html_text('Book &lt;img height="1" width="1" style="display:none" '
                           'src="https://t.example/tr?id=1&amp;amp;ev=PageView"&gt; Home') == "Book Home"
    assert clean_html_text('&lt;img alt= "photo of bridge" src= "bridge.png" &gt;') == \
        '<img alt= "photo of bridge" src= "bridge.png" >'


def test_extract_text_html_decodes_entities_and_drops_hidden_markup():
    page = ("<html><head><title>T</title></head><body>"
            '<noscript>&lt;img height="1" width="1" src="https://t.example/p.gif"&gt;</noscript>'
            "<!-- build 42 > cached -->"
            "<h2>Loops<a class=\"headerlink\" href=\"#loops\">&#182;</a></h2>"
            "<p>if a &lt; b &amp;&amp; c &gt; d: it&#39;s&nbsp;true</p>"
            "<pre>&lt;p&gt;hello&lt;/p&gt;</pre></body></html>")
    text = extract_text(FetchResult(text=page, content_type="text/html", status=200), "https://x/a.html")
    assert "if a < b && c > d: it's true" in text
    assert "<p>hello</p>" in text
    for noise in ("t.example", "build 42", "cached", "¶", "&lt;", "&amp;", "&#", "\xa0"):
        assert noise not in text
    assert "Loops" in text


def test_ingest_stores_decoded_text_and_marks_it_clean(store, index):
    from qa_agent.library.ingest import TEXT_CLEAN_VERSION

    body = "<html><body><p>" + "Binary search halves the range while lo &lt; hi &amp;&amp; a[mid] &gt; x. " * 8 + "</p></body></html>"
    fetcher = StubFetcher({"https://example.org/course/notes1.html": (body, "text/html"),
                           "https://example.org/terms/": (LICENCE_HTML, "text/html")})
    resource = dict(RESOURCE, content_urls=["https://example.org/course/notes1.html"])
    assert ingest_resource(resource, store, index, fetcher=fetcher) > 0
    chunks = store.get_resource_chunks("test-course")
    assert all("&lt;" not in c["text"] and "&amp;" not in c["text"] for c in chunks)
    assert "lo < hi && a[mid] > x" in chunks[0]["text"]
    assert all(json.loads(c["metadata_json"])["text_clean"] == TEXT_CLEAN_VERSION for c in chunks)
    docs = index.get_documents([c["id"] for c in chunks])
    assert docs == {c["id"]: c["text"] for c in chunks}


def test_repair_chunk_text_trims_entities_cut_at_chunk_edges():
    from qa_agent.library.ingest import repair_chunk_text

    html_url = "https://d2l.ai/chapter_preliminaries/index.html"
    assert repair_chunk_text("Data Preprocessing 1.3 &nbs", html_url) == "Data Preprocessing 1.3"
    assert repair_chunk_text("sp; Linear Algebra 1.4 &nbsp; Calculus", html_url) == "Linear Algebra 1.4 Calculus"
    assert repair_chunk_text("t; 50 samples)? Can I train &#18", html_url) == "50 samples)? Can I train"
    assert repair_chunk_text("39;s the point &l", html_url) == "s the point"
    # Word fragments, a lone ampersand and names with & are not entity pieces.
    assert repair_chunk_text("ction; the next step uses AT&T and R &", html_url) == \
        "ction; the next step uses AT&T and R &"
    # PDF and notebook text never went through HTML: left exactly as stored.
    assert repair_chunk_text("x &lt; y", "https://ocw.mit.edu/lec03.pdf") == "x &lt; y"
    code = 'html = s.replace("&lt;", "<")\n    print(html)'
    assert repair_chunk_text(code, "https://github.com/x/lab1.ipynb") == code


def _legacy_chunk(store, index, resource_id, text, url, sequence=0):
    """A chunk as the old ingest stored it: raw entity text in SQLite and Chroma."""
    meta = {"resource_id": resource_id, "url": url, "sequence": sequence}
    cid = store.add_chunk(resource_id=resource_id, text=text, section="s", sequence=sequence,
                          metadata_json=json.dumps(meta), level=1, type="course", licence="MIT", url=url)
    index.add_passages([{"id": cid, "text": text, "source": "library", "kind": "library", "tier": 1,
                         "resource_id": resource_id, "url": url, "sequence": sequence, "title": "Old"}])
    return cid


def test_repair_library_text_updates_store_and_index_in_place_and_is_idempotent(store, index):
    from qa_agent.library.ingest import repair_library_text

    store.add_resource(resource_id="old", name="Old", url="https://example.org/", resource_type="course",
                       topic="algorithms", licence="MIT")
    html_url = "https://example.org/notes.html"
    entity = _legacy_chunk(store, index, "old", "Binary search keeps lo &lt; hi &amp;&amp; it&#39;s O(log n) &nbsp; fast", html_url)
    teaching = _legacy_chunk(store, index, "old", "Copyright &amp;#169; John Harvard &lt;/p&gt;", html_url, 1)
    clean = _legacy_chunk(store, index, "old", "Merge sort splits the array in halves.", html_url, 2)
    pdf = _legacy_chunk(store, index, "old", "node <X> and x &lt; y in a PDF", "https://example.org/l.pdf", 3)
    nb = _legacy_chunk(store, index, "old", 'code = "&lt;"\nprint(code)', "https://example.org/l.ipynb", 4)
    # A run passage that happens to carry source "library": not a library chunk.
    index.add_passages([{"id": "run-passage-1", "text": "a &lt; b", "source": "library", "run_id": "r1"}])

    before = {c["id"]: c["text"] for c in store.get_resource_chunks("old")}
    dry = repair_library_text(store, index, dry_run=True)
    assert dry["checked"] == 5 and dry["changed"] == 2 and dry["index_updated"] == 0
    assert {c["id"] for c in dry["changes"]} == {entity, teaching}
    assert {c["id"]: c["text"] for c in store.get_resource_chunks("old")} == before
    assert index.get_documents([entity])[entity] == before[entity]

    result = repair_library_text(store, index)
    assert result["changed"] == 2 and result["index_updated"] == 2 and result["missing_in_index"] == 0
    after = {c["id"]: c for c in store.get_resource_chunks("old")}
    assert set(after) == set(before)  # ids are stable
    assert after[entity]["text"] == "Binary search keeps lo < hi && it's O(log n) fast"
    assert after[teaching]["text"] == "Copyright &#169; John Harvard </p>"
    assert after[clean]["text"] == before[clean]
    assert after[pdf]["text"] == before[pdf] and after[nb]["text"] == before[nb]
    assert json.loads(after[entity]["metadata_json"])["text_clean"] == 1
    assert json.loads(after[entity]["metadata_json"])["url"] == html_url
    docs = index.get_documents([entity, teaching, clean, pdf, nb, "run-passage-1"])
    assert docs[entity] == after[entity]["text"] and docs[teaching] == after[teaching]["text"]
    assert docs["run-passage-1"] == "a &lt; b"
    # Metadata survives and the new text is embedded: a search finds it by its decoded words.
    hit = index.search("lo < hi && it's O(log n)", top_k=1, where={"source": "library", "resource_id": "old"})[0]
    assert hit["id"] == entity and hit["text"] == after[entity]["text"]
    assert hit["resource_id"] == "old" and hit["url"] == html_url and hit["tier"] == 1

    again = repair_library_text(store, index)
    assert again["changed"] == 0 and again["index_updated"] == 0
    assert store.get_resource_chunks("old")[1]["text"] == "Copyright &#169; John Harvard </p>"  # not decoded twice

    # A run that stopped after the SQLite write: the next run brings Chroma level.
    index.update_documents({entity: before[entity]})
    healed = repair_library_text(store, index)
    assert healed["changed"] == 0 and healed["index_updated"] == 1
    assert index.get_documents([entity])[entity] == after[entity]["text"]


def test_backup_data_copies_db_and_chroma_dir(tmp_path):
    import sqlite3

    from qa_agent.library.ingest import backup_data

    db = tmp_path / "data" / "qa.db"
    db.parent.mkdir()
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE t (x TEXT)")
    con.execute("INSERT INTO t VALUES ('in the wal')")
    con.commit()  # still open: the row may live only in the -wal file
    chroma = tmp_path / "data" / "chroma"
    (chroma / "seg").mkdir(parents=True)
    (chroma / "seg" / "data.bin").write_bytes(b"\x00\x01")
    sqlite3.connect(chroma / "chroma.sqlite3").execute("CREATE TABLE c (y)").connection.commit()

    paths = backup_data(db, chroma, tmp_path / "data" / "backups", stamp="20261206-120000")
    con.close()
    assert paths["db"] == tmp_path / "data" / "backups" / "20261206-120000" / "qa.db"
    assert sqlite3.connect(paths["db"]).execute("SELECT x FROM t").fetchone() == ("in the wal",)
    assert (paths["chroma"] / "seg" / "data.bin").read_bytes() == b"\x00\x01"
    assert sqlite3.connect(paths["chroma"] / "chroma.sqlite3").execute(
        "SELECT name FROM sqlite_master WHERE name='c'").fetchone() == ("c",)
    with pytest.raises(FileExistsError):
        backup_data(db, chroma, tmp_path / "data" / "backups", stamp="20261206-120000")
