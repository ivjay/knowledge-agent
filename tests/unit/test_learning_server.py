"""Learning MCP server: parsers against httpx.MockTransport, limiters are
awaited, only OpenAlex calls count against the budget, HTML is stripped,
and the replay wrapper reads tests/replay/cassettes/learning. Offline."""

from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

from qa_agent.harness.replay import ReplayableServer
from qa_agent.servers import learning
from qa_agent.servers import scholar as scholar_mod


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    clock = FakeClock()
    for limiter in learning.LIMITERS.values():
        limiter.reset()
        monkeypatch.setattr(limiter, "clock", clock)
        monkeypatch.setattr(limiter, "sleep", clock.sleep)
    monkeypatch.setattr(scholar_mod, "OPENALEX_BUDGET_PATH", tmp_path / "openalex_budget.json")
    for var in ("CROSSREF_MAILTO", "OPENALEX_DAILY_BUDGET", "OPENALEX_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return clock


def _route(monkeypatch, handler):
    seen: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def _handler(request):
        seen.append(request)
        return handler(request)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("qa_agent.servers.scholar.httpx.AsyncClient", factory)
    return seen


def _budget(tmp_path) -> int:
    path = tmp_path / "openalex_budget.json"
    if not path.exists():
        return 0
    data = json.loads(path.read_text())
    return data["count"] if data.get("date") == date.today().isoformat() else 0


async def test_openalex_topics_parses_and_counts_one_unit(monkeypatch, tmp_path):
    payload = {"results": [{
        "id": "https://openalex.org/T10320", "display_name": "Neural <i>Networks</i> &amp; Learning",
        "description": "Study of <b>gradient</b> methods.", "keywords": ["gradient descent", "<em>sgd</em>"],
        "subfield": {"display_name": "Artificial Intelligence"}, "field": {"display_name": "Computer Science"},
        "domain": {"display_name": "Physical Sciences"}, "works_count": 1234,
    }]}
    seen = _route(monkeypatch, lambda r: httpx.Response(200, json=payload))
    topics = await learning.openalex_topics("gradient descent", 3)
    assert topics == [{
        "id": "T10320", "name": "Neural Networks & Learning", "description": "Study of gradient methods.",
        "keywords": ["gradient descent", "sgd"], "subfield": "Artificial Intelligence",
        "field": "Computer Science", "domain": "Physical Sciences", "works_count": 1234,
        "url": "https://openalex.org/T10320",
    }]
    request = seen[0]
    assert request.url.path == "/topics"
    assert request.url.params["search"] == "gradient descent" and request.url.params["per-page"] == "3"
    assert "works_count" in request.url.params["select"]
    assert _budget(tmp_path) == 1


async def test_openalex_top_works_groups_by_topic(monkeypatch, tmp_path):
    def work(i, topic, cites):
        return {"id": f"https://openalex.org/W{i}", "display_name": f"Paper <i>{i}</i>",
                "doi": f"https://doi.org/10.1/{i}", "publication_year": 2000 + i, "cited_by_count": cites,
                "primary_topic": {"id": f"https://openalex.org/{topic}"}}

    payload = {"results": [work(1, "T1", 900), work(2, "T2", 800), work(3, "T1", 700), work(4, "T1", 600)]}
    seen = _route(monkeypatch, lambda r: httpx.Response(200, json=payload))
    grouped = await learning.openalex_top_works(["https://openalex.org/T1", "t2", "bogus", "T1"], per_topic=2)
    assert list(grouped) == ["T1", "T2"]
    assert [w["id"] for w in grouped["T1"]] == ["W1", "W3"]
    assert grouped["T2"][0] == {"id": "W2", "title": "Paper 2", "doi": "10.1/2", "year": 2002,
                                "cited_by_count": 800, "topic_id": "T2", "url": "https://doi.org/10.1/2"}
    params = seen[0].url.params
    assert params["filter"] == "primary_topic.id:T1|T2,is_retracted:false"
    assert params["sort"] == "cited_by_count:desc"
    assert _budget(tmp_path) == 1
    assert await learning.openalex_top_works(["nope"]) == {}  # no request, no unit
    assert _budget(tmp_path) == 1


def _wiki_handler(request: httpx.Request) -> httpx.Response:
    params = request.url.params
    if params.get("list") == "search":
        return httpx.Response(200, json={"query": {"search": [{"title": "Gradient descent"}]}})
    if params.get("action") == "parse":
        assert params["prop"] == "text|revid" and params["section"] == "0"
        text = (
            '<table class="sidebar"><tr><td><a href="/wiki/AAAI_Conference">AAAI</a></td></tr></table>'
            '<p><b>Gradient descent</b> is a method for <a href="/wiki/Derivative" title="Derivative">'
            'derivatives</a> in <a href="/wiki/1847">1847</a>, see <a href="/wiki/List_of_algorithms">list</a>,'
            ' <a href="/wiki/Mercury">Mercury</a>, <a href="/wiki/File:Plot.png">a plot</a>,'
            ' <a href="/w/index.php?title=Missing_page&amp;action=edit&amp;redlink=1">missing</a> and the'
            ' <a href="/wiki/Loss_function#Use" title="Loss function">loss</a>'
            ' of <a href="/wiki/Gradient_descent">itself</a>.</p>'
        )
        return httpx.Response(200, json={"parse": {"title": "Gradient descent", "revid": 111, "text": text}})
    titles = params["titles"].split("|")
    pages = []
    for title in titles:
        page = {"title": title, "extract": f"<p>{title} is a <b>concept</b>.</p>", "revisions": [{"revid": 7}]}
        if title == "Mercury":
            page["pageprops"] = {"disambiguation": ""}
        pages.append(page)
    return httpx.Response(200, json={"query": {"pages": pages}})


async def test_wikipedia_outline_filters_and_strips(monkeypatch, offline):
    seen = _route(monkeypatch, _wiki_handler)
    outline = await learning.wikipedia_outline("gradient descent", max_links=10)
    assert outline["title"] == "Gradient descent" and outline["revision"] == 7
    assert outline["url"] == "https://en.wikipedia.org/w/index.php?title=Gradient_descent&oldid=7"
    assert [link["title"] for link in outline["links"]] == ["Derivative", "Loss function"]
    assert outline["links"][0]["extract"] == "Derivative is a concept."
    assert all("<" not in link["extract"] for link in outline["links"])
    assert len(seen) == 3
    assert all("qa-agent" in r.headers["User-Agent"] for r in seen)
    query = seen[2].url.params
    assert query["exsentences"] == "2" and query["rvprop"] == "ids" and query["titles"].startswith("Gradient descent|")
    # the Wikimedia limiter spaced the three calls
    assert offline.sleeps == [pytest.approx(0.2), pytest.approx(0.2)]


def test_lead_links_read_paragraphs_in_order():
    text = ('<div class="navbox"><a href="/wiki/Zeta">Zeta</a></div>'
            '<p>An <a href="/wiki/Algorithm">algorithm</a> on <a href="/wiki/B-tree">trees</a>'
            ' and <a href="/wiki/Algorithm">again</a> (<a href="/wiki/Help:IPA">help</a>).</p>')
    assert learning.lead_links(text) == ["Algorithm", "B-tree"]
    assert learning.lead_links({"*": text}) == ["Algorithm", "B-tree"]
    assert learning.lead_links(None) == []


async def test_wikipedia_outline_without_a_hit_is_empty(monkeypatch):
    _route(monkeypatch, lambda r: httpx.Response(200, json={"query": {"search": []}}))
    assert await learning.wikipedia_outline("zzzz") == {}


async def test_search_wikimedia_project_urls(monkeypatch, tmp_path):
    def handler(request):
        assert request.url.host == "en.wikibooks.org"
        if request.url.params.get("list") == "search":
            assert request.url.params["srnamespace"] == "0"
            return httpx.Response(200, json={"query": {"search": [
                {"title": "Machine Learning", "snippet": "<span class=\"searchmatch\">Gradient</span> steps"}]}})
        return httpx.Response(200, json={"query": {"pages": [
            {"title": "Machine Learning", "fullurl": "https://en.wikibooks.org/wiki/Machine_Learning"}]}})

    _route(monkeypatch, handler)
    pages = await learning.search_wikimedia("wikibooks", "gradient descent")
    assert pages == [{"title": "Machine Learning", "url": "https://en.wikibooks.org/wiki/Machine_Learning",
                      "snippet": "Gradient steps", "project": "wikibooks"}]
    assert _budget(tmp_path) == 0  # only OpenAlex counts
    with pytest.raises(learning.SourceError):
        await learning.search_wikimedia("wikinews", "x")


async def test_search_open_library_parses_and_waits(monkeypatch, offline, tmp_path):
    monkeypatch.setenv("CROSSREF_MAILTO", "someone@example.org")
    payload = {"docs": [
        {"key": "/works/OL1W", "title": "Deep <i>Learning</i>", "author_name": ["A", "B", "C", "D"],
         "first_publish_year": 2016, "edition_count": 4, "ebook_access": "borrowable"},
        {"key": "/authors/OL2A", "title": "not a work"},
    ]}
    seen = _route(monkeypatch, lambda r: httpx.Response(200, json=payload))
    books = await learning.search_open_library("deep learning", 5)
    await learning.search_open_library("deep learning", 5)
    assert books == [{"title": "Deep Learning", "authors": ["A", "B", "C"], "year": 2016, "edition_count": 4,
                      "ebook_access": "borrowable", "url": "https://openlibrary.org/works/OL1W"}]
    assert "mailto:someone@example.org" in seen[0].headers["User-Agent"]
    assert "ebook_access" in seen[0].url.params["fields"]
    assert offline.sleeps == [pytest.approx(1.0)]  # 1 request per second
    assert _budget(tmp_path) == 0


async def test_http_errors_raise_source_errors(monkeypatch):
    _route(monkeypatch, lambda r: httpx.Response(503))
    with pytest.raises(learning.SourceError):
        await learning.search_open_library("x")


async def test_build_learning_server_replays_from_its_own_folder(tmp_path):
    from qa_agent.harness.record import save_cassette

    save_cassette("openalex_topics", {"query": "x", "max_results": 5}, [{"id": "T1"}], tmp_path)
    wrapped = learning.build_learning_server("replay", cassette_dir=tmp_path)
    assert isinstance(wrapped, ReplayableServer)
    assert await wrapped.call_tool("openalex_topics", {"query": "x", "max_results": 5}) == [{"id": "T1"}]
    assert learning.build_learning_server("replay").cassette_dir.parts[-2:] == ("cassettes", "learning")
