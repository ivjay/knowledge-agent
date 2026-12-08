"""Datasets page (AppTest, offline): a view switch bound to ?view=. The
question set view shows the file, its version and type counts, the
questions table and the JSONL download, with no run bar. The run records
view shows the run bar, the run's link to the dataset, the cited records
open as references, the other records grouped in a collapsed expander, and
the run record as a JSON download."""

from __future__ import annotations

import json

from qa_agent.console._pages.datasets import _part_label, _records
from qa_agent.evals.runner import dataset_version, load_questions
from qa_agent.evidence.runview import PassageView, load_run

MODULE = "datasets"


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _text(at) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [_html(at)])


def _run_records(at):
    at.segmented_control(key="view").set_value("Run records").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_question_set_view_is_the_default(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.segmented_control(key="view").value == "Question set"
    text = _text(at)
    assert "evals/questions.jsonl" in text and dataset_version() in text
    assert f"{len(load_questions()):,} questions" in text
    # Types use the label map, never raw enums.
    table = at.dataframe[0].value
    assert list(table.columns[:2]) == ["question", "type"]
    assert "Single paper" in set(table["type"]) and "single_paper" not in set(table["type"])
    # No run bar and no run records in this view; the download is the question set.
    assert not [s for s in at.selectbox if s.key == "qa_run_picker"]
    assert 'class="pi-ref"' not in _html(at)
    downloads = at.get("download_button")
    assert len(downloads) == 1
    # The version is mono text in the caption, not a hero numeral tile.
    assert "pi-readout" not in _html(at)


def test_run_records_view(recorded_run, page_script):
    store, _, _, run_id = recorded_run
    at = _run_records(page_script(MODULE, run_id).run())
    assert at.selectbox(key="qa_run_picker").value == run_id
    text = _text(at)
    view = load_run(store, run_id)
    assert view.passages
    # Cited records are open; the others are behind a collapsed expander.
    assert "Cited in the answer" in text
    cited = [p for p in view.passages if p.cited]
    assert _html(at).count('class="pi-ref"') == len(_records(cited, store.list_resources()))
    others = [p for p in view.passages if not p.cited and not p.textless]
    if others:
        assert any(e.label == f"Other records stored for this run ({len(others)})" for e in at.expander)
    # The run record download is the RunView JSON.
    downloads = at.get("download_button")
    assert len(downloads) == 1
    assert run_id[:8] in text
    # A manual run says nothing apologetic about not being an eval run.
    assert "not from the eval set" not in text
    # No raw text dumps.
    assert not at.get("text")
    assert json.loads(json.dumps(view.to_json()))["run"]["id"] == run_id


def test_eval_run_shows_its_dataset_link(recorded_run, page_script):
    store, _, _, _ = recorded_run
    q01 = next(r for r in store.list_runs(limit=500, eval_run_id="eval-001")
               if r["question"].startswith("How does the transformer"))
    # A link can open Run records directly: the switch is bound to ?view=.
    at = page_script(MODULE, q01["id"])
    at.query_params["view"] = "Run records"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.segmented_control(key="view").value == "Run records"
    text = _text(at)
    assert "eval-001" in text
    assert "ds-2026-11-21-v1" in text
    assert "q01" in text
    # The seeded version is not the current file's version: the page says so.
    assert "differs from the current file" in text
    assert any(p.proto.query_string == f"run={q01['id']}" and p.value == "Evaluations" for p in at.page_link)


def _chunk(pid: str, title: str, url: str) -> PassageView:
    return PassageView(id=pid, source="library", tier=1, title=title, text="Some text.", url=url, doi=None,
                       authors=[], year=None, cited_by_count=0, venue=None, textless=False)


def test_library_chunks_group_under_the_manifest_name():
    name = "Harvard CS50 Introduction to Computer Science"
    resources = [{"name": name, "url": "https://cs50.harvard.edu/x/"}]
    chunks = [_chunk(f"p{i}", f"{name} - 3", "https://cs50.harvard.edu/x/notes/3/") for i in range(3)]
    chunks.append(_chunk("p9", f"{name} - 5", "https://cs50.harvard.edu/x/notes/5/"))
    records = _records(chunks, resources)
    assert [(r.title, r.count) for r in records] == [(f"{name} · Lecture 3", 3), (f"{name} · Lecture 5", 1)]
    assert _part_label("6d1ae5278d02bbecb5c4428928b24194_MIT6_006S20_lec3.pdf", None) == "Lecture 3"
    assert _part_label("main_notes.pdf", None) == "Main notes"
    assert _part_label("index.html", "https://d2l.ai/chapter_introduction/index.html") == "Introduction"
