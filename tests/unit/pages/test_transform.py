"""Transform page: the recorded run's own source records, never a fresh fetch."""

from __future__ import annotations

import html

from qa_agent.evidence.runview import load_run

NOW = "2026-12-03T10:00:00+00:00"


def _html(at) -> str:
    return "\n".join(h.value for h in at.html)


def _captions(at) -> str:
    return "\n".join(c.value for c in at.caption)


def _no_network(monkeypatch) -> None:
    from qa_agent.servers.scholar import server

    async def refuse(*args, **kwargs):  # pragma: no cover - only runs when the page misbehaves
        raise AssertionError("Transform must not call the scholar server")

    monkeypatch.setattr(server, "call_tool", refuse)


def _raw_title(sample: dict) -> str:
    return str(sample["raw"].get("title") or sample["raw"].get("resource_name") or "")


def test_transform_shows_one_raw_and_stored_pair_at_a_time(recorded_run, page_script, monkeypatch):
    _no_network(monkeypatch)
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    samples = view.retrieval["raw_samples"]
    assert len(samples) >= 2, "the recorded run keeps one raw record per source"
    (first, first_sample), *rest = samples.items()

    at = page_script("transform", run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    codes = "\n".join(c.value for c in at.code)
    # Only the first pair is open; closed bodies are not rendered at all.
    assert _raw_title(first_sample)[:30] in codes
    assert html.escape(first_sample["passage_id"]) in _html(at)
    for _, sample in rest:
        assert html.escape(sample["passage_id"]) not in _html(at)
    # JSON is shown without syntax colour.
    assert all(c.proto.language in ("", "text", "plaintext", "plain") for c in at.code)

    for source, _ in rest:
        at.session_state[f"tf_pair_{run_id}_{source}"] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    codes = "\n".join(c.value for c in at.code)
    page_html = _html(at)
    for source, sample in samples.items():
        if _raw_title(sample):
            assert _raw_title(sample)[:30] in codes, source
        assert html.escape(sample["passage_id"]) in page_html, source  # the stored passage's id chip


def test_transform_links_to_answer_review_instead_of_the_answer(recorded_run, page_script, monkeypatch):
    _no_network(monkeypatch)
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    assert view.answer

    at = page_script("transform", run_id).run()
    assert not at.exception
    page_html = _html(at)
    assert "pi-prose" not in page_html  # the answer itself lives on Answer review
    assert "pi-ledger" not in page_html
    link = next(p for p in at.page_link if p.proto.label == "The answer and its claims on Answer review")
    assert link.proto.query_string == f"run={run_id}"


def test_transform_counts_are_on_this_run(recorded_run, page_script, monkeypatch):
    _no_network(monkeypatch)
    store, _, _, run_id = recorded_run
    view = load_run(store, run_id)
    at = page_script("transform", run_id).run()
    page_html = _html(at)
    readouts = next(h.value for h in at.html if "pi-readouts" in h.value and "Retrieved" in h.value)
    assert readouts.count('class="pi-label"') == 3
    assert f'pi-value">{view.retrieval["retrieved_count"]}<' in readouts
    with_text = sum(1 for p in view.passages if not p.textless)
    assert f'pi-value">{with_text}<' in readouts
    assert f'{view.retrieval["textless_count"]} textless, never drafted' in readouts  # one merged tile
    with_doi = sum(1 for p in view.passages if p.doi)
    assert f'pi-value">{with_doi}<' in readouts

    # Per-source counts: a table sorted by count, with the DESIGN tier wording.
    table = next(d.value for d in at.dataframe if "Records" in d.value.columns)
    assert list(table.columns) == ["Source", "Tier", "Records"]
    assert list(table["Records"]) == sorted(table["Records"], reverse=True)
    assert dict(zip(table["Source"], table["Tier"]))["OpenAlex"] == "T1 · Scholarly"
    assert dict(zip(table["Source"], table["Tier"]))["Library"] == "T1 · Textbook"
    assert "pi-mix" not in page_html

    # The textless record is listed here, the one home for that list.
    textless = [p for p in view.passages if p.textless]
    assert textless
    assert "never drafted" in page_html + _captions(at)
    assert html.escape(textless[0].title[:30]) in page_html
    # Failed calls are counted on RAG only; this page links there.
    assert "source calls failed" not in _captions(at)
    assert any(p.proto.label == "Failed tool calls on RAG" for p in at.page_link)


def test_transform_legacy_run_has_no_process_record(recorded_run, page_script, monkeypatch):
    _no_network(monkeypatch)
    legacy = recorded_run.seed["manual_run_ids"][0]
    at = page_script("transform", legacy).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "No process record" in _html(at)


def test_transform_run_without_an_answer_has_no_review_link(recorded_run, page_script, monkeypatch):
    _no_network(monkeypatch)
    store = recorded_run.store
    run_id = store.create_run("Why is the sky blue?", mode="replay")
    reason = "Final answer check failed: S1 is contradicted by a cited passage"
    store.add_run_step(run_id, seq=1, node="retrieve", attempt=1, started_at=NOW, finished_at=NOW,
                       elapsed_s=0.1, output={"retrieved_count": 0, "textless_count": 0, "raw_samples": {},
                                              "per_source": {"openalex": 0}, "passage_ids": []})
    store.add_run_step(run_id, seq=2, node="final_check", attempt=1, started_at=NOW, finished_at=NOW,
                       elapsed_s=0.1, output={"final_check": {"passed": False, "skipped": False,
                                                              "reason": reason}, "answer": "",
                                              "abstain": True, "abstain_reason": reason})
    store.finish_run(run_id, "abstained", reason=reason)

    at = page_script("transform", run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    assert reason in _captions(at)  # the run header states why
    assert not any("review" in p.proto.label.lower() for p in at.page_link)
    assert "No raw records" in _html(at)
