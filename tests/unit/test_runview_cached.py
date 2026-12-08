"""evidence.runview.load_run follows runs.cached_from: a run served from the
answer cache renders with its source run's passages, claims and steps,
while its own row (status, cost 0, started_at, review) stays its own."""

from __future__ import annotations

from qa_agent.evidence import answer_cache as ac
from qa_agent.evidence.runview import load_run


def _serve(store, source_id: str) -> str:
    source = store.get_run(source_id)
    entry = {"key": ac.normalize_question(source["question"]), "run_id": source_id,
             "status": source["status"], "question": source["question"]}
    new = store.create_run(source["question"], mode="live", origin="manual")
    ac.serve(store, new, entry)
    return new


def test_served_run_loads_the_source_process_record(recorded_run):
    store, _index, _prompts, source_id = recorded_run
    new = _serve(store, source_id)
    source = load_run(store, source_id)
    view = load_run(store, new)

    assert view.run_id == new and view.cached_from == source_id
    assert source.cached_from is None
    assert view.status == "answered" and view.cost_usd == 0.0
    assert view.answer == source.answer and view.answer_passage_ids == source.answer_passage_ids
    assert [s.node for s in view.steps] == [s.node for s in source.steps]
    assert [p.id for p in view.passages] == [p.id for p in source.passages]
    assert [p.id for p in view.passages if p.cited] == [p.id for p in source.passages if p.cited]
    assert view.claims == source.claims and view.final_check == source.final_check
    assert view.models == source.models and not view.is_legacy
    assert view.to_json()["cached_from"] == source_id


def test_a_missing_source_run_leaves_the_served_run_bare(recorded_run):
    store = recorded_run.store
    new = store.create_run("A run whose source is gone", mode="live", origin="manual")
    store._conn.execute("UPDATE runs SET cached_from = 'nope' WHERE id = ?", (new,))
    store.finish_run(new, "answered", answer="An answer.", cost_usd=0.0)
    view = load_run(store, new)
    assert view.cached_from == "nope" and view.answer == "An answer." and view.steps == []
