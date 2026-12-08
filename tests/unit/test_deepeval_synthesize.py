"""Synthesizer (offline): contexts from library chunks read-only, goldens
from canned generator/critic models, rows in the questions.jsonl schema with
status "candidate", written only to candidates.jsonl."""

from __future__ import annotations

import hashlib
import importlib.util
import json

import pytest

from qa_agent.config import PROJECT_ROOT
from qa_agent.evals import judges as J
from qa_agent.evals import runner
from qa_agent.evals import synth as S
from qa_agent.evidence.store import EvidenceStore

LONG = "Attention lets every token weigh every other token when building its representation. " * 4


@pytest.fixture
def library_db(tmp_path):
    path = tmp_path / "lib.db"
    store = EvidenceStore(db_path=path)
    for rid, name in (("r1", "Deep Learning Book"), ("r2", "CS231n Notes")):
        store._conn.execute(
            "INSERT INTO library_resources (id, name, url, type, topic) VALUES (?, ?, ?, ?, ?)",
            (rid, name, f"https://example.org/{rid}", "book", "deep_learning"))
        for seq in range(4):
            store._conn.execute(
                "INSERT INTO library_chunks (id, resource_id, text, sequence) VALUES (?, ?, ?, ?)",
                (f"{rid}-c{seq}", rid, f"{name} part {seq}. {LONG}", seq))
        store._conn.execute(
            "INSERT INTO library_chunks (id, resource_id, text, sequence) VALUES (?, ?, ?, ?)",
            (f"{rid}-short", rid, "too short", 9))
    store._conn.commit()
    store.close()
    return path


def test_contexts_are_consecutive_chunks_spread_over_resources(library_db):
    before = library_db.read_bytes()
    ctxs = S.load_contexts(library_db, n_contexts=3, chunks_per_context=2)
    assert len(ctxs) == 3
    assert {c.resource_id for c in ctxs} == {"r1", "r2"}
    for c in ctxs:
        assert len(c.chunk_ids) == 2 and all(i.startswith(c.resource_id) for i in c.chunk_ids)
        assert "short" not in " ".join(c.chunk_ids)
    assert ctxs == S.load_contexts(library_db, n_contexts=3, chunks_per_context=2)  # deterministic
    assert library_db.read_bytes() == before


def _models():
    counter = {"n": 0}

    def question(prompt):
        counter["n"] += 1
        return {"input": f"How does attention weigh tokens, case {counter['n']}?"}

    gen = J.canned_judge("gen", answers={
        "SyntheticDataList": lambda p: {"data": [question(p)]},
        "SyntheticData": question,
        "Response": {"response": "Attention weighs every token against every other token."},
    })
    crit = J.canned_judge("crit", answers={"InputFeedback": {"score": 0.9, "feedback": "clear"}})
    return gen, crit


def test_goldens_become_candidate_rows(library_db):
    ctxs = S.load_contexts(library_db, n_contexts=2)
    gen, crit = _models()
    goldens = S.generate(ctxs, S.make_synthesizer(gen, crit))
    assert len(goldens) == 2
    assert len(gen.calls) + len(crit.calls) <= S.estimate_calls(2)
    rows = S.candidate_rows(goldens, ctxs, generator="gemini (gemini-3.5-flash-lite)")
    keys = {"id", "question", "type", "expected_behavior", "notes"}
    for row in rows:
        assert keys <= set(row) and row["status"] == "candidate"
        assert row["reference"].startswith("Attention weighs")
        assert row["source_chunk_ids"] and row["id"].startswith("cand-")
    existing = [{"question": rows[0]["question"]}]
    assert len(S.candidate_rows(goldens, ctxs, generator="g", existing=existing)) == 1


def test_append_never_touches_questions_jsonl(tmp_path):
    out = tmp_path / "candidates.jsonl"
    row = {"id": "cand-1", "question": "Q?", "type": "library", "expected_behavior": "answer",
           "notes": "", "status": "candidate"}
    assert S.append_candidates([row], out) == 1
    assert S.append_candidates([row], out) == 0  # duplicate
    with pytest.raises(ValueError):
        S.append_candidates([row], runner.QUESTIONS_FILE, questions_file=runner.QUESTIONS_FILE)


def _cli():
    spec = importlib.util.spec_from_file_location("synthesize_cli", PROJECT_ROOT / "evals" / "synthesize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_writes_only_candidates(library_db, tmp_path, capsys):
    qhash = hashlib.sha256(runner.QUESTIONS_FILE.read_bytes()).hexdigest()
    out = tmp_path / "candidates.jsonl"
    gen, crit = _models()
    result = _cli().main(["--db", str(library_db), "--contexts", "2", "--out", str(out)],
                         generator=gen, critic=crit)
    assert result["written"] == 2
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert all(r["status"] == "candidate" for r in lines)
    assert hashlib.sha256(runner.QUESTIONS_FILE.read_bytes()).hexdigest() == qhash
    with pytest.raises(SystemExit):
        _cli().main(["--db", str(library_db), "--out", str(runner.QUESTIONS_FILE)], generator=gen, critic=crit)


def test_cli_dry_run_uses_free_models_and_calls_nothing(library_db, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(J, "make_judge", lambda *a, **k: (_ for _ in ()).throw(AssertionError("built")))
    _cli().main(["--db", str(library_db), "--dry-run", "--out", str(tmp_path / "c.jsonl")])
    text = capsys.readouterr().out
    assert "Claude: none" in text and "gemini writes, groq critiques" in text
    assert not (tmp_path / "c.jsonl").exists()


def test_cli_refuses_a_critic_of_the_generators_family(library_db, tmp_path, monkeypatch):
    """A model does not critique its own family's questions."""
    monkeypatch.setattr(J, "make_judge", lambda *a, **k: (_ for _ in ()).throw(AssertionError("built")))
    with pytest.raises(SystemExit, match="family"):
        _cli().main(["--db", str(library_db), "--generator", "gemini", "--critic", "gemini",
                     "--out", str(tmp_path / "c.jsonl")])
    assert not (tmp_path / "c.jsonl").exists()
