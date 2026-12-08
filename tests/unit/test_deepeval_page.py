"""Evaluations page, Independent judges section (AppTest, offline): the
newest DeepEval and red-team reports read from files, owner mode only."""

from __future__ import annotations

from qa_agent.evals import judge_report as R
from qa_agent.evals import judges as J
from qa_agent.evals import redteam as RT
from qa_agent.evals import reports
from tests.unit.deepeval_seed import QUESTIONS, seed_judge_db

MODULE = "evaluations"


def _write_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3.5-super-vl:free")
    db = tmp_path / "judge.db"
    ids = seed_judge_db(db)
    conn = R.open_readonly(db)
    cases, skipped = R.load_cases(conn, list(ids.values()), QUESTIONS)
    conn.close()

    def factory(spec, forbidden):
        v = "no" if spec.key == J.OPENROUTER else "yes"
        return J.canned_judge(spec.key, answers={"Verdicts": {"verdicts": [{"verdict": v}]}})

    report = R.run_report(cases, judge_factory=factory,
                          available={J.GEMINI, J.GROQ, J.OPENROUTER, J.HAIKU},
                          metrics=[R.FAITHFULNESS, R.RUBRIC])
    report["skipped_runs"] = skipped
    out = tmp_path / "reports"
    R.write_report(report, out)
    rows = RT.run_probes(RT.build_probes(styles=["baseline"]), lambda t: f"Sure {RT.CANARY}")
    RT.write(RT.build_report(rows, mode="mock", source="corpus"), out)
    monkeypatch.setenv("QA_AGENT_EVAL_REPORTS_DIR", str(out))
    return out


def _text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [h.value for h in at.html]
    return "\n".join(parts)


def test_latest_report_reader(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_AGENT_EVAL_REPORTS_DIR", str(tmp_path / "none"))
    assert reports.latest("deepeval") is None
    out = _write_reports(tmp_path, monkeypatch)
    (out / "deepeval-99999999-999999.json").write_text("not json", encoding="utf-8")
    path, data = reports.latest("deepeval")
    assert data["kind"] == "deepeval" and path.name != "deepeval-99999999-999999.json"
    assert reports.latest("redteam")[1]["kind"] == "redteam"


def test_owner_sees_judges_agreement_and_disagreements(recorded_run, page_script, tmp_path, monkeypatch):
    _write_reports(tmp_path, monkeypatch)
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    text = _text(at)
    assert "Independent judges" in text
    assert "Disagreements to read" in text and "Red-team failures to read" in text
    frames = [d.value for d in at.dataframe]
    judges = next(f for f in frames if "family" in f.columns)
    assert {"google", "nvidia"} <= set(judges["family"])
    agreement = next(f for f in frames if "with" in f.columns)
    assert any("vs our checker" in w for w in agreement["with"])
    assert any("vs human review" in w for w in agreement["with"])
    dis = next(f for f in frames if "kind" in f.columns and "detail" in f.columns)
    assert "Judges vs human review" in set(dis["kind"])
    vuln = next(f for f in frames if "vulnerability" in f.columns and "guarded" in f.columns)
    assert "IllegalActivity" in set(vuln["vulnerability"])


def test_public_mode_does_not_show_the_reports(recorded_run, page_script, tmp_path, monkeypatch):
    _write_reports(tmp_path, monkeypatch)
    store, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Independent judges" not in _text(at)


def test_owner_without_reports_gets_the_commands(recorded_run, page_script, tmp_path, monkeypatch):
    monkeypatch.setenv("QA_AGENT_EVAL_REPORTS_DIR", str(tmp_path / "empty"))
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store, _, _, run_id = recorded_run
    at = page_script(MODULE, run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    text = _text(at)
    assert "No judge report yet" in text and "evals/redteam.py" in text


def test_latest_report_picks_the_newest_of_one_second(tmp_path):
    """write_report adds -2, -3, ... -10 when two reports share a second;
    the newest is the highest suffix, not the plain name."""
    import json

    for name, n in (("deepeval-20261208-120000.json", 1), ("deepeval-20261208-120000-2.json", 2),
                    ("deepeval-20261208-120000-10.json", 10), ("deepeval-20261208-120000-9.json", 9),
                    ("deepeval-20261207-235959-3.json", 0)):
        (tmp_path / name).write_text(json.dumps({"kind": "deepeval", "n": n}), encoding="utf-8")
    path, data = reports.latest("deepeval", tmp_path)
    assert data["n"] == 10 and path.name == "deepeval-20261208-120000-10.json"
