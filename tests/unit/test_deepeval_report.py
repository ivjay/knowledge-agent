"""DeepEval report (offline): test cases from a seeded store opened
read-only, judged by fake DeepEvalBaseLLMs returning canned JSON; the
agreement math; the dry run; the report files. No network, no Claude."""

from __future__ import annotations

import json
import sqlite3

import pytest

from qa_agent.evals import judge_report as R
from qa_agent.evals import judges as J
from tests.unit.deepeval_seed import QUESTIONS, seed_judge_db

ALL = {J.GEMINI, J.GROQ, J.OPENROUTER, J.HAIKU}


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3.5-super-vl:free")
    monkeypatch.setenv("OPENROUTER_USAGE_PATH", str(tmp_path / "or.json"))


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    path = tmp_path_factory.mktemp("judge") / "qa.db"
    ids = seed_judge_db(path)
    return path, ids


@pytest.fixture
def conn(seeded):
    c = R.open_readonly(seeded[0])
    yield c
    c.close()


def _cases(conn, ids, keys=("claude", "gemini", "groq", "abstain")):
    return R.load_cases(conn, [ids[k] for k in keys], QUESTIONS)


def test_the_store_is_opened_read_only(conn):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM runs")


def test_cases_are_built_from_stored_runs(conn, seeded):
    _, ids = seeded
    cases, skipped = _cases(conn, ids)
    by = {c.run_id: c for c in cases}
    claude = by[ids["claude"]]
    assert claude.question.startswith("How does the transformer")
    assert "[" in claude.answer
    # cited passages only as retrieval_context, every retrieved passage as context
    assert len(claude.retrieval_context) == 2 and len(claude.context) == 3
    assert claude.retrieval_context[0].startswith("[") and "Attention Is All You Need" in claude.retrieval_context[0]
    assert claude.writer_models == ["claude-opus-5-5"] and claude.writer_families == ["claude"]
    assert claude.question_id == "q01" and claude.expected_source == "expected_title"
    assert "Attention Is All You Need" in claude.expected_output
    assert claude.checker["passed"] is True and claude.checker["faithfulness"] == 1.0
    assert claude.human == "wrong"
    gemini = by[ids["gemini"]]
    assert gemini.writer_families == ["google"] and gemini.expected_output is None
    assert gemini.human == "correct"
    assert [s["run_id"] for s in skipped] == [ids["abstain"]]
    assert "not answered" in skipped[0]["reason"]


def test_selection_by_last_eval_run_and_ids(conn, seeded):
    _, ids = seeded
    assert R.select_run_ids(conn, eval_run_id="eval-x") == [ids["claude"]]
    assert R.select_run_ids(conn, run_ids=[ids["groq"], ids["groq"]]) == [ids["groq"]]
    newest = R.select_run_ids(conn, last=2)
    assert len(newest) == 2 and ids["abstain"] not in newest


def test_test_case_carries_every_field(conn, seeded):
    _, ids = seeded
    case = _cases(conn, ids, ("claude",))[0][0]
    tc = case.test_case()
    assert tc.input == case.question and tc.actual_output == case.answer
    assert tc.retrieval_context == case.retrieval_context and tc.context == case.context
    assert tc.expected_output == case.expected_output


# --- fake judges ----------------------------------------------------------------


def _fake_factory(verdict_by_key: dict[str, str], score_by_key: dict[str, int], made: list):
    def make(spec, forbidden):
        assert spec.family not in forbidden
        made.append((spec.key, frozenset(forbidden)))
        v = verdict_by_key.get(spec.key, "yes")
        return J.canned_judge(spec.key, answers={
            "Verdicts": {"verdicts": [{"verdict": v, "reason": f"{spec.key} says {v}"}]},
            "ReasonScore": {"score": score_by_key.get(spec.key, 9), "reason": f"{spec.key} rubric"},
            "FaithfulnessScoreReason": {"reason": f"{spec.key} faithfulness reason"},
        })
    return make


def _run(conn, ids, **kw):
    cases, skipped = _cases(conn, ids)
    made: list = []
    factory = _fake_factory(kw.pop("verdicts", {}), kw.pop("scores", {}), made)
    report = R.run_report(cases, judge_factory=factory, available=kw.pop("available", ALL), **kw)
    report["skipped_runs"] = skipped
    return report, made


def test_report_judges_across_families(conn, seeded):
    _, ids = seeded
    report, made = _run(conn, ids, verdicts={J.OPENROUTER: "no"}, scores={J.OPENROUTER: 2})
    by = {c["run_id"]: c for c in report["cases"]}
    assert by[ids["claude"]]["judges"] == [J.GEMINI, J.OPENROUTER]
    assert by[ids["gemini"]]["judges"] == [J.HAIKU, J.GROQ]
    assert by[ids["groq"]]["judges"] == [J.HAIKU, J.GEMINI]
    for key, forbidden in made:
        assert J.judge_spec(key).family not in forbidden
    claude_case = by[ids["claude"]]
    gem = claude_case["results"][J.GEMINI]
    assert set(gem) == set(R.METRIC_ORDER)
    assert gem[R.FAITHFULNESS]["score"] == 1.0 and gem[R.FAITHFULNESS]["success"] is True
    assert gem[R.RUBRIC]["score"] == pytest.approx(0.9)
    nem = claude_case["results"][J.OPENROUTER]
    assert nem[R.FAITHFULNESS]["success"] is False
    assert nem[R.FAITHFULNESS]["reason"] == "openrouter faithfulness reason"
    assert claude_case["verdicts"] == {J.GEMINI: True, J.OPENROUTER: False}
    # no expected answer for the Gemini-written run: precision and recall skipped, said once
    gres = by[ids["gemini"]]["results"][J.HAIKU]
    assert "no expected answer" in gres[R.CONTEXTUAL_PRECISION]["skipped"]
    skipped = {s["metric"]: s for s in report["skipped_metrics"]}
    assert skipped[R.CONTEXTUAL_RECALL]["cases"] == 2
    assert report["judges"][J.HAIKU]["paid"] is True
    assert report["skipped_runs"][0]["run_id"] == ids["abstain"]


def test_agreement_tables(conn, seeded):
    _, ids = seeded
    report, _ = _run(conn, ids, verdicts={J.OPENROUTER: "no"}, scores={J.OPENROUTER: 2})
    ag = report["agreement"]
    gem_vs_or = [r for r in ag["judge_vs_judge"]
                 if {r["judge_a"], r["judge_b"]} == {J.GEMINI, J.OPENROUTER} and r["metric"] == R.FAITHFULNESS]
    assert gem_vs_or and gem_vs_or[0]["n"] == 1 and gem_vs_or[0]["rate"] == 0.0
    assert gem_vs_or[0]["mean_abs_score_diff"] == 1.0
    checker = {r["judge"]: r for r in ag["judge_vs_checker"]}
    assert checker[J.OPENROUTER]["rate"] == 0.0 and checker[J.GEMINI]["rate"] == 1.0
    assert checker[J.HAIKU]["faithfulness_mean_abs_diff"] == pytest.approx(0.1)  # gemini run: 0.8 vs 1.0
    human = {r["judge"]: r for r in ag["judge_vs_human"]}
    # claude run: human "wrong" -> Gemini passed (disagree), Nemotron failed (agree)
    assert human[J.GEMINI]["rate"] == 0.0 and human[J.OPENROUTER]["rate"] == 1.0
    assert human[J.GEMINI]["table"] == {"wrong": {"judge_pass": 1, "judge_fail": 0}}
    kinds = [d["kind"] for d in report["disagreements"]]
    assert kinds[0] == "judges_vs_human" and "judge_vs_judge" in kinds
    first = report["disagreements"][0]
    assert first["run_id"] == ids["claude"] and "human said wrong" in first["detail"]


def test_cohen_kappa_and_agreement_math():
    assert R.cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert R.cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert R.cohen_kappa([True, True], [True, True]) is None
    assert R.cohen_kappa([], []) is None
    # 3 of 4 agree; pa=0.5, pb=0.75 -> pe=0.5 -> kappa=0.5
    assert R.cohen_kappa([True, True, False, False], [True, True, True, False]) == 0.5
    a = R.agreement([(True, True), (False, True)])
    assert a == {"n": 2, "agree": 1, "rate": 0.5, "kappa": 0.0}
    assert R.human_pass("correct") is True and R.human_pass("partly_correct") is False
    assert R.human_pass(None) is None


def test_judge_verdict_uses_core_metrics_only():
    per = {R.FAITHFULNESS: {"success": True}, R.ANSWER_RELEVANCY: {"success": True},
           R.RUBRIC: {"success": True}, R.HALLUCINATION: {"success": False},
           R.CONTEXTUAL_PRECISION: {"skipped": "x"}}
    assert R.judge_verdict(per) is True
    per[R.RUBRIC] = {"success": False}
    assert R.judge_verdict(per) is False
    assert R.judge_verdict({R.HALLUCINATION: {"success": True}}) is None


def test_quota_stop_skips_the_judge_and_reroutes(conn, seeded):
    _, ids = seeded
    budget = J.JudgeBudget(max_calls={J.HAIKU: 0})

    calls = {"n": 0}

    def factory(spec, forbidden):
        judge = J.canned_judge(spec.key)
        if spec.key == J.HAIKU:
            orig = judge.generate

            def gen(prompt, schema=None, **kw):
                budget.check(spec)  # what QAJudge does before every call
                calls["n"] += 1
                return orig(prompt, schema, **kw)
            judge.generate = gen
        return judge

    cases, _ = _cases(conn, ids, ("gemini", "groq"))
    report = R.run_report(cases, judge_factory=factory, available=ALL, budget=budget)
    first, second = report["cases"]
    assert calls["n"] == 0
    assert first["judges"] == [J.HAIKU, J.GROQ]
    assert all("judge stopped" in r.get("skipped", "") or "no expected" in r.get("skipped", "")
               for r in first["results"][J.HAIKU].values())
    assert second["judges"] == [J.GEMINI, J.OPENROUTER]  # Haiku stopped: two free judges instead
    assert report["judges"][J.HAIKU]["stopped"].startswith("call cap of 0")


def test_a_bad_judge_reply_is_an_error_not_a_crash(conn, seeded):
    _, ids = seeded

    def factory(spec, forbidden):
        return J.canned_judge(spec.key, answers={"Truths": lambda p: (_ for _ in ()).throw(ValueError("bad json"))})

    cases, _ = _cases(conn, ids, ("claude",))
    report = R.run_report(cases, judge_factory=factory, available=ALL, metrics=[R.FAITHFULNESS])
    res = report["cases"][0]["results"][J.GEMINI][R.FAITHFULNESS]
    assert res["error"].startswith("ValueError")


def test_dry_run_counts_calls_and_claude_cost_without_calling(conn, seeded):
    _, ids = seeded
    cases, skipped = _cases(conn, ids)
    plan = R.plan_report(cases, ALL)
    assert plan["calls"][J.GEMINI] > 0 and plan["calls"][J.HAIKU] > 0
    # Claude only judges the two free-written answers
    per_case = {r["run_id"]: r for r in plan["cases"]}
    assert not any("haiku" in j for j in per_case[ids["claude"]]["judges"])
    assert 0 < plan["claude_usd_estimate"] < 0.1
    assert plan["no_expected"] == 2
    text = R.format_plan(plan, skipped)
    assert "Estimated Claude cost: $" in text and "skipped" in text
    no_claude = R.plan_report(cases, ALL, allow_claude=False)
    assert no_claude["claude_usd_estimate"] == 0 and J.HAIKU not in no_claude["calls"]


def test_calls_for_matches_deepeval(conn, seeded):
    """The dry run's call counts are what the metrics really make."""
    _, ids = seeded
    case = _cases(conn, ids, ("claude",))[0][0]
    for name in R.METRIC_ORDER:
        judge = J.canned_judge()
        R.measure_one(R.build_metric(name, judge), case)
        assert len(judge.calls) == R.calls_for(name, case), name


def test_report_files(conn, seeded, tmp_path):
    _, ids = seeded
    report, _ = _run(conn, ids, verdicts={J.OPENROUTER: "no"})
    report["selection"] = "test"
    jpath, mpath = R.write_report(report, tmp_path / "reports")
    assert jpath.name.startswith("deepeval-") and jpath.suffix == ".json"
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert data["kind"] == "deepeval" and len(data["cases"]) == 3
    md = mpath.read_text(encoding="utf-8")
    for heading in ("## Judges", "## Judge vs judge", "## Judges vs our checker",
                    "## Judges vs human answer review", "## Disagreements to read", "## Runs not judged"):
        assert heading in md, heading
    j2, _ = R.write_report(report, tmp_path / "reports")
    assert j2 != jpath


# --- the command line -----------------------------------------------------------


def _cli():
    import importlib.util

    from qa_agent.config import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location("deepeval_report_cli", PROJECT_ROOT / "evals" / "deepeval_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_dry_run_calls_nothing_and_writes_nothing(seeded, tmp_path, monkeypatch, capsys):
    path, ids = seeded
    monkeypatch.setenv("GOOGLE_AI_KEY", "test-not-a-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-key")
    before = path.read_bytes()

    def boom(*a, **k):
        raise AssertionError("a dry run must not build a judge")

    monkeypatch.setattr(J, "build_model", boom)
    out = _cli().main(["--db", str(path), "--dry-run", "--out-dir", str(tmp_path / "r"), "--last", "5"])
    text = capsys.readouterr().out
    assert "dry run" in text and "Estimated Claude cost: $0.0000" in text  # Claude is off in tests
    assert out["plan"]["total_calls"] > 0
    assert not (tmp_path / "r").exists()
    assert path.read_bytes() == before


def test_cli_runs_with_fake_judges_and_writes_the_report(seeded, tmp_path, monkeypatch, capsys):
    path, ids = seeded
    monkeypatch.setenv("GOOGLE_AI_KEY", "test-not-a-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-key")
    monkeypatch.setattr(R, "default_judge_factory",
                        lambda budget: (lambda spec, forbidden: J.canned_judge(spec.key)))
    cli = _cli()
    report = cli.main(["--db", str(path), "--run-ids", ids["claude"], ids["abstain"],
                       "--metrics", "faithfulness,cited_candid_abstains", "--out-dir", str(tmp_path / "r")])
    assert [c["judges"] for c in report["cases"]] == [[J.GEMINI, J.GROQ]]
    assert report["skipped_runs"][0]["run_id"] == ids["abstain"]
    files = sorted(p.suffix for p in (tmp_path / "r").iterdir())
    assert files == [".json", ".md"]
    assert "Report:" in capsys.readouterr().out


def test_a_run_with_no_known_writer_is_not_judged(tmp_path):
    """No draft model recorded, or an id no family rule knows: the writer
    might be Claude (or any judge's family), so no judge is called."""
    from qa_agent.evidence.store import EvidenceStore
    from tests.unit.deepeval_seed import _answered

    db = tmp_path / "unknown.db"
    store = EvidenceStore(db_path=db)
    try:
        none_id = _answered(store, "What is attention in neural networks?", None, "claude-haiku-5-5")
        odd_id = _answered(store, "Why does attention scale with sequence length?", "mystery-model-9",
                           "claude-haiku-5-5")
    finally:
        store.close()
    c = R.open_readonly(db)
    try:
        cases, _ = R.load_cases(c, [none_id, odd_id], QUESTIONS)
    finally:
        c.close()
    assert [case.writer_families for case in cases] == [["unknown"], ["unknown"]]

    def never(spec, forbidden):
        raise AssertionError(f"judge {spec.key} built for an unknown writer")

    report = R.run_report(cases, judge_factory=never, available=ALL)
    for case in report["cases"]:
        assert case["judges"] == [] and case["results"] == {}
        assert "unknown" in case["routing_note"]
    plan = R.plan_report(cases, ALL)
    assert plan["total_calls"] == 0 and plan["claude_usd_estimate"] == 0
    assert all("unknown" in r["note"] for r in plan["cases"])


def test_dry_run_warns_when_a_judge_would_pass_its_cap(conn, seeded):
    _, ids = seeded
    cases, skipped = _cases(conn, ids)
    plan = R.plan_report(cases, ALL, max_calls={**J.DEFAULT_MAX_CALLS, J.GEMINI: 3})
    assert plan["over_cap"] == {J.GEMINI: 3}
    text = R.format_plan(plan, skipped)
    assert "gemini would pass its cap of 3" in text
    assert R.plan_report(cases, ALL)["over_cap"] == {}
