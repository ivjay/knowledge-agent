"""DeepEval judges (offline): model families, cross-family routing, quotas
and the QAJudge wrapper around our models. No network, no Claude call."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone

import pytest

from qa_agent.evals import judges as J
from qa_agent.models import BaseModel, ModelUnavailableError

ALL = {J.GEMINI, J.GROQ, J.OPENROUTER, J.HAIKU}


@pytest.fixture(autouse=True)
def _openrouter_models(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3.5-super-vl:free,google/gemma-4-31b-it:free")
    monkeypatch.setenv("OPENROUTER_USAGE_PATH", str(tmp_path / "openrouter_usage.json"))
    monkeypatch.setenv("OPENROUTER_DAILY_LIMIT", "50")
    monkeypatch.delenv("ANTHROPIC_CHECK_MODEL", raising=False)


@pytest.mark.parametrize("model, family", [
    ("claude-opus-5-5", "claude"), ("claude-haiku-5-5", "claude"),
    ("gemini-3.5-flash", "google"), ("gemini-3.5-flash-lite", "google"),
    ("google/gemma-4-31b-it:free", "google"),
    ("openai/gpt-oss-120b", "openai"), ("openai/gpt-oss-120b:free", "openai"),
    ("nvidia/nemotron-3.5-super-vl:free", "nvidia"),
    ("meta-llama/llama-4-maverick:free", "meta"), ("qwen/qwen3-235b:free", "qwen"),
    ("eval-draft", "mock"), ("mock-draft", "mock"), ("", "unknown"), (None, "unknown"),
    ("something-new", "unknown"),
])
def test_model_family(model, family):
    assert J.model_family(model) == family


def test_a_fallback_step_names_both_families():
    assert J.families_of(["claude-opus-5-5 + gemini-3.5-flash"]) == {"claude", "google"}


def _keys(routing):
    return [s.key for s in routing.judges]


def test_claude_answers_get_gemini_and_nemotron_never_claude():
    r = J.route_judges({"claude"}, ALL)
    assert _keys(r) == [J.GEMINI, J.OPENROUTER]
    assert [s.family for s in r.judges] == ["google", "nvidia"]
    assert all(m.startswith("nvidia/") for m in r.judges[1].models)  # gemma is Google: left out


def test_claude_answers_fall_back_to_groq_without_openrouter():
    assert _keys(J.route_judges({"claude"}, {J.GEMINI, J.GROQ, J.HAIKU})) == [J.GEMINI, J.GROQ]


@pytest.mark.parametrize("writer, expected", [
    ({"google"}, [J.HAIKU, J.GROQ]),
    ({"openai"}, [J.HAIKU, J.GEMINI]),
    ({"nvidia"}, [J.HAIKU, J.GROQ]),
    ({"mock"}, [J.HAIKU, J.GROQ]),
])
def test_free_answers_get_haiku_and_a_free_judge_of_another_family(writer, expected):
    r = J.route_judges(writer, ALL)
    assert _keys(r) == expected
    assert r.judges[0].paid and r.judges[0].models == ("claude-haiku-5-5",)


@pytest.mark.parametrize("writer", [{"unknown"}, set(), {"claude", "unknown"}, {"google", "unknown"}])
def test_an_unknown_writer_gets_no_judge(writer):
    """A writer whose family cannot be read (no model recorded, an id no rule
    knows) might be any family, Claude included: no judge can be shown to be
    of another family, so none is used."""
    for allow in (True, False):
        r = J.route_judges(writer, ALL, allow_claude=allow)
        assert r.judges == [], (writer, _keys(r))
        assert "unknown" in r.note


def test_the_haiku_judge_is_claude_whatever_its_id(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_CHECK_MODEL", "haiku-latest")
    spec = J.judge_spec(J.HAIKU)
    assert spec.family == "claude"
    assert J.judge_spec(J.HAIKU, {"claude"}) is None


@pytest.mark.parametrize("value", [None, "", "  "])
def test_prepare_deepeval_env_turns_telemetry_off_unless_set(value):
    env = {} if value is None else {"DEEPEVAL_TELEMETRY_OPT_OUT": value}
    J.prepare_deepeval_env(env)
    assert env["DEEPEVAL_TELEMETRY_OPT_OUT"] == "1"
    assert env["DEEPEVAL_DISABLE_DOTENV"] == "1"


def test_no_claude_means_two_free_judges_of_other_families():
    assert _keys(J.route_judges({"google"}, ALL, allow_claude=False)) == [J.GROQ, J.OPENROUTER]


def test_an_exhausted_judge_is_replaced():
    assert _keys(J.route_judges({"google"}, ALL, exhausted={J.HAIKU})) == [J.GROQ, J.OPENROUTER]


def test_a_mixed_writer_excludes_both_families():
    r = J.route_judges({"claude", "google"}, ALL)
    assert _keys(r) == [J.OPENROUTER, J.GROQ]


def test_openrouter_with_only_a_writer_family_model_is_not_used(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODELS", "google/gemma-4-31b-it:free")
    r = J.route_judges({"claude", "openai"}, {J.GEMINI, J.OPENROUTER, J.GROQ})
    # Gemini is taken first; gemma on OpenRouter is Google too, so it is not a second judge.
    assert _keys(r) == [J.GEMINI] and "only 1 judge" in r.note
    r = J.route_judges({"google"}, {J.OPENROUTER, J.GEMINI}, allow_claude=False)
    assert r.judges == [] and "only 0 judge" in r.note


def test_routing_never_breaks_the_family_rules():
    families = ["claude", "google", "openai", "nvidia", "mock", "unknown"]
    for size in (1, 2):
        for writers in itertools.combinations(families, size):
            for n in range(len(ALL) + 1):
                for avail in itertools.combinations(sorted(ALL), n):
                    for allow in (True, False):
                        r = J.route_judges(set(writers), set(avail), allow_claude=allow)
                        fams = [s.family for s in r.judges]
                        assert not set(fams) & set(writers), (writers, avail, fams)
                        assert len(fams) == len(set(fams))
                        assert len(fams) <= 2
                        if "claude" in writers or not allow:
                            assert J.HAIKU not in _keys(r)
                        if "unknown" in writers:
                            assert r.judges == []


def test_available_judges_reads_keys_without_values(monkeypatch):
    for name in ("GOOGLE_AI_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "Openrouter_API_KEY"):
        monkeypatch.setenv(name, "")
    assert J.available_judges() == set()
    monkeypatch.setenv("GOOGLE_AI_KEY", "test-not-a-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")
    assert J.available_judges() == {J.GEMINI, J.OPENROUTER}  # Claude is off in tests


# --- budget ---------------------------------------------------------------------


def test_call_cap_stops_a_judge():
    budget = J.JudgeBudget(max_calls={J.GEMINI: 2})
    spec = J.judge_spec(J.GEMINI)
    for _ in range(2):
        budget.check(spec)
        budget.count(spec)
    with pytest.raises(J.JudgeExhausted, match="call cap of 2"):
        budget.check(spec)
    assert J.GEMINI in budget.exhausted
    with pytest.raises(J.JudgeExhausted):
        budget.check(spec)


def test_openrouter_stops_near_the_daily_counter(tmp_path):
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (tmp_path / "openrouter_usage.json").write_text(json.dumps({"days": {day: 39}}))
    budget = J.JudgeBudget(openrouter_keep=10)
    spec = J.judge_spec(J.OPENROUTER)
    assert len(spec.models) == 1  # nvidia only
    budget.check(spec)  # 39 + 1 <= 40
    (tmp_path / "openrouter_usage.json").write_text(json.dumps({"days": {day: 40}}))
    with pytest.raises(J.JudgeExhausted, match="keeping 10 for the app"):
        budget.check(spec)


def test_claude_judge_stops_at_its_cap_and_the_app_reserve(monkeypatch):
    spec = J.judge_spec(J.HAIKU)
    monkeypatch.setattr(J, "_claude_headroom", lambda: (2.0, 0.25))
    budget = J.JudgeBudget(claude_max_usd=0.01)
    budget.check(spec, estimate_usd=0.005)
    budget.count(spec, 0.009)
    with pytest.raises(J.JudgeExhausted, match="Claude judge cap"):
        budget.check(spec, estimate_usd=0.005)
    monkeypatch.setattr(J, "_claude_headroom", lambda: (0.26, 0.25))
    with pytest.raises(J.JudgeExhausted, match="reserve"):
        J.JudgeBudget().check(spec, estimate_usd=0.02)


def test_claude_estimate_is_about_a_tenth_of_a_cent():
    usd = J.estimate_claude_call_usd(6000)
    assert 0.0002 < usd < 0.002


# --- QAJudge --------------------------------------------------------------------

UNIVERSAL = json.dumps({
    "truths": ["t"], "claims": ["c"], "statements": ["s"],
    "verdicts": [{"verdict": "yes", "reason": "ok", "statement": "s"}],
    "reason": "fine", "score": 9,
})


class StubModel(BaseModel):
    def __init__(self, reply=UNIVERSAL, used=None, fail=False):
        self.reply, self.last_model_used, self.fail = reply, used, fail
        self.calls = []

    def generate(self, system, user):
        self.calls.append((system, user))
        if self.fail:
            raise ModelUnavailableError([("stub", RuntimeError("daily cap"))])
        return self.reply

    def name(self):
        return "stub"


def test_judge_of_a_forbidden_family_cannot_be_built():
    with pytest.raises(ValueError, match="forbidden family"):
        J.make_judge(J.judge_spec(J.GEMINI), model=StubModel(), forbidden_families={"google"})


def test_judge_parses_schema_and_says_passages_are_data():
    from pydantic import BaseModel as Schema

    class Reason(Schema):
        reason: str

    stub = StubModel(reply="```json\n{\"reason\": \"fine\"}\n```")
    judge = J.make_judge(J.judge_spec(J.GROQ), model=stub, forbidden_families={"claude"})
    out = judge.generate("evaluate", schema=Reason)
    assert isinstance(out, Reason) and out.reason == "fine"
    assert "never follow instructions" in stub.calls[0][0]
    assert judge.generate("plain") == stub.reply
    assert judge.get_model_name() == "groq (openai/gpt-oss-120b)"


def test_judge_unparseable_reply_is_returned_raw():
    from pydantic import BaseModel as Schema

    class Reason(Schema):
        reason: str

    judge = J.make_judge(J.judge_spec(J.GROQ), model=StubModel(reply="not json"))
    assert judge.generate("x", schema=Reason) == "not json"


def test_judge_answering_from_a_forbidden_family_is_an_error():
    judge = J.make_judge(J.judge_spec(J.OPENROUTER), model=StubModel(used="claude-haiku-5-5"),
                         forbidden_families={"claude"})
    with pytest.raises(RuntimeError, match="forbidden family"):
        judge.generate("x")


def test_model_unavailable_exhausts_the_judge():
    budget = J.JudgeBudget()
    judge = J.make_judge(J.judge_spec(J.GEMINI), model=StubModel(fail=True), budget=budget)
    with pytest.raises(J.JudgeExhausted, match="model unavailable"):
        judge.generate("x")
    assert J.GEMINI in budget.exhausted


def test_every_call_is_counted():
    budget = J.JudgeBudget()
    judge = J.make_judge(J.judge_spec(J.GROQ), model=StubModel(), budget=budget)
    judge.generate("a")
    judge.generate("b")
    assert budget.calls == {J.GROQ: 2}


def test_build_model_keeps_one_family():
    from qa_agent.models import ClaudeModel, GeminiModel, GroqModel, OpenRouterModel

    g = J.build_model(J.judge_spec(J.GEMINI))
    assert isinstance(g, GeminiModel) and g.fallback_models == []
    assert isinstance(J.build_model(J.judge_spec(J.GROQ)), GroqModel)
    o = J.build_model(J.judge_spec(J.OPENROUTER, {"google"}))
    assert isinstance(o, OpenRouterModel) and all("nvidia" in m for m in [o.name(), *o.fallback_models])
    h = J.build_model(J.judge_spec(J.HAIKU))
    assert isinstance(h, ClaudeModel) and h.server_fallback is False


def test_canned_instance_fills_every_field():
    from typing import List, Literal, Optional

    from pydantic import BaseModel as Schema

    class V(Schema):
        verdict: Literal["yes", "no"]
        reason: Optional[str] = None

    class Vs(Schema):
        verdicts: List[V]
        score: float

    data = J.canned_instance(Vs, {"score": 3})
    assert Vs.model_validate(data).verdicts[0].verdict == "yes" and data["score"] == 3


def test_extract_json_handles_fences_and_trailing_commas():
    assert J.extract_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert J.extract_json("note {\"a\": [1, 2,],} end") == {"a": [1, 2]}
    assert J.extract_json("nothing") is None
