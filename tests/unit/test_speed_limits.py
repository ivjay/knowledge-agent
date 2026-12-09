"""Speed fixes from the 2026-12-09 live check.

Claude tier: the Haiku support_all call stopped at max_tokens=3000 twice
(Langfuse: 612 text + 2,388 thinking tokens, and 1,476 + 1,524), so verify
fell back to one call per claim (~24 s). Now the check prompts have reply
caps with headroom, long answers are checked in parallel chunks, and a
truncated chunk is split in two instead of going claim by claim.

Free tier: gemini-3.5-flash answered 504 DEADLINE_EXCEEDED three times
(20 s each, our own request deadline sent as X-Server-Timeout), so the free
draft took 65 s; the free final check waited 18.4 s for Groq's local token
budget. Now a deadline ends a Gemini model at once, other 5xx get one quick
retry, a Gemini call inside a chain with a free fallback has a wall-time
budget, and Groq hands a long token-budget wait to a free fallback.

Offline: scripted models and fake clients only.
"""

from __future__ import annotations

import json
import math
import re
import threading

import pytest
from google.genai import errors as genai_errors

from qa_agent import models as models_mod
from qa_agent.config import (
    CHECK_PROMPT_NAMES,
    CLAUDE_CALL_PROFILES,
    CLAUDE_RUN_RESERVE_USD,
    claude_call_profile,
)
from qa_agent.evidence.tiers import TIER_1
from qa_agent.models import (
    BaseModel,
    ClaudeModel,
    FallbackChain,
    GeminiModel,
    GroqModel,
    ModelUnavailableError,
    ReplyTruncatedError,
    SyncTokenBucket,
)
from qa_agent.prompts import PromptStore, reset_langfuse_state
from qa_agent.verify import recheck
from qa_agent.verify.support import SUPPORT_ALL_CHUNK_CLAIMS, check_claims_support_all
from tests.unit.test_claude_fallback import HAIKU, OPUS, FakeAnthropic, StubModel, _reply, _usage
from tests.unit.test_models import FakeGroqClient, _groq_ok

PRIMARY = "gemini-3.5-flash"
LITE = "gemini-3.5-flash-lite"
GROQ = "openai/gpt-oss-120b"


# --- fixtures ----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_state(monkeypatch, tmp_path):
    """No real sleeps, keys, cooldown file or spend ledger; fresh buckets."""
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_CHECK_MODEL", "ANTHROPIC_EFFORT",
                 "ANTHROPIC_MAX_TOKENS", "ANTHROPIC_DAILY_BUDGET_USD", "GEMINI_FALLBACK_MODELS",
                 "GEMINI_REQUEST_TIMEOUT", "GEMINI_CALL_BUDGET_S", "GROQ_MAX_BUCKET_WAIT_S",
                 "GROQ_TPM", "SUPPORT_CHECK_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_COOLDOWN_PATH", str(tmp_path / "cooldown.json"))
    monkeypatch.setenv("ANTHROPIC_SPEND_PATH", str(tmp_path / "spend.json"))
    monkeypatch.setattr(models_mod, "_sleep", lambda s: None)
    models_mod.reset_model_cooldowns()
    models_mod.reset_groq_token_bucket()
    reset_langfuse_state()
    yield
    models_mod.reset_model_cooldowns()
    models_mod.reset_groq_token_bucket()
    reset_langfuse_state()


@pytest.fixture
def ps(tmp_path):
    store = PromptStore(db_path=tmp_path / "p.db")
    yield store
    store.close()


# --- Problem 1: reply caps for the Haiku checks -------------------------------------

# Largest replies seen in the 2026-12-09 Langfuse traces (visible + thinking
# tokens) on 17-22 claim answers. support_all hit its old 3,000 cap twice.
OBSERVED_MAX_OUTPUT = {
    "plan": 484,
    "claim_split": 1712,   # 22 claims, no thinking: ~78 tokens a claim
    "support_all": 3000,   # truncated: 612 + 2,388 thinking, 1,476 + 1,524
    "support_batch": 984,
    "support_check": 496,
    "relevance": 18,
    "final_check": 993,    # 210 + 783 thinking
}


@pytest.mark.parametrize("name", sorted(OBSERVED_MAX_OUTPUT))
def test_check_prompts_have_at_least_double_the_observed_reply(name):
    assert claude_call_profile(name).max_tokens >= 2 * OBSERVED_MAX_OUTPUT[name]
    assert claude_call_profile(name).effort == "low"


def test_claim_split_fits_a_forty_claim_answer():
    # ~78 visible tokens a claim, plus room for thinking.
    assert CLAUDE_CALL_PROFILES["claim_split"].max_tokens >= 40 * 78 + 2400


def test_support_all_fits_a_full_chunk_with_thinking():
    # A chunk of SUPPORT_ALL_CHUNK_CLAIMS claims, two candidate rows each at
    # ~90 tokens a row, plus the 2,388 thinking tokens seen live.
    need = SUPPORT_ALL_CHUNK_CLAIMS * 2 * 90 + 2388
    assert CLAUDE_CALL_PROFILES["support_all"].max_tokens >= need


def test_check_prompts_are_cheap_on_the_check_model():
    """Each check call's worst case on Haiku stays under a cent, so the
    larger caps do not change what a run reserves in any real way."""
    checker = ClaudeModel(model=HAIKU, server_fallback=False)
    system, user = "x" * 4000, "y" * 40000
    for name in CHECK_PROMPT_NAMES:
        assert checker._estimate_usd(system, user, claude_call_profile(name).max_tokens) < 0.01, name


def test_check_prompt_names_are_known_profiles():
    for name in CHECK_PROMPT_NAMES:
        assert name in CLAUDE_CALL_PROFILES, name
    assert "draft" not in CHECK_PROMPT_NAMES


def test_run_reserve_is_unchanged():
    assert CLAUDE_RUN_RESERVE_USD == pytest.approx(0.25)


def test_haiku_request_shape_has_no_temperature_or_thinking_budget():
    model = ClaudeModel(model=HAIKU, server_fallback=False)
    fake = FakeAnthropic([_reply("ok", model=HAIKU)])
    model._client = fake
    from qa_agent.prompts import SUPPORT_ALL_PROMPT

    model.generate(SUPPORT_ALL_PROMPT, "Claims: ...")
    (call,) = fake.plain_calls
    assert call["max_tokens"] == CLAUDE_CALL_PROFILES["support_all"].max_tokens
    assert call["output_config"] == {"effort": "low"}
    assert "temperature" not in call and "thinking" not in call


def test_claude_max_tokens_stop_is_a_truncation_error():
    model = ClaudeModel(model=HAIKU, server_fallback=False)
    model._client = FakeAnthropic([_reply("cut", stop_reason="max_tokens", model=HAIKU,
                                          usage=_usage(3000, 3000))])
    with pytest.raises(ReplyTruncatedError) as excinfo:
        model.generate("s", "u")
    # Still a ModelUnavailableError, so every chain falls back as before.
    assert isinstance(excinfo.value, ModelUnavailableError)
    assert "max_tokens" in str(excinfo.value)


def test_chain_still_falls_back_on_a_truncated_reply():
    model = ClaudeModel(model=HAIKU, server_fallback=False)
    model._client = FakeAnthropic([_reply("cut", stop_reason="max_tokens", model=HAIKU)])
    free = StubModel(GROQ, "free answer")
    assert FallbackChain(model, free).generate("s", "u") == "free answer"


# --- Problem 1: support_all in parallel chunks --------------------------------------


def _passages(n: int) -> dict[str, dict]:
    return {f"p{i}": {"id": f"p{i}", "title": f"Paper {i}", "tier": TIER_1, "source": "openalex",
                      "text": f"Passage number {i} states fact {i} clearly."} for i in range(n)}


def _claims_in(user: str) -> list[tuple[int, list[str]]]:
    """(claim number, candidate ids) of every claim line in a support_all message."""
    out = []
    for m in re.finditer(r"^(\d+)\. .*\[candidates: ([^\]]*)\]$", user, re.MULTILINE):
        out.append((int(m.group(1)), [c.strip() for c in m.group(2).split(",")]))
    return out


def _support_everything(user: str) -> str:
    rows = []
    for n, cands in _claims_in(user):
        pid = cands[0]
        rows.append({"claim_index": n, "passage_id": pid, "verdict": "supported",
                     "span": f"states fact {pid[1:]} clearly"})
    return json.dumps({"results": rows})


class Scripted(BaseModel):
    """Replies from a function of (system, user); records every call (thread safe)."""

    def __init__(self, reply, name: str = "scripted"):
        self._reply = reply
        self._name = name
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        with self._lock:
            self.calls.append((system, user))
        result = self._reply(system, user)
        if isinstance(result, BaseException):
            raise result
        return result

    def name(self) -> str:
        return self._name


def _never(system, user):
    raise AssertionError(f"claim-by-claim fallback must not run: {user[:80]}")


def _truncated() -> ReplyTruncatedError:
    return ReplyTruncatedError([(HAIKU, RuntimeError("stopped at max_tokens for support_all"))])


def _items(n: int, passages: int) -> list[tuple[str, list[str]]]:
    return [(f"Claim {i} says fact {i % passages}.", [f"p{i % passages}"]) for i in range(n)]


def test_up_to_a_chunk_of_claims_is_one_call(ps):
    model = Scripted(lambda s, u: _support_everything(u))
    n = SUPPORT_ALL_CHUNK_CLAIMS
    out = check_claims_support_all(_items(n, 5), _passages(5), model, ps,
                                   fallback_model=Scripted(_never))
    assert len(model.calls) == 1
    assert [r["verdict"] for r in out] == ["supported"] * n


def test_long_answers_are_checked_in_balanced_parallel_chunks(ps):
    n = 2 * SUPPORT_ALL_CHUNK_CLAIMS + 1  # three chunks
    chunks = math.ceil(n / SUPPORT_ALL_CHUNK_CLAIMS)
    barrier = threading.Barrier(chunks, timeout=10)

    def reply(system, user):
        barrier.wait()  # every chunk is in flight at once, or this times out
        return _support_everything(user)

    model = Scripted(reply)
    passages = _passages(7)
    out = check_claims_support_all(_items(n, 7), passages, model, ps,
                                   fallback_model=Scripted(_never))

    assert len(model.calls) == chunks
    sizes = sorted(len(_claims_in(user)) for _, user in model.calls)
    assert sum(sizes) == n and sizes[-1] - sizes[0] <= 1  # balanced
    assert max(sizes) <= SUPPORT_ALL_CHUNK_CLAIMS
    for _, user in model.calls:
        # Numbered from 1 in every chunk; each chunk sends only its own passages.
        assert [c for c, _ in _claims_in(user)] == list(range(1, len(_claims_in(user)) + 1))
        cited = {pid for _, cands in _claims_in(user) for pid in cands}
        sent = set(re.findall(r"id=(p\d+)\]", user))
        assert sent == cited
    # Results stay in input order and match each claim's own passage.
    assert [r["passage_id"] for r in out] == [f"p{i % 7}" for i in range(n)]
    assert all(r["verdict"] == "supported" for r in out)


def test_truncated_chunk_is_split_not_checked_claim_by_claim(ps):
    big = 6

    def reply(system, user):
        return _truncated() if len(_claims_in(user)) > big else _support_everything(user)

    model = Scripted(reply)
    n = 12
    out = check_claims_support_all(_items(n, 4), _passages(4), model, ps,
                                   fallback_model=Scripted(_never))
    sizes = [len(_claims_in(user)) for _, user in model.calls]
    assert sizes[0] == n and sorted(sizes[1:]) == [6, 6]
    assert [r["verdict"] for r in out] == ["supported"] * n


def test_claim_that_alone_still_truncates_goes_to_the_fallback(ps):
    fallback_calls: list[str] = []

    def fallback_reply(system, user):
        fallback_calls.append(user)
        if user.startswith("Claims:"):  # batched: one passage, several claims
            count = len(re.findall(r"^\d+\. ", user.split("Passage:")[0], re.MULTILINE))
            return json.dumps({"results": [{"claim_index": i, "verdict": "not_found", "span": ""}
                                           for i in range(1, count + 1)]})
        return json.dumps({"verdict": "not_found", "span": ""})

    model = Scripted(lambda s, u: _truncated())
    out = check_claims_support_all(_items(2, 2), _passages(2), model, ps,
                                   fallback_model=Scripted(fallback_reply))
    # 2 claims -> truncated -> 1 + 1 -> each truncated -> the batched path.
    assert sorted(len(_claims_in(u)) for _, u in model.calls) == [1, 1, 2]
    assert len(fallback_calls) == 2
    assert [r["verdict"] for r in out] == ["not_found", "not_found"]


def test_unavailable_chunk_sends_only_its_claims_to_the_fallback(ps):
    n = 2 * SUPPORT_ALL_CHUNK_CLAIMS
    down = ModelUnavailableError([(HAIKU, RuntimeError("cap reached"))])

    def reply(system, user):
        return down if "Claim 0 says" in user else _support_everything(user)

    fallback_users: list[str] = []

    def fallback_reply(system, user):
        fallback_users.append(user)
        if user.startswith("Claims:"):
            numbers = re.findall(r"^(\d+)\. ", user.split("Passage:")[0], re.MULTILINE)
            pid = re.search(r"fact (\d+) clearly", user).group(1)
            return json.dumps({"results": [{"claim_index": int(i), "verdict": "supported",
                                            "span": f"states fact {pid} clearly"} for i in numbers]})
        pid = re.search(r"fact (\d+) clearly", user).group(1)
        return json.dumps({"verdict": "supported", "span": f"states fact {pid} clearly"})

    model = Scripted(reply)
    out = check_claims_support_all(_items(n, 5), _passages(5), model, ps,
                                   fallback_model=Scripted(fallback_reply))
    assert len(model.calls) == 2
    sent_back = " ".join(fallback_users)
    assert "Claim 0 says" in sent_back
    assert f"Claim {n - 1} says" not in sent_back  # the other chunk was not redone
    assert all(r["verdict"] == "supported" for r in out)


def test_every_chunk_unavailable_still_raises(ps):
    down = ModelUnavailableError([(HAIKU, RuntimeError("cap reached"))])
    model = Scripted(lambda s, u: down)
    with pytest.raises(ModelUnavailableError) as excinfo:
        check_claims_support_all(_items(2 * SUPPORT_ALL_CHUNK_CLAIMS, 5), _passages(5), model, ps,
                                 fallback_model=Scripted(_never))
    assert not isinstance(excinfo.value, ReplyTruncatedError)


class _ChainLike(Scripted):
    """A verify model that prefers one large call on ``primary``."""

    prefers_single_call = True

    def __init__(self, primary):
        super().__init__(_never, name="chain")
        self.primary = primary


def test_recheck_keeps_the_single_path_when_a_truncation_is_split(ps):
    # 8 claims truncate; one split gives two halves of 4, which fit.
    def reply(system, user):
        return _truncated() if len(_claims_in(user)) > 4 else _support_everything(user)

    primary = Scripted(reply)
    results, path = recheck.check_support(_items(8, 3), _passages(3), _ChainLike(primary), ps)
    assert path == "single"
    assert [r["verdict"] for r in results] == ["supported"] * 8


# --- Problem 2: Gemini deadlines, quick retries and a wall-time budget --------------


def _server_error(code: int, message: str, status: str) -> genai_errors.ServerError:
    return genai_errors.ServerError(code, {"error": {"code": code, "message": message,
                                                     "status": status}})


def _deadline() -> genai_errors.ServerError:
    return _server_error(504, "Deadline expired before operation could complete.",
                         "DEADLINE_EXCEEDED")


class _Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(models_mod, "_now", c)
    return c


class _Response:
    def __init__(self, text: str):
        self.text = text
        self.usage_metadata = None


class TimedGenai:
    """A google-genai stand-in: each model has a queue of (seconds, outcome);
    a call advances the fake clock by its seconds and records its config."""

    def __init__(self, clock: _Clock, script: dict[str, list[tuple[float, object]]]):
        self.clock = clock
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[tuple[str, dict]] = []
        self.models = self

    def generate_content(self, model: str, contents: str, config: dict):
        self.calls.append((model, dict(config)))
        queue = self.script.get(model)
        seconds, outcome = queue.pop(0) if queue else (1.0, None)
        self.clock.t += seconds
        if isinstance(outcome, BaseException):
            raise outcome
        return _Response(f"answer from {model}")


def _paid_claude() -> tuple[ClaudeModel, FakeAnthropic]:
    """A real ClaudeModel (so the chain knows its fallback is paid) whose
    fake client records any call."""
    model = ClaudeModel(server_fallback=False)
    fake = FakeAnthropic([_reply("paid answer")])
    model._client = fake
    return model, fake


def _timeout_ms(config: dict) -> int | None:
    options = config.get("http_options")
    if options is None:
        return None
    return options.get("timeout") if isinstance(options, dict) else options.timeout


def test_deadline_exceeded_504_on_the_primary_moves_on_at_once(clock):
    model = GeminiModel(fallback_models=[LITE])
    model._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())] * 3})
    assert model.generate("s", "u") == f"answer from {LITE}"
    assert [m for m, _ in model._client.calls] == [PRIMARY, LITE]
    assert PRIMARY in models_mod._MODEL_COOLDOWNS


def test_deadline_exceeded_on_a_fallback_model_is_not_retried_either(clock):
    model = GeminiModel(fallback_models=[LITE])
    model._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())],
                                       LITE: [(20.0, _deadline())] * 3})
    with pytest.raises(ModelUnavailableError) as excinfo:
        model.generate("s", "u")
    assert [m for m, _ in model._client.calls] == [PRIMARY, LITE]
    assert [m for m, _ in excinfo.value.attempts] == [PRIMARY, LITE]


@pytest.mark.parametrize("error", [
    _server_error(503, "backend error", "UNAVAILABLE"),
    _server_error(500, "internal", "INTERNAL"),
])
def test_other_server_errors_get_one_quick_retry_then_move_on(clock, error, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(models_mod, "_sleep", lambda s: sleeps.append(s))
    model = GeminiModel(fallback_models=[LITE])
    model._client = TimedGenai(clock, {PRIMARY: [(0.5, error)] * 3})
    assert model.generate("s", "u") == f"answer from {LITE}"
    assert [m for m, _ in model._client.calls] == [PRIMARY, PRIMARY, LITE]
    assert len(sleeps) == 1 and sleeps[0] < 1.5  # one quick retry


def test_live_case_free_draft_reaches_an_answer_quickly(clock):
    """The live trace: flash 504s at its 20 s deadline. The free chain now
    goes to flash-lite after one attempt instead of three (65 s)."""
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())] * 3, LITE: [(3.0, None)]})
    groq = GroqModel()
    groq._client = FakeGroqClient([])  # must not be needed
    chain = FallbackChain(gemini, groq)
    start = clock.t
    assert chain.generate("s", "u") == f"answer from {LITE}"
    assert clock.t - start <= 25.0


def test_gemini_in_a_free_chain_has_a_wall_time_budget(clock):
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())],
                                        LITE: [(15.0, _deadline())]})
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq draft")])
    chain = FallbackChain(gemini, groq)
    start = clock.t

    assert chain.generate("s", "u") == "groq draft"
    budget = models_mod._gemini_call_budget()
    assert clock.t - start <= budget
    (first, first_cfg), (second, second_cfg) = gemini._client.calls
    assert (first, second) == (PRIMARY, LITE)
    # The second request may only use what is left of the budget.
    assert _timeout_ms(second_cfg) <= (budget - 20.0) * 1000 + 1


def test_gemini_budget_stops_before_a_hopeless_attempt(clock, monkeypatch):
    monkeypatch.setenv("GEMINI_CALL_BUDGET_S", "21")
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())]})
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq draft")])
    assert FallbackChain(gemini, groq).generate("s", "u") == "groq draft"
    # One second left is too little for flash-lite: it is not called at all
    # and not put in cooldown for it.
    assert [m for m, _ in gemini._client.calls] == [PRIMARY]
    assert LITE not in models_mod._MODEL_COOLDOWNS


def test_gemini_as_the_last_resort_keeps_its_full_deadline(clock):
    """Behind Claude (claude tier) or alone, no budget cuts Gemini short."""
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())], LITE: [(3.0, None)]})
    assert gemini.generate("s", "u") == f"answer from {LITE}"
    for _, cfg in gemini._client.calls:
        assert _timeout_ms(cfg) in (None, 20000)

    paid_first = FallbackChain(StubModel(OPUS, ModelUnavailableError([(OPUS, RuntimeError("x"))])),
                               gemini)
    gemini._client = TimedGenai(clock, {LITE: [(3.0, None)]})
    assert paid_first.generate("s", "u") == f"answer from {LITE}"


def test_gemini_budget_never_applies_when_the_fallback_is_paid(clock):
    gemini = GeminiModel(fallback_models=[LITE])
    gemini._client = TimedGenai(clock, {PRIMARY: [(20.0, _deadline())], LITE: [(15.0, None)]})
    paid, fake = _paid_claude()
    assert FallbackChain(gemini, paid).generate("s", "u") == f"answer from {LITE}"
    assert fake.calls == []


@pytest.mark.parametrize("raw, expected", [
    (None, 35.0), ("", 35.0), ("50", 50.0), ("abc", 35.0), ("0", 35.0), ("-1", 35.0),
    ("inf", 35.0),
])
def test_gemini_call_budget_from_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("GEMINI_CALL_BUDGET_S", raising=False)
    else:
        monkeypatch.setenv("GEMINI_CALL_BUDGET_S", raw)
    assert models_mod._gemini_call_budget() == expected


# --- Problem 2: Groq token-budget waits inside a free chain -------------------------


class _SleepClock:
    def __init__(self, t: float = 100.0):
        self.t = t
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def _drained_bucket(monkeypatch, short_by_s: float) -> tuple[SyncTokenBucket, _SleepClock]:
    """A Groq bucket (60 tokens/s) that is ``short_by_s`` seconds short of a
    1,450-token call (the estimate of a 4,200-character prompt)."""
    c = _SleepClock()
    bucket = SyncTokenBucket(3600, clock=c.now, sleep=c.sleep)
    bucket.reserve(3600 - 1450 + short_by_s * 60)
    monkeypatch.setitem(models_mod._GROQ_BUCKETS, GROQ, bucket)
    return bucket, c


def test_long_token_wait_goes_to_a_free_fallback_at_once(monkeypatch):
    bucket, c = _drained_bucket(monkeypatch, short_by_s=18.4)
    before = bucket.available()
    groq = GroqModel()
    groq._client = FakeGroqClient([])
    lite = StubModel(LITE, "lite answer")
    chain = FallbackChain(groq, lite)
    assert chain.generate("s" * 4200, "") == "lite answer"
    assert c.sleeps == [] and groq._client.calls == 0
    assert bucket.available() == pytest.approx(before)  # reservation given back


def test_short_token_wait_is_still_waited_out(monkeypatch):
    _, c = _drained_bucket(monkeypatch, short_by_s=3.0)
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq answer")])
    lite = StubModel(LITE, "lite answer")
    assert FallbackChain(groq, lite).generate("s" * 4200, "") == "groq answer"
    assert c.sleeps == [pytest.approx(3.0)]
    assert lite.calls == 0


def test_long_token_wait_is_waited_out_before_a_paid_fallback(monkeypatch):
    _, c = _drained_bucket(monkeypatch, short_by_s=18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq answer")])
    paid, fake = _paid_claude()
    assert FallbackChain(groq, paid).generate("s" * 4200, "") == "groq answer"
    assert c.sleeps == [pytest.approx(18.4)]
    assert fake.calls == []


def test_long_token_wait_is_waited_out_with_no_fallback(monkeypatch):
    _, c = _drained_bucket(monkeypatch, short_by_s=18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([_groq_ok("groq answer")])
    assert groq.generate("s" * 4200, "") == "groq answer"
    assert c.sleeps == [pytest.approx(18.4)]


def test_groq_bucket_wait_limit_from_env(monkeypatch):
    monkeypatch.delenv("GROQ_MAX_BUCKET_WAIT_S", raising=False)
    assert models_mod._groq_max_bucket_wait() == 8.0
    monkeypatch.setenv("GROQ_MAX_BUCKET_WAIT_S", "30")
    assert models_mod._groq_max_bucket_wait() == 30.0
    monkeypatch.setenv("GROQ_MAX_BUCKET_WAIT_S", "nope")
    assert models_mod._groq_max_bucket_wait() == 8.0


def test_nested_free_chain_lets_groq_hand_over_to_gemini(monkeypatch, clock):
    """free_verify_model's shape: Groq -> (flash-lite -> OpenRouter)."""
    _drained_bucket(monkeypatch, short_by_s=18.4)
    groq = GroqModel()
    groq._client = FakeGroqClient([])
    lite = GeminiModel(LITE, fallback_models=[])
    lite._client = TimedGenai(clock, {LITE: [(2.0, None)]})
    chain = FallbackChain(groq, FallbackChain(lite, StubModel("openrouter", "or answer")))
    assert chain.generate("s" * 4200, "") == f"answer from {LITE}"


def test_free_chains_never_contain_claude(monkeypatch):
    for name in ("GOOGLE_AI_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(name, "test-placeholder")
    monkeypatch.delenv("QA_AGENT_MOCK_MODELS", raising=False)
    for build in (models_mod.free_draft_model, models_mod.free_verify_model):
        assert not models_mod._contains_claude(build())
    assert models_mod._contains_claude(FallbackChain(StubModel("g", "x"),
                                                     ClaudeModel(server_fallback=False)))
