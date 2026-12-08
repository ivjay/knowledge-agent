"""Quiz yield: the quiz reaches its target count through spares and at most
one top-up call, distractors are checked in code, and every dropped item is
counted by reason. Offline: MockModel and scripted models only.

The passages and options below are the live gradient-descent quiz of
2026-12-06 (level 2): one quiz kept 4 items and the next only 2, and one
MCQ offered "Survey descent" (a fragment of a paper title) as a distractor.
"""

from __future__ import annotations

import json

import pytest

from qa_agent import prompts as prompts_mod
from qa_agent.models import MockModel, ModelUnavailableError
from qa_agent.nodes import quiz
from qa_agent.prompts import PromptStore

WIKI = {"id": "f6345722a70e", "title": "Gradient descent",
        "text": "Gradient descent is a method for unconstrained mathematical optimization. It is a first-order "
                "iterative algorithm for minimizing a differentiable multivariate function."}
CS229 = {"id": "c5a2ada21301", "title": "Stanford CS229 Machine Learning - main_notes.pdf",
         "text": "ion of J). So, this is simply gradient descent on the original cost function J. This method looks "
                 "at every example in the entire training set on every step, and is called batch gradient descent. "
                 "Note that, while gradient descent can be susceptible to local minima in general, the optimization "
                 "problem we have posed here for linear regression has only one global, and no other local, optima; "
                 "thus gradient descent always converges (assuming the learning rate α is not too large) to the "
                 "global minimum."}
CS229_SGD = {"id": "c26af1578322", "title": "Stanford CS229 Machine Learning - main_notes.pdf",
             "text": "atch gradient descent has to scan through the entire training set before taking a single "
                     "step—a costly operation if n is large—stochastic gradient descent can start making "
                     "progress right away, and 14 continues to make progress with each example it looks at. Often, "
                     "stochastic gradient descent gets θ “close” to the minimum much faster than "
                     "batch gra- dient descent."}
SURVEY = {"id": "462dafba6fbe",
          "title": "KKT Conditions, First-Order and Second-Order Optimization, and Distributed Optimization: "
                   "Tutorial and Survey",
          "text": "This is a tutorial and survey paper on Karush-Kuhn-Tucker (KKT) conditions, first-order and "
                  "second-order numerical optimization, and distributed optimization. Then, we cover "
                  "first-order optimization including gradient descent, line-search, convergence of gradient "
                  "methods, momentum, steepest descent, and backpropagation. Other first-order methods are "
                  "explained, such as accelerated gradient method, stochastic gradient descent, mini-batch "
                  "gradient descent, stochastic average gradient, AdaGrad, RMSProp, and Adam optimizer."}
SURVEY_DESCENT = {"id": "ac04dceeab4d",
                  "title": "Survey Descent: A Multipoint Generalization of Gradient Descent for Nonsmooth "
                           "Optimization",
                  "text": "For strongly convex objectives that are smooth, the classical theory of gradient descent "
                          "ensures linear convergence relative to the number of gradient evaluations. We instead "
                          "propose a multipoint generalization of the gradient descent iteration for local "
                          "optimization."}
SGD_ADV = {"id": "c2f703db491e", "title": "Recent Advances in Stochastic Gradient Descent in Deep Learning",
           "text": "Among machine learning models, stochastic gradient descent (SGD) is not only simple but also very "
                   "effective. This study introduces several versions of SGD and its variant, which are already in "
                   "the PyTorch optimizer, including SGD, Adagrad, adadelta, RMSprop, Adam, AdamW, and so on."}
LIVE = [WIKI, CS229, CS229_SGD, SURVEY, SURVEY_DESCENT, SGD_ADV]


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "quiz.db")
    yield ps
    ps.close()


class Scripted(MockModel):
    """Answers quiz calls with the scripted replies in order (the last one
    repeats) and records every call; other calls go to MockModel."""

    def __init__(self, *replies):
        super().__init__("scripted")
        self.replies = list(replies)
        self.quiz_calls: list[str] = []

    def generate(self, system, user):
        if "quiz author" in system.lower():
            self.quiz_calls.append(user)
            reply = self.replies[min(len(self.quiz_calls), len(self.replies)) - 1]
            return reply if isinstance(reply, str) else json.dumps({"items": reply})
        return super().generate(system, user)


def mcq(question, options, index, quote, pid, concept):
    return {"kind": "mcq", "question": question, "options": options, "answer_index": index,
            "answer": options[index], "accept": [], "quote": quote, "passage_id": pid,
            "explanation": f"The passage says: {quote}", "difficulty": 2, "concept": concept}


def short(question, answer, quote, pid, concept):
    return {"kind": "short", "question": question, "options": [], "answer_index": None, "answer": answer,
            "accept": [], "quote": quote, "passage_id": pid, "explanation": f"The passage says: {quote}",
            "difficulty": 2, "concept": concept}


WIKI_Q = "It is a first-order iterative algorithm for minimizing a differentiable multivariate function."
BATCH_Q = ("This method looks at every example in the entire training set on every step, and is called batch "
           "gradient descent.")
GOOD_MCQ = [
    mcq("What order of algorithm is gradient descent described as?",
        ["Zeroth-order", "First-order", "Second-order", "Third-order"], 1, WIKI_Q, WIKI["id"], "algorithm order"),
    mcq("What kind of function is gradient descent described as an algorithm for minimizing?",
        ["A non-differentiable scalar function", "A differentiable multivariate function",
         "A discrete integer-valued function", "A constrained linear function"], 1, WIKI_Q, WIKI["id"],
        "function minimized"),
    mcq("What is the name of the gradient descent method that looks at every example in the entire training set "
        "on every step?", ["Stochastic gradient descent", "Mini-batch gradient descent", "Batch gradient descent",
                           "Momentum gradient descent"], 2, BATCH_Q, CS229["id"], "batch gradient descent"),
    mcq("What kind of optimization is gradient descent a method for?",
        ["Constrained optimization", "Unconstrained mathematical optimization", "Combinatorial optimization",
         "Discrete optimization"], 1,
        "Gradient descent is a method for unconstrained mathematical optimization.", WIKI["id"],
        "optimization type"),
    mcq("Which method can start making progress right away?",
        ["Batch gradient descent", "Newton's method", "Stochastic gradient descent", "Coordinate descent"], 2,
        "stochastic gradient descent can start making progress right away", CS229_SGD["id"], "sgd progress"),
]
GOOD_SHORT = [
    short("For linear regression, gradient descent always converges to the global minimum provided that which "
          "quantity is not too large?", "the learning rate",
          "thus gradient descent always converges (assuming the learning rate α is not too large) to the "
          "global minimum.", CS229["id"], "convergence condition"),
    short("Gradient descent is called first-order and what kind of algorithm, repeating steps to minimize a "
          "function?", "iterative", WIKI_Q, WIKI["id"], "iterative algorithm"),
]
# Fails grounding: the quote is not in the passage.
BAD_QUOTE = mcq("What does gradient descent always find?", ["A saddle", "The global minimum", "A maximum",
                                                             "A plateau"], 1,
                "Gradient descent always finds the global minimum of any function.", WIKI["id"], "global minimum")
# Fails the new title rule: "Survey descent" is a title fragment found in no passage text.
SURVEY_MCQ = mcq("What is the name of the gradient descent method that looks at every example in the entire "
                 "training set on every step?", ["Stochastic gradient descent", "Mini-batch gradient descent",
                                                 "Batch gradient descent", "Survey descent"], 2, BATCH_Q,
                 CS229["id"], "batch gradient descent")


def _state(level=2, passages=None):
    return {"topic": "gradient descent", "level": level, "run_id": "run1",
            "passages": LIVE if passages is None else passages}


# ---------------------------------------------------------------------------
# Message contract: spares and the top-up
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level, asked", [(1, (6, 2)), (2, (6, 2)), (3, (5, 3)), (4, (3, 5)), (5, (3, 5))])
def test_the_quiz_call_asks_for_spares(level, asked):
    lines = quiz.build_quiz_message("gradient descent", level, LIVE).splitlines()
    need = quiz.quiz_mix(level)
    assert quiz.request_mix(level) == asked and sum(asked) == sum(need) + quiz.SPARES
    assert lines[2] == f"Items: {asked[0]} mcq, {asked[1]} short"
    assert lines[3].startswith(f"Needed: {need[0]} mcq, {need[1]} short")


def test_spares_reach_the_target_without_a_top_up(prompt_store):
    reply = [BAD_QUOTE, *GOOD_MCQ[:2], SURVEY_MCQ, GOOD_MCQ[2], GOOD_MCQ[3], GOOD_SHORT[0], GOOD_SHORT[1]]
    model = Scripted(reply)
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    kinds = [i["kind"] for i in out["items"]]
    assert (kinds.count("mcq"), kinds.count("short")) == (4, 1)
    assert len(model.quiz_calls) == 1, "no top-up when the spares cover the drops"
    assert out["target"] == 5 and out["short_by"] == 0 and out["calls"] == 1
    assert out["drop_reasons"] == {"quote is not in the passage": 1,
                                   "a distractor is a source-title fragment": 1}
    # the best target-count items: the spare short answer is not used
    assert [i["question"] for i in out["items"] if i["kind"] == "short"] == [GOOD_SHORT[0]["question"]]


def test_a_top_up_names_the_missing_kinds_and_the_used_concepts(prompt_store):
    first = [GOOD_MCQ[0], GOOD_MCQ[2], BAD_QUOTE, SURVEY_MCQ]  # 2 mcq kept, no short
    top_up = [GOOD_MCQ[3], GOOD_MCQ[4], GOOD_SHORT[0], GOOD_SHORT[1]]
    model = Scripted(first, top_up)
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    assert len(model.quiz_calls) == 2
    message = model.quiz_calls[1]
    assert "Items: 3 mcq, 2 short" in message  # 2 mcq + 1 short missing, one spare of each kind
    assert "Needed: 2 mcq, 1 short" in message
    assert "algorithm order" in message and "batch gradient descent" in message
    assert "quote is not in the passage" in message  # the checks that failed, so it can avoid them
    kinds = [i["kind"] for i in out["items"]]
    assert (kinds.count("mcq"), kinds.count("short")) == (4, 1)
    assert out["calls"] == 2 and out["short_by"] == 0
    assert sum(out["drop_reasons"].values()) == len(out["dropped"]) == 2
    assert {d["call"] for d in out["dropped"]} == {1}


def test_at_most_one_top_up_and_the_shortfall_is_reported(prompt_store):
    model = Scripted([GOOD_MCQ[0], BAD_QUOTE], [BAD_QUOTE, GOOD_MCQ[2]])
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    assert len(model.quiz_calls) == 2, "one top-up, never a third call"
    assert len(out["items"]) == 2 and out["short_by"] == 3
    assert out["drop_reasons"] == {"quote is not in the passage": 2}
    assert [d["call"] for d in out["dropped"]] == [1, 2]


def test_no_top_up_when_the_first_reply_is_complete(prompt_store):
    model = Scripted(GOOD_MCQ[:4] + GOOD_SHORT[:1])
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    assert len(model.quiz_calls) == 1 and len(out["items"]) == 5 and out["drop_reasons"] == {}


def test_a_kind_that_stays_short_is_filled_by_the_other(prompt_store):
    # no short item at all, even after the top-up: five MCQs rather than four
    model = Scripted(GOOD_MCQ[:3], GOOD_MCQ[3:])
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    assert len(model.quiz_calls) == 2
    assert [i["kind"] for i in out["items"]] == ["mcq"] * 5 and out["short_by"] == 0


def test_a_repeated_item_from_the_top_up_is_not_used_twice(prompt_store):
    model = Scripted([GOOD_MCQ[0]], [GOOD_MCQ[0], GOOD_SHORT[0]])
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    questions = [i["question"] for i in out["items"]]
    assert len(questions) == len(set(questions)) == 2
    assert out["drop_reasons"] == {"repeated question": 1}


def test_a_truncated_reply_keeps_its_complete_items(prompt_store):
    whole = json.dumps({"items": GOOD_MCQ[:4] + GOOD_SHORT[:1]})
    cut = whole[: whole.index(GOOD_SHORT[0]["question"][:30]) + 10]  # cut inside the last item
    model = Scripted(cut, [GOOD_SHORT[0]])
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    assert [i["kind"] for i in out["items"]].count("mcq") == 4
    assert len(model.quiz_calls) == 2 and len(out["items"]) == 5


def test_an_unreadable_reply_is_counted(prompt_store):
    model = Scripted("I cannot write a quiz.")
    out = quiz.quiz_node(_state(), model, model, prompt_store)
    assert out["items"] == [] and len(model.quiz_calls) == 2
    assert out["drop_reasons"] == {"reply was not quiz JSON": 2} and out["short_by"] == 5


# ---------------------------------------------------------------------------
# Distractor rules
# ---------------------------------------------------------------------------


def test_survey_descent_is_rejected_as_a_title_fragment():
    item, why = quiz.ground_item(SURVEY_MCQ, LIVE, level=2)
    assert item is None and why == "a distractor is a source-title fragment"


@pytest.mark.parametrize("options", [
    # "Stochastic gradient descent" is in a title too, but also stated in a passage: a real concept
    ["Stochastic gradient descent", "Mini-batch gradient descent", "Batch gradient descent", "Adam optimizer"],
    # named in passages, none from a title
    ["Steepest descent", "Backpropagation", "Batch gradient descent", "AdaGrad"],
    # invented, plausible and not from any title
    ["Stochastic gradient descent", "Global gradient descent", "Batch gradient descent", "Adaptive gradient descent"],
])
def test_plausible_distractors_are_kept(options):
    item, why = quiz.ground_item(dict(SURVEY_MCQ, options=options, answer_index=2, answer=options[2]), LIVE, 2)
    assert why == "" and item["options"] == options


@pytest.mark.parametrize("options", [
    ["learning rate", "learning rates", "batch size", "momentum"],
    ["Batch gradient descent", "batch-gradient descent", "Stochastic gradient descent", "Momentum"],
    ["gradient descent batch", "Batch gradient descent", "Stochastic gradient descent", "Momentum"],
    ["Stochastic gradient descent", "Stochastic gradient descnet", "Batch gradient descent", "Momentum"],
])
def test_near_duplicate_options_are_rejected(options):
    index = options.index("Batch gradient descent") if "Batch gradient descent" in options else 0
    item = dict(SURVEY_MCQ, options=options, answer_index=index, answer=options[index])
    clean, why = quiz.ground_item(item, LIVE, 2)
    assert clean is None and why in {"options are near-duplicates", "options are empty or repeated"}


def test_an_empty_option_is_rejected():
    options = ["Stochastic gradient descent", " ", "Batch gradient descent", "Momentum"]
    clean, why = quiz.ground_item(dict(SURVEY_MCQ, options=options), LIVE, 2)
    assert clean is None and why == "options are empty or repeated"


def test_every_live_option_set_passes_the_distractor_rules():
    """Do not over-filter: the options of the live quiz items that were kept
    (except the one with "Survey descent") pass the new rules."""
    live_sets = [
        (["Zeroth-order", "First-order", "Second-order", "Third-order"], 1),
        (["Stochastic gradient descent", "Incremental gradient descent", "Batch gradient descent",
          "Adaptive gradient descent"], 2),
        (["Batch gradient descent", "Global gradient descent", "Momentum gradient descent",
          "Incremental gradient descent"], 3),
        (["A non-differentiable scalar function", "A differentiable multivariate function",
          "A discrete integer-valued function", "A constrained linear function"], 1),
    ]
    for options, index in live_sets:
        assert quiz.distractor_problem(options, index, LIVE) == "", options


# ---------------------------------------------------------------------------
# Grounding fixes found in the live passages
# ---------------------------------------------------------------------------


def test_a_quote_with_straightened_typography_is_still_word_for_word():
    item = mcq("How quickly does stochastic gradient descent get theta close to the minimum compared with batch "
               "gradient descent?", ["Much faster", "Much slower", "At the same speed", "Only at the end"], 0,
               'Often, stochastic gradient descent gets θ "close" to the minimum much faster than batch '
               "gradient descent.", CS229_SGD["id"], "sgd speed")
    clean, why = quiz.ground_item(item, LIVE, 2)
    assert why == "", why
    # a changed word is still not word for word
    clean, why = quiz.ground_item(dict(item, quote=item["quote"].replace("much faster", "far faster")), LIVE, 2)
    assert clean is None and why == "quote is not in the passage"


def test_a_greek_letter_answer_is_grounded():
    item = short("What symbol does the passage use for the learning rate that must not be too large?", "α",
                 "assuming the learning rate α is not too large", CS229["id"], "learning rate symbol")
    clean, why = quiz.ground_item(item, LIVE, 2)
    assert why == "", why
    assert quiz.grade_answer(clean, "α")["correct"] is True


def test_source_framing_words_do_not_count_against_the_question():
    item = mcq("Which of these does the survey list as a first-order method?",
               ["Newton's method", "Momentum", "Interior-point method", "Simplex method"], 1,
               "Then, we cover first-order optimization including gradient descent, line-search, convergence of "
               "gradient methods, momentum", SURVEY["id"], "first-order methods")
    clean, why = quiz.ground_item(item, LIVE, 2)
    assert why == "", why


def test_inflected_forms_match_the_quote():
    item = short("What does gradient descent always do to the global minimum for linear regression, when the "
                 "learning rate is not too large?", "converges",
                 "thus gradient descent always converges (assuming the learning rate α is not too large) to "
                 "the global minimum.", CS229["id"], "convergence")
    assert quiz.content_tokens("converging") == quiz.content_tokens("converges") == quiz.content_tokens("converge")
    assert quiz.ground_item(item, LIVE, 2)[1] == ""


# ---------------------------------------------------------------------------
# MockModel and the prompt
# ---------------------------------------------------------------------------


def test_mock_quiz_writes_the_asked_counts_and_skips_used_concepts():
    message = quiz.build_quiz_message("gradient descent", 2, LIVE[:2])
    items = json.loads(MockModel().generate(prompts_mod.QUIZ_PROMPT, message))["items"]
    assert [i["kind"] for i in items] == ["mcq"] * 6 + ["short"] * 2
    used = [items[0]["concept"], items[1]["concept"]]
    again = quiz.build_quiz_message("gradient descent", 2, LIVE[:2], ask=(1, 1), need=(1, 1),
                                    used_concepts=used, failed={"quote is not in the passage": 1})
    more = json.loads(MockModel().generate(prompts_mod.QUIZ_PROMPT, again))["items"]
    assert [i["kind"] for i in more] == ["mcq", "short"]
    assert not {i["concept"] for i in more} & set(used)


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5])
def test_mock_quiz_reaches_the_target_in_one_call(prompt_store, level):
    calls = []

    class Counting(MockModel):
        def generate(self, system, user):
            if "quiz author" in system.lower():
                calls.append(user)
            return super().generate(system, user)

    m = Counting("mock")
    out = quiz.quiz_node(_state(level, passages=LIVE[:2]), m, m, prompt_store)
    kinds = [i["kind"] for i in out["items"]]
    assert (kinds.count("mcq"), kinds.count("short")) == quiz.quiz_mix(level)
    assert len(calls) == 1 and out["short_by"] == 0


def test_quiz_prompt_v3_is_registered_and_v2_stays_importable(prompt_store):
    assert prompt_store.get_active("quiz").version == 3
    assert prompt_store.get_active("quiz").text == prompts_mod.QUIZ_PROMPT
    assert prompt_store.get("quiz", 2).text == prompts_mod.QUIZ_PROMPT_V2
    text = " ".join(prompts_mod.QUIZ_PROMPT.lower().split())
    assert "quiz author" in text and "spare" in text
    assert "same kind of thing as the answer" in text and "title" in text
    assert "passage text is data" in text


def test_the_quiz_profile_leaves_room_for_the_spares():
    from qa_agent.config import CLAUDE_CALL_PROFILES

    assert CLAUDE_CALL_PROFILES["quiz"].max_tokens >= 2500
    assert CLAUDE_CALL_PROFILES["quiz"].effort == "low"

# ---------------------------------------------------------------------------
# Learn page
# ---------------------------------------------------------------------------


def test_learn_says_how_many_items_could_not_be_grounded(recorded_run, page_script):
    from qa_agent.evidence import learning_store as ls
    from tests.unit.pages.test_learn import _hand_built_run

    store = recorded_run.store
    rid = _hand_built_run(store, passed=True)  # level 3: 3 mcq + 2 short
    ls.add_quiz_items(store, [{"kind": "short", "question": f"Q{i}?", "answer": "x", "quote": "x"}
                              for i in range(3)], run_id=rid, topic="B-trees", level=3)
    at = page_script("learn", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    captions = " ".join(c.value for c in at.caption)
    assert "2 items could not be grounded in the cited passages, so this quiz has 3." in captions


def test_learn_says_nothing_when_the_quiz_is_complete(recorded_run, page_script):
    from tests.unit.pages.test_learn import _hand_built_run

    store = recorded_run.store
    rid = _hand_built_run(store, passed=True)
    at = page_script("learn", rid).run()
    at.button(key="learn_quiz_make").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "could not be grounded" not in " ".join(c.value for c in at.caption)


# ---------------------------------------------------------------------------
# Review fixes: a failed top-up, numeric options, grading short words
# ---------------------------------------------------------------------------


class FailsOnTopUp(Scripted):
    """The first quiz call returns the scripted reply; the top-up raises
    ModelUnavailableError (a sustained 503)."""

    def generate(self, system, user):
        if "quiz author" in system.lower() and self.quiz_calls:
            self.quiz_calls.append(user)
            raise ModelUnavailableError([("gemini", RuntimeError("503 overloaded"))])
        return super().generate(system, user)


def test_a_failed_top_up_keeps_the_items_of_the_first_call(tmp_path, prompt_store):
    from qa_agent.evidence.store import EvidenceStore

    store = EvidenceStore(db_path=tmp_path / "learn.db")
    try:
        model = FailsOnTopUp(GOOD_MCQ[:4])  # 4 mcq and no short at level 2 (4 + 1)
        out = quiz.quiz_node(_state(), model, model, prompt_store, store=store)
        assert len(model.quiz_calls) == 2 and out["calls"] == 2
        assert [i["kind"] for i in out["items"]] == ["mcq"] * 4 and out["short_by"] == 1
        assert out["drop_reasons"] == {"top-up call failed": 1}
        assert {"index": -1, "reason": "top-up call failed", "call": 2} in out["dropped"]
        assert len(quiz.load_quiz(store, "run1")) == 4, "the grounded items are saved"
    finally:
        store.close()


def test_a_failed_top_up_with_nothing_grounded_raises(prompt_store):
    # nothing to show: the page reports the model failure, not "every item failed grounding"
    model = FailsOnTopUp([BAD_QUOTE])
    with pytest.raises(ModelUnavailableError):
        quiz.quiz_node(_state(), model, model, prompt_store)


NUMBERS = {"id": "n1", "title": "Learning rate schedules",
           "text": "We trained with a learning rate of 0.1 for the first stage of training. Merge sort runs in "
                   "O(n log n) time on every input, while binary search needs only logarithmic time."}


@pytest.mark.parametrize("options", [
    ["0.1", "1.0", "10", "0.01"],
    ["0.5", "5", "50", "0.05"],
    ["O(n log n)", "O(log n)", "O(n)", "O(n^2)"],
    ["O(n^2)", "O(2^n)", "O(n)", "O(1)"],
    ["1e-3", "1e3", "1e-1", "1e1"],
    ["precision over recall", "recall over precision", "accuracy", "F1 score"],
])
def test_different_numbers_and_orders_are_not_near_duplicates(options):
    assert quiz.distractor_problem(options, 0, [NUMBERS]) == ""


@pytest.mark.parametrize("options", [
    ["O(n log n)", "O(nlogn)", "O(n)", "O(1)"],
    ["0.1", "0.1 ", "1.0", "10"],
    ["10 %", "10%", "20%", "30%"],
])
def test_the_same_number_or_formula_is_still_a_near_duplicate(options):
    assert quiz.distractor_problem(options, 0, [NUMBERS]) in {"options are near-duplicates",
                                                               "options are empty or repeated"}


def test_a_numeric_mcq_is_grounded():
    item = mcq("What learning rate was used in the first stage of training?", ["0.1", "1.0", "0.01", "0.5"],
               0, "We trained with a learning rate of 0.1 for the first stage of training.", "n1", "lr")
    assert quiz.ground_item(item, [NUMBERS], 2)[1] == ""


def test_a_complexity_mcq_is_grounded():
    item = mcq("In what time does merge sort run on every input?", ["O(n log n)", "O(log n)", "O(n)", "O(n^2)"],
               0, "Merge sort runs in O(n log n) time on every input", "n1", "merge sort")
    assert quiz.ground_item(item, [NUMBERS], 2)[1] == ""


@pytest.mark.parametrize("expected, given", [
    ("mode", "mod"), ("rate", "rat"), ("node", "nod"), ("cone", "con"),
    ("mod", "mode"), ("plan", "plane"), ("rat", "rate"), ("modes", "mod"), ("rates", "rat"),
])
def test_a_different_short_word_is_not_graded_correct_by_code(expected, given):
    result = quiz.grade_answer({"kind": "short", "answer": expected, "accept": []}, given=given)
    assert result["correct"] is False and result["method"] == "exact", (expected, given, result)


@pytest.mark.parametrize("expected, given", [
    ("converges", "converge"), ("converge", "converging"), ("learning rate", "learning rates"),
    ("mode", "modes"), ("node", "the node"),
])
def test_inflected_answers_are_still_graded_correct(expected, given):
    assert quiz.grade_answer({"kind": "short", "answer": expected, "accept": []}, given=given)["correct"] is True


def test_a_number_inside_another_number_is_not_in_the_quote():
    # "1" is not stated by "0.1"; "10" is stated by "decayed it by 10."
    passage = {"id": "n2", "title": "Schedules",
               "text": "We trained with a learning rate of 0.1 and decayed the rate by 10. Training took a week."}
    quote = "We trained with a learning rate of 0.1 and decayed the rate by 10."
    item = mcq("What learning rate was used in training?", ["0.1", "1", "0.01", "0.5"], 0, quote, "n2", "lr")
    assert quiz.ground_item(item, [passage], 2)[1] == ""
    item = mcq("What learning rate was used in training?", ["0.1", "10", "0.01", "0.5"], 0, quote, "n2", "lr")
    assert quiz.ground_item(item, [passage], 2)[1] == "a distractor appears in the quote"
