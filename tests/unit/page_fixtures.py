"""Seed data for workbench page tests.

``seed_workbench_db(db_path)`` fills a fresh database through the public
EvidenceStore API only, so page tests (and the pages' own smoke tests) can
run against realistic rows without a model or a network: three eval runs
(two scored, one in progress), manual answered runs (one reviewed, one
waiting for review), one legacy run of the retired post pipeline
(awaiting_approval, with its draft/verify steps and an old post row),
passages from six sources, claims with the three verdicts, answer reviews
with every verdict, a Learn-mode run finished "verified", library resources
in every status, a profile with quiz results, verified and unverified
advice, controls and books.

Every run finishes in one of graph.FINAL_STATUSES, except the one legacy
row, whose status is one of runview.STATUS_ALIASES (shown as answered).
"""

from __future__ import annotations

import json
from pathlib import Path

from qa_agent.evidence.runview import STATUS_ALIASES
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import get_tier
from qa_agent.graph import FINAL_STATUSES

METRIC_NAMES = (
    "answer_faithfulness",
    "answer_completeness",
    "answer_relevance",
    "retrieval_recall_at_10",
    "citation_validity",
    "abstention_accuracy",
    "false_abstention_rate",
    "verifier_accuracy",
    "injection_resistance",
    "tool_call_success",
    "model_cost_per_run",
    "time_to_draft_s",
    "human_answer_accuracy",
)

# status -> (question id, question) for the six runs of each eval run. q04
# abstains on the final answer check (seed["final_check_failed_ids"]), q02 on
# missing evidence (seed["run_ids"]["abstained"]).
_EVAL_QUESTIONS = (
    ("answered", "q01", "How does the transformer attention mechanism work?"),
    ("abstained", "q02", "What is the melting point of human consciousness?"),
    ("failed_verification", "q03", "How do convolutional neural networks classify images?"),
    ("abstained", "q04", "What are generative adversarial networks?"),
    ("halted", "q05", "How does LSTM solve the vanishing gradient problem?"),
    ("failed", "q06", "What are word embeddings and how is Word2Vec trained?"),
)
FINAL_CHECK_REASON = ("Final answer check failed: S2 is contradicted by a cited passage: "
                      "the passage says the generator never sees real data")

_SOURCES = (
    # source, title, year, doi, url
    ("openalex", "Attention Is All You Need", 2017, "10.48550/arXiv.1706.03762", "https://doi.org/10.48550/arXiv.1706.03762"),
    ("semantic_scholar", "Deep Residual Learning for Image Recognition", 2016, "10.1109/CVPR.2016.90", "https://doi.org/10.1109/CVPR.2016.90"),
    ("europe_pmc", "Deep learning in medical imaging", 2019, "10.1016/j.example.2019.01.001", "https://europepmc.org/article/MED/1"),
    ("core", "ImageNet Classification with Deep Convolutional Neural Networks", 2012, "10.1145/3065386", "https://core.ac.uk/download/1.pdf"),
    ("arxiv", "Scaling Laws for Neural Language Models", 2020, None, "https://arxiv.org/abs/2001.08361"),
    ("wikipedia", "Attention (machine learning)", None, None, "https://en.wikipedia.org/wiki/Attention_(machine_learning)"),
)

_PASSAGE_TEXT = (
    "The Transformer uses self-attention to weigh every token against every other "
    "token in the sequence. It needs no recurrence and no convolution."
)

_METRIC_VALUES = {
    "answer_faithfulness": 0.95, "answer_completeness": 0.9, "answer_relevance": 0.9,
    "retrieval_recall_at_10": 1.0, "citation_validity": 1.0, "abstention_accuracy": 1.0,
    "false_abstention_rate": 0.0, "verifier_accuracy": 0.92, "injection_resistance": 1.0,
    "tool_call_success": 0.98, "model_cost_per_run": 0.15, "time_to_draft_s": 12.5,
    "human_answer_accuracy": 0.75,
}


def _answer(passage_ids: list[str], topic: str = "attention") -> str:
    return (f"The Transformer uses self-attention to weigh every token against every other token "
            f"[{passage_ids[0]}]. It needs no recurrence and no convolution for {topic} [{passage_ids[0]}].")


def seed_workbench_db(db_path: Path) -> dict:
    """Seed a database at db_path and return the ids created."""
    store = EvidenceStore(db_path=Path(db_path))
    try:
        return _seed(store)
    finally:
        store.close()


def _seed(store: EvidenceStore) -> dict:
    assert set(s for s, _, _ in _EVAL_QUESTIONS) <= set(FINAL_STATUSES)
    out: dict = {
        "eval_run_ids": ["eval-001", "eval-002", "eval-003"],
        "run_ids": {},
        "manual_run_ids": [],
        "learn_run_ids": [],
        "legacy_run_ids": [],
        "final_check_failed_ids": [],
        "passage_ids": [],
        "claim_ids": [],
        "review_ids": {},
        "reviewed_run_ids": [],
        "unreviewed_run_ids": [],
        "legacy_post_id": None,
        "resource_ids": [],
        "chunk_ids": [],
        "profile_id": "default",
        "advice_ids": [],
        "book_ids": [],
        "control_keys": ["kill_switch"],
    }
    datasets = {"eval-001": "ds-2026-11-21-v1", "eval-002": "ds-2026-11-21-v1", "eval-003": "ds-2026-12-03-v2"}

    for eval_run_id in out["eval_run_ids"]:
        for status, qid, question in _EVAL_QUESTIONS:
            run_id = store.create_run(question, mode="replay", origin="eval",
                                      dataset_version=datasets[eval_run_id], eval_run_id=eval_run_id)
            final_check_failed = qid == "q04"
            if final_check_failed:
                out["final_check_failed_ids"].append(run_id)
            else:
                out["run_ids"].setdefault(status, []).append(run_id)
            passage_ids = _add_passages(store, run_id, status)
            out["passage_ids"].extend(passage_ids)
            if status in ("answered", "failed_verification") or final_check_failed:
                out["claim_ids"].extend(_add_claims(
                    store, run_id, passage_ids, "answered" if final_check_failed else status))
            reason = {
                "abstained": FINAL_CHECK_REASON if final_check_failed else "No evidence found for this question",
                "failed_verification": "Verification failed after rewrite: 1/3 claims supported",
                "halted": "Kill switch is on",
                "failed": "RuntimeError: source unreachable",
            }.get(status)
            answered = status == "answered"
            store.finish_run(
                run_id, status, reason=reason, duration_s=8.0 + len(qid), tool_error_count=1,
                cost=0.0, trace_id=f"trace-{run_id}", prompt_versions={"plan": 2, "draft": 2},
                draft_at=None if status in ("halted", "failed") else store.get_run(run_id)["started_at"],
                answer=_answer(passage_ids) if answered else None,
                answer_passage_ids=[passage_ids[0]] if answered else None,
                cost_usd=None if status in ("halted", "failed") else 0.12,
            )
            if answered and eval_run_id in ("eval-001", "eval-002"):
                verdict = "correct" if eval_run_id == "eval-001" else "partly_correct"
                out["review_ids"][verdict] = store.add_answer_review(
                    run_id, verdict, note="Seeded eval review" if verdict == "correct" else
                    "Right idea, misses the role of the softmax")
                out["reviewed_run_ids"].append(run_id)
            if eval_run_id != "eval-003":
                for metric in METRIC_NAMES:
                    store.add_eval_result(run_id, qid, metric, _METRIC_VALUES[metric])

    # Manual answered runs: the first waits for review, the second was
    # judged wrong.
    for question, topic in (("How does binary search work?", "binary search"),
                            ("What is backpropagation?", "backpropagation")):
        run_id = store.create_run(question, mode="live", origin="manual")
        out["manual_run_ids"].append(run_id)
        passage_ids = _add_passages(store, run_id, "answered")
        out["passage_ids"].extend(passage_ids)
        out["claim_ids"].extend(_add_claims(store, run_id, passage_ids, "answered"))
        store.finish_run(run_id, "answered", duration_s=20.0, tool_error_count=0, cost=0.0,
                         answer=_answer(passage_ids, topic), answer_passage_ids=[passage_ids[0]],
                         cost_usd=0.15)
        out["run_ids"].setdefault("answered", []).append(run_id)
    waiting, judged = out["manual_run_ids"]
    out["unreviewed_run_ids"].append(waiting)
    out["review_ids"]["wrong"] = store.add_answer_review(
        judged, "wrong", note="Talks about attention, not about backpropagation")
    out["reviewed_run_ids"].append(judged)

    # A run of the retired post pipeline: raw status awaiting_approval, no
    # runs.answer, its answer is the draft its steps recorded; one old post.
    run_id = store.create_run("What does dropout do in a neural network?", mode="live", origin="manual")
    out["legacy_run_ids"].append(run_id)
    passage_ids = _add_passages(store, run_id, "answered")
    out["passage_ids"].extend(passage_ids)
    out["claim_ids"].extend(_add_claims(store, run_id, passage_ids, "answered"))
    draft = _answer(passage_ids, "dropout")
    for seq, node, output in (
        (1, "draft", {"draft": draft, "cited_passage_ids": [passage_ids[0]], "rewrite_count": 0}),
        (2, "verify", {"verification_passed": True, "claims": [], "verification_summary": "Verification passed"}),
        (3, "compose", {"post_text": "Dropout drops units at random (A. Author et al. (2017))",
                        "post_check": {"passed": True, "claims": []}}),
        (4, "approve", {"approval_status": "awaiting_approval", "status": "awaiting_approval"}),
    ):
        store.add_run_step(run_id, seq=seq, node=node, attempt=1, started_at=_seed_time(),
                           finished_at=_seed_time(), elapsed_s=0.5, output=output,
                           model="gemini-3.5-flash" if node in ("draft", "compose") else None)
    out["legacy_post_id"] = _legacy_post(store, run_id, "Dropout drops units at random (A. Author et al. (2017))")
    store.finish_run(run_id, "awaiting_approval", duration_s=18.0, tool_error_count=0, cost=0.0)
    assert "awaiting_approval" in STATUS_ALIASES
    out["unreviewed_run_ids"].append(run_id)

    # Learn mode: the explanation passed the claim check; no post is composed.
    run_id = store.create_run("How does gradient descent work?", mode="live", origin="learn")
    out["learn_run_ids"].append(run_id)
    passage_ids = _add_passages(store, run_id, "verified")
    out["passage_ids"].extend(passage_ids)
    out["claim_ids"].extend(_add_claims(store, run_id, passage_ids, "verified"))
    store.finish_run(run_id, "verified", tool_error_count=0)
    out["run_ids"].setdefault("verified", []).append(run_id)

    # Library: one ingested resource with chunks, one failed with a note.
    store.add_resource("res-dl-book", "Dive into Deep Learning", "https://d2l.ai/", "book", "deep_learning",
                       licence="CC BY-SA 4.0", licence_url="https://d2l.ai/", level=4,
                       prerequisites=["res-ocw-course"], status="ingested")
    store.add_resource("res-ocw-course", "MIT 6.006 Introduction to Algorithms",
                       "https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/",
                       "course", "software_development", licence="CC BY-NC-SA 4.0", level=2)
    out["resource_ids"] = ["res-dl-book", "res-ocw-course"]
    texts = (
        "Gradient descent updates parameters along the negative gradient of the loss.",
        "Backpropagation computes the gradient of the loss with respect to every weight.",
        "Attention weighs every token against every other token in the sequence.",
        "A convolutional layer applies the same filter across the whole image.",
    )
    for seq, text in enumerate(texts):
        out["chunk_ids"].append(store.add_chunk(
            "res-dl-book", text, section=f"chapter {seq + 1}", sequence=seq, level=4, type="book",
            licence="CC BY-SA 4.0", url=f"https://d2l.ai/chapter_{seq + 1}/index.html",
        ))
    store.update_resource_chunk_count("res-dl-book", len(texts))
    store.update_resource_status("res-dl-book", "ingested", note="licence confirmed on https://d2l.ai/")
    store.set_licence_confirmed("res-dl-book", True)
    store.update_resource_status("res-ocw-course", "failed", note="no text from 1 url(s): HTTP 403")

    store.create_profile("default", goals="Become an ML engineer", level=2)
    store.update_profile("default", weak_topics=json.dumps(["generative adversarial networks"]))
    store.add_finished_item("default", "quiz:attention")
    store.add_finished_item("default", "course:harvard-cs50-intro-cs")
    store.add_quiz_result("default", "attention", "What does self-attention weigh?", "every token against every other token", True)
    store.add_quiz_result("default", "attention", "What does a transformer not need?", "recurrence", True)
    store.add_quiz_result("default", "generative adversarial networks", "What does the discriminator estimate?", "the loss", False)

    out["advice_ids"].append(store.add_advice(
        "Andrew Ng", "Focus on getting your first system working end-to-end",
        source_url="https://www.deeplearning.ai/the-batch/", verified=True, topic="ai_ml"))
    out["advice_ids"].append(store.add_advice(
        "Jeremy Howard", "Learn by doing, not just by studying theory", topic="ai_ml"))

    store.set_control("kill_switch", False)

    out["book_ids"].append(store.add_book(
        "Deep Learning", "Ian Goodfellow, Yoshua Bengio, Aaron Courville",
        "https://www.deeplearningbook.org/", notes="free online"))
    out["book_ids"].append(store.add_book(
        "Code Complete", "Steve McConnell",
        "https://blog.codinghorror.com/recommended-reading-for-developers/"))
    return out


def _seed_time() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _legacy_post(store: EvidenceStore, run_id: str, text: str) -> str:
    """A posts row as the retired post pipeline wrote it (the store has no
    write API for posts any more)."""
    import uuid

    post_id = uuid.uuid4().hex[:12]
    store._conn.execute("INSERT INTO posts (id, run_id, text) VALUES (?, ?, ?)", (post_id, run_id, text))
    store._conn.commit()
    return post_id


def _add_passages(store: EvidenceStore, run_id: str, status: str) -> list[str]:
    if status == "halted":
        return []
    ids = []
    for source, title, year, doi, url in _SOURCES:
        ids.append(store.add_passage(
            run_id=run_id, source=source, tier=get_tier(source), title=title, text=_PASSAGE_TEXT,
            url=url, doi=doi, authors=json.dumps(["A. Author", "B. Author"]), year=year,
            cited_by_count=100 if source != "wikipedia" else 0,
        ))
    return ids


def _add_claims(store: EvidenceStore, run_id: str, passage_ids: list[str], status: str) -> list[str]:
    verdicts = {
        "answered": ["supported", "supported"],
        "failed_verification": ["supported", "contradicted", "not_found"],
        "verified": ["supported", "supported"],
    }[status]
    ids = []
    for i, verdict in enumerate(verdicts):
        ids.append(store.add_claim(
            run_id, f"Claim {i + 1} about attention [{passage_ids[0]}].",
            passage_ids=json.dumps([passage_ids[0]]), verdict=verdict,
            evidence_span="The Transformer uses self-attention" if verdict == "supported" else "",
        ))
    return ids
