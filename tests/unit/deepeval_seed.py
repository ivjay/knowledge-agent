"""A small store for the DeepEval report tests (written once, then read-only).

Runs (writer -> checker -> human):
- claude:  Claude Opus wrote, our checker passed, human said "wrong"; it is
  eval question q01 (expected_title known);
- gemini:  Gemini wrote, Groq checked, human said "correct"; no question
  match, so no expected answer;
- groq:    GPT-OSS on Groq wrote, no review;
- abstain: abstained, nothing to judge.
"""

from __future__ import annotations

from pathlib import Path

from qa_agent.evidence.store import EvidenceStore

QUESTIONS = [
    {"id": "q01", "question": "How does the transformer attention mechanism work?",
     "type": "single_paper", "expected_behavior": "answer", "notes": "Vaswani et al. 2017",
     "expected_title": "Attention Is All You Need"},
]


def _answered(store: EvidenceStore, question: str, writer: str, checker: str, *,
              eval_run_id: str | None = None, faithfulness: float = 1.0) -> str:
    run_id = store.create_run(question, mode="replay", origin="eval" if eval_run_id else "manual",
                              eval_run_id=eval_run_id)
    pids = store.add_passages(run_id, [
        {"source": "openalex", "tier": 1, "title": "Attention Is All You Need",
         "text": "The Transformer relies entirely on attention to draw global dependencies."},
        {"source": "wikipedia", "tier": 4, "title": "Attention (machine learning)",
         "text": "Attention weighs the relevance of each token to every other token."},
        {"source": "arxiv", "tier": 3, "title": "Unrelated", "text": "Bananas are yellow."},
    ])
    answer = (f"The Transformer relies entirely on attention [{pids[0]}]. "
              f"Attention weighs each token against every other token [{pids[1]}].")
    store.add_run_step(run_id, seq=1, node="plan", attempt=1, started_at="t", finished_at="t",
                       elapsed_s=0.1, model=checker, output={"plan": {}})
    store.add_run_step(run_id, seq=2, node="draft", attempt=1, started_at="t", finished_at="t",
                       elapsed_s=0.1, model=writer, output={"draft": answer})
    store.add_run_step(run_id, seq=3, node="verify", attempt=1, started_at="t", finished_at="t",
                       elapsed_s=0.1, model=checker,
                       output={"verification_passed": True, "faithfulness": faithfulness,
                               "relevance_score": 0.9})
    store.add_run_step(run_id, seq=4, node="final_check", attempt=1, started_at="t", finished_at="t",
                       elapsed_s=0.1, model=checker,
                       output={"final_check": {"passed": True, "skipped": False}, "answer": answer})
    store.finish_run(run_id, "answered", answer=answer, answer_passage_ids=pids[:2])
    return run_id


def seed_judge_db(path: Path) -> dict[str, str]:
    store = EvidenceStore(db_path=path)
    try:
        ids = {}
        ids["claude"] = _answered(store, QUESTIONS[0]["question"], "claude-opus-5-5",
                                  "claude-haiku-5-5", eval_run_id="eval-x")
        store.add_eval_result(ids["claude"], "q01", "answer_faithfulness", 1.0)
        store.add_answer_review(ids["claude"], "wrong", note="misses multi-head attention")
        ids["gemini"] = _answered(store, "What is attention in neural networks?",
                                  "gemini-3.5-flash", "openai/gpt-oss-120b", faithfulness=0.8)
        store.add_answer_review(ids["gemini"], "correct")
        ids["groq"] = _answered(store, "Why does attention scale with sequence length?",
                                "openai/gpt-oss-120b", "openai/gpt-oss-120b")
        ab = store.create_run("What is the melting point of consciousness?", mode="replay")
        store.finish_run(ab, "abstained", reason="No evidence found")
        ids["abstain"] = ab
        return ids
    finally:
        store.close()
