"""Answer-cache rows for page tests, written straight to the table.

``seed_entry(store, run_id, ...)`` stores a run as its question's cache row
without the storage policy (page tests use the recorded replay run, which
the policy would refuse), with an optional embedding.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from qa_agent.evidence import answer_cache as ac

VOCAB = ("binary", "search", "sorted", "list", "value", "find", "attention", "transformer",
         "gradient", "descent", "backpropagation", "chain", "rule", "how", "does", "what", "is", "a")


def fake_embed(text: str) -> np.ndarray:
    """Bag of words over a small vocabulary: similar questions share words."""
    words = ac.normalize_question(text).split()
    return np.array([float(words.count(w)) for w in VOCAB] + [0.01], dtype=np.float32)


def seed_entry(store, run_id: str, *, tier: str = "claude", hits: int = 0, pinned: int = 0,
               embed: bool = False, days: int = 30) -> str:
    """Write the run as its question's cache row; returns the key."""
    run = store.get_run(run_id)
    key = ac.normalize_question(run["question"])
    now = datetime.now(UTC)
    blob = None
    if embed:
        vec = fake_embed(key)
        blob = (vec / np.linalg.norm(vec)).astype(np.float32).tobytes()
    store._conn.execute(
        "INSERT OR REPLACE INTO answer_cache (key, question, run_id, status, model_tier, embedding, "
        "created_at, expires_at, pinned, hits, last_hit_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        (key, run["question"], run_id, run["status"], tier, blob, now.isoformat(),
         (now + timedelta(days=days)).isoformat(), pinned, hits),
    )
    store._conn.commit()
    return key
