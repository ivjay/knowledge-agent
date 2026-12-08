"""Candidate eval questions from the learning library (DeepEval Synthesizer).

Reads library chunks read-only from the store, groups consecutive chunks of
one resource into small contexts, and asks deepeval's Synthesizer
(generate_goldens_from_contexts) for one question per context with its
expected answer. Each golden becomes a row in the evals/questions.jsonl
schema with ``status: "candidate"`` and is appended to evals/candidates.jsonl.

questions.jsonl is never written: the owner reads the candidates and copies
the good ones across by hand (``reference`` then feeds the DeepEval report's
expected answers). Free judges only by default (the generator and the
critic are different families when two are available); evolutions are off
and the critic gets one retry, so a context costs a handful of calls.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from qa_agent.evals import judges as J
from qa_agent.evals.judge_report import norm_question, open_readonly

CANDIDATE_TYPE = "library"
SCENARIO = "A computer-science student asks a research question about a topic from their reading."
TASK = "Answer computer-science questions from cited scholarly and textbook passages."
INPUT_FORMAT = ("One self-contained English question under 250 characters that the passages answer; "
                "it must not mention 'the passage', 'the text' or 'the context'.")
EXPECTED_FORMAT = "Two to four sentences that answer the question using only the passages."


@dataclass(frozen=True)
class Context:
    resource_id: str
    resource_name: str
    chunk_ids: tuple[str, ...]
    texts: tuple[str, ...]


def load_contexts(db_path: Path | str, *, n_contexts: int = 5, chunks_per_context: int = 2,
                  max_chunk_chars: int = 1800, min_chunk_chars: int = 200, seed: int = 7,
                  resource_ids: Sequence[str] | None = None) -> list[Context]:
    """``n_contexts`` contexts of ``chunks_per_context`` consecutive chunks,
    spread over the resources (deterministic for a seed)."""
    conn = open_readonly(db_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "library_chunks" not in tables:
            return []
        names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM library_resources")} \
            if "library_resources" in tables else {}
        rows = conn.execute("SELECT id, resource_id, text, sequence FROM library_chunks "
                            "ORDER BY resource_id, sequence, id").fetchall()
    finally:
        conn.close()
    by_res: dict[str, list] = {}
    for r in rows:
        if resource_ids and r["resource_id"] not in resource_ids:
            continue
        if len((r["text"] or "").strip()) < min_chunk_chars:
            continue
        by_res.setdefault(r["resource_id"], []).append(r)
    windows: dict[str, list[Context]] = {}
    for rid, chunks in by_res.items():
        for i in range(0, len(chunks) - chunks_per_context + 1, chunks_per_context):
            part = chunks[i:i + chunks_per_context]
            texts = tuple(" ".join(c["text"].split())[:max_chunk_chars] for c in part)
            windows.setdefault(rid, []).append(
                Context(rid, names.get(rid, rid), tuple(c["id"] for c in part), texts))
    rng = random.Random(seed)
    for items in windows.values():
        rng.shuffle(items)
    picked: list[Context] = []
    order = sorted(windows)
    while len(picked) < n_contexts and any(windows.values()):
        for rid in order:
            if windows[rid] and len(picked) < n_contexts:
                picked.append(windows[rid].pop())
    return picked


def make_synthesizer(generator, critic):
    """deepeval Synthesizer: no evolutions, one critic retry, our styling."""
    J.prepare_deepeval_env()
    from deepeval.synthesizer import Synthesizer
    from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, StylingConfig

    return Synthesizer(
        model=generator, async_mode=False,
        filtration_config=FiltrationConfig(critic_model=critic, max_quality_retries=1,
                                           synthetic_input_quality_threshold=0.5),
        evolution_config=EvolutionConfig(num_evolutions=0),
        styling_config=StylingConfig(scenario=SCENARIO, task=TASK, input_format=INPUT_FORMAT,
                                     expected_output_format=EXPECTED_FORMAT),
    )


def generate(contexts: Sequence[Context], synthesizer, *, per_context: int = 1) -> list[Any]:
    """Goldens for ``contexts`` (deepeval Golden objects, in context order)."""
    if not contexts:
        return []
    return synthesizer.generate_goldens_from_contexts(
        contexts=[list(c.texts) for c in contexts],
        include_expected_output=True,
        max_goldens_per_context=per_context,
        source_files=[c.resource_name for c in contexts],
        _send_data=False,
    )


_WS = re.compile(r"\s+")


def candidate_rows(goldens: Iterable[Any], contexts: Sequence[Context], *,
                   generator: str, existing: Iterable[dict] = ()) -> list[dict]:
    """Goldens -> questions.jsonl rows with status "candidate"; drops empty
    inputs, duplicates and questions already in ``existing``."""
    seen = {norm_question(q.get("question")) for q in existing}
    by_texts = {tuple(c.texts): c for c in contexts}
    rows = []
    created = datetime.now(timezone.utc).date().isoformat()
    for g in goldens:
        question = _WS.sub(" ", str(getattr(g, "input", "") or "")).strip()
        key = norm_question(question)
        if not question or key in seen:
            continue
        seen.add(key)
        ctx = by_texts.get(tuple(getattr(g, "context", None) or ()))
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
        source = ctx.resource_name if ctx else str(getattr(g, "source_file", "") or "library")
        rows.append({
            "id": f"cand-{digest}",
            "question": question,
            "type": CANDIDATE_TYPE,
            "expected_behavior": "answer",
            "notes": f"Synthesized from the library: {source}",
            "reference": _WS.sub(" ", str(getattr(g, "expected_output", "") or "")).strip(),
            "source_chunk_ids": list(ctx.chunk_ids) if ctx else [],
            "status": "candidate",
            "generator": generator,
            "created": created,
        })
    return rows


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def append_candidates(rows: Sequence[dict], path: Path, *, questions_file: Path | None = None) -> int:
    """Append to ``path`` (never questions.jsonl); returns rows written."""
    path = Path(path)
    if questions_file is not None and path.resolve() == Path(questions_file).resolve():
        raise ValueError("candidates are never written to questions.jsonl")
    existing = {norm_question(r.get("question")) for r in read_jsonl(path)}
    fresh = [r for r in rows if norm_question(r["question"]) not in existing]
    if fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for r in fresh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(fresh)


def estimate_calls(n_contexts: int, per_context: int = 1) -> int:
    """Generator + critic calls: per context one input call, one critic call
    (two with the retry) and one expected-output call per golden."""
    return n_contexts * (1 + per_context * 3)
