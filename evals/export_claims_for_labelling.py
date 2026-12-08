"""Export a sample of verified claims for human labelling.

The plan measures verifier accuracy as agreement with your own labels on
100 sampled claims. This writes evals/claim_labels.jsonl, one JSON object
per line:

    {"claim_id", "run_id", "question", "claim", "passage_id", "passage_title",
     "passage_text", "evidence_span", "verdict", "label": ""}

Fill ``label`` with supported, contradicted or not_found. Rows with an
empty label are ignored by the eval runner. The script refuses to overwrite
a file that already holds labels unless --force is given.

Usage:
    uv run python evals/export_claims_for_labelling.py [--limit 100] [--seed 0]
                                                       [--out evals/claim_labels.jsonl]
                                                       [--db PATH] [--force]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qa_agent.evidence.store import EvidenceStore  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "evals" / "claim_labels.jsonl"
LABELS = ("supported", "contradicted", "not_found")


def export_claims(store: EvidenceStore, limit: int = 100, seed: int = 0) -> list[dict]:
    """Up to ``limit`` claims sampled with ``seed``, each with its first cited
    passage's title and text, ready for labelling."""
    claims = store.list_claims(limit=5000)
    rng = random.Random(seed)
    rng.shuffle(claims)
    rows = []
    for claim in claims[:limit]:
        try:
            passage_ids = json.loads(claim.get("passage_ids") or "[]")
        except json.JSONDecodeError:
            passage_ids = []
        passage = store.get_passage(passage_ids[0]) if passage_ids else None
        rows.append({
            "claim_id": claim["id"],
            "run_id": claim["run_id"],
            "question": claim.get("question", ""),
            "claim": claim["text"],
            "passage_id": passage_ids[0] if passage_ids else "",
            "passage_title": (passage or {}).get("title", ""),
            "passage_text": (passage or {}).get("text", ""),
            "evidence_span": claim.get("evidence_span", ""),
            "verdict": claim.get("verdict", ""),
            "label": "",
        })
    return rows


def has_labels(path: Path) -> bool:
    if not path.exists():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (row.get("label") or "").strip().lower() in LABELS:
            return True
    return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export claims for human labelling")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--db", type=Path, default=None, help="SQLite database (default: the configured one)")
    parser.add_argument("--force", action="store_true", help="Overwrite a file that already has labels")
    args = parser.parse_args(argv)

    if has_labels(args.out) and not args.force:
        raise SystemExit(f"{args.out} already holds labels; pass --force to overwrite them")

    store = EvidenceStore(db_path=args.db) if args.db else EvidenceStore()
    try:
        rows = export_claims(store, limit=args.limit, seed=args.seed)
    finally:
        store.close()
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} claims to {args.out}; fill 'label' with one of {', '.join(LABELS)}")


if __name__ == "__main__":
    main()
