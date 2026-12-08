"""Rebuild the Chroma index from the SQLite store.

SQLite is the source of truth: every library chunk (library_chunks plus
library_resources) and every run passage (passages) is stored there. The
Chroma directory is derived data, so when it is lost or corrupted it can
be rebuilt into a fresh directory with the same ids and metadata the
ingest and retrieve paths write.
"""

from __future__ import annotations

import json
from pathlib import Path

from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import get_tier

BATCH = 256


def _library_entries(store: EvidenceStore) -> list[dict]:
    rows = store._conn.execute(
        "SELECT c.id, c.text, c.section, c.sequence, c.metadata_json, "
        "r.name, r.type, r.topic, r.licence "
        "FROM library_chunks c JOIN library_resources r ON r.id = c.resource_id"
    ).fetchall()
    entries = []
    for row in rows:
        meta = json.loads(row["metadata_json"] or "{}")
        entries.append({
            "id": row["id"], "text": row["text"], "source": "library", "kind": "library",
            "tier": get_tier("library"),
            "resource_id": meta.get("resource_id"), "resource_name": row["name"],
            "topic": row["topic"], "level": meta.get("level"), "type": row["type"],
            "licence": row["licence"], "url": meta.get("url"), "section": row["section"],
            "sequence": row["sequence"], "title": row["name"],
        })
    return entries


def _run_entries(store: EvidenceStore) -> list[dict]:
    from qa_agent.nodes.retrieve import _index_entry

    rows = store._conn.execute(
        "SELECT id, run_id, source, tier, doi, title, text, year FROM passages"
    ).fetchall()
    return [_index_entry(row["run_id"], dict(row)) for row in rows]


def rebuild_index(store: EvidenceStore, target_dir: Path) -> dict:
    """Write every stored chunk and passage into a new index at ``target_dir``.

    ``target_dir`` must not exist yet, so a live index is never written.
    Returns counts: library, run, indexed (blank texts are skipped by the index).
    """
    target_dir = Path(target_dir)
    if target_dir.exists():
        raise FileExistsError(f"{target_dir} already exists; rebuild into a new folder")
    index = EvidenceIndex(persist_dir=target_dir)
    library = _library_entries(store)
    runs = _run_entries(store)
    for entries in (library, runs):
        for start in range(0, len(entries), BATCH):
            index.add_passages(entries[start:start + BATCH])
    return {"library": len(library), "run": len(runs), "indexed": index.count()}
