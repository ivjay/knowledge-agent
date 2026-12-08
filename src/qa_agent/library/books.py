"""Recommended books (plan: "Recommended books, target 50").

A book enters the list only with a recommendation link: a page where a
named person recommends it. No book text is stored. ``library/books.yaml``
holds the proposals; ``seed_books`` loads the accepted ones into the store.

Usage as a module::

    python -m qa_agent.library.books [--books PATH]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from qa_agent.config import PROJECT_ROOT
from qa_agent.evidence.store import EvidenceStore

logger = logging.getLogger(__name__)

DEFAULT_BOOKS = PROJECT_ROOT / "library" / "books.yaml"


def _is_http(url) -> bool:
    return isinstance(url, str) and url.strip().lower().startswith(("http://", "https://"))


def load_books(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """(accepted, rejected) entries of a books.yaml file.

    An entry is rejected (with a "reason") when its title is blank or its
    recommendation_url is missing, blank or not http(s). A missing file
    yields two empty lists.
    """
    path = Path(path) if path is not None else DEFAULT_BOOKS
    if not path.exists():
        logger.warning("Books file not found at %s", path)
        return [], []
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    entries = data.get("books") if isinstance(data, dict) else None
    accepted, rejected = [], []
    for raw in entries or []:
        if not isinstance(raw, dict):
            rejected.append({"entry": raw, "reason": "not a mapping"})
            continue
        entry = {
            "title": str(raw.get("title") or "").strip(),
            "author": str(raw.get("author") or "").strip(),
            "recommended_by": str(raw.get("recommended_by") or "").strip(),
            "recommendation_url": str(raw.get("recommendation_url") or "").strip(),
            "notes": str(raw.get("notes") or "").strip(),
            "proposed": bool(raw.get("proposed", False)),
        }
        if not entry["title"]:
            rejected.append({**entry, "reason": "blank title"})
        elif not _is_http(entry["recommendation_url"]):
            rejected.append({**entry, "reason": "missing or non-http recommendation_url"})
        else:
            accepted.append(entry)
    return accepted, rejected


def seed_books(store: EvidenceStore, path: Path | None = None) -> int:
    """Add the accepted books not yet in the store (by title + link). Returns
    the number added."""
    accepted, rejected = load_books(path)
    for item in rejected:
        logger.warning("Book rejected (%s): %s", item.get("reason"), item.get("title") or item.get("entry"))
    existing = {(b["title"], b["recommendation_url"]) for b in store.list_books()}
    added = 0
    for entry in accepted:
        key = (entry["title"], entry["recommendation_url"])
        if key in existing:
            continue
        notes = entry["notes"]
        if entry["recommended_by"]:
            notes = f"recommended by {entry['recommended_by']}" + (f"; {notes}" if notes else "")
        store.add_book(entry["title"], entry["author"], entry["recommendation_url"], notes)
        existing.add(key)
        added += 1
    logger.info("Seeded %d books (%d rejected).", added, len(rejected))
    return added


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Load library/books.yaml into the store")
    parser.add_argument("--books", type=Path, default=DEFAULT_BOOKS)
    args = parser.parse_args()

    from qa_agent.config import get_settings

    store = EvidenceStore(db_path=get_settings().db_path)
    try:
        print(f"Added {seed_books(store, args.books)} books; {len(store.list_books())} in the list.")
    finally:
        store.close()
