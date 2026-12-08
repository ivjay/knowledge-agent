"""Seed practitioner advice into the EvidenceStore and promote lines once a
source link is attached.

All seed entries are unverified (no ``source_url``): the agent may use the
idea but must not attribute it. ``promote_advice`` verifies a line only
when its link opens.

Usage as a module::

    python -m qa_agent.library.seed_advice
"""

from __future__ import annotations

import logging
from typing import Callable

import httpx

from qa_agent.evidence.store import EvidenceStore

logger = logging.getLogger(__name__)

USER_AGENT = "qa-agent-library/0.1 (link check)"

# ---------------------------------------------------------------------------
# Advice corpus
# ---------------------------------------------------------------------------

_ADVICE: list[dict] = [
    # Andrew Ng
    {"practitioner": "Andrew Ng", "statement": "Start with the simplest model that could work, then iterate", "topic": "ai_ml"},
    {"practitioner": "Andrew Ng", "statement": "Spend time understanding your data before building models", "topic": "ai_ml"},
    {"practitioner": "Andrew Ng", "statement": "Machine learning is a highly iterative process", "topic": "ai_ml"},
    {"practitioner": "Andrew Ng", "statement": "Focus on getting your first system working end-to-end", "topic": "ai_ml"},
    # Jeremy Howard
    {"practitioner": "Jeremy Howard", "statement": "Learn by doing, not just by studying theory", "topic": "ai_ml"},
    {"practitioner": "Jeremy Howard", "statement": "Start with practical applications, understand theory later", "topic": "ai_ml"},
    {"practitioner": "Jeremy Howard", "statement": "Use transfer learning whenever possible", "topic": "ai_ml"},
    # Ilya Sutskever
    {"practitioner": "Ilya Sutskever", "statement": "Read the most important papers deeply rather than many superficially", "topic": "ai_ml"},
    {"practitioner": "Ilya Sutskever", "statement": "Understand the fundamentals of optimization and generalization", "topic": "ai_ml"},
    # Yann LeCun
    {"practitioner": "Yann LeCun", "statement": "Self-supervised learning is the key to building intelligent systems", "topic": "ai_ml"},
    {"practitioner": "Yann LeCun", "statement": "Energy-based models provide a unifying framework for learning", "topic": "ai_ml"},
    {"practitioner": "Yann LeCun", "statement": "Don't just optimize, understand what the objective really means", "topic": "ai_ml"},
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def seed_advice(store: EvidenceStore) -> int:
    """Insert the seed advice that is not in the store yet (idempotent on
    practitioner + statement). Returns the number of rows added."""
    existing = {(a["practitioner"], a["statement"]) for a in store.get_advice()}
    count = 0
    for entry in _ADVICE:
        if (entry["practitioner"], entry["statement"]) in existing:
            continue
        store.add_advice(
            practitioner=entry["practitioner"],
            statement=entry["statement"],
            source_url=None,
            verified=False,
            topic=entry["topic"],
        )
        count += 1
    logger.info("Seeded %d practitioner advice entries.", count)
    return count


def link_opens(url: str, timeout: float = 15.0) -> bool:
    """True when the url answers with a status below 400 (HEAD, then GET)."""
    headers = {"User-Agent": USER_AGENT}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            try:
                response = client.head(url)
                if response.status_code < 400:
                    return True
            except httpx.HTTPError:
                pass
            response = client.get(url)
            return response.status_code < 400
    except httpx.HTTPError as exc:
        logger.warning("Link check failed for %s: %s", url, exc)
        return False


def promote_advice(
    store: EvidenceStore,
    advice_id: str,
    source_url: str,
    check_link: bool = True,
    opener: Callable[[str], bool] | None = None,
) -> bool:
    """Attach a source link to an advice line and mark it verified, but only
    when the link is an http(s) url that opens (``opener`` defaults to
    link_opens; tests pass a stub). Returns True when promoted."""
    url = (source_url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        logger.warning("Advice %s not promoted: %r is not an http(s) url", advice_id, source_url)
        return False
    if check_link:
        opens = (opener or link_opens)(url)
        if not opens:
            logger.warning("Advice %s not promoted: %s does not open", advice_id, url)
            return False
    store.verify_advice(advice_id, url)
    return True


# ---------------------------------------------------------------------------
# CLI entry point: python -m qa_agent.library.seed_advice
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from qa_agent.config import get_settings

    settings = get_settings()
    store = EvidenceStore(db_path=settings.db_path)

    try:
        added = seed_advice(store)
        logger.info("Done. Added %d advice entries.", added)
    finally:
        store.close()
