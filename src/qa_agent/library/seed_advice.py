"""Seed practitioner advice into the EvidenceStore.

Provides curated advice from well-known AI/ML practitioners.  All entries
are marked as unverified (no ``source_url``) so they can be verified later
through the normal verification pipeline.

Usage as a module::

    python -m qa_agent.library.seed_advice
"""

from __future__ import annotations

import logging

from qa_agent.evidence.store import EvidenceStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Advice corpus
# ---------------------------------------------------------------------------

_ADVICE: list[dict] = [
    # Andrew Ng
    {
        "practitioner": "Andrew Ng",
        "statement": "Start with the simplest model that could work, then iterate",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Andrew Ng",
        "statement": "Spend time understanding your data before building models",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Andrew Ng",
        "statement": "Machine learning is a highly iterative process",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Andrew Ng",
        "statement": "Focus on getting your first system working end-to-end",
        "topic": "ai_ml",
    },
    # Jeremy Howard
    {
        "practitioner": "Jeremy Howard",
        "statement": "Learn by doing, not just by studying theory",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Jeremy Howard",
        "statement": "Start with practical applications, understand theory later",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Jeremy Howard",
        "statement": "Use transfer learning whenever possible",
        "topic": "ai_ml",
    },
    # Ilya Sutskever
    {
        "practitioner": "Ilya Sutskever",
        "statement": "Read the most important papers deeply rather than many superficially",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Ilya Sutskever",
        "statement": "Understand the fundamentals of optimization and generalization",
        "topic": "ai_ml",
    },
    # Yann LeCun
    {
        "practitioner": "Yann LeCun",
        "statement": "Self-supervised learning is the key to building intelligent systems",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Yann LeCun",
        "statement": "Energy-based models provide a unifying framework for learning",
        "topic": "ai_ml",
    },
    {
        "practitioner": "Yann LeCun",
        "statement": "Don't just optimize, understand what the objective really means",
        "topic": "ai_ml",
    },
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def seed_advice(store: EvidenceStore) -> int:
    """Seed practitioner advice. Returns count of advice entries added."""
    count = 0
    for entry in _ADVICE:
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
