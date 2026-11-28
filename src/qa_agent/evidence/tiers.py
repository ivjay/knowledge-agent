"""Source reliability tiers.

Tier 1: peer-reviewed literature (OpenAlex, Semantic Scholar, Europe PMC, CORE)
Tier 2: published fact-checks (Google Fact Check Tools)
Tier 3: preprints (arXiv) — always labelled as not peer-reviewed
Background: Wikipedia — cited for definitions and established concepts only

A factual claim needs one tier-1 passage or two independent tier-2 passages.
A claim backed only by a preprint is labelled as such.
A fact-check verdict of false blocks the claim.
"""

from __future__ import annotations

TIER_1 = 1  # Peer-reviewed
TIER_2 = 2  # Published fact-checks
TIER_3 = 3  # Preprints
TIER_BG = 0  # Background (Wikipedia)

SOURCE_TIERS: dict[str, int] = {
    "openalex": TIER_1,
    "semantic_scholar": TIER_1,
    "europe_pmc": TIER_1,
    "core": TIER_1,
    "crossref": TIER_1,
    "google_factcheck": TIER_2,
    "arxiv": TIER_3,
    "wikipedia": TIER_BG,
    "wikidata": TIER_BG,
    # Library sources (milestone L1+)
    "open_courses": TIER_1,  # Textbook knowledge
    "free_books": TIER_1,
}


def get_tier(source: str) -> int:
    """Return the tier for a source name. Defaults to tier 3 (unverified)."""
    return SOURCE_TIERS.get(source, TIER_3)


def tier_label(tier: int) -> str:
    labels = {
        TIER_1: "Peer-reviewed",
        TIER_2: "Fact-check",
        TIER_3: "Preprint",
        TIER_BG: "Background",
    }
    return labels.get(tier, "Unknown")
