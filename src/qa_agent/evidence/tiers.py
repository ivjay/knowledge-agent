"""Source reliability tiers.

Tier 1: peer-reviewed literature (OpenAlex, Semantic Scholar, Europe PMC, CORE)
        and the learning library (course notes and free textbooks count as
        tier 1 for established textbook knowledge; the label says "Textbook")
Tier 2: published fact-checks (Google Fact Check Tools)
Tier 3: preprints (arXiv) -- always labelled as not peer-reviewed
Background: Wikipedia -- cited for definitions and established concepts only

A factual claim needs one tier-1 passage or two independent tier-2 passages.
A claim backed only by a preprint is labelled as such.
A fact-check verdict of false blocks the claim.
Claims about recent research (kind "recent_result") still need a paper, so
the tier rules can require a non-library tier-1 passage for them
(``is_recent_claim_kind``); rules.py does not call it yet.

draft.py labels library passages itself (TEXTBOOK_LABEL); compose.py and the
console pages call ``tier_label(tier)`` without a source, so a library
passage reads "Peer-reviewed" there until they pass ``p.get("source")`` or
use ``passage_label(p)``. ``tier_label(1)`` itself must stay "Peer-reviewed".
"""

from __future__ import annotations

TIER_1 = 1  # Peer-reviewed
TIER_2 = 2  # Published fact-checks
TIER_3 = 3  # Preprints
TIER_BG = 0  # Background (Wikipedia)

LIBRARY_SOURCES = frozenset({"library", "open_courses", "free_books"})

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
    "library": TIER_1,  # Curated educational content
    "open_courses": TIER_1,  # Textbook knowledge
    "free_books": TIER_1,
}

RECENT_CLAIM_KINDS = ("recent_result",)

_LABELS = {
    TIER_1: "Peer-reviewed",
    TIER_2: "Fact-check",
    TIER_3: "Preprint",
    TIER_BG: "Background",
}
TEXTBOOK_LABEL = "Textbook (tier 1)"


def get_tier(source: str) -> int:
    """Return the tier for a source name. Defaults to tier 3 (unverified)."""
    return SOURCE_TIERS.get(source, TIER_3)


def is_library_source(source: str | None) -> bool:
    return (source or "") in LIBRARY_SOURCES


def tier_label(tier: int, source: str | None = None) -> str:
    """Human label of a tier. A tier-1 library source reads "Textbook (tier 1)"."""
    if tier == TIER_1 and is_library_source(source):
        return TEXTBOOK_LABEL
    return _LABELS.get(tier, "Unknown")


def passage_label(passage: dict) -> str:
    """tier_label for a passage dict ({"tier", "source"})."""
    return tier_label(passage.get("tier"), passage.get("source"))


def is_recent_claim_kind(kind: str | None) -> bool:
    """True for a claim kind that needs a paper (recent research)."""
    if not kind:
        return False
    normalised = str(kind).strip().lower().replace("-", "_").replace(" ", "_")
    return normalised in RECENT_CLAIM_KINDS
