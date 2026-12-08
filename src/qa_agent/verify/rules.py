"""Verification rules: span check, tier rules, citation check.

These are code-only checks (no model calls). They enforce:
1. Citation check: every cited passage ID exists in the store.
2. Span check: the evidence span appears word-for-word in the passage.
3. Tier rules (plan, Verification step 5 and Sources): factual claims need
   tier-1 or two independent tier-2 sources; preprint-only claims are
   labelled; "A background citation is enough for a definition or a
   textbook fact. A number, a recent result or a contested claim still
   needs a tier-1 source, and where the two disagree the paper wins."
"""

from __future__ import annotations

import re

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import TIER_1, TIER_2, TIER_3, TIER_BG
from qa_agent.verify.claims import normalise_kind

# Sources whose passages are curated textbook content (tier 1 in
# evidence.tiers). They carry definitions, facts and numbers, but a recent
# result needs a paper.
LIBRARY_SOURCES = frozenset({"library", "open_courses", "free_books"})

# Kinds a background (Wikipedia) passage may carry on its own.
BACKGROUND_KINDS = ("definition", "fact")

BACKGROUND_NOTE = "Background source (textbook knowledge)"
LIBRARY_RECENT_NOTE = "Textbook source only: a recent result needs a paper"


def check_citations(
    cited_passage_ids: list[str],
    store: EvidenceStore,
    run_id: str,
) -> list[dict]:
    """Check that every cited passage ID exists in the store.

    Returns a list of check results, one per cited ID.
    """
    stored = store.get_passages(run_id)
    stored_ids = {p["id"] for p in stored}

    results = []
    for pid in cited_passage_ids:
        results.append({
            "passage_id": pid,
            "exists": pid in stored_ids,
        })
    return results


def check_span(span: str, passage_text: str) -> bool:
    """Check that the evidence span appears word-for-word in the passage.

    Uses a case-insensitive, whitespace-normalized comparison.
    """
    if not span or not passage_text:
        return False
    norm_span = " ".join(span.lower().split())
    norm_passage = " ".join(passage_text.lower().split())
    return norm_span in norm_passage


def is_library(passage: dict | None) -> bool:
    """True for a curated library (textbook) passage."""
    return bool(passage) and (passage.get("source") or "").lower() in LIBRARY_SOURCES


# Attribution markers for opinion claims: the claim must say whose view it
# is. A heuristic on purpose (no model call); it errs towards "not
# attributed", which only costs a rewrite, and the human approval step
# covers what slips through.
_ATTRIBUTION_RE = re.compile(
    r"\b("
    r"according to|in (?:the|their|his|her|its) (?:view|opinion|words)|"
    r"argue[sd]?|arguing|contend(?:s|ed)?|believe[sd]?|recommend(?:s|ed)?|"
    r"predict(?:s|ed)?|conclude[sd]?|propose[sd]?|"
    r"et al|the authors?|researchers|critics|proponents|experts"
    r")\b",
    re.IGNORECASE,
)


def is_attributed(claim_text: str) -> bool:
    """True when the claim text says whose view it reports."""
    return bool(_ATTRIBUTION_RE.search(claim_text or ""))


# Tier status values returned by check_tier_rules.
TIER_OK = "ok"
TIER_PREPRINT_ONLY = "preprint_only"
TIER_BACKGROUND_ONLY = "background_only"
TIER_INSUFFICIENT = "insufficient"
TIER_NONE = "none"
TIER_UNATTRIBUTED = "unattributed"


def check_tier_rules(
    claim_verdicts: list[dict],
    passages: dict[str, dict],
) -> list[dict]:
    """Apply tier rules to verified claims.

    Each claim_verdict has: claim, verdict, passage_ids, span and optionally
    kind (see qa_agent.verify.claims.CLAIM_KINDS; missing means "fact") and
    supporting_ids (the passages whose support check said supported).
    passages maps passage_id -> passage dict (with 'tier' and, for library
    passages, 'source').

    Returns enriched verdicts with tier_status, tier_ok and tier_note.
    tier_status is one of ok, preprint_only, background_only, insufficient,
    none, unattributed.

    The tiers are those of the passages the claim rests on: for a supported
    claim with supporting_ids, only the passages that supported it (citing
    a paper that says nothing next to Wikipedia that does is background-only
    support); otherwise every cited passage.

    Rules (plan, Verification step 5 and Sources):
    - One tier-1 passage, or two independent tier-2 passages, gives ok.
    - Library (textbook) passages are tier 1, except that a recent_result
      backed only by library passages is not ok: it needs a paper.
    - A claim backed only by a preprint (tier 3) is labelled, not blocked.
    - A claim backed only by background sources (Wikipedia) is ok, labelled
      background_only, for a definition or a textbook fact; a number or a
      recent result still needs a tier-1 source. A fact or definition whose
      text carries a number other than a four-digit year (contains_number)
      is held to the number rule.
    - An opinion is ok only when attributed: the text says whose view it is
      (is_attributed) and it cites at least one known passage. A bare
      opinion gets status unattributed. Like every claim it is also scored
      by compute_faithfulness: the cited passage must state the view.
    - No passages gives none (not ok).
    - A contradicted verdict (a published fact-check rating of false, or a
      tier-1 passage that contradicts background support) is applied
      upstream and left untouched here; faithfulness fails it.
    """
    results = []
    for cv in claim_verdicts:
        kind = normalise_kind(cv.get("kind"))
        pids = _resting_ids(cv)
        known = [passages[pid] for pid in pids if passages.get(pid)]

        tier_status, tier_ok, tier_note = _tier_for(_tier_kind(kind, cv.get("claim", "")), known)

        if kind == "opinion" and known:
            if is_attributed(cv.get("claim", "")):
                tier_ok = True
                tier_note = f"Attributed opinion ({tier_note})"
            else:
                tier_status = TIER_UNATTRIBUTED
                tier_ok = False
                tier_note = "Opinion not attributed to a source"

        results.append({
            **cv,
            "tier_status": tier_status,
            "tier_ok": tier_ok,
            "tier_note": tier_note,
        })
    return results


# Numbers in claim text: integers, thousands separators, decimals and
# percentages. A digit glued to a letter, hyphen, dot or slash is part of a
# name or identifier (GPT-4, COVID-19, x86, H2O, v1.2), not a quantity.
_NUMBER_RE = re.compile(r"(?<![\w\-./])\d+(?:[.,]\d+)*(?:\s?%)?(?![\w\-])")
_CITATION_RE = re.compile(r"\[[^\]]*\]")
_YEAR_MIN, _YEAR_MAX = 1000, 2099


def _is_year(token: str) -> bool:
    return len(token) == 4 and token.isdigit() and _YEAR_MIN <= int(token) <= _YEAR_MAX


def contains_number(claim_text: str) -> bool:
    """True when the claim states a quantity: a number, decimal or percentage
    other than a four-digit year. Bracketed citations ([abc123]) are ignored."""
    text = _CITATION_RE.sub(" ", claim_text or "")
    return any(not _is_year(m.group(0)) for m in _NUMBER_RE.finditer(text))


def _tier_kind(kind: str, claim_text: str) -> str:
    """The kind the tier rule applies: a fact or definition that states a
    number needs the evidence a number needs (plan, Sources: "A number ...
    still needs a tier-1 source")."""
    if kind in BACKGROUND_KINDS and contains_number(claim_text):
        return "number"
    return kind


def _resting_ids(cv: dict) -> list[str]:
    """Passages a claim rests on: its supporters when it is supported and
    they are known, otherwise everything it cites (unique, ordered)."""
    supporting = cv.get("supporting_ids") or []
    if cv.get("verdict") == "supported" and supporting:
        return list(dict.fromkeys(supporting))
    return list(dict.fromkeys(cv.get("passage_ids", []) or []))


def _tier_for(kind: str, known: list[dict]) -> tuple[str, bool, str]:
    """(tier_status, tier_ok, tier_note) for the passages a claim rests on."""
    if not known:
        return TIER_NONE, False, "No passages cited"

    if kind == "recent_result":
        # A textbook does not report recent results: only papers count as tier 1.
        tiers = [p.get("tier", TIER_3) for p in known if not is_library(p)]
        if not tiers:
            return TIER_INSUFFICIENT, False, LIBRARY_RECENT_NOTE
    else:
        tiers = [p.get("tier", TIER_3) for p in known]

    if any(t == TIER_1 for t in tiers):
        if any(is_library(p) for p in known) and not any(
            p.get("tier", TIER_3) == TIER_1 and not is_library(p) for p in known
        ):
            return TIER_OK, True, "Backed by a textbook (library) source"
        return TIER_OK, True, "Backed by peer-reviewed source"
    if tiers.count(TIER_2) >= 2:
        return TIER_OK, True, "Backed by two independent fact-checks"
    if TIER_2 in tiers:
        return TIER_INSUFFICIENT, False, "Only one fact-check source (need two)"
    if TIER_3 in tiers and all(t in (TIER_3, TIER_BG) for t in tiers):
        return TIER_PREPRINT_ONLY, True, "Preprint only — not peer-reviewed"
    if tiers and all(t == TIER_BG for t in tiers):
        if kind in BACKGROUND_KINDS or kind == "opinion":
            return TIER_BACKGROUND_ONLY, kind != "opinion", BACKGROUND_NOTE
        if kind == "recent_result" and any(is_library(p) for p in known):
            return TIER_BACKGROUND_ONLY, False, LIBRARY_RECENT_NOTE
        label = kind.replace("_", " ")
        return TIER_BACKGROUND_ONLY, False, f"Background source only: a {label} needs a tier-1 source"
    return TIER_INSUFFICIENT, False, "Insufficient evidence tier"


def compute_faithfulness(claim_verdicts: list[dict]) -> float:
    """Compute faithfulness: supported claims / total claims (Ragas).

    Every claim counts, opinions included (plan, Verification: a post is
    published only if every claim in it is supported by a stored passage);
    an attributed opinion is a claim about what its source says. No claims
    gives 0.0.
    """
    if not claim_verdicts:
        return 0.0
    supported = sum(1 for c in claim_verdicts if c.get("verdict") == "supported")
    return supported / len(claim_verdicts)
