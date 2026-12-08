"""Claim splitting: break a draft into atomic, verifiable claims."""

from __future__ import annotations

import json
import re
from typing import Any

from qa_agent.models import BaseModel
from qa_agent.prompts import PromptStore

# Claim kinds the splitter may assign. A background source (Wikipedia) is
# evidence for a "definition" or a textbook "fact"; a "number" or a
# "recent_result" needs a tier-1 source; an "opinion" must be attributed
# (see qa_agent.verify.rules.check_tier_rules).
CLAIM_KINDS = ("definition", "fact", "number", "recent_result", "opinion")
DEFAULT_KIND = "fact"

# A citation is "[id]" or a list "[id1, id2; id3]" (live drafts write both).
# A bracket right after a word character is indexing (doors[0], a[i]), and
# text in `inline code` is code, so neither is read as a citation.
_CITATION_RE = re.compile(r"(?<!\w)\[\s*([a-f0-9]+(?:\s*[,;]\s*[a-f0-9]+)*)\s*\]")
_ID_RE = re.compile(r"[a-f0-9]+")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")


def extract_passage_ids(text: Any) -> list[str]:
    """Passage ids cited in text as [id] or [id1, id2], unique, in order
    (indexing such as doors[0] and brackets inside `code` are skipped)."""
    ids: list[str] = []
    prose = _INLINE_CODE_RE.sub(" ", text) if isinstance(text, str) else ""
    for group in _CITATION_RE.findall(prose):
        for pid in _ID_RE.findall(group):
            if pid not in ids:
                ids.append(pid)
    return ids


def _id_list(value: Any) -> list[str]:
    """A model-supplied passage_ids value as a list of id strings."""
    if isinstance(value, str):
        return _ID_RE.findall(value)
    if isinstance(value, (list, tuple)):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return []


def split_claims(
    draft: str,
    model: BaseModel,
    prompt_store: PromptStore,
) -> list[dict]:
    """Split a draft into atomic claims.

    Returns a list of dicts with keys:
    - claim: str (the atomic claim)
    - passage_ids: list[str] (passage IDs cited in the claim)
    - kind: str, one of CLAIM_KINDS ("fact" when the model omits it)
    """
    prompt = prompt_store.get_active("claim_split")
    system_text = prompt.text if prompt else "Split text into atomic claims as JSON."

    response = model.generate(system_text, draft)

    # Parse JSON response
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        data = json.loads(text)
        if isinstance(data, list):
            # Bare list of claim objects, no "claims" wrapper
            claims = data
        elif isinstance(data, dict):
            claims = data.get("claims", [])
        else:
            raise json.JSONDecodeError("claims JSON is not an object or list", text, 0)
        if not isinstance(claims, list):
            claims = []
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        # Fallback: treat each sentence as a claim
        claims = []
        sentences = re.split(r'(?<=[.!?])\s+', draft)
        for s in sentences:
            s = s.strip()
            if s:
                claims.append({"claim": s, "passage_ids": extract_passage_ids(s)})

    # Ensure passage_ids are extracted even if the model didn't provide them,
    # and normalise the claim kind.
    cleaned = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        claim["passage_ids"] = _id_list(claim.get("passage_ids")) or extract_passage_ids(claim.get("claim", ""))
        claim["kind"] = normalise_kind(claim.get("kind"))
        cleaned.append(claim)

    return cleaned


def normalise_kind(kind: Any) -> str:
    """Map a model-supplied kind onto CLAIM_KINDS, defaulting to "fact"."""
    if isinstance(kind, str):
        k = kind.strip().lower().replace(" ", "_").replace("-", "_")
        if k in CLAIM_KINDS:
            return k
    return DEFAULT_KIND
