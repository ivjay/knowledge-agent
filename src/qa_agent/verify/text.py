"""Sentence helpers shared by the verify node and the final answer check.

- ``split_sentences(text)`` -> [(sentence, whitespace after it)]; joined
  back the pieces give the text. Lines are split apart first (headings and
  list items end at the line break), then each line at sentence ends; [id]
  citations stay with the sentence they close.
- ``join_pieces(pieces, removed)`` -> the text without the removed
  sentences (their line breaks kept, empty bullets dropped).
- ``locate_claim(claim, pieces)`` -> indexes of the sentence(s) a claim
  belongs to (text overlap, then the claim's cited ids).
- ``is_content_sentence(sentence)`` -> True when a sentence states
  something (it is not a heading, a list lead-in ending in ":" or a few
  words of markup); only those must carry a citation.
- ``passage_text(passage)`` -> the passage text every model call sees: the
  drafter, the support checks and the final check all read the same first
  PASSAGE_TEXT_CHARS characters, so an answer can cite only what its
  checker reads, and the checker reads all of it.

Nothing here calls a model.
"""

from __future__ import annotations

import re

from qa_agent.verify.claims import extract_passage_ids

# A sentence ends at ".", "!" or "?" (closing quotes or parentheses and any
# trailing [id] citations included) followed by the end of the line, or by
# whitespace and a character that is not a lowercase letter, so "e.g. this"
# does not end one.
SENTENCE_END_RE = re.compile(r"[.!?]+[\"'”’)]*(?:\s*\[[^\[\]\n]*\])*(?=\s+[^\sa-z]|\s*$)")
WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
BRACKET_RE = re.compile(r"\[[^\[\]]*\]")
EMPTY_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[-*•]|\d+[.)])[ \t]*$")
STOP_WORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "its",
    "has", "have", "had", "into", "than", "then", "which", "their", "they", "also",
    "but", "not", "can", "such", "these", "those", "been", "being", "there",
})
# A claim is placed in a sentence holding at least this share of its words;
# among those, a sentence citing one of the claim's passages comes first.
LOCATE_MIN_OVERLAP = 0.5
SHORT_SENTENCE = 60
# A sentence with fewer words than this (citations and markup removed) is
# not a statement that needs a citation ("In short:", "## Overview").
MIN_CONTENT_WORDS = 4

_MARKUP_RE = re.compile(r"^[\s>#*_\-•\d.)]+")

# Characters of each passage shown to the drafter and to every checker.
# Library chunks and abstracts are usually under 3,000 characters, so they
# are seen whole; a long full text is cut at the same place for all of them,
# which keeps twelve passages near 9K prompt tokens.
PASSAGE_TEXT_CHARS = 3000


def passage_text(passage) -> str:
    """The first PASSAGE_TEXT_CHARS characters of a passage (a passage dict
    or its text): what the drafter and every checker read."""
    text = passage.get("text") if isinstance(passage, dict) else passage
    return str(text or "")[:PASSAGE_TEXT_CHARS]


def split_sentences(text: str) -> list[tuple[str, str]]:
    """(sentence, whitespace after it) pieces; joined back they give text."""
    pieces: list[tuple[str, str]] = []
    parts = re.split(r"(\n+)", text or "")
    for k in range(0, len(parts), 2):
        line = parts[k]
        newline = parts[k + 1] if k + 1 < len(parts) else ""
        line_pieces: list[tuple[str, str]] = []
        pos = 0
        for m in SENTENCE_END_RE.finditer(line):
            end = m.end()
            ws_end = end + len(line[end:]) - len(line[end:].lstrip())
            line_pieces.append((line[pos:end], line[end:ws_end]))
            pos = ws_end
        if pos < len(line) or not line_pieces:
            line_pieces.append((line[pos:], ""))
        sentence, sep = line_pieces[-1]
        line_pieces[-1] = (sentence, sep + newline)
        pieces.extend(line_pieces)
    return pieces


def join_pieces(pieces: list[tuple[str, str]], removed: set[int]) -> str:
    """The text without the removed sentences (their line breaks kept)."""
    out = []
    for i, (sentence, sep) in enumerate(pieces):
        if i in removed:
            if "\n" in sep:
                out.append(sep[sep.index("\n"):])
            continue
        out.append(sentence + sep)
    text = re.sub(r"[ \t]+\n", "\n", "".join(out))
    text = EMPTY_BULLET_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def content_words(text: str) -> set[str]:
    words = WORD_RE.findall(text.lower())
    content = {w for w in words if len(w) >= 3 and w not in STOP_WORDS}
    return content or set(words)


def locate_claim(claim: dict, pieces: list[tuple[str, str]]) -> list[int]:
    """Indexes of the sentence(s) a claim belongs to ([] when none matches).

    Candidates hold at least LOCATE_MIN_OVERLAP of the claim's words; the
    best is the one citing the claim's passages with the highest overlap,
    and every equally good candidate is returned.
    """
    words = content_words(BRACKET_RE.sub(" ", claim.get("claim", "") or ""))
    if not words:
        return []
    ids = set(claim.get("passage_ids") or [])
    scored = []
    for i, (sentence, _) in enumerate(pieces):
        if not sentence.strip():
            continue
        overlap = len(words & set(WORD_RE.findall(sentence.lower()))) / len(words)
        if overlap < LOCATE_MIN_OVERLAP:
            continue
        cites = bool(ids & set(extract_passage_ids(sentence)))
        scored.append((overlap + (1.0 if cites else 0.0), i))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    return [i for score, i in scored if abs(score - best) < 1e-9]


def short_sentence(sentence: str) -> str:
    """A sentence without citations, cut to SHORT_SENTENCE characters."""
    text = " ".join(BRACKET_RE.sub(" ", sentence).split())
    text = re.sub(r"\s+([.!?,;:])", r"\1", text)
    if len(text) > SHORT_SENTENCE:
        text = text[: SHORT_SENTENCE - 3].rstrip() + "..."
    return text


def is_content_sentence(sentence: str) -> bool:
    """True when the sentence states something that needs a citation.

    Not a statement: an empty piece, a markdown heading ("# ..."), a list
    lead-in ending with ":" and no citation, or fewer than
    MIN_CONTENT_WORDS words once citations and markup are removed.
    """
    stripped = (sentence or "").strip()
    if not stripped or stripped.startswith("#"):
        return False
    bare = BRACKET_RE.sub(" ", stripped)
    if bare.rstrip(" *_").endswith(":") and not extract_passage_ids(stripped):
        return False
    bare = _MARKUP_RE.sub("", bare)
    return len(WORD_RE.findall(bare.lower())) >= MIN_CONTENT_WORDS
