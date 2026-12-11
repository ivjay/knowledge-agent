"""Sentence helpers shared by the verify node and the final answer check.

- ``split_sentences(text)`` -> [(sentence, whitespace after it)]; joined
  back the pieces give the text. Lines are split apart first (headings and
  list items end at the line break), then each line at sentence ends; [id]
  citations stay with the sentence they close. A period after an initial
  ("Stephen E. Robertson", "by J. Smith"), a known abbreviation ("et al.",
  "Fig. 3", "e.g.", "U.S.", "Dr.", "No. 4") or an ellipsis does not end a
  sentence; a decimal or version point never did (no space follows it).
  A single capital after a lower-case word ("matrix K.", "vitamin D.") is
  not an initial, and "et al." or "U.S." before a sentence opener ("The",
  "This", ...) ends one: otherwise an uncited sentence would merge with the
  cited one after it and the final check's citation check would miss it.
- ``join_pieces(pieces, removed, labels=())`` -> the text without the
  removed sentences (line breaks kept but never added, so removing a list
  item leaves no blank line; empty bullets dropped). A removed sentence in
  ``labels`` keeps its leading bold label.
- ``cohere_removed(pieces, removed, label_ok=None)`` -> (removed, labels):
  what else must go so the rest still reads on its own. Pruning only ever
  removes: a sentence that opens by pointing back ("It", "These", "For
  this reason", see opens_with_reference) goes when the sentence before it
  went; a list lead-in ("... include:") goes when all its items went; a
  heading line goes when its section is left empty. labels: removed
  sentences whose bold label ("**Dropout.** ...") stays to head the kept
  sentence after it on the same line (when label_ok accepts the label).
- ``leading_label(sentence)``, ``opens_with_reference(sentence)``,
  ``heading_level(pieces, i)``, ``is_heading_like(pieces, i)``: the parts
  of that rule.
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
from typing import Callable

from qa_agent.verify.claims import extract_passage_ids

# A sentence may end at ".", "!" or "?" (closing quotes or parentheses and
# any trailing [id] citations included) followed by the end of the line, or
# by whitespace and a character that is not a lowercase letter, so "e.g.
# this" does not end one. _ends_sentence then rules out initials,
# abbreviations and ellipses: live run f2d3df0e15bf cut "Stephen E.
# Robertson" in two and the final check kept the second half alone.
SENTENCE_END_RE = re.compile(r"([.!?]+)[\"'”’)]*(?:\s*\[[^\[\]\n]*\])*(?=\s+[^\sa-z]|\s*$)")
# Words that end in "." without ending a sentence (compared in lower case).
ABBREVIATIONS = frozenset({
    "al", "vs", "approx", "cf", "viz", "resp", "ca", "fig", "figs", "eq", "eqs", "sec",
    "ref", "refs", "vol", "pp", "ch", "tab", "dr", "mr", "mrs", "ms", "prof", "jr", "sr",
    "inc", "ltd",
})
# These only before a number ("No. 4"); "The answer is no. It ..." ends.
NUMBER_ABBREVIATIONS = frozenset({"no", "nos"})
_TOKEN_BEFORE_RE = re.compile(r"[^\s(\[{\"'“‘]+$")
_INITIAL_RE = re.compile(r"[A-Z]")
_DOTTED_RE = re.compile(r"(?:[A-Za-z]{1,3}\.)+[A-Za-z]{1,3}")  # e.g, i.e, U.S, Ph.D
# The token after an initial's period ("The", "R." or "Robertson,").
_NEXT_TOKEN_RE = re.compile(r"\s*[\"'“‘(]*([^\s\"'”’),;:]+)")
# A single capital after one of these (or a capitalised word, an initial or
# a comma) is an initial: "by J. Smith", "Robertson and K. Jones".
_NAME_LEAD_WORDS = frozenset({"by", "and", "with", "from", "of", "to", "&", "author", "authors"})
# Abbreviations that may end a sentence ("... by Smith et al. The result
# ..."): before one of _SENTENCE_OPENERS they do. Titles ("Dr."),
# comparisons ("vs.") and references ("Fig.") always lead into more.
_ABBREVIATIONS_THAT_END = frozenset({"al", "resp", "inc", "ltd", "jr", "sr"})
# Words that open a sentence and are not names: a capital or abbreviation
# before one of them ends the sentence ("key matrix K. The scores ...").
_SENTENCE_OPENERS = frozenset("""
    the this these that those it its they their there we our in on at for as
    when while if but however thus therefore hence such each both many most some
    a an one later earlier other another here
""".split())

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

# A bold label opening a paragraph or list item, ending in "." or ":" inside
# or right after the bold, and followed by more text on the same line:
# "**Overfitting.** Overfitting is ...", "- **Adam bias correction:** ...".
_LABEL_RE = re.compile(
    r"^(?P<lead>[ \t]*(?:(?:[-*•]|\d+[.)])[ \t]+)?)(?P<mark>\*\*|__)"
    r"(?P<inner>[^*_\s][^*_\n]*?)(?P=mark)(?P<after>[.:]?)[ \t]+(?=\S)"
)
# A heading line: "## Background" or a line that is only bold ("**Evaluation**").
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s")
_BOLD_LINE_RE = re.compile(r"(\*\*|__)[^*_\n]+?\1[.:]?")
BOLD_HEADING_LEVEL = 7
HEADING_MAX_WORDS = 8
_LIST_MARKER_RE = re.compile(r"^[ \t>]*(?:(?:[-*•]|\d+[.)])[ \t]+)?")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
# Openers that point back at the sentence before ("It is especially common
# ..." after the sentence defining overfitting was pruned, live run
# 6129b16a666f). A connective before them is skipped first
# (_CONNECTIVE_RE: "As a result, they ...", "However, it ..."); a connective
# alone ("However, dense models ...") names its subject and does not count.
_REFERENCE_RE = re.compile(
    r"(?:It|It's|Its|This|These|That|Those|Such|They|Their|Theirs|Them|He|She|His|Her|Here)\b"
    r"|The (?:latter|former)\b"
    r"|Both(?:,| of (?:them|these|those)\b"
    r"| (?:are|were|have|had|can|use|rely|share|require|need|method|methods|approach|approaches"
    r"|model|models|technique|techniques|system|systems|algorithm|algorithms|variant|variants)\b)"
    r"|(?:Each|Some|All|Many|Most|One|Neither|Either|None|Several|Few|Any) of (?:these|those|them|this|it)\b"
    r"|(?:For|In|By|With|Through|Because of|Due to|Despite|Unlike|Like|Besides|Beyond|Apart from"
    r"|Without|As a result of|In addition to) (?:this|these|that|those|it|them|such)\b"
)
# A definite "The method ..." at the very start of a sentence refers to the
# method the sentence before introduced (not after a connective: "In short,
# the correction ..." restates).
_DEFINITE_RE = re.compile(
    r"The (?:method|methods|approach|approaches|technique|techniques|model|models"
    r"|algorithm|algorithms|correction|procedure|mechanism|idea|trick)\b"
)
_CONNECTIVE_RE = re.compile(
    r"(?:However|Thus|Therefore|Hence|Instead|Consequently|Moreover|Furthermore|Also|Still"
    r"|Even so|As a result|As such|In practice|In particular|In turn|In addition|In contrast"
    r"|By contrast|In other words|In short|In summary|In fact|Additionally|Similarly|Likewise"
    r"|Nevertheless|Nonetheless|Yet|So|Then|Otherwise|Indeed|Specifically|Notably|Importantly"
    r"|Finally|First|Second|Third|Next|Later|Together|Overall|On the other hand|At the same time"
    r"|For example|For instance|Accordingly|Meanwhile|Ultimately|Crucially|Unfortunately"
    r"|Fortunately|Practically|Empirically|Intuitively|Formally|Concretely)\b,?\s+"
)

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
            if not _ends_sentence(line, m):
                continue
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


def _ends_sentence(line: str, m: re.Match) -> bool:
    """False when the SENTENCE_END_RE match m is an ellipsis or the period
    of an initial ("E. Robertson", "J. R. R.") or an abbreviation ("et
    al.", "Fig. 3", "e.g.", "U.S."). A match that takes in an [id]
    citation always ends a sentence.

    A single capital is an initial only after a capitalised word, another
    initial, a comma, a name lead-in ("by", "and", ...) or nothing, and
    never before a sentence opener: "matrix K. The ..." and "model B.
    Attention ..." end. "et al." (_ABBREVIATIONS_THAT_END) and an upper-case
    dotted token ("U.S.") end before a sentence opener."""
    punct = m.group(1)
    if extract_passage_ids(m.group(0)):
        return True
    if len(punct) > 1 and set(punct) == {"."}:
        return False
    if punct != ".":
        return True
    before = line[:m.start()]
    found = _TOKEN_BEFORE_RE.search(before)
    token = found.group(0) if found else ""
    if not token:
        return True
    low = token.lower()
    after = _NEXT_TOKEN_RE.match(line, m.end())
    next_token = after.group(1) if after else ""
    opener_next = next_token.lower() in _SENTENCE_OPENERS and not next_token.endswith(".")
    if _INITIAL_RE.fullmatch(token):
        if _INITIAL_RE.fullmatch(next_token.rstrip(".")) and next_token.endswith("."):
            return False  # "J. R. R. Tolkien"
        if opener_next:
            return True
        return not _name_before(before[:len(before) - len(token)])
    if low in ABBREVIATIONS:
        return low in _ABBREVIATIONS_THAT_END and opener_next
    if _DOTTED_RE.fullmatch(token):
        return token[:1].isupper() and opener_next
    if low in NUMBER_ABBREVIATIONS:
        return not line[m.end():].lstrip()[:1].isdigit()
    return True


def _name_before(text: str) -> bool:
    """True when the text before a single capital reads as the start of a
    name: nothing, a capitalised word, an initial, a comma or a name
    lead-in ("by", "and", ...)."""
    stripped = text.rstrip()
    if not stripped:
        return True
    word = stripped.split()[-1]
    if word.endswith((",", "(", "&")) or word.lower() in _NAME_LEAD_WORDS:
        return True
    return word[:1].isupper()


def join_pieces(pieces: list[tuple[str, str]], removed: set[int],
                labels: set[int] | frozenset[int] = frozenset()) -> str:
    """The text without the removed sentences. A removed sentence's line
    break is kept unless the text already ends in as many; a removed
    sentence in labels keeps its leading bold label."""
    out: list[str] = []
    for i, (sentence, sep) in enumerate(pieces):
        if i in removed:
            if i in labels:
                out.append(leading_label(sentence))
            if "\n" in sep:
                so_far = "".join(out)
                have = len(so_far) - len(so_far.rstrip("\n"))
                need = sep.count("\n")
                if need > have:
                    out.append("\n" * (need - have))
            continue
        out.append(sentence + sep)
    text = re.sub(r"[ \t]+\n", "\n", "".join(out))
    text = EMPTY_BULLET_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- coherent removal --------------------------------------------------------------


def leading_label(sentence: str) -> str:
    """The bold label opening the sentence, with any list marker before it
    and the space after it ("**Overfitting.** "), or ""."""
    m = _LABEL_RE.match(sentence or "")
    if not m or extract_passage_ids(m.group(0)):
        return ""
    if not (m.group("after") or m.group("inner").rstrip().endswith((".", ":"))):
        return ""
    return m.group(0)


def opens_with_reference(sentence: str) -> bool:
    """True when the sentence opens by pointing back at the one before it
    ("It", "These", "The latter", "For this reason", ...), also after one
    connective ("As a result, they ...", "However, it ..."), or with a
    definite "The method/approach/model/correction ..." at its very start.
    A sentence that opens with a bold label starts a section, so it is not
    one."""
    s = sentence or ""
    if leading_label(s):
        return False
    s = s[_LIST_MARKER_RE.match(s).end():].lstrip("\"'“‘(")
    if _DEFINITE_RE.match(s):
        return True
    connective = _CONNECTIVE_RE.match(s)
    if connective:
        s = s[connective.end():].lstrip("\"'“‘(")
        s = s[:1].upper() + s[1:]
    return bool(_REFERENCE_RE.match(s))


def _whole_line(pieces: list[tuple[str, str]], i: int) -> bool:
    starts = i == 0 or "\n" in pieces[i - 1][1]
    ends = i == len(pieces) - 1 or "\n" in pieces[i][1]
    return starts and ends


def heading_level(pieces: list[tuple[str, str]], i: int) -> int:
    """1-6 for a markdown heading line, BOLD_HEADING_LEVEL for a line that
    is only bold text, 0 for anything else (a citation rules it out)."""
    s = pieces[i][0].strip()
    if not s or not _whole_line(pieces, i) or extract_passage_ids(s):
        return 0
    m = _MD_HEADING_RE.match(s)
    if m:
        return len(m.group(1))
    return BOLD_HEADING_LEVEL if _BOLD_LINE_RE.fullmatch(s) else 0


def is_heading_like(pieces: list[tuple[str, str]], i: int) -> bool:
    """A heading line (heading_level), or a short line of its own with no
    end punctuation and no citation that is not a list item ("Key idea",
    "How attention weights are computed"): it names a part, it states
    nothing."""
    if heading_level(pieces, i):
        return True
    s = pieces[i][0].strip()
    if not s or not _whole_line(pieces, i) or extract_passage_ids(s) or _LIST_ITEM_RE.match(s):
        return False
    return s[-1] not in ".!?:;,)]\"'”’" and len(WORD_RE.findall(s.lower())) <= HEADING_MAX_WORDS


def _is_lead_in(sentence: str) -> bool:
    return BRACKET_RE.sub(" ", sentence or "").strip().rstrip(" *_").endswith(":")


def _line_starts(pieces: list[tuple[str, str]], live: list[int]) -> set[int]:
    return {i for i in live if i == 0 or "\n" in pieces[i - 1][1]}


def cohere_removed(
    pieces: list[tuple[str, str]],
    removed: set[int],
    label_ok: Callable[[str], bool] | None = None,
) -> tuple[set[int], set[int]]:
    """(removed, labels): the given removed sentences plus those that would
    no longer read on their own, and the removed sentences whose bold label
    stays.

    - A sentence opening with a reference (opens_with_reference) goes when
      the sentence before it (the nearest earlier one, across paragraph
      breaks but not across a heading line) went, in turn along a chain.
    - A list lead-in (ends with ":") at the end of its line goes when every
      list item right after it went.
    - A heading line goes when nothing outside headings is left in its
      section (up to the next heading of the same or a higher level).
    - The bold label of a removed sentence stays when a later sentence on
      the same line stays and label_ok(label) (if given) accepts it.
    """
    n = len(pieces)
    gone = set(removed)
    live = [i for i in range(n) if pieces[i][0].strip()]
    levels = {i: heading_level(pieces, i) for i in live}
    headers = {i for i in live if levels[i]}
    starts = _line_starts(pieces, live)

    changed = True
    while changed:
        changed = False
        before = None
        for i in live:
            if i in headers:
                before = None
                continue
            if (i not in gone and before is not None and before in gone
                    and opens_with_reference(pieces[i][0])):
                gone.add(i)
                changed = True
            before = i
        for i in live:
            if i in gone or i in headers or not _is_lead_in(pieces[i][0]):
                continue
            if i != n - 1 and "\n" not in pieces[i][1]:
                continue
            items: list[int] = []
            for j in live:
                if j <= i:
                    continue
                if j in starts and not _LIST_ITEM_RE.match(pieces[j][0]):
                    break
                items.append(j)
            if items and all(j in gone for j in items):
                gone.add(i)
                changed = True

    for h in sorted(headers):
        if h in gone:
            continue
        body = []
        for j in live:
            if j <= h:
                continue
            if j in headers and levels[j] <= levels[h]:
                break
            if j not in headers:
                body.append(j)
        if all(j in gone for j in body):
            gone.add(h)

    labels: set[int] = set()
    for i in sorted(gone - headers):
        label = leading_label(pieces[i][0])
        if not label or (label_ok is not None and not label_ok(label)):
            continue
        j = i
        while "\n" not in pieces[j][1] and j + 1 < n:
            j += 1
            if j not in gone and pieces[j][0].strip():
                labels.add(i)
                break
    return gone, labels


# --- claims and sentences -----------------------------------------------------------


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


def match_key(value) -> str:
    """Lower-case words of ``value`` (punctuation and spacing ignored)."""
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"[a-z0-9']+", value.lower()))
