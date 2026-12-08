"""Library ingest pipeline.

Reads the YAML manifest of educational resources and ingests each one
into the EvidenceStore (SQLite) and EvidenceIndex (ChromaDB), one resource
at a time:

1. register the resource (level, prerequisites, status "pending"),
2. fetch its content pages (``content_urls``, at most 25; the landing
   ``url`` when none are listed) through a polite fetcher (one request per
   second per host, generic User-Agent) that handles HTML and PDF,
3. chunk the text and store every chunk with level, type, licence and the
   page url, indexed under source "library", tier 1,
4. confirm the licence by fetching ``licence_url`` and looking for the
   licence name on it (recorded in library_resources.licence_confirmed and
   the status note),
5. mark the resource "ingested" (with a note when some pages failed) or
   "failed" when no text was fetched; a failed or pending resource is
   retried on the next run, an ingested one is skipped unless ``force``.

A page whose text is shorter than MIN_PAGE_CHARS (a stub, a login wall or
a takedown notice) counts as a failed page, not as content. Jupyter
notebooks (.ipynb) contribute their markdown and code cells.

HTML pages give their displayed text: comments, script/style/noscript/
template bodies and tags are removed, then entities are decoded once (as a
browser does, so an escaped ``&lt;p&gt;`` in a code sample stays ``<p>``)
and permalink pilcrows and hidden tracking pixels are dropped. The text is
data: it is only decoded and stored, never interpreted. Chunks carry
``text_clean`` in their metadata; ``repair_library_text`` brings chunks
stored before that (raw entities) to the same form in place.

Running ``python -m qa_agent.library.ingest [--force] [--only ID ...]
[--manifest PATH]`` ingests from the default manifest;
``--licences-only`` re-checks the licence pages of resources already in the
store without fetching their content; ``--repair-text [--dry-run]`` backs up
the database and the Chroma directory under data/backups/ and repairs the
text of stored chunks.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import logging
import re
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx
import yaml

from qa_agent.config import PROJECT_ROOT, get_settings
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.tiers import get_tier

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = PROJECT_ROOT / "library" / "manifest.yaml"

_REQUIRED_FIELDS = {"id", "name", "url", "type", "topic"}
RESOURCE_TYPES = ("course", "book", "notes")
MAX_CONTENT_URLS = 25
DEFAULT_LEVEL = 3
INDEX_BATCH = 64
MIN_PAGE_CHARS = 200
USER_AGENT = "qa-agent-library-ingest/0.1 (educational library ingest; one request per second per host)"


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: Path) -> list[dict]:
    """Load and validate the YAML resource manifest.

    Returns the list of resource dicts with defaults filled in (level 3,
    prerequisites [], content_urls [] capped at MAX_CONTENT_URLS). Returns
    an empty list if the file does not exist. Raises ``ValueError`` when a
    required field is missing, the type is unknown or the level is not an
    integer from 1 to 5. An unknown prerequisite id is a warning.
    """
    if not manifest_path.exists():
        logger.warning("Manifest not found at %s -- returning empty list.", manifest_path)
        return []

    with open(manifest_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict) or "resources" not in data:
        raise ValueError(
            f"Manifest at {manifest_path} must contain a top-level 'resources' key."
        )

    resources: list[dict] = data["resources"] or []
    ids = {res.get("id") for res in resources if isinstance(res, dict)}

    for idx, res in enumerate(resources):
        missing = _REQUIRED_FIELDS - set(res.keys())
        if missing:
            raise ValueError(
                f"Resource #{idx} ({res.get('id', '?')}) is missing "
                f"required fields: {missing}"
            )
        if res["type"] not in RESOURCE_TYPES:
            raise ValueError(f"Resource {res['id']}: type must be one of {RESOURCE_TYPES}, got {res['type']!r}")
        level = res.get("level", DEFAULT_LEVEL)
        if not isinstance(level, int) or isinstance(level, bool) or not 1 <= level <= 5:
            raise ValueError(f"Resource {res['id']}: level must be an integer from 1 to 5, got {level!r}")
        res["level"] = level
        prereqs = res.get("prerequisites") or []
        if not isinstance(prereqs, list) or not all(isinstance(p, str) for p in prereqs):
            raise ValueError(f"Resource {res['id']}: prerequisites must be a list of resource ids")
        for pre in prereqs:
            if pre not in ids:
                logger.warning("Resource %s lists unknown prerequisite %s", res["id"], pre)
        res["prerequisites"] = prereqs
        urls = res.get("content_urls") or []
        if not isinstance(urls, list) or not all(isinstance(u, str) for u in urls):
            raise ValueError(f"Resource {res['id']}: content_urls must be a list of urls")
        if len(urls) > MAX_CONTENT_URLS:
            logger.warning("Resource %s lists %d content urls; only the first %d are used",
                           res["id"], len(urls), MAX_CONTENT_URLS)
            urls = urls[:MAX_CONTENT_URLS]
        res["content_urls"] = urls

    logger.info("Loaded %d resources from %s", len(resources), manifest_path)
    return resources


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split *text* into overlapping chunks of roughly *chunk_size* characters.

    Each chunk (except the first) starts *overlap* characters before the
    boundary so that context is preserved across splits.  Trailing
    whitespace is stripped from each chunk and empty chunks are dropped.
    """
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Advance by (chunk_size - overlap) so the next chunk overlaps.
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HIDDEN_BLOCK_RE = re.compile(r"<(script|style|noscript|template)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# Version of the text cleaning recorded in a chunk's metadata ("text_clean").
TEXT_CLEAN_VERSION = 1

# Markup noise left after decoding: permalink pilcrows (Sphinx, nbconvert)
# and invisible tracking pixels (an <img> hidden or 0-1 px wide or high).
# Other decoded tags are code samples the page displayed and are kept.
_PILCROW_RE = re.compile(r"(?<!\S)¶(?!\S)")
_HIDDEN_IMG_RE = re.compile(
    r"<img\b(?=[^<>]*(?:display\s*:\s*none|\b(?:width|height)\s*=\s*[\"']?[01](?![0-9])))[^<>]*>",
    re.IGNORECASE,
)


def clean_html_text(text: str) -> str:
    """Displayed text of tag-stripped HTML: entities decoded once (a page
    that teaches ``&amp;#169;`` keeps showing ``&#169;``), non-breaking
    spaces and whitespace runs collapsed, pilcrows and tracking pixels
    dropped. Decoded ``<...>`` that is not a tracking pixel is kept: it is a
    code sample, math or a label such as ``<X>``."""
    text = html.unescape(text)
    text = _HIDDEN_IMG_RE.sub(" ", text)
    text = _PILCROW_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _strip_html(page: str) -> str:
    """Remove comments, script/style/noscript/template bodies and tags, then
    decode entities and drop markup noise (``clean_html_text``)."""
    text = _COMMENT_RE.sub(" ", page)
    text = _HIDDEN_BLOCK_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    return clean_html_text(text)


# Entities seen in stored chunks. The old ingest cut chunks every 450
# characters of raw HTML text, so a chunk can end in "&nbs" or start with
# "sp;"; those pieces are trimmed (the overlap keeps the whole entity in the
# neighbouring chunk).
_KNOWN_ENTITIES = ("nbsp;", "lt;", "gt;", "amp;", "quot;", "apos;", "#39;", "#34;", "#x27;",
                   "#160;", "#169;", "#182;")
_CUT_ENTITY_HEADS = {"&" + e[:i] for e in _KNOWN_ENTITIES for i in range(1, len(e))}
_CUT_ENTITY_TAILS = {e[i:] for e in _KNOWN_ENTITIES for i in range(len(e) - 1)}
_TAIL_FRAGMENT_RE = re.compile(r"&#?[A-Za-z0-9]{0,6}$")
_HEAD_FRAGMENT_RE = re.compile(r"^#?[A-Za-z0-9]{0,6};")


def _is_html_text_url(url: str) -> bool:
    path = (url or "").lower().split("?")[0]
    return bool(path) and not path.endswith((".pdf", ".ipynb"))


def repair_chunk_text(text: str, url: str) -> str:
    """Text of a chunk stored by the old ingest (raw entities) in the form the
    current ingest stores: entity pieces cut at the chunk edges trimmed, then
    ``clean_html_text``. Chunks from PDFs and notebooks (by url), and any text
    with a newline (HTML text never has one after whitespace collapsing), are
    returned unchanged. Not idempotent on its own (it decodes once), so
    ``repair_library_text`` marks the chunks it changed."""
    if not _is_html_text_url(url) or "\n" in text:
        return text
    head = _HEAD_FRAGMENT_RE.match(text)
    if head and head.group(0) in _CUT_ENTITY_TAILS:
        text = text[head.end():]
    tail = _TAIL_FRAGMENT_RE.search(text)
    if tail and tail.group(0) in _CUT_ENTITY_HEADS:
        text = text[:tail.start()]
    return clean_html_text(text)


@dataclass
class FetchResult:
    """What a fetcher returns for one url."""
    text: str = ""
    content: bytes = b""
    content_type: str = ""
    status: int | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and (self.status is None or self.status < 400)


Fetcher = Callable[[str], FetchResult]


@dataclass
class HttpFetcher:
    """httpx fetcher that waits so each host sees at most one request per
    ``min_interval`` seconds. ``clock`` and ``sleep`` are injectable for tests."""
    user_agent: str = USER_AGENT
    min_interval: float = 1.0
    timeout: float = 30.0
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _last: dict[str, float] = field(default_factory=dict)
    requests_made: int = 0

    def _wait_for(self, host: str) -> None:
        last = self._last.get(host)
        if last is not None:
            remaining = self.min_interval - (self.clock() - last)
            if remaining > 0:
                self.sleep(remaining)
        self._last[host] = self.clock()

    def __call__(self, url: str) -> FetchResult:
        host = urlparse(url).netloc.lower()
        self._wait_for(host)
        self.requests_made += 1
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True,
                              headers={"User-Agent": self.user_agent}) as client:
                resp = client.get(url)
        except httpx.HTTPError as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
            return FetchResult(error=f"{type(exc).__name__}: {exc}")
        content_type = resp.headers.get("content-type", "")
        if resp.status_code >= 400:
            return FetchResult(content_type=content_type, status=resp.status_code,
                               error=f"HTTP {resp.status_code}")
        return FetchResult(text=resp.text, content=resp.content, content_type=content_type,
                           status=resp.status_code)


_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PDF_TJ_RE = re.compile(rb"\(((?:\\.|[^\\)])*)\)\s*Tj|\[((?:\\.|[^\]])*)\]\s*TJ")
_PDF_STR_RE = re.compile(rb"\(((?:\\.|[^\\)])*)\)")


def _pdf_unescape(raw: bytes) -> str:
    raw = re.sub(rb"\\([()\\])", rb"\1", raw)
    return raw.decode("latin-1", errors="replace")


def _pdf_text_fallback(content: bytes) -> str:
    """Text from the Tj/TJ operators of a PDF whose structure pypdf rejects
    (for example a missing xref table). Flate streams are inflated; other
    encodings are skipped. Returns "" when nothing readable is found."""
    import zlib

    pieces: list[str] = []
    for match in _PDF_STREAM_RE.finditer(content):
        body = match.group(1)
        try:
            body = zlib.decompress(body)
        except zlib.error:
            pass
        for tj in _PDF_TJ_RE.finditer(body):
            if tj.group(1) is not None:
                pieces.append(_pdf_unescape(tj.group(1)))
            else:
                pieces.append("".join(_pdf_unescape(s) for s in _PDF_STR_RE.findall(tj.group(2))))
    return _WS_RE.sub(" ", " ".join(pieces)).strip()


def _notebook_text(raw: str) -> str:
    """Markdown and code cell sources of a Jupyter notebook (outputs and raw
    cells dropped, HTML tags in markdown removed); "" when not a notebook."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return ""
    cells = data.get("cells") if isinstance(data, dict) else None
    if not isinstance(cells, list):
        return ""
    parts: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("markdown", "code"):
            continue
        source = cell.get("source") or ""
        text = "".join(source) if isinstance(source, list) else str(source)
        if cell["cell_type"] == "markdown":
            text = _TAG_RE.sub(" ", text)
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts)


def extract_text(result: FetchResult, url: str = "") -> str:
    """Plain text of a fetch result: PDF through pypdf (when installed),
    notebook cells for .ipynb, HTML stripped, anything else as is."""
    if not result.ok:
        return ""
    if url.lower().split("?")[0].endswith(".ipynb"):
        raw = result.text or (result.content.decode("utf-8", errors="replace") if result.content else "")
        return _notebook_text(raw)
    is_pdf = "pdf" in (result.content_type or "").lower() or url.lower().split("?")[0].endswith(".pdf")
    if is_pdf and result.content:
        try:
            from pypdf import PdfReader
        except ImportError:
            logger.warning("pypdf is not installed; cannot read %s (uv add pypdf)", url)
            return ""
        try:
            reader = PdfReader(io.BytesIO(result.content))
            pages = [page.extract_text() or "" for page in reader.pages]
        except Exception as exc:  # noqa: BLE001 - a broken PDF falls back to its raw text operators
            logger.warning("pypdf could not read %s (%s); trying raw text operators", url, exc)
            return _pdf_text_fallback(result.content)
        return _WS_RE.sub(" ", " ".join(pages)).strip()
    text = result.text or (result.content.decode("utf-8", errors="replace") if result.content else "")
    if "html" in (result.content_type or "").lower() or "<html" in text[:2000].lower():
        return _strip_html(text)
    return text.strip()


def fetch_resource_text(resource: dict, fetcher: Fetcher | None = None) -> str:
    """Fetch the landing page of a resource and return plain text ("" on error)."""
    url: str = resource.get("url", "")
    if not url:
        return ""
    fetcher = fetcher or HttpFetcher()
    return extract_text(fetcher(url), url)


def licence_mentioned(licence: str, page_text: str, raw_html: str = "") -> bool:
    """True when the licence name (or, for Creative Commons, its code and
    version) appears on the licence page."""
    name = (licence or "").strip().lower()
    if not name:
        return False
    haystack = f"{page_text} {raw_html}".lower()
    if name in haystack:
        return True
    cc = re.match(r"cc\s+([a-z-]+)\s*([0-9.]+)?", name)
    if cc:
        code, version = cc.group(1), cc.group(2) or ""
        path = f"creativecommons.org/licenses/{code}/{version}".rstrip("/")
        if re.search(re.escape(path) + r"(?![a-z0-9-]|\.[0-9])", haystack):
            return True
        flat = _WS_RE.sub(" ", haystack)
        for title in _cc_titles(code):
            if re.search(rf"(?<![a-z-]){re.escape(title)}(?![a-z-])\s*{re.escape(version)}\b", flat):
                return True
        if not re.search(rf"(?<![a-z-]){re.escape(code)}(?![a-z-])", flat):
            return False
        return not version or re.search(rf"(?<![0-9.]){re.escape(version)}(?![0-9])", flat) is not None
    software = _SOFTWARE_LICENCE_RE.match(name)
    if software:
        phrase = _SOFTWARE_LICENCES[software.group(1)]
        flat = _WS_RE.sub(" ", haystack)
        if phrase not in flat:
            return False
        version = software.group(2)
        if not version:
            return True
        versions = [version] + ([version[:-2]] if version.endswith(".0") else [])
        alternatives = "|".join(re.escape(v) for v in versions)
        return re.search(rf"(?:version|v)\s*(?:{alternatives})\b(?!\.[1-9])", flat) is not None
    return False


# Creative Commons element codes -> the words of the licence title.
_CC_ELEMENTS = {
    "by": ("attribution",),
    "nc": ("noncommercial", "non-commercial"),
    "nd": ("noderivatives", "noderivs", "no derivatives"),
    "sa": ("sharealike", "share-alike", "share alike"),
}


def _cc_titles(code: str) -> list[str]:
    """Spelled-out titles of a CC code, e.g. "by-nc-nd" ->
    ["attribution-noncommercial-noderivatives", "attribution-noncommercial-noderivs", ...]."""
    titles = [""]
    for element in code.split("-"):
        words = _CC_ELEMENTS.get(element)
        if not words:
            return []
        titles = [f"{t}-{w}" if t else w for t in titles for w in words]
    return titles


# Short licence names in manifests -> the phrase their licence text uses.
_SOFTWARE_LICENCES = {
    "apache": "apache license",
    "agpl": "affero general public license",
    "lgpl": "lesser general public license",
    "gpl": "general public license",
    "mpl": "mozilla public license",
    "mit": "mit license",
    "bsd": "bsd",
}
_SOFTWARE_LICENCE_RE = re.compile(
    r"(apache|agpl|lgpl|gpl|mpl|mit|bsd)(?:[\s-]*(?:license|licence))?[\s-]*(?:v(?:ersion)?\s*)?([0-9]+(?:\.[0-9]+)*)?$"
)


# ---------------------------------------------------------------------------
# Single-resource ingestion
# ---------------------------------------------------------------------------

def confirm_licence(resource: dict, fetcher: Fetcher) -> tuple[bool | None, str]:
    """Fetch the resource's licence page and look for its licence name.

    Returns (confirmed, note): confirmed is None when there is no licence
    page or it could not be fetched."""
    licence_url = resource.get("licence_url")
    if not (licence_url and resource.get("licence")):
        return None, ""
    result = fetcher(licence_url)
    if not result.ok:
        return None, f"licence page unavailable ({result.error}): {licence_url}"
    confirmed = licence_mentioned(resource["licence"], extract_text(result, licence_url), result.text or "")
    return confirmed, f"licence {'confirmed' if confirmed else 'NOT confirmed'} on {licence_url}"


def _section_of(url: str) -> str:
    path = urlparse(url).path.rstrip("/")
    return path.rsplit("/", 1)[-1] or urlparse(url).netloc


def _drop_resource(store: EvidenceStore, index: EvidenceIndex, resource_id: str) -> None:
    """Remove a resource's chunks from the store and the index (forced re-ingest)."""
    try:
        store.delete_resource_chunks(resource_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not delete chunks of %s: %s", resource_id, exc)
    try:
        index.delete_where({"resource_id": resource_id})
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not delete index entries of %s: %s", resource_id, exc)


def ingest_resource(
    resource: dict,
    store: EvidenceStore,
    index: EvidenceIndex,
    fetcher: Fetcher | None = None,
    force: bool = False,
) -> int:
    """Ingest one resource; returns its chunk count.

    An already ingested resource (status "ingested" with chunks) is skipped
    unless ``force``, which drops its chunks first. A pending or failed
    resource is (re)tried after its leftover chunks are dropped. Pages that
    fail are noted; the resource is "failed" only when no page gave text.
    """
    resource_id: str = resource["id"]
    existing = store.get_resource(resource_id)
    if existing is not None and not force:
        if existing.get("status", "ingested") == "ingested" and (existing.get("chunk_count") or 0) > 0:
            logger.info("Resource %s already ingested (%d chunks) -- skipping.",
                        resource_id, existing["chunk_count"])
            return existing["chunk_count"]
    if existing is not None:
        # Forced re-ingest, or a pending/failed resource whose earlier run may
        # have stopped half way: start from no chunks so nothing is doubled.
        _drop_resource(store, index, resource_id)

    level = resource.get("level", DEFAULT_LEVEL)
    prerequisites = resource.get("prerequisites") or []
    store.add_resource(
        resource_id=resource_id,
        name=resource["name"],
        url=resource["url"],
        resource_type=resource["type"],
        topic=resource["topic"],
        licence=resource.get("licence", ""),
        licence_url=resource.get("licence_url"),
        description=resource.get("description", ""),
        level=level,
        prerequisites=json.dumps(prerequisites),
        status="pending",
    )
    logger.info("Registered resource: %s", resource_id)

    fetcher = fetcher or HttpFetcher()
    urls = list(resource.get("content_urls") or [])[:MAX_CONTENT_URLS] or [resource["url"]]

    # Licence confirmation.
    licence_confirmed, licence_note = confirm_licence(resource, fetcher)
    store.set_licence_confirmed(resource_id, licence_confirmed)

    # Content pages.
    failures: list[str] = []
    sequence = 0
    batch: list[dict] = []
    for url in urls:
        result = fetcher(url)
        text = extract_text(result, url) if result.ok else ""
        if not text:
            failures.append(f"{url}: {result.error or 'no text'}")
            continue
        if len(text) < MIN_PAGE_CHARS:
            failures.append(f"{url}: text too short ({len(text)} chars): {text[:80]!r}")
            continue
        section = _section_of(url)
        for chunk in chunk_text(text):
            metadata = {
                "resource_id": resource_id,
                "resource_name": resource["name"],
                "resource_type": resource["type"],
                "topic": resource["topic"],
                "level": level,
                "licence": resource.get("licence", ""),
                "licence_confirmed": licence_confirmed,
                "url": url,
                "section": section,
                "sequence": sequence,
                "text_clean": TEXT_CLEAN_VERSION,
            }
            chunk_id = store.add_chunk(
                resource_id=resource_id, text=chunk, section=section, sequence=sequence,
                metadata_json=json.dumps(metadata), level=level, type=resource["type"],
                licence=resource.get("licence", ""), url=url,
            )
            batch.append({
                "id": chunk_id, "text": chunk, "source": "library", "kind": "library",
                "tier": get_tier("library"),
                "resource_id": resource_id, "resource_name": resource["name"], "topic": resource["topic"],
                "level": level, "type": resource["type"], "licence": resource.get("licence", ""),
                "url": url, "section": section, "sequence": sequence, "title": resource["name"],
            })
            sequence += 1
            if len(batch) >= INDEX_BATCH:
                index.add_passages(batch)
                batch = []
    if batch:
        index.add_passages(batch)

    chunk_count = sequence
    store.update_resource_chunk_count(resource_id, chunk_count)
    notes = [n for n in (licence_note,) if n]
    if failures:
        notes.append(f"{len(failures)} of {len(urls)} url(s) failed: " + "; ".join(failures)[:1500])
    if chunk_count == 0:
        store.update_resource_status(resource_id, "failed", note="no text from "
                                     f"{len(urls)} url(s): " + "; ".join(failures)[:1500])
        logger.warning("No text fetched for %s -- marked failed.", resource_id)
        return 0
    store.update_resource_status(resource_id, "ingested", note="; ".join(notes) or None)
    logger.info("Ingested %s -- %d chunks from %d url(s) (%d failed).",
                resource_id, chunk_count, len(urls), len(failures))
    return chunk_count


# ---------------------------------------------------------------------------
# Full manifest ingestion
# ---------------------------------------------------------------------------

def ingest_all(
    manifest_path: Path,
    store: EvidenceStore,
    index: EvidenceIndex,
    fetcher: Fetcher | None = None,
    force: bool = False,
    only: list[str] | None = None,
) -> dict:
    """Ingest every resource listed in the manifest (or those in ``only``).

    Returns a summary dict::

        {
            "total_resources": int, "ingested": int, "skipped": int,
            "failed": int, "errors": int, "total_chunks": int,
            "details": {resource_id: chunk_count},
            "status": {resource_id: "ingested" | "failed" | "skipped" | "error"},
            "licence_confirmed": {resource_id: bool | None},
        }
    """
    resources = load_manifest(manifest_path)
    if only:
        wanted = set(only)
        resources = [r for r in resources if r["id"] in wanted]
    fetcher = fetcher or HttpFetcher()

    summary: dict = {
        "total_resources": len(resources),
        "ingested": 0,
        "skipped": 0,
        "failed": 0,
        "errors": 0,
        "total_chunks": 0,
        "details": {},
        "status": {},
        "licence_confirmed": {},
    }

    for resource in resources:
        resource_id = resource["id"]
        try:
            before = store.get_resource(resource_id)
            skip = (before is not None and not force and before.get("status", "ingested") == "ingested"
                    and (before.get("chunk_count") or 0) > 0)
            count = ingest_resource(resource, store, index, fetcher=fetcher, force=force)
            after = store.get_resource(resource_id) or {}
            summary["details"][resource_id] = count
            summary["total_chunks"] += count
            summary["licence_confirmed"][resource_id] = (
                None if after.get("licence_confirmed") is None else bool(after.get("licence_confirmed"))
            )
            if skip:
                summary["skipped"] += 1
                summary["status"][resource_id] = "skipped"
            elif after.get("status") == "failed":
                summary["failed"] += 1
                summary["status"][resource_id] = "failed"
            else:
                summary["ingested"] += 1
                summary["status"][resource_id] = "ingested"
        except Exception as exc:
            logger.exception("Error ingesting resource %s", resource_id)
            summary["errors"] += 1
            # Never leave a resource "pending" after an error: the Library
            # page shows it as failed with the error, and the next run retries.
            try:
                if store.get_resource(resource_id) is not None:
                    store.update_resource_status(
                        resource_id, "failed",
                        note=f"ingest error: {type(exc).__name__}: {exc}"[:1500],
                    )
            except Exception:  # noqa: BLE001 - keep the summary going
                logger.exception("Could not mark %s failed", resource_id)
            summary["details"][resource_id] = 0
            summary["status"][resource_id] = "error"

    logger.info(
        "Ingest complete: %d ingested, %d skipped, %d failed, %d errors, %d total chunks.",
        summary["ingested"], summary["skipped"], summary["failed"], summary["errors"], summary["total_chunks"],
    )
    return summary


def recheck_licences(
    manifest_path: Path,
    store: EvidenceStore,
    fetcher: Fetcher | None = None,
    only: list[str] | None = None,
) -> dict:
    """Re-check the licence page of every manifest resource already in the
    store (content is not refetched; status and chunks are kept). The
    licence part of the status note is replaced. Returns {id: confirmed}."""
    fetcher = fetcher or HttpFetcher()
    results: dict = {}
    for resource in load_manifest(manifest_path):
        rid = resource["id"]
        if only and rid not in only:
            continue
        row = store.get_resource(rid)
        if row is None:
            continue
        confirmed, note = confirm_licence(resource, fetcher)
        store.set_licence_confirmed(rid, confirmed)
        kept = [part for part in (row.get("status_note") or "").split("; ")
                if part and not part.startswith("licence ")]
        store.update_resource_status(rid, row.get("status") or "pending",
                                     note="; ".join([n for n in [note] if n] + kept) or None)
        results[rid] = confirmed
    return results


# ---------------------------------------------------------------------------
# Repair of chunks stored before text cleaning
# ---------------------------------------------------------------------------

def repair_library_text(store: EvidenceStore, index: EvidenceIndex, dry_run: bool = False) -> dict:
    """Bring stored library chunks to the current text form, in place.

    Every chunk without ``text_clean`` in its metadata goes through
    ``repair_chunk_text``; changed chunks get the new text and the marker in
    one SQLite transaction (ids are kept, so citations still resolve). Then
    the Chroma document of every library chunk whose text differs from
    SQLite is replaced and re-embedded with the same model, metadata kept.
    Chunk text is only decoded, never interpreted. Running it again changes
    nothing; a run that stopped between the two writes is finished by the
    next one. Run passages that carry source "library" are not chunks and
    are left alone.

    Returns {"checked", "changed", "index_stale", "index_updated",
    "missing_in_index", "dry_run", "changes": [{id, resource_id, before,
    after}]}; ``dry_run`` computes everything and writes nothing.
    """
    # EvidenceStore has no API to rewrite chunk text; this is the one place
    # that does, through the store's own connection.
    conn = store._conn
    rows = conn.execute(
        "SELECT id, resource_id, url, text, metadata_json FROM library_chunks ORDER BY resource_id, sequence"
    ).fetchall()
    texts: dict[str, str] = {}
    changes: list[dict] = []
    updates: list[tuple[str, str, str]] = []
    for row in rows:
        texts[row["id"]] = row["text"]
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except ValueError:
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        if (meta.get("text_clean") or 0) >= TEXT_CLEAN_VERSION:
            continue
        new = repair_chunk_text(row["text"], row["url"] or meta.get("url") or "")
        if new == row["text"] or not new.strip():
            continue
        meta["text_clean"] = TEXT_CLEAN_VERSION
        changes.append({"id": row["id"], "resource_id": row["resource_id"], "before": row["text"], "after": new})
        updates.append((new, json.dumps(meta), row["id"]))
        texts[row["id"]] = new

    ids = list(texts)
    indexed: dict[str, str] = {}
    for start in range(0, len(ids), 500):
        indexed.update(index.get_documents(ids[start:start + 500]))
    stale = [(pid, text) for pid, text in texts.items() if pid in indexed and indexed[pid] != text]
    summary = {
        "checked": len(rows), "changed": len(changes), "index_stale": len(stale), "index_updated": 0,
        "missing_in_index": len(ids) - len(indexed), "dry_run": dry_run, "changes": changes,
    }
    if dry_run:
        return summary
    if updates:
        with conn:
            conn.executemany("UPDATE library_chunks SET text = ?, metadata_json = ? WHERE id = ?", updates)
    for start in range(0, len(stale), INDEX_BATCH):
        index.update_documents(dict(stale[start:start + INDEX_BATCH]))
    summary["index_updated"] = len(stale)
    logger.info("Repaired library text: %d of %d chunks changed, %d index documents updated.",
                len(changes), len(rows), len(stale))
    return summary


def _sqlite_backup(source: Path, target: Path) -> None:
    """Consistent copy of a SQLite database, including pages still in its WAL."""
    src = sqlite3.connect(str(source), timeout=30)
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def backup_data(db_path: Path, chroma_dir: Path, backup_root: Path, stamp: str | None = None) -> dict:
    """Copy the SQLite store and the Chroma directory to ``backup_root/<stamp>/``
    (stamp defaults to the local time, YYYYmmdd-HHMMSS). SQLite files are
    copied with the backup API so a live WAL is included. Raises
    FileExistsError when that backup directory already exists. Returns
    {"dir", "db", "chroma"} paths."""
    dest = backup_root / (stamp or time.strftime("%Y%m%d-%H%M%S"))
    dest.mkdir(parents=True, exist_ok=False)
    db_copy = dest / db_path.name
    _sqlite_backup(db_path, db_copy)
    chroma_copy = dest / chroma_dir.name
    shutil.copytree(chroma_dir, chroma_copy,
                    ignore=shutil.ignore_patterns("*.sqlite3", "*.sqlite3-wal", "*.sqlite3-shm"))
    for database in chroma_dir.glob("*.sqlite3"):
        _sqlite_backup(database, chroma_copy / database.name)
    return {"dir": dest, "db": db_copy, "chroma": chroma_copy}


def _print_repair(summary: dict, samples: int = 3) -> None:
    by_resource: dict[str, int] = {}
    for change in summary["changes"]:
        by_resource[change["resource_id"]] = by_resource.get(change["resource_id"], 0) + 1
    verb = "would change" if summary["dry_run"] else "changed"
    print(f"{summary['checked']} chunks checked, {summary['changed']} {verb}; index: "
          f"{summary['index_stale']} stale, {summary['index_updated']} updated, "
          f"{summary['missing_in_index']} missing")
    for rid, count in sorted(by_resource.items(), key=lambda kv: -kv[1]):
        print(f"  {rid:<40} {count:>6}")
    for change in summary["changes"][:samples]:
        print(f"\n[{change['id']}] {change['resource_id']}\n  before: {change['before'][:300]!r}"
              f"\n  after:  {change['after'][:300]!r}")


def _print_summary(summary: dict) -> None:
    print(f"{'resource':<40} {'status':<9} {'chunks':>7}  licence confirmed")
    for rid, count in summary["details"].items():
        confirmed = summary["licence_confirmed"].get(rid)
        print(f"{rid:<40} {summary['status'].get(rid, '?'):<9} {count:>7}  "
              f"{'yes' if confirmed else 'no' if confirmed is False else 'n/a'}")
    print(f"\n{summary['ingested']} ingested, {summary['skipped']} skipped, {summary['failed']} failed, "
          f"{summary['errors']} errors, {summary['total_chunks']} chunks")


# ---------------------------------------------------------------------------
# CLI entry point: python -m qa_agent.library.ingest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest the learning library manifest")
    parser.add_argument("--force", action="store_true", help="Re-ingest resources already ingested")
    parser.add_argument("--only", nargs="*", default=None, metavar="ID", help="Only these resource ids")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--licences-only", action="store_true",
                        help="Only re-check licence pages of resources already in the store")
    parser.add_argument("--repair-text", action="store_true",
                        help="Decode HTML entities in stored chunks (SQLite and Chroma) after a backup under data/backups/")
    parser.add_argument("--dry-run", action="store_true", help="With --repair-text: report only, write nothing")
    args = parser.parse_args()

    settings = get_settings()
    if args.repair_text and not args.dry_run:
        backup = backup_data(settings.db_path, settings.db_path.parent / "chroma",
                             settings.db_path.parent / "backups")
        print(f"backup: {backup['db']}\nbackup: {backup['chroma']}")
    store = EvidenceStore(db_path=settings.db_path)
    index = EvidenceIndex()

    try:
        if args.repair_text:
            _print_repair(repair_library_text(store, index, dry_run=args.dry_run))
        elif args.licences_only:
            for rid, confirmed in recheck_licences(args.manifest, store, only=args.only).items():
                print(f"{rid:<40} licence confirmed: {'yes' if confirmed else 'no' if confirmed is False else 'n/a'}")
        else:
            result = ingest_all(args.manifest, store, index, force=args.force, only=args.only)
            _print_summary(result)
    finally:
        store.close()
