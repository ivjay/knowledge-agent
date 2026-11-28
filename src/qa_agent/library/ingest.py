"""Library ingest pipeline.

Reads the YAML manifest of educational resources and ingests each one
into the EvidenceStore (SQLite) and EvidenceIndex (ChromaDB).  Running
this module as ``python -m qa_agent.library.ingest`` performs a full
ingest from the default manifest path.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import httpx
import yaml

from qa_agent.config import PROJECT_ROOT, get_settings
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.evidence.store import EvidenceStore

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = PROJECT_ROOT / "library" / "manifest.yaml"

_REQUIRED_FIELDS = {"id", "name", "url", "type", "topic"}


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: Path) -> list[dict]:
    """Load and validate the YAML resource manifest.

    Returns the list of resource dicts.  Returns an empty list if the
    file does not exist.  Raises ``ValueError`` when required fields
    are missing from any entry.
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

    resources: list[dict] = data["resources"]

    for idx, res in enumerate(resources):
        missing = _REQUIRED_FIELDS - set(res.keys())
        if missing:
            raise ValueError(
                f"Resource #{idx} ({res.get('id', '?')}) is missing "
                f"required fields: {missing}"
            )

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
# Fetching resource text
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _strip_html(html: str) -> str:
    """Remove HTML tags and collapse whitespace."""
    text = _TAG_RE.sub(" ", html)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def fetch_resource_text(resource: dict) -> str:
    """Fetch the main page of a resource URL and return plain text.

    HTML tags are stripped with a simple regex.  On any network or
    parsing error the function logs a warning and returns an empty
    string so that ingestion can continue for other resources.
    """
    url: str = resource.get("url", "")
    if not url:
        return ""

    try:
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return ""

    content_type = resp.headers.get("content-type", "")
    if "html" in content_type:
        return _strip_html(resp.text)

    # For non-HTML (plain text, etc.) return as-is.
    return resp.text


# ---------------------------------------------------------------------------
# Single-resource ingestion
# ---------------------------------------------------------------------------

def ingest_resource(
    resource: dict,
    store: EvidenceStore,
    index: EvidenceIndex,
) -> int:
    """Ingest a single resource into the store and search index.

    Steps:
        1. Skip if the resource is already registered (idempotent).
        2. Register the resource in the evidence store.
        3. Fetch the page text.
        4. Chunk the text.
        5. Store each chunk in SQLite.
        6. Index each chunk in ChromaDB.
        7. Update the resource's chunk count.

    Returns the number of chunks created.
    """
    resource_id: str = resource["id"]

    # 1. Skip if already ingested.
    existing = store.get_resource(resource_id)
    if existing is not None:
        logger.info("Resource %s already ingested (%d chunks) -- skipping.",
                     resource_id, existing.get("chunk_count", 0))
        return existing.get("chunk_count", 0)

    # 2. Register in the store.
    store.add_resource(
        resource_id=resource_id,
        name=resource["name"],
        url=resource["url"],
        resource_type=resource["type"],
        topic=resource["topic"],
        licence=resource.get("licence", ""),
        licence_url=resource.get("licence_url"),
        description=resource.get("description", ""),
    )
    logger.info("Registered resource: %s", resource_id)

    # 3. Fetch text.
    text = fetch_resource_text(resource)
    if not text:
        logger.warning("No text fetched for %s -- 0 chunks.", resource_id)
        store.update_resource_chunk_count(resource_id, 0)
        return 0

    # 4. Chunk.
    chunks = chunk_text(text)
    logger.info("Chunked %s into %d pieces.", resource_id, len(chunks))

    # 5 & 6. Store and index each chunk.
    for seq, chunk in enumerate(chunks):
        metadata = {
            "resource_id": resource_id,
            "resource_name": resource["name"],
            "resource_type": resource["type"],
            "topic": resource["topic"],
            "section": "",
            "sequence": seq,
        }
        metadata_json = json.dumps(metadata)

        chunk_id = store.add_chunk(
            resource_id=resource_id,
            text=chunk,
            section="",
            sequence=seq,
            metadata_json=metadata_json,
        )

        index.add_passage(
            passage_id=chunk_id,
            text=chunk,
            metadata=metadata,
        )

    # 7. Update chunk count.
    chunk_count = len(chunks)
    store.update_resource_chunk_count(resource_id, chunk_count)
    logger.info("Ingested %s -- %d chunks stored and indexed.", resource_id, chunk_count)

    return chunk_count


# ---------------------------------------------------------------------------
# Full manifest ingestion
# ---------------------------------------------------------------------------

def ingest_all(
    manifest_path: Path,
    store: EvidenceStore,
    index: EvidenceIndex,
) -> dict:
    """Ingest every resource listed in the manifest.

    Returns a summary dict::

        {
            "total_resources": int,
            "ingested": int,
            "skipped": int,
            "total_chunks": int,
            "errors": int,
            "details": {resource_id: chunk_count, ...},
        }
    """
    resources = load_manifest(manifest_path)

    summary: dict = {
        "total_resources": len(resources),
        "ingested": 0,
        "skipped": 0,
        "total_chunks": 0,
        "errors": 0,
        "details": {},
    }

    for resource in resources:
        resource_id = resource["id"]
        try:
            already_existed = store.get_resource(resource_id) is not None
            count = ingest_resource(resource, store, index)
            summary["details"][resource_id] = count
            summary["total_chunks"] += count

            if already_existed:
                summary["skipped"] += 1
            else:
                summary["ingested"] += 1

        except Exception:
            logger.exception("Error ingesting resource %s", resource_id)
            summary["errors"] += 1
            summary["details"][resource_id] = 0

    logger.info(
        "Ingest complete: %d ingested, %d skipped, %d errors, %d total chunks.",
        summary["ingested"],
        summary["skipped"],
        summary["errors"],
        summary["total_chunks"],
    )
    return summary


# ---------------------------------------------------------------------------
# CLI entry point: python -m qa_agent.library.ingest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    settings = get_settings()
    store = EvidenceStore(db_path=settings.db_path)
    index = EvidenceIndex()

    try:
        result = ingest_all(DEFAULT_MANIFEST, store, index)
        logger.info("Summary: %s", json.dumps(result, indent=2))
    finally:
        store.close()
