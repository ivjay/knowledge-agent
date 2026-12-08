"""Hybrid search index: Chroma (vector) + BM25 (keyword).

Passages are indexed by their text. A query returns the top-k passages
by reciprocal rank fusion of the two rankings.

Each passage carries metadata. Run passages store run_id, source, tier,
title, year, doi; library chunks store source="library", tier, resource_id,
topic, level, type, url and may add kind. ``search(..., run_id=...)``
restricts both legs to one run so a pipeline run ranks only the evidence it
retrieved itself; ``search(..., where={...})`` restricts both legs to
passages whose metadata matches (scalar = equality, list = any of), and the
two combine.

A filtered vector search is exact: it ranks every matching document by
cosine similarity (ties by id) from the embeddings fetched with the filter,
instead of Chroma's approximate HNSW query, whose filtered results shifted
as unrelated passages were added (the library leg's fifth chunk changed
after 60 runs were indexed), so a filtered search returns the same hits
however the rest of the index grows. The unfiltered vector search stays
approximate.

Costs that remain: a wide filter (one library topic with tens of thousands
of chunks) pulls every matching document and its embedding from Chroma
and tokenises it once per distinct filter per process (cached, 32
filters; about 0.4 s for the 5,400 library chunks; a write drops only the
cached filters its new documents can match, so a run's passages, kind "run",
never drop the library leg's); the unfiltered vector
leg does one count round-trip before each query so Chroma is never asked
for more results than exist; the unfiltered BM25 leg rebuilds over the
whole collection after any write. Future work: persist tokenised documents or move
the keyword leg to SQLite FTS.

Several processes may use one index directory; every Chroma call is
serialised across them. data/chroma was corrupted (2026-12-06) when the
console, an eval and a script used it at the same time, and locking only the
writes is not enough with Chroma 1.5 in local mode:
- reads write: count(), query() and get() run a log backfill that rewrites
  the HNSW segment files and chroma.sqlite3;
- a client keeps its own in-memory HNSW state for its whole life, so a
  long-lived process (the console) that opened the index before another
  process wrote it later persists its stale state over the other's writes
  (one batch lost, or "Error loading hnsw index" on the next open).
So:
- Every Chroma call, opening the client included (PersistentClient,
  get_or_create_collection, upsert/update/delete, count, query, get,
  delete_collection), holds a file lock next to the index directory
  (data/chroma -> data/chroma.lock; ``lock_path``). Threads of one process
  take turns on the same lock (a re-entrant thread lock in front of it).
- An owner file next to it (data/chroma.owner; ``owner_path``) names the
  client that used the index last. A process whose client is not the one
  named there (another process used the index since) closes it and opens a
  fresh one under the lock before its call, then names its own client.
  Its cached keyword legs are dropped too, so it sees the other's writes.
  A process that is the only user keeps its client and caches.
- Every EvidenceIndex on one directory in a process shares one client
  (Chroma shares one System per path anyway), so they see each other's
  writes and a reopen never leaves one of them on a closed client.
- ``copy_index_dir`` copies an index directory (an eval snapshot) under the
  lock, without opening Chroma.
Embeddings are computed before the lock is taken. A call that cannot get
the lock within INDEX_LOCK_TIMEOUT seconds (env, default 120) raises
IndexLockTimeout naming the lock file. A process running code from before
this protocol (it neither locks its reads nor reads the owner file) is still
unsafe next to another user: restart long-lived processes after upgrading.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator

import chromadb
import numpy as np
from filelock import FileLock
from filelock import Timeout as FileLockTimeout
from rank_bm25 import BM25Okapi, BM25Plus

from qa_agent.config import get_settings

logger = logging.getLogger(__name__)

# Embedding model loaded lazily to avoid startup cost when not needed:
# all-MiniLM-L6-v2 on onnxruntime (qa_agent.evidence.embed; the vectors match
# the sentence-transformers ones the index was built with). Tests may set
# _embed_model to a fake.
_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_embed_model = None

_META_TYPES = (str, int, float, bool)
_FILTER_CACHE_SIZE = 32
DEFAULT_LOCK_TIMEOUT = 120.0


class IndexLockTimeout(RuntimeError):
    """Another process (or thread) held the index's lock for too long."""


def _lock_timeout() -> float:
    """INDEX_LOCK_TIMEOUT seconds; unset, invalid, non-finite or <= 0 gives the default."""
    try:
        value = float(os.getenv("INDEX_LOCK_TIMEOUT", ""))
    except ValueError:
        return DEFAULT_LOCK_TIMEOUT
    return value if math.isfinite(value) and value > 0 else DEFAULT_LOCK_TIMEOUT


def _get_embed_model():
    """The process's text encoder (embed.get_encoder(): one per process,
    thread-safe), unless a test put a fake in _embed_model."""
    global _embed_model
    if _embed_model is None:
        from qa_agent.evidence.embed import get_encoder

        _embed_model = get_encoder()
    return _embed_model


def warm_up() -> bool:
    """Load the embedding model and encode one short text, so the first
    question does not pay for it (the console calls it once per process).
    True when the model answered; never raises."""
    try:
        _get_embed_model().encode("warm up")
    except Exception as exc:  # noqa: BLE001 - warming up is best effort
        logger.warning("Embedding model warm-up failed: %s: %s", type(exc).__name__, exc)
        return False
    return True


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens for BM25, so "descent?" in a question
    matches "descent." in a passage (a whitespace split kept the punctuation)."""
    return _TOKEN_RE.findall((text or "").lower())


def _clean_meta(meta: dict) -> dict:
    """Keep only values Chroma accepts (str, int, float, bool); drop None."""
    return {k: v for k, v in meta.items() if isinstance(v, _META_TYPES)}


def _build_where(run_id: str | None, where: dict | None) -> dict | None:
    """Combine run_id and a metadata filter into a Chroma where clause.

    A scalar value means equality, a list/tuple/set means "any of"
    ({"$in": [...]}), {"$ne": scalar} means "not equal" (a document
    without the key matches too); other value types raise ValueError. Several clauses
    are joined with {"$and": [...]} (Chroma 1.x requires it). None when
    there is nothing to filter on.
    """
    clauses: list[dict] = []
    if run_id is not None:
        clauses.append({"run_id": run_id})
    for key, value in (where or {}).items():
        if isinstance(value, _META_TYPES):
            clauses.append({key: value})
        elif isinstance(value, (list, tuple, set, frozenset)):
            values = list(value)
            if not values:
                raise ValueError(f"where[{key!r}] is an empty list")
            if not all(isinstance(v, _META_TYPES) for v in values):
                raise ValueError(f"where[{key!r}] values must be str, int, float or bool")
            clauses.append({key: {"$in": values}})
        elif isinstance(value, dict) and set(value) == {"$ne"} and isinstance(value["$ne"], _META_TYPES):
            clauses.append({key: {"$ne": value["$ne"]}})
        else:
            raise ValueError(
                f"where[{key!r}] must be a scalar or a list of scalars, got {type(value).__name__}"
            )
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _where_matches(chroma_where: dict, meta: dict) -> bool:
    """True when a document with this metadata could match the where clause
    (as _build_where writes it: $and, equality, $in, $ne). An operator it
    does not know counts as a match, so a cache is never kept wrongly."""
    if not isinstance(chroma_where, dict):
        return True
    for key, value in chroma_where.items():
        if key == "$and":
            if not all(_where_matches(c, meta) for c in value or []):
                return False
            continue
        if key.startswith("$"):
            return True
        if isinstance(value, dict):
            if set(value) == {"$ne"}:
                if key in meta and meta[key] == value["$ne"]:
                    return False
            elif set(value) == {"$in"}:
                if meta.get(key) not in list(value["$in"] or []):
                    return False
            else:
                return True
        elif meta.get(key) != value:
            return False
    return True


def _read_owner(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _drop_chroma_system(identifier: str) -> None:
    """Stop Chroma's shared System for a path if a closed client left it
    behind (another client on the path in this process), so the next
    PersistentClient loads the index from disk instead of reusing it."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        system = SharedSystemClient._identifier_to_system.pop(identifier, None)
        SharedSystemClient._identifier_to_refcount.pop(identifier, None)
        if system is not None:
            system.stop()
    except Exception as exc:  # noqa: BLE001 - private Chroma API; best effort
        logger.debug("Could not drop the Chroma system for %s: %s", identifier, exc)


class _ChromaHandle:
    """This process's Chroma client for one index directory, shared by every
    EvidenceIndex on it. ``session()`` is the only way to reach the
    collection: it holds the cross-process lock and reopens the client when
    another process used the index since this client's last call."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = persist_dir
        self.lock_path = persist_dir.parent / f"{persist_dir.name}.lock"
        self.owner_path = persist_dir.parent / f"{persist_dir.name}.owner"
        # thread_local=False: one lock count for the process; the thread lock
        # in front of it makes threads take turns.
        self._file_lock = FileLock(str(self.lock_path), thread_local=False)
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._owner_seen = ""
        self.client = None
        self.collection = None
        self.token = ""
        self.opens = 0
        # Bumped on every (re)open and write; EvidenceIndex drops its cached
        # keyword legs when it changed.
        self.version = 0

    def _timeout(self, seconds: float) -> IndexLockTimeout:
        return IndexLockTimeout(
            f"Another process is using the evidence index (lock {self.lock_path} held "
            f"for more than {seconds:g} s). Wait for it to finish, or raise INDEX_LOCK_TIMEOUT."
        )

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the lock (re-entrant per thread) without touching Chroma."""
        timeout = _lock_timeout()
        if not self._thread_lock.acquire(timeout=timeout):
            raise self._timeout(timeout)
        try:
            try:
                self._file_lock.acquire(timeout=timeout)
            except FileLockTimeout as exc:
                raise self._timeout(timeout) from exc
            try:
                yield
            finally:
                self._file_lock.release()
        finally:
            self._thread_lock.release()

    @contextlib.contextmanager
    def session(self) -> Iterator[None]:
        """Hold the lock (re-entrant per thread) with an up-to-date client."""
        with self.locked():
            if self._depth == 0:
                self._sync()
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    self._claim()

    def _sync(self) -> None:
        """Open the client, or reopen it when another client used the index."""
        self._owner_seen = _read_owner(self.owner_path)
        if self.client is not None and self._owner_seen == self.token:
            return
        if self.client is not None:
            stale, self.client, self.collection = self.client, None, None
            try:
                stale.close()
            except Exception as exc:  # noqa: BLE001 - a fresh client follows anyway
                logger.debug("Closing a stale Chroma client failed: %s", exc)
            _drop_chroma_system(str(self.persist_dir))
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name="passages",
            metadata={"hnsw:space": "cosine"},
        )
        self.token = f"{os.getpid()}-{uuid.uuid4().hex}"
        self.opens += 1
        self.version += 1

    def _claim(self) -> None:
        """Name this client in the owner file (it used the index last)."""
        if self.client is None or self._owner_seen == self.token:
            return
        try:
            self.owner_path.write_text(self.token, encoding="utf-8")
            self._owner_seen = self.token
        except OSError as exc:  # the next call reopens (owner unknown)
            logger.error("Could not write the index owner file %s: %s", self.owner_path, exc)

    def reset_collection(self) -> None:
        """Delete and recreate the collection (inside a session)."""
        self.client.delete_collection("passages")
        self.collection = self.client.get_or_create_collection(
            name="passages",
            metadata={"hnsw:space": "cosine"},
        )


_HANDLES: dict[str, _ChromaHandle] = {}
_HANDLES_LOCK = threading.Lock()


def _handle_for(persist_dir: Path) -> _ChromaHandle:
    key = os.path.normcase(str(persist_dir))
    with _HANDLES_LOCK:
        handle = _HANDLES.get(key)
        if handle is None:
            handle = _HANDLES[key] = _ChromaHandle(persist_dir)
        return handle


def copy_index_dir(source: Path | str, target: Path | str) -> Path:
    """Copy an index directory (e.g. data/chroma into an eval snapshot) while
    holding its lock, so no Chroma call of a process that follows the lock
    protocol changes the files half way through. ``target`` must not exist.
    Opens no Chroma client. IndexLockTimeout as for any index call."""
    source, target = Path(source).resolve(), Path(target)
    with _handle_for(source).locked():
        shutil.copytree(source, target)
    return target


class EvidenceIndex:
    """Hybrid vector + keyword search over passages."""

    def __init__(self, persist_dir: Path | None = None) -> None:
        if persist_dir is None:
            persist_dir = get_settings().db_path.parent / "chroma"
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._handle = _handle_for(persist_dir.resolve())
        self.lock_path = self._handle.lock_path
        self.owner_path = self._handle.owner_path
        self._seen_version = -1

        # Global BM25 state: rebuilt from the collection on first query.
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict] = []
        self._bm25_dirty = True
        # Filtered BM25 legs: filter key -> (ids, docs, metas, bm25, overlap).
        self._bm25_filter_cache: OrderedDict[str, tuple] = OrderedDict()

        with self._session():  # opens Chroma under the lock
            pass

    @property
    def _collection(self):
        """The current Chroma collection (use it inside ``_session``)."""
        return self._handle.collection

    @property
    def _chroma_client(self):
        return self._handle.client

    # --- Locking ---

    @contextlib.contextmanager
    def _session(self, write: bool = False, written: list[dict] | None = None) -> Iterator[Any]:
        """Hold the cross-process lock with an up-to-date client and yield the
        collection (IndexLockTimeout after INDEX_LOCK_TIMEOUT seconds).
        Re-entrant. Cached keyword legs are dropped when the client was
        reopened or the index was written since they were built. ``written``
        (the metadata of the documents a write adds) keeps the filtered legs
        no written document can match: a run's passages (kind "run") never
        drop the library leg's cache."""
        with self._handle.session():
            if self._handle.version != self._seen_version:
                self._mark_dirty()
                self._seen_version = self._handle.version
            try:
                yield self._handle.collection
            finally:
                if write:
                    self._handle.version += 1
                    self._seen_version = self._handle.version
                    if written is None:
                        self._mark_dirty()
                    else:
                        self._drop_matching(written)

    # --- Indexing ---

    def _mark_dirty(self) -> None:
        self._bm25_dirty = True
        self._bm25_filter_cache.clear()

    def _drop_matching(self, metas: list[dict]) -> None:
        """After adding documents with these metadata: the global keyword leg
        is rebuilt, and a filtered leg only when one of them matches its filter."""
        self._bm25_dirty = True
        for key in list(self._bm25_filter_cache):
            try:
                where = json.loads(key)
            except ValueError:
                where = None
            if where is None or any(_where_matches(where, m or {}) for m in metas):
                del self._bm25_filter_cache[key]

    def add_passage(
        self,
        passage_id: str,
        text: str,
        metadata: dict | None = None,
    ) -> None:
        """Add or update a single passage in the index."""
        if not text.strip():
            return
        model = _get_embed_model()
        embedding = model.encode(text).tolist()
        clean_meta = _clean_meta(metadata or {})
        upsert_kwargs = dict(
            ids=[passage_id],
            embeddings=[embedding],
            documents=[text],
        )
        if clean_meta:
            upsert_kwargs["metadatas"] = [clean_meta]
        with self._session(write=True) as collection:
            collection.upsert(**upsert_kwargs)

    def add_passages(
        self,
        passages: list[dict],
    ) -> None:
        """Batch-add passages.

        Each dict must have 'id' and 'text'. Every other primitive-valued
        key (run_id, source, tier, title, year, doi for run passages;
        resource_id, topic, level, type, url, kind for library chunks) is
        stored as Chroma metadata, returned with search results and usable
        in ``search(where=...)``. Entries whose text is blank are skipped;
        callers that want a title-only document pass it as the text.
        """
        if not passages:
            return
        kept = [p for p in passages if (p.get("text") or "").strip()]
        if not kept:
            return
        ids = [p["id"] for p in kept]
        texts = [p["text"] for p in kept]
        metadatas = [
            _clean_meta({k: v for k, v in p.items() if k not in ("id", "text")})
            for p in kept
        ]
        model = _get_embed_model()
        embeddings = model.encode(texts).tolist()
        upsert_kwargs = dict(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
        )
        # Chroma rejects empty metadata dicts.
        if any(metadatas):
            upsert_kwargs["metadatas"] = metadatas
        # An upsert may replace a document that matched a cached filter, so
        # only new ids get the selective invalidation.
        with self._session(write=True, written=metadatas) as collection:
            existing = set(collection.get(ids=ids, include=[])["ids"]) if self._bm25_filter_cache else set()
            collection.upsert(**upsert_kwargs)
            if existing:
                self._mark_dirty()

    def get_documents(self, ids: list[str]) -> dict[str, str]:
        """Stored text of the given passage ids; ids not in the index are left out."""
        if not ids:
            return {}
        with self._session() as collection:
            got = collection.get(ids=list(ids), include=["documents"])
        return dict(zip(got["ids"], got["documents"] or []))

    def update_documents(self, texts: dict[str, str]) -> None:
        """Replace the text of existing passages and re-embed it with the same
        model. Ids and metadata are kept, so citations of the passages still
        resolve; ids not in the index are ignored by Chroma."""
        kept = {pid: text for pid, text in texts.items() if (text or "").strip()}
        if not kept:
            return
        ids = list(kept)
        documents = [kept[pid] for pid in ids]
        embeddings = _get_embed_model().encode(documents).tolist()
        with self._session(write=True) as collection:
            collection.update(ids=ids, embeddings=embeddings, documents=documents)

    def delete_where(self, where: dict) -> None:
        """Remove every document whose metadata matches (e.g. one resource_id)."""
        chroma_where = _build_where(None, where)
        if chroma_where is None:
            raise ValueError("delete_where needs at least one filter")
        with self._session(write=True) as collection:
            collection.delete(where=chroma_where)

    def _rebuild_bm25(self) -> None:
        """Rebuild the global BM25 index from all documents in Chroma."""
        with self._session() as collection:
            all_docs = collection.get(include=["documents", "metadatas"])
        self._bm25_ids = list(all_docs["ids"])
        self._bm25_docs = list(all_docs["documents"] or [])
        self._bm25_metas = list(all_docs["metadatas"] or [])
        self._bm25 = BM25Okapi([_tokenize(d) for d in self._bm25_docs]) if self._bm25_docs else None
        self._bm25_dirty = False

    def _filtered_bm25(self, chroma_where: dict) -> tuple:
        """(ids, docs, metas, bm25, overlap, unit_embeddings) over the
        documents matching the filter, fetched from Chroma once per distinct
        filter and cached until the next write. unit_embeddings is an
        (n, dim) array of L2-normalised embeddings (the exact vector leg)."""
        key = json.dumps(chroma_where, sort_keys=True, default=str)
        cached = self._bm25_filter_cache.get(key)
        if cached is not None:
            self._bm25_filter_cache.move_to_end(key)
            return cached
        with self._session() as collection:
            got = collection.get(where=chroma_where, include=["documents", "metadatas", "embeddings"])
        ids = list(got["ids"])
        docs = list(got["documents"] or [])
        metas = list(got["metadatas"] or [])
        raw = got.get("embeddings")
        matrix = np.asarray(raw if raw is not None else [], dtype=np.float32)
        if matrix.ndim == 2 and len(matrix):
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.where(norms > 0, norms, 1.0)
        tokenized = [_tokenize(d) for d in docs]
        # BM25Plus: Okapi's idf is zero or negative for a term in half or
        # more of a tiny corpus, which would silence the keyword leg for a
        # run of a few passages. BM25Plus gives every document a positive
        # floor, so a shared-token check (overlap) keeps this a keyword leg.
        bm25 = BM25Plus(tokenized) if docs else None
        overlap = [set(t) for t in tokenized]
        entry = (ids, docs, metas, bm25, overlap, matrix)
        self._bm25_filter_cache[key] = entry
        while len(self._bm25_filter_cache) > _FILTER_CACHE_SIZE:
            self._bm25_filter_cache.popitem(last=False)
        return entry

    # --- Search ---

    def encode_query(self, query: str) -> Any:
        """The query's embedding, to pass to several searches as
        ``query_embedding`` (one encoding per question)."""
        return _get_embed_model().encode(query)

    def search(
        self,
        query: str,
        top_k: int = 10,
        rrf_k: int = 60,
        run_id: str | None = None,
        where: dict | None = None,
        query_embedding: Any = None,
    ) -> list[dict]:
        """Hybrid search with reciprocal rank fusion.

        When run_id is given, both legs consider only that run's passages;
        when where is given ({metadata key: value or [values]}), both legs
        consider only matching passages; both filters combine. Returns up
        to top_k results, each with keys: id, text, score, rrf_score,
        vector_rank, vector_score, bm25_rank, bm25_score (see _rrf_merge)
        and the stored metadata. ``query_embedding`` (from encode_query) is
        used instead of encoding the query again.
        """
        if not query.strip():
            return []

        embedding = query_embedding
        if embedding is None:
            embedding = _get_embed_model().encode(query)  # before the lock is taken
        with self._session():  # both legs see the same index
            vector_results = self._vector_search(query, top_k=top_k * 2, run_id=run_id, where=where,
                                                  embedding=embedding)
            bm25_results = self._bm25_search(query, top_k=top_k * 2, run_id=run_id, where=where)

        return self._rrf_merge(vector_results, bm25_results, top_k=top_k, k=rrf_k)

    def _vector_search(
        self, query: str, top_k: int = 20, run_id: str | None = None, where: dict | None = None,
        embedding: Any = None,
    ) -> list[dict]:
        """Search using all-MiniLM-L6-v2 embeddings: exact cosine over
        the matching documents when filtered, Chroma's HNSW query otherwise.
        ``embedding`` is the query's, when the caller computed it already."""
        if embedding is None:
            embedding = _get_embed_model().encode(query)
        chroma_where = _build_where(run_id, where)
        if chroma_where is not None:
            return self._exact_vector_search(query, top_k, chroma_where, embedding=embedding)
        with self._session() as collection:
            count = collection.count()
            if count == 0:
                return []
            results = collection.query(
                query_embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
        out = []
        for i, pid in enumerate(results["ids"][0]):
            dist = results["distances"][0][i] if results["distances"] else 0.0
            # Chroma cosine distance: 0 = identical, 2 = opposite.
            score = 1.0 - dist
            out.append({
                "id": pid,
                "text": results["documents"][0][i],
                "score": score,
                **((results["metadatas"][0][i] or {}) if results["metadatas"] else {}),
            })
        return out

    def _exact_vector_search(self, query: str, top_k: int, chroma_where: dict,
                             embedding: Any = None) -> list[dict]:
        """Every document matching the filter ranked by cosine similarity
        (score = 1 - cosine distance, as Chroma reports it); ties by id."""
        ids, docs, metas, _bm25, _overlap, matrix = self._filtered_bm25(chroma_where)
        if not ids or matrix.ndim != 2 or len(matrix) != len(ids):
            return []
        if embedding is None:
            embedding = _get_embed_model().encode(query)
        q = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        sims = matrix @ (q / norm if norm > 0 else q)
        order = sorted(range(len(ids)), key=lambda i: (-float(sims[i]), ids[i]))[:top_k]
        return [
            {"id": ids[i], "text": docs[i] if i < len(docs) else "", "score": float(sims[i]),
             **((metas[i] if i < len(metas) else None) or {})}
            for i in order
        ]

    def _bm25_search(
        self, query: str, top_k: int = 20, run_id: str | None = None, where: dict | None = None
    ) -> list[dict]:
        """Search using BM25 keyword matching.

        Without a filter the cached global BM25Okapi index is used. With a
        filter (run_id and/or where) a BM25Plus index is built over the
        matching documents only (fetched with that filter, never the whole
        collection) and cached per filter until the next write.
        """
        query_tokens = _tokenize(query)
        chroma_where = _build_where(run_id, where)
        overlap: list[set[str]] | None = None
        with self._session():  # drops the caches when another process wrote
            if chroma_where is None:
                if self._bm25_dirty:
                    self._rebuild_bm25()
                bm25, ids, docs, metas = self._bm25, self._bm25_ids, self._bm25_docs, self._bm25_metas
            else:
                ids, docs, metas, bm25, overlap, _matrix = self._filtered_bm25(chroma_where)
        if bm25 is None:
            return []

        scores = bm25.get_scores(query_tokens)
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        out = []
        for idx, score in indexed:
            if score <= 0:
                continue
            if overlap is not None and not overlap[idx].intersection(query_tokens):
                continue
            meta = metas[idx] if idx < len(metas) else {}
            out.append({
                "id": ids[idx],
                "text": docs[idx] if idx < len(docs) else "",
                "score": float(score),
                **(meta or {}),
            })
        return out

    @staticmethod
    def _rrf_merge(
        vector_results: list[dict],
        bm25_results: list[dict],
        top_k: int = 10,
        k: int = 60,
    ) -> list[dict]:
        """Reciprocal Rank Fusion of two ranked lists.

        Each result keeps the stored fields plus "score" (the vector score
        when the vector leg returned it, else the BM25 score), "rrf_score"
        and the per-leg positions: "vector_rank" / "bm25_rank" (1-based)
        and "vector_score" (cosine similarity) / "bm25_score", each None
        when that leg did not return the passage.
        """
        scores: dict[str, float] = {}
        docs: dict[str, dict] = {}
        legs: dict[str, dict] = {}

        for rank, item in enumerate(vector_results):
            pid = item["id"]
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
            docs[pid] = item
            leg = legs.setdefault(pid, {})
            if "vector_rank" not in leg:
                leg["vector_rank"] = rank + 1
                leg["vector_score"] = item.get("score")

        for rank, item in enumerate(bm25_results):
            pid = item["id"]
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
            if pid not in docs:
                docs[pid] = item
            leg = legs.setdefault(pid, {})
            if "bm25_rank" not in leg:
                leg["bm25_rank"] = rank + 1
                leg["bm25_score"] = item.get("score")

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                **docs[pid],
                "rrf_score": score,
                "vector_rank": legs[pid].get("vector_rank"),
                "vector_score": legs[pid].get("vector_score"),
                "bm25_rank": legs[pid].get("bm25_rank"),
                "bm25_score": legs[pid].get("bm25_score"),
            }
            for pid, score in ranked
        ]

    def count(self) -> int:
        with self._session() as collection:
            return collection.count()

    def clear(self) -> None:
        """Remove all documents from the index."""
        with self._session(write=True):
            self._handle.reset_collection()
        self._bm25 = None
        self._bm25_ids = []
        self._bm25_docs = []
        self._bm25_metas = []
        self._mark_dirty()
