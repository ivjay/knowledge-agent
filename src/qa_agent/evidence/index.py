"""Hybrid search index: Chroma (vector) + BM25 (keyword).

Passages are indexed by their text. A query returns the top-k passages
by reciprocal rank fusion of the two rankings.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from qa_agent.config import get_settings

# Embedding model loaded lazily to avoid startup cost when not needed.
_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_embed_model = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embed_model


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return text.lower().split()


class EvidenceIndex:
    """Hybrid vector + keyword search over passages."""

    def __init__(self, persist_dir: Path | None = None) -> None:
        if persist_dir is None:
            persist_dir = get_settings().db_path.parent / "chroma"
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._chroma_client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._chroma_client.get_or_create_collection(
            name="passages",
            metadata={"hnsw:space": "cosine"},
        )

        # BM25 state: rebuilt from the collection on first query.
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_dirty = True

    # --- Indexing ---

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
        meta = metadata or {}
        # Chroma metadata values must be str, int, float, or bool.
        clean_meta = {
            k: v for k, v in meta.items()
            if isinstance(v, (str, int, float, bool))
        }
        upsert_kwargs = dict(
            ids=[passage_id],
            embeddings=[embedding],
            documents=[text],
        )
        if clean_meta:
            upsert_kwargs["metadatas"] = [clean_meta]
        self._collection.upsert(**upsert_kwargs)
        self._bm25_dirty = True

    def add_passages(
        self,
        passages: list[dict],
    ) -> None:
        """Batch-add passages. Each dict must have 'id' and 'text' keys."""
        if not passages:
            return
        texts = [p["text"] for p in passages if p.get("text", "").strip()]
        if not texts:
            return
        ids = [p["id"] for p in passages if p.get("text", "").strip()]
        model = _get_embed_model()
        embeddings = model.encode(texts).tolist()
        metadatas = []
        for p in passages:
            if not p.get("text", "").strip():
                continue
            meta = {
                k: v for k, v in p.items()
                if k not in ("id", "text") and isinstance(v, (str, int, float, bool))
            }
            metadatas.append(meta)
        upsert_kwargs = dict(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
        )
        # Chroma rejects empty metadata dicts.
        if any(metadatas):
            upsert_kwargs["metadatas"] = metadatas
        self._collection.upsert(**upsert_kwargs)
        self._bm25_dirty = True

    def _rebuild_bm25(self) -> None:
        """Rebuild the BM25 index from all documents in Chroma."""
        all_docs = self._collection.get(include=["documents"])
        ids = all_docs["ids"]
        docs = all_docs["documents"] or []
        if not docs:
            self._bm25 = None
            self._bm25_ids = []
            self._bm25_dirty = False
            return
        tokenized = [_tokenize(d) for d in docs]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_ids = ids
        self._bm25_dirty = False

    # --- Search ---

    def search(
        self,
        query: str,
        top_k: int = 10,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Hybrid search with reciprocal rank fusion.

        Returns up to top_k results, each with keys:
        id, text, score, source (vector/bm25/both), and any metadata.
        """
        if not query.strip():
            return []

        vector_results = self._vector_search(query, top_k=top_k * 2)
        bm25_results = self._bm25_search(query, top_k=top_k * 2)

        return self._rrf_merge(vector_results, bm25_results, top_k=top_k, k=rrf_k)

    def _vector_search(self, query: str, top_k: int = 20) -> list[dict]:
        """Search using sentence-transformers embeddings via Chroma."""
        count = self._collection.count()
        if count == 0:
            return []
        model = _get_embed_model()
        embedding = model.encode(query).tolist()
        results = self._collection.query(
            query_embeddings=[embedding],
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
                **(results["metadatas"][0][i] if results["metadatas"] else {}),
            })
        return out

    def _bm25_search(self, query: str, top_k: int = 20) -> list[dict]:
        """Search using BM25 keyword matching."""
        if self._bm25_dirty:
            self._rebuild_bm25()
        if self._bm25 is None:
            return []

        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)

        # Get top-k indices by score.
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        all_docs = self._collection.get(include=["documents", "metadatas"])
        docs = all_docs["documents"] or []
        metas = all_docs["metadatas"] or []

        out = []
        for idx, score in indexed:
            if score <= 0:
                continue
            pid = self._bm25_ids[idx]
            meta = metas[idx] if idx < len(metas) else {}
            out.append({
                "id": pid,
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
        """Reciprocal Rank Fusion of two ranked lists."""
        scores: dict[str, float] = {}
        docs: dict[str, dict] = {}

        for rank, item in enumerate(vector_results):
            pid = item["id"]
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
            docs[pid] = item

        for rank, item in enumerate(bm25_results):
            pid = item["id"]
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
            if pid not in docs:
                docs[pid] = item

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {**docs[pid], "rrf_score": score}
            for pid, score in ranked
        ]

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        """Remove all documents from the index."""
        self._chroma_client.delete_collection("passages")
        self._collection = self._chroma_client.get_or_create_collection(
            name="passages",
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25 = None
        self._bm25_ids = []
        self._bm25_dirty = True
