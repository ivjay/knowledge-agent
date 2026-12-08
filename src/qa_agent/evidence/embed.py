"""all-MiniLM-L6-v2 sentence embeddings on onnxruntime + tokenizers (no torch).

The evidence index, the answer cache and the console's warm-up thread embed
text through ``get_encoder().encode(...)``, the same call they made on a
sentence-transformers model:

- ``encode(str)`` -> a float32 array of shape (384,);
- ``encode(list or tuple of str)`` -> shape (n, 384) (``(0, 384)`` for none);
- ``batch_size`` (default 32), ``show_progress_bar``, ``convert_to_numpy``
  and ``normalize_embeddings`` are accepted; vectors are always unit length,
  as the model's own pipeline (Transformer -> mean Pooling -> Normalize)
  makes them, and ``convert_to_numpy=False`` gives a list of 1-D arrays.

The pipeline matches sentence-transformers: truncate at 256 word pieces
([CLS] and [SEP] included), pad to the longest text in each batch, mean-pool
the last hidden state with the attention mask, L2-normalise. Measured against
sentence-transformers on every stored vector (9,707 passages, Dec 2026): min
cosine 0.99999988, so vectors from either backend are interchangeable and
the existing index needs no re-embedding (tests/unit/test_embed.py keeps a
reference fixture).

Model files: chromadb's own all-MiniLM-L6-v2 ONNX export, downloaded and
sha256-checked by chromadb (ONNXMiniLM_L6_V2._download_model_if_not_exists)
into ~/.cache/chroma/onnx_models/all-MiniLM-L6-v2 (QA_EMBED_CACHE_DIR
overrides the folder). Nothing is downloaded when the files are present.
model.onnx is the archive's last member, so an extraction cut short leaves
a truncated model next to a whole tokenizer: when the default folder will
not load, it is deleted and extracted again once (from chromadb's
sha256-checked archive, downloaded again when that is bad too).

Failures: when the model cannot be built (the download host unreachable),
get_encoder re-raises at once for FAILURE_COOLDOWN_S (5 minutes) instead
of trying the download again on every embedding call.

Memory: each run asks onnxruntime's CPU arena to shrink back
(memory.enable_memory_arena_shrinkage), so concurrent batches do not leave
their peak (about 500 MB each) allocated.

Threads: onnxruntime uses min(2, CPU count) intra-op threads (the hosted
app gets at most 2 cores). One encoder per process (get_encoder, a
thread-safe lazy singleton); InferenceSession.run and Tokenizer.encode_batch
are safe to call from several threads.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
DIM = 384
MAX_TOKENS = 256
DEFAULT_BATCH_SIZE = 32
CACHE_ENV = "QA_EMBED_CACHE_DIR"
BACKEND = "onnxruntime"
_MODEL_FILES = ("model.onnx", "tokenizer.json")
# How long a failed model load is re-raised before the next attempt.
FAILURE_COOLDOWN_S = 300.0
ARENA_SHRINK = ("memory.enable_memory_arena_shrinkage", "cpu:0")

_lock = threading.Lock()
_encoder: "OnnxMiniLM | None" = None
_failure: "tuple[float, BaseException] | None" = None
_clock = time.monotonic


def _chroma_onnx() -> Any:
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    return ONNXMiniLM_L6_V2


def cache_dir() -> Path:
    """QA_EMBED_CACHE_DIR, else chromadb's download folder for the model
    (the folder that holds onnx.tar.gz and the extracted onnx/)."""
    raw = (os.getenv(CACHE_ENV) or "").strip()
    return Path(raw).expanduser() if raw else Path(_chroma_onnx().DOWNLOAD_PATH)


def model_folder(base: Path | None = None) -> Path:
    """The extracted model folder (model.onnx, tokenizer.json, ...)."""
    cls = _chroma_onnx()
    return Path(base or cache_dir()) / cls.EXTRACTED_FOLDER_NAME


def ensure_model(base: Path | None = None, *, repair: bool = False) -> Path:
    """The model folder, downloaded first when a file is missing. The
    download, its sha256 check and the extraction are chromadb's own.
    ``repair`` deletes the extracted folder first (a model that will not
    load), so chromadb extracts it again."""
    base = Path(base or cache_dir())
    folder = model_folder(base)
    if repair:
        shutil.rmtree(folder, ignore_errors=True)
    elif all((folder / name).is_file() for name in _MODEL_FILES):
        return folder
    downloader = _chroma_onnx()(preferred_providers=["CPUExecutionProvider"])
    downloader.DOWNLOAD_PATH = base  # an instance attribute: only this download moves
    downloader._download_model_if_not_exists()
    missing = [name for name in _MODEL_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Embedding model files missing after download: {', '.join(missing)}")
    return folder


def default_threads() -> int:
    """min(2, CPU count), at least 1."""
    return max(1, min(2, os.cpu_count() or 1))


class OnnxMiniLM:
    """all-MiniLM-L6-v2 on onnxruntime; ``encode`` mirrors SentenceTransformer.encode."""

    backend = BACKEND
    model_name = MODEL_NAME
    max_seq_length = MAX_TOKENS

    def __init__(self, folder: Path | None = None, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.threads = threads or default_threads()
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3

        def load(where: Path) -> None:
            tokenizer = Tokenizer.from_file(str(where / "tokenizer.json"))
            tokenizer.enable_truncation(max_length=MAX_TOKENS)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")  # to the longest in the batch
            self._tokenizer = tokenizer
            self._session = ort.InferenceSession(str(where / "model.onnx"), options,
                                                 providers=["CPUExecutionProvider"])

        if folder is not None:  # the caller's folder: never deleted
            folder = Path(folder)
            load(folder)
        else:
            folder = ensure_model()
            try:
                load(folder)
            except Exception:  # noqa: BLE001 - a cut-short extraction: extract again once
                folder = ensure_model(repair=True)
                load(folder)
        self.folder = folder
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._run_options = ort.RunOptions()
        self._run_options.add_run_config_entry(*ARENA_SHRINK)

    def __repr__(self) -> str:
        return f"OnnxMiniLM(threads={self.threads})"

    def _batch(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feed, self._run_options)[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, 1e-12, None)).astype(np.float32)

    def encode(
        self,
        sentences: str | Iterable[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        show_progress_bar: bool | None = None,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        **_ignored: Any,
    ) -> Any:
        """Unit-length embeddings: (384,) for one string, (n, 384) for a list.
        ``show_progress_bar`` and ``normalize_embeddings`` are accepted for
        callers written against sentence-transformers (the model normalises
        its output either way)."""
        single = isinstance(sentences, str)
        texts = [sentences] if single else [str(s) for s in sentences]
        size = max(1, int(batch_size or DEFAULT_BATCH_SIZE))
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        # Longest first, as sentence-transformers batches: less padding per batch.
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        for start in range(0, len(order), size):
            chunk = order[start:start + size]
            out[chunk] = self._batch([texts[i] for i in chunk])
        if single:
            return out[0]
        return out if convert_to_numpy else list(out)


def get_encoder() -> OnnxMiniLM:
    """The process's encoder, created (and the model fetched) on first use.
    After a failure, raises RuntimeError at once for FAILURE_COOLDOWN_S
    before building (and downloading) again."""
    global _encoder, _failure
    if _encoder is None:
        with _lock:
            if _encoder is None:
                if _failure is not None:
                    at, exc = _failure
                    left = at + FAILURE_COOLDOWN_S - _clock()
                    if left > 0:
                        raise RuntimeError(f"Embedding model unavailable ({type(exc).__name__}); "
                                           f"next try in {left:.0f} s") from exc
                try:
                    _encoder = OnnxMiniLM()
                except Exception as exc:
                    _failure = (_clock(), exc)
                    raise
                _failure = None
    return _encoder


def loaded() -> bool:
    """True once get_encoder() has built the encoder in this process."""
    return _encoder is not None


def describe() -> dict:
    """What embeds text in this process (for the owner's diagnostics)."""
    enc = _encoder
    return {
        "backend": BACKEND,
        "model": MODEL_NAME,
        "loaded": enc is not None,
        "threads": enc.threads if enc is not None else default_threads(),
        "cache_dir": str(cache_dir()),
    }
