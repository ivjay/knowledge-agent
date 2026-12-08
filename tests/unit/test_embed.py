"""The onnxruntime all-MiniLM-L6-v2 encoder (qa_agent.evidence.embed).

Offline: the model files come from chromadb's cache (~/.cache/chroma, or
QA_EMBED_CACHE_DIR), already present on a machine that ran the suite once.
The parity tests compare against vectors sentence-transformers produced:
a stored fixture (always) and, when the package is importable, a live
comparison on 20 texts.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from qa_agent.evidence import embed

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "embed_reference.json"
MIN_COSINE = 0.9999

PARITY_TEXTS = [
    "How does backpropagation train a neural network?",
    "What is the mechanism of action of metformin?",
    "Does vitamin D supplementation reduce fracture risk in older adults?",
    "Transformers replace recurrence with self-attention over all positions.",
    "The Krebs cycle oxidises acetyl-CoA to carbon dioxide.",
    "CRISPR",
    "a",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "Randomised controlled trials are the gold standard for causal inference in medicine.",
    "BM25 ranks documents by term frequency and inverse document frequency.",
    "Quantum entanglement links the states of two particles regardless of distance.",
    "What causes the seasons on Earth?",
    "Insulin resistance precedes type 2 diabetes by years.",
    "Graph neural networks pass messages along edges between nodes.",
    "The Higgs boson was observed at the LHC in 2012.",
    "Café au lait spots — naïve résumé, coöperate; emoji-free unicode.",
    "Reinforcement learning from human feedback fine-tunes language models.",
    "Mitochondria are the site of oxidative phosphorylation.",
    " ".join(["Long passages are truncated at 256 word pieces like sentence-transformers does."] * 30),
    "What is the difference between precision and recall?",
]


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.fixture(scope="module")
def encoder() -> embed.OnnxMiniLM:
    return embed.get_encoder()


# --- the .encode() contract --------------------------------------------------------


def test_single_string_gives_one_unit_vector(encoder):
    vec = encoder.encode("gradient descent")
    assert isinstance(vec, np.ndarray) and vec.shape == (embed.DIM,) and vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    assert isinstance(vec.tolist(), list)


def test_list_gives_a_matrix_in_input_order(encoder):
    texts = ["short", "a much longer sentence about protein folding and enzymes", "mid length text"]
    batch = encoder.encode(texts)
    assert batch.shape == (3, embed.DIM)
    for i, text in enumerate(texts):
        assert _cos(batch[i], encoder.encode(text)) > 0.999999
    assert np.allclose(encoder.encode(tuple(texts)), batch, atol=1e-6)


def test_batch_size_does_not_change_the_vectors(encoder):
    texts = PARITY_TEXTS[:7]
    assert np.allclose(encoder.encode(texts, batch_size=2), encoder.encode(texts, batch_size=32), atol=1e-5)


def test_sentence_transformers_keywords_are_accepted(encoder):
    texts = ["one", "two"]
    a = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    b = encoder.encode(texts, convert_to_numpy=False)
    assert isinstance(b, list) and len(b) == 2 and np.allclose(a, np.stack(b))


def test_empty_list_gives_an_empty_matrix(encoder):
    assert encoder.encode([]).shape == (0, embed.DIM)


def test_long_text_is_truncated_at_256_word_pieces(encoder):
    base = " ".join(["the cell membrane regulates transport"] * 80)
    assert _cos(encoder.encode(base), encoder.encode(base + " completely different tail words")) > 0.999999


def test_the_encoder_is_one_lazy_singleton_across_threads(monkeypatch):
    built: list[int] = []

    class Slow:
        def __init__(self):
            built.append(1)

    monkeypatch.setattr(embed, "_encoder", None)
    monkeypatch.setattr(embed, "OnnxMiniLM", Slow)
    got: list = []
    threads = [threading.Thread(target=lambda: got.append(embed.get_encoder())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1 and len({id(g) for g in got}) == 1


def test_threads_are_capped_at_two(monkeypatch):
    monkeypatch.setattr(embed.os, "cpu_count", lambda: 16)
    assert embed.default_threads() == 2
    monkeypatch.setattr(embed.os, "cpu_count", lambda: None)
    assert embed.default_threads() == 1


def test_encoder_runs_with_the_capped_thread_count(encoder):
    assert 1 <= encoder.threads <= 2


# --- model files -------------------------------------------------------------------


def test_cache_dir_is_chromas_unless_overridden(monkeypatch, tmp_path):
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    monkeypatch.delenv(embed.CACHE_ENV, raising=False)
    assert embed.cache_dir() == Path(ONNXMiniLM_L6_V2.DOWNLOAD_PATH)
    monkeypatch.setenv(embed.CACHE_ENV, str(tmp_path))
    assert embed.cache_dir() == tmp_path
    assert embed.model_folder() == tmp_path / "onnx"


def test_present_model_files_are_used_without_a_download(monkeypatch, tmp_path):
    folder = tmp_path / "onnx"
    folder.mkdir()
    for name in ("model.onnx", "tokenizer.json"):
        (folder / name).write_bytes(b"x")

    def no_download(*a, **k):
        raise AssertionError("must not download")

    monkeypatch.setattr(embed, "_chroma_onnx", lambda: type("C", (), {
        "EXTRACTED_FOLDER_NAME": "onnx", "DOWNLOAD_PATH": tmp_path, "__init__": no_download}))
    assert embed.ensure_model(tmp_path) == folder


def test_missing_files_use_chromas_verified_download_into_the_cache_dir(monkeypatch, tmp_path):
    calls: list[Path] = []

    class FakeChroma:
        EXTRACTED_FOLDER_NAME = "onnx"
        DOWNLOAD_PATH = Path("/nowhere")

        def __init__(self, preferred_providers=None):
            self.providers = preferred_providers

        def _download_model_if_not_exists(self):
            calls.append(Path(self.DOWNLOAD_PATH))
            out = Path(self.DOWNLOAD_PATH) / "onnx"
            out.mkdir(parents=True)
            for name in ("model.onnx", "tokenizer.json"):
                (out / name).write_bytes(b"x")

    monkeypatch.setattr(embed, "_chroma_onnx", lambda: FakeChroma)
    assert embed.ensure_model(tmp_path / "cache") == tmp_path / "cache" / "onnx"
    assert calls == [tmp_path / "cache"]
    assert FakeChroma.DOWNLOAD_PATH == Path("/nowhere")  # the class default is untouched


def test_a_download_that_leaves_files_missing_raises(monkeypatch, tmp_path):
    class Empty:
        EXTRACTED_FOLDER_NAME = "onnx"
        DOWNLOAD_PATH = tmp_path

        def __init__(self, preferred_providers=None):
            pass

        def _download_model_if_not_exists(self):
            pass

    monkeypatch.setattr(embed, "_chroma_onnx", lambda: Empty)
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        embed.ensure_model(tmp_path)


def test_describe_names_the_backend(encoder):
    info = embed.describe()
    assert info["backend"] == "onnxruntime" and info["model"] == "all-MiniLM-L6-v2"
    assert info["loaded"] is True and info["threads"] == encoder.threads


# --- parity with sentence-transformers --------------------------------------------


def test_matches_the_stored_sentence_transformers_vectors(encoder):
    ref = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = np.asarray(ref["vectors"], dtype=np.float32)
    assert expected.shape == (5, embed.DIM)
    assert max(ref["token_counts"]) > embed.MAX_TOKENS  # truncation is covered
    got = encoder.encode(ref["texts"])
    cos = _cos(got, expected)
    assert cos.min() >= MIN_COSINE, cos
    single = np.stack([encoder.encode(t) for t in ref["texts"]])
    assert _cos(single, expected).min() >= MIN_COSINE


@pytest.mark.skipif(importlib.util.find_spec("sentence_transformers") is None,
                    reason="sentence-transformers is not installed (it is no longer an app dependency)")
def test_matches_sentence_transformers_live(encoder, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    try:
        reference = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as exc:  # noqa: BLE001 - not in the local cache
        pytest.skip(f"sentence-transformers model not cached: {type(exc).__name__}")
    cos = _cos(encoder.encode(PARITY_TEXTS), np.asarray(reference.encode(PARITY_TEXTS)))
    assert cos.min() >= MIN_COSINE, cos


# --- memory, repair and failure cool-down ------------------------------------------


def test_each_run_asks_the_cpu_arena_to_shrink(encoder, monkeypatch):
    """The default CPU arena keeps its peak (about 500 MB per concurrent
    batch); asking it to shrink after each run keeps memory near idle."""
    seen: list = []
    real = encoder._session

    class Spy:
        def run(self, output_names, feed, run_options=None):
            seen.append(run_options)
            return real.run(output_names, feed, run_options)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(encoder, "_session", Spy())
    encoder.encode(["one text", "two texts"])
    assert seen and all(ro is not None for ro in seen)
    assert seen[0].get_run_config_entry("memory.enable_memory_arena_shrinkage") == "cpu:0"


def test_a_truncated_model_file_is_extracted_again(encoder, monkeypatch, tmp_path):
    """model.onnx is the archive's last member: an extraction cut short
    leaves both files present and the model unreadable. Loading it must
    re-extract once, not fail on every call until someone deletes it."""
    good = encoder.folder
    folder = tmp_path / "onnx"
    folder.mkdir()
    (folder / "tokenizer.json").write_bytes((good / "tokenizer.json").read_bytes())
    (folder / "model.onnx").write_bytes((good / "model.onnx").read_bytes()[: 1_000_000])
    downloads: list[int] = []

    class Chroma:
        EXTRACTED_FOLDER_NAME = "onnx"
        DOWNLOAD_PATH = tmp_path

        def __init__(self, preferred_providers=None):
            pass

        def _download_model_if_not_exists(self):
            downloads.append(1)
            out = Path(self.DOWNLOAD_PATH) / "onnx"
            assert not (out / "model.onnx").exists()  # the broken folder was cleared first
            out.mkdir(parents=True, exist_ok=True)
            for name in ("model.onnx", "tokenizer.json"):
                (out / name).write_bytes((good / name).read_bytes())

    monkeypatch.setattr(embed, "_chroma_onnx", lambda: Chroma)
    monkeypatch.setenv(embed.CACHE_ENV, str(tmp_path))
    repaired = embed.OnnxMiniLM()
    assert downloads == [1]
    assert repaired.encode("CRISPR").shape == (embed.DIM,)


def test_an_explicit_model_folder_is_never_deleted(encoder, tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "tokenizer.json").write_bytes((encoder.folder / "tokenizer.json").read_bytes())
    (folder / "model.onnx").write_bytes(b"not a model")
    with pytest.raises(Exception):
        embed.OnnxMiniLM(folder)
    assert (folder / "model.onnx").read_bytes() == b"not a model"


def test_a_failed_model_load_is_not_retried_during_the_cool_down(monkeypatch):
    attempts: list[int] = []
    now = [1000.0]

    class Broken:
        def __init__(self):
            attempts.append(1)
            raise OSError("ConnectError: model host unreachable")

    monkeypatch.setattr(embed, "_encoder", None)
    monkeypatch.setattr(embed, "_failure", None)
    monkeypatch.setattr(embed, "OnnxMiniLM", Broken)
    monkeypatch.setattr(embed, "_clock", lambda: now[0])
    with pytest.raises(OSError):
        embed.get_encoder()
    for _ in range(3):
        with pytest.raises(RuntimeError, match="unavailable"):
            embed.get_encoder()
    assert attempts == [1]
    now[0] += embed.FAILURE_COOLDOWN_S + 1
    with pytest.raises(OSError):
        embed.get_encoder()
    assert attempts == [1, 1]
    assert embed.loaded() is False
