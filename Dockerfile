# Hugging Face Space (Docker SDK, CPU Basic) for the QA Agent console.
# Build locally: docker build . -t qa-agent-space
# Run locally:   docker run -p 7860:7860 qa-agent-space   (no secrets: free models off, public mode)
# With .env:     docker compose up --build -d   (compose.yaml; docs/deploy.md)
# Deploy:        docs/deploy.md
FROM python:3.13-slim

# uv from its official image, pinned (the version used to write uv.lock).
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# Spaces run the container as user 1000: create it before any COPY or download.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=0 \
    TOKENIZERS_PARALLELISM=false \
    ANONYMIZED_TELEMETRY=False
WORKDIR $HOME/app

# Dependencies first (cached while only the code changes). No torch:
# embeddings run on onnxruntime (qa_agent.evidence.embed). The dev extra
# (pytest, deepeval) is never installed.
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# The embedding model (all-MiniLM-L6-v2, ONNX) baked into ~/.cache/chroma,
# the folder qa_agent.evidence.embed reads: chromadb downloads it, checks its
# sha256 and extracts it; the tarball is then dropped (only the extracted
# files are read).
RUN python -c "from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2 as M; M(preferred_providers=['CPUExecutionProvider'])._download_model_if_not_exists()" \
    && rm -f /home/user/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx.tar.gz

COPY --chown=user . .
RUN uv sync --frozen --no-dev && mkdir -p data

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=4)" || exit 1

# Pull data/ from HF_DATA_REPO, run Streamlit on 7860, push on shutdown.
CMD ["python", "scripts/space_start.py"]
