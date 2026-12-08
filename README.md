---
title: QA Agent
emoji: 🔎
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Answers that cite stored passages and check every claim
---

# QA Agent

A question-answering agent that cites stored passages, verifies every claim,
checks the whole answer, and gives only answers that pass. A human marks each
answer correct, partly correct or wrong.

Pipeline: answer cache -> plan -> retrieve -> draft -> verify -> final_check ->
answer -> (human answer review).

- **Sources:** OpenAlex, Semantic Scholar, Europe PMC, CORE and arXiv for
  papers, Wikipedia for background, Crossref for DOI checks.
- **Models:** Claude (with a daily spend cap) for owners and visitors who have
  the Claude password; free models for everyone else.
- **Retrieval:** Chroma + BM25 over all-MiniLM-L6-v2 embeddings (ONNX, no
  torch).
- **Console:** a Streamlit app (`src/qa_agent/console/app.py`). Public
  visitors see the Ask and FAQ pages only.

## Run locally

```
uv sync --extra dev
uv run python -m qa_agent.check_env
uv run streamlit run src/qa_agent/console/app.py
uv run pytest
```

Keys are read from `.env` (see `.env.example`); never commit them.

## Hosting

The public app runs on Streamlit Community Cloud (main file
`src/qa_agent/console/app.py`, dependencies from `uv.lock`), with `data/`
kept in a private Hugging Face dataset. The YAML block above and the
`Dockerfile` keep a Hugging Face Docker Space working as an alternative.
Steps, secrets and how `data/` survives restarts: [docs/deploy.md](docs/deploy.md).
The build plan is in [docs/plan.md](docs/plan.md).
