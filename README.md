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

A question-answering agent for research questions. It answers only from
passages it has retrieved and stored, cites each one, checks every claim
against its passage, and then checks the whole answer. An answer that fails
is not shown: the agent says it cannot answer instead. A human then marks each
answer correct, partly correct or wrong.

## How a question is answered

```
guardrails -> answer cache -> plan -> retrieve -> draft -> verify -> final check -> answer -> human review
```

| Step | What it does |
|---|---|
| Guardrails | No model. Refuses crisis, over-long and non-English questions at no cost, and redacts emails, phone numbers and ID numbers before any model, trace or cache sees them. |
| Answer cache | An exact repeat of an earlier question is served at no cost. A near match is only offered. |
| Plan | Turns the question into search terms and refuses harmful requests. |
| Retrieve | Searches all sources at once under one deadline, stores the passages and ranks them (Chroma + BM25). |
| Draft | Writes an answer from the ranked passages, with a citation on each claim. |
| Verify | Checks each claim against its passage. Unsupported sentences are removed; the answer is rewritten once only if too little remains. |
| Final check | Judges the whole answer for contradictions, citations, completeness and relevance. A failed check means no answer. |

Text retrieved from sources is treated as data. Instructions inside it are
never followed.

## Sources

| Source | Used for |
|---|---|
| OpenAlex | Main paper search |
| Semantic Scholar | Abstracts and citations |
| Europe PMC | Biomedical literature |
| CORE | Open-access full text |
| arXiv | Preprints |
| Wikipedia | Definitions and background |
| Crossref | DOI checks (a tool on the scholar server; not yet part of the pipeline) |

## Models

- **Writer:** Claude Opus 5.5 drafts answers.
- **Checker:** Claude Haiku 5.5 runs the plan, claim checks and final check.
- **Spend:** both share a daily cap (`ANTHROPIC_DAILY_BUDGET_USD`, $3 by
  default); a question costs about $0.06.
- **Fallbacks:** Gemini, then Groq, then OpenRouter free models.
- **Public visitors** get the free models only, within hourly and daily run
  limits. Claude is used only after the Claude password is entered in the
  sidebar.

## Console

A Streamlit app (`src/qa_agent/console/app.py`). Visitors see **Ask** and
**FAQ**. The owner also sees:

- **Answer review:** the review queue and a monitor page (alerts, budget,
  source health, kill switch).
- **Run stages:** one run step by step, the retrieved passages, and the
  versioned prompts.
- **Evaluation:** gate metrics per question and run, the question set, and
  failure analysis.
- **Learning:** a topic explained at your level with quizzes, and study
  guidance.
- **Sources and tests:** the standing library and a test runner.

## Run locally

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra dev --inexact
cp .env.example .env          # then add your keys
uv run python -m qa_agent.check_env
uv run streamlit run src/qa_agent/console/app.py
```

Keys are read from `.env`; never commit them. With no keys set, the tests
and the red-team run still work, because they use recorded responses and mock
models.

## Tests and evals

```
uv run pytest                          # offline; replays recorded responses
uvx ruff check src scripts evals tests
uv run python evals/run_eval.py        # gate metrics on the question set
uv run python evals/redteam.py         # prompt-injection cases, mock models, $0
```

GitHub Actions runs the lint and the offline test suite on every push.

## Hosting

The public app runs on Streamlit Community Cloud (main file
`src/qa_agent/console/app.py`, dependencies from `uv.lock`), with `data/`
kept in a private Hugging Face dataset. The YAML block at the top of this
file and the `Dockerfile` keep a Hugging Face Docker Space working as an
alternative. Steps, secrets and how `data/` survives restarts:
[docs/deploy.md](docs/deploy.md).

## More

- [docs/plan.md](docs/plan.md): the build plan and milestones.
- [docs/deploy.md](docs/deploy.md): hosting steps.
