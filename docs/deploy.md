# Deploy to Hugging Face Spaces

The console (`src/qa_agent/console/app.py`) runs as a Docker Space on the CPU
Basic hardware. The repository is the Space: `README.md` carries the Space
settings (YAML block: `sdk: docker`, `app_port: 7860`) and the `Dockerfile`
builds the image. A Space's disk is wiped on every restart, so `data/` (the
SQLite database, the Chroma index, the Claude spend ledger, the visitor quota
database and the OpenAlex budget) lives in a private dataset repo and is
copied in and out by `scripts/hf_data_sync.py`.

Docs read for this setup (Dec 8, 2026): Hub "Docker Spaces", "Spaces
Configuration Reference", "Spaces Overview", huggingface_hub 2.x upload and
download guides, uv's Docker and PyTorch guides.

## Before you start: plan and cost

- **Docker Spaces need a paid Hugging Face plan.** The Spaces Overview page
  (Dec 2026) says Gradio and Docker Spaces "require a paid plan to create:
  PRO for personal accounts". The CPU Basic hardware itself has no hourly
  cost. This conflicts with the free-services-only rule, so it is an owner
  decision: take PRO, or host elsewhere.
- On free hardware the Space sleeps when nobody uses it. Waking it is a
  restart: data is pulled again from the dataset.
- CPU Basic: 2 vCPU, 16 GB RAM, 50 GB disk that does not persist.

## How it works

| Step | What runs | What it does |
| --- | --- | --- |
| Build | `Dockerfile` | python:3.13-slim, uv 0.13.9, `uv sync --frozen --no-dev` (CPU-only torch on Linux), all-MiniLM-L6-v2 baked into the image cache, runs as user 1000 |
| Start | `scripts/space_start.py` | `hf_data_sync` pull, then `streamlit run` on port 7860 (headless, toolbar minimal) |
| Running | `console/data_sync.py` | one background thread per process: every 30 min (`HF_DATA_PUSH_MINUTES`, minimum 5) it pushes `data/` when the files changed |
| Stop | `scripts/space_start.py` | on SIGTERM it stops Streamlit, then pushes once more if anything changed |

Pull and push in detail (`src/qa_agent/hf_sync.py`):

- **Pull** downloads the dataset into a temp folder and restores only what
  is missing locally (`--force` overwrites; a replaced index is moved to
  `data/backups/`). A missing or empty dataset counts as a first boot. A
  failed pull (network, a bad archive) never stops the app, but it blocks
  every later push from that container, so an empty `data/` can never
  overwrite the good copy. `push --force` lifts the block.
- **Push** snapshots into a temp folder and uploads it with `upload_folder`
  (it never deletes remote files): `qa_agent.db` and `visitor_quota.db`
  through the sqlite3 backup API (consistent, WAL rows included),
  `chroma.tar.gz` written while holding the evidence index lock
  (`data/chroma.lock`), and copies of `anthropic_spend.json` and
  `openalex_budget.json`. Every push is a commit, so the dataset history is
  your backup history.
- The background pusher and the shutdown push run only on a Space (the
  runtime sets `SPACE_ID`) with `HF_DATA_REPO` and `HF_TOKEN` set. Running
  the console on your laptop never pushes.

## Owner steps

### 1. Account and token

1. Create a Hugging Face account (and take PRO, see above).
2. Create a **write** token at https://huggingface.co/settings/tokens and
   put it in `.env` as `HF_TOKEN=...`. Never commit it; `.env` is excluded
   from git, the Docker image and the Space upload.

### 2. Choose the names

Add to `.env` (`owner` is your HF user name):

```
HF_SPACE=owner/qa-agent
HF_DATA_REPO=owner/qa-agent-data
```

### 3. Check what will be uploaded

```
uv run python scripts/deploy_hf.py --dry-run
```

It lists every file (about 200 files, 4 MB). No `.env`, `data/`, `.claude/`,
`.agents/`, `.venv/`, caches, databases or replay cassettes may appear.

### 4. Create the Space and the private dataset (no upload yet)

```
uv run python scripts/deploy_hf.py --create --no-upload
```

This makes the Space (Docker SDK, public; add `--private-space` for a
private one) and the dataset (always private). Both calls are no-ops if the
repos exist.

### 5. First data push, from this machine

```
uv run python scripts/hf_data_sync.py push
```

It is safe while the local console runs (backup API and index lock). Do it
**before** the first upload: a Space that boots on an empty dataset starts
with an empty `data/`.

### 6. Space secrets

In the Space, open Settings > Variables and secrets and add each as a
**secret**:

| Secret | Value |
| --- | --- |
| `ANTHROPIC_API_KEY` | Claude key |
| `ANTHROPIC_DAILY_BUDGET_USD` | `3` |
| `GOOGLE_AI_KEY` | Gemini key (draft fallback) |
| `GROQ_API_KEY` | Groq key (verify fallback) |
| `LANGFUSE_PUBLIC_KEY` | Langfuse |
| `LANGFUSE_SECRET_KEY` | Langfuse |
| `LANGFUSE_HOST` | `https://hipaa.cloud.langfuse.com` |
| `CROSSREF_MAILTO` | your contact address for Crossref |
| `OPENALEX_API_KEY` | OpenAlex key |
| `CLAUDE_ACCESS_PASSWORD` | password that unlocks Claude for a visitor's session |
| `QA_OWNER_PASSWORD` | password that unlocks owner mode |
| `HF_TOKEN` | token that can write `HF_DATA_REPO` (see below) |
| `HF_DATA_REPO` | `owner/qa-agent-data` |

- **Never set `QA_CONSOLE_OWNER`** on the Space: it would open every owner
  page to every visitor. Owners unlock with `QA_OWNER_PASSWORD` instead.
- For the Space's `HF_TOKEN`, prefer a **fine-grained** token with write
  access to the data dataset only, not your personal write token.
- Optional, if you use them locally: `SEMANTIC_SCHOLAR_API_KEY`,
  `CORE_API_KEY`, `VISITOR_HOURLY_RUNS`, `PUBLIC_DAILY_RUNS`,
  `HF_DATA_PUSH_MINUTES`.
- Do not create secrets named `SPACE_ID`, `SPACE_HOST` or other names the
  platform sets; the Space refuses to start.

### 7. Upload the code

```
uv run python scripts/deploy_hf.py
```

The Space rebuilds (the first build takes several minutes: torch CPU and
the embedding model). In the Space logs, look for `Data pull: restored`,
then open the App tab. Run the same command after every change.

When Langfuse is configured, the Space serves prompts from Langfuse, not
from the code. After a change that bumps a prompt version (the plan prompt
v4 added the safety check), upload the new text too:

```
uv run python scripts/sync_prompts.py --names plan
```

A Langfuse plan prompt without the "safety" field is never served (the
local text is used and the logs give the sync command), but sync anyway so
Langfuse shows what runs.

### 8. Set an Anthropic Console spend limit

The app's $3/day cap is enforced from the spend ledger in `data/`, which
reaches the dataset at most every 30 minutes. A restart can lose up to 30
minutes of recorded spend, so the in-app cap can be exceeded slightly. Set a
hard monthly limit in the Anthropic Console (Settings > Limits), for example
$100 (31 days x $3 plus a margin), and an email alert at a lower amount.

## After go-live

- The Space's copy of `data/` is now the master. Do not run
  `hf_data_sync.py push` from this machine again unless you mean to replace
  the hosted data (last writer wins).
- To bring the hosted data to this machine: stop the local console, then
  `uv run python scripts/hf_data_sync.py pull --force` (the old local index
  is moved to `data/backups/`).
- To roll back the hosted data: revert the dataset to an earlier commit on
  the Hub, then restart the Space (Settings > Factory reboot).
- If the Space logs say a pull failed, pushes are off for that container.
  Restart the Space; if the dataset really is the stale side, run
  `push --force` from a machine that has the good copy.

## Local container check

```
docker build . -t qa-agent-space
docker run --rm -p 7860:7860 qa-agent-space
curl http://localhost:7860/_stcore/health   # -> ok
```

Without secrets it starts in public mode with no model keys and no data
sync.
