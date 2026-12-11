# Deploy

The console (`src/qa_agent/console/app.py`) is hosted for free on
**Streamlit Community Cloud** (SCC). The app's disk there is wiped on every
reboot, redeploy and wake-up, so `data/` (the SQLite database, the Chroma
index, the visitor quota database and the spend and usage ledgers) lives in a
**private Hugging Face dataset** and is copied in and out by the app itself.

A Hugging Face Docker Space is kept working as an alternative (it needs a paid
HF plan; see the last section).

Docs read for this setup (Dec 8, 2026): Streamlit Community Cloud "App
dependencies", "Deploy your app", "Secrets management", "File organization",
"Manage your app", "Share your app", "Upgrade Python"; `st.context`;
multithreading; huggingface_hub upload and download guides.

## How it works on Streamlit Community Cloud

| What | Where | Notes |
| --- | --- | --- |
| Install | `uv.lock` at the repo root | SCC runs `uv sync` on it. The `dev` extra (pytest, deepeval) is an optional extra, so it is never installed. No torch: embeddings run on onnxruntime. |
| Config | `.streamlit/config.toml` | Theme, headless, toolbar `minimal` (visitors never see Rerun or Clear cache). SCC sets the port itself. |
| Secrets | the app's Secrets box | Root-level strings, exported as environment variables at start. Written for you by `scripts/scc_secrets.py`. |
| Start-up pull | `app.py` -> `console/data_sync.pull_hosted_data` | Once per process, before anything opens `data/`. SCC runs no start script, so the app does it. |
| Pushes | `console/data_sync.py` -> `hf_sync.BackgroundPusher` | About 30 s after a run finishes or a review is saved (at most 2 min later, at least 2 min apart), and every `HF_DATA_PUSH_MINUTES` (5 on SCC) when `data/` changed. |
| Embedding model | `evidence/embed.py` | all-MiniLM-L6-v2 as ONNX, downloaded and sha256-checked by chromadb (~80 MB) on the first start of each container, in the warm-up thread. |

The data sync only runs when the app is **hosted**: `HF_DATA_REPO` and
`HF_TOKEN` are set **and** either `HF_DATA_PUSH=1` (SCC secrets) or
`SPACE_ID` (set by a HF Space). A laptop has neither, so running the console
locally never pulls over your local data and never pushes. Never put
`HF_DATA_PUSH=1` in your local `.env`.

What is synced (`src/qa_agent/hf_sync.py`):

| File | Why |
| --- | --- |
| `qa_agent.db` | runs, answers, reviews, answer cache |
| `visitor_quota.db` | visitor and daily limits and unlock lockouts survive a restart |
| `chroma.tar.gz` | the evidence index (written under the index lock) |
| `anthropic_spend.json` | the $3/day Claude cap survives a restart |
| `openalex_budget.json`, `openrouter_usage.json` | the free daily budgets survive a restart |

Not synced: `data/search_cache.db` (a 7-day cache that changes on every live
run and refills itself; syncing it would re-upload it after every question).

Safety: a pull that fails (network, a bad archive) never stops the app, but
it blocks every push from that container, so an empty `data/` can never
overwrite the good copy. Pushes upload with `upload_folder` and never delete
remote files; every push is a dataset commit, so the dataset history is your
backup history.

Limits to know (SCC docs, "may change without notice"): 690 MB to 2.7 GB of
memory (the app uses about 0.5 GB with ONNX), up to 2 CPU cores, the app
sleeps after 12 hours without visitors (any visitor can wake it; waking is a
fresh container: data is pulled again). Every `git push` to the deployed
branch redeploys the app. A restart can lose what changed since the last push
(normally under 2 minutes of activity).

## Owner steps (Streamlit Community Cloud)

### 1. Put the code on GitHub

The repo is `ivjay/knowledge-agent` (private is fine), branch `qa-agent-v2`.
Commit and push, including `uv.lock`, `pyproject.toml` and
`.streamlit/config.toml`. `.env`, `data/` and `.streamlit/secrets*.toml` are
gitignored; check `git status` shows none of them.

### 2. Create the private data dataset on Hugging Face

1. Create a Hugging Face account (free).
2. Pick a dataset name, for example `your-hf-name/qa-agent-data`, and add it
   to `.env` as `HF_DATA_REPO=your-hf-name/qa-agent-data`.
3. Create a token at https://huggingface.co/settings/tokens. For creating the
   dataset and the first push from this machine a **write** token is
   simplest; put it in `.env` as `HF_TOKEN=...`.
4. Create the dataset (private; a no-op if it exists) and seed it with this
   machine's data:

   ```
   uv run python scripts/hf_data_sync.py create
   uv run python scripts/hf_data_sync.py push
   ```

   The push is safe while the local console runs (sqlite backup API and the
   index lock). Do it before the first deploy: an app that boots on an empty
   dataset starts with an empty `data/`.
5. For the hosted app, prefer a **fine-grained** token with write access to
   this one dataset only. Put that one in `.env` as `HF_TOKEN` before step 4
   of the next section (it is what `scc_secrets.py` copies).

If a Hugging Face Space already pushes to this dataset, do not run both: the
last writer wins. Retire the Space or give each host its own dataset.

### 3. Passwords

Add both to `.env` (long, different from each other, not reused anywhere):

```
CLAUDE_ACCESS_PASSWORD=...   # unlocks Claude for one browser session
QA_OWNER_PASSWORD=...        # unlocks owner mode (every page)
```

### 4. Write the secrets block

```
uv run python scripts/scc_secrets.py
```

It reads `.env` and writes `.streamlit/secrets.scc.toml` (gitignored, kept
out of the Docker build). It prints key names only, never values, and warns
when `CLAUDE_ACCESS_PASSWORD`, `QA_OWNER_PASSWORD`, `HF_TOKEN` or
`HF_DATA_REPO` is blank. It:

- writes every key at root level as a quoted string;
- renames `Openrouter_API_KEY` to `OPENROUTER_API_KEY`;
- adds `HF_DATA_PUSH = "1"` and `HF_DATA_PUSH_MINUTES = "5"`;
- leaves out `QA_CONSOLE_OWNER` (it would open every owner page to every
  visitor), `QA_AGENT_MOCK_MODELS`, local file paths and test switches.

### 5. Deploy

1. Go to https://share.streamlit.io and sign in with GitHub. For a private
   repo, grant access to private repositories (the `repo` scope) when asked;
   you must be an admin of the repo.
2. Create app -> deploy from GitHub:
   - Repository: `ivjay/knowledge-agent`
   - Branch: `qa-agent-v2`
   - Main file path: `src/qa_agent/console/app.py`
   - App URL: optional custom subdomain
3. Advanced settings:
   - Python version: **3.13** (changing it later means delete and redeploy)
   - Secrets: paste the whole content of `.streamlit/secrets.scc.toml`
4. Deploy. Then delete `.streamlit/secrets.scc.toml` from this machine.
5. Read the build log: it should say it used `uv.lock` (uv sync) and must not
   download torch. The first page load shows "Restoring the saved data…"
   while the dataset downloads.

If the uv step fails (for example the Python version), the fallback is a
deploy branch without `uv.lock` and a root `requirements.txt` made with
`uv export --frozen --no-dev --no-hashes --no-emit-project` plus a last line
`-e .` (editable, so `data/` stays in the checkout).

### 6. Make the app public

An app from a private repo starts private (and a workspace may have only one
private app). In the app's Settings (or the Share button) -> Sharing, set who
can view it to everyone / public.

### 7. After the first boot: check, then set TRUSTED_PROXY_HOPS

1. Open the app, type `QA_OWNER_PASSWORD` into the sidebar box.
2. Monitor -> **Hosting diagnostics** (at the bottom):
   - Data sync: hosted, start-up pull `restored` (or `kept`), pushes not
     blocked, background pusher `running`.
   - Embeddings: `onnxruntime`.
   - Visitor address: the X-Forwarded-For entries, each shown only as its
     /16 network and private/public, and which one is the visitor key now.
3. Open the app from another network (a phone on mobile data) and look
   again: the entry that changed is the visitor. Set `TRUSTED_PROXY_HOPS` in
   the app's Secrets to that entry's "From the right" number.
   Until this is set correctly, visitors may share one hourly allowance
   (`VISITOR_HOURLY_RUNS`); `PUBLIC_DAILY_RUNS` still caps the free models.
4. **Reboot** the app (Manage app -> Reboot). Reboot after every secrets
   change: values the app already read keep their old value until then.

### 8. Set an Anthropic Console spend limit

The app's $3/day cap is enforced from the spend ledger in `data/`, which a
restart can roll back by the activity since the last push. Set a hard
monthly limit in the Anthropic Console (Settings > Limits), for example $100
(31 days x $3 plus a margin), and an email alert at a lower amount.

When Langfuse is configured, the app serves prompts from Langfuse, not from
the code. After a change that bumps a prompt version, upload the new text:

```
uv run python scripts/sync_prompts.py --names plan
```

Sync to `production` only after the hosted app runs the code that goes with
the new text (committed, pushed to `qa-agent-v2` and redeployed), never
before: the hosted app serves whatever `production` holds, with the code it
was deployed with. Before the deploy, upload the text under another label
and move `production` once the app is updated:

```
uv run python scripts/sync_prompts.py --names plan,draft --label staging
# after the redeploy:
uv run python scripts/sync_prompts.py --names plan,draft
```

(2026-12-09: the answer-first plan and draft texts reached `production`
while the hosted app still ran the previous commit, whose final check then
abstained on direct answers; `production` was moved back to the previous
texts and the new ones kept under `staging`.)

Langfuse numbers versions on its own (remote v4 of `qa-agent/draft` holds
local draft v5). Runs record the local version number of the text they
were served, and `--prompt-override` and the Prompt page's trial name local
versions.

## After go-live

- The dataset is now the master copy. Do not run `hf_data_sync.py push` from
  this machine again unless you mean to replace the hosted data.
- To bring the hosted data to this machine: stop the local console, then
  `uv run python scripts/hf_data_sync.py pull --force` (the old local index is
  moved to `data/backups/`).
- To roll back the hosted data: revert the dataset to an earlier commit on
  the Hub, then reboot the app.
- If Hosting diagnostics says pushes are blocked, it gives the reason:
  - a failed pull: reboot the app (a fresh disk pulls again);
  - an unverified pull (local files were kept that may be older than the
    dataset, for example after a failed pull): a plain pull never lifts this;
    run `hf_data_sync.py pull --force` to take the dataset's copy;
  - the dataset changed (another writer, such as an old container's final
    push during a redeploy, pushed after this copy was pulled): the push was
    refused instead of dropping those rows; reboot the app to pull the newer
    copy (activity since that pull on the blocked copy is not pushed).
  If the dataset really is the stale side, run
  `uv run python scripts/hf_data_sync.py push --force` from a machine that has
  the good copy (a forced push skips every check).
- Locally the toolbar is minimal too; run
  `uv run streamlit run src/qa_agent/console/app.py --client.toolbarMode=auto`
  to get Rerun and Clear cache back.

## Alternative: Hugging Face Docker Space

Docker Spaces need a paid Hugging Face plan (PRO for personal accounts, Dec
2026). CPU Basic: 2 vCPU, 16 GB RAM, a disk that does not persist; the Space
sleeps when unused and a wake-up is a restart. `README.md` carries the Space
settings (YAML block: `sdk: docker`, `app_port: 7860`) and the `Dockerfile`
builds the image.

| Step | What runs | What it does |
| --- | --- | --- |
| Build | `Dockerfile` | python:3.13-slim, uv 0.13.9, `uv sync --frozen --no-dev`, the all-MiniLM-L6-v2 ONNX model baked into `~/.cache/chroma` (no torch), runs as user 1000 |
| Start | `scripts/space_start.py` | `hf_data_sync` pull, sets `HF_DATA_PULLED=1` (so the app does not pull again), then `streamlit run` on port 7860 (headless, toolbar minimal) |
| Running | `console/data_sync.py` | the same background pusher as on SCC (every 30 min by default, and soon after runs and reviews) |
| Stop | `scripts/space_start.py` | on SIGTERM it stops Streamlit, then pushes once more if anything changed |

Owner steps:

1. Add `HF_SPACE=your-hf-name/qa-agent` and `HF_DATA_REPO` to `.env`, with a
   write `HF_TOKEN`.
2. Check the upload: `uv run python scripts/deploy_hf.py --dry-run` (no `.env`,
   `data/`, `.streamlit/secrets*.toml`, caches or databases may appear).
3. Create the Space and the dataset: `uv run python scripts/deploy_hf.py --create --no-upload`
   (or only the dataset: `uv run python scripts/hf_data_sync.py create`).
4. First data push: `uv run python scripts/hf_data_sync.py push`.
5. Space Settings > Variables and secrets: add each key as a **secret**
   (`ANTHROPIC_API_KEY`, `ANTHROPIC_DAILY_BUDGET_USD`, `GOOGLE_AI_KEY`,
   `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `LANGFUSE_PUBLIC_KEY`,
   `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `CROSSREF_MAILTO`,
   `OPENALEX_API_KEY`, `CLAUDE_ACCESS_PASSWORD`, `QA_OWNER_PASSWORD`,
   `HF_TOKEN`, `HF_DATA_REPO`; optional `SEMANTIC_SCHOLAR_API_KEY`,
   `CORE_API_KEY`, `VISITOR_HOURLY_RUNS`, `PUBLIC_DAILY_RUNS`,
   `HF_DATA_PUSH_MINUTES`, `TRUSTED_PROXY_HOPS`). Never set
   `QA_CONSOLE_OWNER`, `SPACE_ID`, `SPACE_HOST` or `HF_DATA_PULLED`.
6. Upload: `uv run python scripts/deploy_hf.py` (the Space rebuilds; look for
   `Data pull: restored` in the logs).

Local container check:

```
docker build . -t qa-agent-space
docker run --rm -p 7860:7860 qa-agent-space
curl http://localhost:7860/_stcore/health   # -> ok
```

Without secrets it starts in public mode with no model keys and no data
sync.

## Local container (Docker Compose)

`compose.yaml` runs the same image on your machine, with the keys from `.env`
read at run time (never baked into the image):

```
docker compose up --build -d      # http://localhost:7860 (localhost only)
docker compose run --rm seed      # once, with the app stopped: copy ./data into the volume
docker compose restart app
docker compose logs -f app
docker compose down               # keeps the data; `down -v` deletes the volume
```

- Data lives in the named volume `qa-data`, not in `./data`, so the container
  and a local `streamlit run` never write to the same Chroma index.
  `scripts/docker_seed_data.py` copies the databases (SQLite backup API),
  `chroma/` and the JSON state files; it skips `backups/`, lock files and
  `chroma.owner`, and refuses a volume that already has data unless you pass
  `--force` (`docker compose run --rm seed --force`). Stop the local app
  before seeding: the index files are copied without its lock.
- HF dataset sync is off in this container (`HF_DATA_REPO` is blanked), so
  it never pulls from or pushes to the dataset the hosted app uses.
- The port is bound to 127.0.0.1. With `QA_CONSOLE_OWNER=1` in `.env` it is
  the full owner workbench; do not publish it on other interfaces.
- The container keeps its own Claude spend ledger in the volume, so its $3
  daily cap is separate from the local app's. Don't ask Claude questions in
  both on the same day if the combined $3 matters.
- `QA_PORT=8600 docker compose up -d` serves on another port.
