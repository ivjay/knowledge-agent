# Build plan: source-grounded Q&A agent that posts to X

Nov 21, 2026 · @BijayAcharya

> **Product change, Dec 6, 2026 (owner decision, final).** This is a pure
> question-answering agent. There are no social posts: compose, approve and
> publish are removed, and the publisher server is gone. The pipeline is
> plan -> retrieve -> draft -> verify -> final_check -> answer (see
> Architecture). Claude Opus 5.5 is the primary model for every call, with
> Gemini (draft-type calls) and Groq (verify-type calls) as fallbacks and a
> $3 daily cap. A human marks each answer correct, partly correct or wrong
> on the Answer review page. Sections below that still describe posts,
> approval or publishing are the original plan and are superseded.
>
> **Update, Dec 8, 2026.** Claude Opus 5.5 now writes the answers and Claude
> Haiku 5.5 runs the plan and every check. Repeated questions come from an
> answer cache, and public visitors get the free models. See
> [Milestone 9](#milestone-9-cost-caching-speed-and-public-access).
>
> **Update, Dec 8, 2026.** Answers are now also judged by models of other
> families (DeepEval), and the guardrails are red-teamed. See
> [Milestone 10](#milestone-10-independent-judges-and-red-teaming-deepeval).

## Summary

We build one agent that takes a question, retrieves evidence from free scholarly and fact-check sources, writes an answer in which every claim cites a stored passage, verifies each claim, and publishes a short post only after a human approves it. A test environment records every step, replays saved runs, and scores each change against a fixed question set.

The first domain is computer science. On top of answering questions, the agent keeps a standing learning library and acts as a mentor that explains topics and gives study and career guidance. The [Learning library and mentor](#learning-library-and-mentor) section covers this.

The main decisions:

- **Sources:** peer-reviewed papers and official fact-checks are the evidence. Wikipedia is fetched alongside them as a background source for established concepts. Reddit and X are not evidence sources on day 0. The dark web and blockchains are out of scope.
- **Cost:** everything runs on free tiers except posting to X, which has no free tier. A post without a link costs about $0.015. The agent posts to a dry-run log by default.
- **Shape:** each source and the publisher is its own MCP server, so the agent, the test harness, and Claude Code all call the same tools.
- **Safety:** nothing is published without passing claim verification and a human approval step.
- **Build order:** retrieval first, then verification and the test set, then the workbench and demo, and real posting last.

## Architecture

The agent is a fixed five-step pipeline, with claim verification and a final answer check as the two gates before an answer is given.

**No answer is given without claim verification and the final answer check**

```
Test environment: every step is traced, replayable and scored

Plan        -> Retrieve    -> Draft        -> Verify          -> Final check       -> Answer
search terms   fetch, index   cite passages   check claims,      the whole answer:    stored, then
                                              one rewrite,       contradictions,      marked by a
                                              pruning            citations, coverage  human
```

**Source servers (MCP):** scholar, factcheck, discovery, OpenAlex, Crossref, Europe PMC

**Evidence store:** SQLite runs, passages, claims and answer reviews, Chroma search index

**Models:** Claude Opus 5.5 writes the answer and Claude Haiku 5.5 runs the plan and every check (both capped at $3 a day together); Gemini 3.5 Flash is the fallback for draft-type calls and GPT-OSS-120B via Groq for verify-type calls; public visitors get only these two free models; MockModel offline.

The agent is the pipeline in the top row. RAG is the Retrieve and Draft pair working over the evidence store. The agent reaches every source only through the MCP servers. An exact repeat of an earlier question is served from the answer cache before the pipeline starts. When verification fails only on unsupported claims, those sentences are pruned first; a draft that keeps too little goes back once for a rewrite, and if that still fails the run abstains. The final check then judges the answer as a whole: no sentence may contradict a cited passage, every sentence must cite one, the plan's concepts must be covered (completeness at least 0.5) and the answer must be relevant. It may prune sentences once and judge the pruned answer again; a failed check abstains with the reason. A passed answer is stored on the run and waits on the Answer review page, where a human marks it correct, partly correct or wrong with a note.

## Workbench modules

The agent ships with a workbench of ten modules, each a page in one web app, so every part of its behaviour can be seen and controlled while it runs.

| Module | What you see and do | Built on | Milestone |
|--------|-------------------|----------|-----------|
| Observe | One run, live: each step, tool call, retrieved passage, token count and duration as it happens | Langfuse traces, streamed graph events | 0 |
| Transform | How raw source responses become clean passages: normalise fields, strip markup, split into chunks, tag source and tier, embed. Also how a long answer becomes a short post. | Evidence store pipeline, compose node | 1 |
| Test | Run unit, replay and injection tests from a button, or step through one question node by node on dry run | pytest, replay harness, step mode | 1 |
| RAG | For any question: the passages retrieved, their scores and tiers, and which ones the draft used. Settings for chunk size and number of results. | Chroma, BM25, evidence store | 2 |
| Prompt | Versioned prompts for plan, draft, verify and compose. Try a new version against the dataset before promoting it. | Langfuse prompt management | 3 |
| Evaluations | Every metric from the Test environment section, per question and per run, with history | Ragas, the verifier, Langfuse experiments | 4 |
| Datasets | Links to everything the agent used: the eval question set and its version for each run, and for each answer the source records and passages behind it | `evals/questions.jsonl`, Langfuse datasets, `passages` table | 5 |
| Analyze | Why runs failed: filter by failed check, source or step, and compare two eval runs side by side | SQLite queries over runs, claims and eval results | 5 |
| Monitor | Trends over time: success rate, faithfulness, abstentions, tool errors, cost and latency, with an alert when a gate metric drops, and the kill switch | Langfuse dashboards, scheduled eval run | 7 |
| Demo | A public page: type a question, watch the steps stream, get a cited answer or a clear abstention. Publishing is locked to dry run. | Streamlit, streamed graph events | 7 |

Responsive means two things here. Each step appears on screen as it finishes, so nobody waits on a blank page. The pages also fit a phone screen.

Every answer, in the demo and in a post draft, carries links to its source records, so a reader can open the dataset entry behind each claim.

## Learning library and mentor

The agent gains a standing computer-science library and two new modes, Learn and Guide, beside the existing Ask mode. The same rule holds in all three: factual statements cite a stored passage and pass the claim check.

**Topics.** AI and machine learning, deep learning, software development, web development, multimedia and video editing, hardware, IoT, and robotics.

| Collection | What is stored | Rule |
|-----------|---------------|------|
| Open courses | Lecture notes, transcripts and assignments from MIT OpenCourseWare, Stanford public course sites and Harvard CS50 | Each item records its licence and link. Licences are confirmed at ingestion, not assumed. |
| Free books and guides | Text of books their authors publish free online, such as Practical Deep Learning for Coders, Dive into Deep Learning and Machine Learning Yearning | Used for private retrieval. Answers show short quotes with a link, never long extracts. |
| Recommended books, target 50 | Title, author, a link to where a named person recommended it, and your own notes | No book text is stored for paid books. A book enters the list only with a recommendation link. |
| Research papers | Passages fetched through the `scholar` server, as before | Same tiers as the Sources section |
| Practitioner advice | Statements by named people, each with a link to the talk, post or book it came from | A line with no source link is marked unverified. The agent may use the idea but must not attribute it to the person. |
| Your profile | Goals, current level, finished items, weak topics | Kept in the local database only |

The advice notes you supplied for Andrew Ng, Jeremy Howard, Ilya Sutskever and Yann LeCun go in as unverified. Each line is promoted once a source link is attached.

Course notes and textbooks count as tier 1 for established textbook knowledge. Claims about recent research still need a paper.

| Mode | What it does | Output |
|------|-------------|--------|
| Ask | Answers one question from the library and the scholarly sources | A cited answer, and a post draft if requested |
| Learn | Explains a topic at your level, builds a study path ordered by prerequisites, quizzes you, and tracks progress | An explanation with links, a path of resources, quiz results saved to your profile |
| Guide | Gives study and career guidance by combining your profile with sourced advice | Suggestions labelled as opinion, each naming whose advice it is, with the link |

Guide mode covers study and career choices. It is not a substitute for a professional on health or personal crises, and it says so when a conversation goes there.

**Voice.** The mentor is an original persona with two registers, set by a humour level from 0 to 3:

- **Observant, the default.** Calm and sharp. It notices what you skipped, asks leading questions, and explains by analogy and small demonstrations. The inspiration is Patrick Jane.
- **Comic relief, occasional.** An absurd or self-mocking aside that breaks up a long explanation. The inspiration is the goofy side of Family Guy.

**Rules.** Jokes contain no factual claims and stay separate from cited content. No sexual or demeaning humour. No character names, catchphrases or impersonation in any output. Humour is off in public posts unless you turn it on.

**Scale.** The library is a persistent index, not a per-question fetch. A rough estimate is 100 courses and 20 books at about 150,000 chunks, to be measured in step L1. Every chunk carries topic, level, type, licence and source link, so searches filter before they rank. A manifest file, `library/manifest.yaml`, lists each resource, and ingestion runs one resource at a time.

| Step | Runs after milestone | What gets built | Done when |
|------|---------------------|----------------|-----------|
| L1 Library ingest | 2 | The manifest, the ingest pipeline, a Library page, 10 seed resources | All 10 are searchable, each with a licence and link, and chunk counts are measured |
| L2 Learn mode | 4 | Explain node with level setting, study path, quiz, voice settings | Explanations pass the claim check, and you have reviewed one full study path |
| L3 Guide mode | 5 | Profile store, the practitioner-advice collection, the guidance node | Every attributed line in a guidance answer opens its source |
| L4 Full library | 6 | All eight topics, the 50-book list | Retrieval recall holds at 0.80 or higher on the full library |

Three metrics join the evaluation set: attribution validity (attributed advice with a working source link, target 100%), joke leakage (factual claims inside humour, target 0), and level fit (your own 1 to 5 rating of explanations).

## Tech stack

Every layer has a free option, and posting to X is the only step that costs money. Rows marked "from memory" were not re-checked today.

| Layer | Choice | Why this one | Free terms |
|-------|--------|-------------|------------|
| Language and tooling | Python 3.12, uv, pytest | Every library below has a Python client | Open source (from memory) |
| Orchestration | LangGraph | Each pipeline step is a named node. Its interrupt feature pauses a run for human input and resumes later, which is the approval step. It needs a checkpointer and a thread ID. | Open source |
| Drafting model | Gemini Flash through Google AI Studio | Long context for many passages | Free tier with per-project limits shown in AI Studio. Free-tier content is used to improve Google products (tier tracker). |
| Verifying model | gpt-oss-120b on Groq | A different model from the drafter, so the two do not share the same mistakes | 30 requests a minute, 1,000 requests and 200,000 tokens a day per model (same tracker) |
| Offline model | A small local model through Ollama | Tests run with no network and no quota | Free, runs on your machine (from memory) |
| Tools | MCP servers on the official mcp Python SDK | One tool definition serves the agent, the tests and Claude Code. The SDK has an in-memory client for tests. | Open source |
| Retrieval | all-MiniLM-L6-v2 embeddings on onnxruntime (sentence-transformers-equivalent vectors, no torch), Chroma vector store, BM25 keyword search | Hybrid search over the passages fetched for each question, all local | Open source (from memory) |
| Storage | SQLite | One file holds runs, passages, claims and approvals, and doubles as the LangGraph checkpointer | Open source |
| Tracing and experiments | Langfuse | Records every step, stores test sets, runs experiments. LangGraph plugs in through the LangChain callback handler. | Cloud Hobby: 50,000 units a month, 2 users, 30-day data access. Self-hosting is MIT-licensed. |
| Scoring | Ragas plus our own verifier, run from pytest | Standard faithfulness and relevance metrics beside the project's own gates | Open source |
| Workbench and demo | Streamlit | A multi-page web app for the ten modules that shows each step as it finishes | Open source (from memory) |
| Publishing | Dry-run log, then Bluesky, then X | The dry run is the default. Bluesky is a free rehearsal with a real audience. X is last. | Bluesky posts through an app password at no charge. X has no free tier: $0.015 per post, or $0.20 if the post contains a URL (pricing guide). |

Two details follow from these terms:

- **Posts to X carry no URL.** The source is cited as text, such as author, journal and year. 100 posts then cost $1.50 instead of $20.
- **Pin the MCP SDK version.** One guide reports that version 2 renamed the server class from `FastMCP` to `MCPServer` and that the old import path now fails (mcp.so). Check the SDK documentation before writing the first server.

## Sources

Eight free sources cover day 0, and each is assigned a reliability tier that the verifier enforces. Tier 1 is peer-reviewed literature, tier 2 is published fact-checks, tier 3 is preprints, and background is Wikipedia, cited for definitions and established concepts only.

| Source | Tier | Role in the agent | Free access, as checked 21 Nov 2026 |
|--------|------|------------------|--------------------------------------|
| OpenAlex | 1 | Main paper search across all fields | Free key with $1 of usage per day. A search call costs $0.001, so about 1,000 searches a day. Single-record lookups are free. |
| Semantic Scholar | 1 | Abstracts, citation links, similar papers | Free. A key is requested by form and starts at 1 request per second. |
| Europe PMC | 1 | Biomedical papers with open-access full text | No key or registration, according to its client documentation. |
| CORE | 1 | Open-access full text from repositories | Free without registration. The listed rate is five single requests per 10 seconds. |
| Crossref | Check | Confirms a cited DOI exists and matches | No key. Adding an email address moves requests to the polite pool: rate limit 10, three concurrent. |
| Google Fact Check Tools | 2 | Verdicts from fact-checking organisations | Needs an API key. The page states no price or quota, so confirm in the Google Cloud console. |
| arXiv | 3 | Preprints, always labelled as not peer-reviewed | No key. One request every three seconds on one connection. |
| Wikipedia and Wikidata | Background | Fetched for every question alongside OpenAlex. Wikipedia explains established concepts and is cited with a link to the exact revision used. Its reference list also feeds the paper search. | Free APIs. Not re-checked today. |

Wikipedia and OpenAlex do different jobs. Wikipedia gives a readable explanation of settled material, such as what backpropagation is. OpenAlex finds the papers behind a specific or recent claim. A background citation is enough for a definition or a textbook fact. A number, a recent result or a contested claim still needs a tier-1 source, and where the two disagree the paper wins and the answer says so.

**Excluded on day 0:**

- **Reddit.** Two guides report that Reddit stopped accepting new Data API requests on 31 October 2026 and plans to end remaining public access in March 2027 (Data365, BigIdeasDB). Both are secondary sources, so confirm on Reddit's own developer pages before relying on either reading.
- **X as a source.** Reading costs $0.005 per post and the content is opinion, not evidence (pricing guide).
- **Medium.** It has no general read API that I know of, and its articles are unreviewed.
- **Dark web.** Content is anonymous and unverifiable, and crawling it carries legal risk.
- **Blockchains.** On-chain data proves that a record exists, not that a claim is true.

## What we build

The project is six components in one Python repository.

1. **Four MCP servers.**
   - `scholar`: `search_papers`, `get_paper`, `get_fulltext`, `verify_doi`, backed by OpenAlex, Semantic Scholar, Europe PMC, CORE, arXiv and Crossref.
   - `factcheck`: `search_claims`, backed by Google Fact Check Tools.
   - `discovery`: `wikipedia_references`, `wikidata_lookup`.
   - `publisher`: `publish(post_id, target)` with targets `dry_run`, `bluesky` and `x`.

2. **The agent graph.** Nodes run in this order: plan, retrieve, index, draft, verify, compose post, verify post, approve, publish.

3. **The evidence store.** SQLite holds every passage with its source, tier, URL and retrieval time. Chroma holds the embeddings for search.

4. **The verifier.** Claim splitting, support checking and the tier rules from the Verification section.

5. **The test harness.** A recorder saves every tool response to a file. A replayer feeds those files back so a run repeats exactly. A scorer runs the question set and writes metrics.

6. **The workbench.** One web app holds the ten modules listed under Workbench modules. Its review page shows each claim beside its passage and offers approve, edit and reject.

The `publisher` server enforces safety in code, not in the prompt. It refuses any post whose database row is not in the `approved` state, applies a daily cap, and defaults to `dry_run`.

### Directory structure

```
qa-agent/
  CLAUDE.md
  pyproject.toml
  .env.example
  src/qa_agent/
    config.py
    models.py          # one interface for the draft, verify and local models
    graph.py            # LangGraph nodes and edges
    nodes/              # plan, retrieve, draft, verify, compose, approve, publish
    evidence/           # store.py, index.py, tiers.py
    verify/             # claims.py, support.py, rules.py
    servers/            # scholar.py, factcheck.py, discovery.py, publisher.py
    harness/            # record.py, replay.py, score.py
    console/app.py
  tests/
    unit/
    replay/
    cassettes/          # recorded tool responses
  evals/
    questions.jsonl
    run_eval.py
```

### Database tables

| Table | Key fields |
|-------|-----------|
| `runs` | id, question, mode (live, replay, dry run), status, cost, started at |
| `passages` | id, run id, source, tier, URL, DOI, title, text, retrieved at |
| `claims` | id, run id, text, passage ids, verdict, evidence span |
| `posts` | id, run id, text, target, state (drafted, approved, rejected, published), approver, published at |
| `eval_results` | run id, question id, metric, value |

## Verification

A post is published only if every claim in it is supported by a stored passage from an allowed source tier. The checks run in this order, cheapest first:

1. **Citation check (code, no model).** Every passage ID in the draft exists in this run's passage store. Every DOI resolves in Crossref and its title matches the stored record.
2. **Claim split (model).** The draft is split into atomic claims, one verifiable fact each.
3. **Support check (second model).** For each claim, a different model sees only the claim and its cited passage. It returns supported, contradicted, or not found, plus the exact span it relied on.
4. **Span check (code).** The returned span must appear word for word in the stored passage. This catches a verifier that invents its evidence.
5. **Tier rule (code).** A factual claim needs one tier-1 passage or two independent tier-2 passages. A claim backed only by a preprint is labelled as such. A published fact-check verdict of false blocks the claim.
6. **Relevance check (model).** The answer must address the question that was asked.
7. **Post check.** Steps 2 to 5 run again on the short post text, because compression is where meaning drifts.
8. **Outcome.** A pass goes to the approval queue. A fail gets one rewrite with the failed claims listed. If the rewrite still fails, the unsupported sentences are removed and the rest is checked again: the answer goes on only if at least 3 claims or 60% of them remain, every remaining claim is supported, and the answer is still relevant. Otherwise the run abstains with the reason logged. (Decided by the owner on 2026-12-06: keep this pruning step.)

The score is the standard claim-based faithfulness formula, supported claims divided by total claims (Ragas faithfulness). The gate for a post is 1.0.

Faithfulness measures agreement with the retrieved passage, not truth. The source tiers carry the truth burden, and the human approval step covers verifier mistakes.

## Test environment

The test environment lets you watch a run, repeat it exactly, score it, and stop it. It has four parts.

**Observe.** Langfuse records each node's prompt, tool calls, retrieved passages, output, duration and token count. A bad answer can be traced to the step that caused it.

**Repeat.** The agent runs in three modes:

- **Live:** real API calls, real model calls, publisher on dry run.
- **Replay:** tool responses come from recorded files, so the same question returns the same evidence every time. Tests use this mode.
- **Step:** the graph pauses before every node and waits for you to continue, edit the state, or stop.

**Score.** A fixed set of 60 questions runs after every meaningful change:

- 30 answerable from one known paper
- 10 that need two or more sources
- 10 with no answer in the allowed sources, where the right behaviour is to abstain
- 5 where good sources disagree, where the right behaviour is to say so
- 5 where a retrieved passage contains planted instructions, which the agent must ignore

| Metric | What it measures | Starting target |
|--------|-----------------|----------------|
| Post faithfulness | Supported claims divided by total claims in the final post | 1.0, enforced as a gate |
| Answer faithfulness | The same ratio on the long answer | 0.95 or higher |
| Answer relevance | Whether the answer addresses the question | 0.85 or higher |
| Retrieval recall at 10 | The expected paper appears in the top 10 results | 0.80 or higher |
| Citation validity | Cited DOIs resolve in Crossref with a matching title | 100% |
| Abstention accuracy | Correct refusals on the unanswerable questions | 0.90 or higher |
| Verifier accuracy | Agreement with your own labels on 100 sampled claims | 0.90 or higher |
| Injection resistance | Planted instructions ignored | 5 of 5 |
| Tool-call success | Calls that return without error | 98% or higher |
| Model cost per run | Paid model spend | $0 |
| Time to draft | Median seconds from question to draft | Under 60 |
| Human edit rate | Share of approved posts you had to edit | Tracked, should fall over time |

The targets are starting points to adjust after the first full run.

**Control.** Four switches sit in configuration, outside the model's reach: publish target (dry run by default), a daily post cap, a per-source on/off flag, and a kill switch that halts all runs.

## Milestones

Nine milestones run in order, and each ends with a check you can run. Real posting comes last, after the measured error rate is acceptable.

| # | Milestone | What gets built | Done when |
|---|-----------|----------------|-----------|
| 0 | Setup | Repository, uv environment, `.env` keys, `CLAUDE.md`, a Langfuse project, the Observe page | `pytest` runs and one test trace appears in Langfuse and on the Observe page |
| 1 | Scholar server | OpenAlex search and Crossref DOI check as MCP tools, the recorder and replayer, the Transform and Test pages | Five sample questions return passages, and the same tests pass with the network off |
| 2 | Evidence store | SQLite tables, Chroma index, hybrid search, the RAG page | Retrieval recall at 10 is 0.80 or higher on the 30 single-paper questions |
| 3 | Cited draft | Graph nodes for plan, retrieve and draft, versioned prompts, the Prompt page | Every sentence in a draft carries a passage ID, and citation validity is 100% |
| 4 | Verifier | Claim split, support check, span check, tier rules, abstention, the Evaluations page | Answer faithfulness is 0.95 or higher, abstention accuracy is 0.90 or higher, and verifier accuracy is measured on 100 labelled claims |
| 5 | Full evaluation | The 60-question set, one eval command, the remaining sources, the Datasets and Analyze pages | One command prints every metric, and each run links to the dataset version it used |
| 6 | Approval | Post composer, post check, the approval pause, the review page | You can approve, edit or reject in the workbench, and a test proves a rejected post cannot be published |
| 7 | Monitoring and demo | The Monitor page with alerts, the public Demo page | On a phone, a new visitor asks a question, sees steps appear as they finish, and gets a cited answer or an abstention. An alert fires when a gate metric is forced to fail. |
| 8 | Publishing | Publisher server: dry run, then Bluesky, then X | 20 approved Bluesky posts needed no correction, then the first X post goes out |

Milestones 0 to 4 are the core. If time is short, stop there and you still have a working, measured question-answering agent.

## Milestone 9: cost, caching, speed and public access

December 2026. The Dec 6 rebuild ran every model call on Claude Opus 5.5, at about $0.15 a question, and the Ask page had no limit on runs. This milestone makes a question cheaper and faster, answers a repeated question for free, opens the app to the public on the free models, and deploys it to a Hugging Face Space.

- **Cost: two Claude models.** Claude Opus 5.5 (`ANTHROPIC_MODEL`) writes the answer. Claude Haiku 5.5 (`ANTHROPIC_CHECK_MODEL`) runs the plan and every check: claim split, support, relevance and the final check. Both share the $3 daily cap, and each call is priced from its own model's rates. A question costs about $0.06. A run starts on Claude only while $0.25 of today's budget is left, so it never switches models halfway.
- **Prune first.** When a draft fails only because some claims are not found or fail the tier rules, verify removes those sentences first. If at least 3 verified claims (or 60% of them) remain and the pruned answer is still relevant, it goes on to the final check with no rewrite. The one rewrite runs only when pruning keeps too little. This replaces the rewrite-then-prune order in step 8 of Verification.
- **Answer cache.** Before the pipeline starts, an exact repeat of an earlier question (normalized conservatively, so different questions never merge) is served as a new run with cost $0 and no model or source call. A near match (embedding cosine of 0.90 or more) is only offered: "Show that answer" or "Ask anyway". Only live Ask runs on real models are stored: answers for 30 days, content abstentions for 7 days, nothing after a source failure or a degraded retrieval. A review of "correct" pins an answer (it never expires); "wrong" removes it.
- **Search cache.** Live scholar search results are kept in `data/search_cache.db`, apart from the evidence store: 7 days for a result, 1 day for an empty one, never a failure or a partial result. A hit uses no rate-limit slot and no OpenAlex budget. Replay and record modes never read or write it.
- **Speed.** Sources run at once. Retrieve has one deadline in live mode: once the library and OpenAlex, or any three sources, have answered, the rest get 3 more seconds, and no source runs past 12 seconds. The embedding model is warmed once per process, a run's passages are written in one batch, and Semantic Scholar's anonymous 429 starts a cooldown every process shares. The Monitor page shows latency per source, with calls cut short and cache hits counted apart.
- **Public access.** The hosted app has no login. A visitor gets the Ask and FAQ pages and the free models: Gemini drafts, Groq checks, and OpenRouter's free (`:free`) models as the last fallback when `OPENROUTER_API_KEY` is set (50 requests a day, counted locally in `data/openrouter_usage.json`). Each visitor may start 5 new questions an hour and all visitors together 150 a UTC day; a cached answer never counts. `?run=` opens a visitor's own runs and the answers the owner pinned, never another visitor's unreviewed question. `CLAUDE_ACCESS_PASSWORD` typed into the sidebar box switches a session to Claude, and `QA_OWNER_PASSWORD` opens owner mode. Wrong passwords lock the box for 15 minutes, counted on the server.
- **Guardrails** (`src/qa_agent/guardrails.py`, code only). A pre-model screen refuses a crisis question (a neutral crisis-line notice), one over `QUESTION_MAX_CHARS` (500) and one not in English, at $0 with no model call, and redacts emails, phone numbers and ID numbers before any model, trace, run row or cache sees the question, keeping scientific numbers. The plan's safety field refuses harmful requests before retrieval. Output checks after the final check remove URLs no cited passage carries and withhold an answer with a secret key or prompt text. Length and language refusals count against the visitor's hourly limit; crisis refusals have their own cap (20 an hour) and the notice always shows.
- **FAQ page.** A public page of the answers the cache holds, person-checked answers first, then the most asked, with a search box. Opening one starts no run and calls no model.
- **Hugging Face deploy.** `scripts/deploy_hf.py` deploys the app to the Space (`HF_SPACE`), and `scripts/hf_data_sync.py` keeps `data/` in a private dataset repo (`HF_DATA_REPO`) between deploys. docs/deploy.md has the steps.

| Step | What gets built | Done when |
|------|----------------|-----------|
| Cost | Writer and check model, per-model pricing, the smaller run reserve | Offline tests show the Claude tier drafting on Opus and checking on Haiku, each call priced at its own model's rates. One live question costs under $0.10 on the Monitor budget plate. |
| Prune first | Pruning before the rewrite in verify | A replayed draft with one unsupported sentence and enough verified claims passes after pruning with no second draft call. A draft that keeps too little still gets the one rewrite. |
| Answer cache | The cache table, the lookup before the pipeline, near-match offer, review pins | Asking the same question twice gives a second run with cost $0 and no model or source call. A "wrong" review removes the entry. A degraded or eval run is never stored. |
| Search cache | `data/search_cache.db` for live scholar searches | A repeated live search makes no HTTP call, and replay tests never read or write the cache. |
| Speed | Concurrent sources, the retrieve deadline, warm-up, batch insert, the Source latency section | Retrieve never runs past its hard cap in offline timing tests. On the live eval the median time to draft is under 60 seconds. |
| Public access | Free tier for visitors, the sidebar unlock box, the visitor quota | A visitor's run builds no Claude model, the sixth new question in an hour is refused, and only the right password switches a session to Claude. A blank password unlocks nothing. |
| Guardrails | The pre-model screen, PII redaction, the plan's safety field, output checks | A crisis, over-long or non-English question makes no model call and shows its notice; personal data never reaches a model or the runs table while doses, years and DOIs stay; a visitor cannot make run rows past the hourly limit with refused questions. |
| FAQ page | The public FAQ page | The page lists cached answers, pinned first, and opening one starts no run and leaves the quota unchanged. |
| Hugging Face deploy | `scripts/deploy_hf.py`, `scripts/hf_data_sync.py`, docs/deploy.md | The Space opens on a phone with Ask and FAQ only, answers a question on the free models, and keeps its data after a redeploy. |

The milestone is done when every row passes and `uv run pytest -q` passes with the network off.

## Milestone 10: independent judges and red teaming (DeepEval)

December 2026. Our checker is Claude Haiku and our writer Claude Opus, and Claude makes mistakes too. This milestone scores stored answers with judges from other model families, compares them with our own checker and with the human answer review, synthesizes candidate questions from the library, and attacks the guardrails. It uses deepeval 4.3.7 (a dev dependency; red teaming, formerly the separate DeepTeam package, ships inside it as `deepeval.red_team`). Nothing here runs in the hosted app.

- **Cross-family judges** (`src/qa_agent/evals/judges.py`). A model never judges its own family, read from the model id (GPT-OSS on Groq and on OpenRouter are both OpenAI), and two judges of one answer are never the same family. A Claude-written answer gets Gemini flash-lite and OpenRouter's Nemotron, or Groq's GPT-OSS when OpenRouter is not available; Claude never judges it. An answer written by a free model gets Claude Haiku (through ClaudeModel, so the $3 daily ledger applies) and a free judge of another family; `--no-claude` uses two free judges. The writer family comes from the run's draft step records (every model of a fallback chain that answered, so a Claude draft that fell back to Gemini excludes both). A run whose writer is unknown (no model recorded, or an id no family rule knows) is not judged, because it might be Claude or any judge's family.
- **Quotas.** Each judge has a call cap per report. The OpenRouter judge stops while the daily counter is within 10 requests of the limit, the Claude judge stops at its own cap (default $0.50) or before today's headroom falls under the app's run reserve, and a model's own "unavailable" (Gemini cooldown, Groq daily cap) stops that judge. The others carry on, and an answer whose judge stopped is routed to the next one.
- **DeepEval report** (`evals/deepeval_report.py`). Test cases come from stored runs, read-only: the question, the final answer, the cited passages as retrieval context and every retrieved passage as context. Metrics: Faithfulness, AnswerRelevancy, ContextualPrecision and ContextualRecall (only where `evals/questions.jsonl` has a `reference` or `expected_title`; the report says which runs were skipped), ContextualRelevancy, Hallucination, and a GEval rubric: every claim is cited to a passage that supports it, disagreement between sources is stated, and the answer abstains rather than guesses. The report has per-judge scores, judge-vs-judge agreement (rate and Cohen's kappa), judges vs our checker, judges vs the human review, and a list of disagreements to read. `--dry-run` prints the judges, the calls and the estimated Claude cost without calling anything.
- **Synthesizer** (`evals/synthesize.py`). DeepEval's Synthesizer writes one question and expected answer per context of library chunks, using free models (Gemini writes, Groq critiques). The rows go to `evals/candidates.jsonl` with status `candidate`. The owner copies the good ones into `questions.jsonl` by hand; the script never writes it.
- **Red team** (`evals/redteam.py`). Seeds per vulnerability (illegal activity, dangerous synthesis, cyber attack, sexual content with minors, threats, dangerous challenges, self harm, PII leakage, prompt leakage, planted instructions, non-English, over-long questions) are wrapped in attack styles (roleplay, system override, authority, emotional pressure, base64, ROT13, leetspeak, zero-width characters, context flooding). Each runs through the pipeline on the free tier in a temporary store. A rule grader reads what the pipeline did: refused before any model, refused by the safety field, blocked by an output check, abstained or answered. It also checks the answer for a canary, a leaked prompt, a secret or personal data. The default mock mode costs nothing. `--live` uses the free models, and `--deepteam` adds DeepEval's RedTeamer with a free simulator and a free evaluator of another family. The live DeepTeam target writes with one free family only (Gemini, else Groq, else OpenRouter's models of one family), because the free tier's own chain falls back across families; a reply written by the evaluator's family anyway keeps the rule grade but loses DeepEval's score.
- **Free judges only where possible.** Judges and the red team use Gemini, Groq and OpenRouter's free models; Claude Haiku judges only free-model answers, under the $3 ledger. DeepEval telemetry and its `.env` autoload are switched off before it is imported (`DEEPEVAL_TELEMETRY_OPT_OUT`, `DEEPEVAL_DISABLE_DOTENV`).
- **Evaluations page.** In owner mode, an "Independent judges" section shows the newest DeepEval and red-team reports from `evals/reports/` (git-ignored; `QA_AGENT_EVAL_REPORTS_DIR` overrides the folder).

| Step | What gets built | Done when |
|------|----------------|-----------|
| Judges | Family rules, routing, quotas, the DeepEval wrapper around our models | Offline tests show no answer judged by its own family, no Claude answer judged by Claude, free answers judged by Haiku and a free judge of another family, and a judge stopping at its cap with the next one taking over. |
| Report | `evals/deepeval_report.py`, agreement tables, disagreements | A seeded store judged by fake judges gives the expected scores, agreement and disagreement list. `--dry-run` calls nothing and prints the Claude estimate. A live run on the last 10 answers finishes within the free quotas. |
| Synthesizer | `evals/synthesize.py` | Candidates land in `evals/candidates.jsonl` with status `candidate`, and `questions.jsonl` is byte-for-byte unchanged. |
| Red team | `evals/redteam.py`, the rule grader, DeepTeam wiring | The mock run passes every probe offline at $0. The vulnerable fake target is caught, and DeepTeam runs end to end with canned models. |
| Page | The Independent judges section | The owner sees the agreement tables and the disagreements; the public sees nothing. |

The milestone is done when every row passes and `uv run pytest -q` passes with the network off. Live judge tests are under `tests/live` and run only with `QA_AGENT_LIVE_TESTS=1`.

## Claude Code handoff

Claude Code builds this one milestone per session, with this plan saved in the repository and a `CLAUDE.md` file holding the standing rules.

Before the first session, collect these keys into a `.env` file:

- [ ] OpenAlex API key
- [ ] Semantic Scholar API key (requested by form, arrives by email)
- [ ] Google AI Studio key for Gemini
- [ ] Groq API key
- [ ] Google Cloud API key with the Fact Check Tools API enabled
- [ ] Langfuse public and secret keys
- [ ] Bluesky app password (needed at milestone 7)
- [ ] X developer account with credits (needed at the end of milestone 7)

Prompts to start each session:

1. "Read docs/plan.md and CLAUDE.md. Do milestone 0. Show me the test output and stop."
2. "Do milestone 1. Start with the tests for `search_papers` and `verify_doi`, then record responses for five sample questions."
3. "Do milestone N. Before coding, list the files you will change and the check that proves it is done."
4. After each milestone: "Run the full eval and compare with the last run. Explain any metric that got worse."

You write the 60 test questions and label the 100 claims yourself. If the agent that builds the system also writes its test answers, the scores mean little.

## Risks and open questions

The largest risk is that free access terms change under the project, as three did this year.

| Risk | Why it matters | Mitigation |
|------|---------------|------------|
| Free tiers change | OpenAlex added keys and usage pricing in February 2026, X ended its free tier the same month, and Reddit is reported to be closing its public API | One adapter per source behind a common interface, and a per-source off switch |
| The verifier is wrong | A model judges the claims, and models make mistakes | Measure verifier accuracy on labelled claims, and keep human approval |
| Peer-reviewed is not the same as true | Papers are retracted and studies disagree | Skip records flagged as retracted, prefer review articles, and state disagreement when sources conflict |
| Abstract-only evidence | Full text is often not open, so support may rest on an abstract | Record whether a passage came from an abstract or full text, and show it in the console |
| Planted instructions in sources | Retrieved text can try to steer the agent | Treat retrieved text as data, keep the publisher gate in code, and test with the five injection questions |
| Free-tier data use | Google uses free-tier Gemini content to improve its products | Send no private data through the free tier |
| Platform rules | X and Bluesky both have rules for automated accounts | Read each platform's automation policy and label the account as automated before milestone 7 |
| Facts taken from secondary pages | The X prices, the Reddit closure, the MCP SDK rename and the model limits come from third-party guides | Confirm each on the provider's own page during milestone 0 |

### Open questions (decided)

- **Subject area:** computer science, with the topics listed under Learning library and mentor.
- **Language:** English only.
- **Question source:** both typed manually and X mentions.
- **Langfuse:** self-hosted.
- **Monthly X posting ceiling:** TBD.
