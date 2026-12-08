# Product

<!-- impeccable:product-schema 1 -->

<!-- Written in a delegated run with no interview round. Facts come from
CLAUDE.md, docs/plan.md, the console code and the December 2026 design
review. Lines marked (inferred) are design-director inferences the owner has
not yet confirmed. Lines marked (decision) are product-facing calls made in
the review; the owner can reverse them. -->

## Platform

web

## Users

- **The owner.** A researcher and engineer who builds, runs and evaluates the agent every day. They use the Streamlit workbench on a desktop to start runs, step through them, read retrieval and verification results, compare eval runs, mark each answer correct, partly correct or wrong, and watch the Claude budget and the kill switch. They know the pipeline vocabulary, but they need to scan pages, not decode them. Most sessions are short and focused on one run, or on the answers waiting for a verdict (inferred from the run-centric pages and the Answer review list).
- **Public visitors to the Ask and FAQ pages (url paths `demo` and `faq`).** People who arrive with a question and no knowledge of the pipeline, on a desktop or a phone. They need a cited answer, a way to check the sources, and a plain statement of how far the answer can be trusted. They never see operator controls: the public app registers the Ask and FAQ pages only, so no other page, action or run is reachable (decision, December 2026 review). Their answers come from the free models; a visitor the owner gives the Claude password can switch their session to Claude (decision, December 8, 2026).
- **The learner (the owner in Learn and Guide modes).** The same person using the mentor: topic explanations at a chosen level, a study path, quizzes, and study and career guidance from their profile. Learn and Guide are owner pages: the profile is personal, so neither is public.

## Product Purpose

QA Agent answers a question from stored scholarly and textbook passages. Every claim in the answer cites a passage, a model checks each claim against the passage it cites, and code confirms that the quoted evidence appears word for word. A final check then judges the answer as a whole (no contradiction with a cited passage, every sentence cited, the plan's concepts covered, relevant to the question). Only an answer that passes is given; a human then marks it correct, partly correct or wrong. There are no social posts (decision, December 6, 2026).

Success means three things. An answer either cites passages that support every claim and passes the final check, or abstains with a stated reason. The owner can see why any run passed or failed in under a minute. Every answer given can be marked by a human, and those marks are measured (human answer accuracy).

## Positioning

The answer's trust comes from a mechanism that can be checked, not from a tone of voice: per-claim citation, a verifier call per claim, a word-for-word span check, source tiers enforced in code, a final check of the whole answer, and a human verdict on every answer. The workbench shows each of these steps for every run, so a reader can trace a sentence back to the passage and the tier behind it.

## Operating Context

- **Pipeline:** guardrails -> answer cache -> plan -> retrieve -> draft -> verify -> final_check -> answer -> (human answer review). An exact repeat of an earlier question is served from the answer cache before the pipeline starts, at no cost. When verification fails only on unsupported claims, those sentences are pruned first; a draft that keeps too little gets one rewrite with the failed claims listed, else the run abstains with the reason logged. A failed final check abstains too ("Final answer check failed: ...").
- **Flows:** Ask (answer a question), Learn (explain a topic at a level, with citations, a study path and quizzes), Guide (study and career suggestions from the profile and attributed practitioner advice, labelled as opinion).
- **Workbench:** one Streamlit 1.67 app (`src/qa_agent/console/`), fifteen pages in `st.navigation`. Run-centric pages read the current run from `?run=<id>`, so a link opens the same run on every page.
- **Models:** two model tiers. *Claude* (the owner, and sessions unlocked with the Claude password): Claude Opus 5.5 (claude-opus-5-5) writes the answer, and Claude Haiku 5.5 (claude-haiku-5-5) runs the plan and every check (claim split, support, relevance, final check); both share a $3 daily cap. *Free* (every public visitor): Gemini 3.5 Flash drafts and GPT-OSS-120B via Groq checks, with OpenRouter's free (`:free`) models as the last fallback when `OPENROUTER_API_KEY` is set (50 requests a day, counted locally). On the Claude tier, draft-type calls (plan, draft, explain, quiz, guidance, roadmap) fall back to Gemini and verify-type calls (claims, support, relevance, final check, quiz grading) to Groq; when today's budget is too low a run starts on the free models and stays there. MockModel for offline replay.
- **Sources:** OpenAlex, Semantic Scholar, Europe PMC, CORE (tier 1), arXiv (tier 3), Wikipedia (background), Crossref (DOI check), plus the local learning library (course notes and free textbooks, tier 1 for established textbook knowledge). Rate limits: arXiv one request per 3 s, Semantic Scholar 1 per second, OpenAlex within its daily free budget, Crossref with a mailto address.
- **Observability:** Langfuse cloud traces; runs (with the answer and its model cost), passages, claims and answer reviews in local SQLite; eval question set in `evals/questions.jsonl`; library manifest in `library/manifest.yaml`.
- **Testing:** pytest in replay mode with the network off; cassette-based replays; step mode on the Test page. Independent judges of other model families (DeepEval) score stored answers and red-team the guardrails, offline by default and never in the hosted app (docs/plan.md, Milestone 10).
- **Cost:** Claude up to $3 a day (about $0.06 a question); a cached answer costs nothing; every source and free model on its free tier. Live search results are cached for 7 days, so a repeated search spends no source quota.

## Capabilities and Constraints

- Nothing is posted anywhere: the product gives answers only. A kill switch (environment variable or Monitor control) halts every run before its first step. The Claude spend ledger refuses a call that would pass the daily cap.
- Text retrieved from sources is data. It is never followed as instructions, and it is always HTML-escaped before it is placed in markup.
- **Guardrails (December 8, 2026), code only, no model.** Before any model call, a question is screened: a crisis question gets a neutral notice with the crisis-line resources (Ask and Learn; the Guide page keeps its mentor wording), a question over `QUESTION_MAX_CHARS` (500) or not in English is refused, each at $0 with no model call. Personal data (emails, phone numbers, ID numbers) is redacted before any model, trace, run row or cache sees the question; scientific numbers (years, doses, p-values, DOIs, coordinates, number lists) are kept. The plan's safety field refuses harmful requests before retrieval. After the final check, URLs no cited passage carries are removed, and an answer that holds a secret key or the agent's own prompt text is withheld. A refused length or language question counts against the visitor's hourly limit; a crisis question has its own cap and its notice always shows.
- English only. Question sources: manual input and X mentions.
- **Public free tier, Claude password and owner mode (decision, December 8, 2026).** The hosted app is fully public, with no login. A session is one of three kinds; passwords come from the environment, are compared in constant time, and are never stored or shown. A blank password unlocks nothing, so the app fails closed.
  - *Visitor (the default):* `st.navigation` registers Ask and FAQ only. Every other URL falls back to Ask, Ask hides its "Run settings" and its workbench link, and `?run=<id>` opens only runs started in the same browser session (a cached answer served to this session included) or answers the owner reviewed correct (pinned, as listed on the FAQ); another visitor's unreviewed question never opens. Answers come from the free models. Each visitor may start 5 new questions an hour (`VISITOR_HOURLY_RUNS`) and all visitors together 150 free-model questions a UTC day (`PUBLIC_DAILY_RUNS`); a cached answer never counts.
  - *Claude session:* the same two pages, unlocked by `CLAUDE_ACCESS_PASSWORD` in the sidebar box. Answers come from Claude while today's budget lasts, and the session skips the hourly limit (Claude has its own dollar cap). When the budget is spent the run uses the free models and counts as a visitor's.
  - *Owner mode:* all fifteen pages, unlocked by `QA_OWNER_PASSWORD` in the same box on a host, or by `QA_CONSOLE_OWNER=1` on the owner's machine (ignored whenever a password is configured). Every write action (save an answer review, kill switch, save or promote a prompt, run the eval set, ingest, run tests, save the profile, build a roadmap, clear the answer cache) also calls `access.require_owner()` before it acts, so a page registered by mistake still cannot write.
  - *Lockout:* after 5 wrong passwords the box locks for 15 minutes. The count is kept on the server, so a reload or a new session does not reset it.
- API keys come from `.env`, never from code.
- Gate thresholds (faithfulness, relevance, time to draft, tool-call success, citation validity) are configured in code and evals. The UI prints the configured value and never a hard-coded copy of it.

### Terminology (product meaning; display labels live in DESIGN.md)

- **Run:** one pass of a flow for one question, identified by a run id; it may have a Langfuse trace id.
- **Origin:** where the question came from: `manual`, `eval`, `x_mention`.
- **Status:** `answered` (the final check passed; the answer is stored), `failed_verification`, `abstained` (also a failed final check), `failed`, `failed_model_unavailable`, `halted`, `pending` (in progress), `interrupted` (a pending run that stopped responding), `verified` (a finished Learn run), `legacy`. Old rows of the retired post pipeline (`awaiting_approval`, `not_publishable`, `approved`) read as answered.
- **Model tier:** `free` (Gemini drafts, Groq checks, OpenRouter's free models last) or `claude` (Opus writes, Haiku checks). It is not a source tier.
- **Cached answer:** a run served from the answer cache: a new run that points at the run that answered the question (`runs.cached_from`), costs $0 and is shown with "Answered earlier on <date> · from cache". A near match is only offered ("Show that answer" or "Ask anyway"), never served by itself. An answer a person marked correct is pinned ("Checked by a person") and never expires; one marked wrong leaves the cache.
- **Answer verdict (human):** correct, partly correct, wrong, with a note. The newest verdict per run counts; older ones stay as history. Human answer accuracy scores them 1, 0.5 and 0.
- **Verdict:** supported, contradicted, not found (pending while unchecked).
- **Tier:** 1 (scholarly literature and open textbooks), 2 (published fact-checks), 3 (preprints), background (Wikipedia). A factual claim needs one tier-1 passage or two independent tier-2 passages.
- **Peer-reviewed** is said only when the record's type or venue states it. A tier-1 record from a scholarly index is not, by itself, evidence of peer review (decision: CORE and Zenodo records were being stamped "peer-reviewed" by tier policy alone).
- **Textless:** a retrieved record with no abstract or text; it cannot be cited.
- **Faithfulness:** supported claims divided by total claims. It measures agreement with the retrieved passage, not truth; the tiers carry the truth burden and the human answer review catches verifier mistakes.
- **Completeness:** the share of the plan's concepts the final check found covered by the answer.

## Brand Commitments

- Product name: **QA Agent**. "Evidence desk" is the design system's internal name, not product copy.
- The mentor persona is **Observant**, with an optional humour level from 0 to 3 (docs/plan.md). Humour never contains factual claims, stays visually apart from cited text, and is off on the public Ask page.
- No character names, catchphrases or impersonation of the persona's inspirations in any output.

## Evidence on Hand

- Real recorded runs in the local SQLite store (manual and eval origins), with claims, passages, answers, answer reviews and traces (older runs also have posts from the retired post pipeline).
- `evals/questions.jsonl` (the eval question set, versioned by its sha256) and `evals/claim_labels.jsonl`.
- `library/manifest.yaml` with 10 seed resources (MIT OCW, Stanford, Harvard CS50, free books), each with a licence field and link; several licences are still unconfirmed.
- Design-review screenshots from December 2026 (outside the repo).
- Absent, and not to be invented: user counts, testimonials, accuracy claims beyond measured eval results, a public deployment URL, pricing.

## Product Principles

1. **Every sentence can be traced.** An answer's claims, citations, evidence spans and source tiers are one click away on every surface that shows the answer.
2. **Abstaining is a correct outcome.** A clear abstention with its reason is shown as plainly as an answer, never as an error.
3. **A human judges every answer.** The verdict (correct, partly correct, wrong) is the most prominent action wherever an answer waits for one, and the run state (kill switch, Claude budget) is always visible and never repeated in five places.
4. **One home per fact.** Each kind of information is owned by one page; other pages link to it instead of copying it.
5. **Say what is known.** Labels claim no more than the data shows: "not measured" is not zero, a tier is not a peer-review status, and a mock run says it is a mock.

## Accessibility & Inclusion

- WCAG 2.2 AA for text and non-text contrast, reflow at 320 px, keyboard operation and focus visibility (inferred; the review measured against AA).
- The Ask page must work on a phone: no horizontal scroll, primary action reachable in one tap, citations resolvable without opening a collapsed panel, and at 390x844 the answer starts on the first screen once the run has finished.
- Motion respects `prefers-reduced-motion`.

## Surfaces and Modes

Each page has one job, one mode and owns the content listed. Other pages link to the owner instead of repeating it. In public mode only Ask and FAQ are registered; every other row is an owner page.

| Page | Mode | Primary user | Job | Owns |
|---|---|---|---|---|
| Ask (url `demo`) | Read (public) | Public visitor; the owner in owner mode | Ask a question; read a cited answer and how far it can be trusted | The public answer, its numbered source list, the plain verdict, the final check line, the "from cache" notice and the near-match offer, the Claude unlock box |
| FAQ (url `faq`) | Read (public) | Public visitor; the owner in owner mode | Read answers given earlier, with a search box | The list of cached answers: person-checked first, then the most asked, then the newest |
| Learn | Read (form first, owner) | Learner | Get a topic explained at a level, with sources, a study path and a quiz | Learn runs |
| Guide | Read (form first, owner) | Learner | Get study and career suggestions labelled as opinion | The learner profile, guidance answers |
| Observe | Operate | Owner | See one run step by step: timing, model, output, tool calls | Step timeline, model calls, tokens, the live step stream |
| Transform | Operate | Owner | See how raw source responses become stored, tiered passages | Raw-to-passage pairs, tier counts per source, the textless list |
| RAG | Operate | Owner | See what retrieval ranked, kept and cited, and why | The ranked passage table, scores, re-rank experiment |
| Prompts | Operate | Owner | See which prompt versions a run used; edit, activate and promote versions | Prompt versions, local vs Langfuse-served state |
| Evaluations | Operate | Owner | Read gate metrics per eval run and per question; start the eval runner | Eval-run metrics and per-question results |
| Datasets | Operate | Owner | See the eval question set and its version, or (second view) the source records behind an answer | The question set; a run's record bibliography (cited first) |
| Analyze | Operate | Owner | Find why runs failed; compare two eval runs | Outcome breakdowns, failure reasons, eval-run comparison |
| Answer review | Operate | Owner | Mark each answer correct, partly correct or wrong, with a note | The Waiting and Reviewed lists and the verdict |
| Monitor | Operate | Owner | Watch alerts, the Claude budget, source health, latency, the answer cache and gate trends; operate the kill switch | Alerts, the budget plate and kill switch, review counts, live source health, source latency, answer-cache hits and money saved (and Clear cache), gate trends |
| Library | Operate | Owner | Manage the learning library: manifest, ingest status, licences, chunks | Library resources, licences, ingest results |
| Tests | Operate | Owner | Run the test suites; step one question through the pipeline | Test results per pipeline stage, step mode |
