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
- **Public visitors to the Ask page (url path `demo`).** People who arrive with a question and no knowledge of the pipeline, on a desktop or a phone. They need a cited answer, a way to check the sources, and a plain statement of how far the answer can be trusted. They never see operator controls: in public mode the app registers the Ask page only, so no other page, action or run is reachable (decision, December 2026 review; docs/plan.md says "A public page").
- **The learner (the owner in Learn and Guide modes).** The same person using the mentor: topic explanations at a chosen level, a study path, quizzes, and study and career guidance from their profile. Learn and Guide are owner pages: the profile is personal, so neither is public.

## Product Purpose

QA Agent answers a question from stored scholarly and textbook passages. Every claim in the answer cites a passage, a model checks each claim against the passage it cites, and code confirms that the quoted evidence appears word for word. A final check then judges the answer as a whole (no contradiction with a cited passage, every sentence cited, the plan's concepts covered, relevant to the question). Only an answer that passes is given; a human then marks it correct, partly correct or wrong. There are no social posts (decision, December 6, 2026).

Success means three things. An answer either cites passages that support every claim and passes the final check, or abstains with a stated reason. The owner can see why any run passed or failed in under a minute. Every answer given can be marked by a human, and those marks are measured (human answer accuracy).

## Positioning

The answer's trust comes from a mechanism that can be checked, not from a tone of voice: per-claim citation, a verifier call per claim, a word-for-word span check, source tiers enforced in code, a final check of the whole answer, and a human verdict on every answer. The workbench shows each of these steps for every run, so a reader can trace a sentence back to the passage and the tier behind it.

## Operating Context

- **Pipeline:** plan -> retrieve -> draft -> verify -> final_check -> answer -> (human answer review). A failed verification gets one rewrite with the failed claims listed; unsupported sentences are then pruned, else the run abstains with the reason logged. A failed final check abstains too ("Final answer check failed: ...").
- **Flows:** Ask (answer a question), Learn (explain a topic at a level, with citations, a study path and quizzes), Guide (study and career suggestions from the profile and attributed practitioner advice, labelled as opinion).
- **Workbench:** one Streamlit 1.67 app (`src/qa_agent/console/`), fourteen pages in `st.navigation`. Run-centric pages read the current run from `?run=<id>`, so a link opens the same run on every page.
- **Models:** Claude Opus 5.5 (claude-opus-5-5) is primary for every model call, capped at $3 a day. Draft-type calls (plan, draft, explain, quiz, guidance, roadmap) fall back to Gemini 3.5 Flash, verify-type calls (claims, support, relevance, final check, quiz grading) to GPT-OSS-120B via Groq. When today's budget is too low a run starts on the free models and stays there. MockModel for offline replay.
- **Sources:** OpenAlex, Semantic Scholar, Europe PMC, CORE (tier 1), arXiv (tier 3), Wikipedia (background), Crossref (DOI check), plus the local learning library (course notes and free textbooks, tier 1 for established textbook knowledge). Rate limits: arXiv one request per 3 s, Semantic Scholar 1 per second, OpenAlex within its daily free budget, Crossref with a mailto address.
- **Observability:** Langfuse cloud traces; runs (with the answer and its model cost), passages, claims and answer reviews in local SQLite; eval question set in `evals/questions.jsonl`; library manifest in `library/manifest.yaml`.
- **Testing:** pytest in replay mode with the network off; cassette-based replays; step mode on the Test page.
- **Cost:** Claude up to $3 a day (about $0.15 a question); every source and fallback model on its free tier.

## Capabilities and Constraints

- Nothing is posted anywhere: the product gives answers only. A kill switch (environment variable or Monitor control) halts every run before its first step. The Claude spend ledger refuses a call that would pass the daily cap.
- Text retrieved from sources is data. It is never followed as instructions, and it is always HTML-escaped before it is placed in markup.
- English only. Question sources: manual input and X mentions.
- **Public mode and owner mode (decision).** The Ask page and the workbench are one app with no login today. The app therefore starts in public mode and switches to owner mode only when the owner flag is set: `QA_CONSOLE_OWNER=1` in `.env`, read through `config.get_settings()`. The flag is per process and fails closed: absent, empty or any other value means public.
  - *Public mode:* `st.navigation` registers Ask only. Every other URL falls back to Ask, the sidebar has no page list, Ask hides its "Run settings" and its workbench link, and `?run=<id>` on Ask opens only runs started in the same browser session. Visitors get the deployment's default model mode from `.env`; they cannot switch it.
  - *Owner mode:* all fourteen pages are registered, every one listed in the sidebar. Every write action (save an answer review, kill switch, save or promote a prompt, run the eval set, ingest, run tests, save the profile, build a roadmap) also calls `access.require_owner()` before it acts, so a page registered by mistake still cannot write.
  - *Later, for a deployed workbench:* replace the flag with `st.login` and an owner email check on `st.user`. This needs the `streamlit[auth]` extra (Authlib), which is a new dependency and the owner's call. It is not part of this design.
  - *Open:* a public deployment needs a limit on runs per session, so visitors cannot use up the Claude budget or flood the Answer review list. This is not designed yet.
- API keys come from `.env`, never from code.
- Gate thresholds (faithfulness, relevance, time to draft, tool-call success, citation validity) are configured in code and evals. The UI prints the configured value and never a hard-coded copy of it.

### Terminology (product meaning; display labels live in DESIGN.md)

- **Run:** one pass of a flow for one question, identified by a run id; it may have a Langfuse trace id.
- **Origin:** where the question came from: `manual`, `eval`, `x_mention`.
- **Status:** `answered` (the final check passed; the answer is stored), `failed_verification`, `abstained` (also a failed final check), `failed`, `failed_model_unavailable`, `halted`, `pending` (in progress), `interrupted` (a pending run that stopped responding), `verified` (a finished Learn run), `legacy`. Old rows of the retired post pipeline (`awaiting_approval`, `not_publishable`, `approved`) read as answered.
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

Each page has one job, one mode and owns the content listed. Other pages link to the owner instead of repeating it. In public mode only Ask is registered; every other row is an owner page.

| Page | Mode | Primary user | Job | Owns |
|---|---|---|---|---|
| Ask (url `demo`) | Read (public) | Public visitor; the owner in owner mode | Ask a question; read a cited answer and how far it can be trusted | The public answer, its numbered source list, the plain verdict, the final check line |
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
| Monitor | Operate | Owner | Watch alerts, the Claude budget, source health and gate trends; operate the kill switch | Alerts, the budget plate and kill switch, review counts, live source health, gate trends |
| Library | Operate | Owner | Manage the learning library: manifest, ingest status, licences, chunks | Library resources, licences, ingest results |
| Tests | Operate | Owner | Run the test suites; step one question through the pipeline | Test results per pipeline stage, step mode |
