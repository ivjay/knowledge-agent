---
name: QA Agent
description: The workbench and public Ask page of a question-answering agent whose every claim cites a stored passage and passes a model check, whose whole answer passes a final check, and whose every answer a human marks correct, partly correct or wrong.
colors:
  paper: "#F6F1E7"
  manila: "#ECE4D4"
  manila-deep: "#E2D8C3"
  ink: "#1E1A15"
  ink-press: "#221E19"
  ink-soft: "#6A6056"
  ink-disabled: "#8A8073"
  rule: "rgba(128, 112, 88, 0.30)"
  rule-strong: "rgba(128, 112, 88, 0.55)"
  rule-control: "#93887A"
  link: "#2A5A86"
  pencil: "#C8502E"
  pencil-text: "#A33D1C"
  tier-1: "#2E5E8C"
  tier-2: "#6B4C93"
  tier-3: "#9C4626"
  tier-background: "#6F665C"
  supported: "#2A6F47"
  contradicted: "#B33A26"
  not-found: "#8F5A0E"
  pending: "#6F665C"
  chart-neutral-2: "#8C8275"
  sidebar: "#1C1915"
  sidebar-raised: "#2A2620"
  sidebar-text: "#EDE5D6"
  sidebar-muted: "#9E978D"
  sidebar-pencil: "#E07A5A"
  night-paper: "#1A1712"
  night-manila: "#262118"
  night-manila-deep: "#302A1F"
  night-ink: "#EDE5D6"
  night-ink-soft: "#A89C8C"
  night-rule-control: "#756A5A"
  night-primary: "#3F74A8"
  night-link: "#8DB4DC"
  night-pencil: "#E07A5A"
  night-tier-1: "#7FA9D4"
  night-tier-2: "#B39AD6"
  night-tier-3: "#E08A66"
  night-tier-background: "#A69B8D"
  night-supported: "#6FBF8A"
  night-contradicted: "#E0735F"
  night-not-found: "#D9A441"
  night-chart-neutral-2: "#8F8576"
  night-sidebar: "#121009"
typography:
  display:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "2.25rem"
    fontWeight: 500
    lineHeight: 1.05
    letterSpacing: "-0.015em"
  headline:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "1.75rem"
    fontWeight: 400
    lineHeight: 1.15
    letterSpacing: "-0.01em"
  title:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "1.25rem"
    fontWeight: 500
    lineHeight: 1.2
    letterSpacing: "-0.01em"
  deck:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "1.0667rem"
    fontWeight: 400
    lineHeight: 1.4
  reading:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "1.1333rem"
    fontWeight: 400
    lineHeight: 1.55
  evidence:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.4
  figure:
    fontFamily: "Newsreader, Georgia, 'Times New Roman', serif"
    fontSize: "1.6rem"
    fontWeight: 400
    lineHeight: 1.15
    letterSpacing: "-0.01em"
    fontFeature: "'tnum' 1, 'lnum' 1"
  body:
    fontFamily: "'Fira Sans', 'Segoe UI', system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.5
  small:
    fontFamily: "'Fira Sans', 'Segoe UI', system-ui, sans-serif"
    fontSize: "0.8667rem"
    fontWeight: 400
    lineHeight: 1.45
  label:
    fontFamily: "'Fira Sans', 'Segoe UI', system-ui, sans-serif"
    fontSize: "0.8rem"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "0.02em"
  stamp:
    fontFamily: "'Fira Sans', 'Segoe UI', system-ui, sans-serif"
    fontSize: "0.8rem"
    fontWeight: 600
    lineHeight: 1.15
    letterSpacing: "0.06em"
  mono:
    fontFamily: "'Fira Mono', ui-monospace, Consolas, monospace"
    fontSize: "0.8rem"
    fontWeight: 400
    lineHeight: 1.4
rounded:
  none: "0px"
  hair: "2px"
  stamp: "3px"
  pill: "999px"
  round: "50%"
spacing:
  3xs: "0.25rem"
  2xs: "0.5rem"
  xs: "0.75rem"
  sm: "1rem"
  md: "1.5rem"
  lg: "2rem"
  xl: "3rem"
components:
  button-primary:
    backgroundColor: "{colors.ink-press}"
    textColor: "{colors.paper}"
    typography: "{typography.body}"
    rounded: "{rounded.hair}"
    padding: "0.5rem 1rem"
    height: "2.5rem"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.hair}"
    padding: "0.5rem 1rem"
    height: "2.5rem"
  input-field:
    backgroundColor: "{colors.manila}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.hair}"
    padding: "0.5rem 0.75rem"
  table-header:
    backgroundColor: "{colors.manila}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
  readout-tile:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.figure}"
    padding: "0.5rem 0 0.5rem"
  stamp-tier-1:
    backgroundColor: "{colors.tier-1}"
    textColor: "{colors.paper}"
    typography: "{typography.stamp}"
    rounded: "{rounded.stamp}"
    padding: "0.25rem 0.5rem"
  stamp-tier-2:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.tier-2}"
    typography: "{typography.stamp}"
    rounded: "{rounded.stamp}"
    padding: "0.25rem 0.5rem"
  stamp-tier-3:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.tier-3}"
    typography: "{typography.stamp}"
    rounded: "{rounded.stamp}"
    padding: "0.25rem 0.5rem"
  stamp-background:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.tier-background}"
    typography: "{typography.stamp}"
    rounded: "{rounded.stamp}"
    padding: "0.25rem 0.5rem"
  tier-pill:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.tier-1}"
    typography: "{typography.stamp}"
    rounded: "{rounded.pill}"
    padding: "0.1rem 0.5rem"
  id-chip:
    backgroundColor: "{colors.manila}"
    textColor: "{colors.ink}"
    typography: "{typography.mono}"
    rounded: "{rounded.hair}"
    padding: "0.1rem 0.4rem"
  verdict-supported:
    textColor: "{colors.supported}"
    typography: "{typography.label}"
  verdict-contradicted:
    textColor: "{colors.contradicted}"
    typography: "{typography.label}"
  verdict-not-found:
    textColor: "{colors.not-found}"
    typography: "{typography.label}"
  state-chip:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.pencil-text}"
    typography: "{typography.label}"
    rounded: "{rounded.hair}"
    padding: "0.1rem 0.5rem"
  state-chip-killed:
    backgroundColor: "{colors.contradicted}"
    textColor: "{colors.paper}"
    typography: "{typography.label}"
    rounded: "{rounded.hair}"
    padding: "0.1rem 0.5rem"
  stamp-tier-1-night:
    backgroundColor: "{colors.night-tier-1}"
    textColor: "{colors.night-paper}"
    typography: "{typography.stamp}"
    rounded: "{rounded.stamp}"
    padding: "0.25rem 0.5rem"
  state-chip-killed-night:
    backgroundColor: "{colors.night-contradicted}"
    textColor: "{colors.night-paper}"
    typography: "{typography.label}"
    rounded: "{rounded.hair}"
    padding: "0.1rem 0.5rem"
  focus-ring:
    textColor: "{colors.ink-press}"
  focus-ring-night:
    textColor: "{colors.night-ink}"
  focus-ring-sidebar:
    textColor: "{colors.sidebar-text}"
---

# Design System: QA Agent

All rem values assume Streamlit's root size of 15 px (`theme.baseFontSize = 15`), so 1rem = 15 px and 0.8rem = 12 px. The YAML above is the authority for every value. The prose explains where each value is used and why. Implementation lives in three files: `.streamlit/config.toml` (large surfaces, widgets, alerts, chart palettes), `src/qa_agent/console/assets/paper_ink.css` (the `.pi-*` classes and a few verified `data-testid` hooks) and `src/qa_agent/console/ui.py` (one helper per component, with all data escaped inside the helper).

## Overview

**Creative North Star: "The Evidence Desk"**

A reader's desk at a careful newspaper: cream paper, black ink, a few rubber stamps, a proofreader's marks in the margin. Every visual device on the desk records something about the evidence: where a passage came from (the provenance stamp), whether a claim held up (the verdict mark), how far a run got (the rail), what a human made of the answer (the verdict mark on Answer review). The desk is tidy because the work on it is checked. Nothing is ornament; if a device does not record a fact about the evidence, it is not on the desk.

The workbench is an Operate surface: the owner opens it to finish a task (mark an answer, find why a run failed, compare two eval runs), so scanability, consistency and fixed positions come before expression. The brand lives in the details: the serif for the evidence's own words, the stamps, the double rule under each page title, the ink sidebar. The Ask page (url path `demo`; called Demo in older notes), and the Learn and Guide answers, are Read surfaces: a narrow measure, a serif answer, its sources numbered directly beneath it, and the machinery folded away. Ask is also the only page a public visitor can reach: in public mode the app registers nothing else (see Navigation, Public and owner mode).

**Product change, December 6, 2026.** The agent gives answers only: compose, approve and publish are gone, and with them the galley, the approval stamp, the padlocked publish station, the lock plate's publish target and daily cap, and the "Dry run" chip. The rail has five stops ending at the final check; Review became Answer review (a verdict per answer); the Monitor plate became the budget plate (today's Claude spend against its cap); the state chip shows the kill switch or the Claude budget. The review notes below keep their history; where they name a retired component, this paragraph wins.

The world works in light (the day desk, the default, chosen for long reading in daylight) and dark (the night desk). Both are maintained; neither is decoration.

**Key Characteristics:**
- Cream paper and black ink, with a fixed set of semantic inks that only ever encode tier, verdict or run outcome.
- Newsreader for the evidence's words and page titles; Fira Sans for the interface; Fira Mono for identifiers and counts only.
- Flat surfaces, hairline rules, square-cut corners (2 px), no shadows, nothing rotated.
- Provenance stamps, verdict marks, the claims ledger, the pipeline rail and gate readouts as the signature components.
- One home per fact: each page owns one kind of information and links to the rest.

### What the December 2026 review kept, changed and why

**Kept.** The palette and both themes; the three typefaces; the ink sidebar; the provenance stamps with their signal bars and border styles (tier is encoded by fill, border style and bar count, not colour alone); the proofreader's verdict marks; the claims ledger with its quoted evidence spans; the galley with its character count; the seven-station pipeline rail with the padlocked publish station; gate readout tiles with a gauge and gate tick; the run header; the empty state; the double rule under the page title. These are authored for this product and carry meaning a generic dashboard could not.

**Changed.**
1. *Contrast.* Every caption, gate line and disabled control measured 2.3 to 2.5:1. All text now uses `ink-soft` (5.45:1) or darker, the size floor rises from 10.8 px to 12 px, and widget borders use `rule-control` (3.09:1).
2. *Costume out, meaning in.* Rotation, the Latin "imprimatur", the caution-tape hatching on a normal-state plate, and the metaphor words in copy ("desk", "station", "rail", "galley") go. The shapes stay; the words become plain English. The metaphor is the design's, not the reader's vocabulary.
3. *The eyebrow kicker goes.* The "SECTION · Page" line above every title is removed; the safety state it carried moves to a state chip on the title row.
4. *Caps go, except in stamps.* Small uppercase labels on tiles, nav groups, ledger heads and verdict marks become sentence case. Uppercase stays inside stamps, where it belongs to the rubber-stamp form.
5. *One-sided bars go.* Alerts, the galley, quotations, the aside and the active nav link lose their left bars. Quotes are marked by quotation marks and italics; boxes get full borders or tints.
6. *Repetition goes.* The safety claim appeared four or five times per screen and the same score three times per run. Each fact now has one home and one wording.
7. *Data display gets rules.* One status vocabulary, fixed number formats, a manila table header (the ink header hid row-selection checkboxes at 1.02:1), no read-only checkbox columns, Altair as the single chart engine, and semantic inks kept out of plain chart series.
8. *The Demo becomes a reading page.* Operator chrome, ids and jargon move behind "How this answer was checked"; cited sources appear as a numbered list under the answer.
9. *A public boundary, not a collapsed sidebar.* Collapsing the sidebar hid the workbench but left Approve, the kill switch, Promote, the eval runner, ingest and tests one drawer-tap away. Public mode now registers Demo only, and every write action checks for the owner.
10. *Only what Streamlit can build.* Rules that needed CSS to hide dataframe columns, swap widgets by viewport or resize a private button testid are gone. Phone layouts come from column order, `st.columns` stacking and fixed widget widths.

## Colors

A restrained palette: paper, manila and ink carry almost every pixel, and seven semantic inks appear only where they encode a fact.

### Primary
- **Letterpress Ink** (`ink-press`): primary buttons, focus rings, toggles, sliders, checkboxes. One primary button per view.
- **Desk Ink** (`ink`): all body text, headings, table text, the 2 px rule above readout tiles and ledgers, the rail's finished stations.

### Secondary
- **Red Pencil** (`pencil` for marks and rules, `pencil-text` when read as text): the state chip (the Claude budget), calls in flight on the budget meter, the gate rule on charts, the text selection tint, and the "aside, not evidence" label. Never a button fill, never a chart series.

### Semantic inks (encodings only)
- **Tier inks:** `tier-1` stamp blue (tier 1, scholarly literature and textbooks), `tier-2` registry violet (tier 2, published fact-checks), `tier-3` terracotta (tier 3, preprints), `tier-background` graphite (background, Wikipedia).
- **Verdict and outcome inks:** `supported` green (supported claim; answered, explained; a "correct" answer verdict), `contradicted` red (contradicted claim; failed verification, error, interrupted, kill switch on; a "wrong" answer verdict), `not-found` ochre (no evidence found; abstained, halted, Claude budget used for today; a "partly correct" answer verdict), `pending` graphite (unchecked; in progress, legacy).
- **Link** (`link`): links only, always underlined. It sits close to `tier-1`, so a link is identified by its underline, never by hue.

### Neutral
- **Paper** (`paper`): the page ground.
- **Manila** (`manila`): inputs, table headers, id chips, code, hover rows.
- **Manila Deep** (`manila-deep`): non-text fills only (pressed rows, a selected segment). Muted or semantic text never sits on it.
- **Ink Soft** (`ink-soft`): all secondary text: captions, gate lines, labels, axis labels, table secondary values.
- **Ink Disabled** (`ink-disabled`): the label of a disabled control, used only where a control is genuinely unavailable (see Components).
- **Rules:** `rule` (decorative hairlines between rows), `rule-strong` (section rules, the double rule under a title), `rule-control` (the border of every input, select, button-secondary and expander, so a control is visible against paper).
- **Chart Neutral 2** (`chart-neutral-2`): the second neutral series in a chart, after `ink`.
- **Sidebar:** `sidebar` (the ink spine, the same in both themes), `sidebar-raised`, `sidebar-text`, `sidebar-muted` (the 62% cream mix, 6.06:1), `sidebar-pencil` (the active page marker in the sidebar).

### Measured contrast (WCAG 2.2, computed from the hex values)

| Foreground | On paper | On manila | Use |
|---|---|---|---|
| ink | 15.37 | 13.69 | text |
| ink-soft | 5.45 | 4.86 | secondary text |
| link | 6.42 | 5.72 | links |
| pencil-text | 5.75 | 5.13 | state chip, labels |
| tier-1 / tier-2 / tier-3 / tier-background | 6.03 / 6.06 / 5.62 / 5.00 | 5.37 / 5.39 / 5.01 / 4.45* | stamps |
| supported / contradicted / not-found | 5.39 / 5.25 / 5.13 | 4.80 / 4.68 / 4.57 | marks, readouts |
| rule-control | 3.09 | 2.75 | control borders (non-text, 3:1 on paper) |
| chart-neutral-2 | 3.35 | 2.99 | chart marks (non-text) |
| ink-disabled | 3.44 | 3.07 | disabled labels (exempt, never informative) |
| paper on ink-press | 14.71 | | primary button label |
| paper on tier-1 | 6.03 | | solid T1 stamp |
| paper on contradicted | 5.25 | | killed state chip |

\* `tier-background` on manila is 4.45:1: background stamps and pills sit on paper, never on manila.

Night desk, on `night-paper` / `night-manila`: night-ink 14.28 / 12.78; night-ink-soft 6.64 / 5.94; night-link 8.25 / 7.38; night-pencil 6.04 / 5.41; night-tier-1 7.26; night-tier-2 7.24; night-tier-3 6.80; night-tier-background 6.55; night-supported 8.08; night-contradicted 5.78 / 5.17; night-not-found 7.94; night-rule-control 3.37 / 3.02; night-chart-neutral-2 4.92; white on night-primary 4.91. Sidebar: sidebar-text 13.99, sidebar-muted 6.06, sidebar-pencil 5.92 on `sidebar`; sidebar-text 15.2 and sidebar-pencil 6.43 on `night-sidebar`. `ink-press` on `sidebar` is 1.06, so it is never used inside the sidebar.

Night solid fills. A solid fill at night takes `night-paper` text, never cream: `night-paper` on `night-tier-1` 7.26 and on `night-contradicted` 5.78 (cream measures 2.19 and 2.75 on the same fills and fails). This covers the solid T1 stamp (`stamp-tier-1-night`) and the killed state chip (`state-chip-killed-night`).

### Named Rules

**The Encoding-Only Rule.** A semantic ink appears only where it encodes tier, verdict or run outcome. A bar chart of durations is ink, not tier-1 blue; a "book vs course" split is ink and chart-neutral-2, not blue and green; JSON strings are ink, not supported green.

**The Readable Muted Rule.** Muted text is `ink-soft` at full opacity. Captions are quieter by being smaller, never by being lighter. No text on paper measures under 4.5:1.

**The Night Parity Rule.** Every colour token has a night value, and every new token ships both. A component with a solid semantic fill also ships a night variant whose text is `night-paper`. The sidebar is ink in both themes (`sidebar` by day, the darker `night-sidebar` at night).

## Typography

**Display Font:** Newsreader (with Georgia, Times New Roman)
**Body Font:** Fira Sans (with Segoe UI, system-ui)
**Label/Mono Font:** Fira Mono (with ui-monospace, Consolas), identifiers and counts only

**Character:** a newspaper serif with optical sizes for the words that matter (titles, the answer, claims, evidence quotes, source titles) set against a sturdy humanist sans for every control and label. The pairing says: the evidence is printed; the interface is a tool.

### Hierarchy
- **Display** (Newsreader 500, 2.25rem / 33.75 px, 1.05): the Demo masthead only; it is the page's h1.
- **Headline** (Newsreader 400, 1.75rem / 26.25 px, 1.15): every internal page title (h1), with the 3 px double rule under it.
- **Title** (Newsreader 500, 1.25rem / 18.75 px, 1.2): section headings (h2) and the run header's question.
- **Deck** (Newsreader italic 400, 1.0667rem / 16 px, 1.4): the one-sentence page subtitle under an h1, only where it adds what the title does not say.
- **Reading** (Newsreader 400, 1.1333rem / 17 px, 1.55, max 68ch): answer and explanation prose on Demo, Learn and Guide.
- **Evidence** (Newsreader 400, 1rem, 1.4): claims in the ledger, source titles in reference lists and passage cards. Evidence quotes use the italic at 0.9333rem.
- **Figure** (Newsreader 400, 1.6rem / 24 px, tabular lining numerals): readout and metric values. `metricValueFontSize` matches at 1.6rem.
- **Body** (Fira Sans 400, 1rem / 15 px, 1.5): interface text, table cells, form text.
- **Small** (Fira Sans 400, 0.8667rem / 13 px, 1.45): captions, gate lines, run metadata, help text.
- **Label** (Fira Sans 600, 0.8rem / 12 px, 0.02em, sentence case): readout labels, nav group names, ledger column heads, verdict marks.
- **Stamp** (Fira Sans 600, 0.8rem / 12 px, 0.06em, uppercase): inside provenance stamps only.
- **Mono** (Fira Mono 400, 0.8rem / 12 px, ligatures off): run, trace and passage ids, DOIs, hashes, the budget plate's figures, code.

The scale steps by roughly 1.2 and is fixed in rem, never fluid. On phones (≤640 px) the display drops to 1.75rem and the headline to 1.5rem; every other size holds.

### Named Rules

**The Printed Evidence Rule.** Serif carries the evidence's own words (answers, claims, quotes, source titles) and titles. Sans carries the interface. A button, label, table cell or chart axis is never serif.

**The 12-Pixel Floor.** Nothing renders below 0.8rem (12 px). The old 0.72rem floor is retired.

**The One Caps Rule.** Uppercase lives only inside a stamp. Labels, nav groups, table heads, verdict marks and tile labels are sentence case.

**The Mono-Is-Data Rule.** Fira Mono only for strings a person might copy or compare character by character: ids, DOIs, hashes, counts. Never for model names in prose, never for decoration.

## Layout

**Two page modes.**
- *Operate pages* (Observe, Transform, RAG, Prompts, Evaluations, Datasets, Analyze, Answer review, Monitor, Library, Tests) use Streamlit's wide layout: content spans the main column (about 1,010 px beside the expanded sidebar at 1440).
- *Read pages* (Ask, Learn, Guide) set their content in one keyed container, `st.container(key="pi-read")`, constrained in CSS to `max-width: 48rem` (720 px) and centred, so the answer, rail, seal and readouts share one measure. Do not rely on a second `st.set_page_config(layout=...)` call; the review found it does not switch the layout in 1.67.

**The page skeleton (Operate).** Every Operate page has the same order, so the eye always knows where to look:
1. Title row: the h1 at left, the state chip at right on the same baseline.
2. Deck: one sentence, only when needed.
3. View switch (Datasets only): a `st.segmented_control` that chooses between the page's two views.
4. Run bar (run-centric pages and views only): the run picker in a fixed slot directly under the title (on Datasets, directly under the view switch, and only in the Run records view), then the run header. A page never picks the run twice and never puts the picker mid-page.
5. The page's job, top to bottom in the order the owner decides: alerts, then the decision or primary readout, then the evidence, then history.
6. Hand-off links to the pages that own related content.

On an Operate page a "New run" form is never above the run bar: Observe keeps a collapsed "New run" expander under the run bar for the live step stream. Tests is not run-centric (it has no run bar), so its run controls lead the page.

**The page skeleton (Read).** Read pages (Ask, Learn, Guide) are the stated exception. They have no run bar; the form is the page's first element because asking is the page's job.
1. Title: the masthead on Ask, the title row on Learn and Guide.
2. The form, with "Run settings" as a collapsed expander inside it, last before the submit button (owner mode only).
3. The history slot (Learn only): an "Earlier explanations" selectbox directly under the form, filtered to Learn runs. It is the page's one run picker. A new explanation becomes its current value. Guide keeps its answer in the session and has no history slot.
4. While a run is in progress: the pipeline rail.
5. The result: verdict, prose, then the numbered sources.
6. Collapsed: "How this answer was checked" (or "How this explanation was checked"), which holds the rail once the run is over, the run header and the ledgers.

**Length.** What is open by default fits in four 900 px desktop screens (about 3,600 px). Everything beyond that sits behind a `st.segmented_control` panel switch or a collapsed expander whose body renders only when open (`on_change="rerun"`, then check `.open`). Lists longer than 10 rows are tables, not card stacks.

**One home per fact.** The ownership table in PRODUCT.md (Surfaces and Modes) decides where each list lives. Any other page shows a one-line count and a link: "6 textless records (see Transform)".

**Spacing rhythm.** The spacing scale is `3xs` 0.25rem, `2xs` 0.5rem, `xs` 0.75rem, `sm` 1rem, `md` 1.5rem, `lg` 2rem, `xl` 3rem. Sections are separated by `lg` above the section rule and `2xs` below it (more space above a heading than below). Items inside a group use `2xs`; groups inside a section use `sm`. Readout grids use a `2xs` row gap and a `sm` column gap.

**Grids.** Readout tiles use `repeat(auto-fit, minmax(150px, 1fr))` and are sized so no row holds a single orphan tile: show 3, 4 or 6 tiles, never 5, 7 or 13. Side-by-side panels use `st.columns` with explicit ratios (Answer review: 2:3) and stack under 640 px. Prefer `st.container(horizontal=True)` for button rows.

**Breakpoints.** 900 px (rail sub-lines hide), 640 px (phone: single column, readouts two across, rail vertical, ledger rows become cards). Breakpoints apply only to the `.pi-*` HTML that `ui.py` renders. Streamlit widgets and `st.dataframe` are never hidden, swapped or resized by a media query: Python has no viewport width, and the dataframe is a canvas whose columns CSS cannot reach. Nothing scrolls sideways at 320 px: every grid track that holds text is `minmax(0, 1fr)`, long tokens break with `overflow-wrap: anywhere`, and id chips truncate with an ellipsis.

**Phone.** One layout at every width; the phone gets it by stacking.
- `st.columns` stacks under 640 px, so a two-pane page (Answer review) reads the list, then the answer and its verdict.
- Tables keep every column. The first column is pinned and carries the row's identity, the second its decision (see Tables), so a phone reader sees both before scrolling sideways inside the table.
- Buttons keep the width set in Python at every width. Form submits are `width="content"`. A pair of decision buttons sits in `st.container(horizontal=True)` with both at `width="stretch"`, so they share the row. The 44 px minimum tap height comes from the stable `.st-key-<key>` class of each keyed button, never from a private testid.
- In public mode Ask is the only page, so the sidebar holds no page list and there is no drawer to open.

### Named Rules

**The Fixed Slot Rule.** On an Operate page the run picker sits in the same place on every run-centric page: under the title, above everything else (on Datasets, under the view switch). On a Read page the only picker is Learn's "Earlier explanations", directly under the form.

**The Four Screens Rule.** Default-open content stops at about four desktop screens; the rest is one click away, rendered only when opened.

## Elevation & Depth

Flat. There are no shadows. Depth is tonal and ruled: paper is the ground, manila marks a surface you type into or read as a document (inputs, table headers), and hairline rules separate rows and sections. Focus is the only lifted state: a 2 px outline with a 2 px offset on every focusable element. On paper it is `ink-press` (night: `night-ink`). Inside the sidebar, which is ink in both themes, it is `sidebar-text` (13.99:1 on `sidebar`, 15.2:1 on `night-sidebar`); `ink-press` there would measure 1.06:1 and vanish. Scope the sidebar rule to `[data-testid="stSidebar"]` so the nav links get it. The stamps' inner double rule is drawn with inset box-shadows; that is line work, not elevation.

### Named Rules

**The Flat Desk Rule.** No `box-shadow` for depth, no blur, no glass, no gradients. A surface is distinguished by tone (paper or manila) or by a full 1 px rule.

## Shapes

Square-cut paper. Controls, cards, chips and inputs use a hair radius (2 px) so nothing reads as a bug, and nothing reads as soft. Stamps use 3 px with a double rule. The compact tier pill in dense lists is the only full pill (999 px). Circles are reserved for the rail's stops and the Ask verdict seal.

Borders are full or absent. A box never carries a bar down one side.

Nothing is rotated. Stamps and the seal sit upright.

### Named Rules

**The Upright Rule.** No `transform: rotate()` anywhere. A stamp's authority comes from its double rule and its words, not from a tilt.

**The Full Border Rule.** No one-sided border, inset bar or pseudo-element bar on a box, in any colour or state: not on alerts, not on the active nav link, not on quotes. Use a full border, a tint or a leading mark.

## Components

Each component maps to one helper. Every helper escapes its data with `html.escape` inside itself; call sites pass raw text and never pre-escape. Truncate the raw string first, then escape (never slice escaped text).

### Buttons and forms
- **Shape:** hair radius (2 px), 2.5rem tall, 44 px minimum tap height under 640 px (through the button's `.st-key-<key>` class).
- **Width:** set in Python and the same at every width. Form submits use `width="content"`; a pair of decision buttons uses `width="stretch"` in a horizontal container.
- **Primary** (`button-primary`): `ink-press` fill, paper label (night: `night-primary` with white, 4.91:1). One per view, the action the page exists for: "Get a cited answer" (Ask), "Explain topic" (Learn), "Get guidance" (Guide), "Save and next" (Answer review), "Run tests" (Tests), "Run eval set" (Evaluations).
- **Secondary** (`button-secondary`): paper fill, ink label, 1 px `rule-control` border. Reject, Next, Stop, Clear.
- **Hover / focus / active:** hover darkens the border to `ink` over 120 ms; focus shows the 2 px outline; active (pressed) fills manila. Disabled uses `ink-disabled` on paper and appears only when an action is genuinely impossible (Previous on the first row of a list), with the reason in a caption beside it when it is not obvious.
- **Forms:** a question field and its button live in `st.form(..., border=False)` with `st.form_submit_button`. The button is always enabled; an empty submit shows an inline error under the field ("Type a question first"). This removes the lost first tap on phones and the faded 2.48:1 "disabled" primary.
- **Labels:** a verb and an object, sentence case, Material Symbols icons (`:material/...:`) only where they add recognition.

### Title row and state chip (`ui.page_header`, replaces `ui.kicker`)
- The h1 (Headline) with the 3 px double rule under it; the state chip right-aligned on the same row; the optional deck under the rule.
- **State chip** (`state-chip`): one per screen, the only place the run state is shown on internal pages. While Claude answers first it reads "Claude $0.42 of $3.00" (today's spend against the cap) in `pencil-text` with a 1 px pencil border; once today's headroom is below the run reserve it reads "Claude budget used · free models" in `not-found`; "Free models" when Claude is off; "Offline models" when mock models are on. When the kill switch is on, it becomes `state-chip-killed` ("Kill switch on", paper on contradicted; night: `state-chip-killed-night`, night-paper on night-contradicted) on every page, not only Monitor.
- No eyebrow above the title. The nav already says where the page sits.

### Masthead (`ui.masthead`, Ask only)
- An `<h1 class="pi-title">QA Agent</h1>` in Display, the 3 px double rule, and one plain sub-line in Small: "Answers research questions from cited papers and textbooks. Every claim is checked against the passage it cites." No strap line of capitals, no "Evidence desk".
- The sub-line is the one place on Ask that states the checking rule; the verdict sentence states what happened to this answer. Neither is repeated elsewhere on the screen.

### Section head (`ui.section`)
- Title (h2) on a `rule-strong` hairline, optional caption in Small `ink-soft`. A caption states a rule the reader needs (a gate, a formula, a filter, a window); it never describes layout or sort order.

### Run bar and run header (`runs.run_picker` + `runs.run_header`, wrapped as one `runs.run_bar()`)
- Picker: a selectbox whose options read "3 Dec 2026, 10:01 · How does binary search work? · Answered", using the status label map. Pages filter it to the runs they can show (Learn: Learn runs only).
- Header: the question in Title; one metadata line in Small whose segments are each `white-space: nowrap` (run id chip, status mark, started, took, trace chip) so lines break between segments, never inside a date.
- The header never appears on a page whose content is not the run (Evaluations shows it only when the run's origin is eval).

### Pipeline rail (`ui.pipeline_rail`)
- Five stops (plan, retrieve, draft, verify, final check) joined by a hairline; done = filled ink dot, active = tier-1 ring with a pulse while running, verified = filled supported dot, failed = filled contradicted dot, skipped = dashed ring. Labels in Label (sentence case), sub-lines in Small. Vertical list under 640 px.
- *Operate pages:* each sub-line says one fact that no tile, table or sentence on the same screen repeats ("12 kept of 34", "rewritten once").
- *Read pages:* sub-lines are status words only, no counts: "Done", "Running", "Waiting", "Skipped", "Failed". The rail shows while a run is in progress. When the run ends it moves into "How this answer was checked" and the result takes its place.

### Provenance stamp (`ui.stamp`, `ui.tier_badge`)
- **Stamp** (`stamp-tier-*`): uppercase Stamp type with signal bars. Tier 1 solid fill with a paper ring gap (night: `stamp-tier-1-night`, night-paper text on night-tier-1); tier 2 outlined double rule; tier 3 dashed; background dotted. Encoded by fill, border style and bar count as well as colour.
- **Wording, one everywhere (stamp text = table text = legend text):** "T1 · Scholarly", "T1 · Textbook", "T2 · Fact-check", "T3 · Preprint", "Background". Add "Peer-reviewed" as a second line only when the record's type or venue says so. The source name (OpenAlex, CORE, Library) sits beside the stamp in Small.
- **Tier pill** (`tier-pill`): the compact single-line version for dense lists. On paper only.

### Verdict mark (`ui.mark`, `ui.verdict_badge`) and status mark (`runs.status_badge`)
- A proofreader's glyph (✓ supported, ✕ contradicted, ? not found, … pending) in Fira Mono 700 followed by the word in Label, sentence case, in the verdict ink. The glyph and the word always appear together, so colour is never the only signal.
- Status marks use the status label map below and the outcome inks.

### Claims ledger (`ui.verdict_ledger`, `ui.claim_row`)
- A table with a 2 px ink rule on top: number (Mono, `ink-soft`), claim (Evidence), verdict mark, evidence span (Evidence italic in `ink-soft`, inside real quotation marks, no left rule). Tally at the head right: "4 supported · 0 contradicted · 0 not found".
- Missing evidence: "No evidence span" in Label, `not-found` ink, with a dashed full border around the cell content.
- Evidence spans are shown whole. If a span must be shortened, cut at a word boundary and end with "…" inside the closing quote.
- Under 640 px each row becomes a card: number, claim, mark, quote.

### Reference list (`ui.reference`)
- A numbered bibliography: [n] in Mono, the source title in Evidence, then stamp · venue · year · DOI chip · citation count in Small. Each row has an anchor id (`ref-n`) so [n] in the answer links to it.
- On Ask it sits directly under the answer and lists only the cited records. On Answer review it follows the claims ledger as "Passages the answer cites", each [n] of the answer linking to its row.

### Passage card (`ui.passage_card`)
- Header line (tier pill, source, passage id chip, "Used in draft" mark), title in Evidence, quote in Evidence italic, score at right in Mono Small (never a 1.4rem serif figure). The grid always emits a score cell ("—", "not ranked") so every card keeps the same layout; title and header are pinned to column 1. Grid tracks are `minmax(0, 1fr) auto`.
- Used as the detail pane for a selected row (RAG) or as an entry in Datasets; never as a 34-card stack that repeats a table.

### Answer review (`_pages/review.py`)
- Two panes, 2:3. Left: "Show" (Waiting · n / Reviewed · n) and "Include eval runs · n" on one row, then the list as a compact dataframe (Question pinned; Age and Origin in Waiting; Verdict, Reviewed and Origin in Reviewed) with Previous and Next. Right: the question and run line, the answer in Reading with [n] links (`ui.prose`), the readouts (faithfulness, relevance, completeness, all cited), then "Your verdict": the newest verdict when there is one ("Marked wrong by owner · 3 Dec 2026, 10:01" as a verdict mark, its note in Small), a segmented control Correct / Partly correct / Wrong, a note, and the primary "Save and next" (Waiting) or "Save verdict" (a run already marked). Then the claims ledger, the passages the answer cites, the models line and the hand-off links.
- Verdict inks (`ui.review_mark`): correct `supported`, partly correct `not-found`, wrong `contradicted`, each with its word.
- Save checks owner mode, writes the verdict, toasts "Saved · Partly correct: <question>" and opens the next waiting answer in the same row, with an empty form. A run with no answer says "No answer to review" with the run's reason, and offers no verdict.

### Verdict seal (`ui.seal`, Ask only)
- An upright double-ring circle, 7.5rem across (6.5rem on phones), sized from its text so nothing clips. One word in Title ("Verified", "Abstained", "Not verified") and one line in Small ("4 of 4 claims supported" / "Not enough evidence" / "Claims did not hold up"). No score inside it, no curved text.
- It replaces, on Ask, the tile row and the evidence-mix strip. It is the one emblem of the public answer, and its line is the only place on the screen that counts claims.

### Ask answer block (`ui.answer_block`, Ask only)
One count per fact: the seal counts claims, the "Sources cited" heading counts sources, the expander label counts retrieved passages. The verdict sentence and the rail carry no counts.

| State | What shows under the form |
|---|---|
| Empty submit | "Type a question first" under the field. Nothing else changes. |
| In progress | The rail with status words. No seal yet. |
| Answered (`answered`; old `awaiting_approval`, `not_publishable`, `approved` rows too) | Verdict row: the seal at left and one sentence at right ("Each claim was checked against the passage it cites."). Then the answer in Reading with [n] links, one Small line with what the final check found ("Final check: completeness 1.00 (5 of 5 concepts) · no contradictions · every sentence cited"), "Sources cited · 3" as a reference list, "All passages retrieved (34)" collapsed, "How this answer was checked" collapsed. |
| Final check failed (`abstained`, reason "Final answer check failed: …") | The seal ("Abstained", line "Final check failed") and "Every claim was supported, but the answer as a whole did not pass the final check, so it is not shown." |
| Abstained (`abstained`) or not verified (`failed_verification`) | The seal ("Abstained" / "Not verified") and one sentence with the reason in plain words ("The passages found did not support an answer to this question." / "The answer was rewritten once and its sources still did not support every claim, so it is not shown."). In place of the answer and the reference list, one Small line says what was searched ("Searched OpenAlex, Semantic Scholar, Europe PMC and CORE."). No empty answer box and no empty list. "How this answer was checked" holds the draft's claims ledger. |
| Model unavailable (`failed_model_unavailable`) | No seal. `st.error(title="The answer could not be written", icon=":material/cloud_off:")` with "The drafting model did not respond. No answer was given. Try again in a few minutes." The question stays in the field, so a retry is one tap. |
| Error, interrupted or halted (`failed`, `interrupted`, `halted`) | No seal. `st.error` (halted: `st.warning`) with a title naming what happened ("The run stopped before an answer was ready", "Answering is paused") and "No answer was given." Run ids appear only inside "How this answer was checked". |

- **Replay label.** When offline replay produced the answer, the verdict row starts with a "Recorded answer (offline replay)" label in Label type, `pending` ink, inside a 1 px dashed `pending` border. It is part of the verdict block, visible without opening anything (Principle 5).
- **Order at 390x844 after a run.** Masthead, form, verdict row, answer. The rail and "Run settings" are not between the form and the answer, so the answer starts on the first screen.

### Readout tiles (`ui.gate_readouts`, `ui.stat_tile`) and metric row (`ui.metric_row`)
- A 2 px ink rule above, Label, Figure value, a 3 px gauge with a gate tick for gated metrics, the gate line in Small ("gate ≥ 0.95"). Pass colours the value and gauge `supported`; fail colours them `contradicted`.
- Tiles show measured values only. An unmeasured metric is listed in one Small line under the grid ("Not measured in this eval run: abstention accuracy, …"), never a "—" tile, and never a 0.
- A tile never restates a number shown in the table, rail or sentence next to it. Two tiles with the same value merge into one.
- Failing gates come first, at the start of the row.
- `st.metric` values match the readout figure (1.6rem) and keep that size on phones.

### Identifier chip (`ui.ident`)
- Mono on manila, hair radius, a small sentence-case kind prefix ("Run", "Trace", "Passage", "DOI"). Run ids show 8 characters; passage ids 12. Chips have `max-width: 100%` with an ellipsis; a link chip shows host and path ("en.wikipedia.org › Binary_search"), with the full URL in `title`.

### Empty state (`ui.empty_state`)
- A dashed full border, a serif title that names what is missing, and one line that teaches the next step ("No explanations yet. Pick a topic above and press Explain topic.").

### Aside (`ui.aside`, Learn only)
- Evidence italic, indented by `md`, with a byline in Label: "Observant · aside, not evidence" in `pencil-text`. No left rule, no humour dots.

### Budget plate (`ui.budget_plate`, Monitor only)
- A flat plate: Claude today ("$0.42 of $3.00", in the Figure serif), In flight, Left today, Answers first ("claude-opus-5-5, then the free model" or why the free models answer), Draft model and Verify model (the chains a run started now would use: "Claude Opus 5.5, then gemini-3.5-flash"), Last run (the models that answered the newest ask run, read from its steps, or "Not recorded"), Kill switch. Under them a 6 px meter: spent in `ink`, in flight in `pencil`, against the cap, and one Small line on how the UTC day's budget works (or why the ledger could not be read). Hatching appears only in the killed state, around a `contradicted` border. The plate is not rendered in the sidebar.
- Monitor's order: Alerts (kill switch; the Claude budget when it is used up or unreadable; failed tool calls of live runs only; failing gates), Budget and safety (the plate and the kill switch toggle), Answer review (a link with the waiting count, human answer accuracy and the verdict counts), Source health (per source over the live runs of the last 7 days: calls, success, errors, rate limited, timeouts, skipped, the last error), Gates, Outcomes, Trends, Recent runs.

### Alerts (native `st.error`, `st.warning`, `st.info`, `st.success`)
- Always with `title=` and an icon; full 1 px border in the alert's ink, no left bar. An alert's title says the fact and the count; its body says the breakdown. Tool errors: `title="6 of 16 tool calls failed"`, body "TimeoutError (10 s) · Semantic Scholar 2, Europe PMC 3, CORE 1". Rendered by one helper, `ui.tool_error_alert`, only when the count is above zero.

### Navigation (`st.navigation`, `console/nav.py`)
- **Public and owner mode** (`console/access.py`). `access.is_owner()` is true only when `QA_CONSOLE_OWNER=1` comes through `config.get_settings()`; anything else means public, so the app fails closed. In public mode `app.py` passes `st.navigation` a list holding only Ask: no other page is registered, a URL for one falls back to Ask, and no `st.page_link` to an owner page is rendered (an unregistered target would raise). Ask hides "Run settings" and "Open this run in the workbench", and opens `?run=<id>` only for runs started in the same session. Every write handler calls `access.require_owner()` first. `st.login` with an owner check on `st.user` is the later route for a deployed workbench; it needs the `streamlit[auth]` extra, which is the owner's call.
- **Toolbar.** `client.toolbarMode` stays `auto` in the repo's `config.toml`, so the owner keeps Rerun and Clear cache locally. On a non-localhost deployment `auto` already gives viewers the minimal menu. A deployment that wants `minimal` sets it in its own config, not in the repo.
- Sidebar order (owner mode): Ask; **Answer review** (Answer review, Monitor); **Run stages** (Observe, Transform, RAG, Prompts); **Evaluation** (Evaluations, Datasets, Analyze); **Learning** (Learn, Guide); **Sources and tests** (Library, Tests). `st.navigation(..., expanded=True)` lists all fourteen pages, so no "View more" fold appears; each section header still folds its own pages, and its arrow is a Material Symbols glyph whose icon font the stylesheet keeps (never a font-family on the glyph, or "expand_more" shows as text).
- Group names in Label, sentence case, `sidebar-muted`. The active page: `sidebar-raised` tint, 600 weight, a small `sidebar-pencil` dot before the label; no inset bar.
- Answer review's nav title carries the waiting count when it is non-zero ("Answer review · 24"; eval runs left out). The nav is shell wayfinding: its count is outside the once-per-screen rule, which applies to the page body.
- Nav title = h1 = page name in links ("Prompts", "Library", "Tests").
- The sidebar holds the logo and the nav only: no brand paragraph, no footer caption, no budget plate. `seal.svg` loses its trailing hairline; `seal_mark.svg` gets an ink variant for the collapsed header on paper.

### Tables (`st.dataframe`)
- **Header:** manila fill, ink text (`dataframeHeaderBackgroundColor = "#ECE4D4"`, `dataframeHeaderTextColor = "#1E1A15"`); night: `night-manila-deep` with `night-ink`. This also makes the row-selection checkboxes visible.
- **Column order:** the first column is what the owner recognises the row by (the question, the resource title) and is pinned; the second is the decision column (status, verdict, score, kept). Ids go last as 8-character Mono text, or into an "Open" `LinkColumn` to `?run=<id>`.
- **Selection:** use row selection only when it changes content on the same page (Answer review list, RAG detail pane). For navigation to another page, use an "Open" `LinkColumn`.
- **Moving the selection from Python.** A dataframe's selection cannot be set after it renders, and `selection_default` applies only on a widget's first render. When Python must move it (Answer review's advance after Save, Previous and Next), hold the row index in `st.session_state`, bump a nonce in the dataframe's key (`key=f"review_list_{nonce}"`), and pass `selection_default={"selection": {"rows": [index]}}` with `on_select="rerun"` and `selection_mode="single-row"`. The new widget starts on that row, so the highlight and the pane always agree.
- **Values:** statuses through the label map; scores `NumberColumn(format="%.2f")`; rates as whole percentages; dates "3 Dec 2026, 10:01"; durations "59.6 s"; counts with a thousands separator ("18,393").
- **No read-only `CheckboxColumn`.** Boolean flags are a `TextColumn` holding "✓" or "—" in ink.
- **No constant columns.** A value shared by every row is stated once above the table ("All 24 answered; none reviewed").
- **Height:** fit whole rows: `rows * 35 + 38` px up to 10 rows, never a sliver of an 11th row. Longer tables scroll inside that height.
- **Widths:** set `column_config` widths so ids and statuses are never cut mid-character.
- Pass `alt=` on every dataframe.

### Charts (Altair via `st.altair_chart`, one shared theme from `ui`)
- One engine across the app: Altair. Plotly is retired from Analyze and Monitor; `ui.plotly_layout` is deprecated.
- **Theme:** transparent background; axis labels and titles Fira Sans 12 px in `ink-soft`; gridlines `rule`; domain off; at most 6 ticks on a quantitative axis.
- **Colour:** neutral quantities in `ink`, a second series in `chart-neutral-2`. Semantic inks only when the chart encodes tier, verdict or outcome, with one fixed outcome map shared by every chart: answered and explained = supported; abstained and halted = not-found; failed verification, error and interrupted = contradicted; in progress and legacy = pending.
- **Gates:** a dashed `pencil` rule, its label placed at the right end outside the plot area, never over the data.
- **Size and honesty:** at least 180 px tall; no chart with fewer than two x values (show the tile or a sentence instead); no chart that repeats a table or timeline on the same page; long category labels wrap or use `labelLimit`.
- Pass `alt=` on every chart.

### Number and text formats (new helpers `ui.fmt_score`, `ui.fmt_rate`, `ui.fmt_count`, `ui.fmt_duration`, `ui.fmt_time`)
- Scores: 2 decimals ("0.96"), everywhere, including tables and comparisons.
- Retrieval scores (RRF, BM25, cosine) are ranking internals, not quality scores: 3 significant figures in Mono Small ("0.0303"), and the rank carries the emphasis.
- Rates: whole percent with "n of m" as the sub-line ("62%", "10 of 16 succeeded").
- Counts: thousands separator; pluralised correctly ("1 error", "6 errors").
- Durations: one decimal with a unit ("59.6 s"); over 120 s as "2 min 5 s".
- Times: "3 Dec 2026, 10:01"; UTC stated once in the run header.

### Labels and vocabulary (one wording per fact)
- **Status label map** (one map in `runs.py`, used by pickers, tables, pills, marks and the rail): `answered` Answered (old `awaiting_approval`, `not_publishable` and `approved` rows read Answered too); `failed_verification` Failed verification; `abstained` Abstained; `failed` Error; `failed_model_unavailable` Error: model unavailable; `halted` Halted; `pending` In progress; `interrupted` Interrupted; `verified` (Learn) Explained; `legacy` Legacy.
- **Origins and modes:** Manual, Eval, X mention; Live, Replay, Record.
- **Answer verdicts:** Correct, Partly correct, Wrong; "Not reviewed" for an answer with none. "Single paper", "Multi source" for question types.
- **Fixed phrasings:** "textless" (one word, never "text-less" or "TEXTLESS"); "6 of 16 tool calls failed", always as the title of a `ui.tool_error_alert` (`st.error`), on RAG for one run and on Monitor for the last 24 hours, nowhere else; "cited", "kept", "retrieved" as the retrieval funnel ("3 cited of 12 kept, 34 retrieved").
- **Voice:** plain, precise English an engineer would say aloud to a colleague. Sentence case. A noun in every heading. Captions state rules, not layout. Empty states name what is missing and the next step. Errors name the field and the fix.
- **Not in user-facing copy:** desk, station, rail, galley, imprimatur, seal, spine, stamp-down; "Evidence desk"; implementation names (`graph.StepRunner`); absolute file paths (show `library/manifest.yaml`); jokes in labels.

### Motion
- State transitions 120 to 200 ms, ease-out. Hover and focus changes only.
- The rail's active station pulses while a step runs and stops when it ends.
- The Ask seal may set down once (opacity and a 1.08 to 1 scale, 200 ms) on the first render of a result; never on reruns, never rotated.
- No entrance choreography, no scroll-linked motion, no loops beyond the running pulse. Under `prefers-reduced-motion: reduce`, all of it is off.

## Do's and Don'ts

### Do:
- **Do** give every run-centric page the same skeleton: title row with state chip, run bar, then the page's job.
- **Do** show each fact once, in one wording, on the page that owns it, and link to it from elsewhere.
- **Do** set secondary text in `ink-soft` (#6A6056, 5.45:1) at full opacity; target the caption's inner `p` and descendants so Streamlit's own caption colour cannot win.
- **Do** keep tier and verdict encoded by shape, border style or glyph as well as colour.
- **Do** put a question input and its primary button in an `st.form` with an always-enabled submit.
- **Do** list cited sources directly under any answer, numbered to match the answer's [n] markers.
- **Do** show unmeasured metrics as "Not measured", with the reason, in one line.
- **Do** render collapsed sections' bodies only when they are open.
- **Do** check every page at 1440, 390 and 320 px: no sideways scroll, no clipped seal, no date broken across lines.
- **Do** check public mode with the owner flag unset: only Ask in the nav, no owner URL reachable, no "Run settings" and no workbench link.

### Don't:
- **Don't** put an eyebrow or kicker above a heading.
- **Don't** rotate anything: stamps, seals.
- **Don't** put a bar down one side of a box (alerts, quotes, aside, active nav).
- **Don't** use uppercase outside a stamp.
- **Don't** render text below 0.8rem (12 px) or below 4.5:1 on its ground.
- **Don't** use tier-1 blue, supported green or any semantic ink as a plain chart series, a chart default or JSON syntax colour.
- **Don't** use a read-only `CheckboxColumn`, a constant column, or a table height that shows a partial row.
- **Don't** show raw enums (`failed_verification`, `partly_correct`, `x_mention`, `single_paper`) anywhere a person reads.
- **Don't** print the same score, count or safety rule more than once per screen.
- **Don't** make a tile for a metric that was not measured, or show it as 0.
- **Don't** stamp a record "peer-reviewed" by tier policy alone.
- **Don't** show run ids, trace ids, model ids or the offline toggle on the Ask page outside "How this answer was checked" and "Run settings" (owner mode only).
- **Don't** register an owner page, or render a link to one, in public mode. Collapsing the sidebar is not a boundary.
- **Don't** hide dataframe columns, swap widgets or resize Streamlit's private testids with media queries. Order columns, stack with `st.columns`, and set widths in Python.
- **Don't** use metaphor words (desk, station, rail, galley, imprimatur) or Latin in copy a person reads.
- **Don't** use caution-tape hatching except on the killed budget plate.
- **Don't** add Plotly, a second chart engine, a shadow, a gradient, glass, or a font beyond the three.
- **Don't** place retrieved source text in HTML without `html.escape`, and don't slice text after escaping it.
- **Don't** print absolute local paths.
