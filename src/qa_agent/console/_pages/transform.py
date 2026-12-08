"""Transform page: how THIS run's raw source records became stored, tiered passages.

Everything shown is the run's own record (``runview.load_run``): the first
raw record per source that retrieve kept (``retrieval.raw_samples``, fields
cut to 300 characters when recorded) beside the passage row it became, the
per-source counts and skipped sources, and the textless records. Nothing is
fetched from a source here.

This page owns raw-to-passage conversion, tier counts per source and the
textless list (PRODUCT.md, Surfaces and Modes). The answer, its claims and
its human verdict belong to Answer review; this page links there when the
run answered.

Presentation follows the Paper & Ink design system (``qa_agent.console.ui``).
Retrieved text reaches HTML only through the ``ui`` helpers, which escape
it; raw records are shown in ``st.code`` without syntax colour.
"""

from __future__ import annotations

import json
import re

import pandas as pd
import streamlit as st

from qa_agent.console import runs, ui
from qa_agent.evidence.runview import PassageView, RunView, load_run

# The four provenance tiers (qa_agent.evidence.tiers): where each comes from
# and the rule it carries into verification.
_TIER_LEGEND: tuple[tuple[int, str], ...] = (
    (1, "OpenAlex, Semantic Scholar, Europe PMC, CORE and the library. "
        "One passage supports a factual claim."),
    (2, "Google Fact Check. Two independent fact-checks support a claim; "
        "a verdict of false blocks it."),
    (3, "arXiv. Not peer-reviewed: a claim resting only on a preprint is "
        "labelled as such."),
    (0, "Wikipedia. Definitions and established concepts only; never the "
        "sole support for a claim."),
)
_PREVIEW_CHARS = 300  # retrieve.RAW_SAMPLE_MAX_CHARS: raw fields are already cut to this
_TEXTLESS_OPEN_MAX = 5  # a longer textless list sits in a collapsed expander
_LABEL_TITLE_CHARS = 80
_MD_SPECIALS = re.compile(r"([\\`*_{}\[\]()#+\-.!<>|~$])")
_META = ('<div style="display:flex;flex-wrap:wrap;align-items:center;gap:var(--s-3xs) var(--s-xs);'
         'min-width:0;margin:0 0 var(--s-2xs);font-size:var(--fs-small);color:var(--ink-soft)">{}</div>')


def render() -> None:
    """Entry point the shell calls; delegates so AppTest.from_function(render) works."""
    from qa_agent.console._pages import transform as page

    page._render()


def _render() -> None:
    ui.page_header("Transform", deck="How this run's raw source records became tiered passages.")
    run_id = runs.run_picker()
    if not run_id:
        return
    view = load_run(runs.resources().store, run_id)
    if view is None:
        ui.empty_state("Run not found", f"No run with id {run_id} in this database.")
        return
    runs.run_header(view)
    _records_section(view)
    _tier_legend()
    if view.answer and view.flow == "ask":
        runs.page_link("review", view.run_id, label="The answer and its claims on Answer review")


# ---------------------------------------------------------------------------
# Source -> passage
# ---------------------------------------------------------------------------


def _records_section(view: RunView) -> None:
    ui.section("Records per source",
               caption="Fields are normalised, tagged with source and tier, and identifiers kept literal.")
    retrieval = view.retrieval
    if retrieval is None:
        ui.empty_state(
            "No process record",
            "This run has no retrieve step: it predates step recording, or it stopped before "
            "retrieval. Its stored passages are listed on RAG and Datasets.",
        )
        return

    n = len(view.passages)
    with_text = sum(1 for p in view.passages if not p.textless)
    textless = int(retrieval.get("textless_count") or n - with_text)
    with_doi = sum(1 for p in view.passages if p.doi)
    ui.gate_readouts([
        {"label": "Retrieved", "value": int(retrieval.get("retrieved_count") or n),
         "note": "stored after title de-duplication"},
        {"label": "With text", "value": with_text,
         "note": f"{textless:,} textless, never drafted" if textless else "all can be cited"},
        {"label": "With DOI", "value": with_doi, "note": "resolve at doi.org"},
    ])
    _source_table(retrieval, view.run_id)
    _samples(view, retrieval)
    _textless(view)


def _tier_of(source: str) -> int:
    from qa_agent.evidence.tiers import get_tier

    try:
        return int(get_tier(source))
    except Exception:  # noqa: BLE001 - an unknown source shows as background
        return 0


def _source_table(retrieval: dict, run_id: str) -> None:
    """Passages stored per source (the run's per_source), most first, with the tier wording."""
    per_source = retrieval.get("per_source") or {}
    if per_source:
        rows = [{"Source": ui.source_name(source), "Tier": ui.tier_label(_tier_of(source), source),
                 "Records": int(count or 0)} for source, count in per_source.items()]
        rows.sort(key=lambda row: (-row["Records"], row["Source"]))
        st.dataframe(
            pd.DataFrame(rows, columns=["Source", "Tier", "Records"]), hide_index=True, row_height=35,
            height=min(len(rows), 10) * 35 + 38, width="content",
            column_config={"Source": st.column_config.TextColumn("Source"),
                           "Tier": st.column_config.TextColumn("Tier", width="medium"),
                           "Records": st.column_config.NumberColumn("Records", width="small")},
            alt="Passages this run stored per source, with each source's tier",
        )
    skipped = [ui.source_name(s) for s in retrieval.get("skipped_sources") or []]
    if skipped:
        st.caption("Skipped sources: " + ", ".join(skipped))
    if retrieval.get("tool_errors"):
        runs.page_link("rag", run_id, label="Failed tool calls on RAG")


def _md_label(text: str) -> str:
    """Retrieved text inside an expander label, with Markdown escaped (no links or images)."""
    return _MD_SPECIALS.sub(r"\\\1", " ".join(str(text).split()))


def _samples(view: RunView, retrieval: dict) -> None:
    ui.section("Raw and stored records",
               caption=f"The first record each source returned, beside the passage row it became. "
                       f"Raw fields were cut to {_PREVIEW_CHARS} characters when recorded.")
    samples = retrieval.get("raw_samples") or {}
    if not samples:
        ui.empty_state("No raw records", "No source returned a record this run kept.")
        return
    by_id = {p.id: p for p in view.passages}
    for i, (source, sample) in enumerate(samples.items()):
        sample = sample or {}
        passage = by_id.get(str(sample.get("passage_id") or ""))
        raw = sample.get("raw") or {}
        title = (passage.title if passage else "") or str(raw.get("title") or raw.get("resource_name") or "Untitled")
        short = title if len(title) <= _LABEL_TITLE_CHARS else title[: _LABEL_TITLE_CHARS - 1].rstrip() + "…"
        box = st.expander(f"{_md_label(ui.source_name(source))} · {_md_label(short)}", expanded=(i == 0),
                          key=f"tf_pair_{view.run_id}_{source}", on_change="rerun")
        if box.open:
            with box:
                _pair(source, raw, passage)


def _pair(source: str, raw: dict, passage: PassageView | None) -> None:
    """One source: its raw record on the left, the stored passage row on the right."""
    raw_col, clean_col = st.columns(2, gap="medium")
    with raw_col:
        st.caption(f"Raw record, as {ui.source_name(source)} returned it")
        st.code(_pretty(raw), language=None, wrap_lines=True)
    with clean_col:
        st.caption("Stored passage")
        if passage is None:
            ui.empty_state("Passage not found", "The passage row this record became is not in the store.")
            return
        st.html(_META.format(_identifiers(passage)))
        st.code(_pretty(_clean_view(passage)), language=None, wrap_lines=True)


def _identifiers(p: PassageView) -> str:
    chips = [ui.stamp(p.tier, p.source, compact=True), ui.ident(p.id, "passage")]
    if p.doi:
        chips.append(ui.ident(p.doi, "doi"))
    elif p.url and str(p.url).startswith(("https://", "http://")):
        chips.append(ui.ident(p.url, "link"))
    if p.textless:
        chips.append(ui.mark("not_found", "No text, never drafted"))
    else:
        chips.append(ui.mark("supported" if p.kept else "pending", "Kept for the draft" if p.kept else "Not kept"))
    return " ".join(chips)


def _clean_view(p: PassageView) -> dict:
    text = p.text if len(p.text) <= _PREVIEW_CHARS else p.text[:_PREVIEW_CHARS].rstrip() + " …"
    return {
        "id": p.id, "source": p.source, "tier": p.tier, "title": p.title, "text": text,
        "doi": p.doi, "url": p.url, "authors": p.authors, "year": p.year,
        "cited_by_count": p.cited_by_count,
    }


def _textless(view: RunView) -> None:
    textless = [p for p in view.passages if p.textless]
    if not textless:
        return
    ui.section(f"Textless records · {len(textless)}",
               caption="A record without text cannot support a claim: it is indexed by title and never drafted.")

    def entries() -> str:
        return "".join(
            ui.reference("–", p.title or "Untitled", p.tier, year=p.year, doi=p.doi, source=p.source,
                         url=p.url if p.url and str(p.url).startswith(("https://", "http://")) else None,
                         render=False)
            for p in textless
        )

    if len(textless) <= _TEXTLESS_OPEN_MAX:
        st.html(entries())
        return
    box = st.expander("Show textless records", key=f"tf_textless_{view.run_id}",
                      on_change="rerun")
    if box.open:
        with box:
            st.html(entries())


def _tier_legend() -> None:
    """The four stamp variants in a row, each with its sources and rule."""
    ui.section("Tier rules")
    cols = st.columns(len(_TIER_LEGEND), gap="medium")
    for col, (tier, note) in zip(cols, _TIER_LEGEND):
        with col:
            st.html(ui.stamp(tier))
            st.caption(note)


def _pretty(obj: object) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)
