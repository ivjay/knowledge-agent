"""RAG page: what retrieval ranked, kept and cited for one run, and why.

View "This run" (the default) projects the run's retrieve step
(``RunView.retrieval``) and its passages rows. Order (DESIGN.md, Operate
skeleton): run bar, the query, the failed-tool-call alert, one funnel row
of six readouts, then a panel switch where only the chosen panel renders:

- Ranking: the passage table (title pinned, then kept, cited, supports and
  the RRF score); selecting a row opens that passage in one detail pane.
- Sources: passages per source (Altair, ink) and per search term.
- Tool errors: the failed calls of this run, one row each.
- Re-rank: an experiment in a fragment with a form; the search is cached.

Textless records are owned by Transform: this page shows one line and a
link. Every number is a count on the run's record. "Library" searches the
standing library chunks and "All runs" every run's passages; neither shows
run metrics.
"""

from __future__ import annotations

import html
import re
from collections import Counter

import pandas as pd
import streamlit as st

from qa_agent.console import runs, ui
from qa_agent.evidence.runview import PassageView, RunView, load_run
from qa_agent.evidence.tiers import LIBRARY_SOURCES, SOURCE_TIERS

SCOPES = ("This run", "Library", "All runs")
SCOPE_KEY = "rag_scope"
_SEEN_RUN_KEY = "_rag_seen_run"
PANELS = ("Ranking", "Sources", "Tool errors", "Re-rank")
PANEL_KEY = "rag_panel"
TOP_K_MAX = 50
RRF_K_MAX = 200
DEFAULT_RRF_K = 60
DEFAULT_SEARCH_TOP_K = 10
# Library chunks share the "library" source with run passages that cited
# them; those carry a run_id and are dropped, so fetch a few more.
_LIBRARY_OVERFETCH = 3
# Every non-library source: the passages runs store (legacy ones carry no "kind").
_RUN_SOURCES = sorted(s for s in SOURCE_TIERS if s not in LIBRARY_SOURCES)
# Identity first, then the decision columns, then the ranking internals.
_RANKED_ORDER = ["title", "kept", "cited", "supports", "rrf_score", "rank", "source", "tier", "year",
                 "vector_rank", "vector_score", "bm25_rank", "bm25_score", "id"]
_INT_COLUMNS = ("rank", "year", "vector_rank", "bm25_rank", "run_rank", "supports")
_FLAG_COLUMNS = ("kept", "cited", "textless")
_DETAIL_CHARS = 1200
# A meta line under a passage: the .pi-ref-m look outside a .pi-ref row.
_META = ('<div style="display:flex;flex-wrap:wrap;align-items:center;gap:var(--s-3xs) var(--s-xs);'
         'min-width:0;margin-top:var(--s-2xs);font-size:var(--fs-small);color:var(--ink-soft)">{}</div>')


def render() -> None:
    ui.page_header("RAG", deck="What retrieval ranked, kept and cited for one run, and why.")
    # A run opened by link or picked anew is shown in its own view.
    current = runs.current_run_id()
    if st.session_state.get(_SEEN_RUN_KEY) != current:
        st.session_state[_SEEN_RUN_KEY] = current
        st.session_state[SCOPE_KEY] = SCOPES[0]
    st.session_state.setdefault(SCOPE_KEY, SCOPES[0])
    scope = st.segmented_control(
        "View", SCOPES, key=SCOPE_KEY,
        help="This run: the run's own retrieval record. Library and All runs search the index, not this run.",
    ) or SCOPES[0]

    res = runs.resources()
    if scope == "Library":
        _render_library(res.index, _current_view(res.store))
        return
    if scope == "All runs":
        _render_all_runs(res.store, res.index, _current_view(res.store))
        return
    run_id = runs.run_picker()
    if not run_id:
        return
    st.session_state[_SEEN_RUN_KEY] = runs.current_run_id()
    view = load_run(res.store, run_id)
    if view is None:
        ui.empty_state("Run not found", f"No run with id {run_id} in this database.")
        return
    _render_run(view, res.index)


def _current_view(store) -> RunView | None:
    rid = runs.current_run_id()
    return load_run(store, rid) if rid else None


# --- this run -----------------------------------------------------------------------


def _render_run(view: RunView, index) -> None:
    runs.run_header(view)
    runs.show_retrieval_note(view)  # e.g. a replay run with no recording
    retrieval = view.retrieval
    if retrieval is None:
        if view.is_legacy:
            ui.empty_state("No retrieval record",
                           "This run predates step recording; its passages are listed without ranks.")
        else:
            ui.empty_state("No retrieval record",
                           f"This run has no finished retrieve step (status {view.effective_status}).")
        _render_unranked(view)
        runs.handoff_links(view)
        return

    _render_query(view, retrieval)
    _render_funnel(view, retrieval)
    st.session_state.setdefault(PANEL_KEY, PANELS[0])
    panel = st.segmented_control("Panel", PANELS, key=PANEL_KEY, label_visibility="collapsed") or PANELS[0]
    if panel == "Ranking":
        _render_ranking(view, retrieval)
    elif panel == "Sources":
        _render_sources(retrieval)
    elif panel == "Tool errors":
        _render_tool_errors(retrieval)
    else:
        _render_rerank(view, retrieval, index)
    runs.handoff_links(view)


def _render_query(view: RunView, r: dict) -> None:
    mode = r.get("library_mode") or "none"
    ui.section("Query", caption=f"Keeps the top {r.get('top_k', '—')} for the draft · "
                                f"rrf_k {r.get('rrf_k', DEFAULT_RRF_K)} · library search {mode}")
    chips = [ui.ident(t, "term") for t in r.get("search_terms") or []]
    chips += [ui.ident(t, "background") for t in r.get("background_terms") or []]
    if chips:
        st.html(_META.format(" ".join(chips)))
    concepts = []
    for c in (view.plan or {}).get("concepts") or []:
        term = c.get("term") if isinstance(c, dict) else c
        if term:
            concepts.append(str(term))
    if concepts:
        st.caption("Plan concepts: " + ", ".join(concepts))
    skipped = r.get("skipped_sources") or []
    if skipped:
        st.caption("Skipped sources: " + ", ".join(ui.source_name(s) for s in skipped))


def _tool_errors(r: dict) -> list[dict]:
    return [e for e in r.get("tool_errors") or [] if isinstance(e, dict)]


def _source_of(tool: object) -> str:
    name = str(tool or "").strip()
    return ui.source_name(name.removeprefix("search_")) if name else "Unknown tool"


def _error_kind(error: object) -> str:
    """"TimeoutError (10 s)" from "TimeoutError: no reply within 10 s"; else the error class."""
    text = str(error or "").strip()
    head, _, rest = text.partition(":")
    head = head.strip()
    name = head if head and " " not in head else "Error"
    seconds = re.search(r"(\d+(?:\.\d+)?)\s*s\b", rest)
    if seconds and "timeout" in name.lower():
        return f"{name} ({seconds.group(1)} s)"
    return name


def _error_breakdown(errors: list[dict]) -> str:
    """"TimeoutError (10 s) · Semantic Scholar 2, Europe PMC 3, CORE 1", one group per error kind."""
    groups: dict[str, Counter] = {}
    for e in errors:
        groups.setdefault(_error_kind(e.get("error")), Counter())[_source_of(e.get("tool"))] += 1
    ordered = sorted(groups.items(), key=lambda kv: -sum(kv[1].values()))
    return "; ".join(
        f"{kind} · " + ", ".join(f"{src} {n}" for src, n in counts.most_common())
        for kind, counts in ordered
    )


def _render_funnel(view: RunView, r: dict) -> None:
    errors = _tool_errors(r)
    ui.tool_error_alert(len(errors), int(r.get("tool_calls") or 0), _error_breakdown(errors))
    passages = view.passages
    top_k = r.get("top_k")
    ui.gate_readouts([
        {"label": "Retrieved", "value": len(passages), "note": "stored for this run"},
        {"label": "With text", "value": sum(not p.textless for p in passages), "note": "can be cited"},
        {"label": "Ranked", "value": len(r.get("ranked") or []), "note": "returned by the index"},
        {"label": "Kept", "value": len(view.kept_ids),
         "note": f"top {top_k} for the draft" if top_k else "for the draft"},
        {"label": "Cited", "value": len(view.cited_ids), "note": "in the final draft"},
        {"label": "Supporting", "value": sum(p.supports > 0 for p in passages), "note": "back a supported claim"},
    ])
    textless = len(list(r.get("textless_dropped") or [])) or sum(p.textless for p in passages)
    if textless:
        runs.page_link("transform", view.run_id,
                       label=f"{ui.fmt_count(textless, 'textless record')} (see Transform)")


def _flag(value: object) -> str:
    return "✓" if value else "—"


def _passage_row(p: PassageView) -> dict:
    return {
        "rank": p.rank, "title": ui.readable_title(p.title, p.source), "source": ui.source_name(p.source), "tier": ui.tier_label(p.tier, p.source),
        "year": p.year, "vector_rank": p.vector_rank, "vector_score": p.vector_score,
        "bm25_rank": p.bm25_rank, "bm25_score": p.bm25_score, "rrf_score": p.rrf_score,
        "kept": _flag(p.kept), "cited": _flag(p.cited), "supports": p.supports,
        "id": p.id,
    }


def _frame(rows: list[dict], order: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=order)
    for col in _INT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def _height(n: int) -> int:
    """Whole rows only: rows * 35 + 38 px up to 10 rows, then scroll."""
    return min(max(n, 1), 10) * 35 + 38


_COLUMNS = {
    "title": st.column_config.TextColumn("Title", width=240),
    "kept": st.column_config.TextColumn("Kept", width="small", help="Handed to the draft (top_k)"),
    "cited": st.column_config.TextColumn("Cited", width="small",
                                         help="Cited by the final answer (the last draft when the run gave none)"),
    "supports": st.column_config.NumberColumn("Supports", width="small", help="Supported claims resting on it"),
    "rrf_score": st.column_config.NumberColumn("Score", format="%.3g", width="small",
                                               help="RRF: the sum of 1 / (rrf_k + rank) over both searches"),
    "rank": st.column_config.NumberColumn("Rank", width="small", help="RRF order among this run's passages"),
    "source": st.column_config.TextColumn("Source"),
    "tier": st.column_config.TextColumn("Tier"),
    "year": st.column_config.NumberColumn("Year", format="%d", width="small"),
    "vector_rank": st.column_config.NumberColumn("Vector rank", help="Position in the embedding search"),
    "vector_score": st.column_config.NumberColumn("Vector score", format="%.3g", help="Cosine similarity"),
    "bm25_rank": st.column_config.NumberColumn("BM25 rank", help="Position in the keyword search"),
    "bm25_score": st.column_config.NumberColumn("BM25 score", format="%.3g"),
    "textless": st.column_config.TextColumn("Textless", width="small"),
    "id": st.column_config.TextColumn("Passage id"),
    "run_rank": st.column_config.NumberColumn("Rank in the run"),
    "change": st.column_config.TextColumn("Kept set"),
}


def _legs_sentence(r: dict) -> str | None:
    ranked = [h for h in r.get("ranked") or [] if isinstance(h, dict)]
    if not ranked:
        return None
    n = len(ranked)
    both = sum(h.get("vector_rank") is not None and h.get("bm25_rank") is not None for h in ranked)
    vector_only = sum(h.get("vector_rank") is not None and h.get("bm25_rank") is None for h in ranked)
    bm25_only = sum(h.get("vector_rank") is None and h.get("bm25_rank") is not None for h in ranked)
    noun = ui.fmt_count(n, "ranked passage")
    if both == n:
        return f"Both searches, vector and BM25, found all {noun}." if n > 1 else \
            "Both searches, vector and BM25, found the ranked passage."
    if vector_only == n:
        return f"Only the vector search found the {noun}."
    if bm25_only == n:
        return f"Only the BM25 search found the {noun}."
    return (f"Of {noun}, both searches found {both}, the vector search alone {vector_only} "
            f"and the BM25 search alone {bm25_only}.")


def _render_ranking(view: RunView, r: dict) -> None:
    shown = [p for p in view.passages if not p.textless]
    if not shown:
        ui.empty_state("No passages with text", "Nothing this run retrieved had text to rank.")
        return
    legs = _legs_sentence(r)
    unranked = " Unranked passages follow with no score." if any(p.rank is None for p in shown) else ""
    st.caption("Score is RRF: the sum of 1 / (rrf_k + rank) over the vector and BM25 searches."
               + unranked + (f" {legs}" if legs else ""))
    rid = view.run_id
    event = st.dataframe(
        _frame([_passage_row(p) for p in shown], _RANKED_ORDER), hide_index=True, row_height=35, column_config=_COLUMNS,
        column_order=_RANKED_ORDER, placeholder="—", height=_height(len(shown)),
        on_select="rerun", selection_mode="single-row", key=f"rag_ranked_{rid}",
        alt="This run's passages with text, in RRF order, with what the draft did with each",
    )
    rows = list(getattr(getattr(event, "selection", None), "rows", None) or [])
    picked = shown[rows[0]] if rows and 0 <= rows[0] < len(shown) else shown[0]
    with st.container(border=True, key="rag_detail"):
        if not rows:
            st.caption("Top passage shown. Select a row to open another.")
        _passage_detail(view, picked)


def _claims_on(view: RunView, passage_id: str) -> list[dict]:
    out = []
    for c in view.claims:
        ids = {str(i) for i in list(c.get("passage_ids") or []) + list(c.get("supporting_ids") or [])}
        if passage_id in ids:
            out.append(c)
    return out


def _passage_detail(view: RunView, p: PassageView) -> None:
    parts = [ui.passage_card(p.text, p.source, p.tier, score=p.rrf_score, passage_id=p.id, title=p.title,
                             year=p.year, used=p.cited, max_chars=_DETAIL_CHARS, score_label="RRF score",
                             render=False)]
    meta = [f"<span>Rank {p.rank}</span>" if p.rank is not None else "<span>Not ranked</span>",
            ui.mark("supported" if p.kept else "pending", "Kept" if p.kept else "Not kept")]
    if p.supports:
        meta.append(ui.mark("supported", f"Supports {ui.fmt_count(p.supports, 'claim')}"))
    if p.doi:
        meta.append(ui.ident(p.doi, "doi"))
    elif p.url:
        meta.append(ui.ident(p.url, "link"))
    parts.append(_META.format(" ".join(meta)))
    for c in _claims_on(view, p.id):
        span = c.get("span") or ""
        quote = f" — “{html.escape(str(span))}”" if span else ""
        parts.append(_META.format(f"{ui.mark(c.get('verdict') or 'pending')} "
                                  f"<span style=\"white-space:normal\">{html.escape(str(c.get('claim') or ''))}"
                                  f"{quote}</span>"))
    st.html("".join(parts))


def _render_sources(r: dict) -> None:
    per_source = {ui.source_name(k): int(v or 0) for k, v in (r.get("per_source") or {}).items()}
    if len(per_source) >= 2:
        import altair as alt

        df = pd.DataFrame({"source": list(per_source), "passages": list(per_source.values())})
        chart = alt.Chart(df).mark_bar(color=ui.tokens()["ink"]).encode(
            x=alt.X("passages:Q", title="Passages stored", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("source:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("source:N", title="Source"), alt.Tooltip("passages:Q", title="Passages")],
        )
        st.altair_chart(ui.style_chart(chart, height=28 * len(df) + 40), width="stretch",
                        alt="Passages stored per source for this run")
    elif per_source:
        (name, n), = per_source.items()
        st.caption(f"{name} returned {ui.fmt_count(n, 'passage')}.")
    term_counts = r.get("term_counts") or {}
    per_term = r.get("per_term") or {}
    terms = list(dict.fromkeys(list(per_term) + list(term_counts)))
    if not terms:
        return
    sources = sorted({s for counts in term_counts.values() for s in (counts or {})})
    names = {s: ui.source_name(s) for s in sources}
    rows = []
    for term in terms:
        counts = term_counts.get(term) or {}
        row = {"Term": term}
        row.update({names[s]: int(counts.get(s, 0)) for s in sources})
        row["Total"] = int(per_term.get(term, sum(counts.values())))
        rows.append(row)
    columns = ["Term", *names.values(), "Total"]
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, row_height=35, height=_height(len(rows)),
                 column_config={"Term": st.column_config.TextColumn("Term")},
                 alt="Passages each search term brought, by source")


def _render_tool_errors(r: dict) -> None:
    errors = _tool_errors(r)
    if not errors:
        calls = int(r.get("tool_calls") or 0)
        st.caption(f"Every tool call succeeded ({ui.fmt_count(calls, 'call')})." if calls
                   else "This run recorded no tool calls.")
        return
    rows = []
    for e in errors:
        elapsed = e.get("elapsed_s", e.get("duration_s"))
        rows.append({"Source": _source_of(e.get("tool")), "Error": str(e.get("error") or ""),
                     "Duration": ui.fmt_duration(elapsed) if elapsed is not None else None,
                     "Query": (e.get("args") or {}).get("query")})
    columns = ["Source", "Error", "Duration", "Query"]
    if all(row["Duration"] is None for row in rows):
        columns.remove("Duration")
    st.dataframe(
        pd.DataFrame(rows, columns=columns), hide_index=True, row_height=35, height=_height(len(rows)),
        column_config={"Source": st.column_config.TextColumn("Source"),
                       "Error": st.column_config.TextColumn("Error", width="large")},
        alt="Source tool calls that failed in this run",
    )


def _clamp(value, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def _search_run(run_id: str, query: str, top_k: int, rrf_k: int, _index) -> list[dict]:
    """index.search over one run's passages, cached on (run_id, query, top_k, rrf_k)."""
    return [dict(h) for h in (_index.search(query, top_k=top_k, rrf_k=rrf_k, run_id=run_id) or [])
            if isinstance(h, dict)]


def _render_rerank(view: RunView, r: dict, index) -> None:
    st.caption("An experiment on this run's passages. The run's record does not change.")
    _rerank_fragment(view, r, index)


@st.fragment
def _rerank_fragment(view: RunView, r: dict, index) -> None:
    base_k = _clamp(r.get("top_k"), 1, TOP_K_MAX, DEFAULT_SEARCH_TOP_K)
    base_rrf = _clamp(r.get("rrf_k"), 1, RRF_K_MAX, DEFAULT_RRF_K)
    rid = view.run_id
    with st.form(f"rag_rerank_{rid}", border=False):
        with st.container(horizontal=True):
            top_k = st.slider("top_k", 1, TOP_K_MAX, base_k, key=f"rag_topk_{rid}",
                              help="How many passages the draft would see")
            rrf_k = st.slider("rrf_k", 1, RRF_K_MAX, base_rrf, key=f"rag_rrfk_{rid}",
                              help="Higher values flatten the weight of rank")
        query = st.text_input("Query", value=view.question, key=f"rag_query_{rid}",
                              help="Retrieve ranked with the run's question; change it to experiment.")
        st.form_submit_button("Re-rank passages", icon=":material/sort:", key=f"rag_rerank_go_{rid}",
                              width="content")
    if (top_k, rrf_k, query.strip()) == (base_k, base_rrf, view.question.strip()):
        st.caption("At the run's own settings the ranking matches the Ranking panel. "
                   "Change top_k, rrf_k or the query to compare.")
        return
    if not query.strip():
        st.error("Type a query to re-rank this run's passages.", title="No query", icon=":material/edit:")
        return
    text_ids = {p.id: p for p in view.passages if not p.textless}
    try:
        with st.spinner("Re-ranking this run's passages…"):
            hits = _search_run(rid, query.strip(), top_k, rrf_k, index)
    except Exception as exc:  # noqa: BLE001 - an experiment must not break the page
        st.error(f"{type(exc).__name__}: {exc}", title="Re-rank failed", icon=":material/error:")
        return
    # Same rule as retrieve: only the run's text-bearing passages reach a draft.
    kept: list[dict] = []
    for h in hits:
        if h.get("id") in text_ids and h["id"] not in {k["id"] for k in kept}:
            kept.append(h)
    real = set(view.kept_ids)
    new = {h["id"] for h in kept}
    entering, leaving = new - real, [pid for pid in view.kept_ids if pid not in new]
    rows = [{
        "title": text_ids[h["id"]].title, "change": "Enters" if h["id"] in entering else "Stays",
        "rank": i, "run_rank": text_ids[h["id"]].rank, "rrf_score": h.get("rrf_score"),
        "source": ui.source_name(text_ids[h["id"]].source), "vector_rank": h.get("vector_rank"),
        "bm25_rank": h.get("bm25_rank"), "id": h["id"],
    } for i, h in enumerate(kept, start=1)]
    st.caption(f"The draft would see {ui.fmt_count(len(kept), 'passage')}: "
               f"{len(entering)} enter the kept set · {len(leaving)} leave the kept set")
    order = ["title", "change", "rank", "run_rank", "rrf_score", "source", "vector_rank", "bm25_rank", "id"]
    st.dataframe(_frame(rows, order), hide_index=True, row_height=35, column_config=_COLUMNS, column_order=order,
                 placeholder="—", height=_height(len(rows)),
                 alt="This run's passages re-ranked with the experiment settings")
    if leaving:
        by_id = {p.id: p for p in view.passages}
        st.html(_META.format("<span>Leaving:</span> " + " ".join(
            f"{ui.ident(pid, 'passage')} <span style=\"white-space:normal\">"
            f"{html.escape(by_id[pid].title if pid in by_id else '')}</span>"
            for pid in leaving)))


def _render_unranked(view: RunView) -> None:
    if not view.passages:
        return
    rows = [{"title": p.title, "cited": _flag(p.cited), "supports": p.supports, "textless": _flag(p.textless),
             "source": ui.source_name(p.source), "tier": ui.tier_label(p.tier, p.source), "year": p.year,
             "id": p.id} for p in view.passages]
    order = ["title", "cited", "supports", "textless", "source", "tier", "year", "id"]
    ui.gate_readouts([
        {"label": "Retrieved", "value": len(view.passages), "note": "stored for this run"},
        {"label": "With text", "value": sum(not p.textless for p in view.passages), "note": "can be cited"},
        {"label": "Cited", "value": len(view.cited_ids), "note": "by a stored claim"},
    ])
    st.dataframe(_frame(rows, order), hide_index=True, row_height=35, column_config=_COLUMNS, column_order=order,
                 placeholder="—", height=_height(len(rows)), alt="Passages stored for this run")


# --- library and all runs -----------------------------------------------------------


def _search_controls(prefix: str, default_query: str) -> tuple[str, int, int]:
    query = st.text_input("Query", value=default_query, key=f"{prefix}_query")
    with st.container(horizontal=True):
        top_k = st.slider("top_k", 1, TOP_K_MAX, DEFAULT_SEARCH_TOP_K, key=f"{prefix}_topk")
        rrf_k = st.slider("rrf_k", 1, RRF_K_MAX, DEFAULT_RRF_K, key=f"{prefix}_rrfk")
    return query.strip(), top_k, rrf_k


def _render_library(index, view: RunView | None) -> None:
    ui.section("Library search", caption="Course notes and free textbooks")
    st.caption("Searches the standing library, not this run.")
    query, top_k, rrf_k = _search_controls("rag_library", view.question if view else "")
    if not query:
        ui.empty_state("No query", "Type what to look for in the library.")
        return
    try:
        hits = index.search(query, top_k=top_k * _LIBRARY_OVERFETCH, rrf_k=rrf_k, where={"source": "library"})
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}", title="Library search failed", icon=":material/error:")
        return
    chunks = [h for h in hits or [] if isinstance(h, dict) and not h.get("run_id")][:top_k]
    if not chunks:
        ui.empty_state("No library chunks matched", "Ingest resources on the Library page to search them here.")
        return
    entries = []
    for n, h in enumerate(chunks, start=1):
        title = h.get("resource_name") or h.get("title") or h.get("id")
        entries.append(ui.reference(n, str(title), h.get("tier", 1), venue=h.get("section"), source="library",
                                    url=h.get("url"), render=False))
        meta = [f"<span>Licence {html.escape(str(h.get('licence') or 'unknown'))}</span>"]
        if h.get("rrf_score") is not None:
            meta.append(f"<span>RRF score {html.escape(ui.fmt_retrieval_score(h['rrf_score']))}</span>")
        entries.append(_META.format(" · ".join(meta)))
        text = str(h.get("text") or "")
        cut = text[:420] + ("…" if len(text) > 420 else "")
        entries.append(f'<p style="margin:var(--s-3xs) 0 var(--s-sm);font-family:var(--serif);font-style:italic;'
                       f'overflow-wrap:anywhere">“{html.escape(cut)}”</p>')
    st.html("".join(entries))


def _render_all_runs(store, index, view: RunView | None) -> None:
    ui.section("All runs search", caption="Paper, preprint, fact-check and Wikipedia passages of every run")
    st.caption("Every run's passages; find the runs that hold evidence for a topic.")
    query, top_k, rrf_k = _search_controls("rag_all", view.question if view else "")
    if not query:
        ui.empty_state("No query", "Type a topic to find the runs that hold evidence for it.")
        return
    try:
        hits = index.search(query, top_k=top_k, rrf_k=rrf_k, where={"source": _RUN_SOURCES})
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}", title="Search failed", icon=":material/error:")
        return
    groups: dict[str, list[tuple[int, dict]]] = {}
    for n, h in enumerate(hits or [], start=1):
        if isinstance(h, dict) and h.get("run_id"):
            groups.setdefault(str(h["run_id"]), []).append((n, h))
    if not groups:
        ui.empty_state("No run passages matched", "No run stored evidence for this query.")
        return
    st.caption(f"{ui.fmt_count(sum(len(g) for g in groups.values()), 'hit')} in "
               f"{ui.fmt_count(len(groups), 'run')}, best hit first")
    for rid, group in groups.items():
        run = store.get_run(rid) or {}
        with st.container(border=True):
            head = [ui.ident(rid, "run"), runs.status_badge(run.get("status") or "unknown", run.get("origin")),
                    f"<span style=\"white-space:normal\">"
                    f"{html.escape(run.get('question') or '(run not in this database)')}</span>"]
            st.html(_META.format(" · ".join(head)))
            lines = [f"<div>{ui.stamp(h.get('tier') or 0, h.get('source'), compact=True)} <span>#{n}</span> "
                     f"<span style=\"white-space:normal\">{html.escape(str(h.get('title') or h.get('id')))}</span>"
                     f"</div>" for n, h in group]
            st.html('<div style="display:grid;gap:var(--s-3xs);min-width:0;overflow-wrap:anywhere">'
                    + "".join(lines) + "</div>")
            if run:
                runs.page_link("rag", rid, label="Open this run")
