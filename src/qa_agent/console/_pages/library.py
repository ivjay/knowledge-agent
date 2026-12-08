"""Library page: the standing library, searched through the hybrid index,
and the library's stage of the current run.

- Resources: one summary line, then every manifest entry with what the store
  holds for it as one table. Problem rows (a failed ingest, an unconfirmed
  licence, a resource not yet registered) sort first; Status and Licence are
  labels set in the verdict inks through a pandas Styler. The long status
  note and the URL live in each resource's record, not in the table.
- Chunks by topic: one Altair bar chart, ink and chart-neutral-2.
- Search: ``EvidenceIndex.search(q, where={"source": "library"})`` (vector +
  BM25, reciprocal rank fusion). Hits that carry a run_id are passages an
  earlier run stored, not library chunks, and are dropped (the chunks
  indexed before the ``kind`` metadata existed carry only source "library").
- In a run: the run's library passages (``view.passages`` with source
  "library") and whether each was kept for the draft and cited.
- Ingestion from the manifest (owner only), and each resource's record with
  sample chunks, rendered only when its expander is open.

Presentation follows the Paper & Ink design system (``qa_agent.console.ui``).
Stored or fetched text reaches HTML only through the ``ui`` helpers, which
escape it. Paths are shown repo-relative ("library/manifest.yaml"), never
absolute.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from qa_agent.console import access, runs, ui
from qa_agent.evidence.runview import load_run
from qa_agent.evidence.tiers import get_tier

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MANIFEST_PATH = _REPO_ROOT / "library" / "manifest.yaml"
_MANIFEST_LABEL = _MANIFEST_PATH.relative_to(_REPO_ROOT).as_posix()  # "library/manifest.yaml"

_LIBRARY_TIER = get_tier("library")  # curated educational content is Tier 1
_LIBRARY_WHERE = {"source": "library"}
_SEARCH_LIMIT = 20
_SEARCH_OVERFETCH = 3  # run passages share source "library"; ask for more, then drop them
_SAMPLE_CHUNKS = 5
_SAMPLE_CHARS = 300
_TABLE_ROWS = 10       # rows shown before the table scrolls (DESIGN.md, Tables: height)
_TYPE_ICONS = {"course": ":material/school:", "book": ":material/menu_book:"}
_DEFAULT_ICON = ":material/description:"
_LIBRARY_MODES = {
    "hybrid": "found through the hybrid index",
    "like": "found through the keyword fallback (the index returned no library chunk)",
    "none": "no library chunk matched the question",
}
_STATUS_LABELS = {
    "ingested": "Ingested",
    "failed": "Failed",
    "pending": "Pending",
    "skipped": "Skipped",
    None: "Not registered",
}
_CONFIRMED, _UNCONFIRMED = "Confirmed", "Not confirmed"
_PART_WORDS = {
    "lec": "Lecture", "lecture": "Lecture", "lesson": "Lesson", "lab": "Lab", "chapter": "Chapter",
    "ch": "Chapter", "note": "Notes", "notes": "Notes", "week": "Week", "part": "Part", "unit": "Unit",
}
_PART_RE = re.compile(r"(lecture|lesson|chapter|notes?|week|part|unit|lec|lab|ch)[\s_-]*(\d+)$", re.I)
_HASH_RE = re.compile(r"^[0-9a-f]{16,}_", re.I)
_EXT_RE = re.compile(r"\.(pdf|html?|ipynb|md|txt)$", re.I)


def render() -> None:
    """Entry point the shell calls; delegates so AppTest.from_function(render) works."""
    from qa_agent.console._pages import library as page

    page._render()


def _render() -> None:
    ui.page_header(
        "Library",
        deck="Open courses and free books from the manifest, chunked and indexed as "
        "Tier 1 evidence that runs can cite.",
    )
    res = runs.resources()
    store = res.store
    resources = store.list_resources()
    total_chunks = store.count_chunks()
    manifest, manifest_error = _manifest_entries()

    _resources_section(manifest, manifest_error, resources)
    _chunks_by_topic(resources, total_chunks)
    _search_section(res)
    _run_section(store)
    if _ingest_section(res) is not None:
        resources = store.list_resources()  # the run just registered resources
    _records_section(store, resources)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_http(url: object) -> bool:
    return str(url or "").startswith(("https://", "http://"))


def _topic_label(topic: object) -> str:
    return str(topic or "").replace("_", " ").strip()


def _list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = json.loads(str(value or "[]"))
    except ValueError:
        return []
    return [str(v) for v in parsed] if isinstance(parsed, list) else []


def _scrub(text: object) -> str:
    """Error text with the local repo path removed, so no absolute path is printed."""
    out = str(text or "")
    for root in (str(_REPO_ROOT), _REPO_ROOT.as_posix()):
        out = out.replace(root + "\\", "").replace(root + "/", "").replace(root, ".")
    return out.replace("library\\manifest.yaml", _MANIFEST_LABEL)


def _manifest_entries() -> tuple[list[dict] | None, str | None]:
    """The manifest's resources in file order, or ``(None, reason)`` when unreadable."""
    if not _MANIFEST_PATH.exists():
        return None, None
    try:
        from qa_agent.library.ingest import load_manifest

        return load_manifest(_MANIFEST_PATH), None
    except Exception as e:  # noqa: BLE001 - malformed YAML, missing fields
        return None, _scrub(e)


def _status_label(status: object) -> str:
    key = str(status) if status else None
    return _STATUS_LABELS.get(key) or str(status).replace("_", " ").capitalize()


def _problem_rank(record: dict | None) -> int:
    """0 failed, 1 not registered or not ingested, 2 licence unconfirmed, 3 no problem."""
    if record is not None and record.get("status") == "failed":
        return 0
    if record is None or record.get("status") != "ingested":
        return 1
    return 2 if not record.get("licence_confirmed") else 3


def _sorted_problems_first(resources: list[dict]) -> list[dict]:
    return sorted(resources, key=_problem_rank)  # stable: store order within each rank


# ---------------------------------------------------------------------------
# Display titles: "MIT 6.006 · Lecture 3", not the stored file name
# ---------------------------------------------------------------------------


def _short_name(name: object) -> str:
    """"MIT 6.006" from "MIT 6.006 Introduction to Algorithms"; other names whole."""
    words = str(name or "").split()
    if len(words) > 2 and any(ch.isdigit() for ch in words[1]):
        return f"{words[0]} {words[1]}"
    return " ".join(words)


def _part_label(section: object, url: object = None) -> str:
    """A readable part name from a stored section (a file or page name).

    "6d1ae…_MIT6_006S20_lec3.pdf" -> "Lecture 3", "lesson1.html" -> "Lesson 1",
    "chapter_introduction/index.html" -> "Introduction", "notes/2/" -> "Notes 2".
    """
    stem = _HASH_RE.sub("", _EXT_RE.sub("", str(section or "").strip()))
    parts = [p for p in urlsplit(str(url)).path.split("/") if p] if _is_http(url) else []
    if stem.lower() == "index" and len(parts) >= 2:
        stem = parts[-2]
    m = _PART_RE.search(stem)
    if m:
        return f"{_PART_WORDS[m.group(1).lower()]} {int(m.group(2))}"
    if stem.isdigit() and len(parts) >= 2 and not parts[-2].isdigit():
        return f"{parts[-2].replace('_', ' ').replace('-', ' ').capitalize()} {stem}"
    stem = re.sub(r"^chapter[_-]", "", stem, flags=re.I)
    words = re.sub(r"[_\-]+", " ", stem).strip()
    return words[:1].upper() + words[1:]


def _display_title(name: object, section: object = None, url: object = None) -> str:
    short = _short_name(name) or "Library"
    part = _part_label(section, url) if section else ""
    return f"{short} · {part}" if part else short


def _split_passage_title(title: object) -> tuple[str, str]:
    """A run passage's stored title is "<resource name> - <section>"."""
    text = str(title or "")
    name, sep, section = text.rpartition(" - ")
    return (name, section) if sep else (text, "")


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


def _summary_line(resources: list[dict], manifest: list[dict] | None) -> str:
    """"10 resources · 9 ingested · 1 failed · 3 topics" (and unconfirmed licences when any)."""
    topics = {_topic_label(r.get("topic")) for r in resources} - {""}
    ingested = sum(1 for r in resources if r.get("status") == "ingested")
    failed = sum(1 for r in resources if r.get("status") == "failed")
    unconfirmed = sum(1 for r in resources if not r.get("licence_confirmed"))
    head = ui.fmt_count(len(resources), "resource")
    if manifest is not None and len(manifest) != len(resources):
        head += f" ({len(manifest):,} in the manifest)"
    parts = [head, f"{ingested:,} ingested", f"{failed:,} failed", ui.fmt_count(len(topics), "topic")]
    if unconfirmed:
        parts.append(ui.fmt_count(unconfirmed, "licence") + " not confirmed")
    return " · ".join(parts)


def _resource_rows(manifest: list[dict] | None, resources: list[dict]) -> list[dict]:
    """One row per resource, problem rows first, then manifest order, then store-only records."""
    by_id = {r["id"]: r for r in resources}
    order = [str(e.get("id", "")) for e in manifest or []]
    order += [r["id"] for r in resources if r["id"] not in set(order)]
    entries = {str(e.get("id", "")): e for e in manifest or []}
    rows = []
    for rid in order:
        record, entry = by_id.get(rid), entries.get(rid) or {}
        src = record or entry
        rows.append({
            "Name": src.get("name") or rid,
            "Status": _status_label((record or {}).get("status")) if record else _STATUS_LABELS[None],
            "Licence": _CONFIRMED if (record or {}).get("licence_confirmed") else _UNCONFIRMED,
            "Type": str(src.get("type") or "").capitalize(),
            "Topic": _topic_label(src.get("topic")),
            "Level": src.get("level"),
            "Prerequisites": _list(src.get("prerequisites")),
            "Terms": src.get("licence") or "",
            "Chunks": int((record or {}).get("chunk_count") or 0),
            "In manifest": "✓" if rid in entries else "—",
            "_rank": _problem_rank(record),
        })
    rows.sort(key=lambda row: row["_rank"])  # stable: manifest order within each rank
    for row in rows:
        del row["_rank"]
    return rows


def _styled(df: pd.DataFrame) -> object:
    """Status and Licence set in the verdict inks: Failed in contradicted, Not confirmed in not-found."""
    verdict = ui.tokens()["verdict"]
    status_ink = {"Failed": verdict["contradicted"], "Not registered": verdict["not_found"],
                  "Pending": verdict["pending"], "Ingested": verdict["supported"]}
    licence_ink = {_UNCONFIRMED: verdict["not_found"], _CONFIRMED: verdict["supported"]}

    def ink(mapping: dict[str, str]):
        def cell(value: object) -> str:
            colour = mapping.get(str(value))
            return f"color: {colour}; font-weight: 600" if colour else ""
        return cell

    return df.style.map(ink(status_ink), subset=["Status"]).map(ink(licence_ink), subset=["Licence"])


def _resources_section(manifest: list[dict] | None, manifest_error: str | None, resources: list[dict]) -> None:
    ui.section("Resources")
    if manifest_error:
        st.warning(manifest_error, title=f"{_MANIFEST_LABEL} could not be read")
    rows = _resource_rows(manifest, resources)
    if not rows:
        ui.empty_state(
            "No resources registered yet",
            "Press Ingest resources below to load the manifest into the store and the search index.",
        )
        return
    st.markdown(_summary_line(resources, manifest))
    df = pd.DataFrame(rows)
    if (df["In manifest"] == "✓").all():
        df = df.drop(columns=["In manifest"])  # no constant column (DESIGN.md, Tables)
    st.dataframe(
        _styled(df),
        hide_index=True, row_height=35,
        height=min(len(df), _TABLE_ROWS) * 35 + 38,
        column_config={
            "Name": st.column_config.TextColumn("Name", width="large"),
            "Status": st.column_config.TextColumn("Status", width="small",
                                                  help="The status note is in the resource's record below."),
            "Licence": st.column_config.TextColumn(
                "Licence", width=120, help="Confirmed when the licence text was found on the licence page."),
            "Level": st.column_config.NumberColumn(format="%d", help="1 beginner … 5 advanced"),
            "Prerequisites": st.column_config.ListColumn(help="Resource ids to study first"),
            "Terms": st.column_config.TextColumn("Terms", help="The licence the manifest names"),
            "Chunks": st.column_config.NumberColumn(format="localized"),
            "In manifest": st.column_config.TextColumn("In manifest", width="small"),
        },
        alt="Library resources: status, licence check, type, topic, level, prerequisites, terms and chunk count",
    )


def _chunks_by_topic(resources: list[dict], total_chunks: int) -> None:
    ui.section("Chunks by topic", caption=f"{ui.fmt_count(total_chunks, 'chunk')} stored and indexed")
    if not resources or total_chunks == 0:
        ui.empty_state("No chunks ingested yet", "The counts fill in once resources are fetched and chunked.")
        return
    import altair as alt

    df = (
        pd.DataFrame([{"Topic": _topic_label(r.get("topic")) or "—",
                       "Type": str(r.get("type") or "—").capitalize(),
                       "Chunks": int(r.get("chunk_count") or 0)} for r in resources])
        .groupby(["Topic", "Type"], as_index=False)["Chunks"].sum()
    )
    t = ui.tokens()
    types = sorted(df["Type"].unique())
    palette = [t["ink"], t["chart_neutral_2"], *t["categorical"][2:]][: len(types)]
    topics = df.groupby("Topic")["Chunks"].sum().sort_values(ascending=False).index.tolist()
    chart = alt.Chart(df).mark_bar().encode(
        y=alt.Y("Topic:N", sort=topics, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("sum(Chunks):Q", title="Chunks"),
        color=alt.Color("Type:N", scale=alt.Scale(domain=types, range=palette), title="Type"),
        tooltip=["Topic:N", "Type:N", alt.Tooltip("Chunks:Q", format=",")],
    )
    st.altair_chart(ui.style_chart(chart, height=max(180, 44 * len(topics))), width="stretch",
                    alt="Stored library chunks per topic, split by resource type")


# ---------------------------------------------------------------------------
# Search the standing library
# ---------------------------------------------------------------------------


def _library_hits(index, query: str) -> list[dict]:
    hits = index.search(query, top_k=_SEARCH_LIMIT * _SEARCH_OVERFETCH, where=dict(_LIBRARY_WHERE)) or []
    chunks = [h for h in hits if isinstance(h, dict) and h.get("id") and not h.get("run_id")]
    return chunks[:_SEARCH_LIMIT]


def _links(chips: list[str]) -> str:
    return ('<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.25rem 0.75rem;'
            'min-width:0;margin:0 0 0.5rem">' + "".join(chips) + "</div>")


def _hit_card(hit: dict, rank: int) -> str:
    name = str(hit.get("resource_name") or hit.get("title") or "Library")
    licence = str(hit.get("licence") or "").strip()
    card = ui.passage_card(
        hit.get("text", ""),
        source=f"{name} · {licence}" if licence else name,
        tier=_LIBRARY_TIER,
        score=hit.get("rrf_score"),
        score_label="RRF",
        passage_id=hit.get("id"),
        title=f"{rank}. {_display_title(name, hit.get('section'), hit.get('url'))}",
        max_chars=_SAMPLE_CHARS * 2,
        render=False,
    )
    url = hit.get("url")
    if _is_http(url):
        card += _links([ui.ident(str(url), "link")])
    return card


def _search_section(res: runs.Resources) -> None:
    ui.section(
        "Library search",
        caption=f"Vector and BM25 results merged by reciprocal rank fusion, up to {_SEARCH_LIMIT} chunks.",
    )
    query = st.text_input(
        "Search all library chunks",
        placeholder="gradient descent, attention mechanism, binary search tree",
        icon=":material/search:",
        key="library_query",
    )
    if not query.strip():
        return
    try:
        with st.spinner("Searching the library index…"):
            hits = _library_hits(res.index, query)
    except Exception as exc:  # noqa: BLE001 - a broken index must not break the page
        st.error(_scrub(f"{type(exc).__name__}: {exc}"), title="Library search failed")
        return
    if not hits:
        ui.empty_state("No chunks matched", "Nothing in the indexed library ranks for this query. Try other words.")
        return
    st.caption(f"{ui.fmt_count(len(hits), 'chunk')} from the standing library, not a run, "
               "in rank order. RRF is the fused ranking score.")
    st.html("".join(_hit_card(h, i) for i, h in enumerate(hits, start=1)))


# ---------------------------------------------------------------------------
# The library's stage of a run
# ---------------------------------------------------------------------------


def _run_section(store) -> None:
    ui.section("Library passages in a run", caption="What one run retrieved from the library, and what it kept and cited.")
    run_id = runs.run_picker()
    if not run_id:
        return
    view = load_run(store, run_id)
    if view is None:
        ui.empty_state("Run not found", f"No run with id {run_id} in this database. Pick another run above.")
        return
    lib = [p for p in view.passages if p.source == "library"]
    if view.retrieval is not None:
        mode = str(view.retrieval.get("library_mode") or "none")
        st.caption(f"Library search: {mode} · {_LIBRARY_MODES.get(mode, '')}".rstrip(" ·"))
    elif view.is_legacy:
        st.caption("This run predates step recording: kept and cited are not known.")
    ui.gate_readouts([
        {"label": "Library passages", "value": len(lib), "note": f"of {len(view.passages)} the run stored"},
        {"label": "Kept", "value": sum(p.kept for p in lib), "note": "handed to the draft"},
        {"label": "Cited", "value": sum(p.cited for p in lib), "note": "in the final answer"},
    ])
    if not lib:
        ui.empty_state("No library passages", "This run retrieved nothing from the library.")
        return
    cards = []
    for rank, p in enumerate(lib, start=1):
        marks = [ui.mark("supported" if p.kept else "pending", "Kept" if p.kept else "Not kept")]
        if p.cited:
            marks.append(ui.mark("supported", "Cited"))
        if p.supports:
            marks.append(ui.mark("supported", f"Supports {ui.fmt_count(p.supports, 'claim')}"))
        name, section = _split_passage_title(p.title)
        cards.append(
            ui.passage_card(p.text, p.source, p.tier, score=p.rrf_score, score_label="RRF", passage_id=p.id,
                            title=f"{rank}. {_display_title(name, section, p.url)}",
                            used=p.cited, max_chars=_SAMPLE_CHARS, render=False)
            + _links(marks)
        )
    st.html("".join(cards))


# ---------------------------------------------------------------------------
# Ingestion and records
# ---------------------------------------------------------------------------


def _ingest_summary(summary: object) -> None:
    if not isinstance(summary, dict):
        st.write(summary)
        return
    total = int(summary.get("total_resources") or 0)
    errors = int(summary.get("errors") or 0)
    ui.gate_readouts([
        {"label": "Ingested", "value": int(summary.get("ingested") or 0), "note": f"of {total} in the manifest"},
        {"label": "Skipped", "value": int(summary.get("skipped") or 0), "note": "already registered"},
        {"label": "Errors", "value": errors, "gate": 0, "higher_is_better": False, "scale": max(total, 1),
         "note": "none" if errors == 0 else "see the server log"},
        {"label": "Chunks", "value": int(summary.get("total_chunks") or 0), "note": "stored and indexed"},
    ])
    details = summary.get("details") or {}
    if isinstance(details, dict) and details:
        st.dataframe(
            pd.DataFrame([{"Resource": rid, "Chunks": count} for rid, count in details.items()]),
            hide_index=True, row_height=35, height=min(len(details), _TABLE_ROWS) * 35 + 38,
            alt="Chunks ingested per resource",
        )


def _ingest_section(res: runs.Resources) -> dict | None:
    """The ingestion control; returns the summary when a run completed."""
    ui.section("Ingest from manifest", caption=_MANIFEST_LABEL)
    if not _MANIFEST_PATH.exists():
        st.warning(f"Create {_MANIFEST_LABEL}, then ingest it.", title=f"{_MANIFEST_LABEL} not found")
        return None
    st.caption(
        "Loads every resource in the manifest and ingests its text into the library store "
        "and the search index. Resources already registered are skipped."
    )
    if not st.button("Ingest resources", type="primary", icon=":material/download:", key="library_ingest"):
        return None
    try:
        access.require_owner("Ingesting the library")
    except access.OwnerRequired as exc:
        st.error(str(exc), title="Owner mode needed")
        return None

    summary: dict | None = None
    with st.status("Ingesting resources from the manifest…", expanded=True) as status:
        try:
            from qa_agent.library.ingest import ingest_all

            result = ingest_all(_MANIFEST_PATH, res.store, res.index)
            status.update(label="Ingestion complete", state="complete")
            _ingest_summary(result)
            summary = result if isinstance(result, dict) else {}
        except Exception as e:  # noqa: BLE001 - the status shows the failure
            status.update(label="Ingestion failed", state="error")
            st.error(_scrub(f"{type(e).__name__}: {e}"), title="Ingestion failed")
    return summary


def _record_label(r: dict) -> str:
    n = int(r.get("chunk_count") or 0)
    parts = [str(r.get("name") or r.get("id"))]
    if r.get("status") != "ingested":
        parts.append(_status_label(r.get("status")))
    if not r.get("licence_confirmed"):
        parts.append("licence not confirmed")
    parts.append(ui.fmt_count(n, "chunk") if n else "no chunks")
    return " · ".join(parts)


def _record_body(store, r: dict) -> None:
    status = str(r.get("status") or "pending")
    status_mark = ui.mark({"ingested": "supported", "failed": "contradicted"}.get(status, "pending"),
                          _status_label(status))
    licence = str(r.get("licence") or "").strip()
    licence_mark = ui.mark("supported" if r.get("licence_confirmed") else "not_found",
                           f"{licence} · {_CONFIRMED if r.get('licence_confirmed') else _UNCONFIRMED}"
                           if licence else (_CONFIRMED if r.get("licence_confirmed") else _UNCONFIRMED))
    chips = [status_mark, licence_mark, ui.tier_badge(_LIBRARY_TIER, "library"), ui.ident(r.get("id"), "resource")]
    if _is_http(r.get("url")):
        chips.append(ui.ident(str(r["url"]), "link"))
    st.html(_links(chips))
    notes = []
    if r.get("status_note"):
        notes.append(_scrub(r["status_note"]))
    if r.get("ingested_at"):
        notes.append(f"Registered {ui.fmt_time(r['ingested_at'])}")
    if notes:
        st.caption(" · ".join(notes))
    n = int(r.get("chunk_count") or 0)
    if n <= 0:
        return
    chunks = store.get_resource_chunks(r["id"])
    st.html("".join(
        ui.passage_card(
            c.get("text", ""), tier=_LIBRARY_TIER, passage_id=c.get("id"),
            title=f"Chunk {c.get('sequence', i)}" + (f" · {c['section']}" if c.get("section") else ""),
            max_chars=_SAMPLE_CHARS, render=False,
        )
        for i, c in enumerate(chunks[:_SAMPLE_CHUNKS])
    ))
    if len(chunks) > _SAMPLE_CHUNKS:
        st.caption(f"Showing {_SAMPLE_CHUNKS} of {len(chunks):,} chunks. Search the library above to find others.")


def _records_section(store, resources: list[dict]) -> None:
    """One expander per registered resource; its record and first chunks render only when open."""
    if not resources:
        return
    ui.section("Resource records",
               caption=f"Each record holds the status note, the links, the file names and the first "
                       f"{_SAMPLE_CHUNKS} chunks.")
    for r in _sorted_problems_first(resources):
        icon = _TYPE_ICONS.get(str(r.get("type") or "").lower(), _DEFAULT_ICON)
        box = st.expander(_record_label(r), icon=icon, key=f"library_record_{r['id']}", on_change="rerun")
        if box.open:
            with box:
                _record_body(store, r)
