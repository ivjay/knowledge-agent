"""Datasets page: the eval question set, or the source records behind one run.

A view switch under the title row (bound to ``?view=``, so a link can open
Run records directly) chooses between:

- Question set: evals/questions.jsonl with its version (sha256, first 12
  hex characters, as evals.runner computes it), its type counts, every
  question in a table, and the file as a JSONL download. No run bar.
- Run records: the run bar (runs.run_picker + runs.run_header) in the fixed
  slot, the run's link to the dataset (eval run id, dataset version,
  question id matched by question text), "Cited in the answer" as an open
  reference list, the other stored records in a collapsed expander (rendered
  only when open), grouped by resource: library chunks of one file are one
  row ("Harvard CS50 Introduction to Computer Science · Lecture 3 ·
  3 chunks"), with the display title from the library manifest's resource
  name. Textless records are one line with a link to Transform, which owns
  them. The whole run record (RunView.to_json) is a JSON download.

Stored text reaches HTML only through console.ui helpers or html.escape.
"""

from __future__ import annotations

import html
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from qa_agent.console import nav, runs, ui
from qa_agent.console._pages.evaluations import table_height, type_label
from qa_agent.evals import runner
from qa_agent.evidence.runview import PassageView, RunView, load_run
from qa_agent.evidence.store import EvidenceStore

logger = logging.getLogger(__name__)

VIEW_KEY = "view"
VIEWS = ("Question set", "Run records")
OTHERS_KEY = "datasets_other"
QUESTIONS_FILE = "evals/questions.jsonl"
_FILE_CHARS = 40
_HASH_PREFIX = re.compile(r"^[0-9a-f]{16,}_", re.IGNORECASE)
_LECTURE = re.compile(r"(?:^|[_\-\s])lec(?:ture)?[_\-\s]?0*(\d+)$", re.IGNORECASE)


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def _question_set() -> tuple[list[dict] | None, str | None]:
    try:
        return runner.load_questions(), runner.dataset_version()
    except (OSError, ValueError) as exc:
        logger.warning("Could not read the question set: %s", exc)
        return None, None


# ---------------------------------------------------------------------------
# Question set view
# ---------------------------------------------------------------------------


def _question_set_view(questions: list[dict] | None, version: str | None) -> None:
    version_html = " · " + ui.ident(version, "version") if version else ""
    st.html(f'<div class="pi-section"><h2>Question set</h2><span class="pi-cap">'
            f"{html.escape(QUESTIONS_FILE)}{version_html}</span></div>")
    if questions is None:
        ui.empty_state("Question set not found", f"Add {QUESTIONS_FILE}, then reload this page.")
        return
    types = Counter(q.get("type", "unknown") for q in questions)
    st.caption(f"{ui.fmt_count(len(questions), 'question')}: "
               + " · ".join(f"{n:,} {type_label(t).lower()}" for t, n in types.most_common()))
    st.dataframe(
        pd.DataFrame([{
            "question": q.get("question"),
            "type": type_label(q.get("type")),
            "id": q.get("id"),
            "expected_title": q.get("expected_title") or "—",
            "expected_doi": q.get("expected_doi") or "—",
        } for q in questions]),
        hide_index=True, row_height=35,
        height=table_height(len(questions)),
        column_config={
            "question": st.column_config.TextColumn("Question", width=360),
            "type": st.column_config.TextColumn("Type", width=120),
            "id": st.column_config.TextColumn("Id", width=70),
            "expected_title": st.column_config.TextColumn("Expected paper", width=260),
            "expected_doi": st.column_config.TextColumn("Expected DOI", width=200),
        },
        alt="Every question of the eval set with its type and expected paper",
    )
    try:
        raw = runner.QUESTIONS_FILE.read_text(encoding="utf-8")  # the exact bytes the version hashes
    except OSError:
        raw = "\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n"
    st.download_button(
        "Download question set (JSONL)",
        data=raw,
        file_name=f"questions-{version or 'unversioned'}.jsonl",
        mime="application/jsonl",
        icon=":material/download:",
        on_click="ignore",
        key="datasets_questions_download",
    )


# ---------------------------------------------------------------------------
# Run records view
# ---------------------------------------------------------------------------


def _dataset_link(view: RunView, questions: list[dict] | None, version: str | None) -> None:
    """Which eval run, dataset version and question this run belongs to."""
    run = view.run
    match = {_norm(q.get("question")): q for q in questions or []}.get(_norm(view.question))
    qid = match.get("id") if match else None
    eval_run_id = run.get("eval_run_id")
    if not eval_run_id:
        if qid:
            st.caption(f"Not from an eval run; its question is {qid} of the question set.")
        return
    run_version = run.get("dataset_version")
    bits = [ui.ident(eval_run_id, "eval run"), ui.ident(run_version or "not recorded", "dataset"),
            ui.ident(qid or "not in the current file", "question")]
    st.html('<div class="pi-run-meta">' + " · ".join(bits) + "</div>")
    if run_version and version and run_version != version:
        st.caption(f"Dataset version {run_version} differs from the current file ({version}): "
                   "the question set changed after this run.")
    runs.page_link("evaluations", view.run_id)


@dataclass
class _Record:
    """One bibliography row: a passage, or every chunk of one library file."""

    title: str
    passage: PassageView
    file: str | None = None
    ids: list[str] = field(default_factory=list)
    unit: str = "passage"

    @property
    def count(self) -> int:
        return len(self.ids)


def _part_label(section: str, url: str | None) -> str:
    """A readable part name from a library file name: "3" -> "Lecture 3",
    "…_MIT6_006S20_lec3.pdf" -> "Lecture 3", "main_notes.pdf" -> "Main notes",
    "chapter_introduction/index.html" -> "Introduction"."""
    stem = section.rsplit("/", 1)[-1]
    base = stem.rsplit(".", 1)[0] if "." in stem else stem
    if base.isdigit():
        return f"Lecture {int(base)}"
    lecture = _LECTURE.search(base)
    if lecture:
        return f"Lecture {int(lecture.group(1))}"
    if base.lower() == "index" and url:
        parts = [p for p in urlsplit(url).path.split("/") if p]
        if len(parts) >= 2:
            base = re.sub(r"^chapter[_-]", "", parts[-2], flags=re.IGNORECASE)
    words = re.sub(r"[_\-]+", " ", _HASH_PREFIX.sub("", base)).strip()
    return words[:1].upper() + words[1:]


def _short_file(section: str) -> str:
    """The file name without a leading content hash, cut to 40 characters (raw text, before escaping)."""
    name = _HASH_PREFIX.sub("", section.rsplit("/", 1)[-1])
    return name if len(name) <= _FILE_CHARS else name[: _FILE_CHARS - 1] + "…"


def _resource_of(p: PassageView, resources: list[dict]) -> tuple[dict | None, str]:
    """The manifest resource of a library passage and the file part of its title."""
    title = p.title or ""
    for r in resources:
        name = r.get("name") or ""
        if name and (title == name or title.startswith(name + " - ")):
            return r, title[len(name) + 3:] if title != name else ""
    url = p.url or ""
    for r in resources:
        if r.get("url") and url.startswith(r["url"]):
            return r, ""
    name, _, section = title.partition(" - ")
    return ({"name": name} if name else None), section


def _records(passages: list[PassageView], resources: list[dict]) -> list[_Record]:
    """Group passages into bibliography rows: library chunks by (resource, file),
    other passages by (source, DOI or URL or title)."""
    grouped: dict[tuple, _Record] = {}
    for p in passages:
        if p.source == "library":
            res, section = _resource_of(p, resources)
            name = (res or {}).get("name") or p.title or p.id
            part = _part_label(section, p.url) if section else ""
            key = ("library", name, section)
            title = f"{name} · {part}" if part else name
            # The file name, when it says more than the part label ("lec3.pdf", not "3").
            file = _short_file(section) if "." in section else None
            record = grouped.setdefault(key, _Record(title, p, file, unit="chunk"))
        else:
            key = (p.source, (p.doi or p.url or p.title or p.id).lower())
            record = grouped.setdefault(key, _Record(p.title or p.id, p))
        record.ids.append(p.id)
    return list(grouped.values())


def _reference(n: int, record: _Record) -> str:
    p = record.passage
    title = record.title
    if record.count > 1:
        title += f" · {ui.fmt_count(record.count, record.unit)}"
    return ui.reference(n, title, p.tier, venue=record.file, year=p.year, doi=p.doi,
                        cited_by=p.cited_by_count or None, source=p.source, url=p.url, render=False)


def _resources(store: EvidenceStore, view: RunView) -> list[dict]:
    if not any(p.source == "library" for p in view.passages):
        return []
    try:
        return store.list_resources()
    except Exception as exc:  # noqa: BLE001 - display titles fall back to the stored title
        logger.warning("Could not list library resources: %s", exc)
        return []


def _records_section(store: EvidenceStore, view: RunView) -> None:
    passages = view.passages
    if not passages:
        ui.empty_state("No source records", "Retrieve stored no passage for this run.")
        return
    resources = _resources(store, view)
    textless = [p for p in passages if p.textless and not p.cited]
    cited = _records([p for p in passages if p.cited], resources)
    others_raw = [p for p in passages if not p.cited and not p.textless]
    n_cited = sum(1 for p in passages if p.cited)
    funnel = (f"{n_cited:,} cited of {len(view.kept_ids):,} kept, {len(passages):,} retrieved"
              if not view.is_legacy else f"{n_cited:,} cited of {len(passages):,} retrieved")
    ui.section("Cited in the answer", caption=funnel)
    if cited:
        st.html("".join(_reference(i, r) for i, r in enumerate(cited, start=1)))
    else:
        ui.empty_state("Nothing cited", "The final answer cites no stored passage, or the run has no answer.")
    if others_raw:
        others = _records(others_raw, resources)
        box = st.expander(f"Other records stored for this run ({len(others_raw):,})",
                          icon=":material/library_books:", key=OTHERS_KEY, on_change="rerun")
        if box.open:
            with box:
                start = len(cited) + 1
                st.html("".join(_reference(i, r) for i, r in enumerate(others, start=start)))
    if textless:
        label = f"{ui.fmt_count(len(textless), 'textless record')} (see Transform)"
        st.page_link(nav.page_for("transform"), label=label, icon=nav.ICONS["transform"],
                     query_params={"run": view.run_id})


def _run_records_view(store: EvidenceStore, questions: list[dict] | None, version: str | None) -> None:
    run_id = runs.run_picker()
    view = load_run(store, run_id) if run_id else None
    if view is None:
        if run_id:
            ui.empty_state("Run not found", f"No run with id {run_id}. Pick another run above.")
        return
    runs.run_header(view)
    _dataset_link(view, questions, version)
    _records_section(store, view)
    st.download_button(
        "Download run record (JSON)",
        data=json.dumps(view.to_json(), indent=2),
        file_name=f"run-{view.run_id}.json",
        mime="application/json",
        icon=":material/download:",
        on_click="ignore",
        key="datasets_download",
        help="Everything recorded for this run: steps, passages with text, drafts, claims, the answer and its newest review.",
    )


def render() -> None:
    """Draw the Datasets page."""
    ui.page_header("Datasets")
    picked = st.segmented_control("View", VIEWS, key=VIEW_KEY, bind="query-params", default=VIEWS[0],
                                  required=True, label_visibility="collapsed")
    store = runs.resources().store
    questions, version = _question_set()
    if picked == VIEWS[1]:
        _run_records_view(store, questions, version)
    else:
        _question_set_view(questions, version)
