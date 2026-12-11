"""Prompts page: the versioned prompts, what the current run used, and trials.

- Run bar (runs.run_picker + runs.run_header) at the top.
- Versions this run used: runs.prompt_versions of the current run beside the
  versions active now: one line when all match, else only the rows that
  differ. For the chosen prompt, a unified diff of the run's version against
  the active one when they differ.
- Versions: one table with the local SQLite store and Langfuse as two
  columns, so "active locally, not served" is visible, not explained. The
  chosen version's text with Activate. Promote moves the Langfuse label in a
  two-step inline confirm that names the change. Save version (or Save and
  activate) adds a local version. Prompt storage is reached only through
  prompts.PromptStore methods.
- Version trial: n questions of evals/questions.jsonl through the real
  pipeline with that version pinned (run_eval_suite(prompt_overrides=
  {name: version}), eval run id "trial-…"), its thirteen metrics beside the
  latest baseline eval run.

Every write (save, activate, promote, create in Langfuse, run a trial)
calls access.require_owner() before it touches the local store or Langfuse.
"""

from __future__ import annotations

import difflib
import json
import logging
from typing import Any

import pandas as pd
import streamlit as st

from qa_agent.console import access, runs, ui
from qa_agent.console._pages.evaluations import (
    METRIC_SPECS,
    eval_metrics,
    latest_baseline,
    pick_questions,
    run_suite,
    table_height,
)
from qa_agent.evals import runner
from qa_agent.evidence.runview import RunView, load_run
from qa_agent.evidence.store import EvidenceStore
from qa_agent.prompts import (
    PROMPT_NAMES,
    LangfuseNotConfiguredError,
    PromptStore,
    remote_prompt_name,
)

logger = logging.getLogger(__name__)

NAME_KEY = "prompt_name"
_NAME_ANCHOR = "_prompt_name_for_run"
TRIAL_KEY = "prompt_trial_id"
SHOW_KEY = "prompt_show_version"
PROMOTE_KEY = "prompt_promote_pending"
DEFAULT_TRIAL_QUESTIONS = 5


def _owner_or_error(action: str) -> bool:
    """access.require_owner(action); on refusal an error names why and False comes back."""
    try:
        access.require_owner(action)
    except access.OwnerRequired as exc:
        st.error(str(exc), title=f"{action} is not allowed here", icon=":material/lock:")
        return False
    return True


def _v(version: Any) -> str:
    return "—" if version is None else f"v{version}"


def _run_versions(view: RunView | None) -> dict[str, int]:
    raw = (view.run.get("prompt_versions") if view else None) or "{}"
    try:
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return {}
    out: dict[str, int] = {}
    for name, version in (data or {}).items():
        try:
            out[str(name)] = int(version)
        except (TypeError, ValueError):
            continue
    return out


def _used_section(view: RunView | None, used: dict[str, int], active: dict[str, int]) -> None:
    if view is None:
        return
    if not used:
        ui.section("Versions this run used")
        ui.empty_state("No prompt versions recorded",
                       "This run predates prompt version recording, or it never finished.")
        return
    differs = [(name, version, active.get(name)) for name, version in sorted(used.items())
               if active.get(name) != version]
    if not differs:
        ui.section("Versions this run used",
                   caption=f"All {len(used):,} prompts match the active versions.")
        return
    ui.section("Versions this run used",
               caption=f"{len(differs):,} of {len(used):,} prompts differ from the active versions.")
    st.dataframe(
        pd.DataFrame([{"prompt": name, "run_version": _v(version), "active_version": _v(now)}
                      for name, version, now in differs]),
        hide_index=True, row_height=35,
        height=table_height(len(differs)),
        column_config={
            "prompt": st.column_config.TextColumn("Prompt", width=200),
            "run_version": st.column_config.TextColumn("Run used", width=100),
            "active_version": st.column_config.TextColumn("Active now", width=100),
        },
        alt="Prompts whose version in the current run differs from the version active now",
    )


def _diff_section(ps: PromptStore, name: str, run_version: int | None, active: Any) -> None:
    """The run's version against the active one, only when they differ."""
    if active is None or run_version is None or run_version == active.version:
        return
    ui.section("Changes since this run",
               caption=f"{name} v{run_version} (this run) against v{active.version} (active)")
    used = ps.get(name, run_version)
    if used is None:
        st.caption(f"This prompt store no longer has v{run_version} of {name}.")
        return
    diff = "\n".join(difflib.unified_diff(
        used.text.splitlines(), active.text.splitlines(),
        fromfile=f"{name} v{run_version} (this run)", tofile=f"{name} v{active.version} (active)",
        lineterm="",
    ))
    st.code(diff or "(the two versions have the same text)", language="diff")


def _remote(ps: PromptStore, name: str) -> tuple[list[dict] | None, str]:
    """Langfuse versions of name and the state: "ok", "not_configured" or the error text."""
    try:
        return ps.remote_versions(name), "ok"
    except LangfuseNotConfiguredError:
        return None, "not_configured"
    except Exception as exc:  # noqa: BLE001 - Langfuse being down must not break the page
        logger.warning("Langfuse prompt listing failed: %s", exc)
        return None, f"{type(exc).__name__}: {exc}"


def _versions_section(ps: PromptStore, name: str, run_version: int | None,
                      remote: list[dict] | None, remote_state: str) -> None:
    served_remote = ps.source == "langfuse"
    if remote_state == "not_configured":
        caption = "Langfuse is not configured, so the console serves the local active version."
    elif served_remote:
        caption = f"The console serves the Langfuse version labelled {ps.label}; local versions are drafts."
    else:
        caption = "The console serves the local active version; Langfuse versions are not served."
    ui.section(f"Versions of {name}", caption=caption)
    if remote_state not in ("ok", "not_configured"):
        st.warning(remote_state, title="Langfuse versions unavailable", icon=":material/cloud_off:")

    local = {v.version: v for v in ps.get_all_versions(name)}
    by_remote = {int(r["version"]): r for r in remote or []}
    numbers = sorted(set(local) | set(by_remote), reverse=True)
    if not numbers:
        ui.empty_state("No versions", f"Save a first version of {name} below.")
        return
    rows = []
    for n in numbers:
        lv, rv = local.get(n), by_remote.get(n)
        rows.append({
            "version": f"v{n}",
            "local": "—" if lv is None else ("Active" if lv.active else "Stored"),
            "langfuse": "—" if rv is None else (", ".join(rv.get("labels") or []) or "Stored"),
            "created": ui.fmt_time(rv.get("created_at")) if rv and rv.get("created_at") else "—",
            "used": "✓" if n == run_version else "—",
        })
    frame = pd.DataFrame(rows)
    # No constant columns: without a Langfuse listing the caption or warning
    # above says so once; empty dates and an unused prompt drop their column.
    if remote is None:
        frame = frame.drop(columns=["langfuse"])
    if all(r["created"] == "—" for r in rows):
        frame = frame.drop(columns=["created"])
    if all(r["used"] == "—" for r in rows):
        frame = frame.drop(columns=["used"])
    st.dataframe(
        frame,
        hide_index=True, row_height=35,
        height=table_height(len(rows)),
        column_config={
            "version": st.column_config.TextColumn("Version", width=80),
            "local": st.column_config.TextColumn("Local (draft)" if served_remote else "Local (served)", width=120),
            "langfuse": st.column_config.TextColumn(
                "Langfuse (served)" if served_remote else "Langfuse (not served)", width=180,
                help="Langfuse labels on this version; the console serves the one labelled "
                     f"{ps.label}." if served_remote else "Langfuse labels on this version."),
            "created": st.column_config.TextColumn("Created (UTC)", width=150),
            "used": st.column_config.TextColumn("Used by this run", width=130),
        },
        alt=f"Versions of {name} in the local store and in Langfuse",
    )

    shown = st.selectbox("Version text", numbers, key=f"{SHOW_KEY}_{name}", format_func=lambda n: f"v{n}")
    lv, rv = local.get(shown), by_remote.get(shown)
    st.code((lv.text if lv else (rv or {}).get("text")) or "", language="text")
    if lv is not None and not lv.active:
        label = f"Activate v{shown} locally" if served_remote else f"Activate v{shown}"
        if st.button(label, key=f"activate_{name}_{shown}", icon=":material/check_circle:"):
            if _owner_or_error("Activating a prompt version"):
                ps.activate_version(name, shown)
                st.rerun()


def _promote_section(ps: PromptStore, name: str, remote: list[dict]) -> None:
    remote_name = remote_prompt_name(name)
    current = next((int(r["version"]) for r in remote if ps.label in (r.get("labels") or [])), None)
    ui.section(f"Langfuse label {ps.label}",
               caption=f"{remote_name} · {ps.label} is on {_v(current)}" if current
               else f"{remote_name} · no version carries {ps.label} yet")
    pending = st.session_state.get(PROMOTE_KEY)
    if pending and pending.get("name") == name:
        with st.container(border=True):
            st.markdown(f"Move {ps.label} from {_v(pending['from'])} to v{pending['to']} for {remote_name}?")
            with st.container(horizontal=True):
                confirm = st.button("Confirm", type="primary", key=f"promote_confirm_{name}",
                                    icon=":material/check:")
                cancel = st.button("Cancel", key=f"promote_cancel_{name}")
        if cancel:
            st.session_state.pop(PROMOTE_KEY, None)
            st.rerun()
        if confirm and _owner_or_error("Promoting a prompt version"):
            ps.promote(name, int(pending["to"]), ps.label)
            st.session_state.pop(PROMOTE_KEY, None)
            st.rerun()
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        version = st.selectbox("Version", [int(r["version"]) for r in remote], key=f"promote_v_{name}",
                               format_func=lambda v: f"v{v}")
        clicked = st.button(f"Promote to {ps.label}", key=f"promote_{name}", icon=":material/upgrade:")
    if clicked:
        if int(version) == current:
            st.caption(f"v{version} already carries {ps.label}.")
            return
        st.session_state[PROMOTE_KEY] = {"name": name, "from": current, "to": int(version)}
        st.rerun()


def _add_section(ps: PromptStore, name: str, active: Any, remote_ok: bool) -> None:
    ui.section(f"New version of {name}")
    text = st.text_area("Prompt text", value=active.text if active else "", height=200, key=f"new_{name}")
    with st.container(horizontal=True, vertical_alignment="center"):
        activate = st.checkbox("Activate immediately", value=False, key=f"new_activate_{name}")
        save = st.button("Save and activate" if activate else "Save version", type="primary",
                         key=f"save_{name}", icon=":material/save:")
        remote = remote_ok and st.button("Create staging version in Langfuse", key=f"save_remote_{name}")
    if not (save or remote):
        return
    if not text.strip():
        st.error("Type the prompt text, then save.", title="Prompt text is empty", icon=":material/error:")
        return
    if remote:
        if not _owner_or_error("Creating a Langfuse version"):
            return
        version = ps.create_remote_version(name, text, labels=("staging",))
        st.success(f"Created v{version} of {remote_prompt_name(name)} in Langfuse with the label staging.",
                   icon=":material/check:")
        return
    if not _owner_or_error("Saving a prompt version"):
        return
    version = ps.add_version(name, text, activate=activate)
    st.success(f"Saved v{version} of {name}" + (" and made it active." if activate else "."),
               icon=":material/check:")
    st.rerun()


def _comparison(store: EvidenceStore, trial_id: str) -> None:
    baseline = latest_baseline(store, exclude=trial_id)
    trial, n_trial = eval_metrics(store, trial_id)
    base, n_base = eval_metrics(store, baseline) if baseline else ({}, 0)
    ui.section("Trial against the baseline",
               caption=f"Trial {trial_id} · {ui.fmt_count(n_trial, 'question')} · baseline "
                       + (f"{baseline} · {ui.fmt_count(n_base, 'question')}" if baseline
                          else "none: no eval run recorded metrics"))
    rows = []
    for spec in METRIC_SPECS:
        t, b = trial.get(spec.name), base.get(spec.name)
        rows.append({"metric": spec.label, "trial": t, "baseline": b,
                     "change": None if t is None or b is None else t - b, "target": spec.target})
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True, row_height=35,
        height=table_height(len(rows)),
        column_config={
            "metric": st.column_config.TextColumn("Metric", width=200),
            "trial": st.column_config.NumberColumn("Trial", format="%.2f", width=90),
            "baseline": st.column_config.NumberColumn("Baseline", format="%.2f", width=90),
            "change": st.column_config.NumberColumn("Change", format="%+.2f", width=90),
            "target": st.column_config.TextColumn("Target", width="large"),
        },
        alt="The trial eval run's thirteen metrics beside the latest baseline eval run; empty means not measured",
    )
    st.caption("An empty cell was not measured on that eval run's questions.")


def _trial_section(store: EvidenceStore, ps: PromptStore, name: str, active: Any) -> None:
    ui.section("Version trial",
               caption="Questions from evals/questions.jsonl go through the real pipeline with this version "
                       "pinned; every other prompt stays as served now.")
    versions = [v.version for v in ps.get_all_versions(name)]
    if not versions:
        return
    questions = runner.load_questions()
    with st.container(border=True):
        default = versions.index(active.version) if active and active.version in versions else len(versions) - 1
        version = st.selectbox("Version to try", versions, index=default, key="prompt_trial_version",
                               format_func=lambda v: f"{name} v{v}")
        n = int(st.number_input("Questions", min_value=1, max_value=len(questions),
                                value=min(DEFAULT_TRIAL_QUESTIONS, len(questions)), step=1,
                                key="prompt_trial_n", help="Taken round-robin across the question types."))
        cfg = runs.model_controls("prompt")
        go = st.button("Try this version", icon=":material/science:", key="prompt_trial_run")
    if go and _owner_or_error("Running a prompt trial"):
        chosen = pick_questions(questions, None, n)
        trial_id = runner.new_eval_run_id().replace("eval-", "trial-", 1)
        result = run_suite(chosen, cfg, eval_run_id=trial_id, prompt_overrides={name: int(version)},
                           label=f"Trying {name} v{version} on")
        if result is not None:
            st.session_state[TRIAL_KEY] = trial_id
    trial_id = st.session_state.get(TRIAL_KEY)
    if trial_id:
        _comparison(store, trial_id)


def render() -> None:
    """Draw the Prompts page."""
    ui.page_header("Prompts", deck="Which prompt versions a run used, which are active, and how a "
                                   "version scores on the question set.")
    res = runs.resources()
    store, ps = res.store, res.prompt_store
    run_id = runs.run_picker()
    view = load_run(store, run_id) if run_id else None
    if view is not None:
        runs.run_header(view)
    used = _run_versions(view)
    # A name the code no longer uses (compose_post of the retired post
    # pipeline, in a database made before its removal) stays in the store for
    # old runs; it is listed only when the run shown used it.
    names = [n for n in ps.list_names() if n in PROMPT_NAMES or n in used]
    if not names:
        ui.empty_state("No prompts", "The prompt store seeds its defaults on first open; reload this page.")
        return
    active_versions = ps.active_versions()
    _used_section(view, used, active_versions)

    # Open on a prompt this run used differently from now, else one it used.
    anchor = view.run_id if view else None
    if st.session_state.get(_NAME_ANCHOR) != anchor or st.session_state.get(NAME_KEY) not in names:
        differs = [n for n in sorted(used) if n in names and active_versions.get(n) != used[n]]
        same = [n for n in sorted(used) if n in names]
        st.session_state[NAME_KEY] = (differs or same or names)[0]
    st.session_state[_NAME_ANCHOR] = anchor
    name = st.selectbox("Prompt", names, key=NAME_KEY)
    active = ps.get_active(name)

    _diff_section(ps, name, used.get(name), active)
    remote, remote_state = _remote(ps, name)
    _versions_section(ps, name, used.get(name), remote, remote_state)
    if remote:
        _promote_section(ps, name, remote)
    _add_section(ps, name, active, remote_state == "ok")
    _trial_section(store, ps, name, active)
