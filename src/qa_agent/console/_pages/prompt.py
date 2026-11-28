"""Prompt page: view and manage versioned prompts.

Shows all prompt templates with their versions. Allows activating
different versions and creating new ones.
"""

from __future__ import annotations

import streamlit as st

from qa_agent.prompts import PromptStore


def render() -> None:
    st.title("Prompts")
    st.caption(
        "View and manage versioned prompts for each pipeline node. "
        "Try new versions against the dataset before promoting them."
    )

    try:
        ps = PromptStore()
    except Exception as e:
        st.error(f"Could not load prompt store: {e}")
        return

    names = ps.list_names()
    if not names:
        st.info("No prompts found. Run the pipeline once to seed defaults.")
        return

    selected = st.selectbox("Prompt", names)
    if not selected:
        return

    versions = ps.get_all_versions(selected)
    active = ps.get_active(selected)

    st.subheader(f"Versions of `{selected}`")
    for v in versions:
        status = " (active)" if v.active else ""
        with st.expander(f"v{v.version}{status}"):
            st.code(v.text, language="text")
            if not v.active:
                if st.button(f"Activate v{v.version}", key=f"activate_{selected}_{v.version}"):
                    ps.activate_version(selected, v.version)
                    st.rerun()

    # Add new version
    st.subheader("Add new version")
    new_text = st.text_area(
        "Prompt text",
        value=active.text if active else "",
        height=200,
        key=f"new_{selected}",
    )
    col1, col2 = st.columns(2)
    with col1:
        activate = st.checkbox("Activate immediately", value=True)
    with col2:
        if st.button("Save new version", type="primary"):
            if new_text.strip():
                ver = ps.add_version(selected, new_text, activate=activate)
                st.success(f"Saved v{ver} for `{selected}`" + (" (active)" if activate else ""))
                st.rerun()
            else:
                st.warning("Prompt text cannot be empty.")
