"""Test page: run unit, replay and injection tests from the workbench.

Shows test results with pass/fail status for each test case.
"""

from __future__ import annotations

import subprocess
import sys

import streamlit as st

from qa_agent.config import PROJECT_ROOT


def render() -> None:
    st.title("Test")
    st.caption(
        "Run unit and replay tests from the workbench. "
        "Tests in replay mode use recorded cassettes and need no network."
    )

    col1, col2 = st.columns(2)

    with col1:
        mode = st.selectbox(
            "Test mode",
            ["replay", "record"],
            help="replay = offline (uses cassettes), record = live API calls (saves cassettes)",
        )

    with col2:
        test_filter = st.text_input(
            "Filter (optional)",
            placeholder="e.g. test_scholar or test_config",
            help="pytest -k filter expression",
        )

    if st.button("Run Tests", type="primary"):
        cmd = [
            sys.executable, "-m", "pytest",
            "--tb=short", "-v",
        ]
        if test_filter:
            cmd.extend(["-k", test_filter])

        env = {
            **dict(__import__("os").environ),
            "SCHOLAR_TEST_MODE": mode,
        }

        with st.spinner(f"Running tests in {mode} mode..."):
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(PROJECT_ROOT),
                env=env,
                timeout=120,
            )

        # Show results
        if result.returncode == 0:
            st.success("All tests passed!")
        else:
            st.error(f"Tests failed (exit code {result.returncode})")

        # Parse and display test lines
        st.subheader("Test Results")
        output = result.stdout
        for line in output.splitlines():
            if "PASSED" in line:
                st.markdown(f"  :green[PASS] `{_extract_test_name(line)}`")
            elif "FAILED" in line:
                st.markdown(f"  :red[FAIL] `{_extract_test_name(line)}`")
            elif "SKIPPED" in line:
                st.markdown(f"  :orange[SKIP] `{_extract_test_name(line)}`")
            elif "ERROR" in line and "::" in line:
                st.markdown(f"  :red[ERROR] `{_extract_test_name(line)}`")

        # Full output in expander
        with st.expander("Full output"):
            st.code(output + result.stderr, language="text")

        # Summary line
        for line in output.splitlines():
            if "passed" in line or "failed" in line or "error" in line:
                if "=" in line:
                    st.info(line.strip("= "))


def _extract_test_name(line: str) -> str:
    """Extract test name from a pytest verbose output line."""
    # Format: "tests/unit/test_foo.py::test_name PASSED"
    parts = line.split()
    if parts:
        return parts[0]
    return line
