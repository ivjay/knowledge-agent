"""Smoke test: every workbench page renders under AppTest without raising,
and no page speaks of posts.

Runs offline against a private copy of the seeded and recorded test
database (conftest.recorded_run sets QA_AGENT_DB_PATH, forces mock models
and blanks the Langfuse keys), never against data/. Mock models are also
forced before any page import, and the Langfuse keys are blanked so the
Observe page takes its "not configured" branch instead of calling the cloud
at render time (config loads .env with override=False, so a key already
present in the environment, even empty, wins over the file).
"""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path

import pytest

os.environ["QA_AGENT_MOCK_MODELS"] = "1"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [
    "demo",
    "learn",
    "guide",
    "observe",
    "transform",
    "rag",
    "prompt",
    "evaluations",
    "datasets",
    "analyze",
    "review",
    "monitor",
    "library",
    "test_page",
]

# Pages that cannot render without a live service even in mock mode.
# None today: every page degrades to an offline branch at render time.
NEEDS_NETWORK: dict[str, str] = {}

# The retired post pipeline's vocabulary: no page may show it.
POST_WORDS = re.compile(r"\b(approv\w*|publish\w*|galley|post check|posts?|compos(?:e|ed|ing)|daily cap)\b",
                        re.IGNORECASE)


def _render_page(module: str) -> None:
    """AppTest script: what app.py does around one page."""
    import importlib as _importlib

    from qa_agent.console import runs

    runs.bootstrap()
    _importlib.import_module(f"qa_agent.console._pages.{module}").render()


def _visible_text(at: AppTest) -> str:
    parts = [h.value for h in at.html]
    parts += [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [w.value for w in at.warning] + [i.value for i in at.info]
    parts += [b.label for b in at.button] + [p.label for p in at.page_link]
    parts += [t.label for t in at.toggle] + [s.label for s in at.status]
    text = "\n".join(str(p) for p in parts)
    # The stylesheet is not text a person reads.
    return re.sub(r"<style>.*?</style>", "", text, flags=re.DOTALL)


@pytest.mark.parametrize("module", PAGES)
def test_page_renders_without_exception(module: str, recorded_run, monkeypatch) -> None:
    if module in NEEDS_NETWORK:
        pytest.skip(NEEDS_NETWORK[module])
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    importlib.import_module(f"qa_agent.console._pages.{module}")  # import errors fail loudly here
    at = AppTest.from_function(_render_page, args=(module,), default_timeout=180)
    at.query_params["run"] = recorded_run.run_id
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    found = sorted({m.group(0).lower() for m in POST_WORDS.finditer(_visible_text(at))})
    assert not found, f"{module} shows post vocabulary: {found}"


def test_shell_renders_without_exception(recorded_run) -> None:
    """The st.navigation shell (app.py) renders its default page."""
    # Resolve the path rather than importing the module: app.py runs
    # st.set_page_config and st.navigation at import time.
    app_path = Path(__file__).resolve().parents[2] / "src" / "qa_agent" / "console" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("<style>" in h.value for h in at.html), "Paper & Ink stylesheet not injected"
