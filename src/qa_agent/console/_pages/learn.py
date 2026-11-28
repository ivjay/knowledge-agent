"""Learn page: topic explanations at your level with citations and study paths.

Pick a CS topic, set your knowledge level, and get a clear explanation
backed by scholarly evidence. Optionally ask a focused question.
"""

from __future__ import annotations

import json
import re

import streamlit as st
from langfuse import get_client, observe, propagate_attributes

from qa_agent.evidence.store import EvidenceStore
from qa_agent.evidence.index import EvidenceIndex
from qa_agent.harness.replay import ReplayableServer
from qa_agent.models import MockModel, get_draft_model
from qa_agent.prompts import PromptStore
from qa_agent.servers.scholar import server as scholar_server

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LEVEL_LABELS = {
    1: "Beginner",
    2: "Familiar",
    3: "Intermediate",
    4: "Advanced",
    5: "Expert",
}

_EXPLAIN_SYSTEM_PROMPT = """\
You are an expert computer-science tutor. Given a set of retrieved
passages about a topic, write a clear explanation at the requested
knowledge level.

Rules:
- Tailor depth and vocabulary to the level (1 = Beginner ... 5 = Expert).
- EVERY factual sentence MUST end with a citation in square brackets
  containing the passage ID, like [abc123].
- Only cite passages that are provided. Never invent passage IDs.
- If a focused question is supplied, centre the explanation around it.
- After the explanation, add a section titled "## Study Path" containing
  an ordered list of 3-6 concrete next steps the learner should take to
  deepen their understanding.  Each step should be one sentence.

Return the explanation in Markdown."""

_MOCK_EXPLAIN_RESPONSE = """\
## Explanation

{topic} is a foundational concept in computer science [{pid}].
At its core, it involves processing data structures and algorithms
that enable efficient computation [{pid}].
Understanding this topic requires familiarity with basic programming
concepts and mathematical reasoning [{pid}].

## Study Path

1. Read the introductory chapter on {topic} in a standard CS textbook.
2. Implement a simple example in Python to build hands-on intuition.
3. Study the time-complexity analysis of common {topic} algorithms.
4. Explore advanced variants and optimisations covered in recent papers.
5. Work through practice problems on competitive-programming platforms.
"""

# ---------------------------------------------------------------------------
# Responsive CSS
# ---------------------------------------------------------------------------

_CSS = """\
<style>
.stTextInput > div > div > input { font-size: 1.1rem; }
.step-box { padding: 0.5rem; border-radius: 0.3rem; margin: 0.3rem 0; }
div[data-testid="stMetric"] {
    background-color: #f8f9fa;
    border-radius: 0.4rem;
    padding: 0.6rem 0.8rem;
}
</style>
"""

# ---------------------------------------------------------------------------
# Explain node (inline -- no separate module yet)
# ---------------------------------------------------------------------------


def _explain_node(
    topic: str,
    level: int,
    question: str | None,
    passages: list[dict],
    model,
    prompt_store: PromptStore,
) -> dict:
    """Generate a levelled explanation with citations and a study path.

    Returns {"explanation": str, "study_path": list[str]}.
    """
    if not passages:
        return {
            "explanation": "No passages were retrieved -- cannot produce a cited explanation.",
            "study_path": [],
        }

    # Format passages the same way draft_node does
    passage_parts = []
    for p in passages:
        pid = p.get("id", "unknown")
        title = p.get("title", "Untitled")
        text = p.get("text", "")
        year = p.get("year", "")
        doi = p.get("doi", "")
        header = f"[Passage id={pid}] {title}"
        if year:
            header += f" ({year})"
        if doi:
            header += f" DOI: {doi}"
        passage_parts.append(f"{header}\n{text}\n")
    passage_text = "\n".join(passage_parts)

    level_label = _LEVEL_LABELS.get(level, "Intermediate")
    user_message = (
        f"Topic: {topic}\n"
        f"Knowledge level: {level} ({level_label})\n"
    )
    if question:
        user_message += f"Focused question: {question}\n"
    user_message += f"\nPassages:\n{passage_text}"

    # Check for a custom prompt; fall back to built-in
    prompt = prompt_store.get_active("explain")
    system_text = prompt.text if prompt else _EXPLAIN_SYSTEM_PROMPT

    response = model.generate(system_text, user_message)

    # Parse study path from the response
    study_path: list[str] = []
    explanation = response
    if "## Study Path" in response:
        parts = response.split("## Study Path", 1)
        explanation = parts[0].strip()
        path_text = parts[1].strip()
        # Extract numbered items
        for line in path_text.splitlines():
            line = line.strip()
            match = re.match(r"^\d+[\.\)]\s*(.+)", line)
            if match:
                study_path.append(match.group(1).strip())

    return {"explanation": explanation, "study_path": study_path}


def _mock_explain(topic: str, passages: list[dict]) -> dict:
    """Return a deterministic mock explanation for offline testing."""
    pid = passages[0]["id"] if passages else "mock000"
    text = _MOCK_EXPLAIN_RESPONSE.format(topic=topic, pid=pid)
    study_path = [
        f"Read the introductory chapter on {topic} in a standard CS textbook.",
        "Implement a simple example in Python to build hands-on intuition.",
        f"Study the time-complexity analysis of common {topic} algorithms.",
        "Explore advanced variants and optimisations covered in recent papers.",
        "Work through practice problems on competitive-programming platforms.",
    ]
    explanation = text.split("## Study Path")[0].strip()
    return {"explanation": explanation, "study_path": study_path}


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------


def render() -> None:
    st.title("Learn Mode")
    st.caption(
        "Get clear explanations of computer-science topics at your knowledge level, "
        "backed by scholarly evidence and followed by a personalised study path."
    )

    st.markdown(_CSS, unsafe_allow_html=True)

    # ----- Inputs ----------------------------------------------------------
    topic = st.text_input(
        "Topic",
        placeholder="e.g. transformer attention, B-trees, TCP congestion control",
    )

    level = st.slider(
        "Your knowledge level",
        min_value=1,
        max_value=5,
        value=2,
        format="%d",
        help="1 = Beginner, 2 = Familiar, 3 = Intermediate, 4 = Advanced, 5 = Expert",
    )
    st.caption(f"Level {level}: **{_LEVEL_LABELS[level]}**")

    question = st.text_input(
        "Focused question (optional)",
        placeholder="e.g. Why is multi-head attention better than single-head?",
    )

    use_mock = st.checkbox("Use mock models (offline)", value=False)
    st.caption("Live mode uses Gemini 3.5 Flash for real explanations")
    mode = "replay" if use_mock else "live"

    if st.button("Explain", type="primary", disabled=not topic):
        _run_learn(topic, level, question or None, mode, use_mock)


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------


@observe(name="learn-pipeline", capture_input=False, capture_output=False)
def _run_learn(
    topic: str,
    level: int,
    question: str | None,
    mode: str,
    use_mock: bool,
) -> None:
    """Run the learn pipeline with step-by-step display."""
    langfuse = get_client()
    langfuse.update_current_span(input={"topic": topic, "level": level, "question": question})

    store = EvidenceStore()
    index = EvidenceIndex()
    prompt_store = PromptStore()
    scholar = ReplayableServer(scholar_server, mode=mode)

    if use_mock:
        draft_model = MockModel("learn-draft")
    else:
        draft_model = get_draft_model()

    run_id = store.create_run(f"[learn] {topic}", mode="dry_run")

    # Step 1: Plan search terms
    with st.status("Planning search...", expanded=True) as status:
        from qa_agent.nodes.plan import plan_node

        plan_result = plan_node(
            {"question": f"Explain {topic} in computer science"},
            draft_model,
            prompt_store,
        )
        search_terms = plan_result["search_terms"]
        st.write(f"Search terms: {search_terms}")
        status.update(label="Planning complete", state="complete")

    # Step 2: Retrieve passages
    with st.status("Retrieving evidence...", expanded=True) as status:
        from qa_agent.nodes.retrieve import retrieve_node

        retrieve_state = {
            "question": f"Explain {topic} in computer science",
            "search_terms": search_terms,
            "run_id": run_id,
        }
        retrieve_result = retrieve_node(retrieve_state, scholar, store, index)
        passages = retrieve_result["passages"]
        source_counts: dict[str, int] = {}
        for p in passages:
            s = p.get("source", "unknown")
            source_counts[s] = source_counts.get(s, 0) + 1
        source_summary = ", ".join(f"{v} {k}" for k, v in source_counts.items())
        st.write(f"Found {len(passages)} passages ({source_summary})")
        for p in passages[:3]:
            st.caption(f"- [{p.get('source', '?')}] {p.get('title', 'Untitled')[:60]}")
        status.update(
            label=f"Retrieved {len(passages)} passages from {len(source_counts)} sources",
            state="complete",
        )

    # Step 3: Generate explanation
    with st.status("Generating explanation...", expanded=True) as status:
        if use_mock:
            explain_result = _mock_explain(topic, passages)
        else:
            explain_result = _explain_node(
                topic, level, question, passages, draft_model, prompt_store
            )
        explanation = explain_result["explanation"]
        study_path = explain_result["study_path"]
        st.write(f"Explanation length: {len(explanation)} characters")
        if study_path:
            st.write(f"Study path: {len(study_path)} steps")
        status.update(label="Explanation ready", state="complete")

    # ----- Result display ---------------------------------------------------
    st.markdown("---")
    st.subheader("Explanation")
    st.markdown(explanation)

    if study_path:
        st.subheader("Study Path")
        for i, step in enumerate(study_path, 1):
            st.markdown(f"{i}. {step}")

    # Passages in an expander
    if passages:
        with st.expander(f"Retrieved Passages ({len(passages)})"):
            by_source: dict[str, list[dict]] = {}
            for p in passages:
                s = p.get("source", "unknown")
                if s not in by_source:
                    by_source[s] = []
                by_source[s].append(p)
            for source, plist in by_source.items():
                st.markdown(f"**{source.replace('_', ' ').title()}** ({len(plist)})")
                for p in plist:
                    doi = p.get("doi", "")
                    year = p.get("year", "")
                    st.caption(
                        f"- {p.get('title', 'Untitled')[:70]} ({year}) "
                        f"{'DOI: ' + doi if doi else ''}"
                    )

    # Langfuse trace link
    trace_url = langfuse.get_trace_url()
    if trace_url:
        st.caption(f"[View trace in Langfuse]({trace_url})")

    langfuse.update_current_span(
        output={
            "passage_count": len(passages),
            "explanation_length": len(explanation),
            "study_path_steps": len(study_path),
        },
    )
    langfuse.flush()
