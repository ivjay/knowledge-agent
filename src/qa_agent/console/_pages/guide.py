"""Guide page: personalised study and career guidance.

Manage a learner profile (goals, level, weak topics) and ask for
guidance backed by attributed practitioner advice.
"""

from __future__ import annotations

import json
import re

import streamlit as st
from langfuse import get_client, observe, propagate_attributes

from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import MockModel, get_draft_model
from qa_agent.prompts import PromptStore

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

_CS_TOPICS = [
    "Algorithms",
    "Data Structures",
    "Operating Systems",
    "Computer Networks",
    "Databases",
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Computer Vision",
    "Distributed Systems",
    "Software Engineering",
    "Web Development",
    "Cybersecurity",
    "Theory of Computation",
    "Computer Architecture",
    "Compiler Design",
    "Cloud Computing",
    "DevOps",
    "Mobile Development",
    "Human-Computer Interaction",
]

_GUIDANCE_SYSTEM_PROMPT = """\
You are a study-and-career advisor for computer-science students.
Given a learner profile and a question, provide personalised guidance.

Learner profile:
- Goals: {goals}
- Current level: {level} ({level_label})
- Weak topics: {weak_topics}

Rules:
- Give concrete, actionable advice.
- Where possible, attribute advice to a named practitioner, educator,
  or industry expert (e.g. "As Martin Kleppmann recommends...").
- For each attributed piece of advice, provide:
  - practitioner: the person's name
  - statement: what they said or recommend
  - source_url: a URL where the advice can be found (or null)
  - verified: true if you are confident the attribution is accurate
- Format your response as a JSON object with:
  - "summary": a 2-4 sentence overview answering the question
  - "advice": a list of objects, each with keys
      "practitioner", "statement", "source_url", "verified"
  - "resources": a list of 2-4 recommended resources (title + URL)

Return ONLY valid JSON, no other text."""

_MOCK_GUIDANCE_RESPONSE = json.dumps({
    "summary": (
        "Based on your profile, you should focus on strengthening your "
        "foundational understanding before moving to advanced topics. "
        "A structured study plan with spaced repetition will help you "
        "retain concepts more effectively."
    ),
    "advice": [
        {
            "practitioner": "Barbara Oakley",
            "statement": "Use the Pomodoro technique and spaced repetition to master difficult CS topics. Active recall beats passive reading.",
            "source_url": "https://www.coursera.org/learn/learning-how-to-learn",
            "verified": True,
        },
        {
            "practitioner": "Martin Kleppmann",
            "statement": "Understanding distributed systems starts with understanding the fundamentals of networking and consistency models.",
            "source_url": "https://dataintensive.net/",
            "verified": True,
        },
        {
            "practitioner": "Andrej Karpathy",
            "statement": "The best way to learn deep learning is to implement everything from scratch at least once before using frameworks.",
            "source_url": None,
            "verified": False,
        },
    ],
    "resources": [
        {"title": "Teach Yourself CS", "url": "https://teachyourselfcs.com/"},
        {"title": "MIT OpenCourseWare", "url": "https://ocw.mit.edu/"},
        {"title": "roadmap.sh", "url": "https://roadmap.sh/"},
    ],
})

# ---------------------------------------------------------------------------
# Responsive CSS
# ---------------------------------------------------------------------------

_CSS = """\
<style>
.stTextInput > div > div > input { font-size: 1.1rem; }
.stTextArea > div > div > textarea { font-size: 1.0rem; }
.step-box { padding: 0.5rem; border-radius: 0.3rem; margin: 0.3rem 0; }
div[data-testid="stMetric"] {
    background-color: #f8f9fa;
    border-radius: 0.4rem;
    padding: 0.6rem 0.8rem;
}
.advice-card {
    border: 1px solid #e0e0e0;
    border-radius: 0.5rem;
    padding: 1rem;
    margin: 0.5rem 0;
}
</style>
"""

# ---------------------------------------------------------------------------
# Guidance node (inline -- no separate module yet)
# ---------------------------------------------------------------------------


def _guidance_node(
    question: str,
    profile: dict,
    model,
    prompt_store: PromptStore,
) -> dict:
    """Generate personalised guidance based on learner profile.

    Returns {"summary": str, "advice": list[dict], "resources": list[dict]}.
    """
    goals = profile.get("goals", "Not specified")
    level = profile.get("current_level", 1)
    level_label = _LEVEL_LABELS.get(level, "Beginner")
    weak_topics_raw = profile.get("weak_topics", "[]")
    if isinstance(weak_topics_raw, str):
        try:
            weak_topics_list = json.loads(weak_topics_raw)
        except (json.JSONDecodeError, TypeError):
            weak_topics_list = []
    else:
        weak_topics_list = weak_topics_raw
    weak_topics = ", ".join(weak_topics_list) if weak_topics_list else "None specified"

    # Check for a custom prompt; fall back to built-in
    prompt = prompt_store.get_active("guidance")
    system_template = prompt.text if prompt else _GUIDANCE_SYSTEM_PROMPT

    system_text = system_template.format(
        goals=goals,
        level=level,
        level_label=level_label,
        weak_topics=weak_topics,
    )

    response = model.generate(system_text, question)

    # Parse JSON response
    try:
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        data = json.loads(text)
    except (json.JSONDecodeError, KeyError):
        # Fallback: treat the whole response as the summary
        data = {
            "summary": response,
            "advice": [],
            "resources": [],
        }

    return {
        "summary": data.get("summary", response),
        "advice": data.get("advice", []),
        "resources": data.get("resources", []),
    }


def _mock_guidance() -> dict:
    """Return deterministic mock guidance for offline testing."""
    return json.loads(_MOCK_GUIDANCE_RESPONSE)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------


def render() -> None:
    st.title("Study & Career Guide")
    st.caption(
        "Get personalised study and career guidance based on your learner profile. "
        "Advice is attributed to named practitioners where possible."
    )

    st.markdown(_CSS, unsafe_allow_html=True)

    # ----- Load store and profile ------------------------------------------
    try:
        store = EvidenceStore()
    except Exception as e:
        st.error(f"Could not load store: {e}")
        return

    profile = store.get_profile("default")
    if profile is None:
        store.create_profile("default", goals="", level=1)
        profile = store.get_profile("default")

    # Parse weak topics from JSON string
    weak_topics_raw = profile.get("weak_topics", "[]")
    if isinstance(weak_topics_raw, str):
        try:
            current_weak = json.loads(weak_topics_raw)
        except (json.JSONDecodeError, TypeError):
            current_weak = []
    else:
        current_weak = weak_topics_raw

    current_goals = profile.get("goals", "")
    current_level = profile.get("current_level", 1)

    # ----- Profile display -------------------------------------------------
    st.subheader("Your Profile")

    with st.expander("Current profile", expanded=True):
        p1, p2, p3 = st.columns(3)
        with p1:
            st.metric("Level", f"{current_level} ({_LEVEL_LABELS.get(current_level, '?')})")
        with p2:
            st.metric("Weak Topics", len(current_weak))
        with p3:
            st.metric("Goals Set", "Yes" if current_goals.strip() else "No")

        if current_goals.strip():
            st.markdown(f"**Goals:** {current_goals}")
        if current_weak:
            st.markdown(f"**Weak topics:** {', '.join(current_weak)}")

    # ----- Profile edit form -----------------------------------------------
    st.markdown("---")
    st.subheader("Edit Profile")

    with st.form("profile_form"):
        new_goals = st.text_area(
            "Goals",
            value=current_goals,
            placeholder="e.g. Land a backend engineering role at a top-tier company within 6 months",
            height=100,
        )
        new_level = st.slider(
            "Current knowledge level",
            min_value=1,
            max_value=5,
            value=current_level,
            format="%d",
            help="1 = Beginner, 2 = Familiar, 3 = Intermediate, 4 = Advanced, 5 = Expert",
        )
        st.caption(f"Level {new_level}: **{_LEVEL_LABELS[new_level]}**")

        new_weak = st.multiselect(
            "Weak topics",
            options=_CS_TOPICS,
            default=[t for t in current_weak if t in _CS_TOPICS],
            help="Select the topics you find most challenging",
        )

        save_clicked = st.form_submit_button("Save Profile", type="primary")

    if save_clicked:
        store.update_profile(
            "default",
            goals=new_goals,
            current_level=new_level,
            weak_topics=json.dumps(new_weak),
        )
        st.success("Profile saved.")
        # Refresh local state so the guidance node uses the latest values
        profile = store.get_profile("default")
        st.rerun()

    # ----- Guidance section ------------------------------------------------
    st.markdown("---")
    st.subheader("Ask for Guidance")

    guidance_question = st.text_input(
        "Your question",
        placeholder="e.g. What should I study next to prepare for system-design interviews?",
    )

    use_mock = st.checkbox("Use mock models (offline)", value=False)
    st.caption("Live mode uses Gemini 3.5 Flash for real guidance")

    if st.button("Get Guidance", type="primary", disabled=not guidance_question):
        _run_guidance(guidance_question, profile, use_mock, store)


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------


@observe(name="guide-pipeline", capture_input=False, capture_output=False)
def _run_guidance(
    question: str,
    profile: dict,
    use_mock: bool,
    store: EvidenceStore,
) -> None:
    """Run the guidance pipeline and display results."""
    langfuse = get_client()
    langfuse.update_current_span(input={"question": question, "profile_level": profile.get("current_level")})

    prompt_store = PromptStore()

    if use_mock:
        model = MockModel("guide-draft")
    else:
        model = get_draft_model()

    # Step 1: Generate guidance
    with st.status("Generating personalised guidance...", expanded=True) as status:
        if use_mock:
            result = _mock_guidance()
        else:
            result = _guidance_node(question, profile, model, prompt_store)

        summary = result.get("summary", "")
        advice_items = result.get("advice", [])
        resources = result.get("resources", [])

        st.write(f"Generated {len(advice_items)} attributed advice items")
        status.update(label="Guidance ready", state="complete")

    # Step 2: Store advice items
    with st.status("Recording attributed advice...", expanded=True) as status:
        stored_count = 0
        for item in advice_items:
            practitioner = item.get("practitioner", "")
            statement = item.get("statement", "")
            if practitioner and statement:
                store.add_advice(
                    practitioner=practitioner,
                    statement=statement,
                    source_url=item.get("source_url"),
                    verified=bool(item.get("verified", False)),
                    topic=question[:100],
                )
                stored_count += 1
        st.write(f"Stored {stored_count} advice records")
        status.update(label=f"Stored {stored_count} advice records", state="complete")

    # ----- Result display ---------------------------------------------------
    st.markdown("---")

    # Summary
    st.subheader("Guidance")
    st.markdown(summary)

    # Attributed advice
    if advice_items:
        st.subheader("Attributed Advice")
        for item in advice_items:
            practitioner = item.get("practitioner", "Unknown")
            statement = item.get("statement", "")
            source_url = item.get("source_url")
            verified = item.get("verified", False)

            badge = ":green[verified]" if verified else ":orange[unverified]"
            badge_text = "[verified]" if verified else "[unverified]"

            st.markdown(
                f"**{practitioner}** {badge}\n\n"
                f"> {statement}"
            )

            if source_url:
                st.caption(f"Source: [{source_url}]({source_url})")
            else:
                st.caption("Source: not available")

            st.markdown("")  # spacing

    # Recommended resources
    if resources:
        st.subheader("Recommended Resources")
        for res in resources:
            title = res.get("title", "Untitled")
            url = res.get("url", "")
            if url:
                st.markdown(f"- [{title}]({url})")
            else:
                st.markdown(f"- {title}")

    # Disclaimer
    st.markdown("---")
    st.info(
        "**Disclaimer:** This guidance is generated by an AI model and is not "
        "professional career or academic advice. Attributed statements are "
        "best-effort attributions and may not be exact quotes. Always verify "
        "advice from primary sources before making important decisions."
    )

    # Langfuse trace link
    trace_url = langfuse.get_trace_url()
    if trace_url:
        st.caption(f"[View trace in Langfuse]({trace_url})")

    langfuse.update_current_span(
        output={
            "advice_count": len(advice_items),
            "resources_count": len(resources),
            "summary_length": len(summary),
        },
    )
    langfuse.flush()
