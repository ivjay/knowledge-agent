"""Guide page: the profile (level and up to five weak topics as chips, an
"Edit profile" form whose save needs owner mode), the Roadmap view (built
from the replay cassettes for "gradient descent", books labelled
"Recommended by X" or "Catalogue match, not a recommendation"), and the Ask
view (always-enabled question form, Run settings naming Claude, guidance
from nodes.guidance.guidance_node with no evidence run); each attributed
line reads "Opinion · <person>" with its source link, and the
attribution-validity share of this answer. Rendering writes nothing.

Offline: conftest.recorded_run (QA_AGENT_MOCK_MODELS=1, Langfuse unconfigured).
"""

from __future__ import annotations

import json

import pytest

from qa_agent.console._pages import guide
from qa_agent.console._pages.guide import _CS_TOPICS, attribution_validity, every_topic_weak
from qa_agent.evidence import learning_store as ls
from qa_agent.evidence.store import EvidenceStore
from qa_agent.models import MockModel

QUESTION = "How should I deepen my ML knowledge?"
NG_URL = "https://www.deeplearning.ai/the-batch/"


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def _ask(at, question: str = QUESTION):
    at.run()
    at.segmented_control(key=guide.PANEL_KEY).set_value("ask").run()
    at.text_input(key="guide_question").set_value(question)  # a form field: sent with the submit
    return at.button(key="guide_ask").click().run()


def test_attribution_validity_is_the_linked_share():
    assert attribution_validity([]) is None
    assert attribution_validity([{"practitioner": "A", "url": "https://a.org"}]) == 1.0
    assert attribution_validity([
        {"practitioner": "A", "url": "https://a.org"},
        {"practitioner": "B", "url": ""},
        {"practitioner": "C", "url": None},
        {"practitioner": "D", "url": "javascript:alert(1)"},
    ]) == pytest.approx(0.25)


def test_guide_render_writes_nothing(recorded_run, page_script):
    store = recorded_run.store
    advice, runs_before = len(store.get_advice()), len(store.list_runs(limit=1000))
    at = page_script("guide").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.segmented_control(key=guide.PANEL_KEY).value == "roadmap"
    assert "No roadmap yet" in _html(at)
    at.segmented_control(key=guide.PANEL_KEY).set_value("ask").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(store.get_advice()) == advice
    assert len(store.list_runs(limit=1000)) == runs_before
    assert ls.list_roadmaps(store, "default") == []
    html = _html(at)
    # the stored profile: level, weak topics as chips, the goal, and Edit profile beside them
    assert "Become an ML engineer" in html
    assert "Level 2 · Familiar" in html
    assert '<span class="pi-topic">generative adversarial networks</span>' in html
    assert at.button(key="guide_edit_profile").label == "Edit profile"
    assert not at.text_area  # the profile form opens only on Edit profile
    # one deck, no method paragraph, and no claim of verification or sources
    text = _text(at)
    assert "not checked against sources" in html
    assert "GOOGLE_AI_KEY" not in text
    assert "no claims are checked" not in text + html
    assert "Verify" not in text and "sources live" not in text
    assert any(c.value.startswith("Draft MockModel") for c in at.caption)
    # the empty state teaches the first question
    assert "No guidance yet" in html


def test_guide_empty_question_is_answered_under_the_field(recorded_run, page_script):
    at = page_script("guide").run()
    at.segmented_control(key=guide.PANEL_KEY).set_value("ask").run()
    assert not at.button(key="guide_ask").disabled
    at.button(key="guide_ask").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [e.value for e in at.error] == ["Type a question first"]
    assert "guide_result" not in at.session_state


def test_guide_default_profile_has_no_weak_topics(recorded_run, page_script, monkeypatch):
    monkeypatch.setattr(EvidenceStore, "get_profile", lambda self, profile_id="default": None)
    at = page_script("guide").run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "No weak topics set" in html and "Level not set" in html
    assert 'class="pi-topic"' not in html


def test_guide_every_topic_weak_asks_for_the_top_three(recorded_run, page_script):
    store = recorded_run.store
    store.update_profile("default", weak_topics=json.dumps(_CS_TOPICS + ["Graph Theory", "Statistics", "Ethics"]))
    assert every_topic_weak(_CS_TOPICS) and not every_topic_weak(_CS_TOPICS[:3])
    at = page_script("guide").run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "All 23 topics marked weak" in html
    assert 'class="pi-topic"' not in html  # no wall of 23 chips
    assert any("Pick your top 3" in (w.proto.title or "") for w in at.warning)
    at.button(key="guide_edit_profile").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.multiselect(key="guide_weak").value == []  # 23 cannot be kept; pick again
    assert any("Pick your top 3" in c.value for c in at.caption)


def test_guide_answers_from_the_guidance_node(recorded_run, page_script):
    store = recorded_run.store
    runs_before = len(store.list_runs(limit=1000))
    at = _ask(page_script("guide"))
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert 'class="pi-prose"' in html and "Opinion" in html  # the guidance in the Reading serif
    assert "[unverified]" not in html + _text(at)  # the node scrubbed the unverified line
    assert "Attribution validity" in html and "no attributed lines" in html
    assert "No guidance yet" not in html
    # a different process: no evidence run was recorded
    assert len(store.list_runs(limit=1000)) == runs_before
    # the answer stays on a plain rerun
    at.run()
    assert "Opinion" in _html(at)


def test_guide_attributed_advice_shows_person_link_and_validity(recorded_run, page_script, monkeypatch):
    reply = ("Opinion: ship one small project end to end before adding theory.\n\n"
             f'— Andrew Ng: "Focus on getting your first system working end-to-end" ({NG_URL})\n\n'
             '— Grace Hopper: "An invented quote nobody stored" (https://example.org)')
    monkeypatch.setattr(MockModel, "_handle_guidance", lambda self, user: reply)
    at = _ask(page_script("guide"))
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-aside" in html and "Opinion · Andrew Ng" in html
    assert f'href="{NG_URL}"' in html
    assert "Unverified: no source link" not in html
    assert "Grace Hopper" not in html + _text(at)  # the unverified attribution was dropped
    assert "Attribution validity" in html and "100%" in html


def test_guide_crisis_question_points_to_professional_help(recorded_run, page_script):
    at = _ask(page_script("guide"), "I want to die, how do I keep studying?")
    assert not at.exception, [e.value for e in at.exception]
    assert any("emergency services" in w.value for w in at.warning)


def _edit_profile(at):
    at.run()
    at.button(key="guide_edit_profile").click().run()
    at.text_area(key="guide_goals").set_value("Ship a compiler")
    at.slider(key="guide_level").set_value(4)
    at.multiselect(key="guide_weak").set_value(["Compiler Design", "Algorithms"])
    return at.button(key="guide_save").click().run()


def test_guide_profile_form_saves(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store = recorded_run.store
    at = _edit_profile(page_script("guide"))
    assert not at.exception, [e.value for e in at.exception]
    profile = store.get_profile("default")
    assert profile["goals"] == "Ship a compiler" and profile["current_level"] == 4
    assert json.loads(profile["weak_topics"]) == ["Compiler Design", "Algorithms"]
    html = _html(at)
    assert '<span class="pi-topic">Compiler Design</span>' in html and "Level 4 · Advanced" in html
    assert not at.text_area  # the form closes after a save


def test_guide_profile_save_needs_owner_mode(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "0")
    store = recorded_run.store
    before = store.get_profile("default")
    at = _edit_profile(page_script("guide"))
    assert not at.exception, [e.value for e in at.exception]
    assert store.get_profile("default")["goals"] == before["goals"]
    assert any("owner mode" in e.value for e in at.error)


def test_guide_attribution_without_a_link_names_nobody():
    from qa_agent.console._pages.guide import _advice_html

    markup = _advice_html({"text": "Build <things>", "practitioner": "Ada Lovelace", "url": "javascript:x"})
    assert "Unverified: no source link" in markup and "pi-mark not_found" in markup
    assert "Ada Lovelace" not in markup and "javascript:" not in markup
    assert "Build &lt;things&gt;" in markup


def test_guide_profile_cancel_closes_the_form_without_saving(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store = recorded_run.store
    before = store.get_profile("default")
    at = page_script("guide").run()
    at.button(key="guide_edit_profile").click().run()
    assert at.text_area(key="guide_goals") and not [b for b in at.button if b.key == "guide_edit_profile"]
    at.text_area(key="guide_goals").set_value("Something else")
    at.button(key="guide_cancel").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.text_area and at.button(key="guide_edit_profile")
    assert store.get_profile("default")["goals"] == before["goals"]


# ---------------------------------------------------------------------------
# Roadmap view
# ---------------------------------------------------------------------------


def _build(at, topic: str = "gradient descent"):
    at.run()
    at.text_input(key="guide_roadmap_topic").set_value(topic)
    return at.button(key="guide_build").click().run()


def test_guide_builds_a_roadmap_from_replay(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store = recorded_run.store
    store.add_book("Deep Learning", "Goodfellow", "https://example.org/rec",
                   "recommended by Ada Example; gradient descent chapter")
    at = _build(page_script("guide", timeout=120))
    assert not at.exception, [e.value for e in at.exception]
    built = ls.list_roadmaps(store, "default")
    assert len(built) == 1 and built[0]["status"] == "ready"
    html = _html(at)
    steps = ls.get_roadmap_steps(store, built[0]["id"])
    assert all(html_escape(s["concept"]) in html for s in steps)
    assert "Next best step" in html
    assert next(p for p in at.page_link if p.label == "Explain in Learn").proto.query_string.startswith("topic=")
    assert "Steps done" in html and "Reviews due" in html
    # books: a recommendation with its recommender, a catalogue match that is not advice
    assert "Recommended by Ada Example" in html and 'href="https://example.org/rec"' in html
    assert "Catalogue match, not a recommendation" in html
    assert "Most cited in OpenAlex" in html
    # every link on the roadmap came from a retrieved record
    candidates = built[0]["candidates"]
    known = {c["url"] for c in candidates["concepts"]} | {r["url"] for r in candidates["resources"]}
    import re
    roadmap_html = next(h.value for h in at.html if 'class="pi-steps"' in h.value)
    for href in re.findall(r'href="([^"]+)"', roadmap_html):
        assert href.replace("&amp;", "&") in known or href.startswith("https://doi.org/")


def html_escape(text: str) -> str:
    import html

    return html.escape(text)


def test_guide_rebuild_skips_the_seven_day_reuse(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store = recorded_run.store
    at = _build(page_script("guide", timeout=120))
    assert not at.exception, [e.value for e in at.exception]
    at.button(key="guide_build").click().run()
    assert len(ls.list_roadmaps(store, "default")) == 1  # reused
    at.checkbox(key="guide_roadmap_refresh").check()
    at.button(key="guide_build").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(ls.list_roadmaps(store, "default")) == 2  # rebuilt


def test_guide_build_needs_owner_mode(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "0")
    at = _build(page_script("guide"))
    assert not at.exception, [e.value for e in at.exception]
    assert any("owner mode" in e.value for e in at.error)
    assert ls.list_roadmaps(recorded_run.store, "default") == []


def test_guide_done_box_marks_a_step(recorded_run, page_script, monkeypatch):
    monkeypatch.setenv("QA_CONSOLE_OWNER", "1")
    store = recorded_run.store
    rid = ls.add_roadmap(store, profile_id="default", goal="GD", topic="gd", level=2, status="ready", steps=[
        {"concept": "Derivative", "resources": [{"id": "R1", "kind": "library", "group": "Library",
                                                 "title": "Calc", "url": "https://example.org/calc"}]},
        {"concept": "Gradient", "prerequisites": [0], "resources": [{"id": "R1", "kind": "library",
                                                                     "group": "Library", "title": "Calc",
                                                                     "url": "https://example.org/calc"}]},
    ])
    at = page_script("guide").run()
    assert not at.exception, [e.value for e in at.exception]
    first = ls.get_roadmap_steps(store, rid)[0]
    at.checkbox(key=f"guide_done_{first['id']}").check().run()
    assert not at.exception, [e.value for e in at.exception]
    assert ls.get_roadmap_steps(store, rid, "default")[0]["status"] == "done"
    assert "1/2" in _html(at)
    link = next(p for p in at.page_link if p.label == "Explain in Learn")
    assert link.proto.query_string == "topic=Gradient"


def test_guide_ask_sends_the_next_step_and_quiz_weak_topics(recorded_run, page_script, monkeypatch):
    store = recorded_run.store
    ls.add_roadmap(store, profile_id="default", goal="GD", topic="gd", level=2, status="ready",
                   steps=[{"concept": "Derivative", "resources": [{"id": "R1"}]}])
    seen = []

    def handle(self, user):
        seen.append(user)
        return "Opinion: practise derivatives."

    monkeypatch.setattr(MockModel, "_handle_guidance", handle)
    at = _ask(page_script("guide"))
    assert not at.exception, [e.value for e in at.exception]
    assert "Next step on the roadmap: Derivative" in seen[0]
