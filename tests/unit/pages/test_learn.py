"""Learn page: a topic typed here starts the real Learn flow (plan ->
retrieve -> explain -> verify through runs.start_run); a recorded Learn run
reopens with ?run= and shows its verdict, explanation, cited sources, aside,
level-fit rating, study path and quiz, with the run header, rail, readouts,
claims and uncited passages in "How this explanation was checked" (rendered
only while open). The "Earlier explanations" picker lists Learn runs only.

Offline: conftest.recorded_run (MockModel + replay cassettes or the
EvidenceScholar stub, Langfuse unconfigured, QA_AGENT_MOCK_MODELS=1).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from qa_agent.console import runs
from qa_agent.console._pages import learn
from qa_agent.evidence import learning_store as ls
from qa_agent.evidence.store import EvidenceStore
from qa_agent.graph import LEARN_NODE_ORDER, iter_pipeline
from qa_agent.models import MockModel
from tests.unit.pipeline_stubs import EvidenceScholar


def _html(at) -> str:
    return " ".join(h.value for h in at.html)


def _text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def _checked_open(at):
    """Open "How this explanation was checked" (its body renders only when open)."""
    at.session_state[learn.CHECKED_KEY] = True
    return at


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _learn_run(recorded_run, topic: str = "attention", level: int = 2) -> str:
    """One real Learn-flow run on the recorded database (stub scholar, MockModel)."""
    store, index, prompt_store, _ = recorded_run
    model = MockModel("learn-page")
    events = list(iter_pipeline(
        f"Explain {topic}", model, EvidenceScholar(), store, index, prompt_store,
        verify_model=model, flow="learn", extra_state={"topic": topic, "level": level},
    ))
    return events[-1][1]["run_id"]


def _step(store, run_id, seq, node, output, *, model="mock-draft"):
    store.add_run_step(run_id, seq=seq, node=node, attempt=1, started_at=_now(), finished_at=_now(),
                       elapsed_s=0.4, output=output, model=model)


def test_learn_reopens_a_recorded_learn_run(recorded_run, page_script):
    store = recorded_run.store
    rid = _learn_run(recorded_run)
    view_passages = store.get_passages(rid)
    explain = store.get_run_steps(rid, node="explain")[0]["output"]
    assert explain["cited_passage_ids"], "the mock explanation cites passages"

    at = _checked_open(page_script("learn", rid)).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)

    # the explanation from the explain step in the Reading serif, citations
    # renumbered to the Sources list and linked to its rows
    prose = next(h.value for h in at.html if "explained by the provided evidence" in h.value)
    assert 'class="pi-prose"' in prose and 'href="#ref-1">[1]</a>' in prose
    for pid in explain["cited_passage_ids"]:
        assert f"[{pid}]" not in prose
    # the verdict is a mark, not the Demo seal; the picker shows this run
    assert "pi-mark " in html and "pi-seal" not in html
    assert at.selectbox(key=learn.PICKER_KEY).value == rid
    # the run header, readouts (measured only) and ledger sit in the open expander
    assert rid[:8] in html
    assert "Cited" in html and "Faithfulness" in html
    assert "Level fit" not in html and "Not measured" not in html  # not rated yet: no tile, no line
    cited, kept = len(explain["cited_passage_ids"]), len(store.get_run_steps(rid, node="retrieve")[0]["output"]["passage_ids"])
    assert f"{cited}/{kept}" in html
    assert "pi-ledger" in html
    assert 'class="pi-rail read"' in html
    # every passage of the run is in a bibliography (cited first, the rest in the expander)
    assert html.count('class="pi-ref"') == len(view_passages)
    # the study path came from the library, through the explain step
    assert "Dive into Deep Learning" in html
    # hand-off links carry the run; a Learn run has no post, so no Review link
    assert [p.value for p in at.page_link] == ["Observe", "RAG", "Datasets"]
    assert all(p.proto.query_string == f"run={rid}" for p in at.page_link)


def test_learn_checked_expander_renders_nothing_while_closed(recorded_run, page_script):
    rid = _learn_run(recorded_run)
    at = page_script("learn", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "pi-ledger" not in html and "pi-rail" not in html and rid[:8] not in html
    assert not at.page_link
    assert [e.label for e in at.expander][-1] == "How this explanation was checked"
    # the cited sources are on the page itself, numbered
    assert 'id="ref-1"' in html


def test_learn_topic_starts_the_real_learn_flow(recorded_run, page_script):
    store = recorded_run.store
    at = page_script("learn", timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    runs_before = len(store.list_runs(limit=1000))
    # always enabled: an empty topic is answered under the field, no run starts
    assert not at.button(key="learn_explain").disabled
    at.button(key="learn_explain").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [e.value for e in at.error] == ["Type a topic first"]
    assert len(store.list_runs(limit=1000)) == runs_before

    at.text_input(key="learn_topic").set_value("attention")
    at.slider(key="learn_level").set_value(4)
    at.text_input(key="learn_question").set_value("Why does attention weigh tokens?")
    at.button(key="learn_explain").click().run()
    assert not at.exception, [e.value for e in at.exception]

    new = at.session_state[runs.RUN_KEY]
    run = store.get_run(new)
    assert run["origin"] == "learn" and run["mode"] == "replay"
    assert run["question"] == "Why does attention weigh tokens?"
    assert run["status"] in ("verified", "failed_verification", "abstained")
    steps = store.get_run_steps(new)
    assert [s["node"] for s in steps] == list(LEARN_NODE_ORDER)
    explain = steps[2]["output"]
    assert explain["topic"] == "attention" and explain["level"] == 4
    # the step list is cleared once the run is recorded; the persisted run is shown
    assert not at.status
    assert at.query_params["run"] == new
    # the new explanation is the history picker's value, labelled through the status map
    picker = at.selectbox(key=learn.PICKER_KEY)
    assert picker.value == new
    assert picker.format_func(new).endswith(learn.status_label(run["status"]))
    assert "_" not in picker.format_func(new).rsplit(" · ", 1)[-1]


def test_learn_aside_and_study_path_come_from_the_payload(recorded_run, page_script):
    store = recorded_run.store
    rid = store.create_run("Explain <b>B-trees</b>", mode="replay", origin="learn")
    pid = store.add_passage(rid, "openalex", 1, "The ubiquitous B-tree", "B-trees keep keys sorted in nodes.",
                            doi="10.1145/356770.356776", year=1979)
    other = store.add_passage(rid, "wikipedia", 0, "B-tree", "A B-tree is a self-balancing tree.")
    _step(store, rid, 1, "plan", {"search_terms": ["B-tree"], "plan": {}, "fallback": False})
    _step(store, rid, 2, "retrieve", {"passage_ids": [pid, other], "retrieved_count": 2,
                                      "ranked": [{"id": pid, "rank": 1, "kept": True},
                                                 {"id": other, "rank": 2, "kept": True}]}, model=None)
    _step(store, rid, 3, "explain", {
        "explanation": f"A B-tree keeps keys sorted [{pid}].", "cited_passage_ids": [pid],
        "study_path": [{"resource_id": "r1", "title": "<i>Algorithms</i> notes", "type": "course",
                        "url": "javascript:alert(1)", "level": 2, "reason": "foundation"}],
        "aside": "Revising <b>trees</b> feels like counting leaves.", "humour": 2, "level": 3,
        "topic": "B-trees", "passage_count": 2, "chars": 40,
    })
    _step(store, rid, 4, "verify", {
        "claims": [{"claim": "A B-tree keeps keys sorted.", "passage_ids": [pid], "verdict": "supported",
                    "span": "B-trees keep keys sorted"}],
        "faithfulness": 1.0, "verification_passed": True, "claim_count": 1, "supported_count": 1,
    }, model="mock-verify")
    store.finish_run(rid, "verified", duration_s=2.0)

    at = page_script("learn", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    # the aside is the node's, with its humour level; text is escaped
    assert "pi-aside wry" in html and 'title="humour 2 of 3"' in html
    assert "Revising &lt;b&gt;trees&lt;/b&gt;" in html and "<b>trees</b>" not in html
    # study path titles escaped; a non-http url never becomes a link
    assert "&lt;i&gt;Algorithms&lt;/i&gt; notes" in html
    assert "javascript:" not in html
    # explanation renumbered: the cited passage is [1], the uncited one is listed after it
    assert 'A B-tree keeps keys sorted <a class="pi-cite" href="#ref-1">[1]</a>.' in html
    assert "Checked: 1 of 1 claim supported" in html
    assert "Level 3 · Intermediate" in html
    assert 'class="pi-path"' in html
    # the uncited passage, the run header and the readouts are in the open expander
    at = _checked_open(at).run()
    html = _html(at)
    assert "1/2" in html  # cited of kept
    assert "Retrieved, not cited · 1" in html
    assert "Explain &lt;b&gt;B-trees&lt;/b&gt;" in html
    assert "<b>B-trees</b>" not in html  # the question is escaped in the header


def test_learn_level_fit_is_the_learners_own_rating(recorded_run, page_script):
    store = recorded_run.store
    rid = _hand_built_run(store, passed=True)
    before = len(store.get_quiz_results("default"))
    at = page_script("learn", rid).run()
    assert not at.exception
    at.feedback[0].set_value(3).run()  # the fourth star
    assert not at.exception, [e.value for e in at.exception]
    assert ls.get_level_fit(store, "default", rid) == 4
    assert len(store.get_quiz_results("default")) == before  # no fake quiz rows any more
    at = page_script("learn", rid).run()
    assert at.feedback[0].value == 3  # the saved rating comes back


def _answer_quiz(at, store, rid, *, right: bool):
    """Answer every saved item (right or wrong) and press Check my answers."""
    items = ls.get_quiz_items(store, rid)
    for item in items:
        key = f"learn_quiz_a_{item['id']}"
        if item["kind"] == "mcq":
            choice = item["answer_index"] if right else (item["answer_index"] + 1) % 4
            at.radio(key=key).set_value(choice)
        else:
            at.text_input(key=key).set_value(item["answer"] if right else "")
    return at.button(key="learn_quiz_submit").click().run()


def test_learn_quiz_under_mock_models_is_grounded_saved_and_recorded(recorded_run, page_script):
    store = recorded_run.store
    rid = _hand_built_run(store, passed=True)
    cited = set(store.get_run_steps(rid, node="explain")[0]["output"]["cited_passage_ids"])
    at = page_script("learn", rid).run()
    assert at.segmented_control(key=learn.PANEL_KEY).value == "quiz"
    at.button(key="learn_quiz_make").click().run()
    assert not at.exception, [e.value for e in at.exception]
    items = ls.get_quiz_items(store, rid)
    assert items, "MockModel writes a grounded quiz"
    assert {i["passage_id"] for i in items} <= cited  # cited passages only
    radios = [r for r in at.radio if r.key and r.key.startswith("learn_quiz_a_")]
    assert radios and all(r.value is None for r in radios)  # no default choice
    assert "Difficulty" in _html(at)
    # reopening the run shows the same saved quiz, with no button to make another
    at = page_script("learn", rid).run()
    assert not [b for b in at.button if b.key == "learn_quiz_make"]
    at = _answer_quiz(at, store, rid, right=True)
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert f"{len(items)} of {len(items)} correct" in html
    assert "checked" in html  # the mock explanation passed its claim check
    attempts = ls.get_attempts(store, "default", run_id=rid)
    assert len(attempts) == len(items) and {a["passage_id"] for a in attempts} <= cited
    assert ls.card_counts(store, "default")["total"] == len(items)


def test_learn_quiz_locks_after_grading(recorded_run, page_script):
    """A graded quiz cannot be pressed again: no second promotion of the cards."""
    store = recorded_run.store
    rid = _hand_built_run(store, passed=True)
    finished_before = store.get_profile("default")["finished_items"]
    at = page_script("learn", rid).run()
    at.button(key="learn_quiz_make").click().run()
    at = _answer_quiz(page_script("learn", rid).run(), store, rid, right=True)
    assert not at.exception, [e.value for e in at.exception]
    assert not [b for b in at.button if b.key == "learn_quiz_submit"]
    assert not [r for r in at.radio if r.key and r.key.startswith("learn_quiz_a_")]
    items = ls.get_quiz_items(store, rid)
    assert "Graded" in _html(at) + _text(at)
    assert {ls.get_card(store, "default", i["id"])["box"] for i in items} == {2}
    # reopening the run offers the form again, but answering before the
    # cards are due does not move them
    at = _answer_quiz(page_script("learn", rid).run(), store, rid, right=True)
    assert not at.exception, [e.value for e in at.exception]
    assert {ls.get_card(store, "default", i["id"])["box"] for i in items} == {2}
    assert store.get_profile("default")["finished_items"] == finished_before  # no topic finished


def test_learn_offers_no_quiz_after_a_failed_verification(recorded_run, page_script):
    store = recorded_run.store
    rid = _hand_built_run(store, passed=False)
    at = page_script("learn", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "No quiz for this explanation" in _html(at)
    assert not [b for b in at.button if b.key == "learn_quiz_make"]


def test_learn_shows_the_pruned_text(recorded_run, page_script):
    store = recorded_run.store
    rid = _hand_built_run(store, passed=True, pruned=True)
    at = page_script("learn", rid).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "Only the kept sentence" in html and "An unsupported sentence" not in html
    assert "Pruned to the supported claims" in html


def test_learn_review_panel_moves_a_due_card(recorded_run, page_script):
    store = recorded_run.store
    rid = _hand_built_run(store, passed=True)
    at = page_script("learn", rid).run()
    at.button(key="learn_quiz_make").click().run()
    at = _answer_quiz(at, store, rid, right=False)
    assert not at.exception, [e.value for e in at.exception]
    # every card missed: box 1, due tomorrow. Make them due now.
    items = ls.get_quiz_items(store, rid)
    past = ls.iso(datetime.now(UTC).replace(year=2025))
    for item in items:
        card = ls.get_card(store, "default", item["id"])
        assert card["box"] == 1 and card["lapses"] == 1
        ls.upsert_card(store, "default", item["id"], box=1, due_at=past, reviews=card["reviews"],
                       lapses=card["lapses"])
    at = page_script("learn", rid).run()
    panel = at.segmented_control(key=learn.PANEL_KEY)
    assert panel.format_func("review") == f"Review due ({len(items)})"
    panel.set_value("review").run()
    assert not at.exception, [e.value for e in at.exception]
    assert f"{len(items)} due today" in _text(at)
    first = ls.due_cards(store, "default")[0]
    widget = next(w for w in list(at.radio) + list(at.text_input) if w.key and w.key.startswith("learn_review_a_"))
    if first["kind"] == "mcq":
        shown = learn_queue_head(store)
        widget.set_value(shown["answer_index"])
    else:
        widget.set_value(first["answer"])
    at.button(key="learn_review_submit").click().run()
    assert not at.exception, [e.value for e in at.exception]
    card = ls.get_card(store, "default", first["id"])
    assert card["box"] == 2 and card["reviews"] == 2
    assert "Next: box 2" in _html(at)
    assert f"{len(items) - 1} due today" in _text(at)
    assert ls.get_attempts(store, "default", item_id=first["id"])[0]["context"] == "review"


def learn_queue_head(store):
    from qa_agent.nodes import quiz

    return quiz.review_queue(store, "default", limit=1)[0]


def test_learn_roadmap_panel_links_to_guide_when_the_topic_has_no_roadmap(recorded_run, page_script):
    rid = _learn_run(recorded_run)
    at = page_script("learn", rid).run()
    at.segmented_control(key=learn.PANEL_KEY).set_value("roadmap").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Not on a roadmap yet" in _html(at)
    link = next(p for p in at.page_link if p.label == "Build a roadmap on Guide")
    assert link.proto.query_string == "topic=attention"


def test_learn_roadmap_panel_shows_the_step(recorded_run, page_script):
    store = recorded_run.store
    rid = _learn_run(recorded_run)
    ls.add_roadmap(store, profile_id="default", goal="Transformers", topic="transformers", level=2,
                   status="ready", steps=[{"concept": "Embedding", "resources": [{"id": "R1"}]},
                                          {"concept": "Attention", "prerequisites": [0], "resources": [{"id": "R1"}]},
                                          {"concept": "Transformer", "prerequisites": [1],
                                           "resources": [{"id": "R1"}]}])
    at = page_script("learn", rid).run()
    at.segmented_control(key=learn.PANEL_KEY).set_value("roadmap").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Step 2 of 3 in" in _html(at) and "Transformers" in _html(at)
    labels = [p.label for p in at.page_link]
    assert "Previous: Embedding" in labels and "Next: Transformer" in labels


def test_learn_topic_link_prefills_the_form_and_level_defaults_to_the_profile(recorded_run, page_script):
    recorded_run.store.update_profile("default", current_level=4)
    at = page_script("learn")
    at.query_params["topic"] = "B-trees"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.text_input(key="learn_topic").value == "B-trees"
    assert at.slider(key="learn_level").value == 4


def _hand_built_run(store, *, passed: bool, pruned: bool = False) -> str:
    rid = store.create_run("Explain B-trees", mode="replay", origin="learn")
    pid = store.add_passage(rid, "openalex", 1, "The ubiquitous B-tree",
                            "B-trees keep their keys sorted inside large balanced nodes. They suit disks.")
    other = store.add_passage(rid, "wikipedia", 0, "B-tree",
                              "Databases choose B-trees because every node read fills one disk page.")
    _step(store, rid, 1, "plan", {"search_terms": ["B-tree"], "plan": {}, "fallback": False})
    _step(store, rid, 2, "retrieve", {"passage_ids": [pid, other], "retrieved_count": 2,
                                      "ranked": [{"id": pid, "rank": 1, "kept": True},
                                                 {"id": other, "rank": 2, "kept": True}]}, model=None)
    _step(store, rid, 3, "explain", {
        "explanation": f"A B-tree keeps keys sorted [{pid}]. Databases use them [{other}]. An unsupported sentence [{pid}].",
        "cited_passage_ids": [pid, other], "study_path": [], "aside": None, "humour": 0, "level": 3,
        "topic": "B-trees",
    })
    verify = {"claims": [{"claim": "A B-tree keeps keys sorted.", "passage_ids": [pid], "verdict": "supported",
                          "span": "B-trees keep keys sorted"}],
              "faithfulness": 1.0 if passed else 0.5, "verification_passed": passed}
    if pruned:
        verify.update(draft=f"Only the kept sentence [{pid}].", cited_passage_ids=[pid, other])
    _step(store, rid, 4, "verify", verify, model="mock-verify")
    store.finish_run(rid, "verified" if passed else "failed_verification", duration_s=1.0)
    return rid


def test_learn_never_shows_an_ask_run(recorded_run, page_script):
    """A current run from the Ask flow is not borrowed: the picker lists Learn
    runs only and shows the newest one; no dead-end box."""
    store = recorded_run.store
    learn_ids = [r["id"] for r in store.list_runs(limit=1000, origin="learn")]
    at = page_script("learn", recorded_run.run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "Not a Learn run" not in html
    picker = at.selectbox(key=learn.PICKER_KEY)
    assert picker.label == "Earlier explanations"
    assert picker.value == learn_ids[0] != recorded_run.run_id
    assert picker.options == [picker.format_func(rid) for rid in learn_ids]  # Learn runs, newest first
    assert all("_" not in option.rsplit(" · ", 1)[-1] for option in picker.options)  # labels, not enums


def test_learn_without_learn_runs_invites_the_first_topic(recorded_run, page_script, monkeypatch):
    original = EvidenceStore.list_runs

    def no_learn_runs(self, *args, **kwargs):
        return [] if kwargs.get("origin") == "learn" else original(self, *args, **kwargs)

    monkeypatch.setattr(EvidenceStore, "list_runs", no_learn_runs)
    at = page_script("learn", recorded_run.run_id).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "No explanations yet" in html and "Pick a topic above and press Explain topic." in html
    assert not at.selectbox
    assert recorded_run.run_id[:8] not in html  # no run header borrowed from the Ask run


def test_learn_legacy_run_has_no_process_record(recorded_run, page_script):
    legacy = recorded_run.seed["learn_run_ids"][0]
    at = _checked_open(page_script("learn", legacy)).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "No process record" in html
    assert html.count('class="pi-ref"') == len(recorded_run.store.get_passages(legacy))


def test_status_labels_match_the_other_pages():
    """Learn words a run status as every other page does; only "verified"
    reads "Explained". The retired post statuses read "Answered"."""
    from qa_agent.console import runs

    for status, text in runs.STATUS_TEXT.items():
        assert learn.status_label(status) == text
    assert learn.status_label("some_new_state") == "Some new state"
