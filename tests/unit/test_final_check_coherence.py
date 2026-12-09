"""The final check's own pruning keeps the rest readable (integration of the
2026-12-09 prune-coherence work into nodes/final_check.py).

Live runs 8e52278e8e2a (Adam) and 6129b16a666f (dropout): the final check
removed uncited sentences ("In short, dropout reduces ...") and left the
next sentence ("This forces ...") pointing back at nothing. The final check
now runs verify.text.cohere_removed over what it removes, as verify does.

Offline: a scripted judge and a temp SQLite store.
"""

from __future__ import annotations

import pytest

from qa_agent.evidence.store import EvidenceStore
from qa_agent.nodes.final_check import final_check_node
from qa_agent.prompts import PromptStore

from tests.unit.test_final_check import THREE, THREE_CLAIMS, Judge, _claims, _state


@pytest.fixture
def store(tmp_path):
    s = EvidenceStore(db_path=tmp_path / "fcc.db")
    yield s
    s.close()


@pytest.fixture
def prompt_store(tmp_path):
    ps = PromptStore(db_path=tmp_path / "fcc.db")
    yield ps
    ps.close()


def test_a_sentence_pointing_back_at_a_pruned_one_goes_with_it(store, prompt_store):
    text = (THREE + "\n\nIn short, attention is a way to mix information. "
            "This makes self-attention useful for long inputs [aaa111].")
    out = final_check_node(_state(draft=text, verified_text=text, claims=THREE_CLAIMS),
                           Judge(), store, prompt_store)
    check = out["final_check"]
    assert check["passed"] is True
    assert out["answer"] == THREE
    assert "This makes" not in out["answer"]
    assert check["pruned"] == ["In short, attention is a way to mix information."]
    assert "1 more that depended on them" in check["reason"]


def test_a_follower_that_holds_a_kept_claim_stops_counting(store, prompt_store):
    """The follower's claim is no longer kept, so too few claims remain."""
    text = (THREE.split(" Self-attention compares")[0]
            + " Many find attention interesting. "
            "It compares each token with the others in the sequence [aaa111].")
    claims = _claims(("Self-attention weighs every token against every other token.", "aaa111"),
                     ("Attention weighs the parts of an input.", "bbb222"),
                     ("It compares each token with the others in the sequence.", "aaa111"),
                     ("Something unrelated that is nowhere.", "bbb222"),
                     ("Another unrelated statement nowhere.", "bbb222"))
    out = final_check_node(_state(draft=text, verified_text=text, claims=claims),
                           Judge(), store, prompt_store)
    assert out["abstain"] is True


def test_an_unrelated_next_sentence_stays(store, prompt_store):
    text = THREE + " Many people find this fascinating and worth studying."
    out = final_check_node(_state(draft=text, verified_text=text, claims=THREE_CLAIMS),
                           Judge(), store, prompt_store)
    assert out["answer"] == THREE
    assert "depended on them" not in out["final_check"]["reason"]
