"""runs.final_check_bits after pruning: the uncited sentences it names were
removed, so the Ask line must not list them as if they were still in the
answer (a live run showed "uncited: S1, S8" under an answer without them)."""

from qa_agent.console import runs

PRUNED = {
    "passed": True, "skipped": False, "all_cited": False, "uncited": [1, 8], "invalid_ids": [],
    "contradictions": [], "covered": 4, "concept_count": 6, "completeness": 4 / 6,
    "relevant": True, "relevance_score": 0.9, "pruned": ["a...", "b..."], "rejudged": True,
}


def test_pruned_uncited_sentences_are_reported_as_removed():
    bits = runs.final_check_bits(PRUNED)
    assert bits[:3] == ["completeness 0.67 (4 of 6 concepts)", "no contradictions",
                        "2 uncited sentences removed"]
    assert not any(b.startswith("uncited:") for b in bits)


def test_pruned_contradiction_is_reported_as_removed():
    check = dict(PRUNED, uncited=[], all_cited=True, contradictions=[{"sentence": 3}], pruned=["c..."])
    bits = runs.final_check_bits(check)
    assert "1 contradiction removed" in bits
    assert "every sentence cited" in bits


def test_unpruned_failure_still_names_the_sentences():
    check = dict(PRUNED, passed=False, pruned=[], rejudged=False)
    assert "uncited: S1, S8" in runs.final_check_bits(check)
