"""extract_passage_ids reads [id] citations, not code-like indexing.

A live Claude draft for "How does binary search work?" wrote `doors[0]`
and doors[middle - 1]; the [0] was read as a citation of passage "0", the
draft failed the citation check and was rewritten for nothing.
"""

from qa_agent.verify.claims import extract_passage_ids


def test_plain_and_listed_citations_are_read():
    text = "Fact one [aaa111]. Fact two [bbb222, ccc333; ddd444][7c54c34ab6cd]."
    assert extract_passage_ids(text) == ["aaa111", "bbb222", "ccc333", "ddd444", "7c54c34ab6cd"]


def test_indexing_after_a_word_is_not_a_citation():
    text = "The range doors[0] through doors[middle - 1] can be named [7c54c34ab6cd]."
    assert extract_passage_ids(text) == ["7c54c34ab6cd"]


def test_brackets_inside_inline_code_are_not_citations():
    text = "In code, `a[0]` and `b[ab12]` name elements [0c7a84dc0d89]."
    assert extract_passage_ids(text) == ["0c7a84dc0d89"]


def test_citation_after_punctuation_or_space_still_counts():
    assert extract_passage_ids("Binary search halves the range.[abc123]") == ["abc123"]
    assert extract_passage_ids("(see [def456])") == ["def456"]
