"""The one parser of JSON in model replies (qa_agent.replyjson)."""

from __future__ import annotations

import pytest

from qa_agent.replyjson import parse_json, parse_json_object, strip_fence

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("reply", [
    '{"a": 1}',
    '  {"a": 1}\n',
    '```json\n{"a": 1}\n```',
    '```\n{"a": 1}```',
    '```json {"a": 1} ```',
    '```json\n{"a": 1}',  # fence never closed
])
def test_object_with_or_without_fence(reply):
    assert parse_json_object(reply) == {"a": 1}


def test_salvage_takes_the_outermost_braces_only_when_asked():
    reply = 'Here you go: {"a": {"b": 2}} Hope that helps.'
    assert parse_json_object(reply) is None
    assert parse_json_object(reply, salvage=True) == {"a": {"b": 2}}


@pytest.mark.parametrize("reply", [None, 3, "", "not json", "{broken", "```\n```"])
def test_unusable_replies_give_none(reply):
    assert parse_json(reply, salvage=True) is None
    assert parse_json_object(reply, salvage=True) is None


def test_a_reply_that_parses_as_a_non_object_is_not_salvaged():
    assert parse_json('[{"a": 1}]', salvage=True) == [{"a": 1}]
    assert parse_json_object('[{"a": 1}]', salvage=True) is None


def test_strip_fence_leaves_plain_text_alone():
    assert strip_fence("  plain text ") == "plain text"
