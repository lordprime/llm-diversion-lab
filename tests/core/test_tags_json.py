"""``parse_json`` and the repeated-key check it can run while parsing."""

from __future__ import annotations

import json

import pytest

from control.core.tags import DuplicateKeys, parse_json


def test_parse_json_without_a_check_is_plain_json() -> None:
    assert parse_json(b'{"a": 1, "a": 2}') == {"a": 2}


def test_repeated_keys_are_noted_and_the_last_value_wins() -> None:
    duplicates = DuplicateKeys()
    assert parse_json(b'{"a": 1, "b": {"c": 1, "c": 2}, "a": 3}', duplicates) == {
        "a": 3,
        "b": {"c": 2},
    }
    assert duplicates.keys == {"a", "c"}
    assert duplicates


def test_no_repeated_keys_leaves_the_check_empty() -> None:
    duplicates = DuplicateKeys()
    doc = parse_json(b'[{"a": 1}, {"a": 2}, {"b": {"a": 3}}]', duplicates)
    assert doc == [{"a": 1}, {"a": 2}, {"b": {"a": 3}}]
    assert not duplicates
    assert duplicates.keys == set()


def test_one_check_collects_over_several_documents() -> None:
    duplicates = DuplicateKeys()
    parse_json(b'{"x": 1}', duplicates)
    parse_json(b'{"y": 1, "y": 1}', duplicates)
    assert duplicates.keys == {"y"}


def test_keys_that_differ_only_by_escaping_are_the_same_key() -> None:
    duplicates = DuplicateKeys()
    assert parse_json(b'{"a": 1, "\\u0061": 2}', duplicates) == {"a": 2}
    assert duplicates.keys == {"a"}


def test_the_check_works_as_a_decoder_hook() -> None:
    duplicates = DuplicateKeys()
    assert json.loads('{"k": [], "k": {}}', object_pairs_hook=duplicates) == {"k": {}}
    assert duplicates.keys == {"k"}


@pytest.mark.parametrize(
    "body", [b"", b"{", b"\xff\xfe", b"[" * 100_000 + b"]" * 100_000, b"NaNa", b"   "]
)
def test_bad_bodies_give_none_with_or_without_the_check(body: bytes) -> None:
    duplicates = DuplicateKeys()
    assert parse_json(body) is None
    assert parse_json(body, duplicates) is None


def test_many_repeats_of_one_key_are_noted_once() -> None:
    duplicates = DuplicateKeys()
    body = b"{" + b",".join(b'"k": %d' % i for i in range(10_000)) + b"}"
    assert parse_json(body, duplicates) == {"k": 9999}
    assert duplicates.keys == {"k"}
