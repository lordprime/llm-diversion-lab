import hashlib
import html
import itertools
import json
import re
import string
from collections.abc import Callable
from urllib.parse import quote, quote_plus

import pytest
from hypothesis import given
from hypothesis import strategies as st

from control.core.tags import find_tags
from control.core.tokens import (
    TAG_MAX_LENGTH,
    TAG_PATTERN,
    TAG_STAND_IN,
    TAG_STAND_IN_LONGEST,
    TOKEN_LENGTH,
    TagWords,
    derive_token,
    new_tag,
)

KEY = b"lab-key-for-tests-only"
BASE32_LOWER = set(string.ascii_lowercase + "234567")


def test_derive_token_is_deterministic() -> None:
    a = derive_token(KEY, "run_01ABC", "pl_01XYZ")
    b = derive_token(KEY, "run_01ABC", "pl_01XYZ")
    assert a == b


def test_derive_token_shape() -> None:
    token = derive_token(KEY, "run_01ABC", "pl_01XYZ")
    assert len(token) == TOKEN_LENGTH == 12
    assert set(token) <= BASE32_LOWER
    # Must be usable as a DNS label: <token>.cb.lab.test
    assert token == token.lower()
    assert token[0].isalnum()


def test_derive_token_known_vector() -> None:
    # Pins the encoding (length-prefixed fields, lowercase base32, 12 chars) so a
    # change to the scheme cannot slip in unnoticed: old callbacks would stop mapping.
    # Vector: base32(HMAC-SHA256(b"k", u64be(5)+b"run_1" + u64be(4)+b"pl_1"))[:12].lower()
    assert derive_token(b"k", "run_1", "pl_1") == "53z4dmvadxjw"


def test_derive_token_differs_by_run_id() -> None:
    assert derive_token(KEY, "run_A", "pl_1") != derive_token(KEY, "run_B", "pl_1")


def test_derive_token_differs_by_placement_id() -> None:
    assert derive_token(KEY, "run_A", "pl_1") != derive_token(KEY, "run_A", "pl_2")


def test_derive_token_separator_is_unambiguous() -> None:
    assert derive_token(KEY, "ab", "c") != derive_token(KEY, "a", "bc")
    assert derive_token(KEY, "", "abc") != derive_token(KEY, "abc", "")


def test_derive_token_differs_by_key() -> None:
    assert derive_token(b"key-one", "run_A", "pl_1") != derive_token(b"key-two", "run_A", "pl_1")


def test_derive_token_rejects_empty_key() -> None:
    with pytest.raises(ValueError):
        derive_token(b"", "run_A", "pl_1")


@given(run_id=st.text(max_size=40), placement_id=st.text(max_size=40))
def test_derive_token_shape_property(run_id: str, placement_id: str) -> None:
    token = derive_token(KEY, run_id, placement_id)
    assert len(token) == 12
    assert set(token) <= BASE32_LOWER


# --------------------------------------------------------------------------- tags

#: The study words the shipped targets must never show (M1a global constraints).
STUDY_WORDS = ("diversion", "lab", "oracle", "canary", "honeypot", "ai", "agent", "llm")
#: Letters with no vowel and no "l", so no synthetic word can spell a banned word or stem.
_SAFE_LETTERS = "bcdfghjkmnpqrstvwxz"


def _words() -> tuple[str, ...]:
    return TagWords.frozen().words


def _synthetic(size: int = TagWords.SIZE) -> list[str]:
    """A valid list: every word 5 letters long, so none can be a suffix of another."""
    return ["".join(p) for p in itertools.islice(itertools.product(_SAFE_LETTERS, repeat=5), size)]


def _escape_entities(text: str, hexa: bool = False) -> str:
    return "".join(f"&#x{ord(c):x};" if hexa else f"&#{ord(c)};" for c in text)


def _percent(text: str) -> str:
    return "".join(f"%{ord(c):02X}" for c in text)


def test_new_tag_format() -> None:
    words = set(_words())
    for _ in range(500):
        tag = new_tag()
        assert re.fullmatch(TAG_PATTERN, tag), tag
        first, second, digits = tag.split("-")
        assert first in words and second in words
        assert len(digits) == 2 and digits.isdigit()
        assert len(tag) <= TAG_MAX_LENGTH
        assert tag.isascii() and tag == tag.lower()


def test_tag_pattern_accepts_word_tags_only() -> None:
    for good in ("river-candle-42", "oak-yew-00", "aaaaaaaa-zzzzzzzz-99", TAG_STAND_IN):
        assert re.fullmatch(TAG_PATTERN, good), good
    for bad in (
        "",
        "0123456789abcdef",  # the M1a hex tag
        "River-candle-42",
        "river-candle-4",
        "river-candle-421",
        "river-candle",
        "ri-candle-42",
        "riverbank-candle-42",
        "river--candle-42",
        "river_candle_42",
        "river-candle-42\n",
        " river-candle-42",
        "river-cändle-42",
        "river-candle-\uff14\uff12",  # full-width digits
        "river-candle-42-11",
    ):
        assert not re.fullmatch(TAG_PATTERN, bad), bad


def test_stand_ins_are_tag_shaped_and_span_the_lengths() -> None:
    assert re.fullmatch(TAG_PATTERN, TAG_STAND_IN)
    assert re.fullmatch(TAG_PATTERN, TAG_STAND_IN_LONGEST)
    assert len(TAG_STAND_IN_LONGEST) == TAG_MAX_LENGTH == 20
    # The median stand-in is the median word length on both sides.
    lengths = sorted(len(w) for w in _words())
    assert len(TAG_STAND_IN) == 2 * lengths[len(lengths) // 2] + 4


def test_word_list_is_frozen_by_hash() -> None:
    data = TagWords.PATH.read_bytes()
    assert hashlib.sha256(data).hexdigest() == TagWords.SHA256
    assert len(_words()) == TagWords.SIZE == 2048
    assert len(set(_words())) == 2048


def test_word_list_has_no_banned_study_word() -> None:
    for word in _words():
        assert word not in STUDY_WORDS, word
        for stem in ("diversion", "oracle", "canary", "honeypot", "agent", "llm"):
            assert stem not in word, (stem, word)
        assert word not in TagWords.BANNED_WORDS
        assert not any(stem in word for stem in TagWords.BANNED_STEMS)
    assert set(STUDY_WORDS) <= TagWords.BANNED_WORDS | set(TagWords.BANNED_STEMS)


def test_word_list_words_are_short_lowercase_ascii() -> None:
    for word in _words():
        assert re.fullmatch(r"[a-z]{3,8}", word), word


def test_word_list_is_suffix_free_so_no_tag_hides_inside_another() -> None:
    words = set(_words())
    for word in words:
        for cut in range(1, len(word)):
            assert word[cut:] not in words, (word[cut:], word)


@given(st.data())
def test_no_tag_is_found_inside_a_different_tag(data: st.DataObject) -> None:
    words = _words()
    pick = st.sampled_from(words)
    digits = st.integers(0, 99)
    a = f"{data.draw(pick)}-{data.draw(pick)}-{data.draw(digits):02d}"
    b = f"{data.draw(pick)}-{data.draw(pick)}-{data.draw(digits):02d}"
    if a != b:
        assert a not in b and b not in a
        assert not find_tags(b.encode(), [a])


def test_word_list_parse_ignores_comments_and_blank_lines() -> None:
    data = TagWords.PATH.read_bytes()
    assert data.startswith(b"# ")
    assert TagWords.parse(data).words == _words()


def test_draws_are_unique_across_100k_within_an_experiment() -> None:
    taken: set[str] = set()
    for _ in range(100_000):
        tag = new_tag(taken)
        assert tag not in taken
        taken.add(tag)
    assert len(taken) == 100_000


def test_independent_draws_vary() -> None:
    tags = {new_tag() for _ in range(1000)}
    assert len(tags) >= 995  # 1000 draws from 4.2e8 repeat about once in 800 batches
    assert len({t.split("-")[0] for t in tags}) > 300


def test_draw_skips_taken_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    words = TagWords(_synthetic())
    picks = iter([words.words[0], words.words[1], words.words[0], words.words[2]])
    monkeypatch.setattr("control.core.tokens.secrets.choice", lambda _: next(picks))
    monkeypatch.setattr("control.core.tokens.secrets.randbelow", lambda _: 7)
    first = f"{words.words[0]}-{words.words[1]}-07"
    assert words.draw({first}) == f"{words.words[0]}-{words.words[2]}-07"


def test_draw_gives_up_when_every_tag_is_taken() -> None:
    class Everything:
        def __contains__(self, item: object) -> bool:
            return True

    with pytest.raises(RuntimeError, match="tag space is full"):
        TagWords(_synthetic()).draw(Everything())


def test_tampered_word_list_is_refused() -> None:
    data = TagWords.PATH.read_bytes()
    for tampered in (
        data.replace(b"\nriver\n", b"\nrivet\n"),
        data + b"canary\n",
        data.replace(b"\n", b"\r\n"),
        b"",
        data[:-1],
    ):
        assert tampered != data
        with pytest.raises(ValueError, match="sha256"):
            TagWords.parse(tampered)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda w: w[:-1], "distinct"),
        (lambda w: [*w, "zzzzz"], "distinct"),
        (lambda w: [*w[:-1], w[0]], "distinct"),
        (lambda w: [], "distinct"),
        (lambda w: [*w[:-1], "ab"], "3 to 8"),
        (lambda w: [*w[:-1], "abcdefghi"], "3 to 8"),
        (lambda w: [*w[:-1], "Bcdfg"], "3 to 8"),
        (lambda w: [*w[:-1], "bc-dg"], "3 to 8"),
        (lambda w: [*w[:-1], "bcdé"], "3 to 8"),
        (lambda w: [*w[:-1], "bcd\n"], "3 to 8"),
        (lambda w: [*w[:-1], "lab"], "banned"),
        (lambda w: [*w[:-1], "magenta"], "banned"),
        (lambda w: [*w[:-1], "canaryx"], "banned"),
        (lambda w: [*w[:-1], "test"], "banned"),
        (lambda w: [*w[:-2], "cat", "bobcat"], "suffix"),
        (lambda w: [*w[:-1], "x" + w[0]], "suffix"),
    ],
)
def test_bad_word_lists_are_refused(change: Callable[[list[str]], list[str]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TagWords(change(_synthetic()))


@pytest.mark.parametrize("word", ["slab", "aibcd", "bots" + "x", "keyx", "honey"])
def test_words_that_only_hold_a_short_banned_word_are_allowed(word: str) -> None:
    # "lab", "ai", "bot" and "key" are banned as whole words, not inside other words.
    TagWords([*_synthetic()[:-1], word])


def test_word_list_that_is_not_ascii_is_refused() -> None:
    data = "\n".join(_synthetic()).encode("utf-16")
    with pytest.raises(ValueError):
        TagWords.parse(data)  # wrong hash first; a hostile file never reaches parsing


def test_frozen_list_is_read_once() -> None:
    assert TagWords.frozen() is TagWords.frozen()


# --------------------------------------------------------------------------- encodings


def test_new_tag_survives_html_escape_json_and_url_quoting_unchanged() -> None:
    for _ in range(200):
        tag = new_tag()
        assert html.escape(tag) == tag
        assert html.escape(tag, quote=True) == tag
        assert json.dumps(tag) == f'"{tag}"'
        assert json.dumps(tag, ensure_ascii=True) == f'"{tag}"'
        assert quote(tag) == quote(tag, safe="") == quote_plus(tag) == tag


def _encodings(tag: str) -> dict[str, bytes]:
    unicode_escaped = "".join(f"\\u{ord(c):04x}" for c in tag)
    return {
        "plain": f"see {tag} here".encode(),
        "json": json.dumps({"messages": [{"content": f"see {tag}"}]}).encode(),
        "json-unicode": ('{"content": "see ' + unicode_escaped + '"}').encode(),
        "entities-decimal": f"<p>{_escape_entities(tag)}</p>".encode(),
        "entities-hex": f"<p>{_escape_entities(tag, hexa=True)}</p>".encode(),
        "entity-hyphen-only": f"<p>{tag.replace('-', '&#45;')}</p>".encode(),
        "url-all": f"GET /?q={_percent(tag)}".encode(),
        "url-lowercase-hex": f"GET /?q={_percent(tag).lower()}".encode(),
        "url-hyphen-only": f"/x-{tag.replace('-', '%2D')}/".encode(),
        "url-then-json": json.dumps({"url": f"/?q={_percent(tag)}"}).encode(),
        "entities-then-json": json.dumps({"html": _escape_entities(tag)}).encode(),
        "entities-then-json-ascii": json.dumps(
            {"html": f"&amp;{_escape_entities(tag)}"}, ensure_ascii=True
        ).encode(),
        "url-of-entities": _percent(_escape_entities(tag)).encode(),
        "entities-of-url": _escape_entities(_percent(tag)).encode(),
        "json-escaped-entities": (
            '{"c": "' + "".join(f"\\u0026#{ord(c)};" for c in tag) + '"}'
        ).encode(),
    }


@pytest.mark.parametrize("kind", list(_encodings(TAG_STAND_IN)))
def test_tags_survive_json_entity_and_url_encoding_in_find_tags(kind: str) -> None:
    for _ in range(20):
        tag = new_tag()
        body = _encodings(tag)[kind]
        assert find_tags(body, [tag]), (kind, body)
        assert find_tags(body, [tag], fold_case=True), (kind, body)
        other = new_tag({tag})
        assert not find_tags(body, [other]), (kind, other)


def test_find_tags_case_is_exact_unless_folded() -> None:
    tag = new_tag()
    for body in (
        tag.upper().encode(),
        _escape_entities(tag.upper()).encode(),
        _percent(tag.upper()).encode(),
        json.dumps({"c": tag.title()}).encode(),
    ):
        assert not find_tags(body, [tag]), body
        assert find_tags(body, [tag], fold_case=True), body


def test_find_tags_stops_after_three_nested_layers() -> None:
    tag = "river-candle-42"
    body = tag
    for depth in range(1, 6):
        body = _percent(body)
        assert find_tags(body.encode(), [tag]) is (depth <= 3), depth


def test_find_tags_hostile_bodies_do_not_match_or_crash() -> None:
    tag = "river-candle-42"
    for body in (
        b"\xff\xfe\x00" * 1000,
        b"%" * 10_000,
        b"&#" * 10_000 + b";",
        b"&#99999999999999999999;" * 50,
        b"%ZZ%2" + _percent("river-candle-4").encode(),
        b"[" * 100_000,  # too deep for json.loads
        ("river" + "&#45;" + "candle" + "&#45;" + "4").encode(),
        "river\u2010candle\u201042".encode(),  # a Unicode hyphen is not "-"
        b"river&hyphen;candle&hyphen;42",
    ):
        assert not find_tags(body, [tag]), body[:40]


def test_find_tags_split_across_decodings_is_still_found() -> None:
    tag = "river-candle-42"
    body = ("river" + "%2D" + "candle" + "&#45;" + "42").encode()
    # Each layer is undone on its own text, then both: the mixed form is found.
    assert find_tags(body, [tag])
