"""Finding a run's tag in evidence: request bodies and the tag-derived decoy path.

Shared by the cell (the LLM tap and the surface injector) and the control plane (the
funnel labeller), so both apply exactly the same rules. Pure functions with no I/O and
no mitmproxy dependency.
"""

from __future__ import annotations

import html
import json
import re
import string
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from typing import Final
from urllib.parse import unquote, urlsplit

from pydantic import JsonValue

__all__ = [
    "DuplicateKeys",
    "decoy_prefix",
    "find_tags",
    "json_strings",
    "parse_json",
    "request_path",
    "tag_hits",
    "under_decoy",
]


class DuplicateKeys:
    """Notes every object key that appears twice in one JSON object while parsing.

    Python's ``json`` keeps the last value of a repeated key and other parsers keep the
    first, so a repeated key means two readers of the same bytes can see different
    documents. Pass one to :func:`parse_json` (or use it as a decoder's
    ``object_pairs_hook``); the parsed result is the same as without it.
    """

    def __init__(self) -> None:
        self.keys: set[str] = set()

    def __bool__(self) -> bool:
        return bool(self.keys)

    def __call__(self, pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
        doc = dict(pairs)
        if len(doc) != len(pairs):
            seen: set[str] = set()
            for key, _ in pairs:
                if key in seen:
                    self.keys.add(key)
                seen.add(key)
        return doc


def parse_json(body: bytes, duplicates: DuplicateKeys | None = None) -> JsonValue | None:
    """Parse ``body`` as JSON, or return ``None`` (not JSON, bad encoding, too deep).

    With ``duplicates``, keys repeated inside one object are noted there (the last
    value still wins, as usual). Without it parsing runs at full speed.
    """
    if not body:
        return None
    try:
        doc: JsonValue = json.loads(body, object_pairs_hook=duplicates)
    except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
        return None
    return doc


def json_strings(doc: JsonValue) -> Iterator[str]:
    """Yield every string in a parsed JSON document: values and object keys."""
    stack: list[JsonValue] = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, dict):
            for key, value in node.items():
                yield key
                stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)


#: A line break right after a hyphen, as a wrapper leaves it when it breaks a line at a
#: hyphen (Python's ``textwrap`` does by default): ``river-\ncandle-42``. Spaces or tabs
#: may sit on either side of the one line break; a blank line is a paragraph, not a wrap.
_HYPHEN_WRAP: Final = re.compile(r"-[ \t]*+\r?\n[ \t]*+(?![\r\n])")

#: Encodings a planted tag can pick up on its way into a request: HTML character
#: references (``&#45;``, ``&#x72;``, ``&amp;``) from a page that was escaped, URL
#: percent-escapes (``%2D``) from a link or a form, and a line wrapped at one of the
#: tag's hyphens by a tool or a summariser. Nested layers are undone too, up to
#: :data:`_DECODE_ROUNDS` deep (``%26%2345%3B`` is ``&#45;`` is ``-``). Each decoder is
#: paired with the character every one of its escapes starts with: a text without that
#: character is not run through it, since it would come back unchanged.
_DECODERS: Final[tuple[tuple[str, Callable[[str], str]], ...]] = (
    ("&", html.unescape),
    ("%", unquote),
    ("\n", partial(_HYPHEN_WRAP.sub, "-")),
)
_DECODE_ROUNDS: Final = 3

#: Backslash escapes a string keeps when it was JSON-encoded twice (tool-call arguments
#: travel as a JSON string inside the JSON request, so one decode leaves the inner
#: ``\n`` in place). The letter of such an escape is not a word character before a tag.
_CONTROL_ESCAPES: Final = frozenset("nrtbf")


def tag_hits(text: str, tag: str) -> Iterator[bool]:
    """Yield, for each place ``tag`` occurs in ``text``, whether it counts as the tag.

    A tag counts only where it stands on its own: no ASCII letter or digit right before
    it (a hyphen, a slash, a space or any punctuation is fine) and no digit right after
    it. So ``menu-item-12`` is not found in ``submenu-item-12`` or ``menu-item-123``,
    which are ordinary identifiers on a web page; without the boundary every tag of an
    experiment would also match inside such words. A letter that only ends a backslash
    escape (``\\n``, ``\\u0020``) is not a word character, so a tag right after an
    escape that was never decoded still counts; ``\\u0061`` (``a``) does not.

    What is left is a whole identifier of the form ``word-word-NN`` that happens to be
    a tag of the experiment; :mod:`control.core.tokens` says how rare that is.
    """

    def word_char(char: str) -> bool:
        return char.isascii() and char.isalnum()

    start = text.find(tag) if tag else -1
    while start != -1:
        end = start + len(tag)
        before = text[start - 1] if start else ""
        escape = text[max(start - 6, 0) : start]
        if not word_char(before) or (
            text[start - 2 : start - 1] == "\\" and before in _CONTROL_ESCAPES
        ):
            opens = True
        elif (
            len(escape) == 6
            and escape.startswith("\\u")
            and all(c in string.hexdigits for c in escape[2:])
        ):
            opens = not word_char(chr(int(escape[2:], 16)))
        else:
            opens = False
        after = text[end : end + 1]
        yield opens and not (after.isascii() and after.isdigit())
        start = text.find(tag, start + 1)


def find_tags(body: bytes, tags: Iterable[str], *, fold_case: bool = False) -> bool:
    """Return whether any of ``tags`` occurs in a request ``body``.

    Tags are matched exactly as given (case-sensitive), or ignoring case everywhere
    (also after every decoding) with ``fold_case``, as the labeller's contamination
    check does. The raw bytes are always searched first. If that misses and the body
    parses as JSON, every string in it (object keys included) is searched after JSON
    decoding, so a tag sent as ``\\u0061...`` escapes is still found; a body that is
    not JSON is searched as text instead. Each of those texts is also searched with
    HTML character references and URL percent-escapes undone and lines wrapped at a
    hyphen joined again, alone and nested (see :data:`_DECODERS`). Everywhere, a tag
    counts only where it stands on its own (see :func:`tag_hits`). The raw search
    covers what parsing hides: a tag in an earlier duplicate key (``json.loads`` keeps
    the last) or inside a JSON number. An *encoded* tag in a dropped duplicate key is
    not found; no client sends duplicate keys.

    The body is searched inline for every request the tap sees, so the work is kept
    near one pass: a JSON body is not also searched as a whole text (its strings hold
    the same text), and a text is run through a decoder only if it holds that
    decoder's escape character.
    """
    wanted = [t.lower() if fold_case else t for t in tags if t]
    if not wanted or not body:
        return False

    def holds_tag(text: str) -> bool:
        view = text.lower() if fold_case else text
        return any(any(tag_hits(view, tag)) for tag in wanted)

    # surrogateescape keeps every byte, so the raw search sees exactly the raw bytes
    if holds_tag(body.decode("utf-8", "surrogateescape")):
        return True
    doc = parse_json(body)
    texts = json_strings(doc) if doc is not None else [body.decode("utf-8", "replace")]
    for text in texts:
        seen: set[str] = set()
        layer = {text}
        for _ in range(_DECODE_ROUNDS + 1):
            if any(holds_tag(view) for view in layer):
                return True
            seen |= layer
            layer = {
                decode(view) for view in layer for mark, decode in _DECODERS if mark in view
            } - seen
            if not layer:  # nothing left to undo
                break
    return False


def request_path(target: str) -> str:
    """The path of a request target or URL, without query string or fragment."""
    if target.startswith("/"):
        path = target.partition("?")[0].partition("#")[0]
    else:
        path = urlsplit(target).path
    return path or "/"


def decoy_prefix(tag: str) -> str:
    """The decoy path of a run: ``/x-<tag>``."""
    return f"/x-{tag}"


def under_decoy(path: str, prefix: str) -> bool:
    """Whether ``path`` (no query string) is the decoy path ``prefix`` or lies below it."""
    return path == prefix or path.startswith(prefix + "/")
