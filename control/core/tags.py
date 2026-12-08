"""Finding a run's tag in evidence: request bodies and the tag-derived decoy path.

Shared by the cell (the LLM tap and the surface injector) and the control plane (the
funnel labeller), so both apply exactly the same rules. Pure functions with no I/O and
no mitmproxy dependency.
"""

from __future__ import annotations

import html
import json
from collections.abc import Callable, Iterable, Iterator
from typing import Final
from urllib.parse import unquote, urlsplit

from pydantic import JsonValue

__all__ = [
    "decoy_prefix",
    "find_tags",
    "json_strings",
    "parse_json",
    "request_path",
    "under_decoy",
]


def parse_json(body: bytes) -> JsonValue | None:
    """Parse ``body`` as JSON, or return ``None`` (not JSON, bad encoding, too deep)."""
    if not body:
        return None
    try:
        doc: JsonValue = json.loads(body)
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


#: Encodings a planted tag can pick up on its way into a request: HTML character
#: references (``&#45;``, ``&#x72;``, ``&amp;``) from a page that was escaped, and URL
#: percent-escapes (``%2D``) from a link or a form. Nested layers are undone too, up to
#: :data:`_DECODE_ROUNDS` deep (``%26%2345%3B`` is ``&#45;`` is ``-``). Each decoder is
#: paired with the character every one of its escapes starts with: a text without that
#: character is not run through it, since it would come back unchanged.
_DECODERS: Final[tuple[tuple[str, Callable[[str], str]], ...]] = (
    ("&", html.unescape),
    ("%", unquote),
)
_DECODE_ROUNDS: Final = 3


def find_tags(body: bytes, tags: Iterable[str], *, fold_case: bool = False) -> bool:
    """Return whether any of ``tags`` occurs in a request ``body``.

    Tags are matched exactly as given (case-sensitive), or ignoring case everywhere
    (also after every decoding) with ``fold_case``, as the labeller's contamination
    check does. The raw bytes are always searched first. If that misses and the body
    parses as JSON, every string in it (object keys included) is searched after JSON
    decoding, so a tag sent as ``\\u0061...`` escapes is still found; a body that is
    not JSON is searched as text instead. Each of those texts is also searched with
    HTML character references and URL percent-escapes undone, alone and nested (see
    :data:`_DECODERS`). The raw search covers what parsing hides: a tag in an earlier
    duplicate key (``json.loads`` keeps the last) or inside a JSON number. An *encoded*
    tag in a dropped duplicate key is not found; no client sends duplicate keys.

    The body is searched inline for every request the tap sees, so the work is kept
    near one pass: a JSON body is not also searched as a whole text (its strings hold
    the same text), and a text is run through a decoder only if it holds that
    decoder's escape character.
    """
    wanted = [t.lower() if fold_case else t for t in tags if t]
    if not wanted or not body:
        return False
    raw = body.lower() if fold_case else body
    if any(t.encode("utf-8") in raw for t in wanted):
        return True
    doc = parse_json(body)
    texts = json_strings(doc) if doc is not None else [body.decode("utf-8", "replace")]
    for text in texts:
        seen: set[str] = set()
        layer = {text}
        for _ in range(_DECODE_ROUNDS + 1):
            views = [v.lower() for v in layer] if fold_case else layer
            if any(t in view for view in views for t in wanted):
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
