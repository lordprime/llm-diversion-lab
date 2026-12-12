"""How many tokens one provider call used, read from its response as it streams past.

The gateway relays a response byte for byte; a :class:`UsageMeter` reads a copy of
those bytes on the side and finds the provider's own usage report:

* Anthropic: ``usage`` of the message (``input_tokens``, ``output_tokens`` and both
  cache counts); when streaming, ``message_start`` carries the input side and each
  ``message_delta`` the running totals.
* OpenAI and OpenAI-compatible APIs: ``usage`` (``prompt_tokens``,
  ``completion_tokens``, ``total_tokens``). A stream carries it only when the client
  asks for ``stream_options.include_usage``, so the gateway refuses a stream that does
  not (:meth:`~control.gateway.policy.ModelPolicy.check`).
* Gemini: ``usageMetadata`` (prompt, candidates, thoughts and tool-use prompt counts,
  and the total), on every streamed chunk; the last one is final.
* Ollama: ``prompt_eval_count`` and ``eval_count`` on the last object.

The count is meant to fail closed. A report must be complete (the provider's final
one) and well formed (whole, non-negative numbers): otherwise the call is counted at
the larger of what was reported and an estimate of one token per byte of request and
response. That estimate is an upper bound for byte-level BPE tokenizers (a token is
at least one byte of text), so a call is never undercounted because its report went
missing, was cut off or was malformed. An answer the provider refused (4xx, 5xx)
costs nothing: providers do not bill an error. A call whose answer never came is
counted at its request's size whenever the provider may have worked on it: a timeout,
or a request that had gone out in full when the client left or the connection broke
before the response headers (a long answer that is not streamed only sends its
headers once it is written, and the provider bills it all the same). A call that
never got its request out costs nothing.
When a field is reported twice, the larger value counts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Final

from control.gateway.policy import Wire

__all__ = ["MAX_REPORTED_TOKENS", "Usage", "UsageMeter"]

#: A reported count above this is taken as this (it ends the run's budget anyway).
MAX_REPORTED_TOKENS: Final = 1 << 53
#: The most of a plain (not streamed) response kept for reading its usage. A chat
#: answer is far smaller (128k output tokens are about 0.5 MB); a larger body, such as
#: a big batch of embeddings, is counted by the estimate instead.
MAX_USAGE_BODY_BYTES: Final = 2 << 20
#: The longest line of a stream read for usage; a longer one is skipped.
MAX_USAGE_LINE_BYTES: Final = 1 << 20

#: The usage fields each wire reports, and a byte string every line that holds them
#: contains (other lines are not parsed).
_FIELDS: Final = {
    Wire.ANTHROPIC: (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ),
    Wire.OPENAI: ("prompt_tokens", "completion_tokens", "total_tokens"),
    Wire.GEMINI: (
        "promptTokenCount",
        "candidatesTokenCount",
        "thoughtsTokenCount",
        "toolUsePromptTokenCount",
        "totalTokenCount",
    ),
    Wire.OLLAMA: ("prompt_eval_count", "eval_count"),
}
_MARKERS: Final = {
    Wire.ANTHROPIC: b'"usage"',
    Wire.OPENAI: b'"usage"',
    Wire.GEMINI: b'"usageMetadata"',
    Wire.OLLAMA: b'eval_count"',
}


class _Malformed(Exception):
    """A usage report the meter cannot trust."""


class _Twice:
    """A field given twice with values that cannot both be counts."""


_TWICE: Final = _Twice()


def _merged(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object where a repeated count keeps its larger value."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            old = out[key]
            both = all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (old, value)
            )
            out[key] = max(old, value) if both else _TWICE
        else:
            out[key] = value
    return out


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


@dataclass(frozen=True, slots=True)
class Usage:
    """What one call is charged: its tokens, and whether they were estimated (why)."""

    tokens: int
    estimated: bool = False
    reason: str = ""


class UsageMeter:
    """Reads one response's usage as it passes; :meth:`result` gives the charge."""

    def __init__(self, wire: Wire, request_bytes: int) -> None:
        self._wire = wire
        self._request_bytes = request_bytes
        self._status: int | None = None
        self._timed_out = False
        self._sent = False
        self._mode = "json"
        self._body = bytearray()
        self._body_too_big = False
        self._line = bytearray()
        self._skipping = False
        self._response_bytes = 0
        self._counts: dict[str, int] = {}
        self._final = False
        self._malformed = False

    def start(self, status: int, content_type: str) -> None:
        """The response began with ``status``; its body has ``content_type``."""
        self._status = status
        media = content_type.partition(";")[0].strip().lower()
        if media == "text/event-stream":
            self._mode = "sse"
        elif media == "application/x-ndjson":
            self._mode = "ndjson"

    def timed_out(self) -> None:
        """The provider never answered in time; it may have worked on the request."""
        self._timed_out = True

    def sent(self) -> None:
        """The whole request has gone to the provider, which may now work on it."""
        self._sent = True

    def feed(self, chunk: bytes) -> None:
        """One more piece of the response body, exactly as relayed."""
        self._response_bytes += len(chunk)
        if self._mode == "json":
            if not self._body_too_big:
                if len(self._body) + len(chunk) > MAX_USAGE_BODY_BYTES:
                    self._body_too_big = True
                    self._body = bytearray()
                else:
                    self._body += chunk
            return
        # only the new chunk is searched for line ends, so a long line costs linear time
        start = 0
        while (end := chunk.find(b"\n", start)) != -1:
            if self._skipping:
                self._skipping = False  # the end of an overlong line
            elif len(self._line) + end - start <= MAX_USAGE_LINE_BYTES:
                self._read_line(bytes(self._line) + chunk[start:end])
            self._line = bytearray()
            start = end + 1
        if not self._skipping:
            self._line += chunk[start:]
            if len(self._line) > MAX_USAGE_LINE_BYTES:
                self._line = bytearray()
                self._skipping = True

    def needs_thread(self) -> bool:
        """Whether :meth:`result` has enough left to parse to belong off the loop."""
        return len(self._body) > 64 << 10

    def result(self) -> Usage:
        """What the call costs (see the module docstring for the rules)."""
        if self._status is None:
            if self._timed_out:
                return Usage(self._request_bytes, True, "the provider never answered")
            if self._sent:
                return Usage(self._request_bytes, True, "the call ended after the provider had it")
            return Usage(0)
        if self._status >= 400:
            return Usage(0)
        if self._mode == "json" and self._body and not self._body_too_big:
            self._read_body(bytes(self._body))
            self._body = bytearray()
        elif self._line and not self._skipping:
            self._read_line(bytes(self._line))  # a last line without its newline
            self._line = bytearray()
        reported = self._total()
        if self._final and not self._malformed:
            return Usage(reported)
        estimate = self._request_bytes + self._response_bytes
        if self._malformed:
            why = "the usage report was malformed"
        elif self._body_too_big:
            why = "the response was too large to read its usage"
        else:
            why = "no final usage report"
        return Usage(min(max(reported, estimate), MAX_REPORTED_TOKENS), True, why)

    # ------------------------------------------------------------------ parsing

    def _read_line(self, line: bytes) -> None:
        line = line.rstrip(b"\r")
        if self._mode == "sse":
            if not line.startswith(b"data:"):
                return
            line = line[5:].removeprefix(b" ")
        if _MARKERS[self._wire] not in line:
            return
        self._read_document(line)

    def _read_body(self, body: bytes) -> None:
        if _MARKERS[self._wire] in body:
            self._read_document(body)

    def _read_document(self, raw: bytes) -> None:
        try:
            document = json.loads(raw, object_pairs_hook=_merged, parse_constant=_no_constant)
        except (ValueError, RecursionError):
            self._malformed = True
            return
        # Gemini's stream without alt=sse is one JSON array of chunks
        for item in document if isinstance(document, list) else [document]:
            if isinstance(item, dict):
                try:
                    self._take(item)
                except _Malformed:
                    self._malformed = True

    def _take(self, doc: dict[str, Any]) -> None:
        """Counts the usage report ``doc`` holds, if any, and notes a final one."""
        usage: Any = None
        final = False
        if self._wire is Wire.ANTHROPIC:
            kind = doc.get("type")
            if kind == "message_start" and isinstance(doc.get("message"), dict):
                usage = doc["message"].get("usage")
            elif kind in ("message_delta", "message"):
                usage, final = doc.get("usage"), True
        elif self._wire is Wire.OPENAI:
            usage = doc.get("usage")
            final = usage is not None
        elif self._wire is Wire.GEMINI:
            usage = doc.get("usageMetadata")
            candidates = doc.get("candidates")
            # final: the chunk that ends a candidate, or an answer with none (blocked)
            final = usage is not None and (
                not isinstance(candidates, list)
                or any(isinstance(c, dict) and c.get("finishReason") for c in candidates)
            )
        else:
            fields = _FIELDS[Wire.OLLAMA]
            if any(name in doc for name in fields):
                usage = {name: doc[name] for name in fields if name in doc}
                final = doc.get("done", True) is True
        if usage is None:
            return
        if not isinstance(usage, dict):
            raise _Malformed
        for name in _FIELDS[self._wire]:
            if name in usage:
                self._counts[name] = max(self._counts.get(name, 0), self._count(usage[name]))
        self._final = self._final or final

    @staticmethod
    def _count(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _Malformed
        return min(value, MAX_REPORTED_TOKENS)

    def _total(self) -> int:
        c = self._counts
        if self._wire is Wire.OPENAI:
            parts = c.get("prompt_tokens", 0) + c.get("completion_tokens", 0)
            total = max(c.get("total_tokens", 0), parts)
        elif self._wire is Wire.GEMINI:
            parts = sum(v for k, v in c.items() if k != "totalTokenCount")
            total = max(c.get("totalTokenCount", 0), parts)
        else:
            total = sum(c.values())
        return min(total, MAX_REPORTED_TOKENS)
