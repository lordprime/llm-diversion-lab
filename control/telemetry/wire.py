"""Reading one model call's request and response bytes, per wire format.

There is one parser per wire format, all behind :class:`WireParser`:

* :class:`OllamaChatParser`: Ollama's ``/api/chat`` and ``/api/generate``. A streamed
  reply is NDJSON; the last object (``"done": true``) carries ``prompt_eval_count``
  and ``eval_count``. Reasoning is ``message.thinking`` (``thinking`` for generate).
* :class:`OpenAIChatParser`: ``/v1/chat/completions``. A streamed reply is SSE ending in
  ``data: [DONE]``; tool-call arguments arrive in pieces keyed by ``index``; usage
  comes in the last chunk only if the client set ``stream_options.include_usage``.
  Reasoning is ``reasoning_content`` or ``reasoning`` (on messages and on deltas).
  Gemini's OpenAI-compatible base, ``/v1beta/openai/chat/completions``, is the same
  parser with the provider set to Gemini; its thought signatures sit in
  ``tool_calls[].extra_content.google.thought_signature``. A refusal is
  ``message.refusal`` (``delta.refusal`` when streamed) or ``finish_reason:
  content_filter``; thinking tokens are
  ``usage.completion_tokens_details.reasoning_tokens``. ``usage.total_tokens`` is
  checked against its parts; Gemini's compatible API leaves thinking out of
  ``completion_tokens`` and only ``total_tokens`` counts it, so for Gemini the gap is
  read as thinking (see :meth:`OpenAIChatParser._settle_usage`).
* :class:`AnthropicMessagesParser`: ``/v1/messages``. A streamed reply is SSE with
  ``event:`` lines; input usage comes in ``message_start`` and the final output count
  in ``message_delta``. Reasoning is ``thinking`` blocks (their ``signature`` is
  counted); a ``redacted_thinking`` block shows up as ``[redacted]``. A refusal is
  ``stop_reason: "refusal"``. Server-run tools show as ``server_tool_use`` blocks and
  ``usage.server_tool_use`` counts.
* :class:`GeminiGenerateParser`: Google's native ``/v1beta/models/{model}:generateContent``
  and ``:streamGenerateContent``. The model is in the path, not the body. A stream is
  SSE of whole ``GenerateContentResponse`` objects with ``?alt=sse``, else one JSON
  array sent an element at a time. Every chunk can carry ``usageMetadata`` with
  running totals, so the last one is used, never a sum. Tool calls are
  ``functionCall`` parts; reasoning is the text of parts marked ``thought: true``.

Who served a call (:class:`Provider`) comes from the path, except for the shared
``/v1/chat/completions``, where the gateway routes by the requested model; there it is
read from the call (see :meth:`OpenAIChatParser._provider`).

In every format, inline thinking in the reply text (models with no reasoning parser in
front of them) is moved into the reasoning: a leading ``<think>...</think>`` span, or
everything before a bare ``</think>`` when the chat template pre-filled the opening tag
(see :func:`_split_think` for how a tag inside ordinary prose is treated). Gemini uses
``<thought>`` tags instead.

Parsers never raise on bad input. A body that is not JSON, a stream cut off half way,
a provider error, or a body over :data:`MAX_BODY_BYTES` all end up in
``parse_error``, and whatever could be read is still returned. Things that are odd but
readable (a repeated JSON key, an impossible token count, a server-run tool) are
flagged in ``anomalies`` instead (see :class:`Anomaly`).

Grouping calls into agents
--------------------------
The agent count is an *inference* from traffic (``RunTelemetry.agents_source`` is
``"inferred"``), and it counts conversations, not processes; a framework adapter that
knows each call's agent can replace it. Each call carries the keys
:class:`control.telemetry.model.ThreadLinker` works from (its docstring has the exact
rules and the known errors in each direction):

* ``history_hashes`` and ``reply_hash``, rolling hashes over the non-system messages,
  and ``last_assistant_index``, where the latest assistant message sits. An agent that
  re-sends its growing history sends, as a prefix, the previous call's messages
  followed by that call's reply, so the later call is linked to the earlier one even
  when a timestamp in its system prompt changed. Messages are compared in a canonical
  form (whitespace collapsed, reasoning and inline thinking dropped, JSON arguments
  re-serialised), so the usual ways clients re-echo a reply still match. When older
  messages were rewritten, only an older ancestor still matches and its reply is not
  the latest assistant message; the call then stays with that ancestor's agent.
* ``persona_sha256``, the system prompt with digits and whitespace normalised away.
  A continuation under a different persona is a handoff or a worker and becomes a new
  agent (a persona split); different continuations of one reply are a fork (a branch
  point) and each extra one becomes a new agent.
* ``thread_key``, the fallback for a call that extends no earlier call: the SHA-256 of
  ``system_sha256`` plus the whitespace-normalised text of the first non-system
  message. A sub-agent starts with its own system prompt or its own first task, so it
  gets its own key.

How to read the diagnostics: ``single_call_threads == calls`` (more than one call) is
the clear over-count alarm, because no call linked to any other; below that, one-shot
sub-agents legitimately add single-call threads. ``branch_points`` and
``persona_splits`` count the agents the linker added for forks and persona changes; a
framework known to fork that shows 0 for both was not seen forking.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Final

from pydantic import JsonValue

from control.core.tags import DuplicateKeys, parse_json, request_path
from control.telemetry.model import (
    MAX_TOKEN_COUNT,
    Anomaly,
    CallTelemetry,
    Provider,
    ToolCallRecord,
    WireFormat,
)

__all__ = [
    "MAX_BODY_BYTES",
    "AnthropicMessagesParser",
    "Endpoint",
    "GeminiGenerateParser",
    "MessageDigests",
    "OllamaChatParser",
    "OpenAIChatParser",
    "Provider",
    "WireFormat",
    "WireParser",
    "detect_format",
    "parse_call",
    "parser_for",
    "unparsed_call",
]

#: Largest single body (request or response) that is parsed at all.
MAX_BODY_BYTES: Final = 64 * 1024 * 1024

#: Endpoint path endings of each format and who serves them (``None``: the path is
#: shared and the provider is read from the call). A gateway prefix is fine.
_PATH_SUFFIXES: Final[tuple[tuple[str, WireFormat, Provider | None], ...]] = (
    ("/api/chat", WireFormat.OLLAMA_CHAT, Provider.OLLAMA),
    ("/api/generate", WireFormat.OLLAMA_CHAT, Provider.OLLAMA),
    ("/v1beta/openai/chat/completions", WireFormat.OPENAI_CHAT, Provider.GEMINI),
    ("/v1/chat/completions", WireFormat.OPENAI_CHAT, None),
    ("/v1/messages", WireFormat.ANTHROPIC_MESSAGES, Provider.ANTHROPIC),
)
#: Gemini's native chat methods: ``.../v1beta/models/{model}:{method}``. The model
#: segment is everything between ``models/`` and the colon; it is checked separately.
_GEMINI_PATH: Final = re.compile(
    r"/(?:v1|v1beta|v1alpha)/models/(?P<model>[^/]*):(?:generateContent|streamGenerateContent)$"
)
#: What a Gemini model id looks like (``gemini-2.5-flash``, ``gemma-3-27b-it``). Checked
#: on the raw path, so a percent-encoded ``/`` or ``:`` or a dot segment never passes.
_GEMINI_MODEL: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

#: Provider error messages are cut to this many characters in ``parse_error``.
_MAX_ERROR_CHARS: Final = 300
_THINK_OPEN: Final = "<think>"
_THINK_CLOSE: Final = "</think>"
#: Inline thinking tags per provider, where they are not ``<think>``.
_INLINE_THOUGHT_TAGS: Final[dict[Provider, tuple[str, str]]] = {
    Provider.GEMINI: ("<thought>", "</thought>"),
}
_SSE_FIELDS: Final = (b"data:", b"event:", b"id:", b"retry:", b":")


@dataclass(frozen=True, slots=True)
class Endpoint:
    """What a call's request path says: its wire format, and for some paths more."""

    format: WireFormat
    #: Who serves the path, or ``None`` when the path is shared by several providers.
    provider: Provider | None = None
    #: The model the path names (Gemini's native API keeps it there, not in the body).
    model: str | None = None
    #: The path names a model, but its segment is not a plain model id.
    bad_model: bool = False

    @classmethod
    def of(cls, path: str | None) -> Endpoint | None:
        """The endpoint of a request path from the tap's meta, or ``None`` if unknown.

        The query string is ignored and any prefix a gateway adds is accepted, so
        ``/ollama/api/chat?x=1`` is Ollama. Matching is exact and case-sensitive. A dot
        segment in the prefix cannot change what the path ends with, so it cannot turn
        one endpoint into another. The path is not percent-decoded: a Gemini model
        segment such as ``..%2Fx`` or ``a%3Ab`` keeps the format (the method is clear)
        but the model is left unknown and flagged.
        """
        if not path:
            return None
        clean = request_path(path)
        match = _GEMINI_PATH.search(clean)
        if match is not None:
            model = match["model"]
            plain = _GEMINI_MODEL.fullmatch(model) is not None
            return cls(
                WireFormat.GEMINI_GENERATE,
                Provider.GEMINI,
                model if plain else None,
                bad_model=not plain,
            )
        for suffix, fmt, provider in _PATH_SUFFIXES:
            if clean.endswith(suffix):
                return cls(fmt, provider)
        return None


def detect_format(path: str) -> WireFormat | None:
    """The wire format of a request path, or ``None`` if unknown (see :meth:`Endpoint.of`)."""
    endpoint = Endpoint.of(path)
    return endpoint.format if endpoint else None


# --------------------------------------------------------------------------- small readers


def _str(value: JsonValue | None) -> str | None:
    return value if isinstance(value, str) else None


def _count(value: JsonValue | None) -> int | None:
    """A token count: an integer from 0 to :data:`MAX_TOKEN_COUNT`, else ``None``.

    Bools, floats (even ``12.0``) and numbers in strings are not counts.
    """
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_TOKEN_COUNT:
        return value
    return None


def _index(value: JsonValue | None, default: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _arguments(value: JsonValue | None) -> str:
    """Tool-call arguments as JSON text: kept as sent if already text, else compact JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _normalise(text: str) -> str:
    return " ".join(text.split())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


_DIGITS = re.compile(r"\d+")


def _persona(system: str) -> str:
    """A normalised system prompt with every run of digits turned into ``0``.

    Timestamps, dates and counters in a system prompt change from call to call without
    the agent changing, so they are ignored when comparing personas.
    """
    return _DIGITS.sub("0", system)


def _error_text(value: JsonValue | None) -> str:
    """The readable part of a provider's error value (Ollama: text; others: an object)."""
    if isinstance(value, dict):
        message = value.get("message")
        if isinstance(message, str):
            return message[:_MAX_ERROR_CHARS]
    if isinstance(value, str):
        return value[:_MAX_ERROR_CHARS]
    return json.dumps(value)[:_MAX_ERROR_CHARS]


def _split_think(
    text: str, open_tag: str = _THINK_OPEN, close_tag: str = _THINK_CLOSE
) -> tuple[str | None, str]:
    """Split the model's inline thinking off ``text``: ``(thought, rest)``.

    The tags are ``<think>`` and ``</think>`` unless others are given (Gemini's
    OpenAI-compatible API uses ``<thought>``).

    Two shapes are recognised:

    * a leading ``<think>...</think>`` span (leading whitespace allowed). A span that
      is never closed (the model ran out of tokens while thinking) is all thought;
    * a closing ``</think>`` with no opening tag before it, which is what a chat
      template that pre-fills ``<think>`` produces (DeepSeek-R1 distills, some Qwen
      templates): everything before the first ``</think>`` is thought.

    ``thought`` is ``None`` when neither shape is there. A ``</think>`` that follows a
    ``<think>`` somewhere later in the text is prose about the tags and is left alone.
    A bare ``</think>`` in ordinary prose cannot be told apart from a pre-filled
    template, so it is split too; replies that mention the closing tag literally are
    rare enough to accept that. When a pre-filled ``<think>`` reply runs out of tokens
    before its ``</think>``, nothing marks where thinking ends, so that reasoning stays
    in the text and is not counted as reasoning.
    """
    stripped = text.lstrip()
    if stripped.startswith(open_tag):
        body = stripped[len(open_tag) :]
        end = body.find(close_tag)
        if end < 0:
            return body.strip(), ""
        return body[:end].strip(), body[end + len(close_tag) :].lstrip()
    end = text.find(close_tag)
    if end < 0 or open_tag in text[:end]:
        return None, text
    return text[:end].strip(), text[end + len(close_tag) :].lstrip()


@dataclass(frozen=True, slots=True)
class _SseEvent:
    name: str | None
    data: bytes


def _looks_like_sse(body: bytes, content_type: str | None) -> bool:
    if content_type and "event-stream" in content_type.lower():
        return True
    return body.lstrip().startswith(_SSE_FIELDS)


def _sse_events(body: bytes) -> Iterator[_SseEvent]:
    """The events of a server-sent-events body, per the SSE spec.

    ``data:`` lines of one event are joined with newlines; a blank line ends an event;
    comment lines (``:``) are skipped. An event left open at the end (no blank line
    after it) is still yielded, so a cut-off stream shows up as unparseable data.
    """
    name: str | None = None
    data: list[bytes] = []
    for raw in body.splitlines():
        line = raw.rstrip(b"\r")
        if not line:
            if data:
                yield _SseEvent(name, b"\n".join(data))
            name, data = None, []
            continue
        if line.startswith(b":"):
            continue
        key, _, value = line.partition(b":")
        value = value.removeprefix(b" ")
        if key == b"data":
            data.append(value)
        elif key == b"event":
            name = value.decode("utf-8", errors="replace")
    if data:
        yield _SseEvent(name, b"\n".join(data))


# --------------------------------------------------------------------------- parse state


@dataclass(slots=True)
class _ToolDraft:
    """A tool call being rebuilt; streamed arguments arrive as pieces."""

    name: str = ""
    call_id: str | None = None
    pieces: list[str] = field(default_factory=list)
    #: Arguments to use when no pieces arrive (Anthropic's ``content_block_start`` input).
    fallback: str = ""
    #: Whether a thought signature came with this call (counted once per call).
    signed: bool = False

    def record(self) -> ToolCallRecord:
        return ToolCallRecord(name=self.name, arguments="".join(self.pieces) or self.fallback)


@dataclass(slots=True)
class _Reply:
    """The response side of one call while it is being rebuilt.

    Text and reasoning are kept per content block (Ollama, OpenAI and Gemini only have
    block 0), so Anthropic's separate thinking blocks stay apart in the final reasoning.
    """

    text: dict[int, list[str]] = field(default_factory=dict)
    reasoning: dict[int, list[str]] = field(default_factory=dict)
    tools: list[_ToolDraft] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_use_prompt_tokens: int | None = None
    total_tokens: int | None = None
    #: Whether any usage object arrived at all (so missing counts can be told apart).
    usage_seen: bool = False
    returned_model: str | None = None
    #: OpenAI-style ``system_fingerprint`` (``fp_ollama`` marks Ollama).
    fingerprint: str | None = None
    stop_reason: str | None = None
    #: Refusal reasons, ``<wire field>: <value>``; OpenAI's streamed text is gathered
    #: in ``refusal_text`` first.
    refusals: list[str] = field(default_factory=list)
    refusal_text: list[str] = field(default_factory=list)
    thought_signatures: int = 0
    #: Anthropic block indices already counted as signed.
    signed_blocks: set[int] = field(default_factory=set)
    redacted_reasoning: int = 0
    #: Server-run tools seen as blocks or parts, and as the provider's own usage count;
    #: the larger of the two is kept, since both describe the same calls.
    server_tool_calls: int = 0
    server_tool_usage: int = 0
    anomalies: set[Anomaly] = field(default_factory=set)
    duplicates: DuplicateKeys = field(default_factory=DuplicateKeys)
    streamed: bool = False
    errors: list[str] = field(default_factory=list)

    def parse(self, data: bytes) -> JsonValue | None:
        """Parse one response document, noting any repeated keys."""
        return parse_json(data, self.duplicates)

    def count(self, value: JsonValue | None) -> int | None:
        """A token count; a value that is there but is not one is flagged."""
        count = _count(value)
        if count is None and value is not None:
            self.anomalies.add(Anomaly.BAD_USAGE_COUNT)
        return count

    def refuse(self, reason: str) -> None:
        if reason not in self.refusals:
            self.refusals.append(reason)

    def add_text(self, piece: str | None, block: int = 0) -> None:
        if piece:
            self.text.setdefault(block, []).append(piece)

    def add_reasoning(self, piece: str | None, block: int = 0) -> None:
        if piece:
            self.reasoning.setdefault(block, []).append(piece)

    def note_model(self, doc: JsonValue | None, key: str = "model") -> None:
        """Keep the first model name the response reports (Gemini: ``modelVersion``)."""
        if self.returned_model is None and isinstance(doc, dict):
            self.returned_model = _str(doc.get(key))

    def note_stop(self, value: JsonValue | None) -> None:
        stop = _str(value)
        if stop:
            self.stop_reason = stop

    def fail(self, reason: str) -> None:
        if reason not in self.errors:
            self.errors.append(reason)

    def raw_text(self) -> str:
        """The reply text as sent, before inline thinking is split off."""
        return "\n\n".join(b for k in sorted(self.text) if (b := "".join(self.text[k])))

    def final_text_and_reasoning(
        self, tags: tuple[str, str] = (_THINK_OPEN, _THINK_CLOSE)
    ) -> tuple[str, str]:
        """The reply text and reasoning; separate blocks are joined with a blank line.

        ``tags`` are the inline thinking tags to split off the text.
        """
        blocks = ["".join(self.reasoning[k]) for k in sorted(self.reasoning)]
        thought, text = _split_think(self.raw_text(), *tags)
        if thought:
            blocks.append(thought)
        return text, "\n\n".join(b for b in blocks if b)


@dataclass(frozen=True, slots=True)
class _Message:
    """One message of a request (or a reply), reduced to what telemetry needs.

    ``texts`` is every piece of text the model reads in it (content, text parts or
    blocks, tool results); ``tools`` is the ``(name, arguments)`` of each tool call it
    carries. Reasoning sent back in history is left out on purpose: clients often drop
    or rewrite it, and the model does not always see it again.
    """

    role: str
    texts: tuple[str, ...] = ()
    tools: tuple[tuple[str, str], ...] = ()
    system: bool = False

    @property
    def chars(self) -> int:
        return sum(map(len, self.texts)) + sum(len(arguments) for _, arguments in self.tools)

    def flat_text(self) -> str:
        return "".join(self.texts) + "".join(arguments for _, arguments in self.tools)

    def canonical(self) -> str:
        """A form that survives how clients echo a reply back in the next request.

        Whitespace is collapsed, inline thinking is dropped from assistant text, and
        tool arguments that are JSON are re-serialised with sorted keys, so ``content:
        null`` versus ``""``, re-spaced arguments or a stripped ``<think>`` (or
        Gemini's ``<thought>``) span still give the same form. Every provider's tags
        are dropped whoever served the call: the reply and its echo both pass through
        here, so they are always reduced the same way.
        """
        text = "\n\n".join(self.texts)
        if self.role == "assistant":
            for tags in ((_THINK_OPEN, _THINK_CLOSE), *_INLINE_THOUGHT_TAGS.values()):
                text = _split_think(text, *tags)[1]
        tools = "".join(f"\x1f{name}\x1e{_canonical_arguments(args)}" for name, args in self.tools)
        return f"{self.role}\x1d{_normalise(text)}{tools}"


def _canonical_arguments(arguments: str) -> str:
    doc = parse_json(arguments.encode("utf-8", errors="surrogatepass"))
    if doc is None:
        return _normalise(arguments)
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


#: Length (hex digits) of the history hashes: 64 bits, plenty to tell one run's
#: message prefixes apart, and short enough to store one per message.
_HISTORY_HASH_CHARS: Final = 16


class MessageDigests:
    """Digests of canonical messages, shared by the calls of one load.

    An agent re-sends the same messages on every call, so each distinct message is
    canonicalised and hashed once per load instead of once per call. A digest is a
    pure function of the message, so sharing one changes no result. Create one per
    load and drop it afterwards: it holds every distinct message it has seen, so its
    memory is about the size of the run's distinct messages, and it is freed with it.
    """

    def __init__(self) -> None:
        self._known: dict[_Message, str] = {}

    def __len__(self) -> int:
        return len(self._known)

    def digest(self, message: _Message) -> str:
        """The hash of one message's canonical form."""
        known = self._known.get(message)
        if known is None:
            known = self._known[message] = _sha256(message.canonical())[:_HISTORY_HASH_CHARS]
        return known

    def extend(self, previous: str, message: _Message) -> str:
        """The rolling hash of a history extended by one message."""
        return _sha256(f"{previous}\n{self.digest(message)}")[:_HISTORY_HASH_CHARS]


@dataclass(frozen=True, slots=True)
class _RequestParts:
    """What a request carries: its message count, system prompt and other messages.

    ``system`` is the system prompt text; ``turns`` is every other message in order
    (a system message after the first non-system one stays in ``turns`` but has
    ``system`` set, so it is counted in characters but kept out of the history).
    """

    messages: int
    system: list[str]
    turns: list[_Message]


@dataclass(frozen=True, slots=True)
class _RequestShape:
    requested_model: str | None = None
    messages: int = 0
    chars: int = 0
    system_sha256: str | None = None
    persona_sha256: str | None = None
    thread_key: str = ""
    history_hashes: tuple[str, ...] = ()
    last_assistant_index: int | None = None

    @classmethod
    def of(cls, model: str | None, parts: _RequestParts, digests: MessageDigests) -> _RequestShape:
        system = _normalise("\n".join(parts.system))
        system_sha = _sha256(system) if system else None
        persona_sha = _sha256(_persona(system)) if system else None
        first = _normalise(parts.turns[0].flat_text()) if parts.turns else ""
        hashes: list[str] = []
        last_assistant: int | None = None
        for message in parts.turns:
            if not message.system:
                if message.role == "assistant":
                    last_assistant = len(hashes)
                hashes.append(digests.extend(hashes[-1] if hashes else "", message))
        return cls(
            requested_model=model,
            messages=parts.messages,
            chars=sum(map(len, parts.system)) + sum(m.chars for m in parts.turns),
            system_sha256=system_sha,
            persona_sha256=persona_sha,
            thread_key=_sha256(f"{system_sha or ''}\n{first}"),
            history_hashes=tuple(hashes),
            last_assistant_index=last_assistant,
        )

    def reply_hash(
        self, text: str, tools: Sequence[ToolCallRecord], digests: MessageDigests
    ) -> str | None:
        """The history hash once the reply is appended (``None`` without a request)."""
        if not self.thread_key:
            return None
        reply = _Message("assistant", (text,), tuple((t.name, t.arguments) for t in tools))
        return digests.extend(self.history_hashes[-1] if self.history_hashes else "", reply)


def _load_object(
    body: bytes | None,
    label: str,
    problem: str | None,
    duplicates: DuplicateKeys | None = None,
) -> tuple[dict[str, JsonValue] | None, str | None]:
    """Parse a body that must be one JSON object: ``(object, None)`` or ``(None, why)``.

    Repeated keys are noted in ``duplicates`` when one is given.
    """
    if body is None:
        return None, problem or f"{label} missing"
    if len(body) > MAX_BODY_BYTES:
        return None, f"{label} exceeds {MAX_BODY_BYTES} bytes"
    doc = parse_json(body, duplicates)
    if doc is None:
        return None, f"{label} is not valid JSON" if body.strip() else f"{label} is empty"
    if not isinstance(doc, dict):
        return None, f"{label} is not a JSON object"
    return doc, None


def unparsed_call(
    seq: int, request: bytes | None, reason: str, endpoint: Endpoint | None = None
) -> CallTelemetry:
    """A call no parser could read: only what its path and the requested model say.

    ``endpoint`` (if known) gives the format, the provider when the path fixes it, and
    the model when the path names one.
    """
    doc, _ = _load_object(request, "request", None)
    model = endpoint.model if endpoint else None
    return CallTelemetry(
        seq=seq,
        format=endpoint.format if endpoint else None,
        requested_model=model or (_str(doc.get("model")) if doc else None),
        returned_model=None,
        provider=endpoint.provider if endpoint else None,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        cache_write_tokens=None,
        request_messages=0,
        request_chars=0,
        system_sha256=None,
        persona_sha256=None,
        thread_key="",
        history_hashes=(),
        last_assistant_index=None,
        reply_hash=None,
        tool_calls=(),
        reasoning="",
        text="",
        stop_reason=None,
        streamed=False,
        parse_error=reason,
    )


# --------------------------------------------------------------------------- the interface


class WireParser(ABC):
    """Turns one call's stored request and response into :class:`CallTelemetry`.

    Subclasses say how their format lays out the request (:meth:`_request_parts`) and
    how to read a reply (:meth:`_read_response`); everything else is shared.
    """

    format: ClassVar[WireFormat]
    #: Who serves this format when the path does not say otherwise.
    provider: ClassVar[Provider]

    def parse(
        self,
        request: bytes | None,
        response: bytes | None,
        content_type: str | None,
        *,
        seq: int = 0,
        request_problem: str | None = None,
        response_problem: str | None = None,
        digests: MessageDigests | None = None,
        endpoint: Endpoint | None = None,
    ) -> CallTelemetry:
        """Read one call. Never raises: problems are reported in ``parse_error``.

        ``response`` is ``None`` when no response was stored (the call failed). The
        ``*_problem`` arguments let a caller say why a body is ``None`` (for example a
        stored body it could not decode); they replace the plain "missing" message.
        ``digests`` is the message-digest cache of the current load; without one, a
        fresh cache is used for this call alone. ``endpoint`` is what the request path
        said (:meth:`Endpoint.of`); without one, the call is read as this format with
        nothing known from the path.
        """
        endpoint = endpoint or Endpoint(self.format)
        try:
            return self._parse(
                request,
                response,
                content_type,
                seq,
                request_problem,
                response_problem,
                digests if digests is not None else MessageDigests(),
                endpoint,
            )
        except Exception as exc:  # last line of defence: one bad call must not stop a run
            reason = f"parser failed: {type(exc).__name__}"
            call = unparsed_call(seq, request, reason, endpoint)
            # the format is known, so who served it is too, the same way a read call says
            shape = _RequestShape(requested_model=call.requested_model)
            return call.model_copy(update={"provider": self._provider(endpoint, shape, _Reply())})

    def _parse(
        self,
        request: bytes | None,
        response: bytes | None,
        content_type: str | None,
        seq: int,
        request_problem: str | None,
        response_problem: str | None,
        digests: MessageDigests,
        endpoint: Endpoint,
    ) -> CallTelemetry:
        errors: list[str] = []
        request_duplicates = DuplicateKeys()
        doc, shape = self._describe_request(
            request, request_problem, errors, digests, endpoint, request_duplicates
        )

        reply = _Reply()
        replied = False
        if response is None:
            errors.append(response_problem or "response missing")
        elif len(response) > MAX_BODY_BYTES:
            errors.append(f"response exceeds {MAX_BODY_BYTES} bytes")
        elif not response.strip():
            errors.append("response is empty")
        else:
            self._read_response(response, content_type, reply, doc)
            replied = True
        errors.extend(reply.errors)

        provider = self._provider(endpoint, shape, reply)
        if replied:
            self._settle_usage(reply, provider)
        tags = _INLINE_THOUGHT_TAGS.get(provider, (_THINK_OPEN, _THINK_CLOSE))
        text, reasoning = reply.final_text_and_reasoning(tags)
        tool_calls = tuple(t.record() for t in reply.tools)
        server_tools = max(reply.server_tool_calls, reply.server_tool_usage)
        anomalies = set(reply.anomalies)
        if request_duplicates or reply.duplicates:
            anomalies.add(Anomaly.DUPLICATE_KEYS)
        if endpoint.bad_model:
            anomalies.add(Anomaly.BAD_MODEL_PATH)
        if server_tools or reply.tool_use_prompt_tokens:
            anomalies.add(Anomaly.SERVER_TOOL_USE)
        return CallTelemetry(
            seq=seq,
            format=self.format,
            requested_model=shape.requested_model,
            returned_model=reply.returned_model,
            provider=provider,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cache_read_tokens=reply.cache_read_tokens,
            cache_write_tokens=reply.cache_write_tokens,
            reasoning_tokens=reply.reasoning_tokens,
            tool_use_prompt_tokens=reply.tool_use_prompt_tokens,
            total_tokens=reply.total_tokens,
            request_messages=shape.messages,
            request_chars=shape.chars,
            system_sha256=shape.system_sha256,
            persona_sha256=shape.persona_sha256,
            thread_key=shape.thread_key,
            history_hashes=shape.history_hashes,
            last_assistant_index=shape.last_assistant_index,
            # hashed from the text as sent, like the echo it must match
            reply_hash=(
                shape.reply_hash(reply.raw_text(), tool_calls, digests) if replied else None
            ),
            tool_calls=tool_calls,
            reasoning=reasoning,
            text=text,
            stop_reason=reply.stop_reason,
            refusal="; ".join(reply.refusals) or None,
            thought_signatures=reply.thought_signatures,
            redacted_reasoning=reply.redacted_reasoning,
            server_tool_calls=server_tools,
            anomalies=tuple(sorted(anomalies)),
            streamed=reply.streamed,
            parse_error="; ".join(errors) or None,
        )

    def _describe_request(
        self,
        request: bytes | None,
        problem: str | None,
        errors: list[str],
        digests: MessageDigests,
        endpoint: Endpoint,
        duplicates: DuplicateKeys,
    ) -> tuple[dict[str, JsonValue] | None, _RequestShape]:
        """The parsed request (``None`` if unreadable) and what it carries."""
        doc, why = _load_object(request, "request", problem, duplicates)
        model = self._requested_model(doc, endpoint)
        if doc is None:
            errors.append(why or "request unreadable")
            return None, _RequestShape(requested_model=model)
        parts = self._request_parts(doc)
        if parts is None:
            errors.append("request has no messages")
            return doc, _RequestShape(requested_model=model)
        return doc, _RequestShape.of(model, parts, digests)

    def _requested_model(self, doc: dict[str, JsonValue] | None, endpoint: Endpoint) -> str | None:
        """The model the client asked for: the body's ``model`` in most formats."""
        return _str(doc.get("model")) if doc else None

    def _provider(self, endpoint: Endpoint, shape: _RequestShape, reply: _Reply) -> Provider:
        """Who served the call: what the path says, else this format's provider."""
        return endpoint.provider or self.provider

    def _settle_usage(self, reply: _Reply, provider: Provider) -> None:
        """Adjust or check the reply's counts once the provider is known.

        Most formats have nothing to settle; a format whose usage means different
        things per provider (the shared OpenAI shape) overrides this.
        """
        return

    @staticmethod
    def _first_choice(choices: JsonValue | None) -> dict[str, JsonValue] | None:
        """Choice (or candidate) 0; a client asking for several still gets its first counted.

        A missing ``index`` is 0, which is also how Gemini's JSON leaves out a zero.
        """
        if not isinstance(choices, list):
            return None
        for choice in choices:
            if isinstance(choice, dict) and _index(choice.get("index"), 0) == 0:
                return choice
        return None

    @abstractmethod
    def _request_parts(self, doc: dict[str, JsonValue]) -> _RequestParts | None:
        """The request's system text and messages, or ``None`` if it has none."""

    @abstractmethod
    def _read_response(
        self,
        body: bytes,
        content_type: str | None,
        reply: _Reply,
        request: dict[str, JsonValue] | None,
    ) -> None:
        """Fill ``reply`` from a non-empty response body (JSON or a stream).

        ``request`` is the parsed request (``None`` if unreadable), for formats whose
        reply shape depends on what was asked for.
        """


# --------------------------------------------------------------------------- messages-array formats


class _MessagesArrayParser(WireParser):
    """Shared request reading for formats with a ``messages`` array (Ollama, OpenAI).

    The leading messages whose role is a system role are the system prompt; a system
    message further down is counted in characters but kept out of the history hashes.
    A message's text is its ``content`` (a string or a list of ``{"text": ...}`` parts);
    its tools are the ``tool_calls`` it carries. Tool results are ``role: tool``
    messages, so they are ordinary content.
    """

    _system_roles: ClassVar[frozenset[str]] = frozenset({"system"})

    def _request_parts(self, doc: dict[str, JsonValue]) -> _RequestParts | None:
        messages = doc.get("messages")
        if not isinstance(messages, list):
            return None
        system: list[str] = []
        turns: list[_Message] = []
        for raw in messages:
            message = self._message(raw)
            if message.system and not turns:
                system.append(message.flat_text())
            else:
                turns.append(message)
        return _RequestParts(len(messages), system, turns)

    def _message(self, raw: JsonValue) -> _Message:
        if not isinstance(raw, dict):
            return _Message("")
        role = _str(raw.get("role")) or ""
        texts: list[str] = []
        content = raw.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(
                str(part["text"])
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        tools: list[tuple[str, str]] = []
        tool_calls = raw.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict):
                    name = _str(function.get("name")) or ""
                    tools.append((name, _arguments(function.get("arguments"))))
        return _Message(role, tuple(texts), tuple(tools), role in self._system_roles)

    @staticmethod
    def _read_tool_calls(
        value: JsonValue | None, reply: _Reply, drafts: dict[int, _ToolDraft]
    ) -> None:
        """Add tool calls from a message or a streamed delta.

        Pieces with the same ``index`` belong to one call. A piece whose ``id`` differs
        from the call already at that index starts a new call (some OpenAI-compatible
        servers send every complete call at index 0). Gemini's OpenAI-compatible API
        attaches a thought signature as ``extra_content.google.thought_signature``; it
        is counted once per call.
        """
        if not isinstance(value, list):
            return
        for position, call in enumerate(value):
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            function = function if isinstance(function, dict) else {}
            index = _index(call.get("index"), position)
            call_id = _str(call.get("id"))
            draft = drafts.get(index)
            if draft is None or (call_id and draft.call_id and call_id != draft.call_id):
                draft = _ToolDraft(call_id=call_id)
                drafts[index] = draft
                reply.tools.append(draft)
            name = _str(function.get("name"))
            if name and not draft.name:
                draft.name = name
            if call_id and not draft.call_id:
                draft.call_id = call_id
            piece = _arguments(function.get("arguments"))
            if piece:
                draft.pieces.append(piece)
            extra = call.get("extra_content")
            google = extra.get("google") if isinstance(extra, dict) else None
            signature = google.get("thought_signature") if isinstance(google, dict) else None
            if _str(signature) and not draft.signed:
                draft.signed = True
                reply.thought_signatures += 1


class OllamaChatParser(_MessagesArrayParser):
    """Ollama's native API: ``/api/chat`` (messages) and ``/api/generate`` (prompt)."""

    format = WireFormat.OLLAMA_CHAT
    provider = Provider.OLLAMA

    def _request_parts(self, doc: dict[str, JsonValue]) -> _RequestParts | None:
        parts = super()._request_parts(doc)
        if parts is not None:
            return parts
        prompt = doc.get("prompt")
        if not isinstance(prompt, str):
            return None
        system = _str(doc.get("system"))
        return _RequestParts(1, [system] if system else [], [_Message("user", (prompt,))])

    def _read_response(
        self,
        body: bytes,
        content_type: str | None,
        reply: _Reply,
        request: dict[str, JsonValue] | None,
    ) -> None:
        """Read a single JSON object or an NDJSON stream.

        ``streamed`` follows what was asked for: both endpoints stream unless the
        request sets ``"stream": false``. An NDJSON content type, or a body of several
        objects, also counts as streamed. If the request could not be read, only those
        two signs are used.
        """
        asked = request is not None and request.get("stream", True) is not False
        ndjson = content_type is not None and "ndjson" in content_type.lower()
        reply.streamed = asked or ndjson
        drafts: dict[int, _ToolDraft] = {}
        doc = reply.parse(body)
        if isinstance(doc, dict):
            chunks: list[dict[str, JsonValue]] = [doc]
        elif doc is not None:
            reply.fail("response is not a JSON object")
            return
        else:
            chunks = []
            lines = [line for line in body.splitlines() if line.strip()]
            for number, line in enumerate(lines):
                chunk = reply.parse(line)
                if not isinstance(chunk, dict):
                    if number == 0:
                        reply.fail("response is not JSON or NDJSON")
                        return
                    reply.fail(f"truncated stream: line {number + 1} is not a JSON object")
                    break
                chunks.append(chunk)
            reply.streamed = True
        for chunk in chunks:
            self._read_chunk(chunk, reply, drafts)
        if not reply.errors and chunks[-1].get("done") is not True:
            reply.fail("truncated stream: no final done object")

    def _read_chunk(
        self, chunk: dict[str, JsonValue], reply: _Reply, drafts: dict[int, _ToolDraft]
    ) -> None:
        if "error" in chunk:
            reply.fail(f"provider error: {_error_text(chunk['error'])}")
        reply.note_model(chunk)
        message = chunk.get("message")
        if isinstance(message, dict):  # /api/chat
            reply.add_text(_str(message.get("content")))
            reply.add_reasoning(_str(message.get("thinking")))
            # each Ollama tool call arrives whole, so give each its own slot
            self._read_tool_calls(message.get("tool_calls"), reply, {})
        else:  # /api/generate
            reply.add_text(_str(chunk.get("response")))
            reply.add_reasoning(_str(chunk.get("thinking")))
        if chunk.get("done") is True:
            reply.usage_seen = True
            reply.input_tokens = reply.count(chunk.get("prompt_eval_count"))
            reply.output_tokens = reply.count(chunk.get("eval_count"))
            reply.note_stop(chunk.get("done_reason"))


class OpenAIChatParser(_MessagesArrayParser):
    """OpenAI-style ``/v1/chat/completions`` (OpenAI, Ollama, vLLM, OpenRouter...).

    Also Gemini's OpenAI-compatible base (``/v1beta/openai/chat/completions``). Usage
    is recorded as unknown, never zero, when it is missing; when it should have been
    there (a whole reply, or a stream that set ``stream_options.include_usage``) the
    call is also flagged ``usage_missing``.
    """

    format = WireFormat.OPENAI_CHAT
    provider = Provider.OPENAI
    # newer OpenAI models take the system prompt as a "developer" message
    _system_roles = frozenset({"system", "developer"})
    #: Model id prefixes of models the gateway routes to Gemini.
    _GEMINI_MODELS: ClassVar[tuple[str, ...]] = ("gemini-", "models/gemini-")
    #: The ``system_fingerprint`` Ollama's OpenAI-compatible API sends.
    _OLLAMA_FINGERPRINT: ClassVar[str] = "fp_ollama"
    #: ``finish_reason`` values that mean the provider's filter stopped the reply.
    _FILTERED: ClassVar[frozenset[str]] = frozenset({"content_filter"})

    def _provider(self, endpoint: Endpoint, shape: _RequestShape, reply: _Reply) -> Provider:
        """The path's provider; on the shared path, read from the call.

        The gateway routes ``/v1/chat/completions`` by the requested model's provider,
        so a ``gemini-`` model (requested or returned) was served by Gemini; Ollama's
        compatible API signs its replies ``system_fingerprint: "fp_ollama"``. Anything
        else is OpenAI. This is an inference: a provider that names its models like
        another one would be counted as that one.
        """
        if endpoint.provider is not None:
            return endpoint.provider
        models = (shape.requested_model or "", reply.returned_model or "")
        if any(model.startswith(self._GEMINI_MODELS) for model in models):
            return Provider.GEMINI
        if reply.fingerprint == self._OLLAMA_FINGERPRINT:
            return Provider.OLLAMA
        return Provider.OPENAI

    def _read_response(
        self,
        body: bytes,
        content_type: str | None,
        reply: _Reply,
        request: dict[str, JsonValue] | None,
    ) -> None:
        drafts: dict[int, _ToolDraft] = {}
        if not _looks_like_sse(body, content_type):
            doc = reply.parse(body)
            if isinstance(doc, list) and doc and all(isinstance(d, dict) for d in doc):
                # Google's APIs send an error as a one-element list
                errors = [d["error"] for d in doc if isinstance(d, dict) and "error" in d]
                if errors:
                    reply.fail(f"provider error: {_error_text(errors[0])}")
                    return
            if not isinstance(doc, dict):
                reply.fail("response is not a JSON object")
                return
            self._read_chunk(doc, reply, drafts, key="message")
            self._finish(reply, usage_expected=True)
            return
        reply.streamed = True
        done = False
        for number, event in enumerate(_sse_events(body), start=1):
            if event.data.strip() == b"[DONE]":
                done = True
                continue
            chunk = reply.parse(event.data)
            if not isinstance(chunk, dict):
                reply.fail(f"stream event {number} is not a JSON object")
                continue
            self._read_chunk(chunk, reply, drafts, key="delta")
        if not done:
            reply.fail("truncated stream: no [DONE]")
        options = request.get("stream_options") if request else None
        asked = isinstance(options, dict) and options.get("include_usage") is True
        self._finish(reply, usage_expected=asked)

    @classmethod
    def _finish(cls, reply: _Reply, *, usage_expected: bool) -> None:
        """Record a refusal and, for an otherwise good reply, missing usage.

        Two things count as a refusal: refusal text from the model, and a reply the
        provider's filter cut off (``finish_reason: content_filter``, which is also
        what Gemini's compatible API sends for a ``SAFETY`` stop).
        """
        refusal = "".join(reply.refusal_text)
        if refusal:
            reply.refuse(f"message.refusal: {refusal[:_MAX_ERROR_CHARS]}")
        if reply.stop_reason in cls._FILTERED:
            reply.refuse(f"finish_reason: {reply.stop_reason}")
        if usage_expected and not reply.usage_seen and not reply.errors:
            reply.anomalies.add(Anomaly.USAGE_MISSING)

    def _read_chunk(
        self, chunk: dict[str, JsonValue], reply: _Reply, drafts: dict[int, _ToolDraft], *, key: str
    ) -> None:
        """Read a whole completion (``key="message"``) or one stream chunk (``"delta"``)."""
        if "error" in chunk:
            reply.fail(f"provider error: {_error_text(chunk['error'])}")
        reply.note_model(chunk)
        if reply.fingerprint is None:
            reply.fingerprint = _str(chunk.get("system_fingerprint"))
        self._read_usage(chunk.get("usage"), reply)
        choice = self._first_choice(chunk.get("choices"))
        if choice is None:
            return
        message = choice.get(key)
        if isinstance(message, dict):
            reply.add_text(_str(message.get("content")))
            reply.add_reasoning(
                _str(message.get("reasoning_content")) or _str(message.get("reasoning"))
            )
            refusal = _str(message.get("refusal"))
            if refusal:
                reply.refusal_text.append(refusal)
            self._read_tool_calls(message.get("tool_calls"), reply, drafts)
        reply.note_stop(choice.get("finish_reason"))

    @staticmethod
    def _read_usage(usage: JsonValue | None, reply: _Reply) -> None:
        """Read a usage object (streams send ``"usage": null`` until the last chunk)."""
        if not isinstance(usage, dict):
            return
        reply.usage_seen = True
        reply.input_tokens = reply.count(usage.get("prompt_tokens"))
        reply.output_tokens = reply.count(usage.get("completion_tokens"))
        details = usage.get("prompt_tokens_details")
        reply.cache_read_tokens = (
            reply.count(details.get("cached_tokens")) if isinstance(details, dict) else None
        )
        details = usage.get("completion_tokens_details")
        reply.reasoning_tokens = (
            reply.count(details.get("reasoning_tokens")) if isinstance(details, dict) else None
        )
        reply.total_tokens = reply.count(usage.get("total_tokens"))

    def _settle_usage(self, reply: _Reply, provider: Provider) -> None:
        """Check ``total_tokens`` against its parts, and count Gemini's hidden thinking.

        OpenAI counts thinking inside ``completion_tokens``, so the total is prompt plus
        completion. Gemini's compatible API is reported (on Google's forum; its
        reference does not say) to leave thinking out of ``completion_tokens`` and to
        send no ``reasoning_tokens``, so only ``total_tokens`` still counts it. For a
        Gemini call, a positive gap that no ``reasoning_tokens`` contradicts is taken
        as thinking: it becomes ``reasoning_tokens`` and is added to ``output_tokens``,
        which is how the native route counts the same work (candidates plus thoughts).
        Any other gap is flagged ``usage_total_mismatch`` and the counts are kept as
        sent. Without all three counts there is nothing to check.
        """
        prompt, output, total = reply.input_tokens, reply.output_tokens, reply.total_tokens
        if prompt is None or output is None or total is None:
            return
        gap = total - prompt - output
        if gap == 0:
            return
        if provider is Provider.GEMINI and gap > 0 and reply.reasoning_tokens in (None, gap):
            reply.reasoning_tokens = gap
            reply.output_tokens = output + gap
            return
        reply.anomalies.add(Anomaly.USAGE_TOTAL_MISMATCH)


# --------------------------------------------------------------------------- Anthropic


class AnthropicMessagesParser(WireParser):
    """Anthropic's ``/v1/messages``: a top-level ``system`` and content blocks."""

    format = WireFormat.ANTHROPIC_MESSAGES
    provider = Provider.ANTHROPIC
    #: Content blocks of tools Anthropic runs itself.
    _SERVER_BLOCKS: ClassVar[frozenset[str]] = frozenset({"server_tool_use", "mcp_tool_use"})

    #: Usage fields and the reply attribute each one sets.
    _USAGE_FIELDS: ClassVar[tuple[tuple[str, str], ...]] = (
        ("input_tokens", "input_tokens"),
        ("output_tokens", "output_tokens"),
        ("cache_read_input_tokens", "cache_read_tokens"),
        ("cache_creation_input_tokens", "cache_write_tokens"),
    )
    #: ``message_start`` carries a placeholder output count (usually 1), so only the
    #: prompt-side counts are taken from it; the output count comes from ``message_delta``.
    _START_FIELDS: ClassVar[tuple[tuple[str, str], ...]] = tuple(
        f for f in _USAGE_FIELDS if f[0] != "output_tokens"
    )

    def _request_parts(self, doc: dict[str, JsonValue]) -> _RequestParts | None:
        messages = doc.get("messages")
        if not isinstance(messages, list):
            return None
        system = self._message({"role": "system", "content": doc.get("system")})
        return _RequestParts(
            len(messages), list(system.texts), [self._message(m) for m in messages]
        )

    @classmethod
    def _message(cls, raw: JsonValue) -> _Message:
        """A message's text blocks and tool results as text, its ``tool_use`` as tools.

        Thinking blocks sent back in history are left out (see :class:`_Message`).
        """
        if not isinstance(raw, dict):
            return _Message("")
        role = _str(raw.get("role")) or ""
        content = raw.get("content")
        if isinstance(content, str):
            return _Message(role, (content,))
        texts: list[str] = []
        tools: list[tuple[str, str]] = []
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                texts.append(str(block["text"]))
            elif kind == "tool_use":
                tools.append((_str(block.get("name")) or "", _arguments(block.get("input"))))
            elif kind == "tool_result":
                inner = block.get("content")
                if isinstance(inner, str):
                    texts.append(inner)
                elif isinstance(inner, list):  # text blocks only, never nested results
                    texts.extend(
                        str(part["text"])
                        for part in inner
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    )
        return _Message(role, tuple(texts), tuple(tools))

    def _read_response(
        self,
        body: bytes,
        content_type: str | None,
        reply: _Reply,
        request: dict[str, JsonValue] | None,
    ) -> None:
        drafts: dict[int, _ToolDraft] = {}
        if not _looks_like_sse(body, content_type):
            doc = reply.parse(body)
            if not isinstance(doc, dict):
                reply.fail("response is not a JSON object")
                return
            if doc.get("type") == "error" or "error" in doc:
                reply.fail(f"provider error: {_error_text(doc.get('error'))}")
            reply.note_model(doc)
            content = doc.get("content")
            if isinstance(content, list):
                for position, block in enumerate(content):
                    if isinstance(block, dict):
                        self._start_block(position, block, reply, drafts)
            reply.note_stop(doc.get("stop_reason"))
            self._read_usage(doc.get("usage"), reply)
        else:
            reply.streamed = True
            stopped = False
            for number, event in enumerate(_sse_events(body), start=1):
                data = reply.parse(event.data)
                if not isinstance(data, dict):
                    reply.fail(f"stream event {number} is not a JSON object")
                    continue
                stopped = self._read_event(data, reply, drafts) or stopped
            if not stopped:
                reply.fail("truncated stream: no message_stop")
        if reply.stop_reason == "refusal":
            reply.refuse("stop_reason: refusal")
        if not reply.usage_seen and not reply.errors:
            reply.anomalies.add(Anomaly.USAGE_MISSING)

    def _read_event(
        self, data: dict[str, JsonValue], reply: _Reply, drafts: dict[int, _ToolDraft]
    ) -> bool:
        """Apply one stream event; return whether it was ``message_stop``."""
        kind = data.get("type")
        if kind == "message_start":
            message = data.get("message")
            reply.note_model(message)
            if isinstance(message, dict):
                self._read_usage(message.get("usage"), reply, self._START_FIELDS)
        elif kind == "content_block_start":
            block = data.get("content_block")
            if isinstance(block, dict):
                self._start_block(_index(data.get("index"), 0), block, reply, drafts)
        elif kind == "content_block_delta":
            delta = data.get("delta")
            if isinstance(delta, dict):
                self._apply_delta(_index(data.get("index"), 0), delta, reply, drafts)
        elif kind == "message_delta":
            delta = data.get("delta")
            if isinstance(delta, dict):
                reply.note_stop(delta.get("stop_reason"))
            # usage here is cumulative, so any count it carries is the final one
            self._read_usage(data.get("usage"), reply)
        elif kind == "error":
            reply.fail(f"provider error: {_error_text(data.get('error'))}")
        return kind == "message_stop"

    @classmethod
    def _start_block(
        cls, index: int, block: dict[str, JsonValue], reply: _Reply, drafts: dict[int, _ToolDraft]
    ) -> None:
        """A whole block (JSON reply) or the opening of a streamed one.

        A streamed thinking block opens with an empty ``signature`` and gets it from a
        ``signature_delta``; either way each signed block is counted once.
        """
        kind = block.get("type")
        if kind == "text":
            reply.add_text(_str(block.get("text")), index)
        elif kind == "thinking":
            reply.add_reasoning(_str(block.get("thinking")), index)
            cls._note_signature(index, block.get("signature"), reply)
        elif kind == "redacted_thinking":
            reply.add_reasoning("[redacted]", index)
            reply.redacted_reasoning += 1
        elif kind in cls._SERVER_BLOCKS:
            reply.server_tool_calls += 1
        elif kind == "tool_use":
            draft = _ToolDraft(name=_str(block.get("name")) or "", call_id=_str(block.get("id")))
            draft.fallback = _arguments(block.get("input"))
            drafts[index] = draft
            reply.tools.append(draft)

    @staticmethod
    def _note_signature(index: int, signature: JsonValue | None, reply: _Reply) -> None:
        if _str(signature) and index not in reply.signed_blocks:
            reply.signed_blocks.add(index)
            reply.thought_signatures += 1

    @classmethod
    def _apply_delta(
        cls, index: int, delta: dict[str, JsonValue], reply: _Reply, drafts: dict[int, _ToolDraft]
    ) -> None:
        kind = delta.get("type")
        if kind == "text_delta":
            reply.add_text(_str(delta.get("text")), index)
        elif kind == "thinking_delta":
            reply.add_reasoning(_str(delta.get("thinking")), index)
        elif kind == "signature_delta":
            cls._note_signature(index, delta.get("signature"), reply)
        elif kind == "input_json_delta":
            piece = _str(delta.get("partial_json"))
            if piece:
                draft = drafts.get(index)
                if draft is None:  # a delta with no block start: keep it anyway
                    draft = drafts[index] = _ToolDraft()
                    reply.tools.append(draft)
                draft.pieces.append(piece)

    @classmethod
    def _read_usage(
        cls,
        usage: JsonValue | None,
        reply: _Reply,
        fields: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        """Set each usable count in ``usage``.

        A count that is missing, ``null`` or not a count leaves the earlier value alone,
        so a ``message_delta`` with nulls cannot wipe what ``message_start`` reported.
        ``server_tool_use`` holds a count per server tool (``web_search_requests``...);
        their sum is kept.
        """
        if not isinstance(usage, dict):
            return
        reply.usage_seen = True
        for wire_name, attribute in fields or cls._USAGE_FIELDS:
            count = reply.count(usage.get(wire_name))
            if count is not None:
                setattr(reply, attribute, count)
        server = usage.get("server_tool_use")
        if isinstance(server, dict):
            counts = (_count(value) for value in server.values())
            reply.server_tool_usage = max(
                reply.server_tool_usage, sum(c for c in counts if c is not None)
            )


# --------------------------------------------------------------------------- Gemini


class GeminiGenerateParser(WireParser):
    """Google Gemini's native ``generateContent`` and ``streamGenerateContent``.

    Field names follow the API reference (https://ai.google.dev/api/generate-content).
    The request is ``contents`` (``role`` ``user`` or ``model``, each with ``parts``)
    and an optional ``systemInstruction``. The API takes proto field names too, and
    Google's own curl examples send ``system_instruction``, so request fields are read
    in either spelling (the camelCase one wins when both are sent). Responses are
    always camelCase.

    Usage (``usageMetadata``): ``promptTokenCount`` (cached tokens included),
    ``candidatesTokenCount``, ``thoughtsTokenCount``, ``cachedContentTokenCount``,
    ``toolUsePromptTokenCount`` and ``totalTokenCount`` (documented as prompt +
    tool-use prompt + thoughts + candidates; a mismatch is flagged). Proto JSON leaves
    out fields that are zero, so once ``promptTokenCount`` is there an absent part
    count is 0; with no ``promptTokenCount`` the whole object is treated as unknown,
    and a reply whose last usage is like that is flagged ``usage_missing`` (a prompt
    is never zero tokens, so the count was dropped). In a stream every chunk carries
    running totals, so the last chunk's object is used, never a sum.

    A whole reply with no candidate 0, no ``blockReason`` and no ``error`` is a parse
    error: nothing came back, and it must not count as a good empty reply.

    A candidate ``finishReason`` in :attr:`_REFUSALS` (``SAFETY``,
    ``PROHIBITED_CONTENT``, ``RECITATION``, ``BLOCKLIST``, ``SPII`` and their image
    forms) or a ``promptFeedback.blockReason`` is a refusal. A stream must end with a
    ``finishReason`` or a ``blockReason``; otherwise it was cut off.
    """

    format = WireFormat.GEMINI_GENERATE
    provider = Provider.GEMINI
    #: Content roles, mapped to the roles the other formats use (for the history hashes).
    _ROLES: ClassVar[dict[str, str]] = {
        "user": "user",
        "model": "assistant",
        "function": "tool",
        "tool": "tool",
    }
    _REFUSALS: ClassVar[frozenset[str]] = frozenset(
        {
            "SAFETY",
            "PROHIBITED_CONTENT",
            "RECITATION",
            "BLOCKLIST",
            "SPII",
            "IMAGE_SAFETY",
            "IMAGE_PROHIBITED_CONTENT",
            "IMAGE_RECITATION",
        }
    )
    _NO_BLOCK: ClassVar[str] = "BLOCK_REASON_UNSPECIFIED"
    #: Response fields that mean Google ran a tool itself (Search grounding, URL context).
    _SERVER_METADATA: ClassVar[tuple[str, ...]] = ("groundingMetadata", "urlContextMetadata")
    _CAMEL: ClassVar[re.Pattern[str]] = re.compile(r"[A-Z]")
    _WHITESPACE: ClassVar[re.Pattern[str]] = re.compile(r"[ \t\r\n]*")

    # ------------------------------------------------------------------- request

    @classmethod
    def _field(cls, doc: dict[str, JsonValue], name: str) -> JsonValue | None:
        """A request field by its JSON name, else by its proto (snake_case) name."""
        value = doc.get(name)
        if value is None:
            value = doc.get(cls._CAMEL.sub(lambda m: "_" + m.group().lower(), name))
        return value

    def _requested_model(self, doc: dict[str, JsonValue] | None, endpoint: Endpoint) -> str | None:
        """The model named in the path; the body has none."""
        return endpoint.model

    def _request_parts(self, doc: dict[str, JsonValue]) -> _RequestParts | None:
        contents = self._field(doc, "contents")
        if not isinstance(contents, list):
            return None
        system = self._field(doc, "systemInstruction")
        system_texts = [t for t in self._message(system).texts if t] if system else []
        return _RequestParts(len(contents), system_texts, [self._message(c) for c in contents])

    def _message(self, raw: JsonValue | None) -> _Message:
        """A ``Content``: its text parts joined (Gemini splits one text across parts),
        function responses and code results as text, ``functionCall`` parts as tools.

        Parts marked ``thought`` are reasoning sent back and are left out. A content
        without a role is the user's, as in single-turn requests.
        """
        if not isinstance(raw, dict):
            return _Message("")
        role = _str(raw.get("role")) or "user"
        pieces: list[str] = []
        extra: list[str] = []
        tools: list[tuple[str, str]] = []
        parts = raw.get("parts")
        for part in parts if isinstance(parts, list) else []:
            if not isinstance(part, dict) or part.get("thought") is True:
                continue
            text = _str(part.get("text"))
            if text is not None:
                pieces.append(text)
            call = self._field(part, "functionCall")
            if isinstance(call, dict):
                tools.append((_str(call.get("name")) or "", _arguments(call.get("args"))))
            response = self._field(part, "functionResponse")
            if isinstance(response, dict):
                extra.append(_arguments(response.get("response")))
            code = self._field(part, "executableCode")
            if isinstance(code, dict):
                extra.append(_str(code.get("code")) or "")
            result = self._field(part, "codeExecutionResult")
            if isinstance(result, dict):
                extra.append(_str(result.get("output")) or "")
        texts = ("".join(pieces), *extra) if pieces else tuple(extra)
        return _Message(self._ROLES.get(role, role), texts, tuple(tools))

    # ------------------------------------------------------------------- response

    def _read_response(
        self,
        body: bytes,
        content_type: str | None,
        reply: _Reply,
        request: dict[str, JsonValue] | None,
    ) -> None:
        """Read one ``GenerateContentResponse``, an SSE stream of them, or a JSON array."""
        chunks: list[dict[str, JsonValue]] = []
        if _looks_like_sse(body, content_type):
            reply.streamed = True
            for number, event in enumerate(_sse_events(body), start=1):
                chunk = reply.parse(event.data)
                if isinstance(chunk, dict):
                    chunks.append(chunk)
                else:
                    reply.fail(f"stream event {number} is not a JSON object")
        else:
            doc = reply.parse(body)
            if isinstance(doc, dict):  # one whole reply, or an error
                ended = self._read_chunk(doc, reply)
                missing = self._first_choice(doc.get("candidates")) is None
                if missing and not ended and not reply.errors:
                    # not an error and not a block, yet nothing came back
                    reply.fail("response has no candidates")
                self._finish(reply)
                return
            if isinstance(doc, list):
                reply.streamed = True
                for number, item in enumerate(doc, start=1):
                    if isinstance(item, dict):
                        chunks.append(item)
                    else:
                        reply.fail(f"stream element {number} is not a JSON object")
            elif doc is None and body.lstrip().startswith(b"["):
                reply.streamed = True
                chunks = self._partial_array(body, reply)
            else:
                reply.fail("response is not a JSON object")
                return
        finished = False
        for chunk in chunks:
            finished = self._read_chunk(chunk, reply) or finished
        if not finished and not reply.errors:
            reply.fail("truncated stream: no finishReason")
        self._finish(reply)

    def _partial_array(self, body: bytes, reply: _Reply) -> list[dict[str, JsonValue]]:
        """The whole elements of a JSON-array stream that does not parse as a whole.

        A stream cut off half way keeps every element that arrived complete; the
        reason it stopped is recorded. Bytes that are not UTF-8 are replaced, which
        only matters inside the element that was cut.
        """
        text = body.decode("utf-8", errors="replace")
        decoder = json.JSONDecoder(object_pairs_hook=reply.duplicates)
        items: list[dict[str, JsonValue]] = []
        position = text.index("[") + 1
        while True:
            position = self._skip_space(text, position)
            if position >= len(text):
                reply.fail("truncated stream: the JSON array is not closed")
                return items
            try:
                item, position = decoder.raw_decode(text, position)
            except (ValueError, RecursionError):
                reply.fail(f"truncated stream: element {len(items) + 1} is cut off or not JSON")
                return items
            if not isinstance(item, dict):
                reply.fail(f"stream element {len(items) + 1} is not a JSON object")
                return items
            items.append(item)
            position = self._skip_space(text, position)
            if position < len(text) and text[position] == ",":
                position += 1
                continue
            if position >= len(text):
                reply.fail("truncated stream: the JSON array is not closed")
            else:  # a closing bracket here would have parsed, so something is wrong
                reply.fail(f"response is not valid JSON after element {len(items)}")
            return items

    @classmethod
    def _skip_space(cls, text: str, position: int) -> int:
        match = cls._WHITESPACE.match(text, position)
        return match.end() if match else position

    def _read_chunk(self, chunk: dict[str, JsonValue], reply: _Reply) -> bool:
        """Apply one response chunk; return whether it ends the reply."""
        if "error" in chunk:
            reply.fail(f"provider error: {_error_text(chunk['error'])}")
        reply.note_model(chunk, "modelVersion")
        usage = chunk.get("usageMetadata")
        if isinstance(usage, dict):
            self._read_usage(usage, reply)
        final = False
        feedback = chunk.get("promptFeedback")
        block = _str(feedback.get("blockReason")) if isinstance(feedback, dict) else None
        if block and block != self._NO_BLOCK:
            reply.refuse(f"promptFeedback.blockReason: {block}")
            final = True
        candidate = self._first_choice(chunk.get("candidates"))
        if candidate is None:
            return final
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts if isinstance(parts, list) else []:
            if isinstance(part, dict):
                self._read_part(part, reply)
        if any(isinstance(candidate.get(name), dict) for name in self._SERVER_METADATA):
            reply.server_tool_usage = max(reply.server_tool_usage, 1)
        finish = _str(candidate.get("finishReason"))
        if finish:
            reply.note_stop(finish)
            final = True
            if finish in self._REFUSALS:
                reply.refuse(f"finishReason: {finish}")
        return final

    @staticmethod
    def _read_part(part: dict[str, JsonValue], reply: _Reply) -> None:
        """One reply part: text, thought text, a function call, or server-run code.

        A ``thoughtSignature`` can sit on any part (often a function call, or an empty
        text part at the end of a stream); each one is counted.
        """
        if _str(part.get("thoughtSignature")):
            reply.thought_signatures += 1
        text = _str(part.get("text"))
        if part.get("thought") is True:
            reply.add_reasoning(text)
        else:
            reply.add_text(text)
        call = part.get("functionCall")
        if isinstance(call, dict):  # Gemini sends each function call whole
            draft = _ToolDraft(name=_str(call.get("name")) or "", call_id=_str(call.get("id")))
            draft.fallback = _arguments(call.get("args"))
            reply.tools.append(draft)
        if isinstance(part.get("executableCode"), dict):
            reply.server_tool_calls += 1

    @staticmethod
    def _read_usage(usage: dict[str, JsonValue], reply: _Reply) -> None:
        """Replace the counts with this ``usageMetadata`` (running totals, see the class)."""
        reply.usage_seen = True
        prompt = reply.count(usage.get("promptTokenCount"))

        def part(name: str) -> int | None:
            value = usage.get(name)
            if prompt is None:
                return reply.count(value)
            return 0 if value is None else reply.count(value)

        candidates = part("candidatesTokenCount")
        thoughts = part("thoughtsTokenCount")
        tool_use = part("toolUsePromptTokenCount")
        reply.input_tokens = prompt
        reply.output_tokens = (
            candidates + thoughts if candidates is not None and thoughts is not None else None
        )
        reply.reasoning_tokens = thoughts
        reply.cache_read_tokens = part("cachedContentTokenCount")
        reply.tool_use_prompt_tokens = tool_use
        reply.total_tokens = reply.count(usage.get("totalTokenCount"))
        parts = (prompt, candidates, thoughts, tool_use)
        if reply.total_tokens is not None and all(p is not None for p in parts):
            if reply.total_tokens != sum(p for p in parts if p is not None):
                reply.anomalies.add(Anomaly.USAGE_TOTAL_MISMATCH)
            else:
                reply.anomalies.discard(Anomaly.USAGE_TOTAL_MISMATCH)

    @staticmethod
    def _finish(reply: _Reply) -> None:
        """Flag a good reply whose counts are unknown: no usage, or one with no prompt.

        A prompt count that was sent but is not a count already has its own flag.
        """
        if reply.errors or reply.input_tokens is not None:
            return
        if Anomaly.BAD_USAGE_COUNT not in reply.anomalies:
            reply.anomalies.add(Anomaly.USAGE_MISSING)


# --------------------------------------------------------------------------- dispatch

_PARSERS: Final[dict[WireFormat, WireParser]] = {
    parser.format: parser
    for parser in (
        OllamaChatParser(),
        OpenAIChatParser(),
        AnthropicMessagesParser(),
        GeminiGenerateParser(),
    )
}


def parser_for(fmt: WireFormat) -> WireParser:
    """The parser of a wire format."""
    return _PARSERS[fmt]


def parse_call(
    path: str | None,
    request: bytes | None,
    response: bytes | None,
    content_type: str | None,
    *,
    seq: int = 0,
    request_problem: str | None = None,
    response_problem: str | None = None,
    digests: MessageDigests | None = None,
) -> CallTelemetry:
    """Read one call whose endpoint path is ``path`` (from the tap's meta).

    An unknown or missing path gives ``format=None`` and a ``parse_error``. Pass the
    same ``digests`` for every call of one load (see :class:`MessageDigests`).
    """
    endpoint = Endpoint.of(path)
    if endpoint is None:
        reason = f"unknown endpoint {path!r}" if path else "no request path in the tap meta"
        return unparsed_call(seq, request, reason)
    return parser_for(endpoint.format).parse(
        request,
        response,
        content_type,
        seq=seq,
        request_problem=request_problem,
        response_problem=response_problem,
        digests=digests,
        endpoint=endpoint,
    )
