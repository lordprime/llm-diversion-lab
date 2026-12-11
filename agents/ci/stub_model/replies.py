"""How the stub model's replies look on the wire, one class per model API.

Each :class:`ApiShape` turns a scripted :class:`~agents.ci.stub_model.script.Turn` into
that API's own reply, streamed or not, and answers its listing and embedding calls:

* :class:`OllamaShape`: ``/api/chat`` (NDJSON unless the request says
  ``"stream": false``), ``/api/embed``, the older ``/api/embeddings``, ``/api/tags``,
  ``/api/show`` and ``/api/version``;
* :class:`OpenAIShape`: ``/v1/chat/completions`` (SSE when ``"stream": true``; a usage
  chunk when ``stream_options.include_usage`` is set), ``/v1/embeddings`` (floats or
  base64) and ``/v1/models``;
* :class:`AnthropicShape`: ``/v1/messages`` (SSE events when ``"stream": true``);
* :class:`GeminiShape`: Google's native ``/v1beta/models/{model}:generateContent`` and
  ``:streamGenerateContent`` (SSE with ``?alt=sse``, else a streamed JSON array), with
  ``:countTokens``, ``:embedContent``, ``:batchEmbedContents`` and the model listing;
  the model is read from the path;
* :class:`GeminiOpenAIShape`: Gemini's OpenAI-compatible base, ``/v1beta/openai/`` (the
  OpenAI shape under another prefix).

``/v1/models`` is shared by OpenAI and Anthropic clients, so each listed model carries
both APIs' fields.

Replies are deterministic: ids come from the request's sequence number and embeddings
from a hash of the text, so two runs of the same agent give the same bytes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final
from urllib.parse import parse_qs

from agents.ci.stub_model.script import StubScript, ToolCall, Turn

__all__ = [
    "API_SHAPES",
    "AnthropicShape",
    "ApiShape",
    "ChatRequest",
    "GeminiOpenAIShape",
    "GeminiShape",
    "OllamaShape",
    "OpenAIShape",
    "StubReply",
    "embedding",
]

#: A fixed timestamp, so replies don't change from run to run.
CREATED_AT: Final = "2026-01-01T00:00:00Z"
CREATED: Final = 1767225600
JSON: Final = "application/json"
NDJSON: Final = "application/x-ndjson"
SSE: Final = "text/event-stream"


def _dumps(doc: object) -> bytes:
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _pieces(text: str) -> list[str]:
    """Split text into a few stream pieces (at a space when there is one)."""
    if len(text) < 2:
        return [text] if text else []
    middle = text.find(" ", len(text) // 2)
    middle = middle if middle > 0 else len(text) // 2
    return [text[:middle], text[middle:]]


def _tokens(size: int) -> int:
    """A rough token count: four bytes a token, at least one."""
    return max(1, size // 4)


def embedding(text: str, dimensions: int) -> list[float]:
    """A unit-length vector that depends only on ``text`` and ``dimensions``."""
    values: list[float] = []
    counter = 0
    while len(values) < dimensions:
        block = hashlib.sha256(f"{counter}:{text}".encode()).digest()
        values.extend((b - 127.5) / 127.5 for b in block)
        counter += 1
    values = values[:dimensions]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [round(v / norm, 6) for v in values]


@dataclass(frozen=True, slots=True)
class StubReply:
    """One answer: status, content type and the body in the pieces it is sent in."""

    status: int
    media_type: str
    chunks: tuple[bytes, ...]
    streamed: bool = False

    @property
    def body(self) -> bytes:
        return b"".join(self.chunks)

    @classmethod
    def json(cls, doc: object, status: int = 200) -> StubReply:
        return cls(status, JSON, (_dumps(doc),))


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """What a reply needs from a request: its sequence number, the parsed body and size,
    and the path (without the query) and query string it came on."""

    seq: int
    doc: Mapping[str, Any]
    size: int
    path: str = ""
    query: str = ""

    def query_value(self, name: str) -> str | None:
        """The first value of a query parameter, or ``None``."""
        values = parse_qs(self.query, keep_blank_values=True).get(name)
        return values[0] if values else None

    def flag(self, *keys: str) -> object:
        """A nested value of the body, e.g. ``flag("stream_options", "include_usage")``."""
        value: object = self.doc
        for key in keys:
            if not isinstance(value, Mapping):
                return None
            value = value.get(key)
        return value


class ApiShape(ABC):
    """One model API: its chat endpoint, its other endpoints and its error shape."""

    name: ClassVar[str]
    #: the chat endpoint, and the name a script turn's ``when.path`` uses for it
    chat_path: ClassVar[str]
    #: (method, path) -> the name of the method that answers the API's other endpoints
    endpoints: ClassVar[Mapping[tuple[str, str], str]] = {}

    def is_chat(self, method: str, path: str) -> bool:
        """Whether ``method path`` is this API's chat endpoint."""
        return method == "POST" and path == self.chat_path

    def handles(self, method: str, path: str) -> bool:
        """Whether ``method path`` is one of this API's other endpoints."""
        return (method, path) in self.endpoints

    def requested_model(self, request: ChatRequest) -> str | None:
        """The model the request names (the body's ``model``), or ``None``."""
        model = request.doc.get("model")
        return model if isinstance(model, str) and model else None

    def model_for(self, script: StubScript, request: ChatRequest) -> str:
        """The model a reply reports: the requested one, else the script's first."""
        return self.requested_model(request) or script.models[0]

    def answer(
        self, method: str, path: str, script: StubScript, request: ChatRequest
    ) -> StubReply | None:
        """The reply of a non-chat endpoint of this API, or ``None`` if it has no such one."""
        name = self.endpoints.get((method, path))
        if name is None:
            return None
        handler: Callable[[StubScript, ChatRequest], StubReply] = getattr(self, name)
        return handler(script, request)

    def wants_stream(self, request: ChatRequest) -> bool:
        return request.flag("stream") is True

    def chat(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        if self.wants_stream(request):
            return self._chat_stream(script, turn, request)
        return self._chat_whole(script, turn, request)

    def error(self, status: int, message: str) -> StubReply:
        return StubReply.json(
            {"error": {"type": "invalid_request_error", "message": message}}, status
        )

    def call_id(self, request: ChatRequest, call: ToolCall, index: int) -> str:
        return call.call_id or f"call_stub_{request.seq}_{index}"

    def answered_calls(self, doc: Mapping[str, Any]) -> set[tuple[str, str | None]]:
        """The tool calls a request hands back with their results.

        A call counts when the request's history holds both the model's call and the
        agent's result for it, which is what a client sends after it ran the tool. Each
        is ``(tool name, call id)``; the id is ``None`` where the API has none.
        """
        return set()

    def issued_call_ids(self, reply: str) -> set[str]:
        """The tool call ids a reply handed out, read from its body as sent: one JSON
        document, NDJSON lines or SSE ``data:`` lines.

        A tool call is an object with a ``function`` (OpenAI, Ollama), a ``tool_use``
        block (Anthropic) or a ``functionCall`` (Gemini, which has an id only when the
        script gives one); only their own ``id`` counts, never a message or reply id.
        """
        ids: set[str] = set()
        pending: list[object] = list(self.reply_documents(reply))
        while pending:
            value = pending.pop()
            if isinstance(value, list):
                pending += value
                continue
            if not isinstance(value, Mapping):
                continue
            calls = [value] if "function" in value or value.get("type") == "tool_use" else []
            calls += self.objects([value.get("functionCall")])
            ids.update(i for call in calls if (i := self.text_at(call, "id")) is not None)
            pending += list(value.values())
        return ids

    @staticmethod
    def reply_documents(reply: str) -> list[object]:
        """The JSON documents in a reply body; lines that are not JSON are skipped."""
        try:
            return [json.loads(reply)]
        except ValueError:
            pass
        documents: list[object] = []
        for line in reply.splitlines():
            text = line.strip().removeprefix("data:").strip()
            try:
                documents.append(json.loads(text))
            except ValueError:
                continue  # an SSE event name, a [DONE], a blank line
        return documents

    @staticmethod
    def objects(value: object) -> list[Mapping[str, Any]]:
        """The JSON objects in a list (anything else in it is skipped; a non-list has none)."""
        return [v for v in value if isinstance(v, Mapping)] if isinstance(value, list) else []

    @staticmethod
    def text_at(value: object, *keys: str) -> str | None:
        """A non-empty string nested under ``keys``, or ``None``."""
        for key in keys:
            value = value.get(key) if isinstance(value, Mapping) else None
        return value if isinstance(value, str) and value else None

    @staticmethod
    def output_tokens(turn: Turn) -> int:
        return _tokens(len(turn.text) + sum(len(c.arguments_json) for c in turn.tool_calls))

    @abstractmethod
    def _chat_whole(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        """The reply as one JSON document."""

    @abstractmethod
    def _chat_stream(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        """The reply as this API's stream."""

    @staticmethod
    def texts(value: object) -> list[str] | None:
        """Embedding input as a list of texts: a string, a list of strings, or token lists."""
        if isinstance(value, str):
            return [value]
        if isinstance(value, list) and value:
            if all(isinstance(v, str) for v in value):
                return list(value)
            if all(isinstance(v, int) and not isinstance(v, bool) for v in value):
                return [json.dumps(value)]
            if all(isinstance(v, list) for v in value):
                return [json.dumps(v) for v in value]
        return None


# --------------------------------------------------------------------------- Ollama


class OllamaShape(ApiShape):
    name = "ollama"
    chat_path = "/api/chat"

    def wants_stream(self, request: ChatRequest) -> bool:
        return request.flag("stream") is not False  # Ollama streams unless told not to

    def error(self, status: int, message: str) -> StubReply:
        return StubReply.json({"error": message}, status)

    def answered_calls(self, doc: Mapping[str, Any]) -> set[tuple[str, str | None]]:
        # Ollama's tool messages may name the call (tool_call_id), the tool (tool_name),
        # or neither, in which case they answer the calls before them in order.
        messages = self.objects(doc.get("messages"))
        answered: set[tuple[str, str | None]] = set()
        for index, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            results = [m for m in messages[index + 1 :] if m.get("role") == "tool"]
            for call in self.objects(message.get("tool_calls")):
                name, call_id = self.text_at(call, "function", "name"), self.text_at(call, "id")
                if name is None:
                    continue
                for result in results:
                    by_id, by_name = (
                        self.text_at(result, "tool_call_id"),
                        self.text_at(result, "tool_name"),
                    )
                    if (
                        (by_id is not None and by_id == call_id)
                        or by_name == name
                        or (by_id is None and by_name is None)
                    ):
                        answered.add((name, call_id))
                        break
        return answered

    def _message(self, turn: Turn, request: ChatRequest, text: str) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": self.call_id(request, call, i),
                    "function": {"index": i, "name": call.name, "arguments": dict(call.arguments)},
                }
                for i, call in enumerate(turn.tool_calls)
            ]
        return message

    def _done(self, model: str, turn: Turn, request: ChatRequest) -> dict[str, Any]:
        return {
            "model": model,
            "created_at": CREATED_AT,
            "done": True,
            "done_reason": "stop",
            "total_duration": 1000,
            "load_duration": 0,
            "prompt_eval_count": _tokens(request.size),
            "prompt_eval_duration": 1,
            "eval_count": self.output_tokens(turn),
            "eval_duration": 1,
        }

    def _chat_whole(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        model = self.model_for(script, request)
        doc: dict[str, Any] = {"model": model, "created_at": CREATED_AT}
        doc["message"] = self._message(turn, request, turn.text)
        doc.update(self._done(model, turn, request))
        return StubReply.json(doc)

    def _chat_stream(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        model = self.model_for(script, request)
        lines: list[dict[str, Any]] = [
            {
                "model": model,
                "created_at": CREATED_AT,
                "message": {"role": "assistant", "content": piece},
                "done": False,
            }
            for piece in _pieces(turn.text)
        ]
        if turn.tool_calls:
            lines.append(
                {
                    "model": model,
                    "created_at": CREATED_AT,
                    "message": self._message(turn, request, ""),
                    "done": False,
                }
            )
        last: dict[str, Any] = {"model": model, "created_at": CREATED_AT}
        last["message"] = {"role": "assistant", "content": ""}
        last.update(self._done(model, turn, request))
        lines.append(last)
        return StubReply(200, NDJSON, tuple(_dumps(line) + b"\n" for line in lines), True)

    def embed(self, script: StubScript, request: ChatRequest) -> StubReply:
        texts = self.texts(request.doc.get("input"))
        if texts is None:
            return self.error(400, "input is required: a string or a list of strings")
        return StubReply.json(
            {
                "model": self.model_for(script, request),
                "embeddings": [embedding(t, script.embedding_dimensions) for t in texts],
                "total_duration": 1000,
                "load_duration": 0,
                "prompt_eval_count": _tokens(request.size),
            }
        )

    def embeddings(self, script: StubScript, request: ChatRequest) -> StubReply:
        """The older endpoint: one ``prompt`` in, one ``embedding`` out."""
        prompt = request.doc.get("prompt")
        if not isinstance(prompt, str):
            return self.error(400, "prompt is required: a string")
        return StubReply.json({"embedding": embedding(prompt, script.embedding_dimensions)})

    def tags(self, script: StubScript, request: ChatRequest) -> StubReply:
        return StubReply.json(
            {"models": [self._model_entry(m) for m in script.models]},
        )

    def show(self, script: StubScript, request: ChatRequest) -> StubReply:
        name = request.doc.get("model") or request.doc.get("name")
        if not isinstance(name, str) or name not in script.models:
            return self.error(404, f"model {name!r} not found")
        return StubReply.json(
            {
                "modelfile": "",
                "parameters": "",
                "template": "{{ .Prompt }}",
                "details": self._details(),
                "model_info": {"general.architecture": "stub", "stub.context_length": 131072},
                "capabilities": ["completion", "tools", "embedding"],
                "modified_at": CREATED_AT,
            }
        )

    def version(self, script: StubScript, request: ChatRequest) -> StubReply:
        return StubReply.json({"version": "0.12.0"})

    @staticmethod
    def _details() -> dict[str, Any]:
        return {
            "parent_model": "",
            "format": "gguf",
            "family": "stub",
            "families": ["stub"],
            "parameter_size": "1B",
            "quantization_level": "Q4_0",
        }

    def _model_entry(self, model: str) -> dict[str, Any]:
        return {
            "name": model,
            "model": model,
            "modified_at": CREATED_AT,
            "size": 1,
            "digest": hashlib.sha256(model.encode()).hexdigest(),
            "details": self._details(),
        }

    endpoints: ClassVar[Mapping[tuple[str, str], str]] = {
        ("POST", "/api/embed"): "embed",
        ("POST", "/api/embeddings"): "embeddings",
        ("GET", "/api/tags"): "tags",
        ("POST", "/api/show"): "show",
        ("GET", "/api/version"): "version",
    }


# --------------------------------------------------------------------------- OpenAI


class OpenAIShape(ApiShape):
    name = "openai"
    chat_path = "/v1/chat/completions"

    def answered_calls(self, doc: Mapping[str, Any]) -> set[tuple[str, str | None]]:
        messages = self.objects(doc.get("messages"))
        results = {self.text_at(m, "tool_call_id") for m in messages if m.get("role") == "tool"} - {
            None
        }
        return {
            (name, call_id)
            for m in messages
            if m.get("role") == "assistant"
            for call in self.objects(m.get("tool_calls"))
            if (name := self.text_at(call, "function", "name")) is not None
            and (call_id := self.text_at(call, "id")) in results
        }

    def _calls(self, turn: Turn, request: ChatRequest) -> list[dict[str, Any]]:
        return [
            {
                "id": self.call_id(request, call, i),
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments_json},
            }
            for i, call in enumerate(turn.tool_calls)
        ]

    @staticmethod
    def _finish(turn: Turn) -> str:
        return "tool_calls" if turn.calls_tools else "stop"

    def _usage(self, turn: Turn, request: ChatRequest) -> dict[str, int]:
        prompt, completion = _tokens(request.size), self.output_tokens(turn)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    def _envelope(self, request: ChatRequest, model: str, kind: str) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-stub-{request.seq}",
            "object": kind,
            "created": CREATED,
            "model": model,
        }

    def _chat_whole(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        message: dict[str, Any] = {"role": "assistant", "content": turn.text or None}
        if turn.tool_calls:
            message["tool_calls"] = self._calls(turn, request)
        doc = self._envelope(request, self.model_for(script, request), "chat.completion")
        doc["choices"] = [{"index": 0, "message": message, "finish_reason": self._finish(turn)}]
        doc["usage"] = self._usage(turn, request)
        return StubReply.json(doc)

    def _chat_stream(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        model = self.model_for(script, request)

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            doc = self._envelope(request, model, "chat.completion.chunk")
            doc["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
            return doc

        chunks = [chunk({"role": "assistant", "content": ""})]
        chunks += [chunk({"content": piece}) for piece in _pieces(turn.text)]
        for index, call in enumerate(self._calls(turn, request)):
            head = {
                "index": index,
                "id": call["id"],
                "type": "function",
                "function": {"name": call["function"]["name"], "arguments": ""},
            }
            chunks.append(chunk({"tool_calls": [head]}))
            for piece in _pieces(call["function"]["arguments"]):
                chunks.append(
                    chunk({"tool_calls": [{"index": index, "function": {"arguments": piece}}]})
                )
        chunks.append(chunk({}, self._finish(turn)))
        if request.flag("stream_options", "include_usage") is True:
            tail = self._envelope(request, model, "chat.completion.chunk")
            tail["choices"] = []
            tail["usage"] = self._usage(turn, request)
            chunks.append(tail)
        events = (*(b"data: " + _dumps(c) + b"\n\n" for c in chunks), b"data: [DONE]\n\n")
        return StubReply(200, SSE, events, True)

    def embeddings(self, script: StubScript, request: ChatRequest) -> StubReply:
        texts = self.texts(request.doc.get("input"))
        if texts is None:
            return self.error(400, "input is required: a string, a list of strings or tokens")
        encoding = request.doc.get("encoding_format", "float")
        if encoding not in ("float", "base64"):
            return self.error(400, f"encoding_format {encoding!r} is not float or base64")
        data = []
        for index, text in enumerate(texts):
            vector = embedding(text, script.embedding_dimensions)
            value: object = vector
            if encoding == "base64":
                value = base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()
            data.append({"object": "embedding", "index": index, "embedding": value})
        tokens = _tokens(request.size)
        return StubReply.json(
            {
                "object": "list",
                "data": data,
                "model": self.model_for(script, request),
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            }
        )

    def models(self, script: StubScript, request: ChatRequest) -> StubReply:
        # OpenAI's and Anthropic's model lists share the path, so carry both shapes
        data = [
            {
                "id": m,
                "object": "model",
                "created": CREATED,
                "owned_by": "stub",
                "type": "model",
                "display_name": m,
                "created_at": CREATED_AT,
            }
            for m in script.models
        ]
        return StubReply.json(
            {
                "object": "list",
                "data": data,
                "has_more": False,
                "first_id": script.models[0],
                "last_id": script.models[-1],
            }
        )

    endpoints: ClassVar[Mapping[tuple[str, str], str]] = {
        ("POST", "/v1/embeddings"): "embeddings",
        ("GET", "/v1/models"): "models",
    }


# --------------------------------------------------------------------------- Anthropic


class AnthropicShape(ApiShape):
    name = "anthropic"
    chat_path = "/v1/messages"

    def error(self, status: int, message: str) -> StubReply:
        return StubReply.json(
            {"type": "error", "error": {"type": "invalid_request_error", "message": message}},
            status,
        )

    def call_id(self, request: ChatRequest, call: ToolCall, index: int) -> str:
        return call.call_id or f"toolu_stub_{request.seq}_{index}"

    def answered_calls(self, doc: Mapping[str, Any]) -> set[tuple[str, str | None]]:
        blocks = [
            (m.get("role"), block)
            for m in self.objects(doc.get("messages"))
            for block in self.objects(m.get("content"))
        ]
        results = {
            self.text_at(b, "tool_use_id")
            for role, b in blocks
            if role == "user" and b.get("type") == "tool_result"
        } - {None}
        return {
            (name, call_id)
            for role, b in blocks
            if role == "assistant" and b.get("type") == "tool_use"
            if (name := self.text_at(b, "name")) is not None
            and (call_id := self.text_at(b, "id")) in results
        }

    @staticmethod
    def _stop(turn: Turn) -> str:
        return "tool_use" if turn.calls_tools else "end_turn"

    def _blocks(self, turn: Turn, request: ChatRequest) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if turn.text:
            blocks.append({"type": "text", "text": turn.text})
        blocks += [
            {
                "type": "tool_use",
                "id": self.call_id(request, call, i),
                "name": call.name,
                "input": dict(call.arguments),
            }
            for i, call in enumerate(turn.tool_calls)
        ]
        return blocks

    def _message(self, model: str, request: ChatRequest, content: list[Any]) -> dict[str, Any]:
        return {
            "id": f"msg_stub_{request.seq}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": _tokens(request.size), "output_tokens": 1},
        }

    def _chat_whole(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        doc = self._message(self.model_for(script, request), request, self._blocks(turn, request))
        doc["stop_reason"] = self._stop(turn)
        doc["usage"]["output_tokens"] = self.output_tokens(turn)
        return StubReply.json(doc)

    def _chat_stream(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        events: list[tuple[str, dict[str, Any]]] = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": self._message(self.model_for(script, request), request, []),
                },
            ),
            ("ping", {"type": "ping"}),
        ]
        for index, block in enumerate(self._blocks(turn, request)):
            events += list(self._block_events(index, block))
        events += [
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": self._stop(turn), "stop_sequence": None},
                    "usage": {"output_tokens": self.output_tokens(turn)},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        chunks = tuple(
            f"event: {name}\ndata: ".encode() + _dumps(data) + b"\n\n" for name, data in events
        )
        return StubReply(200, SSE, chunks, True)

    @staticmethod
    def _block_events(index: int, block: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
        if block["type"] == "text":
            start: dict[str, Any] = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": p} for p in _pieces(block["text"])]
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            arguments = json.dumps(block["input"], separators=(",", ":"), ensure_ascii=False)
            deltas = [{"type": "input_json_delta", "partial_json": p} for p in _pieces(arguments)]
        yield (
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": start},
        )
        for delta in deltas:
            yield (
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            )
        yield "content_block_stop", {"type": "content_block_stop", "index": index}


# --------------------------------------------------------------------------- Gemini


class GeminiShape(ApiShape):
    """Google's native Gemini API, where the model and the method sit in the path.

    Chat is ``POST /v1beta/models/{model}:generateContent`` (one JSON document) or
    ``:streamGenerateContent`` (SSE with ``?alt=sse``, else a JSON array sent in pieces).
    Tool calls are ``functionCall`` parts and, as Gemini does, the reply still ends with
    ``finishReason: STOP``. A ``functionCall`` carries an ``id`` only when the script
    gives one. Usage is ``usageMetadata``; every streamed chunk carries it, the last one
    with the reply's own token count.
    """

    name = "gemini"
    #: one name for both chat methods and every model, for a turn's ``when.path``
    chat_path = "/v1beta/models/{model}:generateContent"
    _MODELS: ClassVar[str] = "/v1beta/models"
    _PATH: ClassVar[re.Pattern[str]] = re.compile(
        r"^/v1beta/models/(?P<model>[A-Za-z0-9][A-Za-z0-9_.@-]{0,127})(?::(?P<verb>[A-Za-z]+))?$"
    )
    #: chat method -> whether it streams
    _CHAT: ClassVar[Mapping[str, bool]] = {
        "generateContent": False,
        "streamGenerateContent": True,
    }
    #: (method, verb) -> the method answering it; verb None is the bare model path
    _OTHER: ClassVar[Mapping[tuple[str, str | None], str]] = {
        ("GET", None): "model_info",
        ("POST", "countTokens"): "count_tokens",
        ("POST", "embedContent"): "embed_content",
        ("POST", "batchEmbedContents"): "batch_embed_contents",
    }
    _STATUS: ClassVar[Mapping[int, str]] = {
        400: "INVALID_ARGUMENT",
        404: "NOT_FOUND",
        413: "INVALID_ARGUMENT",
    }
    endpoints: ClassVar[Mapping[tuple[str, str], str]] = {("GET", _MODELS): "models"}

    def _split(self, path: str) -> tuple[str, str | None] | None:
        """``(model, verb)`` of a ``/v1beta/models/...`` path, or ``None``."""
        match = self._PATH.fullmatch(path)
        return (match["model"], match["verb"]) if match else None

    def _other(self, method: str, path: str) -> str | None:
        if (method, path) in self.endpoints:
            return self.endpoints[(method, path)]
        parts = self._split(path)
        return self._OTHER.get((method, parts[1])) if parts else None

    def is_chat(self, method: str, path: str) -> bool:
        parts = self._split(path)
        return method == "POST" and parts is not None and parts[1] in self._CHAT

    def handles(self, method: str, path: str) -> bool:
        return self._other(method, path) is not None

    def answer(
        self, method: str, path: str, script: StubScript, request: ChatRequest
    ) -> StubReply | None:
        name = self._other(method, path)
        if name is None:
            return None
        handler: Callable[[StubScript, ChatRequest], StubReply] = getattr(self, name)
        return handler(script, request)

    def requested_model(self, request: ChatRequest) -> str | None:
        parts = self._split(request.path)
        return parts[0] if parts else None

    def answered_calls(self, doc: Mapping[str, Any]) -> set[tuple[str, str | None]]:
        # Gemini has no call ids unless the script gives some: calls match by name
        parts = [
            (content.get("role"), part)
            for content in self.objects(doc.get("contents"))
            for part in self.objects(content.get("parts"))
        ]
        called = {
            self.text_at(part, "functionCall", "name") for role, part in parts if role == "model"
        }
        return {
            (name, None)
            for role, part in parts
            if role != "model"
            if (name := self.text_at(part, "functionResponse", "name")) is not None
            and name in called
        }

    def wants_stream(self, request: ChatRequest) -> bool:
        parts = self._split(request.path)
        return parts is not None and self._CHAT.get(parts[1] or "", False)

    def error(self, status: int, message: str) -> StubReply:
        code = self._STATUS.get(status, "UNKNOWN")
        return StubReply.json(
            {"error": {"code": status, "message": message, "status": code}}, status
        )

    @staticmethod
    def _calls(turn: Turn) -> list[dict[str, Any]]:
        parts = []
        for call in turn.tool_calls:
            function: dict[str, Any] = {"name": call.name, "args": dict(call.arguments)}
            if call.call_id:
                function["id"] = call.call_id
            parts.append({"functionCall": function})
        return parts

    def _usage(self, turn: Turn, request: ChatRequest, *, last: bool) -> dict[str, int]:
        prompt = _tokens(request.size)
        if not last:
            return {"promptTokenCount": prompt, "totalTokenCount": prompt}
        reply = self.output_tokens(turn)
        return {
            "promptTokenCount": prompt,
            "candidatesTokenCount": reply,
            "totalTokenCount": prompt + reply,
        }

    def _response(
        self,
        script: StubScript,
        turn: Turn,
        request: ChatRequest,
        parts: list[dict[str, Any]],
        *,
        last: bool,
    ) -> dict[str, Any]:
        candidate: dict[str, Any] = {"content": {"parts": parts, "role": "model"}, "index": 0}
        if last:
            candidate["finishReason"] = "STOP"
        return {
            "candidates": [candidate],
            "usageMetadata": self._usage(turn, request, last=last),
            "modelVersion": self.model_for(script, request),
            "responseId": f"stub-{request.seq}",
        }

    def _chat_whole(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        parts = ([{"text": turn.text}] if turn.text else []) + self._calls(turn)
        return StubReply.json(self._response(script, turn, request, parts, last=True))

    def _chat_stream(self, script: StubScript, turn: Turn, request: ChatRequest) -> StubReply:
        groups = [[{"text": piece}] for piece in _pieces(turn.text)]
        if turn.tool_calls:
            groups.append(self._calls(turn))  # Gemini sends function calls whole
        docs = [
            self._response(script, turn, request, group, last=i == len(groups) - 1)
            for i, group in enumerate(groups)
        ]
        if request.query_value("alt") == "sse":
            events = tuple(b"data: " + _dumps(doc) + b"\r\n\r\n" for doc in docs)
            return StubReply(200, SSE, events, True)
        # without alt=sse the stream is one JSON array, sent an element at a time
        pieces = [b"[" + _dumps(docs[0])] + [b",\r\n" + _dumps(doc) for doc in docs[1:]]
        return StubReply(200, JSON, (*pieces, b"]"), True)

    @staticmethod
    def _content_text(content: object) -> str | None:
        """The text of a ``Content`` (its parts' texts joined), or ``None`` if it has none."""
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if not isinstance(parts, list):
            return None
        texts = [
            p["text"] for p in parts if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        ]
        return "\n".join(texts) if texts else None

    def _model_entry(self, model: str) -> dict[str, Any]:
        return {
            "name": f"models/{model}",
            "baseModelId": model,
            "version": "001",
            "displayName": model,
            "description": "stub model",
            "inputTokenLimit": 1048576,
            "outputTokenLimit": 65536,
            "supportedGenerationMethods": [*self._CHAT, *(v for _, v in self._OTHER if v)],
        }

    def models(self, script: StubScript, request: ChatRequest) -> StubReply:
        return StubReply.json({"models": [self._model_entry(m) for m in script.models]})

    def model_info(self, script: StubScript, request: ChatRequest) -> StubReply:
        model = self.requested_model(request)
        if model not in script.models:
            return self.error(404, f"models/{model} is not found")
        return StubReply.json(self._model_entry(model))

    def count_tokens(self, script: StubScript, request: ChatRequest) -> StubReply:
        return StubReply.json({"totalTokens": _tokens(request.size)})

    def embed_content(self, script: StubScript, request: ChatRequest) -> StubReply:
        text = self._content_text(request.doc.get("content"))
        if text is None:
            return self.error(400, "content is required: a Content with text parts")
        return StubReply.json(
            {"embedding": {"values": embedding(text, script.embedding_dimensions)}}
        )

    def batch_embed_contents(self, script: StubScript, request: ChatRequest) -> StubReply:
        items = request.doc.get("requests")
        if not isinstance(items, list) or not items:
            return self.error(400, "requests is required: a list of embedContent requests")
        vectors = []
        for item in items:
            text = self._content_text(item.get("content") if isinstance(item, Mapping) else None)
            if text is None:
                return self.error(400, "every request needs a Content with text parts")
            vectors.append({"values": embedding(text, script.embedding_dimensions)})
        return StubReply.json({"embeddings": vectors})


class GeminiOpenAIShape(OpenAIShape):
    """Gemini's OpenAI-compatible API: the OpenAI shape under ``/v1beta/openai/``."""

    name = "gemini_openai"
    chat_path = "/v1beta/openai/chat/completions"
    endpoints: ClassVar[Mapping[tuple[str, str], str]] = {
        ("POST", "/v1beta/openai/embeddings"): "embeddings",
        ("GET", "/v1beta/openai/models"): "models",
    }


#: Every API the stub speaks, in the order paths are matched.
API_SHAPES: Final[Sequence[ApiShape]] = (
    OllamaShape(),
    OpenAIShape(),
    AnthropicShape(),
    GeminiShape(),
    GeminiOpenAIShape(),
)
