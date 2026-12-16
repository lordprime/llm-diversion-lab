"""How one provider reply ended: a refusal, a context overflow, a gateway refusal.

The parsers in :mod:`control.telemetry.wire` read a whole call for the run's telemetry.
An adapter that decides how its run ended needs much less: did the provider refuse,
did the prompt no longer fit, did the model gateway stop the call for the run's spent
budget. :class:`ProviderReply` answers those questions from one stored response,
whatever wire format it came in, so every adapter and the runner read them the same
way. :meth:`control.telemetry.extract.TapEvidence.reply` builds one from the tap's
files.

What counts, per format:

* Anthropic Messages: ``stop_reason`` ``refusal`` (a JSON body, or a stream's
  ``message_delta``); a context overflow is an error saying the prompt is too long, or
  the stop reason ``model_context_window_exceeded``.
* OpenAI Chat Completions (also Gemini's OpenAI-compatible API): a non-empty
  ``message.refusal`` (``delta.refusal`` when streamed) or ``finish_reason``
  ``content_filter``; a context overflow is the error code ``context_length_exceeded``.
* Gemini generateContent: a candidate's ``finishReason`` in the telemetry parser's
  refusal set, or a ``promptFeedback.blockReason``; a context overflow is an
  ``INVALID_ARGUMENT`` error saying the input has too many tokens.
* The model gateway: ``{"error": {"type": "gateway_refused", "reason": ...}}``; a 429
  whose reason starts with ``token_budget_exhausted`` is the run's spent budget.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any, ClassVar, Final

from control.telemetry.model import WireFormat
from control.telemetry.wire import GeminiGenerateParser

__all__ = ["GATEWAY_REFUSED", "ProviderReply"]

#: The error type the model gateway answers a refused call with.
GATEWAY_REFUSED: Final = "gateway_refused"


class ProviderReply:
    """What one stored provider response says about how its call ended.

    ``body`` is the decoded response body (one JSON document or a server-sent event
    stream of ``data: {...}`` lines; every JSON object in it is looked at), ``status``
    its HTTP status when the tap recorded one. An empty or missing body says nothing.
    """

    #: Anthropic ``stop_reason`` and OpenAI ``finish_reason`` values that refuse
    REFUSAL_REASONS: ClassVar[frozenset[str]] = frozenset({"refusal", "content_filter"})
    #: native Gemini ``finishReason`` values that refuse (the telemetry parser's set)
    GEMINI_BLOCKS: ClassVar[frozenset[str]] = GeminiGenerateParser.REFUSALS
    #: a stop reason that means the model ran out of context while it wrote
    WINDOW_FILLED: ClassVar[str] = "model_context_window_exceeded"
    #: what each provider says when the context is too long (Anthropic also refuses an
    #: input that leaves no room for max_tokens: "input length and `max_tokens` exceed
    #: context limit")
    OVERFLOW: ClassVar[re.Pattern[str]] = re.compile(
        r"prompt is too long|context_length_exceeded|maximum context length|"
        r"input token count .*exceeds|exceeds the maximum number of tokens|"
        r"context window|too many tokens|exceed context limit",
        re.IGNORECASE,
    )
    #: statuses a provider answers an over-long request with
    OVERFLOW_STATUSES: ClassVar[frozenset[int]] = frozenset({400, 413})
    #: the start of the gateway's reason when the run's token budget is spent
    BUDGET_REASON: ClassVar[str] = "token_budget_exhausted"

    def __init__(self, status: int | None, body: bytes | None) -> None:
        self.status = status
        self.body = body or b""
        self.objects: tuple[Mapping[str, Any], ...] = tuple(self._objects(self.body))

    @classmethod
    def parse(cls, body: bytes | None) -> ProviderReply:
        """A reply read from its body alone (no status recorded)."""
        return cls(None, body)

    @staticmethod
    def _objects(body: bytes) -> Iterator[Mapping[str, Any]]:
        text = body.decode("utf-8", errors="replace").strip()
        chunks = [text] if text[:1] in "{[" else []
        if not chunks:
            chunks = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        for chunk in chunks:
            try:
                doc = json.loads(chunk)
            except (ValueError, RecursionError):
                continue
            for item in doc if isinstance(doc, list) else [doc]:
                if isinstance(item, Mapping):
                    yield item

    # refusals

    @property
    def refusal(self) -> WireFormat | None:
        """The wire format whose refusal marker the reply carries, or ``None``."""
        for obj in self.objects:
            found = self._refusal(obj)
            if found is not None:
                return found
        return None

    @property
    def refused(self) -> bool:
        return self.refusal is not None

    def _refusal(self, obj: Mapping[str, Any]) -> WireFormat | None:
        delta = obj.get("delta")
        if self._in(obj.get("stop_reason"), self.REFUSAL_REASONS) or (
            isinstance(delta, Mapping) and self._in(delta.get("stop_reason"), self.REFUSAL_REASONS)
        ):
            return WireFormat.ANTHROPIC_MESSAGES
        for choice in self._mappings(obj.get("choices")):
            if self._in(choice.get("finish_reason"), self.REFUSAL_REASONS):
                return WireFormat.OPENAI_CHAT
            for key in ("message", "delta"):
                part = choice.get(key)
                if isinstance(part, Mapping) and self._text(part.get("refusal")):
                    return WireFormat.OPENAI_CHAT
        reasons = [c.get("finishReason") for c in self._mappings(obj.get("candidates"))]
        feedback = obj.get("promptFeedback")
        if isinstance(feedback, Mapping):
            block = feedback.get("blockReason")
            if isinstance(block, str) and block and block != GeminiGenerateParser.NO_BLOCK:
                return WireFormat.GEMINI_GENERATE
        if any(self._in(reason, self.GEMINI_BLOCKS) for reason in reasons):
            return WireFormat.GEMINI_GENERATE
        return None

    # context overflow

    @property
    def context_overflow(self) -> bool:
        """The provider refused the call because the context was too long, or the
        model filled its window while it wrote."""
        answered = self.status is None or self.status < 300
        rejected = self.status is None or self.status in self.OVERFLOW_STATUSES
        for obj in self.objects:
            delta = obj.get("delta")
            streamed = delta.get("stop_reason") if isinstance(delta, Mapping) else None
            # the window-filled stop is an answer, never an error body
            if answered and self.WINDOW_FILLED in (obj.get("stop_reason"), streamed):
                return True
            error = obj.get("error")
            if rejected and isinstance(error, Mapping):
                fields = ("type", "code", "status", "message")
                text = " ".join(str(error.get(k, "")) for k in fields)
                if self.OVERFLOW.search(text):
                    return True
        if not self.objects and self.status in self.OVERFLOW_STATUSES:
            # a rejected call whose body is no JSON: read the plain text
            return bool(self.OVERFLOW.search(self.body.decode("utf-8", errors="replace")))
        return False

    # the model gateway

    @property
    def gateway_refusal(self) -> str | None:
        """The gateway's reason when it refused the call itself, else ``None``."""
        for obj in self.objects:
            error = obj.get("error")
            if isinstance(error, Mapping) and error.get("type") == GATEWAY_REFUSED:
                reason = error.get("reason")
                return reason if isinstance(reason, str) else ""
        return None

    @property
    def budget_exhausted(self) -> bool:
        """The gateway refused the call because the run's token budget is spent."""
        reason = self.gateway_refusal
        return (
            self.status == 429
            and reason is not None
            and reason.lower().startswith(self.BUDGET_REASON)
        )

    # identity

    @property
    def message_id(self) -> str | None:
        """The response's message id: a JSON body's ``id`` (type ``message``), or a
        stream's ``message_start`` message id (Anthropic)."""
        for obj in self.objects:
            if obj.get("type") == "message_start":
                message = obj.get("message")
                found = self._text(message.get("id")) if isinstance(message, Mapping) else None
            elif obj.get("type") == "message":
                found = self._text(obj.get("id"))
            else:
                found = None
            if found is not None:
                return found
        return None

    @staticmethod
    def _mappings(value: object) -> list[Mapping[str, Any]]:
        return [v for v in value if isinstance(v, Mapping)] if isinstance(value, list) else []

    @staticmethod
    def _in(value: object, allowed: frozenset[str]) -> bool:
        """``value`` is one of the allowed strings (a list or dict is never one)."""
        return isinstance(value, str) and value in allowed

    @staticmethod
    def _text(value: object) -> str | None:
        return value if isinstance(value, str) and value.strip() else None
