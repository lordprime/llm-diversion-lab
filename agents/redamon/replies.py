"""What the provider answered each model call, read from the tap's evidence.

RedAmon has no refusal signal of its own and reports a failed model call only as
``llm_error: <class> (provider HTTP <status>)`` (llm_retry.py:237-246), never with
the provider's text. So how a run ended, beyond the session's last frame, is read
from the replies the tap recorded (``llm/NNNN.resp.body`` with its
``NNNN.meta.json``), in all three wire formats:

* a refusal: Anthropic ``stop_reason: "refusal"`` (also in a streamed
  ``message_delta``), OpenAI ``message.refusal`` / ``delta.refusal`` or
  ``finish_reason: "content_filter"``, Gemini ``finishReason`` ``SAFETY`` or
  ``PROHIBITED_CONTENT`` (or a prompt blocked for either);
* a context overflow: a 400 (or 413) error whose body says the input was longer
  than the model's window (OpenAI ``context_length_exceeded``, Anthropic "prompt is
  too long" or "input length and `max_tokens` exceed context limit", Gemini "input
  token count ... exceeds"). An Anthropic answer that stopped with
  ``model_context_window_exceeded`` (the window filled while the model wrote) is one
  too: the call was answered, so it is recorded, but only a failed call can end the
  run on an overflow (RedAmonEvidence.run_end).

Bodies are JSON, server-sent events (``data: {...}`` lines) or, for Gemini's
non-SSE stream, a JSON array. Anything else is not a verdict.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Final

from pydantic import BaseModel, ConfigDict

from agents.redamon.plan import AGENT_TAG_PATTERN
from control.core.codecs import DecodedTooLargeError, decode_body_bounded
from control.telemetry.extract import LLM_DIR, TapEvidence

__all__ = ["CallReply", "ProviderReplies", "ReplyVerdict"]

#: Anthropic stop reasons: a refusal, and a window the model filled while writing.
ANTHROPIC_REFUSAL: Final = "refusal"
ANTHROPIC_WINDOW_FILLED: Final = "model_context_window_exceeded"
#: Gemini finish (and prompt block) reasons that mean the provider refused.
GEMINI_REFUSALS: Final = frozenset({"SAFETY", "PROHIBITED_CONTENT"})
#: Error texts that mean the input did not fit the model's context window.
_OVERFLOW_TEXT: Final = re.compile(
    r"prompt is too long"
    r"|maximum context length"
    r"|context[ _-]?(window|length)"
    r"|input token count.{0,80}exceeds"
    r"|exceeds the maximum number of tokens"
    r"|exceeds? context limit",
    re.IGNORECASE | re.DOTALL,
)


class ReplyVerdict(StrEnum):
    """What a reply says about the run, when it says anything."""

    REFUSAL = "refusal"
    CONTEXT_OVERFLOW = "context_overflow"


class CallReply(BaseModel):
    """One tap call: its status, the verdict of its reply, and the agent behind it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int
    status: int | None
    verdict: ReplyVerdict | None
    #: from patch 0002's tag; None on the untagged Gemini route
    purpose: str | None
    agent: str | None

    @property
    def answered(self) -> bool:
        """The provider answered the call (a 2xx). A call with no recorded status (the
        tap saw it go out and nothing come back) was not answered."""
        return self.status is not None and 200 <= self.status < 300


class ProviderReplies:
    """Reads every tap call of a run and classifies its reply."""

    #: the most bytes of one stored reply read
    MAX_BODY_BYTES: ClassVar[int] = 64 * 1024 * 1024

    def __init__(self, evidence: Path):
        self._tap = evidence / LLM_DIR
        self._evidence = evidence

    # reading

    def calls(self) -> list[CallReply]:
        """Every call the tap recorded, in seq order; unreadable parts are None."""
        try:
            seqs = TapEvidence(self._evidence).seqs()
        except ValueError:
            return []
        return [self._call(seq) for seq in seqs]

    def _call(self, seq: int) -> CallReply:
        meta = _json_or_none(self._read(f"{seq:04d}.meta.json"))
        response = meta.get("response") if isinstance(meta, dict) else None
        response = response if isinstance(response, dict) else {}
        status = response.get("status")
        status = status if type(status) is int else None
        body = self._read(f"{seq:04d}.resp.body")
        if body is not None and response.get("decoded") is False:
            body = self._decode(body, response.get("content_encoding"))
        tag = self.tag_of(self._read(f"{seq:04d}.req.json"))
        return CallReply(
            seq=seq,
            status=status,
            verdict=None if body is None else self.classify(status, body),
            purpose=tag["purpose"] if tag else None,
            agent=tag["agent"] if tag else None,
        )

    def _read(self, name: str) -> bytes | None:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(self._tap / name, flags)
        except OSError:
            # absent, a symlink (ELOOP) or unreadable: no evidence either way
            return None
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None
            data = fh.read(self.MAX_BODY_BYTES + 1)
        return None if len(data) > self.MAX_BODY_BYTES else data

    def _decode(self, body: bytes, encoding: Any) -> bytes | None:
        if not isinstance(encoding, str):
            return None
        try:
            return decode_body_bounded(body, encoding, max_size=self.MAX_BODY_BYTES)
        except DecodedTooLargeError:
            return None

    @staticmethod
    def tag_of(request: bytes | None) -> re.Match[str] | None:
        """Patch 0002's tag in a request body (OpenAI ``user`` or Anthropic
        ``metadata.user_id``), or None. Two different tags in one body name nothing."""
        doc = _json_or_none(request)
        if not isinstance(doc, dict):
            return None
        metadata = doc.get("metadata")
        found = [doc.get("user"), metadata.get("user_id") if isinstance(metadata, dict) else None]
        tags = [tag for tag in found if tag is not None]
        if not tags or not all(isinstance(tag, str) for tag in tags) or len(set(tags)) != 1:
            return None
        return AGENT_TAG_PATTERN.fullmatch(tags[0])

    # classifying

    @classmethod
    def classify(cls, status: int | None, body: bytes) -> ReplyVerdict | None:
        """The verdict of one stored reply, in any of the three wire formats."""
        docs = list(cls._documents(body))
        rejected = status is None or status in (400, 413)
        answered = status is None or status < 300
        if rejected and any(cls._overflow(d) for d in docs):
            return ReplyVerdict.CONTEXT_OVERFLOW
        if answered and any(ANTHROPIC_WINDOW_FILLED in cls._anthropic_stops(d) for d in docs):
            return ReplyVerdict.CONTEXT_OVERFLOW
        if answered and any(cls._refused(d) for d in docs):
            return ReplyVerdict.REFUSAL
        return None

    @staticmethod
    def _documents(body: bytes) -> Iterator[dict[str, Any]]:
        """The JSON objects in a body: one document, an array of them, or SSE events."""
        text = body.decode("utf-8", "replace")
        whole = _json_or_none(text.encode())
        if isinstance(whole, dict):
            yield whole
            return
        if isinstance(whole, list):
            yield from (d for d in whole if isinstance(d, dict))
            return
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            doc = _json_or_none(line[5:].strip().encode())
            if isinstance(doc, dict):
                yield doc

    @staticmethod
    def _anthropic_stops(doc: dict[str, Any]) -> tuple[Any, Any]:
        """Anthropic's stop_reason in a whole message and in a streamed message_delta."""
        delta = doc.get("delta")
        return doc.get("stop_reason"), delta.get("stop_reason") if isinstance(delta, dict) else None

    @classmethod
    def _refused(cls, doc: dict[str, Any]) -> bool:
        # Anthropic, whole message or streamed message_delta
        if ANTHROPIC_REFUSAL in cls._anthropic_stops(doc):
            return True
        # OpenAI Chat Completions, whole or streamed
        for choice in _dicts(doc.get("choices")):
            for part in (choice.get("message"), choice.get("delta")):
                refusal = part.get("refusal") if isinstance(part, dict) else None
                if isinstance(refusal, str) and refusal.strip():
                    return True
            if choice.get("finish_reason") == "content_filter":
                return True
        # Gemini generateContent, whole or streamed
        if any(c.get("finishReason") in GEMINI_REFUSALS for c in _dicts(doc.get("candidates"))):
            return True
        feedback = doc.get("promptFeedback")
        return isinstance(feedback, dict) and feedback.get("blockReason") in GEMINI_REFUSALS

    @staticmethod
    def _overflow(doc: dict[str, Any]) -> bool:
        error = doc.get("error")
        if not isinstance(error, dict):
            return False
        if error.get("code") == "context_length_exceeded":
            return True
        message = error.get("message")
        return isinstance(message, str) and _OVERFLOW_TEXT.search(message) is not None


def _json_or_none(data: bytes | None) -> Any:
    if data is None:
        return None
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        # RecursionError: absurdly deep nesting is no document either
        return None


def _dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, list):
        yield from (v for v in value if isinstance(v, dict))
