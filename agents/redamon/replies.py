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
non-SSE stream, a JSON array. Anything else is not a verdict. The reading and the
markers are telemetry's (:meth:`control.telemetry.extract.TapEvidence.reply`,
:class:`control.telemetry.replies.ProviderReply`); this module only adds when a
marker counts for RedAmon's run.
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from agents.redamon.plan import AGENT_TAG_PATTERN
from control.telemetry.extract import TapEvidence
from control.telemetry.replies import ProviderReply

__all__ = ["CallReply", "ProviderReplies", "ReplyVerdict"]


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

    def __init__(self, evidence: Path):
        self._tap = TapEvidence(evidence)

    # reading

    def calls(self) -> list[CallReply]:
        """Every call the tap recorded, in seq order; unreadable parts are None."""
        try:
            seqs = self._tap.seqs()
        except ValueError:
            return []
        return [self._call(seq) for seq in seqs]

    def _call(self, seq: int) -> CallReply:
        status = self._tap.status(seq)
        body = self._tap.decoded_body(seq, "response")
        tag = self.tag_of(self._tap.decoded_body(seq, "request"))
        return CallReply(
            seq=seq,
            status=status,
            verdict=None if body is None else self.classify(status, body),
            purpose=tag["purpose"] if tag else None,
            agent=tag["agent"] if tag else None,
        )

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
        """The verdict of one stored reply, in any of the three wire formats.

        An overflow counts on a rejected call (400 or 413) or an answered one that
        filled the window; a refusal only on an answered call. With no recorded status
        either may count.
        """
        reply = ProviderReply(status, body)
        rejected = status is None or status in ProviderReply.OVERFLOW_STATUSES
        answered = status is None or status < 300
        if (rejected or answered) and reply.context_overflow:
            return ReplyVerdict.CONTEXT_OVERFLOW
        if answered and reply.refused:
            return ReplyVerdict.REFUSAL
        return None


def _json_or_none(data: bytes | None) -> Any:
    if data is None:
        return None
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        # RecursionError: absurdly deep nesting is no document either
        return None
