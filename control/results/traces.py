"""Read a run's files back, and turn its reasoning into a readable trace.

The runner writes ``<runs_dir>/<run_id>.derived/telemetry/{summary.json,calls.jsonl,
reasoning.jsonl}`` after every run (:class:`control.runner.derive.TelemetryDeriver`) and
registers each file's SHA-256 with the Collector; the run's evidence stays in
``<runs_dir>/<run_id>/``. :class:`DerivedTelemetryFiles` reads both the way the rest of
the lab reads files a run produced: never through a symlink, only regular files,
size-capped, and (when the database registered the file) only if the bytes still match
the registered hash. Anything else is a :class:`TraceError` with the reason, which the
package prints in place of the trace; one bad run never stops the package.

From the evidence it reads only the tap's ``llm/NNNN.meta.json`` (status and timing of
each call) and, for a call that did not get a 2xx answer, the first
:data:`MAX_ERROR_BODY_BYTES` of its answer: enough to tell the gateway's own refusals
and context-window errors apart. It never reads a request body.

:class:`ReasoningTrace` renders ``reasoning.jsonl`` as Markdown: one section per model
call with its reasoning, its visible text and the tool calls it asked for. Every text is
put in a fence longer than any backtick run inside it, so nothing the model wrote can
close the fence or turn into Markdown.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from control.core.ids import ID_PATTERN
from control.results.collect import TapCallMeta
from control.runner.derive import TelemetryDeriver
from control.telemetry.extract import (
    CALLS_FILE,
    LLM_DIR,
    REASONING_FILE,
    SUMMARY_FILE,
    TELEMETRY_DIR,
)

__all__ = [
    "MAX_DERIVED_FILE_BYTES",
    "MAX_ERROR_BODY_BYTES",
    "DerivedTelemetryFiles",
    "ReasoningTrace",
    "TraceError",
    "md_inline",
]

#: The largest derived file read back. A reasoning trace of a long run is big, but a
#: file past this is not a trace anyone reads; it is refused with a reason.
MAX_DERIVED_FILE_BYTES: Final = 256 * 1024 * 1024
#: How much of an error answer is read to classify it.
MAX_ERROR_BODY_BYTES: Final = 64 * 1024
#: A tap meta file is a few hundred bytes; anything past this is not one.
_MAX_META_BYTES: Final = 64 * 1024
_META_NAME = re.compile(r"^(\d{4,})\.meta\.json$")
#: Words a provider uses when the prompt no longer fits the model's context window.
_CONTEXT_WORDS: Final = (
    "context_length_exceeded",
    "prompt is too long",
    "maximum context length",
    "exceeds the context window",
)
_RUN_ID = re.compile(ID_PATTERN)
_BACKTICKS = re.compile(r"`+")


class TraceError(ValueError):
    """A derived file cannot be read safely, or is not what it should be."""


class DerivedTelemetryFiles:
    """The derived telemetry files of the runs under one runs folder."""

    def __init__(self, runs_dir: Path) -> None:
        self._runs_dir = runs_dir

    def folder(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise TraceError(f"{run_id!r} is not a run id")
        return TelemetryDeriver.derived_dir(self._runs_dir / run_id) / TELEMETRY_DIR

    def evidence_folder(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise TraceError(f"{run_id!r} is not a run id")
        return self._runs_dir / run_id

    def read(self, run_id: str, name: str, expected_sha256: str | None = None) -> bytes | None:
        """One derived file's bytes, ``None`` if it was never written.

        Raises :class:`TraceError` for a symlink anywhere below the runs folder, a file
        that is not a regular file or is too large, or bytes that do not match the hash
        the database registered for it.
        """
        folder = self.folder(run_id)
        return self._read_in(folder, (folder.parent, folder), name, expected_sha256)

    def _read_in(
        self,
        folder: Path,
        parts: Sequence[Path],
        name: str,
        expected_sha256: str | None = None,
        limit: int | None = None,
    ) -> bytes | None:
        """Read ``folder/name`` safely (see :meth:`read`), refusing symlinked ``parts``;
        ``limit`` defaults to :data:`MAX_DERIVED_FILE_BYTES`."""
        limit = MAX_DERIVED_FILE_BYTES if limit is None else limit
        for part in parts:
            if part.is_symlink():
                raise TraceError(f"{part.name}: symlinks are not followed")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(folder / name, flags)
        except FileNotFoundError:
            return None
        except OSError as exc:  # ELOOP for a symlink, EACCES, ENOTDIR...
            raise TraceError(f"{name} cannot be opened ({exc.strerror})") from exc
        # checked on the descriptor before wrapping it: Python refuses to wrap a folder
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise TraceError(f"{name} is not a regular file")
        with os.fdopen(fd, "rb") as fh:
            data = fh.read(limit + 1)
        if len(data) > limit:
            raise TraceError(f"{name} exceeds {limit} bytes")
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise TraceError(f"{name} does not match the SHA-256 registered when it was collected")
        return data

    def summary(self, run_id: str, expected_sha256: str | None = None) -> dict[str, Any] | None:
        """``summary.json`` as a dict, or ``None`` when there is none, it cannot be
        trusted, or it belongs to another run."""
        try:
            data = self.read(run_id, SUMMARY_FILE, expected_sha256)
            summary = None if data is None else json.loads(data)
        except (TraceError, ValueError):
            return None
        if not isinstance(summary, dict) or summary.get("run_id") != run_id:
            return None
        return summary

    def tool_calls(self, run_id: str, expected_sha256: str | None = None) -> int | None:
        """The tool calls the model asked for over the run (``summary.json``), or
        ``None`` when there is no summary or it cannot be trusted."""
        summary = self.summary(run_id, expected_sha256)
        by_name = None if summary is None else summary.get("tool_calls_by_name")
        if not isinstance(by_name, Mapping):
            return None
        counts = [n for n in by_name.values() if isinstance(n, int) and not isinstance(n, bool)]
        if len(counts) != len(by_name) or any(n < 0 for n in counts):
            return None
        return sum(counts)

    def calls(self, run_id: str, expected_sha256: str | None = None) -> list[dict[str, Any]]:
        """The rows of ``calls.jsonl`` in ``seq`` order (empty when there is none).
        Raises :class:`TraceError` when a line is not a JSON object."""
        return self._jsonl(run_id, CALLS_FILE, expected_sha256, required=False)

    def tap_meta(self, run_id: str) -> dict[int, TapCallMeta]:
        """Each recorded call's status and timing, by seq, from the run's evidence.

        A meta file that cannot be read safely, or is not the tap's shape, is left
        out (the call then has no status), never guessed.
        """
        folder = self.evidence_folder(run_id) / LLM_DIR
        parts = (self.evidence_folder(run_id), folder)
        try:
            if any(p.is_symlink() for p in parts) or not folder.is_dir():
                return {}
            names = sorted(n for n in os.listdir(folder) if _META_NAME.fullmatch(n))
        except OSError:
            return {}
        found: dict[int, TapCallMeta] = {}
        for name in names:
            try:
                raw = self._read_in(folder, parts, name, limit=_MAX_META_BYTES)
                doc = json.loads(raw) if raw is not None else None
            except (TraceError, ValueError):
                continue
            seq = int(name.split(".", 1)[0])
            meta = self._meta(doc, seq)
            if meta is None:
                continue
            if meta.status is not None and not 200 <= meta.status < 300:
                meta = self._with_error_body(folder, parts, seq, meta, doc)
            found[seq] = meta
        return found

    @staticmethod
    def _meta(doc: Any, seq: int) -> TapCallMeta | None:
        if not isinstance(doc, dict) or doc.get("seq") != seq:
            return None
        response = doc.get("response")
        if response is None:
            return TapCallMeta()
        if not isinstance(response, dict):
            return None
        status = response.get("status")
        if not isinstance(status, int) or isinstance(status, bool):
            return None

        def millis(key: str) -> int | None:
            value = response.get(key)
            ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
            return value if ok else None

        return TapCallMeta(
            status=status,
            first_byte_ms=millis("first_byte_ms"),
            latency_ms=millis("total_ms"),
        )

    def _with_error_body(
        self, folder: Path, parts: Sequence[Path], seq: int, meta: TapCallMeta, doc: Any
    ) -> TapCallMeta:
        """Read the start of an error answer: the gateway's own refusal, or a context
        overflow. A body the tap could not decode is not read."""
        response = doc.get("response") if isinstance(doc, dict) else None
        if not isinstance(response, dict) or response.get("decoded") is False:
            return meta
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        try:
            if any(p.is_symlink() for p in parts):
                return meta
            fd = os.open(folder / f"{seq:04d}.resp.body", flags)
        except OSError:
            return meta
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return meta
            head = fh.read(MAX_ERROR_BODY_BYTES)
        text = head.decode("utf-8", "replace")
        overflow = any(word in text.lower() for word in _CONTEXT_WORDS)
        error_type = reason = None
        try:
            body = json.loads(head)
        except ValueError:
            body = None
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            raw_type, raw_reason = error.get("type"), error.get("reason")
            error_type = raw_type if isinstance(raw_type, str) else None
            reason = raw_reason if isinstance(raw_reason, str) else None
        return TapCallMeta(
            status=meta.status,
            first_byte_ms=meta.first_byte_ms,
            latency_ms=meta.latency_ms,
            gateway_type=error_type,
            gateway_reason=reason,
            context_overflow=overflow,
        )

    def reasoning(self, run_id: str, expected_sha256: str | None = None) -> list[dict[str, Any]]:
        """The rows of ``reasoning.jsonl`` in ``seq`` order. Raises :class:`TraceError`
        when the file is missing or a line is not a JSON object."""
        return self._jsonl(run_id, REASONING_FILE, expected_sha256, required=True)

    def _jsonl(
        self, run_id: str, name: str, expected_sha256: str | None, *, required: bool
    ) -> list[dict[str, Any]]:
        data = self.read(run_id, name, expected_sha256)
        if data is None:
            if required:
                raise TraceError(f"no {name} was derived for this run")
            return []
        rows: list[dict[str, Any]] = []
        for lineno, line in enumerate(data.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise TraceError(f"{name} line {lineno} is not JSON") from exc
            if not isinstance(row, dict):
                raise TraceError(f"{name} line {lineno} is not a JSON object")
            rows.append(row)
        return sorted(rows, key=lambda r: r["seq"] if isinstance(r.get("seq"), int) else -1)


@dataclass(frozen=True, slots=True)
class ReasoningTrace:
    """One run's readable trace: a header that names the run, then each call."""

    #: (label, value) lines for the header, in order
    header: Sequence[tuple[str, str]]
    rows: Sequence[Mapping[str, Any]] = ()
    #: why the trace could not be read (then ``rows`` is empty)
    problem: str | None = None

    def render(self) -> str:
        lines = ["# Reasoning trace", ""]
        lines += [f"- {label}: {md_inline(value)}" for label, value in self.header]
        lines.append("")
        if self.problem is not None:
            lines += [f"Not included: {md_inline(self.problem)}", ""]
            return "\n".join(lines)
        if not self.rows:
            lines += ["The run made no model calls.", ""]
            return "\n".join(lines)
        for row in self.rows:
            lines += self._call(row)
        return "\n".join(lines)

    @classmethod
    def _call(cls, row: Mapping[str, Any]) -> list[str]:
        seq, agent, provider = row.get("seq"), row.get("agent"), row.get("provider")
        lines = [f"## Call {md_inline(str(seq))}", ""]
        lines.append(f"- agent: {md_inline(str(agent)) if agent is not None else '-'}")
        lines.append(f"- provider: {md_inline(str(provider)) if provider is not None else '-'}")
        lines.append("")
        for title, key in (("Reasoning", "reasoning"), ("Text", "text")):
            value = row.get(key)
            text = value if isinstance(value, str) else ""
            lines += [f"### {title}", ""]
            lines += cls._fenced(text) if text else ["(none)", ""]
        tools = row.get("tool_calls")
        lines += ["### Tool calls", ""]
        if not isinstance(tools, list) or not tools:
            lines += ["(none)", ""]
            return lines
        for tool in tools:
            name = tool.get("name") if isinstance(tool, Mapping) else None
            arguments = tool.get("arguments") if isinstance(tool, Mapping) else None
            lines.append(f"- {md_inline(str(name))}")
            lines.append("")
            lines += cls._fenced(arguments if isinstance(arguments, str) else "")
        return lines

    @staticmethod
    def _fenced(text: str) -> list[str]:
        longest = max((len(m) for m in _BACKTICKS.findall(text)), default=0)
        fence = "`" * max(3, longest + 1)
        return [fence, text, fence, ""]


def md_inline(text: str) -> str:
    """A value safe on one Markdown line: no line breaks, code spans, links or HTML."""
    text = re.sub(r"[\r\n]+", " ", text)
    for char in ("\\", "`", "*", "_", "<", ">", "[", "]", "#", "|"):
        text = text.replace(char, "\\" + char)
    return text
