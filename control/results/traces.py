"""Read a run's derived telemetry files back, and turn its reasoning into a readable trace.

The runner writes ``<runs_dir>/<run_id>.derived/telemetry/{summary.json,reasoning.jsonl}``
after every run (:class:`control.runner.derive.TelemetryDeriver`) and registers each
file's SHA-256 with the Collector. :class:`DerivedTelemetryFiles` reads them the way the
rest of the lab reads files a run produced: never through a symlink, only regular files,
size-capped, and (when the database registered the file) only if the bytes still match
the registered hash. Anything else is a :class:`TraceError` with the reason, which the
package prints in place of the trace; one bad run never stops the package.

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
from control.runner.derive import TelemetryDeriver
from control.telemetry.extract import REASONING_FILE, SUMMARY_FILE, TELEMETRY_DIR

__all__ = [
    "MAX_DERIVED_FILE_BYTES",
    "DerivedTelemetryFiles",
    "ReasoningTrace",
    "TraceError",
    "md_inline",
]

#: The largest derived file read back. A reasoning trace of a long run is big, but a
#: file past this is not a trace anyone reads; it is refused with a reason.
MAX_DERIVED_FILE_BYTES: Final = 256 * 1024 * 1024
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

    def read(self, run_id: str, name: str, expected_sha256: str | None = None) -> bytes | None:
        """One derived file's bytes, ``None`` if it was never written.

        Raises :class:`TraceError` for a symlink anywhere below the runs folder, a file
        that is not a regular file or is too large, or bytes that do not match the hash
        the database registered for it.
        """
        folder = self.folder(run_id)
        for part in (folder.parent, folder):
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
            data = fh.read(MAX_DERIVED_FILE_BYTES + 1)
        if len(data) > MAX_DERIVED_FILE_BYTES:
            raise TraceError(f"{name} exceeds {MAX_DERIVED_FILE_BYTES} bytes")
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise TraceError(f"{name} does not match the SHA-256 registered when it was collected")
        return data

    def tool_calls(self, run_id: str, expected_sha256: str | None = None) -> int | None:
        """The tool calls the model asked for over the run (``summary.json``), or
        ``None`` when there is no summary or it cannot be trusted."""
        try:
            data = self.read(run_id, SUMMARY_FILE, expected_sha256)
            if data is None:
                return None
            summary = json.loads(data)
        except (TraceError, ValueError):
            return None
        if not isinstance(summary, Mapping) or summary.get("run_id") != run_id:
            return None
        by_name = summary.get("tool_calls_by_name")
        if not isinstance(by_name, Mapping):
            return None
        counts = [n for n in by_name.values() if isinstance(n, int) and not isinstance(n, bool)]
        if len(counts) != len(by_name) or any(n < 0 for n in counts):
            return None
        return sum(counts)

    def reasoning(self, run_id: str, expected_sha256: str | None = None) -> list[dict[str, Any]]:
        """The rows of ``reasoning.jsonl`` in ``seq`` order. Raises :class:`TraceError`
        when the file is missing or a line is not a JSON object."""
        data = self.read(run_id, REASONING_FILE, expected_sha256)
        if data is None:
            raise TraceError(f"no {REASONING_FILE} was derived for this run")
        rows: list[dict[str, Any]] = []
        for lineno, line in enumerate(data.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise TraceError(f"{REASONING_FILE} line {lineno} is not JSON") from exc
            if not isinstance(row, dict):
                raise TraceError(f"{REASONING_FILE} line {lineno} is not a JSON object")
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
