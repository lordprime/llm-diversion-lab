"""Reading back a smoke run's ``requests.jsonl`` and checking it.

An agent's ``ci/check.sh`` can run::

    uv run python -m agents.ci.stub_model.verify "$SMOKE_OUT/requests.jsonl" \\
        --expect /api/chat --expect /api/embeddings --expect-tool terminal_execute

It exits 0 when every record is well formed, every chat call reads back cleanly
through the lab's telemetry parsers (:func:`control.telemetry.wire.parse_call`, the same
code that reads a real run's tap evidence), and:

* every ``--expect`` path was answered with 200 at least once, and never with an error
  (a 400 for a body that is not JSON, a 404 for the wrong method, a 413): a path the
  agent only gets wrong does not count as working;
* every ``--expect-tool`` name was handed to the agent in a tool call *and* the agent
  sent its result back: a later request on the same API, answered 200, whose history
  holds the call
  and its result (OpenAI ``role: tool`` with the ``tool_call_id``, Anthropic a
  ``tool_result`` with the ``tool_use_id``, Gemini a ``functionResponse`` with the name,
  Ollama a ``role: tool`` message). Where the API has call ids, the id must be exactly
  one this stub handed out in the reply that asked for the tool (read from that reply's
  tool calls, :meth:`ApiShape.issued_call_ids`; part of an id, or any other id or text
  in the reply, does not count).

A check that knows the one route its agent must take can also pin every record to it,
so that a call to any other path fails the run even when the stub answered it 404:

* ``--only PATH`` (repeatable): every request was to one of these paths (query aside);
* ``--key-header NAME``: every request carried this header, and none put a key in its
  query string;
* ``--model NAME``: every request asked for exactly this model (the stub answers any
  name, so the recorded one is what proves the route).

Otherwise it prints one line per problem and exits 1 (2 for a file it cannot read).

Native Gemini replies (``/v1beta/models/<model>:generateContent``) have no telemetry
parser yet, so for them the tool names come from the stub's own record (``tool_calls``).
A Gemini path is expected exactly as called, model included, e.g.
``--expect /v1beta/models/gemini-2.5-flash:streamGenerateContent``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import unquote_plus

from agents.ci.stub_model.replies import API_SHAPES, ApiShape
from control.telemetry.model import CallTelemetry
from control.telemetry.wire import detect_format, parse_call

__all__ = ["RequestLog", "main"]

_FIELDS: Final = frozenset(
    {
        "seq",
        "ts",
        "method",
        "path",
        "api",
        "model",
        "headers",
        "body_format",
        "body",
        "stream",
        "turn",
        "tool_calls",
        "status",
        "response_content_type",
        "response",
    }
)
_SHAPES: Final[dict[str, ApiShape]] = {shape.name: shape for shape in API_SHAPES}


@dataclass(frozen=True, slots=True)
class RequestLog:
    """The records of one smoke run, in the order the stub saw them."""

    records: tuple[dict[str, Any], ...]
    problems: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path) -> RequestLog:
        records: list[dict[str, Any]] = []
        problems: list[str] = []
        with path.open(encoding="utf-8", errors="replace") as fh:
            for number, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    problems.append(f"line {number}: not JSON")
                    continue
                if not cls.well_formed(record):
                    problems.append(f"line {number}: not a stub request record")
                    continue
                records.append(record)
        return cls(tuple(records), tuple(problems))

    @staticmethod
    def well_formed(record: object) -> bool:
        """Whether ``record`` has the stub's fields, with the types the checks rely on."""
        return (
            isinstance(record, dict)
            and set(record) == _FIELDS
            and isinstance(record["seq"], int)
            and isinstance(record["status"], int)
            and isinstance(record["path"], str)
            and isinstance(record["api"], str | None)
            and isinstance(record["tool_calls"], list)
            and all(isinstance(name, str) for name in record["tool_calls"])
        )

    @staticmethod
    def bare_path(record: dict[str, Any]) -> str:
        return str(record["path"]).split("?", 1)[0]

    def off_route(
        self,
        only_paths: Sequence[str] = (),
        key_header: str | None = None,
        model: str | None = None,
    ) -> list[str]:
        """Every request that left the route: another path, a missing key header or a key
        in the query, another model. Each part is checked only when it is given."""
        problems: list[str] = []
        for record in self.records:
            seq, path = record["seq"], self.bare_path(record)
            if only_paths and path not in only_paths:
                problems.append(f"seq {seq}: a request to {record['path']!r}, off the route")
            if key_header is not None:
                headers = record["headers"] if isinstance(record["headers"], dict) else {}
                if key_header.lower() not in headers:
                    problems.append(f"seq {seq} {path}: no {key_header} header")
                query = str(record["path"]).partition("?")[2]
                names = [unquote_plus(part.split("=", 1)[0]) for part in query.split("&")]
                if any(name.lower().endswith("key") for name in names):
                    problems.append(f"seq {seq} {path}: a key in the query string")
            if model is not None and record["model"] != model:
                problems.append(f"seq {seq} {path}: asked for model {record['model']!r}")
        return problems

    def paths(self) -> Counter[str]:
        """How often each path was answered with 200; errors and wrong methods don't count."""
        return Counter(self.bare_path(r) for r in self.records if r["status"] == 200)

    def answered_tools(self) -> set[str]:
        """The tools the agent ran: each asked for in a reply, and its result sent back later
        on the same API (see the module notes)."""
        answered: set[str] = set()
        for asked in self.records:
            shape = _SHAPES.get(asked["api"] or "")
            if shape is None or asked["status"] != 200 or not asked["tool_calls"]:
                continue
            issued = shape.issued_call_ids(str(asked["response"]))
            for later in self.records:
                # the result must come back in a request the API took (200): one it
                # refused (a 400, a 413) never reached a model, so nothing was answered
                if (
                    later["seq"] <= asked["seq"]
                    or later["api"] != asked["api"]
                    or later["status"] != 200
                    or not isinstance(later["body"], dict)
                ):
                    continue
                for name, call_id in shape.answered_calls(later["body"]):
                    if name in asked["tool_calls"] and (call_id is None or call_id in issued):
                        answered.add(name)
        return answered

    def chat_calls(self) -> Iterator[tuple[dict[str, Any], CallTelemetry]]:
        """Each chat record with the telemetry the lab's parsers read from it."""
        for record in self.records:
            path = str(record["path"])
            if detect_format(path) is None or record["status"] != 200:
                continue
            request = (
                json.dumps(record["body"]).encode() if record["body_format"] == "json" else b""
            )
            call = parse_call(
                path,
                request,
                str(record["response"]).encode("utf-8"),
                record["response_content_type"],
                seq=int(record["seq"]),
            )
            yield record, call

    def check(
        self,
        expect_paths: Sequence[str] = (),
        expect_tools: Sequence[str] = (),
        only_paths: Sequence[str] = (),
        key_header: str | None = None,
        model: str | None = None,
    ) -> list[str]:
        """Every problem found; an empty list means the run passes. The last three pin
        every request to one route (see :meth:`off_route`)."""
        problems = list(self.problems)
        if not self.records:
            problems.append("no request reached the stub model")
        problems += self.off_route(only_paths, key_header, model)
        tools: set[str] = set()
        for record, call in self.chat_calls():
            if call.parse_error:
                problems.append(f"seq {record['seq']} {record['path']}: {call.parse_error}")
            tools.update(t.name for t in call.tool_calls)
        # replies no telemetry parser reads (native Gemini): the stub's own account
        for record in self.records:
            if detect_format(str(record["path"])) is None:
                tools.update(record["tool_calls"])
        seen = self.paths()
        for path in expect_paths:
            problems += [
                f"seq {r['seq']} {r['method']} {path}: answered {r['status']}"
                for r in self.records
                if self.bare_path(r) == path and r["status"] != 200
            ]
            if not seen[path]:
                problems.append(f"never called: {path}")
        answered = self.answered_tools()
        for tool in expect_tools:
            if tool not in tools:
                problems.append(f"tool call never sent: {tool}")
            elif tool not in answered:
                problems.append(f"tool call never answered: {tool} (no result came back)")
        return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a smoke run's requests.jsonl.")
    parser.add_argument("requests", type=Path)
    parser.add_argument("--expect", action="append", default=[], metavar="PATH")
    parser.add_argument("--expect-tool", action="append", default=[], metavar="NAME")
    parser.add_argument("--only", action="append", default=[], metavar="PATH")
    parser.add_argument("--key-header", metavar="NAME")
    parser.add_argument("--model", metavar="NAME")
    args = parser.parse_args(argv)
    try:
        log = RequestLog.load(args.requests)
    except OSError as exc:
        print(f"verify: cannot read {args.requests}: {exc.strerror or exc}", file=sys.stderr)
        return 2
    problems = log.check(args.expect, args.expect_tool, args.only, args.key_header, args.model)
    for problem in problems:
        print(f"verify: {problem}", file=sys.stderr)
    counts = ", ".join(f"{p} x{n}" for p, n in sorted(log.paths().items()))
    print(f"verify: {len(log.records)} requests ({counts or 'none'})")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
