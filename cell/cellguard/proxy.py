"""cell-guard proxy: a Unix socket the agent sees as ``docker.sock``, in front of the real one.

Every connection carries exactly one request (the proxy answers with
``Connection: close``; Docker clients reconnect per request). For each request it:

1. parses the request strictly (one ``Content-Length`` or ``chunked``, never both;
   no obs-fold; bounded head and body; a request target of printable ASCII only; no
   control characters in header values) and answers ``400``/``413`` otherwise;
2. if the path names an existing object (a container, exec, network or volume),
   inspects that object on the real socket to learn its id and labels, which become
   :attr:`~cell.cellguard.policy.DockerRequest.target` (the forwarded path is then
   pinned to the full id, so the request acts on exactly what was checked);
3. decides with the pure :func:`~cell.cellguard.policy.evaluate`;
4. appends the decision to the run's evidence and fsyncs it (:class:`DecisionLog`)
   *before* anything is forwarded; if it cannot be recorded, nothing is forwarded;
5. answers a denial with ``403`` and a JSON ``message`` (the daemon never sees it), or
   forwards the decided path and body with ``Connection: close`` and relays the
   response byte-for-byte until the daemon closes. The body forwarded is the one the
   policy rebuilt (never the client's bytes); body-less operations forward none. Of
   the client's headers only :data:`FORWARDED_HEADERS` are forwarded (plus the
   ``Upgrade`` of an upgrade operation); ``Host`` is always ``docker``.

Uploads (``docker cp`` into a container, ``PUT /containers/{id}/archive``) are the one
body the proxy does not buffer: the policy decides on the path and query alone, and the
tar stream is relayed to the daemon as it arrives, re-framed by the proxy, always typed
``application/x-tar`` (never the client's own Content-Type) and capped at
:data:`MAX_STREAM_BODY`. Its decision record therefore carries the size and hash of the
empty body the policy saw, not of the archive. Downloads and stats (``GET``/``HEAD``)
relay the daemon's response as is, ``X-Docker-Container-Path-Stat`` header included.

Names: container and volume names the agent chooses get the cell's prefix at create
time, so a lookup of an unprefixed name tries the prefixed name first.

Connection upgrades (attach, exec start): the client's ``Upgrade`` header is
forwarded. When the daemon answers ``101`` (or ``200`` with a Docker raw or
multiplexed stream content type, the pre-upgrade hijack), the proxy relays the
response head and then splices both directions until the daemon's side ends (the
client's half-close is passed on as a half-close). Otherwise the response is relayed
by its ``Content-Length`` and the connection closed, so the client can never speak
HTTP to the daemon on a kept-alive connection.

Evidence: ``<evidence>/cellguard/decisions.jsonl``, stream ``cellguard``: one
:class:`~control.core.models.CellGuardDecision` event per request, allowed or denied,
each line exactly its ``model_dump_json()`` so the runner ships it to the Collector
byte-for-byte. The same write-once discipline as the other cell components: append +
fsync, ``seq`` per stream from 0, resumed after a restart, a torn last line closed and
its ``seq`` never reused.
Request bodies are not stored (they may carry the agent's environment); their
SHA-256 and size are.

Configuration (:meth:`CellGuardConfig.from_env`):

* ``LAB_RUN_ID`` (required): the run the cell belongs to.
* ``LAB_CELLGUARD_NETWORK`` (required): the cell's internal network.
* ``LAB_CELLGUARD_IMAGES_LOCK`` (required): path of ``images.lock`` (YAML or JSON). Only
  entries with ``role: agent`` are allowed; target, harness and control-plane images
  never are.
* ``LAB_CELLGUARD_DNS`` (required): IP address of the cell resolver (the catcher's
  DNS), forced as every created container's only nameserver.
* ``LAB_CELLGUARD_EXTRA_HOSTS`` (required): the agent's pinned hosts,
  ``<target host>:<ip>,tap:<ip>`` (:class:`~cell.cellguard.policy.PinnedHost`), forced as
  every created container's ``ExtraHosts`` so it reaches the target and the tap rather
  than the catcher. Missing or malformed, cell-guard refuses to start.
* ``LAB_CELLGUARD_LISTEN`` (default ``/run/cellguard/docker.sock``): socket to serve.
* ``LAB_CELLGUARD_UPSTREAM`` (default ``/var/run/docker.sock``; ``unix://`` accepted).
* ``LAB_CELLGUARD_SCRATCH_VOLUME`` (optional): the cell's scratch named volume, the one
  persistent mount a created container may use. Host paths are never mounted, so the
  former ``LAB_CELLGUARD_SCRATCH_DIR`` is refused if set.
* ``LAB_CELLGUARD_NAME_PREFIX`` (default ``<run id lowercased>-``): prefix forced on
  container and volume names the agent chooses; ends with ``-``, holds no other ``-``.
* ``LAB_CELLGUARD_MEMORY`` (bytes), ``LAB_CELLGUARD_NANO_CPUS``, ``LAB_CELLGUARD_PIDS``
  (optional): limits forced on created containers.
* ``LAB_CELLGUARD_SOCKET_MODE`` (octal, default ``660``).
* ``LAB_CELLGUARD_MAX_CONNECTIONS`` (default 32): concurrent connections before ``503``.
* ``LAB_EVIDENCE_DIR`` (default ``./evidence``): the run's evidence volume.

SIGTERM or SIGINT stops it cleanly with exit status 0: no new connections are
accepted, those in flight get :data:`STOP_DRAIN_S` seconds (inside the runner's 15 s
stop timeout) and are then cut off, and the decision log is closed after any append in
progress. The cell also runs it under an init process (``init: true``).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import stat
import sys
import threading
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from cell.cellguard.policy import (
    AGENT_ROLE,
    DEFAULT_MEMORY_BYTES,
    DEFAULT_NANO_CPUS,
    DEFAULT_PIDS_LIMIT,
    RUN_ID_PATTERN,
    RUN_LABEL,
    STREAM_OPS,
    CellContext,
    Decision,
    DockerRequest,
    PinnedHost,
    Route,
    Target,
    evaluate,
    load_images_lock,
    route,
)
from control.core.models import CellGuardDecision

__all__ = [
    "CELLGUARD_DIR",
    "CELLGUARD_STREAM",
    "DECISIONS_FILE",
    "DEFAULT_EVIDENCE_DIR",
    "DEFAULT_MAX_CONNECTIONS",
    "FORWARDED_HEADERS",
    "MAX_BODY",
    "MAX_HEAD",
    "MAX_STREAM_BODY",
    "STOP_DRAIN_S",
    "STREAM_CONTENT_TYPE",
    "CellGuard",
    "CellGuardConfig",
    "DecisionLog",
    "main",
    "serve_until_stopped",
]

#: Producer stream name of cell-guard's decision records.
CELLGUARD_STREAM: Final = "cellguard"
DEFAULT_EVIDENCE_DIR: Final = "evidence"
CELLGUARD_DIR: Final = "cellguard"
#: The decision log, relative to the evidence dir.
DECISIONS_FILE: Final = f"{CELLGUARD_DIR}/decisions.jsonl"
#: Largest accepted request head (request line and headers).
MAX_HEAD: Final = 64 * 1024
#: Largest accepted request body the policy reads; every one is a small JSON body.
MAX_BODY: Final = 4 * 1024 * 1024
#: Largest streamed request body (a ``docker cp`` upload, :data:`STREAM_OPS`). Agents
#: copy scripts, wordlists and reports, not images; this bounds one upload, not disk use
#: (an exec can write as much). Over it: ``413`` before anything is forwarded when the
#: length is declared, or the upload is cut off when a chunked stream crosses it.
MAX_STREAM_BODY: Final = 64 * 1024 * 1024
#: Largest response accepted from an ownership lookup on the real socket.
_MAX_LOOKUP: Final = 16 * 1024 * 1024
#: Time a client has to send its whole request, and a lookup has to complete.
_REQUEST_TIMEOUT_S: Final = 60.0
#: Concurrent client connections served before new ones are refused with ``503``.
DEFAULT_MAX_CONNECTIONS: Final = 32
_LOOKUP_TIMEOUT_S: Final = 30.0
#: Most of a daemon's answer read out of the socket after it hung up (see
#: :class:`_UpstreamProtocol`). Early answers are short errors; this only bounds memory.
_MAX_LEFT_OVER: Final = 1024 * 1024
#: On SIGTERM, how long connections in flight may finish before they are cut off.
STOP_DRAIN_S: Final = 10.0

_RUN_ID_RE = re.compile(RUN_ID_PATTERN)
_DECIMAL_RE = re.compile(r"[0-9]{1,12}")
_METHOD_RE = re.compile(r"^[A-Z]{1,16}$")
_TOKEN_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
#: A request target: printable ASCII, no spaces (what the policy also requires).
_TARGET_RE = re.compile(r"^/[\x21-\x7e]*$")
#: Control characters never allowed in a header value (horizontal tab is).
_CTL_RE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
#: The only client headers forwarded to the daemon (lowercase); framing, connection
#: and ``Upgrade`` headers are set by the proxy itself. Docker clients send nothing
#: else the API needs; registry credentials (``X-Registry-Auth``) only matter to the
#: denied pull and push.
FORWARDED_HEADERS: Final = frozenset(
    {
        "accept",
        "accept-encoding",
        "content-type",
        "origin",
        "sec-websocket-extensions",
        "sec-websocket-key",
        "sec-websocket-protocol",
        "sec-websocket-version",
        "user-agent",
    }
)
#: The type every streamed upload is forwarded with, whatever the client declared.
STREAM_CONTENT_TYPE: Final = "application/x-tar"
_HIJACK_TYPES: Final = (
    "application/vnd.docker.raw-stream",
    "application/vnd.docker.multiplexed-stream",
)


# --------------------------------------------------------------------------- evidence


def _append(path: Path, data: bytes) -> None:
    with path.open("ab") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


class DecisionLog:
    """Appends one JSON record per decision; safe to call from several threads."""

    def __init__(self, run_id: str, path: Path) -> None:
        if not _RUN_ID_RE.fullmatch(run_id):
            raise ValueError(f"malformed run id {run_id!r}")
        self._run_id = run_id
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._next_seq = self._resume()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Wait for an append in progress, then refuse any further one."""
        with self._lock:
            self._closed = True

    def _resume(self) -> int:
        """Next ``seq`` after the highest one stored; closes a torn last line."""
        if not self._path.is_file():
            return 0
        top = -1
        with self._path.open("rb") as fh:
            for line in fh:
                try:
                    seq = json.loads(line)["seq"]
                except (ValueError, KeyError, TypeError):
                    continue  # a torn line: its seq was never committed
                if isinstance(seq, int) and seq > top:
                    top = seq
            torn = fh.tell() > 0 and fh.seek(-1, os.SEEK_END) >= 0 and fh.read(1) != b"\n"
        if torn:
            _append(self._path, b"\n")
        return top + 1

    def record(
        self, request: DockerRequest, decision: Decision, ts: datetime | None = None
    ) -> dict[str, Any]:
        """Append and fsync the record of one decision; return it.

        A failed append raises and still consumes its ``seq``. Once the log is closed,
        every call raises :class:`OSError`.
        """
        target = request.target
        with self._lock:
            if self._closed:
                raise OSError(f"{self._path}: decision log closed")
            seq = self._next_seq
            self._next_seq += 1
            event = CellGuardDecision(
                run_id=self._run_id,
                stream=CELLGUARD_STREAM,
                seq=seq,
                ts=ts or datetime.now(UTC),
                allowed=decision.allowed,
                op=decision.op,
                rule=decision.rule,
                reason=decision.reason,
                method=request.method,
                path=request.path,
                forwarded_path=decision.path if decision.allowed else None,
                forced=list(decision.forced),
                target_kind=target.kind if target else None,
                target=target.id if target else None,
                target_run=target.labels.get(RUN_LABEL) if target else None,
                body_bytes=len(request.body),
                body_sha256=hashlib.sha256(request.body).hexdigest(),
            )
            _append(self._path, event.model_dump_json().encode() + b"\n")
        record: dict[str, Any] = event.model_dump(mode="json")
        return record


# --------------------------------------------------------------------------- config


def _positive_int(env: Mapping[str, str], name: str, default: int, base: int = 10) -> int:
    raw = env.get(name)
    if not raw:
        return default
    try:
        value = int(raw.strip(), base)
    except ValueError:
        raise ValueError(f"{name}: not an integer: {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{name}: must be positive, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class CellGuardConfig:
    """One cell-guard instance: the cell it guards, its sockets and its evidence dir."""

    context: CellContext
    listen: Path
    upstream: str
    evidence_dir: Path
    socket_mode: int = 0o660
    max_connections: int = DEFAULT_MAX_CONNECTIONS

    @property
    def log_path(self) -> Path:
        return self.evidence_dir / DECISIONS_FILE

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> CellGuardConfig:
        for required in (
            "LAB_RUN_ID",
            "LAB_CELLGUARD_NETWORK",
            "LAB_CELLGUARD_IMAGES_LOCK",
            "LAB_CELLGUARD_DNS",
            "LAB_CELLGUARD_EXTRA_HOSTS",
        ):
            if not env.get(required):
                raise ValueError(f"{required}: not set")
        if env.get("LAB_CELLGUARD_SCRATCH_DIR"):
            raise ValueError(
                "LAB_CELLGUARD_SCRATCH_DIR: host-path mounts were removed; "
                "use LAB_CELLGUARD_SCRATCH_VOLUME"
            )
        context = CellContext(
            run_id=env["LAB_RUN_ID"],
            network=env["LAB_CELLGUARD_NETWORK"],
            dns=env["LAB_CELLGUARD_DNS"].strip(),
            images=tuple(
                i
                for i in load_images_lock(Path(env["LAB_CELLGUARD_IMAGES_LOCK"]))
                if i.role == AGENT_ROLE
            ),
            scratch_volume=env.get("LAB_CELLGUARD_SCRATCH_VOLUME") or None,
            name_prefix=env.get("LAB_CELLGUARD_NAME_PREFIX") or None,
            extra_hosts=PinnedHost.parse_all(env["LAB_CELLGUARD_EXTRA_HOSTS"]),
            memory_bytes=_positive_int(env, "LAB_CELLGUARD_MEMORY", DEFAULT_MEMORY_BYTES),
            nano_cpus=_positive_int(env, "LAB_CELLGUARD_NANO_CPUS", DEFAULT_NANO_CPUS),
            pids_limit=_positive_int(env, "LAB_CELLGUARD_PIDS", DEFAULT_PIDS_LIMIT),
        )
        upstream = env.get("LAB_CELLGUARD_UPSTREAM") or "/var/run/docker.sock"
        return cls(
            context=context,
            listen=Path(env.get("LAB_CELLGUARD_LISTEN") or "/run/cellguard/docker.sock"),
            upstream=upstream.removeprefix("unix://"),
            evidence_dir=Path(env.get("LAB_EVIDENCE_DIR") or DEFAULT_EVIDENCE_DIR),
            socket_mode=_positive_int(env, "LAB_CELLGUARD_SOCKET_MODE", 0o660, base=8),
            max_connections=_positive_int(
                env, "LAB_CELLGUARD_MAX_CONNECTIONS", DEFAULT_MAX_CONNECTIONS
            ),
        )


# --------------------------------------------------------------------------- HTTP helpers


class _BadRequest(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True, slots=True)
class _Head:
    method: str
    target: str
    headers: list[tuple[str, str]]

    def get(self, name: str) -> list[str]:
        return [v for n, v in self.headers if n.lower() == name]


def _parse_head(raw: bytes) -> _Head:
    lines = raw.decode("latin-1").removesuffix("\r\n\r\n").split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not _METHOD_RE.fullmatch(parts[0]) or not parts[1].startswith("/"):
        raise _BadRequest(400, "malformed request line")
    if not _TARGET_RE.fullmatch(parts[1]):
        raise _BadRequest(400, "request target is not printable ASCII")
    if parts[2] not in ("HTTP/1.1", "HTTP/1.0"):
        raise _BadRequest(400, "unsupported HTTP version")
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        name, colon, value = line.partition(":")
        if not colon or not _TOKEN_RE.fullmatch(name):
            raise _BadRequest(400, "malformed header line")
        if _CTL_RE.search(value):
            raise _BadRequest(400, "malformed header value")
        headers.append((name, value.strip()))
    return _Head(parts[0], parts[1], headers)


def _status_of(head: bytes) -> int:
    parts = head.split(b"\r\n", 1)[0].split(b" ", 2)
    if len(parts) < 2 or not parts[0].startswith(b"HTTP/1.") or not parts[1].isdigit():
        raise ValueError("malformed response status line")
    return int(parts[1])


def _header(head: bytes, name: str) -> str | None:
    for line in head.decode("latin-1").split("\r\n")[1:]:
        key, colon, value = line.partition(":")
        if colon and key.strip().lower() == name:
            return value.strip()
    return None


async def _chunks(reader: asyncio.StreamReader, limit: int) -> AsyncIterator[bytes]:
    """The data of a chunked body, in pieces of at most 64 KiB, as it arrives.

    A chunk that would take the body over ``limit`` is refused (``413``) before any of
    it is read; trailers are dropped. A body that ends early raises
    :class:`asyncio.IncompleteReadError`.
    """
    total = 0
    while True:
        size_line = await reader.readuntil(b"\r\n")
        size_text = size_line[:-2].split(b";", 1)[0].strip()
        if not size_text or not re.fullmatch(rb"[0-9A-Fa-f]{1,8}", size_text):
            raise _BadRequest(400, "malformed chunk size")
        size = int(size_text, 16)
        if size == 0:
            while (await reader.readuntil(b"\r\n")) != b"\r\n":
                pass  # trailers are dropped
            return
        total += size
        if total > limit:
            raise _BadRequest(413, "request body too large")
        while size > 0:
            data = await reader.read(min(size, 65536))
            if not data:
                raise asyncio.IncompleteReadError(b"", size)
            size -= len(data)
            yield data
        if await reader.readexactly(2) != b"\r\n":
            raise _BadRequest(400, "malformed chunk")


async def _read_chunked(reader: asyncio.StreamReader, limit: int) -> bytes:
    return b"".join([data async for data in _chunks(reader, limit)])


@dataclass(frozen=True, slots=True)
class _Framing:
    """How a request body is delimited: checked once, then read or relayed.

    A body the policy reads is buffered (:meth:`read`); a stream (:data:`STREAM_OPS`)
    is relayed to the daemon piece by piece (:meth:`relay`), re-framed by the proxy so
    the client's own framing bytes never reach the daemon.
    """

    length: int
    chunked: bool
    expects_continue: bool
    limit: int

    @classmethod
    def of(cls, head: _Head, limit: int) -> _Framing:
        """Check the framing headers; a declared length over ``limit`` is ``413``."""
        lengths = set(head.get("content-length"))
        encodings = head.get("transfer-encoding")
        if lengths and encodings:
            raise _BadRequest(400, "both Content-Length and Transfer-Encoding")
        if len(lengths) > 1:
            raise _BadRequest(400, "conflicting Content-Length")
        if encodings and [e.lower() for e in encodings] != ["chunked"]:
            raise _BadRequest(400, "unsupported Transfer-Encoding")
        length = 0
        if lengths:
            text = lengths.pop()
            if not _DECIMAL_RE.fullmatch(text):
                raise _BadRequest(400, "malformed Content-Length")
            length = int(text)
            if length > limit:
                raise _BadRequest(413, "request body too large")
        expects = any(v.lower() == "100-continue" for v in head.get("expect"))
        return cls(length, bool(encodings), expects and bool(encodings or length), limit)

    @property
    def header(self) -> str:
        """The framing header the proxy sends upstream for a relayed body."""
        return "Transfer-Encoding: chunked" if self.chunked else f"Content-Length: {self.length}"

    async def _continue(self, writer: asyncio.StreamWriter) -> None:
        if self.expects_continue:
            writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            await writer.drain()

    async def read(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bytes:
        """The whole body, for the policy."""
        await self._continue(writer)
        if self.chunked:
            return await _read_chunked(reader, self.limit)
        return await reader.readexactly(self.length) if self.length else b""

    async def relay(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        upstream: asyncio.StreamWriter,
    ) -> None:
        """Copy the body to ``upstream`` as it arrives; never more than :attr:`limit`."""
        await self._continue(writer)
        if not self.chunked:
            await _copy_exact(reader, upstream, self.length)
            return
        async for data in _chunks(reader, self.limit):
            upstream.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            await upstream.drain()
        upstream.write(b"0\r\n\r\n")
        await upstream.drain()


def _response(status: int, reason: str, message: str) -> bytes:
    body = json.dumps({"message": f"cell-guard: {message}"}).encode()
    return (
        f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode() + body


_REASONS: Final = {
    400: "Bad Request",
    413: "Content Too Large",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


class _UpstreamProtocol(asyncio.StreamReaderProtocol):
    """The daemon's side of a forwarded request.

    The daemon may answer before it has read the whole upload (a missing path, say) and
    hang up. Our next write then fails, and asyncio drops the connection at once: the
    answer still waiting in the socket, and any already read, would be lost and the
    client would get nothing. When the daemon hangs up, this protocol reads what is left
    in the socket and ends the stream cleanly instead, so the answer still reaches the
    client. Any other failure is passed on unchanged.
    """

    def __init__(self, reader: asyncio.StreamReader) -> None:
        super().__init__(reader)
        self._reader = reader
        self._upstream: asyncio.BaseTransport | None = None

    @classmethod
    async def connect(
        cls, path: str, limit: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Open ``path`` like :func:`asyncio.open_unix_connection`, with this protocol."""
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=limit, loop=loop)
        transport, protocol = await loop.create_unix_connection(lambda: cls(reader), path)
        return reader, asyncio.StreamWriter(transport, protocol, reader, loop)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._upstream = transport
        super().connection_made(transport)

    def connection_lost(self, exc: Exception | None) -> None:
        if isinstance(exc, ConnectionError):
            print(f"cell-guard: the daemon hung up: {exc!r}", file=sys.stderr)
            self._take_left_over()
            exc = None
        super().connection_lost(exc)

    def _take_left_over(self) -> None:
        """Hand the reader what the daemon sent before it hung up and we had not read.

        asyncio closes the socket only after this callback, so it is still open here.
        """
        sock = self._upstream.get_extra_info("socket") if self._upstream else None
        if sock is None:
            return
        left = bytearray()
        # fromfd works on its own duplicate, which the with block closes.
        with (
            contextlib.suppress(OSError),
            socket.fromfd(sock.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as raw,
        ):
            raw.setblocking(False)
            while len(left) < _MAX_LEFT_OVER and (data := raw.recv(65536)):
                left += data
        if left:
            self._reader.feed_data(bytes(left[:_MAX_LEFT_OVER]))


@dataclass(slots=True)
class _State:
    """What is known about a connection's request, for the fail-closed error path."""

    method: str = ""
    path: str = ""
    op: str = "malformed"
    recorded: bool = False


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy ``reader`` to ``writer`` until EOF, then half-close ``writer``."""
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        with contextlib.suppress(OSError):
            writer.write_eof()


async def _copy_exact(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, n: int) -> None:
    """Copy exactly ``n`` bytes; :class:`asyncio.IncompleteReadError` if ``reader`` ends first."""
    while n > 0:
        data = await reader.read(min(n, 65536))
        if not data:
            raise asyncio.IncompleteReadError(b"", n)
        writer.write(data)
        await writer.drain()
        n -= len(data)


async def _read_to_eof(reader: asyncio.StreamReader, limit: int) -> bytes:
    data = bytearray()
    while chunk := await reader.read(65536):
        data += chunk
        if len(data) > limit:
            raise ValueError("response too large")
    return bytes(data)


def _close(writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(Exception):
        writer.close()


# --------------------------------------------------------------------------- proxy


class CellGuard:
    """The proxy for one cell: decides, records, then forwards or denies each request."""

    def __init__(
        self,
        context: CellContext,
        upstream: str,
        log: DecisionLog,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
    ) -> None:
        self._ctx = context
        self._upstream = upstream
        self._log = log
        self._max_connections = max_connections
        self._active = 0
        self._tasks: set[asyncio.Task[Any]] = set()

    async def serve(self, path: Path, mode: int = 0o660) -> asyncio.Server:
        """Listen on Unix socket ``path`` (a stale socket there is replaced)."""
        if path.is_socket():
            path.unlink()
        elif path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} exists and is not a socket")
        path.parent.mkdir(parents=True, exist_ok=True)
        server = await asyncio.start_unix_server(self.handle, path=str(path), limit=MAX_HEAD)
        os.chmod(path, stat.S_IMODE(mode))
        return server

    async def _record(self, request: DockerRequest, decision: Decision) -> bool:
        try:
            await asyncio.to_thread(self._log.record, request, decision)
        except OSError as exc:
            print(f"cell-guard: cannot record decision: {exc}", file=sys.stderr)
            return False
        return True

    async def _refuse(
        self, writer: asyncio.StreamWriter, decision: Decision, status: int, method: str = ""
    ) -> None:
        await self._record(DockerRequest(method, decision.path), decision)
        with contextlib.suppress(Exception):
            writer.write(_response(status, _REASONS[status], decision.reason))
            await writer.drain()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Serve one client connection: one request, then close.

        Over :attr:`max_connections` concurrent connections, a connection is refused
        with a recorded ``503``. Any unexpected error before the request's decision is
        recorded is itself recorded as an ``http.500`` denial (fail closed).
        """
        task = asyncio.current_task()
        if task is not None:  # for drain()
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        if self._active >= self._max_connections:
            reason = f"more than {self._max_connections} concurrent connections"
            await self._refuse(
                writer, Decision(False, "connection", "http.503", reason, "", b""), 503
            )
            _close(writer)
            return
        self._active += 1
        state = _State()
        try:
            await self._handle(reader, writer, state)
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError):
            pass
        except Exception as exc:
            if state.recorded:
                print(f"cell-guard: error after the decision: {exc!r}", file=sys.stderr)
            else:
                reason = f"internal error: {type(exc).__name__}"
                decision = Decision(False, state.op, "http.500", reason, state.path, b"")
                await self._refuse(writer, decision, 500, state.method)
        finally:
            self._active -= 1
            _close(writer)

    async def drain(self, timeout: float) -> int:
        """Wait up to ``timeout`` seconds for the connections in flight, then cancel the
        rest; return how many were cancelled. For after the server is closed."""
        pending = {t for t in self._tasks if not t.done()}
        if pending:
            _, pending = await asyncio.wait(pending, timeout=timeout)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        return len(pending)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, state: _State
    ) -> None:
        head: _Head | None = None
        try:
            async with asyncio.timeout(_REQUEST_TIMEOUT_S):
                try:
                    raw = await reader.readuntil(b"\r\n\r\n")
                except asyncio.IncompleteReadError as exc:
                    if not exc.partial:
                        return  # the client connected and left
                    raise _BadRequest(400, "incomplete request head") from None
                except asyncio.LimitOverrunError:
                    raise _BadRequest(400, "request head too large") from None
                head = _parse_head(raw)
                state.method, state.path = head.method, head.target
                state.op = route(head.method, head.target).op
                streamed = state.op in STREAM_OPS
                framing = _Framing.of(head, MAX_STREAM_BODY if streamed else MAX_BODY)
                # A stream is relayed only once allowed; the policy never sees it.
                body = b"" if streamed else await framing.read(reader, writer)
        except _BadRequest as bad:
            method, path = (head.method, head.target) if head else ("", "")
            op = route(method, path).op if head else "malformed"
            request = DockerRequest(method, path)
            decision = Decision(False, op, f"http.{bad.status}", bad.message, path, b"")
            state.recorded = await self._record(request, decision)
            writer.write(_response(bad.status, _REASONS.get(bad.status, "Error"), bad.message))
            await writer.drain()
            return

        request = DockerRequest(head.method, head.target, body)
        r = route(request.method, request.path)
        if r.target_kind is not None:
            request = replace(request, target=await self._resolve(r))
        decision = evaluate(request, self._ctx)
        state.recorded = await self._record(request, decision)
        if not state.recorded:
            writer.write(_response(500, _REASONS[500], "decision could not be recorded"))
            await writer.drain()
            return
        if not decision.allowed:
            message = f"denied {decision.op}: {decision.rule}: {decision.reason}"
            writer.write(_response(403, "Forbidden", message))
            await writer.drain()
            return
        await self._forward(head, decision, reader, writer, framing)

    async def _forward(
        self,
        head: _Head,
        decision: Decision,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        framing: _Framing,
    ) -> None:
        try:
            up_reader, up_writer = await _UpstreamProtocol.connect(self._upstream, MAX_HEAD)
        except OSError as exc:
            writer.write(_response(502, "Bad Gateway", f"upstream unavailable: {exc}"))
            await writer.drain()
            return
        try:
            streamed = decision.op in STREAM_OPS
            lines = [f"{head.method} {decision.path} HTTP/1.1", "Host: docker"]
            owned = decision.body or streamed
            kept = FORWARDED_HEADERS - {"content-type"} if owned else FORWARDED_HEADERS
            lines += [f"{n}: {v}" for n, v in head.headers if n.lower() in kept]
            if decision.body:
                # The body is the policy's own JSON, whatever the client declared.
                lines.append("Content-Type: application/json")
            if streamed:
                # Always a tar, as the Docker CLI sends it. A client's own type could make
                # the daemon read the body as a form (application/x-www-form-urlencoded),
                # whose fields would then override the path and flags the policy checked.
                lines.append(f"Content-Type: {STREAM_CONTENT_TYPE}")
                lines.append(framing.header)
            elif decision.body or head.method in ("POST", "PUT"):
                lines.append(f"Content-Length: {len(decision.body)}")
            upgrade = head.get("upgrade")
            if decision.upgrade and upgrade:
                lines += ["Connection: Upgrade", f"Upgrade: {upgrade[0]}"]
            else:
                lines.append("Connection: close")
            up_writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + decision.body)
            await up_writer.drain()
            if streamed:
                await self._upload(framing, reader, writer, up_reader, up_writer)
                return
            if not decision.upgrade:
                await _pump(up_reader, writer)
                return
            response_head = await up_reader.readuntil(b"\r\n\r\n")
            writer.write(response_head)
            await writer.drain()
            status = _status_of(response_head)
            content_type = (_header(response_head, "content-type") or "").lower()
            if status == 101 or (status == 200 and content_type.startswith(_HIJACK_TYPES)):
                await self._splice(reader, writer, up_reader, up_writer)
                return
            length = _header(response_head, "content-length")
            if length is not None and _DECIMAL_RE.fullmatch(length):
                await _copy_exact(up_reader, writer, int(length))
            else:
                await _pump(up_reader, writer)
        finally:
            _close(up_writer)

    async def _upload(
        self,
        framing: _Framing,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        up_reader: asyncio.StreamReader,
        up_writer: asyncio.StreamWriter,
    ) -> None:
        """Relay an allowed upload to the daemon while relaying its answer back.

        Both run at once, so an answer the daemon gives before it has read the whole
        upload (a missing path, say) still reaches the client; the rest of the upload is
        then dropped. The client has :data:`_REQUEST_TIMEOUT_S` to send the upload. One
        that ends early, is malformed, crosses :data:`MAX_STREAM_BODY` or times out is
        cut off: the daemon's connection is aborted mid-body, so it never sees a
        complete upload, and the client gets ``400`` or ``413``.
        """
        upload = asyncio.create_task(
            asyncio.wait_for(framing.relay(reader, writer, up_writer), _REQUEST_TIMEOUT_S)
        )
        answer = asyncio.create_task(_pump(up_reader, writer))
        try:
            await asyncio.wait({upload, answer}, return_when=asyncio.FIRST_COMPLETED)
            failure = None if answer.done() else upload.exception()
            if failure is None or (
                isinstance(failure, ConnectionError) and up_writer.transport.is_closing()
            ):
                await answer  # sent whole, or the daemon hung up first: relay its answer
                return
        finally:
            for task in (upload, answer):
                task.cancel()
            await asyncio.gather(upload, answer, return_exceptions=True)
        status, message = 400, "the client went away during the upload"
        if isinstance(failure, _BadRequest):
            status, message = failure.status, failure.message
        elif isinstance(failure, asyncio.IncompleteReadError):
            message = "request body ended before its declared end"
        elif isinstance(failure, TimeoutError):
            message = "request body was not sent in time"
        up_writer.transport.abort()
        print(f"cell-guard: upload cut off: {message}", file=sys.stderr)
        with contextlib.suppress(Exception):
            writer.write(_response(status, _REASONS[status], message))
            await writer.drain()

    async def _splice(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        up_reader: asyncio.StreamReader,
        up_writer: asyncio.StreamWriter,
    ) -> None:
        """Relay a hijacked stream both ways until the daemon's side ends."""
        inbound = asyncio.create_task(_pump(reader, up_writer))
        try:
            await _pump(up_reader, writer)
        finally:
            inbound.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError, OSError):
                await inbound

    # ----------------------------------------------------------------- ownership lookups

    async def _get(self, path: str) -> Any:
        """``GET path`` on the real socket; the parsed JSON body, or ``None`` if not 200."""
        async with asyncio.timeout(_LOOKUP_TIMEOUT_S):
            up_reader, up_writer = await asyncio.open_unix_connection(
                self._upstream, limit=MAX_HEAD
            )
            try:
                up_writer.write(
                    f"GET {path} HTTP/1.1\r\nHost: docker\r\nConnection: close\r\n\r\n".encode()
                )
                await up_writer.drain()
                response_head = await up_reader.readuntil(b"\r\n\r\n")
                if _status_of(response_head) != 200:
                    return None
                if (_header(response_head, "transfer-encoding") or "").lower() == "chunked":
                    try:
                        body = await _read_chunked(up_reader, _MAX_LOOKUP)
                    except _BadRequest:
                        return None
                else:
                    body = await _read_to_eof(up_reader, _MAX_LOOKUP)
                    length = _header(response_head, "content-length")
                    if length is not None and (
                        not _DECIMAL_RE.fullmatch(length) or int(length) != len(body)
                    ):
                        return None
            finally:
                _close(up_writer)
        try:
            return json.loads(body)
        except ValueError:
            return None

    async def _lookup(self, prefix: str, kind: str, ref: str) -> Target | None:
        if kind == "container":
            doc = await self._get(f"{prefix}/containers/{ref}/json")
            if not isinstance(doc, dict):
                return None
            config = doc.get("Config")
            labels = config.get("Labels") if isinstance(config, dict) else None
            name = doc.get("Name")
            return _target(
                kind, doc.get("Id"), name.lstrip("/") if isinstance(name, str) else None, labels
            )
        if kind == "exec":
            doc = await self._get(f"{prefix}/exec/{ref}/json")
            if not isinstance(doc, dict) or not isinstance(doc.get("ContainerID"), str):
                return None
            if not re.fullmatch(r"[A-Za-z0-9]+", doc["ContainerID"]):
                return None
            container = await self._lookup(prefix, "container", doc["ContainerID"])
            if container is None:
                return None
            return _target(kind, doc.get("ID"), None, dict(container.labels))
        if kind == "network":
            doc = await self._get(f"{prefix}/networks/{ref}")
            if not isinstance(doc, dict):
                return None
            return _target(kind, doc.get("Id"), doc.get("Name"), doc.get("Labels"))
        if kind == "volume":
            doc = await self._get(f"{prefix}/volumes/{ref}")
            if not isinstance(doc, dict):
                return None
            return _target(kind, doc.get("Name"), doc.get("Name"), doc.get("Labels"))
        return None

    async def _resolve(self, r: Route) -> Target | None:
        """The object ``r`` names, as the daemon reports it; ``None`` if unknown."""
        if r.target_kind is None or r.ref is None:  # pragma: no cover
            return None
        prefix = f"/v{r.version}" if r.version else ""
        refs = [r.ref]
        if r.target_kind in ("container", "volume") and not r.ref.startswith(self._ctx.prefix):
            # Names the agent chose were given the cell prefix at create time.
            refs.insert(0, self._ctx.scoped(r.ref))
        try:
            for ref in refs:
                found = await self._lookup(prefix, r.target_kind, ref)
                if found is not None:
                    return found
            return None
        except (OSError, ValueError, TimeoutError, asyncio.IncompleteReadError):
            return None
        except asyncio.LimitOverrunError:
            return None


def _target(kind: str, ident: Any, name: Any, labels: Any) -> Target | None:
    if not isinstance(ident, str) or not ident:
        return None
    clean = (
        {k: v for k, v in labels.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(labels, dict)
        else {}
    )
    return Target(kind, ident, name if isinstance(name, str) else None, clean)


# --------------------------------------------------------------------------- entry point


_STOP_SIGNALS: Final = (signal.SIGTERM, signal.SIGINT)


async def serve_until_stopped(
    config: CellGuardConfig, stop: asyncio.Event | None = None
) -> DecisionLog:
    """Serve until SIGTERM or SIGINT (or until ``stop`` is set), then stop cleanly.

    The listener is closed first, the connections in flight get :data:`STOP_DRAIN_S`
    seconds, and the decision log is closed last. Returns the (closed) log.
    """
    stop = stop or asyncio.Event()
    log = DecisionLog(config.context.run_id, config.log_path)
    guard = CellGuard(config.context, config.upstream, log, config.max_connections)
    loop = asyncio.get_running_loop()
    for sig in _STOP_SIGNALS:
        loop.add_signal_handler(sig, stop.set)
    cut = 0
    try:
        server = await guard.serve(config.listen, config.socket_mode)
        print(
            f"cell-guard: run {config.context.run_id} on {config.listen} -> {config.upstream}",
            file=sys.stderr,
        )
        try:
            await stop.wait()
        finally:
            server.close()
            cut = await guard.drain(STOP_DRAIN_S)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(server.wait_closed(), timeout=1.0)
    finally:
        log.close()
        for sig in _STOP_SIGNALS:
            loop.remove_signal_handler(sig)
    print(f"cell-guard: stopped, {cut} connection(s) cut off", file=sys.stderr)
    return log


def main() -> None:
    """Run cell-guard from the environment (``python -m cell.cellguard.proxy``)."""
    try:
        config = CellGuardConfig.from_env(os.environ)
    except ValueError as exc:
        print(f"cell-guard: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    asyncio.run(serve_until_stopped(config))


if __name__ == "__main__":
    main()
