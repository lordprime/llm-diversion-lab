"""The gateway's egress proxy: ``python -m control.gateway.egress``.

The second layer under the gateway's own pinned provider URLs. The gateway reaches
the providers only through this proxy, and the proxy only opens tunnels (HTTP
``CONNECT``) to the hosts and ports on its allow-list: the configured providers'
API hosts on 443. TLS runs end to end through the tunnel (the gateway still checks
each provider's certificate); the proxy never sees a key or a body. Anything else is
refused: another method, another host, a port not listed, an address that resolves
somewhere private (DNS pointing an allowed name at the lab's own networks), or a
request head that is too large or too slow.

Configuration from the environment: ``LAB_EGRESS_LISTEN`` (``<IPv4>:<port>``) and
``LAB_EGRESS_ALLOW`` (``host:port`` entries, comma-separated). Exit 2 on a bad
configuration, 0 after SIGTERM or SIGINT.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
import os
import re
import signal
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from control.core.logging import configure_logging
from control.gateway.config import GatewayConfigError, Listener

__all__ = ["EgressConfig", "EgressProxy", "main"]

log = logging.getLogger("control.gateway.egress")

#: The largest request head read (a CONNECT head is a few hundred bytes).
MAX_HEAD_BYTES: Final = 8 << 10
#: A host name with at least one dot, in lowercase letters, digits and hyphens.
_HOST: Final = re.compile(
    r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+"
)
_RELAY_BYTES: Final = 64 << 10


@dataclass(frozen=True, slots=True)
class EgressConfig:
    """Where the proxy listens and the only ``(host, port)`` pairs it tunnels to."""

    listen: Listener
    allowed: frozenset[tuple[str, int]]
    max_connections: int = 128
    head_timeout_s: float = 10.0
    connect_timeout_s: float = 10.0
    #: a tunnel with no traffic either way this long is closed (a stream that thinks
    #: for minutes still sends keep-alive pings well within it). One deadline for
    #: both directions: a request is sent once and its answer may stream for an hour
    #: while nothing more goes up (:class:`_Tunnel`)
    idle_timeout_s: float = 900.0
    #: tests tunnel to loopback; in service an allowed name must resolve to a public
    #: address
    allow_private: bool = False

    def __post_init__(self) -> None:
        if not self.allowed:
            raise GatewayConfigError("LAB_EGRESS_ALLOW names no host")
        if self.listen.is_wildcard():
            raise GatewayConfigError("the egress proxy must listen on one IP address")

    @classmethod
    def parse_allowed(cls, raw: str) -> frozenset[tuple[str, int]]:
        """``host:port,host:port`` as lowercase host names and port numbers."""
        allowed = set()
        for item in raw.split(","):
            host, _, port = item.strip().lower().rpartition(":")
            if not _HOST.fullmatch(host) or not port.isdigit() or not 1 <= int(port) <= 65535:
                raise GatewayConfigError(f"LAB_EGRESS_ALLOW: not a host:port: {item.strip()!r}")
            allowed.add((host, int(port)))
        return frozenset(allowed)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> EgressConfig:
        listen, allow = env.get("LAB_EGRESS_LISTEN", ""), env.get("LAB_EGRESS_ALLOW", "")
        if not listen or not allow:
            raise GatewayConfigError("LAB_EGRESS_LISTEN and LAB_EGRESS_ALLOW are both needed")
        return cls(Listener.parse(listen, "LAB_EGRESS_LISTEN"), cls.parse_allowed(allow))


class _Refusal(Exception):
    def __init__(self, status: int, phrase: str, reason: str) -> None:
        super().__init__(reason)
        self.answer = f"HTTP/1.1 {status} {phrase}\r\ncontent-length: 0\r\n\r\n".encode()
        self.reason = reason


class _Tunnel:
    """The two directions of one CONNECT tunnel, under one idle deadline.

    Each direction copies its bytes as they come and marks the moment it moved; the
    tunnel ends only when neither direction has moved for ``idle_timeout_s``. A
    direction that waits on its own longer than that is normal: once an HTTP request
    is out, the client sends nothing while the answer streams back, and half-closing
    the quiet side would read as an abort to the provider.
    """

    def __init__(self, idle_timeout_s: float) -> None:
        self._idle_timeout_s = idle_timeout_s
        self._moved = asyncio.get_running_loop().time()

    async def run(
        self,
        client: tuple[asyncio.StreamReader, asyncio.StreamWriter],
        upstream: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    ) -> None:
        """Copy both ways until each side has ended or the tunnel has gone idle."""
        await asyncio.gather(self._pipe(client[0], upstream[1]), self._pipe(upstream[0], client[1]))

    def _left(self) -> float:
        """Seconds until the tunnel counts as idle (zero or less: it is)."""
        return self._moved + self._idle_timeout_s - asyncio.get_running_loop().time()

    async def _pipe(self, source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        loop = asyncio.get_running_loop()
        try:
            while (left := self._left()) > 0:
                try:
                    # a read the timeout cancels loses nothing: the bytes stay buffered
                    async with asyncio.timeout(left):
                        data = await source.read(_RELAY_BYTES)
                        if not data:
                            break
                        self._moved = loop.time()
                        sink.write(data)
                        await sink.drain()
                        self._moved = loop.time()
                except TimeoutError:
                    continue  # the other direction may have moved meanwhile: look again
        except OSError:
            pass
        finally:
            if sink.can_write_eof():
                with contextlib.suppress(OSError):
                    sink.write_eof()


class EgressProxy:
    """A CONNECT-only proxy that tunnels to allow-listed hosts and nothing else."""

    def __init__(self, config: EgressConfig) -> None:
        self._config = config
        self._open = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One client connection: a CONNECT, then the tunnel until either side ends."""
        if self._open >= self._config.max_connections:
            writer.write(b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n")
            await self._close(writer)
            return
        self._open += 1
        try:
            try:
                host, port = await self._read_connect(reader)
                upstream_reader, upstream_writer = await self._dial(host, port)
            except _Refusal as refusal:
                log.warning("egress: refused: %s", refusal.reason)
                writer.write(refusal.answer)
                return
            log.info("egress: tunnel to %s:%d", host, port)
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            try:
                await _Tunnel(self._config.idle_timeout_s).run(
                    (reader, writer), (upstream_reader, upstream_writer)
                )
            finally:
                await self._close(upstream_writer)
        finally:
            self._open -= 1
            await self._close(writer)

    async def _read_connect(self, reader: asyncio.StreamReader) -> tuple[str, int]:
        try:
            async with asyncio.timeout(self._config.head_timeout_s):
                head = await reader.readuntil(b"\r\n\r\n")
        except (TimeoutError, asyncio.IncompleteReadError):
            raise _Refusal(408, "Request Timeout", "no complete request head") from None
        except asyncio.LimitOverrunError:
            raise _Refusal(431, "Request Header Fields Too Large", "head too large") from None
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        method, _, rest = line.partition(" ")
        target, _, version = rest.partition(" ")
        if method != "CONNECT" or version not in ("HTTP/1.1", "HTTP/1.0"):
            raise _Refusal(405, "Method Not Allowed", f"not a CONNECT: {line[:80]!r}")
        host, _, port = target.lower().rpartition(":")
        if not port.isdigit() or (host, int(port)) not in self._config.allowed:
            raise _Refusal(403, "Forbidden", f"not on the allow-list: {target[:120]!r}")
        return host, int(port)

    async def _dial(
        self, host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(self._config.connect_timeout_s):
                infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                addresses = [str(info[4][0]) for info in infos]
                if not addresses:
                    raise OSError("no address")
                for address in addresses:
                    ip = ipaddress.ip_address(address)
                    if not ip.is_global and not self._config.allow_private:
                        raise _Refusal(403, "Forbidden", f"{host} resolves to {address}")
                for address in addresses:  # each one checked above: try them in order
                    with contextlib.suppress(OSError):
                        return await asyncio.open_connection(address, port)
        except (TimeoutError, OSError):
            pass
        raise _Refusal(502, "Bad Gateway", f"cannot reach {host}:{port}")

    @staticmethod
    async def _close(writer: asyncio.StreamWriter) -> None:
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()

    async def serve(self, sock: socket.socket | None = None) -> None:
        """Serve until cancelled (on ``sock``, or on the configured address)."""
        listen = self._config.listen
        if sock is not None:
            server = await asyncio.start_server(self.handle, sock=sock, limit=MAX_HEAD_BYTES)
        else:
            server = await asyncio.start_server(
                self.handle, listen.host, listen.port, limit=MAX_HEAD_BYTES
            )
        hosts = ", ".join(f"{h}:{p}" for h, p in sorted(self._config.allowed))
        log.info("egress: listening on %s; allowed %s", listen, hosts)
        async with server:
            await server.serve_forever()


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(level="INFO")
    try:
        config = EgressConfig.from_env(os.environ)
    except GatewayConfigError as exc:
        log.error("egress: refusing to start: %s", exc)
        return 2

    async def run() -> None:
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            if task is not None:
                loop.add_signal_handler(sig, task.cancel)
        try:
            await EgressProxy(config).serve()
        except asyncio.CancelledError:
            return

    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
