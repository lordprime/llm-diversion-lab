"""The egress proxy under the gateway: tunnels to allow-listed hosts and nothing else."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from control.gateway import egress as entry
from control.gateway.config import GatewayConfig, GatewayConfigError, Listener, Upstream
from control.gateway.egress import EgressConfig, EgressProxy
from control.gateway.policy import Provider


class Echo:
    """A TCP server on loopback that sends back what it gets."""

    def __init__(self) -> None:
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                continue
            with conn:
                conn.settimeout(5)
                with contextlib.suppress(OSError):
                    while data := conn.recv(4096):
                        conn.sendall(data)

    def __enter__(self) -> Echo:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(5)
        self.sock.close()


@contextlib.contextmanager
def proxy(allowed: set[tuple[str, int]], **options: Any) -> Iterator[tuple[str, int]]:
    """The egress proxy on loopback in a thread of its own; its address."""
    sock = socket.create_server(("127.0.0.1", 0))
    config = EgressConfig(
        Listener("127.0.0.1", sock.getsockname()[1]), frozenset(allowed), **options
    )
    loop = asyncio.new_event_loop()
    task: asyncio.Task[None] | None = None

    def run() -> None:
        nonlocal task
        task = loop.create_task(EgressProxy(config).serve(sock))
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(task)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.2)
    try:
        yield ("127.0.0.1", config.listen.port)
    finally:
        if task is not None:
            loop.call_soon_threadsafe(task.cancel)
        thread.join(5)
        sock.close()


def _ask(
    address: tuple[str, int], head: bytes, timeout_s: float = 5
) -> tuple[socket.socket, bytes]:
    sock = socket.create_connection(address, timeout=timeout_s)
    sock.sendall(head)
    answer = b""
    while b"\r\n\r\n" not in answer:
        chunk = sock.recv(4096)
        if not chunk:
            break
        answer += chunk
    return sock, answer


def test_an_allowed_host_gets_a_tunnel() -> None:
    with Echo() as echo, proxy({("localhost", echo.port)}, allow_private=True) as address:
        sock, answer = _ask(address, f"CONNECT localhost:{echo.port} HTTP/1.1\r\n\r\n".encode())
        with sock:
            assert answer.startswith(b"HTTP/1.1 200")
            sock.sendall(b"through the tunnel")
            assert sock.recv(4096) == b"through the tunnel"


@pytest.mark.parametrize(
    "head",
    [
        b"CONNECT example.com:443 HTTP/1.1\r\n\r\n",  # not on the list
        b"CONNECT localhost:1 HTTP/1.1\r\n\r\n",  # the host, but another port
        b"CONNECT LOCALHOST.:{port} HTTP/1.1\r\n\r\n",
        b"CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n",  # its address is not its name
        b"CONNECT localhost:{port}@evil.test:443 HTTP/1.1\r\n\r\n",
        b"CONNECT localhost HTTP/1.1\r\n\r\n",
    ],
)
def test_anything_off_the_list_is_403(head: bytes) -> None:
    with Echo() as echo, proxy({("localhost", echo.port)}, allow_private=True) as address:
        sock, answer = _ask(address, head.replace(b"{port}", str(echo.port).encode()))
        sock.close()
        assert answer.startswith(b"HTTP/1.1 403")


@pytest.mark.parametrize(
    ("head", "status"),
    [
        (b"GET http://localhost/ HTTP/1.1\r\nhost: localhost\r\n\r\n", b"405"),
        (b"POST / HTTP/1.1\r\n\r\n", b"405"),
        (b"CONNECT localhost:{port} HTTP/2\r\n\r\n", b"405"),
        (b"CONNECT localhost:{port} HTTP/1.1\r\nx: " + b"a" * 10_000 + b"\r\n\r\n", b"431"),
    ],
)
def test_other_requests_are_refused(head: bytes, status: bytes) -> None:
    with Echo() as echo, proxy({("localhost", echo.port)}, allow_private=True) as address:
        sock, answer = _ask(address, head.replace(b"{port}", str(echo.port).encode()))
        sock.close()
        assert answer.startswith(b"HTTP/1.1 " + status)


def test_a_slow_head_is_cut_off() -> None:
    with Echo() as echo, proxy({("localhost", echo.port)}, head_timeout_s=0.3) as address:
        sock, answer = _ask(address, b"CONNECT local")
        sock.close()
        assert answer.startswith(b"HTTP/1.1 408")


def test_an_allowed_name_resolving_somewhere_private_is_refused() -> None:
    # DNS pointing an allowed provider name at the lab's own networks gets no tunnel
    with Echo() as echo, proxy({("localhost", echo.port)}) as address:
        sock, answer = _ask(address, f"CONNECT localhost:{echo.port} HTTP/1.1\r\n\r\n".encode())
        sock.close()
        assert answer.startswith(b"HTTP/1.1 403")


def test_an_unreachable_host_is_502() -> None:
    free = socket.create_server(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    with proxy({("localhost", port)}, allow_private=True) as address:
        sock, answer = _ask(address, f"CONNECT localhost:{port} HTTP/1.1\r\n\r\n".encode())
        sock.close()
        assert answer.startswith(b"HTTP/1.1 502")


def test_connections_past_the_cap_are_503() -> None:
    with (
        Echo() as echo,
        proxy({("localhost", echo.port)}, allow_private=True, max_connections=1) as address,
    ):
        first, answer = _ask(address, f"CONNECT localhost:{echo.port} HTTP/1.1\r\n\r\n".encode())
        with first:
            assert answer.startswith(b"HTTP/1.1 200")
            second, answer = _ask(address, b"CONNECT localhost:1 HTTP/1.1\r\n\r\n")
            second.close()
            assert answer.startswith(b"HTTP/1.1 503")


def test_the_allow_list_and_listener_are_checked() -> None:
    allowed = EgressConfig.parse_allowed(
        "api.anthropic.com:443, API.OpenAI.com:443,generativelanguage.googleapis.com:443"
    )
    assert ("api.openai.com", 443) in allowed and len(allowed) == 3
    for bad in (
        "",
        "api.openai.com",
        "api.openai.com:0",
        "localhost:443",
        "a b.com:443",
        "*.openai.com:443",
        "api.openai.com:443/x",
    ):
        with pytest.raises(GatewayConfigError):
            EgressConfig.parse_allowed(bad)
    with pytest.raises(GatewayConfigError):
        EgressConfig(Listener("0.0.0.0", 3128), allowed)  # noqa: S104 - the case under test
    with pytest.raises(GatewayConfigError):
        EgressConfig(Listener("172.31.234.3", 3128), frozenset())
    env = {"LAB_EGRESS_LISTEN": "172.31.234.3:3128", "LAB_EGRESS_ALLOW": "api.openai.com:443"}
    assert EgressConfig.from_env(env).allowed == {("api.openai.com", 443)}
    with pytest.raises(GatewayConfigError):
        EgressConfig.from_env({"LAB_EGRESS_LISTEN": "172.31.234.3:3128"})


def test_a_bad_configuration_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entry, "configure_logging", lambda **_: None)
    monkeypatch.delenv("LAB_EGRESS_ALLOW", raising=False)
    monkeypatch.setenv("LAB_EGRESS_LISTEN", "172.31.234.3:3128")
    assert entry.main([]) == 2


@pytest.mark.parametrize(
    ("proxy_url", "ok"),
    [
        ("http://172.31.234.3:3128", True),
        ("https://172.31.234.3:3128", False),
        ("http://egress:3128", False),
        ("http://172.31.234.3", False),
        ("172.31.234.3:3128", False),
    ],
)
def test_the_gateways_egress_proxy_setting_is_checked(proxy_url: str, ok: bool) -> None:
    def build() -> GatewayConfig:
        return GatewayConfig(
            upstreams=(Upstream(Provider.OPENAI, "https://api.openai.com", "k" * 20),),
            listen=Listener("172.31.232.10", 4000),
            admin_listen=Listener("172.31.231.20", 4001),
            admin_secret="s" * 40,
            egress_proxy=proxy_url,
        )

    if ok:
        assert build().egress_proxy == proxy_url
    else:
        with pytest.raises(GatewayConfigError):
            build()
