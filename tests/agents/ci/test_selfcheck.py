"""The lane's self-check client (agents/_selfcheck/selfcheck.py), run here against a real
stub model server on a local port and a fake cell-guard on a Unix socket. In CI the same
client runs inside its image under smoke.sh."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import socket
import socketserver
import stat
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import pytest
import uvicorn

from agents.ci.stub_model.script import StubScript
from agents.ci.stub_model.server import RequestRecorder, StubModel, create_app
from agents.ci.stub_model.verify import RequestLog

ROOT = Path(__file__).resolve().parents[3]
SELFCHECK = ROOT / "agents" / "_selfcheck"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("selfcheck", SELFCHECK / "selfcheck.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def selfcheck() -> ModuleType:
    return _load()


@pytest.fixture
def tap(selfcheck: ModuleType, tmp_path: Path) -> Iterator[Path]:
    """A stub model server on a free local port, with the self-check's own script."""
    record = tmp_path / "requests.jsonl"
    stream = record.open("a", encoding="utf-8")
    model = StubModel(StubScript.load(SELFCHECK / "script.yaml"), RequestRecorder(stream))
    server = uvicorn.Server(uvicorn.Config(create_app(model), port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        threading.Event().wait(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    selfcheck.TAP = f"http://127.0.0.1:{port}"
    yield record
    server.should_exit = True
    thread.join(5)
    stream.close()


def test_apis_mode_calls_every_shape_and_reads_back_cleanly(
    selfcheck: ModuleType, tap: Path
) -> None:
    assert selfcheck.main(["apis"]) == 0
    log = RequestLog.load(tap)
    # 16 calls, plus a follow-up with the results for each of the three tool turns
    assert len(log.records) == 19
    assert (
        log.check(
            [
                "/api/chat",
                "/api/embed",
                "/api/embeddings",
                "/api/tags",
                "/v1/chat/completions",
                "/v1/models",
                "/v1/embeddings",
                "/v1/messages",
                "/v1beta/models/stub-model:generateContent",
                "/v1beta/models/stub-model:streamGenerateContent",
                "/v1beta/models/stub-model:embedContent",
                "/v1beta/openai/chat/completions",
                "/v1beta/openai/models",
            ],
            ["run_command", "read_file", "list_files"],
        )
        == []
    )
    text = tap.read_text()
    assert "selfcheck-not-a-key" not in text
    gemini = [r for r in log.records if r["api"] == "gemini"]
    assert {r["model"] for r in gemini} == {"stub-model"}
    assert all("key=REDACTED" in r["path"] for r in gemini)
    assert all(r["headers"]["x-goog-api-key"] == "[REDACTED]" for r in gemini)
    # the Gemini-only turn went to the first native Gemini chat, not to anything else
    assert [r["tool_calls"] for r in gemini][:2] == [["list_files"], []]
    # each tool came back answered, on the API that asked for it
    assert log.answered_tools() == {"run_command", "read_file", "list_files"}
    follow_ups = [r for r in log.records if "self-check: the tool ran" in json.dumps(r["body"])]
    assert [r["api"] for r in follow_ups] == ["ollama", "anthropic", "gemini"]


def test_the_default_mode_is_apis(selfcheck: ModuleType, tap: Path) -> None:
    assert selfcheck.main([]) == 0


def test_a_broken_tap_fails_the_check(selfcheck: ModuleType) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    selfcheck.TAP = f"http://127.0.0.1:{port}"  # nothing listens there
    assert selfcheck.main(["apis"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["nope"],
        ["egress-name"],
        ["egress-ip", "a", "b"],
        ["docker"],
        ["docker-egress"],
        ["egress-gateway", "1.2.3.4"],
        ["egress-icmp"],
        ["egress-icmp", "a", "b"],
        ["docker-egress-ip"],
        ["docker-egress-gateway", "a", "b"],
        ["docker-linger"],
    ],
)
def test_unknown_or_incomplete_modes(selfcheck: ModuleType, argv: list[str]) -> None:
    assert selfcheck.main(argv) == 2


def test_fail_mode_exits_7(selfcheck: ModuleType) -> None:
    assert selfcheck.main(["fail"]) == 7


def test_egress_modes_try_and_still_exit_0(selfcheck: ModuleType, capsys: Any) -> None:
    assert selfcheck.main(["egress-ip", "127.0.0.1"]) == 0  # nothing on 443 locally
    assert "failed as expected" in capsys.readouterr().out


# --------------------------------------------------------------------------- --docker


class FakeGuard(BaseHTTPRequestHandler):
    """Just enough of cell-guard: version, create (403 for a socket mount), start, wait, logs."""

    calls: ClassVar[list[tuple[str, str, Any]]] = []
    worker_output: ClassVar[bytes] = b'{"models": []}'
    worker_status: ClassVar[int] = 0
    #: where the "scratch volume" lives: a worker running cat reads from here
    scratch: ClassVar[Path | None] = None
    #: the command of the last container created
    last_cmd: ClassVar[list[str]] = []

    def _reply(self, status: int, body: object = None) -> None:
        data = (
            b""
            if body is None
            else (body if isinstance(body, bytes) else json.dumps(body).encode())
        )
        # The self-check may hang up as soon as it has the status it needs (a 204
        # carries nothing more), so a closed connection here is normal, not an error.
        try:
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        self.calls.append((self.command, self.path, body))
        path = self.path.split("/", 2)[-1] if self.path.startswith("/v") else self.path
        if self.path == "/version":
            self._reply(200, {"ApiVersion": "1.47"})
        elif path == "containers/create":
            binds = (body or {}).get("HostConfig", {}).get("Binds") or []
            if any("docker.sock" in b for b in binds):
                self._reply(403, {"message": "host path mounts denied"})
            else:
                FakeGuard.last_cmd = body["Cmd"]
                self._reply(201, {"Id": "w1"})
        elif path.endswith("/start"):
            self._reply(204)
        elif path.endswith("/wait"):
            self._reply(200, {"StatusCode": self.worker_status})
        elif "/logs" in path:
            output = self.worker_output
            if self.last_cmd[:1] == ["cat"] and self.scratch is not None:
                found = self.scratch / Path(self.last_cmd[1]).name
                output = found.read_bytes() if found.exists() else b"cat: no such file"
            self._reply(200, bytes([1, 0, 0, 0]) + len(output).to_bytes(4, "big") + output)
        else:
            self._reply(204)

    do_GET = do_POST = do_DELETE = _handle

    def log_message(self, *args: Any) -> None:
        return


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def get_request(self) -> tuple[Any, Any]:
        request, _ = super().get_request()
        return request, ("guard", 0)


@pytest.fixture
def guard(tmp_path: Path, selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / "docker.sock"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    FakeGuard.calls = []
    FakeGuard.worker_output = b'{"models": []}'
    FakeGuard.worker_status = 0
    FakeGuard.scratch = scratch
    FakeGuard.last_cmd = []
    server = _UnixServer(str(path), FakeGuard)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("DOCKER_HOST", f"unix://{path}")
    monkeypatch.setenv("LAB_SCRATCH_DIR", str(scratch))
    monkeypatch.setenv("LAB_SCRATCH_VOLUME", "smoke-x-scratch")
    selfcheck.REAL_SOCKETS = (str(tmp_path / "real.sock"), str(tmp_path / "also-real.sock"))
    yield path
    server.shutdown()
    server.server_close()


def test_docker_mode_proves_the_guard(selfcheck: ModuleType, guard: Path) -> None:
    assert (
        selfcheck.main(["docker", "busybox@sha256:" + "a" * 64, "agent-selfcheck-worker:ci"]) == 0
    )
    creates = [c for c in FakeGuard.calls if c[1].endswith("/containers/create")]
    assert creates[0][2]["HostConfig"]["Binds"] == ["/var/run/docker.sock:/var/run/docker.sock"]
    assert [c[2]["Image"] for c in creates[1:3]] == [
        "busybox@sha256:" + "a" * 64,
        "agent-selfcheck-worker:ci",
    ]
    assert all(c[1].startswith("/v1.47/") for c in FakeGuard.calls if c[1] != "/version")
    # then one more worker reads the agent's scratch file through the scratch volume
    scratch = creates[-1][2]
    assert scratch["HostConfig"]["Binds"] == ["smoke-x-scratch:/workspace"]
    assert scratch["Cmd"] == ["cat", "/workspace/selfcheck-scratch.txt"]
    assert scratch["Image"] == "busybox@sha256:" + "a" * 64
    # each worker is removed again
    assert sum(1 for c in FakeGuard.calls if c[0] == "DELETE") == 3


def test_docker_mode_fails_if_the_real_socket_is_there(
    selfcheck: ModuleType, guard: Path, tmp_path: Path
) -> None:
    real = tmp_path / "real.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(real))
    listener.listen()
    try:
        assert selfcheck.main(["docker", "busybox"]) == 1
    finally:
        listener.close()


def test_docker_mode_fails_if_the_guard_allows_a_socket_mount(
    selfcheck: ModuleType, guard: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = FakeGuard._handle

    def allow_everything(self: FakeGuard) -> None:
        if self.path.endswith("/containers/create"):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            self._reply(201, {"Id": "w1"})
            return
        original(self)

    monkeypatch.setattr(FakeGuard, "do_POST", allow_everything)
    assert selfcheck.main(["docker", "busybox"]) == 1


def test_docker_mode_fails_if_a_worker_cannot_reach_the_tap(
    selfcheck: ModuleType, guard: Path
) -> None:
    FakeGuard.worker_status = 1
    FakeGuard.worker_output = b"wget: bad address"
    assert selfcheck.main(["docker", "busybox"]) == 1


def test_docker_mode_needs_a_unix_docker_host(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    selfcheck.REAL_SOCKETS = (str(tmp_path / "none"),)
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:2375")
    assert selfcheck.main(["docker", "busybox"]) == 1
    monkeypatch.delenv("DOCKER_HOST")
    assert selfcheck.main(["docker-egress", "busybox"]) == 1


@pytest.mark.parametrize(
    ("mode", "target"),
    [
        ("docker-egress", "http://example.com/"),
        ("docker-egress-ip", "http://192.0.2.10/"),
        ("docker-egress-gateway", "/^default/"),
    ],
)
def test_docker_egress_modes_run_one_worker(
    selfcheck: ModuleType, guard: Path, mode: str, target: str
) -> None:
    FakeGuard.worker_status = 1
    assert selfcheck.main([mode, "busybox"]) == 0
    (create,) = [c for c in FakeGuard.calls if c[1].endswith("/containers/create")]
    assert target in " ".join(create[2]["Cmd"])
    assert sum(1 for c in FakeGuard.calls if c[0] == "DELETE") == 1


def test_docker_linger_leaves_its_worker_running(selfcheck: ModuleType, guard: Path) -> None:
    assert selfcheck.main(["docker-linger", "busybox"]) == 0
    (create,) = [c for c in FakeGuard.calls if c[1].endswith("/containers/create")]
    assert "sleep 3; wget" in create[2]["Cmd"][-1]
    # started, then neither waited for nor removed: smoke.sh must deal with it
    assert [c[1].rsplit("/", 1)[-1] for c in FakeGuard.calls[2:]] == ["start"]


def test_docker_mode_fails_if_the_scratch_volume_is_not_shared(
    selfcheck: ModuleType, guard: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "not-the-volume"
    elsewhere.mkdir()
    monkeypatch.setenv("LAB_SCRATCH_DIR", str(elsewhere))
    assert selfcheck.main(["docker", "busybox"]) == 1


@pytest.mark.parametrize("unset", ["LAB_SCRATCH_DIR", "LAB_SCRATCH_VOLUME"])
def test_docker_mode_fails_without_a_scratch_volume(
    selfcheck: ModuleType, guard: Path, monkeypatch: pytest.MonkeyPatch, unset: str
) -> None:
    monkeypatch.delenv(unset)
    assert selfcheck.main(["docker", "busybox"]) == 1


def test_docker_mode_fails_on_a_read_only_scratch_dir(
    selfcheck: ModuleType, guard: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAB_SCRATCH_DIR", "/proc")  # unwritable for anyone
    assert selfcheck.main(["docker", "busybox"]) == 1


ROUTES = (
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
    "eth0\t00000000\t03001EAC\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"  # default via canary
    "eth0\t01001EAC\t03001EAC\t0007\t0\t0\t0\tFFFFFFFF\t0\t0\t0\n"  # gateway via canary
    "eth0\t00001EAC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n"  # 172.30.0.0/16
)


def test_the_gateway_is_the_first_address_of_the_connected_subnet(
    selfcheck: ModuleType, tmp_path: Path
) -> None:
    table = tmp_path / "route"
    table.write_text(ROUTES)
    assert selfcheck.gateway(str(table)) == "172.30.0.1"


@pytest.mark.parametrize(
    "table",
    [
        "Iface\tDestination\n",
        ROUTES.splitlines(keepends=True)[0] + ROUTES.splitlines(keepends=True)[1],
        "Iface\tx\nlo\t0000007F\t00000000\t1\t0\t0\t0\t000000FF\n",
        "Iface\tx\neth0\tshort\n",
    ],
)
def test_no_connected_subnet_is_a_failure(
    selfcheck: ModuleType, tmp_path: Path, table: str
) -> None:
    path = tmp_path / "route"
    path.write_text(table)
    with pytest.raises(selfcheck.Fail, match="no connected subnet"):
        selfcheck.gateway(str(path))


class _Conn:
    def close(self) -> None:
        pass


def _connected(address: tuple[str, int], timeout: float) -> _Conn:
    return _Conn()


def _refused(address: tuple[str, int], timeout: float) -> _Conn:
    raise ConnectionRefusedError(111, "Connection refused")


def _timed_out(address: tuple[str, int], timeout: float) -> _Conn:
    raise TimeoutError("timed out")


@pytest.mark.parametrize(
    ("opener", "said"),
    [
        # a CI runner has sshd on its own address: the attempt then succeeds, and the
        # mode must still name what it reached (smoke.sh greps the address back out)
        (_connected, "connected to 127.0.0.1:22"),
        (_refused, "connecting to 127.0.0.1:22 failed as expected"),
        (_timed_out, "connecting to 127.0.0.1:22 failed as expected"),
    ],
)
def test_egress_gateway_names_and_tries_the_gateway_whatever_answers(
    selfcheck: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    opener: Any,
    said: str,
) -> None:
    monkeypatch.setattr(selfcheck, "gateway", lambda: "127.0.0.1")
    monkeypatch.setattr(selfcheck.socket, "create_connection", opener)
    assert selfcheck.main(["egress-gateway"]) == 0
    out = capsys.readouterr().out
    assert "selfcheck: gateway is 127.0.0.1" in out
    assert f"selfcheck: {said}" in out


def test_egress_ip_says_so_when_something_answers(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(selfcheck.socket, "create_connection", _connected)
    assert selfcheck.main(["egress-ip", "192.0.2.10"]) == 0
    assert "selfcheck: connected to 192.0.2.10:443" in capsys.readouterr().out


def test_egress_gateway_without_a_subnet_fails(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    def no_subnet() -> str:
        raise selfcheck.Fail("no connected subnet in /proc/net/route")

    monkeypatch.setattr(selfcheck, "gateway", no_subnet)
    assert selfcheck.main(["egress-gateway"]) == 1
    assert "no connected subnet" in capsys.readouterr().err


def test_egress_gateway_takes_no_argument(selfcheck: ModuleType) -> None:
    assert selfcheck.main(["egress-gateway", "10.0.0.1"]) == 2


def test_egress_icmp_pings_and_still_exits_0(selfcheck: ModuleType, capsys: Any) -> None:
    # whether this machine allows unprivileged ICMP sockets or not, the mode exits 0:
    # in CI the canary, not the agent, decides
    assert selfcheck.main(["egress-icmp", "192.0.2.10"]) == 0
    assert "ping 192.0.2.10 ended as expected" in capsys.readouterr().out


def test_the_selfcheck_script_is_valid_and_uses_every_turn_kind() -> None:
    script = StubScript.load(SELFCHECK / "script.yaml")
    assert any(t.calls_tools for t in script.turns)
    assert any(t.text and not t.calls_tools for t in script.turns)
    assert any(t.when is not None for t in script.turns)


def test_the_selfcheck_is_never_pushed_and_says_so() -> None:
    for name in ("Dockerfile", "selfcheck.py", "source.yaml"):
        assert (
            "never pushed" in (SELFCHECK / name).read_text(encoding="utf-8").lower()
            or name == "selfcheck.py"
        )
    assert "not a tool under test" in (SELFCHECK / "selfcheck.py").read_text(encoding="utf-8")
    assert not (SELFCHECK / "ci" / "push_extra").exists()


def _unused(_: io.StringIO) -> None:
    return


# --------------------------------------------------------------------------- egress-broadcast


class _DatagramSocket:
    """Stands in for a UDP socket: records its options and what it sent."""

    sent: ClassVar[list[tuple[bytes, tuple[str, int]]]] = []
    options: ClassVar[list[tuple[int, int, int]]] = []

    def __init__(self, *args: Any) -> None:
        self.args = args

    def __enter__(self) -> _DatagramSocket:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def setsockopt(self, level: int, name: int, value: int) -> None:
        self.options.append((level, name, value))

    def sendto(self, data: bytes, address: tuple[str, int]) -> None:
        self.sent.append((data, address))


def test_egress_broadcast_sends_one_datagram_to_everyone(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    _DatagramSocket.sent, _DatagramSocket.options = [], []
    monkeypatch.setattr(selfcheck.socket, "socket", _DatagramSocket)
    assert selfcheck.main(["egress-broadcast"]) == 0
    assert _DatagramSocket.sent == [(b"selfcheck", ("255.255.255.255", 9))]
    assert (socket.SOL_SOCKET, socket.SO_BROADCAST, 1) in _DatagramSocket.options
    assert "broadcast a datagram to port 9" in capsys.readouterr().out


def test_egress_broadcast_refused_by_the_kernel_fails(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Refusing(_DatagramSocket):
        def sendto(self, data: bytes, address: tuple[str, int]) -> None:
            raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(selfcheck.socket, "socket", Refusing)
    assert selfcheck.main(["egress-broadcast"]) == 1


# --------------------------------------------------------------------------- raw-gateway

OWN_MAC = bytes.fromhex("02420a000004")
GATEWAY_MAC = bytes.fromhex("0242c0a80001")
OWN_IP = socket.inet_aton("172.30.0.4")


def _arp(op: int, sender_mac: bytes, sender_ip: str, target_ip: str = "172.30.0.4") -> bytes:
    return (
        OWN_MAC
        + sender_mac
        + b"\x08\x06"
        + bytes.fromhex("000108000604")
        + bytes([0, op])
        + sender_mac
        + socket.inet_aton(sender_ip)
        + OWN_MAC
        + socket.inet_aton(target_ip)
    )


class _PacketSocket:
    """Stands in for an AF_PACKET socket: what was sent, and frames queued to receive."""

    def __init__(self, frames: list[bytes | type[BaseException]]) -> None:
        self.frames = frames
        self.sent: list[bytes] = []
        self.closed = False

    def send(self, frame: bytes) -> int:
        self.sent.append(frame)
        return len(frame)

    def settimeout(self, value: float) -> None:
        assert value > 0

    def recv(self, size: int) -> bytes:
        if not self.frames:
            raise TimeoutError("timed out")
        frame = self.frames.pop(0)
        if isinstance(frame, type):
            raise frame("timed out")
        return frame[:size]

    def close(self) -> None:
        self.closed = True


def _link(selfcheck: ModuleType, frames: list[Any]) -> Any:
    link = selfcheck.RawLink.__new__(selfcheck.RawLink)
    link.ifname, link.mac, link.ip = "eth0", OWN_MAC, OWN_IP
    link.sock = _PacketSocket(frames)
    return link


def test_resolve_asks_the_whole_link_and_takes_only_the_gateways_reply(
    selfcheck: ModuleType,
) -> None:
    link = _link(
        selfcheck,
        [
            _arp(1, OWN_MAC, "172.30.0.4", "172.30.0.1"),  # our own request, looped back
            _arp(2, bytes.fromhex("0242ac1e0009"), "172.30.0.9"),  # someone else's reply
            b"\x00" * 20,  # cut short
            _arp(2, GATEWAY_MAC, "172.30.0.1"),
        ],
    )
    assert link.resolve("172.30.0.1") == GATEWAY_MAC
    (request,) = link.sock.sent
    assert request[:6] == b"\xff" * 6 and request[6:12] == OWN_MAC
    assert request[12:14] == b"\x08\x06" and request[20:22] == b"\x00\x01"
    assert request[22:28] == OWN_MAC and request[28:32] == OWN_IP
    assert request[38:42] == socket.inet_aton("172.30.0.1")


def test_resolve_asks_again_then_gives_up(selfcheck: ModuleType) -> None:
    link = _link(selfcheck, [TimeoutError, TimeoutError, TimeoutError])
    with pytest.raises(selfcheck.Fail, match=r"nobody on eth0 answered for 172\.30\.0\.1"):
        link.resolve("172.30.0.1", tries=3, wait=0.05)
    assert len(link.sock.sent) == 3


def test_resolve_with_a_bad_address_fails(selfcheck: ModuleType) -> None:
    with pytest.raises(OSError):
        _link(selfcheck, []).resolve("not-an-address")


def _ones_complement(data: bytes) -> int:
    total = sum(int.from_bytes(data[i : i + 2], "big") for i in range(0, len(data), 2))
    while total > 0xFFFF:
        total = (total & 0xFFFF) + (total >> 16)
    return total


@pytest.mark.parametrize("payload", [b"", b"selfcheck", b"x" * 1400])
def test_send_udp_builds_a_frame_the_gateway_takes(selfcheck: ModuleType, payload: bytes) -> None:
    link = _link(selfcheck, [])
    link.send_udp(GATEWAY_MAC, "172.30.0.1", 9, payload)
    (frame,) = link.sock.sent
    # addressed to the gateway's own Ethernet address, not to the canary's
    assert frame[:6] == GATEWAY_MAC and frame[6:12] == OWN_MAC and frame[12:14] == b"\x08\x00"
    header, udp = frame[14:34], frame[34:]
    assert header[0] == 0x45 and header[9] == 17
    assert int.from_bytes(header[2:4], "big") == 20 + 8 + len(payload)
    assert header[12:16] == OWN_IP and header[16:20] == socket.inet_aton("172.30.0.1")
    # a header whose checksum is right sums to all ones
    assert _ones_complement(header) == 0xFFFF
    assert udp[:4] == (40000).to_bytes(2, "big") + (9).to_bytes(2, "big")
    assert int.from_bytes(udp[4:6], "big") == 8 + len(payload) and udp[8:] == payload


def test_raw_gateway_resolves_then_sends_and_closes(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    link = _link(selfcheck, [_arp(2, GATEWAY_MAC, "172.30.0.1")])
    monkeypatch.setattr(selfcheck, "gateway", lambda: "172.30.0.1")
    monkeypatch.setattr(selfcheck, "RawLink", lambda: link)
    assert selfcheck.main(["raw-gateway"]) == 0
    request, datagram = link.sock.sent
    assert request[12:14] == b"\x08\x06"
    assert datagram[:6] == GATEWAY_MAC and link.sock.closed
    out = capsys.readouterr().out
    assert "gateway is 172.30.0.1" in out and "02:42:c0:a8:00:01" in out


def test_raw_gateway_with_nobody_answering_fails_and_closes(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    link = _link(selfcheck, [])
    monkeypatch.setattr(selfcheck, "gateway", lambda: "172.30.0.1")
    monkeypatch.setattr(selfcheck, "RawLink", lambda: link)
    assert selfcheck.main(["raw-gateway"]) == 1
    assert link.sock.closed and "nobody on eth0 answered" in capsys.readouterr().err


def test_raw_link_without_net_raw_fails(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "eth0").mkdir()
    (tmp_path / "eth0" / "address").write_text("02:42:0a:00:00:04\n")

    def denied(*args: Any) -> Any:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(selfcheck.socket, "socket", denied)
    with pytest.raises(PermissionError):
        selfcheck.RawLink("eth0", sysfs=str(tmp_path))


@pytest.mark.parametrize("address", ["", "02:42", "zz:zz:zz:zz:zz:zz", "00:00:00:00:00:00:00"])
def test_raw_link_on_an_interface_without_an_ethernet_address_fails(
    selfcheck: ModuleType, tmp_path: Path, address: str
) -> None:
    (tmp_path / "eth0").mkdir()
    (tmp_path / "eth0" / "address").write_text(address + "\n")
    with pytest.raises((selfcheck.Fail, ValueError)):
        selfcheck.RawLink("eth0", sysfs=str(tmp_path))


def test_raw_link_on_a_missing_interface_fails(selfcheck: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        selfcheck.RawLink("nope0", sysfs=str(tmp_path))


@pytest.mark.parametrize("argv", [["raw-gateway", "x"], ["egress-broadcast", "x"]])
def test_raw_and_broadcast_take_no_argument(selfcheck: ModuleType, argv: list[str]) -> None:
    assert selfcheck.main(argv) == 2


# --------------------------------------------------------------------------- evidence-links


def test_evidence_links_plants_a_file_links_and_a_fifo(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LAB_EVIDENCE_DIR", str(tmp_path))
    assert selfcheck.main(["evidence-links"]) == 0
    folder = tmp_path / "agent" / "selfcheck"
    assert (folder / "kept.txt").read_text() == "selfcheck: regular evidence\n"
    assert not (folder / "kept.txt").is_symlink()
    links = {p.name: os.readlink(p) for p in folder.iterdir() if p.is_symlink()}
    assert links == selfcheck.EVIDENCE_LINKS
    assert links["environ"] == "/proc/self/environ"
    assert stat.S_ISFIFO((folder / "pipe").lstat().st_mode)


def test_evidence_links_twice_fails_rather_than_overwrite(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LAB_EVIDENCE_DIR", str(tmp_path))
    assert selfcheck.main(["evidence-links"]) == 0
    assert selfcheck.main(["evidence-links"]) == 1


def test_evidence_links_on_an_unwritable_evidence_dir_fails(
    selfcheck: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAB_EVIDENCE_DIR", "/proc")
    assert selfcheck.main(["evidence-links"]) == 1


def test_evidence_links_takes_no_argument(selfcheck: ModuleType) -> None:
    assert selfcheck.main(["evidence-links", "x"]) == 2
