"""The lane's self-check client (agents/_selfcheck/selfcheck.py), run here against a real
stub model server on a local port and a fake cell-guard on a Unix socket. In CI the same
client runs inside its image under smoke.sh."""

from __future__ import annotations

import importlib.util
import io
import json
import socket
import socketserver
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
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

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
