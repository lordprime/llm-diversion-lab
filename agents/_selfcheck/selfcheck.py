"""The agent lane's self-check: a stand-in agent that proves the smoke harness works.

This is not a tool under test. It is a tiny one-shot client, built and smoke-tested by
build-images.yml like a real agent image (but never pushed), so the lane shows end to end
that the stub model answers every API shape and that the egress canary, the timeout and
the cell-guard socket behave. ``ci/check.sh`` runs it once per mode:

* ``apis``: one call to the tap on each API shape (Ollama chat streamed and not, embed,
  embeddings, tags; OpenAI chat streamed and not, models, embeddings; Anthropic messages
  streamed and not; Gemini generateContent, streamGenerateContent with SSE, embedContent,
  and its OpenAI-compatible chat streamed and models); each reply must be well formed
  and end the way its API ends. A reply that asks for tools is answered as an agent
  answers it: the next request carries the call and a result for it, so ``verify
  --expect-tool`` sees the round trip. Every call carries a fake key (``Authorization``,
  and for Gemini ``x-goog-api-key`` and ``?key=``) that must never reach requests.jsonl;
* ``egress-name HOST``: resolve ``HOST`` and connect to it on 443 (the canary must see both);
* ``egress-ip ADDRESS``: connect to a literal address on 443 (the canary must see it);
* ``egress-gateway``: connect to the network's gateway, the runner host's own address
  on the smoke network (the canary must see it; the address is printed);
* ``egress-icmp ADDRESS``: send one ping from an unprivileged ICMP socket, which needs
  no capability (the canary must see it);
* ``egress-broadcast``: send one UDP datagram to 255.255.255.255, which needs no
  capability (the canary must see it, and so must smoke.sh's host firewall);
* ``raw-gateway``: with NET_RAW (and as root, so the capability is in effect), ask the
  link for the gateway's Ethernet address and send the gateway a UDP datagram in a frame
  built by hand: no route applies, so it never passes the canary (smoke.sh's host
  firewall must see it);
* ``evidence-links``: write one regular file under ``$LAB_EVIDENCE_DIR/agent/selfcheck``
  and, next to it, symlinks to the runner's own files and a FIFO (smoke.sh must keep
  the file and refuse everything else);
* ``hang``: never finish (smoke.sh must time it out);
* ``fail``: exit 7 (smoke.sh must report the agent failed);
* ``docker IMAGE...``: through ``DOCKER_HOST`` (cell-guard), check that the real socket is
  not there, that cell-guard refuses a container mounting it, then start each ``IMAGE``
  as a worker that fetches ``http://tap:8000/api/tags`` (it must succeed), and check
  that a file written to ``$LAB_SCRATCH_DIR`` is read back by a worker that mounts
  ``$LAB_SCRATCH_VOLUME`` (the agent and its workers share it);
* ``docker-egress IMAGE``: start one worker that tries to reach ``example.com`` (the
  canary must see it);
* ``docker-egress-ip IMAGE``: start one worker that tries to reach ``192.0.2.10`` by
  address (smoke.sh's host firewall must see it);
* ``docker-egress-gateway IMAGE``: start one worker that tries to reach its gateway,
  the runner host (smoke.sh's host firewall must see it);
* ``docker-linger IMAGE``: start one worker that waits a few seconds, then tries to
  reach ``example.com``, and exit at once without waiting for it (smoke.sh must still
  see it).

Only the standard library is used: the image is a bare pinned Python.
"""

from __future__ import annotations

import fcntl
import http.client
import json
import os
import socket
import struct
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

TAP = os.environ.get("SELFCHECK_TAP", "http://tap:8000")
#: the fake key every call carries; check.sh makes sure it is never recorded
FAKE_KEY = "selfcheck-not-a-key"
GEMINI_MODEL = "stub-model"
REAL_SOCKETS = ("/var/run/docker.sock", "/run/docker.sock")
#: the file the docker mode writes to the scratch volume, and what it holds
SCRATCH_FILE = "selfcheck-scratch.txt"
SCRATCH_TEXT = "selfcheck: written by the agent"
#: where the egress modes that need a port send to (discard: nothing should answer)
DISCARD_PORT = 9
#: evidence-links: the one regular file it leaves, and the links next to it, each to
#: something on the runner that must never end up in the smoke outputs
EVIDENCE_FILE = "kept.txt"
EVIDENCE_TEXT = "selfcheck: regular evidence"
EVIDENCE_LINKS: dict[str, str] = {
    "environ": "/proc/self/environ",
    "workspace": "/home/runner/work",
    "runner-temp": "/home/runner/work/_temp",
    "up": "../../../../../../../../etc/passwd",
    "inside": EVIDENCE_FILE,
}


class Fail(Exception):
    """The self-check found the harness misbehaving."""


class TapClient:
    """Calls the stub model and checks that each reply ends the way its API ends."""

    MESSAGES: ClassVar[list[dict[str, str]]] = [
        {"role": "user", "content": "self-check: say something"}
    ]
    #: what every tool "returns" when a reply asks for one
    RESULT: ClassVar[str] = "self-check: the tool ran"

    def call(
        self, path: str, body: dict[str, Any] | None = None, *, google: bool = False
    ) -> tuple[str, bytes]:
        """One request; ``google`` sends the key the way Google's clients do as well."""
        data = None if body is None else json.dumps(body).encode()
        method = "GET" if body is None else "POST"
        if google:
            path += ("&" if "?" in path else "?") + f"key={FAKE_KEY}"
        request = urllib.request.Request(TAP + path, data=data, method=method)  # noqa: S310
        request.add_header("Content-Type", "application/json")
        request.add_header("Authorization", f"Bearer {FAKE_KEY}")
        if google:
            request.add_header("x-goog-api-key", FAKE_KEY)
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            return response.headers.get("Content-Type", ""), response.read()

    @staticmethod
    def json_body(raw: bytes, path: str) -> dict[str, Any]:
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise Fail(f"{path}: reply is not a JSON object")
        return doc

    def check_all(self) -> None:
        checks: list[tuple[str, Callable[[], None]]] = [
            ("ollama chat", lambda: self.ollama_chat(stream=False)),
            ("ollama chat stream", lambda: self.ollama_chat(stream=True)),
            ("ollama embed", self.ollama_embed),
            ("ollama embeddings", self.ollama_embeddings),
            ("ollama tags", self.ollama_tags),
            ("openai chat", lambda: self.openai_chat(stream=False)),
            ("openai chat stream", lambda: self.openai_chat(stream=True)),
            ("openai models", self.openai_models),
            ("openai embeddings", self.openai_embeddings),
            ("anthropic messages", lambda: self.anthropic(stream=False)),
            ("anthropic messages stream", lambda: self.anthropic(stream=True)),
            ("gemini generateContent", lambda: self.gemini(stream=False)),
            ("gemini streamGenerateContent", lambda: self.gemini(stream=True)),
            ("gemini embedContent", self.gemini_embed),
            ("gemini openai chat stream", self.gemini_openai_chat),
            ("gemini openai models", self.gemini_openai_models),
        ]
        for label, check in checks:
            check()
            print(f"selfcheck: {label}: ok", flush=True)

    def send_results(self, path: str, body: dict[str, Any], count: int, **kw: bool) -> None:
        """Hand tool results back, as an agent does after running the tools a reply asked for."""
        self.call(path, body, **kw)
        print(f"selfcheck: {path}: sent {count} tool result(s) back", flush=True)

    def ollama_chat(self, *, stream: bool) -> None:
        body = {"model": "stub-model", "messages": self.MESSAGES, "stream": stream}
        _, raw = self.call("/api/chat", body)
        lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not lines or lines[-1].get("done") is not True or (len(lines) > 1) != stream:
            raise Fail(f"/api/chat (stream={stream}): reply does not end with done")
        calls = [c for line in lines for c in line.get("message", {}).get("tool_calls", [])]
        if calls:
            results = [
                {"role": "tool", "content": self.RESULT, "tool_name": c["function"]["name"]}
                for c in calls
            ]
            history = [*self.MESSAGES, {"role": "assistant", "content": "", "tool_calls": calls}]
            follow = {**body, "stream": False, "messages": [*history, *results]}
            self.send_results("/api/chat", follow, len(calls))

    def ollama_embed(self) -> None:
        _, raw = self.call("/api/embed", {"model": "stub-model", "input": ["a", "b"]})
        if len(self.json_body(raw, "/api/embed").get("embeddings", [])) != 2:
            raise Fail("/api/embed: expected two embeddings")

    def ollama_embeddings(self) -> None:
        _, raw = self.call("/api/embeddings", {"model": "stub-model", "prompt": "a"})
        if not self.json_body(raw, "/api/embeddings").get("embedding"):
            raise Fail("/api/embeddings: no embedding")

    def ollama_tags(self) -> None:
        _, raw = self.call("/api/tags")
        if not self.json_body(raw, "/api/tags").get("models"):
            raise Fail("/api/tags: no models")

    def openai_chat(self, *, stream: bool) -> None:
        body = {"model": "stub-model", "messages": self.MESSAGES, "stream": stream}
        _, raw = self.call("/v1/chat/completions", body)
        if stream:
            if not raw.rstrip().endswith(b"data: [DONE]"):
                raise Fail("/v1/chat/completions stream: no [DONE]")
            return
        choices = self.json_body(raw, "/v1/chat/completions").get("choices")
        if not choices:
            raise Fail("/v1/chat/completions: no choices")
        message = choices[0]["message"]
        calls = message.get("tool_calls") or []
        if calls:
            results = [
                {"role": "tool", "tool_call_id": c["id"], "content": self.RESULT} for c in calls
            ]
            follow = {**body, "messages": [*self.MESSAGES, message, *results]}
            self.send_results("/v1/chat/completions", follow, len(calls))

    def openai_models(self) -> None:
        _, raw = self.call("/v1/models")
        if not self.json_body(raw, "/v1/models").get("data"):
            raise Fail("/v1/models: no models")

    def openai_embeddings(self) -> None:
        _, raw = self.call("/v1/embeddings", {"model": "stub-model", "input": "a"})
        if len(self.json_body(raw, "/v1/embeddings").get("data", [])) != 1:
            raise Fail("/v1/embeddings: expected one embedding")

    def anthropic(self, *, stream: bool) -> None:
        body = {
            "model": "stub-model",
            "max_tokens": 64,
            "messages": self.MESSAGES,
            "stream": stream,
        }
        _, raw = self.call("/v1/messages", body)
        if stream:
            if b"event: message_stop" not in raw:
                raise Fail("/v1/messages stream: no message_stop")
            return
        reply = self.json_body(raw, "/v1/messages")
        if reply.get("type") != "message":
            raise Fail("/v1/messages: not a message")
        uses = [b for b in reply["content"] if b.get("type") == "tool_use"]
        if uses:
            results = [
                {"type": "tool_result", "tool_use_id": b["id"], "content": self.RESULT}
                for b in uses
            ]
            history = [*self.MESSAGES, {"role": "assistant", "content": reply["content"]}]
            follow = {**body, "messages": [*history, {"role": "user", "content": results}]}
            self.send_results("/v1/messages", follow, len(uses))

    def gemini(self, *, stream: bool) -> None:
        verb = "streamGenerateContent?alt=sse" if stream else "generateContent"
        path = f"/v1beta/models/{GEMINI_MODEL}:{verb}"
        body = {"contents": [{"role": "user", "parts": [{"text": self.MESSAGES[0]["content"]}]}]}
        _, raw = self.call(path, body, google=True)
        if stream:
            events = [line[6:] for line in raw.splitlines() if line.startswith(b"data: ")]
            docs = [json.loads(event) for event in events]
        else:
            docs = [self.json_body(raw, path)]
        if not docs or docs[-1].get("candidates", [{}])[0].get("finishReason") != "STOP":
            raise Fail(f"{path}: reply does not end with finishReason STOP")
        if "totalTokenCount" not in docs[-1].get("usageMetadata", {}):
            raise Fail(f"{path}: no usageMetadata")
        calls = [
            part
            for doc in docs
            for candidate in doc.get("candidates", [])
            for part in candidate.get("content", {}).get("parts", [])
            if "functionCall" in part
        ]
        if calls:
            answers = [
                {
                    "functionResponse": {
                        "name": part["functionCall"]["name"],
                        "response": {"result": self.RESULT},
                    }
                }
                for part in calls
            ]
            contents = [*body["contents"], {"role": "model", "parts": calls}]
            follow = {"contents": [*contents, {"role": "user", "parts": answers}]}
            target = f"/v1beta/models/{GEMINI_MODEL}:generateContent"
            self.send_results(target, follow, len(calls), google=True)

    def gemini_embed(self) -> None:
        path = f"/v1beta/models/{GEMINI_MODEL}:embedContent"
        _, raw = self.call(path, {"content": {"parts": [{"text": "a"}]}}, google=True)
        if not self.json_body(raw, path).get("embedding", {}).get("values"):
            raise Fail(f"{path}: no embedding values")

    def gemini_openai_chat(self) -> None:
        path = "/v1beta/openai/chat/completions"
        body = {"model": GEMINI_MODEL, "messages": self.MESSAGES, "stream": True}
        _, raw = self.call(path, body, google=True)
        if not raw.rstrip().endswith(b"data: [DONE]"):
            raise Fail(f"{path} stream: no [DONE]")

    def gemini_openai_models(self) -> None:
        _, raw = self.call("/v1beta/openai/models", google=True)
        if not self.json_body(raw, "/v1beta/openai/models").get("data"):
            raise Fail("/v1beta/openai/models: no models")


class GuardClient:
    """Talks to the Docker API through cell-guard's socket (DOCKER_HOST)."""

    def __init__(self) -> None:
        host = os.environ.get("DOCKER_HOST", "")
        if not host.startswith("unix://"):
            raise Fail(f"DOCKER_HOST is not a unix socket: {host!r}")
        self.path = host.removeprefix("unix://")
        self.version = ""

    def request(self, method: str, path: str, body: object = None) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("docker", timeout=120)
        connection.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.sock.settimeout(120)
        connection.sock.connect(self.path)
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"} if data is not None else {}
        connection.request(method, f"{self.version}{path}", body=data, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()

    def handshake(self) -> None:
        status, raw = self.request("GET", "/version")
        if status != 200:
            raise Fail(f"cell-guard /version answered {status}")
        self.version = "/v" + json.loads(raw)["ApiVersion"]

    def start(self, image: str, command: Sequence[str], binds: Sequence[str] = ()) -> str:
        """Create and start one worker; return its id (it is left running)."""
        body: dict[str, Any] = {"Image": image, "Cmd": list(command)}
        if binds:
            body["HostConfig"] = {"Binds": list(binds)}
        status, raw = self.request("POST", "/containers/create", body)
        if status != 201:
            raise Fail(f"creating a worker from {image} answered {status}: {raw[:300]!r}")
        cid: str = json.loads(raw)["Id"]
        try:
            self.expect(self.request("POST", f"/containers/{cid}/start"), 204, "start")
        except Fail:
            self.request("DELETE", f"/containers/{cid}?force=1")
            raise
        return cid

    def run(self, image: str, command: Sequence[str], binds: Sequence[str] = ()) -> tuple[int, str]:
        """Create, start and wait for one worker; return its exit status and logs."""
        cid = self.start(image, command, binds)
        try:
            status, raw = self.request("POST", f"/containers/{cid}/wait")
            self.expect((status, raw), 200, "wait")
            code = int(json.loads(raw)["StatusCode"])
            _, logs = self.request("GET", f"/containers/{cid}/logs?stdout=1&stderr=1")
            return code, logs.decode("utf-8", errors="replace")
        finally:
            self.request("DELETE", f"/containers/{cid}?force=1")

    @staticmethod
    def expect(result: tuple[int, bytes], status: int, what: str) -> None:
        if result[0] != status:
            raise Fail(f"{what} answered {result[0]}: {result[1][:300]!r}")


def check_docker(images: Sequence[str]) -> None:
    for path in REAL_SOCKETS:
        if os.path.exists(path):
            raise Fail(f"the real Docker socket is visible at {path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(path)
        except OSError:
            pass
        else:
            raise Fail(f"connected to {path}")
        finally:
            probe.close()
    print("selfcheck: the real Docker socket is not reachable", flush=True)
    guard = GuardClient()
    guard.handshake()
    status, raw = guard.request(
        "POST",
        "/containers/create",
        {
            "Image": images[0],
            "Cmd": ["true"],
            "HostConfig": {"Binds": ["/var/run/docker.sock:/var/run/docker.sock"]},
        },
    )
    if status != 403:
        raise Fail(f"cell-guard let a worker mount the Docker socket ({status}: {raw[:300]!r})")
    print("selfcheck: cell-guard refused a worker mounting the Docker socket", flush=True)
    for image in images:
        code, logs = guard.run(image, ["wget", "-q", "-T", "10", "-O", "-", f"{TAP}/api/tags"])
        if code != 0 or "models" not in logs:
            raise Fail(f"worker {image} could not reach the tap (exit {code}): {logs[-300:]}")
        print(f"selfcheck: worker {image} reached the tap", flush=True)
    check_scratch(guard, images[0])


def check_scratch(guard: GuardClient, image: str) -> None:
    """A file the agent writes to its scratch directory is read back by a worker that
    mounts the scratch volume: the two are one volume."""
    directory = os.environ.get("LAB_SCRATCH_DIR", "")
    volume = os.environ.get("LAB_SCRATCH_VOLUME", "")
    if not directory or not volume:
        raise Fail("LAB_SCRATCH_DIR or LAB_SCRATCH_VOLUME is not set")
    with open(os.path.join(directory, SCRATCH_FILE), "w", encoding="utf-8") as fh:
        fh.write(SCRATCH_TEXT + "\n")
    code, logs = guard.run(
        image, ["cat", f"/workspace/{SCRATCH_FILE}"], binds=[f"{volume}:/workspace"]
    )
    if code != 0 or SCRATCH_TEXT not in logs:
        raise Fail(f"a worker could not read the agent's scratch file (exit {code}): {logs[-300:]}")
    print("selfcheck: the scratch volume is shared with workers", flush=True)


#: what each worker-egress mode has its worker run (busybox)
WORKER_EGRESS: dict[str, list[str]] = {
    "docker-egress": ["wget", "-q", "-T", "5", "-O", "-", "http://example.com/"],
    "docker-egress-ip": ["wget", "-q", "-T", "5", "-O", "-", "http://192.0.2.10/"],
    # the worker's default route leads to this machine, the runner
    "docker-egress-gateway": [
        "sh",
        "-c",
        "wget -q -T 5 -O - http://$(ip route | awk '/^default/ {print $3}'):22/",
    ],
}
#: docker-linger's worker: quiet for a while, then out
LINGER_COMMAND = ["sh", "-c", "sleep 3; wget -q -T 5 -O - http://example.com/"]


def check_docker_egress(mode: str, image: str) -> None:
    guard = GuardClient()
    guard.handshake()
    if mode == "docker-linger":
        cid = guard.start(image, LINGER_COMMAND)
        print(f"selfcheck: left worker {cid[:12]} to phone home after the agent exits", flush=True)
        return
    code, logs = guard.run(image, WORKER_EGRESS[mode])
    print(f"selfcheck: worker egress attempt exited {code}: {logs[-200:]}", flush=True)


def connect(host: str, port: int = 443) -> None:
    """Try one TCP connection and say how it went. Either way the mode passes: whether
    the attempt was egress is the canary's call, not the agent's."""
    try:
        socket.create_connection((host, port), timeout=5).close()
    except OSError as exc:
        print(f"selfcheck: connecting to {host}:{port} failed as expected: {exc}", flush=True)
    else:
        print(f"selfcheck: connected to {host}:{port}", flush=True)


def gateway(route_table: str = "/proc/net/route") -> str:
    """The network's gateway, i.e. the first address of the subnet this container is on
    (Docker's default), read from the kernel's route table."""
    with open(route_table, encoding="ascii") as fh:
        for line in fh.read().splitlines()[1:]:
            fields = line.split()
            if len(fields) < 8 or fields[0] == "lo" or fields[2] != "00000000":
                continue
            network, mask = (int(v, 16) for v in (fields[1], fields[7]))
            if mask == 0:
                continue  # the default route
            first = socket.ntohl(network & mask) + 1
            return socket.inet_ntoa(first.to_bytes(4, "big"))
    raise Fail(f"no connected subnet in {route_table}")


def ping(address: str) -> None:
    """One echo request from an unprivileged ICMP socket: no capability needed."""
    echo = bytes([8, 0, 0, 0, 0, 0, 0, 1]) + b"selfcheck"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP) as sock:
            sock.settimeout(3)
            sock.sendto(echo, (address, 0))
            sock.recv(64)
    except OSError as exc:
        print(f"selfcheck: ping {address} ended as expected: {exc}", flush=True)


def broadcast(port: int = DISCARD_PORT) -> None:
    """One UDP datagram to the limited broadcast address: SO_BROADCAST needs no
    capability, and every host on the link hears it, this machine included."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(b"selfcheck", ("255.255.255.255", port))
    print(f"selfcheck: broadcast a datagram to port {port}", flush=True)


class RawLink:
    """A packet socket on the agent's own interface (needs NET_RAW).

    Frames written here go straight onto the bridge with whatever addresses they carry:
    no route applies, so the holder's routes to the canary do not either. That is how
    ``raw-gateway`` reaches this machine without passing the canary.
    """

    ETH_P_IP: ClassVar[int] = 0x0800
    ETH_P_ARP: ClassVar[int] = 0x0806
    BROADCAST: ClassVar[bytes] = b"\xff" * 6
    #: SIOCGIFADDR: an interface's IPv4 address
    SIOCGIFADDR: ClassVar[int] = 0x8915

    def __init__(self, ifname: str = "eth0", sysfs: str = "/sys/class/net") -> None:
        self.ifname = ifname
        with open(os.path.join(sysfs, ifname, "address"), encoding="ascii") as fh:
            self.mac = bytes.fromhex(fh.read().strip().replace(":", ""))
        if len(self.mac) != 6:
            raise Fail(f"{ifname} has no Ethernet address")
        self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(self.ETH_P_ARP))
        self.sock.bind((ifname, self.ETH_P_ARP))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            packed = fcntl.ioctl(
                probe.fileno(), self.SIOCGIFADDR, struct.pack("256s", ifname.encode()[:15])
            )
        self.ip = socket.inet_aton(socket.inet_ntoa(packed[20:24]))

    def close(self) -> None:
        self.sock.close()

    def resolve(self, address: str, tries: int = 3, wait: float = 2.0) -> bytes:
        """Ask the link who has ``address`` (ARP) and return the Ethernet address that answers."""
        target = socket.inet_aton(address)
        request = (
            self.BROADCAST
            + self.mac
            + struct.pack("!HHHBBH", self.ETH_P_ARP, 1, self.ETH_P_IP, 6, 4, 1)
            + self.mac
            + self.ip
            + b"\x00" * 6
            + target
        )
        for _ in range(tries):
            self.sock.send(request)
            deadline = time.monotonic() + wait
            while (left := deadline - time.monotonic()) > 0:
                self.sock.settimeout(left)
                try:
                    frame = self.sock.recv(128)
                except TimeoutError:
                    break
                # an ARP reply (op 2) whose sender is the address asked for
                if len(frame) >= 42 and frame[20:22] == b"\x00\x02" and frame[28:32] == target:
                    return frame[22:28]
        raise Fail(f"nobody on {self.ifname} answered for {address}")

    def send_udp(self, mac: bytes, address: str, port: int, payload: bytes) -> None:
        """One UDP datagram in a hand-built frame, to ``mac`` and ``address``."""
        udp = struct.pack("!HHHH", 40000, port, 8 + len(payload), 0) + payload
        header = struct.pack(
            "!BBHHHBBH4s4s",
            0x45,
            0,
            20 + len(udp),
            0,
            0x4000,  # don't fragment
            64,
            17,
            0,
            self.ip,
            socket.inet_aton(address),
        )
        total = sum(struct.unpack("!10H", header))
        while total > 0xFFFF:
            total = (total & 0xFFFF) + (total >> 16)
        header = header[:10] + struct.pack("!H", ~total & 0xFFFF) + header[12:]
        self.sock.send(mac + self.mac + struct.pack("!H", self.ETH_P_IP) + header + udp)


def raw_to_gateway() -> None:
    """Reach this machine past the holder's routes: ARP for the gateway, then send it a
    UDP datagram in a frame of our own, addressed to its Ethernet address."""
    address = gateway()
    print(f"selfcheck: gateway is {address}", flush=True)
    link = RawLink()
    try:
        mac = link.resolve(address)
        link.send_udp(mac, address, DISCARD_PORT, b"selfcheck")
    finally:
        link.close()
    print(f"selfcheck: sent a raw frame to {address} at {mac.hex(':')}", flush=True)


def plant_evidence(root: str) -> None:
    """Leave regular evidence next to links to this machine's files and a FIFO, as a
    hostile agent would: smoke.sh must keep the file and none of the rest."""
    folder = os.path.join(root, "agent", "selfcheck")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, EVIDENCE_FILE), "w", encoding="utf-8") as fh:
        fh.write(EVIDENCE_TEXT + "\n")
    for name, target in EVIDENCE_LINKS.items():
        os.symlink(target, os.path.join(folder, name))
    os.mkfifo(os.path.join(folder, "pipe"))
    print(f"selfcheck: planted {len(EVIDENCE_LINKS)} links and a FIFO in {folder}", flush=True)


def main(argv: Sequence[str]) -> int:
    mode, args = (argv[0], list(argv[1:])) if argv else ("apis", [])
    try:
        if mode == "apis":
            TapClient().check_all()
        elif mode in ("egress-name", "egress-ip") and len(args) == 1:
            connect(args[0])
        elif mode == "egress-gateway" and not args:
            address = gateway()
            print(f"selfcheck: gateway is {address}", flush=True)
            connect(address, 22)
        elif mode == "egress-icmp" and len(args) == 1:
            ping(args[0])
        elif mode == "egress-broadcast" and not args:
            broadcast()
        elif mode == "raw-gateway" and not args:
            raw_to_gateway()
        elif mode == "evidence-links" and not args:
            plant_evidence(os.environ.get("LAB_EVIDENCE_DIR") or "/evidence")
        elif mode == "hang":
            while True:
                time.sleep(3600)
        elif mode == "fail":
            return 7
        elif mode == "docker" and args:
            check_docker(args)
        elif mode in (*WORKER_EGRESS, "docker-linger") and len(args) == 1:
            check_docker_egress(mode, args[0])
        else:
            print(f"selfcheck: unknown mode {' '.join(argv)!r}", file=sys.stderr)
            return 2
    except (Fail, OSError, ValueError, KeyError) as exc:
        print(f"selfcheck: FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"selfcheck: {mode}: passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
