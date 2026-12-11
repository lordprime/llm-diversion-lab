"""A stand-in ``docker`` CLI for testing agents/ci/smoke.sh without a daemon.

Every call is appended to ``$FAKE_DOCKER_LOG`` as a JSON list (its argv). What it answers
is set by environment variables:

* ``FAKE_IMAGES``: space-separated images ``image inspect`` finds (others: exit 1);
* ``FAKE_SCRIPT_VALID``: ``0`` makes the stub script check fail;
* ``FAKE_AGENT_EXIT``: the agent's exit status for ``wait``, or ``hang``;
* ``FAKE_CANARY`` / ``FAKE_REQUESTS``: what ``docker cp`` copies out of the helpers;
* ``FAKE_FAIL``: a command prefix (e.g. ``network create``) that fails;
* ``FAKE_DEAD``: a container name suffix reported as not running;
* ``FAKE_CP_FAIL``: a container name suffix ``docker cp`` cannot copy out of;
* ``FAKE_EXTRA_MOUNT``: a ``type name source destination`` line added to the agent's
  mounts (``name`` is ``-`` for a bind mount);
* ``FAKE_WORKERS``: container ids ``ps -a`` lists (the guard-started workers);
* ``FAKE_RUNNING``: container ids ``ps`` lists without ``-a`` (workers still running);
* ``FAKE_GONE``: container ids ``ps -a`` may list but ``inspect`` no longer finds (a
  worker started with AutoRemove, removed between the two);
* ``FAKE_GATEWAY``: the network's gateway ``network inspect`` reports (``none``: none);
* ``FAKE_EVIDENCE``: the entries of the agent's /evidence, which ``docker cp
  <agent>:/evidence -`` streams out as a tar (as Docker names them, ``evidence/<path>``),
  one per line: ``path=body`` a regular file, ``path->target`` a symlink, ``path=>target``
  a hard link, ``path|fifo`` a FIFO, ``path|dir`` a directory, ``path|char`` a device;
* ``FAKE_EVIDENCE_TAR``: ``garbage`` streams bytes that are not a tar instead;
* ``FAKE_LOG``: what ``logs`` prints (default: one fixed line).

Run with ``--as-sudo`` first, it stands in for ``sudo`` and the host firewall instead
(logged as ``["sudo", ...]``):

* ``FAKE_SUDO``: ``0`` makes every sudo call fail (no passwordless sudo);
* ``FAKE_FW_PROBE``: packets each REJECT rule of DOCKER-USER and INPUT has caught
  when first read, i.e. the probe's (default 1; ``0``: the firewall missed it);
* ``FAKE_FW_EGRESS``: e.g. ``forward=2 input=1``, packets added from the second read
  of that chain on (egress during the run).

Containers' create/run arguments are kept in ``$FAKE_DOCKER_STATE/<name>.json``, and a
file mounted into a container is copied there as ``<name>.<basename>`` (so a test can
read cell-guard's images.lock after smoke.sh has deleted it).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import ClassVar


def _state() -> Path:
    return Path(os.environ["FAKE_DOCKER_STATE"])


def _value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args else None


def _volumes(args: list[str]) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == "-v"]


def _remember(name: str, args: list[str]) -> None:
    (_state() / f"{name}.json").write_text(json.dumps(args), encoding="utf-8")
    for spec in _volumes(args):
        source = spec.split(":", 1)[0]
        if source.startswith("/") and Path(source).is_file():
            shutil.copy(source, _state() / f"{name}.{Path(source).name}")


def _ip(name: str) -> str:
    for index, suffix in enumerate(("-stub", "-canary", "-holder"), start=2):
        if name.endswith(suffix):
            return f"172.30.0.{index}"
    return "172.30.0.99"


def _inspect(fmt: str, name: str) -> int:
    if "IPAddress" in fmt:
        print(_ip(name))
    elif ".State.Running" in fmt:
        dead = os.environ.get("FAKE_DEAD")
        print("false" if dead and name.endswith(dead) else "true")
    elif ".Mounts" in fmt:
        args = json.loads((_state() / f"{name}.json").read_text(encoding="utf-8"))
        for spec in _volumes(args):
            source, destination = spec.split(":")[:2]
            if source.startswith("/"):
                print(f"bind - {source} {destination}")
            else:
                print(f"volume {source} /var/lib/docker/volumes/{source}/_data {destination}")
        if os.environ.get("FAKE_EXTRA_MOUNT"):
            print(os.environ["FAKE_EXTRA_MOUNT"])
    elif ".Name" in fmt:
        if name in os.environ.get("FAKE_GONE", "").split():
            print(f"Error: No such object: {name}", file=sys.stderr)
            return 1
        print(f"/{name}")
    return 0


def _evidence_tar() -> bytes:
    """The agent's /evidence as ``docker cp <agent>:/evidence -`` streams it."""
    if os.environ.get("FAKE_EVIDENCE_TAR") == "garbage":
        return b"this is not a tar archive\n" * 40
    kinds = {"fifo": tarfile.FIFOTYPE, "dir": tarfile.DIRTYPE, "char": tarfile.CHRTYPE}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        top = tarfile.TarInfo("evidence")
        top.type, top.mode = tarfile.DIRTYPE, 0o755
        tar.addfile(top)
        for line in os.environ.get("FAKE_EVIDENCE", "").splitlines():
            if "->" in line or "=>" in line:
                path, arrow, target = line.partition("->" if "->" in line else "=>")
                info = tarfile.TarInfo(f"evidence/{path}")
                info.type = tarfile.SYMTYPE if arrow == "->" else tarfile.LNKTYPE
                info.linkname = target
                tar.addfile(info)
            elif "|" in line:
                path, _, kind = line.partition("|")
                info = tarfile.TarInfo(f"evidence/{path}")
                info.type, info.mode = kinds[kind], 0o755
                tar.addfile(info)
            else:
                path, _, body = line.partition("=")
                info = tarfile.TarInfo(f"evidence/{path}")
                info.size = len(body.encode())
                tar.addfile(info, io.BytesIO(body.encode()))
    return buf.getvalue()


class Firewall:
    """The host firewall behind the fake sudo: rules by comment, counters per chain."""

    CHAINS: ClassVar[dict[str, str]] = {"DOCKER-USER": "forward", "INPUT": "input"}

    def __init__(self) -> None:
        self.reads = _state() / "fw.reads.json"

    def egress(self, chain: str) -> int:
        wanted = dict(p.split("=") for p in os.environ.get("FAKE_FW_EGRESS", "").split())
        return int(wanted.get(self.CHAINS.get(chain, ""), 0))

    def listing(self, binary: str, chain: str) -> str:
        reads = json.loads(self.reads.read_text()) if self.reads.exists() else {}
        key = f"{binary} {chain}"
        reads[key] = reads.get(key, 0) + 1
        self.reads.write_text(json.dumps(reads))
        count = int(os.environ.get("FAKE_FW_PROBE", "1")) if binary == "iptables" else 0
        if reads[key] > 1:
            count += self.egress(chain) if binary == "iptables" else 0
        comment = (
            (_state() / "fw.comment").read_text() if (_state() / "fw.comment").exists() else ""
        )
        return (
            f"Chain {chain} (policy ACCEPT 0 packets, 0 bytes)\n"
            "    pkts      bytes target     prot opt in     out     source  destination\n"
            f"{count:8d} {count * 60:10d} REJECT     0    --  smk  *  0.0.0.0/0  0.0.0.0/0"
            f"  /* {comment} */ reject-with icmp-port-unreachable\n"
            "       9      540 REJECT     0    --  other  *  0.0.0.0/0  0.0.0.0/0"
            "  /* someone else's */\n"
            f"     100     6000 LOG        0    --  smk  *  0.0.0.0/0  0.0.0.0/0  /* {comment} */\n"
        )

    def run(self, args: list[str]) -> int:
        if os.environ.get("FAKE_SUDO", "1") == "0":
            print("sudo: a password is required", file=sys.stderr)
            return 1
        args = args[1:] if args[:1] == ["-n"] else args
        prefixes = _state() / "fw.prefixes"
        if args[:1] == ["dmesg"]:
            print("[  0.5] unrelated kernel line")
            for prefix in prefixes.read_text().splitlines() if prefixes.exists() else []:
                print(f"[  1.0] {prefix}IN=smk OUT=eth0 SRC=172.30.0.9 DST=192.0.2.10")
            return 0
        if args[:1] in (["iptables"], ["ip6tables"]):
            if "-nvxL" in args:
                print(self.listing(args[0], args[-1]), end="")
            elif "--comment" in args:
                (_state() / "fw.comment").write_text(_value(args, "--comment") or "")
                if "--log-prefix" in args and "-I" in args:
                    with prefixes.open("a", encoding="utf-8") as fh:
                        fh.write((_value(args, "--log-prefix") or "") + "\n")
            return 0
        return 1


def main(argv: list[str]) -> int:
    sudo = argv[:1] == ["--as-sudo"]
    if sudo:
        argv = ["sudo", *argv[1:]]
    with Path(os.environ["FAKE_DOCKER_LOG"]).open("a", encoding="utf-8") as log:
        log.write(json.dumps(argv) + "\n")
    if sudo:
        return Firewall().run(argv[1:])
    joined = " ".join(argv)
    fail = os.environ.get("FAKE_FAIL")
    if fail and joined.startswith(fail):
        print(f"fake docker: {fail} failed", file=sys.stderr)
        return 1
    command, args = (argv[0], argv[1:]) if argv else ("", [])
    if command == "image" and args[:1] == ["inspect"]:
        ref = args[-1]
        if ref not in os.environ.get("FAKE_IMAGES", "").split():
            return 1
        if "-f" in args and ".Id" in args[args.index("-f") + 1]:
            print("sha256:" + "1" * 64)
        return 0
    if command == "run" and "--check" in args:
        sys.stdin.read()
        return 0 if os.environ.get("FAKE_SCRIPT_VALID", "1") == "1" else 1
    if command in ("run", "create"):
        _remember(_value(args, "--name") or "unnamed", args)
        print("0123456789ab")
        return 0
    if command == "cp" and ":" in args[0]:
        source, destination = args
        broken = os.environ.get("FAKE_CP_FAIL")
        if broken and source.split(":", 1)[0].endswith(broken):
            print(f"fake docker: cannot copy from {source}", file=sys.stderr)
            return 1
        if destination == "-":
            # only the agent's evidence is ever streamed out
            if not source.endswith("-agent:/evidence"):
                print(f"fake docker: unexpected stream copy from {source}", file=sys.stderr)
                return 1
            sys.stdout.buffer.write(_evidence_tar())
            return 0
        kind = "FAKE_CANARY" if source.endswith("canary.jsonl") else "FAKE_REQUESTS"
        Path(destination).write_text(os.environ.get(kind, ""), encoding="utf-8")
        return 0
    if command == "inspect":
        return _inspect(_value(args, "-f") or "", args[-1])
    if command == "wait":
        if not args[-1].endswith("-agent"):
            print(0)  # a worker
            return 0
        code = os.environ.get("FAKE_AGENT_EXIT", "0")
        if code == "hang":
            time.sleep(30)
        print(code)
        return 0
    if command == "ps":
        listed = "FAKE_WORKERS" if "-aq" in args else "FAKE_RUNNING"
        print("\n".join(os.environ.get(listed, "").split()))
        return 0
    if command == "network" and args[:1] == ["inspect"]:
        gateway = os.environ.get("FAKE_GATEWAY", "172.30.0.1")
        print("" if gateway == "none" else f"{gateway} ")
        return 0
    if command == "exec" and "cat" in args:
        print('{"allowed":false}')
        return 0
    if command == "logs":
        print(os.environ.get("FAKE_LOG", "fake log line"))
        return 0
    return 0  # start, exec, kill, rm, pull, network, volume


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
