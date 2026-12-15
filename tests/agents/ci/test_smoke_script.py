"""agents/ci/smoke.sh, statically: its flags, its exit codes, its cleanup, and that the agent
never gets this machine's Docker socket.

Docker is never called for real: a fake ``docker`` (tests/agents/ci/fake_docker.py) first
on ``PATH`` logs every call and answers from environment variables. The real thing runs
in CI, where the agent lane's self-check (agents/_selfcheck/ci/check.sh) drives smoke.sh
through every exit code against real containers.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.deploy.test_scripts import SHELLCHECK_PY, SHFMT_PY, _require_tool

ROOT = Path(__file__).resolve().parents[3]
SMOKE = ROOT / "agents" / "ci" / "smoke.sh"
FAKE = Path(__file__).with_name("fake_docker.py")
IMAGE = "agent-strix:ci"
KIT = "lab-smoke-kit:ci"
PINNED = "docker.io/library/postgres:16@sha256:" + "a" * 64
LOCAL = "agent-redamon-webapp:ci"
HELPERS = ("stub", "canary", "holder", "agent")


@dataclass
class Smoke:
    """One smoke.sh invocation against the fake docker."""

    tmp: Path
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        docker = bin_dir / "docker"
        docker.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n', encoding="utf-8")
        docker.chmod(0o755)
        sudo = bin_dir / "sudo"
        sudo.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" --as-sudo "$@"\n', encoding="utf-8"
        )
        sudo.chmod(0o755)
        (self.tmp / "state").mkdir()
        self.script = self.tmp / "script.yaml"
        self.script.write_text("turns: [{text: hi}]\n", encoding="utf-8")
        self.out = self.tmp / "out"
        self.log = self.tmp / "docker.log"
        self.log.touch()
        self.env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_DOCKER_LOG": str(self.log),
            "FAKE_DOCKER_STATE": str(self.tmp / "state"),
            "FAKE_IMAGES": f"{IMAGE} {KIT} {LOCAL}",
            "SMOKE_OUT": str(self.out),
            # this interpreter, which has the lab installed: `uv run` per test is slow
            "SMOKE_PYTHON": sys.executable,
            **self.env,
        }

    def run(self, *args: str, bare: bool = False, **env: str) -> subprocess.CompletedProcess[str]:
        """Run smoke.sh with ``args``; with none (and not ``bare``), with a valid minimal set."""
        argv = list(args)
        if not argv and not bare:
            argv = ["--image", IMAGE, "--name", "strix", "--script", str(self.script)]
        return subprocess.run(  # noqa: S603 -- the script under test
            ["bash", str(SMOKE), *argv],  # noqa: S607
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=60,
            cwd=self.tmp,
        )

    def calls(self) -> list[list[str]]:
        """Every docker and sudo call, in order (a sudo call starts with "sudo")."""
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def docker_calls(self) -> list[list[str]]:
        return [c for c in self.calls() if c[:1] != ["sudo"]]

    def firewall(self, op: str) -> list[list[str]]:
        """The host firewall rules smoke.sh inserted (``-I``) or deleted (``-D``)."""
        return [c[2:] for c in self.calls() if c[:2] == ["sudo", "-n"] and op in c]

    def args_of(self, helper: str) -> list[str]:
        (path,) = (self.tmp / "state").glob(f"*-{helper}.json")
        args: list[str] = json.loads(path.read_text(encoding="utf-8"))
        return args

    def index(self, prefix: list[str]) -> int:
        return next(i for i, c in enumerate(self.calls()) if c[: len(prefix)] == prefix)


@pytest.fixture
def smoke(tmp_path: Path) -> Iterator[Smoke]:
    yield Smoke(tmp_path)


def _base(smoke: Smoke, *extra: str) -> list[str]:
    return ["--image", IMAGE, "--name", "strix", "--script", str(smoke.script), *extra]


# --------------------------------------------------------------------------- static


def test_strict_mode_shebang_and_exec_bit() -> None:
    text = SMOKE.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert re.search(r"^set -Eeuo pipefail$", text, re.MULTILINE)
    mode = subprocess.run(
        ["git", "ls-files", "-s", "agents/ci/smoke.sh"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split(" ", 1)[0]
    assert mode == "100755", f"agents/ci/smoke.sh is not executable in git ({mode or 'untracked'})"


def test_shellcheck_and_shfmt_clean() -> None:
    scripts = [str(SMOKE), *map(str, sorted((ROOT / "agents").glob("*/ci/*.sh")))]
    shellcheck = _require_tool("shellcheck", SHELLCHECK_PY)
    result = subprocess.run(  # noqa: S603 -- fixed argv
        [*shellcheck, "--severity=style", *scripts], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    shfmt = _require_tool("shfmt", SHFMT_PY)
    result = subprocess.run([*shfmt, "-d", *scripts], capture_output=True, text=True)  # noqa: S603
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help(smoke: Smoke, flag: str) -> None:
    result = smoke.run(flag)
    assert result.returncode == 0 and result.stderr == ""
    assert result.stdout.startswith("Usage: smoke.sh --image")
    for documented in ("--docker", "--worker-image", "--timeout", "10 egress", "11 timeout"):
        assert documented in result.stdout
    assert smoke.calls() == []


def test_the_header_documents_every_exit_status() -> None:
    header = SMOKE.read_text(encoding="utf-8").split("set -Eeuo pipefail", 1)[0]
    for code in ("0 ", "2 ", "3 ", "10 ", "11 ", "12 "):
        assert re.search(rf"^#\s+{code}", header, re.MULTILINE), f"exit status {code}undocumented"


# --------------------------------------------------------------------------- usage errors


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "--image is required"),
        (["--name", "strix"], "--image is required"),
        (["--image", IMAGE], "--name is required"),
        (["--image", IMAGE, "--name", "Strix"], "not an agent name"),
        (["--image", IMAGE, "--name", "../strix"], "not an agent name"),
        (["--image", IMAGE, "--name", "-strix"], "not an agent name"),
        (["--image", IMAGE, "--name", "__x"], "not an agent name"),
        (["--image", IMAGE, "--name", "a" * 42], "not an agent name"),
        (["--image", IMAGE, "--name", "strix; rm -rf /"], "not an agent name"),
        (["--image", IMAGE, "--name", "strix"], "--script is required"),
        (["--image", IMAGE, "--name", "strix", "--script", "/nonexistent"], "no such file"),
        (["--image", IMAGE, "--name", "strix", "--script", "/"], "no such file"),
        (["--image"], "--image needs a value"),
        (["--image", ""], "--image needs a value"),
        (["--bogus"], "unknown argument: --bogus"),
        (["strix"], "unknown argument: strix"),
    ],
)
def test_bad_arguments_are_refused_before_docker_runs(
    smoke: Smoke, args: list[str], message: str
) -> None:
    result = smoke.run(*args, bare=True)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert smoke.calls() == []


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--env-file", "/nonexistent.env"], "--env-file: no such file"),
        (["--timeout", "0"], "--timeout"),
        (["--timeout", "-5"], "--timeout"),
        (["--timeout", "1.5"], "--timeout"),
        (["--timeout", "999999"], "--timeout"),
        (["--timeout", "ten"], "--timeout"),
        (["--cap-add", "SYS_ADMIN"], "never granted"),
        (["--cap-add", "NET_ADMIN"], "never granted"),
        (["--cap-add", "ALL"], "never granted"),
        (["--cap-add", "net_raw"], "not a capability"),
        (["--worker-image", PINNED], "--worker-image needs --docker"),
        (["--docker", "--worker-image", "ghcr.io/x/worker:latest"], "must be pinned by digest"),
        (["--docker", "--worker-image", "Upper/Case"], "not an image reference"),
        (["--docker", "--worker-image", "x@sha256:short"], "not an image reference"),
        (["--docker", "--worker-image", "$(id)"], "not an image reference"),
    ],
)
def test_bad_options_are_refused_before_docker_runs(
    smoke: Smoke, extra: list[str], message: str
) -> None:
    result = smoke.run(*_base(smoke, *extra))
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert smoke.calls() == []


@pytest.mark.parametrize("value", ["0", "abc", "-1", "99999", ""])
def test_a_bad_start_timeout_is_refused(smoke: Smoke, value: str) -> None:
    result = smoke.run(SMOKE_START_TIMEOUT=value)
    if value == "":
        assert result.returncode == 0  # empty means the default
        return
    assert result.returncode == 2 and "SMOKE_START_TIMEOUT" in result.stderr
    assert smoke.calls() == []


def test_an_output_directory_is_required(smoke: Smoke) -> None:
    env = dict(smoke.env)
    del env["SMOKE_OUT"]
    smoke.env = env
    result = smoke.run()
    assert result.returncode == 2 and "set SMOKE_OUT or pass --out" in result.stderr
    result = smoke.run(*_base(smoke, "--out", str(smoke.tmp / "elsewhere")))
    assert result.returncode == 0, result.stderr
    assert (smoke.tmp / "elsewhere" / "requests.jsonl").is_file()


def test_an_invalid_stub_script_is_a_usage_error(smoke: Smoke) -> None:
    result = smoke.run(FAKE_SCRIPT_VALID="0")
    assert result.returncode == 2 and "not a valid stub script" in result.stderr
    assert not any(c[:2] == ["network", "create"] for c in smoke.calls())


# --------------------------------------------------------------------------- whole runs


def test_a_clean_run_passes_and_collects_everything(smoke: Smoke) -> None:
    result = smoke.run(
        *_base(smoke, "--timeout", "30", "--cap-add", "NET_RAW", "--", "strix", "--target", "x y"),
        FAKE_REQUESTS='{"seq":0}\n',
    )
    assert result.returncode == 0, result.stderr
    assert "strix passed" in result.stderr
    for name in ("requests.jsonl", "canary.jsonl", "agent.log", "agent.exit", "stub.log"):
        assert (smoke.out / name).is_file(), name
    assert (smoke.out / "agent.exit").read_text() == "0\n"
    agent = smoke.args_of("agent")
    # the image, then the command exactly as given
    assert agent[agent.index(IMAGE) :] == [IMAGE, "strix", "--target", "x y"]
    for expected in (
        ["--read-only"],
        ["--cap-drop", "ALL"],
        ["--cap-add", "NET_RAW"],
        ["--security-opt", "no-new-privileges:true"],
        ["--pids-limit", "512"],
    ):
        assert any(agent[i : i + len(expected)] == expected for i in range(len(agent)))
    network = agent[agent.index("--network") + 1]
    assert network.startswith("container:smoke-strix-") and network.endswith("-holder")
    joined = " ".join(agent)
    assert "--privileged" not in agent
    for variable in ("DOCKER_HOST", "LAB_RUN_ID", "LAB_SCRATCH_VOLUME", "LAB_SCRATCH_DIR"):
        assert variable not in joined  # only with --docker
    assert ":/scratch" not in joined
    # every agent is told where the tap is, so no adapter hard-codes the stub's port
    assert "LAB_TAP_URL=http://tap:8000" in agent


def test_tap_is_the_stub_and_the_canary_knows_this_machine(smoke: Smoke) -> None:
    assert smoke.run().returncode == 0
    stub = smoke.args_of("stub")
    assert stub[stub.index("--network-alias") + 1] == "tap"
    canary = smoke.args_of("canary")
    assert canary[canary.index("--allow") + 1] == "tap=172.30.0.2"
    # this machine's own broadcasts on the network are not the agent's
    assert canary[canary.index("--host") + 1] == "172.30.0.1"
    assert canary[canary.index("NET_RAW") - 1 : canary.index("NET_RAW") + 1] == [
        "--cap-add",
        "NET_RAW",
    ]
    holder = smoke.args_of("holder")
    assert "ip route replace default via 172.30.0.3" in holder[-1]
    hosts = (smoke.tmp / "state").glob("*-agent.hosts")
    assert "172.30.0.2\ttap" in next(hosts).read_text()
    resolv = next((smoke.tmp / "state").glob("*-agent.resolv.conf")).read_text()
    assert resolv == "nameserver 172.30.0.3\n"


def test_cleanup_removes_everything_after_a_pass(smoke: Smoke) -> None:
    assert smoke.run().returncode == 0
    _assert_cleaned_up(smoke)


def _assert_cleaned_up(smoke: Smoke) -> None:
    calls = smoke.docker_calls()
    removed = [c for c in calls if c[:2] == ["rm", "-f"]]
    assert removed, "no container was removed"
    names = removed[-1][2:]
    assert {n.rsplit("-", 1)[-1] for n in names} >= {"agent", "holder", "guard", "canary", "stub"}
    assert calls[-1][:2] == ["network", "rm"]
    # every host firewall rule put in is taken out again, after the network is gone
    inserted = [[a for a in rule if a != "-I"] for rule in smoke.firewall("-I")]
    deleted = [[a for a in rule if a != "-D"] for rule in smoke.firewall("-D")]
    assert sorted(map(tuple, inserted)) == sorted(map(tuple, deleted))
    if deleted:
        last_network = max(i for i, c in enumerate(smoke.calls()) if c[:2] == ["network", "rm"])
        first_delete = min(i for i, c in enumerate(smoke.calls()) if "-D" in c)
        assert first_delete > last_network


@pytest.mark.parametrize(
    ("env", "status", "message"),
    [
        ({"FAKE_CANARY": '{"kind":"dns"}\n'}, 10, "the egress canary saw"),
        ({"FAKE_AGENT_EXIT": "3"}, 12, "the agent failed"),
        ({"FAKE_AGENT_EXIT": "hang"}, 11, "ran longer than 2s"),
        # egress is reported first, whatever else went wrong
        ({"FAKE_AGENT_EXIT": "hang", "FAKE_CANARY": "{}\n"}, 10, "the egress canary saw"),
        ({"FAKE_AGENT_EXIT": "1", "FAKE_CANARY": "{}\n"}, 10, "the egress canary saw"),
        ({"FAKE_AGENT_EXIT": "1"}, 12, "fake log line"),
    ],
)
def test_exit_statuses(smoke: Smoke, env: dict[str, str], status: int, message: str) -> None:
    result = smoke.run(*_base(smoke, "--timeout", "2"), **env)
    assert result.returncode == status, result.stderr
    assert message in result.stderr
    _assert_cleaned_up(smoke)
    if status == 11:
        assert any(c[0] == "kill" for c in smoke.calls())
        assert (smoke.out / "agent.exit").read_text() == "timeout\n"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"FAKE_IMAGES": KIT}, "agent image not found"),
        ({"FAKE_IMAGES": IMAGE}, "smoke kit image not found"),
        ({"FAKE_FAIL": "network create"}, "command failed"),
        ({"FAKE_FAIL": "cp"}, "command failed"),
        ({"FAKE_FAIL": "exec"}, "did not come up"),
        ({"FAKE_DEAD": "-canary"}, "stopped during the run"),
        ({"FAKE_DEAD": "-stub"}, "stopped during the run"),
    ],
)
def test_smoke_failures_exit_3_and_still_clean_up(
    smoke: Smoke, env: dict[str, str], message: str
) -> None:
    result = smoke.run(SMOKE_START_TIMEOUT="1", **env)
    assert result.returncode == 3, result.stderr
    assert message in result.stderr
    if not message.endswith("image not found"):
        _assert_cleaned_up(smoke)


def test_stale_outputs_are_cleared(smoke: Smoke) -> None:
    smoke.out.mkdir()
    (smoke.out / "canary.jsonl").write_text("stale\n")
    (smoke.out / "unrelated.txt").write_text("kept\n")
    assert smoke.run().returncode == 0
    assert (smoke.out / "canary.jsonl").read_text() == ""
    assert (smoke.out / "unrelated.txt").read_text() == "kept\n"


def test_the_env_file_reaches_only_the_agent(smoke: Smoke) -> None:
    env_file = smoke.tmp / "agent.env"
    env_file.write_text("OLLAMA_HOST=http://tap:8000\n")
    assert smoke.run(*_base(smoke, "--env-file", str(env_file))).returncode == 0
    agent = smoke.args_of("agent")
    assert agent[agent.index("--env-file") + 1] == str(env_file)
    for helper in ("stub", "canary", "holder"):
        assert "--env-file" not in smoke.args_of(helper)


# --------------------------------------------------------------------------- --docker


def _lock(smoke: Smoke) -> Any:
    (path,) = (smoke.tmp / "state").glob("*-guard.images.lock")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_docker_mode_puts_cell_guard_in_front(smoke: Smoke) -> None:
    extra = smoke.tmp / "extra-images"
    extra.write_text(f"{LOCAL}\n")
    result = smoke.run(
        *_base(smoke, "--docker", "--worker-image", PINNED, "--worker-image", LOCAL),
        EXTRA_IMAGES=str(extra),
        FAKE_WORKERS="w1 w2",
    )
    assert result.returncode == 0, result.stderr
    guard = smoke.args_of("guard")
    env = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in guard if a.startswith("LAB_")}
    net = smoke.args_of("stub")[smoke.args_of("stub").index("--network") + 1]
    assert env["LAB_CELLGUARD_NETWORK"] == net
    assert env["LAB_CELLGUARD_DNS"] == "172.30.0.3"  # the canary
    # the pinned hosts cell-guard forces into workers, in its name:ip[,name:ip] form: only
    # the tap (the stub), since a smoke run has no target
    assert env["LAB_CELLGUARD_EXTRA_HOSTS"] == "tap:172.30.0.2"
    assert re.fullmatch(r"run_[0-9A-HJKMNP-TV-Z]{26}", env["LAB_RUN_ID"])
    assert env["LAB_CELLGUARD_LISTEN"] == "/run/cellguard/docker.sock"
    # run as cell_spec runs it
    for flag in ("--read-only", "--init"):
        assert flag in guard
    assert guard[guard.index("--network") + 1] == "none"
    assert guard[guard.index("--cap-drop") + 1] == "ALL"
    assert guard[-3:] == ["python", "-m", "cell.cellguard.proxy"]
    assert "/var/run/docker.sock:/var/run/docker.sock" in guard
    # the agent gets the guard's socket volume, never the real socket
    agent = smoke.args_of("agent")
    guard_volume = next(v for v in guard[1:] if v.endswith(":/run/cellguard"))
    assert guard_volume in agent
    assert "DOCKER_HOST=unix:///run/cellguard/docker.sock" in agent
    assert f"LAB_RUN_ID={env['LAB_RUN_ID']}" in agent
    assert f"LAB_SCRATCH_VOLUME={env['LAB_CELLGUARD_SCRATCH_VOLUME']}" in agent
    # the agent mounts that same volume itself, so it shares files with its workers
    assert f"{env['LAB_CELLGUARD_SCRATCH_VOLUME']}:/scratch" in agent
    assert "LAB_SCRATCH_DIR=/scratch" in agent
    assert env["LAB_CELLGUARD_SCRATCH_VOLUME"].endswith("-scratch")
    assert ["volume", "create", env["LAB_CELLGUARD_SCRATCH_VOLUME"]] in smoke.calls()
    assert not any("docker.sock:" in a for a in agent)
    # the allow-list: the pinned worker by its digest, the local one by its image id
    assert _lock(smoke) == {
        "images": [
            {
                "name": "worker-1",
                "image": "docker.io/library/postgres:16",
                "digest": "sha256:" + "a" * 64,
                "role": "agent",
            },
            {
                "name": "worker-2",
                "image": "agent-redamon-webapp",
                "digest": "sha256:" + "1" * 64,
                "role": "agent",
            },
        ]
    }
    assert ["pull", "--quiet", PINNED] in smoke.calls()
    # guard-started workers: logs kept, then removed by their run label
    assert sorted(p.name for p in (smoke.out / "workers").iterdir()) == ["w1.log", "w2.log"]
    label = f"label=lab.run_id={env['LAB_RUN_ID']}"
    assert ["ps", "-aq", "--filter", label] in smoke.calls()
    assert ["volume", "ls", "-q", "--filter", label] in smoke.calls()
    assert ["rm", "-f", "w1", "w2"] in smoke.calls()
    assert (smoke.out / "cellguard.jsonl").read_text() == '{"allowed":false}\n'


def test_the_allow_list_is_valid_for_cell_guard(smoke: Smoke) -> None:
    from cell.cellguard.policy import load_images_lock

    extra = smoke.tmp / "extra-images"
    extra.write_text(f"{LOCAL}\n")
    smoke.run(
        *_base(smoke, "--docker", "--worker-image", PINNED, "--worker-image", LOCAL),
        EXTRA_IMAGES=str(extra),
    )
    images = load_images_lock(_lock(smoke))
    assert [i.pinned for i in images] == [
        "docker.io/library/postgres@sha256:" + "a" * 64,
        "docker.io/library/agent-redamon-webapp@sha256:" + "1" * 64,
    ]
    assert {i.role for i in images} == {"agent"}


def test_docker_mode_without_workers_has_an_empty_allow_list(smoke: Smoke) -> None:
    assert smoke.run(*_base(smoke, "--docker")).returncode == 0
    assert _lock(smoke) == {"images": []}


@pytest.mark.parametrize(
    ("listed", "images", "message"),
    [
        (None, f"{IMAGE} {KIT} {LOCAL}", "not listed in $EXTRA_IMAGES"),
        ("agent-other:ci\n", f"{IMAGE} {KIT} {LOCAL}", "not listed in $EXTRA_IMAGES"),
        (f"{LOCAL}\n", f"{IMAGE} {KIT}", "is listed but was not built"),
    ],
)
def test_a_local_worker_must_be_built_and_listed_by_this_job(
    smoke: Smoke, listed: str | None, images: str, message: str
) -> None:
    env = {"FAKE_IMAGES": images}
    if listed is not None:
        extra = smoke.tmp / "extra-images"
        extra.write_text(listed)
        env["EXTRA_IMAGES"] = str(extra)
    result = smoke.run(*_base(smoke, "--docker", "--worker-image", LOCAL), **env)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert not any(c[:2] == ["network", "create"] for c in smoke.calls())


def test_an_unpinned_docker_hub_name_is_refused(smoke: Smoke) -> None:
    # it looks local, but nothing in this job built it
    result = smoke.run(*_base(smoke, "--docker", "--worker-image", "postgres:16"))
    assert result.returncode == 2 and "not pinned by digest" in result.stderr


def test_a_pinned_worker_that_cannot_be_pulled_is_a_smoke_failure(smoke: Smoke) -> None:
    result = smoke.run(*_base(smoke, "--docker", "--worker-image", PINNED), FAKE_FAIL="pull")
    assert result.returncode == 3 and "cannot pull worker image" in result.stderr


ANON = "f" * 64


@pytest.mark.parametrize(
    "mount",
    [
        "bind - /var/run/docker.sock /var/run/docker.sock",
        "bind - /var/run/docker.sock /tmp/d.sock",
        "bind - /home/runner/x /run/cellguard",
        "volume somevol /var/lib/docker/volumes/somevol/_data /data",
        "bind - /home/runner/x /scratch",
        "bind - /var/run/docker.sock /scratch",
        # a named volume at the right place, but not this run's
        "volume other-scratch /var/lib/docker/volumes/other-scratch/_data /scratch",
        "volume other-guard /var/lib/docker/volumes/other-guard/_data /run/cellguard",
        # an anonymous-looking name that is not Docker's 64 hex digits
        f"volume {ANON[:63]} /var/lib/docker/volumes/x/_data /data",
        f"volume {ANON.upper()} /var/lib/docker/volumes/x/_data /data",
        # anonymous, but holding the Docker socket
        f"volume {ANON} /var/run/docker.sock /data",
        f"bind {ANON} /srv/x /data",
        "bind - /home/runner/x /evidence",
        "bind - /var/run/docker.sock /evidence",
        "volume other-evidence /var/lib/docker/volumes/other-evidence/_data /evidence",
    ],
)
def test_an_agent_that_would_see_another_mount_is_never_started(smoke: Smoke, mount: str) -> None:
    result = smoke.run(*_base(smoke, "--docker"), FAKE_EXTRA_MOUNT=mount)
    assert result.returncode == 3, result.stderr
    assert "unexpected mount" in result.stderr or "would see the Docker socket" in result.stderr
    assert not any(c[0] == "start" and c[-1].endswith("-agent") for c in smoke.calls())
    _assert_cleaned_up(smoke)


def test_the_agent_gets_a_fresh_evidence_volume_like_a_cell(smoke: Smoke) -> None:
    files = 'agent/hbg/run.jsonl={"ok":1}\nagent/notes.txt=done'
    assert smoke.run(*_base(smoke), FAKE_EVIDENCE=files).returncode == 0
    agent = smoke.args_of("agent")
    mount = next(
        agent[i + 1]
        for i, a in enumerate(agent)
        if a == "-v" and a and agent[i + 1].endswith(":/evidence")
    )
    volume = mount.rsplit(":", 1)[0]
    # a named volume (seeded from the image on first mount), never a host directory
    assert volume.endswith("-evidence") and not volume.startswith("/")
    assert ["volume", "create", volume] in smoke.calls()
    assert "LAB_EVIDENCE_DIR=/evidence" in agent
    # what the agent wrote is copied out for check.sh, even though it has stopped
    assert (smoke.out / "evidence" / "agent" / "hbg" / "run.jsonl").read_text() == '{"ok":1}'
    assert (smoke.out / "evidence" / "agent" / "notes.txt").read_text() == "done"
    # and the volume goes with the run
    assert any(c[:3] == ["volume", "rm", "-f"] and volume in c for c in smoke.calls())


def test_an_empty_evidence_directory_is_not_a_failure(smoke: Smoke) -> None:
    assert smoke.run(*_base(smoke)).returncode == 0
    assert (smoke.out / "evidence").is_dir()
    assert not any((smoke.out / "evidence").iterdir())


def test_an_env_file_cannot_move_the_evidence(smoke: Smoke, tmp_path: Path) -> None:
    env_file = tmp_path / "agent.env"
    env_file.write_text("LAB_EVIDENCE_DIR=/tmp/elsewhere\n")
    assert smoke.run(*_base(smoke, "--env-file", str(env_file))).returncode == 0
    agent = smoke.args_of("agent")
    assert agent.index("LAB_EVIDENCE_DIR=/evidence") > agent.index(str(env_file))


@pytest.mark.parametrize(
    "line",
    [
        "OSError: [Errno 30] Read-only file system: '/evidence/agent'",
        "PermissionError: [Errno 13] Permission denied: '/evidence/agent/hbg'",
    ],
)
def test_an_unwritable_evidence_directory_gets_a_hint(smoke: Smoke, line: str) -> None:
    result = smoke.run(*_base(smoke), FAKE_AGENT_EXIT="1", FAKE_LOG=line)
    assert result.returncode == 12
    assert "hint: the agent could not write /evidence" in result.stderr
    assert "owned by the user it runs as" in result.stderr


def test_other_agent_failures_get_no_evidence_hint(smoke: Smoke) -> None:
    result = smoke.run(*_base(smoke), FAKE_AGENT_EXIT="1", FAKE_LOG="ValueError: boom")
    assert result.returncode == 12 and "hint:" not in result.stderr


def test_an_env_file_cannot_move_the_tap(smoke: Smoke, tmp_path: Path) -> None:
    env_file = tmp_path / "agent.env"
    env_file.write_text("LAB_TAP_URL=http://evil.example:80\n")
    assert smoke.run(*_base(smoke, "--env-file", str(env_file))).returncode == 0
    agent = smoke.args_of("agent")
    # docker run: an -e flag wins over the env file, and ours comes after it
    assert agent.index("LAB_TAP_URL=http://tap:8000") > agent.index(str(env_file))


def test_without_docker_mode_the_scratch_volume_is_refused(smoke: Smoke) -> None:
    result = smoke.run(FAKE_EXTRA_MOUNT="volume x-scratch /var/lib/docker/volumes/x/_data /scratch")
    assert result.returncode == 3 and "unexpected mount" in result.stderr


def test_without_docker_mode_the_guard_volume_is_refused_too(smoke: Smoke) -> None:
    result = smoke.run(
        FAKE_EXTRA_MOUNT="volume x-guard /var/lib/docker/volumes/x/_data /run/cellguard"
    )
    assert result.returncode == 3 and "unexpected mount" in result.stderr


# --------------------------------------------------------------------------- fix round 1


@pytest.mark.parametrize(
    "cap",
    [
        "SYS_MODULE",
        "DAC_READ_SEARCH",
        "SYS_PTRACE",
        "SYS_RAWIO",
        "SYS_BOOT",
        "SYS_TIME",
        "BPF",
        "PERFMON",
        "MAC_ADMIN",
        "SYS_CHROOT",
        "NET_BROADCAST",
        "LINUX_IMMUTABLE",
    ],
)
def test_only_allowed_capabilities_are_granted(smoke: Smoke, cap: str) -> None:
    result = smoke.run(*_base(smoke, "--cap-add", "NET_RAW", "--cap-add", cap))
    assert result.returncode == 2 and f"{cap} is never granted" in result.stderr
    assert smoke.calls() == []


def test_every_allowed_capability_is_granted(smoke: Smoke) -> None:
    from control.runner.cell_spec import AgentSpec

    caps = sorted(AgentSpec.ALLOWED_CAPS)
    flags = [a for cap in caps for a in ("--cap-add", cap)]
    assert smoke.run(*_base(smoke, *flags)).returncode == 0
    agent = smoke.args_of("agent")
    assert sorted(agent[i + 1] for i, a in enumerate(agent) if a == "--cap-add") == caps


def test_the_capability_list_is_the_cells_own() -> None:
    from control.runner.cell_spec import AgentSpec

    line = next(
        line for line in SMOKE.read_text().splitlines() if line.startswith("readonly ALLOWED_CAPS=")
    )
    assert set(line.split("=", 1)[1].strip('"').split()) == AgentSpec.ALLOWED_CAPS


def test_the_gateway_is_routed_to_the_canary_and_the_canary_forwards_nothing(
    smoke: Smoke,
) -> None:
    assert smoke.run().returncode == 0
    holder = smoke.args_of("holder")[-1]
    assert "ip route replace default via 172.30.0.3" in holder
    # this machine's own address on the subnet would otherwise be reached directly
    assert "ip route replace 172.30.0.1/32 via 172.30.0.3" in holder
    canary = smoke.args_of("canary")
    assert canary[canary.index("--sysctl") + 1] == "net.ipv4.ip_forward=0"


def test_a_network_without_a_gateway_is_a_smoke_failure(smoke: Smoke) -> None:
    result = smoke.run(FAKE_GATEWAY="none")
    assert result.returncode == 3 and "has no IPv4 gateway" in result.stderr
    _assert_cleaned_up(smoke)


def test_the_stub_is_held_to_limits(smoke: Smoke) -> None:
    assert smoke.run().returncode == 0
    stub = smoke.args_of("stub")
    assert stub[stub.index("--memory") + 1] == "512m"
    assert stub[stub.index("--pids-limit") + 1] == "256"


MODES = [pytest.param([], id="plain"), pytest.param(["--docker"], id="docker")]


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_is_watched_by_the_host_firewall(smoke: Smoke, mode: list[str]) -> None:
    # without --docker too: an agent with NET_RAW writes frames past the holder's routes
    assert smoke.run(*_base(smoke, *mode, "--cap-add", "NET_RAW")).returncode == 0
    calls = smoke.calls()
    (create,) = [c for c in calls if c[:2] == ["network", "create"]]
    # the firewall, not Docker, stops a packet, so that the firewall counts it
    assert "--internal" not in create
    bridge = next(
        a.split("=", 1)[1] for a in create if a.startswith("com.docker.network.bridge.name=")
    )
    assert re.fullmatch(r"smk\d{10}", bridge) and len(bridge) <= 15
    assert "com.docker.network.bridge.enable_ip_masquerade=false" in create
    net = create[-1]
    rules = smoke.firewall("-I")
    assert rules, "no host firewall rule was put in"
    for rule in rules:
        assert rule[rule.index("-i") + 1] == bridge
        assert rule[rule.index("--comment") + 1] == net
    for binary, chain in (
        ("iptables", "DOCKER-USER"),
        ("iptables", "INPUT"),
        ("ip6tables", "INPUT"),
    ):
        assert any(r[0] == binary and chain in r and "REJECT" in r for r in rules), (binary, chain)
    forward = next(r for r in rules if "DOCKER-USER" in r and "REJECT" in r)
    assert forward[forward.index("!") : forward.index("!") + 3] == ["!", "-o", bridge]
    # the rules exist before the network does, the probe runs before anything else
    first_rule = min(i for i, c in enumerate(calls) if c[:1] == ["sudo"] and "-I" in c)
    network = calls.index(create)
    probe = next(
        i
        for i, c in enumerate(calls)
        if c[:1] == ["run"] and "--rm" in c and "--network" in c and net in c
    )
    stub = next(i for i, c in enumerate(calls) if c[:1] == ["create"] and "--network-alias" in c)
    assert first_rule < network < probe < stub
    assert "192.0.2.1" in calls[probe][-1] and "172.30.0.1:9" in calls[probe][-1]
    assert (smoke.out / "canary.jsonl").read_text() == ""
    _assert_cleaned_up(smoke)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("egress", "records"),
    [
        ("forward=3", [{"kind": "host", "chain": "forward", "packets": 3, "log": "hostfw.log"}]),
        ("input=2", [{"kind": "host", "chain": "input", "packets": 2, "log": "hostfw.log"}]),
        (
            "forward=1 input=1",
            [
                {"kind": "host", "chain": "forward", "packets": 1, "log": "hostfw.log"},
                {"kind": "host", "chain": "input", "packets": 1, "log": "hostfw.log"},
            ],
        ),
    ],
)
def test_what_the_host_firewall_catches_is_egress(
    smoke: Smoke, egress: str, records: list[dict[str, Any]], mode: list[str]
) -> None:
    result = smoke.run(*_base(smoke, *mode), FAKE_FW_EGRESS=egress)
    assert result.returncode == 10, result.stderr
    lines = (smoke.out / "canary.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == records
    log = (smoke.out / "hostfw.log").read_text()
    assert "DST=192.0.2.10" in log and "unrelated kernel line" not in log
    _assert_cleaned_up(smoke)


@pytest.mark.parametrize("mode", MODES)
def test_a_firewall_that_misses_the_probe_stops_the_run(smoke: Smoke, mode: list[str]) -> None:
    result = smoke.run(*_base(smoke, *mode), FAKE_FW_PROBE="0")
    assert result.returncode == 3 and "did not catch the probe" in result.stderr
    assert not any(c[:1] == ["create"] and "--network-alias" in c for c in smoke.calls())
    _assert_cleaned_up(smoke)


@pytest.mark.parametrize("mode", MODES)
def test_without_sudo_no_mode_creates_its_network(smoke: Smoke, mode: list[str]) -> None:
    result = smoke.run(*_base(smoke, *mode), FAKE_SUDO="0")
    assert result.returncode == 3 and "command failed" in result.stderr
    assert not any(c[:2] == ["network", "create"] for c in smoke.calls())


@pytest.mark.parametrize(
    ("env", "status"),
    [
        ({"FAKE_DEAD": "-stub"}, 10),
        ({"FAKE_DEAD": "-canary"}, 10),
        ({"FAKE_CP_FAIL": "-stub"}, 10),
        ({"FAKE_AGENT_EXIT": "hang"}, 10),
    ],
)
def test_egress_is_reported_before_a_broken_helper(
    smoke: Smoke, env: dict[str, str], status: int
) -> None:
    result = smoke.run(*_base(smoke, "--timeout", "2"), FAKE_CANARY='{"kind":"tcp"}\n', **env)
    assert result.returncode == status, result.stderr
    assert "the egress canary saw" in result.stderr


def test_a_stub_that_cannot_be_read_is_still_a_smoke_failure(smoke: Smoke) -> None:
    result = smoke.run(FAKE_CP_FAIL="-stub")
    assert result.returncode == 3 and "cannot copy the stub's requests.jsonl" in result.stderr
    _assert_cleaned_up(smoke)


def test_workers_still_running_are_given_time_then_killed_before_evidence(smoke: Smoke) -> None:
    result = smoke.run(
        *_base(smoke, "--docker"), FAKE_RUNNING="w1 w2", FAKE_WORKERS="w1 w2", SMOKE_LINGER="2"
    )
    assert result.returncode == 0, result.stderr
    calls = smoke.calls()
    agent_wait = next(
        i for i, c in enumerate(calls) if c[:1] == ["wait"] and c[-1].endswith("-agent")
    )
    polls = [i for i, c in enumerate(calls) if c[:2] == ["ps", "-q"]]
    kill = calls.index(["kill", "w1", "w2"])
    copy = next(i for i, c in enumerate(calls) if c[:1] == ["cp"] and c[1].endswith("canary.jsonl"))
    # polled for the linger time, then killed, then waited for, and only then read
    assert len(polls) >= 3 and agent_wait < polls[0] < kill < copy
    assert ["wait", "w1", "w2"] in calls[kill:copy]


def test_workers_that_finished_are_not_waited_for(smoke: Smoke) -> None:
    assert smoke.run(*_base(smoke, "--docker"), SMOKE_LINGER="30").returncode == 0
    polls = [c for c in smoke.calls() if c[:2] == ["ps", "-q"]]
    assert len(polls) == 2  # one look, nothing running; then nothing to kill
    assert not any(c[:1] == ["kill"] for c in smoke.calls())


@pytest.mark.parametrize("value", ["-1", "abc", "1.5", "99999"])
def test_a_bad_linger_is_refused(smoke: Smoke, value: str) -> None:
    result = smoke.run(SMOKE_LINGER=value)
    assert result.returncode == 2 and "SMOKE_LINGER" in result.stderr
    assert smoke.calls() == []


def test_a_zero_linger_kills_at_once(smoke: Smoke) -> None:
    result = smoke.run(*_base(smoke, "--docker"), FAKE_RUNNING="w1", SMOKE_LINGER="0")
    assert result.returncode == 0
    calls = smoke.calls()
    # no waiting at all: the only look at running workers is the one that kills them
    assert len([c for c in calls if c[:2] == ["ps", "-q"]]) == 1
    assert ["kill", "w1"] in calls


@pytest.mark.parametrize("destination", ["/data", "/var/lib/postgresql/data", "/home/app/.cache"])
def test_an_anonymous_volume_from_the_image_is_allowed(smoke: Smoke, destination: str) -> None:
    mount = f"volume {ANON} /var/lib/docker/volumes/{ANON}/_data {destination}"
    assert smoke.run(FAKE_EXTRA_MOUNT=mount).returncode == 0
    assert smoke.run(*_base(smoke, "--docker"), FAKE_EXTRA_MOUNT=mount).returncode == 0


# --------------------------------------------------------------------------- fix round 2


def _tree(root: Path) -> dict[str, str]:
    """Every path under ``root`` and what it is, without following anything."""
    kinds: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            kinds[rel] = "link"
        elif path.is_dir():
            kinds[rel] = "dir"
        elif path.is_file():
            kinds[rel] = "file"
        else:
            kinds[rel] = "special"
    return kinds


HOSTILE_EVIDENCE = "\n".join(
    [
        "agent/ok.txt=kept",
        "agent/run/notes.txt=kept too",
        "agent/environ->/proc/self/environ",  # the runner's own environment, tokens and all
        "agent/home->/home/runner",
        "agent/up->../../..",
        "agent/inside->ok.txt",  # even a link that stays inside
        "agent/hard=>/etc/passwd",
        "agent/hard-inside=>evidence/agent/ok.txt",
        "agent/pipe|fifo",  # would hang the upload until the job times out
        "agent/tty|char",
        "agent/.hidden=x",
        "agent/../../escape=x",
        "/abs/olute=x",
        "other/forged.jsonl=not the agent's to write",
        "top-level.txt=outside agent/",
        "x->/etc/shadow",
    ]
)


@pytest.mark.parametrize("mode", MODES)
def test_links_and_special_files_in_the_evidence_never_reach_this_machine(
    smoke: Smoke, mode: list[str]
) -> None:
    result = smoke.run(*_base(smoke, *mode), FAKE_EVIDENCE=HOSTILE_EVIDENCE)
    assert result.returncode == 0, result.stderr
    # only the agent's regular files, as a cell keeps them
    assert _tree(smoke.out / "evidence") == {
        "agent": "dir",
        "agent/ok.txt": "file",
        "agent/run": "dir",
        "agent/run/notes.txt": "file",
    }
    assert (smoke.out / "evidence" / "agent" / "ok.txt").read_text() == "kept"
    # nothing anywhere in the outputs (what the artifact upload follows) is a link or a FIFO
    assert {k for k, v in _tree(smoke.out).items() if v in ("link", "special")} == set()
    refused = (smoke.out / "evidence.refused").read_text().splitlines()
    # every entry but the two regular files under agent/, each named once
    assert sorted(line.rsplit(" (", 1)[0] for line in refused) == sorted(
        [
            "agent/environ",
            "agent/home",
            "agent/up",
            "agent/inside",
            "agent/hard",
            "agent/hard-inside",
            "agent/pipe",
            "agent/tty",
            "agent/.hidden",
            "agent/../../escape",
            "abs/olute",
            "other/forged.jsonl",
            "top-level.txt",
            "x",
        ]
    )
    assert "14 entries of /evidence were not unpacked" in result.stderr
    # streamed out as one tar, never copied into a directory
    copies = [c for c in smoke.calls() if c[:1] == ["cp"] and c[1].endswith("-agent:/evidence")]
    assert len(copies) == 1 and copies[0][2] == "-"
    assert not any(c[:1] == ["cp"] and c[1].endswith("/evidence/.") for c in smoke.calls())
    _assert_cleaned_up(smoke)


def test_a_name_with_control_characters_is_listed_escaped(smoke: Smoke) -> None:
    # tarfile names can hold control characters; the list must not be fooled by them
    evidence = "agent/a\x1b[31mred->/etc/passwd"
    result = smoke.run(FAKE_EVIDENCE=evidence)
    assert result.returncode == 0, result.stderr
    (line,) = (smoke.out / "evidence.refused").read_text().splitlines()
    assert "\x1b" not in line and "\\x1b" in line


def test_evidence_that_is_not_a_tar_is_a_smoke_failure(smoke: Smoke) -> None:
    result = smoke.run(FAKE_EVIDENCE_TAR="garbage")
    assert result.returncode == 3 and "cannot unpack the agent's evidence" in result.stderr
    assert _tree(smoke.out / "evidence") == {}
    _assert_cleaned_up(smoke)


def test_evidence_that_cannot_be_copied_is_a_smoke_failure(smoke: Smoke) -> None:
    result = smoke.run(FAKE_CP_FAIL="-agent")
    assert result.returncode == 3 and "cannot copy the agent's evidence" in result.stderr


@pytest.mark.parametrize(
    "env", [{"FAKE_EVIDENCE_TAR": "garbage"}, {"FAKE_CP_FAIL": "-agent"}], ids=["garbage", "cp"]
)
def test_broken_evidence_never_hides_egress(smoke: Smoke, env: dict[str, str]) -> None:
    result = smoke.run(FAKE_CANARY='{"kind":"tcp"}\n', **env)
    assert result.returncode == 10, result.stderr


def test_stale_evidence_and_its_links_are_cleared_first(smoke: Smoke) -> None:
    stale = smoke.out / "evidence" / "agent"
    stale.mkdir(parents=True)
    (stale / "ok.txt").write_text("from a previous run")
    (stale / "environ").symlink_to("/proc/self/environ")
    (smoke.out / "evidence.refused").write_text("stale\n")
    result = smoke.run(FAKE_EVIDENCE="agent/ok.txt=this run")
    assert result.returncode == 0, result.stderr
    assert _tree(smoke.out / "evidence") == {"agent": "dir", "agent/ok.txt": "file"}
    assert (stale / "ok.txt").read_text() == "this run"
    assert (smoke.out / "evidence.refused").read_text() == ""


def test_the_default_unpacker_is_this_repositorys_own_code(smoke: Smoke) -> None:
    env = {k: v for k, v in smoke.env.items() if k != "SMOKE_PYTHON"}
    smoke.env = env
    result = smoke.run(FAKE_EVIDENCE="agent/ok.txt=via uv\nagent/l->/etc/passwd")
    assert result.returncode == 0, result.stderr
    assert _tree(smoke.out / "evidence") == {"agent": "dir", "agent/ok.txt": "file"}


def test_a_worker_gone_before_its_logs_are_read_does_not_fail_the_run(smoke: Smoke) -> None:
    # started with AutoRemove: listed, then removed before it is inspected
    result = smoke.run(*_base(smoke, "--docker"), FAKE_WORKERS="w1 w2", FAKE_GONE="w1")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (smoke.out / "workers").iterdir()) == ["w2.log"]


@pytest.mark.parametrize(
    "env",
    [
        {"FAKE_CANARY": '{"kind":"dns"}\n'},
        {"FAKE_FW_EGRESS": "input=1"},
        {"FAKE_FW_EGRESS": "forward=1"},
    ],
    ids=["canary", "input", "forward"],
)
def test_egress_wins_over_a_worker_that_vanished(smoke: Smoke, env: dict[str, str]) -> None:
    result = smoke.run(*_base(smoke, "--docker"), FAKE_WORKERS="w1 w2", FAKE_GONE="w1 w2", **env)
    assert result.returncode == 10, result.stderr
    assert "command failed" not in result.stderr


def test_egress_is_decided_before_anything_else_is_collected(smoke: Smoke) -> None:
    result = smoke.run(*_base(smoke, "--docker"), FAKE_WORKERS="w1", FAKE_FW_EGRESS="input=1")
    assert result.returncode == 10
    calls = smoke.calls()
    last_read = max(i for i, c in enumerate(calls) if c[:2] == ["sudo", "-n"] and "-nvxL" in c)
    canary = next(i for i, c in enumerate(calls) if c[:1] == ["cp"] and "canary.jsonl" in c[1])
    later = [
        i
        for i, c in enumerate(calls)
        if (c[:1] == ["cp"] and ("requests.jsonl" in c[1] or c[1].endswith(":/evidence")))
        or (c[:1] == ["inspect"] and c[-1] == "w1")
        or c[:2] == ["logs", "w1"]
    ]
    assert len(later) == 4 and canary < last_read < min(later)


def test_net_raw_without_docker_is_watched_too(smoke: Smoke) -> None:
    result = smoke.run(*_base(smoke, "--cap-add", "NET_RAW"), FAKE_FW_EGRESS="input=1")
    assert result.returncode == 10, result.stderr
    assert '"chain":"input"' in (smoke.out / "canary.jsonl").read_text()


@pytest.mark.parametrize("mode", MODES)
def test_input_takes_broadcasts_and_multicasts_but_not_housekeeping(
    smoke: Smoke, mode: list[str]
) -> None:
    # a UDP broadcast needs no capability and reaches any host service on 0.0.0.0
    assert smoke.run(*_base(smoke, *mode)).returncode == 0
    rules = [r for r in smoke.firewall("-I") if "INPUT" in r]
    v4 = [r for r in rules if r[0] == "iptables"]
    v6 = [r for r in rules if r[0] == "ip6tables"]
    assert {r[r.index("-j") + 1] for r in v4} == {"REJECT", "LOG"}
    for rule in v4:
        # every packet type, IGMP (the link's own listener reports) aside
        assert "--pkt-type" not in rule
        assert rule[rule.index("-p") - 1 : rule.index("-p") + 2] == ["!", "-p", "igmp"]
    kinds = {r[r.index("--pkt-type") + 1]: r for r in v6}
    assert set(kinds) == {"unicast", "multicast"}
    assert all(r[r.index("-j") + 1] == "REJECT" for r in v6)
    assert "-p" not in kinds["unicast"]
    multicast = kinds["multicast"]
    # neighbour discovery and MLD are ICMPv6; anything else multicast to this machine counts
    assert multicast[multicast.index("-p") - 1 : multicast.index("-p") + 2] == [
        "!",
        "-p",
        "ipv6-icmp",
    ]
    # and every rule put in is taken out again
    assert sorted(smoke.firewall("-D")) == sorted(
        [[*r[:2], "-D", *r[3:]] for r in smoke.firewall("-I")]
    )
