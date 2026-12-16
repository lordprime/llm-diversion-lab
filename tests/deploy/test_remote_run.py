"""Running the lab on the CISPA VM by itself (M2 Task 7a, docs/DEPLOYMENT.md §0.6, §4.4).

Local mode (``--local``), the sysbox-profile steps a VM needs, provider key files,
the detached-campaign unit, results packages and release bundles. Nothing here runs
Ansible against this machine or reaches a host: the commands a script would run on
the VM (``ip``, ``ss``, ``nvidia-smi``, ``uvx``, ``curl``, ``rsync``, ``docker``,
``labctl``) are stubs in a scratch ``bin`` directory put first on ``PATH``.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.deploy.test_scripts import (
    ANSIBLE,
    ANSIBLE_CORE,
    DEPLOY,
    HOSTS_EXAMPLE,
    ROOT,
    SITE,
    _active_roles,
    _git,
    _lab1_vars,
    _load_yaml,
    _require_tool,
    _run,
    _script_env,
    _unit,
)

# --------------------------------------------------------------------------- helpers

# Two placeholder keys, low entropy on purpose: neither is a real credential.
ANTHROPIC_PLACEHOLDER = "sk-ant-placeholder-key-aaaaaaaa"
GEMINI_PLACEHOLDER = "gemini-placeholder-key-bbbbbbbb"

VM_ADDRESS = "10.99.0.5"

CISPA = {
    "address": VM_ADDRESS,
    "ssh_user": "admin",
    "isolation": "sysbox",
    "access": "ssh-tunnel",
    "max_parallel_cells": 4,
    "gpu": False,
    "vars": {"lab_upstream_dns": ["10.99.0.1"]},
}


class FakeVm:
    """A scratch ``bin`` directory standing in for the VM's own tools.

    Each stub is a tiny Bash script; ``calls`` logs what the stubs were asked, so a
    test can show a step was (or was never) reached.
    """

    def __init__(self, tmp_path: Path, **host: Any) -> None:
        self.root = tmp_path
        self.bin = tmp_path / "vm-bin"
        self.bin.mkdir()
        self.calls = tmp_path / "calls.log"
        self.calls.touch()
        self.hosts = tmp_path / "hosts.yml"
        entry = {**CISPA, **host}
        self.hosts.write_text(yaml.safe_dump({"cispa1": entry}), encoding="utf-8")
        self.addresses([VM_ADDRESS])
        self.sessions([f'0 0 {VM_ADDRESS}:22 10.99.0.200:51515 users:(("sshd",pid=7,fd=4))'])
        self.stub("nvidia-smi", "exit 9")
        # uvx stands in for ansible-playbook: it logs its argv and keeps the inventory.
        self.stub(
            "uvx",
            'printf "uvx %s\\n" "$*" >>"$CALLS"\n'
            'while (($#)); do [[ $1 == -i ]] && cp "$2" "$CALLS.inventory.json"; shift; done',
        )

    def stub(self, name: str, body: str) -> Path:
        path = self.bin / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    def addresses(self, addrs: list[str]) -> None:
        lines = "".join(
            f"printf '%s\\n' '2: eth0    inet {a}/24 brd x scope global eth0'\n" for a in addrs
        )
        self.stub("ip", lines or "true")

    def sessions(self, lines: list[str], *, fail: bool = False) -> None:
        body = "exit 1" if fail else "".join(f"printf '%s\\n' '{line}'\n" for line in lines)
        self.stub("ss", body or "true")

    def env(self, **extra: str) -> dict[str, str]:
        settings = {
            "LAB_HOSTS_FILE": str(self.hosts),
            "LAB_LOCAL_SKIP_ROOT_CHECK": "1",
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "CALLS": str(self.calls),
        }
        return _script_env(**{**settings, **extra})

    def log(self) -> str:
        return self.calls.read_text(encoding="utf-8")

    def inventory(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(
            Path(f"{self.calls}.inventory.json").read_text(encoding="utf-8")
        )
        return data


def _bootstrap(vm: FakeVm, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "bootstrap.sh"), *args], env=vm.env(**env))


# ----------------------------------------------------------------- argument parsing


@pytest.mark.parametrize(
    ("script", "flags"),
    [
        ("bootstrap.sh", ["--local"]),
        ("secrets.sh", ["--local", "--from-file PATH|-"]),
        ("release.sh", ["--local", "--bundle", "--out DIR"]),
        ("status.sh", ["--local"]),
        ("fetch-results.sh", ["--local", "--experiment ID", "--dest DIR", "--no-evidence"]),
    ],
)
def test_help_names_the_new_options(script: str, flags: list[str]) -> None:
    result = _run(["bash", str(DEPLOY / script), "--help"], env=_script_env())
    assert result.returncode == 0, result.stderr
    for flag in flags:
        assert flag in result.stdout, f"{script} --help lacks {flag}"


@pytest.mark.parametrize(
    "argv",
    [
        ["bootstrap.sh", "cispa1", "--loacl"],  # typo
        ["bootstrap.sh", "cispa1", "other"],  # two hosts
        ["bootstrap.sh", "--local"],  # no host
        ["release.sh", "cispa1", "--bundle", "--tag", "v1.0.0"],  # bundle takes no host
        ["release.sh", "--bundle", "--local", "--tag", "v1.0.0"],
        ["release.sh", "--bundle", "--tag", "v1.0.0", "--out"],  # --out without a value
        ["release.sh", "--bundle", "--tag", "v1.0.0", "--out", "/nonexistent/dir"],
        ["release.sh", "--bundle"],  # no tag
        ["release.sh", "--bundle", "--tag", "v1;rm -rf /"],
        ["fetch-results.sh"],
        ["fetch-results.sh", "cispa1", "--experiment"],
        ["fetch-results.sh", "cispa1", "--experiment", "../../etc"],
        ["fetch-results.sh", "cispa1", "--experiment", "-rf"],
        ["fetch-results.sh", "cispa1", "--experiment", "x" * 129],
        ["fetch-results.sh", "cispa1", "--experiment", "a b"],
        ["fetch-results.sh", "cispa1", "--dest"],
        ["fetch-results.sh", "cispa1", "--local", "--dest", "some/dir"],
        ["fetch-results.sh", "cispa1", "--bogus"],
        ["status.sh", "cispa1", "other"],
    ],
)
def test_bad_command_lines_exit_2_before_anything_runs(tmp_path: Path, argv: list[str]) -> None:
    vm = FakeVm(tmp_path)
    result = _run(["bash", str(DEPLOY / argv[0]), *argv[1:]], env=vm.env())
    assert result.returncode == 2, result.stdout + result.stderr
    assert vm.log() == "", "nothing may run on a bad command line"


@pytest.mark.skipif(os.geteuid() == 0, reason="the refusal is for a non-root user")
@pytest.mark.parametrize("script", ["bootstrap.sh", "secrets.sh", "status.sh", "fetch-results.sh"])
def test_local_mode_needs_root(tmp_path: Path, script: str) -> None:
    vm = FakeVm(tmp_path)
    env = vm.env()
    del env["LAB_LOCAL_SKIP_ROOT_CHECK"]
    result = _run(["bash", str(DEPLOY / script), "cispa1", "--local"], env=env)
    assert result.returncode == 2
    assert "sudo" in result.stderr
    assert vm.log() == ""


@pytest.mark.skipif(os.geteuid() == 0, reason="the refusal is for a non-root user")
def test_release_local_mode_needs_root(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    env = vm.env()
    del env["LAB_LOCAL_SKIP_ROOT_CHECK"]
    result = _run(
        ["bash", str(DEPLOY / "release.sh"), "cispa1", "--local", "--tag", "v1.0.0"], env=env
    )
    assert result.returncode == 2
    assert "sudo" in result.stderr


# ------------------------------------------------------------ refusals in local mode


def test_local_bootstrap_runs_site_yml_with_a_local_inventory(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = [line for line in vm.log().splitlines() if line.startswith("uvx ")]
    assert "--from ansible-core==2.22.0 ansible-playbook" in call
    assert f"{ANSIBLE}/site.yml" in call
    host = vm.inventory()["all"]["hosts"]["cispa1"]
    assert host["ansible_connection"] == "local"
    assert host["lab_local_install"] is True
    assert host["ansible_user"] == "admin", "the VM checks in site.yml still see the sudo user"
    assert host["isolation"] == "sysbox"
    assert host["gpu"] is False
    assert host["lab_upstream_dns"] == ["10.99.0.1"]
    assert "local connection" in result.stdout


def test_local_bootstrap_check_mode_is_a_dry_run(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    result = _bootstrap(vm, "cispa1", "--local", "--check")
    assert result.returncode == 0, result.stderr
    assert "--check --diff" in vm.log()
    assert "nothing was changed" in result.stdout


def test_local_bootstrap_runs_doctor_here_and_tolerates_no_labctl(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    result = _bootstrap(vm, "cispa1", "--local")
    assert result.returncode == 0, result.stderr
    assert "labctl is not installed" in result.stderr
    assert "doctor not available" in result.stdout


def test_local_bootstrap_fails_when_doctor_fails(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    vm.stub("labctl", "echo 'doctor: 2 checks failed' >&2; exit 1")
    result = _bootstrap(vm, "cispa1", "--local")
    assert result.returncode == 1
    assert "labctl doctor reported problems" in result.stderr


def test_ssh_mode_inventory_has_no_local_connection(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    out = tmp_path / "inv.json"
    snippet = 'source "$1" && lab_render_inventory cispa1 "$2"'
    result = _run(["bash", "-c", snippet, "-", "deploy/lib.sh", str(out)], env=vm.env())
    assert result.returncode == 0, result.stderr
    host = json.loads(out.read_text(encoding="utf-8"))["all"]["hosts"]["cispa1"]
    assert "ansible_connection" not in host
    assert "lab_local_install" not in host  # group_vars default (false) applies
    assert host["ansible_host"] == VM_ADDRESS


def test_group_vars_default_to_the_ssh_install() -> None:
    group_vars = _load_yaml(ANSIBLE / "group_vars" / "all.yml")
    assert group_vars["lab_local_install"] is False
    assert group_vars["lab_gateway_uid"] == 10001


def test_local_mode_refuses_an_lxc(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path, isolation="lxc", ssh_user="root")
    result = _bootstrap(vm, "cispa1", "--local")
    assert result.returncode == 1
    assert "is an LXC" in result.stderr
    assert "uvx" not in vm.log(), "refused before Ansible"


@pytest.mark.parametrize(
    ("addresses", "ok"),
    [
        ([VM_ADDRESS], True),
        (["10.99.0.6", VM_ADDRESS], True),
        (["10.99.0.6"], False),  # someone else's address
        (["10.99.0.50"], False),  # a prefix match is not a match
        ([], False),  # no IPv4 address at all
    ],
)
def test_local_mode_needs_the_hosts_own_address(
    tmp_path: Path, addresses: list[str], ok: bool
) -> None:
    vm = FakeVm(tmp_path)
    vm.addresses(addresses)
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert "is not an IPv4 address of this host" in result.stderr
        assert "uvx" not in vm.log()


def test_local_mode_refuses_the_placeholder_address_of_hosts_example(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    env = vm.env(LAB_HOSTS_FILE=str(HOSTS_EXAMPLE))
    result = _run(["bash", str(DEPLOY / "bootstrap.sh"), "cispa1", "--local"], env=env)
    assert result.returncode == 1
    assert "192.0.2.20" in result.stderr
    assert "uvx" not in vm.log()


@pytest.mark.parametrize(
    ("nvidia_smi", "ok"),
    [
        ("exit 9", False),  # no driver
        ("exit 0", False),  # runs but lists no GPU
        ("echo 'NVIDIA H100 80GB HBM3'", True),
    ],
)
def test_local_gpu_host_needs_a_working_driver(tmp_path: Path, nvidia_smi: str, ok: bool) -> None:
    vm = FakeVm(tmp_path, gpu=True)
    vm.stub("nvidia-smi", nvidia_smi)
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert "gpu: true" in result.stderr
        assert "never" in result.stderr and "install the NVIDIA driver" in result.stderr
        assert "uvx" not in vm.log()


def test_a_host_without_a_gpu_never_asks_for_the_driver(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    vm.stub("nvidia-smi", 'echo called >>"$CALLS"; exit 9')
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    assert result.returncode == 0, result.stderr
    assert "called" not in vm.log()


@pytest.mark.parametrize(
    ("session", "refusal"),
    [
        # IPv4, and IPv4-mapped IPv6: fine.
        (f'0 0 {VM_ADDRESS}:22 10.1.2.3:4000 users:(("sshd",pid=1,fd=4))', None),
        ('0 0 [::ffff:10.99.0.5]:22 [::ffff:10.1.2.3]:4000 users:(("sshd",pid=1,fd=4))', None),
        # OpenSSH 9.8+ names the per-connection process sshd-session.
        (f'0 0 {VM_ADDRESS}:22 10.1.2.3:4000 users:(("sshd-session",pid=1,fd=4))', None),
        # A real IPv6 peer would be cut when the lab turns IPv6 off.
        ('0 0 [2001:db8::5]:22 [2001:db8::9]:4000 users:(("sshd",pid=1,fd=4))', "over IPv6"),
        # SSH on a port the lab firewall will not admit.
        (f'0 0 {VM_ADDRESS}:2222 10.1.2.3:4000 users:(("sshd",pid=1,fd=4))', "uses port 2222"),
        # Not sshd: an outgoing ssh client or a web connection is ignored.
        ('0 0 [2001:db8::5]:44 [2001:db8::9]:22 users:(("ssh",pid=1,fd=3))', None),
        ('0 0 [2001:db8::5]:443 [2001:db8::9]:5000 users:(("caddy",pid=1,fd=9))', None),
    ],
)
def test_local_mode_refuses_ssh_sessions_the_lab_would_cut(
    tmp_path: Path, session: str, refusal: str | None
) -> None:
    vm = FakeVm(tmp_path)
    vm.sessions([session])
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    if refusal is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1
        assert refusal in result.stderr
        assert "uvx" not in vm.log()


def test_local_mode_honours_a_custom_ssh_port(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path, ssh_port=2222)
    vm.sessions([f'0 0 {VM_ADDRESS}:2222 10.1.2.3:4000 users:(("sshd",pid=1,fd=4))'])
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    assert result.returncode == 0, result.stderr


def test_local_mode_fails_closed_when_sessions_cannot_be_listed(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    vm.sessions([], fail=True)
    result = _bootstrap(vm, "cispa1", "--local")
    assert result.returncode == 1
    assert "cannot list this host's SSH sessions" in result.stderr


def test_a_console_login_with_no_ssh_sessions_is_fine(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    vm.sessions([])
    result = _bootstrap(vm, "cispa1", "--local", "--skip-doctor")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({**CISPA, "ssh_user": "root"}, "ssh_user root is allowed only for the LXC profile"),
        ({**CISPA, "isolation": "lxc", "ssh_user": "root", "gpu": True}, "gpu true needs"),
    ],
)
def test_dangerous_host_entries_are_refused_in_every_mode(
    tmp_path: Path, entry: dict[str, Any], message: str
) -> None:
    vm = FakeVm(tmp_path)
    vm.hosts.write_text(yaml.safe_dump({"vm": entry}), encoding="utf-8")
    for argv in (["status.sh", "vm"], ["tunnel.sh", "vm"], ["bootstrap.sh", "vm", "--local"]):
        result = _run(["bash", str(DEPLOY / argv[0]), *argv[1:]], env=vm.env())
        assert result.returncode != 0, argv
        assert message in result.stderr, argv
    assert "uvx" not in vm.log()


# ------------------------------------------------------------------------- uv bootstrap


def _sysroot(tmp_path: Path) -> Path:
    root = tmp_path / "sysroot"
    for sub in ("usr/local/bin", "usr/local/lib", "var/cache"):
        (root / sub).mkdir(parents=True)
    return root


def _ensure_uv(vm: FakeVm, sysroot: Path) -> subprocess.CompletedProcess[str]:
    return _run(
        ["bash", "-c", 'source "$1" && lab_ensure_uv', "-", "deploy/lib.sh"],
        env=vm.env(LAB_SYSROOT=str(sysroot)),
    )


def _uv_pin() -> tuple[str, str]:
    defaults = _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")
    arch = os.uname().machine
    return defaults["base_uv_version"], defaults["base_uv_sha256"][arch]


def test_ensure_uv_links_an_installed_pinned_uv_without_downloading(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    vm.stub("curl", 'echo curl >>"$CALLS"; exit 99')
    sysroot = _sysroot(tmp_path)
    version, _ = _uv_pin()
    lib = sysroot / "usr" / "local" / "lib" / f"lab-uv-{version}"
    lib.mkdir()
    for tool in ("uv", "uvx"):
        (lib / tool).write_text("#!/bin/sh\n", encoding="utf-8")
        (lib / tool).chmod(0o755)
    result = _ensure_uv(vm, sysroot)
    assert result.returncode == 0, result.stderr
    assert "curl" not in vm.log()
    for tool in ("uv", "uvx"):
        link = sysroot / "usr" / "local" / "bin" / tool
        assert os.readlink(link) == str(lib / tool), "the same paths as the base role"


def test_ensure_uv_refuses_a_download_that_fails_its_checksum(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    # A hostile mirror: serves something else under the right name.
    vm.stub(
        "curl",
        'while (($#)); do [[ $1 == -o ]] && printf "not uv" >"$2"; shift; done; exit 0',
    )
    sysroot = _sysroot(tmp_path)
    result = _ensure_uv(vm, sysroot)
    assert result.returncode == 1
    assert "does not match its pinned SHA-256" in result.stderr
    assert not list((sysroot / "usr" / "local" / "lib").iterdir()), "nothing unpacked"
    assert not list((sysroot / "usr" / "local" / "bin").iterdir()), "nothing linked"
    assert not list((sysroot / "var" / "cache").iterdir()), "no download left behind"


def test_ensure_uv_reports_a_failed_download(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    vm.stub("curl", "exit 22")
    sysroot = _sysroot(tmp_path)
    result = _ensure_uv(vm, sysroot)
    assert result.returncode == 1
    assert "could not download uv" in result.stderr
    assert not list((sysroot / "var" / "cache").iterdir())


def test_ensure_uv_reads_the_base_roles_pin(tmp_path: Path) -> None:
    """The script and the role must install the same uv: the URL carries the version."""
    vm = FakeVm(tmp_path)
    vm.stub("curl", 'printf "curl %s\\n" "$*" >>"$CALLS"; exit 22')
    result = _ensure_uv(vm, _sysroot(tmp_path))
    assert result.returncode == 1
    version, _ = _uv_pin()
    arch = os.uname().machine
    url = f"https://github.com/astral-sh/uv/releases/download/{version}/uv-{arch}-unknown-linux-gnu"
    assert url in vm.log()
    assert "--proto =https" in vm.log()


def test_local_bootstrap_installs_uv_only_when_uvx_is_missing(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    (vm.bin / "uvx").unlink()
    vm.stub("curl", 'echo curl >>"$CALLS"; exit 22')
    result = _bootstrap(vm, "cispa1", "--local", LAB_SYSROOT=str(_sysroot(tmp_path)))
    assert result.returncode == 1
    assert 'step "Install the pinned uv on this host"' in result.stderr
    assert "curl" in vm.log()


# ---------------------------------------------------------------------- Ansible roles


def test_site_runs_the_lab_role_and_the_sysbox_role_on_the_vm() -> None:
    active = _active_roles(_lab1_vars(**CISPA))
    for role in ("base", "storage", "sysctl", "firewall", "docker", "sysbox", "caddy", "lab"):
        assert role in active, role
    assert "nvidia" not in active, "gpu: false"
    assert active.index("firewall") < active.index("docker") < active.index("sysbox")
    assert "lab" in _active_roles(_lab1_vars())


def test_base_role_proves_a_key_login_in_both_modes() -> None:
    tasks = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "ssh.yml")
    by_name = {t["name"]: t for t in tasks}
    probe = by_name["Prove key-only SSH login works from this workstation"]
    assert probe["when"] == "not lab_local_install | bool"
    assert probe["delegate_to"] == "localhost"
    local = [t for t in tasks if t.get("when") == "lab_local_install | bool"]
    assert len(local) == 4
    gate = by_name["Stop unless a key login of the sudo user is proven (local install)"]
    assert any("authorized_keys" in c for c in gate["ansible.builtin.assert"]["that"])
    assert any("key_logins" in c for c in gate["ansible.builtin.assert"]["that"])
    journal = next(t for t in tasks if t.get("register") == "base_ssh_key_logins")
    argv = journal["ansible.builtin.command"]["argv"]
    assert "--grep=^Accepted publickey for {{ ansible_user }} from " in argv
    # The hardening itself comes after both proofs, whichever mode runs.
    names = [t["name"] for t in tasks]
    assert names[-1] == "Allow only key logins (root by key only, when root provisions)"


def _authorized_key_regex() -> str:
    tasks = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "ssh.yml")
    (task,) = [t for t in tasks if t.get("register") == "base_ssh_authorized_keys"]
    argv = task["ansible.builtin.command"]["argv"]
    assert argv[:2] == ["grep", "-Ec"]
    return str(argv[2])


@pytest.mark.parametrize(
    ("content", "count"),
    [
        ("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample admin@ws\n", 1),
        ('from="10.0.0.0/8",no-pty ssh-ed25519 AAAAC3Nza admin@ws\n', 1),
        ("ecdsa-sha2-nistp256 AAAAE2VjZHNh x\nssh-rsa AAAAB3NzaC1yc2E y\n", 2),
        ("sk-ssh-ed25519@openssh.com AAAAGnNrLXNzaC1lZDI1NTE5 key\n", 1),
        ("# ssh-ed25519 AAAAC3Nza commented out\n", 0),
        ("", 0),
        ("\n\n   \n", 0),
        ("ssh-ed25519\n", 0),  # a type with no key
        ("garbage line\nAAAA\n", 0),
    ],
)
def test_authorized_key_count_matches_real_key_lines(
    tmp_path: Path, content: str, count: int
) -> None:
    keys = tmp_path / "authorized_keys"
    keys.write_text(content, encoding="utf-8")
    result = _run(["grep", "-Ec", _authorized_key_regex(), str(keys)])
    assert result.stdout.strip() == str(count), content


def test_base_role_creates_the_provider_key_directory_for_the_gateway() -> None:
    tasks = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "tree.yml")
    (task,) = [t for t in tasks if "secrets/providers" in str(t.get("ansible.builtin.file"))]
    spec = task["ansible.builtin.file"]
    assert spec["owner"] == spec["group"] == "{{ lab_gateway_uid }}"
    assert spec["mode"] == "0700"
    host_env = (ANSIBLE / "templates" / "host.env.j2").read_text(encoding="utf-8")
    assert "LAB_GATEWAY_UID={{ lab_gateway_uid }}" in host_env
    dirs = _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")["base_lab_dirs"]
    assert {"path": "exports", "mode": "0700"} in dirs


def test_firewall_loads_its_modules_itself_only_on_a_vm() -> None:
    tasks = _load_yaml(ANSIBLE / "roles" / "firewall" / "tasks" / "main.yml")
    load = next(t for t in tasks if "modprobe" in json.dumps(t))
    persist = next(t for t in tasks if "modules-load.d/lab-firewall.conf" in json.dumps(t))
    check = next(i for i, t in enumerate(tasks) if t.get("register") == "firewall_missing_modules")
    assert load["when"] == persist["when"] == "isolation != 'lxc'"
    assert load["loop"] == "{{ firewall_kernel_modules }}"
    assert tasks.index(load) < check and tasks.index(persist) < check


SYSCTL_PLAY = """\
- name: Render the sysctl file
  hosts: localhost
  connection: local
  gather_facts: false
  vars_files:
    - {ansible}/roles/sysctl/defaults/main.yml
  tasks:
    - name: Render
      ansible.builtin.template:
        src: {ansible}/roles/sysctl/templates/90-lab.conf.j2
        dest: "{out}"
        mode: "0644"
    - name: Show the enforcement default
      ansible.builtin.debug:
        msg: "ENFORCE=[{{{{ sysctl_enforce_host_settings | bool }}}}]"
"""


@pytest.mark.parametrize(("isolation", "sets_host"), [("lxc", False), ("sysbox", True)])
def test_sysctl_sets_host_settings_only_on_a_vm(
    tmp_path: Path, isolation: str, sets_host: bool
) -> None:
    playbook = _require_tool("ansible-playbook", ANSIBLE_CORE)
    out = tmp_path / "90-lab.conf"
    play = tmp_path / "play.yml"
    play.write_text(SYSCTL_PLAY.format(ansible=ANSIBLE, out=out), encoding="utf-8")
    env = dict(os.environ, ANSIBLE_NOCOLOR="1", ANSIBLE_LOCALHOST_WARNING="False")
    result = _run(
        [*playbook, "-i", "localhost,", str(play), "-e", f"isolation={isolation}"], env=env
    )
    assert result.returncode == 0, result.stdout + result.stderr
    text = out.read_text(encoding="utf-8")
    assert "net.ipv6.conf.all.disable_ipv6 = 1" in text
    assert ("vm.max_map_count = 262144" in text) is sets_host
    assert ("fs.inotify.max_user_watches = 524288" in text) is sets_host
    assert f"ENFORCE=[{sets_host}]" in result.stdout


def test_sysbox_package_is_pinned_and_daemon_json_is_put_back() -> None:
    role = ANSIBLE / "roles" / "sysbox"
    defaults = _load_yaml(role / "defaults" / "main.yml")
    assert defaults["sysbox_version"] == "0.7.1"
    assert defaults["sysbox_deb_url"].startswith(
        "https://github.com/nestybox/sysbox/releases/download/v{{ sysbox_version }}/"
    )
    sums = defaults["sysbox_deb_sha256_by_arch"]
    assert set(sums) == {"amd64", "arm64"}
    for value in sums.values():
        assert re.fullmatch(r"[0-9a-f]{64}", value)
    # The value copied from the v0.7.1 release notes (and GitHub's asset digest).
    assert sums["amd64"] == "9d6d5484f980d0a17f86c492c1262015c2afb66280bdb97215b79fde6a0261c5"
    tasks = _load_yaml(role / "tasks" / "main.yml")
    names = [t["name"] for t in tasks]
    install = names.index("Install Sysbox")
    (put_back,) = [i for i, t in enumerate(tasks) if "ansible.builtin.include_role" in t]
    assert tasks[put_back]["ansible.builtin.include_role"] == {
        "name": "docker",
        "tasks_from": "daemon.yml",
    }
    assert install < put_back
    assert any("sysbox-runc' in" in json.dumps(t) for t in tasks[put_back:])
    assert (ANSIBLE / "roles" / "docker" / "tasks" / "daemon.yml").is_file()


def test_data_disk_formatting_stays_refused_and_says_it_is_deferred() -> None:
    text = (ANSIBLE / "roles" / "storage" / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "deferred" in text
    assert "not (format_data_disk | bool)" in text


# ------------------------------------------------------------------- provider key files


@pytest.fixture
def secrets_root(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A fake /srv/lab with its secrets directory, owned by the test's own uid."""
    root = tmp_path / "srv-lab"
    (root / "secrets").mkdir(parents=True)
    (root / "secrets").chmod(0o700)
    (root / "host.env").write_text(f"LAB_GATEWAY_UID={os.getuid()}\n", encoding="utf-8")
    env = dict(
        os.environ,
        LAB_ROOT=str(root),
        LAB_OWNER=_run(["id", "-un"]).stdout.strip(),
    )
    return root, env


def _secrets(env: dict[str, str], *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "secrets.sh"), *args], env=env, stdin=stdin)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_provider_keys_go_to_their_own_files(secrets_root: tuple[Path, dict[str, str]]) -> None:
    root, env = secrets_root
    stdin = (
        f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\n"
        f"SET GEMINI_API_KEY={GEMINI_PLACEHOLDER}\n"
        "SET LAB_BUDGET_USD=10\nEND 3\n"
    )
    result = _secrets(env, "write", stdin=stdin)
    assert result.returncode == 0, result.stderr
    keys = root / "secrets" / "providers"
    assert _mode(keys) == 0o700
    assert keys.stat().st_uid == os.getuid()
    assert (keys / "anthropic.key").read_text(encoding="utf-8") == ANTHROPIC_PLACEHOLDER + "\n"
    assert (keys / "gemini.key").read_text(encoding="utf-8") == GEMINI_PLACEHOLDER + "\n"
    assert not (keys / "openai.key").exists()
    for key in keys.iterdir():
        assert _mode(key) == 0o600, key
        assert key.stat().st_uid == os.getuid()
    lab_env = (root / "secrets" / "lab.env").read_text(encoding="utf-8")
    assert "LAB_BUDGET_USD=10" in lab_env
    assert "API_KEY" not in lab_env, "lab.env holds no provider key"
    out = result.stdout + result.stderr
    assert ANTHROPIC_PLACEHOLDER not in out and GEMINI_PLACEHOLDER not in out
    assert "2 provider key file(s)" in result.stdout
    assert not list(keys.glob(".key.*")), "no temp file left behind"


def test_names_lists_key_files_and_lab_env_without_values(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    keys = root / "secrets" / "providers"
    keys.mkdir(mode=0o700)
    (keys / "openai.key").write_text("sk-placeholder\n", encoding="utf-8")
    (keys / "gemini.key").write_text("", encoding="utf-8")  # empty: not a value
    (root / "secrets" / "lab.env").write_text(
        f"LAB_BUDGET_USD=5\nANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\n", encoding="utf-8"
    )
    result = _secrets(env, "names")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["ANTHROPIC_API_KEY", "LAB_BUDGET_USD", "OPENAI_API_KEY"]
    assert ANTHROPIC_PLACEHOLDER not in result.stdout


def test_keep_moves_a_key_from_an_old_lab_env_into_its_file(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    lab_env = root / "secrets" / "lab.env"
    lab_env.write_text(
        f"ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nLAB_BUDGET_USD=5\n", encoding="utf-8"
    )
    result = _secrets(env, "write", stdin="KEEP ANTHROPIC_API_KEY\nKEEP LAB_BUDGET_USD\nEND 2\n")
    assert result.returncode == 0, result.stderr
    key = root / "secrets" / "providers" / "anthropic.key"
    assert key.read_text(encoding="utf-8") == ANTHROPIC_PLACEHOLDER + "\n"
    assert "ANTHROPIC_API_KEY" not in lab_env.read_text(encoding="utf-8")
    assert "LAB_BUDGET_USD=5" in lab_env.read_text(encoding="utf-8")
    # And a second KEEP reads it back from the file.
    result = _secrets(env, "write", stdin="KEEP ANTHROPIC_API_KEY\nEND 1\n")
    assert result.returncode == 0, result.stderr
    assert key.read_text(encoding="utf-8") == ANTHROPIC_PLACEHOLDER + "\n"


def test_a_key_not_listed_is_removed(secrets_root: tuple[Path, dict[str, str]]) -> None:
    root, env = secrets_root
    first = _secrets(env, "write", stdin=f"SET GEMINI_API_KEY={GEMINI_PLACEHOLDER}\nEND 1\n")
    assert first.returncode == 0, first.stderr
    assert (root / "secrets" / "providers" / "gemini.key").exists()
    result = _secrets(env, "write", stdin="SET LAB_BUDGET_USD=1\nEND 1\n")
    assert result.returncode == 0, result.stderr
    assert not (root / "secrets" / "providers" / "gemini.key").exists()


@pytest.mark.parametrize(
    "stdin",
    [
        "KEEP OPENAI_API_KEY\nEND 1\n",  # nothing to keep
        "SET ANTHROPIC_API_KEY=\nEND 1\n",  # empty value
        f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER} trailing\nEND 1\n",  # whitespace
        f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\n",  # truncated: no END
        f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\nSET X=y\n",  # after END
        f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 99999999999999999999\n",
        f"set ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n",  # lower-case verb
        "SET ../../etc/passwd=x\nEND 1\n",  # a hostile name
        "\x00\x01\x02\nEND 1\n",  # binary junk
        "",  # nothing at all
    ],
)
def test_a_bad_stream_changes_nothing(
    secrets_root: tuple[Path, dict[str, str]], stdin: str
) -> None:
    root, env = secrets_root
    lab_env = root / "secrets" / "lab.env"
    lab_env.write_text("LAB_BUDGET_USD=5\n", encoding="utf-8")
    result = _secrets(env, "write", stdin=stdin)
    assert result.returncode != 0
    assert lab_env.read_text(encoding="utf-8") == "LAB_BUDGET_USD=5\n"
    assert not (root / "secrets" / "providers").exists(), "no key directory on a bad stream"
    assert ANTHROPIC_PLACEHOLDER not in result.stdout + result.stderr
    assert not list((root / "secrets").glob(".lab.env.*"))


@pytest.mark.parametrize("mode", [0o750, 0o755, 0o777, 0o701])
def test_refuses_a_secrets_directory_others_can_enter(
    secrets_root: tuple[Path, dict[str, str]], mode: int
) -> None:
    root, env = secrets_root
    (root / "secrets").chmod(mode)
    result = _secrets(env, "write", stdin=f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n")
    assert result.returncode != 0
    assert "not 0700" in result.stderr
    assert not (root / "secrets" / "providers").exists()
    assert not (root / "secrets" / "lab.env").exists()


def test_refuses_a_symlinked_key_directory(
    secrets_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    root, env = secrets_root
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    (root / "secrets" / "providers").symlink_to(elsewhere)
    result = _secrets(env, "write", stdin=f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n")
    assert result.returncode != 0
    assert "symlink" in result.stderr
    assert not list(elsewhere.iterdir()), "nothing written through the link"


def test_refuses_a_symlinked_key_file(
    secrets_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    root, env = secrets_root
    keys = root / "secrets" / "providers"
    keys.mkdir(mode=0o700)
    victim = tmp_path / "victim"
    victim.write_text("untouched\n", encoding="utf-8")
    (keys / "anthropic.key").symlink_to(victim)
    result = _secrets(env, "write", stdin=f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n")
    assert result.returncode != 0
    assert "symlink" in result.stderr
    assert victim.read_text(encoding="utf-8") == "untouched\n"


def test_refuses_a_key_directory_others_can_enter(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    (root / "secrets" / "providers").mkdir()
    (root / "secrets" / "providers").chmod(0o755)
    result = _secrets(env, "write", stdin=f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n")
    assert result.returncode != 0
    assert "not 0700" in result.stderr


def test_refuses_a_key_directory_owned_by_another_uid(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    (root / "secrets" / "providers").mkdir(mode=0o700)
    # The gateway is said to run as another uid than the directory's owner.
    (root / "host.env").write_text(f"LAB_GATEWAY_UID={os.getuid() + 1}\n", encoding="utf-8")
    result = _secrets(env, "write", stdin=f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n")
    assert result.returncode != 0
    assert "not the gateway's uid" in result.stderr


@pytest.mark.parametrize("value", ["", "abc", "-1", "10001; rm -rf /", "1e3", "99999999999"])
def test_a_malformed_gateway_uid_falls_back_to_the_default(
    secrets_root: tuple[Path, dict[str, str]], value: str
) -> None:
    root, env = secrets_root
    (root / "secrets" / "providers").mkdir(mode=0o700)
    (root / "host.env").write_text(f"LAB_GATEWAY_UID={value}\n", encoding="utf-8")
    result = _secrets(env, "write", stdin=f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nEND 1\n")
    # The directory is ours, the default uid (10001) is not: refused, never run as code.
    if os.getuid() != 10001:
        assert result.returncode != 0
        assert "uid 10001" in result.stderr


def test_provider_test_calls_read_the_key_files_and_keep_keys_out_of_argv(
    secrets_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    root, env = secrets_root
    keys = root / "secrets" / "providers"
    keys.mkdir(mode=0o700)
    (keys / "anthropic.key").write_text(ANTHROPIC_PLACEHOLDER + "\n", encoding="utf-8")
    (keys / "gemini.key").write_text(GEMINI_PLACEHOLDER + "\n", encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "curl.log"
    curl = bindir / "curl"
    curl.write_text(
        '#!/usr/bin/env bash\nprintf "ARGV %s\\n" "$*" >>"$CURL_LOG"\ncat >>"$CURL_LOG"\n'
        "printf 200\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    env = dict(env, PATH=f"{bindir}:{env['PATH']}", CURL_LOG=str(log))
    result = _secrets(env, "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "anthropic  OK" in result.stdout and "gemini     OK" in result.stdout
    assert "openai" not in result.stdout, "no key file, no call"
    text = log.read_text(encoding="utf-8")
    argv = [line for line in text.splitlines() if line.startswith("ARGV")]
    assert len(argv) == 2
    assert not any(ANTHROPIC_PLACEHOLDER in a or GEMINI_PLACEHOLDER in a for a in argv)
    assert f'header = "x-api-key: {ANTHROPIC_PLACEHOLDER}"' in text
    assert f'header = "x-goog-api-key: {GEMINI_PLACEHOLDER}"' in text


def test_secrets_from_stdin_prints_names_only(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    values = (
        f"ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\nGEMINI_API_KEY={GEMINI_PLACEHOLDER}\n"
        "LAB_BUDGET_USD=12.50\n"
    )
    script = str(DEPLOY / "secrets.sh")
    argv = ["bash", script, "cispa1", "--local", "--from-file", "-", "--validate-only"]
    result = _run(argv, env=vm.env(), stdin=values)
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "ANTHROPIC_API_KEY" in out and "GEMINI_API_KEY" in out
    assert ANTHROPIC_PLACEHOLDER not in out and GEMINI_PLACEHOLDER not in out


def test_secrets_from_an_empty_stdin_misses_the_required_variables(tmp_path: Path) -> None:
    vm = FakeVm(tmp_path)
    result = _run(
        ["bash", str(DEPLOY / "secrets.sh"), "cispa1", "--from-file", "-", "--validate-only"],
        env=vm.env(),
        stdin="",
    )
    assert result.returncode != 0
    assert "LAB_BUDGET_USD: required" in result.stderr
    assert "no provider key: give at least one of" in result.stderr


# ------------------------------------------------------------- detached campaigns


UNIT_PLAY = """\
- name: Render the lab role
  hosts: localhost
  connection: local
  gather_facts: false
  vars:
    lab_root: /srv/lab
  vars_files:
    - {ansible}/roles/lab/defaults/main.yml
  tasks:
    - name: Render
      ansible.builtin.template:
        src: {ansible}/roles/lab/templates/lab-campaign@.service.j2
        dest: "{out}"
        mode: "0644"
"""


@pytest.fixture(scope="module")
def campaign_unit(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[str]]:
    playbook = _require_tool("ansible-playbook", ANSIBLE_CORE)
    out_dir = tmp_path_factory.mktemp("unit")
    out = out_dir / "lab-campaign@.service"
    play = out_dir / "play.yml"
    play.write_text(UNIT_PLAY.format(ansible=ANSIBLE, out=out), encoding="utf-8")
    result = _run([*playbook, "-i", "localhost,", str(play)])
    assert result.returncode == 0, result.stdout + result.stderr
    return _unit(out)


def test_campaign_unit_survives_logout_and_reboot(campaign_unit: dict[str, list[str]]) -> None:
    unit = campaign_unit
    assert unit["Service.ExecStart"] == ["/usr/local/sbin/lab-campaign %i"]
    assert unit["Install.WantedBy"] == ["multi-user.target"], "enabled: starts at boot"
    assert unit["Service.Type"] == ["exec"]
    assert "User" not in {k.split(".")[1] for k in unit}, "runs as root: it drives Docker"


def test_campaign_unit_waits_for_docker_and_the_firewall(
    campaign_unit: dict[str, list[str]],
) -> None:
    assert campaign_unit["Unit.Requires"] == ["docker.service"]
    after = campaign_unit["Unit.After"][0].split()
    for dep in ("docker.service", "lab-firewall.service", "lab-cell-egress.service"):
        assert dep in after


def test_campaign_unit_restarts_on_failure_only_and_not_forever(
    campaign_unit: dict[str, list[str]],
) -> None:
    unit = campaign_unit
    assert unit["Service.Restart"] == ["on-failure"], "exit 0 (finished) is not restarted"
    assert unit["Service.RestartPreventExitStatus"] == ["2 3"]
    assert int(unit["Service.RestartSec"][0]) >= 30
    assert int(unit["Unit.StartLimitBurst"][0]) >= 1
    assert int(unit["Unit.StartLimitIntervalSec"][0]) > 0


def test_campaign_unit_stops_the_runner_gently(campaign_unit: dict[str, list[str]]) -> None:
    assert campaign_unit["Service.KillMode"] == ["mixed"]
    assert campaign_unit["Service.KillSignal"] == ["SIGTERM"]
    assert int(campaign_unit["Service.TimeoutStopSec"][0]) >= 120
    assert campaign_unit["Service.Environment"][2] == "LAB_COLLECTOR_URL=http://127.0.0.1:8100"


def test_lab_role_installs_but_enables_no_campaign() -> None:
    tasks = _load_yaml(ANSIBLE / "roles" / "lab" / "tasks" / "main.yml")
    dests = {
        t.get("ansible.builtin.copy", t.get("ansible.builtin.template", {})).get("dest")
        for t in tasks
    }
    assert "/etc/systemd/system/lab-campaign@.service" in dests
    assert "{{ lab_campaign_wrapper }}" in dests
    # `labctl campaign start` enables one campaign instance; the role never does.
    # The only unit the role turns on is the dashboard's key-request watcher.
    switched_on = [
        t["ansible.builtin.systemd_service"]
        for t in tasks
        if "ansible.builtin.systemd_service" in t
    ]
    assert [s["name"] for s in switched_on] == ["lab-keys.path"]
    assert "lab-campaign" not in json.dumps(switched_on), "no campaign instance is enabled"
    copy = next(t for t in tasks if "ansible.builtin.copy" in t)["ansible.builtin.copy"]
    assert copy["mode"] == "0755" and copy["owner"] == "root"


def test_key_watcher_runs_the_spool_once_per_request_as_root() -> None:
    templates = ANSIBLE / "roles" / "lab" / "templates"
    path_unit = (templates / "lab-keys.path.j2").read_text(encoding="utf-8")
    service = (templates / "lab-keys.service.j2").read_text(encoding="utf-8")
    assert "DirectoryNotEmpty={{ lab_root }}/state/dashboard/keys" in path_unit
    assert "Unit=lab-keys.service" in path_unit
    assert "Type=oneshot" in service
    assert "ExecStart={{ lab_root }}/current/deploy/remote/secrets.sh apply-spool" in service
    assert "User=" not in service, "runs as root: only root reads secrets/providers"
    assert "[Install]" not in service, "started by the path unit, never at boot on its own"


WRAPPER = ANSIBLE / "roles" / "lab" / "files" / "lab-campaign.sh"


def _wrapper(tmp_path: Path, *args: str, labctl: str | None, curl: str = "exit 0") -> Any:
    bindir = tmp_path / "wbin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "wrapper.log"
    log.touch()
    if labctl is not None:
        (bindir / "labctl").write_text(
            f'#!/usr/bin/env bash\nprintf "labctl %s\\n" "$*" >>"{log}"\n{labctl}\n',
            encoding="utf-8",
        )
        (bindir / "labctl").chmod(0o755)
    (bindir / "curl").write_text(f"#!/usr/bin/env bash\n{curl}\n", encoding="utf-8")
    (bindir / "curl").chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{bindir}:/usr/bin:/bin",
        LAB_COLLECTOR_WAIT_TRIES="1",
    )
    result = _run(["bash", str(WRAPPER), *args], env=env)
    return result, log.read_text(encoding="utf-8")


def test_wrapper_hands_over_to_the_campaign_runner(tmp_path: Path) -> None:
    result, log = _wrapper(tmp_path, "pilot-2026_12.a", labctl="exit 0")
    assert result.returncode == 0, result.stderr
    assert log.splitlines() == [
        "labctl campaign --help",
        "labctl campaign run --resume pilot-2026_12.a",
    ]


def test_wrapper_passes_the_runners_exit_status_through(tmp_path: Path) -> None:
    result, _ = _wrapper(
        tmp_path, "c1", labctl="[[ $1 == campaign && ${2:-} == run ]] && exit 17; exit 0"
    )
    assert result.returncode == 17, "systemd decides on a restart from it"


@pytest.mark.parametrize(
    "args",
    [
        [],
        [""],
        ["../etc"],
        ["-rf"],
        [".hidden"],
        ["a b"],
        ["x" * 65],
        ["c1", "c2"],
        ["c1;reboot"],
        ["$(id)"],
        ["c\n1"],
    ],
)
def test_wrapper_refuses_a_bad_campaign_id(tmp_path: Path, args: list[str]) -> None:
    result, log = _wrapper(tmp_path, *args, labctl="exit 0")
    assert result.returncode == 2
    assert log == "", "labctl is never called"


def test_wrapper_without_labctl_exits_3(tmp_path: Path) -> None:
    result, _ = _wrapper(tmp_path, "c1", labctl=None)
    assert result.returncode == 3
    assert "deploy a release" in result.stderr


def test_wrapper_with_a_labctl_that_has_no_campaign_command_exits_3(tmp_path: Path) -> None:
    result, log = _wrapper(tmp_path, "c1", labctl="exit 2")
    assert result.returncode == 3
    assert "M3 Task 7" in result.stderr
    assert "run --resume" not in log


def test_wrapper_gives_up_when_the_collector_never_answers(tmp_path: Path) -> None:
    result, log = _wrapper(tmp_path, "c1", labctl="exit 0", curl="exit 7")
    assert result.returncode == 4
    assert "Collector" in result.stderr
    assert "run --resume" not in log


# ------------------------------------------------------------------- results packages


FAKE_DOCKER = """\
#!/usr/bin/env bash
printf 'docker %s [tag=%s]\\n' "$*" "${LAB_RELEASE_TAG-unset}" >>"$CALLS"
case "$*" in
*pg_dump*) [[ ${FAKE_DUMP_FAIL:-0} == 1 ]] && exit 1; printf 'PGDMP-fake' ;;
esac
"""

FAKE_LABCTL = """\
#!/usr/bin/env bash
printf 'labctl %s\\n' "$*" >>"$CALLS"
[[ ${FAKE_EXPORT_FAIL:-0} == 1 ]] && exit 1
if [[ $1 == results ]]; then
	# an older release has no `results` command (argparse says exit 2)
	[[ ${FAKE_RESULTS:-0} == 1 ]] || exit 2
	[[ ${*: -1} == --help ]] && exit 0
	[[ ${FAKE_RESULTS_FAIL:-0} == 1 ]] && exit 1
	out=${*: -1}
	mkdir -p "$out/reasoning"
	printf 'run_id\\nr1\\n' >"$out/runs.csv"
	printf 'thinking\\n' >"$out/reasoning/r1.txt"
	exit 0
fi
printf 'run_id,status\\nr1,valid\\n'
"""


@pytest.fixture
def results_root(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "srv-lab"
    tree = root / "releases" / "v0.2.0"
    (tree / "deploy" / "compose").mkdir(parents=True)
    (tree / "deploy" / "compose" / "control-plane.yml").write_text("services: {}\n")
    (tree / "RELEASE").write_text("tag=v0.2.0\ncommit=abc\n", encoding="utf-8")
    (root / "current").symlink_to(tree)
    (root / "secrets").mkdir(mode=0o700)
    (root / "secrets" / "lab.env").write_text("LAB_DB_PASSWORD=" + "d" * 64 + "\n")
    (root / "state").mkdir()
    (root / "state" / "selftest.json").write_text("{}\n", encoding="utf-8")
    (root / "deployments.jsonl").write_text('{"tag":"v0.2.0"}\n', encoding="utf-8")
    (root / "host.env").write_text("LAB_HOST=cispa1\n", encoding="utf-8")
    bindir = tmp_path / "rbin"
    bindir.mkdir()
    for name, body in (("docker", FAKE_DOCKER), ("labctl", FAKE_LABCTL)):
        (bindir / name).write_text(body, encoding="utf-8")
        (bindir / name).chmod(0o755)
    calls = tmp_path / "calls.log"
    calls.touch()
    env = dict(os.environ, LAB_ROOT=str(root), PATH=f"{bindir}:/usr/bin:/bin", CALLS=str(calls))
    return root, env


def _package(env: dict[str, str], *exps: str) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "results.sh"), "package", *exps], env=env)


def test_package_holds_the_dump_tables_and_checksums(
    results_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = results_root
    result = _package(env, "pilot-1", "pilot-2")
    assert result.returncode == 0, result.stderr
    package = Path(result.stdout.splitlines()[-1].removeprefix("PACKAGE="))
    assert package.parent == root / "exports"
    assert re.fullmatch(r"\d{8}T\d{6}Z", package.name)
    names = sorted(p.name for p in package.iterdir())
    assert names == sorted(
        [
            "db.dump",
            "telemetry-pilot-1.csv",
            "telemetry-pilot-2.csv",
            "RELEASE",
            "deployments.jsonl",
            "host.env",
            "selftest.json",
            "SHA256SUMS",
        ]
    )
    assert (package / "db.dump").read_text(encoding="utf-8") == "PGDMP-fake"
    check = _run(["sha256sum", "--check", "--strict", "SHA256SUMS"], cwd=package)
    assert check.returncode == 0, check.stdout + check.stderr
    assert _mode(package) == 0o700 and _mode(root / "exports") == 0o700
    for item in package.iterdir():
        assert _mode(item) == 0o600, item
    calls = Path(env["CALLS"]).read_text(encoding="utf-8")
    assert "[tag=v0.2.0]" in calls, "compose gets the current release's tag"
    assert "labctl export telemetry --experiment pilot-1 --format csv" in calls
    assert not any("lab.env" in p.name or ".key" in p.name for p in package.iterdir())


def test_package_without_experiments_still_has_the_dump(
    results_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = results_root
    result = _package(env)
    assert result.returncode == 0, result.stderr
    package = Path(result.stdout.splitlines()[-1].removeprefix("PACKAGE="))
    assert (package / "db.dump").exists()
    assert not list(package.glob("telemetry-*"))


@pytest.mark.parametrize("failure", ["FAKE_DUMP_FAIL", "FAKE_EXPORT_FAIL"])
def test_a_failed_package_leaves_nothing_half_built(
    results_root: tuple[Path, dict[str, str]], failure: str
) -> None:
    root, env = results_root
    result = _package(dict(env, **{failure: "1"}), "pilot-1")
    assert result.returncode != 0
    assert not list((root / "exports").iterdir()), "the half-built package is removed"
    assert "PACKAGE=" not in result.stdout


@pytest.mark.parametrize("exp", ["../x", "-rf", "a b", "", "x" * 129, "a/b"])
def test_package_refuses_a_bad_experiment_id(
    results_root: tuple[Path, dict[str, str]], exp: str
) -> None:
    root, env = results_root
    result = _package(env, exp)
    assert result.returncode != 0
    assert not (root / "exports").exists()


def test_package_needs_a_deployed_release(results_root: tuple[Path, dict[str, str]]) -> None:
    root, env = results_root
    (root / "current").unlink()
    result = _package(env)
    assert result.returncode != 0
    assert "no release is deployed" in result.stderr


def _fetch_hosts(tmp_path: Path) -> Path:
    # Root over SSH so the fake ssh needs no sudo; fetch-results does not care which
    # profile the host has.
    hosts = tmp_path / "fetch-hosts.yml"
    hosts.write_text(
        yaml.safe_dump(
            {
                "lab9": {
                    "address": "10.99.0.5",
                    "ssh_user": "root",
                    "isolation": "lxc",
                    "access": "twingate",
                }
            }
        ),
        encoding="utf-8",
    )
    return hosts


FAKE_RSYNC = """\
#!/usr/bin/env bash
printf 'rsync %s\\n' "$*" >>"$CALLS"
src=${@: -2:1} dest=${@: -1}
src=${src#*:}
[[ $src == /srv/lab/* ]] && src=$LAB_ROOT/${src#/srv/lab/}
mkdir -p "$dest" && cp -r "$src". "$dest"
[[ ${FAKE_TAMPER:-0} == 1 && -f $dest/db.dump ]] && printf 'tampered' >"$dest/db.dump"
exit 0
"""


@pytest.fixture
def fetch_env(
    results_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> tuple[Path, dict[str, str]]:
    root, env = results_root
    (root / "artifacts" / "r1").mkdir(parents=True)
    (root / "artifacts" / "r1" / "events.jsonl").write_text("{}\n", encoding="utf-8")
    bindir = Path(env["PATH"].split(":")[0])
    (bindir / "rsync").write_text(FAKE_RSYNC, encoding="utf-8")
    (bindir / "rsync").chmod(0o755)
    ssh = bindir / "fake-ssh"
    ssh.write_text('#!/usr/bin/env bash\nexec bash -c "${@: -1}"\n', encoding="utf-8")
    ssh.chmod(0o755)
    env = dict(
        env,
        LAB_HOSTS_FILE=str(_fetch_hosts(tmp_path)),
        LAB_SSH_BIN=str(ssh),
        LAB_PYTHON=sys.executable,
    )
    return tmp_path / "out", env


def test_fetch_copies_and_checks_the_package_then_the_evidence(
    fetch_env: tuple[Path, dict[str, str]],
) -> None:
    dest, env = fetch_env
    script = str(DEPLOY / "fetch-results.sh")
    argv = ["bash", script, "lab9", "--experiment", "pilot-1", "--dest", str(dest)]
    result = _run(argv, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    (package,) = [p for p in dest.iterdir() if p.name != "evidence"]
    assert (package / "telemetry-pilot-1.csv").exists()
    assert (dest / "evidence" / "r1" / "events.jsonl").exists()
    rsyncs = [c for c in Path(env["CALLS"]).read_text().splitlines() if c.startswith("rsync ")]
    assert len(rsyncs) == 2
    for call in rsyncs:
        assert "--delete" not in call, "nothing is ever deleted"
        assert "--rsync-path" not in call, "root needs no sudo"
        assert "-e " in call and "BatchMode=yes" in call
    assert "the package and the evidence" in result.stdout


def test_fetch_no_evidence_copies_the_package_only(fetch_env: tuple[Path, dict[str, str]]) -> None:
    dest, env = fetch_env
    result = _run(
        ["bash", str(DEPLOY / "fetch-results.sh"), "lab9", "--no-evidence", "--dest", str(dest)],
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert not (dest / "evidence").exists()
    calls = Path(env["CALLS"]).read_text(encoding="utf-8")
    assert calls.count("rsync ") == 1


def test_fetch_refuses_a_package_that_does_not_match_its_sums(
    fetch_env: tuple[Path, dict[str, str]],
) -> None:
    dest, env = fetch_env
    result = _run(
        ["bash", str(DEPLOY / "fetch-results.sh"), "lab9", "--dest", str(dest)],
        env=dict(env, FAKE_TAMPER="1"),
    )
    assert result.returncode == 1
    assert "does not match its SHA256SUMS" in result.stderr
    assert not (dest / "evidence").exists(), "stops before copying the evidence"


def test_fetch_uses_sudo_rsync_for_a_sudo_user(tmp_path: Path) -> None:
    text = (DEPLOY / "fetch-results.sh").read_text(encoding="utf-8")
    assert '--rsync-path="sudo -n rsync"' in text
    assert "[[ $HOST_SSH_USER == root ]] ||" in text


def test_fetch_local_builds_the_package_and_prints_the_copy_commands(
    results_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    root, env = results_root
    vm = FakeVm(tmp_path)
    vm_env = vm.env()
    env = dict(
        env,
        LAB_HOSTS_FILE=vm_env["LAB_HOSTS_FILE"],
        LAB_LOCAL_SKIP_ROOT_CHECK="1",
        LAB_PYTHON=sys.executable,
        PATH=f"{vm.bin}:{env['PATH']}",
    )
    result = _run(
        ["bash", str(DEPLOY / "fetch-results.sh"), "cispa1", "--local", "--experiment", "p1"],
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--rsync-path='sudo -n rsync' admin@10.99.0.5:" in result.stdout
    assert "/srv/lab/artifacts/ ./results/cispa1/evidence/" in result.stdout
    assert "rsync " not in Path(env["CALLS"]).read_text(encoding="utf-8")
    assert len(list((root / "exports").iterdir())) == 1


# ----------------------------------------------------------------------- release bundle


@pytest.fixture
def release_repo(tmp_path: Path) -> Path:
    """A scratch git repository with a release tag, v0.2.0."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "README")
    _git(repo, "commit", "-q", "-m", "init")
    _tagged_release(repo)
    return repo


def _tagged_release(repo: Path) -> None:
    compose = repo / "deploy" / "compose"
    compose.mkdir(parents=True)
    (compose / "control-plane.yml").write_text("services: {}\n", encoding="utf-8")
    (repo / "deploy" / "images.lock").write_text(
        "images:\n  - name: x\n    image: ghcr.io/example/x\n    digest: sha256:" + "a" * 64 + "\n",
        encoding="utf-8",
    )
    _git(repo, "add", "deploy")
    _git(repo, "commit", "-q", "-m", "release files")
    _git(repo, "tag", "v0.2.0")


def _bundle(repo: Path, out: Path) -> subprocess.CompletedProcess[str]:
    env = _script_env(LAB_REPO_ROOT=str(repo))
    script = str(DEPLOY / "release.sh")
    argv = ["bash", script, "--bundle", "--tag", "v0.2.0", "--skip-selftest", "--out", str(out)]
    return _run(argv, env=env)


def test_bundle_clones_into_a_checkout_of_the_tag(release_repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    result = _bundle(release_repo, out)
    assert result.returncode == 0, result.stderr
    bundle = out / "lab-v0.2.0.bundle"
    assert bundle.is_file()
    check = _run(["sha256sum", "--check", "lab-v0.2.0.bundle.sha256"], cwd=out)
    assert check.returncode == 0, check.stdout + check.stderr
    clone = tmp_path / "clone"
    cloned = _run(["git", "clone", "-q", "--branch", "v0.2.0", str(bundle), str(clone)])
    assert cloned.returncode == 0, cloned.stderr
    assert (clone / "deploy" / "images.lock").is_file()
    tags = _run(["git", "-C", str(clone), "tag", "-l"]).stdout.split()
    assert tags == ["v0.2.0"], "release.sh --local on the host needs the tag"
    status = _run(["git", "-C", str(clone), "status", "--porcelain"]).stdout
    assert status == "", "release.sh refuses a dirty tree"


def test_bundle_runs_the_release_checks_first(release_repo: Path, tmp_path: Path) -> None:
    (release_repo / "README").write_text("dirty\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    result = _bundle(release_repo, out)
    assert result.returncode != 0
    assert "working tree is dirty" in result.stderr
    assert not list(out.iterdir())


def test_bundle_refuses_an_unpinned_images_lock(release_repo: Path, tmp_path: Path) -> None:
    _git(release_repo, "tag", "-d", "v0.2.0")
    (release_repo / "deploy" / "images.lock").write_text(
        "images:\n  - name: x\n    image: ghcr.io/example/x\n    digest: latest\n"
    )
    _git(release_repo, "commit", "-qam", "unpin")
    _git(release_repo, "tag", "v0.2.0")
    out = tmp_path / "out"
    out.mkdir()
    result = _bundle(release_repo, out)
    assert result.returncode != 0
    assert "has no pinned image@digest" in result.stderr
    assert not list(out.iterdir())


def test_release_git_calls_never_rewrite_the_index_as_root() -> None:
    text = (DEPLOY / "release.sh").read_text(encoding="utf-8")
    assert 'git_() { git --no-optional-locks -c safe.directory="$LAB_REPO_ROOT"' in text


# --------------------------------------------------------------------- docs and examples


def test_hosts_example_has_a_cispa_vm_without_a_gpu() -> None:
    cispa = _load_yaml(HOSTS_EXAMPLE)["cispa1"]
    assert cispa["isolation"] == "sysbox"
    assert cispa["ssh_user"] != "root"
    assert cispa["gpu"] is False
    assert cispa["access"] == "ssh-tunnel"
    # Placeholders only: TEST-NET addresses, never a real host.
    assert cispa["address"].startswith("192.0.2.")
    assert all(a.startswith("192.0.2.") for a in cispa["vars"]["lab_upstream_dns"])


def test_deployment_has_the_cispa_quickstart_and_retires_ct_111() -> None:
    text = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "### 4.4 CISPA VM quickstart (no GPU)" in text
    assert "retired for experiments" in text.lower()
    for command in (
        "sudo ./deploy/bootstrap.sh --local cispa1",
        "sudo ./deploy/secrets.sh --local cispa1",
        "sudo ./deploy/release.sh cispa1 --local --tag",
        "./deploy/fetch-results.sh cispa1",
        "lab-campaign@",
    ):
        assert command in text, command


def test_nothing_secret_or_host_specific_is_tracked() -> None:
    tracked = _run(["git", "ls-files"]).stdout.split()
    assert "deploy/hosts.yml" not in tracked
    assert not [p for p in tracked if p.startswith((".superpowers/", "docs/paper/"))]
    assert not [p for p in tracked if p.endswith(".key") and "secrets" in p]


def test_new_scripts_are_executable_in_git() -> None:
    wrapper = str(SITE.parent.relative_to(ROOT) / "roles/lab/files/lab-campaign.sh")
    paths = ["deploy/fetch-results.sh", "deploy/remote/results.sh", wrapper]
    staged = _run(["git", "ls-files", "-s", *paths]).stdout.splitlines()
    assert len(staged) == 3
    for line in staged:
        assert line.startswith("100755 "), line


def test_package_adds_the_results_package_where_the_release_has_one(
    results_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = results_root
    result = _package(dict(env, FAKE_RESULTS="1"), "pilot-1")
    assert result.returncode == 0, result.stderr
    package = Path(result.stdout.splitlines()[-1].removeprefix("PACKAGE="))
    assert (package / "results-pilot-1" / "runs.csv").is_file()
    sums = (package / "SHA256SUMS").read_text(encoding="utf-8")
    assert "./results-pilot-1/reasoning/r1.txt" in sums, "files in folders are summed too"
    check = _run(["sha256sum", "--check", "--strict", "SHA256SUMS"], cwd=package)
    assert check.returncode == 0, check.stdout + check.stderr
    assert "labctl results package --campaign pilot-1 --out" in Path(env["CALLS"]).read_text()


def test_package_of_an_older_release_has_no_results_folder(
    results_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = results_root
    result = _package(env, "pilot-1")
    assert result.returncode == 0, result.stderr
    package = Path(result.stdout.splitlines()[-1].removeprefix("PACKAGE="))
    assert not list(package.glob("results-*"))


def test_a_failed_results_package_stops_the_package_and_leaves_nothing(
    results_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = results_root
    result = _package(dict(env, FAKE_RESULTS="1", FAKE_RESULTS_FAIL="1"), "pilot-1")
    assert result.returncode != 0
    assert "labctl results package --campaign pilot-1 failed" in result.stderr
    assert not list((root / "exports").iterdir())
    assert "PACKAGE=" not in result.stdout


def test_package_refuses_a_hostile_experiment_id_before_running_anything(
    results_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = results_root
    for bad in ("../x", "a b", "$(id)", "-rf", ""):
        result = _package(dict(env, FAKE_RESULTS="1"), bad)
        assert result.returncode != 0, bad
    assert not (root / "exports").exists() or not list((root / "exports").iterdir())


# ------------------------------------------- gateway switches and admin secret (T7a)


def _lab_env(root: Path) -> dict[str, str]:
    lines = (root / "secrets" / "lab.env").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def test_each_key_file_switches_its_provider_on_and_nothing_else(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    stdin = (
        f"SET ANTHROPIC_API_KEY={ANTHROPIC_PLACEHOLDER}\n"
        f"SET GEMINI_API_KEY={GEMINI_PLACEHOLDER}\nSET LAB_BUDGET_USD=10\nEND 3\n"
    )
    result = _secrets(env, "write", stdin=stdin)
    assert result.returncode == 0, result.stderr
    lab_env = _lab_env(root)
    assert lab_env["LAB_ENABLE_ANTHROPIC"] == "1" and lab_env["LAB_ENABLE_GEMINI"] == "1"
    assert "LAB_ENABLE_OPENAI" not in lab_env
    assert "providers on: ANTHROPIC GEMINI" in result.stdout
    # take the Gemini key away: its switch goes with it
    again = _secrets(env, "write", stdin="KEEP ANTHROPIC_API_KEY\nKEEP LAB_BUDGET_USD\nEND 2\n")
    assert again.returncode == 0, again.stderr
    lab_env = _lab_env(root)
    assert lab_env["LAB_ENABLE_ANTHROPIC"] == "1" and "LAB_ENABLE_GEMINI" not in lab_env


def test_the_gateway_admin_secret_is_made_once_and_carried_over(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    stdin = f"SET OPENAI_API_KEY=sk-{'a' * 30}\nEND 1\n"
    assert _secrets(env, "write", stdin=stdin).returncode == 0
    secret = _lab_env(root)["LAB_GATEWAY_ADMIN_SECRET"]
    assert re.fullmatch(r"[0-9a-f]{64}", secret)
    assert secret not in _secrets(env, "write", stdin=stdin).stdout
    assert _lab_env(root)["LAB_GATEWAY_ADMIN_SECRET"] == secret, "never rotated mid-campaign"
    assert _mode(root / "secrets" / "lab.env") == 0o600


@pytest.mark.parametrize(
    "line",
    [
        "SET LAB_GATEWAY_ADMIN_SECRET=" + "b" * 40,
        "SET LAB_ENABLE_OPENAI=1",
        "SET LAB_ENABLE_ANTHROPIC=0",
        "KEEP LAB_GATEWAY_ADMIN_SECRET",
        "KEEP LAB_ENABLE_GEMINI",
    ],
)
def test_the_derived_gateway_variables_cannot_be_set_by_hand(
    secrets_root: tuple[Path, dict[str, str]], line: str
) -> None:
    root, env = secrets_root
    result = _secrets(env, "write", stdin=f"{line}\nEND 1\n")
    assert result.returncode != 0
    assert "is generated on the host" in result.stderr
    assert not (root / "secrets" / "lab.env").exists()


def test_a_too_short_admin_secret_on_the_host_is_refused_not_used(
    secrets_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = secrets_root
    lab_env = root / "secrets" / "lab.env"
    lab_env.write_text("LAB_GATEWAY_ADMIN_SECRET=short\n", encoding="utf-8")
    result = _secrets(env, "write", stdin=f"SET OPENAI_API_KEY=sk-{'a' * 30}\nEND 1\n")
    assert result.returncode != 0
    assert "is shorter than 32 characters" in result.stderr
    assert lab_env.read_text(encoding="utf-8") == "LAB_GATEWAY_ADMIN_SECRET=short\n"


def _validate(tmp_path: Path, values: str) -> subprocess.CompletedProcess[str]:
    argv = ["bash", str(DEPLOY / "secrets.sh"), "cispa1", "--local", "--from-file", "-"]
    return _run([*argv, "--validate-only"], env=FakeVm(tmp_path).env(), stdin=values)


def test_one_provider_key_is_enough(tmp_path: Path) -> None:
    result = _validate(tmp_path, f"OPENAI_API_KEY=sk-{'x' * 30}\nLAB_BUDGET_USD=5\n")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ("LAB_BUDGET_USD=5\n", "no provider key: give at least one of"),
        (f"OPENAI_API_KEY=sk-{'x' * 30}\n", "LAB_BUDGET_USD: required"),
        ("OPENAI_API_KEY=sk-short\nLAB_BUDGET_USD=5\n", "a provider key has 16 to 512 characters"),
        (
            f"OPENAI_API_KEY=sk-{'x' * 600}\nLAB_BUDGET_USD=5\n",
            "a provider key has 16 to 512 characters",
        ),
        (f"ANTHROPIC_API_KEY=sk-{'x' * 30}\nLAB_BUDGET_USD=5\n", "Anthropic key format"),
        (f"OPENAI_API_KEY=pk-{'x' * 30}\nLAB_BUDGET_USD=5\n", "OpenAI key format"),
        (f"OPENAI_API_KEY=sk-{'x' * 30}\nLAB_ENABLE_OPENAI=1\nLAB_BUDGET_USD=5\n", "LAB_ENABLE"),
        (f"GEMINI_API_KEY=AIza'{'x' * 30}\nLAB_BUDGET_USD=5\n", "GEMINI_API_KEY"),
    ],
)
def test_secrets_refuses_bad_provider_input_and_writes_nothing(
    tmp_path: Path, values: str, message: str
) -> None:
    result = _validate(tmp_path, values)
    assert result.returncode != 0, result.stdout
    assert message in result.stderr
    assert "x" * 30 not in result.stdout + result.stderr, "no key value is ever printed"
