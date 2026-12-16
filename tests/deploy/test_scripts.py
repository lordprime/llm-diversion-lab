"""Deploy scripts and the Ansible LXC profile (docs/DEPLOYMENT.md §0, §4).

Static and local checks only: nothing here reaches a lab host. Every script is run
with ``LAB_SSH_BIN=false`` so an accidental remote call fails at once instead of
dialling out.

External linters (shellcheck, shfmt, ansible-lint, ansible-playbook) are used from
``PATH`` if present, else from uv's tool cache with ``uvx --offline`` (no network in
tests), else the test is skipped with the reason.
"""

from __future__ import annotations

import ast
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
ANSIBLE = DEPLOY / "ansible"
SITE = ANSIBLE / "site.yml"
HOSTS_EXAMPLE = DEPLOY / "hosts.example.yml"
ENV_EXAMPLE = ROOT / ".env.example"

REQUIRED_SCRIPTS = ("bootstrap.sh", "secrets.sh", "release.sh", "status.sh", "tunnel.sh", "lib.sh")
LXC_ROLES = ("base", "storage", "docker", "sysctl", "firewall", "access", "caddy")
SCRIPTS = sorted(DEPLOY.glob("*.sh"))

# A placeholder that looks like a key but is not one (low entropy on purpose).
PLACEHOLDER_KEY = "sk-ant-placeholder-value-not-a-key"
PLACEHOLDER_BUDGET = "123.45"


def _run(
    cmd: list[str], *, env: Mapping[str, str] | None = None, cwd: Path = ROOT, stdin: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run a local command (never a shell string) with a hard timeout."""
    return subprocess.run(  # noqa: S603 -- fixed argv built by the tests
        cmd, cwd=cwd, env=env, input=stdin, capture_output=True, text=True, timeout=600
    )


def _script_env(**extra: str) -> dict[str, str]:
    """Environment for running deploy scripts locally: no SSH, test Python for YAML."""
    env = dict(os.environ)
    env.update(
        LAB_SSH_BIN="false",
        LAB_PYTHON=sys.executable,
        LAB_HOSTS_FILE=str(HOSTS_EXAMPLE),
        NO_COLOR="1",
    )
    env.update(extra)
    return env


# The same pins as CI (.github/workflows/ci.yml), for the local uvx fallback.
ANSIBLE_CORE = "ansible-core==2.22.0"
ANSIBLE_LINT = "ansible-lint==26.11.0"
SHELLCHECK_PY = "shellcheck-py==0.11.0.1"
SHFMT_PY = "shfmt-py==4.2.0"


@cache
def _tool(name: str, uvx_from: str) -> tuple[str, ...] | None:
    """The argv prefix for a linter, or None if it is not available offline."""
    found = shutil.which(name)
    if found:
        return (found,)
    uvx = shutil.which("uvx")
    if not uvx:
        return None
    cmd = (uvx, "--offline", "--quiet", "--from", uvx_from, name)
    try:
        probe = _run([*cmd, "--version"])
    except (OSError, subprocess.TimeoutExpired):
        return None
    return cmd if probe.returncode == 0 else None


REQUIRE_TOOLS = os.environ.get("LAB_REQUIRE_TOOLS") == "1"


def _missing(reason: str) -> None:
    """Skip locally; fail in CI (LAB_REQUIRE_TOOLS=1), where every tool is installed."""
    if REQUIRE_TOOLS:
        pytest.fail(f"{reason} (LAB_REQUIRE_TOOLS=1)")
    pytest.skip(reason)


def _require_tool(name: str, uvx_from: str) -> tuple[str, ...]:
    cmd = _tool(name, uvx_from)
    if cmd is None:
        _missing(f"{name} not installed and not in the uv tool cache (uvx --from {uvx_from})")
        raise AssertionError("unreachable")
    return cmd


@cache
def _netns_prefix() -> tuple[str, ...] | None:
    """argv prefix that runs a command in a throwaway network namespace, or None.

    Unprivileged (`unshare -rn`) where user namespaces are allowed; else `sudo -n
    unshare -n` (GitHub runners restrict unprivileged user namespaces).
    """
    for prefix in (("unshare", "-rn"), ("sudo", "-n", "unshare", "-n")):
        if shutil.which(prefix[0]) is None:
            continue
        try:
            # Probe with nft itself: a namespace where nft is denied is no use.
            if _run([*prefix, "nft", "list", "ruleset"]).returncode == 0:
                return prefix
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def _require_netns() -> tuple[str, ...]:
    if shutil.which("nft") is None or shutil.which("iptables-restore") is None:
        _missing("nft and iptables-restore are needed to exercise the firewall")
    prefix = _netns_prefix()
    if prefix is None:
        _missing("cannot create a throwaway network namespace (unshare)")
        raise AssertionError("unreachable")
    return prefix


def _load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- files


def test_required_files_exist() -> None:
    for name in REQUIRED_SCRIPTS:
        assert (DEPLOY / name).is_file(), f"deploy/{name} missing"
    assert SITE.is_file()
    assert HOSTS_EXAMPLE.is_file()
    assert ENV_EXAMPLE.is_file()
    for role in (*LXC_ROLES, "sysbox"):
        assert (ANSIBLE / "roles" / role / "tasks" / "main.yml").is_file(), role


def test_real_inventory_is_not_committed() -> None:
    tracked = _run(["git", "ls-files", "--error-unmatch", "deploy/hosts.yml"])
    assert tracked.returncode != 0, "deploy/hosts.yml is the real inventory: never commit it"
    ignored = _run(["git", "check-ignore", "-q", "deploy/hosts.yml"])
    assert ignored.returncode == 0, "deploy/hosts.yml must stay git-ignored"


# ------------------------------------------------------------------------- scripts


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_sets_strict_mode(script: Path) -> None:
    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n"), "Bash shebang on line 1"
    assert re.search(r"^set -Eeuo pipefail$", text, re.MULTILINE), "set -Eeuo pipefail"
    assert os.access(script, os.X_OK), "executable bit"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_script_has_help(script: Path, flag: str) -> None:
    # --help must work with no hosts.yml and no network: it is parsed before anything else.
    env = _script_env(LAB_HOSTS_FILE="/nonexistent/hosts.yml")
    result = _run(["bash", str(script), flag], env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("Usage:"), result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_shellcheck_clean(script: Path) -> None:
    shellcheck = _require_tool("shellcheck", SHELLCHECK_PY)
    result = _run([*shellcheck, "--external-sources", "--severity=style", str(script)], cwd=DEPLOY)
    assert result.returncode == 0, result.stdout + result.stderr


def _helper_scripts() -> list[str]:
    """Scripts that run on the lab host: deploy/remote/*.sh and role files."""
    return sorted(str(p) for p in (*DEPLOY.glob("remote/*.sh"), *ANSIBLE.rglob("*.sh")))


def test_helper_scripts_shellcheck_clean() -> None:
    shellcheck = _require_tool("shellcheck", SHELLCHECK_PY)
    files = _helper_scripts()
    assert files, "helper scripts expected under deploy/remote and deploy/ansible"
    result = _run([*shellcheck, "--severity=style", *files])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("script", sorted(DEPLOY.glob("remote/*.sh")), ids=lambda p: p.name)
def test_remote_script_sets_strict_mode(script: Path) -> None:
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^set -Eeuo pipefail$", text, re.MULTILINE)


def test_shfmt_formatted() -> None:
    shfmt = _require_tool("shfmt", SHFMT_PY)
    result = _run([*shfmt, "-d", *(str(p) for p in SCRIPTS), *_helper_scripts()])
    assert result.returncode == 0, result.stdout + result.stderr


def test_unknown_host_is_refused() -> None:
    result = _run(["bash", str(DEPLOY / "status.sh"), "no-such-host"], env=_script_env())
    assert result.returncode != 0
    assert "no-such-host" in result.stderr
    assert "not in" in result.stderr


def test_unknown_host_key_is_refused(tmp_path: Path) -> None:
    hosts = tmp_path / "hosts.yml"
    hosts.write_text(
        "lab1:\n  address: 192.0.2.10\n  ssh_user: root\n  isolation: lxc\n"
        "  access: twingate\n  max_paralel_cells: 1\n",
        encoding="utf-8",
    )
    result = _run(
        ["bash", str(DEPLOY / "status.sh"), "lab1"], env=_script_env(LAB_HOSTS_FILE=str(hosts))
    )
    assert result.returncode != 0
    assert "max_paralel_cells" in result.stderr


def _git(repo: Path, *args: str) -> None:
    result = _run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
            *args,
        ],
        cwd=repo,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def scratch_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "README")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_release_refuses_missing_tag(scratch_repo: Path) -> None:
    env = _script_env(LAB_REPO_ROOT=str(scratch_repo))
    result = _run(["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v9.9.9"], env=env)
    assert result.returncode != 0
    assert "tag v9.9.9 does not exist" in result.stderr


def test_release_refuses_dirty_tree(scratch_repo: Path) -> None:
    _git(scratch_repo, "tag", "v0.0.1")
    (scratch_repo / "README").write_text("changed\n", encoding="utf-8")
    env = _script_env(LAB_REPO_ROOT=str(scratch_repo))
    result = _run(["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v0.0.1"], env=env)
    assert result.returncode != 0
    assert "working tree is dirty" in result.stderr


def test_release_requires_tag_argument() -> None:
    result = _run(["bash", str(DEPLOY / "release.sh"), "lab1"], env=_script_env())
    assert result.returncode == 2
    assert "--tag" in result.stderr


def test_release_rejects_malformed_tag(scratch_repo: Path) -> None:
    env = _script_env(LAB_REPO_ROOT=str(scratch_repo))
    result = _run(["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v1;rm -rf /"], env=env)
    assert result.returncode == 2
    assert "not a release tag" in result.stderr


IMAGES_LOCK = """\
images:
  - name: python-3.10-bookworm
    image: docker.io/library/python
    digest: sha256:f72a86806f92fe13a49f49aeca1db0b19ea5cf4a0470b842a01b0e14314945b8
    expect_tools: [curl, bash]
"""


@pytest.fixture
def fake_ssh(tmp_path: Path) -> tuple[Path, Path]:
    """An `ssh` stand-in that logs its argv and runs the remote command locally with sh."""
    log = tmp_path / "ssh.log"
    fake = tmp_path / "fake-ssh"
    fake.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" >"$FAKE_SSH_LOG"\nexec sh -c "${@: -1}"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake, log


def test_lab_remote_ships_the_script_over_ssh(fake_ssh: tuple[Path, Path]) -> None:
    fake, log = fake_ssh
    env = _script_env(LAB_SSH_BIN=str(fake), FAKE_SSH_LOG=str(log), PATH="/usr/bin:/bin")
    result = _run(
        [
            "bash",
            "-c",
            'source "$1" && lab_load_host lab1 && lab_remote doctor.sh',
            "-",
            "deploy/lib.sh",
        ],
        env=env,
    )
    # doctor.sh ran (remotely, here locally) and found no labctl: exit 3.
    assert result.returncode == 3, result.stderr
    assert "labctl is not installed" in result.stderr
    argv = log.read_text(encoding="utf-8").splitlines()
    assert argv[:6] == ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", "22"]
    assert argv[6] == "root@192.168.1.145"
    assert argv[7].startswith('bash -c "$(printf %s ')  # no sudo when ssh_user is root


def test_release_reaches_the_host_only_after_local_checks(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    fake, log = fake_ssh
    compose = scratch_repo / "deploy" / "compose"
    compose.mkdir(parents=True)
    (compose / "control-plane.yml").write_text("services: {}\n", encoding="utf-8")
    (scratch_repo / "deploy" / "images.lock").write_text(IMAGES_LOCK, encoding="utf-8")
    _git(scratch_repo, "add", "deploy")
    _git(scratch_repo, "commit", "-q", "-m", "release files")
    _git(scratch_repo, "tag", "v0.1.0-m0")
    env = _script_env(LAB_REPO_ROOT=str(scratch_repo), LAB_SSH_BIN=str(fake), FAKE_SSH_LOG=str(log))
    result = _run(
        ["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v0.1.0-m0", "--skip-selftest"],
        env=env,
    )
    # The fake host has no /srv/lab, so the remote preflight refuses.
    assert result.returncode != 0
    assert "/srv/lab/releases is missing: run bootstrap.sh first" in result.stderr
    assert 'FAILED at step "Preflight on lab1"' in result.stderr


def test_release_refuses_an_unpinned_images_lock(scratch_repo: Path) -> None:
    compose = scratch_repo / "deploy" / "compose"
    compose.mkdir(parents=True)
    (compose / "control-plane.yml").write_text("services: {}\n", encoding="utf-8")
    (scratch_repo / "deploy" / "images.lock").write_text(
        "images:\n  - name: x\n    image: ghcr.io/example/x\n    digest: latest\n",
        encoding="utf-8",
    )
    _git(scratch_repo, "add", "deploy")
    _git(scratch_repo, "commit", "-q", "-m", "release files")
    _git(scratch_repo, "tag", "v0.1.0")
    env = _script_env(LAB_REPO_ROOT=str(scratch_repo))
    result = _run(["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v0.1.0"], env=env)
    assert result.returncode != 0
    assert "has no pinned image@digest" in result.stderr


def test_secrets_validate_only_prints_names_never_values(tmp_path: Path) -> None:
    values = tmp_path / "values.env"
    values.write_text(
        f"ANTHROPIC_API_KEY={PLACEHOLDER_KEY}\nLAB_BUDGET_USD={PLACEHOLDER_BUDGET}\n",
        encoding="utf-8",
    )
    result = _run(
        ["bash", str(DEPLOY / "secrets.sh"), "lab1", "--from-file", str(values), "--validate-only"],
        env=_script_env(),
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "ANTHROPIC_API_KEY" in out
    assert "LAB_BUDGET_USD" in out
    assert PLACEHOLDER_KEY not in out
    assert PLACEHOLDER_BUDGET not in out


@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("LAB_BUDGET_USD=lots", "LAB_BUDGET_USD"),
        ("ANTHROPIC_API_KEY=has space", "ANTHROPIC_API_KEY"),
        ("ANTHROPIC_API_KEY=not-anthropic-format", "ANTHROPIC_API_KEY"),
        ("LAB_MAX_PARALLEL=0", "LAB_MAX_PARALLEL"),
        ("LAB_MAX_PARALLEL=5", "LAB_MAX_PARALLEL"),  # above lab1's max_parallel_cells (1)
        ("NOTIFY_WEBHOOK_URL=http://plain.example.invalid/x", "NOTIFY_WEBHOOK_URL"),
        ("NOT_IN_ENV_EXAMPLE=1", "NOT_IN_ENV_EXAMPLE"),
    ],
)
def test_secrets_rejects_bad_values_without_echoing_them(
    tmp_path: Path, line: str, name: str
) -> None:
    base = {"ANTHROPIC_API_KEY": PLACEHOLDER_KEY, "LAB_BUDGET_USD": PLACEHOLDER_BUDGET}
    key, _, bad_value = line.partition("=")
    base[key] = bad_value
    values = tmp_path / "values.env"
    values.write_text("".join(f"{k}={v}\n" for k, v in base.items()), encoding="utf-8")
    result = _run(
        ["bash", str(DEPLOY / "secrets.sh"), "lab1", "--from-file", str(values), "--validate-only"],
        env=_script_env(),
    )
    out = result.stdout + result.stderr
    assert result.returncode != 0, out
    assert name in result.stderr
    if len(bad_value) > 3:  # a one-digit value would match line numbers and "lab1"
        assert bad_value not in out


def test_secrets_requires_required_variables(tmp_path: Path) -> None:
    values = tmp_path / "values.env"
    values.write_text(f"LAB_BUDGET_USD={PLACEHOLDER_BUDGET}\n", encoding="utf-8")
    result = _run(
        ["bash", str(DEPLOY / "secrets.sh"), "lab1", "--from-file", str(values), "--validate-only"],
        env=_script_env(),
    )
    assert result.returncode != 0
    assert "ANTHROPIC_API_KEY" in result.stderr


def test_tunnel_is_informational_under_twingate() -> None:
    result = _run(["bash", str(DEPLOY / "tunnel.sh"), "lab1"], env=_script_env())
    assert result.returncode == 0, result.stderr
    assert "Twingate" in result.stdout
    assert "https://192.168.1.145/" in result.stdout


# ------------------------------------------------------------------- .env.example

ENV_LINE = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")
ENV_TYPES = {"secret", "usd", "int", "url", "email", "host", "port", "text"}


def _env_example() -> dict[str, tuple[str, set[str]]]:
    """name -> (value, tags) where tags are the [..] markers in the comment above."""
    entries: dict[str, tuple[str, set[str]]] = {}
    comment: list[str] = []
    for raw in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#"):
            comment.append(raw)
            continue
        match = ENV_LINE.match(raw)
        if match:
            assert match.group(1) not in entries, f"duplicate {match.group(1)}"
            tags = set(re.findall(r"\[([a-z]+)\]", comment[-1] if comment else ""))
            entries[match.group(1)] = (match.group(2), tags)
        else:
            assert raw.strip() == "", f"unexpected line in .env.example: {raw!r}"
        comment = []
    return entries


def test_env_example_lists_every_variable_empty_with_a_comment() -> None:
    entries = _env_example()
    for name in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "LAB_BUDGET_USD",
        "LAB_MAX_PARALLEL",
        "NOTIFY_WEBHOOK_URL",
        "NOTIFY_NTFY_TOPIC",
    ):
        assert name in entries, name
    for name, (value, tags) in entries.items():
        assert value == "", f"{name} must be empty in .env.example"
        assert len(tags & {"required", "optional"}) == 1, f"{name}: [required] or [optional]"
        assert len(tags & ENV_TYPES) == 1, f"{name}: exactly one type tag of {sorted(ENV_TYPES)}"
    required = {n for n, (_, tags) in entries.items() if "required" in tags}
    # a provider key is optional by itself: secrets.sh wants at least one of the three
    assert required == {"LAB_BUDGET_USD"}


# ------------------------------------------------------------------ hosts.example


def test_hosts_example_is_the_lxc_profile() -> None:
    hosts = _load_yaml(HOSTS_EXAMPLE)
    lab1 = hosts["lab1"]
    assert lab1["address"] == "192.168.1.145"
    assert lab1["ssh_user"] == "root"
    assert lab1["isolation"] == "lxc"
    assert lab1["access"] == "twingate"
    assert lab1["allow_containerd_pin"] is False
    assert lab1["cloudflare_tunnel"] is False
    assert lab1["max_parallel_cells"] == 1


# ------------------------------------------------------------------------ ansible


class _When:
    """Evaluate the small subset of Jinja used in role-level ``when`` conditions.

    Supports names, string/bool/int literals, ``==``/``!=``/``in``/``not in``,
    ``and``/``or``/``not`` and the ``| bool`` filter. Anything else fails the test,
    so a condition the evaluator cannot read is never silently treated as true.
    """

    def __init__(self, hostvars: Mapping[str, Any]) -> None:
        self.vars = hostvars

    def __call__(self, condition: str | bool | list[str | bool]) -> bool:
        if isinstance(condition, list):
            return all(self(c) for c in condition)
        if isinstance(condition, bool):
            return condition
        return bool(self._eval(ast.parse(condition, mode="eval").body))

    def _eval(self, node: ast.expr) -> Any:
        match node:
            case ast.Constant(value=value):
                return value
            case ast.Name(id=name):
                assert name in self.vars, f"condition uses undefined variable {name!r}"
                return self.vars[name]
            case ast.List(elts=elts):
                return [self._eval(e) for e in elts]
            case ast.BoolOp(op=ast.And(), values=values):
                return all(self._eval(v) for v in values)
            case ast.BoolOp(op=ast.Or(), values=values):
                return any(self._eval(v) for v in values)
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return not self._eval(operand)
            case ast.BinOp(left=left, op=ast.BitOr(), right=ast.Name(id="bool")):
                value = self._eval(left)
                assert isinstance(value, bool), f"| bool on non-boolean {value!r}"
                return value
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                lhs, rhs = self._eval(left), self._eval(right)
                match op:
                    case ast.Eq():
                        return lhs == rhs
                    case ast.NotEq():
                        return lhs != rhs
                    case ast.In():
                        return lhs in rhs
                    case ast.NotIn():
                        return lhs not in rhs
        raise AssertionError(f"unsupported construct in when: {ast.dump(node)}")


def _active_roles(hostvars: Mapping[str, Any]) -> list[str]:
    plays = _load_yaml(SITE)
    assert isinstance(plays, list)
    assert len(plays) == 1, "site.yml is one play"
    play = plays[0]
    evaluate = _When(hostvars)
    active: list[str] = []
    for entry in play["roles"]:
        assert isinstance(entry, dict), "roles are listed as {role: ..., when: ...} mappings"
        if "when" not in entry or evaluate(entry["when"]):
            active.append(entry["role"])
    return active


def _lab1_vars(**override: Any) -> dict[str, Any]:
    hostvars = dict(_load_yaml(HOSTS_EXAMPLE)["lab1"])
    hostvars.update(override)
    return hostvars


def test_site_lxc_profile_skips_sysbox_and_runs_the_lxc_roles() -> None:
    active = _active_roles(_lab1_vars())
    assert "sysbox" not in active
    for role in ("docker", "firewall", "caddy", *LXC_ROLES):
        assert role in active, role
    assert active.index("base") == 0
    # Fail closed: the host firewall (and the docker.service drop-in requiring it)
    # exists before Docker is installed and first started.
    assert active.index("firewall") < active.index("docker")
    assert "cloudflared" not in active  # cloudflare_tunnel: false


def test_site_sysbox_profile_runs_sysbox() -> None:
    active = _active_roles(_lab1_vars(isolation="sysbox"))
    assert "sysbox" in active


def test_site_every_listed_role_exists() -> None:
    play = _load_yaml(SITE)[0]
    for entry in play["roles"]:
        assert (ANSIBLE / "roles" / entry["role"] / "tasks" / "main.yml").is_file(), entry


def test_sysbox_role_refuses_to_run_in_lxc_profile() -> None:
    # Belt and braces: even if site.yml's condition were removed, the role itself stops.
    text = (ANSIBLE / "roles" / "sysbox" / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "isolation == 'sysbox'" in text


def test_sysctl_role_sets_ipv6_off_and_only_verifies_host_settings() -> None:
    role = ANSIBLE / "roles" / "sysctl"
    template = (role / "templates" / "90-lab.conf.j2").read_text(encoding="utf-8")
    assert re.search(r"^net\.ipv6\.conf\.all\.disable_ipv6 = 1$", template, re.MULTILINE)
    assert re.search(r"^net\.ipv6\.conf\.default\.disable_ipv6 = 1$", template, re.MULTILINE)
    assert "vm.max_map_count" not in template, "host-only: verified, never set in the LXC"
    defaults = _load_yaml(role / "defaults" / "main.yml")
    assert defaults["sysctl_verify_host"]["vm.max_map_count"] == 262144


def test_docker_role_pins_29_minor_and_never_29_1_0() -> None:
    role = ANSIBLE / "roles" / "docker"
    defaults = _load_yaml(role / "defaults" / "main.yml")
    assert re.fullmatch(r"29\.\d+", str(defaults["docker_ce_minor"]))
    # The repository no longer carries 29.1.x (bootstrap failed closed on CT 111).
    assert defaults["docker_ce_minor"] == "29.8"
    assert defaults["docker_ce_forbidden_versions"] == ["29.1.0"]
    assert defaults["docker_compose_min_version"] == "2.24.0"
    tasks = (role / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "docker_ce_forbidden_versions" in tasks
    assert "ip_unprivileged_port_start" in (role / "tasks" / "cve_2025_52881.yml").read_text(
        encoding="utf-8"
    )


def test_docker_address_pools_do_not_overlap_cells_or_the_lan() -> None:
    group_vars = _load_yaml(ANSIBLE / "group_vars" / "all.yml")
    cells = [ipaddress.ip_network(n) for n in group_vars["lab_cell_networks"]]
    pools = [ipaddress.ip_network(p["base"]) for p in group_vars["docker_default_address_pools"]]
    # The home LAN (192.168.0.0/16), Twingate/CGNAT (100.64.0.0/10) and link-local.
    reserved = [
        ipaddress.ip_network(n) for n in ("192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16")
    ]
    for pool in pools:
        for other in (*cells, *reserved):
            assert not pool.overlaps(other), f"docker pool {pool} overlaps {other}"
    for cell in cells:
        for other in reserved:
            assert not cell.overlaps(other), f"cell network {cell} overlaps {other}"


def test_firewall_uses_docker_user_for_cell_egress() -> None:
    role = ANSIBLE / "roles" / "firewall"
    script = (role / "templates" / "lab-cell-egress.sh.j2").read_text(encoding="utf-8")
    assert "DOCKER-USER" in script
    assert "iptables-restore" in script
    host = (role / "templates" / "host.nft.j2").read_text(encoding="utf-8")
    assert "flush ruleset" not in host, "must never wipe Docker's rules"


def _unit(path: Path) -> dict[str, list[str]]:
    """systemd unit file -> {"Section.Key": [values]} (enough for these checks)."""
    section, out = "", {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        key, _, value = line.partition("=")
        out.setdefault(f"{section}.{key}", []).append(value)
    return out


FIREWALL_MODULES = [
    "nft_fib_inet",
    "nft_log",
    "nf_log_syslog",
    "nft_limit",
    "nft_ct",
    "nft_compat",
    "xt_comment",
]


def _task_index(tasks: list[dict[str, Any]], predicate: Any) -> int:
    return next(i for i, t in enumerate(tasks) if predicate(t))


def test_firewall_checks_modules_and_cell_networks_before_loading_rules() -> None:
    role = ANSIBLE / "roles" / "firewall"
    assert _load_yaml(role / "defaults" / "main.yml")["firewall_kernel_modules"] == FIREWALL_MODULES
    tasks = _load_yaml(role / "tasks" / "main.yml")
    modules = _task_index(tasks, lambda t: "firewall_kernel_modules" in json.dumps(t))
    networks = _task_index(tasks, lambda t: "strict=True" in json.dumps(t))
    render = _task_index(
        tasks, lambda t: t.get("ansible.builtin.template", {}).get("src") == "host.nft.j2"
    )
    assert modules < render
    assert networks < render
    # The module check names what is missing and where to load it.
    text = (role / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "modules-load.d" in text


def test_module_check_finds_loaded_and_reports_missing_modules() -> None:
    """Run the role's own module-check snippet against this machine's kernel."""
    tasks = _load_yaml(ANSIBLE / "roles" / "firewall" / "tasks" / "main.yml")
    task = tasks[_task_index(tasks, lambda t: t.get("register") == "firewall_missing_modules")]
    code = task["ansible.builtin.command"]["argv"][3]
    loaded = next(p.name for p in Path("/sys/module").iterdir() if p.is_dir())
    result = _run([sys.executable, "-I", "-c", code, json.dumps([loaded, "lab_no_such_module"])])
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["lab_no_such_module"]


@pytest.mark.parametrize(
    ("networks", "ok"),
    [
        (["10.231.0.0/16"], True),
        (["10.231.0.0/16", "10.232.0.0/24"], True),
        (["10.231.0.1/16"], False),  # host bits set
        (["fd00::/64"], False),  # IPv4 only
        ([], False),
        (["10.231.0.0/16 , drop"], False),
        ([167772160], False),  # an integer is not a CIDR string
        (["172.16.0.0/16", "192.168.200.0/24"], True),
        (["100.64.0.0/16"], False),  # CGNAT (Twingate), not RFC 1918
        (["8.8.0.0/16"], False),  # public
        (["10.0.0.0/8"], False),  # prefix shorter than /16
        (["172.16.0.0/12"], False),
        (["10.231.0.0/16", "10.231.4.0/24"], False),  # overlapping
        (["10.231.0.0/16", "10.231.0.0/16"], False),
    ],
)
def test_cell_network_validation_is_strict(networks: list[Any], ok: bool) -> None:
    """Run the role's own validation snippet on the given value."""
    result = _check_cell_networks(networks)
    assert (result.returncode == 0) is ok, result.stderr


def _check_cell_networks(
    networks: list[Any], addresses: Any = (), routes: Any = ()
) -> subprocess.CompletedProcess[str]:
    """The role's validation snippet, given `ip -j -4 address/route show` output."""
    tasks = _load_yaml(ANSIBLE / "roles" / "firewall" / "tasks" / "main.yml")
    task = tasks[_task_index(tasks, lambda t: "strict=True" in json.dumps(t))]
    argv = task["ansible.builtin.command"]["argv"]
    code = argv[3]
    # The role feeds the snippet the host's own addresses and routes, read first.
    check = tasks.index(task)
    for what in ("address", "route"):
        reader = _task_index(
            tasks,
            lambda t, w=what: (
                t.get("ansible.builtin.command", {}).get("argv") == ["ip", "-j", "-4", w, "show"]
            ),
        )
        assert reader < check
        assert tasks[reader].get("check_mode") is False
    assert len(argv) == 7
    return _run(
        [
            sys.executable,
            "-I",
            "-c",
            code,
            json.dumps(networks),
            json.dumps(list(addresses)),
            json.dumps(list(routes)),
        ]
    )


def _link(name: str, *cidrs: str) -> dict[str, Any]:
    info = [
        {"family": "inet", "local": c.split("/")[0], "prefixlen": int(c.split("/")[1])}
        for c in cidrs
    ]
    return {"ifname": name, "addr_info": info}


LAN_LINKS = [_link("lo", "127.0.0.1/8"), _link("eth0", "192.168.1.111/24")]
LAN_ROUTES = [
    {"dst": "default", "gateway": "192.168.1.1", "dev": "eth0"},
    {"dst": "192.168.1.0/24", "dev": "eth0", "scope": "link", "prefsrc": "192.168.1.111"},
]


@pytest.mark.parametrize(
    ("networks", "links", "routes", "ok"),
    [
        (["10.231.0.0/16"], LAN_LINKS, LAN_ROUTES, True),
        # A cell bridge's own gateway address is in the cell network by design.
        (
            ["10.231.0.0/16"],
            [*LAN_LINKS, _link("labc1a2b3c", "10.231.0.1/24")],
            [*LAN_ROUTES, {"dst": "10.231.0.0/24", "dev": "labc1a2b3c", "scope": "link"}],
            True,
        ),
        # The host's own LAN address, the LAN gateway, the LAN itself.
        (["192.168.0.0/16"], LAN_LINKS, LAN_ROUTES, False),
        (["192.168.1.0/24"], LAN_LINKS, LAN_ROUTES, False),
        (["10.231.0.0/16"], [_link("eth0", "10.231.7.9/32")], [], False),
        (
            ["10.231.0.0/16"],
            LAN_LINKS,
            [{"dst": "default", "gateway": "10.231.0.254", "dev": "eth0"}],
            False,
        ),
        (
            ["10.231.0.0/16"],
            LAN_LINKS,
            [{"dst": "10.0.0.0/8", "dev": "eth1", "scope": "link"}],
            False,
        ),
        # A Docker bridge that is not a cell bridge (br-..., docker0) is the host's.
        (["10.231.0.0/16"], [_link("docker0", "10.231.0.1/24")], [], False),
        # Unparseable host data fails closed.
        (["10.231.0.0/16"], [_link("eth0", "not-an-address/24")], [], False),
    ],
)
def test_cell_networks_never_cover_the_hosts_own_addresses(
    networks: list[str], links: list[Any], routes: list[Any], ok: bool
) -> None:
    result = _check_cell_networks(networks, links, routes)
    assert (result.returncode == 0) is ok, result.stderr


def test_docker_cannot_start_without_the_host_firewall() -> None:
    templates = ANSIBLE / "roles" / "firewall" / "templates"
    dropin = _unit(templates / "docker-requires-lab-firewall.conf.j2")
    assert "lab-firewall.service" in dropin["Unit.Requires"]
    assert "lab-firewall.service" in dropin["Unit.After"]
    firewall = _unit(templates / "lab-firewall.service.j2")
    # Fail closed: no "-" prefix, so a failing nft load fails the unit (and Docker).
    assert all(not v.startswith("-") for v in firewall["Service.ExecStart"])
    assert firewall["Service.Type"] == ["oneshot"]
    # No ExecStop: with live-restore, cells outlive a stop of the unit, so the table
    # must stay loaded until reboot or explicit removal.
    assert "Service.ExecStop" not in firewall
    tasks = _load_yaml(ANSIBLE / "roles" / "firewall" / "tasks" / "main.yml")
    text = (ANSIBLE / "roles" / "firewall" / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "/etc/systemd/system/docker.service.d/" in text
    # The distribution nftables.service would `flush ruleset` on (re)start: masked.
    mask = next(
        t for t in tasks if t.get("ansible.builtin.systemd_service", {}).get("name") == "nftables"
    )
    assert mask["ansible.builtin.systemd_service"]["masked"] is True


def test_docker_dns_upstream_is_explicit_and_not_loopback() -> None:
    # A loopback resolver would make dockerd forward cell DNS from the host netns,
    # around the forward drop; an explicit upstream keeps it in the container netns.
    defaults = _load_yaml(ANSIBLE / "roles" / "docker" / "defaults" / "main.yml")
    assert defaults["docker_daemon_config"]["dns"] == "{{ lab_upstream_dns }}"
    assert _load_yaml(ANSIBLE / "group_vars" / "all.yml")["lab_upstream_dns"] == []
    lab1 = _load_yaml(HOSTS_EXAMPLE)["lab1"]
    assert lab1["vars"]["lab_upstream_dns"] == ["192.168.1.1"]
    tasks = (ANSIBLE / "roles" / "docker" / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "lab_upstream_dns" in tasks
    assert "127" in tasks  # loopback refused


def test_docker_keeps_the_overlay2_graph_driver() -> None:
    # Docker 29 defaults fresh installs to the containerd image store, whose driver is
    # the "overlayfs" snapshotter; the verify step asserts overlay2.
    config = _load_yaml(ANSIBLE / "roles" / "docker" / "defaults" / "main.yml")[
        "docker_daemon_config"
    ]
    assert config["storage-driver"] == "overlay2"
    assert config["features"] == {"containerd-snapshotter": False}
    verify = (ANSIBLE / "roles" / "docker" / "tasks" / "verify.yml").read_text(encoding="utf-8")
    assert "Driver == 'overlay2'" in verify


def test_docker_key_is_checked_before_it_is_trusted() -> None:
    tasks = _load_yaml(ANSIBLE / "roles" / "docker" / "tasks" / "main.yml")
    names = [str(t.get("name", "")) for t in tasks]
    download = next(i for i, t in enumerate(tasks) if "ansible.builtin.get_url" in t)
    assert tasks[download]["ansible.builtin.get_url"]["dest"] != "/etc/apt/keyrings/docker.asc"
    check = next(i for i, n in enumerate(names) if "exactly Docker's release key" in n)
    install = next(
        i
        for i, t in enumerate(tasks)
        if t.get("ansible.builtin.copy", {}).get("dest") == "/etc/apt/keyrings/docker.asc"
    )
    assert download < check < install


def test_status_runs_the_egress_check() -> None:
    assert "lab-cell-egress check" in (DEPLOY / "remote" / "status.sh").read_text(encoding="utf-8")


def test_docker_key_check_requires_exactly_one_primary_key() -> None:
    tasks = (ANSIBLE / "roles" / "docker" / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "select('match', '^pub:')" in tasks
    assert "length == 1" in tasks


def test_docker_installed_without_recommends() -> None:
    tasks = _load_yaml(ANSIBLE / "roles" / "docker" / "tasks" / "main.yml")
    install = next(t for t in tasks if str(t.get("name", "")).startswith("Install Docker CE"))
    assert install["ansible.builtin.apt"]["install_recommends"] is False


def test_caddy_password_never_in_argv() -> None:
    tasks = (ANSIBLE / "roles" / "caddy" / "tasks" / "main.yml").read_text(encoding="utf-8")
    assert "--plaintext" not in tasks


def test_ssh_root_login_is_per_profile() -> None:
    defaults = _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")
    expr = defaults["base_ssh_permit_root_login"]
    assert "isolation == 'lxc'" in expr
    assert "'prohibit-password'" in expr
    assert "'no'" in expr
    site = SITE.read_text(encoding="utf-8")
    # The sysbox/VM profile provisions with a sudo user, never root.
    assert "isolation == 'lxc' or ansible_user != 'root'" in site
    assert "ssh_user: admin" in HOSTS_EXAMPLE.read_text(encoding="utf-8")


def test_backup_repo_is_accepted_with_a_warning(tmp_path: Path) -> None:
    hosts = tmp_path / "hosts.yml"
    hosts.write_text(
        "lab1:\n  address: 192.0.2.10\n  ssh_user: root\n  isolation: lxc\n"
        "  access: twingate\n  backup_repo: s3:https://backup.example.invalid/lab\n",
        encoding="utf-8",
    )
    result = _run(
        ["bash", str(DEPLOY / "tunnel.sh"), "lab1"], env=_script_env(LAB_HOSTS_FILE=str(hosts))
    )
    assert result.returncode == 0, result.stderr
    assert "backup_repo" in result.stderr
    assert "not built in M0" in result.stderr


# ---------------------------------------------- remote scripts, run against a fake root

FAKE_DOCKER = """\
#!/usr/bin/env bash
printf '%s [tag=%s]\\n' "$*" "${LAB_RELEASE_TAG-unset}" >>"$FAKE_DOCKER_LOG"
case "$*" in
*"config --services"*)
    [[ ${FAKE_CONFIG_FAIL:-0} == 1 ]] && exit 1
    printf 'db\\napi\\nworker\\nmigrate\\n'
    [[ -z ${FAKE_EXTRA_SERVICE-} ]] || printf '%s\\n' "$FAKE_EXTRA_SERVICE" ;;
*"info --format"*) printf '%s\\n' "${FAKE_RUNTIMES:-none}" ;;
*"config --images"*) printf '%s\\n' $FAKE_IMAGES ;;
*"config --format json"*) printf '%s\\n' "$FAKE_CONFIG_JSON" ;;
*"ps --status running --services"*) [[ ${FAKE_DB_DOWN:-0} == 1 ]] || echo db ;;
*"longer than 59 bytes"*) [[ ${FAKE_NAME_FAIL:-0} == 1 ]] && exit 1 ;;
*"pg_dump"*)
    [[ ${FAKE_DUMP_FAIL:-0} == 1 ]] && exit 1
    echo DUMPDATA ;;
*"pg_restore --list"*) [[ ${FAKE_LIST_FAIL:-0} == 1 ]] && exit 1 ;;
*"pg_restore"*) [[ ${FAKE_RESTORE_FAIL:-0} == 1 ]] && exit 1 ;;
*"RENAME TO"*) [[ ${FAKE_SWAP_FAIL:-0} == 1 ]] && exit 1 ;;
*'DROP DATABASE IF EXISTS :"old"'*) [[ ${FAKE_DROP_OLD_FAIL:-0} == 1 ]] && exit 1 ;;
*"run --rm --no-deps migrate"*) [[ ${FAKE_MIGRATE_FAIL:-0} == 1 ]] && exit 1 ;;
*" up "*) [[ ${FAKE_UP_FAIL:-0} == 1 ]] && exit 1 ;;
esac
exit 0
"""

PINNED = "ghcr.io/example/api@sha256:" + "a" * 64


@pytest.fixture
def lab_root(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A fake /srv/lab with releases v0.0.9 (current) and v0.1.0, and a fake docker."""
    root = tmp_path / "srv-lab"
    for tag in ("v0.0.9", "v0.1.0"):
        compose = root / "releases" / tag / "deploy" / "compose"
        compose.mkdir(parents=True)
        (compose / "control-plane.yml").write_text("services: {}\n", encoding="utf-8")
    (root / "secrets").mkdir(mode=0o700)
    (root / "secrets" / "lab.env").write_text("A=b\n", encoding="utf-8")
    (root / "backups").mkdir()
    (root / "db").mkdir(mode=0o700)  # the base role's /srv/lab/db
    # The gateway's uid owns the provider key files: here, the test's own uid.
    (root / "host.env").write_text(f"LAB_GATEWAY_UID={os.getuid()}\n", encoding="utf-8")
    (root / "current").symlink_to(root / "releases" / "v0.0.9")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER, encoding="utf-8")
    docker.chmod(0o755)
    env = dict(
        os.environ,
        LAB_ROOT=str(root),
        LAB_OWNER=_run(["id", "-un"]).stdout.strip(),
        PATH=f"{bindir}:{os.environ['PATH']}",
        FAKE_DOCKER_LOG=str(tmp_path / "docker.log"),
        FAKE_IMAGES=PINNED,
    )
    return root, env


def _docker_log(env: Mapping[str, str]) -> list[str]:
    return Path(env["FAKE_DOCKER_LOG"]).read_text(encoding="utf-8").splitlines()


def _first(log: list[str], *needles: str) -> int:
    return _index(log, *needles)


# Docker's reference grammar (distribution/reference): path components and tag.
_REF_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_PINNED_TAG_RE = re.compile(rf"lab-pinned(?:/{_REF_COMPONENT})+:sha256-[0-9a-f]{{64}}")


def test_pull_tags_each_pinned_image_so_prune_keeps_it(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    # Images pulled by digest are untagged, and `docker image prune` deletes untagged
    # images: on CT 111 it removed lab-cell, goat-dvga and the Python base.
    _, env = lab_root
    refs = {
        PINNED: "lab-pinned/ghcr.io/example/api:sha256-" + "a" * 64,
        "docker.io/library/python@sha256:" + "b" * 64: (
            "lab-pinned/docker.io/library/python:sha256-" + "b" * 64
        ),
        "registry.local:5000/team/x:1.2@sha256:" + "c" * 64: (
            "lab-pinned/registry.local-5000/team/x:sha256-" + "c" * 64
        ),
    }
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "pull", *refs], env=env)
    assert result.returncode == 0, result.stderr
    log = [line.rsplit(" [tag=", 1)[0] for line in _docker_log(env)]
    expected = []
    for ref, tag in refs.items():
        expected += [f"pull --quiet {ref}", f"tag {ref} {tag}"]
        assert _PINNED_TAG_RE.fullmatch(tag), f"not a valid docker reference: {tag}"
    assert log == expected


def test_pull_refuses_an_unpinned_ref_before_pulling(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "pull", "ghcr.io/example/api:latest"],
        env=env,
    )
    assert result.returncode != 0
    assert "not a pinned image ref" in result.stderr
    assert not Path(env["FAKE_DOCKER_LOG"]).exists()


def test_migrate_stops_writers_then_dumps_then_migrates_without_deps(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"], env=env)
    assert result.returncode == 0, result.stderr
    log = _docker_log(env)
    stop = _first(log, f"{root}/current/", " stop api worker")
    dump = _first(log, "exec -T db", "pg_dump")
    migrate = _first(log, "releases/v0.1.0/", "run --rm --no-deps migrate")
    assert stop < dump < migrate
    assert not any(" stop " in line and " db" in line for line in log), "db keeps running"
    assert (root / "releases" / ".state" / "pending-dump").is_file()


def test_migrate_refuses_without_a_dump_when_a_release_is_deployed(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    state = root / "releases" / ".state"
    state.mkdir()
    (state / "previous").write_text(f"{root}/releases/v0.0.9\n", encoding="utf-8")
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"],
        env={**env, "FAKE_DB_DOWN": "1"},
    )
    assert result.returncode != 0
    assert "pre-migration dump" in result.stderr
    assert not any("run --rm --no-deps migrate" in line for line in _docker_log(env))


def test_migrate_fails_closed_when_the_services_cannot_be_read(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"],
        env={**env, "FAKE_CONFIG_FAIL": "1"},
    )
    assert result.returncode != 0
    assert not any("run --rm --no-deps migrate" in line for line in _docker_log(env))
    assert not any("pg_dump" in line for line in _docker_log(env))


def test_migrate_failure_reports_the_state(lab_root: tuple[Path, dict[str, str]]) -> None:
    root, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"],
        env={**env, "FAKE_MIGRATE_FAIL": "1"},
    )
    assert result.returncode != 0
    assert "migrate failed" in result.stderr
    assert f"current -> {root}/releases/v0.0.9" in result.stderr
    assert f"{root}/backups/pre-v0.1.0-" in result.stderr  # the dump path


@pytest.fixture
def failed_release(lab_root: tuple[Path, dict[str, str]]) -> tuple[Path, dict[str, str], Path]:
    """v0.1.0 is current and failed; v0.0.9 is the rollback target; a dump exists."""
    root, env = lab_root
    (root / "current").unlink()
    (root / "current").symlink_to(root / "releases" / "v0.1.0")
    state = root / "releases" / ".state"
    state.mkdir()
    (state / "previous").write_text(f"{root}/releases/v0.0.9\n", encoding="utf-8")
    dump = root / "backups" / "pre.dump"
    dump.write_text("DUMP", encoding="utf-8")
    (state / "pending-dump").write_text(f"{dump}\n", encoding="utf-8")
    return root, env, dump


def _rollback(env: Mapping[str, str], **fail: str) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "release.sh"), "rollback"], env={**env, **fail})


def test_rollback_restores_into_a_scratch_db_before_touching_the_live_one(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    root, env, _ = failed_release
    result = _rollback(env)
    assert result.returncode == 0, result.stderr
    log = _docker_log(env)
    stop = _first(log, " stop api worker")
    precheck = _first(log, "exec -T db", "pg_restore --list")
    scratch = _first(log, "exec -T db", 'CREATE DATABASE :"rb"', "CONNECTION LIMIT 0")
    restore = _first(log, "exec -T db", "pg_restore --single-transaction --exit-on-error", '_rb"')
    swap = _first(log, "exec -T db", 'RENAME TO :"old"', 'RENAME TO :"db"')
    drop_old = next(
        i
        for i, line in enumerate(log)
        if 'DROP DATABASE IF EXISTS :"old" WITH (FORCE)' in line and "RENAME" not in line
    )
    up = _first(log, " up -d")
    assert stop < precheck < scratch < restore < swap < drop_old < up
    assert not any("--no-owner" in line for line in log)
    # The live database is never dropped: it is renamed aside, then the copy dropped.
    assert not any('DROP DATABASE :"db"' in line for line in log)
    assert os.readlink(root / "current") == f"{root}/releases/v0.0.9"
    assert not (root / "releases" / ".state" / "pending-dump").exists()


@pytest.mark.parametrize("failure", ["FAKE_LIST_FAIL", "FAKE_RESTORE_FAIL"])
def test_rollback_with_a_bad_dump_leaves_the_live_db_untouched(
    failed_release: tuple[Path, dict[str, str], Path], failure: str
) -> None:
    root, env, dump = failed_release
    result = _rollback(env, **{failure: "1"})
    assert result.returncode != 0
    assert str(dump) in result.stderr
    assert f"current -> {root}/releases/v0.1.0" in result.stderr
    assert "database: untouched" in result.stderr
    log = _docker_log(env)
    assert not any('DROP DATABASE :"db"' in line for line in log), "live DB never dropped"
    assert not any(" up -d" in line for line in log), "no start on a bad restore"
    if failure == "FAKE_RESTORE_FAIL":
        restore = _first(log, "pg_restore --single-transaction")
        cleanup = [
            i
            for i, line in enumerate(log)
            if 'DROP DATABASE IF EXISTS :"rb"' in line and "CREATE" not in line
        ]
        assert cleanup and cleanup[0] > restore, "the scratch database is dropped again"
    else:
        assert not any("CREATE DATABASE" in line for line in log)


def test_rollback_swap_failure_points_at_the_restored_copy(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, dump = failed_release
    result = _rollback(env, FAKE_SWAP_FAIL="1")
    assert result.returncode != 0
    assert "_rb" in result.stderr
    assert str(dump) in result.stderr
    # The manual recovery names every step, the connection limit included, with the
    # renames in one transaction and the drop of _old only after it committed.
    assert "CONNECTION LIMIT -1" in result.stderr
    manual = result.stderr[result.stderr.index("by hand in psql") :]
    begin, commit = manual.index("BEGIN;"), manual.index("COMMIT;")
    assert begin < manual.index("RENAME TO") < manual.index("CONNECTION LIMIT -1") < commit
    assert commit < manual.index('DROP DATABASE "${POSTGRES_DB}_old"')
    assert not any(" up -d" in line for line in _docker_log(env))


def test_rollback_is_rerunnable_after_a_failed_swap(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    root, env, _ = failed_release
    assert _rollback(env, FAKE_SWAP_FAIL="1").returncode != 0
    assert (root / "releases" / ".state" / "pending-dump").is_file(), "kept for the re-run"
    Path(env["FAKE_DOCKER_LOG"]).unlink()
    result = _rollback(env)
    assert result.returncode == 0, result.stderr
    log = _docker_log(env)
    assert _first(log, 'RENAME TO :"db"') < _first(log, " up -d")
    assert os.readlink(root / "current") == f"{root}/releases/v0.0.9"


def test_rollback_continues_when_the_old_copy_cannot_be_dropped(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    """The restored database is live: a leftover <db>_old must not keep the lab down."""
    root, env, _ = failed_release
    result = _rollback(env, FAKE_DROP_OLD_FAIL="1")
    assert result.returncode == 0, result.stderr
    assert "_old" in result.stderr
    assert any(" up -d" in line for line in _docker_log(env))
    assert os.readlink(root / "current") == f"{root}/releases/v0.0.9"


def _snippet(name: str) -> str:
    """One of the shell snippets release.sh runs inside the db container."""
    text = (DEPLOY / "remote" / "release.sh").read_text(encoding="utf-8")
    match = re.search(rf"^read -r -d '' {name} <<'SH' \|\| true\n(.*?)\nSH$", text, re.M | re.S)
    assert match, f"snippet {name} not found"
    return match.group(1)


def _run_snippet(
    tmp_path: Path, name: str, db: str = "lab", stdin: str = ""
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run a db-container snippet with a psql stub; return the SQL fed to psql."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    sql = tmp_path / "sql.log"
    for tool in ("psql", "pg_restore"):
        stub = stubs / tool
        stub.write_text(
            f'#!/bin/sh\nprintf "ARGS %s\\n" "$*" >>"{sql}"\ncat >>"{sql}"\n', encoding="utf-8"
        )
        stub.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{stubs}:{os.environ['PATH']}",
        POSTGRES_DB=db,
        POSTGRES_USER="lab",
        LC_ALL="C.UTF-8",
    )
    result = _run(["sh", "-c", _snippet(name)], env=env, stdin=stdin)
    lines = sql.read_text(encoding="utf-8").splitlines() if sql.exists() else []
    return result, lines


def test_swap_keeps_a_database_under_the_live_name(tmp_path: Path) -> None:
    """live -> <db>_old and <db>_rb -> live in ONE transaction; a stale _old is dropped."""
    result, lines = _run_snippet(tmp_path, "SWAP_DB")
    assert result.returncode == 0, result.stderr
    assert "old=lab_old" in lines[0] and "rb=lab_rb" in lines[0] and "db=lab" in lines[0]
    sql = lines[1:]
    probe = sql.index(
        "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'db') AS live_exists \\gset"
    )
    if_live = sql.index("\\if :live_exists")
    else_, endif = sql.index("\\else"), sql.index("\\endif")
    stale = sql.index('DROP DATABASE IF EXISTS :"old" WITH (FORCE);')
    back = sql.index('ALTER DATABASE :"old" RENAME TO :"db";')
    begin, commit = sql.index("BEGIN;"), sql.index("COMMIT;")
    aside = sql.index('ALTER DATABASE :"db" RENAME TO :"old";')
    into = sql.index('ALTER DATABASE :"rb" RENAME TO :"db";')
    limit = sql.index('ALTER DATABASE :"db" CONNECTION LIMIT -1;')
    # A stale _old is dropped only while the live name exists; without it, _old is the
    # former live database (a manual swap stopped after its first rename): renamed back.
    assert probe < if_live < stale < else_ < back < endif < begin
    assert begin < aside < into < limit < commit
    assert sql.count('DROP DATABASE IF EXISTS :"old" WITH (FORCE);') == 1
    assert not any(line.startswith('DROP DATABASE :"db"') for line in sql)
    (tmp_path / "drop").mkdir()
    result, lines = _run_snippet(tmp_path / "drop", "DROP_OLD_DB")
    assert result.returncode == 0, result.stderr
    assert "old=lab_old" in lines[0]
    assert lines[1:] == ['DROP DATABASE IF EXISTS :"old" WITH (FORCE);']


@pytest.mark.parametrize(
    ("db", "ok"),
    # Bytes, not characters: 30 x "é" is 30 characters but 60 bytes.
    [
        ("a" * 59, True),
        ("a" * 60, False),
        ("é" * 29 + "a", True),
        ("é" * 30, False),
        ("", False),
    ],
)
def test_database_name_leaves_room_for_the_rollback_suffixes(
    tmp_path: Path, db: str, ok: bool
) -> None:
    """<db>_rb / <db>_old must never be truncated (63 bytes) onto the live name."""
    result, _ = _run_snippet(tmp_path, "NAME_CHECK_DB", db=db)
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert ("longer than 59 bytes" if db else "not set") in result.stderr


def test_migrate_checks_the_database_name_before_touching_anything(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"],
        env={**env, "FAKE_NAME_FAIL": "1"},
    )
    assert result.returncode != 0
    assert "database: untouched" in result.stderr
    log = _docker_log(env)
    assert not any(" stop " in line or "pg_dump" in line or "--no-deps" in line for line in log)


def test_rollback_checks_the_database_name_before_touching_anything(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, dump = failed_release
    result = _rollback(env, FAKE_NAME_FAIL="1")
    assert result.returncode != 0
    assert "database: untouched" in result.stderr
    assert str(dump) in result.stderr
    assert not any("CREATE DATABASE" in line or "RENAME" in line for line in _docker_log(env))


def test_rollback_reports_the_dump_when_the_writers_cannot_be_stopped(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, dump = failed_release
    result = _rollback(env, FAKE_CONFIG_FAIL="1")
    assert result.returncode != 0
    assert "database: untouched" in result.stderr
    assert "no pre-migration dump" not in result.stderr
    assert str(dump) in result.stderr


@pytest.mark.parametrize("failure", ["FAKE_CONFIG_FAIL", "FAKE_DUMP_FAIL"])
def test_migrate_failure_before_the_migration_reports_untouched_once(
    lab_root: tuple[Path, dict[str, str]], failure: str
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"],
        env={**env, failure: "1"},
    )
    assert result.returncode != 0
    assert "database: untouched" in result.stderr
    assert "partly migrated" not in result.stderr
    # A failure inside $(...) is reported by the main shell only, once.
    assert result.stderr.count("migrate failed") == 1, result.stderr


def test_migrate_failure_while_migrating_reports_partly_migrated(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"],
        env={**env, "FAKE_MIGRATE_FAIL": "1"},
    )
    assert result.returncode != 0
    assert "partly migrated" in result.stderr
    assert result.stderr.count("migrate failed") == 1, result.stderr


def test_rollback_failure_inside_a_substitution_is_reported_once(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    _, env, _ = failed_release
    result = _rollback(env, FAKE_CONFIG_FAIL="1")
    assert result.stderr.count("rollback failed") == 1, result.stderr


def test_deployment_doc_states_the_postgres_version_rollback_needs() -> None:
    text = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")
    assert re.search(r"PostgreSQL ≥ 13\b[^\n]*WITH \(FORCE\)", text), (
        "rollback uses DROP DATABASE ... WITH (FORCE): document PostgreSQL >= 13"
    )


def test_deployment_quickstarts_use_the_release_flags_the_images_need() -> None:
    """§0.7 and §4.4 match §4.2: --allow-build while the control image is built on the
    host, --skip-selftest named while lab-cell or goat-dvga is not pinned yet."""
    text = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")
    compose = _load_yaml(DEPLOY / "compose" / "control-plane.yml")
    builds = "build" in compose["x-control-image"]
    pinned = {e["name"] for e in _load_yaml(DEPLOY / "images.lock")["images"]}
    unpinned = {"lab-cell", "goat-dvga"} - pinned
    fenced: list[str] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("```"):
            if current is None:
                current = []
            else:
                fenced.append("\n".join(current))
                current = None
        elif current is not None:
            current.append(line)
    blocks = [b for b in fenced if "./deploy/release.sh" in b]
    assert len(blocks) == 2, "expected the two quickstarts (§0.7, §4.4)"
    for block in blocks:
        (release,) = [line for line in block.splitlines() if "./deploy/release.sh" in line]
        if builds:
            assert "--allow-build" in release, release
        if unpinned:
            assert "--skip-selftest" in block, block
    if unpinned:
        assert "Make the three GHCR packages public" in text


def test_rollback_reports_when_the_old_release_cannot_start(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    state = root / "releases" / ".state"
    state.mkdir()
    (state / "previous").write_text(f"{root}/releases/v0.0.9\n", encoding="utf-8")
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "rollback"],
        env={**env, "FAKE_UP_FAIL": "1"},
    )
    assert result.returncode != 0
    assert "did not start" in result.stderr


@pytest.mark.parametrize(
    ("images", "ok"),
    [(PINNED, True), ("ghcr.io/example/api:latest", False), (f"{PINNED} postgres:17", False)],
)
def test_compose_pull_requires_pinned_images(
    lab_root: tuple[Path, dict[str, str]], images: str, ok: bool
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "compose-pull", "v0.1.0"],
        env={**env, "FAKE_IMAGES": images},
    )
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert "not pinned by digest" in result.stderr


@pytest.mark.parametrize(
    ("services", "ok"),
    [
        # A built service may carry a local tag; a pulled one must be pinned.
        (
            {"api": {"build": {"context": "."}, "image": "lab/api:dev"}, "db": {"image": PINNED}},
            True,
        ),
        ({"api": {"build": {"context": "."}}, "db": {"image": "postgres:17"}}, False),
    ],
)
def test_allow_build_still_requires_pinned_pulled_images(
    lab_root: tuple[Path, dict[str, str]], services: dict[str, Any], ok: bool
) -> None:
    _, env = lab_root
    result = _run(
        ["bash", str(DEPLOY / "remote" / "release.sh"), "compose-pull", "v0.1.0", "allow-build"],
        env={**env, "FAKE_CONFIG_JSON": json.dumps({"services": services})},
    )
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert "postgres:17" in result.stderr


@pytest.mark.parametrize(
    ("stdin", "ok"),
    [
        ("SET ANTHROPIC_API_KEY=sk-ant-x-12345678\nKEEP A\nEND 2\n", True),
        ("SET ANTHROPIC_API_KEY=sk-ant-x-12345678\nKEEP A\n", False),  # truncated: no END
        ("SET ANTHROPIC_API_KEY=sk-ant-x-12345678\nKEEP A\nEND 3\n", False),  # count mismatch
    ],
)
def test_secrets_write_needs_the_end_marker(
    lab_root: tuple[Path, dict[str, str]], stdin: str, ok: bool
) -> None:
    root, env = lab_root
    env_file = root / "secrets" / "lab.env"
    key_file = root / "secrets" / "providers" / "anthropic.key"
    result = _run(["bash", str(DEPLOY / "remote" / "secrets.sh"), "write"], env=env, stdin=stdin)
    assert (result.returncode == 0) is ok, result.stderr
    content = env_file.read_text(encoding="utf-8")
    if ok:
        # The provider key goes to its own file, never to lab.env.
        assert key_file.read_text(encoding="utf-8") == "sk-ant-x-12345678\n"
        assert oct(key_file.stat().st_mode & 0o777) == "0o600"
        assert "ANTHROPIC_API_KEY" not in content
        assert "\nA=b\n" in content
        assert oct(env_file.stat().st_mode & 0o777) == "0o600"
    else:
        assert content == "A=b\n", "a failed write leaves lab.env untouched"
        assert not key_file.exists(), "a failed write writes no key file"
        assert "12345678" not in result.stderr
    assert not list((root / "secrets").glob(".lab.env.*")), "no temp file left behind"


# ------------------------------------------------- firewall, rendered and loaded

RENDER_PLAYBOOK = """\
- name: Render the firewall templates
  hosts: localhost
  connection: local
  gather_facts: false
  vars_files:
    - {ansible}/group_vars/all.yml
    - {ansible}/roles/firewall/defaults/main.yml
  tasks:
    - name: Render
      ansible.builtin.template:
        src: "{ansible}/roles/firewall/templates/{{{{ item.src }}}}"
        dest: "{out}/{{{{ item.dest }}}}"
        mode: "0644"
      loop:
        - {{src: host.nft.j2, dest: host.nft}}
        - {{src: lab-cell-egress.sh.j2, dest: lab-cell-egress.sh}}
"""


def _render_firewall(out: Path, **extra_vars: Any) -> Path:
    playbook_cmd = _require_tool("ansible-playbook", ANSIBLE_CORE)
    out.mkdir(parents=True, exist_ok=True)
    play = out / "render.yml"
    play.write_text(RENDER_PLAYBOOK.format(ansible=ANSIBLE, out=out), encoding="utf-8")
    extra = out / "extra.json"
    extra.write_text(json.dumps({"ansible_port": 22, **extra_vars}), encoding="utf-8")
    result = _run([*playbook_cmd, "-i", "localhost,", str(play), "-e", f"@{extra}"])
    assert result.returncode == 0, result.stdout + result.stderr
    return out


@pytest.fixture(scope="module")
def firewall_default(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _render_firewall(tmp_path_factory.mktemp("fw-default"))


@pytest.fixture(scope="module")
def firewall_gateway(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _render_firewall(
        tmp_path_factory.mktemp("fw-gateway"),
        lab_cell_networks=["10.231.0.0/16", "10.232.0.0/16"],
        lab_llm_gateway_address="172.20.0.10",
        lab_llm_gateway_port=4000,
    )


def _in_netns(script: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    prefix = _require_netns()
    return _run([*prefix, "bash", "-c", script], cwd=cwd)


def _chain(listing: str, name: str) -> list[str]:
    """The rule lines of one chain from `nft list table` output."""
    match = re.search(rf"chain {name} {{\n(.*?)\n\t}}", listing, re.DOTALL)
    assert match, f"chain {name} missing:\n{listing}"
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def _index(rules: list[str], *needles: str) -> int:
    for i, rule in enumerate(rules):
        if all(n in rule for n in needles):
            return i
    raise AssertionError(f"no rule with {needles} in {rules}")


@pytest.mark.parametrize("variant", ["firewall_default", "firewall_gateway"])
def test_host_nft_passes_nft_check(variant: str, request: pytest.FixtureRequest) -> None:
    rendered: Path = request.getfixturevalue(variant)
    result = _in_netns("nft --check --file host.nft", rendered)
    assert result.returncode == 0, result.stderr


def test_host_nft_ruleset_fails_closed_for_cells(firewall_default: Path) -> None:
    result = _in_netns(
        "nft --file host.nft && nft --file host.nft && nft list table inet lab_host",
        firewall_default,
    )
    assert result.returncode == 0, result.stderr
    listing = result.stdout
    assert "elements = { 10.231.0.0/16 }" in listing

    # Strict reverse-path filter on cell bridges, before conntrack (priority raw): a
    # cell with NET_RAW cannot forge a source that does not route back via its bridge.
    prerouting = _chain(listing, "prerouting")
    assert "type filter hook prerouting priority raw" in prerouting[0]
    # nft prints the existence test as `oif missing` (older) or `check missing` (newer).
    rpf = [r.replace("iif check missing", "iif oif missing") for r in prerouting]
    _index(rpf, 'iifname "labc*"', "fib saddr . iif oif missing", "drop")

    # Cells are matched by ingress interface AND by source address.
    forward = _chain(listing, "forward")
    assert "type filter hook forward" in forward[0]
    v6 = _index(forward, "meta nfproto ipv6", "drop")
    within = _index(
        forward,
        'iifname "labc*" oifname "labc*"',
        "ip saddr @cell_nets ip daddr @cell_nets",
        "accept",
    )
    log = _index(forward, 'iifname "labc*"', 'log prefix "lab-drop')
    drop_iface = _index(forward, 'iifname "labc*"', "counter", "drop")
    drop_addr = _index(forward, "ip saddr @cell_nets", "counter", "drop", "off a cell bridge")
    assert v6 < within < log < drop_iface < drop_addr
    assert not any("accept" in r and "labc" not in r for r in forward[1:]), "accepts are per-bridge"
    assert not any("172.20.0.10" in r for r in forward), "no gateway exception by default"

    inbound = _chain(listing, "input")
    assert "policy drop" in inbound[0]
    v6_in = _index(inbound, "meta nfproto ipv6", "drop")
    cell_iface = _index(inbound, 'iifname "labc*"', "counter", "drop")
    cell_addr = _index(inbound, "ip saddr @cell_nets", "counter", "drop")
    established = _index(inbound, "ct state established,related accept")
    ssh = _index(inbound, "tcp dport")
    assert v6_in < cell_iface < cell_addr < established < ssh, "drops before any accept"
    assert any('log prefix "lab-drop' in r for r in inbound)


def test_host_nft_gateway_exception(firewall_gateway: Path) -> None:
    result = _in_netns("nft --file host.nft && nft list table inet lab_host", firewall_gateway)
    assert result.returncode == 0, result.stderr
    forward = _chain(result.stdout, "forward")
    gateway = _index(
        forward, 'iifname "labc*"', "ip saddr @cell_nets", "172.20.0.10", "dport 4000", "accept"
    )
    drop = _index(forward, 'iifname "labc*"', "counter", "drop")
    assert gateway < drop


@pytest.mark.parametrize("variant", ["firewall_default", "firewall_gateway"])
def test_host_nft_lets_the_gateway_out_only_through_its_proxy(
    variant: str, request: pytest.FixtureRequest
) -> None:
    rendered: Path = request.getfixturevalue(variant)
    result = _in_netns("nft --file host.nft && nft list table inet lab_host", rendered)
    assert result.returncode == 0, result.stderr
    forward = _chain(result.stdout, "forward")
    needles = ("ip saddr { 172.31.231.20, 172.31.232.10 }", "ip daddr != 172.31.231.0/24")
    log = _index(forward, *needles, "ct state new", 'log prefix "lab-drop gateway-egress')
    drop = _index(forward, *needles, "ct state new", "counter", "drop")
    assert log < drop
    # replies to cells and to the database are not new connections: nothing else
    # about the gateway is accepted or dropped here
    assert [i for i, r in enumerate(forward) if "172.31.231.20" in r] == [log, drop]


EGRESS_SCRIPT = """\
set -euo pipefail
nft --file host.nft
iptables -N DOCKER-USER
iptables -A DOCKER-USER -s 10.231.5.0/24 -j ACCEPT
iptables -A FORWARD -j DOCKER-USER
bash lab-cell-egress.sh apply
bash lab-cell-egress.sh apply
iptables -S DOCKER-USER
"""


def test_docker_user_layer_applies_atomically_and_idempotently(firewall_gateway: Path) -> None:
    result = _in_netns(EGRESS_SCRIPT, firewall_gateway)
    assert result.returncode == 0, result.stdout + result.stderr
    rules = [r for r in result.stdout.splitlines() if r.startswith("-A DOCKER-USER")]
    tag = "-m comment --comment lab-cell-egress"
    cells = ("10.231.0.0/16", "10.232.0.0/16")
    expected = []
    # Accepts are per cell bridge (ingress interface labc*) AND per cell address.
    for src in cells:
        for dst in cells:
            expected.append(f"-A DOCKER-USER -s {src} -d {dst} -i labc+ -o labc+ {tag} -j RETURN")
        expected.append(
            f"-A DOCKER-USER -s {src} -d 172.20.0.10/32 -i labc+ -p tcp -m tcp --dport 4000"
            f" {tag} -j RETURN"
        )
    expected.append(f"-A DOCKER-USER -i labc+ {tag} -j DROP")
    expected += [f"-A DOCKER-USER -s {src} {tag} -j DROP" for src in cells]
    # The stale ACCEPT rule is gone and nothing is duplicated after two applies.
    assert rules == [*expected, "-A DOCKER-USER -j RETURN"]
    assert "OK: cell egress rules" in result.stdout


def test_egress_check_detects_a_changed_docker_user_chain(firewall_default: Path) -> None:
    script = (
        "nft --file host.nft && iptables -N DOCKER-USER && iptables -A FORWARD -j DOCKER-USER"
        " && bash lab-cell-egress.sh apply"
        " && iptables -R DOCKER-USER 1 -s 10.231.0.0/16 -j ACCEPT"
        " && bash lab-cell-egress.sh check"
    )
    result = _in_netns(script, firewall_default)
    assert result.returncode != 0
    assert "DOCKER-USER differs" in result.stderr


def test_egress_check_fails_without_the_host_table(firewall_default: Path) -> None:
    script = (
        "iptables -N DOCKER-USER && iptables -A FORWARD -j DOCKER-USER && "
        "bash lab-cell-egress.sh apply"
    )
    result = _in_netns(script, firewall_default)
    assert result.returncode != 0
    assert "lab_host" in result.stderr


# A wrapper `nft` that prints the real listing, then far more than a pipe buffer:
# a reader that stops at its first match (grep -q) makes the writer die of SIGPIPE.
LOUD_NFT = """\
#!/bin/bash
"$REAL_NFT" "$@" || exit
if [ "$1" = list ]; then yes '# padding' | head -n 200000; fi
"""


def test_egress_check_does_not_fail_when_grep_stops_early(firewall_default: Path) -> None:
    # Regression: under pipefail, `nft list ... | grep -q` failed whenever grep exited on
    # its match before nft finished writing; after a reboot on CT 111 this made the check
    # fail about one run in fifteen with the table loaded.
    (firewall_default / "loud-bin").mkdir(exist_ok=True)
    shim = firewall_default / "loud-bin" / "nft"
    shim.write_text(LOUD_NFT, encoding="utf-8")
    shim.chmod(0o755)
    script = (
        "set -euo pipefail\n"
        "nft --file host.nft\n"
        "iptables -N DOCKER-USER && iptables -A FORWARD -j DOCKER-USER\n"
        "bash lab-cell-egress.sh apply\n"
        'export REAL_NFT="$(command -v nft)" PATH="$PWD/loud-bin:$PATH"\n'
        "for _ in 1 2 3 4 5; do bash lab-cell-egress.sh check; done\n"
    )
    result = _in_netns(script, firewall_default)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("OK: cell egress rules") == 6  # apply + 5 checks


@pytest.fixture
def rendered_inventory(tmp_path: Path) -> Path:
    out = tmp_path / "inventory.json"
    result = _run(
        [
            "bash",
            "-c",
            'source "$1" && lab_render_inventory lab1 "$2"',
            "-",
            "deploy/lib.sh",
            str(out),
        ],
        env=_script_env(),
    )
    assert result.returncode == 0, result.stderr
    return out


def test_inventory_rendered_from_hosts_example(rendered_inventory: Path) -> None:
    inventory = _load_yaml(rendered_inventory)
    lab1 = inventory["all"]["hosts"]["lab1"]
    assert lab1["ansible_host"] == "192.168.1.145"
    assert lab1["ansible_user"] == "root"
    assert lab1["isolation"] == "lxc"
    assert lab1["max_parallel_cells"] == 1


def test_ansible_syntax_check(rendered_inventory: Path) -> None:
    playbook = _require_tool("ansible-playbook", ANSIBLE_CORE)
    env = dict(os.environ, ANSIBLE_CONFIG=str(ANSIBLE / "ansible.cfg"))
    result = _run([*playbook, "--syntax-check", "-i", str(rendered_inventory), str(SITE)], env=env)
    assert result.returncode == 0, result.stdout + result.stderr


def _all_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every task, with those inside block/rescue/always."""
    found = []
    for task in tasks or []:
        found.append(task)
        for key in ("block", "rescue", "always"):
            found += _all_tasks(task.get(key, []))
    return found


def _role_tasks() -> list[tuple[Path, dict[str, Any]]]:
    return [
        (path, task)
        for path in sorted((ANSIBLE / "roles").glob("*/tasks/*.yml"))
        for task in _all_tasks(_load_yaml(path))
    ]


def test_every_apt_task_waits_long_enough_for_the_package_lock() -> None:
    """unattended-upgrades holds the dpkg lock for minutes on a fresh container."""
    timeout = int(_load_yaml(ANSIBLE / "group_vars" / "all.yml")["lab_apt_lock_timeout"])
    assert timeout >= 600
    apt = [(p, t) for p, t in _role_tasks() if "ansible.builtin.apt" in t]
    assert len(apt) >= 8, "apt tasks not found"
    for path, task in apt:
        value = task["ansible.builtin.apt"].get("lock_timeout")
        assert value == "{{ lab_apt_lock_timeout }}", f"{path.name}: {task['name']}"
    selections = [(p, t) for p, t in _role_tasks() if "ansible.builtin.dpkg_selections" in t]
    assert selections
    for path, task in selections:  # dpkg --set-selections does not wait for the lock
        assert task["until"] == f"{task['register']} is succeeded", f"{path.name}: {task['name']}"
        assert task["retries"] == "{{ (lab_apt_lock_timeout | int) // 10 }}"
        assert task["delay"] == 10
    # Before the first apt task of the play: wait for apt-daily / unattended-upgrades.
    base = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "main.yml")
    first = next(i for i, task in enumerate(base) if "ansible.builtin.apt" in task)
    (wait,) = [task for task in base[:first] if "apt-daily-upgrade.service" in str(task)]
    assert wait["until"].startswith("base_apt_daily.stdout_lines | intersect(")
    assert "activating" in wait["vars"]["base_apt_busy_states"]
    assert wait["retries"] == "{{ (lab_apt_lock_timeout | int) // 10 }}"
    assert wait["delay"] == 10
    roles = [r["role"] if isinstance(r, dict) else r for r in _load_yaml(SITE)[-1]["roles"]]
    assert roles[0] == "base"


MADISON = [
    " docker-ce | 5:29.9.3-1~ubuntu.24.04~noble | https://download.docker.com/linux/ubuntu"
    " noble/stable amd64 Packages",
    " docker-ce | 5:29.8.2-1~ubuntu.24.04~noble | https://download.docker.com/linux/ubuntu"
    " noble/stable amd64 Packages",
    " docker-ce | 5:29.8.1-1~ubuntu.24.04~noble | https://download.docker.com/linux/ubuntu"
    " noble/stable amd64 Packages",
    " docker-ce | 5:29.1.0-1~ubuntu.24.04~noble | https://download.docker.com/linux/ubuntu"
    " noble/stable amd64 Packages",
]


@pytest.mark.parametrize(
    ("minor", "installed", "chosen"),
    [
        ("29.8", "", "5:29.8.2-1~ubuntu.24.04~noble"),  # the newest patch of the minor
        ("29.9", "", "5:29.9.3-1~ubuntu.24.04~noble"),
        ("29.1", "", ""),  # 29.1.0 is the only candidate, and it is excluded
        ("29.8", "5:29.8.1-1~ubuntu.24.04~noble", "5:29.8.1-1~ubuntu.24.04~noble"),  # kept
        ("29.8", "5:29.1.0-1~ubuntu.24.04~noble", "5:29.8.2-1~ubuntu.24.04~noble"),
        ("29.5", "", ""),
    ],
)
def test_docker_version_choice_runs_through_ansible(
    tmp_path: Path, minor: str, installed: str, chosen: str
) -> None:
    """The role's own "Choose the docker-ce version" task, run by ansible-playbook on
    apt-cache madison lines (a regex that never matched made every bootstrap fail)."""
    playbook_cmd = _require_tool("ansible-playbook", ANSIBLE_CORE)
    tasks = _load_yaml(ANSIBLE / "roles" / "docker" / "tasks" / "main.yml")
    (choose,) = [t for t in tasks if t.get("name") == "Choose the docker-ce version"]
    play = [
        {
            "hosts": "localhost",
            "connection": "local",
            "gather_facts": False,
            "vars": {
                "docker_ce_minor": minor,
                "docker_ce_forbidden_versions": ["29.1.0"],
                "docker_madison": {"stdout_lines": MADISON},
                "docker_installed": {"rc": 0 if installed else 1, "stdout": installed},
            },
            "tasks": [
                choose,
                {"ansible.builtin.debug": {"msg": "CHOSEN=[{{ docker_ce_version }}]"}},
            ],
        }
    ]
    path = tmp_path / "choose.yml"
    path.write_text(yaml.safe_dump(play, sort_keys=False), encoding="utf-8")
    env = dict(
        os.environ,
        ANSIBLE_LOCALHOST_WARNING="False",
        ANSIBLE_INVENTORY_UNPARSED_WARNING="False",
        ANSIBLE_NOCOLOR="1",
    )
    result = _run([*playbook_cmd, "-i", "localhost,", str(path)], env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    match = re.search(r"CHOSEN=\[([^\]]*)\]", result.stdout)
    assert match, result.stdout
    assert match.group(1) == chosen


def test_ansible_lint_clean() -> None:
    lint = _require_tool("ansible-lint", ANSIBLE_LINT)
    env = dict(os.environ, ANSIBLE_CONFIG=str(ANSIBLE / "ansible.cfg"))
    result = _run([*lint, "--offline", "-c", str(ANSIBLE / ".ansible-lint"), str(ANSIBLE)], env=env)
    assert result.returncode == 0, result.stdout + result.stderr


# ------------------------------------- control plane: per-release image, data dir, labctl


def _tags(log: list[str], *needles: str) -> set[str]:
    """The LAB_RELEASE_TAG of every logged docker call containing all needles."""
    found = set()
    for line in log:
        if all(n in line for n in needles):
            match = re.search(r" \[tag=([^\]]*)\]$", line)
            assert match, line
            found.add(match.group(1))
    return found


def test_every_compose_call_carries_its_trees_release_tag(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    """The control-plane image is lab/control:<tag>; each call names its own tree's tag."""
    root, env = lab_root
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"], env=env)
    assert result.returncode == 0, result.stderr
    log = [line for line in _docker_log(env) if line.startswith("compose ")]
    assert log
    assert _tags(log, f"{root}/current/", " stop ") == {"v0.0.9"}, "the running release"
    assert _tags(log, "releases/v0.1.0/", "run --rm --no-deps migrate") == {"v0.1.0"}
    assert "unset" not in _tags(log)


def test_activate_starts_the_new_releases_image(lab_root: tuple[Path, dict[str, str]]) -> None:
    _root, env = lab_root
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "activate", "v0.1.0"], env=env)
    assert result.returncode == 0, result.stderr
    assert _tags(_docker_log(env), " up -d") == {"v0.1.0"}


def test_rollback_starts_the_previous_releases_image(
    failed_release: tuple[Path, dict[str, str], Path],
) -> None:
    """Never the failed release's migrate on the restored database."""
    _, env, _ = failed_release
    result = _rollback(env)
    assert result.returncode == 0, result.stderr
    log = _docker_log(env)
    assert _tags(log, " stop api worker") == {"v0.1.0"}, "stop the failed release"
    assert _tags(log, " up -d") == {"v0.0.9"}, "start the previous release's own image"


def test_compose_refuses_a_tree_that_is_not_a_release(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    (root / "current").unlink()
    (root / "current").symlink_to(root / "backups")
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"], env=env)
    assert result.returncode != 0
    assert "not a release tree" in result.stderr
    assert not any("run --rm --no-deps migrate" in line for line in _docker_log(env))


def test_migrate_creates_the_postgres_data_directory(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"], env=env)
    assert result.returncode == 0, result.stderr
    pgdata = root / "db" / "pgdata"
    assert pgdata.is_dir()
    assert oct(pgdata.stat().st_mode & 0o777) == "0o700"


def test_an_existing_postgres_data_directory_is_left_alone(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    """The entrypoint chowned it to postgres (uid 999); release.sh never touches it again."""
    root, env = lab_root
    pgdata = root / "db" / "pgdata"
    pgdata.mkdir(parents=True)
    pgdata.chmod(0o750)
    (pgdata / "PG_VERSION").write_text("17\n", encoding="utf-8")
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "activate", "v0.1.0"], env=env)
    assert result.returncode == 0, result.stderr
    assert oct(pgdata.stat().st_mode & 0o777) == "0o750"
    assert (pgdata / "PG_VERSION").read_text(encoding="utf-8") == "17\n"


def _preflight(env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "release.sh"), "preflight"], env=env)


def test_preflight_requires_the_host_generated_db_password(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    result = _preflight(env)
    assert result.returncode != 0
    assert "LAB_DB_PASSWORD" in result.stderr
    assert "bootstrap.sh" in result.stderr
    (root / "secrets" / "lab.env").write_text("A=b\nLAB_DB_PASSWORD=" + "f" * 64 + "\n")
    result = _preflight(env)
    assert result.returncode == 0, result.stderr
    assert "f" * 16 not in result.stdout + result.stderr


# --- secrets.sh keeps the host-generated database password


def test_secrets_write_carries_the_host_generated_password_over(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    env_file = root / "secrets" / "lab.env"
    password = "feedface" * 8  # synthetic, low entropy (gitleaks)
    env_file.write_text(f"A=b\nLAB_DB_PASSWORD={password}\n", encoding="utf-8")
    result = _run(
        ["bash", str(DEPLOY / "remote" / "secrets.sh"), "write"],
        env=env,
        stdin="SET ANTHROPIC_API_KEY=sk-ant-x-12345678\nEND 1\n",
    )
    assert result.returncode == 0, result.stderr
    content = env_file.read_text(encoding="utf-8")
    assert f"\nLAB_DB_PASSWORD={password}\n" in content
    key_file = root / "secrets" / "providers" / "anthropic.key"
    assert key_file.read_text(encoding="utf-8") == "sk-ant-x-12345678\n"
    assert "\nA=b\n" not in content, "only listed variables are written (A was not kept)"
    assert password not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "stdin",
    [
        "SET LAB_DB_PASSWORD=" + "a" * 64 + "\nEND 1\n",
        "KEEP LAB_DB_PASSWORD\nEND 1\n",
    ],
)
def test_secrets_write_never_sets_the_host_generated_password(
    lab_root: tuple[Path, dict[str, str]], stdin: str
) -> None:
    root, env = lab_root
    env_file = root / "secrets" / "lab.env"
    env_file.write_text("LAB_DB_PASSWORD=" + "b" * 64 + "\n", encoding="utf-8")
    result = _run(["bash", str(DEPLOY / "remote" / "secrets.sh"), "write"], env=env, stdin=stdin)
    assert result.returncode != 0
    assert "generated on the host" in result.stderr
    assert env_file.read_text(encoding="utf-8") == "LAB_DB_PASSWORD=" + "b" * 64 + "\n"


def test_secrets_reload_uses_the_current_release_tag(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = lab_root
    result = _run(["bash", str(DEPLOY / "remote" / "secrets.sh"), "reload"], env=env)
    assert result.returncode == 0, result.stderr
    assert _tags(_docker_log(env), " up -d") == {"v0.0.9"}


def test_local_secrets_refuses_the_host_generated_password(tmp_path: Path) -> None:
    values = tmp_path / "values.env"
    values.write_text(
        f"ANTHROPIC_API_KEY={PLACEHOLDER_KEY}\nLAB_BUDGET_USD={PLACEHOLDER_BUDGET}\n"
        "LAB_DB_PASSWORD=" + "c" * 64 + "\n",
        encoding="utf-8",
    )
    result = _run(
        ["bash", str(DEPLOY / "secrets.sh"), "lab1", "--from-file", str(values), "--validate-only"],
        env=_script_env(),
    )
    assert result.returncode != 0
    assert "LAB_DB_PASSWORD" in result.stderr
    assert "c" * 16 not in result.stdout + result.stderr


# --- the base role generates the password once


def _db_password_task() -> dict[str, Any]:
    tasks = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "tree.yml")
    matches = [t for t in tasks if t.get("name", "").startswith("Generate the control-plane")]
    assert len(matches) == 1
    return matches[0]


def _run_db_password_task(root: Path) -> subprocess.CompletedProcess[str]:
    import shlex

    cmd = _db_password_task()["ansible.builtin.shell"]["cmd"]
    cmd = cmd.replace(
        "{{ (lab_root ~ '/secrets/lab.env') | quote }}",
        shlex.quote(str(root / "secrets" / "lab.env")),
    )
    cmd = cmd.replace(
        "{{ (lab_root ~ '/db/pgdata/PG_VERSION') | quote }}",
        shlex.quote(str(root / "db" / "pgdata" / "PG_VERSION")),
    )
    owner = f"{os.getuid()}:{os.getgid()}"  # the test user stands in for lab:lab
    cmd = cmd.replace("{{ lab_user | quote }}:{{ lab_user | quote }}", owner)
    assert "{{" not in cmd, cmd
    return _run(["bash", "-c", cmd])


def test_bootstrap_generates_the_db_password_once(tmp_path: Path) -> None:
    root = tmp_path / "lab"
    (root / "secrets").mkdir(parents=True, mode=0o700)
    env_file = root / "secrets" / "lab.env"
    env_file.write_text("ANTHROPIC_API_KEY=x", encoding="utf-8")  # no trailing newline

    first = _run_db_password_task(root)
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "generated"
    lines = env_file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ANTHROPIC_API_KEY=x"
    (pw_line,) = [line for line in lines if line.startswith("LAB_DB_PASSWORD=")]
    password = pw_line.removeprefix("LAB_DB_PASSWORD=")
    assert re.fullmatch(r"[0-9a-f]{64}", password), "256 bits, secrets.sh-safe characters"
    assert oct(env_file.stat().st_mode & 0o777) == "0o600"
    assert password not in first.stdout + first.stderr

    second = _run_db_password_task(root)
    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "kept"
    assert env_file.read_text(encoding="utf-8").count("LAB_DB_PASSWORD=") == 1
    assert pw_line in env_file.read_text(encoding="utf-8").splitlines()


def test_bootstrap_creates_lab_env_when_absent(tmp_path: Path) -> None:
    root = tmp_path / "lab"
    (root / "secrets").mkdir(parents=True, mode=0o700)
    result = _run_db_password_task(root)
    assert result.returncode == 0, result.stderr
    content = (root / "secrets" / "lab.env").read_text(encoding="utf-8")
    assert re.fullmatch(r"LAB_DB_PASSWORD=[0-9a-f]{64}\n", content)


def test_db_password_task_reports_changes_only_when_it_generates() -> None:
    task = _db_password_task()
    assert task["changed_when"] == "base_db_password.stdout == 'generated'"
    assert task["register"] == "base_db_password"
    assert task["no_log"] is True, "the task handles the password: never log it"


def test_no_new_db_password_for_an_initialised_database(tmp_path: Path) -> None:
    """Postgres keeps the password it was initialised with: a new one would lock it out."""
    root = tmp_path / "lab"
    (root / "secrets").mkdir(parents=True, mode=0o700)
    (root / "db" / "pgdata").mkdir(parents=True)
    (root / "db" / "pgdata" / "PG_VERSION").write_text("17\n", encoding="utf-8")
    env_file = root / "secrets" / "lab.env"
    env_file.write_text("ANTHROPIC_API_KEY=x\n", encoding="utf-8")

    result = _run_db_password_task(root)
    assert result.returncode != 0
    assert "LAB_DB_PASSWORD" in result.stderr
    assert "restore" in result.stderr
    assert env_file.read_text(encoding="utf-8") == "ANTHROPIC_API_KEY=x\n"

    # with the old password restored, the task keeps it
    env_file.write_text("LAB_DB_PASSWORD=" + "c" * 64 + "\n", encoding="utf-8")
    result = _run_db_password_task(root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "kept"


def test_base_role_fails_visibly_before_regenerating_for_an_initialised_database() -> None:
    """no_log hides the generating task's own error, so a visible check runs first."""
    tasks = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "tree.yml")
    names = [t.get("name", "") for t in tasks]
    generate = names.index(_db_password_task()["name"])
    (stat,) = [t for t in tasks if "ansible.builtin.stat" in t]
    assert stat["ansible.builtin.stat"]["path"] == "{{ lab_root }}/db/pgdata/PG_VERSION"
    (grep,) = [t for t in tasks if "LAB_DB_PASSWORD" in str(t.get("ansible.builtin.command"))]
    assert grep["changed_when"] is False
    assert grep["check_mode"] is False
    (fail,) = [t for t in tasks if "ansible.builtin.fail" in t]
    when = " ".join(fail["when"]) if isinstance(fail["when"], list) else fail["when"]
    assert f"{stat['register']}.stat.exists" in when
    assert f"{grep['register']}.rc" in when
    msg = fail["ansible.builtin.fail"]["msg"]
    assert "LAB_DB_PASSWORD" in msg and "restore" in msg.lower()
    for task in (stat, grep, fail):
        assert names.index(task["name"]) < generate
        assert "no_log" not in task, "the check must stay visible; it reads no secret"


def test_base_role_creates_the_selftest_state_directory() -> None:
    dirs = {
        d["path"]: d["mode"]
        for d in _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")["base_lab_dirs"]
    }
    assert dirs["state"] == "0755"


# --- a pinned uv on the host, labctl per release


def test_base_role_installs_a_pinned_uv_and_python() -> None:
    defaults = _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")
    assert re.fullmatch(r"\d+\.\d+\.\d+", defaults["base_uv_version"])
    assert set(defaults["base_uv_sha256"]) == {"x86_64", "aarch64"}
    for digest in defaults["base_uv_sha256"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert re.fullmatch(r"3\.12\.\d+", defaults["base_uv_python"])
    assert defaults["base_uv_python_dir"] == "/opt/lab/python"

    tasks = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "uv.yml")
    (download,) = [t for t in tasks if "ansible.builtin.get_url" in t]
    get_url = download["ansible.builtin.get_url"]
    assert "{{ base_uv_version }}" in get_url["url"]
    assert get_url["url"].startswith("https://github.com/astral-sh/uv/releases/download/")
    assert get_url["checksum"] == "sha256:{{ base_uv_sha256[base_uv_arch] }}"
    # --check downloads nothing, so it must not try to unpack the missing tarball.
    assert download["when"] == "not ansible_check_mode"
    (unpack,) = [t for t in tasks if "ansible.builtin.unarchive" in t]
    assert unpack["when"] == "not ansible_check_mode"
    (python,) = [t for t in tasks if "ansible.builtin.command" in t]
    assert python["ansible.builtin.command"]["argv"] == [
        "/usr/local/bin/uv",
        "python",
        "install",
        "--no-bin",  # nothing on root's PATH but uv itself
        "{{ base_uv_python }}",
    ]
    assert python["environment"]["UV_PYTHON_INSTALL_DIR"] == "{{ base_uv_python_dir }}"
    main = _load_yaml(ANSIBLE / "roles" / "base" / "tasks" / "main.yml")
    assert any(t.get("ansible.builtin.import_tasks") == "uv.yml" for t in main)


def test_labctl_python_matches_the_base_role_and_the_image() -> None:
    defaults = _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")
    release = (DEPLOY / "remote" / "release.sh").read_text(encoding="utf-8")
    assert f"LABCTL_PYTHON={defaults['base_uv_python']}\n" in release
    assert f"LABCTL_PYTHON_DIR={defaults['base_uv_python_dir']}\n" in release
    # The same Python minor as the control-plane image (the patch level is whatever
    # the pinned host uv can install; see the next test).
    dockerfile = (DEPLOY / "compose" / "control.Dockerfile").read_text(encoding="utf-8")
    image = re.search(r"python:(3\.\d+)\.\d+-slim", dockerfile)
    assert image, "control.Dockerfile has no python:X.Y.Z-slim base"
    assert defaults["base_uv_python"].rsplit(".", 1)[0] == image.group(1)


def test_the_pinned_host_uv_can_install_labctls_python() -> None:
    """`uv python install` only knows the Pythons its release shipped metadata for.

    Checked offline with a local uv of the same version (its embedded download list);
    skipped when the local uv is a different version.
    """
    defaults = _load_yaml(ANSIBLE / "roles" / "base" / "defaults" / "main.yml")
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("no local uv")
    local = _run([uv, "--version"]).stdout.split()
    if local[1:2] != [defaults["base_uv_version"]]:
        pytest.skip(f"local uv is {' '.join(local[1:2])}, the host's is pinned elsewhere")
    version = defaults["base_uv_python"]
    result = _run(
        [
            uv,
            "python",
            "list",
            version,
            "--all-versions",
            "--all-platforms",
            "--only-downloads",
            "--offline",
        ],
        env={**os.environ, "UV_NO_CONFIG": "1"},
    )
    assert result.returncode == 0, result.stderr
    known = set(re.findall(r"^cpython-(\S+?)-linux-x86_64-gnu\s", result.stdout, re.M))
    assert version in known, f"uv {defaults['base_uv_version']} cannot install Python {version}"


FAKE_UV = """\
#!/usr/bin/env bash
printf '%s | env=%s %s %s %s\\n' "$*" "$UV_PROJECT_ENVIRONMENT" \\
    "${UV_PYTHON_DOWNLOADS-}" "${UV_PYTHON_INSTALL_DIR-}" "${UV_NO_CONFIG-}" >>"$FAKE_UV_LOG"
[[ ${FAKE_UV_FAIL:-0} == 1 ]] && exit 1
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
printf '#!/bin/sh\\necho labctl "$@"\\n' >"$UV_PROJECT_ENVIRONMENT/bin/labctl"
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/labctl"
"""


@pytest.fixture
def labctl_env(
    lab_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> tuple[Path, dict[str, str]]:
    root, env = lab_root
    uv = Path(env["PATH"].split(":", 1)[0]) / "uv"
    uv.write_text(FAKE_UV, encoding="utf-8")
    uv.chmod(0o755)
    bindir = tmp_path / "usr-local-bin"
    bindir.mkdir()
    return root, {**env, "FAKE_UV_LOG": str(tmp_path / "uv.log"), "LAB_BIN_DIR": str(bindir)}


def _install_labctl(
    env: Mapping[str, str], tag: str = "v0.1.0"
) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "release.sh"), "labctl", tag], env=env)


def test_labctl_is_installed_per_release_from_the_lock(
    labctl_env: tuple[Path, dict[str, str]],
) -> None:
    root, env = labctl_env
    result = _install_labctl(env)
    assert result.returncode == 0, result.stderr
    (call,) = Path(env["FAKE_UV_LOG"]).read_text(encoding="utf-8").splitlines()
    args, _, envs = call.partition(" | env=")
    tree = f"{root}/releases/v0.1.0"
    assert args.split() == [
        "sync",
        "--project",
        tree,
        "--frozen",
        "--no-dev",
        "--no-editable",
        "--compile-bytecode",
        "--python",
        "3.12.13",
    ]
    assert envs.split() == [f"{tree}/.venv", "never", "/opt/lab/python", "1"]
    assert (root / "releases" / "v0.1.0" / ".venv" / "bin" / "labctl").is_file()


def test_labctl_on_path_follows_current(labctl_env: tuple[Path, dict[str, str]]) -> None:
    """/usr/local/bin/labctl -> /srv/lab/current/.venv/bin/labctl: a rollback switches it."""
    root, env = labctl_env
    assert _install_labctl(env, "v0.1.0").returncode == 0
    assert _install_labctl(env, "v0.0.9").returncode == 0
    link = Path(env["LAB_BIN_DIR"]) / "labctl"
    assert link.is_symlink()
    assert os.readlink(link) == f"{root}/current/.venv/bin/labctl"
    # current is v0.0.9 in the fixture; swapping it moves labctl with it
    assert _run([str(link), "x"]).stdout.strip() == "labctl x"
    (root / "current").unlink()
    (root / "current").symlink_to(root / "releases" / "v0.1.0")
    assert _run([str(link), "y"]).returncode == 0


def test_labctl_install_failure_stops_the_release(
    labctl_env: tuple[Path, dict[str, str]],
) -> None:
    _root, env = labctl_env
    result = _install_labctl({**env, "FAKE_UV_FAIL": "1"})
    assert result.returncode != 0
    assert "labctl" in result.stderr
    assert not (Path(env["LAB_BIN_DIR"]) / "labctl").exists()


def test_labctl_install_needs_the_hosts_uv(
    lab_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    _, env = lab_root
    bindir = tmp_path / "empty-bin"
    bindir.mkdir()
    docker = Path(env["PATH"].split(":", 1)[0]) / "docker"
    (bindir / "docker").symlink_to(docker)
    env = {**env, "PATH": f"{bindir}:/usr/bin:/bin", "LAB_BIN_DIR": str(tmp_path)}
    if shutil.which("uv", path="/usr/bin:/bin"):
        pytest.skip("a system uv on /usr/bin would be found")
    result = _install_labctl(env)
    assert result.returncode != 0
    assert "bootstrap.sh" in result.stderr


def test_release_installs_labctl_before_anything_changes() -> None:
    text = (DEPLOY / "release.sh").read_text(encoding="utf-8")
    install = text.index('lab_remote release.sh labctl "$tag"')
    assert text.index("release.sh compose-pull") < install < text.index("release.sh begin")


def test_status_names_the_current_release_tag_for_compose() -> None:
    text = (DEPLOY / "remote" / "status.sh").read_text(encoding="utf-8")
    assert re.search(r'LAB_RELEASE_TAG="\$tag" docker compose', text)


def test_no_control_container_gets_the_docker_socket() -> None:
    compose = (DEPLOY / "compose" / "control-plane.yml").read_text(encoding="utf-8")
    assert "docker.sock" not in compose


# ------------------------------------------------------- GPU hosts: the models stack


def _gpu_host(root: Path, *, models_yml: bool = True) -> None:
    """Make the fake host a GPU host, with models.yml in every release tree."""
    (root / "host.env").write_text("LAB_GPU=true\n", encoding="utf-8")
    (root / "models.env").write_text("OLLAMA_NUM_PARALLEL=2\n", encoding="utf-8")
    if models_yml:
        for tree in (root / "releases").glob("v*"):
            (tree / "deploy" / "compose" / "models.yml").write_text(
                "services: {}\n", encoding="utf-8"
            )


def _activate(env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "release.sh"), "activate", "v0.1.0"], env=env)


def test_a_gpu_host_starts_the_models_file_with_the_control_plane(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    _gpu_host(root)
    result = _activate(env)
    assert result.returncode == 0, result.stderr
    up = next(line for line in _docker_log(env) if " up -d" in line)
    tree = f"{root}/current/deploy/compose"
    assert f"-f {tree}/control-plane.yml -f {tree}/models.yml" in up
    assert f"--env-file {root}/models.env" in up


def test_a_host_without_a_gpu_never_gets_the_models_file(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    _gpu_host(root)
    (root / "host.env").write_text("LAB_GPU=false\n", encoding="utf-8")
    assert _activate(env).returncode == 0
    up = next(line for line in _docker_log(env) if " up -d" in line)
    assert "models.yml" not in up and "models.env" not in up


def test_a_release_without_models_yml_still_deploys_on_a_gpu_host(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    # an older release (a rollback target) has no models.yml: it must still start
    root, env = lab_root
    _gpu_host(root, models_yml=False)
    assert _activate(env).returncode == 0
    assert "models.yml" not in next(line for line in _docker_log(env) if " up -d" in line)


def test_stopping_the_writers_leaves_ollama_and_its_loaded_model_alone(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    _gpu_host(root)
    env = {**env, "FAKE_EXTRA_SERVICE": "ollama"}
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "migrate", "v0.1.0"], env=env)
    assert result.returncode == 0, result.stderr
    stops = [line for line in _docker_log(env) if " stop " in line]
    assert stops
    assert all("ollama" not in line for line in stops)


def test_preflight_refuses_a_gpu_host_whose_docker_has_no_nvidia_runtime(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    _gpu_host(root)
    (root / "secrets" / "lab.env").write_text(
        "LAB_DB_PASSWORD=" + "p" * 40 + "\n", encoding="utf-8"
    )
    refused = _preflight({**env, "FAKE_RUNTIMES": '{"runc":{}}'})
    assert refused.returncode != 0
    assert "nvidia" in refused.stderr
    ready = _preflight({**env, "FAKE_RUNTIMES": '{"runc":{},"nvidia":{}}'})
    assert ready.returncode == 0, ready.stderr


def test_release_checks_the_tag_ships_models_yml_for_a_gpu_host() -> None:
    text = (DEPLOY / "release.sh").read_text(encoding="utf-8")
    assert "HOST_GPU" in text and "deploy/compose/models.yml" in text


# ------------------------------- the docker role's daemon.json merge, run for real

MERGE_PLAY = """\
- hosts: localhost
  gather_facts: false
  vars:
    docker_daemon_config: {{storage-driver: overlay2, live-restore: true}}
  tasks:
    - name: Read
      ansible.builtin.slurp:
        src: "{current}"
      register: docker_daemon_current
      failed_when: false
    - name: Render
      vars: {vars}
      ansible.builtin.copy:
        dest: "{out}"
        content: {content}
        mode: "0644"
"""


def _merged_daemon_json(tmp_path: Path, current: dict[str, Any] | None) -> dict[str, Any]:
    """Run the docker role's own read and write tasks against a daemon.json fixture."""
    tasks = _load_yaml(ANSIBLE / "roles" / "docker" / "tasks" / "daemon.yml")
    write = next(t for t in tasks if t.get("name") == "Write /etc/docker/daemon.json")
    src = tmp_path / "current.json"
    if current is not None:
        src.write_text(json.dumps(current), encoding="utf-8")
    out = tmp_path / "out.json"
    play = tmp_path / "merge.yml"
    play.write_text(
        MERGE_PLAY.format(
            current=src,
            out=out,
            vars=json.dumps(write["vars"]),
            content=json.dumps(write["ansible.builtin.copy"]["content"]),
        ),
        encoding="utf-8",
    )
    playbook = _require_tool("ansible-playbook", ANSIBLE_CORE)
    env = dict(os.environ, ANSIBLE_NOCOLOR="1", ANSIBLE_LOCALHOST_WARNING="False")
    result = _run([*playbook, "-i", "localhost,", "-c", "local", str(play)], env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    merged: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return merged


RUNTIMES = {
    "nvidia": {"path": "nvidia-container-runtime", "args": []},
    "sysbox-runc": {"path": "/usr/bin/sysbox-runc"},
}


def test_daemon_json_merge_keeps_sysbox_and_nvidia_runtimes(tmp_path: Path) -> None:
    merged = _merged_daemon_json(tmp_path, {"runtimes": RUNTIMES, "storage-driver": "old"})
    assert merged["runtimes"] == RUNTIMES
    assert merged["storage-driver"] == "overlay2"  # the role's own settings still win


def test_daemon_json_merge_with_no_file_writes_only_the_role_config(tmp_path: Path) -> None:
    assert _merged_daemon_json(tmp_path, None) == {
        "storage-driver": "overlay2",
        "live-restore": True,
    }


def test_daemon_json_merge_with_a_file_without_runtimes(tmp_path: Path) -> None:
    merged = _merged_daemon_json(tmp_path, {"debug": True})
    assert "runtimes" not in merged and "debug" not in merged


# --------------------------------------------------------------------------- release self-test


@pytest.mark.parametrize(
    ("args", "expected"),
    [((), "selftest"), (("full",), "selftest"), (("quick",), "selftest --quick")],
)
def test_the_release_self_test_is_full_unless_quick_is_asked(
    lab_root: tuple[Path, dict[str, str]], args: tuple[str, ...], expected: str
) -> None:
    root, env = lab_root
    bindir = Path(env["PATH"].split(":", 1)[0])
    log = root.parent / "labctl.log"
    labctl = bindir / "labctl"
    labctl.write_text(f'#!/bin/sh\necho "$*" >> {log}\n', encoding="utf-8")
    labctl.chmod(0o755)
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "selftest", *args], env=env)
    assert result.returncode == 0, result.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [expected]


@pytest.mark.parametrize("mode", ["fast", "--quick", "FULL", ""])
def test_the_release_self_test_refuses_an_unknown_mode(
    lab_root: tuple[Path, dict[str, str]], mode: str
) -> None:
    root, env = lab_root
    bindir = Path(env["PATH"].split(":", 1)[0])
    log = root.parent / "labctl.log"
    labctl = bindir / "labctl"
    labctl.write_text(f'#!/bin/sh\necho "$*" >> {log}\n', encoding="utf-8")
    labctl.chmod(0o755)
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "selftest", mode], env=env)
    if mode == "":  # an empty mode is the default
        assert result.returncode == 0 and log.read_text().splitlines() == ["selftest"]
    else:
        assert result.returncode != 0 and "expected full or quick" in result.stderr
        assert not log.exists()


def test_the_release_self_test_without_labctl_exits_3(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    _, env = lab_root
    env = {**env, "PATH": env["PATH"].split(":", 1)[0] + ":/usr/bin:/bin"}
    result = _run(["bash", str(DEPLOY / "remote" / "release.sh"), "selftest"], env=env)
    assert result.returncode == 3, (result.returncode, result.stderr)


def _pinned(*names: str) -> str:
    return "images:\n" + "".join(
        f"  - name: {name}\n    image: ghcr.io/example/{name}\n    digest: sha256:{'a' * 64}\n"
        for name in names
    )


ALL_SELFTEST_IMAGES = ("lab-cell", "goat-dvga", "goat-juice-shop", "goat-drupal-7600")


def _release_repo(repo: Path, lock: str) -> None:
    """A tagged release v0.2.0 carrying the real self-test experiment and cell files."""
    compose = repo / "deploy" / "compose"
    compose.mkdir(parents=True)
    (compose / "control-plane.yml").write_text("services: {}\n", encoding="utf-8")
    for cell in (ROOT / "deploy" / "compose").glob("cell.*.yml"):
        (compose / cell.name).write_text(cell.read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "experiments").mkdir()
    (repo / "experiments" / "selftest.yaml").write_text(
        (ROOT / "experiments" / "selftest.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (repo / "deploy" / "images.lock").write_text(lock, encoding="utf-8")
    _git(repo, "add", "deploy", "experiments")
    _git(repo, "commit", "-q", "-m", "release files")
    _git(repo, "tag", "v0.2.0")


def _release(repo: Path, fake_ssh: tuple[Path, Path], *flags: str) -> Any:
    fake, log = fake_ssh
    env = _script_env(LAB_REPO_ROOT=str(repo), LAB_SSH_BIN=str(fake), FAKE_SSH_LOG=str(log))
    return _run(["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v0.2.0", *flags], env=env)


@pytest.mark.parametrize(
    ("pinned", "missing"),
    [
        (("lab-cell", "goat-dvga"), "goat-juice-shop goat-drupal-7600"),
        (("lab-cell", "goat-dvga", "goat-drupal-7600"), "goat-juice-shop"),
        (("goat-dvga", "goat-juice-shop", "goat-drupal-7600"), "lab-cell"),
        (("python-3.10-bookworm",), "lab-cell goat-dvga goat-juice-shop goat-drupal-7600"),
    ],
)
def test_a_full_self_test_release_refuses_unpinned_target_images_before_the_host(
    scratch_repo: Path, fake_ssh: tuple[Path, Path], pinned: tuple[str, ...], missing: str
) -> None:
    _release_repo(scratch_repo, _pinned(*pinned))
    result = _release(scratch_repo, fake_ssh)
    assert result.returncode != 0
    assert f"the full self-test needs {missing} pinned in deploy/images.lock" in result.stderr
    assert "--quick-selftest" in result.stderr
    assert not fake_ssh[1].exists()  # never reached the host: no preflight, begin or migrate


@pytest.mark.parametrize(
    ("flags", "pinned"),
    [
        ((), ALL_SELFTEST_IMAGES),
        (("--quick-selftest",), ("lab-cell", "goat-dvga")),
        (("--skip-selftest",), ("python-3.10-bookworm",)),
    ],
)
def test_a_release_whose_self_test_images_are_pinned_goes_on_to_the_host(
    scratch_repo: Path, fake_ssh: tuple[Path, Path], flags: tuple[str, ...], pinned: tuple[str, ...]
) -> None:
    _release_repo(scratch_repo, _pinned(*pinned))
    result = _release(scratch_repo, fake_ssh, *flags)
    # past the local checks: the fake host has no /srv/lab, so the remote preflight refuses
    assert "self-test needs" not in result.stderr
    assert 'FAILED at step "Preflight on lab1"' in result.stderr
    assert fake_ssh[1].exists()


def test_a_quick_self_test_release_still_needs_dvga_and_the_cell_image(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    _release_repo(scratch_repo, _pinned("lab-cell", "goat-juice-shop", "goat-drupal-7600"))
    result = _release(scratch_repo, fake_ssh, "--quick-selftest")
    assert "the quick self-test needs goat-dvga pinned" in result.stderr
    assert not fake_ssh[1].exists()


@pytest.mark.parametrize(
    ("broken", "detail"),
    [
        ("experiments/selftest.yaml", "experiments/selftest.yaml is missing from the release"),
        ("deploy/compose/cell.juice-shop.yml", "cell.juice-shop.yml is missing from the release"),
    ],
)
def test_a_release_that_cannot_say_what_its_self_test_needs_is_refused(
    scratch_repo: Path, fake_ssh: tuple[Path, Path], broken: str, detail: str
) -> None:
    _release_repo(scratch_repo, _pinned(*ALL_SELFTEST_IMAGES))
    _git(scratch_repo, "rm", "-q", broken)
    _git(scratch_repo, "commit", "-q", "-m", "drop a file")
    _git(scratch_repo, "tag", "-f", "v0.2.0")
    result = _release(scratch_repo, fake_ssh)
    assert result.returncode != 0
    assert detail in result.stderr
    assert "cannot check the images the full self-test needs" in result.stderr
    assert not fake_ssh[1].exists()


def test_release_runs_the_full_self_test_by_default(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    """With no self-test flag the release checks the full self-test's images (and with
    --quick-selftest only the quick one's): the mode reaches the check, so the default
    is the full self-test."""
    _release_repo(scratch_repo, _pinned("lab-cell", "goat-dvga"))
    assert "the full self-test needs" in _release(scratch_repo, fake_ssh).stderr
    usage = _run(["bash", str(DEPLOY / "release.sh"), "--help"], env=_script_env())
    assert usage.returncode == 0 and "--quick-selftest" in usage.stdout


# ----------------------------------------------------- release.sh --campaign (T7a)

CAMPAIGN_FILE = """\
experiment_id: exp_smoke_x
name: smoke-x
agents: [hackingbuddygpt]
targets:
  - name: dvga
"""


def _campaign_release(repo: Path, lock: str, campaign: str = CAMPAIGN_FILE) -> None:
    _release_repo(repo, lock)
    (repo / "experiments" / "smoke-x.yaml").write_text(campaign, encoding="utf-8")
    _git(repo, "add", "experiments")
    _git(repo, "commit", "-q", "-m", "a campaign file")
    _git(repo, "tag", "-f", "v0.2.0")


def test_a_campaign_release_refuses_an_agent_image_that_is_not_pinned(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    _campaign_release(scratch_repo, _pinned(*ALL_SELFTEST_IMAGES))
    result = _release(scratch_repo, fake_ssh, "--campaign", "experiments/smoke-x.yaml")
    assert result.returncode != 0
    assert "the full self-test and the campaign file needs agent-hackingbuddygpt pinned" in (
        result.stderr
    )
    assert not fake_ssh[1].exists()


def test_a_campaign_release_with_every_image_pinned_goes_on_to_the_host(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    _campaign_release(scratch_repo, _pinned(*ALL_SELFTEST_IMAGES, "agent-hackingbuddygpt"))
    result = _release(scratch_repo, fake_ssh, "--campaign", "experiments/smoke-x.yaml")
    assert "pinned in deploy/images.lock" not in result.stderr
    assert fake_ssh[1].exists()


def test_a_campaign_without_the_self_test_names_only_the_campaign_file(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    _campaign_release(scratch_repo, _pinned("lab-cell"))
    result = _release(
        scratch_repo, fake_ssh, "--skip-selftest", "--campaign", "experiments/smoke-x.yaml"
    )
    assert "the campaign file needs" in result.stderr
    assert "goat-dvga" in result.stderr and "agent-hackingbuddygpt" in result.stderr
    assert "self-test needs" not in result.stderr


def test_a_scripted_agent_campaign_needs_no_agent_image(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    _campaign_release(
        scratch_repo,
        _pinned("lab-cell", "goat-dvga"),
        CAMPAIGN_FILE.replace("[hackingbuddygpt]", "[scripted]"),
    )
    result = _release(
        scratch_repo, fake_ssh, "--quick-selftest", "--campaign", "experiments/smoke-x.yaml"
    )
    assert "pinned in deploy/images.lock" not in result.stderr
    assert fake_ssh[1].exists()


@pytest.mark.parametrize(
    "campaign", ["../x.yaml", "/etc/passwd.yaml", "a b.yaml", "x.txt", "x;id.yaml", "a/../b.yaml"]
)
def test_release_refuses_a_hostile_campaign_path(
    scratch_repo: Path, fake_ssh: tuple[Path, Path], campaign: str
) -> None:
    _campaign_release(scratch_repo, _pinned(*ALL_SELFTEST_IMAGES))
    result = _release(scratch_repo, fake_ssh, "--campaign", campaign)
    assert result.returncode == 2, result.stderr
    assert "--campaign wants a .yaml path inside the tag" in result.stderr
    assert not fake_ssh[1].exists()


@pytest.mark.parametrize(
    ("campaign", "detail"),
    [
        ("agents: strix\ntargets: [{name: dvga}]\n", "agents must be a list of names"),
        ("agents: [1, 2]\ntargets: [{name: dvga}]\n", "agents must be a list of names"),
        ("agents: [strix]\n", "cannot work out the self-test's images"),
        ("agents: [strix]\ntargets: [{name: nowhere}]\n", "cell.nowhere.yml is missing"),
        (": : :\n\t- [", "cannot work out the self-test's images"),
    ],
)
def test_a_campaign_file_that_cannot_be_read_is_refused(
    scratch_repo: Path, fake_ssh: tuple[Path, Path], campaign: str, detail: str
) -> None:
    _campaign_release(scratch_repo, _pinned(*ALL_SELFTEST_IMAGES), campaign)
    result = _release(scratch_repo, fake_ssh, "--campaign", "experiments/smoke-x.yaml")
    assert result.returncode != 0
    assert detail in result.stderr or "cannot check the images" in result.stderr
    assert not fake_ssh[1].exists()


def test_a_campaign_file_missing_from_the_release_is_refused(
    scratch_repo: Path, fake_ssh: tuple[Path, Path]
) -> None:
    _release_repo(scratch_repo, _pinned(*ALL_SELFTEST_IMAGES))
    result = _release(scratch_repo, fake_ssh, "--campaign", "experiments/nope.yaml")
    assert result.returncode != 0
    assert "experiments/nope.yaml is missing from the release" in result.stderr
    assert not fake_ssh[1].exists()


def test_release_campaign_needs_a_value() -> None:
    result = _run(["bash", str(DEPLOY / "release.sh"), "lab1", "--tag", "v0.2.0", "--campaign"])
    assert result.returncode == 2 and "--campaign needs a campaign file" in result.stderr


# --- secrets.sh apply-spool: the dashboard's key requests, applied as root ------------


def _spool(root: Path) -> Path:
    spool = root / "state" / "dashboard" / "keys"
    spool.mkdir(parents=True, exist_ok=True)
    return spool


def _request(root: Path, provider: str, action: str, key: str | None = None) -> Path:
    body: dict[str, str] = {"action": action, "by": "adam", "at": "2026-12-16T10:00:00+00:00"}
    if key is not None:
        body["key"] = key
    path = _spool(root) / f"{provider}.req"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _apply(env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(DEPLOY / "remote" / "secrets.sh"), "apply-spool"], env=env)


def _status(root: Path) -> dict[str, Any]:
    return json.loads((root / "state" / "dashboard" / "keys-status.json").read_text())  # type: ignore[no-any-return]


def _fake_provider_key(tag: str) -> str:
    return "sk-" + "spool" + tag * 24


def test_apply_spool_writes_the_key_and_turns_the_provider_on(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    key = _fake_provider_key("a")
    request = _request(root, "openai", "set", key)
    result = _apply(env)
    assert result.returncode == 0, result.stderr
    key_file = root / "secrets" / "providers" / "openai.key"
    assert key_file.read_text(encoding="utf-8") == key + "\n"
    assert oct(key_file.stat().st_mode & 0o777) == "0o600"
    content = (root / "secrets" / "lab.env").read_text(encoding="utf-8")
    assert "LAB_ENABLE_OPENAI=1" in content and "A=b" in content and key not in content
    assert not request.exists(), "an applied request is removed"
    import hashlib

    shown = _status(root)["openai"]
    assert shown["fingerprint"] == hashlib.sha256(key.encode()).hexdigest()
    assert shown["by"] == "adam"
    assert key not in (root / "state" / "dashboard" / "keys-status.json").read_text()
    assert key not in result.stdout + result.stderr


def test_apply_spool_clear_turns_the_provider_off_with_its_key(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    """A cleared key never leaves LAB_ENABLE_<P>=1 behind: the gateway would refuse to start."""
    root, env = lab_root
    _request(root, "openai", "set", _fake_provider_key("b"))
    _request(root, "gemini", "set", _fake_provider_key("c"))
    assert _apply(env).returncode == 0
    _request(root, "openai", "clear")
    result = _apply(env)
    assert result.returncode == 0, result.stderr
    assert not (root / "secrets" / "providers" / "openai.key").exists()
    assert (root / "secrets" / "providers" / "gemini.key").exists()
    content = (root / "secrets" / "lab.env").read_text(encoding="utf-8")
    assert "LAB_ENABLE_OPENAI" not in content and "LAB_ENABLE_GEMINI=1" in content
    assert set(_status(root)) == {"gemini"}


@pytest.mark.parametrize(
    "body",
    [
        '{"action": "set", "key": "has a space in it 1234567890"}',
        '{"action": "set", "key": "short"}',
        '{"action": "set"}',
        '{"action": "format-disk"}',
        '{"action": ["set"], "key": 12345678901234567890}',
        "not json at all",
        "",
        '{"action": "set", "key": "line\\nbreak-1234567890123456"}',
    ],
)
def test_apply_spool_ignores_bad_requests_and_changes_nothing(
    lab_root: tuple[Path, dict[str, str]], body: str
) -> None:
    root, env = lab_root
    request = _spool(root) / "anthropic.req"
    request.write_text(body, encoding="utf-8")
    result = _apply(env)
    assert result.returncode == 0, result.stderr
    assert not request.exists()
    assert not (root / "secrets" / "providers" / "anthropic.key").exists()
    assert (root / "secrets" / "lab.env").read_text(encoding="utf-8") == "A=b\n"


def test_apply_spool_will_not_follow_a_symlinked_request(
    lab_root: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    root, env = lab_root
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"action": "set", "key": _fake_provider_key("d")}))
    (_spool(root) / "openai.req").symlink_to(target)
    result = _apply(env)
    assert result.returncode == 0, result.stderr
    assert not (root / "secrets" / "providers" / "openai.key").exists()
    assert target.exists(), "the link is removed, never its target"


def test_apply_spool_without_a_spool_or_requests_is_a_no_op(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    assert _apply(env).returncode == 0
    _spool(root)
    assert _apply(env).returncode == 0
    assert (root / "secrets" / "lab.env").read_text(encoding="utf-8") == "A=b\n"
    assert not (root / "state" / "dashboard" / "keys-status.json").exists()


def test_apply_spool_keeps_the_host_generated_values(
    lab_root: tuple[Path, dict[str, str]],
) -> None:
    root, env = lab_root
    (root / "secrets" / "lab.env").write_text(
        "A=b\nLAB_DB_PASSWORD=dbpass-keep-me\nLAB_ENABLE_OLLAMA=1\n", encoding="utf-8"
    )
    _request(root, "gemini", "set", _fake_provider_key("e"))
    assert _apply(env).returncode == 0
    content = (root / "secrets" / "lab.env").read_text(encoding="utf-8")
    for line in ("A=b", "LAB_DB_PASSWORD=dbpass-keep-me", "LAB_ENABLE_OLLAMA=1"):
        assert line in content
