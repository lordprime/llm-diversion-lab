"""``deploy/compose/control-plane.yml``: the contract release.sh and labctl rely on.

* compose project ``lab``, used with ``--env-file /srv/lab/secrets/lab.env``;
* services ``db`` (PostgreSQL >= 13, pinned by the digest in ``deploy/images.lock``),
  ``migrate`` (one-shot ``alembic upgrade head``, ``restart: "no"``) and ``collector``;
* ``POSTGRES_DB`` / ``POSTGRES_USER`` set explicitly (release.sh's pg_dump and restore
  use them inside the db container);
* every published port binds 127.0.0.1, and the control-plane network stays out of
  the run-cell range 10.231.0.0/16;
* every image is pinned by digest or built from the release (``--allow-build``), and
  the Dockerfile's base images are pinned by digest.
"""

from __future__ import annotations

import ipaddress
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from control.cli.settings import COLLECTOR_PORT, DB_NAME, DB_PASSWORD_VAR, DB_PORT, DB_USER

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "deploy" / "compose" / "control-plane.yml"
DOCKERFILE = ROOT / "deploy" / "compose" / "control.Dockerfile"
LOCK = ROOT / "deploy" / "images.lock"
ENV_EXAMPLE = ROOT / ".env.example"
RELEASE_SH = ROOT / "deploy" / "remote" / "release.sh"
BASE_DEFAULTS = ROOT / "deploy" / "ansible" / "roles" / "base" / "defaults" / "main.yml"
BASE_TREE = ROOT / "deploy" / "ansible" / "roles" / "base" / "tasks" / "tree.yml"
GROUP_VARS = ROOT / "deploy" / "ansible" / "group_vars" / "all.yml"
RELEASE_IMAGE = "lab/control:${LAB_RELEASE_TAG:?LAB_RELEASE_TAG is not set (release.sh sets it)}"

DIGEST_REF = re.compile(r"^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$")
CELL_RANGE = ipaddress.ip_network("10.231.0.0/16")
# Docker's address pools for other networks (group_vars docker_default_address_pools),
# the home LAN and Twingate/CGNAT: an explicit control-plane subnet overlaps none.
AVOID = [
    CELL_RANGE,
    ipaddress.ip_network("172.20.0.0/14"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
]


def _compose() -> dict[str, Any]:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _services() -> dict[str, dict[str, Any]]:
    services = _compose()["services"]
    assert isinstance(services, dict)
    return services


def _lock() -> dict[str, dict[str, Any]]:
    return {e["name"]: e for e in yaml.safe_load(LOCK.read_text(encoding="utf-8"))["images"]}


def _env(service: dict[str, Any]) -> dict[str, str]:
    env = service.get("environment", {})
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env)
    return {str(k): str(v) for k, v in env.items()}


# --------------------------------------------------------------------- structure


def test_project_and_services() -> None:
    assert _compose()["name"] == "lab"
    assert {"db", "migrate", "collector"} <= set(_services())


def test_db_is_pinned_postgres_from_images_lock() -> None:
    db = _services()["db"]
    entries = [e for e in _lock().values() if e["image"] == "docker.io/library/postgres"]
    assert len(entries) == 1, "images.lock must pin exactly one postgres image"
    entry = entries[0]
    assert db["image"] == f"{entry['image']}@{entry['digest']}"
    major = int(re.match(r"postgres-(\d+)", entry["name"]).group(1))  # type: ignore[union-attr]
    assert major >= 13, "release.sh's rollback needs DROP DATABASE ... WITH (FORCE)"
    assert "build" not in db


def test_images_lock_says_the_postgres_digest_changes_only_in_reviewed_commits() -> None:
    text = LOCK.read_text(encoding="utf-8")
    block = text[text.index("name: postgres-") - 600 : text.index("name: postgres-")]
    assert "reviewed commit" in block


def test_db_names_user_and_database_explicitly() -> None:
    env = _env(_services()["db"])
    assert env["POSTGRES_DB"] == DB_NAME == "lab"
    assert env["POSTGRES_USER"] == DB_USER == "lab"
    # the password comes from lab.env and the stack refuses to start without it
    assert re.fullmatch(rf"\$\{{{DB_PASSWORD_VAR}:\?[^}}]+\}}", env["POSTGRES_PASSWORD"])


def _base_dirs() -> dict[str, str]:
    """The directories under /srv/lab the base role creates, with their modes: the
    lab user's tree, plus any directory a task of its own creates (the provider key
    directory, which belongs to the gateway's uid instead)."""
    base = yaml.safe_load(BASE_DEFAULTS.read_text(encoding="utf-8"))
    dirs = {d["path"]: d["mode"] for d in base["base_lab_dirs"]}
    for task in yaml.safe_load(BASE_TREE.read_text(encoding="utf-8")):
        spec = task.get("ansible.builtin.file") or {}
        path = str(spec.get("path", ""))
        if spec.get("state") == "directory" and path.startswith("{{ lab_root }}/"):
            dirs[path.removeprefix("{{ lab_root }}/")] = spec["mode"]
    return dirs


def test_db_data_is_its_own_mount() -> None:
    """The data directory itself is the mount, at the image's default PGDATA.

    /srv/lab/db is lab:lab 0700. Mounting it as PGDATA's parent fails on a real host:
    the entrypoint chowns only $PGDATA, then runs initdb as uid 999, which cannot enter
    the 0700 parent. Mounting /srv/lab/db/pgdata *as* the data directory lets the
    entrypoint chown the mount point itself.
    """
    db = _services()["db"]
    assert db["volumes"] == ["/srv/lab/db/pgdata:/var/lib/postgresql/data"]
    assert "PGDATA" not in _env(db), "the image's default PGDATA is the mount point"


def test_db_data_directory_is_not_managed_by_ansible() -> None:
    """The base role owns /srv/lab/db (lab, 0700); it must never re-own pgdata (uid 999)."""
    dirs = _base_dirs()
    assert dirs["db"] == "0700"
    assert not [p for p in dirs if p.startswith("db/")], "pgdata belongs to postgres (uid 999)"


def test_every_host_bind_mount_has_a_creator() -> None:
    """Each host path is created by the base role, or (pgdata) by release.sh."""
    dirs = _base_dirs()
    for name, service in _services().items():
        for volume in service.get("volumes", []):
            source = str(volume).split(":", 1)[0]
            assert source.startswith("/srv/lab/"), f"{name}: {source}"
            rel = source.removeprefix("/srv/lab/")
            if rel == "db/pgdata":
                assert "db/pgdata" in RELEASE_SH.read_text(encoding="utf-8")
            else:
                assert rel in dirs, f"{name}: the base role does not create {source}"
    assert dirs["state"] == "0755", "the collector (uid 10001) reads the self-test status"


def test_migrate_is_a_one_shot_alembic_upgrade() -> None:
    migrate = _services()["migrate"]
    assert migrate["restart"] == "no"
    assert migrate["command"] == ["python", "-m", "control.cli.migrate"]
    assert migrate["depends_on"]["db"]["condition"] == "service_healthy"


def test_collector_runs_the_logging_entry_point_after_migrate() -> None:
    collector = _services()["collector"]
    assert collector["command"][:3] == ["python", "-m", "control.api"]
    assert collector["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert collector["depends_on"]["db"]["condition"] == "service_healthy"
    assert "healthcheck" in collector
    assert "readyz" in " ".join(collector["healthcheck"]["test"])
    # the self-test status file, read-only
    assert "/srv/lab/state:/srv/lab/state:ro" in collector["volumes"]


def test_collector_can_write_only_the_dashboards_state_and_never_sees_the_keys() -> None:
    """The dashboard's audit log and key requests live in state/dashboard (writable);
    its users file is read-only; secrets/providers is the gateway's alone."""
    collector = _services()["collector"]
    volumes = collector["volumes"]
    assert "/srv/lab/state/dashboard:/srv/lab/state/dashboard" in volumes
    assert "/srv/lab/secrets/dashboard:/srv/lab/secrets/dashboard:ro" in volumes
    assert not [v for v in volumes if "secrets/providers" in v]
    env = _env(collector)
    assert env["LAB_DASHBOARD_STATE_DIR"] == "/srv/lab/state/dashboard"
    assert env["LAB_DASHBOARD_KEY_SPOOL"] == "/srv/lab/state/dashboard/keys"
    assert env["LAB_DASHBOARD_USERS_FILE"] == "/srv/lab/secrets/dashboard/users"
    # the peer of a published port is the bridge gateway, not 127.0.0.1
    assert env["LAB_DASHBOARD_TRUSTED_PROXIES"] == "172.31.231.1"
    dirs = _base_dirs()
    assert dirs["state/dashboard"] == dirs["secrets/dashboard"] == "0700"


def test_app_services_reach_the_db_without_a_password_in_the_url() -> None:
    for name in ("migrate", "collector"):
        env = _env(_services()[name])
        url = env["DATABASE_URL"]
        assert url == f"postgresql+psycopg://{DB_USER}@db:5432/{DB_NAME}", name
        assert env["PGPASSWORD"] == f"${{{DB_PASSWORD_VAR}:?{DB_PASSWORD_VAR} is not set}}"


def test_db_and_app_services_have_healthchecks_and_restart_policies() -> None:
    services = _services()
    assert "pg_isready" in " ".join(services["db"]["healthcheck"]["test"])
    assert services["db"]["restart"] == "unless-stopped"
    assert services["collector"]["restart"] == "unless-stopped"


# --------------------------------------------------------------------- network exposure


def _published(service: dict[str, Any]) -> list[tuple[str, int, int]]:
    out = []
    for port in service.get("ports", []):
        if isinstance(port, dict):
            out.append((port.get("host_ip", ""), int(port["published"]), int(port["target"])))
            continue
        parts = str(port).split(":")
        assert len(parts) == 3, f"port {port!r} must name its host IP"
        out.append((parts[0], int(parts[1]), int(parts[2])))
    return out


def test_every_published_port_binds_loopback_only() -> None:
    seen = []
    for name, service in _services().items():
        assert service.get("network_mode") != "host", name
        for host_ip, _, _ in _published(service):
            assert host_ip == "127.0.0.1", f"{name} publishes on {host_ip!r}"
            seen.append(name)
    assert "db" in seen and "collector" in seen


def test_published_ports_match_labctl_defaults() -> None:
    services = _services()
    assert _published(services["db"]) == [("127.0.0.1", DB_PORT, 5432)]
    assert _published(services["collector"]) == [("127.0.0.1", COLLECTOR_PORT, 8000)]
    assert "ports" not in services["migrate"]


def test_control_plane_network_stays_out_of_the_cell_range() -> None:
    networks = _compose()["networks"]
    assert networks, "the control plane declares its network explicitly"
    for name, net in networks.items():
        configs = net["ipam"]["config"]
        assert configs, name
        for cfg in configs:
            subnet = ipaddress.ip_network(cfg["subnet"])
            assert subnet.is_private
            for avoid in AVOID:
                assert not subnet.overlaps(avoid), f"{name}: {subnet} overlaps {avoid}"
    for name, service in _services().items():
        assert set(service["networks"]) <= set(networks), name


def test_no_privileged_service_and_no_docker_socket() -> None:
    for name, service in _services().items():
        assert not service.get("privileged"), name
        assert not service.get("cap_add"), name
        for volume in service.get("volumes", []):
            assert "docker.sock" not in str(volume), name


# --------------------------------------------------------------------- image pinning


def test_every_image_is_pinned_or_built_from_the_release() -> None:
    """release.sh compose-pull: pulled images must be pinned; only built ones may not."""
    for name, service in _services().items():
        if "build" in service:
            build = service["build"]
            assert build["context"] == "../.."
            assert build["dockerfile"] == "deploy/compose/control.Dockerfile"
        else:
            assert DIGEST_REF.match(service["image"]), f"{name}: {service['image']} not pinned"


def test_built_image_is_tagged_per_release() -> None:
    """A rollback must start the previous release's own image, never the new one's.

    With one shared tag, `up --no-build` after a rollback would start the failed
    release's migrate on the restored database and re-apply the failed migration.
    """
    for name in ("migrate", "collector"):
        assert _services()[name]["image"] == RELEASE_IMAGE, name


def test_dockerfile_base_images_are_pinned() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    froms = re.findall(r"^FROM\s+(\S+)", text, re.M)
    stages = set(re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", text, re.M | re.I))
    copies = [r for r in re.findall(r"^COPY\s+--from=(\S+)", text, re.M) if r not in stages]
    assert froms
    assert copies, "uv comes from its pinned image"
    for ref in froms + copies:
        assert DIGEST_REF.match(ref), f"{ref} is not pinned by digest"
    assert "# syntax=" not in text, "a syntax directive pulls an unpinned frontend image"


def test_dockerfile_runs_unprivileged_and_installs_from_the_lock() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(r"^USER\s+(?!root|0\b)\S+", text, re.M)
    assert "--frozen" in text
    assert "--no-dev" in text


def test_build_context_sends_only_what_the_image_copies() -> None:
    ignore = DOCKERFILE.with_name(DOCKERFILE.name + ".dockerignore").read_text(encoding="utf-8")
    rules = [line for line in ignore.splitlines() if line and not line.startswith("#")]
    assert rules[0] == "*"
    assert {"!pyproject.toml", "!uv.lock", "!control/", "!agents/", "!cell/"} <= set(rules)
    assert all(r == "*" or r.startswith("!") or r.startswith("**/") for r in rules)


ROOT_DOCKERIGNORE = ROOT / ".dockerignore"


def _ignore_rules(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _copied_sources() -> set[str]:
    """Context paths control.Dockerfile COPYs (not COPY --from=...)."""
    sources: set[str] = set()
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[:1] == ["COPY"] and not any(p.startswith("--from") for p in parts):
            sources.update(p.rstrip("/") for p in parts[1:-1] if not p.startswith("--"))
    return sources


def test_root_dockerignore_is_an_allow_list() -> None:
    """The root context's fallback ignore file (builders that do not read
    <Dockerfile>.dockerignore): nothing but what the root-context images copy."""
    rules = _ignore_rules(ROOT_DOCKERIGNORE)
    assert rules[0] == "*"
    assert all(r == "*" or r.startswith("!") or r.startswith("**/") for r in rules)
    allowed = {r[1:].rstrip("/") for r in rules if r.startswith("!")}
    for private in (".venv", ".git", "tests", ".superpowers", "docs", "forks", "deploy"):
        assert not any(a == private or a.startswith(private + "/") for a in allowed), private


@pytest.mark.parametrize(
    "ignore", [ROOT_DOCKERIGNORE, DOCKERFILE.with_name(DOCKERFILE.name + ".dockerignore")]
)
def test_ignore_files_keep_what_the_control_image_copies(ignore: Path) -> None:
    allowed = {r[1:].rstrip("/") for r in _ignore_rules(ignore) if r.startswith("!")}
    sources = _copied_sources()
    # control imports the adapters and their sheets (agents/), the in-cell placement,
    # policy and probe code (cell/), and the price table and campaign files the
    # dashboard reads (experiments/)
    assert sources == {"pyproject.toml", "uv.lock", "control", "agents", "cell", "experiments"}
    assert sources <= allowed, f"{ignore.name} drops {sources - allowed}"


# --------------------------------------------------------------------- lab.env


def test_db_password_is_host_generated_not_operator_supplied() -> None:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    # not a NAME= line: secrets.sh never prompts for it nor sends it
    assert not re.search(rf"^{DB_PASSWORD_VAR}=", text, re.M)
    header = text.split("\n\n# ---", 1)[0]
    assert DB_PASSWORD_VAR in header
    assert "bootstrap.sh" in header


# --------------------------------------------------------------------- docker compose config


def _docker_compose() -> list[str] | None:
    docker = shutil.which("docker")
    if docker is None:
        return None
    probe = subprocess.run(  # noqa: S603 -- fixed argv
        [docker, "compose", "version"], capture_output=True, text=True, check=False
    )
    return [docker, "compose"] if probe.returncode == 0 else None


@pytest.fixture
def compose_cmd() -> list[str]:
    cmd = _docker_compose()
    if cmd is None:
        pytest.skip("docker compose is not installed")
    return cmd


def _config(
    compose_cmd: list[str], env_file: Path, *extra: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 -- fixed argv
        [
            *compose_cmd,
            "--project-name",
            "lab",
            "--env-file",
            str(env_file),
            "-f",
            str(COMPOSE),
            "config",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", **(env or {})},
    )


TAG = {"LAB_RELEASE_TAG": "v0.1.0"}


def test_compose_config_is_valid(compose_cmd: list[str], tmp_path: Path) -> None:
    env_file = tmp_path / "lab.env"
    env_file.write_text(f"{DB_PASSWORD_VAR}=correct-horse-battery\n", encoding="utf-8")
    result = _config(compose_cmd, env_file, "--services", env=TAG)
    assert result.returncode == 0, result.stderr
    # release.sh's migrate step looks for exactly these names
    assert {"db", "migrate", "collector"} <= set(result.stdout.split())
    images = _config(compose_cmd, env_file, "--images", env=TAG).stdout
    assert "correct-horse-battery" not in images


def test_rendered_image_follows_the_release_tag(compose_cmd: list[str], tmp_path: Path) -> None:
    env_file = tmp_path / "lab.env"
    env_file.write_text(f"{DB_PASSWORD_VAR}=correct-horse-battery\n", encoding="utf-8")
    images = {}
    for tag in ("v0.1.0", "v0.0.9"):
        result = _config(compose_cmd, env_file, "--images", env={"LAB_RELEASE_TAG": tag})
        assert result.returncode == 0, result.stderr
        images[tag] = set(result.stdout.split())
    assert "lab/control:v0.1.0" in images["v0.1.0"]
    assert "lab/control:v0.0.9" in images["v0.0.9"]
    assert "lab/control:v0.1.0" not in images["v0.0.9"]


def test_compose_refuses_to_run_without_the_release_tag(
    compose_cmd: list[str], tmp_path: Path
) -> None:
    env_file = tmp_path / "lab.env"
    env_file.write_text(f"{DB_PASSWORD_VAR}=correct-horse-battery\n", encoding="utf-8")
    result = _config(compose_cmd, env_file)
    assert result.returncode != 0
    assert "LAB_RELEASE_TAG" in result.stderr


def test_compose_refuses_to_run_without_the_db_password(
    compose_cmd: list[str], tmp_path: Path
) -> None:
    env_file = tmp_path / "lab.env"
    env_file.write_text("LAB_BUDGET_USD=10\n", encoding="utf-8")
    result = _config(compose_cmd, env_file, env=TAG)
    assert result.returncode != 0
    assert DB_PASSWORD_VAR in result.stderr


# --------------------------------------------------------------------- model gateway


def test_the_gateway_publishes_nothing_and_splits_its_listeners() -> None:
    gateway = _services()["gateway"]
    assert gateway["command"] == ["python", "-m", "control.gateway"]
    assert gateway["image"] == RELEASE_IMAGE
    assert gateway["profiles"] == ["models"]
    assert "ports" not in gateway
    env = _env(gateway)
    listen, admin = env["LAB_GATEWAY_LISTEN"], env["LAB_GATEWAY_ADMIN_LISTEN"]
    nets = gateway["networks"]
    # the proxy on its cells address, the admin API on its control-plane address
    assert listen.rpartition(":")[0] == nets["cells"]["ipv4_address"]
    assert admin.rpartition(":")[0] == nets["control"]["ipv4_address"]
    assert listen.rpartition(":")[0] != admin.rpartition(":")[0]
    for address in (listen, admin):
        assert not ipaddress.ip_address(address.rpartition(":")[0]).is_unspecified
    secret = "${LAB_GATEWAY_ADMIN_SECRET:-}"  # noqa: S105 -- interpolation, not a value
    assert env["LAB_GATEWAY_ADMIN_SECRET"] == secret
    assert env["LAB_OLLAMA_URL"] == "${LAB_ENABLE_OLLAMA:+http://ollama:11434}"
    assert set(nets) == {"control", "cells", "models", "uplink"}
    assert gateway["read_only"] is True and gateway["cap_drop"] == ["ALL"]
    # bounded memory and processes: bodies are held in memory, sized from the caps
    assert gateway["mem_limit"] == "768m"
    assert 64 <= gateway["pids_limit"] <= 256


def test_only_the_models_network_is_internal_and_only_the_gateway_is_on_cells() -> None:
    networks = _compose()["networks"]
    assert networks["models"]["internal"] is True
    on_cells = {n for n, s in _services().items() if "cells" in s.get("networks", [])}
    assert on_cells == {"gateway"}


def test_provider_urls_are_pinned_and_keys_are_files_for_the_gateway_alone() -> None:
    services = _services()
    env = _env(services["gateway"])
    pinned = {
        "ANTHROPIC": "https://api.anthropic.com",
        "OPENAI": "https://api.openai.com",
        "GEMINI": "https://generativelanguage.googleapis.com",
    }
    for name, url in pinned.items():
        assert env[f"LAB_GATEWAY_{name}_URL"] == f"${{LAB_ENABLE_{name}:+{url}}}"
        # the file deploy/secrets.sh writes: secrets/providers/<provider>.key
        secret = f"/run/secrets/providers/{name.lower()}.key"
        assert env[f"LAB_GATEWAY_{name}_KEY_FILE"] == f"${{LAB_ENABLE_{name}:+{secret}}}"
    # no key travels in the environment: only file paths do
    for service in services.values():
        for variable in _env(service):
            assert not variable.endswith(("_API_KEY", "_KEY")), variable
    # the key directory is mounted read-only into the gateway and nowhere else
    keys = "/srv/lab/secrets/providers"
    mounting = {
        n for n, s in services.items() if any(str(v).startswith(keys) for v in s.get("volumes", []))
    }
    assert mounting == {"gateway"}
    assert services["gateway"]["volumes"] == [f"{keys}:/run/secrets/providers:ro"]
    assert "secrets" not in _compose() and not any(s.get("secrets") for s in services.values())
    # the base role makes that directory 0700 and the gateway's own: no lab user, no
    # other container's uid can read a key
    assert _base_dirs()["secrets/providers"] == "0700"
    (task,) = [
        t
        for t in yaml.safe_load(BASE_TREE.read_text(encoding="utf-8"))
        if "secrets/providers" in str(t.get("ansible.builtin.file"))
    ]
    spec = task["ansible.builtin.file"]
    assert spec["owner"] == spec["group"] == "{{ lab_gateway_uid }}"
    gateway_uid = yaml.safe_load(GROUP_VARS.read_text(encoding="utf-8"))["lab_gateway_uid"]
    assert f"USER {gateway_uid}:{gateway_uid}" in DOCKERFILE.read_text(encoding="utf-8")


def test_the_host_firewall_knows_the_gateways_addresses() -> None:
    """The host firewall keeps the gateway's own addresses from opening connections
    anywhere but the control network: they must be the ones compose pins."""
    group_vars = yaml.safe_load(GROUP_VARS.read_text(encoding="utf-8"))
    networks = _services()["gateway"]["networks"]
    pinned = [networks[name]["ipv4_address"] for name in ("control", "cells")]
    assert group_vars["lab_gateway_container_addresses"] == pinned
    (control,) = _compose()["networks"]["control"]["ipam"]["config"]
    assert group_vars["lab_gateway_control_subnet"] == control["subnet"]
    # every other network the gateway is on has no route out
    for name in set(networks) - {"control", "cells"}:
        assert _compose()["networks"][name]["internal"] is True, name


def test_only_the_egress_proxy_reaches_out_and_only_to_the_providers() -> None:
    services = _services()
    networks = _compose()["networks"]
    assert networks["uplink"]["internal"] is True
    assert networks["internet"].get("internal") is not True
    on_internet = {n for n, s in services.items() if "internet" in s.get("networks", [])}
    assert on_internet == {"egress"}
    on_uplink = {n for n, s in services.items() if "uplink" in s.get("networks", [])}
    assert on_uplink == {"gateway", "egress"}
    egress = services["egress"]
    assert egress["command"] == ["python", "-m", "control.gateway.egress"]
    assert "ports" not in egress and egress["read_only"] is True
    env = _env(egress)
    assert set(env["LAB_EGRESS_ALLOW"].split(",")) == {
        "api.anthropic.com:443",
        "api.openai.com:443",
        "generativelanguage.googleapis.com:443",
    }
    listen = env["LAB_EGRESS_LISTEN"]
    assert listen.rpartition(":")[0] == egress["networks"]["uplink"]["ipv4_address"]
    assert _env(services["gateway"])["LAB_GATEWAY_EGRESS_PROXY"] == f"http://{listen}"
    # the egress proxy gets no database, no secret and no admin secret
    assert not {"DATABASE_URL", "PGPASSWORD", "LAB_GATEWAY_ADMIN_SECRET"} & set(env)
    assert "secrets" not in egress
