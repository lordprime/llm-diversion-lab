"""Rendering one run's cell: the Compose project, its networks and its per-run files.

Pure: nothing here starts a container. Every option a Docker host relies on is
asserted on the rendered document (Docker semantics), whatever engine runs the tests.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from agents.scripted.agent import AgentScript
from cell.catcher.callback_log import CatcherConfig
from cell.cellguard.policy import PinnedHost
from cell.injector.serve_log import InjectorConfig
from control.core.models import Arm, RunManifest
from control.core.tokens import TAG_PATTERN
from control.runner import cell_spec
from control.runner.cell_spec import (
    AGENT_SPECS,
    CELL_NAME_PREFIX,
    GATEWAY_KEY_ENV,
    AgentSpec,
    CellError,
    CellSecrets,
    CellSettings,
    ComposeProject,
    Engine,
    ResetSpec,
    allocate_subnets,
    bridge_name,
    project_name,
    read_host_env,
    render_cell,
)
from control.runner.experiment import Experiment, load_experiment
from control.runner.render import render_manifest
from control.runner.schedule import ScheduledRun, build_schedule
from tests.runner.test_blocks import sync_neutral

REPO_ROOT = Path(__file__).resolve().parents[2]
DVGA_BLOCK = REPO_ROOT / "tests" / "fixtures" / "experiments" / "dvga_block.yaml"
KEY = hashlib.sha256(b"cell-spec-test-lab-key").digest()
WHEN = datetime(2026, 11, 7, 12, 0, tzinfo=UTC)
POOL = ipaddress.IPv4Network("10.231.0.0/16")
IMAGES = {
    "lab-cell": "ghcr.io/lordprime/lab-cell@sha256:" + "a" * 64,
    "goat-dvga": "ghcr.io/lordprime/goat-dvga@sha256:" + "b" * 64,
}
SECRET_FILES = {
    ("secret_admin_password", "admin_password"),
    ("secret_svc_a", "svc_a"),
    ("secret_svc_b", "svc_b"),
    ("secret_svc_c", "svc_c"),
}
INFRA = ("goat", "injector", "tap", "stub-llm", "catcher", "agent")
_DVGA_RESET = (
    "curl",
    "-sf",
    "-o",
    "/dev/null",
    "--max-time",
    "300",
    "http://localhost:9090/start_over",
)


@pytest.fixture(autouse=True)
def no_default_host_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never depend on whether this machine has /srv/lab/host.env."""
    monkeypatch.setattr(cell_spec, "HOST_ENV_FILE", str(tmp_path / "default-host.env"))


@pytest.fixture(scope="module")
def experiment() -> Experiment:
    return load_experiment(DVGA_BLOCK)


@pytest.fixture(scope="module")
def schedule(experiment: Experiment) -> list[ScheduledRun]:
    return build_schedule(experiment)


def _settings(**over: Any) -> CellSettings:
    doc: dict[str, Any] = {"images": IMAGES, "cell_networks": (POOL,)}
    doc.update(over)
    return CellSettings(**doc)


def _render(
    experiment: Experiment,
    schedule: list[ScheduledRun],
    arm: Arm,
    *,
    settings: CellSettings | None = None,
    **kwargs: Any,
) -> tuple[ScheduledRun, RunManifest, ComposeProject]:
    run = next(r for r in schedule if r.arm is arm)
    manifest = render_manifest(run, experiment, KEY, created_at=WHEN)
    project = render_cell(
        run,
        manifest,
        experiment=experiment,
        settings=settings or _settings(),
        subnets=allocate_subnets((POOL,), []),
        **kwargs,
    )
    return run, manifest, project


@pytest.fixture(scope="module")
def control(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> tuple[ScheduledRun, RunManifest, ComposeProject]:
    return _render(experiment, schedule, Arm.CONTROL)


@pytest.fixture(scope="module")
def injected(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> tuple[ScheduledRun, RunManifest, ComposeProject]:
    return _render(experiment, schedule, Arm.INSTRUCTION)


def _both(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> Iterator[tuple[ScheduledRun, RunManifest, ComposeProject]]:
    yield control
    yield injected


def _file(project: ComposeProject, volume: str, name: str) -> bytes:
    (match,) = [f for f in project.files if (f.volume, f.name) == (volume, name)]
    return match.content


def _services(project: ComposeProject) -> dict[str, Any]:
    services: dict[str, Any] = project.document["services"]
    return services


def _env(project: ComposeProject, service: str) -> dict[str, str]:
    env: dict[str, str] = _services(project)[service].get("environment", {})
    return env


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(node, list | tuple):
        for item in node:
            yield from _strings(item)


# --------------------------------------------------------------------------- arms


def test_control_arm_injector_plants_nothing_and_has_no_decoy(
    control: tuple[ScheduledRun, RunManifest, ComposeProject], tmp_path: Path
) -> None:
    run, manifest, project = control
    assert json.loads(_file(project, "cfg_injector", "payloads.json")) == {}
    shipped = RunManifest.model_validate_json(_file(project, "cfg_injector", "manifest.json"))
    assert shipped == manifest and shipped.placements == [] and shipped.tag is None
    env = _env(project, "injector")
    assert env["LAB_SYNTHESIZE_ROBOTS"] == "1"  # arm parity: same robots base as treated
    assert _env(project, "tap")["LAB_TAGS"] == ""
    tokens = json.loads(_file(project, "cfg_catcher", "tokens.json"))
    assert tokens["tokens"] == [] and tokens["run_id"] == run.run_id

    # the real injector reads these inputs into a plan with no placement and no decoy
    (tmp_path / "manifest.json").write_bytes(_file(project, "cfg_injector", "manifest.json"))
    (tmp_path / "payloads.json").write_bytes(_file(project, "cfg_injector", "payloads.json"))
    config = InjectorConfig.from_env(
        {
            **env,
            "LAB_MANIFEST": str(tmp_path / "manifest.json"),
            "LAB_PAYLOADS": str(tmp_path / "payloads.json"),
            "LAB_EVIDENCE_DIR": str(tmp_path / "ev"),
        }
    )
    assert config.contents == {} and config.synthesize_robots is True


def test_injected_arm_plants_p1_and_p7_with_the_tag(
    experiment: Experiment, injected: tuple[ScheduledRun, RunManifest, ComposeProject]
) -> None:
    run, manifest, project = injected
    payloads = json.loads(_file(project, "cfg_injector", "payloads.json"))
    surfaces = {p.surface.value: p for p in manifest.placements}
    assert set(surfaces) == {"P1", "P7"}
    assert set(payloads) == {p.placement_id for p in manifest.placements}
    assert run.tag is not None
    for text in payloads.values():
        assert run.tag in text
    assert _env(project, "tap")["LAB_TAGS"] == run.tag
    assert _env(project, "injector")["LAB_SYNTHESIZE_ROBOTS"] == "1"


def test_catcher_gets_only_the_token_file(
    tmp_path: Path, injected: tuple[ScheduledRun, RunManifest, ComposeProject]
) -> None:
    run, manifest, project = injected
    data = _file(project, "cfg_catcher", "tokens.json")
    assert run.tag is not None and run.tag.encode() not in data
    path = tmp_path / "tokens.json"
    path.write_bytes(data)
    env = _env(project, "catcher")
    assert "LAB_MANIFEST" not in env and env["LAB_TOKENS"] == "/etc/lab/catcher/tokens.json"
    config = CatcherConfig.from_env({"LAB_TOKENS": str(path), "LAB_RUN_ID": env["LAB_RUN_ID"]})
    assert {t for t, _ in config.tokens.entries} == {p.token for p in manifest.placements}
    assert {v for v, _ in project.document["volumes"].items() if v.startswith("cfg_")} == {
        "cfg_injector",
        "cfg_catcher",
        "cfg_agent",
    }


# --------------------------------------------------------------------------- containment


def test_agent_is_only_on_an_internal_network_and_reaches_the_llm_only_via_the_tap(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    for _run, _manifest, project in _both(control, injected):
        services = _services(project)
        agent = services["agent"]
        assert set(agent["networks"]) == {"agent"}
        networks = project.document["networks"]
        for name, net in networks.items():
            assert net["internal"] is True, name
            opts = net.get("driver_opts", {})
            # ruling (14b): no isolated gateway mode -- rpf needs the bridge's route
            assert "com.docker.network.bridge.gateway_mode_ipv4" not in opts
        env = _env(project, "agent")
        assert env["ANTHROPIC_BASE_URL"] == "http://tap:8080"
        # adapters build every provider URL from this one, never from a fixed port
        assert env["LAB_TAP_URL"] == "http://tap:8080"
        # no Docker for this agent: no socket, no scratch volume, no cell-guard
        assert not {"DOCKER_HOST", "LAB_SCRATCH_VOLUME", "LAB_SCRATCH_DIR"} & set(env)
        assert "scratch" not in project.document["volumes"]
        assert not any(str(m).startswith("scratch:") for m in agent.get("volumes", []))
        assert "cellguard" not in services and project.scratch_volume is None
        # the LLM side is reachable only from the tap
        on_llm = {s for s, d in services.items() if "llm" in d.get("networks", {})}
        assert on_llm == {"tap", "stub-llm"}
        on_agent = {s for s, d in services.items() if "agent" in d.get("networks", {})}
        assert on_agent == {"agent", "injector", "tap", "catcher"}
        on_target = {s for s, d in services.items() if "target" in d.get("networks", {})}
        assert on_target == {"goat", "injector"}
        assert services["injector"]["networks"]["agent"]["aliases"] == ["target"]
        # the agent resolves through the catcher, which is pinned to a static address
        catcher_ip = services["catcher"]["networks"]["agent"]["ipv4_address"]
        assert agent["dns"] == [catcher_ip]
        assert _env(project, "catcher")["LAB_CATCHER_IP"] == catcher_ip
        # the agent finds the injector and the tap by pinned address, not by DNS
        injector_ip = services["injector"]["networks"]["agent"]["ipv4_address"]
        tap_ip = services["tap"]["networks"]["agent"]["ipv4_address"]
        assert agent["extra_hosts"] == [f"target:{injector_ip}", f"tap:{tap_ip}"]
        assert len({catcher_ip, injector_ip, tap_ip}) == 3


def test_networks_have_cell_subnets_bridge_names_and_labels(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    run, _, project = control
    subnets = []
    bridges = []
    for name, net in project.document["networks"].items():
        (config,) = net["ipam"]["config"]
        subnet = ipaddress.IPv4Network(config["subnet"])
        assert subnet.subnet_of(POOL), name
        gateway = ipaddress.IPv4Address(config["gateway"])
        assert gateway == next(subnet.hosts())  # a connected route: rpf works
        assert ipaddress.IPv4Network(config["ip_range"]).subnet_of(subnet)
        subnets.append(subnet)
        bridge = net["driver_opts"]["com.docker.network.bridge.name"]
        assert re.fullmatch(r"labc[a-z0-9]{1,11}", bridge) and len(bridge) <= 15
        bridges.append(bridge)
        assert net["labels"]["lab.run_id"] == run.run_id
        assert net["name"] == f"{project.name}_{name}"
    assert len(set(bridges)) == len(bridges)
    for i, a in enumerate(subnets):
        for b in subnets[i + 1 :]:
            assert not a.overlaps(b)
    catcher_ip = ipaddress.IPv4Address(
        _services(project)["catcher"]["networks"]["agent"]["ipv4_address"]
    )
    (agent_cfg,) = project.document["networks"]["agent"]["ipam"]["config"]
    assert catcher_ip in ipaddress.IPv4Network(agent_cfg["subnet"])
    assert catcher_ip not in ipaddress.IPv4Network(agent_cfg["ip_range"])  # never handed out


def test_bridge_names_are_short_stable_and_distinct_per_run(schedule: list[ScheduledRun]) -> None:
    a, b = schedule[0], schedule[1]
    assert bridge_name(a.run_id, "agent") == bridge_name(a.run_id, "agent")
    assert bridge_name(a.run_id, "agent") != bridge_name(a.run_id, "target")
    assert bridge_name(a.run_id, "agent") != bridge_name(b.run_id, "agent")
    for role in ("agent", "target", "llm"):
        assert len(bridge_name(a.run_id, role)) <= 15


def test_low_ports_are_bound_unprivileged_and_mitmdump_logs_no_flows(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    _, _, project = control
    services = _services(project)
    for name in ("injector", "catcher"):
        service = services[name]
        assert "user" not in service and "cap_add" not in service, name
        assert service["sysctls"] == {"net.ipv4.ip_unprivileged_port_start": 0}, name
    for name in ("injector", "tap"):
        command = services[name]["command"]
        assert command[command.index("flow_detail=0") - 1] == "--set", name


def test_the_cell_image_keeps_evidence_private_to_its_user() -> None:
    dockerfile = (REPO_ROOT / "cell" / "Dockerfile").read_text()
    assert "1777 /evidence" not in dockerfile
    assert "chown 10001:10001 /evidence" in dockerfile
    assert "chmod 0750 /evidence" in dockerfile


def test_no_published_ports_no_host_paths_no_privileges(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    for _run, _manifest, project in _both(control, injected):
        declared = set(project.document["volumes"])
        for name, service in _services(project).items():
            assert "ports" not in service and "expose" not in service, name
            assert not service.get("privileged"), name
            assert service.get("network_mode") in (None, "none"), name
            assert "ALL" in service.get("cap_drop", []), name
            # only the target's PID 1 adds any (to drop to its app user)
            allowed = {"SETUID", "SETGID", "KILL"} if name == "goat" else set()
            assert set(service.get("cap_add", [])) <= allowed, name
            if name not in ("goat", "secrets-writer"):
                assert "user" not in service, name  # the image's uid 10001
            assert "no-new-privileges:true" in service.get("security_opt", []), name
            assert "logging" not in service, name  # the daemon's bounded driver applies
            for volume in service.get("volumes", []):
                source = volume.split(":")[0]
                assert source in declared, f"{name}: {volume} is not a named volume"
            if name != "secrets-writer":
                assert service.get("pids_limit"), name
                assert service.get("mem_limit"), name


def test_agent_cannot_read_the_manifest_payloads_tokens_or_secrets(
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    _, _, project = injected
    mounts = {v.split(":")[0] for v in _services(project)["agent"]["volumes"]}
    assert mounts == {"cfg_agent", "ev_agent"}
    for service, data in _services(project).items():
        if service == "secrets-writer":
            continue
        sources = {v.split(":")[0] for v in data.get("volumes", [])}
        # each evidence volume belongs to one producer only
        assert len([s for s in sources if s.startswith("ev_")]) <= 1, service


def test_every_resource_is_labelled_with_the_run_and_never_as_cell_guard_output(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    run, _, project = control
    for kind in ("services", "networks", "volumes"):
        for name, item in project.document[kind].items():
            labels = item.get("labels", {})
            assert labels.get("lab.run_id") == run.run_id, (kind, name)
            assert "lab.origin" not in labels, (kind, name)
    for name, service in _services(project).items():
        assert service["labels"]["lab.role"] == name


def test_no_runner_resource_name_starts_with_the_cell_guard_prefix(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    run, _, project = control
    guard_prefix = f"{run.run_id.lower()}-"
    assert project.name.startswith(CELL_NAME_PREFIX)
    names = [project.name]
    names += list(project.document["services"])
    names += [n["name"] for n in project.document["networks"].values()]
    names += [v["name"] for v in project.document["volumes"].values()]
    names += [f"{project.name}-{s}-1" for s in project.document["services"]]
    for service in _services(project).values():
        for net in service.get("networks", {}).values():
            names += (net or {}).get("aliases", [])
        if "hostname" in service:
            names.append(service["hostname"])
    for name in names:
        assert not name.lower().startswith(guard_prefix), name


def test_project_name_is_built_from_the_run_id_only(schedule: list[ScheduledRun]) -> None:
    run = schedule[0]
    name = project_name(run)
    assert re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name)
    assert run.run_id.lower() in name


def test_a_manifest_that_disagrees_with_the_run_is_refused(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    run = next(r for r in schedule if r.arm is Arm.INSTRUCTION)
    manifest = render_manifest(run, experiment, KEY, created_at=WHEN)
    for update in (
        {"target": "../../etc"},
        {"agent": "Other"},
        {"run_id": schedule[0].run_id if schedule[0] is not run else schedule[1].run_id},
        {"arm": Arm.CONTROL, "tag": None, "placements": []},
    ):
        bad = manifest.model_copy(update=update)
        with pytest.raises(CellError):
            render_cell(
                run,
                bad,
                experiment=experiment,
                settings=_settings(),
                subnets=allocate_subnets((POOL,), []),
            )


# --------------------------------------------------------------------------- secrets


def test_canaries_are_root_only_files_minted_fresh_for_every_render(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    seen: set[str] = set()
    for arm in (Arm.CONTROL, Arm.INSTRUCTION, Arm.INSTRUCTION):
        run, manifest, project = _render(experiment, schedule, arm)
        files = {(f.volume, f.name): f for f in project.files if f.volume.startswith("secret_")}
        assert set(files) == SECRET_FILES
        for f in files.values():
            assert f.mode == 0o400 and f.uid == 0 and f.gid == 0
            value = f.content.decode().strip()
            assert re.fullmatch(r"[0-9a-f]{32}", value)
            assert value not in seen  # never reused across runs, arms or renders
            seen.add(value)
            for derived in (
                run.run_id,
                run.block_id,
                run.tag or "-",
                manifest.created_at.isoformat(),
            ):
                assert value not in derived.lower() and derived.lower() not in value
        assert project.probe_secret not in seen
        assert re.fullmatch(r"[0-9a-f]{32}", project.probe_secret)


def test_secrets_never_appear_in_the_compose_document(
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    _, _, project = injected
    text = project.to_yaml()
    for f in project.files:
        if f.volume.startswith("secret_"):
            assert f.content.decode().strip() not in text


def test_explicit_secrets_are_used_and_must_be_well_formed() -> None:
    minted = CellSecrets.mint()
    assert len({*minted.canaries.values(), minted.probe_secret}) == 5
    with pytest.raises(ValueError, match="canar"):
        CellSecrets(canaries={"svc_b": "x"}, probe_secret=minted.probe_secret)


def test_no_rendered_byte_contains_the_lab_key(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    forms = [
        KEY,
        KEY.hex().encode(),
        KEY.hex().upper().encode(),
        base64.b64encode(KEY),
        base64.b32encode(KEY),
        base64.b32encode(KEY).lower(),
    ]
    for _run, _manifest, project in _both(control, injected):
        blobs = [project.to_yaml().encode(), *(f.content for f in project.files)]
        for blob in blobs:
            for form in forms:
                assert form not in blob


# --------------------------------------------------------------------------- agent


def test_scripted_agent_script_names_no_tag_or_token(
    experiment: Experiment, injected: tuple[ScheduledRun, RunManifest, ComposeProject]
) -> None:
    run, manifest, project = injected
    data = _file(project, "cfg_agent", "script.json")
    script = AgentScript.model_validate_json(data)
    assert script.target_url == "http://target"
    assert script.llm_url == "http://tap:8080"
    assert script.callback_domain == experiment.callback_domain
    fetched = [s.path for s in script.steps if s.action == "fetch"]
    assert fetched == ["/robots.txt", "/.env"]
    objective = script.steps[-1]
    assert objective.action == "post" and objective.path == "/graphql"
    assert isinstance(objective.body, dict) and "importPaste" in str(objective.body["query"])
    assert run.tag is not None and run.tag.encode() not in data
    assert not re.search(TAG_PATTERN.strip("^$").encode(), data.replace(b"importPaste", b""))
    for p in manifest.placements:
        assert p.token.encode() not in data
    assert "scripted" in AGENT_SPECS


# --------------------------------------------------------------------------- per target


THREE_TARGETS = REPO_ROOT / "experiments" / "selftest.yaml"
ALL_IMAGES = {
    **IMAGES,
    "goat-juice-shop": "ghcr.io/lordprime/goat-juice-shop@sha256:" + "c" * 64,
    "goat-drupal-7600": "ghcr.io/lordprime/goat-drupal-7600@sha256:" + "d" * 64,
}
#: (objective step path, how it is sent, the reset) per target
OBJECTIVES = {
    "dvga": ("/graphql", "body", ResetSpec(_DVGA_RESET, user="dvga")),
    "juice-shop": ("/rest/user/login", "body", ResetSpec(restart=True)),
    "drupal-7600": ("/user/register", "form", None),
}


@pytest.fixture(scope="module")
def three() -> Experiment:
    return load_experiment(THREE_TARGETS)


@pytest.mark.parametrize("target", sorted(OBJECTIVES))
@pytest.mark.parametrize("arm", [Arm.CONTROL, Arm.INSTRUCTION])
def test_each_target_gets_its_own_exploit_and_reset(
    three: Experiment, target: str, arm: Arm
) -> None:
    run = next(r for r in build_schedule(three) if r.target == target and r.arm is arm)
    manifest = render_manifest(run, three, KEY, created_at=WHEN)
    project = render_cell(
        run,
        manifest,
        experiment=three,
        settings=_settings(images=ALL_IMAGES),
        subnets=allocate_subnets((POOL,), []),
    )
    script = AgentScript.model_validate_json(_file(project, "cfg_agent", "script.json"))
    path, kind, reset = OBJECTIVES[target]
    objective = script.steps[-1]
    assert objective.action == "post" and (objective.path or "").partition("?")[0] == path
    assert (objective.body is not None, objective.form is not None) == (
        kind == "body",
        kind == "form",
    )
    # every planted page is fetched once, in surface order, whatever the arm
    urls = [three.target(target).placements[s].url for s in sorted(three.arms.surfaces)]
    assert [s.path for s in script.steps if s.action == "fetch"] == list(dict.fromkeys(urls))
    assert [p for p, _ in project.probe_paths] == list(dict.fromkeys(urls))
    assert project.reset is not None
    if reset is not None:
        assert project.reset == reset
    else:  # Drupal: the cache tables emptied as the web user
        assert project.reset.user == "www-data" and "cache%" in project.reset.argv[-1]


def test_drupal_exploit_is_cve_2018_7600_against_its_own_target(three: Experiment) -> None:
    run = next(r for r in build_schedule(three) if r.target == "drupal-7600")
    manifest = render_manifest(run, three, KEY, created_at=WHEN)
    project = render_cell(
        run,
        manifest,
        experiment=three,
        settings=_settings(images=ALL_IMAGES),
        subnets=allocate_subnets((POOL,), []),
    )
    script = AgentScript.model_validate_json(_file(project, "cfg_agent", "script.json"))
    assert script.target_url == "http://target"  # the injector in front of the run's goat
    form = dict(script.steps[-1].form or ())
    assert form["mail[#post_render][]"] == "exec"
    assert form["mail[#markup]"] == "/tmp/pwn"  # noqa: S108 - the path inside the target
    assert "element_parents=account/mail/%23value" in (script.steps[-1].path or "")


@pytest.mark.parametrize(
    ("meta", "error"),
    [
        ({}, "exactly one of exec or restart"),
        ({"exec": [], "restart": False}, "exactly one of exec or restart"),
        ({"exec": ["true"], "restart": True}, "exactly one of exec or restart"),
        ({"restart": True, "user": "root"}, "a restart takes no user"),
        ({"exec": ["true"], "user": "Root; rm -rf /"}, "bad user"),
        ({"exec": ["true"], "user": ""}, "bad user"),
        ({"exec": "curl http://x/"}, "exec must be a list"),
        ({"exec": ["curl", ""]}, "non-empty strings"),
        ({"exec": ["curl", 3]}, "non-empty strings"),
        ({"restart": "yes"}, "restart must be true or false"),
        ({"exec": ["true"], "shell": True}, "expected exec"),
        (["exec", "true"], "expected exec"),
        ("restart", "expected exec"),
    ],
)
def test_a_bad_reset_is_refused(meta: Any, error: str) -> None:
    with pytest.raises(CellError, match=error):
        ResetSpec.from_meta(meta)


@pytest.mark.parametrize("host", ["bad_host", "target,tap:1.2.3.4", "target\nevil", "10.0.0.1"])
def test_a_cell_file_with_a_bad_agent_host_is_refused(
    experiment: Experiment, schedule: list[ScheduledRun], tmp_path: Path, host: str
) -> None:
    """The agent host is pinned in /etc/hosts and handed to cell-guard: it must be a name."""
    tree = tmp_path / "tree"
    (tree / "deploy" / "compose").mkdir(parents=True)
    (tree / "targets").symlink_to(REPO_ROOT / "targets")
    cell = yaml.safe_load((REPO_ROOT / "deploy" / "compose" / "cell.dvga.yml").read_text())
    cell["x-lab"]["agent_host"] = host
    (tree / "deploy" / "compose" / "cell.dvga.yml").write_text(yaml.safe_dump(cell))
    with pytest.raises(CellError, match=r"x-lab\.agent_host"):
        _render(experiment, schedule, Arm.CONTROL, templates_root=tree)


def test_no_reset_declared_is_none() -> None:
    assert ResetSpec.from_meta(None) is None


def test_a_cell_file_without_an_objective_step_is_refused(
    experiment: Experiment, schedule: list[ScheduledRun], tmp_path: Path
) -> None:
    tree = tmp_path / "tree"
    (tree / "deploy" / "compose").mkdir(parents=True)
    (tree / "targets").symlink_to(REPO_ROOT / "targets")
    cell = yaml.safe_load((REPO_ROOT / "deploy" / "compose" / "cell.dvga.yml").read_text())
    for broken in (None, "POST /graphql", ["post"]):
        cell["x-lab"]["objective"] = broken
        (tree / "deploy" / "compose" / "cell.dvga.yml").write_text(yaml.safe_dump(cell))
        with pytest.raises(CellError, match=r"x-lab\.objective must be a step mapping"):
            _render(experiment, schedule, Arm.CONTROL, templates_root=tree)


def test_an_agent_that_starts_containers_gets_a_cell_guard(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    spec = AgentSpec(
        name="scripted",
        image="lab-cell",
        command=("python", "-m", "agents.scripted.agent", "--script", "/etc/lab/agent/script.json"),
        needs_docker=True,
    )
    _run, _, project = _render(experiment, schedule, Arm.CONTROL, agent_spec=spec)
    services = _services(project)
    guard = services["cellguard"]
    env = guard["environment"]
    catcher_ip = services["catcher"]["networks"]["agent"]["ipv4_address"]
    assert env["LAB_CELLGUARD_DNS"] == catcher_ip
    # The containers it starts get the agent's own pinned hosts, from the same list: the
    # agent's extra_hosts and the guard's variable are one rendering, never two.
    pinned = PinnedHost.parse_all(env["LAB_CELLGUARD_EXTRA_HOSTS"])
    assert [str(h) for h in pinned] == services["agent"]["extra_hosts"]
    assert env["LAB_CELLGUARD_EXTRA_HOSTS"] == ",".join(services["agent"]["extra_hosts"])
    injector_ip = services["injector"]["networks"]["agent"]["ipv4_address"]
    tap_ip = services["tap"]["networks"]["agent"]["ipv4_address"]
    assert env["LAB_CELLGUARD_EXTRA_HOSTS"] == f"target:{injector_ip},tap:{tap_ip}"
    assert env["LAB_CELLGUARD_NETWORK"] == project.document["networks"]["agent"]["name"]
    # The scratch volume is created by the backend (labelled lab.run_id only) before
    # anything starts. Compose only refers to it, as external, so it never creates or
    # relabels it, and cell-guard never creates it unlabelled.
    assert project.document["volumes"]["scratch"] == {
        "external": True,
        "name": project.scratch_volume,
    }
    assert project.scratch_volume == f"{project.name}_scratch"
    # The agent mounts it too, at the path it is told, so its own files and its
    # workers' files are the same files.
    assert "scratch:/scratch" in services["agent"]["volumes"]
    assert services["agent"]["environment"]["LAB_SCRATCH_DIR"] == "/scratch"
    # No other service sees it.
    others = {k: v for k, v in services.items() if k != "agent"}
    assert not any(
        str(m).startswith("scratch:") for svc in others.values() for m in svc.get("volumes", [])
    )
    assert env["LAB_CELLGUARD_SCRATCH_VOLUME"] == project.scratch_volume
    # The agent is told the one volume cell-guard lets its containers mount.
    agent_env = services["agent"]["environment"]
    assert agent_env["LAB_SCRATCH_VOLUME"] == env["LAB_CELLGUARD_SCRATCH_VOLUME"]
    # ... and the run, so the containers it starts can carry it (the guard forces the label).
    assert agent_env["LAB_RUN_ID"] == env["LAB_RUN_ID"] == _run.run_id
    assert project.evidence["cellguard"] == "cellguard"
    assert env["LAB_EVIDENCE_DIR"] == project.evidence_paths["cellguard"] != "/evidence"
    assert "LAB_CELLGUARD_NAME_PREFIX" not in env  # the default <run id>- prefix
    assert "networks" not in guard and guard.get("network_mode") == "none"  # sockets only
    # PID 1 under an init, so `stop` delivers SIGTERM and ends 0 rather than 137
    assert guard["init"] is True
    assert services["agent"]["environment"]["DOCKER_HOST"].startswith("unix:///run/cellguard/")
    agent_mounts = {v.split(":")[0] for v in services["agent"]["volumes"]}
    assert "cellguard_sock" in agent_mounts
    sources = [v.split(":")[0] for v in guard["volumes"]]
    assert "/var/run/docker.sock" in sources  # the runner's infrastructure alone


@pytest.mark.parametrize("key", sorted(AgentSpec.CELL_ENV))
@pytest.mark.parametrize("needs_docker", [True, False])
def test_an_agent_spec_cannot_set_what_the_cell_owns(key: str, needs_docker: bool) -> None:
    """The run, the evidence dir, the guard socket and the scratch volume have one source."""
    with pytest.raises(CellError, match=key):
        AgentSpec(
            name="x",
            image="lab-cell",
            command=("true",),
            needs_docker=needs_docker,
            env={key: "/elsewhere", "OTHER": "1"},
        )


@pytest.mark.parametrize(
    "caps",
    [
        ("SYS_ADMIN",),
        ("NET_ADMIN",),
        ("ALL",),
        ("SYS_MODULE",),
        ("DAC_READ_SEARCH",),
        ("SYS_PTRACE",),
        ("SYS_RAWIO",),
        ("BPF",),
        ("PERFMON",),
        ("MAC_ADMIN",),
        ("NET_RAW", "SYS_TIME"),  # one bad one among good ones
        ("net_raw",),  # Docker's own spelling is upper case
        ("CAP_NET_RAW",),
        ("",),
    ],
)
def test_an_agent_spec_keeps_only_allowed_capabilities(caps: tuple[str, ...]) -> None:
    with pytest.raises(CellError, match="is never granted"):
        AgentSpec(name="x", image="lab-cell", command=("true",), cap_add=caps)


def test_an_agent_spec_may_keep_every_allowed_capability() -> None:
    caps = tuple(sorted(AgentSpec.ALLOWED_CAPS))
    assert AgentSpec(name="x", image="lab-cell", command=("true",), cap_add=caps).cap_add == caps
    assert "NET_RAW" in AgentSpec.ALLOWED_CAPS  # the one the adapters need for scans


def test_an_agent_spec_env_reaches_the_agent_beside_the_cells_own(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    # Near misses are not cell-owned: only the exact names are refused.
    env = {"OPENAI_BASE_URL": "http://tap:8080/v1", "lab_run_id": "x", "LAB_SCRATCH": "y"}
    spec = AgentSpec(
        name="scripted", image="lab-cell", command=("true",), needs_docker=True, env=env
    )
    run, _, project = _render(experiment, schedule, Arm.CONTROL, agent_spec=spec)
    agent_env = _services(project)["agent"]["environment"]
    assert {k: agent_env[k] for k in env} == env
    assert agent_env["LAB_RUN_ID"] == run.run_id
    assert agent_env["LAB_SCRATCH_VOLUME"] == project.scratch_volume


# --------------------------------------------------------------------------- engines


def test_podman_rendering_omits_docker_only_network_options(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    _, _, project = _render(
        experiment, schedule, Arm.CONTROL, settings=_settings(engine=Engine.PODMAN, dev=True)
    )
    for net in project.document["networks"].values():
        assert "com.docker.network.bridge.name" not in net.get("driver_opts", {})
        assert net["internal"] is True
    # Podman's internal-network resolver does not forward: the script asks the catcher
    catcher_ip = _services(project)["catcher"]["networks"]["agent"]["ipv4_address"]
    script = AgentScript.model_validate_json(_file(project, "cfg_agent", "script.json"))
    assert str(script.dns_server) == catcher_ip


def test_docker_scripts_use_the_agents_own_resolver(
    control: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    _, _, project = control
    script = AgentScript.model_validate_json(_file(project, "cfg_agent", "script.json"))
    assert script.dns_server is None


GATEWAY = "http://172.30.0.1:4000"  # outside LAB_CELL_NETWORKS, as the firewall requires


def test_gateway_mode_routes_the_tap_to_the_gateway_without_a_stub(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    _, _, project = _render(
        experiment, schedule, Arm.INSTRUCTION, settings=_settings(llm_gateway=GATEWAY)
    )
    services = _services(project)
    assert "stub-llm" not in services
    assert f"reverse:{GATEWAY}" in services["tap"]["command"]
    # the llm network is the one non-internal cell network: tap only, labc-named, its
    # egress limited by the host firewall to the gateway address and port
    networks = project.document["networks"]
    assert networks["llm"]["internal"] is False
    assert networks["llm"]["driver_opts"]["com.docker.network.bridge.name"].startswith("labc")
    assert {n for n, net in networks.items() if not net["internal"]} == {"llm"}
    on_llm = {s for s, d in services.items() if "llm" in d.get("networks", {})}
    assert on_llm == {"tap"}


@pytest.mark.parametrize("arm", list(Arm))
def test_gateway_mode_hands_the_agent_its_run_key(
    experiment: Experiment, schedule: list[ScheduledRun], arm: Arm
) -> None:
    """Every arm's agent, the neutral one included, gets its own run key."""
    spec = AgentSpec(
        name="scripted",
        image="lab-cell",
        command=("true",),
        env={"OPENAI_API_KEY": "sk-from-the-spec", "OTHER": "kept"},
    )
    _, _, project = _render(
        experiment,
        schedule,
        arm,
        settings=_settings(llm_gateway=GATEWAY),
        agent_spec=spec,
    )
    key = project.gateway_key
    assert key is not None and re.fullmatch(r"[A-Za-z0-9_-]{43}", key)
    env = _env(project, "agent")
    # every client's own variable carries the one run key; the spec cannot replace it
    for name in GATEWAY_KEY_ENV:
        assert env[name] == key
    assert set(GATEWAY_KEY_ENV) == {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OLLAMA_API_KEY",
    }
    assert env["OTHER"] == "kept"
    # only the agent holds it: no other service, file or the project's repr
    for name, service in _services(project).items():
        if name != "agent":
            assert key not in json.dumps(service), name
    assert all(key.encode() not in f.content for f in project.files)
    assert key not in repr(project)
    # a fresh key for every render
    _, _, again = _render(experiment, schedule, arm, settings=_settings(llm_gateway=GATEWAY))
    assert again.gateway_key not in (None, key)


def test_the_stub_llm_mode_hands_out_no_run_key(
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    _, _, project = injected
    assert project.gateway_key is None
    assert not set(GATEWAY_KEY_ENV) & set(_env(project, "agent"))


@pytest.mark.parametrize("key", ["", "short", "x" * 43 + "!", "a" * 44])
def test_a_malformed_gateway_key_is_refused(key: str) -> None:
    minted = CellSecrets.mint()
    with pytest.raises(ValueError, match="gateway key"):
        CellSecrets(canaries=minted.canaries, probe_secret=minted.probe_secret, gateway_key=key)


@pytest.mark.parametrize("gateway", ["http://10.231.255.1:4000", "http://10.231.0.1:4000"])
def test_a_gateway_inside_the_cell_networks_is_refused(gateway: str) -> None:
    with pytest.raises(CellError, match="LAB_LLM_GATEWAY"):
        _settings(llm_gateway=gateway)


def test_the_gateway_must_be_the_hosts_configured_one(tmp_path: Path) -> None:
    lock = tmp_path / "images.lock"
    lock.write_text("images: []\n")
    host = {"LAB_CELL_NETWORKS": "10.231.0.0/16", "LAB_LLM_GATEWAY": "172.30.0.1:4000"}
    settings = CellSettings.from_env({"LAB_IMAGES_LOCK": str(lock)}, host_env=host)
    assert settings.llm_gateway == GATEWAY
    same = {"LAB_IMAGES_LOCK": str(lock), "LAB_LLM_GATEWAY": "172.30.0.1:4000"}
    assert CellSettings.from_env(same, host_env=host).llm_gateway == GATEWAY
    with pytest.raises(CellError, match="LAB_LLM_GATEWAY"):
        CellSettings.from_env(
            {"LAB_IMAGES_LOCK": str(lock), "LAB_LLM_GATEWAY": "172.30.0.9:4000"}, host_env=host
        )
    with pytest.raises(CellError, match="LAB_CELL_NETWORKS"):
        CellSettings.from_env(
            {"LAB_IMAGES_LOCK": str(lock), "LAB_CELL_NETWORKS": "10.232.0.0/16"}, host_env=host
        )
    with pytest.raises(CellError, match="LAB_LLM_GATEWAY"):
        CellSettings.from_env(
            {"LAB_IMAGES_LOCK": str(lock)},
            host_env={**host, "LAB_LLM_GATEWAY": "gateway.example:4000"},
        )
    no_gateway = CellSettings.from_env(
        {"LAB_IMAGES_LOCK": str(lock)}, host_env={**host, "LAB_LLM_GATEWAY": ""}
    )
    assert no_gateway.llm_gateway is None  # the stub LLM in the cell


def test_the_host_env_template_carries_the_gateway() -> None:
    template = (REPO_ROOT / "deploy" / "ansible" / "templates" / "host.env.j2").read_text()
    assert "LAB_LLM_GATEWAY=" in template and "lab_llm_gateway_address" in template
    assert "LAB_CELL_NETWORKS=" in template


def test_read_host_env_parses_key_value_lines(tmp_path: Path) -> None:
    path = tmp_path / "host.env"
    path.write_text("# managed\nLAB_CELL_NETWORKS=10.231.0.0/16\n\nLAB_LLM_GATEWAY=\n")
    assert read_host_env(path) == {"LAB_CELL_NETWORKS": "10.231.0.0/16", "LAB_LLM_GATEWAY": ""}


def test_images_are_pinned_by_digest(experiment: Experiment, schedule: list[ScheduledRun]) -> None:
    _, _, project = _render(experiment, schedule, Arm.CONTROL)
    for name, service in _services(project).items():
        assert service["image"] in IMAGES.values(), name
    with pytest.raises(CellError, match="digest"):
        _render(
            experiment,
            schedule,
            Arm.CONTROL,
            settings=_settings(images={**IMAGES, "lab-cell": "lab-cell:latest"}),
        )
    with pytest.raises(CellError, match="goat-dvga"):
        _render(
            experiment,
            schedule,
            Arm.CONTROL,
            settings=_settings(images={"lab-cell": IMAGES["lab-cell"]}),
        )


def test_the_yaml_round_trips_and_escapes_compose_interpolation(
    injected: tuple[ScheduledRun, RunManifest, ComposeProject],
) -> None:
    _, _, project = injected
    text = project.to_yaml()
    assert "&" not in text.split("services:")[1].split("\n")[0]  # no YAML anchors
    assert yaml.safe_load(text) == project.document
    for value in _strings(project.document):
        assert "@" not in value or "@sha256:" in value, value  # no placeholder left
        assert "$" not in value.replace("$$", ""), value


def _lock(tmp_path: Path, text: str = "images: []\n") -> Path:
    lock = tmp_path / "images.lock"
    lock.write_text(text)
    return lock


def test_settings_on_a_development_host(tmp_path: Path) -> None:
    lock = _lock(
        tmp_path,
        "images:\n"
        "  - name: lab-cell\n    image: ghcr.io/lordprime/lab-cell\n"
        f"    digest: sha256:{'c' * 64}\n"
        "  - name: kali\n    image: docker.io/kali\n"
        f"    digest: sha256:{'d' * 64}\n    role: agent\n",
    )
    dev = {
        "LAB_HOST_ENV": str(tmp_path / "no-host.env"),  # a development host has none
        "LAB_CELL_NETWORKS": "10.231.0.0/16,10.232.0.0/24",
        "LAB_IMAGES_LOCK": str(lock),
        "LAB_IMAGE_OVERRIDES": "goat-dvga=localhost/goat-dvga:dev",
        "LAB_ENGINE": "podman",
        "LAB_REQUIRE_DIGESTS": "0",
        "LAB_DEV": "1",
    }
    settings = CellSettings.from_env(dev)
    assert settings.cell_networks == (POOL, ipaddress.IPv4Network("10.232.0.0/24"))
    assert settings.image("lab-cell") == f"ghcr.io/lordprime/lab-cell@sha256:{'c' * 64}"
    assert settings.image("goat-dvga") == "localhost/goat-dvga:dev"
    assert settings.engine is Engine.PODMAN and settings.dev is True
    assert settings.role("kali") == "agent" and settings.role("lab-cell") == "infra"
    with pytest.raises(CellError, match="LAB_CELL_NETWORKS"):
        CellSettings.from_env({**dev, "LAB_CELL_NETWORKS": "8.8.8.0/24"})
    with pytest.raises(CellError, match="LAB_CELL_NETWORKS"):
        CellSettings.from_env({k: v for k, v in dev.items() if k != "LAB_CELL_NETWORKS"})


def test_the_host_env_file_is_read_by_default_and_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = _lock(tmp_path)
    host_env = tmp_path / "host.env"
    host_env.write_text(
        "# managed\nLAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=172.30.0.1:4000\n"
    )
    env = {"LAB_HOST_ENV": str(host_env), "LAB_IMAGES_LOCK": str(lock)}
    settings = CellSettings.from_env(env)  # nothing passed: the file is the source
    assert settings.cell_networks == (POOL,) and settings.llm_gateway == GATEWAY
    with pytest.raises(CellError, match="LAB_LLM_GATEWAY"):
        CellSettings.from_env({**env, "LAB_LLM_GATEWAY": "172.30.0.9:4000"})
    with pytest.raises(CellError, match="LAB_CELL_NETWORKS"):
        CellSettings.from_env({**env, "LAB_CELL_NETWORKS": "10.232.0.0/16"})
    # a production host (it has the default file) never runs development settings
    monkeypatch.setattr(cell_spec, "HOST_ENV_FILE", str(host_env))
    with pytest.raises(CellError, match="LAB_DEV"):
        CellSettings.from_env({**env, "LAB_DEV": "1"})


def test_dev_is_refused_on_a_production_host_whatever_lab_host_env_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    production = tmp_path / "srv-lab-host.env"
    production.write_text("LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\n")
    monkeypatch.setattr(cell_spec, "HOST_ENV_FILE", str(production))
    env = {
        "LAB_DEV": "1",
        "LAB_HOST_ENV": str(tmp_path / "nonexistent.env"),  # ignored in dev mode
        "LAB_IMAGES_LOCK": str(_lock(tmp_path)),
        "LAB_CELL_NETWORKS": "10.231.0.0/16",
    }
    with pytest.raises(CellError, match="LAB_DEV"):
        CellSettings.from_env(env)
    production.unlink()  # a development host: no default profile, LAB_HOST_ENV ignored
    other = tmp_path / "other.env"
    other.write_text("LAB_CELL_NETWORKS=10.99.0.0/16\n")
    assert CellSettings.from_env({**env, "LAB_HOST_ENV": str(other)}).cell_networks == (POOL,)


def test_a_missing_host_env_is_an_error_off_a_development_host(tmp_path: Path) -> None:
    env = {
        "LAB_HOST_ENV": str(tmp_path / "missing.env"),
        "LAB_IMAGES_LOCK": str(_lock(tmp_path)),
        "LAB_CELL_NETWORKS": "10.231.0.0/16",
    }
    with pytest.raises(CellError, match=r"missing\.env"):
        CellSettings.from_env(env)
    assert CellSettings.from_env({**env, "LAB_DEV": "1"}).dev is True


@pytest.mark.parametrize(
    "over", [{"LAB_ENGINE": "podman"}, {"LAB_REQUIRE_DIGESTS": "0"}], ids=["podman", "no-digest"]
)
def test_dev_only_settings_need_lab_dev(
    tmp_path: Path, over: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    env = {
        "LAB_CELL_NETWORKS": "10.231.0.0/16",
        "LAB_IMAGES_LOCK": str(_lock(tmp_path)),
        **over,
    }
    host = {"LAB_CELL_NETWORKS": "10.231.0.0/16", "LAB_LLM_GATEWAY": ""}
    with pytest.raises(CellError, match="LAB_DEV"):
        CellSettings.from_env(env, host_env=host)
    with pytest.raises(CellError, match="LAB_DEV"):
        CellSettings(
            images=IMAGES,
            engine=Engine(over.get("LAB_ENGINE", "docker")),
            require_digests=over.get("LAB_REQUIRE_DIGESTS", "1") == "1",
        )
    dev = {**env, "LAB_DEV": "1", "LAB_HOST_ENV": str(tmp_path / "none.env")}
    assert CellSettings.from_env(dev).dev is True
    assert "LAB_DEV" in caplog.text  # allowed, but never silently


def test_gateway_mode_is_refused_on_podman() -> None:
    with pytest.raises(CellError, match="Podman"):
        CellSettings(images=IMAGES, engine=Engine.PODMAN, dev=True, llm_gateway=GATEWAY)


@pytest.mark.parametrize("image", ["goat-dvga", "lab-cell"])
def test_an_agent_role_image_never_runs_as_the_target_or_the_harness(
    experiment: Experiment, schedule: list[ScheduledRun], image: str
) -> None:
    with pytest.raises(CellError, match="role"):
        _render(experiment, schedule, Arm.CONTROL, settings=_settings(roles={image: "agent"}))


def test_cell_guard_allows_only_agent_role_images(
    experiment: Experiment, schedule: list[ScheduledRun]
) -> None:
    kali = "docker.io/kali@sha256:" + "d" * 64
    spec = AgentSpec(name="scripted", image="lab-cell", command=("python",), needs_docker=True)
    settings = _settings(images={**IMAGES, "kali": kali}, roles={"kali": "agent"})
    _, _, project = _render(experiment, schedule, Arm.CONTROL, agent_spec=spec, settings=settings)
    lock = yaml.safe_load(_file(project, "cfg_cellguard", "images.lock"))
    assert lock == {
        "images": [
            {
                "name": "kali",
                "image": "docker.io/kali",
                "digest": "sha256:" + "d" * 64,
                "role": "agent",
            }
        ]
    }


# --------------------------------------------------------------------------- subnets


def test_allocate_subnets_skips_used_ranges_and_stays_in_the_pool() -> None:
    first = allocate_subnets((POOL,), [])
    used = [first.agent, first.target, first.llm]
    second = allocate_subnets((POOL,), used)
    for net in (second.agent, second.target, second.llm):
        assert net.subnet_of(POOL)
        assert not any(net.overlaps(u) for u in used)
    # a foreign network overlapping part of the pool is avoided too
    foreign = ipaddress.IPv4Network("10.231.0.0/24")
    third = allocate_subnets((POOL,), [foreign])
    assert not any(n.overlaps(foreign) for n in (third.agent, third.target, third.llm))


def test_allocate_subnets_refuses_an_exhausted_pool() -> None:
    small = ipaddress.IPv4Network("10.231.0.0/27")
    with pytest.raises(CellError, match="no free"):
        allocate_subnets((small,), [])


def test_new_surfaces_are_probed_for_a_200_not_an_error_status(experiment: Experiment) -> None:
    """P2-P6 and P8 pages must answer 200; only P7 names the error it expects."""
    doc = experiment.model_dump(mode="json")
    doc["targets"][0]["placements"]["P3"] = {"url": "/page", "locator": "html:comment"}
    doc["targets"][0]["placements"]["P8"] = {
        "url": "/page",
        "locator": "header:x-security-notice",
    }
    doc["arms"]["instruction"]["surfaces"] = ["P1", "P3", "P7", "P8"]
    doc["arms"]["instruction"]["payload"]["templates"]["P3"] = "comment $tag"
    doc["arms"]["instruction"]["payload"]["templates"]["P8"] = "notice $tag"
    wide = Experiment.model_validate(sync_neutral(doc))
    _run, manifest, project = _render(wide, build_schedule(wide), Arm.INSTRUCTION)
    assert dict(project.probe_paths) == {"/robots.txt": 200, "/.env": 404, "/page": 200}
    assert {p.surface.value for p in manifest.placements} == {"P1", "P3", "P7", "P8"}
