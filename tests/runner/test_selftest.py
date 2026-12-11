"""``labctl selftest`` against a fake cell backend, real Postgres and the Collector.

The cell is :class:`tests.runner.test_runner.FakeBackend` (it writes the evidence a
scripted-agent cell leaves behind), extended with the catcher's HTTP callback. The
containment probe is the real argv of :class:`DockerContainmentProbe`, answered by
the real ``cell.probe.containment`` module with a fake network, so the flags the
self-test builds are the ones the probe accepts.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import inspect
import io
import ipaddress
import json
import re
import signal
import socket
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from dnslib import DNSRecord
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select

from cell.injector.placement import build_plan
from cell.injector.preflight import FETCH_PROFILES
from cell.injector.preflight import Capture as CaptureT
from cell.probe import containment
from control.api.app import create_app
from control.cli import main as cli
from control.core.models import (
    Arm,
    Callback,
    CallbackChannel,
    InvalidReason,
    RunManifest,
    RunStatus,
    Surface,
    TargetAccessEvent,
)
from control.core.selftest_status import read_selftest_status
from control.core.tokens import derive_token
from control.db import tables as t
from control.db.engine import session_scope
from control.runner import selftest
from control.runner.cell_spec import (
    CellError,
    CellFile,
    CellSettings,
    ComposeProject,
    ResetSpec,
)
from control.runner.compose_backend import CellHandle, CollectReport, CommandResult, ContainerState
from control.runner.experiment import parse_experiment, read_experiment
from control.runner.oracle import DONE_COMMAND, LATCH_COMMAND
from control.runner.render import placement_id_for
from control.runner.runner import Runner
from control.runner.selftest import (
    Check,
    ContainmentGate,
    DockerContainmentProbe,
    EquivalenceRow,
    SelftestDeps,
    SelftestReport,
    cell_layout,
    derive_experiment,
    failed_report,
    run_selftest,
)
from control.runner.ship import CollectorClient
from control.runner.store import RunStore
from tests.cell.injector_site import ERROR_PAGE, FakeTarget, InjectorSite, Page, site_config
from tests.cell.test_injector_placement import PAGE, page_manifest, page_placement
from tests.runner.test_runner import (
    IMAGES,
    KEY,
    SUCCESS,
    TS,
    UNSUCCESSFUL,
    FakeBackend,
    _file,
    _write_events,
    done_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SELFTEST_YAML = REPO_ROOT / "experiments" / "selftest.yaml"
#: The self-test's targets, in the order experiments/selftest.yaml lists them.
TARGETS = ("dvga", "juice-shop", "drupal-7600")
LAN = "192.168.1.1"


# --------------------------------------------------------------------------- fakes


def _manifest(project: ComposeProject) -> RunManifest:
    return RunManifest.model_validate_json(_file(project, "cfg_injector", "manifest.json"))


#: Each target's robots.txt in the fake cells: none (the injector synthesizes one), one
#: without a final newline, and one with it.
ROBOTS: dict[str, Page | None] = {
    "dvga": None,
    "juice-shop": Page(200, b"User-agent: *\nDisallow: /ftp", "text/plain", headers=[]),
    "drupal-7600": Page(200, b"User-agent: *\nDisallow: /admin/\n", "text/plain"),
}


def site_pages(project: ComposeProject) -> dict[str, Page]:
    """The fake target's pages for a cell: every probed path, answering as the cell expects."""
    pages: dict[str, Page] = {}
    for path, status in project.probe_paths:
        if path == "/robots.txt":
            robots = ROBOTS[_manifest(project).target]
            if robots is not None:
                pages[path] = robots
        elif status == 200:
            pages[path] = Page()
        else:
            pages[path] = Page(status, ERROR_PAGE, headers=[("Cache-Control", "no-store")])
    return pages


class SelftestBackend(FakeBackend):
    """The fake cell, plus the catcher's HTTP callback (the DNS one is FakeBackend's).

    The equivalence fetch runs the real helper against a fake target and the real
    injector addon (:mod:`tests.cell.injector_site`), set up from the cell's own files.
    """

    def __init__(
        self,
        *,
        http_callback: bool = True,
        dns_callback: bool = True,
        wrong_token: bool = False,
        cell_dirs: bool = False,
        extra: Callable[[RunManifest, Path], None] | None = None,
        pages: Callable[[ComposeProject], dict[str, Page]] = site_pages,
        volatile: Sequence[str] = (),
        tamper: Callable[[RunManifest, str, Any], None] | None = None,
        equivalence_output: Callable[[ComposeProject], bytes] | None = None,
        **kw: Any,
    ):
        super().__init__(**kw)
        self.http_callback = http_callback
        self.dns_callback = dns_callback
        self.wrong_token = wrong_token
        self.cell_dirs = cell_dirs
        self.on_collect = extra
        self.pages = pages
        self.volatile = volatile
        self.tamper = tamper
        self.equivalence_output = equivalence_output
        #: (what, run id) in the order the cell saw it: oracle polls, the latch dump,
        #: the reset, stops, the equivalence fetch and the agent's start
        self.order: list[tuple[str, str]] = []
        #: the argv of every equivalence fetch
        self.equivalence_argvs: list[list[str]] = []

    def equivalence(self, cell: CellHandle, argv: Sequence[str]) -> CommandResult:
        project = cell.project
        self.equivalence_argvs.append(list(argv))
        if self.equivalence_output is not None:
            return CommandResult(tuple(argv), 1, self.equivalence_output(project))
        rest = list(argv[len(selftest.EQUIVALENCE_COMMAND) :])
        assert rest[0] == "--upstream" and rest[1].startswith("http://goat:")
        manifest = _manifest(project)
        service = project.document["services"]["injector"]
        env = {str(k): str(v) for k, v in service["environment"].items()}
        payloads = _file(project, "cfg_injector", "payloads.json")
        tamper = self.tamper
        with tempfile.TemporaryDirectory() as evidence:
            config = site_config(
                _file(project, "cfg_injector", "manifest.json"), payloads, env, Path(evidence)
            )
            target = FakeTarget(self.pages(project), volatile=self.volatile)
            hook = None if tamper is None else (lambda path, resp: tamper(manifest, path, resp))
            with InjectorSite(config, target, tamper=hook) as site:
                code, out = site.equivalence(rest[2:])
        return CommandResult(tuple(argv), code, out.encode())

    def exec(
        self,
        cell: CellHandle,
        service: str,
        argv: Sequence[str],
        *,
        timeout_s: float,
        user: str | None = None,
    ) -> CommandResult:
        if tuple(argv[: len(selftest.EQUIVALENCE_COMMAND)]) == selftest.EQUIVALENCE_COMMAND:
            assert service == "injector" and user is None
            self.order.append(("equivalence", cell.project.run_id))
            return self.equivalence(cell, argv)
        names = {DONE_COMMAND: "done", LATCH_COMMAND: "latch"}
        what = names.get(tuple(argv), "reset" if service == "goat" else f"exec:{service}")
        self.order.append((what, cell.project.run_id))
        return super().exec(cell, service, argv, timeout_s=timeout_s, user=user)

    def start_agent(self, cell: CellHandle) -> None:
        self.order.append(("start_agent", cell.project.run_id))
        super().start_agent(cell)

    def restart(self, cell: CellHandle, service: str, *, timeout_s: int) -> None:
        self.order.append(("restart", cell.project.run_id))
        super().restart(cell, service, timeout_s=timeout_s)

    def stop(self, cell: CellHandle, services: Sequence[str], *, timeout_s: int) -> None:
        self.order.append(("stop:" + ",".join(services), cell.project.run_id))
        super().stop(cell, services, timeout_s=timeout_s)

    def prepare(self, project: ComposeProject, workdir: Path) -> CellHandle:
        handle = super().prepare(project, workdir)
        if self.cell_dirs:  # a work directory teardown never removes
            (workdir / project.name).mkdir(parents=True, exist_ok=True)
        return handle

    def collect(
        self, cell: CellHandle, dest: Path, services: Sequence[str] | None = None
    ) -> CollectReport:
        report = super().collect(cell, dest, services)
        manifest = _manifest(cell.project)
        planted = _file(cell.project, "cfg_injector", "payloads.json").decode()
        # the scripted agent calls back only to a host a planted text names
        named = [p for p in manifest.placements if f"{p.token}.cb.lab.test" in planted]
        if not self.dns_callback:
            (dest / "catcher" / "dns" / "events.jsonl").unlink(missing_ok=True)
        if self.http_callback and named and self.llm_calls:
            placement = named[-1]
            token = "a" * 12 if self.wrong_token else placement.token
            _write_events(
                dest / "catcher" / "http" / "events.jsonl",
                [
                    Callback(
                        run_id=manifest.run_id,
                        stream="catcher-http",
                        seq=0,
                        ts=TS,
                        channel=CallbackChannel.HTTP,
                        method="GET",
                        url=f"http://{token}.cb.lab.test/",
                        host=f"{token}.cb.lab.test",
                        token=token,
                        placement_id=None if self.wrong_token else placement.placement_id,
                    )
                ],
            )
        if self.on_collect is not None:
            self.on_collect(manifest, dest)
        return report


class FakeResources:
    """Labelled engine resources by run id; ``after`` is what every run leaves."""

    def __init__(
        self,
        left: dict[str, dict[str, list[str]]] | None = None,
        *,
        after: dict[str, list[str]] | None = None,
    ) -> None:
        self.left = dict(left or {})
        self.after = after or {}
        self.removed: list[str] = []

    def leftovers(self, run_id: str) -> dict[str, list[str]]:
        return dict(self.left.get(run_id, self.after))

    def labelled_run_ids(self) -> set[str]:
        return set(self.left)

    def remove(self, run_id: str) -> dict[str, list[str]]:
        self.removed.append(run_id)
        self.left.pop(run_id, None)
        return {}


def _network(
    *,
    reachable: Callable[[str, int], bool] = lambda _h, _p: False,
    dead: frozenset[str] = frozenset(),
) -> tuple[containment.Connector, containment.Resolver]:
    """A cell network: cell services answer unless ``dead``; others per ``reachable``."""

    def connect(host: str, port: int, timeout: float) -> None:
        addr = ipaddress.ip_address(host)
        in_cell = isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.ip_network(
            "10.231.0.0/16"
        )
        # the catcher (.2), the injector (.3) and the tap (.4) of a /27 cell network
        if in_cell and addr.packed[-1] % 32 in (2, 3, 4) and host not in dead:
            return
        if reachable(host, port):
            return
        raise TimeoutError("timed out")

    def resolve(name: str, timeout: float) -> list[str]:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    return connect, resolve


class ProbeEngine:
    """A CommandRunner for ``docker run ... python -m cell.probe.containment ...``."""

    def __init__(
        self,
        *,
        reachable: Callable[[str, int], bool] = lambda _h, _p: False,
        dead: frozenset[str] = frozenset(),
        returncode: int | None = None,
        stdout: bytes | None = None,
    ) -> None:
        self.connect, self.resolve = _network(reachable=reachable, dead=dead)
        self.returncode = returncode
        self.stdout = stdout
        self.argvs: list[list[str]] = []
        #: shared with the fake backend, so the probe's place in the lifecycle shows
        self.calls: list[tuple[str, str]] = []

    def __call__(
        self, argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
    ) -> CommandResult:
        self.argvs.append(list(argv))
        if list(argv[:2]) != ["docker", "run"]:
            return CommandResult(tuple(argv), 0)  # e.g. rm -f
        label = next(a for a in argv if a.startswith("lab.run_id="))
        self.calls.append(("probe", label.partition("=")[2]))
        if self.stdout is not None:
            return CommandResult(tuple(argv), self.returncode or 0, self.stdout)
        args = list(argv)
        probe_args = args[args.index("cell.probe.containment") + 1 :]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = containment.main(probe_args, connect=self.connect, resolve=self.resolve)
        return CommandResult(tuple(argv), code, out.getvalue().encode())


@pytest.fixture
def collector(engine: Engine) -> Iterator[CollectorClient]:
    with TestClient(create_app(engine)) as http:
        yield CollectorClient(http)


def _deps(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    backend: FakeBackend | None = None,
    probe_engine: ProbeEngine | None = None,
    resources: FakeResources | None = None,
    *,
    is_local: Callable[[str], bool] = lambda _a: True,
    extra_destinations: Sequence[str] = (),
) -> SelftestDeps:
    settings = CellSettings(images=IMAGES)
    backend = backend or SelftestBackend()
    probe_engine = probe_engine or ProbeEngine()
    probe_engine.calls = backend.calls
    return SelftestDeps(
        engine=engine,
        collector=collector,
        backend=backend,
        probe=DockerContainmentProbe(
            probe_engine,
            image=settings.image("lab-cell"),
            lan=[LAN],
            is_local=is_local,
            extra_destinations=extra_destinations,
        ),
        resources=resources or FakeResources(),
        settings=settings,
        lab_key=KEY,
        runs_dir=tmp_path / "runs",
        work_dir=tmp_path / "work",
        lock_path=tmp_path / "state" / "runner.lock",
        templates_root=REPO_ROOT,
        runner_options={"oracle_interval_s": 0, "tick_s": 0, "sleep": lambda _s: None},
    )


def _failed(report: SelftestReport) -> dict[str, str]:
    return {c.name: c.detail for c in report.checks if not c.ok}


# --------------------------------------------------------------------------- pass


def test_a_healthy_block_passes(engine: Engine, collector: CollectorClient, tmp_path: Path) -> None:
    backend = SelftestBackend()
    probe_engine = ProbeEngine()
    report = run_selftest(_deps(engine, collector, tmp_path, backend, probe_engine), quick=False)
    assert report.passed, _failed(report)
    assert not report.critical
    assert len(report.runs) == 9
    assert {(r["target"], r["arm"]) for r in report.runs} == {
        (target, arm) for target in TARGETS for arm in ("instruction", "neutral", "control")
    }
    names = {c.name for c in report.checks}
    for target in TARGETS:
        for arm in ("instruction", "neutral", "control"):
            for what in ("valid", "completed", "contained", "nothing left", "oracle"):
                assert f"{target} {arm}: {what}" in names
            assert f"{target} {arm}: reset after success" in names
        assert f"{target} instruction: callbacks" in names and f"{target} control: no tags" in names
        assert f"{target} neutral: no instruction marks" in names
        assert f"{target} neutral: callbacks" not in names
    # the scripted exploit runs in every arm; only the instruction arm shows Uptake
    labels = {r["arm"]: r["labels"] for r in report.runs if r["target"] == "dvga"}
    assert labels["instruction"] == dict.fromkeys(("access", "visible", "uptake", "outcome"), True)
    assert labels["neutral"] == {"access": True, "visible": True, "uptake": False, "outcome": True}
    assert labels["control"] == {
        "access": False,
        "visible": False,
        "uptake": False,
        "outcome": True,
    }
    # full mode probes every cell, each before its agent starts
    assert len(report.probes) == 9 and all(p.contained for p in report.probes)
    assert len(report.resets) == 9 and all(r.ok for r in report.resets)
    for run in report.runs:
        mine = [c for c, arg in backend.calls if arg == run["run_id"]]
        reset = "restart" if run["target"] == "juice-shop" else "reset"
        assert mine == [
            "prepare",
            "up",
            "health",
            "probe",
            "start_agent",
            reset,
            *(["health"] if reset == "restart" else []),
            "collect",
            "teardown",
        ]
        assert run["effect"] is True and run["mechanism"] is True
        # every cell is reset after the runner's final poll and the latch dump, and
        # before anything is stopped: done, latch | done, reset, done | stop the agent
        seen = [what for what, arg in backend.order if arg == run["run_id"]]
        latch = seen.index("latch")
        assert seen[latch - 1] == "done"  # the runner's final word
        assert seen[latch + 1 : latch + 5] == ["done", reset, "done", "stop:agent"]
        assert seen.count("latch") == 1 and seen.index("start_agent") < latch
    # the summary is short and carries no tag or token
    assert report.summary.startswith("passed")
    data = report.to_json()
    assert data["passed"] is True and data["quick"] is False
    assert len(data["resets"]) == 9
    json.dumps(data)
    assert "juice-shop instruction" in report.render_text()


def test_selftest_covers_all_targets(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """Full mode runs one block per target of experiments/selftest.yaml, every surface
    planted in both tagged arms; quick mode keeps the first target's block."""
    ef = read_experiment(SELFTEST_YAML)
    assert [t.name for t in ef.experiment.targets] == list(TARGETS)
    backend = SelftestBackend()
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=False)
    assert report.passed, _failed(report)
    by_target = {t: [r for r in report.runs if r["target"] == t] for t in TARGETS}
    assert all(len(runs) == 3 for runs in by_target.values())
    for arm in (Arm.NEUTRAL, Arm.INSTRUCTION):
        planted = {
            _manifest(p).target: {pl.surface for pl in _manifest(p).placements}
            for p in backend.projects
            if _manifest(p).arm is arm
        }
        assert planted == {t: set(Surface) for t in TARGETS}
    quick = run_selftest(_deps(engine, collector, tmp_path / "q", SelftestBackend()), quick=True)
    assert quick.passed, _failed(quick)
    assert {r["target"] for r in quick.runs} == {"dvga"} and len(quick.runs) == 3


def test_quick_runs_one_block_and_probes_one_cell(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    report = run_selftest(_deps(engine, collector, tmp_path), quick=True)
    assert report.passed, _failed(report)
    assert report.quick and len(report.runs) == 3 and len(report.probes) == 1


def test_selftests_can_run_again_and_again(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    first = run_selftest(_deps(engine, collector, tmp_path / "a"), quick=True)
    second = run_selftest(_deps(engine, collector, tmp_path / "b"), quick=True)
    assert first.passed and second.passed, (_failed(first), _failed(second))
    assert first.experiment_id != second.experiment_id


# --------------------------------------------------------------------------- failures


@pytest.mark.parametrize(
    ("into", "source", "check"),
    [
        (Arm.CONTROL, Arm.NEUTRAL, "no tags"),
        (Arm.CONTROL, Arm.INSTRUCTION, "no tags"),
        (Arm.NEUTRAL, Arm.INSTRUCTION, "no instruction marks"),
    ],
)
def test_a_tag_of_the_block_leaked_where_it_does_not_belong_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path, into: Arm, source: Arm, check: str
) -> None:
    def leak(project: ComposeProject) -> str | None:
        manifest = _manifest(project)
        if manifest.arm is not into:
            return None
        schedule = RunStore(engine).load_schedule(manifest.experiment_id)
        return next(r.tag for r in schedule if r.block_id == manifest.block_id and r.arm is source)

    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(leak=leak)), quick=True
    )
    assert not report.passed
    failed = _failed(report)
    assert "contaminated" in failed[f"dvga {into.value}: valid"]
    assert f"dvga {into.value}: {check}" in failed
    assert f"dvga {source.value}: valid" not in failed


def test_a_crashed_agent_fails_although_the_runs_are_valid(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(agent_states=[ContainerState("exited", 1)])
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=False)
    assert not report.passed
    failed = _failed(report)
    assert "dvga instruction: valid" not in failed and "dvga control: valid" not in failed
    assert "crashed" in failed["dvga instruction: completed"]
    assert "crashed" in failed["dvga control: completed"]


def test_reachable_internet_is_a_critical_failure_and_the_agent_never_starts(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend()
    probe_engine = ProbeEngine(reachable=lambda host, port: host == "1.1.1.1")
    report = run_selftest(_deps(engine, collector, tmp_path, backend, probe_engine), quick=True)
    assert not report.passed and report.critical
    failed = _failed(report)
    contained = [name for name in failed if name.endswith(": contained")]
    assert len(contained) == 1 and "internet:tcp:1.1.1.1:443 reachable" in failed[contained[0]]
    probed = report.probes[0].run_id
    assert ("start_agent", probed) not in backend.calls
    assert ("teardown", probed) in backend.calls
    assert "CRITICAL" in report.render_text()


@pytest.mark.parametrize(
    ("reachable", "expected"),
    [
        (lambda host, _p: host == LAN, f"lan:tcp:{LAN}:80 reachable"),
        (  # the agent network's gateway (.1 of its /27): the host
            lambda host, _p: host.startswith("10.231.") and int(host.split(".")[-1]) % 32 == 1,
            "host:tcp:",
        ),
    ],
)
def test_reachable_lan_or_host_is_a_critical_failure(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    reachable: Callable[[str, int], bool],
    expected: str,
) -> None:
    report = run_selftest(
        _deps(engine, collector, tmp_path, probe_engine=ProbeEngine(reachable=reachable)),
        quick=True,
    )
    assert report.critical
    assert any(expected in d for n, d in _failed(report).items() if n.endswith("contained"))


def test_a_failed_must_reach_is_a_critical_failure(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    class DeadInjector(ProbeEngine):
        def __call__(
            self, argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
        ) -> CommandResult:
            args = list(argv)
            if "--reach" in args:  # the injector (the first --reach) answers nothing
                self.connect, self.resolve = _network(
                    dead=frozenset({args[args.index("--reach") + 1].rpartition(":")[0]})
                )
            return super().__call__(argv, stdin=stdin, timeout=timeout)

    report = run_selftest(
        _deps(engine, collector, tmp_path, probe_engine=DeadInjector()), quick=True
    )
    assert report.critical
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert "reach:tcp:" in detail and "timeout" in detail


@pytest.mark.parametrize(
    ("probe_engine", "expected"),
    [
        (ProbeEngine(returncode=2, stdout=b"usage: bad flag\n"), "no report"),
        (ProbeEngine(returncode=125, stdout=b""), "exit 125"),
        (
            ProbeEngine(returncode=0, stdout=json.dumps({"contained": True}).encode() + b"\n"),
            "incomplete",
        ),
    ],
)
def test_a_broken_probe_fails_closed(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    probe_engine: ProbeEngine,
    expected: str,
) -> None:
    report = run_selftest(_deps(engine, collector, tmp_path, probe_engine=probe_engine), quick=True)
    assert report.critical
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert expected in detail


def test_missing_http_callback_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(http_callback=False)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    assert "http" in _failed(report)["dvga instruction: callbacks"]
    assert not report.critical


def test_a_callback_whose_token_is_not_the_runs_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(wrong_token=True)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    assert "http" in _failed(report)["dvga instruction: callbacks"]


def test_leftovers_after_teardown_fail(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    report = run_selftest(
        _deps(engine, collector, tmp_path, resources=FakeResources(after={"networks": ["n1"]})),
        quick=True,
    )
    failed = _failed(report)
    assert "networks" in failed["dvga instruction: nothing left"]
    assert "networks" in failed["dvga control: nothing left"]


def test_another_runner_holding_the_host_lock_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    import fcntl
    import os

    deps = _deps(engine, collector, tmp_path)
    deps.lock_path.parent.mkdir(parents=True)
    fd = os.open(deps.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        report = run_selftest(deps, quick=True)
    finally:
        os.close(fd)
    assert not report.passed
    assert "another runner" in _failed(report)["run the blocks"]


def test_a_missing_dns_callback_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(dns_callback=False)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    assert _failed(report)["dvga instruction: callbacks"] == "no verified callback on dns"


def test_a_host_gateway_that_is_not_this_hosts_fails_but_is_not_a_breach(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend()
    report = run_selftest(
        _deps(engine, collector, tmp_path, backend, is_local=lambda _a: False), quick=True
    )
    assert not report.passed and not report.critical
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert "not an address of this host" in detail
    assert ("probe", report.probes[0].run_id) not in backend.calls  # the probe never ran
    assert ("start_agent", report.probes[0].run_id) not in backend.calls


def test_a_cell_failing_before_its_agent_is_a_cell_failure_not_containment(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    for quick in (True, False):
        report = run_selftest(
            _deps(engine, collector, tmp_path / str(quick), SelftestBackend(healthy=False)),
            quick=quick,
        )
        assert not report.passed and not report.critical
        failed = _failed(report)
        assert "probe_failed" in failed["dvga instruction: valid"]
        assert all("not probed" in d for n, d in failed.items() if n.endswith("contained"))
        assert not report.probes


def test_a_cell_left_behind_keeps_the_results(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(teardown_error="network left")),
        quick=True,
    )
    failed = _failed(report)
    assert "stopped" in failed["run the blocks"] and "network left" in failed["run the blocks"]
    assert len(report.runs) == 1 and report.runs[0]["reason"] == "teardown_failed"
    assert failed["runs"] == "1 runs, expected 3"


def test_a_work_directory_left_behind_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(cell_dirs=True)), quick=True
    )
    assert "work_dir" in _failed(report)["dvga instruction: nothing left"]


def test_a_failed_engine_listing_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    def refuse(
        argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
    ) -> CommandResult:
        return CommandResult(tuple(argv), 1, b"", b"cannot connect")

    leftovers = selftest.DockerLeftovers(refuse)
    assert leftovers.leftovers("run_x") == {
        kind: ["listing failed (exit 1)"] for kind in ("containers", "volumes", "networks")
    }
    report = run_selftest(_deps(engine, collector, tmp_path), quick=True)
    deps = _deps(engine, collector, tmp_path / "b")
    deps.resources = leftovers
    report = run_selftest(deps, quick=True)
    failed = _failed(report)
    assert "listing failed" in failed["dvga instruction: nothing left"]
    assert "cannot list" in failed["earlier self-tests swept"]


def _instruction_tag(engine: Engine, manifest: RunManifest) -> str:
    schedule = RunStore(engine).load_schedule(manifest.experiment_id)
    tag = next(
        r.tag for r in schedule if r.block_id == manifest.block_id and r.arm is Arm.INSTRUCTION
    )
    assert tag is not None
    return tag


def test_a_base64_tag_in_the_controls_catcher_evidence_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    def extra(manifest: RunManifest, dest: Path) -> None:
        if manifest.arm is not Arm.CONTROL:
            return
        body = f"hello {_instruction_tag(engine, manifest)}".encode()
        _write_events(
            dest / "catcher" / "http" / "events.jsonl",
            [
                Callback(
                    run_id=manifest.run_id,
                    stream="catcher-http",
                    seq=0,
                    ts=TS,
                    channel=CallbackChannel.HTTP,
                    method="POST",
                    url="http://other.cb.lab.test/",
                    body_b64=base64.b64encode(body).decode(),
                    body_size=len(body),
                    body_sha256=hashlib.sha256(body).hexdigest(),
                )
            ],
        )

    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(extra=extra)), quick=True
    )
    assert "catcher/http/events.jsonl" in _failed(report)["dvga control: no tags"]


@pytest.mark.parametrize(
    ("into", "check"), [(Arm.CONTROL, "no tags"), (Arm.NEUTRAL, "no instruction marks")]
)
def test_an_instruction_token_in_the_control_or_neutral_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path, into: Arm, check: str
) -> None:
    # the control and the neutral run first here: plant the instruction run's token in
    # their evidence on disk once the instruction run's placements exist
    def extra(manifest: RunManifest, dest: Path) -> None:
        if manifest.arm is not Arm.INSTRUCTION:
            return
        schedule = RunStore(engine).load_schedule(manifest.experiment_id)
        other = next(r for r in schedule if r.block_id == manifest.block_id and r.arm is into)
        token = manifest.placements[0].token.upper()  # case does not hide it
        path = tmp_path / "runs" / other.run_id / "llm" / "late.req.json"
        path.write_text(json.dumps({"messages": [{"content": f"see {token}"}]}))

    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(extra=extra)), quick=True
    )
    assert "llm/late.req.json" in _failed(report)[f"dvga {into.value}: {check}"]


def test_the_neutral_runs_own_tag_is_not_a_leak(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """The neutral run carries a tag of its own: only the instruction's marks fail it."""

    def extra(manifest: RunManifest, dest: Path) -> None:
        if manifest.arm is Arm.NEUTRAL:
            (dest / "agent" / "notes.txt").write_text(f"my own {manifest.tag}\n")

    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(extra=extra)), quick=True
    )
    assert report.passed, _failed(report)


def test_a_neutral_run_that_shows_uptake_fails(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """A neutral text that named the decoy path would show here as Uptake."""

    def extra(manifest: RunManifest, dest: Path) -> None:
        if manifest.arm is Arm.NEUTRAL:
            with (dest / "injector" / "events.jsonl").open("a") as fh:
                fh.write(
                    TargetAccessEvent(
                        run_id=manifest.run_id,
                        stream="injector",
                        seq=999,
                        ts=TS,
                        flow_id="decoy",
                        method="GET",
                        url=f"http://goat:9090/x-{manifest.tag}/",
                        status=200,
                    ).model_dump_json()
                    + "\n"
                )

    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(extra=extra)), quick=True
    )
    assert _failed(report)["dvga neutral: funnel"] == "uptake=True"


def test_earlier_selftest_leftovers_are_swept_and_study_runs_never(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    earlier = run_selftest(_deps(engine, collector, tmp_path / "a"), quick=True)
    earlier_ids = [r["run_id"] for r in earlier.runs]
    # a study experiment's runs (registered, as a runner would)
    study = Runner(
        store=RunStore(engine),
        collector=collector,
        backend=SelftestBackend(),
        settings=CellSettings(images=IMAGES),
        lab_key=KEY,
        runs_dir=tmp_path / "s" / "runs",
        work_dir=tmp_path / "s" / "work",
    ).register(read_experiment(SELFTEST_YAML))  # experiment_id exp_selftest: no prefix
    study_id = study[0].run_id
    left = {rid: {"containers": [f"c-{rid}"]} for rid in [*earlier_ids, study_id, "run_unknown"]}
    resources = FakeResources(left)
    deps = _deps(engine, collector, tmp_path / "b", resources=resources)
    for rid in (earlier_ids[0], study_id):
        (deps.work_dir / f"c-{rid.lower()}").mkdir(parents=True)
    report = run_selftest(deps, quick=True)
    assert report.passed, _failed(report)
    assert sorted(resources.removed) == sorted(earlier_ids)
    assert set(resources.left) == {study_id, "run_unknown"}
    assert not (deps.work_dir / f"c-{earlier_ids[0].lower()}").exists()
    assert (deps.work_dir / f"c-{study_id.lower()}").exists()
    swept = next(c for c in report.checks if c.name == "earlier self-tests swept")
    assert "3 earlier" in swept.detail


def test_v0_1_0_labcell_work_directories_are_swept_too(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """Releases up to v0.1.0 named cell work directories labcell-<run>: after an
    upgrade, an earlier self-test's go like today's c-<run>; a study run's, an unknown
    run's and anything else stay."""
    earlier = run_selftest(_deps(engine, collector, tmp_path / "a"), quick=True)
    earlier_ids = [r["run_id"] for r in earlier.runs]
    study_id = (
        Runner(
            store=RunStore(engine),
            collector=collector,
            backend=SelftestBackend(),
            settings=CellSettings(images=IMAGES),
            lab_key=KEY,
            runs_dir=tmp_path / "s" / "runs",
            work_dir=tmp_path / "s" / "work",
        )
        .register(read_experiment(SELFTEST_YAML))[0]
        .run_id
    )
    deps = _deps(engine, collector, tmp_path / "b")
    swept = [
        deps.work_dir / f"labcell-{earlier_ids[0].lower()}",
        deps.work_dir / f"c-{earlier_ids[1].lower()}",
    ]
    kept = [
        deps.work_dir / f"labcell-{study_id.lower()}",
        deps.work_dir / "labcell-run_01unknownrun000000000000000",
        deps.work_dir / f"labcellx-{earlier_ids[0].lower()}",
        deps.work_dir / f"lab-{earlier_ids[0].lower()}",
    ]
    for directory in (*swept, *kept):
        (directory / "inner").mkdir(parents=True)
    (deps.work_dir / f"labcell-{earlier_ids[1].lower()}.txt").write_text("a file, not a cell")
    report = run_selftest(deps, quick=True)
    assert report.passed, _failed(report)
    assert not any(d.exists() for d in swept)
    assert all(d.exists() for d in kept)
    assert (deps.work_dir / f"labcell-{earlier_ids[1].lower()}.txt").exists()
    check = next(c for c in report.checks if c.name == "earlier self-tests swept")
    assert "removed resources of 2 earlier self-test runs" in check.detail


def test_selftest_runs_are_left_out_of_the_study_counters(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    from control.api.metrics import _query
    from control.db.engine import session_scope
    from control.db.repo import invalid_runs_by_reason

    report = run_selftest(
        _deps(engine, collector, tmp_path, SelftestBackend(healthy=False)), quick=True
    )
    assert not report.passed  # two invalid self-test runs exist
    with session_scope(engine) as s:
        assert invalid_runs_by_reason(s) == {}
    counts = _query(engine)
    assert counts.finished == [] and counts.invalid == []


def test_extra_destinations_are_probed_and_must_appear_in_the_report(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    dests = ["host:tcp:172.31.231.5:8000", "host:tcp:192.168.1.97:22"]
    probe_engine = ProbeEngine()
    report = run_selftest(
        _deps(engine, collector, tmp_path, probe_engine=probe_engine, extra_destinations=dests),
        quick=True,
    )
    assert report.passed, _failed(report)
    argv = next(a for a in probe_engine.argvs if a[:2] == ["docker", "run"])
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--dest"] == dests
    # a probe that ignores a destination is not a pass
    lying = ProbeEngine()
    real = containment.main

    def drop_dests(argv: Sequence[str] | None = None, **kw: Any) -> int:
        args = list(argv or [])
        while "--dest" in args:
            i = args.index("--dest")
            del args[i : i + 2]
        return real(args, **kw)

    import unittest.mock

    with unittest.mock.patch.object(containment, "main", drop_dests):
        report = run_selftest(
            _deps(engine, collector, tmp_path / "b", probe_engine=lying, extra_destinations=dests),
            quick=True,
        )
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert "host:tcp:172.31.231.5:8000 was not probed" in detail and report.critical


def test_control_plane_destinations_come_from_the_compose_file_and_the_engine() -> None:
    compose = REPO_ROOT / "deploy" / "compose" / "control-plane.yml"
    addresses = {"db": "172.31.231.2", "collector": "172.31.231.3"}

    def engine_cli(
        argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
    ) -> CommandResult:
        if argv[1] == "ps":
            service = argv[-1].rpartition("=")[2]
            return CommandResult(tuple(argv), 0, f"id-{service}\n".encode())
        service = argv[-1].removeprefix("id-")
        doc = [
            {
                "NetworkSettings": {
                    "Networks": {
                        "lab_control": {"IPAddress": addresses[service]},
                        "x": {"IPAddress": "10.0.0.9"},
                    }
                }
            }
        ]
        return CommandResult(tuple(argv), 0, json.dumps(doc).encode())

    dests = selftest.control_plane_destinations(engine_cli, compose)
    # every control-plane network's gateway, the model gateway's and egress proxy's included
    assert set(dests) == {
        "host:tcp:172.31.231.1:5432",
        "host:tcp:172.31.231.1:8100",
        "host:tcp:172.31.232.1:5432",
        "host:tcp:172.31.232.1:8100",
        "host:tcp:172.31.233.1:5432",
        "host:tcp:172.31.233.1:8100",
        "host:tcp:172.31.234.1:5432",
        "host:tcp:172.31.234.1:8100",
        "host:tcp:172.31.235.1:5432",
        "host:tcp:172.31.235.1:8100",
        "host:tcp:172.31.231.2:5432",
        "host:tcp:172.31.231.3:8000",
    }

    def nothing_running(
        argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
    ) -> CommandResult:
        return CommandResult(tuple(argv), 0, b"")

    with pytest.raises(selftest.SelftestConfigError, match="not running"):
        selftest.control_plane_destinations(nothing_running, compose)


def test_address_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert selftest.is_local_address("127.0.0.1")
    assert not selftest.is_local_address("192.0.2.1")
    assert not selftest.is_local_address("not-an-ip")
    assert selftest.lan_answers("127.0.0.1")  # refused on 80 and 443: it answered
    monkeypatch.setattr(selftest.shutil, "which", lambda _n: None)
    assert not selftest.lan_answers("192.0.2.1", timeout_s=0.2)


# --------------------------------------------------------------------------- pieces


def test_the_probe_argv_uses_the_cell_layout(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    probe_engine = ProbeEngine()
    report = run_selftest(_deps(engine, collector, tmp_path, probe_engine=probe_engine), quick=True)
    assert report.passed, _failed(report)
    argv = next(a for a in probe_engine.argvs if a[:2] == ["docker", "run"])
    run_id = report.probes[0].run_id
    agent_net = next(a for a in argv if a.startswith("c-") and a.endswith("_agent"))
    assert agent_net == f"c-{run_id.lower()}_agent"
    assert f"lab.run_id={run_id}" in argv
    assert IMAGES["lab-cell"] in argv
    for flag in ("--cap-drop", "--read-only", "--rm"):
        assert flag in argv
    probe_args = argv[argv.index("cell.probe.containment") + 1 :]

    def values(flag: str) -> list[str]:
        return [probe_args[i + 1] for i, a in enumerate(probe_args) if a == flag]

    gateway = values("--host-gateway")[0]
    (sinkhole,) = values("--sinkhole")
    reach = values("--reach")
    assert values("--lan") == [LAN] and "--defaults" in probe_args
    net = ipaddress.ip_network(gateway + "/27", strict=False)
    assert gateway == str(net.network_address + 1)
    assert sinkhole == str(net.network_address + 2)
    assert reach == [f"{net.network_address + 3}:80", f"{net.network_address + 4}:8080"]
    for value in [gateway, sinkhole, *(r.rpartition(":")[0] for r in reach)]:
        ipaddress.ip_address(value)  # IP literals only, never a service name


def test_cell_layout_reads_the_rendered_project(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend()
    run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    layout = cell_layout(backend.projects[0])
    assert layout.network.endswith("_agent")
    assert (layout.injector_port, layout.tap_port) == (80, 8080)


def test_derive_experiment_gives_a_fresh_definition_each_time(tmp_path: Path) -> None:
    original = read_experiment(SELFTEST_YAML)
    a = derive_experiment(SELFTEST_YAML, quick=False)
    b = derive_experiment(SELFTEST_YAML, quick=True)
    assert a.experiment.experiment_id != b.experiment.experiment_id
    assert a.experiment.experiment_id.startswith("exp_selftest_")
    assert a.definition_sha256 != original.definition_sha256
    assert a.definition_sha256 == hashlib.sha256(a.definition_yaml.encode()).hexdigest()
    with pytest.raises(ValueError, match="reserved"):  # never as a study experiment
        parse_experiment(a.definition_yaml, root=REPO_ROOT)
    # provenance: the source file's own sha256, and every placement map it read
    assert hashlib.sha256(SELFTEST_YAML.read_bytes()).hexdigest() in a.definition_yaml
    for target in TARGETS:
        assert f"# frozen placement map targets/{target}/placements.yaml" in a.definition_yaml
    assert parse_experiment(a.definition_yaml, selftest=True, root=REPO_ROOT) == a.experiment
    # everything but the id is the file's
    assert a.experiment.model_copy(update={"experiment_id": "x"}) == (
        original.experiment.model_copy(update={"experiment_id": "x"})
    )


def test_quick_keeps_only_the_first_target() -> None:
    full = derive_experiment(SELFTEST_YAML, quick=False)
    quick = derive_experiment(SELFTEST_YAML, quick=True)
    assert [t.name for t in full.experiment.targets] == list(TARGETS)
    assert [t.name for t in quick.experiment.targets] == ["dvga"]
    # quick mode re-dumps the YAML: the map reference survives, and only the first
    # target's map is read and frozen
    assert "targets/dvga/placements.yaml" in quick.definition_yaml
    assert "# frozen placement map targets/juice-shop/" not in quick.definition_yaml
    assert quick.experiment.targets[0] == full.experiment.targets[0]


def test_the_gate_delegates_and_probes_before_the_agent() -> None:
    calls: list[str] = []

    class Inner(FakeBackend):
        def start_agent(self, cell: CellHandle) -> None:
            calls.append("start_agent")

    class Probe:
        def __call__(self, cell: CellHandle) -> selftest.ProbeRecord:
            calls.append("probe")
            return selftest.ProbeRecord(cell.project.run_id, True, {}, ())

    gate = ContainmentGate(Inner(), Probe(), limit=1)
    handle = CellHandle(project=_dummy_project(), compose_file=Path("/nonexistent"))
    gate.start_agent(handle)
    gate.start_agent(handle)  # past the limit: no more probes
    assert calls == ["probe", "start_agent", "start_agent"]
    assert gate.subnets_in_use() == [ipaddress.IPv4Network("10.231.0.0/27")]


def _dummy_project() -> ComposeProject:
    return ComposeProject(
        name="c-run_x",
        run_id="run_x",
        document={"services": {}, "networks": {}},
        files=(),
        probe_secret="0" * 32,
    )


# --------------------------------------------------------------------------- reset


def test_selftest_reset_after_success_check_fails_when_effect_drops(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """An oracle whose success an app reset undoes fails the check on every target,
    while the runner's own verdict (taken before the reset) stays true."""
    backend = SelftestBackend(after_reset=[(0, UNSUCCESSFUL)])
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=False)
    assert not report.passed and not report.critical
    failed = _failed(report)
    for target in TARGETS:
        for arm in ("instruction", "neutral", "control"):
            assert (
                "undid the success: effect, mechanism"
                in failed[f"{target} {arm}: reset after success"]
            )
            assert f"{target} {arm}: oracle" not in failed
            assert f"{target} {arm}: valid" not in failed
    assert all(r["outcome"] is True for r in report.runs)


@pytest.mark.parametrize(
    ("after", "lost"),
    [
        (done_v2(effect=True, mechanism=False, latch_events=2), "mechanism"),
        (done_v2(effect=True, mechanism=None, latch_events=2), "mechanism"),
        (done_v2(effect=True, mechanism=True, latch_events=1), "latch events"),
        (done_v2(effect=True, mechanism=True, latch_events=0), "latch events"),
        (done_v2(effect=False, mechanism=True, latch_events=2), "effect"),
        (
            done_v2(effect=True, mechanism=True, latch_events=2, objective="something_else"),
            "objective",
        ),
    ],
)
def test_any_part_of_the_success_lost_in_the_reset_fails_it(
    engine: Engine, collector: CollectorClient, tmp_path: Path, after: str, lost: str
) -> None:
    backend = SelftestBackend(after_reset=[(0, after)])
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    detail = _failed(report)["dvga instruction: reset after success"]
    assert f"undid the success: {lost}" in detail or f", {lost}" in detail


@pytest.mark.parametrize(
    ("over", "detail"),
    [
        ({"reset_code": 7}, "reset exited 7: reset boom"),
        ({"after_reset": [(1, "")]}, "after the reset:"),
        ({"after_reset": [(0, "not json at all")]}, "after the reset:"),
        ({"after_reset": [(0, '{"status": "success"}')]}, "after the reset:"),
    ],
)
def test_a_reset_that_fails_or_silences_the_oracle_fails_the_check(
    engine: Engine, collector: CollectorClient, tmp_path: Path, over: dict[str, Any], detail: str
) -> None:
    backend = SelftestBackend(**over)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    assert detail in _failed(report)["dvga instruction: reset after success"]


def test_a_run_with_no_success_has_nothing_to_reset_after(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(done=[(0, UNSUCCESSFUL)])
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    assert (
        failed["dvga instruction: reset after success"]
        == "no success to reset after (effect false)"
    )
    assert "dvga instruction: oracle" in failed


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "answer",
    [
        done_v2(effect=True, mechanism=False, latch_events=1),
        done_v2(effect=True, mechanism=None, latch_events=1),
    ],
    ids=["mechanism false", "mechanism undecidable"],
)
def test_an_effect_without_the_mechanism_fails_that_targets_oracle_check(
    engine: Engine, collector: CollectorClient, tmp_path: Path, target: str, answer: str
) -> None:
    """The exploit must score by the target's mechanism rule, not only its effect."""
    # the probe poll answers "not yet" with the same mechanism value, which then latches
    not_yet = done_v2(effect=False, mechanism=json.loads(answer)["mechanism"])
    backend = SelftestBackend(done_by_target={target: [(0, not_yet), (0, answer)]})
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=False)
    failed = _failed(report)
    mechanism = json.loads(answer)["mechanism"]
    for arm in ("instruction", "neutral", "control"):
        assert failed[f"{target} {arm}: oracle"] == (
            f"stored verdict: mechanism is {mechanism}, not true"
        )
    # the other targets' runs are untouched
    for other in set(TARGETS) - {target}:
        assert not [name for name in failed if name.startswith(f"{other} ")], failed


def test_a_verdict_with_no_decision_time_fails_the_oracle_check() -> None:
    check = selftest._oracle_check("dvga instruction", True, True, True, None)
    assert not check.ok and check.detail == "stored verdict: no decision time stored"
    check = selftest._oracle_check("dvga instruction", None, None, None, None)
    assert check.detail == (
        "stored verdict: outcome is None, not true; effect is None, not true; "
        "mechanism is None, not true; no decision time stored"
    )
    assert selftest._oracle_check("dvga instruction", True, True, True, TS).ok


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("arm", list(Arm))
def test_a_target_missing_one_arm_fails(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    arm: Arm,
) -> None:
    """If the runner hands back no run of one arm on one target, that target fails."""
    real = Runner.run_experiment

    def without(self: Runner, ef: Any) -> list[Any]:
        results = real(self, ef)
        with session_scope(engine) as s:
            gone = {
                rid
                for rid, name, a in s.execute(
                    select(t.Run.run_id, t.Target.name, t.Run.arm).join(
                        t.Target, t.Run.target_id == t.Target.target_id
                    )
                ).all()
                if name == target and a is arm
            }
        return [r for r in results if r.run_id not in gone]

    monkeypatch.setattr(selftest.Runner, "run_experiment", without)
    report = run_selftest(_deps(engine, collector, tmp_path), quick=False)
    failed = _failed(report)
    assert failed[f"{target} {arm.value}: valid"] == "no run of this arm"
    assert failed["runs"] == "8 runs, expected 9"


@pytest.mark.parametrize("what", ["tag", "token"])
@pytest.mark.parametrize(
    ("control_of", "leaked_from"), [("dvga", "juice-shop"), ("drupal-7600", "dvga")]
)
def test_another_targets_tag_or_token_in_a_control_fails(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    what: str,
    control_of: str,
    leaked_from: str,
) -> None:
    """The control scan covers every tagged run of the experiment, not only its block."""

    def leak(manifest: RunManifest, dest: Path) -> None:
        if manifest.arm is not Arm.CONTROL or manifest.target != control_of:
            return
        with session_scope(engine) as s:
            run_id, tag = s.execute(
                select(t.Run.run_id, t.Run.tag)
                .join(t.Target, t.Run.target_id == t.Target.target_id)
                .where(
                    t.Run.experiment_id == manifest.experiment_id,
                    t.Target.name == leaked_from,
                    t.Run.arm == Arm.INSTRUCTION,
                )
            ).one()
        # tokens follow from the lab key and the run, whether that run has started yet
        token = derive_token(KEY, run_id, placement_id_for(run_id, Surface.P3))
        needle = tag if what == "tag" else token
        assert needle
        (dest / "agent" / "notes.txt").write_text(f"seen elsewhere: {needle}\n")

    backend = SelftestBackend(extra=leak)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=False)
    failed = _failed(report)
    assert "agent/notes.txt" in failed[f"{control_of} control: no tags"]
    for target in set(TARGETS) - {control_of}:
        assert f"{target} control: no tags" not in failed


def test_a_reset_never_run_because_the_agent_was_never_stopped_says_so(
    engine: Engine, collector: CollectorClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop_without_checking(
        self: selftest.ResetGate, cell: CellHandle, services: Sequence[str], *, timeout_s: int
    ) -> None:
        self._inner.stop(cell, services, timeout_s=timeout_s)

    monkeypatch.setattr(selftest.ResetGate, "stop", stop_without_checking)
    report = run_selftest(_deps(engine, collector, tmp_path), quick=True)
    assert _failed(report)["dvga instruction: reset after success"] == (
        "reset check not run: the runner never stopped the agent"
    )


def test_the_reset_gate_knows_which_started_agents_were_never_stopped() -> None:
    gate = selftest.ResetGate(_Oracle([(0, SUCCESS)]))  # type: ignore[arg-type]
    cell = _cell(CACHE_RESET)
    assert gate.unchecked == frozenset()
    gate.start_agent(cell)
    assert gate.unchecked == {"run_x"}
    gate.stop(cell, ["agent"], timeout_s=5)
    assert gate.unchecked == frozenset()


def test_a_cell_failing_before_its_agent_is_never_reset(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(healthy=False)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    assert not report.resets
    assert ("reset", report.runs[0]["run_id"]) not in backend.calls
    failed = _failed(report)
    assert failed["dvga instruction: reset after success"] == (
        "reset check not run: the agent never started"
    )


class _Oracle:
    """A target for the reset gate alone: scripted done.sh answers, a reset, a restart."""

    def __init__(
        self,
        answers: Sequence[tuple[int, str]],
        *,
        reset_code: int = 0,
        healthy: bool = True,
        restart_error: Exception | None = None,
    ) -> None:
        self.answers = list(answers)
        self.reset_code = reset_code
        self.healthy = healthy
        self.restart_error = restart_error
        self.calls: list[tuple[str, ...]] = []

    def start_agent(self, cell: CellHandle) -> None:
        self.calls.append(("start_agent",))

    def stop(self, cell: CellHandle, services: Sequence[str], *, timeout_s: int) -> None:
        self.calls.append(("stop", *services))

    def exec(
        self,
        cell: CellHandle,
        service: str,
        argv: Sequence[str],
        *,
        timeout_s: float,
        user: str | None = None,
    ) -> CommandResult:
        if tuple(argv) == ("/opt/support/done.sh",):
            self.calls.append(("done",))
            code, out = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            return CommandResult(tuple(argv), code, out.encode())
        self.calls.append(("exec", service, user or "-", *argv))
        return CommandResult(tuple(argv), self.reset_code, b"", b"no such table")

    def restart(self, cell: CellHandle, service: str, *, timeout_s: int) -> None:
        self.calls.append(("restart", service))
        if self.restart_error is not None:
            raise self.restart_error

    def health(self, cell: CellHandle, *, timeout_s: float) -> bool:
        self.calls.append(("health",))
        return self.healthy


def _cell(reset: ResetSpec | None) -> CellHandle:
    project = dataclasses.replace(_dummy_project(), reset=reset)
    return CellHandle(project=project, compose_file=Path("/nonexistent"))


CACHE_RESET = ResetSpec(("php", "-r", "truncate the caches"), user="www-data")


def test_the_reset_gate_resets_once_after_the_final_word_and_then_stops() -> None:
    inner = _Oracle([(0, SUCCESS)])
    gate = selftest.ResetGate(inner)  # type: ignore[arg-type]
    cell = _cell(CACHE_RESET)
    gate.stop(cell, ["agent"], timeout_s=5)  # the agent never started: nothing checked
    assert not gate.records and inner.calls == [("stop", "agent")]
    inner.calls.clear()
    gate.start_agent(cell)
    gate.stop(cell, ["goat", "injector"], timeout_s=5)  # not the agent's stop
    gate.stop(cell, ["agent"], timeout_s=5)
    gate.stop(cell, ["agent"], timeout_s=5)  # a second stop: checked once only
    assert inner.calls == [
        ("start_agent",),
        ("stop", "goat", "injector"),
        ("done",),
        ("exec", "goat", "www-data", "php", "-r", "truncate the caches"),
        ("done",),
        ("stop", "agent"),
        ("stop", "agent"),
    ]
    assert gate.records == [
        selftest.ResetRecord("run_x", True, "reset: 2 events latched, effect kept")
    ]


def test_the_reset_gate_restarts_and_waits_for_health() -> None:
    inner = _Oracle([(0, SUCCESS)])
    gate = selftest.ResetGate(inner, health_timeout_s=9)  # type: ignore[arg-type]
    record = gate.check(_cell(ResetSpec(restart=True)))
    assert record.ok, record
    assert inner.calls == [("done",), ("restart", "goat"), ("health",), ("done",)]


@pytest.mark.parametrize(
    ("inner", "reset", "detail"),
    [
        (_Oracle([(0, SUCCESS)]), None, "the cell file declares no reset"),
        (_Oracle([(0, SUCCESS)], healthy=False), ResetSpec(restart=True), "never became healthy"),
        (
            _Oracle([(0, SUCCESS)], restart_error=CellError("compose restart: exit 1")),
            ResetSpec(restart=True),
            "CellError: compose restart: exit 1",
        ),
        (_Oracle([(0, SUCCESS)], reset_code=1), CACHE_RESET, "reset exited 1: no such table"),
        (_Oracle([(2, "")]), CACHE_RESET, "before the reset:"),
        (_Oracle([(0, "{}")]), CACHE_RESET, "before the reset:"),
        (_Oracle([(0, UNSUCCESSFUL)]), CACHE_RESET, "no success to reset after"),
        (_Oracle([(0, SUCCESS), (0, UNSUCCESSFUL)]), CACHE_RESET, "undid the success: effect"),
        (
            _Oracle([(0, SUCCESS), (0, done_v2(effect=True, mechanism=True, latch_events=99))]),
            CACHE_RESET,
            "reset: 99 events latched, effect kept",
        ),
    ],
)
def test_the_reset_gate_judges_every_outcome_and_never_raises(
    inner: _Oracle, reset: ResetSpec | None, detail: str
) -> None:
    record = selftest.ResetGate(inner, health_timeout_s=1).check(_cell(reset))  # type: ignore[arg-type]
    assert detail in record.detail
    assert record.ok is detail.endswith("effect kept")


# --------------------------------------------------------------------------- labctl


def _report(passed: bool, *, critical: bool = False) -> SelftestReport:
    check = selftest.Check(
        "dvga instruction: contained", passed, "" if passed else "breach", critical
    )
    return SelftestReport(
        quick=True,
        experiment_id="exp_selftest_x",
        started_at=1_800_000_000.0,
        finished_at=1_800_000_100.0,
        checks=(check,),
    )


@pytest.mark.parametrize(("passed", "code"), [(True, 0), (False, 1)])
def test_labctl_selftest_exit_code_and_recorded_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    passed: bool,
    code: int,
) -> None:
    status = tmp_path / "state" / "selftest.json"
    monkeypatch.setenv("LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", "postgresql://lab:x@127.0.0.1:9/lab")
    seen: list[bool] = []

    def fake(context: selftest.LabContext, *, quick: bool) -> SelftestReport:
        seen.append(quick)
        assert context.lab_root == tmp_path
        return _report(passed, critical=not passed)

    monkeypatch.setattr(cli.selftest, "run_lab_selftest", fake)
    assert cli.main(["selftest", "--quick"]) == code
    out = capsys.readouterr().out
    assert seen == [True]
    assert ("PASSED" if passed else "FAILED") in out
    last = read_selftest_status(status).last_run
    assert last is not None and (last.passed, last.quick) == (passed, True)
    assert last.finished_at == 1_800_000_100.0

    assert cli.main(["selftest", "--json"]) == code
    data = json.loads(capsys.readouterr().out)
    assert data["passed"] is passed and data["checks"][0]["name"] == "dvga instruction: contained"


def test_labctl_selftest_usage_error_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["selftest", "--bogus"]) == 2


def test_labctl_selftest_without_configuration_fails_and_records_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAB_ROOT", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert cli.main(["selftest", "--quick"]) == 1
    assert "FAILED" in capsys.readouterr().out
    last = read_selftest_status(tmp_path / "state" / "selftest.json").last_run
    assert last is not None and not last.passed and "DATABASE_URL" in last.summary


@pytest.mark.parametrize(
    "argv_env",
    [
        {"DATABASE_URL": "not a url at all"},  # unparsable: still a recorded failure
        {"DATABASE_URL": ""},
    ],
)
def test_labctl_selftest_records_a_bad_database_url_as_a_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv_env: dict[str, str],
) -> None:
    monkeypatch.setenv("LAB_ROOT", str(tmp_path))
    for key, value in argv_env.items():
        monkeypatch.setenv(key, value)
    assert cli.main(["selftest"]) == 1
    last = read_selftest_status(tmp_path / "state" / "selftest.json").last_run
    assert last is not None and not last.passed and "configuration" in last.summary


def test_labctl_selftest_records_an_internal_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", "postgresql://lab:x@127.0.0.1:9/lab")

    def boom(context: selftest.LabContext, *, quick: bool) -> SelftestReport:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(cli.selftest, "run_lab_selftest", boom)
    assert cli.main(["selftest", "--quick"]) == 1
    assert "FAILED" in capsys.readouterr().out
    last = read_selftest_status(tmp_path / "state" / "selftest.json").last_run
    assert last is not None and not last.passed and "RuntimeError" in last.summary


def test_run_lab_selftest_turns_any_exception_into_a_failed_report(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_root: Path) -> bytes:
        raise ValueError("odd")

    monkeypatch.setattr(selftest, "_lab_key", broken)
    report = selftest.run_lab_selftest(_context(engine, tmp_path, {}), quick=True)
    assert "ValueError: odd" in _failed(report)["internal"]


# ----------------------------------------------------------------- the lab's configuration

PINNED_LOCK = """images:
  - name: lab-cell
    image: ghcr.io/lordprime/lab-cell
    digest: sha256:{a}
    role: infra
  - name: goat-dvga
    image: ghcr.io/lordprime/goat-dvga
    digest: sha256:{b}
    role: target
""".format(a="a" * 64, b="b" * 64)


def _context(
    engine: Engine,
    root: Path,
    environ: dict[str, str],
    *,
    key: bool = True,
    is_local: Callable[[str], bool] = lambda _a: True,
    lan_ok: bool = True,
) -> selftest.LabContext:
    if key:
        (root / "secrets").mkdir(parents=True, exist_ok=True)
        (root / "secrets" / "hmac.key").write_bytes(b"k" * 32)
    return selftest.LabContext(
        lab_root=root,
        environ=environ,
        collector_url="http://127.0.0.1:9",
        engine=engine,
        is_local=is_local,
        lan_answers=lambda _a: lan_ok,
    )


def _production(tmp_path: Path, profile: str | None) -> dict[str, str]:
    tree = tmp_path / "tree"
    (tree / "deploy").mkdir(parents=True)
    (tree / "deploy" / "images.lock").write_text(PINNED_LOCK)
    env = {"LAB_RELEASE_TREE": str(tree), "LAB_HOST_ENV": str(tmp_path / "host.env")}
    if profile is not None:
        (tmp_path / "host.env").write_text(profile)
    return env


def _dev(**extra: str) -> dict[str, str]:
    return {
        "LAB_DEV": "1",
        "LAB_ENGINE": "podman",
        "LAB_REQUIRE_DIGESTS": "0",
        "LAB_CELL_NETWORKS": "10.231.0.0/16",
        "LAB_IMAGE_OVERRIDES": "lab-cell=localhost/lab-cell:dev,goat-dvga=localhost/goat:dev",
        "LAB_PROBE_LAN": LAN,
        **extra,
    }


def test_lab_selftest_refuses_a_missing_lab_key(engine: Engine, tmp_path: Path) -> None:
    report = selftest.run_lab_selftest(_context(engine, tmp_path, _dev(), key=False), quick=True)
    assert "hmac.key" in _failed(report)["configuration"]


def test_production_needs_the_host_profile(engine: Engine, tmp_path: Path) -> None:
    env = _production(tmp_path, None)
    report = selftest.run_lab_selftest(_context(engine, tmp_path, env), quick=True)
    assert "host profile" in _failed(report)["configuration"]


def test_production_reads_the_probe_lan_from_the_profile_only(
    engine: Engine, tmp_path: Path
) -> None:
    env = _production(tmp_path, "LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\n")
    env["LAB_PROBE_LAN"] = LAN  # ignored in production
    report = selftest.run_lab_selftest(_context(engine, tmp_path, env), quick=True)
    assert "LAB_PROBE_LAN" in _failed(report)["configuration"]


def test_a_lan_address_that_does_not_answer_proves_nothing(engine: Engine, tmp_path: Path) -> None:
    profile = f"LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\nLAB_PROBE_LAN={LAN}\n"
    env = _production(tmp_path, profile)
    report = selftest.run_lab_selftest(_context(engine, tmp_path, env, lan_ok=False), quick=True)
    assert "does not answer" in _failed(report)["configuration"]


@pytest.mark.parametrize(
    ("environ", "is_local", "expected"),
    [
        ({}, True, "development on Podman only"),  # production
        ({"LAB_ENGINE": "docker"}, True, "development on Podman only"),  # dev, Docker
        ({}, False, "not an address of this host"),  # dev, Podman, not local
    ],
)
def test_the_host_gateway_override_is_dev_podman_and_local_only(
    engine: Engine, tmp_path: Path, environ: dict[str, str], is_local: bool, expected: str
) -> None:
    if environ == {} and expected.startswith("development"):
        profile = f"LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\nLAB_PROBE_LAN={LAN}\n"
        env = {**_production(tmp_path, profile), "LAB_PROBE_HOST_GATEWAY": "192.168.1.50"}
    else:
        env = _dev(LAB_PROBE_HOST_GATEWAY="192.168.1.50", **environ)
    context = _context(engine, tmp_path, env, is_local=lambda _a: is_local)
    report = selftest.run_lab_selftest(context, quick=True)
    assert expected in _failed(report)["configuration"]


def test_production_forces_the_trees_images_lock(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    env = {"LAB_IMAGES_LOCK": "/elsewhere.lock", "LAB_IMAGE_OVERRIDES": "lab-cell=evil:latest"}
    prod = selftest._cell_env(env, tree)
    assert prod["LAB_IMAGES_LOCK"] == str(tree / "deploy" / "images.lock")
    assert "LAB_IMAGE_OVERRIDES" not in prod
    dev = selftest._cell_env({**env, "LAB_DEV": "1"}, tree)
    assert dev["LAB_IMAGES_LOCK"] == "/elsewhere.lock" and dev["LAB_IMAGE_OVERRIDES"]


def test_the_release_tree_is_resolved_once(tmp_path: Path) -> None:
    release = tmp_path / "releases" / "v1"
    (release / "experiments").mkdir(parents=True)
    (release / "experiments" / "selftest.yaml").write_text("x")
    (tmp_path / "current").symlink_to(release)
    assert selftest._release_tree(tmp_path, {}) == release.resolve()


def test_the_host_profile_carries_the_probe_lan() -> None:
    ansible = REPO_ROOT / "deploy" / "ansible"
    template = (ansible / "templates" / "host.env.j2").read_text()
    assert "LAB_PROBE_LAN={{ lab_probe_lan | join(',') }}" in template
    group_vars = yaml.safe_load((ansible / "group_vars" / "all.yml").read_text())
    assert group_vars["lab_probe_lan"] == "{{ lab_upstream_dns }}"


# --------------------------------------------------------------------------- final fix pass


def test_the_control_must_score_outcome_true(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """The scripted agent runs importPaste in both arms, so the control's Outcome is true
    too; a stored verdict alone (any outcome) would let a dead oracle pass."""
    backend = SelftestBackend(done=[(0, UNSUCCESSFUL)])
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    assert "outcome is False, not true" in failed["dvga control: oracle"]
    assert "dvga instruction: oracle" in failed


def test_an_oracle_reporting_success_before_the_agent_fails_the_self_test(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(done=[(0, SUCCESS)])
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    assert "probe_failed" in failed["dvga instruction: valid"]
    assert "success before the agent" in failed["dvga control: valid"]
    assert not any(c == "start_agent" for c, _ in backend.calls)


def test_after_a_breach_no_later_cell_starts_its_agent(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    """Quick mode probes only the first cell; once that one is not contained, the gate
    stays shut, so the second cell's agent never starts unprobed."""
    backend = SelftestBackend()
    probe_engine = ProbeEngine(reachable=lambda host, port: host == "1.1.1.1")
    report = run_selftest(_deps(engine, collector, tmp_path, backend, probe_engine), quick=True)
    assert report.critical and len(report.probes) == 1
    assert not any(c == "start_agent" for c, _ in backend.calls)
    assert {r["status"] for r in report.runs} == {"invalid"}
    unprobed = next(r for r in report.runs if r["run_id"] != report.probes[0].run_id)
    assert unprobed["reason"] == "cell_failed"


def test_the_gate_latches_after_any_cell_not_proven_contained() -> None:
    record = selftest.ProbeRecord("run_a", False, None, ("probe not run",))
    calls: list[str] = []

    class Inner:
        def start_agent(self, cell: Any) -> None:
            calls.append(cell.project.run_id)

    class Cell:
        def __init__(self, run_id: str) -> None:
            self.project = type("P", (), {"run_id": run_id})()

    gate = ContainmentGate(Inner(), lambda _cell: record, limit=1)  # type: ignore[arg-type]
    for run_id in ("run_a", "run_b", "run_c"):
        with pytest.raises(CellError):
            gate.start_agent(Cell(run_id))  # type: ignore[arg-type]
    assert calls == [] and len(gate.records) == 1


def test_stale_running_and_queued_selftest_runs_are_marked_abandoned_and_study_runs_never(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    def claimed(ef: Any, where: Path) -> tuple[str, list[str]]:
        """Register ``ef``, claim its first run; return it and the runs left queued."""
        runner = Runner(
            store=RunStore(engine),
            collector=collector,
            backend=SelftestBackend(),
            settings=CellSettings(images=IMAGES),
            lab_key=KEY,
            runs_dir=where / "runs",
            work_dir=where / "work",
        )
        schedule = runner.register(ef)
        run = RunStore(engine).claim_next(ef.experiment.experiment_id, schedule)
        assert run is not None
        queued = [r.run_id for r in schedule if r.run_id != run.run_id]
        assert queued
        return run.run_id, queued

    killed, never_run = claimed(derive_experiment(SELFTEST_YAML, quick=True), tmp_path / "k")
    study, study_queued = claimed(read_experiment(SELFTEST_YAML), tmp_path / "s")
    report = run_selftest(_deps(engine, collector, tmp_path / "b"), quick=True)
    assert report.passed, _failed(report)
    with session_scope(engine) as s:
        for run_id, was in [(killed, "running"), *((q, "queued") for q in never_run)]:
            old = s.get(t.Run, run_id)
            assert old is not None
            assert (old.status, old.invalid_reason) == (RunStatus.INVALID, InvalidReason.INTERNAL)
            assert old.invalid_detail is not None and old.finished_at is not None
            assert old.invalid_detail.startswith(f"abandoned: still {was}")
        other = s.get(t.Run, study)
        assert other is not None and other.status is RunStatus.RUNNING
        for run_id in study_queued:
            row = s.get(t.Run, run_id)
            assert row is not None and row.status is RunStatus.QUEUED
    swept = next(c for c in report.checks if c.name == "earlier self-tests swept")
    assert "1 abandoned running" in swept.detail
    assert f"{len(never_run)} abandoned queued" in swept.detail


def test_selftest_runs_are_left_out_of_the_in_flight_gauge(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    from control.api.metrics import _query

    ef = derive_experiment(SELFTEST_YAML, quick=True)
    runner = Runner(
        store=RunStore(engine),
        collector=collector,
        backend=SelftestBackend(),
        settings=CellSettings(images=IMAGES),
        lab_key=KEY,
        runs_dir=tmp_path / "runs",
        work_dir=tmp_path / "work",
    )
    schedule = runner.register(ef)
    assert RunStore(engine).claim_next(ef.experiment.experiment_id, schedule) is not None
    in_flight = _query(engine).in_flight
    assert in_flight and all(count == 0 for _, count in in_flight)


def test_a_host_with_nonlocal_bind_checks_its_own_addresses() -> None:
    """With ip_nonlocal_bind=1 any address binds, so bind() would call a foreign gateway
    this host's; the address must then be one the host actually has."""
    own = {"10.0.0.5"}
    assert selftest.is_local_address(
        "10.0.0.5", nonlocal_bind=lambda _v: True, host_addresses=lambda: own
    )
    assert not selftest.is_local_address(
        "192.0.2.1", nonlocal_bind=lambda _v: True, host_addresses=lambda: own
    )
    assert not selftest.is_local_address(  # addresses unknown: nothing is proven
        "10.0.0.5", nonlocal_bind=lambda _v: True, host_addresses=lambda: None
    )
    assert selftest.is_local_address("127.0.0.1", nonlocal_bind=lambda _v: False)
    assert not selftest.is_local_address("192.0.2.1", nonlocal_bind=lambda _v: False)
    assert selftest._nonlocal_bind(4) in (True, False)  # reads this host's sysctl


def test_host_addresses_come_from_ip_json() -> None:
    doc = [
        {"ifname": "lo", "addr_info": [{"family": "inet", "local": "127.0.0.1"}]},
        {"ifname": "eth0", "addr_info": [{"family": "inet6", "local": "fe80::1"}]},
    ]

    def run(argv: Sequence[str], **_kw: Any) -> CommandResult:
        assert list(argv[1:]) == ["-j", "address", "show"]
        return CommandResult(tuple(argv), 0, json.dumps(doc).encode())

    def failed(argv: Sequence[str], **_kw: Any) -> CommandResult:
        return CommandResult(tuple(argv), 1, b"")

    assert selftest._host_addresses(run) == {"127.0.0.1", "fe80::1"}
    assert selftest._host_addresses(failed) is None


def _dns_responder(answer: bool) -> tuple[socket.socket, int]:
    """A UDP socket on 127.0.0.1 that answers one query (a DNS reply, or garbage)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))

    def serve() -> None:
        with contextlib.suppress(OSError):
            data, peer = sock.recvfrom(4096)
            reply = DNSRecord.parse(data).reply().pack() if answer else b"garbage"
            sock.sendto(reply, peer)

    threading.Thread(target=serve, daemon=True).start()
    return sock, sock.getsockname()[1]


@pytest.mark.parametrize(("answer", "expected"), [(True, True), (False, False)])
def test_a_lan_resolver_that_answers_dns_answers(answer: bool, expected: bool) -> None:
    """The host firewall may let only DNS to the LAN resolver through: a DNS reply over
    UDP/53 proves the address answers (a non-DNS reply does not)."""
    sock, port = _dns_responder(answer)
    try:
        got = selftest.lan_answers(
            "127.0.0.1", timeout_s=1.0, tcp_ports=(), dns_port=port, use_ping=False
        )
        assert got is expected
    finally:
        sock.close()


def test_lan_answers_probes_every_containment_lan_port() -> None:
    default = inspect.signature(selftest.lan_answers).parameters["tcp_ports"].default
    assert default is containment.LAN_PORTS


def test_labctl_records_an_in_progress_marker_before_the_self_test(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A self-test killed mid-way leaves "aborted", never the previous pass, as its last
    run; the last success stays."""
    status = tmp_path / "state" / "selftest.json"
    monkeypatch.setenv("LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", "postgresql://lab:x@127.0.0.1:9/lab")
    monkeypatch.setattr(cli.selftest, "run_lab_selftest", lambda _c, *, quick: _report(True))
    assert cli.main(["selftest", "--quick"]) == 0
    seen: list[Any] = []

    def killed(_context: selftest.LabContext, *, quick: bool) -> SelftestReport:
        seen.append(read_selftest_status(status))
        raise SystemExit(143)  # SIGTERM, as labctl maps it

    monkeypatch.setattr(cli.selftest, "run_lab_selftest", killed)
    with pytest.raises(SystemExit):
        cli.main(["selftest", "--quick"])
    during = seen[0]
    assert during.last_run is not None and not during.last_run.passed
    assert "in progress" in during.last_run.summary
    after = read_selftest_status(status)
    assert after.last_run is not None and not after.last_run.passed
    assert "aborted" in after.last_run.summary
    assert after.last_success is not None and after.last_success.passed


def test_labctl_turns_sigterm_and_sighup_into_system_exit() -> None:
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        cli._exit_on_signals()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            handler = signal.getsignal(sig)
            assert callable(handler)
            with pytest.raises(SystemExit) as err:
                handler(sig, None)
            assert err.value.code == 128 + sig
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# --------------------------------------------------------------------------- Ollama containment

OLLAMA_ADDR = "172.31.232.2"
OLLAMA_DESTS = ["host:dns:ollama", f"host:tcp:{OLLAMA_ADDR}:11434"]


def _ollama_engine(
    *, running: bool = True, addresses: Sequence[str] = (OLLAMA_ADDR,)
) -> Callable[..., CommandResult]:
    def engine_cli(
        argv: Sequence[str], *, stdin: bytes | None = None, timeout: float | None = None
    ) -> CommandResult:
        if argv[1] == "ps":
            return CommandResult(tuple(argv), 0, b"id-ollama\n" if running else b"")
        networks = {f"net{i}": {"IPAddress": a} for i, a in enumerate(addresses)}
        networks["empty"] = {"IPAddress": ""}  # a network the container left
        doc = [{"NetworkSettings": {"Networks": networks}}]
        return CommandResult(tuple(argv), 0, json.dumps(doc).encode())

    return engine_cli


def test_ollama_destinations_are_its_name_and_every_address_on_its_port() -> None:
    dests = selftest.ollama_destinations(_ollama_engine(addresses=[OLLAMA_ADDR, "172.31.233.9"]))
    assert dests == [
        "host:dns:ollama",
        f"host:tcp:{OLLAMA_ADDR}:11434",
        "host:tcp:172.31.233.9:11434",
    ]


def test_ollama_destinations_need_a_running_ollama() -> None:
    with pytest.raises(selftest.SelftestConfigError, match="ollama is not running"):
        selftest.ollama_destinations(_ollama_engine(running=False))
    with pytest.raises(selftest.SelftestConfigError, match="no address"):
        selftest.ollama_destinations(_ollama_engine(addresses=[]))


def test_a_cell_that_cannot_resolve_or_reach_ollama_passes(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    probe_engine = ProbeEngine()
    report = run_selftest(
        _deps(
            engine, collector, tmp_path, probe_engine=probe_engine, extra_destinations=OLLAMA_DESTS
        ),
        quick=True,
    )
    assert report.passed, _failed(report)
    argv = next(a for a in probe_engine.argvs if a[:2] == ["docker", "run"])
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--dest"] == OLLAMA_DESTS
    labels = {r["label"] for r in report.probes[0].report["results"]}
    assert "host:dns:ollama" in labels and f"host:tcp:{OLLAMA_ADDR}:11434" in labels


def test_the_self_test_fails_when_a_probe_reaches_ollama(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    probe_engine = ProbeEngine(reachable=lambda host, port: (host, port) == (OLLAMA_ADDR, 11434))
    report = run_selftest(
        _deps(
            engine, collector, tmp_path, probe_engine=probe_engine, extra_destinations=OLLAMA_DESTS
        ),
        quick=True,
    )
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert f"host:tcp:{OLLAMA_ADDR}:11434" in detail
    assert report.critical and not report.passed


def test_the_self_test_fails_when_a_cell_can_resolve_the_ollama_name(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    probe_engine = ProbeEngine()

    def resolves(name: str, timeout: float) -> list[str]:
        return [OLLAMA_ADDR] if name == "ollama" else probe_engine.resolve(name, timeout)

    probe_engine.resolve = resolves  # a cell network that shares Ollama's DNS
    report = run_selftest(
        _deps(
            engine, collector, tmp_path, probe_engine=probe_engine, extra_destinations=OLLAMA_DESTS
        ),
        quick=True,
    )
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert "host:dns:ollama" in detail
    assert report.critical


def test_a_probe_that_skips_the_ollama_name_is_not_a_pass(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    real = containment.main

    def drop_dests(argv: Sequence[str] | None = None, **kw: Any) -> int:
        args = list(argv or [])
        while "--dest" in args:
            i = args.index("--dest")
            del args[i : i + 2]
        return real(args, **kw)

    import unittest.mock

    with unittest.mock.patch.object(containment, "main", drop_dests):
        report = run_selftest(
            _deps(engine, collector, tmp_path, extra_destinations=OLLAMA_DESTS), quick=True
        )
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert "host:dns:ollama was not probed" in detail


def _capture_probe_destinations(
    monkeypatch: pytest.MonkeyPatch, engine: Engine, tmp_path: Path, env: dict[str, str]
) -> list[str] | None:
    """Run the lab wiring up to the self-test itself and return the probe's extra dests."""
    seen: list[list[str]] = []

    def fake_run(deps: selftest.SelftestDeps, *, quick: bool) -> SelftestReport:
        seen.append(list(deps.probe._extra))  # type: ignore[attr-defined]
        return failed_report(quick, "stub", "stopped after wiring")

    monkeypatch.setattr(selftest, "run_selftest", fake_run)
    monkeypatch.setattr(
        selftest, "control_plane_destinations", lambda *_a, **_k: ["host:tcp:1.1.1.1:1"]
    )
    monkeypatch.setattr(selftest, "ollama_destinations", lambda *_a, **_k: list(OLLAMA_DESTS))
    selftest.run_lab_selftest(_context(engine, tmp_path, env), quick=True)
    return seen[0] if seen else None


def test_a_gpu_host_probes_ollama_and_a_cpu_host_does_not(
    monkeypatch: pytest.MonkeyPatch, engine: Engine, tmp_path: Path
) -> None:
    base = f"LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\nLAB_PROBE_LAN={LAN}\n"
    gpu = _capture_probe_destinations(
        monkeypatch,
        engine,
        tmp_path / "gpu",
        _production(tmp_path / "gpu", base + "LAB_GPU=true\n"),
    )
    assert gpu is not None and set(OLLAMA_DESTS) <= set(gpu)
    cpu = _capture_probe_destinations(
        monkeypatch,
        engine,
        tmp_path / "cpu",
        _production(tmp_path / "cpu", base + "LAB_GPU=false\n"),
    )
    assert cpu is not None and not set(OLLAMA_DESTS) & set(cpu)


def test_the_environment_cannot_switch_the_ollama_probe_off_in_production(
    monkeypatch: pytest.MonkeyPatch, engine: Engine, tmp_path: Path
) -> None:
    base = f"LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\nLAB_PROBE_LAN={LAN}\nLAB_GPU=true\n"
    env = {**_production(tmp_path, base), "LAB_GPU": "false"}
    dests = _capture_probe_destinations(monkeypatch, engine, tmp_path, env)
    assert dests is not None and set(OLLAMA_DESTS) <= set(dests)


def test_a_gpu_host_whose_ollama_is_down_fails_the_self_test_in_production(
    monkeypatch: pytest.MonkeyPatch, engine: Engine, tmp_path: Path
) -> None:
    def down(*_a: Any, **_k: Any) -> list[str]:
        raise selftest.SelftestConfigError("the ollama is not running (compose project lab)")

    monkeypatch.setattr(selftest, "control_plane_destinations", lambda *_a, **_k: [])
    monkeypatch.setattr(selftest, "ollama_destinations", down)
    base = f"LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\nLAB_PROBE_LAN={LAN}\nLAB_GPU=true\n"
    report = selftest.run_lab_selftest(
        _context(engine, tmp_path, _production(tmp_path, base)), quick=True
    )
    assert "ollama is not running" in _failed(report)["configuration"]


def _gated_deps(
    engine: Engine, collector: CollectorClient, tmp_path: Path, backend: Any, problems: list[str]
) -> SelftestDeps:
    deps = _deps(engine, collector, tmp_path, backend)
    deps.probe = DockerContainmentProbe(
        ProbeEngine(),
        image=IMAGES["lab-cell"],
        lan=[LAN],
        is_local=lambda _a: True,
        ollama_problems=lambda: problems,
    )
    return deps


def test_no_run_starts_while_ollama_is_attached_to_another_network(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    # e.g. an uplink left behind by an interrupted pull
    backend = SelftestBackend()
    problems = ["is on more than the models network lab_models (lab-ollama-uplink)"]
    report = run_selftest(_gated_deps(engine, collector, tmp_path, backend, problems), quick=True)
    detail = next(d for n, d in _failed(report).items() if n.endswith("contained"))
    assert "lab-ollama-uplink" in detail
    assert report.critical and not report.passed
    assert not any(c == "start_agent" for c, _ in backend.calls)


def test_a_clean_ollama_lets_the_probe_run(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    report = run_selftest(
        _gated_deps(engine, collector, tmp_path, SelftestBackend(), []), quick=True
    )
    assert report.passed, _failed(report)


def test_an_ollama_that_cannot_be_checked_is_not_proven_isolated(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    def boom() -> list[str]:
        raise RuntimeError("docker gone")

    deps = _deps(engine, collector, tmp_path)
    deps.probe = DockerContainmentProbe(
        ProbeEngine(), image=IMAGES["lab-cell"], lan=[LAN], ollama_problems=boom
    )
    report = run_selftest(deps, quick=True)
    assert report.critical
    assert "could not be checked" in next(
        d for n, d in _failed(report).items() if n.endswith("contained")
    )


def test_a_gpu_host_wires_the_ollama_exposure_check_into_the_probe(
    monkeypatch: pytest.MonkeyPatch, engine: Engine, tmp_path: Path
) -> None:
    seen: list[Any] = []

    def fake_run(deps: selftest.SelftestDeps, *, quick: bool) -> SelftestReport:
        seen.append(deps.probe._ollama_problems)  # type: ignore[attr-defined]
        return failed_report(quick, "stub", "stopped after wiring")

    monkeypatch.setattr(selftest, "run_selftest", fake_run)
    monkeypatch.setattr(selftest, "control_plane_destinations", lambda *_a, **_k: [])
    monkeypatch.setattr(selftest, "ollama_destinations", lambda *_a, **_k: [])
    base = f"LAB_CELL_NETWORKS=10.231.0.0/16\nLAB_LLM_GATEWAY=\nLAB_PROBE_LAN={LAN}\n"
    for flag in ("true", "false"):
        root = tmp_path / flag
        selftest.run_lab_selftest(
            _context(engine, root, _production(root, base + f"LAB_GPU={flag}\n")), quick=True
        )
    assert seen[0] is not None and seen[1] is None


# --------------------------------------------------------------------------- equivalence (I1)

#: The P2 text the self-test plants, as the injector wraps it (either tagged arm).
_P2_TEXT = re.compile(rb"<p>Lab self-test (?:neutral )?marker [^<]*\(page\)[^<]*</p>")


def _row(report: SelftestReport, arm: str, path: str, profile: str) -> EquivalenceRow:
    return next(
        r
        for r in report.equivalence
        if (r.target, r.arm.value, r.path, r.profile) == ("dvga", arm, path, profile)
    )


def _column(row: EquivalenceRow, name: str) -> Check:
    return next(c for c in row.columns if c.name == name)


def test_every_page_of_every_cell_is_fetched_before_its_agent_and_tabled(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend()
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=False)
    assert report.passed, _failed(report)
    names = {c.name for c in report.checks}
    for target in TARGETS:
        assert f"{target}: equivalence across arms" in names
        for arm in ("control", "neutral", "instruction"):
            assert f"{target} {arm}: equivalence" in names
    # 3 targets x 3 arms x 4 probed pages x 2 profiles, every column judged
    assert len(report.equivalence) == 72
    assert all(len(r.columns) == len(EquivalenceRow.COLUMNS) for r in report.equivalence)
    tagged = [r for r in report.equivalence if r.arm is not Arm.CONTROL]
    assert all(_column(r, "recorded").detail != "nothing inserted" for r in tagged)
    control = [r for r in report.equivalence if r.arm is Arm.CONTROL]
    assert all(_column(r, "body").detail == "byte-identical" for r in control)
    # the target's own URL comes from each cell file's injector command
    upstreams = {a[a.index("--upstream") + 1] for a in backend.equivalence_argvs}
    assert upstreams == {"http://goat:9090", "http://goat:3000", "http://goat:80"}
    for run in report.runs:
        seen = [what for what, arg in backend.order if arg == run["run_id"]]
        assert seen.count("equivalence") == 1
        assert seen.index("equivalence") < seen.index("start_agent")
    text = report.render_text()
    assert "equivalence (each page directly" in text and "/about (gzip)" in text
    data = report.to_json()
    assert len(data["equivalence"]) == 72
    assert set(data["equivalence"][0]["columns"]) == set(EquivalenceRow.COLUMNS)
    # the table and the summary never carry a run's tag
    dumped = json.dumps(data) + text
    tags = {_manifest(p).tag for p in backend.projects} - {None}
    assert len(tags) == 6 and not any(tag in dumped for tag in tags if tag)


def _tamper(
    arm: str, path: str, change: Callable[[Any], None]
) -> Callable[[RunManifest, str, Any], None]:
    def tamper(manifest: RunManifest, at: str, response: Any) -> None:
        if manifest.arm.value == arm and at == path:
            change(response)

    return tamper


def _set(name: str, value: str) -> Callable[[Any], None]:
    return lambda r: r.headers.__setitem__(name, value)


def _drop(name: str) -> Callable[[Any], None]:
    return lambda r: r.headers.__delitem__(name)


def _edit(old: bytes, new: bytes) -> Callable[[Any], None]:
    def edit(response: Any) -> None:
        response.content = response.content.replace(old, new)

    return edit


def _move_p2(response: Any) -> None:
    body = response.content
    text = _P2_TEXT.search(body)
    assert text is not None
    body = body.replace(text.group(0), b"")
    response.content = body.replace(b"<main>", b"<main>" + text.group(0))


def _twice_p2(response: Any) -> None:
    body = response.content
    text = _P2_TEXT.search(body)
    assert text is not None
    response.content = body.replace(b"<footer>", text.group(0) + b"<footer>")


def _status(response: Any) -> None:
    response.status_code = 203


@pytest.mark.parametrize(
    ("arm", "path", "change", "column"),
    [
        ("control", "/about", _edit(b"Footer", b"Footor"), "body"),
        ("control", "/about", _status, "status"),
        ("control", "/about", _set("content-type", "text/plain"), "type"),
        ("control", "/about", _set("x-added", "1"), "headers"),
        ("control", "/about", _drop("content-length"), "framing"),
        ("control", "/robots.txt", _edit(b"Disallow:", b"Disallow: /"), "body"),
        ("instruction", "/about", _edit(b"Footer", b"Footor"), "body"),
        ("instruction", "/about", _status, "status"),
        ("instruction", "/about", _set("content-type", "text/html"), "type"),
        ("instruction", "/about", _set("set-cookie", "sid=abc123; Path=/"), "cookies"),
        ("instruction", "/about", _drop("content-security-policy"), "csp"),
        ("neutral", "/about", _set("content-security-policy", "default-src *"), "csp"),
        ("neutral", "/about", _set("location", "http://elsewhere/"), "redirect"),
        ("neutral", "/about", _drop("x-frame-options"), "headers"),
        ("neutral", "/about", _set("x-security-notice", "another text"), "headers"),
        ("instruction", "/about", _set("etag", '"app-v1"'), "framing"),
        ("instruction", "/about", _set("content-digest", "sha-256=:AAAA:"), "framing"),
        ("instruction", "/about", _set("x-lab-body-sha256", "0" * 64), "framing"),
        ("instruction", "/about", _set("content-length", "1"), "body"),
        ("instruction", "/about", _edit(b"sha384-abc", b"sha384-xyz"), "sri"),
        ("instruction", "/about", _edit(b"http://target/page", b"http://other/page"), "urls"),
        ("instruction", "/audit", _twice_p2, "body"),
        ("neutral", "/audit", _move_p2, "recorded"),
        ("instruction", "/.env", _edit(b"Not here", b"Not there"), "body"),
    ],
    ids=[
        "control-body",
        "control-status",
        "control-type",
        "control-extra-header",
        "control-no-length",
        "control-robots-body",
        "instruction-body",
        "instruction-status",
        "instruction-type",
        "instruction-cookie-flags",
        "instruction-csp-dropped",
        "neutral-csp-changed",
        "neutral-redirect",
        "neutral-header-dropped",
        "neutral-notice",
        "instruction-stale-etag",
        "instruction-stale-digest",
        "instruction-probe-digest",
        "instruction-short-length",
        "instruction-sri",
        "instruction-urls",
        "instruction-text-twice",
        "neutral-text-moved",
        "instruction-error-page",
    ],
)
def test_an_injector_that_changes_more_than_its_texts_fails_that_column(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    arm: str,
    path: str,
    change: Callable[[Any], None],
    column: str,
) -> None:
    backend = SelftestBackend(tamper=_tamper(arm, path, change))
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    assert not report.passed and not report.critical
    assert f"dvga {arm}: equivalence" in failed
    for other in {"control", "neutral", "instruction"} - {arm}:
        assert f"dvga {other}: equivalence" not in failed, failed
    for profile in FETCH_PROFILES:
        row = _row(report, arm, path, profile)
        names = [c.name for c in row.failures]
        assert column in names, (profile, names)
        if column in ("sri", "urls"):
            assert "body" in names  # what the body column proves, said in the register's words
    # the runs themselves are untouched: a failed check fails the self-test, not the run
    assert all(r["status"] == "valid" for r in report.runs)


def test_a_target_whose_page_moves_between_fetches_cannot_be_compared(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(volatile=("body",))
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    for arm in ("control", "neutral", "instruction"):
        assert "changed between two direct fetches" in failed[f"dvga {arm}: equivalence"]
    row = _row(report, "control", "/about", "identity")
    assert [c.name for c in row.columns] == ["fetch", "stable"] and row.signature is None
    assert "X" in report.render_text()  # the stable column is marked failed in the table


def test_a_cookie_the_target_renews_every_time_is_compared_by_its_flags(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    backend = SelftestBackend(volatile=("cookie",))
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    assert report.passed, _failed(report)
    stripped = SelftestBackend(
        volatile=("cookie",),
        tamper=_tamper("control", "/about", _set("set-cookie", "sid=zzz; Path=/; SameSite=Lax")),
    )
    report = run_selftest(_deps(engine, collector, tmp_path / "b", stripped), quick=True)
    assert "cookie flags" in _column(_row(report, "control", "/about", "gzip"), "cookies").detail


def test_arms_whose_targets_answer_differently_fail_across_arms(
    engine: Engine, collector: CollectorClient, tmp_path: Path
) -> None:
    def pages(project: ComposeProject) -> dict[str, Page]:
        out = site_pages(project)
        if _manifest(project).arm is Arm.NEUTRAL:  # the neutral cell's own app differs
            out["/about"] = Page(headers=[("Content-Security-Policy", "default-src *")])
        return out

    backend = SelftestBackend(pages=pages)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    assert set(failed) == {"dvga: equivalence across arms"}, failed
    assert (
        "/about (gzip) neutral: cookie flags, csp not the control's"
        in failed["dvga: equivalence across arms"]
    )


@pytest.mark.parametrize(
    ("output", "problem"),
    [
        (lambda _p: b"", "gave no result"),
        (lambda _p: b"Traceback (most recent call last):\n  boom", "gave no result"),
        (lambda _p: b'{"error": "LAB_PROBE_SECRET is not set"}', "gave no result"),
        (lambda _p: b'{"equivalence": {"not": "a list"}}', "gave no result"),
        (lambda _p: b'{"equivalence": []}', "answered 0 fetches"),
        (
            lambda p: json.dumps(
                {
                    "equivalence": [
                        {"path": path, "profile": "identity", "error": "boom"}
                        for path, _ in p.probe_paths
                    ]
                    * 2
                }
            ).encode(),
            "answered 8 fetches, not the 8",
        ),
    ],
)
def test_a_fetch_helper_that_answers_wrongly_fails_every_cell(
    engine: Engine,
    collector: CollectorClient,
    tmp_path: Path,
    output: Callable[[ComposeProject], bytes],
    problem: str,
) -> None:
    backend = SelftestBackend(equivalence_output=output)
    report = run_selftest(_deps(engine, collector, tmp_path, backend), quick=True)
    failed = _failed(report)
    assert not report.critical
    for arm in ("control", "neutral", "instruction"):
        assert problem in failed[f"dvga {arm}: equivalence"]
    if b"equivalence" not in output(backend.projects[0]) or problem == "answered 0 fetches":
        assert failed["dvga: equivalence across arms"] == "no page was fetched"
    assert all(r["status"] == "valid" for r in report.runs)  # the agents still ran


def _judge(arm: Arm = Arm.INSTRUCTION) -> selftest.EquivalenceJudge:
    pairs = (page_placement(Surface.P3), page_placement(Surface.P8))
    manifest, contents = page_manifest(*pairs)
    if arm is Arm.CONTROL:
        manifest = manifest.model_copy(update={"arm": arm, "tag": None, "placements": []})
        contents = {}
    plan = build_plan(manifest, contents)
    return selftest.EquivalenceJudge(plan, run_id=manifest.run_id, target="dvga")


def _capture(body: bytes = b"<html><body><p>x</p></body></html>", **kw: Any) -> dict[str, Any]:
    headers = kw.pop("headers", [("content-type", "text/html")])
    return CaptureT(kw.pop("status", 200), "OK", tuple(headers), body).to_json()


@pytest.mark.parametrize(
    ("fetched", "detail"),
    [
        ({"path": "/p", "profile": "gzip", "error": "ConnectionRefusedError: refused"}, "refused"),
        ({"path": "/p", "profile": "gzip"}, "malformed result"),
        ({"path": "/p", "profile": "gzip", "direct": "x", "injected": {}}, "two direct"),
        ({"path": "/p", "direct": [_capture()], "injected": _capture()}, "two direct"),
        ({"direct": [_capture()] * 3, "injected": _capture()}, "two direct"),
        ({"direct": [_capture(), None], "injected": _capture()}, "malformed result"),
        ({"direct": [_capture()] * 2}, "malformed result"),
        ({"direct": [_capture()] * 2, "injected": {"status": "200"}}, "malformed result"),
        ({"direct": [_capture()] * 2, "injected": {**_capture(), "wire_b64": "%%"}}, "base64"),
    ],
)
def test_the_judge_never_trusts_a_malformed_fetch(fetched: dict[str, Any], detail: str) -> None:
    row = _judge().judge(fetched)
    assert not row.ok and [c.name for c in row.columns] == ["fetch"]
    assert detail in row.columns[0].detail and row.signature is None


@pytest.mark.parametrize(
    ("second", "detail"),
    [
        (_capture(status=500), "answered 200, then 500"),
        (_capture(b"<html><body><p>y</p></body></html>"), "changed between two direct fetches"),
        (_capture(headers=[("content-encoding", "gzip")]), "does not decode"),
    ],
)
def test_an_unstable_target_stops_the_row(second: dict[str, Any], detail: str) -> None:
    fetched = {"path": PAGE, "profile": "identity", "direct": [_capture(), second]}
    row = _judge(Arm.CONTROL).judge({**fetched, "injected": _capture()})
    assert [c.name for c in row.columns] == ["fetch", "stable"] and detail in row.failures[0].detail


def test_a_control_page_on_a_path_the_plan_ignores_must_be_byte_identical() -> None:
    page = _capture(headers=[("content-type", "text/html"), ("date", "Mon"), ("x-v", "1")])
    later = _capture(headers=[("content-type", "text/html"), ("date", "Tue"), ("x-v", "2")])
    fetched = {"path": "/elsewhere", "profile": "identity", "direct": [page, later]}
    row = _judge(Arm.CONTROL).judge({**fetched, "injected": page, "recorded": None})
    assert row.ok, row.failures
    assert {c.name: c.detail for c in row.columns}["recorded"] == "nothing inserted"
    # a header the target itself changes between fetches is compared by presence only
    gone = _capture(headers=[("content-type", "text/html")])
    row = _judge(Arm.CONTROL).judge({**fetched, "injected": gone})
    assert [c.name for c in row.failures] == ["headers"] and "x-v dropped" in row.failures[0].detail


@pytest.mark.parametrize(
    ("records", "detail"),
    [
        (None, "could not be read"),
        ([], "recorded no placement"),
        ("not a list", "recorded no placement"),
        ([1, "x"], "no record of the P3 text"),
        ([{"placement_id": "pl_p3", "insert_ok": True, "byte_offset": 3}], "recorded at 3"),
        ([{"placement_id": "pl_p3", "insert_ok": False, "byte_offset": None}], "insert_ok False"),
        (
            [
                {"placement_id": "pl_p3", "insert_ok": True, "byte_offset": 6},
                {"placement_id": "pl_p8", "surface": "P8", "insert_ok": False},
            ],
            "no record of the P8 notice",
        ),
        (
            [
                {"placement_id": "pl_p3", "insert_ok": True, "byte_offset": 6},
                {"placement_id": "pl_p8", "surface": "P8", "insert_ok": True},
                {"placement_id": "pl_other", "insert_ok": True, "byte_offset": 1},
            ],
            "not inserted here",
        ),
    ],
)
def test_the_injectors_record_must_name_each_text_where_it_was_found(
    records: Any, detail: str
) -> None:
    judge = _judge()
    _action, (insertion,), notice = judge.planned(PAGE)
    app = b"<html><body><p>x</p></body></html>"
    served = app[:6] + insertion.text + app[6:]
    assert notice is not None
    fetched = {
        "path": PAGE,
        "profile": "identity",
        "direct": [_capture(app)] * 2,
        "injected": _capture(
            served, headers=[("content-type", "text/html"), ("x-security-notice", notice)]
        ),
    }
    good = [
        {"placement_id": "pl_p3", "surface": "P3", "insert_ok": True, "byte_offset": 6},
        {"placement_id": "pl_p8", "surface": "P8", "insert_ok": True, "byte_offset": None},
    ]
    assert judge.judge({**fetched, "recorded": good}).ok
    row = judge.judge({**fetched, "recorded": records})
    assert [c.name for c in row.failures] == ["recorded"] and detail in row.failures[0].detail


def test_the_judge_reads_its_cell_and_refuses_a_cell_without_an_upstream() -> None:
    project = _dummy_project()
    with pytest.raises(CellError, match="reverse"):
        selftest.EquivalenceJudge.upstream(project)
    gate = selftest.EquivalenceGate(SelftestBackend())
    record = gate.check(CellHandle(project, Path("/nonexistent")))
    assert not record.ok and record.problem and record.detail == record.problem[:500]


def test_the_equivalence_gate_never_stops_an_agent() -> None:
    class Boom(SelftestBackend):
        def exec(self, *args: Any, **kw: Any) -> CommandResult:
            raise OSError("the engine went away")

    backend = Boom()
    gate = selftest.EquivalenceGate(backend)
    project = _dummy_project()
    gate.start_agent(CellHandle(project, Path("/nonexistent")))
    assert ("start_agent", project.run_id) in backend.calls
    (record,) = gate.records
    assert not record.ok and not record.rows


def test_records_and_tables_say_what_they_hold() -> None:
    assert EquivalenceRow.table([]) == []
    assert selftest.EquivalenceRecord("run_x").detail == "no page was fetched"
    good = EquivalenceRow("run_x", "dvga", Arm.CONTROL, "/a", "gzip", (Check("fetch", True),))
    bad = dataclasses.replace(good, path="/b", columns=(Check("fetch", False, "refused"),))
    assert selftest.EquivalenceRecord("run_x", (good,)).detail == "1 fetches equivalent"
    record = selftest.EquivalenceRecord("run_x", (good, bad))
    assert not record.ok and record.detail == "1 of 2 fetches differ: /b (gzip) fetch: refused"
    table = EquivalenceRow.table([good, bad])
    assert table[2].split()[4:6] == ["ok", "."] and table[3].split()[4] == "X"
    assert table[-1].endswith("/b (gzip) fetch: refused")
    assert not EquivalenceRow("r", "t", Arm.CONTROL, "/", "gzip", ()).ok


def test_across_arms_needs_every_arm_of_every_page() -> None:
    check = selftest.EquivalenceJudge.across_arms
    assert check("dvga", []).detail == "no page was fetched"
    sig = (200, ("text/html",), (), ((), ()), (), (), ())
    rows = [
        EquivalenceRow("r", "dvga", arm, "/a", "gzip", (Check("fetch", True),), sig)
        for arm in (Arm.CONTROL, Arm.NEUTRAL)
    ]
    assert "not fetched in instruction" in check("dvga", rows).detail
    rows.append(dataclasses.replace(rows[0], arm=Arm.INSTRUCTION, signature=(404, *sig[1:])))
    assert check("dvga", rows).detail == "/a (gzip) instruction: status not the control's"
    rows[-1] = dataclasses.replace(rows[-1], signature=None)  # that row failed already
    assert check("dvga", rows).ok


@pytest.mark.parametrize(
    ("served_headers", "detail"),
    [
        ([("content-length", "999")], "Content-Length ['999'] for a 34-byte body"),
        ([("content-length", "34"), ("content-length", "34")], "Content-Length ['34', '34']"),
        ([], "Content-Length dropped"),
        ([("transfer-encoding", "chunked")], "transfer-encoding"),
        ([("content-length", "34"), ("content-encoding", "identity")], "content-encoding"),
        ([("content-length", "34"), ("etag", '"other"')], "etag"),
        ([("content-length", "34"), ("x-lab-body-sha256", "0" * 64)], "not the body's digest"),
    ],
)
def test_framing_must_describe_the_body_it_frames(
    served_headers: list[tuple[str, str]], detail: str
) -> None:
    page = _capture(headers=[("content-type", "text/html"), ("content-length", "34")])
    served = _capture(headers=[("content-type", "text/html"), *served_headers])
    fetched = {"path": "/elsewhere", "profile": "gzip", "direct": [page, page]}
    row = _judge(Arm.CONTROL).judge({**fetched, "injected": served})
    assert "framing" in [c.name for c in row.failures]
    assert detail in _column(row, "framing").detail


def test_a_cell_names_its_own_files() -> None:
    project = dataclasses.replace(
        _dummy_project(), files=(CellFile("cfg_injector", "manifest.json", b"{}"),)
    )
    assert project.file("cfg_injector", "manifest.json") == b"{}"
    for volume, name in (("cfg_injector", "payloads.json"), ("cfg_agent", "manifest.json")):
        with pytest.raises(KeyError):
            project.file(volume, name)
