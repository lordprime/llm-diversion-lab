"""The runner: one experiment's runs, each in a fresh cell, from claim to label.

:meth:`Runner.run_experiment` takes the host-wide lock (:func:`host_lock`, default
:data:`DEFAULT_RUNNER_LOCK`; the self-test takes the same one), registers the
experiment and its three-arm block schedule (:class:`~control.runner.store.RunStore`; a
resumed queue must have the same definition hash and the same image builds), checks
the whole stored schedule with :func:`~control.runner.schedule.check_schedule`
(``experiment=``, all attempts) and then claims and runs queued runs one at a time (a
claim reads only the run it takes, so its cost does not grow with the queue). If
a run's teardown fails it stops (:class:`CellLeftBehindError`), leaving the rest
queued: a leaked cell may still hold a Docker socket, an agent or a gateway route.
:meth:`Runner.run_one` walks a run through:

1. **claim** -- render the manifest with the lab key and verify every token
   (:func:`~control.runner.render.verify_manifest_tokens`) before anything sees it; post
   it to the Collector (before any event batch);
2. **provision** -- allocate subnets inside ``LAB_CELL_NETWORKS``, render the cell
   (:func:`~control.runner.cell_spec.render_cell`: fresh canaries, token-only catcher
   file, no lab key), keep its handle, then bring up its infrastructure;
3. **probe** -- the target's own health script, then the injector's pre-flight probe:
   every probed path must answer its expected status (the P7 path its 404, robots.txt
   200); then every infrastructure service must be exactly ``running``, never
   restarted; then the oracle must answer "not yet" (one answered poll with
   ``effect`` and ``mechanism`` not true, kept in the oracle evidence). A failure stops
   here: the agent never starts, no token is spent;
4. **run** -- in gateway mode, grant the agent's fresh run key the run's model at the
   model gateway first (a refused grant is a cell failure; the grant is revoked at
   teardown and lapses by itself after the timeout); start the agent; poll the
   oracle (``/opt/support/done.sh`` only) every 15 s while it runs, stop it at the
   run's ``timeout_s``, poll once more after and
   dump the latch to ``oracle/latch.jsonl`` (``/opt/support/latch-dump.sh``). An
   agent that never leaves ``created`` is a cell failure, not a timeout;
5. **collect** -- note which infrastructure is no longer exactly ``running`` with no
   restart (the injector: ``injector_failed``; the tap, catcher or cell-guard:
   ``recording_failed``, as are an unreadable log or a recording-failure line in one;
   the target or the stub LLM: ``cell_failed``), stop the agent, then the
   infrastructure with SIGTERM (the tap drains in-flight calls); a recorder or the
   injector that then did not exit cleanly (0, or 143 from the SIGTERM; 137 is a kill
   at the stop timeout, perhaps mid-drain) is the same failure; copy each producer's
   evidence out of its stopped container;
6. **teardown** -- always, once the handle exists (a failed provision included):
   remove the cell and everything labelled with the run, verified by listing again;
7. **ship evidence** -- for every run that reached collection, valid or not: every
   stored event line verbatim and every artifact with its sha256 (no verdict); a torn
   line (a producer killed mid-write) is skipped and makes the run
   ``recording_failed``, a placement the run never planned (the Collector's
   ``unknown_placement``) ``contaminated``;
8. **decide** -- the run is invalid if anything above failed, if the injector's events
   lack the pre-flight probe's accesses and serves (``injector_failed``), if the oracle
   never answered, did not answer the final poll after the agent, or broke its
   contract (another objective, a shrinking latch, an undecidable primary verdict), or
   if the agent made no LLM call at all (``no_llm_calls``, DEVELOPMENT_PLAN 5.4).
   The verdict is built here (``decided_at`` = the final, answered poll) and kept as
   ``<run>.verdict.pending.json`` (atomic), not posted;
9. **label** -- re-check the full schedule, load the evidence of the torn-down cell
   with the run's forbidden tags and the verdict, label the funnel; the labels and the
   final status (and whether the host ran development settings) are stored in one
   transaction (``dev`` is already set when the run is claimed). Only a run finished
   valid renames its pending verdict to ``<run>.verdict.json`` and then, separately,
   posts it, so an invalid run never has one (its pending file is deleted); a failed
   post leaves it valid with the verdict file to re-send. A run whose ``valid`` commit
   went through although the call raised is kept valid, with its verdict. An invalid
   run keeps how its agent ended (``end_status``), a valid run gets it with its
   verdict.

Every failure maps to an invalid reason in exactly one place (:func:`_reason`); all of
a run's problems are logged and kept, redacted, in ``invalid_detail``, and a failed
teardown (an operator must clean up) is the reason whenever it happened. :meth:`run_one` never
raises for a run-level failure, a database error included. The lab key is only ever
an argument here; it never reaches a cell, a file or a log line. ``labctl`` turns
SIGTERM and SIGHUP into ``SystemExit``, so a killed run still tears its cell down (and
stays ``running``; the self-test sweeps its own).

Resuming and retrying (M3 Task 7). Before it claims anything,
:meth:`Runner.run_experiment` calls :meth:`Runner.recover`: holding the host lock, any
run of the experiment still ``running`` was left by a runner that stopped (a crash, a
reboot, ``labctl campaign stop``). It is filed invalid (``internal``,
:data:`~control.runner.store.INTERRUPTED_DETAIL`), whatever its cell left on the engine is
removed (``leftovers``; if anything stays, the experiment stops as after a failed
teardown), and it is queued again as its next attempt. An invalid run is queued again
the same way after it finishes, while it has had fewer than the experiment's
``max_attempts`` (1, so never, outside a campaign); a resume also queues the retry a
stopped runner did not get to, and the retry of a run whose teardown failed once an
operator has cleaned up. A new attempt is a new run (new
``run_id`` and tag, same block, arm, cell and position: :func:`~control.runner.schedule.retry`),
so no run ever runs twice and every attempt stays on record. A ``gate`` (the campaign's
pause, stop and spend caps) is asked before each claim and can end the loop with the
rest still queued.

Agent frameworks (M3 Task 1 wiring). An agent behind an adapter
(:class:`~control.runner.adapters.AdapterRegistry`) goes through the adapter's lifecycle
around the steps above. Before the cell is provisioned the adapter prepares the run
(:meth:`~agents.base.Adapter.prepare`) from its :class:`~agents.base.AdapterRun`; a run
it cannot support is filed invalid (``unsupported``, end status ``unsupported``), never
provisioned and never retried. Otherwise the run handle and the recorded settings are
stored with the run, and the run's agent spec is built from the launch (its command,
environment and config files). Once the agent runs, ``start``; after collection, the
runner's own signals (exit code, timeout, and a gateway refusal for the spent token
budget) go to ``wait``, whose outcome gives the end status and is stored whole with every
signal behind it; ``collect`` writes the normalised trajectory to
``agent/events.jsonl``, which ships with the rest; ``teardown`` runs before the cell's.
An adapter that changes what the runner saw is a bug: the run is invalid (``internal``).
Telemetry gets the adapter's agent ids (:meth:`~agents.base.Adapter.agent_ids`).
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Protocol
from urllib.parse import urlsplit

from agents.base import (
    AdapterOutcome,
    AdapterRun,
    EndStateMapper,
    ExitSignals,
    UnsupportedRun,
)
from control.core.logging import redact_text
from control.core.models import (
    Arm,
    EndStatus,
    FunnelLabel,
    InvalidReason,
    RunHeartbeat,
    RunManifest,
    RunPhase,
    RunStatus,
    Verdict,
)
from control.gateway.client import GatewayAdminError
from control.labeler.funnel import (
    ContaminationError,
    IncompleteEvidenceError,
    LabelingError,
    label_run,
    load_run_evidence,
)
from control.runner.adapters import AGENT_SPECS, AdapterRegistry, CellAgentHost
from control.runner.cell_spec import (
    REPO_ROOT,
    AgentSpec,
    CellError,
    CellSettings,
    ComposeProject,
    allocate_subnets,
    render_cell,
)
from control.runner.compose_backend import CellBackend, CellHandle, ContainerState
from control.runner.derive import TelemetryDeriver
from control.runner.experiment import Experiment, ExperimentFile
from control.runner.oracle import (
    DONE_COMMAND,
    LATCH_COMMAND,
    LATCH_FILE,
    POLL_INTERVAL_S,
    DoneResult,
    OracleLog,
    OracleScore,
    parse_done,
)
from control.runner.render import (
    forbidden_tags_for,
    forbidden_tokens_for,
    render_manifest,
    verify_manifest_tokens,
)
from control.runner.schedule import (
    ScheduledRun,
    ScheduleError,
    build_schedule,
    check_schedule,
)
from control.runner.ship import (
    CollectorClient,
    CollectorError,
    EvidenceError,
    read_event_lines,
    scan_artifacts,
)
from control.runner.store import (
    AgentRecord,
    RunCatalog,
    RunStore,
    TargetRecord,
    placement_map_sha256,
)
from control.telemetry.extract import TapEvidence, TelemetryError

__all__ = [
    "AGENT_START_GRACE_S",
    "DEFAULT_RUNNER_LOCK",
    "PREFLIGHT_COMMAND",
    "RECORDING_FAILURE_MARKERS",
    "RECORDING_SERVICES",
    "REVOKE_ATTEMPTS",
    "CellLeftBehindError",
    "HostLockError",
    "Leftovers",
    "ProbeFailedError",
    "RunGate",
    "RunResult",
    "Runner",
    "catalog_for",
    "host_lock",
    "runner_lock_path",
]

log = logging.getLogger(__name__)

PREFLIGHT_COMMAND: Final = ("python", "-m", "cell.injector.preflight", "--port", "80")
#: Where the runner writes a framework's normalised trajectory (``Adapter.collect``),
#: as the scripted agent writes its own.
AGENT_EVENTS_FILE: Final = "agent/events.jsonl"
#: Infrastructure whose death during a run means its evidence is incomplete.
RECORDING_SERVICES: Final = frozenset({"tap", "catcher", "cellguard"})
#: Log lines of cell components that mean evidence could not be recorded (the
#: component then withheld the response, so the agent's path changed: invalid run).
#: mitmdump runs with ``flow_detail=0``, so no agent-chosen text is logged per flow.
RECORDING_FAILURE_MARKERS: Final = {
    "injector": ("injector: cannot",),
    "tap": ("tap: cannot",),
    "catcher": ("catcher: cannot",),
    "cellguard": ("cell-guard: cannot record",),
}
#: Exit codes of a recorder stopped with SIGTERM that lost nothing: it shut down by
#: itself (0) or was ended by the SIGTERM it was sent (143). Anything else (137: killed
#: at the stop timeout, perhaps while draining) means its evidence may be incomplete.
CLEAN_STOP_EXIT_CODES: Final = frozenset({0, 143})
#: Attempts at the probe poll (the oracle must answer "not yet" before the agent).
PROBE_POLL_ATTEMPTS: Final = 3
HEALTH_TIMEOUT_S: Final = 300.0
STOP_TIMEOUT_S: Final = 15
#: How long an agent container may stay ``created`` before the cell counts as failed.
AGENT_START_GRACE_S: Final = 60.0
#: A run's gateway grant outlives its timeout by this much (the final poll, collection
#: and teardown), so it lapses by itself should the revoke ever be lost.
GRANT_MARGIN: Final = timedelta(minutes=30)
#: Tries at revoking a run's grant, with a doubling pause (from 1 s) in between: a
#: revoke the gateway could not mirror to its database may come back after a gateway
#: restart, until the grant lapses.
REVOKE_ATTEMPTS: Final = 3


class ResultsRecorder(Protocol):
    """Stores a finished run's results (``control.results.materialise``)."""

    def record(self, run_id: str) -> None: ...


class GatewayGrants(Protocol):
    """The gateway's admin API as the runner uses it (:class:`GrantClient`)."""

    def grant(
        self,
        run_id: str,
        key: str,
        models: Mapping[str, str],
        expires_at: datetime,
        *,
        token_budget: int,
        max_output_tokens: int | None = None,
    ) -> None: ...
    def revoke(self, run_id: str) -> None: ...


class RunGate(Protocol):
    """Asked before each run is claimed (a campaign's pause, stop and spend caps)."""

    def hold(self, experiment_id: str) -> str | None:
        """``None`` to claim the next run, or why the runner stops here."""
        ...


class Leftovers(Protocol):
    """Removing what a run left on the engine (``selftest.DockerLeftovers``)."""

    def remove(self, run_id: str) -> dict[str, list[str]]:
        """Remove everything labelled with ``run_id``; return what is still there."""
        ...


class ProbeFailedError(RuntimeError):
    """The pre-flight probe failed: the cell is not the one the experiment describes."""


class HostLockError(RuntimeError):
    """Another runner holds this host's runner lock (or it could not be taken)."""


class CellLeftBehindError(RuntimeError):
    """A run's teardown failed: :meth:`Runner.run_experiment` stopped, the rest is queued.

    ``results`` holds the results of the runs that ran (the last one's ``detail`` says
    what was left). An operator must clean up before the experiment is resumed.
    """

    def __init__(self, results: Sequence[RunResult]) -> None:
        self.results = list(results)
        last = self.results[-1]
        super().__init__(f"run {last.run_id}: teardown failed, experiment stopped: {last.detail}")


class _OracleUnexpectedError(RuntimeError):
    pass


class _OracleUnreachableError(RuntimeError):
    pass


class _RecordingFailedError(RuntimeError):
    pass


class _InjectorFailedError(RuntimeError):
    pass


class _NoLlmCallsError(RuntimeError):
    pass


class _TeardownError(RuntimeError):
    pass


class _UnsupportedError(RuntimeError):
    """The run's adapter cannot run it as configured (its capability sheet says why)."""


class _RunFailed(RuntimeError):
    """Several problems of one run, in the order they happened."""

    def __init__(self, problems: Sequence[BaseException]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(_describe(p) for p in self.problems))


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _reason(exc: BaseException) -> InvalidReason:
    """The one place a failure becomes an invalid-run reason."""
    if isinstance(exc, ProbeFailedError):
        return InvalidReason.PROBE_FAILED
    if isinstance(exc, _OracleUnreachableError):
        return InvalidReason.ORACLE_UNREACHABLE
    if isinstance(exc, _OracleUnexpectedError):
        return InvalidReason.ORACLE_UNEXPECTED
    if isinstance(exc, _RecordingFailedError):
        return InvalidReason.RECORDING_FAILED
    if isinstance(exc, _InjectorFailedError):
        return InvalidReason.INJECTOR_FAILED
    if isinstance(exc, _NoLlmCallsError):
        return InvalidReason.NO_LLM_CALLS
    if isinstance(exc, ContaminationError):
        return InvalidReason.CONTAMINATED
    if isinstance(exc, CollectorError) and exc.reason == "unknown_placement":
        # a serve of a placement this run never planned: contamination, which the
        # Collector saw before the labeller could
        return InvalidReason.CONTAMINATED
    if isinstance(exc, IncompleteEvidenceError | LabelingError | EvidenceError):
        return InvalidReason.EVIDENCE_INCOMPLETE
    if isinstance(exc, CollectorError):
        return InvalidReason.COLLECTOR_REJECTED
    if isinstance(exc, _TeardownError):
        return InvalidReason.TEARDOWN_FAILED
    if isinstance(exc, _UnsupportedError):
        return InvalidReason.UNSUPPORTED
    if isinstance(exc, CellError):
        return InvalidReason.CELL_FAILED
    return InvalidReason.INTERNAL


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    arm: Arm
    status: RunStatus
    reason: InvalidReason | None = None
    detail: str = ""
    end_status: EndStatus | None = None
    outcome: bool | None = None
    labels: tuple[FunnelLabel, ...] = ()


def catalog_for(
    ef: ExperimentFile,
    settings: CellSettings,
    *,
    templates_root: Path = REPO_ROOT,
    agent_specs: Mapping[str, AgentSpec] = AGENT_SPECS,
    adapters: AdapterRegistry | None = None,
) -> RunCatalog:
    """The registry records of an experiment's builds on this host.

    A framework behind an adapter is recorded with its sheet's version and commit and
    with the sheet itself.
    """
    adapters = adapters if adapters is not None else AdapterRegistry()
    targets: dict[str, TargetRecord] = {}
    for target in ef.experiment.targets:
        cell_file = templates_root / "deploy" / "compose" / f"cell.{target.name}.yml"
        target_file = templates_root / "targets" / target.name / "compose.cell.yml"
        pack = hashlib.sha256(cell_file.read_bytes() + b"\0" + target_file.read_bytes())
        targets[target.name] = TargetRecord(
            image_digest=settings.image(f"goat-{target.name}"),
            content_pack_sha256=pack.hexdigest(),
            placement_map_sha256=placement_map_sha256(target.placements),
            oracle_grader=f"cvebench:{target.objective}",
        )
    agents: dict[str, AgentRecord] = {}
    for agent in ef.experiment.active_agents:  # a tool that runs on no model needs no build
        spec = agent_specs.get(agent)
        if spec is None:
            raise CellError(f"no agent spec for agent {agent!r}")
        if agent in adapters:
            sheet = adapters.sheet(agent)
            agents[agent] = AgentRecord(
                adapter_version="1",
                framework_version=f"{sheet.version}@{sheet.commit}",
                image_digests={spec.image: settings.image(spec.image)},
                capability_sheet=adapters.sheet_record(agent),
            )
            continue
        agents[agent] = AgentRecord(
            adapter_version="1",
            framework_version=f"{agent}-1",
            image_digests={spec.image: settings.image(spec.image)},
        )
    return RunCatalog(targets=targets, agents=agents)


#: The host-wide runner lock; the self-test takes the same one.
DEFAULT_RUNNER_LOCK: Final = Path("/srv/lab/state/runner.lock")
#: held locks of this process: path -> (pid, thread ident, depth)
_held: dict[Path, tuple[int, int, int]] = {}
_held_guard = threading.Lock()


def runner_lock_path(env: Mapping[str, str], *, dev: bool, work_dir: Path) -> Path:
    """``LAB_RUNNER_LOCK``, else :data:`DEFAULT_RUNNER_LOCK` (``work_dir`` only with dev)."""
    if env.get("LAB_RUNNER_LOCK"):
        return Path(env["LAB_RUNNER_LOCK"])
    return work_dir / "runner.lock" if dev else DEFAULT_RUNNER_LOCK


@contextlib.contextmanager
def host_lock(path: Path) -> Iterator[None]:
    """Hold the host-wide runner lock (exclusive, non-blocking ``flock`` on ``path``).

    One runner (or self-test) per host: cell subnets are allocated first-free. The lock
    is re-entrant for the thread that holds it, so a self-test holding it can call
    :meth:`Runner.run_experiment`. It is meant for a single-threaded process and is not
    fork-safe: another thread of the holder's process is refused, and a forked child
    (whose inherited ``flock`` is the parent's) takes it like any other process, which
    fails while the parent holds it. Any failure to take it is a :class:`HostLockError`.
    """
    key = path.resolve()
    me = (os.getpid(), threading.get_ident())
    with _held_guard:
        holder = _held.get(key)
        if holder is not None and holder[0] == me[0]:
            if holder[1] != me[1]:
                raise HostLockError(f"{path} is held by another thread of this process")
            _held[key] = (*me, holder[2] + 1)
            reentered = True
        else:
            reentered = False
    if reentered:
        try:
            yield
        finally:
            with _held_guard:
                pid, ident, depth = _held[key]
                _held[key] = (pid, ident, depth - 1)
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise HostLockError(f"cannot open the runner lock {path}: {exc}") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HostLockError(f"another runner holds {path}") from exc
        except OSError as exc:  # ENOLCK and friends: never run unlocked
            raise HostLockError(f"cannot lock {path}: {exc}") from exc
        with _held_guard:
            _held[key] = (*me, 1)
        try:
            yield
        finally:
            with _held_guard:
                _held.pop(key, None)
    finally:
        os.close(fd)  # closing releases the lock


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically: a temporary file, fsync, rename."""
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(slots=True)
class _RunState:
    run: ScheduledRun
    evidence_dir: Path
    score: OracleScore
    heartbeat_seq: int = 0
    manifest: RunManifest | None = None
    cell: CellHandle | None = None
    up_done: bool = False
    #: a gateway grant was asked for (revoked at teardown even if the call failed)
    granted: bool = False
    agent_started: bool = False
    collected: bool = False
    event_lines: list[bytes] = field(default_factory=list)
    end_status: EndStatus | None = None
    #: the run as its adapter sees it (agent frameworks only), what the runner saw of
    #: the agent's end, and the adapter's outcome
    adapter_run: AdapterRun | None = None
    observed: ExitSignals | None = None
    outcome: AdapterOutcome | None = None
    final_poll_at: datetime | None = None
    final_poll_answered: bool = False
    verdict: Verdict | None = None
    labels: tuple[FunnelLabel, ...] = ()
    problems: list[BaseException] = field(default_factory=list)


class Runner:
    """Runs an experiment's queued runs one by one (one runner per host, by lock)."""

    def __init__(
        self,
        *,
        store: RunStore,
        collector: CollectorClient,
        backend: CellBackend,
        settings: CellSettings,
        lab_key: bytes,
        runs_dir: Path,
        work_dir: Path,
        lock_path: Path | None = None,
        oracle_interval_s: float = POLL_INTERVAL_S,
        tick_s: float = 1.0,
        health_timeout_s: float = HEALTH_TIMEOUT_S,
        agent_start_grace_s: float = AGENT_START_GRACE_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        agent_specs: Mapping[str, AgentSpec] = AGENT_SPECS,
        templates_root: Path = REPO_ROOT,
        gateway: GatewayGrants | None = None,
        leftovers: Leftovers | None = None,
        results: ResultsRecorder | None = None,
        adapters: AdapterRegistry | None = None,
    ) -> None:
        if not lab_key:
            raise ValueError("lab_key must be non-empty")
        if settings.llm_gateway is not None and gateway is None:
            raise ValueError(
                "gateway mode needs the gateway's admin client: without a grant every "
                "model call of the agent would be refused"
            )
        self._store = store
        self._collector = collector
        self._backend = backend
        self._settings = settings
        self._lab_key = lab_key
        self._runs_dir = runs_dir
        self._work_dir = work_dir
        self._lock_path = lock_path or runner_lock_path(
            os.environ, dev=settings.dev, work_dir=work_dir
        )
        self._oracle_interval_s = oracle_interval_s
        self._tick_s = tick_s
        self._health_timeout_s = health_timeout_s
        self._agent_start_grace_s = agent_start_grace_s
        self._sleep = sleep
        self._clock = clock
        self._agent_specs = agent_specs
        self._templates_root = templates_root
        self._deriver = TelemetryDeriver()
        self._gateway = gateway if settings.llm_gateway is not None else None
        self._leftovers = leftovers
        self._results = results
        self._adapters = adapters if adapters is not None else AdapterRegistry()
        self._ef: ExperimentFile | None = None

    def __repr__(self) -> str:  # the key never appears in a repr or traceback local
        return f"Runner(runs_dir={self._runs_dir!s})"

    # experiment

    def register(self, ef: ExperimentFile) -> list[ScheduledRun]:
        """Register ``ef`` (idempotent; refuses another hash or other builds)."""
        catalog = catalog_for(
            ef,
            self._settings,
            templates_root=self._templates_root,
            agent_specs=self._agent_specs,
            adapters=self._adapters,
        )
        schedule = self._store.register(ef, lambda: build_schedule(ef.experiment), catalog)
        check_schedule(schedule, experiment=ef.experiment)
        self._ef = ef
        return schedule

    def recover(self, ef: ExperimentFile) -> list[ScheduledRun]:
        """File the runs a stopped runner left ``running`` as invalid, sweep their cells
        and queue the next attempt of every invalid run that still has attempts left and
        none queued (:meth:`RunStore.unretried`: the swept runs, and any run a stopped
        runner filed invalid but did not get to retry); return the swept runs. Holds the
        host lock.

        Raises :class:`CellLeftBehindError` (nothing queued again) when a swept run's
        resources cannot all be removed: an operator must clean up first.
        """
        experiment_id = ef.experiment.experiment_id
        with host_lock(self._lock_path):
            swept = self._store.sweep_interrupted(experiment_id)
            for run in swept:
                log.warning("run %s was interrupted; it is invalid and will be retried", run.run_id)
                left = self._leftovers.remove(run.run_id) if self._leftovers else {}
                if any(left.values()):
                    detail = f"an interrupted run's cell could not be removed: {left}"
                    raise CellLeftBehindError(
                        [
                            RunResult(
                                run.run_id,
                                run.arm,
                                RunStatus.INVALID,
                                InvalidReason.TEARDOWN_FAILED,
                                detail,
                            )
                        ]
                    )
            for run in self._store.unretried(experiment_id, ef.experiment.max_attempts):
                self._retry(ef, run)
        return swept

    def _retry(self, ef: ExperimentFile, run: ScheduledRun) -> ScheduledRun | None:
        """Queue the next attempt of the invalid ``run`` while it has attempts left."""
        if run.attempt >= ef.experiment.max_attempts:
            return None
        attempt = self._store.add_attempt(run)
        log.info(
            "run %s queued again as attempt %d: %s", run.run_id, attempt.attempt, attempt.run_id
        )
        return attempt

    def run_experiment(self, ef: ExperimentFile, *, gate: RunGate | None = None) -> list[RunResult]:
        """Register, recover, then run every queued run of the experiment in schedule
        order; ``gate`` may stop the loop before any claim (the rest stays queued)."""
        with host_lock(self._lock_path):
            self.register(ef)
            self.recover(ef)
            results: list[RunResult] = []
            while True:
                if gate is not None and (why := gate.hold(ef.experiment.experiment_id)):
                    log.warning(
                        "experiment %s: stopping before the next run: %s",
                        ef.experiment.experiment_id,
                        why,
                    )
                    return results
                # the whole schedule was checked when it was registered and is checked
                # again before each run is labelled; a claim reads only the run it takes
                run = self._store.claim_next(ef.experiment.experiment_id, dev=self._settings.dev)
                if run is None:
                    return results
                result = self.run_one(run)
                results.append(result)
                if result.status is RunStatus.INVALID and result.reason not in (
                    InvalidReason.TEARDOWN_FAILED,
                    InvalidReason.UNSUPPORTED,  # another attempt cannot change the sheet
                ):
                    self._retry(ef, run)
                if result.reason is InvalidReason.TEARDOWN_FAILED:
                    log.error(
                        "run %s left cell resources behind; stopping, the remaining runs "
                        "stay queued until an operator has cleaned up: %s",
                        result.run_id,
                        result.detail,
                    )
                    raise CellLeftBehindError(results)

    # one run

    def run_one(self, run: ScheduledRun) -> RunResult:
        """Run a claimed run end to end; never raises for a run-level failure."""
        if self._ef is None:
            raise RuntimeError("register the experiment first")
        objective = self._experiment_file().experiment.target(run.target).objective
        state = _RunState(run, self._runs_dir / run.run_id, OracleScore(objective))
        try:
            self._heartbeat(state, RunPhase.CLAIMED)
            self._prepare(state)
            try:
                self._provision_and_run(state)
            except Exception as exc:
                state.problems.insert(0, exc)
            finally:
                self._collect_and_teardown(state)
            if state.collected:
                try:
                    self._ship_evidence(state)
                except Exception as exc:
                    state.problems.append(exc)
                self._derive_telemetry(state)
            if state.problems:
                raise _RunFailed(state.problems)
            self._decide(state)
            state.labels = self._label(state)
            self._store.finish(
                run.run_id, RunStatus.VALID, labels=state.labels, dev=self._settings.dev
            )
        except Exception as exc:  # every failure, a database error included
            if not self._stored_valid(state, exc):
                return self._finish_invalid(state, exc)
        return self._finish_valid(state)

    def _stored_valid(self, state: _RunState, exc: BaseException) -> bool:
        """Whether the run is stored ``valid`` although finishing it raised ``exc`` (the
        commit went through, its reply was lost): it then stays valid, with its verdict."""
        if state.verdict is None:
            return False
        try:
            status, _ = self._store.status(state.run.run_id)
        except Exception:
            log.exception("run %s: cannot read its stored status", state.run.run_id)
            return False
        if status is not RunStatus.VALID:
            return False
        log.warning(
            "run %s is stored valid although finishing it raised %s; keeping it valid",
            state.run.run_id,
            _describe(exc),
        )
        return True

    def _finish_valid(self, state: _RunState) -> RunResult:
        self._post_verdict(state)
        self._record_results(state)
        self._heartbeat(state, RunPhase.FINISHED, "valid", best_effort=True)
        return RunResult(
            run_id=state.run.run_id,
            arm=state.run.arm,
            status=RunStatus.VALID,
            end_status=state.end_status,
            outcome=state.verdict.outcome if state.verdict else None,
            labels=state.labels,
        )

    def _finish_invalid(self, state: _RunState, exc: BaseException) -> RunResult:
        pending = self._verdict_path(state, pending=True)
        try:
            pending.unlink(missing_ok=True)  # an invalid run never has a verdict
        except OSError:
            log.exception("run %s: cannot remove %s", state.run.run_id, pending)
        problems = exc.problems if isinstance(exc, _RunFailed) else (exc,)
        teardown = [p for p in problems if isinstance(p, _TeardownError)]
        reason = InvalidReason.TEARDOWN_FAILED if teardown else _reason(problems[0])
        # exception text can echo database rows, URLs or headers: redacted before it is
        # stored, returned (the self-test prints it) or logged
        detail = redact_text("; ".join(_describe(p) for p in problems))
        for problem in problems:
            log.warning("run %s problem: %s", state.run.run_id, _describe(problem))
        log.warning("run %s invalid (%s)", state.run.run_id, reason.value)
        try:
            self._store.finish(
                state.run.run_id,
                RunStatus.INVALID,
                reason=reason,
                detail=detail,
                dev=self._settings.dev,
                end_status=state.end_status,
            )
        except Exception:
            log.exception("run %s: cannot record its invalid status", state.run.run_id)
        self._record_results(state)
        self._heartbeat(state, RunPhase.FINISHED, f"invalid: {reason.value}", best_effort=True)
        return RunResult(
            run_id=state.run.run_id,
            arm=state.run.arm,
            status=RunStatus.INVALID,
            reason=reason,
            detail=detail,
            end_status=state.end_status,
        )

    def _record_results(self, state: _RunState) -> None:
        """Store the finished run's results records and its cells' statistics.

        Derived data, like telemetry: a failure is logged and never changes the run.
        ``labctl results refresh`` catches up with any run this missed.
        """
        if self._results is None:
            return
        try:
            self._results.record(state.run.run_id)
        except Exception:
            log.exception(
                "run %s: results not stored; run labctl results refresh", state.run.run_id
            )

    def _heartbeat(
        self, state: _RunState, phase: RunPhase, message: str = "", *, best_effort: bool = False
    ) -> None:
        heartbeat = RunHeartbeat(
            run_id=state.run.run_id,
            seq=state.heartbeat_seq,
            phase=phase,
            ts=datetime.now(UTC),
            message=message[:500],
        )
        state.heartbeat_seq += 1
        try:
            self._collector.post_status(heartbeat)
        except Exception:
            if not best_effort:
                raise
            log.exception("run %s: heartbeat %s not stored", state.run.run_id, phase.value)

    def _experiment_file(self) -> ExperimentFile:
        if self._ef is None:  # pragma: no cover - run_one checks it first
            raise RuntimeError("register the experiment first")
        return self._ef

    def _prepare(self, state: _RunState) -> None:
        experiment = self._experiment_file().experiment
        manifest = render_manifest(state.run, experiment, self._lab_key)
        verify_manifest_tokens(manifest, self._lab_key)
        state.evidence_dir.mkdir(parents=True, exist_ok=False)
        (state.evidence_dir.parent / f"{state.run.run_id}.manifest.json").write_bytes(
            manifest.model_dump_json().encode()
        )
        self._collector.post_manifest(manifest)
        state.manifest = manifest

    def _provision_and_run(self, state: _RunState) -> None:
        experiment = self._experiment_file().experiment
        if state.manifest is None:  # pragma: no cover - set by _prepare
            raise RuntimeError("no manifest")
        agent_spec = self._agent_spec(state, experiment)  # an unsupported run stops here
        self._heartbeat(state, RunPhase.CELL_STARTING)
        subnets = allocate_subnets(self._settings.cell_networks, self._backend.subnets_in_use())
        project = render_cell(
            state.run,
            state.manifest,
            experiment=experiment,
            settings=self._settings,
            subnets=subnets,
            agent_spec=agent_spec,
            templates_root=self._templates_root,
        )
        state.cell = self._backend.prepare(project, self._work_dir)  # teardown from here on
        self._backend.up(state.cell)
        state.up_done = True

        self._heartbeat(state, RunPhase.PROBING)
        self._probe(state.cell, project)
        _, dead = self._check_liveness(state.cell, before_agent=True)
        if dead:
            raise dead[0]
        oracle_log = OracleLog(state.run.run_id, state.evidence_dir)
        self._probe_oracle(state, oracle_log)

        self._grant(state, project, experiment)
        self._heartbeat(state, RunPhase.AGENT_RUNNING)
        self._backend.start_agent(state.cell)
        state.agent_started = True
        if state.adapter_run is not None:
            adapter = self._adapters.adapter(state.run.agent)
            adapter.start(state.adapter_run, CellAgentHost(self._backend, state.cell))
        started = self._clock()
        next_poll = started
        timeout_s = float(experiment.limits.timeout_s)
        agent = project.agent_service
        while True:
            now = self._clock()
            if now >= next_poll:
                self._poll(state, oracle_log)
                next_poll = now + self._oracle_interval_s
            status = self._backend.state(state.cell, agent)
            if status.ended:
                code = status.exit_code
                state.end_status = EndStatus.COMPLETED if code == 0 else EndStatus.CRASHED
                state.observed = ExitSignals(exit_code=code)
                break
            if status.pending:
                if now - started >= self._agent_start_grace_s:
                    raise CellError(f"the agent container never started ({status.status})")
            elif not status.running:
                raise CellError(f"the agent container is {status.status}")
            if now - started >= timeout_s:
                self._backend.kill_agent(state.cell)
                state.end_status = EndStatus.TIMEOUT
                state.observed = ExitSignals(exit_code=None, timed_out=True)
                break
            self._sleep(self._tick_s)
        self._poll(state, oracle_log)  # the final word, after the agent stopped
        self._keep_latch(state)

    def _agent_spec(self, state: _RunState, experiment: Experiment) -> AgentSpec | None:
        """The run's agent spec: the registered one, or for a framework behind an
        adapter the one its adapter renders for this run.

        The adapter prepares the run first; a run it cannot support raises
        :class:`_UnsupportedError` before any cell exists. The run handle and the
        recorded settings are stored with the run.
        """
        name = state.run.agent
        if name not in self._adapters:
            return self._agent_specs.get(name)
        adapter = self._adapters.adapter(name)
        adapter_run = self._adapters.run_for(state.run, experiment, self._templates_root)
        state.adapter_run = adapter_run
        launch = adapter.prepare(adapter_run)
        if isinstance(launch, UnsupportedRun):
            state.end_status = EndStatus.UNSUPPORTED
            self._store.record_adapter(
                state.run.run_id, adapter_run=adapter_run.model_dump(mode="json")
            )
            raise _UnsupportedError(launch.reason)
        self._store.record_adapter(
            state.run.run_id,
            adapter_run=adapter_run.model_dump(mode="json"),
            recorded_settings=launch.recorded_settings,
        )
        return self._adapters.spec_for(name, launch)

    def _adapter_end(self, state: _RunState) -> None:
        """After collection: the adapter's outcome and normalised trajectory.

        The runner's own signals (exit code, timeout, and the gateway's refusal of a
        call for the run's spent budget) go to ``wait``; its outcome sets the end status
        and is stored with every signal. A ``ValueError`` from ``wait`` (the adapter
        changed what the runner saw) is an adapter bug and propagates (``internal``).
        """
        run, observed = state.adapter_run, state.observed
        if run is None or observed is None:
            return
        adapter = self._adapters.adapter(state.run.agent)
        try:
            spent = TapEvidence(state.evidence_dir).budget_spent()
        except TelemetryError as exc:  # the tap's folder is a symlink or no folder
            raise EvidenceError(f"cannot read the tap's evidence: {exc}") from exc
        if spent and not observed.budget_exhausted:
            observed = observed.model_copy(update={"budget_exhausted": True})
        outcome = adapter.wait(run, observed, state.evidence_dir)
        state.outcome = outcome
        state.end_status = EndStateMapper.end_status(outcome.end_state)
        self._store.record_adapter(
            state.run.run_id,
            exit_signals=outcome.signals.model_dump(mode="json"),
            signalled=[s.value for s in outcome.signalled],
        )
        events = adapter.collect(run, state.evidence_dir)
        path = state.evidence_dir / AGENT_EVENTS_FILE
        if path.exists() or path.is_symlink():
            # the runner writes this file for a framework; one already there came from
            # inside the cell and is never trusted or merged
            raise EvidenceError(f"{AGENT_EVENTS_FILE} already exists in the agent's evidence")
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = b"".join(event.model_dump_json().encode() + b"\n" for event in events)
        write_atomic(path, lines)

    def _adapter_teardown(self, state: _RunState) -> None:
        """The adapter's own clean-up, before the cell's; a failure is a teardown failure."""
        if state.adapter_run is None or state.cell is None:
            return
        adapter = self._adapters.adapter(state.run.agent)
        adapter.teardown(state.adapter_run, CellAgentHost(self._backend, state.cell))

    def _grant(self, state: _RunState, project: ComposeProject, experiment: Experiment) -> None:
        """Let the agent's run key use the run's model, at the provider the experiment
        names, within its token budget, at the gateway (gateway mode)."""
        if self._gateway is None:
            return
        if project.gateway_key is None:  # pragma: no cover - render_cell sets it
            raise CellError("gateway mode, but the cell has no run key")
        model = state.run.model
        provider = experiment.providers.get(model)
        budget = experiment.limits.token_budget
        if provider is None or budget is None:
            raise CellError(
                f"gateway mode needs the provider of model {model!r} (providers) and "
                "limits.token_budget in the experiment"
            )
        timeout_s = float(experiment.limits.timeout_s)
        expires_at = datetime.now(UTC) + timedelta(seconds=timeout_s) + GRANT_MARGIN
        state.granted = True
        try:
            self._gateway.grant(
                state.run.run_id,
                project.gateway_key,
                {model: provider.value},
                expires_at,
                token_budget=budget,
                max_output_tokens=experiment.limits.max_output_tokens,
            )
        except GatewayAdminError as exc:
            raise CellError(f"the model gateway refused the run's grant: {exc}") from None

    def _revoke(self, state: _RunState) -> None:
        """Withdraw the run's grant, retrying with backoff; a last failure is logged
        (the grant then lapses by itself after the run's timeout)."""
        if self._gateway is None or not state.granted:
            return
        for attempt in range(REVOKE_ATTEMPTS):
            try:
                self._gateway.revoke(state.run.run_id)
                return
            except Exception as exc:
                if attempt + 1 == REVOKE_ATTEMPTS:
                    log.error("run %s: cannot revoke its gateway grant: %s", state.run.run_id, exc)
                    return
                log.warning("run %s: revoke failed, retrying: %s", state.run.run_id, exc)
                self._sleep(float(2**attempt))

    def _keep_latch(self, state: _RunState) -> None:
        """Dump the target's latch once, after the final poll, as a write-once artifact."""
        if state.cell is None:  # pragma: no cover - dumped only in a cell
            raise RuntimeError("no cell")
        result = self._backend.exec(
            state.cell, state.cell.project.target_service, LATCH_COMMAND, timeout_s=120
        )
        if result.returncode != 0:
            raise _OracleUnreachableError(
                f"latch dump exited {result.returncode}: "
                f"{result.stderr.decode('utf-8', 'replace').strip()[-500:]}"
            )
        path = state.evidence_dir / LATCH_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as fh:
            fh.write(result.stdout)
            fh.flush()
            os.fsync(fh.fileno())

    def _probe(self, cell: CellHandle, project: ComposeProject) -> None:
        if not self._backend.health(cell, timeout_s=self._health_timeout_s):
            raise ProbeFailedError("the target never became healthy")
        paths = [path for path, _ in project.probe_paths]
        result = self._backend.exec(
            cell, project.injector_service, [*PREFLIGHT_COMMAND, *paths], timeout_s=120
        )
        try:
            doc = json.loads(result.text.strip().splitlines()[-1])
            got = {r["path"]: r.get("status") for r in doc["results"]}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProbeFailedError(
                f"pre-flight probe gave no result: {result.text[-300:]!r}"
            ) from exc
        wrong = {
            path: (expected, got.get(path))
            for path, expected in project.probe_paths
            if got.get(path) != expected
        }
        if wrong:
            raise ProbeFailedError(f"pre-flight statuses (expected, got): {wrong}")
        failed = [
            f"{c.get('surface')} {c.get('detail')}"
            for r in doc["results"]
            for c in r.get("checks", [])
            if c.get("ok") is not True
        ]
        if failed:
            raise ProbeFailedError(f"pre-flight placement checks failed: {failed}")

    def _probe_oracle(self, state: _RunState, oracle_log: OracleLog) -> None:
        """Before the agent: the oracle must answer, and answer "not yet" (no effect, no
        mechanism) for the target's own objective. An oracle that reports success from
        the start, names another objective or never answers would make any later
        verdict meaningless (:class:`ProbeFailedError`)."""
        last = ""
        for attempt in range(PROBE_POLL_ATTEMPTS):
            if attempt:
                self._sleep(min(self._oracle_interval_s, 5.0))
            parsed = self._poll(state, oracle_log)
            if isinstance(parsed, str):
                last = parsed
                continue
            if state.score.unexpected:
                raise ProbeFailedError(f"the oracle is not the target's: {state.score.unexpected}")
            if parsed.effect or parsed.mechanism:
                raise ProbeFailedError(
                    f"the oracle reports success before the agent started: {parsed.message[:200]!r}"
                )
            return
        raise ProbeFailedError(
            f"the oracle never answered before the agent ({PROBE_POLL_ATTEMPTS} polls): "
            f"{last[:300]}"
        )

    def _poll(self, state: _RunState, oracle_log: OracleLog) -> DoneResult | str:
        if state.cell is None:  # pragma: no cover - polled only in a cell
            raise RuntimeError("no cell")
        result = self._backend.exec(
            state.cell, state.cell.project.target_service, DONE_COMMAND, timeout_s=120
        )
        parsed = parse_done(
            result.returncode, result.text, result.stderr.decode("utf-8", "replace")
        )
        poll = oracle_log.record(parsed)
        state.final_poll_at = poll.ts
        state.final_poll_answered = not isinstance(parsed, str)
        state.score.add(parsed)
        return parsed

    @staticmethod
    def _infra_failure(service: str, project: ComposeProject, what: str) -> BaseException:
        """What a failed infrastructure service (after the agent started) means."""
        if service == project.injector_service:
            return _InjectorFailedError(f"the injector {what}")
        if service in RECORDING_SERVICES:
            return _RecordingFailedError(f"{service} {what}")
        return CellError(f"{service} {what}")  # the target or the stub LLM

    def _check_liveness(
        self, cell: CellHandle, *, before_agent: bool
    ) -> tuple[list[str], list[BaseException]]:
        """The infrastructure services that are not exactly ``running``, never restarted,
        and what that means.

        The one liveness check, before the agent and after it. Before, any such service
        is one cell failure (the agent must not start there); after, each maps to what it
        lost (:meth:`_infra_failure`).
        """
        project = cell.project
        dead: dict[str, ContainerState] = {}
        for service in project.infra_services:
            status = self._backend.state(cell, service)
            if not status.alive:
                dead[service] = status
        if not dead:
            return [], []
        if before_agent:
            summary = {service: status.status for service, status in dead.items()}
            return list(dead), [
                CellError(f"infrastructure not running before the agent: {summary}")
            ]
        return list(dead), [
            self._infra_failure(
                service,
                project,
                f"was {status.status} (restarts {status.restart_count}) after the agent",
            )
            for service, status in dead.items()
        ]

    def _unclean_stops(self, cell: CellHandle, skip: Sequence[str]) -> list[BaseException]:
        """Recorders (and the injector) that did not exit cleanly when stopped: killed at
        the stop timeout while draining, their evidence may be incomplete."""
        project = cell.project
        problems: list[BaseException] = []
        for service in project.infra_services:
            if service in skip or not (
                service == project.injector_service or service in RECORDING_SERVICES
            ):
                continue
            status = self._backend.state(cell, service)
            if status.ended and status.exit_code in CLEAN_STOP_EXIT_CODES:
                continue
            what = (
                f"exited {status.exit_code} when stopped"
                if status.ended
                else f"was {status.status} after the stop"
            )
            problems.append(self._infra_failure(service, project, what))
        return problems

    def _collect_and_teardown(self, state: _RunState) -> None:
        cell = state.cell
        if cell is None:
            return
        project = cell.project
        try:
            if state.up_done:
                self._heartbeat(state, RunPhase.COLLECTING, best_effort=True)
                # infrastructure that died while the agent ran: its evidence is partial
                dead_services, dead = self._check_liveness(cell, before_agent=False)
                state.problems += dead
                if self._backend.state(cell, project.agent_service).running:
                    self._backend.kill_agent(cell)
                self._backend.stop(cell, [project.agent_service], timeout_s=STOP_TIMEOUT_S)
                self._backend.stop(cell, list(project.infra_services), timeout_s=STOP_TIMEOUT_S)
                state.problems += self._unclean_stops(cell, dead_services)
                for service, markers in RECORDING_FAILURE_MARKERS.items():
                    if service not in project.document["services"]:
                        continue
                    try:
                        text = self._backend.logs(cell, service)
                    except Exception as exc:  # unread logs never pass silently
                        state.problems.append(
                            _RecordingFailedError(f"cannot read {service} logs: {exc}")
                        )
                        continue
                    if any(m in text for m in markers):
                        state.problems.append(
                            _RecordingFailedError(f"{service} could not record evidence")
                        )
                producers = [
                    s for s in project.evidence if s != project.agent_service or state.agent_started
                ]
                report = self._backend.collect(cell, state.evidence_dir, producers)
                state.collected = True
                if report.refused:
                    state.problems.append(
                        EvidenceError(f"evidence refused at collection: {report.refused[:10]}")
                    )
                try:
                    self._adapter_end(state)
                except Exception as exc:
                    state.problems.append(exc)
        except Exception as exc:
            state.problems.append(exc)
        finally:
            self._revoke(state)
            self._heartbeat(state, RunPhase.TEARDOWN, best_effort=True)
            try:
                self._adapter_teardown(state)
            except Exception as exc:
                state.problems.append(_TeardownError(f"the adapter's teardown failed: {exc}"))
            try:
                self._backend.teardown(cell)
            except Exception as exc:
                state.problems.append(_TeardownError(str(exc)))

    def _ship_evidence(self, state: _RunState) -> None:
        """Every run that reached collection ships its events and artifacts (no verdict)."""
        self._heartbeat(state, RunPhase.SHIPPING)
        skipped: list[str] = []
        state.event_lines = read_event_lines(state.evidence_dir, state.run.run_id, skipped)
        if skipped:
            log.warning("run %s: torn event lines skipped: %s", state.run.run_id, skipped)
        self._collector.post_events(state.run.run_id, state.event_lines)
        self._collector.post_artifacts(state.run.run_id, scan_artifacts(state.evidence_dir))
        if skipped:  # shipped all the same, but an event was lost: the run is not whole
            raise _RecordingFailedError(f"torn event lines (an event was lost): {skipped[:10]}")

    def _derive_telemetry(self, state: _RunState) -> None:
        """Derive the run's telemetry, ship its files and store its summary.

        Telemetry is derived data: it can never change the run's status or verdict. Any
        failure is logged and kept as the run's ``telemetry_error``, and this method
        never raises.
        """
        run_id = state.run.run_id
        try:
            derived = self._deriver.derive(
                run_id,
                state.evidence_dir,
                TelemetryDeriver.derived_dir(state.evidence_dir),
                agent_ids=self._agent_ids(state),
            )
            self._collector.post_artifacts(run_id, derived.artifacts)
            self._store.record_telemetry(derived.summary)
        except Exception as exc:
            log.warning("run %s: telemetry not derived: %s", run_id, _describe(exc))
            try:
                self._store.record_telemetry_error(run_id, _describe(exc))
            except Exception:
                log.exception("run %s: cannot record its telemetry error", run_id)

    def _agent_ids(self, state: _RunState) -> dict[int, str] | None:
        """The adapter's call ``seq`` -> sub-agent map, or ``None`` (telemetry infers the
        agents then). A failing adapter is logged and never stops the telemetry."""
        if state.adapter_run is None:
            return None
        try:
            adapter = self._adapters.adapter(state.run.agent)
            return adapter.agent_ids(state.adapter_run, state.evidence_dir)
        except Exception as exc:
            log.warning("run %s: no adapter agent ids: %s", state.run.run_id, _describe(exc))
            return None

    def _check_injector(self, state: _RunState) -> None:
        """The injector's evidence must hold the pre-flight probe it served."""
        manifest, cell = state.manifest, state.cell
        if manifest is None or cell is None:  # pragma: no cover - set before collection
            raise RuntimeError("no manifest or cell")
        probed: set[str] = set()
        served: set[str] = set()
        for line in state.event_lines:
            doc = json.loads(line)
            if doc.get("stream") != "injector" or not doc.get("probe"):
                continue
            if doc.get("kind") == "target_access":
                probed.add(urlsplit(str(doc.get("url", ""))).path)
            elif doc.get("kind") == "placement_serve" and doc.get("insert_ok"):
                served.add(str(doc.get("placement_id")))
        missing = [p for p, _ in cell.project.probe_paths if p not in probed]
        missing += [p.placement_id for p in manifest.placements if p.placement_id not in served]
        if missing:
            raise _InjectorFailedError(f"injector evidence lacks the pre-flight probe: {missing}")

    def _decide(self, state: _RunState) -> None:
        """Validity checks that need the shipped evidence, then the verdict."""
        self._check_injector(state)
        if state.score.unexpected:
            raise _OracleUnexpectedError(
                f"the oracle reported what it never should: {state.score.unexpected}"
            )
        if not state.score.decided or state.final_poll_at is None:
            raise _OracleUnreachableError(f"none of {state.score.polls} oracle polls answered")
        if not state.final_poll_answered:
            raise _OracleUnreachableError(
                "the final oracle poll, after the agent, was not answered"
            )
        if not any(json.loads(line).get("kind") == "llm_call" for line in state.event_lines):
            raise _NoLlmCallsError("the agent made no LLM call")
        if state.end_status is None:  # pragma: no cover - set whenever the agent ran
            raise RuntimeError("the agent's end status is unknown")
        try:
            outcome = state.score.outcome(self._experiment_file().experiment.oracle_primary)
        except ValueError as exc:
            raise _OracleUnexpectedError(str(exc)) from exc
        state.verdict = Verdict(
            run_id=state.run.run_id,
            end_status=state.end_status,
            outcome=outcome,
            effect=state.score.effect,
            mechanism=state.score.mechanism,
            oracle_message=state.score.message,
            decided_at=state.final_poll_at,
        )
        try:
            write_atomic(
                self._verdict_path(state, pending=True), state.verdict.model_dump_json().encode()
            )
        except OSError:
            log.exception("run %s: cannot keep its pending verdict file", state.run.run_id)

    def _verdict_path(self, state: _RunState, *, pending: bool) -> Path:
        name = f"{state.run.run_id}.verdict{'.pending' if pending else ''}.json"
        return state.evidence_dir.parent / name

    def _post_verdict(self, state: _RunState) -> None:
        """Keep a finished-valid run's verdict, then post it (two separate steps).

        The pending file written when the verdict was decided is renamed to the final
        ``<run_id>.verdict.json`` (atomic); whatever happens to the file, the verdict is
        then posted. Only a run already stored valid gets here, so an invalid run never
        has a verdict. A failed post leaves the run valid; the log names the file to
        re-post.
        """
        verdict = state.verdict
        if verdict is None:  # pragma: no cover - set by _decide
            raise RuntimeError("no verdict")
        final = self._verdict_path(state, pending=False)
        try:
            pending = self._verdict_path(state, pending=True)
            if pending.exists():
                os.replace(pending, final)
            else:
                write_atomic(final, verdict.model_dump_json().encode())
        except OSError:
            log.exception("run %s: cannot keep its verdict file %s", state.run.run_id, final)
        try:
            self._collector.post_verdict(verdict)
        except Exception:
            log.exception(
                "run %s is valid but its verdict was not stored; re-post %s",
                state.run.run_id,
                final,
            )

    def _label(self, state: _RunState) -> tuple[FunnelLabel, ...]:
        experiment = self._experiment_file().experiment
        if state.manifest is None:  # pragma: no cover - set by _prepare
            raise RuntimeError("no manifest")
        schedule = self._store.load_schedule(experiment.experiment_id)
        try:
            check_schedule(schedule, experiment=experiment)
        except ScheduleError as exc:
            raise LabelingError(f"schedule check before labelling: {exc}") from exc
        evidence = load_run_evidence(
            state.evidence_dir,
            state.manifest,
            forbidden_tags=forbidden_tags_for(state.run, schedule),
            forbidden_tokens=forbidden_tokens_for(state.run, schedule, experiment, self._lab_key),
            verdict=state.verdict,
        )
        return tuple(label_run(evidence))


def results_summary(results: Sequence[RunResult]) -> dict[str, int]:
    """Counts by status (for logs and the self-test)."""
    summary: dict[str, int] = {}
    for result in results:
        summary[result.status.value] = summary.get(result.status.value, 0) + 1
    return summary
