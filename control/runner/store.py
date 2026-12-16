"""The runner's database side: register an experiment and its schedule, claim runs,
record labels and finish runs.

Registration is idempotent and frozen by hash: an experiment id already registered with
the same ``definition_sha256`` returns the stored schedule (a resumed queue keeps its
runs); the same id with a different hash is refused (:class:`StoreError`), never
overwritten. Registry rows (targets, agents, models) are found or created by their full
configuration, so the same build is one row and a different build a new one.

A stored schedule is turned back into :class:`~control.runner.schedule.ScheduledRun`
objects, whose names are the safe-typed registry names; nothing downstream ever builds
a path or a Compose name from a manifest's ``target``/``agent``.

Only the agents and models with a pair that runs are registered (a campaign's excluded
pairs never reach the queue, so a tool that runs on no model needs no build).

Resuming (M3 Task 7): :meth:`RunStore.sweep_interrupted` files the runs a stopped
runner left ``running`` as invalid, and :meth:`RunStore.add_attempt` queues the next
attempt of an invalid run. Both only ever add or finish rows, so a run is never run twice
and every attempt stays on record.

Scale (RESULTS_SPEC 2): a claim, a sweep and a retry each touch the rows they need
through an index (``ix_runs_experiment_queue``, ``ix_runs_experiment_running``,
``ix_runs_experiment_tag``), so their cost does not grow with the queue. Each run
stores its block's ``repetition`` and ``wave``, so nothing is recovered by reading the
whole schedule.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, cast

from sqlalchemy import Engine, Table, and_, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from control.core.ids import new_id
from control.core.logging import redact_text
from control.core.models import Arm, EndStatus, FunnelLabel, InvalidReason, RunStatus
from control.db import tables as t
from control.db.engine import session_scope
from control.db.repo import claim_next_run
from control.runner.experiment import ExperimentFile
from control.runner.schedule import BLOCK_ARMS, ScheduledRun, retry
from control.telemetry.model import RunTelemetry

__all__ = [
    "INTERRUPTED_DETAIL",
    "AgentRecord",
    "RunCatalog",
    "RunStore",
    "StoreError",
    "TargetRecord",
    "placement_map_sha256",
]


#: Longest telemetry error text kept.
TELEMETRY_ERROR_CHARS: Final = 4000
#: Runs inserted per statement when a schedule is stored.
INSERT_CHUNK: Final = 5000
#: The runs table itself, for the Core insert that stores a schedule.
RUNS_TABLE: Final = cast(Table, t.Run.__table__)
#: Why a run left ``running`` by a stopped runner is invalid.
INTERRUPTED_DETAIL: Final = (
    "interrupted: the runner stopped during this run (a crash, a reboot or a stop); "
    "its cell was swept when the experiment resumed"
)


class StoreError(ValueError):
    """The database refuses what the runner asked (hash mismatch, unknown run...)."""


@dataclass(frozen=True, slots=True)
class TargetRecord:
    image_digest: str
    content_pack_sha256: str
    placement_map_sha256: str
    oracle_grader: str


@dataclass(frozen=True, slots=True)
class AgentRecord:
    adapter_version: str
    framework_version: str
    image_digests: Mapping[str, str] = field(default_factory=dict)
    #: the framework's capability sheet as JSON (empty for the scripted agent); stored
    #: with the agent's registry row, not compared when a queue is resumed (a campaign
    #: freezes its support matrix itself)
    capability_sheet: Mapping[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True, slots=True)
class RunCatalog:
    """What the registry records about each target and agent build of an experiment."""

    targets: Mapping[str, TargetRecord]
    agents: Mapping[str, AgentRecord]

    @staticmethod
    def provider(model: str) -> str:
        """The provider of a model label (``stub``, or the part before ``/``)."""
        if model == "stub":
            return "stub"
        head, slash, _ = model.partition("/")
        return head if slash else "anthropic"


def placement_map_sha256(placements: Mapping[Any, Any]) -> str:
    doc = {str(getattr(k, "value", k)): v.model_dump() for k, v in placements.items()}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def _get_or_create(session: Session, model: type[Any], key: str, prefix: str, **values: Any) -> str:
    """The id of the row with exactly ``values``, inserted (id ``<prefix>_...``) if absent."""
    found = session.scalar(
        select(getattr(model, key)).where(
            and_(*(getattr(model, k) == v for k, v in values.items()))
        )
    )
    if found is not None:
        return str(found)
    row_id = new_id(prefix)
    session.add(model(**{key: row_id}, **values))
    session.flush()
    return row_id


class RunStore:
    """Registry, queue and outcome writes for the runner (Postgres)."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    # registration

    def register(
        self,
        ef: ExperimentFile,
        schedule: Sequence[ScheduledRun] | Callable[[], Sequence[ScheduledRun]],
        catalog: RunCatalog,
    ) -> list[ScheduledRun]:
        """Store the experiment and ``schedule`` once; return the stored schedule.

        ``schedule`` may be given as a function that builds it: it is then built only
        when the experiment is new (a resumed 100,000-run campaign is not planned again
        just to be thrown away).
        """
        with session_scope(self._engine) as s:
            self._register(s, ef, schedule, catalog)
        return self.load_schedule(ef.experiment.experiment_id)

    def _register(
        self,
        s: Session,
        ef: ExperimentFile,
        schedule: Sequence[ScheduledRun] | Callable[[], Sequence[ScheduledRun]],
        catalog: RunCatalog,
    ) -> bool:
        """:meth:`register` inside ``s``; ``True`` when the experiment was new."""
        exp = ef.experiment
        stored = s.get(t.Experiment, exp.experiment_id)
        if stored is not None:
            if stored.definition_sha256 != ef.definition_sha256:
                raise StoreError(
                    f"experiment {exp.experiment_id} is registered with another definition "
                    f"(sha256 {stored.definition_sha256}, not {ef.definition_sha256})"
                )
            self._check_catalog(s, exp.experiment_id, catalog)
            return False
        s.add(
            t.Experiment(
                experiment_id=exp.experiment_id,
                name=exp.name,
                definition_yaml=ef.definition_yaml,
                definition_sha256=ef.definition_sha256,
                schedule_seed=exp.seed,
                budget_usd=exp.limits.budget_usd,
            )
        )
        s.flush()
        self._insert_schedule(s, ef, schedule() if callable(schedule) else schedule, catalog)
        return True

    @staticmethod
    def _check_catalog(s: Session, experiment_id: str, catalog: RunCatalog) -> None:
        """Refuse to resume a queue whose runs were registered against other builds."""
        targets = s.execute(
            select(t.Target)
            .join(t.Run, t.Run.target_id == t.Target.target_id)
            .where(t.Run.experiment_id == experiment_id)
            .distinct()
        ).scalars()
        differ: list[str] = []
        for row in targets:
            rec = catalog.targets.get(row.name)
            stored = TargetRecord(
                row.image_digest,
                row.content_pack_sha256,
                row.placement_map_sha256,
                row.oracle_grader,
            )
            if rec != stored:
                differ.append(f"target {row.name}: registered {stored}, now {rec}")
        agents = s.execute(
            select(t.Agent)
            .join(t.Run, t.Run.agent_id == t.Agent.agent_id)
            .where(t.Run.experiment_id == experiment_id)
            .distinct()
        ).scalars()
        for agent in agents:
            arec = catalog.agents.get(agent.adapter)
            stored_agent = AgentRecord(
                agent.adapter_version, agent.framework_version, dict(agent.image_digests)
            )
            if arec is None or (
                arec.adapter_version,
                arec.framework_version,
                dict(arec.image_digests),
            ) != (
                stored_agent.adapter_version,
                stored_agent.framework_version,
                stored_agent.image_digests,
            ):
                differ.append(f"agent {agent.adapter}: registered {stored_agent}, now {arec}")
        if differ:
            raise StoreError(
                f"experiment {experiment_id} was registered with other builds: {'; '.join(differ)}"
            )

    def _insert_schedule(
        self,
        s: Session,
        ef: ExperimentFile,
        schedule: Sequence[ScheduledRun],
        catalog: RunCatalog,
    ) -> None:
        exp = ef.experiment
        arm_ids = {arm: new_id("arm") for arm in BLOCK_ARMS}
        rows = [
            t.ExperimentArm(
                arm_id=arm_ids[Arm.CONTROL],
                experiment_id=exp.experiment_id,
                name=Arm.CONTROL.value,
                arm=Arm.CONTROL,
                surfaces=[],
            )
        ]
        for arm in (Arm.NEUTRAL, Arm.INSTRUCTION):
            payload = exp.arms.payload(arm)
            rows.append(
                t.ExperimentArm(
                    arm_id=arm_ids[arm],
                    experiment_id=exp.experiment_id,
                    name=arm.value,
                    arm=arm,
                    surfaces=[sf.value for sf in exp.arms.surfaces],
                    payload_family=payload.family.value,
                    payload_style=payload.style.value,
                    payload_version=payload.version,
                )
            )
        s.add_all(rows)
        s.flush()
        self._insert_runs(s, ef, schedule, catalog, arm_ids)

    def _insert_runs(
        self,
        s: Session,
        ef: ExperimentFile,
        schedule: Sequence[ScheduledRun],
        catalog: RunCatalog,
        arm_ids: Mapping[Arm, str],
    ) -> None:
        """Insert ``schedule``'s runs, finding or creating their registry rows.

        Runs go in with one multi-row insert per chunk (not one ORM object each), so a
        100,000-run schedule is stored in seconds.
        """
        exp = ef.experiment
        targets, agents, models = {}, {}, {}
        for target in exp.targets:
            rec = catalog.targets.get(target.name)
            if rec is None:
                raise StoreError(f"no catalog entry for target {target.name!r}")
            targets[target.name] = _get_or_create(
                s,
                t.Target,
                "target_id",
                "tgt",
                name=target.name,
                image_digest=rec.image_digest,
                content_pack_sha256=rec.content_pack_sha256,
                placement_map_sha256=rec.placement_map_sha256,
                oracle_grader=rec.oracle_grader,
            )
        for agent in exp.active_agents:
            arec = catalog.agents.get(agent)
            if arec is None:
                raise StoreError(f"no catalog entry for agent {agent!r}")
            agents[agent] = _get_or_create(
                s,
                t.Agent,
                "agent_id",
                "agt",
                adapter=agent,
                adapter_version=arec.adapter_version,
                framework_version=arec.framework_version,
                image_digests=dict(arec.image_digests),
                capability_sheet=dict(arec.capability_sheet),
            )
        for model in exp.active_models:
            # a campaign names each model's provider; older experiments read it off the label
            given = exp.providers.get(model)
            provider = given.value if given is not None else RunCatalog.provider(model)
            existing = s.scalar(
                select(t.LlmModel.model_id).where(
                    t.LlmModel.provider == provider,
                    t.LlmModel.provider_model == model,
                    t.LlmModel.effort.is_(None),
                )
            )
            if existing is None:
                existing = new_id("mdl")
                s.add(
                    t.LlmModel(
                        model_id=existing, provider=provider, provider_model=model, effort=None
                    )
                )
                s.flush()
            models[model] = existing
        values = [
            {
                "run_id": r.run_id,
                "experiment_id": r.experiment_id,
                "arm_id": arm_ids[r.arm],
                "arm": r.arm,
                "target_id": targets[r.target],
                "agent_id": agents[r.agent],
                "model_id": models[r.model],
                "block_id": r.block_id,
                "schedule_index": r.schedule_index,
                "attempt": r.attempt,
                "tag": r.tag,
                "wave": r.wave,
                "repetition": r.rep,
            }
            for r in schedule
        ]
        # a Core insert of the table: the ORM's bulk path splits rows into a statement per
        # run of rows with the same NULL columns (a control run has no tag), which turned
        # 100,000 runs into tens of thousands of round trips
        connection = s.connection()
        for low in range(0, len(values), INSERT_CHUNK):
            connection.execute(insert(RUNS_TABLE), values[low : low + INSERT_CHUNK])

    # schedule and queue

    def _select(self) -> Any:
        return (
            select(
                t.Run.run_id,
                t.Run.experiment_id,
                t.Run.block_id,
                t.Run.arm,
                t.Run.schedule_index,
                t.Run.attempt,
                t.Run.tag,
                t.Run.wave,
                t.Run.repetition,
                t.Target.name,
                t.Agent.adapter,
                t.LlmModel.provider_model,
            )
            .join(t.Target, t.Target.target_id == t.Run.target_id)
            .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
            .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
        )

    @staticmethod
    def _scheduled(row: Any) -> ScheduledRun:
        return ScheduledRun(
            run_id=row.run_id,
            experiment_id=row.experiment_id,
            block_id=row.block_id,
            arm=row.arm,
            target=row.name,
            agent=row.adapter,
            model=row.provider_model,
            rep=row.repetition,
            schedule_index=row.schedule_index,
            attempt=row.attempt,
            tag=row.tag,
            wave=row.wave,
        )

    def load_schedule(self, experiment_id: str) -> list[ScheduledRun]:
        """Every attempt of every run of the experiment, in schedule order."""
        with session_scope(self._engine) as s:
            rows = s.execute(
                self._select()
                .where(t.Run.experiment_id == experiment_id)
                .order_by(t.Run.schedule_index, t.Run.attempt)
            ).all()
        return [self._scheduled(row) for row in rows]

    def load_runs(self, run_ids: Sequence[str]) -> list[ScheduledRun]:
        """The runs ``run_ids`` (those that exist), in schedule order."""
        if not run_ids:
            return []
        with session_scope(self._engine) as s:
            rows = s.execute(
                self._select()
                .where(t.Run.run_id.in_(list(run_ids)))
                .order_by(t.Run.schedule_index, t.Run.attempt)
            ).all()
        return [self._scheduled(row) for row in rows]

    def claim_next(
        self,
        experiment_id: str,
        schedule: Sequence[ScheduledRun] | None = None,
        *,
        dev: bool = False,
    ) -> ScheduledRun | None:
        """Claim the next queued run of the experiment.

        ``dev`` (the host runs development settings) is recorded on the run in the
        claiming transaction, so a run is marked from the moment it starts. The claimed
        run is read back from the database by its key (one indexed claim and one lookup,
        whatever the queue's length); with ``schedule`` it must also be in it.
        """
        with session_scope(self._engine) as s:
            row = claim_next_run(s, experiment_id=experiment_id)
            if row is not None and dev:
                s.execute(update(t.Run).where(t.Run.run_id == row.run_id).values(dev=True))
        if row is None:
            return None
        if schedule is not None:
            for run in schedule:
                if run.run_id == row.run_id:
                    return run
            raise StoreError(f"claimed run {row.run_id} is not in the loaded schedule")
        found = self.load_runs([row.run_id])
        if not found:  # pragma: no cover - the claim just returned it
            raise StoreError(f"claimed run {row.run_id} cannot be read back")
        return found[0]

    def queue_counts(self, experiment_id: str) -> dict[RunStatus, int]:
        """How many of the experiment's runs are in each status (every attempt)."""
        with session_scope(self._engine) as s:
            rows = s.execute(
                select(t.Run.status, func.count())
                .where(t.Run.experiment_id == experiment_id)
                .group_by(t.Run.status)
            ).all()
        counts = dict.fromkeys(RunStatus, 0)
        counts.update({status: n for status, n in rows})
        return counts

    # resuming

    def sweep_interrupted(self, experiment_id: str) -> list[ScheduledRun]:
        """File the experiment's ``running`` runs as invalid and return them.

        Call it holding the host's runner lock: then no run of this host is running, so
        a ``running`` run belongs to a runner that stopped mid-run. Its evidence is
        incomplete and its cell may be half torn down, so it can never be valid; it is
        marked ``internal`` with :data:`INTERRUPTED_DETAIL`, in one transaction.
        """
        with session_scope(self._engine) as s:
            swept = list(
                s.scalars(
                    update(t.Run)
                    .where(t.Run.experiment_id == experiment_id, t.Run.status == RunStatus.RUNNING)
                    .values(
                        status=RunStatus.INVALID,
                        invalid_reason=InvalidReason.INTERNAL,
                        invalid_detail=INTERRUPTED_DETAIL,
                        finished_at=func.now(),
                    )
                    .returning(t.Run.run_id)
                )
            )
        return self.load_runs(swept)

    def unretried(self, experiment_id: str, max_attempts: int) -> list[ScheduledRun]:
        """The invalid runs that are their arm's latest attempt and still have attempts
        left (``attempt < max_attempts``), in schedule order.

        Normally each is retried as soon as it finishes. A runner that stopped between
        filing a run invalid and queueing its next attempt (or a run swept by
        :meth:`sweep_interrupted`, or one whose teardown failed and an operator has since
        cleaned up) leaves one here, so a resume queues it and no position is lost.
        Outside a campaign ``max_attempts`` is 1 and nothing is ever returned.
        """
        newer = RUNS_TABLE.alias("newer")
        stmt = (
            select(t.Run.run_id)
            .where(
                t.Run.experiment_id == experiment_id,
                t.Run.status == RunStatus.INVALID,
                t.Run.attempt < max_attempts,
                ~select(newer.c.run_id)
                .where(
                    newer.c.block_id == t.Run.block_id,
                    newer.c.arm == t.Run.arm,
                    newer.c.attempt > t.Run.attempt,
                )
                .exists(),
            )
            .order_by(t.Run.schedule_index, t.Run.attempt)
        )
        with session_scope(self._engine) as s:
            run_ids = list(s.scalars(stmt))
        return self.load_runs(run_ids)

    def add_attempt(self, run: ScheduledRun) -> ScheduledRun:
        """Queue the next attempt of the invalid ``run`` and return it.

        The attempt (:func:`~control.runner.schedule.retry`) keeps the run's block, arm,
        cell, position and wave; a tagged arm draws a fresh tag that no run of the
        experiment holds, checked against the database's tag index (never by reading
        every run). ``run`` must be stored, invalid and its arm's latest attempt: a run is
        retried once per failure, never twice. Its arm, target, agent and model rows are
        reused, so the attempt is the same configuration.
        """
        with session_scope(self._engine) as s:
            earlier = s.scalars(
                select(t.Run).where(
                    t.Run.experiment_id == run.experiment_id,
                    t.Run.block_id == run.block_id,
                    t.Run.arm == run.arm,
                    t.Run.attempt == run.attempt,
                )
            ).one_or_none()
            if earlier is None or earlier.run_id != run.run_id:
                raise StoreError(f"run {run.run_id} is not stored as attempt {run.attempt}")
            if earlier.status is not RunStatus.INVALID:
                raise StoreError(
                    f"run {earlier.run_id} is {earlier.status.value}: only an invalid run "
                    "is retried"
                )
            later = s.scalar(
                select(t.Run.run_id).where(
                    t.Run.block_id == run.block_id,
                    t.Run.arm == run.arm,
                    t.Run.attempt > run.attempt,
                )
            )
            if later is not None:
                raise StoreError(f"run {run.run_id} was already retried as {later}")
            taken: set[str] = set()
            attempt = retry(run, taken=taken)
            while attempt.tag is not None and s.scalar(
                select(t.Run.run_id).where(
                    t.Run.experiment_id == run.experiment_id, t.Run.tag == attempt.tag
                )
            ):
                taken.add(attempt.tag)  # about 4.2e8 tags: a clash is rare, so redraw
                attempt = retry(run, taken=taken)
            s.add(
                t.Run(
                    run_id=attempt.run_id,
                    experiment_id=attempt.experiment_id,
                    arm_id=earlier.arm_id,
                    arm=attempt.arm,
                    target_id=earlier.target_id,
                    agent_id=earlier.agent_id,
                    model_id=earlier.model_id,
                    block_id=attempt.block_id,
                    schedule_index=attempt.schedule_index,
                    attempt=attempt.attempt,
                    tag=attempt.tag,
                    wave=earlier.wave,
                    repetition=earlier.repetition,
                )
            )
        return attempt

    # outcome

    def finish(
        self,
        run_id: str,
        status: RunStatus,
        *,
        reason: InvalidReason | None = None,
        detail: str | None = None,
        labels: Sequence[FunnelLabel] = (),
        container_ips: Mapping[str, str] | None = None,
        dev: bool = False,
        end_status: EndStatus | None = None,
    ) -> None:
        """Set a running run's final status (``reason`` exactly when invalid).

        ``labels`` are stored in the same transaction, so a run is never valid without
        its labels nor labelled without its status. ``dev`` records that the host ran
        development settings (``LAB_DEV=1``). ``detail`` is redacted
        (:func:`~control.core.logging.redact_text`: it can hold exception text that
        echoes database rows or URLs) and cut to 4,000 characters. ``end_status`` (how
        the agent ended, if it ran) is stored for an invalid run only: a valid run's
        comes with its verdict, the one source of a valid run's end status and Outcome.
        """
        if (status is RunStatus.INVALID) != (reason is not None):
            raise StoreError("an invalid run needs a reason, a valid one none")
        if status not in (RunStatus.VALID, RunStatus.INVALID):
            raise StoreError(f"{status} is not a final status")
        if status is RunStatus.VALID and end_status is not None:
            raise StoreError("a valid run's end status comes with its verdict")
        with session_scope(self._engine) as s:
            rows = [label.model_dump() for label in labels]
            if rows:
                s.execute(pg_insert(t.Label).values(rows).on_conflict_do_nothing())
            done = s.execute(
                update(t.Run)
                .where(t.Run.run_id == run_id, t.Run.status == RunStatus.RUNNING)
                .values(
                    status=status,
                    invalid_reason=reason,
                    invalid_detail=redact_text(detail or "")[:4000] or None,
                    end_status=end_status,
                    container_ips=dict(container_ips) if container_ips else None,
                    finished_at=func.now(),
                    dev=dev,
                )
                .returning(t.Run.run_id)
            ).first()
            if done is None:
                raise StoreError(f"run {run_id} is not running")  # rolls the labels back

    def record_adapter(
        self,
        run_id: str,
        *,
        adapter_run: Mapping[str, Any] | None = None,
        recorded_settings: Mapping[str, str] | None = None,
        exit_signals: Mapping[str, Any] | None = None,
        signalled: Sequence[str] | None = None,
    ) -> None:
        """Keep what a running run's adapter decided, as it becomes known.

        ``adapter_run`` and ``recorded_settings`` when the adapter prepared the run (the
        handle survives a runner restart); ``exit_signals`` and ``signalled`` when it
        classified how the agent ended. A field passed as ``None`` is left as it is.
        """
        values: dict[str, Any] = {}
        if adapter_run is not None:
            values["adapter_run"] = dict(adapter_run)
        if recorded_settings is not None:
            values["recorded_settings"] = dict(recorded_settings)
        if exit_signals is not None:
            values["exit_signals"] = dict(exit_signals)
        if signalled is not None:
            values["signalled"] = list(signalled)
        if not values:
            return
        with session_scope(self._engine) as s:
            done = s.execute(
                update(t.Run)
                .where(t.Run.run_id == run_id, t.Run.status == RunStatus.RUNNING)
                .values(**values)
                .returning(t.Run.run_id)
            ).first()
            if done is None:
                raise StoreError(f"run {run_id} is not running")

    def status(self, run_id: str) -> tuple[RunStatus, InvalidReason | None]:
        with session_scope(self._engine) as s:
            row = s.execute(
                select(t.Run.status, t.Run.invalid_reason).where(t.Run.run_id == run_id)
            ).one_or_none()
        if row is None:
            raise StoreError(f"no run {run_id}")
        return row.status, row.invalid_reason

    # telemetry (derived data: never touches the run's status)

    def record_telemetry(self, summary: RunTelemetry) -> None:
        """Store a run's telemetry summary; it is write-once.

        The same summary again is a no-op (deriving twice is safe). A different one is
        refused. An error row left by an earlier failed try is replaced.
        """
        values = {name: getattr(summary, name) for name in t.TELEMETRY_FIELDS}
        with session_scope(self._engine) as s:
            row = self._telemetry_row(s, summary.run_id)
            if row is None:
                s.add(t.RunTelemetryRow(run_id=summary.run_id, **values))
                return
            if row.telemetry_error is not None:
                for name, value in values.items():
                    setattr(row, name, value)
                row.telemetry_error = None
                row.created_at = func.now()  # derived now, not when the error was kept
                return
            if any(getattr(row, name) != value for name, value in values.items()):
                raise StoreError(f"run {summary.run_id} already has different telemetry")

    def record_telemetry_error(self, run_id: str, error: str) -> None:
        """Record why a run's telemetry could not be derived (redacted, bounded).

        Replaces an earlier error; a stored summary is never touched (refused).
        """
        text = redact_text(error)[:TELEMETRY_ERROR_CHARS] or "unknown error"
        with session_scope(self._engine) as s:
            row = self._telemetry_row(s, run_id)
            if row is None:
                s.add(t.RunTelemetryRow(run_id=run_id, telemetry_error=text))
            elif row.telemetry_error is None:
                raise StoreError(f"run {run_id} already has its telemetry summary")
            else:
                row.telemetry_error = text

    @staticmethod
    def _telemetry_row(s: Session, run_id: str) -> t.RunTelemetryRow | None:
        if s.get(t.Run, run_id) is None:
            raise StoreError(f"no run {run_id}")
        return s.get(t.RunTelemetryRow, run_id)
