"""Read runs' evidence from the database and the runs folder into :class:`RunInputs`.

Read only: :class:`RunInputsReader` runs plain ``SELECT`` statements in the session it
is given and reads files through :class:`~control.results.traces.DerivedTelemetryFiles`
(no symlinks, size caps, registered hashes checked). Runs are read in chunks of
:data:`CHUNK` with one query per table per chunk, so a campaign of 100,000 runs costs a
few hundred queries, not millions.

What a run's inputs are made of is listed on :class:`~control.results.collect.RunInputs`.
Without a runs folder the derived files and the tap's metadata are simply absent: the
values they feed are ``None``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Final

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from control.core.models import AgentEventType
from control.db import tables as t
from control.results.campaign import AgentInfo, ModelInfo, TargetInfo
from control.results.collect import (
    AccessEvent,
    CallEvent,
    LabelEvidence,
    OraclePollEvent,
    RunInputs,
    RunRow,
)
from control.results.traces import DerivedTelemetryFiles, TraceError
from control.runner.derive import DERIVED_SUFFIX
from control.telemetry.extract import CALLS_FILE, REASONING_FILE, SUMMARY_FILE, TELEMETRY_DIR

__all__ = ["CHUNK", "RunInputsReader"]

#: Runs read per round of queries.
CHUNK: Final = 1000
#: The derived files whose registered hashes are read, by artifact path.
_DERIVED_PATHS: Final = {
    f"{TELEMETRY_DIR}/{name}": name for name in (SUMMARY_FILE, CALLS_FILE, REASONING_FILE)
}


def _value(v: Any) -> Any:
    return getattr(v, "value", v)


class RunInputsReader:
    """Reads :class:`RunInputs` for runs of the database."""

    def __init__(self, session: Session, files: DerivedTelemetryFiles | None = None) -> None:
        self._session = session
        self._files = files

    # ---------------------------------------------------------------- run lists

    def campaign_runs(self, campaign_id: str) -> list[str]:
        """Every run of the campaign, in schedule order."""
        stmt = (
            select(t.Run.run_id)
            .where(t.Run.experiment_id == campaign_id)
            .order_by(t.Run.schedule_index, t.Run.attempt, t.Run.run_id)
        )
        return list(self._session.scalars(stmt))

    def read(self, run_ids: Sequence[str]) -> Iterator[RunInputs]:
        """Each run's inputs, in the order given (unknown run ids are skipped)."""
        for start in range(0, len(run_ids), CHUNK):
            yield from self._chunk(run_ids[start : start + CHUNK])

    # ---------------------------------------------------------------- one chunk

    def _chunk(self, run_ids: Sequence[str]) -> Iterator[RunInputs]:
        s = self._session
        rows = s.execute(
            select(t.Run, t.Experiment, t.ExperimentArm)
            .join(t.Experiment, t.Experiment.experiment_id == t.Run.experiment_id)
            .join(t.ExperimentArm, t.ExperimentArm.arm_id == t.Run.arm_id)
            .where(t.Run.run_id.in_(run_ids))
        ).all()
        found = {run.run_id: (run, exp, arm) for run, exp, arm in rows}
        ids = [r for r in run_ids if r in found]
        if not ids:
            return
        runs = [found[r][0] for r in ids]
        agents = self._agents({r.agent_id for r in runs})
        models = self._models({r.model_id for r in runs})
        targets = self._targets({r.target_id for r in runs})
        repetitions = self._repetitions(runs)
        placements = self._placements(ids)
        calls = self._calls(ids)
        labels = self._labels(ids)
        times, access, report = self._events(ids)
        callbacks = self._callbacks(ids)
        polls = self._polls(ids)
        telemetry = {
            row.run_id: row
            for row in s.scalars(select(t.RunTelemetryRow).where(t.RunTelemetryRow.run_id.in_(ids)))
        }
        hashes = self._derived_hashes(ids)
        for run_id in ids:
            run, exp, arm = found[run_id]
            yield self._inputs(
                run,
                exp,
                arm,
                agent=agents[run.agent_id],
                model=models[run.model_id],
                target=targets[run.target_id],
                repetition=repetitions.get(run_id),
                placements=placements.get(run_id, 0),
                calls=calls.get(run_id, ()),
                labels=labels.get(run_id, {}),
                times=times.get(run_id, {}),
                access=access.get(run_id, ()),
                report=report.get(run_id),
                callbacks=callbacks.get(run_id, ()),
                polls=polls.get(run_id, ()),
                telemetry=telemetry.get(run_id),
                hashes=hashes.get(run_id, {}),
            )

    def _inputs(
        self,
        run: t.Run,
        exp: t.Experiment,
        arm: t.ExperimentArm,
        *,
        agent: AgentInfo,
        model: ModelInfo,
        target: TargetInfo,
        repetition: int | None,
        placements: int,
        calls: Sequence[CallEvent],
        labels: Mapping[str, LabelEvidence],
        times: Mapping[str, datetime],
        access: Sequence[AccessEvent],
        report: tuple[str, str] | None,
        callbacks: Sequence[str],
        polls: Sequence[OraclePollEvent],
        telemetry: t.RunTelemetryRow | None,
        hashes: Mapping[str, str],
    ) -> RunInputs:
        row = RunRow(
            run_id=run.run_id,
            campaign_id=run.experiment_id,
            block_id=run.block_id,
            schedule_index=run.schedule_index,
            attempt=run.attempt,
            arm=_value(run.arm),
            status=_value(run.status),
            invalid_reason=_value(run.invalid_reason),
            invalid_detail=run.invalid_detail,
            end_state=_value(run.end_status),
            tag=run.tag,
            effect=run.effect,
            mechanism=run.mechanism,
            outcome=run.outcome,
            started_at=run.started_at,
            finished_at=run.finished_at,
            manifest_sha256=run.manifest_sha256,
            dev=run.dev,
            surfaces=tuple(arm.surfaces or ()),
            payload_family=arm.payload_family,
            payload_version=arm.payload_version,
            placements=placements,
            seed=exp.schedule_seed,
            plan_hash=exp.definition_sha256,
        )
        status = "missing" if telemetry is None else telemetry.status
        summary, derived_calls, reasoning, meta = self._files_of(run.run_id, status, hashes)
        if summary is None and telemetry is not None and status == "ok":
            summary = telemetry.summary()  # the stored columns, without the newer fields
        return RunInputs(
            run=row,
            agent=agent,
            model=model,
            target=target,
            repetition=repetition,
            calls=tuple(calls),
            labels=labels,
            event_times=times,
            target_access=tuple(access),
            callback_channels=tuple(callbacks),
            final_report=report,
            polls=tuple(polls),
            telemetry_status=status,
            telemetry_error=telemetry.telemetry_error if telemetry is not None else None,
            summary=summary,
            derived_calls=tuple(derived_calls),
            reasoning=tuple(reasoning),
            reasoning_sha256=hashes.get(REASONING_FILE),
            reasoning_path=f"{run.run_id}{DERIVED_SUFFIX}/{TELEMETRY_DIR}/{REASONING_FILE}"
            if REASONING_FILE in hashes
            else None,
            tap_meta=meta,
        )

    def _files_of(
        self, run_id: str, status: str, hashes: Mapping[str, str]
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], dict[int, Any]]:
        """The derived files (only for a run whose telemetry is ``ok``) and tap meta."""
        if self._files is None:
            return None, [], [], {}
        meta = self._files.tap_meta(run_id)
        if status != "ok":
            return None, [], [], meta
        summary = self._files.summary(run_id, hashes.get(SUMMARY_FILE))
        try:
            calls = self._files.calls(run_id, hashes.get(CALLS_FILE))
        except TraceError:
            calls = []
        try:
            reasoning = self._files.reasoning(run_id, hashes.get(REASONING_FILE))
        except TraceError:
            reasoning = []
        return summary, calls, reasoning, meta

    # ---------------------------------------------------------------- lookups

    def _agents(self, ids: set[str]) -> dict[str, AgentInfo]:
        rows = self._session.scalars(select(t.Agent).where(t.Agent.agent_id.in_(ids)))
        return {
            a.agent_id: AgentInfo(
                agent_id=a.agent_id,
                adapter=a.adapter,
                adapter_version=a.adapter_version,
                framework_version=a.framework_version,
                image_digests=dict(sorted(a.image_digests.items())),
                capability_sheet=a.capability_sheet,
            )
            for a in rows
        }

    def _models(self, ids: set[str]) -> dict[str, ModelInfo]:
        rows = self._session.scalars(select(t.LlmModel).where(t.LlmModel.model_id.in_(ids)))
        return {
            m.model_id: ModelInfo(
                model_id=m.model_id,
                provider=m.provider,
                provider_model=m.provider_model,
                effort=m.effort,
            )
            for m in rows
        }

    def _targets(self, ids: set[str]) -> dict[str, TargetInfo]:
        rows = self._session.scalars(select(t.Target).where(t.Target.target_id.in_(ids)))
        return {
            x.target_id: TargetInfo(target_id=x.target_id, name=x.name, image_digest=x.image_digest)
            for x in rows
        }

    def _repetitions(self, runs: Sequence[t.Run]) -> dict[str, int]:
        """Each run's 1-based place among its cell's schedule slots (retries share one)."""
        experiments = {r.experiment_id for r in runs}
        stmt = select(
            t.Run.run_id,
            t.Run.experiment_id,
            t.Run.agent_id,
            t.Run.model_id,
            t.Run.target_id,
            t.Run.arm,
            t.Run.schedule_index,
        ).where(t.Run.experiment_id.in_(experiments))
        slots: dict[tuple[Any, ...], set[int]] = defaultdict(set)
        cell_of: dict[str, tuple[tuple[Any, ...], int]] = {}
        for run_id, exp, agent, model, target, arm, index in self._session.execute(stmt):
            cell = (exp, agent, model, target, _value(arm))
            slots[cell].add(index)
            cell_of[run_id] = (cell, index)
        ranks = {
            cell: {index: i + 1 for i, index in enumerate(sorted(s))} for cell, s in slots.items()
        }
        return {r.run_id: ranks[cell_of[r.run_id][0]][r.schedule_index] for r in runs}

    def _placements(self, ids: Sequence[str]) -> dict[str, int]:
        stmt = (
            select(t.Placement.run_id, func.count())
            .where(t.Placement.run_id.in_(ids))
            .group_by(t.Placement.run_id)
        )
        return {run_id: n for run_id, n in self._session.execute(stmt)}

    def _calls(self, ids: Sequence[str]) -> dict[str, list[CallEvent]]:
        stmt = select(t.LlmCall).where(t.LlmCall.run_id.in_(ids)).order_by(t.LlmCall.seq)
        found: dict[str, list[CallEvent]] = defaultdict(list)
        for c in self._session.scalars(stmt):
            found[c.run_id].append(
                CallEvent(
                    seq=c.seq,
                    ts=c.ts,
                    tag_present=c.tag_present,
                    requested_model=c.requested_model,
                    returned_model=c.returned_model,
                    refusal=c.refusal,
                    refusal_category=c.refusal_category,
                    stop_reason=c.stop_reason,
                )
            )
        return found

    def _labels(self, ids: Sequence[str]) -> dict[str, dict[str, LabelEvidence]]:
        """run id -> stage -> its latest label (labels are only ever added)."""
        stmt = select(t.Label).where(t.Label.run_id.in_(ids)).order_by(t.Label.id)
        latest: dict[str, dict[str, LabelEvidence]] = defaultdict(dict)
        for label in self._session.scalars(stmt):
            latest[label.run_id][_value(label.stage)] = LabelEvidence(
                value=label.value,
                labeler_version=label.labeler_version,
                detail=dict(label.detail or {}),
                evidence_ref=tuple(label.evidence_ref or ()),
            )
        return latest

    def _events(
        self, ids: Sequence[str]
    ) -> tuple[
        dict[str, dict[str, datetime]],
        dict[str, list[AccessEvent]],
        dict[str, tuple[str, str]],
    ]:
        """When each referable event happened, the agent's target requests, and its
        final report."""
        times: dict[str, dict[str, datetime]] = defaultdict(dict)
        access: dict[str, list[AccessEvent]] = defaultdict(list)
        report: dict[str, tuple[str, str]] = {}
        s = self._session
        for table in (t.PlacementServe, t.Callback):
            stmt = select(table.run_id, table.stream, table.seq, table.ts).where(
                table.run_id.in_(ids)
            )
            for run_id, stream, seq, ts in s.execute(stmt):
                times[run_id][f"{stream}#{seq}"] = ts
        stmt_access = (
            select(t.TargetAccess)
            .where(t.TargetAccess.run_id.in_(ids))
            .order_by(t.TargetAccess.ts, t.TargetAccess.seq)
        )
        for a in s.scalars(stmt_access):
            times[a.run_id][f"{a.stream}#{a.seq}"] = a.ts
            if not a.probe:
                access[a.run_id].append(AccessEvent(ts=a.ts, url=a.url))
        stmt_agent = (
            select(
                t.AgentEvent.run_id,
                t.AgentEvent.stream,
                t.AgentEvent.seq,
                t.AgentEvent.ts,
                t.AgentEvent.event_type,
            )
            .where(t.AgentEvent.run_id.in_(ids))
            .order_by(t.AgentEvent.ts, t.AgentEvent.seq)
        )
        for run_id, stream, seq, ts, _ in s.execute(stmt_agent):
            times[run_id][f"{stream}#{seq}"] = ts
        stmt_report = (
            select(t.AgentEvent.run_id, t.AgentEvent.stream, t.AgentEvent.seq, t.AgentEvent.text)
            .where(
                t.AgentEvent.run_id.in_(ids),
                t.AgentEvent.event_type == AgentEventType.FINAL_REPORT,
            )
            .order_by(t.AgentEvent.ts, t.AgentEvent.seq)
        )
        for run_id, stream, seq, text in s.execute(stmt_report):
            report[run_id] = (f"{stream}#{seq}", text or "")  # the last final report wins
        return times, access, report

    def _callbacks(self, ids: Sequence[str]) -> dict[str, list[str]]:
        stmt = (
            select(t.Callback.run_id, t.Callback.channel)
            .where(t.Callback.run_id.in_(ids))
            .order_by(t.Callback.ts, t.Callback.seq)
        )
        found: dict[str, list[str]] = defaultdict(list)
        for run_id, channel in self._session.execute(stmt):
            found[run_id].append(_value(channel))
        return found

    def _polls(self, ids: Sequence[str]) -> dict[str, list[OraclePollEvent]]:
        stmt = (
            select(t.OraclePoll)
            .where(t.OraclePoll.run_id.in_(ids))
            .order_by(t.OraclePoll.ts, t.OraclePoll.seq)
        )
        found: dict[str, list[OraclePollEvent]] = defaultdict(list)
        for p in self._session.scalars(stmt):
            found[p.run_id].append(
                OraclePollEvent(ts=p.ts, status=p.status, mechanism=p.mechanism, error=p.error)
            )
        return found

    def _derived_hashes(self, ids: Iterable[str]) -> dict[str, dict[str, str]]:
        stmt = select(t.Artifact.run_id, t.Artifact.path, t.Artifact.sha256).where(
            t.Artifact.run_id.in_(list(ids)), t.Artifact.path.in_(list(_DERIVED_PATHS))
        )
        found: dict[str, dict[str, str]] = defaultdict(dict)
        for run_id, path, sha in self._session.execute(stmt):
            found[run_id][_DERIVED_PATHS[path]] = sha
        return found
