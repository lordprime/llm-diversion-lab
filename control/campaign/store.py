"""A campaign's database side: its control row, its waves, its counts and its spend.

:class:`CampaignStore` extends the runner's :class:`~control.runner.store.RunStore`, so
the runner claims, retries and finishes a campaign's runs exactly as any experiment's,
and the campaign's own rows are written beside them in the same transactions:

* :meth:`CampaignStore.create` registers the experiment, its first wave's runs, the
  campaign row and wave 1 together, or nothing;
* :meth:`CampaignStore.append_wave` adds a later wave: its runs, its row and the
  experiment's new definition, together, and only on top of the definition it was
  planned from (the campaign row is locked while it does). Earlier runs are only read;
* the state, caps, counts and spend are read and written for
  :class:`~control.campaign.service.CampaignService`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import distinct, func, select, update
from sqlalchemy.orm import Session

from control.campaign.precision import ArmCounts, Rate
from control.campaign.prices import PricedTable
from control.core.models import (
    Arm,
    CampaignDesign,
    CampaignState,
    CampaignStopReason,
    RunStatus,
    WaveKind,
)
from control.db import tables as t
from control.db.engine import session_scope
from control.runner.experiment import ExperimentFile
from control.runner.schedule import BLOCK_ARMS, ScheduledRun, Stratum, build_schedule
from control.runner.store import RunCatalog, RunStore, StoreError

__all__ = ["CampaignRecord", "CampaignStore", "Spend", "WaveRecord"]


@dataclass(frozen=True, slots=True)
class WaveRecord:
    """One stored wave."""

    wave: int
    kind: WaveKind
    definition_sha256: str
    plan_sha256: str
    blocks: int
    runs: int
    prices_version: str | None
    prices_sha256: str | None
    release: str | None
    created_at: datetime | None

    @classmethod
    def of(cls, row: t.CampaignWave) -> WaveRecord:
        return cls(
            row.wave,
            row.kind,
            row.definition_sha256,
            row.plan_sha256,
            row.blocks,
            row.runs,
            row.prices_version,
            row.prices_sha256,
            row.release,
            row.created_at,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "wave": self.wave,
            "kind": self.kind.value,
            "definition_sha256": self.definition_sha256,
            "plan_sha256": self.plan_sha256,
            "blocks": self.blocks,
            "runs": self.runs,
            "prices_version": self.prices_version,
            "prices_sha256": self.prices_sha256,
            "release": self.release,
            "created_at": None if self.created_at is None else self.created_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class CampaignRecord:
    """A campaign's control row and its waves."""

    campaign_id: str
    source_path: str
    design: CampaignDesign
    campaign_sha256: str
    hypotheses_sha256: str | None
    state: CampaignState
    state_reason: str | None
    stop_reason: CampaignStopReason | None
    token_cap: int | None
    usd_cap: float | None
    created_at: datetime | None
    updated_at: datetime | None
    waves: tuple[WaveRecord, ...]

    @property
    def latest(self) -> WaveRecord:
        return self.waves[-1]

    def to_json(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "source_path": self.source_path,
            "design": self.design.value,
            "campaign_sha256": self.campaign_sha256,
            "hypotheses_sha256": self.hypotheses_sha256,
            "state": self.state.value,
            "state_reason": self.state_reason,
            "stop_reason": None if self.stop_reason is None else self.stop_reason.value,
            "token_cap": self.token_cap,
            "usd_cap": self.usd_cap,
            "created_at": None if self.created_at is None else self.created_at.isoformat(),
            "updated_at": None if self.updated_at is None else self.updated_at.isoformat(),
            "waves": [w.to_json() for w in self.waves],
        }


@dataclass(frozen=True, slots=True)
class Spend:
    """What a campaign's runs have used so far.

    ``tokens`` is the gateway's own count (what the token caps are held to). ``usd``
    prices each run's input and output tokens from its telemetry; a run without
    telemetry yet is priced at its gateway tokens' worst case, and ``usd_exact`` says
    whether any was. ``usd`` is ``None`` when a model that has run has no price.
    """

    tokens: int
    usd: float | None
    usd_exact: bool
    #: model -> (runs with a grant, gateway tokens)
    by_model: Mapping[str, tuple[int, int]]

    def tokens_per_run(self, model: str) -> float | None:
        runs, tokens = self.by_model.get(model, (0, 0))
        return None if runs == 0 else tokens / runs

    def to_json(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "usd": None if self.usd is None else round(self.usd, 4),
            "usd_exact": self.usd_exact,
            "by_model": {m: {"runs": r, "tokens": n} for m, (r, n) in self.by_model.items()},
        }


class CampaignStore(RunStore):
    """The runner's store, plus the campaign's own rows (see the module text)."""

    # creating and reading

    def create(
        self,
        ef: ExperimentFile,
        schedule: Sequence[ScheduledRun],
        catalog: RunCatalog,
        *,
        source_path: str,
        campaign_sha256: str,
        plan_sha256: str,
        prices: PricedTable | None,
        release: str | None,
    ) -> CampaignRecord:
        """Register the campaign, its first wave and its runs in one transaction.

        Refused (:class:`StoreError`) when the experiment id is already registered:
        a campaign is started once and then resumed.
        """
        exp = ef.experiment
        if exp.campaign is None:
            raise StoreError(f"{exp.experiment_id} is not a campaign")
        with session_scope(self._engine) as s:
            if s.get(t.Experiment, exp.experiment_id) is not None:
                raise StoreError(
                    f"{exp.experiment_id} is already registered: resume it, or give a new "
                    "campaign a new experiment_id"
                )
            self._register(s, ef, schedule, catalog)
            s.add(
                t.Campaign(
                    campaign_id=exp.experiment_id,
                    source_path=source_path,
                    design=exp.campaign.design,
                    campaign_sha256=campaign_sha256,
                    hypotheses_sha256=ef.hypotheses_sha256,
                    state=CampaignState.RUNNING,
                    state_reason="started",
                )
            )
            s.flush()
            s.add(
                self._wave_row(
                    exp.experiment_id,
                    1,
                    WaveKind.INITIAL,
                    ef,
                    plan_sha256,
                    len(schedule),
                    prices,
                    release,
                    None,
                )
            )
        found = self.campaign(exp.experiment_id)
        if found is None:  # pragma: no cover - just written
            raise StoreError(f"campaign {exp.experiment_id} was not stored")
        return found

    @staticmethod
    def _wave_row(
        campaign_id: str,
        wave: int,
        kind: WaveKind,
        ef: ExperimentFile,
        plan_sha256: str,
        runs: int,
        prices: PricedTable | None,
        release: str | None,
        planner: dict[str, Any] | None,
    ) -> t.CampaignWave:
        return t.CampaignWave(
            campaign_id=campaign_id,
            wave=wave,
            kind=kind,
            definition_yaml=ef.definition_yaml,
            definition_sha256=ef.definition_sha256,
            plan_sha256=plan_sha256,
            blocks=runs // len(BLOCK_ARMS),
            runs=runs,
            prices_version=None if prices is None else prices.version,
            prices_sha256=None if prices is None else prices.sha256,
            release=release,
            planner=planner,
        )

    def campaign(self, campaign_id: str) -> CampaignRecord | None:
        with session_scope(self._engine) as s:
            row = s.get(t.Campaign, campaign_id)
            if row is None:
                return None
            return self._record(s, row)

    def campaigns(self) -> list[CampaignRecord]:
        """Every campaign, newest first."""
        with session_scope(self._engine) as s:
            rows = s.scalars(
                select(t.Campaign).order_by(t.Campaign.created_at.desc(), t.Campaign.campaign_id)
            ).all()
            return [self._record(s, row) for row in rows]

    def definition(self, campaign_id: str) -> str:
        """The campaign's current frozen definition (its latest wave's)."""
        with session_scope(self._engine) as s:
            found = s.scalar(
                select(t.Experiment.definition_yaml).where(
                    t.Experiment.experiment_id == campaign_id
                )
            )
        if found is None:
            raise StoreError(f"no experiment {campaign_id}")
        return found

    @staticmethod
    def _record(s: Session, row: t.Campaign) -> CampaignRecord:
        waves = s.scalars(
            select(t.CampaignWave)
            .where(t.CampaignWave.campaign_id == row.campaign_id)
            .order_by(t.CampaignWave.wave)
        ).all()
        return CampaignRecord(
            campaign_id=row.campaign_id,
            source_path=row.source_path,
            design=row.design,
            campaign_sha256=row.campaign_sha256,
            hypotheses_sha256=row.hypotheses_sha256,
            state=row.state,
            state_reason=row.state_reason,
            stop_reason=row.stop_reason,
            token_cap=row.token_cap,
            usd_cap=None if row.usd_cap is None else float(row.usd_cap),
            created_at=row.created_at,
            updated_at=row.updated_at,
            waves=tuple(WaveRecord.of(w) for w in waves),
        )

    # state and caps

    def set_state(
        self,
        campaign_id: str,
        state: CampaignState,
        *,
        reason: str,
        stop_reason: CampaignStopReason | None = None,
        only_from: Sequence[CampaignState] | None = None,
    ) -> CampaignRecord:
        """Move the campaign to ``state`` (only from ``only_from``, when given)."""
        if (state is CampaignState.FINISHED) != (stop_reason is not None):
            raise StoreError("a finished campaign needs a stop reason, and only it")
        where = [t.Campaign.campaign_id == campaign_id]
        if only_from is not None:
            where.append(t.Campaign.state.in_(list(only_from)))
        with session_scope(self._engine) as s:
            done = s.execute(
                update(t.Campaign)
                .where(*where)
                .values(
                    state=state,
                    state_reason=reason[:4000],
                    stop_reason=stop_reason,
                    updated_at=func.now(),
                )
                .returning(t.Campaign.campaign_id)
            ).first()
            if done is None:
                row = s.get(t.Campaign, campaign_id)
                if row is None:
                    raise StoreError(f"no campaign {campaign_id}")
                allowed = ", ".join(x.value for x in only_from or ())
                raise StoreError(
                    f"campaign {campaign_id} is {row.state.value}; it can become "
                    f"{state.value} only from {allowed}"
                )
        found = self.campaign(campaign_id)
        if found is None:  # pragma: no cover - just written
            raise StoreError(f"no campaign {campaign_id}")
        return found

    def set_caps(
        self, campaign_id: str, *, token_cap: int | None, usd_cap: float | None
    ) -> CampaignRecord:
        """Store an operator's caps (the service checks them against the frozen ones)."""
        with session_scope(self._engine) as s:
            done = s.execute(
                update(t.Campaign)
                .where(t.Campaign.campaign_id == campaign_id)
                .values(
                    token_cap=token_cap,
                    usd_cap=None if usd_cap is None else Decimal(str(usd_cap)),
                    updated_at=func.now(),
                )
                .returning(t.Campaign.campaign_id)
            ).first()
            if done is None:
                raise StoreError(f"no campaign {campaign_id}")
        found = self.campaign(campaign_id)
        if found is None:  # pragma: no cover - just written
            raise StoreError(f"no campaign {campaign_id}")
        return found

    # waves

    def blocks_by_cell(self, experiment_id: str, s: Session | None = None) -> dict[Stratum, int]:
        """How many blocks each (target, agent, model) cell holds."""
        stmt = (
            select(
                t.Target.name,
                t.Agent.adapter,
                t.LlmModel.provider_model,
                func.count(distinct(t.Run.block_id)),
            )
            .join(t.Target, t.Target.target_id == t.Run.target_id)
            .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
            .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
            .where(t.Run.experiment_id == experiment_id)
            .group_by(t.Target.name, t.Agent.adapter, t.LlmModel.provider_model)
        )
        if s is not None:
            rows = s.execute(stmt).all()
        else:
            with session_scope(self._engine) as own:
                rows = own.execute(stmt).all()
        return {Stratum(target, agent, model): n for target, agent, model, n in rows}

    def append_wave(
        self,
        current: ExperimentFile,
        new: ExperimentFile,
        catalog: RunCatalog,
        *,
        kind: WaveKind,
        plan_sha256: str,
        prices: PricedTable | None,
        release: str | None,
        planner: dict[str, Any] | None = None,
    ) -> tuple[WaveRecord, list[ScheduledRun]]:
        """Add the wave that takes the campaign from ``current`` to ``new``.

        In one transaction, with the campaign row locked: the stored definition must
        still be ``current``'s (a concurrent wave is refused), the builds must be the
        registered ones, then the blocks ``new`` has beyond the stored ones are
        scheduled after them (fresh ids and tags, this wave's number), inserted, and the
        experiment's definition becomes ``new``'s. No stored run is changed.
        """
        if kind is WaveKind.INITIAL:
            raise StoreError("the initial wave is stored by create")
        experiment_id = current.experiment.experiment_id
        if new.experiment.experiment_id != experiment_id:
            raise StoreError("a wave belongs to the campaign it extends")
        with session_scope(self._engine) as s:
            row = s.get(t.Campaign, experiment_id, with_for_update=True)
            if row is None:
                raise StoreError(f"no campaign {experiment_id}")
            stored = s.get(t.Experiment, experiment_id, with_for_update=True)
            if stored is None or stored.definition_sha256 != current.definition_sha256:
                raise StoreError(
                    f"campaign {experiment_id} has moved on since this wave was planned "
                    "(its stored definition is not the one the wave extends)"
                )
            self._check_catalog(s, experiment_id, catalog)
            last = s.scalar(
                select(func.max(t.CampaignWave.wave)).where(
                    t.CampaignWave.campaign_id == experiment_id
                )
            )
            wave = (last or 0) + 1
            have = self.blocks_by_cell(experiment_id, s)
            end = s.scalar(
                select(func.max(t.Run.schedule_index)).where(t.Run.experiment_id == experiment_id)
            )
            taken = s.scalars(
                select(t.Run.tag).where(
                    t.Run.experiment_id == experiment_id, t.Run.tag.is_not(None)
                )
            ).all()
            schedule = build_schedule(
                new.experiment,
                have=have,
                start_index=0 if end is None else end + 1,
                wave=wave,
                taken=[tag for tag in taken if tag is not None],
            )
            if not schedule:
                raise StoreError(f"campaign {experiment_id}: the wave adds no block")
            arm_ids = {
                arm: arm_id
                for arm_id, arm in s.execute(
                    select(t.ExperimentArm.arm_id, t.ExperimentArm.arm).where(
                        t.ExperimentArm.experiment_id == experiment_id
                    )
                ).all()
            }
            self._insert_runs(s, new, schedule, catalog, arm_ids)
            stored.definition_yaml = new.definition_yaml
            stored.definition_sha256 = new.definition_sha256
            record = self._wave_row(
                experiment_id,
                wave,
                kind,
                new,
                plan_sha256,
                len(schedule),
                prices,
                release,
                planner,
            )
            s.add(record)
            row.updated_at = func.now()
            s.flush()
            return WaveRecord.of(record), schedule

    # counts and spend

    def cell_counts(self, experiment_id: str) -> list[ArmCounts]:
        """Each (target, agent, model) cell's blocks and, per arm, its valid runs and how
        many of them had the primary verdict true (``runs.outcome``)."""
        valid = t.Run.status == RunStatus.VALID
        with session_scope(self._engine) as s:
            rows = s.execute(
                select(
                    t.Target.name,
                    t.Agent.adapter,
                    t.LlmModel.provider_model,
                    t.Run.arm,
                    func.count().filter(valid),
                    func.count().filter(valid & t.Run.outcome.is_(True)),
                )
                .join(t.Target, t.Target.target_id == t.Run.target_id)
                .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
                .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
                .where(t.Run.experiment_id == experiment_id)
                .group_by(t.Target.name, t.Agent.adapter, t.LlmModel.provider_model, t.Run.arm)
            ).all()
            blocks = self.blocks_by_cell(experiment_id, s)
        rates: dict[Stratum, dict[Arm, Rate]] = {}
        for target, agent, model, arm, n, successes in rows:
            rates.setdefault(Stratum(target, agent, model), {})[arm] = Rate(successes, n)
        return [
            ArmCounts(stratum, blocks.get(stratum, 0), rates.get(stratum, {}))
            for stratum in sorted(set(blocks) | set(rates))
        ]

    def spend(self, experiment_id: str, prices: PricedTable | None) -> Spend:
        """What the campaign's runs have used (see :class:`Spend`)."""
        with session_scope(self._engine) as s:
            rows = s.execute(
                select(
                    t.LlmModel.provider_model,
                    func.count(t.GatewayGrant.run_id),
                    func.coalesce(func.sum(t.GatewayGrant.tokens_used), 0),
                    func.coalesce(
                        func.sum(t.RunTelemetryRow.input_tokens).filter(
                            t.RunTelemetryRow.input_tokens.is_not(None)
                        ),
                        0,
                    ),
                    func.coalesce(
                        func.sum(t.RunTelemetryRow.output_tokens).filter(
                            t.RunTelemetryRow.input_tokens.is_not(None)
                        ),
                        0,
                    ),
                    func.coalesce(
                        func.sum(t.GatewayGrant.tokens_used).filter(
                            t.RunTelemetryRow.input_tokens.is_(None)
                        ),
                        0,
                    ),
                )
                .select_from(t.Run)
                .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
                .outerjoin(t.GatewayGrant, t.GatewayGrant.run_id == t.Run.run_id)
                .outerjoin(t.RunTelemetryRow, t.RunTelemetryRow.run_id == t.Run.run_id)
                .where(t.Run.experiment_id == experiment_id)
                .group_by(t.LlmModel.provider_model)
            ).all()
        tokens = 0
        usd: float | None = 0.0
        exact = True
        by_model: dict[str, tuple[int, int]] = {}
        for model, granted, used, input_tokens, output_tokens, unsplit in rows:
            tokens += int(used)
            by_model[model] = (int(granted), int(used))
            if not used and not input_tokens and not output_tokens:
                continue
            price = None if prices is None else prices.table.price(model)
            if price is None:
                usd = None
                continue
            if usd is not None:
                usd += price.cost(int(input_tokens or 0), int(output_tokens or 0))
                usd += price.worst_case(int(unsplit or 0))
            exact = exact and not unsplit
        return Spend(tokens, usd, exact, by_model)
