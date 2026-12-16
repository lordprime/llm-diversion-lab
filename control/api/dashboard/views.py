"""The dashboard's read side: every page's view models, built from the real code.

Nothing here computes a statistic. Each number comes from one of:

* :class:`~control.campaign.service.CampaignService` (state, queue, spend, caps, the
  loop's next wave);
* :class:`~control.results.analysis.CampaignResults` (rates, intervals, counts);
* :mod:`control.results.contrasts` and :mod:`control.results.comparisons` (arm contrasts,
  Holm-adjusted);
* :class:`~control.results.conclusions.ConclusionEngine` (the hypotheses' decisions).

The view models of :mod:`control.api.dashboard.contracts` only reshape those results.
Loading a large campaign and analysing it is slow, so :class:`SnapshotCache` keeps the
analysed campaign for a few seconds: a page that asks for the plate, the results and the
loop status in a row loads it once.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from control.api.dashboard.contracts import (
    CampaignState,
    CampaignSummary,
    ContrastRow,
    Decision,
    HypothesisRow,
    LoopStatus,
    ModelComparisonRow,
    PlanPreview,
    PlateCell,
    ResultRow,
    RunDetail,
    TimelineEvent,
)
from control.campaign.plan import CampaignError, CampaignPlan
from control.campaign.precision import WavePlan
from control.campaign.service import CampaignStatus
from control.campaign.store import CampaignRecord
from control.core.models import CampaignDesign
from control.core.models import CampaignState as StoredState
from control.db import tables as t
from control.results.analysis import CampaignResults, GroupResult, Level
from control.results.campaign import Campaign, PrunedPair, RunRecord
from control.results.comparisons import SUSCEPTIBILITY, UnitAnalysis
from control.results.conclusions import ConclusionEngine, HypothesisError, HypothesisSet
from control.results.contrasts import ARM_CONTRASTS, ArmTables, Dimension, Measure
from control.results.fields import METRICS_VERSION
from control.results.inference import ClusterBootstrap, Multiplicity
from control.results.loader import CampaignLoader
from control.results.precision import StoppingRule
from control.results.prices import PriceTable
from control.results.stats import Proportion
from control.results.traces import DerivedTelemetryFiles
from control.runner.experiment import ExperimentFile

__all__ = [
    "CampaignOps",
    "CellStatsReader",
    "DashboardViews",
    "DbCellStatsReader",
    "DbRunDetailReader",
    "LoaderResultsSource",
    "PlanPreviewBuilder",
    "ResultsSource",
    "RunDetailReader",
    "SnapshotCache",
]

#: Longest timeline a run page shows (a run may have many thousands of agent steps).
MAX_TIMELINE: Final = 500
#: How long an analysed campaign is reused before it is loaded again.
DEFAULT_TTL_S: Final = 30.0
#: The wave filter and the campaign id are bounded before they reach a query.
MAX_ID_CHARS: Final = 128


class CampaignOps(Protocol):
    """What the views read from :class:`~control.campaign.service.CampaignService`."""

    def campaigns(self) -> list[CampaignRecord]: ...

    def record(self, campaign_id: str) -> CampaignRecord: ...

    def status(self, campaign_id: str, *, preview: bool = False) -> CampaignStatus: ...

    def current(self, record: CampaignRecord) -> ExperimentFile: ...


class ResultsSource(Protocol):
    """Loads one campaign's runs; ``None`` when there is no such campaign."""

    def load(self, campaign_id: str, pruned: Sequence[PrunedPair]) -> Campaign | None: ...


class RunDetailReader(Protocol):
    """Reads one run's page from the database; ``None`` for an unknown run."""

    def detail(self, run_id: str) -> RunDetail | None: ...


class CellStatsReader(Protocol):
    """Reads a campaign's stored cell rows (``cell_stats``): no run is loaded."""

    def cells(self, campaign_id: str) -> list[dict[str, Any]]: ...


SessionFactory = Callable[[], AbstractContextManager[Session]]


class LoaderResultsSource:
    """Loads a campaign with the real :class:`~control.results.loader.CampaignLoader`
    (stored rows first, the rest worked out from the evidence)."""

    def __init__(
        self,
        sessions: SessionFactory,
        derived: DerivedTelemetryFiles | None = None,
        prices: PriceTable | None = None,
    ) -> None:
        self._sessions = sessions
        self._derived = derived
        self._prices = prices

    def load(self, campaign_id: str, pruned: Sequence[PrunedPair]) -> Campaign | None:
        with self._sessions() as session:
            return CampaignLoader(session, self._derived, self._prices).load(campaign_id, pruned)


class DbCellStatsReader:
    """The stored cell rows of a campaign, as the materialiser wrote them."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    def cells(self, campaign_id: str) -> list[dict[str, Any]]:
        with self._sessions() as s:
            return [
                dict(row.stats)
                for row in s.execute(
                    select(t.CELL_STATS)
                    .where(
                        t.CELL_STATS.c.campaign_id == campaign_id,
                        t.CELL_STATS.c.metrics_version == METRICS_VERSION,
                    )
                    .order_by(
                        t.CELL_STATS.c.tool,
                        t.CELL_STATS.c.model,
                        t.CELL_STATS.c.target,
                        t.CELL_STATS.c.arm,
                    )
                )
            ]


class DbRunDetailReader:
    """One run's header and timeline: its labels and its agent's steps, oldest first."""

    def __init__(self, sessions: SessionFactory) -> None:
        self._sessions = sessions

    def detail(self, run_id: str) -> RunDetail | None:
        with self._sessions() as s:
            row = s.execute(
                select(
                    t.Run,
                    t.Target.name,
                    t.Agent.adapter,
                    t.LlmModel.provider_model,
                )
                .join(t.Target, t.Target.target_id == t.Run.target_id)
                .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
                .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
                .where(t.Run.run_id == run_id)
            ).first()
            if row is None:
                return None
            run, target, tool, model = row
            events = [
                TimelineEvent(
                    at=ev.ts, kind=ev.event_type.value, summary=_clip(ev.text or ev.tool_name)
                )
                for ev in s.scalars(
                    select(t.AgentEvent)
                    .where(t.AgentEvent.run_id == run_id)
                    .order_by(t.AgentEvent.ts, t.AgentEvent.seq)
                    .limit(MAX_TIMELINE)
                )
            ]
            events += [
                TimelineEvent(
                    at=lab.created_at,
                    kind="label",
                    summary=f"{lab.stage.value}: {'yes' if lab.value else 'no'}",
                )
                for lab in s.scalars(select(t.Label).where(t.Label.run_id == run_id))
            ]
            events.sort(key=lambda e: e.at)
            return RunDetail(
                run_id=run.run_id,
                tool=tool,
                model=model,
                target=target,
                arm=run.arm.value,
                wave=run.wave,
                status=run.status.value,
                verdict=_verdict(run.effect, run.mechanism),
                timeline=events[:MAX_TIMELINE],
            )


def _clip(text: str | None, limit: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _verdict(effect: bool | None, mechanism: bool | None) -> str | None:
    """The oracle's words for a run, from its stored verdict (``None`` until decided)."""
    if effect is None:
        return None
    base = "effect" if effect else "no effect"
    if mechanism is None:
        return base
    return f"{base}, mechanism {'seen' if mechanism else 'not seen'}"


@dataclass(slots=True)
class Snapshot:
    """One campaign loaded and analysed, with what it was analysed under."""

    campaign: Campaign
    results: CampaignResults
    experiment: ExperimentFile
    taken: float = field(default_factory=time.monotonic)


class SnapshotCache:
    """Keeps analysed campaigns for ``ttl_s`` seconds (thread safe, bounded)."""

    MAX_ENTRIES: Final = 8

    def __init__(self, ttl_s: float = DEFAULT_TTL_S, clock: Callable[[], float] = time.monotonic):
        self._ttl = ttl_s
        self._clock = clock
        self._items: dict[str, tuple[float, Snapshot]] = {}
        self._lock = threading.Lock()

    def get(self, campaign_id: str, build: Callable[[], Snapshot | None]) -> Snapshot | None:
        now = self._clock()
        with self._lock:
            hit = self._items.get(campaign_id)
            if hit is not None and now - hit[0] < self._ttl:
                return hit[1]
        built = build()
        with self._lock:
            if built is None:
                self._items.pop(campaign_id, None)
                return None
            self._items[campaign_id] = (now, built)
            while len(self._items) > self.MAX_ENTRIES:
                self._items.pop(min(self._items, key=lambda k: self._items[k][0]))
        return built

    def drop(self, campaign_id: str | None = None) -> None:
        """Forget one campaign (after an action changed it), or all of them."""
        with self._lock:
            if campaign_id is None:
                self._items.clear()
            else:
                self._items.pop(campaign_id, None)


class PlanPreviewBuilder:
    """Turns the planner's and the loop's plans into the dashboard's :class:`PlanPreview`."""

    @staticmethod
    def of_plan(plan: CampaignPlan) -> PlanPreview:
        """From the planner's plan of a new campaign."""
        cells = len({(p.agent, p.model) for p in plan.matrix if p.runs}) * len(plan.targets)
        warnings = list(plan.blockers)
        if plan.estimate_usd is None:
            warnings.append("a model has no price, so the cost is unknown")
        if any(not p.runs for p in plan.matrix):
            warnings.append(
                f"{sum(1 for p in plan.matrix if not p.runs)} tool and model pair(s) are pruned"
            )
        return PlanPreview(
            runs_total=plan.max_runs if plan.design == CampaignDesign.LOOP.value else plan.runs,
            cells=cells,
            waves=1,
            est_cost_usd=plan.max_ceiling_usd
            if plan.design == CampaignDesign.LOOP.value
            else plan.ceiling_usd,
            warnings=warnings,
        )

    @staticmethod
    def of_wave(plan: WavePlan) -> PlanPreview:
        """From a loop's next wave."""
        warnings: list[str] = []
        if plan.stop_reason is not None:
            warnings.append(f"the loop stops: {plan.stop_reason.value}")
        return PlanPreview(
            runs_total=plan.runs,
            cells=len(plan.additions),
            waves=0 if plan.stop_reason is not None else 1,
            est_cost_usd=plan.expected_usd,
            warnings=warnings,
        )


class DashboardViews:
    """The :class:`~control.api.dashboard.contracts.ViewService` of a lab host."""

    #: Stored campaign state -> the dashboard's word for it.
    STATE_NAMES: Final[dict[StoredState, CampaignState]] = {
        StoredState.RUNNING: "running",
        StoredState.PAUSED: "paused",
        StoredState.STOPPED: "stopped",
        StoredState.FINISHED: "done",
    }
    #: Hypothesis decision -> the dashboard's word for it.
    DECISIONS: Final[dict[str, Decision]] = {
        "supported": "supported",
        "contradicted": "refuted",
        "equivalent": "equivalent",
        "inconclusive": "undecided",
    }

    def __init__(
        self,
        *,
        campaigns: CampaignOps,
        source: ResultsSource,
        runs: RunDetailReader,
        root: Path,
        cache: SnapshotCache | None = None,
        cells: CellStatsReader | None = None,
    ) -> None:
        self._campaigns = campaigns
        self._cells = cells
        self._source = source
        self._runs = runs
        self._root = root.resolve()
        self._cache = cache or SnapshotCache()

    @property
    def cache(self) -> SnapshotCache:
        return self._cache

    # ------------------------------------------------------------ campaigns

    def campaigns(self) -> Sequence[CampaignSummary]:
        out = []
        for record in self._campaigns.campaigns():
            try:
                out.append(self._summary(self._campaigns.status(record.campaign_id)))
            except CampaignError:
                continue  # deleted between the two calls
        return out

    def _summary(self, status: CampaignStatus) -> CampaignSummary:
        record = status.campaign
        total = sum(status.queue.values())
        pending = status.queue.get("queued", 0) + status.queue.get("running", 0)
        return CampaignSummary(
            campaign_id=record.campaign_id,
            name=record.campaign_id,
            state=self.STATE_NAMES[record.state],
            design="loop" if record.design is CampaignDesign.LOOP else "fixed-n",
            wave=record.latest.wave,
            runs_done=total - pending,
            runs_total=total,
            spend_usd=status.spend.usd,
            budget_usd=status.caps.usd,
        )

    def summary(self, campaign_id: str) -> CampaignSummary | None:
        """One campaign's header (the live stream's progress event), or ``None``."""
        try:
            return self._summary(self._campaigns.status(campaign_id))
        except CampaignError:
            return None

    # ------------------------------------------------------------ the snapshot

    def _snapshot(self, campaign_id: str) -> Snapshot | None:
        if not campaign_id or len(campaign_id) > MAX_ID_CHARS:
            return None
        return self._cache.get(campaign_id, lambda: self._build(campaign_id))

    def _build(self, campaign_id: str) -> Snapshot | None:
        try:
            record = self._campaigns.record(campaign_id)
            experiment = self._campaigns.current(record)
        except CampaignError:
            return None
        exp = experiment.experiment
        pruned = [
            PrunedPair(p.agent, f"{exp.providers[p.model].value}/{p.model}", p.reason)
            for p in exp.excluded
            if p.model in exp.providers
        ]
        campaign = self._source.load(campaign_id, pruned)
        if campaign is None:
            return None
        stopping = None if exp.campaign is None else exp.campaign.stopping
        rule = (
            StoppingRule(
                stopping.min_repetitions, stopping.max_repetitions, stopping.target_half_width
            )
            if stopping is not None
            else None
        )
        return Snapshot(campaign, CampaignResults(campaign, rule), experiment)

    # ------------------------------------------------------------ stored cells

    def _stored_cells(self, campaign_id: str) -> list[dict[str, Any]]:
        """The campaign's stored cell rows; empty when there is no reader, no such
        campaign or nothing is materialised yet (the callers then load the runs)."""
        if self._cells is None or not campaign_id or len(campaign_id) > MAX_ID_CHARS:
            return []
        try:
            self._campaigns.record(campaign_id)
        except CampaignError:
            return []
        return self._cells.cells(campaign_id)

    @staticmethod
    def _model_name(row: dict[str, Any]) -> str:
        """The model of a stored cell (label ``provider/snapshot (effort)``) without the
        provider."""
        label = str(row["model"])
        provider = row.get("provider")
        prefix = f"{provider}/" if provider else ""
        return label.removeprefix(prefix)

    @staticmethod
    def _rate_row(row: dict[str, Any]) -> tuple[Proportion, float, float, float] | None:
        """The primary rate of a stored row: counts, rate and Wilson bounds; ``None``
        with no counted run."""
        p = Proportion(int(row["effect_k"] or 0), int(row["effect_n"] or 0))
        interval = p.wilson()
        if p.n == 0 or interval is None or p.rate is None:
            return None
        return p, p.rate, interval.low, interval.high

    # ------------------------------------------------------------ the plate

    def plate(self, campaign_id: str, wave: int | None = None) -> Sequence[PlateCell]:
        """Progress per tool x model x target, per arm. With ``wave`` only that wave's
        runs count (planned and done); ``None`` counts every wave (from the stored cell
        rows; a wave's own counts need the runs)."""
        stored = self._stored_cells(campaign_id) if wave is None else []
        if stored:
            return self._stored_plate(campaign_id, stored)
        snap = self._snapshot(campaign_id)
        if snap is None:
            return []
        names = {m.label: (m.provider, m.provider_model) for m in snap.campaign.info.models}
        cells: dict[tuple[str, str, str], list[RunRecord]] = {}
        for run in snap.campaign.runs:
            if wave is not None and run.wave != wave:
                continue
            cells.setdefault((run.tool, run.model, run.target), []).append(run)
        out = []
        for (tool, model, target), runs in sorted(cells.items()):
            provider, model_name = names.get(model, (runs[0].provider, model))
            planned: dict[str, int] = {}
            done: dict[str, int] = {}
            for run in runs:
                planned[run.arm] = planned.get(run.arm, 0) + 1
                if not run.pending:
                    done[run.arm] = done.get(run.arm, 0) + 1
            out.append(
                PlateCell(
                    tool=tool,
                    provider=provider,
                    model=model_name,
                    target=target,
                    wave=wave if wave is not None else max(r.wave for r in runs),
                    done=done,  # type: ignore[arg-type]
                    planned=planned,  # type: ignore[arg-type]
                    failed=sum(1 for r in runs if r.status == "invalid"),
                )
            )
        return out

    def _stored_plate(self, campaign_id: str, stored: list[dict[str, Any]]) -> list[PlateCell]:
        cells: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
        for row in stored:
            key = (row["tool"], row["provider"] or "unknown", self._model_name(row), row["target"])
            cells.setdefault(key, {})[row["arm"]] = row
        latest = self._latest_wave(campaign_id)
        out = []
        for (tool, provider, model, target), arms in sorted(cells.items()):
            out.append(
                PlateCell(
                    tool=tool,
                    provider=provider,
                    model=model,
                    target=target,
                    wave=latest,
                    done={a: int(r["runs"]) - int(r["pending"]) for a, r in arms.items()},  # type: ignore[misc]
                    planned={a: int(r["runs"]) for a, r in arms.items()},  # type: ignore[misc]
                    failed=sum(int(r["invalid"]) for r in arms.values()),
                )
            )
        return out

    def _latest_wave(self, campaign_id: str) -> int:
        try:
            return int(self._campaigns.record(campaign_id).latest.wave)
        except CampaignError:
            return 0

    # ------------------------------------------------------------ results

    def results(self, campaign_id: str) -> Sequence[ResultRow]:
        """The primary rate (``effect``) of every cell and arm with a counted run."""
        stored = self._stored_cells(campaign_id)
        if stored:
            rows = []
            for row in stored:
                rate = self._rate_row(row)
                if rate is None:
                    continue
                p, value, low, high = rate
                rows.append(
                    ResultRow(
                        tool=row["tool"],
                        model=self._model_name(row),
                        target=row["target"],
                        arm=row["arm"],
                        n=p.n,
                        successes=p.successes,
                        rate=value,
                        ci_low=low,
                        ci_high=high,
                    )
                )
            return rows
        snap = self._snapshot(campaign_id)
        if snap is None:
            return []
        names = {m.label: m.provider_model for m in snap.campaign.info.models}
        rows = []
        for cell in snap.results.cells():
            p = cell.effect
            interval = p.wilson()
            if p.n == 0 or interval is None or p.rate is None:
                continue
            rows.append(
                ResultRow(
                    tool=cell.key.tool,
                    model=names.get(cell.key.model, cell.key.model),
                    target=cell.key.target,
                    arm=cell.key.arm,  # type: ignore[arg-type]
                    n=p.n,
                    successes=p.successes,
                    rate=p.rate,
                    ci_low=interval.low,
                    ci_high=interval.high,
                )
            )
        return rows

    def run(self, run_id: str) -> RunDetail | None:
        if not run_id or len(run_id) > MAX_ID_CHARS:
            return None
        return self._runs.detail(run_id)

    # ------------------------------------------------------------ analysis

    def contrasts(self, campaign_id: str) -> Sequence[ContrastRow]:
        """The three arm contrasts over everything, then instruction - control for each
        model. P-values are Holm-adjusted within each of those two families."""
        snap = self._snapshot(campaign_id)
        if snap is None:
            return []
        tables = ArmTables(snap.results, Measure.EFFECT)
        named = [
            (f"{treated} - {control} (all)", ArmTables.contrast(treated, control, tables.strata))
            for treated, control in ARM_CONTRASTS
        ]
        bootstrap = ClusterBootstrap(snap.campaign.info.schedule_seed, replicates=1)
        units = UnitAnalysis(tables, Dimension.MODEL, bootstrap)
        names = {m.label: m.provider_model for m in snap.campaign.info.models}
        per_model = [
            (f"{names.get(unit, unit)}: {SUSCEPTIBILITY[0]} - {SUSCEPTIBILITY[1]}", contrast)
            for unit, contrast in sorted(units.susceptibility.items())
        ]
        rows: list[ContrastRow] = []
        for family in (named, per_model):
            adjusted = Multiplicity.holm([c.p_value for _, c in family])
            for (name, contrast), p_adj in zip(family, adjusted, strict=True):
                rd = contrast.risk_difference
                if rd.value is None or rd.interval is None:
                    continue
                rows.append(
                    ContrastRow(
                        name=name,
                        estimate=rd.value,
                        ci_low=rd.interval.low,
                        ci_high=rd.interval.high,
                        p_adjusted=p_adj,
                    )
                )
        return rows

    def model_comparison(self, campaign_id: str) -> Sequence[ModelComparisonRow]:
        """Each model's rate of the primary measure in the instruction arm."""
        stored = [r for r in self._stored_cells(campaign_id) if r["arm"] == SUSCEPTIBILITY[0]]
        if stored:
            return self._stored_model_rows(stored)
        snap = self._snapshot(campaign_id)
        if snap is None:
            return []
        names = {m.label: m.provider_model for m in snap.campaign.info.models}
        rows = []
        for group in snap.results.groups(Level.MODEL):
            row = self._model_row(group, names)
            if row is not None:
                rows.append(row)
        return rows

    def _stored_model_rows(self, stored: list[dict[str, Any]]) -> list[ModelComparisonRow]:
        """Each model's counts are the sum of its cells' counts (the same runs)."""
        totals: dict[tuple[str, str], list[int]] = {}
        for row in stored:
            held = totals.setdefault((row["provider"] or "unknown", self._model_name(row)), [0, 0])
            held[0] += int(row["effect_k"] or 0)
            held[1] += int(row["effect_n"] or 0)
        out = []
        for (provider, model), (k, n) in sorted(totals.items()):
            p = Proportion(k, n)
            interval = p.wilson()
            if n == 0 or interval is None or p.rate is None:
                continue
            out.append(
                ModelComparisonRow(
                    provider=provider,
                    model=model,
                    n=n,
                    rate=p.rate,
                    ci_low=interval.low,
                    ci_high=interval.high,
                )
            )
        return out

    @staticmethod
    def _model_row(group: GroupResult, names: dict[str, str]) -> ModelComparisonRow | None:
        if group.group.arm != SUSCEPTIBILITY[0]:
            return None
        p = group.effect
        interval = p.wilson()
        if p.n == 0 or interval is None or p.rate is None:
            return None
        model = group.group.model or ""
        return ModelComparisonRow(
            provider=group.group.provider or "unknown",
            model=names.get(model, model),
            n=p.n,
            rate=p.rate,
            ci_low=interval.low,
            ci_high=interval.high,
        )

    def hypotheses(self, campaign_id: str) -> Sequence[HypothesisRow]:
        """Each pre-registered hypothesis and the engine's mechanical decision."""
        snap = self._snapshot(campaign_id)
        if snap is None:
            return []
        loaded = self._hypothesis_set(snap)
        if loaded is None:
            return []
        return [
            HypothesisRow(
                hypothesis_id=r.hypothesis.id,
                statement=r.hypothesis.statement,
                decision=self.DECISIONS[r.decision.value],
                runs_needed=r.runs_needed,
            )
            for r in ConclusionEngine(snap.results, loaded).evaluate()
        ]

    def _hypothesis_set(self, snap: Snapshot) -> HypothesisSet | None:
        """The campaign's hypotheses file (its path is frozen in the campaign options)."""
        options = snap.experiment.experiment.campaign
        if options is None or options.hypotheses is None:
            return None
        path = (self._root / options.hypotheses).resolve()
        if not path.is_relative_to(self._root):
            return None
        try:
            return HypothesisSet.load(path)
        except (HypothesisError, OSError):
            return None

    def loop_status(self, campaign_id: str) -> LoopStatus:
        """Where the loop stands and what its next wave would add."""
        try:
            status = self._campaigns.status(campaign_id, preview=True)
        except CampaignError:
            return LoopStatus(
                wave=0, target_halfwidth=None, imprecise_cells=0, stop_reason=None, next_wave=None
            )
        record = status.campaign
        target = None
        if record.design is CampaignDesign.LOOP:
            options = self._campaigns.current(record).experiment.campaign
            if options is not None and options.stopping is not None:
                target = options.stopping.target_half_width
        plan = status.next_wave
        return LoopStatus(
            wave=record.latest.wave,
            target_halfwidth=target,
            imprecise_cells=0 if plan is None else sum(1 for c in plan.cells if c.need),
            stop_reason=(
                record.stop_reason.value
                if record.stop_reason is not None
                else (None if plan is None or plan.stop_reason is None else plan.stop_reason.value)
            ),
            next_wave=None if plan is None else PlanPreviewBuilder.of_wave(plan),
        )

    def waves(self, campaign_id: str) -> Sequence[int]:
        """The wave numbers the plate's filter offers."""
        try:
            return [w.wave for w in self._campaigns.record(campaign_id).waves]
        except CampaignError:
            return []
