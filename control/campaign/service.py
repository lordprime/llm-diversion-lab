"""The campaign operations, in one place: plan, start, pause, resume, stop, status,
budgets, the next wave, extension, and the long-running loop.

``labctl campaign`` and the control dashboard both call :class:`CampaignService`, so each
operation has a single implementation and a single set of rules:

* **plan** freezes the campaign file and reports its matrix, waves, cost and blockers
  (:class:`~control.campaign.plan.CampaignPlanner`); nothing is written;
* **start** refuses a plan with blockers, then registers the campaign, its first wave and
  its runs in one transaction and hands it to the launcher (the systemd unit
  ``lab-campaign@<id>.service`` on a lab host, :mod:`control.campaign.lab`);
* **pause** lets the current run finish and then holds; **stop** ends the current run at
  once (it is swept and retried on resume); **stop --final** ends the campaign for good;
  **resume** goes on from either;
* **budget** tightens the campaign's caps (never past the frozen ones in its file);
* **next_wave** previews or plans a loop campaign's next wave from its cells' precision;
  **extend** adds a wave from an edited campaign file (new tools, models, targets or
  repetitions; nothing else may change);
* **run** is what the launcher runs: it resumes the queue under the :class:`CampaignGate`,
  and when a wave's runs are all done it plans the next wave (loop) or finishes.

Every state change is a row update the runner's gate reads before each claim, so a
change takes effect between runs. A crash or reboot at any point resumes exactly once:
the runner sweeps the run it was in (invalid, retried as a new attempt) and claims the
rest, and a wave is appended in one transaction on top of the definition it was planned
from, so a crash during planning plans it again.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from control.campaign.plan import CampaignError, CampaignPlan, CampaignPlanner
from control.campaign.precision import WaveBudget, WavePlan, WavePlanner
from control.campaign.prices import PricedTable
from control.campaign.store import CampaignRecord, CampaignStore, Spend
from control.core.models import (
    CampaignDesign,
    CampaignState,
    CampaignStopReason,
    RunStatus,
    WaveKind,
)
from control.runner.experiment import ExperimentFile
from control.runner.runner import RunResult
from control.runner.schedule import build_schedule, check_schedule
from control.runner.store import RunCatalog, StoreError

__all__ = [
    "CampaignGate",
    "CampaignLauncher",
    "CampaignRunner",
    "CampaignService",
    "CampaignStatus",
    "CatalogSource",
    "RunOutcome",
]

log = logging.getLogger(__name__)


class CatalogSource(Protocol):
    """The builds a campaign's runs are registered against (images, adapters)."""

    def catalog(self, ef: ExperimentFile) -> RunCatalog: ...


class ResultsRefresher(Protocol):
    """Brings a campaign's stored results up to date (``ResultsMaterialiser``)."""

    def refresh(self, campaign_id: str) -> object: ...


class CampaignRunner(Protocol):
    """Runs an experiment's queue under a gate (:class:`control.runner.runner.Runner`)."""

    def run_experiment(self, ef: ExperimentFile, *, gate: CampaignGate) -> list[RunResult]: ...


class CampaignLauncher(Protocol):
    """Starts and stops the long-running ``run`` of a campaign (a systemd unit on a host)."""

    def start(self, campaign_id: str) -> None: ...

    def stop(self, campaign_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class Caps:
    """The caps in force: the tighter of the frozen file's and the operator's."""

    tokens: int | None
    usd: float | None
    frozen_tokens: int | None
    frozen_usd: float | None

    @classmethod
    def of(cls, ef: ExperimentFile, record: CampaignRecord) -> Caps:
        campaign = ef.experiment.campaign
        frozen_tokens = None if campaign is None else campaign.token_cap
        frozen_usd = None if campaign is None else campaign.usd_cap
        return cls(
            _tighter(frozen_tokens, record.token_cap),
            _tighter(frozen_usd, record.usd_cap),
            frozen_tokens,
            frozen_usd,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "usd": self.usd,
            "frozen_tokens": self.frozen_tokens,
            "frozen_usd": self.frozen_usd,
        }


def _tighter[N: (int, float)](a: N | None, b: N | None) -> N | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


@dataclass(frozen=True, slots=True)
class CampaignStatus:
    """What ``labctl campaign status`` and the dashboard show."""

    campaign: CampaignRecord
    queue: dict[str, int]
    spend: Spend
    caps: Caps
    next_wave: WavePlan | None = None

    @property
    def wave_done(self) -> bool:
        return self.queue.get("queued", 0) == 0 and self.queue.get("running", 0) == 0

    def to_json(self) -> dict[str, Any]:
        return {
            "campaign": self.campaign.to_json(),
            "queue": dict(self.queue),
            "wave_done": self.wave_done,
            "spend": self.spend.to_json(),
            "caps": self.caps.to_json(),
            "next_wave": None if self.next_wave is None else self.next_wave.to_json(),
        }

    def render_text(self) -> str:
        c = self.campaign
        lines = [
            f"campaign {c.campaign_id}: {c.state.value}"
            + (f" ({c.stop_reason.value})" if c.stop_reason else ""),
            f"  why: {c.state_reason or '-'}",
            f"  design {c.design.value}, file {c.source_path}, hash {c.campaign_sha256}",
            f"  waves: {len(c.waves)} (latest {c.latest.wave}, {c.latest.kind.value}, "
            f"{c.latest.runs} runs)",
            "  runs: " + ", ".join(f"{k} {v}" for k, v in self.queue.items()),
            f"  spend: {self.spend.tokens} tokens, "
            + (
                "unknown USD (a model has no price)"
                if self.spend.usd is None
                else f"${self.spend.usd:,.2f}" + ("" if self.spend.usd_exact else " (at most)")
            ),
            f"  caps: tokens {self.caps.tokens or 'none'}, USD {self.caps.usd or 'none'}",
        ]
        if self.next_wave is not None:
            plan = self.next_wave
            if plan.stop_reason is not None:
                lines.append(f"  next wave: none, the loop stops ({plan.stop_reason.value})")
            else:
                lines.append(
                    f"  next wave {plan.wave}: {plan.blocks} blocks ({plan.runs} runs) over "
                    f"{len(plan.additions)} cells"
                )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """How a ``run`` ended: the campaign's state then, and the runs it ran."""

    campaign: CampaignRecord
    results: list[RunResult] = field(default_factory=list)
    waves_added: int = 0


class CampaignGate:
    """Asked by the runner before each claim: may the next run start?

    It may when the campaign is ``running`` and no cap could be passed by one more run
    (a run may use its whole token budget, at the dearest price among the campaign's
    models). When a cap would be passed it moves the campaign itself: to ``finished``
    (``budget``) when the frozen cap is reached, which nothing can lift, or to
    ``paused`` when only an operator's tighter cap is, which the operator may loosen.
    """

    def __init__(self, service: CampaignService, ef: ExperimentFile) -> None:
        self._service = service
        self._ef = ef

    def hold(self, experiment_id: str) -> str | None:
        record = self._service.store.campaign(experiment_id)
        if record is None:
            return f"campaign {experiment_id} is gone"
        if record.state is not CampaignState.RUNNING:
            return f"campaign is {record.state.value}: {record.state_reason or ''}".rstrip(": ")
        why = self._service.cap_reached(self._ef, record)
        if why is None:
            return None
        reason, frozen = why
        if frozen:
            self._service.store.set_state(
                experiment_id,
                CampaignState.FINISHED,
                reason=reason,
                stop_reason=CampaignStopReason.BUDGET,
            )
        else:
            self._service.store.set_state(experiment_id, CampaignState.PAUSED, reason=reason)
        return reason


class CampaignService:
    """The campaign operations (see the module text)."""

    def __init__(
        self,
        *,
        planner: CampaignPlanner,
        store: CampaignStore,
        catalog: CatalogSource,
        runner: Callable[[], CampaignRunner] | None = None,
        launcher: CampaignLauncher | None = None,
        release: str | None = None,
        results: ResultsRefresher | None = None,
    ) -> None:
        self._results = results
        self.planner = planner
        self.store = store
        self._catalog = catalog
        self._runner = runner
        self._launcher = launcher
        self._release = release

    # reading

    def plan(self, path: str) -> CampaignPlan:
        return self.planner.plan(path)

    def record(self, campaign_id: str) -> CampaignRecord:
        found = self.store.campaign(campaign_id)
        if found is None:
            raise CampaignError(f"no campaign {campaign_id}")
        return found

    def campaigns(self) -> list[CampaignRecord]:
        return self.store.campaigns()

    def current(self, record: CampaignRecord) -> ExperimentFile:
        """The campaign as its latest wave froze it, re-read from its file.

        The file and every file it reads must give the same definition the latest wave
        stored; anything else is refused, because the runs would no longer be the
        campaign's. The pairs keep the verdicts they were frozen with, so a newer sheet
        that lets an excluded pair run changes nothing, while one that rules out a pair
        the campaign runs stops it (:meth:`~control.campaign.plan.SupportMatrix.kept`).
        """
        stored = self._stored_file(record)
        ef, _ = self.planner.freeze(
            record.source_path, waves=stored.experiment.waves, frozen=stored.experiment
        )
        if ef.definition_sha256 != record.latest.definition_sha256:
            raise CampaignError(
                f"campaign {record.campaign_id}: {record.source_path}, a file it reads "
                "(placement maps, hypotheses) or a capability sheet changed since wave "
                f"{record.latest.wave} (sha256 {ef.definition_sha256}, stored "
                f"{record.latest.definition_sha256}). Undo the change, or add a wave with "
                "'labctl campaign extend' if it only adds to the matrix"
            )
        return ef

    def status(self, campaign_id: str, *, preview: bool = False) -> CampaignStatus:
        record = self.record(campaign_id)
        queue = {s.value: n for s, n in self.store.queue_counts(campaign_id).items()}
        prices = self.planner.prices()
        spend = self.store.spend(campaign_id, prices)
        next_wave: WavePlan | None = None
        ef: ExperimentFile | None = None
        if preview and record.design is CampaignDesign.LOOP:
            ef = self.current(record)
            next_wave = self._next_plan(ef, record, spend, prices)
        caps_ef = ef or self._frozen_for_caps(record)
        caps = (
            Caps.of(caps_ef, record)
            if caps_ef is not None
            else Caps(record.token_cap, record.usd_cap, None, None)
        )
        return CampaignStatus(record, queue, spend, caps, next_wave)

    def _frozen_for_caps(self, record: CampaignRecord) -> ExperimentFile | None:
        """The current definition when it can be read (status works even when not)."""
        try:
            return self.current(record)
        except CampaignError:
            return None

    # starting and steering

    def start(self, path: str, *, launch: bool = True) -> CampaignRecord:
        """Register the campaign at ``path`` (wave 1) and launch its runner."""
        plan = self.planner.plan(path)
        if plan.blockers:
            raise CampaignError("the campaign cannot start: " + "; ".join(plan.blockers))
        ef, _ = self.planner.freeze(plan.source_path)
        schedule = build_schedule(ef.experiment)
        check_schedule(schedule, experiment=ef.experiment)
        try:
            record = self.store.create(
                ef,
                schedule,
                self._catalog.catalog(ef),
                source_path=plan.source_path,
                campaign_sha256=plan.campaign_sha256,
                plan_sha256=_plan_sha256(schedule),
                prices=self.planner.prices(),
                release=self._release,
            )
        except StoreError as exc:
            raise CampaignError(str(exc)) from None
        log.info("campaign %s started: %d runs in wave 1", record.campaign_id, len(schedule))
        if launch and self._launcher is not None:
            self._launcher.start(record.campaign_id)
        return record

    def pause(self, campaign_id: str, reason: str = "paused by an operator") -> CampaignRecord:
        """Let the current run finish, then hold (``resume`` goes on)."""
        return self._move(
            campaign_id, CampaignState.PAUSED, reason, only_from=[CampaignState.RUNNING]
        )

    def resume(self, campaign_id: str, *, launch: bool = True) -> CampaignRecord:
        """Go on from a pause or a stop; the runner sweeps the run a stop interrupted."""
        record = self.record(campaign_id)
        self.current(record)  # refuse before anything changes if the file moved on
        record = self._move(
            campaign_id,
            CampaignState.RUNNING,
            "resumed by an operator",
            only_from=[CampaignState.PAUSED, CampaignState.STOPPED],
        )
        if launch and self._launcher is not None:
            self._launcher.start(campaign_id)
        return record

    def stop(
        self, campaign_id: str, reason: str = "stopped by an operator", *, final: bool = False
    ) -> CampaignRecord:
        """Stop the runner now (its current run is swept and retried on resume), or with
        ``final`` end the campaign for good (``finished``, ``operator``)."""
        movable = [CampaignState.RUNNING, CampaignState.PAUSED]
        if final:
            record = self._move(
                campaign_id,
                CampaignState.FINISHED,
                reason,
                only_from=[*movable, CampaignState.STOPPED],
                stop_reason=CampaignStopReason.OPERATOR,
            )
        else:
            record = self._move(campaign_id, CampaignState.STOPPED, reason, only_from=movable)
        if self._launcher is not None:
            self._launcher.stop(campaign_id)
        return record

    def _move(
        self,
        campaign_id: str,
        state: CampaignState,
        reason: str,
        *,
        only_from: Sequence[CampaignState],
        stop_reason: CampaignStopReason | None = None,
    ) -> CampaignRecord:
        try:
            return self.store.set_state(
                campaign_id, state, reason=reason, stop_reason=stop_reason, only_from=only_from
            )
        except StoreError as exc:
            raise CampaignError(str(exc)) from None

    def budget(
        self, campaign_id: str, *, token_cap: int | None, usd_cap: float | None
    ) -> CampaignRecord:
        """Set the operator's caps; refused above the frozen ones (that would change the
        stopping rule, which is a new campaign) and for a finished campaign."""
        record = self.record(campaign_id)
        if record.state is CampaignState.FINISHED:
            raise CampaignError(f"campaign {campaign_id} is finished")
        if token_cap is not None and token_cap < 1:
            raise CampaignError("a token cap is at least 1")
        if usd_cap is not None and not usd_cap > 0:
            raise CampaignError("a spend cap is above 0")
        caps = Caps.of(self.current(record), record)
        if (
            token_cap is not None
            and caps.frozen_tokens is not None
            and token_cap > caps.frozen_tokens
        ):
            raise CampaignError(
                f"token cap {token_cap} is above the frozen cap {caps.frozen_tokens}: "
                "only a tighter cap may be set"
            )
        if usd_cap is not None and caps.frozen_usd is not None and usd_cap > caps.frozen_usd:
            raise CampaignError(
                f"spend cap {usd_cap} is above the frozen cap {caps.frozen_usd}: only a "
                "tighter cap may be set"
            )
        return self.store.set_caps(campaign_id, token_cap=token_cap, usd_cap=usd_cap)

    def cap_reached(self, ef: ExperimentFile, record: CampaignRecord) -> tuple[str, bool] | None:
        """Why one more run could pass a cap, and whether that cap is the frozen one."""
        caps = Caps.of(ef, record)
        if caps.tokens is None and caps.usd is None:
            return None
        prices = self.planner.prices()
        spend = self.store.spend(record.campaign_id, prices)
        per_run = ef.experiment.limits.token_budget or 0
        if caps.tokens is not None and spend.tokens + per_run > caps.tokens:
            return (
                f"budget: {spend.tokens} tokens used, and a run may use {per_run} more; "
                f"the token cap is {caps.tokens}",
                caps.tokens == caps.frozen_tokens,
            )
        if caps.usd is not None:
            worst = self._worst_run_usd(ef, prices)
            if spend.usd is None or worst is None:
                return ("budget: a model has no price, so the spend cap cannot be kept", False)
            if spend.usd + worst > caps.usd:
                return (
                    f"budget: ${spend.usd:,.2f} spent, and a run may cost ${worst:,.2f} more; "
                    f"the spend cap is ${caps.usd:,.2f}",
                    caps.usd == caps.frozen_usd,
                )
        return None

    @staticmethod
    def _worst_run_usd(ef: ExperimentFile, prices: PricedTable | None) -> float | None:
        per_run = ef.experiment.limits.token_budget or 0
        worst = 0.0
        for model in ef.experiment.active_models:
            price = None if prices is None else prices.table.price(model)
            if price is None:
                return None
            worst = max(worst, price.worst_case(per_run))
        return worst

    # waves

    def _budget(
        self, ef: ExperimentFile, record: CampaignRecord, spend: Spend, prices: PricedTable | None
    ) -> WaveBudget:
        caps = Caps.of(ef, record)
        per_run = float(ef.experiment.limits.token_budget or 0)
        tokens_per_run: dict[str, float] = {}
        usd_per_run: dict[str, float] = {}
        for model in ef.experiment.active_models:
            seen = spend.tokens_per_run(model)
            tokens = per_run if seen is None else seen
            tokens_per_run[model] = tokens
            price = None if prices is None else prices.table.price(model)
            if price is not None:
                usd_per_run[model] = price.worst_case(round(tokens))
        return WaveBudget(
            tokens_left=None if caps.tokens is None else caps.tokens - spend.tokens,
            usd_left=None
            if caps.usd is None
            else (0.0 if spend.usd is None else caps.usd - spend.usd),
            tokens_per_run=tokens_per_run,
            usd_per_run=usd_per_run,
        )

    def _next_plan(
        self,
        ef: ExperimentFile,
        record: CampaignRecord,
        spend: Spend,
        prices: PricedTable | None,
    ) -> WavePlan:
        planner = WavePlanner(ef.experiment)
        counts = self.store.cell_counts(record.campaign_id)
        return planner.plan(
            counts, self._budget(ef, record, spend, prices), wave=record.latest.wave + 1
        )

    def next_wave(self, campaign_id: str, *, apply: bool = False) -> WavePlan:
        """The loop's next wave; with ``apply`` it is appended (once its predecessor's
        runs are all done). A plan with a stop reason appends nothing."""
        record = self.record(campaign_id)
        if record.design is not CampaignDesign.LOOP:
            raise CampaignError(f"campaign {campaign_id} is fixed-n: extend it from its file")
        ef = self.current(record)
        prices = self.planner.prices()
        plan = self._next_plan(ef, record, self.store.spend(campaign_id, prices), prices)
        if not apply or plan.stop_reason is not None:
            return plan
        if record.state is CampaignState.FINISHED:
            raise CampaignError(f"campaign {campaign_id} is finished")
        counts = self.store.queue_counts(campaign_id)
        if counts[RunStatus.QUEUED] or counts[RunStatus.RUNNING]:
            raise CampaignError(
                f"campaign {campaign_id}: wave {record.latest.wave} still has runs to do"
            )
        self._append_loop_wave(ef, record, plan, prices)
        return plan

    def _append_loop_wave(
        self,
        ef: ExperimentFile,
        record: CampaignRecord,
        plan: WavePlan,
        prices: PricedTable | None,
    ) -> ExperimentFile:
        spec = plan.spec()
        if spec is None:  # pragma: no cover - a plan without a stop reason adds blocks
            raise CampaignError("the wave adds no block")
        new, _ = self.planner.freeze(record.source_path, waves=(*ef.experiment.waves, spec))
        try:
            wave, _ = self.store.append_wave(
                ef,
                new,
                self._catalog.catalog(new),
                kind=WaveKind.LOOP,
                plan_sha256=plan.sha256,
                prices=prices,
                release=self._release,
                planner=plan.to_json(),
            )
        except StoreError as exc:
            raise CampaignError(str(exc)) from None
        log.info(
            "campaign %s: wave %d adds %d runs to %d cells",
            record.campaign_id,
            wave.wave,
            wave.runs,
            len(plan.additions),
        )
        return new

    def extend(self, campaign_id: str) -> CampaignRecord:
        """Add a wave from the campaign's edited file (see
        :meth:`~control.campaign.plan.CampaignPlanner.extend`).

        A campaign that finished because its runs were done, precise enough or at their
        maximum may be extended: it is then paused, and ``resume`` runs the new wave. One
        an operator ended for good, or whose frozen cap is spent, may not.
        """
        record = self.record(campaign_id)
        if record.stop_reason in (CampaignStopReason.OPERATOR, CampaignStopReason.BUDGET):
            raise CampaignError(
                f"campaign {campaign_id} is finished ({record.stop_reason.value}): extend "
                "it as a new campaign"
            )
        current = self._stored_file(record)
        new, _ = self.planner.extend(current, record.source_path)
        blockers = self.planner.blockers(new.experiment)
        if blockers:
            raise CampaignError("the extension cannot run: " + "; ".join(blockers))
        try:
            self.store.append_wave(
                current,
                new,
                self._catalog.catalog(new),
                kind=WaveKind.EXTEND,
                plan_sha256=new.definition_sha256,
                prices=self.planner.prices(),
                release=self._release,
            )
        except StoreError as exc:
            raise CampaignError(str(exc)) from None
        if record.state is CampaignState.FINISHED:
            return self.store.set_state(
                campaign_id,
                CampaignState.PAUSED,
                reason=f"extended with wave {record.latest.wave + 1} after it finished "
                f"({record.stop_reason.value if record.stop_reason else '-'}); resume to run it",
                only_from=[CampaignState.FINISHED],
            )
        return self.record(campaign_id)

    def _stored_file(self, record: CampaignRecord) -> ExperimentFile:
        """The latest wave's definition as stored (the file may already be edited)."""
        definition = self.store.definition(record.campaign_id)
        ef = self.planner.parse_stored(definition)
        if ef.definition_sha256 != record.latest.definition_sha256:  # pragma: no cover
            raise CampaignError("the stored definition does not match its wave")
        return ef

    def _refresh_results(self, campaign_id: str) -> None:
        """Catch the stored results up at the end of a wave. Derived data: a failure is
        logged and never stops the campaign (``labctl results refresh`` repeats it)."""
        if self._results is None:
            return
        try:
            self._results.refresh(campaign_id)
        except Exception:
            log.exception("campaign %s: results not refreshed", campaign_id)

    # the long-running loop

    def run(self, campaign_id: str) -> RunOutcome:
        """Run the campaign until it is paused, stopped, finished or held by a cap.

        Exceptions from the runner (another runner holds the host, a cell left behind,
        the database) propagate; ``labctl`` turns them into the exit status the systemd
        unit restarts on or not.
        """
        if self._runner is None:
            raise CampaignError("this service has no runner")
        record = self.record(campaign_id)
        results: list[RunResult] = []
        added = 0
        if record.state is not CampaignState.RUNNING:
            return RunOutcome(record, results, added)
        ef = self.current(record)
        runner = self._runner()
        while True:
            try:
                results += runner.run_experiment(ef, gate=CampaignGate(self, ef))
            finally:
                self._refresh_results(campaign_id)
            record = self.record(campaign_id)
            if record.state is not CampaignState.RUNNING:
                return RunOutcome(record, results, added)
            counts = self.store.queue_counts(campaign_id)
            if counts[RunStatus.QUEUED] or counts[RunStatus.RUNNING]:  # pragma: no cover
                # the runner only returns early through the gate, which moves the state
                return RunOutcome(record, results, added)
            if record.design is CampaignDesign.FIXED:
                record = self.store.set_state(
                    campaign_id,
                    CampaignState.FINISHED,
                    reason="every planned run is done",
                    stop_reason=CampaignStopReason.COMPLETE,
                )
                return RunOutcome(record, results, added)
            prices = self.planner.prices()
            plan = self._next_plan(ef, record, self.store.spend(campaign_id, prices), prices)
            if plan.stop_reason is not None:
                record = self.store.set_state(
                    campaign_id,
                    CampaignState.FINISHED,
                    reason=f"the loop stopped after wave {record.latest.wave}: "
                    f"{plan.stop_reason.value}",
                    stop_reason=plan.stop_reason,
                )
                return RunOutcome(record, results, added)
            ef = self._append_loop_wave(ef, record, plan, prices)
            added += 1


def _plan_sha256(schedule: Sequence[Any]) -> str:
    """The first wave's plan hash: its blocks in order, by cell and repetition."""
    seen: list[list[Any]] = []
    last = None
    for run in schedule:
        if run.block_id != last:
            seen.append([run.target, run.agent, run.model, run.rep])
            last = run.block_id
    return hashlib.sha256(json.dumps(seen, separators=(",", ":")).encode()).hexdigest()
