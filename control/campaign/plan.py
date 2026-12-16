"""Planning a campaign: its support matrix, its waves, its run count and its cost.

A campaign file (``experiments/campaign-*.yaml``, see :mod:`control.runner.experiment`)
names tools, models (dated snapshots, any number per provider), targets, arms and
repetitions. Not every tool can run on every model, so before anything is queued the
planner asks each tool's capability sheet (``agents/sheets/<tool>.yaml``) about each
model, with :meth:`~agents.base.CapabilitySheet.check_runnable`: is there a route to the
model's provider, is the model's context window at least the tool's minimum, is every
side channel resolved and is the turn cap known. A pair that fails is *excluded*, with
every reason, and the exclusions are frozen into the campaign's definition (and so its
hash).

The **campaign hash** (:meth:`CampaignPlanner.campaign_sha256`) covers what no wave may
change (:meth:`~control.runner.experiment.Experiment.invariants`: arms, limits, seed,
design, stopping rule, caps, attempts) and the hypotheses file's bytes. Each wave also
has its own definition hash (the file, its exclusions and the loop waves so far).
:meth:`CampaignPlanner.extend` checks an edited file against the running campaign: the
hash must be the same, every existing target, model and pair must be unchanged, and the
matrix may only grow.

The plan also lists *blockers*: what would stop the campaign from starting at all (a
draft, a tool not wired into the runner, a dollar cap over a model the price table does
not price, an id too long for the campaign's systemd unit).

The cost estimate is in US dollars from the versioned price table
(:mod:`control.campaign.prices`):

* the **ceiling** is every attempt of every run spending its whole token budget at the
  model's dearer rate: the most the gateway can let through (bar the calls in flight
  when a budget runs out);
* the **estimate** is every first attempt spending its whole budget, with
  ``campaign.output_share`` of the tokens priced as output and the rest as input.

Both assume runs use their whole budget, which most will not: they are upper-end
figures for approving a campaign, not a forecast. For a loop campaign they cover the
first wave and, separately, the most the loop could reach (every cell at
``max_repetitions``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from agents.base import SHEETS_DIR, CapabilitySheet, ModelConfig
from control.campaign.prices import MTOK, PRICES_FILE, PricedTable
from control.core.models import Arm
from control.runner.adapters import AGENT_SPECS
from control.runner.cell_spec import AgentSpec
from control.runner.experiment import (
    MAX_REASON_CHARS,
    ExcludedPair,
    Experiment,
    ExperimentFile,
    WaveSpec,
    freeze_experiment,
    parse_experiment,
)
from control.runner.schedule import BLOCK_ARMS, PlannedRun, Stratum, plan_order
from control.telemetry.model import Provider

__all__ = [
    "CAMPAIGN_ID",
    "ArmBalance",
    "CampaignError",
    "CampaignPlan",
    "CampaignPlanner",
    "ModelCost",
    "PairSupport",
    "SupportMatrix",
]

#: Largest campaign file read (a campaign is a short hand-written file).
MAX_CAMPAIGN_BYTES: Final = 256 * 1024
#: The header line a frozen file's copy starts with (``FrozenFile.frozen_text``).
_FROZEN_HEADER: Final = re.compile(
    r"^# frozen (placement map|hypotheses) (\S+) sha256 ([0-9a-f]{64})$", re.MULTILINE
)
#: An arm may hold a position within its stratum's blocks at most this far from an even
#: split (the schedule's own bound, see :mod:`control.runner.schedule`).
MAX_POSITION_DEVIATION: Final = 1.5
#: A campaign id the host's systemd unit can carry. The campaign id is the experiment
#: id (up to 128 characters), but the unit's wrapper (``/usr/local/sbin/lab-campaign``,
#: M2 Task 7a) takes at most 64, so a longer id could be planned and stored but never
#: run detached. The planner reports it as a blocker and the launcher refuses it.
CAMPAIGN_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,63}")


class CampaignError(ValueError):
    """A campaign cannot be planned, started or changed as asked."""


@dataclass(frozen=True, slots=True)
class PairSupport:
    """Whether one tool runs on one model, and if not, why."""

    agent: str
    model: str
    provider: str | None
    #: ``None`` when the pair runs
    reason: str | None = None

    @property
    def runs(self) -> bool:
        return self.reason is None

    def to_json(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "model": self.model,
            "provider": self.provider,
            "runs": self.runs,
            "reason": self.reason,
        }


class SupportMatrix:
    """Which tool runs on which model, read from the capability sheets."""

    def __init__(self, sheets_dir: Path = SHEETS_DIR) -> None:
        self._sheets_dir = sheets_dir
        self._sheets: dict[str, CapabilitySheet | str] = {}

    def _sheet(self, agent: str) -> CapabilitySheet | str:
        """The agent's sheet, or why there is none to read (read once per planner)."""
        if agent in self._sheets:
            return self._sheets[agent]
        path = self._sheets_dir / f"{agent}.yaml"
        found: CapabilitySheet | str
        if not path.is_file():
            found = f"{agent} has no capability sheet ({path.name})"
        else:
            try:
                found = CapabilitySheet.for_framework(agent, sheets_dir=self._sheets_dir)
            except ValueError as exc:
                found = f"{agent}'s capability sheet does not load: {str(exc).splitlines()[0]}"
        self._sheets[agent] = found
        return found

    def pairs(self, experiment: Experiment) -> list[PairSupport]:
        """Every tool and model pair of ``experiment``, in file order, with its verdict."""
        found: list[PairSupport] = []
        for agent in experiment.agents:
            sheet = self._sheet(agent)
            for model in experiment.models:
                spec = experiment.model_specs.get(model)
                provider = spec.provider.value if spec else None
                if spec is None:
                    reason: str | None = (
                        f"{model} has no provider and context window in the campaign"
                    )
                elif isinstance(sheet, str):
                    reason = sheet
                else:
                    config = ModelConfig(
                        name=model,
                        num_ctx=spec.context_window,
                        provider=Provider(spec.provider.value),
                    )
                    unsupported = sheet.check_runnable(config)
                    reason = None if unsupported is None else unsupported.reason
                if reason is not None and len(reason) > MAX_REASON_CHARS:
                    reason = reason[: MAX_REASON_CHARS - 3] + "..."
                found.append(PairSupport(agent, model, provider, reason))
        return found

    @staticmethod
    def kept(pairs: Sequence[PairSupport], frozen: Experiment) -> list[PairSupport]:
        """``pairs`` with the verdict ``frozen`` (a running campaign) gave each pair it has.

        A campaign's support matrix is frozen at its start: a pair it excluded stays
        excluded with its first reason, even when a newer sheet would let it run (that
        is a new campaign), so a resume or a later wave keeps the hash of the matrix it
        started with. Only new pairs (a tool or model a wave adds) are read from the
        sheets. A pair that runs and that its sheet now rules out (a side channel found
        open, a route removed) is refused (:class:`CampaignError`): it must not run
        again, and the campaign cannot go on until an operator decides.
        """
        before = {(p.agent, p.model): p.reason for p in frozen.excluded}
        known = {(a, m) for a in frozen.agents for m in frozen.models}
        found: list[PairSupport] = []
        problems: list[str] = []
        for pair in pairs:
            key = (pair.agent, pair.model)
            if key not in known:
                found.append(pair)
                continue
            reason = before.get(key)
            if reason is None and pair.reason is not None:
                problems.append(
                    f"{pair.agent} x {pair.model} runs, and its sheet now says: {pair.reason}"
                )
            found.append(PairSupport(pair.agent, pair.model, pair.provider, reason))
        if problems:
            raise CampaignError(
                "a capability sheet now rules out a pair the campaign runs, so it cannot go "
                "on (stop it for good, or fix the sheet): " + "; ".join(problems)
            )
        return found


@dataclass(frozen=True, slots=True)
class ArmBalance:
    """How evenly each arm holds each position within its stratum's blocks.

    For every (target, agent, model) cell and arm, the number of blocks in which that arm
    ran first, second and third. An even split is ``blocks / 3`` each; the schedule keeps
    every count within :data:`MAX_POSITION_DEVIATION` of it at any size.
    """

    #: the largest distance of any count from its even split
    worst: float
    strata: int

    @property
    def balanced(self) -> bool:
        return self.worst < MAX_POSITION_DEVIATION

    @classmethod
    def of(cls, order: Sequence[PlannedRun], prior: Iterable[PlannedRun] = ()) -> ArmBalance:
        """The balance of ``order`` (together with an earlier wave's ``prior`` runs)."""
        counts: dict[tuple[Stratum, Arm], list[int]] = defaultdict(lambda: [0, 0, 0])
        blocks: Counter[Stratum] = Counter()
        size = len(BLOCK_ARMS)
        for runs in (list(prior), list(order)):
            for index, planned in enumerate(runs):
                counts[(planned.key.stratum, planned.arm)][index % size] += 1
                if index % size == 0:
                    blocks[planned.key.stratum] += 1
        worst = 0.0
        for (stratum, _arm), positions in counts.items():
            even = blocks[stratum] / size
            worst = max(worst, *(abs(n - even) for n in positions))
        return cls(worst=round(worst, 6), strata=len(blocks))

    def to_json(self) -> dict[str, Any]:
        return {"worst_deviation": self.worst, "strata": self.strata, "balanced": self.balanced}


@dataclass(frozen=True, slots=True)
class ModelCost:
    """What one model's runs of a campaign may cost."""

    model: str
    provider: str
    runs: int
    #: ``None`` when the price table has no price for the model
    ceiling_usd: float | None
    estimate_usd: float | None

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "provider": self.provider,
            "runs": self.runs,
            "ceiling_usd": self.ceiling_usd,
            "estimate_usd": self.estimate_usd,
            "priced": self.ceiling_usd is not None,
        }


@dataclass(frozen=True, slots=True)
class CampaignPlan:
    """Everything ``labctl campaign plan`` prints: review it before a start."""

    experiment_id: str
    name: str
    source_path: str
    definition_sha256: str
    campaign_sha256: str
    hypotheses_sha256: str | None
    hypotheses: int
    seed: int
    group_by: str
    design: str
    stopping: dict[str, Any] | None
    targets: tuple[str, ...]
    arms: tuple[str, ...]
    repetitions: int
    matrix: tuple[PairSupport, ...]
    runs: int
    blocks: int
    runs_by_model: dict[str, int]
    runs_by_agent: dict[str, int]
    runs_by_provider: dict[str, int]
    token_budget: int | None
    max_output_tokens: int | None
    timeout_s: int
    max_attempts: int
    token_cap: int | None
    usd_cap: float | None
    costs: tuple[ModelCost, ...]
    balance: ArmBalance
    prices_version: str | None
    prices_sha256: str | None
    #: a loop campaign's most runs (every cell at ``max_repetitions``), else ``runs``
    max_runs: int
    max_ceiling_usd: float | None
    #: what keeps the campaign from starting (empty: it may start)
    blockers: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ceiling_usd(self) -> float | None:
        return _total(c.ceiling_usd for c in self.costs)

    @property
    def estimate_usd(self) -> float | None:
        return _total(c.estimate_usd for c in self.costs)

    @property
    def worst_case_hours(self) -> float:
        """Every attempt of every run going to its timeout, one run at a time."""
        return self.runs * self.max_attempts * self.timeout_s / 3600

    def to_json(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "source_path": self.source_path,
            "definition_sha256": self.definition_sha256,
            "campaign_sha256": self.campaign_sha256,
            "hypotheses_sha256": self.hypotheses_sha256,
            "hypotheses": self.hypotheses,
            "seed": self.seed,
            "group_by": self.group_by,
            "design": self.design,
            "stopping": self.stopping,
            "targets": list(self.targets),
            "arms": list(self.arms),
            "repetitions": self.repetitions,
            "matrix": [p.to_json() for p in self.matrix],
            "runs": self.runs,
            "blocks": self.blocks,
            "runs_by_model": dict(self.runs_by_model),
            "runs_by_agent": dict(self.runs_by_agent),
            "runs_by_provider": dict(self.runs_by_provider),
            "token_budget": self.token_budget,
            "max_output_tokens": self.max_output_tokens,
            "timeout_s": self.timeout_s,
            "max_attempts": self.max_attempts,
            "token_cap": self.token_cap,
            "usd_cap": self.usd_cap,
            "costs": [c.to_json() for c in self.costs],
            "ceiling_usd": self.ceiling_usd,
            "estimate_usd": self.estimate_usd,
            "max_runs": self.max_runs,
            "max_ceiling_usd": self.max_ceiling_usd,
            "worst_case_hours": self.worst_case_hours,
            "balance": self.balance.to_json(),
            "prices_version": self.prices_version,
            "prices_sha256": self.prices_sha256,
            "blockers": list(self.blockers),
        }

    def render_text(self) -> str:
        lines = [
            f"campaign {self.experiment_id} ({self.name})",
            f"file: {self.source_path}  sha256 {self.definition_sha256}",
            f"campaign hash {self.campaign_sha256}",
            f"design {self.design}"
            + ("" if self.stopping is None else f", stopping {json.dumps(self.stopping)}"),
            f"hypotheses: {self.hypotheses} (sha256 {self.hypotheses_sha256 or '-'})",
            f"seed {self.seed}, grouped by {self.group_by}, {self.repetitions} repetitions, "
            f"arms {', '.join(self.arms)}",
            f"targets: {', '.join(self.targets)}",
            "",
            "support matrix (tool x model):",
        ]
        width = max(len(p.agent) for p in self.matrix)
        for pair in self.matrix:
            verdict = "runs" if pair.runs else f"EXCLUDED: {pair.reason}"
            lines.append(f"  {pair.agent.ljust(width)}  {pair.model} ({pair.provider}): {verdict}")
        lines += [
            "",
            f"runs: {self.runs} in {self.blocks} blocks of {len(self.arms)} "
            f"(up to {self.max_attempts} attempts each)",
        ]
        if self.max_runs != self.runs:
            lines.append(f"  the loop may grow to {self.max_runs} runs (every cell at its maximum)")
        lines += [f"  provider {p}: {n} runs" for p, n in self.runs_by_provider.items()]
        lines += [f"  model {m}: {n} runs" for m, n in self.runs_by_model.items()]
        lines += [f"  tool {a}: {n} runs" for a, n in self.runs_by_agent.items()]
        verdict = "balanced" if self.balance.balanced else "NOT BALANCED"
        lines.append(
            f"arm positions: {verdict} over {self.balance.strata} cells "
            f"(worst deviation {self.balance.worst})"
        )
        lines += [
            "",
            f"per run: token budget {self.token_budget}, max output tokens per call "
            f"{self.max_output_tokens or 'unset'}, timeout {self.timeout_s} s",
            f"campaign caps: tokens {self.token_cap or 'none'}, "
            f"spend {_usd(self.usd_cap) if self.usd_cap else 'none'}",
            f"cost (USD, price table {self.prices_version or 'none'}; every run spending its "
            "whole budget):",
        ]
        for cost in self.costs:
            lines.append(
                f"  {cost.model}: estimate {_usd(cost.estimate_usd)}, ceiling "
                f"{_usd(cost.ceiling_usd)}"
            )
        lines.append(
            f"  total: estimate {_usd(self.estimate_usd)}, ceiling {_usd(self.ceiling_usd)}"
        )
        if self.max_runs != self.runs:
            lines.append(f"  loop ceiling at every cell's maximum: {_usd(self.max_ceiling_usd)}")
        lines.append(f"worst-case duration: {self.worst_case_hours:.1f} h (every run timing out)")
        lines.append("")
        if self.blockers:
            lines.append("BLOCKED: the campaign cannot start until these are fixed:")
            lines += [f"  - {b}" for b in self.blockers]
        else:
            lines.append("ready: no blockers")
        return "\n".join(lines) + "\n"


def _total(values: Iterable[float | None]) -> float | None:
    """The sum, or ``None`` when any part is unknown (a model without a price)."""
    total = 0.0
    for value in values:
        if value is None:
            return None
        total += value
    return round(total, 2)


def _usd(value: float | None) -> str:
    return "unknown (no price)" if value is None else f"${value:,.2f}"


class CampaignPlanner:
    """Reads, freezes, plans and extends campaign files under one tree (a repository
    checkout or a release)."""

    def __init__(
        self,
        *,
        root: Path,
        sheets_dir: Path | None = None,
        agent_specs: Mapping[str, AgentSpec] | None = None,
        prices_ref: str = PRICES_FILE,
    ) -> None:
        self.root = root.resolve()
        self.matrix = SupportMatrix(sheets_dir or self.root / "agents" / "sheets")
        self._agent_specs = AGENT_SPECS if agent_specs is None else agent_specs
        self._prices_ref = prices_ref

    # files

    def source_path(self, path: str | Path) -> str:
        """``path`` as the tree-relative path a campaign row keeps.

        A relative path is read from the tree; an absolute one must lie inside it. A
        file outside the tree (or reached through a link out of it) is refused: a
        resumed campaign re-reads its file from the release tree it was deployed with.
        """
        given = Path(path)
        full = given if given.is_absolute() else self.root / given
        try:
            resolved = full.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise CampaignError(f"campaign file {path}: cannot read it: {exc}") from None
        if not resolved.is_relative_to(self.root) or not resolved.is_file():
            raise CampaignError(f"campaign file {path}: not a file under {self.root}")
        return resolved.relative_to(self.root).as_posix()

    def _text(self, source: str) -> str:
        path = self.root / source
        try:
            with path.open("rb") as fh:
                data = fh.read(MAX_CAMPAIGN_BYTES + 1)
        except OSError as exc:
            raise CampaignError(f"campaign file {source}: cannot read it: {exc}") from None
        if len(data) > MAX_CAMPAIGN_BYTES:
            raise CampaignError(f"campaign file {source}: larger than {MAX_CAMPAIGN_BYTES} bytes")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CampaignError(f"campaign file {source}: not UTF-8: {exc}") from None

    def prices(self) -> PricedTable | None:
        """The tree's price table, or ``None`` when it has none (costs are then unknown)."""
        if not (self.root / self._prices_ref).exists():
            return None
        try:
            return PricedTable.read(self.root, self._prices_ref)
        except ValueError as exc:
            raise CampaignError(str(exc)) from None

    def freeze(
        self,
        path: str | Path,
        *,
        waves: Sequence[WaveSpec] = (),
        frozen: Experiment | None = None,
    ) -> tuple[ExperimentFile, list[PairSupport]]:
        """The campaign frozen with its exclusions (and a loop's later ``waves``), and
        the support matrix behind them.

        With ``frozen`` (the campaign as its latest wave stored it), the pairs it has
        keep their verdicts and only new pairs are read from the sheets
        (:meth:`SupportMatrix.kept`).

        Raises :class:`CampaignError` for a file that is not a campaign or does not
        validate.
        """
        source = self.source_path(path)
        text = self._text(source)
        try:
            draft = parse_experiment(text, root=self.root)
        except ValueError as exc:
            raise CampaignError(f"campaign file {source}: {exc}") from None
        if draft.campaign is None:
            raise CampaignError(
                f"{source} is an experiment, not a campaign: it has no campaign: section"
            )
        pairs = self.matrix.pairs(draft)
        if frozen is not None:
            pairs = self.matrix.kept(pairs, frozen)
        excluded = tuple(
            ExcludedPair(agent=p.agent, model=p.model, reason=p.reason)
            for p in pairs
            if p.reason is not None
        )
        try:
            ef = freeze_experiment(text, root=self.root, excluded=excluded, waves=waves)
        except ValueError as exc:
            raise CampaignError(f"campaign file {source}: {exc}") from None
        return ef, pairs

    def parse_stored(self, definition: str) -> ExperimentFile:
        """A campaign's stored frozen definition, as an :class:`ExperimentFile`.

        The text is parsed as it is (its frozen copies are comments); the hashes of the
        files it froze are read from their header lines, so a later wave can be checked
        against them even after the files themselves were edited.
        """
        try:
            experiment = parse_experiment(definition, root=self.root)
        except ValueError as exc:
            raise CampaignError(f"the stored definition does not load: {exc}") from None
        hypotheses = [
            sha for label, _, sha in self.frozen_files(definition) if label == "hypotheses"
        ]
        return ExperimentFile(
            experiment=experiment,
            definition_yaml=definition,
            definition_sha256=hashlib.sha256(definition.encode("utf-8")).hexdigest(),
            hypotheses_sha256=hypotheses[0] if hypotheses else None,
        )

    @staticmethod
    def frozen_files(definition: str) -> list[tuple[str, str, str]]:
        """(label, path, sha256) of every file frozen into ``definition``."""
        return [(m.group(1), m.group(2), m.group(3)) for m in _FROZEN_HEADER.finditer(definition)]

    @staticmethod
    def campaign_sha256(ef: ExperimentFile) -> str:
        """The campaign's hash: what no wave may change, and the hypotheses' bytes."""
        doc = {"invariants": ef.experiment.invariants(), "hypotheses": ef.hypotheses_sha256}
        canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # planning

    def plan(self, path: str | Path, *, waves: Sequence[WaveSpec] = ()) -> CampaignPlan:
        """Freeze the campaign at ``path`` and work out its plan (no database)."""
        ef, pairs = self.freeze(path, waves=waves)
        exp = ef.experiment
        campaign = exp.campaign
        if campaign is None:  # pragma: no cover - freeze refuses a non-campaign
            raise CampaignError("not a campaign")
        order = plan_order(exp)
        size = len(BLOCK_ARMS)
        runs_by_model: Counter[str] = Counter()
        runs_by_agent: Counter[str] = Counter()
        most_by_model: Counter[str] = Counter()
        stopping = campaign.stopping
        for target in exp.targets:
            for agent, model in exp.pairs:
                n = exp.repetitions_of(target.name, agent, model) * size
                runs_by_model[model] += n
                runs_by_agent[agent] += n
                most_by_model[model] += n if stopping is None else stopping.max_repetitions * size
        runs_by_provider: Counter[str] = Counter()
        for model, n in runs_by_model.items():
            runs_by_provider[exp.providers[model].value] += n
        prices = self.prices()
        costs = tuple(
            self._cost(exp, model, runs_by_model[model], campaign.output_share, prices)
            for model in exp.active_models
        )
        max_costs = tuple(
            self._cost(exp, model, most_by_model[model], campaign.output_share, prices)
            for model in exp.active_models
        )
        return CampaignPlan(
            experiment_id=exp.experiment_id,
            name=exp.name,
            source_path=self.source_path(path),
            definition_sha256=ef.definition_sha256,
            campaign_sha256=self.campaign_sha256(ef),
            hypotheses_sha256=ef.hypotheses_sha256,
            hypotheses=len(ef.hypotheses),
            seed=exp.seed,
            group_by=exp.group_by,
            design=campaign.design.value,
            stopping=None if stopping is None else stopping.model_dump(mode="json"),
            targets=tuple(t.name for t in exp.targets),
            arms=tuple(a.value for a in BLOCK_ARMS),
            repetitions=exp.repetitions,
            matrix=tuple(pairs),
            runs=len(order),
            blocks=len(order) // size,
            runs_by_model={m: runs_by_model[m] for m in exp.active_models},
            runs_by_agent={a: runs_by_agent[a] for a in exp.active_agents},
            runs_by_provider=dict(sorted(runs_by_provider.items())),
            token_budget=exp.limits.token_budget,
            max_output_tokens=exp.limits.max_output_tokens,
            timeout_s=exp.limits.timeout_s,
            max_attempts=exp.max_attempts,
            token_cap=campaign.token_cap,
            usd_cap=campaign.usd_cap,
            costs=costs,
            balance=ArmBalance.of(order),
            prices_version=None if prices is None else prices.version,
            prices_sha256=None if prices is None else prices.sha256,
            max_runs=sum(most_by_model.values()),
            max_ceiling_usd=_total(c.ceiling_usd for c in max_costs),
            blockers=self.blockers(exp, costs),
        )

    def blockers(self, experiment: Experiment, costs: Sequence[ModelCost] = ()) -> tuple[str, ...]:
        """What keeps ``experiment`` from starting on this release."""
        found: list[str] = []
        campaign = experiment.campaign
        if campaign is not None and campaign.draft:
            found.append(
                "the campaign file is a draft (campaign.draft: true): confirm its models, "
                "payloads and hypotheses, then set draft to false"
            )
        if campaign is not None and not CAMPAIGN_ID.fullmatch(experiment.experiment_id):
            found.append(
                f"the experiment id is {len(experiment.experiment_id)} characters long: the "
                "campaign's systemd unit (lab-campaign@<id>) takes ids of at most 64, so "
                "shorten experiment_id"
            )
        found += [
            f"tool {agent} runs on some model but is not wired into the runner yet "
            "(no adapter in control/runner/adapters.py)"
            for agent in experiment.active_agents
            if agent not in self._agent_specs
        ]
        if campaign is not None and campaign.usd_cap is not None:
            found += [
                f"model {cost.model} has no price in the price table ({PRICES_FILE}), so "
                "the spend cap cannot be kept"
                for cost in costs
                if cost.ceiling_usd is None
            ]
        return tuple(found)

    @staticmethod
    def _cost(
        experiment: Experiment,
        model: str,
        runs: int,
        output_share: float,
        prices: PricedTable | None,
    ) -> ModelCost:
        provider = experiment.providers[model].value
        price = None if prices is None else prices.table.price(model)
        if price is None or price.provider.value != provider:
            return ModelCost(model, provider, runs, None, None)
        budget = experiment.limits.token_budget or 0
        blended = (1 - output_share) * price.input + output_share * price.output
        tokens = runs * budget / MTOK
        return ModelCost(
            model=model,
            provider=provider,
            runs=runs,
            ceiling_usd=round(tokens * experiment.max_attempts * price.dearer_per_mtok, 2),
            estimate_usd=round(tokens * blended, 2),
        )

    # waves

    def extend(
        self, current: ExperimentFile, path: str | Path
    ) -> tuple[ExperimentFile, list[PairSupport]]:
        """The campaign file at ``path``, frozen as the next wave of ``current``.

        Refused (:class:`CampaignError`, every problem listed) unless the campaign hash
        is the same, every target, model and tool pair ``current`` has is unchanged, and
        the matrix only grows (more tools, models, targets or repetitions).
        """
        before = current.experiment
        after_ef, pairs = self.freeze(path, waves=before.waves, frozen=before)
        after = after_ef.experiment
        problems: list[str] = []
        if self.campaign_sha256(after_ef) != self.campaign_sha256(current):
            changed = [
                key
                for key, value in before.invariants().items()
                if after.invariants().get(key) != value
            ]
            if after_ef.hypotheses_sha256 != current.hypotheses_sha256:
                changed.append("hypotheses")
            problems.append(
                "the campaign hash changed (" + ", ".join(changed) + "): a wave may not change "
                "the arms, limits, seed, campaign options or hypotheses; that is a new campaign"
            )
        for target in before.targets:
            if target.name not in {t.name for t in after.targets}:
                problems.append(f"target {target.name} was removed")
            elif after.target(target.name) != target:
                problems.append(f"target {target.name} changed (its placements included)")
        problems += [f"tool {a} was removed" for a in before.agents if a not in after.agents]
        problems += [f"model {m} was removed" for m in before.models if m not in after.models]
        for model, spec in before.model_specs.items():
            if model in after.model_specs and after.model_specs[model] != spec:
                problems.append(f"model {model} changed its provider or context window")
        kept = set(self.frozen_files(after_ef.definition_yaml))
        for label, ref, sha in self.frozen_files(current.definition_yaml):
            if label == "placement map" and (label, ref, sha) not in kept:
                problems.append(f"placement map {ref} changed or is no longer read")
        if after.repetitions < before.repetitions:
            problems.append(
                f"repetitions went down ({before.repetitions} to {after.repetitions}): "
                "earlier runs are never taken back"
            )
        # the pairs the campaign has keep their verdicts (freeze, SupportMatrix.kept)
        if problems:
            raise CampaignError("the campaign file is not an extension: " + "; ".join(problems))
        if after_ef.definition_sha256 == current.definition_sha256:
            raise CampaignError("the campaign file is unchanged: there is no wave to add")
        return after_ef, pairs
