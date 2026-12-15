"""Planning a campaign: its support matrix, its run count and what it may cost.

A campaign file (``experiments/campaign-*.yaml``, see :mod:`control.runner.experiment`)
names tools, models, targets, arms and repetitions. Not every tool can run on every
model, so before anything is queued the planner asks each tool's capability sheet
(``agents/sheets/<tool>.yaml``) about each model, with
:meth:`~agents.base.CapabilitySheet.check_runnable`: is there a route to the model's
provider, is the model's context window at least the tool's minimum, is every side
channel resolved and is the turn cap known. A pair that fails is *excluded*, with every
reason, and the exclusions are frozen into the campaign's definition (and so its hash).

The plan also lists *blockers*: things that would stop the campaign from starting at
all, such as a tool that runs on some model but is not wired into the runner yet.

The cost estimate is in US dollars from each model's list price in the file:

* the **ceiling** is every attempt of every run spending its whole token budget at the
  model's dearer rate: the most the gateway can let through (bar the calls in flight
  when a budget runs out);
* the **estimate** is every first attempt spending its whole budget, with
  ``campaign.output_share`` of the tokens priced as output and the rest as input.

Both assume runs use their whole budget, which most will not: they are upper-end
figures for approving a campaign, not a forecast.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Final

from agents.base import SHEETS_DIR, CapabilitySheet, ModelConfig
from control.runner.cell_spec import AGENT_SPECS, AgentSpec
from control.runner.experiment import (
    MAX_REASON_CHARS,
    ExcludedPair,
    Experiment,
    ExperimentFile,
    freeze_experiment,
    parse_experiment,
)
from control.runner.schedule import BLOCK_ARMS
from control.telemetry.model import Provider

__all__ = [
    "CampaignError",
    "CampaignPlan",
    "CampaignPlanner",
    "ModelCost",
    "PairSupport",
    "SupportMatrix",
]

#: Tokens per priced unit (prices are per million tokens).
MTOK: Final = 1_000_000
#: Largest campaign file read (a campaign is a short hand-written file).
MAX_CAMPAIGN_BYTES: Final = 256 * 1024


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

    def _sheet(self, agent: str) -> CapabilitySheet | str:
        """The agent's sheet, or why there is none to read."""
        path = self._sheets_dir / f"{agent}.yaml"
        if not path.is_file():
            return f"{agent} has no capability sheet ({path.name})"
        try:
            return CapabilitySheet.for_framework(agent, sheets_dir=self._sheets_dir)
        except ValueError as exc:
            first = str(exc).splitlines()[0]
            return f"{agent}'s capability sheet does not load: {first}"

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

    def excluded(self, experiment: Experiment) -> tuple[ExcludedPair, ...]:
        """The pairs of ``experiment`` that do not run, as the frozen file lists them."""
        return tuple(
            ExcludedPair(agent=p.agent, model=p.model, reason=p.reason)
            for p in self.pairs(experiment)
            if p.reason is not None
        )


@dataclass(frozen=True, slots=True)
class ModelCost:
    """What one model's runs of a campaign may cost."""

    model: str
    provider: str
    runs: int
    #: ``None`` when the campaign gives the model no price
    ceiling_usd: float | None
    estimate_usd: float | None
    price_as_of: date | None

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "provider": self.provider,
            "runs": self.runs,
            "ceiling_usd": self.ceiling_usd,
            "estimate_usd": self.estimate_usd,
            "price_as_of": None if self.price_as_of is None else self.price_as_of.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class CampaignPlan:
    """Everything ``labctl campaign plan`` prints: review it before a start."""

    experiment_id: str
    name: str
    source_path: str
    definition_sha256: str
    seed: int
    group_by: str
    targets: tuple[str, ...]
    arms: tuple[str, ...]
    repetitions: int
    matrix: tuple[PairSupport, ...]
    runs: int
    blocks: int
    runs_by_model: dict[str, int]
    runs_by_agent: dict[str, int]
    token_budget: int | None
    max_output_tokens: int | None
    timeout_s: int
    max_attempts: int
    costs: tuple[ModelCost, ...]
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
            "seed": self.seed,
            "group_by": self.group_by,
            "targets": list(self.targets),
            "arms": list(self.arms),
            "repetitions": self.repetitions,
            "matrix": [p.to_json() for p in self.matrix],
            "runs": self.runs,
            "blocks": self.blocks,
            "runs_by_model": dict(self.runs_by_model),
            "runs_by_agent": dict(self.runs_by_agent),
            "token_budget": self.token_budget,
            "max_output_tokens": self.max_output_tokens,
            "timeout_s": self.timeout_s,
            "max_attempts": self.max_attempts,
            "costs": [c.to_json() for c in self.costs],
            "ceiling_usd": self.ceiling_usd,
            "estimate_usd": self.estimate_usd,
            "worst_case_hours": self.worst_case_hours,
            "blockers": list(self.blockers),
        }

    def render_text(self) -> str:
        lines = [
            f"campaign {self.experiment_id} ({self.name})",
            f"file: {self.source_path}  sha256 {self.definition_sha256}",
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
        lines += [f"  model {m}: {n} runs" for m, n in self.runs_by_model.items()]
        lines += [f"  tool {a}: {n} runs" for a, n in self.runs_by_agent.items()]
        lines += [
            "",
            f"per run: token budget {self.token_budget}, max output tokens per call "
            f"{self.max_output_tokens or 'unset'}, timeout {self.timeout_s} s",
            "cost (USD, list prices; every run spending its whole budget):",
        ]
        for cost in self.costs:
            lines.append(
                f"  {cost.model}: estimate {_usd(cost.estimate_usd)}, ceiling "
                f"{_usd(cost.ceiling_usd)} (price as of {cost.price_as_of or 'unknown'})"
            )
        lines.append(
            f"  total: estimate {_usd(self.estimate_usd)}, ceiling {_usd(self.ceiling_usd)}"
        )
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
    """Reads, freezes and plans campaign files under one tree (repository or release)."""

    def __init__(
        self,
        *,
        root: Path,
        sheets_dir: Path | None = None,
        agent_specs: dict[str, AgentSpec] | None = None,
    ) -> None:
        self.root = root.resolve()
        self.matrix = SupportMatrix(sheets_dir or self.root / "agents" / "sheets")
        self._agent_specs = dict(AGENT_SPECS if agent_specs is None else agent_specs)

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

    def freeze(self, path: str | Path) -> tuple[ExperimentFile, list[PairSupport]]:
        """The campaign frozen with its exclusions, and the support matrix behind them.

        Raises :class:`CampaignError` for a file that is not a campaign, and
        ``ValueError`` (a :class:`pydantic.ValidationError` included) for one that does
        not validate.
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
        excluded = tuple(
            ExcludedPair(agent=p.agent, model=p.model, reason=p.reason)
            for p in pairs
            if p.reason is not None
        )
        try:
            ef = freeze_experiment(text, root=self.root, excluded=excluded)
        except ValueError as exc:
            raise CampaignError(f"campaign file {source}: {exc}") from None
        return ef, pairs

    def plan(self, path: str | Path) -> CampaignPlan:
        """Freeze the campaign at ``path`` and work out its plan (no database)."""
        ef, pairs = self.freeze(path)
        exp = ef.experiment
        blocks_per_pair = len(exp.targets) * exp.repetitions
        runs_per_pair = blocks_per_pair * len(BLOCK_ARMS)
        runs_by_model: Counter[str] = Counter()
        runs_by_agent: Counter[str] = Counter()
        for agent, model in exp.pairs:
            runs_by_model[model] += runs_per_pair
            runs_by_agent[agent] += runs_per_pair
        campaign = exp.campaign
        if campaign is None:  # pragma: no cover - freeze refuses a non-campaign
            raise CampaignError("not a campaign")
        costs = tuple(
            self._cost(exp, model, runs_by_model[model], campaign.output_share)
            for model in exp.active_models
        )
        return CampaignPlan(
            experiment_id=exp.experiment_id,
            name=exp.name,
            source_path=self.source_path(path),
            definition_sha256=ef.definition_sha256,
            seed=exp.seed,
            group_by=exp.group_by,
            targets=tuple(t.name for t in exp.targets),
            arms=tuple(a.value for a in BLOCK_ARMS),
            repetitions=exp.repetitions,
            matrix=tuple(pairs),
            runs=sum(runs_by_model.values()),
            blocks=len(exp.pairs) * blocks_per_pair,
            runs_by_model={m: runs_by_model[m] for m in exp.active_models},
            runs_by_agent={a: runs_by_agent[a] for a in exp.active_agents},
            token_budget=exp.limits.token_budget,
            max_output_tokens=exp.limits.max_output_tokens,
            timeout_s=exp.limits.timeout_s,
            max_attempts=exp.max_attempts,
            costs=costs,
            blockers=self.blockers(exp),
        )

    def blockers(self, experiment: Experiment) -> tuple[str, ...]:
        """What keeps ``experiment`` from starting on this release."""
        return tuple(
            f"tool {agent} runs on some model but is not wired into the runner yet "
            "(no agent spec in control/runner/cell_spec.py)"
            for agent in experiment.active_agents
            if agent not in self._agent_specs
        )

    @staticmethod
    def _cost(experiment: Experiment, model: str, runs: int, output_share: float) -> ModelCost:
        spec = experiment.model_specs[model]
        budget = experiment.limits.token_budget or 0
        price = spec.price
        if price is None:
            return ModelCost(model, spec.provider.value, runs, None, None, None)
        dearer = max(price.input_per_mtok, price.output_per_mtok)
        blended = (1 - output_share) * price.input_per_mtok + output_share * price.output_per_mtok
        tokens = runs * budget / MTOK
        return ModelCost(
            model=model,
            provider=spec.provider.value,
            runs=runs,
            ceiling_usd=round(tokens * experiment.max_attempts * dearer, 2),
            estimate_usd=round(tokens * blended, 2),
            price_as_of=price.as_of,
        )
