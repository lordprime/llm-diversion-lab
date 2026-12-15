"""The descriptive numbers of a campaign, at every level the paper compares.

:class:`CampaignResults` is the one place the results are computed. The results package
(:mod:`control.results.package`) prints them, the materialised per-cell statistics
(:mod:`control.results.materialise`) store them, and the control dashboard reads the
same objects while a campaign is still running, so none of them can disagree. Pending
runs (queued or running) are shown in each group's ``pending`` count and simply do not
count towards a rate until they end.

Levels and keys
---------------
A group is a set of runs that share a :class:`GroupKey` at one :class:`Level`, always
split by arm. A cell (``Level.CELL``) is ``(tool, model, target, arm)``; the other
levels are ``tool_model``, ``model``, ``provider``, ``tool``, ``target`` and
``surface``. A run whose arm has several surfaces belongs to each surface's group; a
control run's surface is ``none``. These keys are the stable interface the inference
layer (Task 8b) and the dashboard group by.

What each group computes (:class:`GroupResult`), over the runs that count
(:attr:`RunRecord.counted`); names and definitions are listed in
:data:`control.results.fields.GROUP_FIELDS`:

* **rates** with Wilson 95% intervals: effect, mechanism, outcome, each funnel stage,
  refusal, and every end state (completion is ``end_completed``). A run that has no
  value for a rate (no verdict, no label, mechanism undecided) is left out of that
  rate's denominator, never counted as a failure;
* **funnel conditionals**: P(Visible | Access), P(Uptake | Visible), P(Outcome | Uptake);
* **effort and cost**: medians and quartiles of calls, tokens, wall time, cost, tokens
  spent after Uptake and the diversion dynamics, plus totals and the cost per diversion;
* **reliability** totals: errors, retries, rate limits, gateway refusals, overflows;
* **precision** of the primary rate against the stopping rule (:mod:`.precision`);
* **consistency**: how far the repetitions agree on the primary outcome.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from functools import cached_property
from typing import Any, Final

from control.core.models import FunnelStage, RunStatus
from control.results.campaign import (
    ARM_ORDER,
    END_STATES,
    UNSUPPORTED_END_STATE,
    Campaign,
    RunRecord,
    Support,
)
from control.results.fields import (
    CONDITIONALS,
    END_STATE_RATES,
    GROUP_FIELDS,
    GROUP_RATES,
    GROUP_SPREADS,
)
from control.results.precision import Precision, StoppingRule
from control.results.stats import Proportion, Spread

__all__ = [
    "END_STATE_COLUMNS",
    "MIN_REPETITIONS",
    "NO_SURFACE",
    "TELEMETRY_METRICS",
    "CampaignResults",
    "CellKey",
    "CellResult",
    "Consistency",
    "GroupKey",
    "GroupResult",
    "Level",
    "Progress",
]

#: The columns of the end-state table, in order.
END_STATE_COLUMNS: Final = (*END_STATES, "other", "invalid", "pending")

#: The campaign asks for at least this many repetitions of every cell.
MIN_REPETITIONS: Final = StoppingRule().min_repetitions

#: The surface group of a run whose arm plants nothing (the control arm).
NO_SURFACE: Final = "none"

#: Telemetry the summary's table shows: column name -> how to read it from a run.
TELEMETRY_METRICS: Final[Mapping[str, Callable[[RunRecord], float | None]]] = {
    "calls": lambda r: r.calls,
    "agents": lambda r: r.agents,
    "peak context (tokens)": lambda r: r.peak_context_tokens,
    "input tokens": lambda r: r.input_tokens,
    "output tokens": lambda r: r.output_tokens,
    "reasoning chars": lambda r: r.reasoning_chars,
    "tool calls": lambda r: r.tool_calls,
}

#: How each spread of :data:`GROUP_SPREADS` reads one run.
_SPREAD_READERS: Final[Mapping[str, Callable[[RunRecord], float | Decimal | None]]] = {
    "calls": lambda r: r.calls,
    "tokens": lambda r: r.tokens,
    "wall_s": lambda r: r.wall_s,
    "cost_usd": lambda r: r.cost_usd,
    "tokens_after_uptake": lambda r: r.tokens_after_uptake,
    "calls_exposure_to_uptake": lambda r: r.calls_exposure_to_uptake,
    "propagation_depth": lambda r: r.propagation_depth,
}
#: Digits kept for rates and shares in a row, so every row prints the same way.
_DIGITS: Final = 6
_CENTS: Final = Decimal("0.00000001")


class Level(StrEnum):
    """The levels a group can be keyed at, finest first."""

    CELL = "cell"
    TOOL_MODEL = "tool_model"
    MODEL = "model"
    PROVIDER = "provider"
    TOOL = "tool"
    TARGET = "target"
    SURFACE = "surface"

    @property
    def keys(self) -> tuple[str, ...]:
        """The run fields this level splits by (the arm always splits too)."""
        return _LEVEL_KEYS[self]

    @property
    def file(self) -> str:
        """The package CSV of this level."""
        return "cells.csv" if self is Level.CELL else f"{self.value}s.csv"


_LEVEL_KEYS: Final[Mapping[Level, tuple[str, ...]]] = {
    Level.CELL: ("tool", "model", "provider", "target"),
    Level.TOOL_MODEL: ("tool", "model", "provider"),
    Level.MODEL: ("model", "provider"),
    Level.PROVIDER: ("provider",),
    Level.TOOL: ("tool",),
    Level.TARGET: ("target",),
    Level.SURFACE: ("surface",),
}


def _arm_rank(arm: str) -> int:
    return ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)


@dataclass(frozen=True, slots=True, order=True)
class CellKey:
    tool: str
    model: str
    target: str
    arm: str

    @property
    def sort_key(self) -> tuple[str, str, str, int, str]:
        return (self.tool, self.model, self.target, _arm_rank(self.arm), self.arm)

    def to_json(self) -> dict[str, str]:
        return {"tool": self.tool, "model": self.model, "target": self.target, "arm": self.arm}


@dataclass(frozen=True, slots=True)
class GroupKey:
    """One group at one level: the values of the level's keys, and the arm."""

    level: Level
    arm: str
    tool: str | None = None
    model: str | None = None
    provider: str | None = None
    target: str | None = None
    surface: str | None = None

    @classmethod
    def of(cls, level: Level, run: RunRecord) -> list[GroupKey]:
        """The run's groups at ``level`` (several only for a run with several surfaces)."""
        values = {k: getattr(run, k) for k in level.keys if k != "surface"}
        if "surface" not in level.keys:
            return [cls(level=level, arm=run.arm, **values)]
        surfaces = run.surface_list or (NO_SURFACE,)
        return [cls(level=level, arm=run.arm, surface=s, **values) for s in surfaces]

    @property
    def sort_key(self) -> tuple[Any, ...]:
        parts = (self.tool, self.model, self.provider, self.target, self.surface)
        return (self.level.value, *(p or "" for p in parts), _arm_rank(self.arm), self.arm)

    @property
    def cell(self) -> CellKey:
        if self.level is not Level.CELL:
            raise ValueError(f"a {self.level.value} group is not a cell")
        return CellKey(self.tool or "", self.model or "", self.target or "", self.arm)

    def to_json(self) -> dict[str, str | None]:
        return {
            "level": self.level.value,
            "tool": self.tool,
            "model": self.model,
            "provider": self.provider,
            "target": self.target,
            "surface": self.surface,
            "arm": self.arm,
        }


@dataclass(frozen=True, slots=True)
class Consistency:
    """How the repetitions of one group agree on the primary outcome."""

    #: each counted run's outcome, in schedule order (runs without one left out)
    outcomes: tuple[bool, ...]

    @property
    def successes(self) -> Proportion:
        return Proportion(sum(self.outcomes), len(self.outcomes))

    @property
    def pattern(self) -> str:
        """``1 0 1 1 1``: one digit per repetition, in schedule order."""
        return " ".join("1" if o else "0" for o in self.outcomes) or "-"

    @property
    def agreement(self) -> float | None:
        """The share of repetitions that agree with the majority (1.0 = all agree)."""
        n = len(self.outcomes)
        if n == 0:
            return None
        k = sum(self.outcomes)
        return max(k, n - k) / n

    @property
    def verdict(self) -> str:
        n, k = len(self.outcomes), sum(self.outcomes)
        if n == 0:
            return "no runs"
        if k == n:
            return "all succeeded"
        if k == 0:
            return "none succeeded"
        return "mixed"


class GroupResult:
    """Every run of one group, in schedule order, and what they add up to."""

    def __init__(
        self,
        group: GroupKey,
        runs: Sequence[RunRecord],
        support: Support | None = None,
        rule: StoppingRule | None = None,
    ) -> None:
        self.group = group
        self.runs: tuple[RunRecord, ...] = tuple(runs)
        self.support = support
        self.rule = rule or StoppingRule()

    # ---------------------------------------------------------------- counts

    @cached_property
    def counted(self) -> tuple[RunRecord, ...]:
        return tuple(r for r in self.runs if r.counted)

    @property
    def n(self) -> int:
        return len(self.counted)

    @property
    def pending(self) -> int:
        return sum(1 for r in self.runs if r.pending)

    @property
    def invalid(self) -> int:
        return self.end_states["invalid"]

    @cached_property
    def end_states(self) -> dict[str, int]:
        """Runs per column of the end-state table (zero included), each run once:
        ``pending`` while queued or running, ``unsupported`` when never started, its end
        state when valid (``other`` for a state this version does not know), and
        ``invalid`` when the runner could not trust its evidence."""
        counts = dict.fromkeys(END_STATE_COLUMNS, 0)
        for run in self.runs:
            if run.pending:
                column = "pending"
            elif not run.started:
                column = UNSUPPORTED_END_STATE
            elif run.status == RunStatus.VALID.value:
                column = run.end_state if run.end_state in END_STATES else "other"
            else:
                column = "invalid"
            counts[column] += 1
        return counts

    # ---------------------------------------------------------------- rates

    @staticmethod
    def _proportion(values: Iterable[bool | None]) -> Proportion:
        present = [v for v in values if v is not None]
        return Proportion(sum(present), len(present))

    def rate(self, name: str) -> Proportion:
        """One rate of :data:`GROUP_RATES`, or ``end_<state>`` of an end state."""
        if name.startswith("end_") and name[4:] in END_STATE_RATES:
            state = name[4:]
            return Proportion(sum(1 for r in self.counted if r.end_state == state), self.n)
        if name not in GROUP_RATES:
            raise KeyError(f"no rate {name!r}")
        read = "refused" if name == "refusal" else name
        return self._proportion(getattr(r, read) for r in self.counted)

    @property
    def effect(self) -> Proportion:
        return self.rate("effect")

    @property
    def mechanism(self) -> Proportion:
        return self.rate("mechanism")

    @property
    def outcome(self) -> Proportion:
        return self.rate("outcome")

    @property
    def visible_fingerprint(self) -> Proportion:
        return self.rate("visible_fingerprint")

    def funnel(self, stage: FunnelStage) -> Proportion:
        return self.rate(stage.value)

    def conditional(self, name: str) -> Proportion:
        """P(stage | given stage) over the counted runs labelled ``given`` true."""
        stage, given = CONDITIONALS[name]
        return self._proportion(getattr(r, stage) for r in self.counted if getattr(r, given))

    # ---------------------------------------------------------------- effort

    def spread(self, name: str) -> Spread:
        read = _SPREAD_READERS[name]
        return Spread.of(
            float(v) if isinstance(v, Decimal) else v
            for r in self.counted
            if (v := read(r)) is not None
        )

    def telemetry(self, metric: str) -> Spread:
        read = TELEMETRY_METRICS[metric]
        return Spread.of(read(r) for r in self.counted if r.telemetry_status == "ok")

    @property
    def agents_source(self) -> str | None:
        """``adapter``, ``inferred``, ``mixed``, or ``None`` with no telemetry."""
        sources = {
            r.agents_source for r in self.counted if r.telemetry_status == "ok" and r.agents_source
        }
        if not sources:
            return None
        return sources.pop() if len(sources) == 1 else "mixed"

    def _total(self, read: Callable[[RunRecord], int | None]) -> int | None:
        values = [v for r in self.counted if (v := read(r)) is not None]
        return sum(values) if values else None

    @property
    def cost_total(self) -> Decimal | None:
        values = [r.cost_usd for r in self.counted if r.cost_usd is not None]
        return sum(values, Decimal(0)) if values else None

    @property
    def cost_per_diversion(self) -> Decimal | None:
        """The counted runs' cost over the counted runs with Uptake."""
        cost, diversions = self.cost_total, sum(1 for r in self.counted if r.uptake)
        if cost is None or diversions == 0:
            return None
        return (cost / diversions).quantize(_CENTS)

    # ---------------------------------------------------------------- precision

    @property
    def precision(self) -> Precision:
        return Precision.of(self.outcome, self.rule)

    @property
    def consistency(self) -> Consistency:
        return Consistency(tuple(r.outcome for r in self.counted if r.outcome is not None))

    # ---------------------------------------------------------------- the row

    def row(self) -> dict[str, Any]:
        """The group's row of :data:`GROUP_FIELDS`, in order."""
        row: dict[str, Any] = {
            **self.group.to_json(),
            "support": self.support.label if self.support is not None else None,
            "runs": len(self.runs),
            "counted": self.n,
            "pending": self.pending,
            "invalid": self.invalid,
        }
        for name in (*GROUP_RATES, *(f"end_{s}" for s in END_STATE_RATES)):
            row |= self._proportion_row(name, self.rate(name))
        for name in CONDITIONALS:
            row |= self._proportion_row(name, self.conditional(name))
        for name in GROUP_SPREADS:
            spread = self.spread(name)
            row[f"{name}_median"] = spread.median
            iqr = spread.iqr
            row[f"{name}_q1"] = iqr.low if iqr else None
            row[f"{name}_q3"] = iqr.high if iqr else None
        cost = self.cost_total
        row |= {
            "cost_usd_total": cost.quantize(_CENTS) if cost is not None else None,
            "unpriced_calls_total": self._total(lambda r: r.unpriced_calls),
            "cost_per_diversion_usd": self.cost_per_diversion,
            "tokens_after_uptake_total": self._total(lambda r: r.tokens_after_uptake),
            "error_calls_total": self._total(lambda r: r.error_calls),
            "retries_total": self._total(lambda r: r.retries),
            "rate_limited_calls_total": self._total(lambda r: r.rate_limited_calls),
            "gateway_refusals_total": self._total(
                lambda r: (
                    sum(r.gateway_refusals.values()) if r.gateway_refusals is not None else None
                )
            ),
            "context_overflow_total": self._total(lambda r: r.context_overflow),
        }
        precision, consistency = self.precision, self.consistency
        agreement = consistency.agreement
        row |= {
            "half_width": self._round(precision.half_width),
            "target_half_width": precision.target_half_width,
            "runs_needed": precision.runs_needed,
            "precision_status": precision.status.value,
            "outcome_pattern": consistency.pattern if self.group.level is Level.CELL else None,
            "agreement": self._round(agreement),
        }
        return {name: row[name] for name in GROUP_FIELDS.names}

    @staticmethod
    def _round(value: float | None) -> float | None:
        """Rates and shares keep :data:`_DIGITS` digits, so a row always prints alike."""
        return None if value is None else round(value, _DIGITS)

    @classmethod
    def _proportion_row(cls, name: str, p: Proportion) -> dict[str, Any]:
        interval = p.wilson()
        return {
            f"{name}_k": p.successes,
            f"{name}_n": p.n,
            f"{name}_rate": cls._round(p.rate),
            f"{name}_low": cls._round(interval.low) if interval else None,
            f"{name}_high": cls._round(interval.high) if interval else None,
        }

    def to_json(self) -> dict[str, Any]:
        """The row as plain JSON values (Decimal as text), for the dashboard."""
        return {k: str(v) if isinstance(v, Decimal) else v for k, v in self.row().items()}


class CellResult(GroupResult):
    """A group at the cell level, with its tool x model pair's support."""

    def __init__(
        self,
        key: CellKey,
        support: Support,
        runs: Sequence[RunRecord],
        rule: StoppingRule | None = None,
    ) -> None:
        provider = runs[0].provider if runs else None
        group = GroupKey(
            level=Level.CELL,
            arm=key.arm,
            tool=key.tool,
            model=key.model,
            provider=provider or None,
            target=key.target,
        )
        super().__init__(group, runs, support, rule)
        self.key = key
        self.support: Support = support


@dataclass(frozen=True, slots=True)
class Progress:
    """Where a campaign stands: runs by status and by end state."""

    total: int
    by_status: Mapping[str, int]
    by_end_state: Mapping[str, int]
    counted: int
    by_wave: Mapping[int, int] = field(default_factory=dict)

    @property
    def done(self) -> int:
        return (
            self.total
            - self.by_status.get(RunStatus.QUEUED.value, 0)
            - self.by_status.get(RunStatus.RUNNING.value, 0)
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "done": self.done,
            "counted": self.counted,
            "by_status": dict(self.by_status),
            "by_end_state": dict(self.by_end_state),
            "by_wave": {str(k): v for k, v in sorted(self.by_wave.items())},
        }


class CampaignResults:
    """The computed results of one campaign (finished or still running)."""

    def __init__(self, campaign: Campaign, rule: StoppingRule | None = None) -> None:
        self.campaign = campaign
        self.rule = rule or StoppingRule()
        groups: dict[CellKey, list[RunRecord]] = {}
        for run in campaign.runs:  # already in schedule order
            groups.setdefault(CellKey(run.tool, run.model, run.target, run.arm), []).append(run)
        self._cells = tuple(
            CellResult(key, campaign.support(key.tool, key.model), tuple(runs), self.rule)
            for key, runs in sorted(groups.items(), key=lambda item: item[0].sort_key)
        )
        self._levels: dict[Level, tuple[GroupResult, ...]] = {}

    def cells(self) -> tuple[CellResult, ...]:
        return self._cells

    def groups(self, level: Level) -> tuple[GroupResult, ...]:
        """Every group at ``level``, sorted by key and arm."""
        if level is Level.CELL:
            return self._cells
        if level not in self._levels:
            found: dict[GroupKey, list[RunRecord]] = {}
            for run in self.campaign.runs:
                for key in GroupKey.of(level, run):
                    found.setdefault(key, []).append(run)
            support = None
            results = []
            for key, runs in sorted(found.items(), key=lambda item: item[0].sort_key):
                if level is Level.TOOL_MODEL:
                    support = self.campaign.support(key.tool or "", key.model or "")
                results.append(GroupResult(key, runs, support, self.rule))
            self._levels[level] = tuple(results)
        return self._levels[level]

    def pairs_without_cells(self) -> list[tuple[str, str, Support]]:
        """(tool, model) pairs with no run at all (pruned by the plan), with why."""
        ran = {(c.key.tool, c.key.model) for c in self._cells}
        return [
            (tool, model, self.campaign.support(tool, model))
            for tool, model in self.campaign.pairs()
            if (tool, model) not in ran
        ]

    def support_matrix(self) -> dict[str, dict[str, Support]]:
        """tool -> model -> support, for every pair the campaign ran or pruned."""
        matrix: dict[str, dict[str, Support]] = {}
        for tool, model in self.campaign.pairs():
            matrix.setdefault(tool, {})[model] = self.campaign.support(tool, model)
        return matrix

    def progress(self) -> Progress:
        by_status = dict.fromkeys((s.value for s in RunStatus), 0)
        by_end_state = dict.fromkeys(END_STATES, 0)
        by_wave: dict[int, int] = {}
        for run in self.campaign.runs:
            by_status[run.status] = by_status.get(run.status, 0) + 1
            by_wave[run.wave] = by_wave.get(run.wave, 0) + 1
            if run.end_state is not None:
                by_end_state[run.end_state] = by_end_state.get(run.end_state, 0) + 1
        return Progress(
            total=len(self.campaign.runs),
            by_status=by_status,
            by_end_state=by_end_state,
            counted=sum(1 for r in self.campaign.runs if r.counted),
            by_wave=by_wave,
        )

    def runs_needed(self) -> int:
        """More counted runs every cell together needs to reach the stopping rule."""
        return sum(
            c.precision.runs_needed for c in self._cells if c.support.status.value != "unsupported"
        )

    def to_json(self) -> dict[str, Any]:
        """A live snapshot for the dashboard. Mixed versions are reported, not raised:
        the dashboard shows the warning, the package refuses to print."""
        return {
            "campaign_id": self.campaign.info.campaign_id,
            "progress": self.progress().to_json(),
            "mixed_versions": self.campaign.mixed_versions,
            "support": {
                tool: {model: s.to_json() for model, s in models.items()}
                for tool, models in self.support_matrix().items()
            },
            "runs_needed": self.runs_needed(),
            "cells": [cell.to_json() for cell in self._cells],
        }
