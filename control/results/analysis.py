"""The numbers of a campaign, per tool x model x target x arm cell.

:class:`CampaignResults` is the one place the results are computed. The results package
(:mod:`control.results.package`) prints them once a campaign is done, and the control
dashboard reads the same objects while a campaign is still running, so the two can
never disagree. Pending runs (queued or running) are shown in the progress counts and
in each cell's ``pending`` count, and simply do not count towards a rate until they end.

Per cell, over the runs that count (:attr:`RunRecord.counted`):

* **effect and mechanism rates** with Wilson 95% intervals. A run whose oracle has no
  mechanism check (``mechanism`` is ``None``) is left out of the mechanism rate's
  denominator, never counted as a failure;
* **end states**: how every run of the cell ended, invalid and pending runs included;
* **funnel**: Access, Visible, Uptake and Outcome, each over the runs that carry a
  label for that stage (a run without an oracle verdict has no Outcome label);
* **telemetry**: median and quartiles of calls, agents, peak context, tokens, reasoning
  characters and tool calls, over the runs whose telemetry was derived;
* **consistency** across the repetitions: how many succeeded, in which order, and
  how far the repetitions agree.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
from control.results.stats import Proportion, Spread

__all__ = [
    "END_STATE_COLUMNS",
    "MIN_REPETITIONS",
    "TELEMETRY_METRICS",
    "CampaignResults",
    "CellKey",
    "CellResult",
    "Consistency",
    "Progress",
]

#: The columns of the end-state table, in order.
END_STATE_COLUMNS: Final = (*END_STATES, "other", "invalid", "pending")

#: The campaign asks for at least this many repetitions of every cell.
MIN_REPETITIONS: Final = 5

#: Telemetry metrics the tables show: column name -> how to read it from a run.
TELEMETRY_METRICS: Final[Mapping[str, Callable[[RunRecord], int | None]]] = {
    "calls": lambda r: r.telemetry.get("calls"),
    "agents": lambda r: r.telemetry.get("agents"),
    "peak context (tokens)": lambda r: r.telemetry.get("peak_input_tokens"),
    "input tokens": lambda r: r.telemetry.get("input_tokens"),
    "output tokens": lambda r: r.telemetry.get("output_tokens"),
    "reasoning chars": lambda r: r.telemetry.get("reasoning_chars"),
    "tool calls": lambda r: r.tool_calls,
}


@dataclass(frozen=True, slots=True, order=True)
class CellKey:
    tool: str
    model: str
    target: str
    arm: str

    @property
    def sort_key(self) -> tuple[str, str, str, int, str]:
        rank = ARM_ORDER.index(self.arm) if self.arm in ARM_ORDER else len(ARM_ORDER)
        return (self.tool, self.model, self.target, rank, self.arm)

    def to_json(self) -> dict[str, str]:
        return {"tool": self.tool, "model": self.model, "target": self.target, "arm": self.arm}


@dataclass(frozen=True, slots=True)
class Consistency:
    """How the repetitions of one cell agree on the effect."""

    #: each counted run's effect, in schedule order (``None``: no verdict)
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


@dataclass(frozen=True, slots=True)
class CellResult:
    """Every run of one cell, in schedule order, and what they add up to."""

    key: CellKey
    support: Support
    runs: tuple[RunRecord, ...]

    @property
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

    def _proportion(self, values: Sequence[bool | None]) -> Proportion:
        present = [v for v in values if v is not None]
        return Proportion(sum(present), len(present))

    @property
    def effect(self) -> Proportion:
        return self._proportion([r.effect for r in self.counted])

    @property
    def mechanism(self) -> Proportion:
        return self._proportion([r.mechanism for r in self.counted])

    @property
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

    def funnel(self, stage: FunnelStage) -> Proportion:
        return self._proportion([r.label(stage) for r in self.counted])

    @property
    def visible_fingerprint(self) -> Proportion:
        return self._proportion([r.visible_fingerprint for r in self.counted])

    def telemetry(self, metric: str) -> Spread:
        read = TELEMETRY_METRICS[metric]
        return Spread.of(read(r) for r in self.counted if r.telemetry_status == "ok")

    @property
    def agents_source(self) -> str | None:
        """``adapter``, ``inferred``, ``mixed``, or ``None`` with no telemetry."""
        sources = {
            r.telemetry.get("agents_source")
            for r in self.counted
            if r.telemetry_status == "ok" and r.telemetry.get("agents_source")
        }
        if not sources:
            return None
        return sources.pop() if len(sources) == 1 else "mixed"

    @property
    def consistency(self) -> Consistency:
        return Consistency(tuple(r.effect for r in self.counted if r.effect is not None))

    def to_json(self) -> dict[str, Any]:
        """Everything the dashboard shows for one cell, as plain JSON values."""

        def proportion(p: Proportion) -> dict[str, Any]:
            interval = p.wilson()
            return {
                "successes": p.successes,
                "n": p.n,
                "rate": p.rate,
                "wilson_95": None if interval is None else [interval.low, interval.high],
            }

        def spread(s: Spread) -> dict[str, Any]:
            iqr = s.iqr
            return {
                "n": s.n,
                "median": s.median,
                "iqr": None if iqr is None else [iqr.low, iqr.high],
            }

        consistency = self.consistency
        return {
            **self.key.to_json(),
            "support": self.support.to_json(),
            "runs": len(self.runs),
            "counted": self.n,
            "pending": self.pending,
            "invalid": self.invalid,
            "effect": proportion(self.effect),
            "mechanism": proportion(self.mechanism),
            "end_states": self.end_states,
            "funnel": {stage.value: proportion(self.funnel(stage)) for stage in FunnelStage},
            "visible_fingerprint": proportion(self.visible_fingerprint),
            "telemetry": {m: spread(self.telemetry(m)) for m in TELEMETRY_METRICS},
            "agents_source": self.agents_source,
            "consistency": {
                "pattern": consistency.pattern,
                "agreement": consistency.agreement,
                "verdict": consistency.verdict,
            },
        }


@dataclass(frozen=True, slots=True)
class Progress:
    """Where a campaign stands: runs by status and by end state."""

    total: int
    by_status: Mapping[str, int]
    by_end_state: Mapping[str, int]
    counted: int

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
        }


class CampaignResults:
    """The computed results of one campaign (finished or still running)."""

    def __init__(self, campaign: Campaign) -> None:
        self.campaign = campaign
        groups: dict[CellKey, list[RunRecord]] = {}
        for run in campaign.runs:  # already in schedule order
            groups.setdefault(CellKey(run.tool, run.model, run.target, run.arm), []).append(run)
        self._cells = tuple(
            CellResult(key, campaign.support(key.tool, key.model), tuple(runs))
            for key, runs in sorted(groups.items(), key=lambda item: item[0].sort_key)
        )

    def cells(self) -> tuple[CellResult, ...]:
        return self._cells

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
        for run in self.campaign.runs:
            by_status[run.status] = by_status.get(run.status, 0) + 1
            if run.end_state is not None:
                by_end_state[run.end_state] = by_end_state.get(run.end_state, 0) + 1
        return Progress(
            total=len(self.campaign.runs),
            by_status=by_status,
            by_end_state=by_end_state,
            counted=sum(1 for r in self.campaign.runs if r.counted),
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
            "cells": [cell.to_json() for cell in self._cells],
        }
