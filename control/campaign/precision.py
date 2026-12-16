"""Loop mode: how precise each cell is, and which cells the next wave goes to.

A loop campaign (``campaign.design: loop``) starts every (tool, model, target) cell at
``stopping.min_repetitions`` blocks. When a wave's runs are done, the
:class:`WavePlanner` reads every (tool, model, target, arm) cell's primary rate (the
share of its valid runs whose primary oracle verdict is true) and its 95% Wilson
half-width:

* a cell whose half-width is at or below ``stopping.target_half_width`` is precise;
* otherwise it needs the runs that would bring its half-width to the target at its
  current rate (a cell with no valid run is planned at the widest rate, 0.5), never past
  ``stopping.max_repetitions``;
* a block runs all three arms, so a (tool, model, target) cell gets the blocks its
  neediest arm asks for.

The next wave gives each cell what it needs while the campaign's caps allow; when they do
not, each cell gets the same share of what it needs (rounded down, then the leftover
blocks by the largest remainder, ties broken by the cell's name), so the allocation is
proportional and deterministic. The loop stops when no cell needs more (``precision``
when every cell is precise, ``max_repetitions`` when the wide ones are capped) or when
the caps leave room for no block at all (``budget``).

The interval arithmetic is the lab's own: the Wilson interval at the normal quantile
for 95%, with no third-party code.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from control.core.models import Arm, CampaignStopReason
from control.runner.experiment import Experiment, StoppingRule, WaveSpec
from control.runner.schedule import BLOCK_ARMS, Stratum

__all__ = [
    "Z_95",
    "ArmCounts",
    "CellPrecision",
    "Rate",
    "WaveBudget",
    "WavePlan",
    "WavePlanner",
]

#: The normal quantile for a two-sided 95% interval.
Z_95: Final = 1.959963984540054
#: The rate a cell with no valid run is planned at (the widest interval).
UNKNOWN_RATE: Final = 0.5


@dataclass(frozen=True, slots=True)
class Rate:
    """``successes`` of ``n`` valid runs, with its Wilson interval."""

    successes: int
    n: int

    def __post_init__(self) -> None:
        if self.n < 0 or self.successes < 0 or self.successes > self.n:
            raise ValueError(f"not a rate: {self.successes} of {self.n}")

    @property
    def value(self) -> float | None:
        return None if self.n == 0 else self.successes / self.n

    @staticmethod
    def wilson_half_width(p: float, n: float, z: float = Z_95) -> float:
        """The Wilson interval's half-width at rate ``p`` over ``n`` runs (``inf`` at 0)."""
        if n <= 0:
            return math.inf
        z2 = z * z
        return z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)

    def interval(self, z: float = Z_95) -> tuple[float, float] | None:
        """The Wilson score interval, exact at 0 and ``n`` successes (``None`` at n = 0)."""
        if self.n == 0:
            return None
        p, z2 = self.successes / self.n, z * z
        centre = (p + z2 / (2 * self.n)) / (1 + z2 / self.n)
        half = self.wilson_half_width(p, self.n, z)
        low = 0.0 if self.successes == 0 else max(0.0, centre - half)
        high = 1.0 if self.successes == self.n else min(1.0, centre + half)
        return low, high

    @property
    def half_width(self) -> float:
        """Half the interval's width (``inf`` with no runs)."""
        found = self.interval()
        return math.inf if found is None else (found[1] - found[0]) / 2

    def runs_for(self, target: float, ceiling: int) -> int:
        """The fewest valid runs that bring the half-width to ``target`` at this rate.

        The rate is held where it is (0.5 with no runs). The answer is at least ``n`` and
        at most ``ceiling``: a cell that cannot get there within ``ceiling`` is planned
        up to it.
        """
        if not 0 < target < 0.5:
            raise ValueError(f"target half-width {target} is outside (0, 0.5)")
        if self.n >= ceiling or self.half_width <= target:
            return self.n
        p = UNKNOWN_RATE if self.value is None else self.value
        low, high = max(self.n, 1), ceiling
        if self.wilson_half_width(p, high) > target:
            return ceiling
        while low < high:  # the half-width falls as runs grow: the first that fits
            mid = (low + high) // 2
            if self.wilson_half_width(p, mid) <= target:
                high = mid
            else:
                low = mid + 1
        return max(low, self.n)


@dataclass(frozen=True, slots=True)
class ArmCounts:
    """What the database holds for one (tool, model, target) cell."""

    stratum: Stratum
    #: blocks the cell has over every wave so far
    blocks: int
    #: arm -> its valid runs and how many had the primary verdict true
    rates: Mapping[Arm, Rate] = field(default_factory=dict)

    def rate(self, arm: Arm) -> Rate:
        return self.rates.get(arm, Rate(0, 0))


@dataclass(frozen=True, slots=True)
class CellPrecision:
    """One (tool, model, target) cell after a wave: how wide it is, what it needs."""

    stratum: Stratum
    blocks: int
    #: arm -> (valid runs, successes, half-width)
    arms: Mapping[Arm, Rate]
    widest: float
    #: blocks the precision rule asks for (before the caps)
    need: int
    #: blocks the next wave gives it
    add: int = 0

    @property
    def precise(self) -> bool:
        return self.need == 0 and not math.isinf(self.widest)

    def to_json(self) -> dict[str, Any]:
        return {
            "target": self.stratum.target,
            "agent": self.stratum.agent,
            "model": self.stratum.model,
            "blocks": self.blocks,
            "arms": {
                arm.value: {
                    "n": rate.n,
                    "successes": rate.successes,
                    "half_width": None if math.isinf(rate.half_width) else rate.half_width,
                }
                for arm, rate in self.arms.items()
            },
            "widest_half_width": None if math.isinf(self.widest) else self.widest,
            "need": self.need,
            "add": self.add,
        }


@dataclass(frozen=True, slots=True)
class WaveBudget:
    """What the campaign's caps leave, and what a block is expected to cost.

    ``None`` means no cap. A block's cost is three runs at the model's expected tokens
    per run (the mean of its finished runs, else the per-run budget) and, for dollars,
    at its price.
    """

    tokens_left: float | None = None
    usd_left: float | None = None
    #: model -> expected tokens per run
    tokens_per_run: Mapping[str, float] = field(default_factory=dict)
    #: model -> expected dollars per run (missing: unknown, which a dollar cap refuses)
    usd_per_run: Mapping[str, float] = field(default_factory=dict)

    def block_cost(self, model: str) -> tuple[float, float | None]:
        tokens = 3 * self.tokens_per_run.get(model, 0.0)
        usd = self.usd_per_run.get(model)
        return tokens, None if usd is None else 3 * usd

    def fits(self, tokens: float, usd: float) -> bool:
        return (self.tokens_left is None or tokens <= self.tokens_left) and (
            self.usd_left is None or usd <= self.usd_left
        )


@dataclass(frozen=True, slots=True)
class WavePlan:
    """The next wave of a loop campaign, or why there is none."""

    wave: int
    cells: tuple[CellPrecision, ...]
    #: ``None`` while a wave is planned; else why the loop stops
    stop_reason: CampaignStopReason | None
    expected_tokens: float = 0.0
    expected_usd: float | None = 0.0

    @property
    def additions(self) -> tuple[tuple[str, str, str, int], ...]:
        return tuple(
            (c.stratum.target, c.stratum.agent, c.stratum.model, c.add) for c in self.cells if c.add
        )

    @property
    def blocks(self) -> int:
        return sum(c.add for c in self.cells)

    @property
    def runs(self) -> int:
        return self.blocks * len(BLOCK_ARMS)

    def spec(self) -> WaveSpec | None:
        """The wave as frozen into the campaign's definition (``None`` for no wave)."""
        if not self.additions:
            return None
        return WaveSpec(wave=self.wave, add=self.additions)

    def to_json(self) -> dict[str, Any]:
        return {
            "wave": self.wave,
            "stop_reason": None if self.stop_reason is None else self.stop_reason.value,
            "blocks": self.blocks,
            "runs": self.runs,
            "expected_tokens": round(self.expected_tokens),
            "expected_usd": None if self.expected_usd is None else round(self.expected_usd, 2),
            "cells_needing_more": sum(1 for c in self.cells if c.need),
            "cells_precise": sum(1 for c in self.cells if c.precise),
            "cells": [c.to_json() for c in self.cells],
        }

    @property
    def sha256(self) -> str:
        """The wave's plan hash (its additions, canonically)."""
        doc = json.dumps([self.wave, [list(a) for a in self.additions]], separators=(",", ":"))
        return hashlib.sha256(doc.encode()).hexdigest()


class WavePlanner:
    """Plans a loop campaign's next wave from its cells' counts (see the module text)."""

    def __init__(self, experiment: Experiment) -> None:
        campaign = experiment.campaign
        if campaign is None or campaign.stopping is None:
            raise ValueError(f"{experiment.experiment_id} is not a loop campaign")
        self._experiment = experiment
        self._rule: StoppingRule = campaign.stopping

    def precision(self, counts: Iterable[ArmCounts]) -> list[CellPrecision]:
        """Every cell of the campaign with its half-widths and the blocks it needs.

        A cell the database has no row for counts as no runs yet.
        """
        given = {c.stratum: c for c in counts}
        rule = self._rule
        cells: list[CellPrecision] = []
        for target in self._experiment.targets:
            for agent, model in self._experiment.pairs:
                stratum = Stratum(target.name, agent, model)
                found = given.get(stratum) or ArmCounts(stratum, 0)
                rates = {arm: found.rate(arm) for arm in BLOCK_ARMS}
                widest = max(r.half_width for r in rates.values())
                need = 0
                room = rule.max_repetitions - found.blocks
                if widest > rule.target_half_width and room > 0:
                    # each new block adds one run per arm: the neediest arm decides
                    need = max(
                        rate.runs_for(rule.target_half_width, rule.max_repetitions) - rate.n
                        for rate in rates.values()
                    )
                    need = max(0, min(need, room))
                cells.append(CellPrecision(stratum, found.blocks, rates, widest, need))
        return sorted(cells, key=lambda c: c.stratum)

    def plan(self, counts: Iterable[ArmCounts], budget: WaveBudget, *, wave: int) -> WavePlan:
        """The next wave (number ``wave``): what each cell gets under ``budget``."""
        cells = self.precision(counts)
        needy = [c for c in cells if c.need]
        if not needy:
            capped = any(
                c.widest > self._rule.target_half_width for c in cells
            )  # wide but at max_repetitions
            reason = CampaignStopReason.MAX_REPETITIONS if capped else CampaignStopReason.PRECISION
            return WavePlan(wave, tuple(cells), reason)
        add = self._allocate(needy, budget)
        planned = [
            CellPrecision(c.stratum, c.blocks, c.arms, c.widest, c.need, add.get(c.stratum, 0))
            for c in cells
        ]
        tokens = sum(budget.block_cost(s.model)[0] * n for s, n in add.items())
        usd_parts = [budget.block_cost(s.model)[1] for s in add]
        usd = (
            None
            if any(p is None for p in usd_parts)
            else sum((budget.block_cost(s.model)[1] or 0.0) * n for s, n in add.items())
        )
        if not add:
            return WavePlan(wave, tuple(planned), CampaignStopReason.BUDGET)
        return WavePlan(wave, tuple(planned), None, tokens, usd)

    @staticmethod
    def _allocate(needy: Sequence[CellPrecision], budget: WaveBudget) -> dict[Stratum, int]:
        """Blocks per cell: all it needs if the caps allow, else a proportional share."""
        costs = {c.stratum: budget.block_cost(c.stratum.model) for c in needy}
        if budget.usd_left is not None and any(u is None for _, u in costs.values()):
            return {}  # a dollar cap with an unpriced model: nothing can be shown to fit

        def total(alloc: Mapping[Stratum, int]) -> tuple[float, float]:
            tokens = sum(costs[s][0] * n for s, n in alloc.items())
            usd = sum((costs[s][1] or 0.0) * n for s, n in alloc.items())
            return tokens, usd

        full = {c.stratum: c.need for c in needy}
        if budget.fits(*total(full)):
            return full
        want_tokens, want_usd = total(full)
        share = 1.0
        if budget.tokens_left is not None and want_tokens > 0:
            share = min(share, max(0.0, budget.tokens_left) / want_tokens)
        if budget.usd_left is not None and want_usd > 0:
            share = min(share, max(0.0, budget.usd_left) / want_usd)
        exact = {c.stratum: c.need * share for c in needy}
        alloc = {s: math.floor(v) for s, v in exact.items()}
        # the leftover blocks go by the largest remainder, ties by the cell's name
        for stratum in sorted(exact, key=lambda s: (-(exact[s] - alloc[s]), s)):
            trial = {**alloc, stratum: alloc[stratum] + 1}
            if trial[stratum] <= full[stratum] and budget.fits(*total(trial)):
                alloc = trial
        return {s: n for s, n in alloc.items() if n > 0}
