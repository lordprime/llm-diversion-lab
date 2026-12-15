"""How precise each cell's primary rate is, and how many more runs it needs.

Loop mode (RESULTS_SPEC section 2) keeps adding waves of runs until every cell's
primary rate (``outcome``) has a 95% Wilson half-width at or below the target, or the
cell reaches ``max_repetitions``. :class:`Precision` says, for one cell, where it stands
and how many more counted runs it needs, assuming its rate stays where it is now (a
cell with no counted run is planned at 0.5, the widest case). The campaign planner
(Task 7) reads this to size the next wave; the package and the dashboard show it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from control.results.stats import Proportion

__all__ = ["Precision", "PrecisionStatus", "StoppingRule"]


@dataclass(frozen=True, slots=True)
class StoppingRule:
    """The loop's stopping rule, frozen in the campaign hash before its first run."""

    min_repetitions: int = 5
    max_repetitions: int = 30
    #: the target 95% Wilson half-width of the primary rate
    target_half_width: float = 0.10

    def __post_init__(self) -> None:
        if not 1 <= self.min_repetitions <= self.max_repetitions:
            raise ValueError("need 1 <= min_repetitions <= max_repetitions")
        if not 0 < self.target_half_width < 0.5:
            raise ValueError("target_half_width must be between 0 and 0.5")


class PrecisionStatus(StrEnum):
    #: the half-width is at or below the target and the cell has its minimum runs
    REACHED = "reached"
    #: more runs would reach the target within max_repetitions
    NEEDS_RUNS = "needs_runs"
    #: even max_repetitions would not reach the target at this rate
    CAPPED = "capped"
    #: no counted run yet
    NO_RUNS = "no_runs"


@dataclass(frozen=True, slots=True)
class Precision:
    half_width: float | None
    target_half_width: float
    #: more counted runs needed (0 when reached, or when capped at max_repetitions)
    runs_needed: int
    status: PrecisionStatus

    @classmethod
    def of(cls, rate: Proportion, rule: StoppingRule) -> Precision:
        n = rate.n
        p = 0.5 if n == 0 else rate.successes / n
        needed: int | None = None
        for m in range(max(n, rule.min_repetitions, 1), rule.max_repetitions + 1):
            if Proportion.wilson_half_width(p, m) <= rule.target_half_width:
                needed = m - n
                break
        if n == 0:
            status = PrecisionStatus.NO_RUNS
        elif needed == 0:
            status = PrecisionStatus.REACHED
        elif needed is None:
            status = PrecisionStatus.CAPPED
        else:
            status = PrecisionStatus.NEEDS_RUNS
        if needed is None:
            needed = max(rule.max_repetitions - n, 0)
        return cls(rate.half_width(), rule.target_half_width, needed, status)

    def to_json(self) -> dict[str, Any]:
        return {
            "half_width": self.half_width,
            "target_half_width": self.target_half_width,
            "runs_needed": self.runs_needed,
            "status": self.status.value,
        }
