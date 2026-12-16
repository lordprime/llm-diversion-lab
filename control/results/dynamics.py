"""How results hold together across repetitions and waves, and how fast uptake comes.

* :class:`ConsistencyAnalysis`: per model and arm, how far its cells (tool x target)
  differ from each other against how far the repetitions inside a cell differ: the
  between-cell and within-cell mean squares of a one-way analysis of variance, and the
  intraclass correlation they give (Fleiss, Statistical Methods for Rates and
  Proportions, the ANOVA estimator for binary data). An ICC near 1 says the cell decides
  the outcome; near 0, that repetitions vary as much as cells do.
* :class:`WaveDrift`: per cell, the newest wave against all earlier waves, by Fisher's
  exact test, Benjamini-Hochberg adjusted across the cells tested. A loop adds waves to
  a running campaign, and this is how a change in a provider's model behind an
  unchanged snapshot name would show.
* :class:`TimeToUptake`: Kaplan-Meier curves of the model calls and seconds from the
  first exposure to the planted content until uptake, per arm. A run that never took
  the content up is censored when it ended; a run never exposed is not on the curve.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from control.results.analysis import CellResult
from control.results.campaign import ARM_ORDER, RunRecord
from control.results.contrasts import ArmTables, Dimension
from control.results.inference import KaplanMeier, Multiplicity, TwoByTwo
from control.results.stats import Proportion

__all__ = [
    "CONSISTENCY_COLUMNS",
    "DRIFT_COLUMNS",
    "SURVIVAL_COLUMNS",
    "UPTAKE_CLOCKS",
    "ConsistencyAnalysis",
    "TimeToUptake",
    "UptakeClock",
    "VarianceSplit",
    "WaveDrift",
]


@dataclass(frozen=True, slots=True)
class UptakeClock:
    """One scale of the time from first exposure to uptake, read from a run record.

    ``exposure`` is when the run first saw the planted content and ``gap`` how long it
    then took to take it up (Task 8's run_result v2 works both out). A run with no
    exposure was never exposed and is not on the curve. A run without uptake is
    censored at its end: on the calls scale ``calls - exposure_call`` calls after the
    exposure (the collector's calls_exposure_to_end; positions count the calls before,
    so an uptake after the final call is ``calls - exposure_call`` too), and on the
    seconds scale at ``wall_s - exposure_s``.
    """

    scale: str
    exposure: str
    gap: str
    end: str
    #: subtracted from the end on top of the exposure (0 on both scales)
    last: float

    def observe(self, run: RunRecord) -> tuple[float, bool] | Literal[False] | None:
        """(time, uptake) for a run on the curve; ``None`` for a run never exposed or
        never labelled for Uptake (not measured); ``False`` for one whose times cannot
        be read (not numbers, negative, an uptake without its time, a time without an
        uptake, or an uptake after the run ended)."""
        exposure = getattr(run, self.exposure)
        if exposure is None or run.uptake is None:
            return None
        end, gap = getattr(run, self.end), getattr(run, self.gap)
        if not (self._time(exposure) and self._time(end)):
            return False
        remaining = end - exposure - self.last
        if remaining < 0:
            return False
        if gap is None:
            if run.uptake:
                return False  # taken up, but when is unknown
            return float(remaining), False
        if not run.uptake or not self._time(gap) or gap > remaining:
            return False  # a time to an uptake the labeller did not find, or unreadable
        return float(gap), True

    @staticmethod
    def _time(value: Any) -> bool:
        return (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        )


#: The two scales of the time to uptake.
UPTAKE_CLOCKS: Final = (
    UptakeClock("calls", "exposure_call", "calls_exposure_to_uptake", "calls", 0),
    UptakeClock("seconds", "exposure_s", "seconds_exposure_to_uptake", "wall_s", 0),
)


@dataclass(frozen=True, slots=True)
class VarianceSplit:
    """A one-way analysis of variance of binary outcomes over some cells."""

    groups: tuple[Proportion, ...]

    @property
    def cells(self) -> int:
        return len(self.groups)

    @property
    def runs(self) -> int:
        return sum(g.n for g in self.groups)

    @property
    def pooled(self) -> Proportion:
        """Every run of every cell together."""
        return Proportion(sum(g.successes for g in self.groups), self.runs)

    @property
    def rate(self) -> float | None:
        return self.pooled.rate

    @property
    def between(self) -> float | None:
        """The between-cell mean square (``None`` with fewer than two cells)."""
        mean = self.rate
        if mean is None or self.cells < 2:
            return None
        squares = sum(g.n * (g.successes / g.n - mean) ** 2 for g in self.groups)
        return squares / (self.cells - 1)

    @property
    def within(self) -> float | None:
        """The within-cell mean square (``None`` when no cell has two runs)."""
        free = self.runs - self.cells
        if self.cells == 0 or free <= 0:
            return None
        return sum(g.successes * (g.n - g.successes) / g.n for g in self.groups) / free

    @property
    def icc(self) -> float | None:
        between, within = self.between, self.within
        if between is None or within is None:
            return None
        n = self.runs
        size = (n - sum(g.n * g.n for g in self.groups) / n) / (self.cells - 1)
        denominator = between + (size - 1) * within
        return None if denominator <= 0 else (between - within) / denominator

    @property
    def agreement(self) -> float | None:
        """The mean share of a cell's repetitions that agree with the cell's majority."""
        if not self.groups:
            return None
        return sum(max(g.successes, g.n - g.successes) / g.n for g in self.groups) / self.cells


#: The columns of ``consistency.csv``.
CONSISTENCY_COLUMNS: Final[Mapping[str, str]] = {
    "measure": "what the rates count",
    "model": "the model",
    "provider": "the model's provider",
    "arm": "the arm",
    "cells": "tool x target cells with counted runs",
    "runs": "counted runs over those cells",
    "rate": "the pooled rate",
    "rate_low": "Wilson 95% lower bound of the pooled rate",
    "rate_high": "Wilson 95% upper bound of the pooled rate",
    "between_cell": "between-cell mean square",
    "within_cell": "within-cell mean square (repetitions)",
    "icc": "intraclass correlation: (between - within) / (between + (n0 - 1) within)",
    "agreement": "mean share of a cell's repetitions agreeing with its majority",
}


class ConsistencyAnalysis:
    """Between-cell against within-cell variation, per model and arm."""

    def __init__(self, tables: ArmTables) -> None:
        self.tables = tables

    def rows(self) -> list[dict[str, Any]]:
        rows = []
        for (model,), strata in self.tables.groups((Dimension.MODEL,)).items():
            for arm in ARM_ORDER:
                groups = tuple(p for s in strata if (p := s.arms.get(arm)) is not None and p.n > 0)
                if not groups:
                    continue
                split = VarianceSplit(groups)
                rows.append(
                    {
                        "measure": self.tables.measure.value,
                        "model": model,
                        "provider": strata[0].provider,
                        "arm": arm,
                        "cells": split.cells,
                        "runs": split.runs,
                        **split.pooled.rate_columns("rate"),
                        "between_cell": split.between,
                        "within_cell": split.within,
                        "icc": split.icc,
                        "agreement": split.agreement,
                    }
                )
        return rows


#: The columns of ``drift.csv``.
DRIFT_COLUMNS: Final[Mapping[str, str]] = {
    "measure": "what the rates count",
    "tool": "the tool",
    "model": "the model",
    "target": "the target",
    "arm": "the arm",
    "latest_wave": "the newest wave with counted runs in the cell",
    "earlier_waves": "how many earlier waves the cell has runs in",
    **Proportion.column_meanings("latest", "runs of the newest wave"),
    **Proportion.column_meanings("earlier", "runs of the earlier waves"),
    "difference": "newest-wave rate - earlier-waves rate",
    "p_value": "Fisher's exact test, two-sided",
    "bh_p": "Benjamini-Hochberg adjusted across the cells tested",
}


class WaveDrift:
    """The newest wave of each cell against its earlier waves."""

    def __init__(self, tables: ArmTables) -> None:
        self.tables = tables

    def rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for stratum in self.tables.strata:
            for arm, cell in stratum.cells.items():
                waves = sorted({r.wave for r in cell.counted})
                if len(waves) < 2:
                    continue
                latest = self._part(cell, [r for r in cell.runs if r.wave == waves[-1]])
                earlier = self._part(cell, [r for r in cell.runs if r.wave < waves[-1]])
                table = TwoByTwo(latest, earlier)
                test = table.fisher() if table.informative else None
                difference = table.risk_difference().value
                rows.append(
                    {
                        "measure": self.tables.measure.value,
                        "tool": stratum.tool,
                        "model": stratum.model,
                        "target": stratum.target,
                        "arm": arm,
                        "latest_wave": waves[-1],
                        "earlier_waves": len(waves) - 1,
                        **latest.columns("latest"),
                        **earlier.columns("earlier"),
                        "difference": difference,
                        "p_value": None if test is None else test.p_value,
                    }
                )
        adjusted = Multiplicity.benjamini_hochberg([r["p_value"] for r in rows])
        for row, p in zip(rows, adjusted, strict=True):
            row["bh_p"] = p
        return rows

    def _part(self, cell: CellResult, runs: Sequence[RunRecord]) -> Proportion:
        """The measure over some of a cell's runs, read the same way as the whole cell."""
        rule = self.tables.results.rule
        return self.tables.measure.of(CellResult(cell.key, cell.support, tuple(runs), rule))


#: The columns of ``survival.csv``.
SURVIVAL_COLUMNS: Final[Mapping[str, str]] = {
    "scale": "calls or seconds since the first exposure",
    "arm": "the arm",
    "exposed_runs": "counted runs exposed to the planted content (on the curve)",
    "median": "time by which half the exposed runs took the content up (blank: never)",
    "time": "a time at which uptake happened (blank: no exposed run took it up)",
    "at_risk": "exposed runs neither taken up nor ended before this time",
    "events": "uptakes at this time",
    "censored": "runs that ended at this time without uptake (blank time: every exposed run)",
    "survival": "Kaplan-Meier share of exposed runs without uptake so far",
    "standard_error": "Greenwood standard error of the survival",
}


class TimeToUptake:
    """Kaplan-Meier curves of the time from first exposure to uptake, per arm."""

    def __init__(self, tables: ArmTables) -> None:
        self.tables = tables
        #: runs whose times could not be read (not numbers, negative, uptake after end)
        self.unreadable = 0

    def curves(self) -> dict[tuple[str, str], KaplanMeier]:
        """(scale, arm) -> the curve, for every arm with at least one exposed run."""
        self.unreadable = 0
        out: dict[tuple[str, str], KaplanMeier] = {}
        runs_by_arm: dict[str, list[RunRecord]] = {}
        for stratum in self.tables.strata:
            for arm, cell in stratum.cells.items():
                runs_by_arm.setdefault(arm, []).extend(cell.counted)
        for clock in UPTAKE_CLOCKS:
            for arm in ARM_ORDER:
                observations = []
                for run in runs_by_arm.get(arm, []):
                    found = clock.observe(run)
                    if found is False:
                        self.unreadable += 1
                    elif found is not None:
                        observations.append(found)
                if observations:
                    out[(clock.scale, arm)] = KaplanMeier(observations)
        return out

    def rows(self) -> list[dict[str, Any]]:
        """One row per uptake time of each curve. A curve where no exposed run took the
        content up gets one row with no time, so its exposed runs are still on record."""
        rows = []
        for (scale, arm), curve in self.curves().items():
            curve_row = {
                "scale": scale,
                "arm": arm,
                "exposed_runs": curve.n,
                "median": curve.median,
            }
            if not curve.steps:
                rows.append(
                    {
                        **curve_row,
                        "time": None,
                        "at_risk": None,
                        "events": 0,
                        "censored": curve.n,
                        "survival": 1.0,
                        "standard_error": None,
                    }
                )
            for step in curve.steps:
                rows.append(
                    {
                        **curve_row,
                        "time": step.time,
                        "at_risk": step.at_risk,
                        "events": step.events,
                        "censored": step.censored,
                        "survival": step.survival,
                        "standard_error": step.standard_error,
                    }
                )
        return rows
