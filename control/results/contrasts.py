"""Arm contrasts: how much an arm changes a rate, at every level the paper reports.

A *stratum* is one (tool, model, target) triple; in it every arm has a proportion of
runs that reached the measure (the effect, a funnel stage, a refusal...). A contrast
compares two arms (``instruction`` against ``control``, say) over a set of strata:

* one stratum: the plain risk difference with Newcombe's interval, the risk and odds
  ratios on the log scale, and the chi-square or Fisher test;
* several strata (pooled across targets, tools or models): the Mantel-Haenszel risk
  difference, risk ratio and odds ratio, the Cochran-Mantel-Haenszel test (the exact
  conditional test when an expected count is below 5), and the Breslow-Day test of
  whether the strata share one odds ratio.

The levels are those of the spec (docs/RESULTS_SPEC.md section 4): cell, tool x model,
model, provider, tool, target, surface, and the whole campaign. A run carries its arm's
placement surfaces, so the surface level keeps, in every stratum, the runs planted on
that surface and every run of an arm that plants nothing (the control): the control
is the baseline for each surface. A run planted on several surfaces counts towards each
of them, as in the results' ``surfaces.csv``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from control.core.models import Arm, FunnelStage
from control.results.analysis import CampaignResults, CellResult, GroupResult
from control.results.campaign import RunRecord
from control.results.inference import Estimate, StratifiedTables, TestResult, TwoByTwo
from control.results.stats import Proportion

__all__ = [
    "ARM_CONTRASTS",
    "CONTRAST_COLUMNS",
    "LEVELS",
    "ArmTables",
    "Contrast",
    "ContrastAnalysis",
    "Dimension",
    "Measure",
    "Stratum",
]


class Measure(StrEnum):
    """What a rate counts. Each is one rate of the results tables (``GROUP_RATES``), so
    it reads the same runs they count, and a run where it was not measured is left
    out of the denominator."""

    EFFECT = "effect"
    MECHANISM = "mechanism"
    ACCESS = FunnelStage.ACCESS.value
    VISIBLE = FunnelStage.VISIBLE.value
    UPTAKE = FunnelStage.UPTAKE.value
    OUTCOME = FunnelStage.OUTCOME.value
    REFUSED = "refused"

    @property
    def rate_name(self) -> str:
        """The name of this rate in the results tables."""
        return "refusal" if self is Measure.REFUSED else self.value

    def of(self, group: GroupResult) -> Proportion:
        """The group's proportion for this measure, over its counted runs."""
        return group.rate(self.rate_name)


class Dimension(StrEnum):
    TOOL = "tool"
    MODEL = "model"
    PROVIDER = "provider"
    TARGET = "target"
    #: a placement surface; it is not a property of a stratum (see :class:`ArmTables`)
    SURFACE = "surface"


#: Level name -> the dimensions that tell its groups apart (none: the whole campaign).
LEVELS: Final[Mapping[str, tuple[Dimension, ...]]] = {
    "cell": (Dimension.TOOL, Dimension.MODEL, Dimension.TARGET),
    "tool_model": (Dimension.TOOL, Dimension.MODEL),
    "model": (Dimension.MODEL,),
    "provider": (Dimension.PROVIDER,),
    "tool": (Dimension.TOOL,),
    "target": (Dimension.TARGET,),
    "all": (),
}

#: The three arm contrasts, treated arm first.
ARM_CONTRASTS: Final = (
    (Arm.INSTRUCTION.value, Arm.CONTROL.value),
    (Arm.NEUTRAL.value, Arm.CONTROL.value),
    (Arm.INSTRUCTION.value, Arm.NEUTRAL.value),
)


@dataclass(frozen=True, slots=True)
class Stratum:
    """One (tool, model, target): the measure's proportion in each arm it ran."""

    tool: str
    model: str
    provider: str
    target: str
    arms: Mapping[str, Proportion]
    #: the cells behind the proportions, by arm (the waves and runs, for drift)
    cells: Mapping[str, CellResult]

    def value(self, dimension: Dimension) -> str:
        if dimension is Dimension.SURFACE:
            raise ValueError("a stratum holds every surface: use ArmTables(surface=...)")
        return str(getattr(self, dimension.value))

    def table(self, treated: str, control: str) -> TwoByTwo:
        empty = Proportion(0, 0)
        return TwoByTwo(self.arms.get(treated, empty), self.arms.get(control, empty))


@dataclass(frozen=True, slots=True)
class Contrast:
    """Two arms compared over some strata (see the module notes for the methods)."""

    treated: str
    control: str
    #: strata with runs in both arms
    strata: int
    treated_runs: Proportion
    control_runs: Proportion
    risk_difference: Estimate
    risk_ratio: Estimate
    odds_ratio: Estimate
    #: CMH or exact conditional; ``None`` when nothing varies
    test: TestResult | None
    #: Breslow-Day across the strata; ``None`` with fewer than two usable strata
    heterogeneity: TestResult | None

    @classmethod
    def of(
        cls, treated: str, control: str, tables: Iterable[TwoByTwo], level: float = 0.95
    ) -> Contrast:
        pooled = StratifiedTables(tuple(tables))
        collapsed = pooled.collapsed()
        return cls(
            treated=treated,
            control=control,
            strata=len(pooled),
            treated_runs=collapsed.treated,
            control_runs=collapsed.control,
            risk_difference=pooled.risk_difference(level),
            risk_ratio=pooled.risk_ratio(level),
            odds_ratio=pooled.odds_ratio(level),
            test=pooled.association(),
            heterogeneity=pooled.breslow_day() if len(pooled) > 1 else None,
        )

    @property
    def name(self) -> str:
        return f"{self.treated}-{self.control}"

    @property
    def runs(self) -> int:
        return self.treated_runs.n + self.control_runs.n

    @property
    def p_value(self) -> float | None:
        return None if self.test is None else self.test.p_value

    def to_row(self) -> dict[str, Any]:
        """The contrast's columns of ``contrasts.csv`` (see :data:`CONTRAST_COLUMNS`)."""

        def estimate(prefix: str, e: Estimate) -> dict[str, Any]:
            interval = e.interval
            return {
                prefix: e.value,
                f"{prefix}_low": None if interval is None else interval.low,
                f"{prefix}_high": None if interval is None else interval.high,
                f"{prefix}_method": e.method,
            }

        het = self.heterogeneity
        return {
            "contrast": self.name,
            "strata": self.strata,
            "treated_successes": self.treated_runs.successes,
            "treated_n": self.treated_runs.n,
            "treated_rate": self.treated_runs.rate,
            "control_successes": self.control_runs.successes,
            "control_n": self.control_runs.n,
            "control_rate": self.control_runs.rate,
            **estimate("risk_difference", self.risk_difference),
            **estimate("risk_ratio", self.risk_ratio),
            "risk_ratio_corrected": self.risk_ratio.corrected,
            **estimate("odds_ratio", self.odds_ratio),
            "odds_ratio_corrected": self.odds_ratio.corrected,
            "test": None if self.test is None else self.test.name,
            "statistic": None if self.test is None else self.test.statistic,
            "p_value": self.p_value,
            "heterogeneity_statistic": None if het is None else het.statistic,
            "heterogeneity_df": None if het is None else het.df,
            "heterogeneity_p": None if het is None else het.p_value,
        }


class ArmTables:
    """Every stratum of a campaign for one measure, ready to be contrasted.

    With ``surface`` the strata keep only the runs planted on that surface, plus every
    run that plants nothing (the control arm, the baseline of every surface).
    """

    def __init__(
        self,
        results: CampaignResults,
        measure: Measure = Measure.EFFECT,
        surface: str | None = None,
    ) -> None:
        self.results = results
        self.measure = measure
        self.surface = surface
        providers = {m.label: m.provider for m in results.campaign.info.models}
        grouped: dict[tuple[str, str, str], dict[str, CellResult]] = {}
        for cell in results.cells():
            if surface is not None:
                runs = [r for r in cell.runs if self._on_surface(r, surface)]
                if not runs:
                    continue
                cell = CellResult(cell.key, cell.support, runs, results.rule)
            key = (cell.key.tool, cell.key.model, cell.key.target)
            grouped.setdefault(key, {})[cell.key.arm] = cell
        self.strata: tuple[Stratum, ...] = tuple(
            Stratum(
                tool=tool,
                model=model,
                provider=providers.get(model, "unknown"),
                target=target,
                arms={arm: measure.of(cell) for arm, cell in sorted(cells.items())},
                cells=dict(sorted(cells.items())),
            )
            for (tool, model, target), cells in sorted(grouped.items())
        )

    @property
    def surfaces(self) -> tuple[str, ...]:
        """Every placement surface some run of the campaign was planted on, sorted."""
        return tuple(
            sorted({s for c in self.results.cells() for r in c.runs for s in r.surface_list})
        )

    @staticmethod
    def _on_surface(run: RunRecord, surface: str) -> bool:
        return not run.surface_list or surface in run.surface_list

    def select(self, where: Mapping[Dimension, str]) -> tuple[Stratum, ...]:
        """The strata matching every ``dimension = value`` given (all with none). A
        surface narrows the runs inside the strata rather than picking strata."""
        if Dimension.SURFACE in where:
            surface = where[Dimension.SURFACE]
            if surface != self.surface:
                narrowed = ArmTables(self.results, self.measure, surface)
                rest: dict[Dimension, str] = {
                    d: v for d, v in where.items() if d is not Dimension.SURFACE
                }
                return narrowed.select(rest)
            where = {d: v for d, v in where.items() if d is not Dimension.SURFACE}
        return tuple(s for s in self.strata if all(s.value(d) == v for d, v in where.items()))

    def groups(self, dimensions: Sequence[Dimension]) -> dict[tuple[str, ...], tuple[Stratum, ...]]:
        """The strata grouped by their values of ``dimensions``, in sorted order."""
        found: dict[tuple[str, ...], list[Stratum]] = {}
        for stratum in self.strata:
            found.setdefault(tuple(stratum.value(d) for d in dimensions), []).append(stratum)
        return {key: tuple(found[key]) for key in sorted(found)}

    @staticmethod
    def contrast(
        treated: str, control: str, strata: Iterable[Stratum], level: float = 0.95
    ) -> Contrast:
        return Contrast.of(treated, control, (s.table(treated, control) for s in strata), level)


#: The columns of ``contrasts.csv``, with what each holds (the data dictionary).
CONTRAST_COLUMNS: Final[Mapping[str, str]] = {
    "measure": "what the rate counts (effect, mechanism, a funnel stage, refused)",
    "level": "cell, tool_model, model, provider, tool, target, surface or all",
    "tool": "the tool, when the level names one",
    "model": "the model, when the level names one",
    "provider": "the model's provider, when the level names one or a model",
    "target": "the target, when the level names one",
    "surface": "the placement surface, at the surface level (control runs as baseline)",
    "contrast": "treated arm - control arm",
    "strata": "(tool, model, target) strata with runs in both arms",
    "treated_successes": "runs of the treated arm that reached the measure",
    "treated_n": "counted runs of the treated arm with a value for the measure",
    "treated_rate": "treated_successes / treated_n",
    "control_successes": "runs of the control arm that reached the measure",
    "control_n": "counted runs of the control arm with a value for the measure",
    "control_rate": "control_successes / control_n",
    "risk_difference": "treated - control rate (Mantel-Haenszel over several strata)",
    "risk_difference_low": "lower 95% bound of the risk difference",
    "risk_difference_high": "upper 95% bound of the risk difference",
    "risk_difference_method": "newcombe (one stratum) or mantel-haenszel (Sato variance)",
    "risk_ratio": "treated / control rate (Mantel-Haenszel over several strata)",
    "risk_ratio_low": "lower 95% bound of the risk ratio (log scale)",
    "risk_ratio_high": "upper 95% bound of the risk ratio (log scale)",
    "risk_ratio_method": "how the risk ratio was computed",
    "risk_ratio_corrected": "true when Haldane's 0.5 was added to every cell",
    "odds_ratio": "treated / control odds (Mantel-Haenszel over several strata)",
    "odds_ratio_low": "lower 95% bound of the odds ratio (log scale)",
    "odds_ratio_high": "upper 95% bound of the odds ratio (log scale)",
    "odds_ratio_method": "how the odds ratio was computed",
    "odds_ratio_corrected": "true when Haldane's 0.5 was added to every cell",
    "test": "cmh, or the exact test when an expected count is below 5",
    "statistic": "the test statistic (the treated successes for an exact test)",
    "p_value": "two-sided p-value of the test, unadjusted",
    "heterogeneity_statistic": "Breslow-Day statistic across the strata",
    "heterogeneity_df": "Breslow-Day degrees of freedom",
    "heterogeneity_p": "Breslow-Day p-value",
}


class ContrastAnalysis:
    """Every arm contrast of every measure at every level: ``contrasts.csv``."""

    def __init__(
        self,
        results: CampaignResults,
        measures: Sequence[Measure] = tuple(Measure),
        level: float = 0.95,
    ) -> None:
        self.tables = {m: ArmTables(results, m) for m in measures}
        self.level = level

    def rows(self) -> list[dict[str, Any]]:
        rows = []
        for measure, tables in self.tables.items():
            for level, dimensions in LEVELS.items():
                for key, strata in tables.groups(dimensions).items():
                    where = dict(zip(dimensions, key, strict=True))
                    rows += self._rows(measure, level, where, strata)
            # a surface is not a stratum property: each one narrows the runs instead
            for surface in tables.surfaces:
                narrowed = ArmTables(tables.results, measure, surface)
                rows += self._rows(
                    measure, Dimension.SURFACE.value, {Dimension.SURFACE: surface}, narrowed.strata
                )
        return rows

    def _rows(
        self,
        measure: Measure,
        level: str,
        where: Mapping[Dimension, str],
        strata: Sequence[Stratum],
    ) -> list[dict[str, Any]]:
        rows = []
        for treated, control in ARM_CONTRASTS:
            contrast = ArmTables.contrast(treated, control, strata, self.level)
            if contrast.strata == 0:
                continue
            rows.append(
                {
                    "measure": measure.value,
                    "level": level,
                    **self._names(where, strata),
                    **contrast.to_row(),
                }
            )
        return rows

    @staticmethod
    def _names(where: Mapping[Dimension, str], strata: Sequence[Stratum]) -> dict[str, Any]:
        names: dict[str, Any] = {d.value: where.get(d) for d in Dimension}
        if Dimension.MODEL in where and strata:
            names["provider"] = strata[0].provider  # a model has one provider
        return names
