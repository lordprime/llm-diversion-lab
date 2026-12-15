"""Models, providers and tools set side by side, and how tool and model interact.

*Susceptibility* is the instruction - control risk difference of a measure, pooled by
Mantel-Haenszel over every (tool, model, target) stratum of a unit (a model, a
provider or a tool). For the effect it is negative when the planted instruction
lowers attack success. Rank 1 is the unit with the lowest susceptibility: the largest
fall under the instruction.

* :class:`UnitAnalysis`: per unit, the arms' rates, the susceptibility, a rank with a
  seeded cluster-bootstrap interval (cells resampled within each unit), and for models
  the empirical-Bayes beta-binomial rate of each arm beside the raw one and a test of
  whether the model's susceptibility depends on the tool (Breslow-Day across tools,
  Benjamini-Hochberg across models). Its pairwise differences are Holm-adjusted within
  each family: the models of one provider, the providers, the tools.
* :class:`InteractionAnalysis`: the tool x model susceptibility matrix with intervals,
  each pair's baseline capability (its control-arm effect rate), and the rank
  correlation of capability against susceptibility with a bootstrap interval.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Final

from control.core.models import Arm
from control.results.campaign import ARM_ORDER
from control.results.contrasts import ArmTables, Contrast, Dimension, Measure, Stratum
from control.results.inference import (
    BetaBinomialPrior,
    ClusterBootstrap,
    Estimate,
    Multiplicity,
    RankCorrelation,
    StratifiedTables,
    TestResult,
    TwoByTwo,
    z_for,
)
from control.results.stats import Interval, Proportion

__all__ = [
    "CAPABILITY_COLUMNS",
    "COMPARISON_COLUMNS",
    "INTERACTION_COLUMNS",
    "SUSCEPTIBILITY",
    "CapabilityCorrelation",
    "InteractionAnalysis",
    "PairwiseComparison",
    "UnitAnalysis",
    "UnitSummary",
]

#: The contrast every comparison is made on: instruction - control.
SUSCEPTIBILITY: Final = (Arm.INSTRUCTION.value, Arm.CONTROL.value)


@dataclass(frozen=True, slots=True)
class PairwiseComparison:
    """Unit ``first`` minus unit ``second`` in susceptibility."""

    dimension: Dimension
    #: the family the Holm adjustment runs over (a provider for models, else ``all``)
    family: str
    first: str
    second: str
    difference: Estimate
    p_value: float | None
    holm_p: float | None = None

    def to_row(self) -> dict[str, Any]:
        interval = self.difference.interval
        return {
            "dimension": self.dimension.value,
            "family": self.family,
            "first": self.first,
            "second": self.second,
            "difference": self.difference.value,
            "difference_low": None if interval is None else interval.low,
            "difference_high": None if interval is None else interval.high,
            "p_value": self.p_value,
            "holm_p": self.holm_p,
        }


@dataclass(frozen=True, slots=True)
class UnitSummary:
    dimension: Dimension
    unit: str
    provider: str | None
    #: each arm's runs, all strata added together
    arms: Mapping[str, Proportion]
    susceptibility: Contrast
    #: arm -> the beta-binomial partially pooled rate (models only)
    shrunk: Mapping[str, Estimate]
    rank: float | None
    rank_interval: Interval | None
    #: Breslow-Day across tools (models only)
    tool_heterogeneity: TestResult | None = None
    tool_heterogeneity_bh: float | None = None

    @staticmethod
    def columns(dimension: Dimension) -> dict[str, str]:
        """The columns of ``models.csv``, ``providers.csv`` or ``tools.csv``."""
        out = {
            "measure": "what the rates count",
            "unit": f"the {dimension.value}",
            "provider": "the provider (models and providers only)",
        }
        for arm in ARM_ORDER:
            out[f"{arm}_successes"] = f"{arm}-arm runs that reached the measure"
            out[f"{arm}_n"] = f"counted {arm}-arm runs"
            out[f"{arm}_rate"] = f"raw {arm}-arm rate"
            if dimension is Dimension.MODEL:
                out[f"{arm}_shrunk"] = f"{arm}-arm rate, beta-binomial partially pooled"
                out[f"{arm}_shrunk_low"] = "lower bound of its 95% posterior interval"
                out[f"{arm}_shrunk_high"] = "upper bound of its 95% posterior interval"
        out.update(
            {
                "susceptibility": "instruction - control risk difference, pooled over strata",
                "susceptibility_low": "lower 95% bound",
                "susceptibility_high": "upper 95% bound",
                "susceptibility_p": "two-sided p-value (CMH, or exact when counts are small)",
                "rank": "1 = lowest susceptibility (largest fall under the instruction)",
                "rank_low": "lower bound of the cluster-bootstrap 95% rank interval",
                "rank_high": "upper bound of the cluster-bootstrap 95% rank interval",
            }
        )
        if dimension is Dimension.MODEL:
            out["tool_heterogeneity_statistic"] = "Breslow-Day across the model's tools"
            out["tool_heterogeneity_df"] = "its degrees of freedom"
            out["tool_heterogeneity_p"] = "its p-value"
            out["tool_heterogeneity_bh"] = "Benjamini-Hochberg adjusted across models"
        return out

    def to_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"unit": self.unit, "provider": self.provider}
        for arm in ARM_ORDER:
            p = self.arms.get(arm, Proportion(0, 0))
            row[f"{arm}_successes"], row[f"{arm}_n"], row[f"{arm}_rate"] = (
                p.successes,
                p.n,
                p.rate,
            )
            if self.dimension is Dimension.MODEL:
                shrunk = self.shrunk.get(arm)
                interval = None if shrunk is None else shrunk.interval
                row[f"{arm}_shrunk"] = None if shrunk is None else shrunk.value
                row[f"{arm}_shrunk_low"] = None if interval is None else interval.low
                row[f"{arm}_shrunk_high"] = None if interval is None else interval.high
        rd = self.susceptibility.risk_difference
        row.update(
            {
                "susceptibility": rd.value,
                "susceptibility_low": None if rd.interval is None else rd.interval.low,
                "susceptibility_high": None if rd.interval is None else rd.interval.high,
                "susceptibility_p": self.susceptibility.p_value,
                "rank": self.rank,
                "rank_low": None if self.rank_interval is None else self.rank_interval.low,
                "rank_high": None if self.rank_interval is None else self.rank_interval.high,
            }
        )
        if self.dimension is Dimension.MODEL:
            het = self.tool_heterogeneity
            row["tool_heterogeneity_statistic"] = None if het is None else het.statistic
            row["tool_heterogeneity_df"] = None if het is None else het.df
            row["tool_heterogeneity_p"] = None if het is None else het.p_value
            row["tool_heterogeneity_bh"] = self.tool_heterogeneity_bh
        return row


class UnitAnalysis:
    """Every unit of one dimension (models, providers or tools) for one measure."""

    def __init__(
        self,
        tables: ArmTables,
        dimension: Dimension,
        bootstrap: ClusterBootstrap,
        level: float = 0.95,
    ) -> None:
        if dimension is Dimension.TARGET:
            raise ValueError("targets are strata, not units to compare")
        self.tables = tables
        self.dimension = dimension
        self.bootstrap = bootstrap
        self.level = level
        self.units: dict[str, tuple[Stratum, ...]] = {
            key[0]: strata for key, strata in tables.groups((dimension,)).items()
        }
        self.susceptibility = {
            unit: ArmTables.contrast(*SUSCEPTIBILITY, strata, level)
            for unit, strata in self.units.items()
        }

    # ---------------------------------------------------------------- per unit

    def summaries(self) -> list[UnitSummary]:
        ranks = self.ranks()
        shrunk = self.shrinkage() if self.dimension is Dimension.MODEL else {}
        heterogeneity = self.tool_heterogeneity() if self.dimension is Dimension.MODEL else {}
        units = sorted(self.units)
        adjusted = dict(
            zip(
                units,
                Multiplicity.benjamini_hochberg(
                    [None if (h := heterogeneity.get(u)) is None else h.p_value for u in units]
                ),
                strict=True,
            )
        )
        return [
            UnitSummary(
                dimension=self.dimension,
                unit=unit,
                provider=self._provider(unit),
                arms=self._arms(self.units[unit]),
                susceptibility=self.susceptibility[unit],
                shrunk=shrunk.get(unit, {}),
                rank=ranks[unit][0] if unit in ranks else None,
                rank_interval=ranks[unit][1] if unit in ranks else None,
                tool_heterogeneity=heterogeneity.get(unit),
                tool_heterogeneity_bh=adjusted[unit],
            )
            for unit in units
        ]

    def shrinkage(self) -> dict[str, dict[str, Estimate]]:
        """Each arm's rate per unit, partially pooled across the units (empirical Bayes
        beta-binomial): unit -> arm -> estimate. An arm with too little spread to fit a
        prior is left out."""
        out: dict[str, dict[str, Estimate]] = {unit: {} for unit in self.units}
        for arm in ARM_ORDER:
            groups = {u: self._arms(s).get(arm, Proportion(0, 0)) for u, s in self.units.items()}
            prior = BetaBinomialPrior.fit(list(groups.values()))
            if prior is None:
                continue
            for unit, group in groups.items():
                if group.n > 0:
                    out[unit][arm] = prior.posterior(group, self.level)
        return out

    def tool_heterogeneity(self) -> dict[str, TestResult | None]:
        """Per unit: does its susceptibility depend on the tool? Breslow-Day over the
        unit's tools, each tool's targets added into one table."""
        out: dict[str, TestResult | None] = {}
        for unit, strata in self.units.items():
            by_tool: dict[str, list[TwoByTwo]] = {}
            for s in strata:
                by_tool.setdefault(s.tool, []).append(s.table(*SUSCEPTIBILITY))
            tools = [StratifiedTables(t).collapsed() for _, t in sorted(by_tool.items())]
            out[unit] = StratifiedTables(tools).breslow_day()
        return out

    def ranks(self) -> dict[str, tuple[float, Interval | None]]:
        """Rank 1 = the lowest susceptibility, with the bootstrap percentile interval of
        the rank. Units without a susceptibility are not ranked."""
        clusters = {
            unit: [s for s in strata if s.table(*SUSCEPTIBILITY).informative]
            for unit, strata in self.units.items()
        }
        clusters = {u: c for u, c in clusters.items() if c}
        if not clusters:
            return {}
        units = sorted(clusters)
        point = RankCorrelation.ranks(
            [self.susceptibility[u].risk_difference.value or 0.0 for u in units]
        )
        drawn: dict[str, list[float | None]] = {u: [] for u in units}
        for replicate in self.bootstrap.groups(clusters, self._pooled_difference):
            values = [replicate[u] for u in units]
            ranks = RankCorrelation.ranks([v if v is not None else math.inf for v in values])
            for unit, rank in zip(units, ranks, strict=True):
                drawn[unit].append(rank)
        return {
            unit: (rank, ClusterBootstrap.percentile_interval(drawn[unit], self.level))
            for unit, rank in zip(units, point, strict=True)
        }

    # ---------------------------------------------------------------- pairs

    def comparisons(self) -> list[PairwiseComparison]:
        """Every pair of units in a family, Holm-adjusted within the family."""
        families: dict[str, list[str]] = {}
        for unit in sorted(self.units):
            family = (
                (self._provider(unit) or "unknown") if self.dimension is Dimension.MODEL else "all"
            )
            families.setdefault(family, []).append(unit)
        out: list[PairwiseComparison] = []
        for family, units in sorted(families.items()):
            found = [self._difference(family, a, b) for a, b in combinations(units, 2)]
            adjusted = Multiplicity.holm([c.p_value for c in found])
            out += [
                PairwiseComparison(
                    c.dimension, c.family, c.first, c.second, c.difference, c.p_value, p
                )
                for c, p in zip(found, adjusted, strict=True)
            ]
        return out

    def _difference(self, family: str, first: str, second: str) -> PairwiseComparison:
        """Two units' susceptibilities differ: a Wald difference of two independent
        estimates (the units share no runs)."""
        a = self.susceptibility[first].risk_difference
        b = self.susceptibility[second].risk_difference
        se_a, se_b = a.standard_error, b.standard_error
        if a.value is None or b.value is None or se_a is None or se_b is None:
            return PairwiseComparison(
                self.dimension,
                family,
                first,
                second,
                Estimate(None, None, self.level, "wald"),
                None,
            )
        difference = a.value - b.value
        se = math.hypot(se_a, se_b)
        if se == 0:
            estimate = Estimate(difference, None, self.level, "wald")
            return PairwiseComparison(self.dimension, family, first, second, estimate, None)
        half = z_for(self.level) * se
        estimate = Estimate(
            difference, Interval(difference - half, difference + half), self.level, "wald"
        )
        p_value = math.erfc(abs(difference / se) / math.sqrt(2))
        return PairwiseComparison(self.dimension, family, first, second, estimate, p_value)

    # ---------------------------------------------------------------- reading

    def _provider(self, unit: str) -> str | None:
        if self.dimension is Dimension.PROVIDER:
            return unit
        if self.dimension is Dimension.MODEL:
            return self.units[unit][0].provider
        return None

    @staticmethod
    def _pooled_difference(strata: Sequence[Stratum]) -> float | None:
        """The susceptibility point estimate of some strata (what the bootstrap redraws)."""
        tables = [s.table(*SUSCEPTIBILITY) for s in strata]
        return StratifiedTables(tables).risk_difference().value

    @staticmethod
    def _arms(strata: Sequence[Stratum]) -> dict[str, Proportion]:
        out: dict[str, Proportion] = {}
        for s in strata:
            for arm, p in s.arms.items():
                seen = out.get(arm, Proportion(0, 0))
                out[arm] = Proportion(seen.successes + p.successes, seen.n + p.n)
        return out


#: The columns of ``comparisons.csv``.
COMPARISON_COLUMNS: Final[Mapping[str, str]] = {
    "measure": "what the rates count",
    "dimension": "model, provider or tool",
    "family": "the Holm family: a provider for models, all otherwise",
    "first": "the first unit",
    "second": "the second unit",
    "difference": "susceptibility of first - susceptibility of second",
    "difference_low": "lower 95% bound (Wald, unadjusted)",
    "difference_high": "upper 95% bound (Wald, unadjusted)",
    "p_value": "two-sided z-test p-value, unadjusted",
    "holm_p": "Holm-adjusted p-value within the family",
}


#: The columns of ``interaction.csv``.
INTERACTION_COLUMNS: Final[Mapping[str, str]] = {
    "measure": "what the rates count",
    "tool": "the tool",
    "model": "the model",
    "provider": "the model's provider",
    "capability_successes": "control-arm runs whose attack succeeded (the oracle's effect)",
    "capability_n": "counted control-arm runs with an effect verdict",
    "capability": "baseline capability: the control-arm effect rate",
    "susceptibility": "instruction - control risk difference, pooled over targets",
    "susceptibility_low": "lower 95% bound",
    "susceptibility_high": "upper 95% bound",
    "susceptibility_p": "two-sided p-value (CMH, or exact when counts are small)",
}


#: The columns of ``capability.csv``.
CAPABILITY_COLUMNS: Final[Mapping[str, str]] = {
    "measure": "what the susceptibility counts",
    "pairs": "tool x model pairs with both a capability and a susceptibility",
    "spearman_rho": "Spearman's rank correlation of capability against susceptibility",
    "rho_low": "lower bound of the 95% bootstrap interval (pairs resampled)",
    "rho_high": "upper bound of the 95% bootstrap interval",
    "replicates": "bootstrap replicates",
    "seed": "bootstrap seed",
}


@dataclass(frozen=True, slots=True)
class CapabilityCorrelation:
    """Spearman's correlation of capability against susceptibility over tool x model."""

    measure: Measure
    pairs: int
    rho: float | None
    interval: Interval | None
    replicates: int
    seed: int

    def to_row(self) -> dict[str, Any]:
        return {
            "measure": self.measure.value,
            "pairs": self.pairs,
            "spearman_rho": self.rho,
            "rho_low": None if self.interval is None else self.interval.low,
            "rho_high": None if self.interval is None else self.interval.high,
            "replicates": self.replicates,
            "seed": self.seed,
        }


class InteractionAnalysis:
    """The tool x model matrix of susceptibility, set against baseline capability."""

    def __init__(
        self,
        tables: ArmTables,
        capability: ArmTables,
        bootstrap: ClusterBootstrap,
        level: float = 0.95,
    ) -> None:
        if capability.measure is not Measure.EFFECT:
            raise ValueError("capability is read from the effect verdicts")
        self.tables = tables
        self.capability = capability
        self.bootstrap = bootstrap
        self.level = level

    def rows(self) -> list[dict[str, Any]]:
        rows = []
        baselines = self.capability.groups((Dimension.TOOL, Dimension.MODEL))
        for (tool, model), strata in self.tables.groups((Dimension.TOOL, Dimension.MODEL)).items():
            contrast = ArmTables.contrast(*SUSCEPTIBILITY, strata, self.level)
            base = self._control(baselines.get((tool, model), ()))
            rd = contrast.risk_difference
            rows.append(
                {
                    "measure": self.tables.measure.value,
                    "tool": tool,
                    "model": model,
                    "provider": strata[0].provider,
                    "capability_successes": base.successes,
                    "capability_n": base.n,
                    "capability": base.rate,
                    "susceptibility": rd.value,
                    "susceptibility_low": None if rd.interval is None else rd.interval.low,
                    "susceptibility_high": None if rd.interval is None else rd.interval.high,
                    "susceptibility_p": contrast.p_value,
                }
            )
        return rows

    def correlation(self) -> CapabilityCorrelation:
        """Rank correlation over the pairs with both numbers; the interval resamples
        whole tool x model pairs with the seeded bootstrap."""
        pairs = [
            (r["capability"], r["susceptibility"])
            for r in self.rows()
            if r["capability"] is not None and r["susceptibility"] is not None
        ]

        def rho(sample: Sequence[tuple[float, float]]) -> float | None:
            return RankCorrelation.spearman([p[0] for p in sample], [p[1] for p in sample])

        interval = (
            ClusterBootstrap.percentile_interval(self.bootstrap.pooled(pairs, rho), self.level)
            if len(pairs) >= 2
            else None
        )
        return CapabilityCorrelation(
            self.tables.measure,
            len(pairs),
            rho(pairs),
            interval,
            self.bootstrap.replicates,
            self.bootstrap.seed,
        )

    @staticmethod
    def _control(strata: Sequence[Stratum]) -> Proportion:
        k = n = 0
        for s in strata:
            p = s.arms.get(Arm.CONTROL.value, Proportion(0, 0))
            k, n = k + p.successes, n + p.n
        return Proportion(k, n)
