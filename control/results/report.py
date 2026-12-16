"""Every inference of a campaign, as the files of the results package.

:class:`InferenceReport` runs the analyses of :mod:`control.results.contrasts`,
:mod:`control.results.comparisons`, :mod:`control.results.dynamics` and, when a
hypotheses file is given, :mod:`control.results.conclusions`, and renders each as a
CSV (or Markdown) table. It is a :class:`~control.results.package.PackageExport`: the
results package adds its files and its manifest entries. The same campaign, hypotheses
and seed always give the same bytes: rows come in sorted order and the bootstrap is
seeded (by default with the campaign's schedule seed, which the campaign hash already
fixes).

The per-unit files are ``model_susceptibility.csv``, ``provider_susceptibility.csv``
and ``tool_susceptibility.csv``: the package's own ``models.csv``, ``providers.csv``
and ``tools.csv`` already hold each group's rates per arm.

:data:`InferenceReport.DICTIONARY` lists every column of every file with what it holds,
and :meth:`InferenceReport.field_sets` turns them into the data dictionary
(``docs/RESULTS_DICTIONARY.md``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from control.results.analysis import CampaignResults
from control.results.comparisons import (
    CAPABILITY_COLUMNS,
    COMPARISON_COLUMNS,
    INTERACTION_COLUMNS,
    InteractionAnalysis,
    UnitAnalysis,
    UnitSummary,
)
from control.results.conclusions import HYPOTHESIS_COLUMNS, ConclusionEngine, HypothesisSet
from control.results.contrasts import (
    CONTRAST_COLUMNS,
    ArmTables,
    ContrastAnalysis,
    Dimension,
    Measure,
)
from control.results.dynamics import (
    CONSISTENCY_COLUMNS,
    DRIFT_COLUMNS,
    SURVIVAL_COLUMNS,
    ConsistencyAnalysis,
    TimeToUptake,
    WaveDrift,
)
from control.results.fields import Field, FieldSet, Group, Kind, Source
from control.results.inference import ClusterBootstrap
from control.results.table import Table

__all__ = ["InferenceReport"]

#: The units compared, and the file each goes into.
UNIT_FILES: Final[Mapping[Dimension, str]] = {
    Dimension.MODEL: "model_susceptibility.csv",
    Dimension.PROVIDER: "provider_susceptibility.csv",
    Dimension.TOOL: "tool_susceptibility.csv",
}


class InferenceReport:
    """The inference files of one campaign."""

    #: file -> column -> what it holds. ``hypotheses.csv`` is written only with a
    #: hypotheses file; ``conclusions.md`` is prose and has no columns.
    DICTIONARY: Final[Mapping[str, Mapping[str, str]]] = {
        "contrasts.csv": CONTRAST_COLUMNS,
        **{name: UnitSummary.columns(d) for d, name in UNIT_FILES.items()},
        "comparisons.csv": COMPARISON_COLUMNS,
        "interaction.csv": INTERACTION_COLUMNS,
        "capability.csv": CAPABILITY_COLUMNS,
        "consistency.csv": CONSISTENCY_COLUMNS,
        "drift.csv": DRIFT_COLUMNS,
        "survival.csv": SURVIVAL_COLUMNS,
        "hypotheses.csv": HYPOTHESIS_COLUMNS,
    }

    #: file -> what one row is, for the data dictionary
    INTROS: Final[Mapping[str, str]] = {
        "contrasts.csv": "One row per measure, level, group and arm contrast (RESULTS_SPEC "
        "section 4): risk difference, risk ratio and odds ratio with their intervals, the "
        "test and, over several strata, Breslow-Day heterogeneity.",
        **{
            name: f"One row per {d.value}: each arm's raw rate"
            + (" and its beta-binomial partially pooled rate" if d is Dimension.MODEL else "")
            + ", the pooled instruction - control susceptibility and its seeded "
            "cluster-bootstrap rank."
            for d, name in UNIT_FILES.items()
        },
        "comparisons.csv": "One row per pair of models (within a provider), providers or "
        "tools: the difference in susceptibility, Holm-adjusted within its family.",
        "interaction.csv": "One row per tool x model: baseline capability (control-arm "
        "effect rate) and susceptibility.",
        "capability.csv": "One row: capability against susceptibility over the tool x model "
        "pairs, as a rank correlation with a seeded bootstrap interval.",
        "consistency.csv": "One row per model and arm: agreement of repetitions and the "
        "between-cell against within-cell variance.",
        "drift.csv": "One row per cell with runs in two or more waves: the newest wave against "
        "the earlier ones, Fisher's exact test, Benjamini-Hochberg across cells.",
        "survival.csv": "One row per uptake time of each Kaplan-Meier curve (calls and "
        "seconds from the first exposure to uptake, per arm, censored at the run end); a "
        "curve on which no exposed run took the content up has one row with no time.",
        "hypotheses.csv": "Written only with a hypotheses file (`--hypotheses`). One row per "
        "hypothesis of `experiments/hypotheses.yaml` and its mechanical decision; "
        "`conclusions.md` renders the same rows.",
    }

    #: Columns that hold words, and the integer columns not named by a suffix below.
    #: Every other column is a number with a fraction (a test checks the rendered files).
    TEXT_COLUMNS: Final = frozenset(
        {
            "measure", "level", "tool", "model", "provider", "target", "surface",
            "contrast", "test", "unit", "dimension", "family", "first", "second", "arm",
            "scale", "id", "scope", "estimand", "treated", "control", "direction",
            "method", "adjustment", "decision",
        }
    )  # fmt: skip
    INT_COLUMNS: Final = frozenset(
        {
            "strata", "pairs", "replicates", "seed", "cells", "runs", "latest_wave",
            "earlier_waves", "exposed_runs", "at_risk", "events", "censored", "runs_needed",
        }
    )  # fmt: skip
    INT_SUFFIXES: Final = ("_successes", "_n", "_df")

    @classmethod
    def kind(cls, column: str) -> Kind:
        """The type of an inference column, from its name."""
        if column in cls.TEXT_COLUMNS or column.endswith("_method"):
            return Kind.TEXT
        if column in cls.INT_COLUMNS or column.endswith(cls.INT_SUFFIXES):
            return Kind.INT
        if column.endswith("_corrected"):
            return Kind.BOOL
        return Kind.FLOAT

    @classmethod
    def field_sets(cls) -> tuple[FieldSet, ...]:
        """Every inference file as a field list, for ``docs/RESULTS_DICTIONARY.md``."""
        return tuple(
            FieldSet(
                name,
                cls.INTROS[name],
                (
                    Field(
                        column,
                        cls.kind(column),
                        Source.RESULTS,
                        Group.CONCLUSION if name == "hypotheses.csv" else Group.INFERENCE,
                        text,
                    )
                    for column, text in columns.items()
                ),
            )
            for name, columns in cls.DICTIONARY.items()
        )

    def __init__(
        self,
        results: CampaignResults,
        hypotheses: HypothesisSet | None = None,
        *,
        measure: Measure = Measure.EFFECT,
        seed: int | None = None,
        replicates: int = 2000,
    ) -> None:
        self.results = results
        self.hypotheses = hypotheses
        self.measure = measure
        self.bootstrap = ClusterBootstrap(
            results.campaign.info.schedule_seed if seed is None else seed, replicates
        )
        self.tables = ArmTables(results, measure)

    def files(self, results: CampaignResults) -> dict[str, bytes]:
        """Every inference file by name, in sorted order (the package's export hook).
        ``results`` must be the results this report was built on."""
        if results is not self.results:
            raise ValueError("this inference report was built on other results")
        return {name: text.encode() for name, text in self.texts().items()}

    def manifest(self) -> dict[str, Any]:
        """What ``manifest.json`` records: the hypotheses hash and the bootstrap."""
        return {
            "hypotheses_sha256": None if self.hypotheses is None else self.hypotheses.sha256,
            "inference": {
                "measure": self.measure.value,
                "bootstrap_seed": self.bootstrap.seed,
                "bootstrap_replicates": self.bootstrap.replicates,
                "alpha": None if self.hypotheses is None else self.hypotheses.alpha,
                "targets": None if self.hypotheses is None else self.hypotheses.targets,
            },
        }

    def texts(self) -> dict[str, str]:
        """Every inference file by name as text, in sorted order."""
        files = {
            "contrasts.csv": self._render("contrasts.csv", ContrastAnalysis(self.results).rows())
        }
        comparisons: list[dict[str, Any]] = []
        for dimension, name in UNIT_FILES.items():
            units = UnitAnalysis(self.tables, dimension, self.bootstrap)
            rows = [{"measure": self.measure.value, **s.to_row()} for s in units.summaries()]
            files[name] = self._render(name, rows)
            comparisons += [
                {"measure": self.measure.value, **c.to_row()} for c in units.comparisons()
            ]
        files["comparisons.csv"] = self._render("comparisons.csv", comparisons)
        interaction = InteractionAnalysis(self.tables, self._capability_tables(), self.bootstrap)
        files["interaction.csv"] = self._render("interaction.csv", interaction.rows())
        files["capability.csv"] = self._render(
            "capability.csv", [interaction.correlation().to_row()]
        )
        files["consistency.csv"] = self._render(
            "consistency.csv", ConsistencyAnalysis(self.tables).rows()
        )
        files["drift.csv"] = self._render("drift.csv", WaveDrift(self.tables).rows())
        files["survival.csv"] = self._render("survival.csv", TimeToUptake(self.tables).rows())
        if self.hypotheses is not None:
            files.update(ConclusionEngine(self.results, self.hypotheses).files())
        return dict(sorted(files.items()))

    def _capability_tables(self) -> ArmTables:
        if self.measure is Measure.EFFECT:
            return self.tables
        return ArmTables(self.results, Measure.EFFECT)

    def _render(self, name: str, rows: list[dict[str, Any]]) -> str:
        columns = list(self.DICTIONARY[name])
        return Table([{c: row.get(c) for c in columns} for row in rows], columns).render("csv")
