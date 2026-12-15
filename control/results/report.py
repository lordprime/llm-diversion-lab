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
so the data dictionary can be generated from the code.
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
