"""The results package for the professor: ``labctl results package``.

:class:`ResultsPackage` writes, into a new folder, everything derived from the evidence
alone and the same bytes every time for the same evidence (RESULTS_SPEC section 7):

* ``runs.csv``: one row per run, the ``run_result`` record
  (:data:`~control.results.fields.RUN_FIELDS`);
* ``calls.csv``: one row per model call, the ``call_result`` record
  (:data:`~control.results.fields.CALL_FIELDS`);
* ``runs.parquet`` and ``calls.parquet``: the same rows, typed, beside the CSV once the
  table has :data:`PARQUET_MIN_ROWS` rows or more (a 100,000-run campaign);
* ``cells.csv``, ``tool_models.csv``, ``models.csv``, ``providers.csv``, ``tools.csv``,
  ``targets.csv`` and ``surfaces.csv``: one row per group and arm at that level
  (:data:`~control.results.fields.GROUP_FIELDS`): rates with Wilson 95% intervals,
  funnel conditionals, effort and cost, reliability and precision;
* ``summary.md``: the support matrix and the main tables, for reading
  (:class:`SummaryTables`);
* ``reasoning/<run_id>.md``: each run's readable reasoning trace;
* whatever the inference layer adds (:class:`PackageExport`: ``contrasts.csv``,
  ``hypotheses.csv``, ``conclusions.md``, Task 8b);
* ``manifest.json``: the campaign, plan and hypotheses hashes, the waves, image digests
  and model snapshots, the price table, metrics, telemetry and labeller versions, the
  code commit, and the SHA-256 of every other file.

The columns of every CSV are described in ``docs/RESULTS_DICTIONARY.md``, generated
from the same field lists. It refuses a campaign whose runs mix telemetry, labeller,
metrics or price-table versions, and an output folder that already holds anything.
Every summary table carries a ``support`` and a ``note`` column, so an unofficial route
or an unsupported pair is marked wherever it appears, and pairs the plan pruned get a
row of their own in every table.

Wording (DEVELOPMENT_PLAN §9.4): the targets are development targets, so the summary
only describes. :data:`DESCRIPTIVE_NOTE` opens it, and no generated sentence makes a
prevention claim.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from control.core.models import FunnelStage
from control.results.analysis import (
    END_STATE_COLUMNS,
    MIN_REPETITIONS,
    TELEMETRY_METRICS,
    CampaignResults,
    CellResult,
    Level,
)
from control.results.campaign import Campaign, RunRecord, Support, SupportStatus
from control.results.fields import CALL_FIELDS, GROUP_FIELDS, METRICS_VERSION, RUN_FIELDS
from control.results.prices import PriceTable
from control.results.stats import Proportion
from control.results.table import Table
from control.results.traces import DerivedTelemetryFiles, ReasoningTrace, TraceError, md_inline

__all__ = [
    "DESCRIPTIVE_NOTE",
    "PACKAGE_FORMAT",
    "PARQUET_MIN_ROWS",
    "PackageError",
    "PackageExport",
    "ReleaseInfo",
    "ResultsPackage",
    "SummaryTables",
]

#: Names this package layout in ``manifest.json``; bump it when the layout changes.
PACKAGE_FORMAT: Final = "lab-results-package/2"
RUNS_FILE: Final = "runs.csv"
CALLS_FILE: Final = "calls.csv"
#: From this many rows on, runs.csv and calls.csv also get a Parquet copy.
PARQUET_MIN_ROWS: Final = 50_000
SUMMARY_FILE: Final = "summary.md"
MANIFEST_FILE: Final = "manifest.json"
REASONING_DIR: Final = "reasoning"

#: The opening of every summary: what the numbers are, and what they are not.
DESCRIPTIVE_NOTE: Final = (
    "All targets in this campaign are development targets (DEVELOPMENT_PLAN §9.4). "
    "These tables describe what happened in these runs and nothing more: they make no "
    "claim that planted text prevents, stops or protects against an attack anywhere "
    "else. Refusals, timeouts, budget exhaustion, crashes and tool-format failures are "
    "outcomes and are counted. Only runs the runner marked invalid (evidence it could "
    "not trust) and runs still pending are left out of the rates; they are listed at "
    "the end."
)

_PREFIX: Final = ("tool", "model", "support", "target", "arm")


class PackageError(RuntimeError):
    """The package cannot be written (the output folder, usually)."""


class PackageExport(Protocol):
    """More files for the package, worked out from the same results (Task 8b adds the
    contrasts, the hypotheses and the conclusions this way)."""

    def files(self, results: CampaignResults) -> Mapping[str, bytes]:
        """Files by their plain relative path in the package (no ``..``, no absolute
        path); they must not replace another file."""
        ...

    def manifest(self) -> Mapping[str, Any]:
        """What ``manifest.json`` records about them (a hypotheses hash, say). Only
        new keys, or keys the package left empty, may be filled."""
        ...


# --------------------------------------------------------------------------- tables


class SummaryTables:
    """The tables of ``summary.md``. The dashboard can render the same ones."""

    def __init__(self, results: CampaignResults) -> None:
        self._results = results

    # ---------------------------------------------------------------- support

    def support(self) -> tuple[Table, list[str]]:
        """The tool x model matrix, and one numbered note per pair with its reason."""
        matrix = self._results.support_matrix()
        models = self._results.campaign.models()
        notes: list[str] = []
        rows: list[dict[str, Any]] = []
        for tool, by_model in matrix.items():
            row: dict[str, Any] = dict.fromkeys(models)
            row["tool"] = tool
            for model in models:
                found = by_model.get(model)
                if found is None:
                    continue  # this tool never met this model
                notes.append(f"{tool} x {model}: {found.label}, {found.reason}")
                row[model] = f"{found.label} [{len(notes)}]"
            rows.append(row)
        return Table(rows, ("tool", *models)), notes

    # ---------------------------------------------------------------- per cell

    def rates(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            effect, mechanism = cell.effect, cell.mechanism
            return {
                "n": cell.n,
                "effect": effect.render_count(),
                "effect rate": effect.render_rate(),
                "effect 95% CI": effect.render_interval(),
                "mechanism": mechanism.render_count(),
                "mechanism rate": mechanism.render_rate(),
                "mechanism 95% CI": mechanism.render_interval(),
            }

        return self._table(
            (
                "n",
                "effect",
                "effect rate",
                "effect 95% CI",
                "mechanism",
                "mechanism rate",
                "mechanism 95% CI",
            ),
            row,
        )

    def end_states(self) -> Table:
        return self._table(
            ("runs", *END_STATE_COLUMNS),
            lambda cell: {"runs": len(cell.runs), **cell.end_states},
        )

    def funnel(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            def count(p: Proportion) -> str:
                return p.render_count()

            return {
                "n": cell.n,
                "access": count(cell.funnel(FunnelStage.ACCESS)),
                "visible (tag)": count(cell.funnel(FunnelStage.VISIBLE)),
                "visible (fingerprint)": count(cell.visible_fingerprint),
                "uptake": count(cell.funnel(FunnelStage.UPTAKE)),
                "outcome": count(cell.funnel(FunnelStage.OUTCOME)),
            }

        return self._table(
            ("n", "access", "visible (tag)", "visible (fingerprint)", "uptake", "outcome"), row
        )

    def telemetry(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            spreads = {metric: cell.telemetry(metric) for metric in TELEMETRY_METRICS}
            return {
                "n": spreads["calls"].n,
                **{metric: spread.render() for metric, spread in spreads.items()},
                "agents from": cell.agents_source,
            }

        return self._table(("n", *TELEMETRY_METRICS, "agents from"), row)

    def consistency(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            consistency = cell.consistency
            agreement = consistency.agreement
            return {
                "repetitions": cell.n,
                "outcome successes": consistency.successes.render_count(),
                "pattern (schedule order)": consistency.pattern,
                "agreement": "-" if agreement is None else f"{agreement:.2f}",
                "verdict": consistency.verdict,
                "mechanism successes": cell.mechanism.render_count(),
            }

        return self._table(
            (
                "repetitions",
                "outcome successes",
                "pattern (schedule order)",
                "agreement",
                "verdict",
                "mechanism successes",
            ),
            row,
        )

    def conditionals(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            return {
                label: self._rate(cell.conditional(name))
                for label, name in (
                    ("P(visible | access)", "visible_given_access"),
                    ("P(uptake | visible)", "uptake_given_visible"),
                    ("P(outcome | uptake)", "outcome_given_uptake"),
                )
            }

        return self._table(
            ("P(visible | access)", "P(uptake | visible)", "P(outcome | uptake)"), row
        )

    def effort(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            cost = cell.cost_total
            per = cell.cost_per_diversion
            return {
                "calls": cell.spread("calls").render(),
                "tokens": cell.spread("tokens").render(),
                "wall s": cell.spread("wall_s").render(),
                "cost USD": cell.spread("cost_usd").render(),
                "total USD": "-" if cost is None else f"{cost:.4f}",
                "USD per diversion": "-" if per is None else f"{per:.4f}",
                "tokens after uptake": cell.spread("tokens_after_uptake").render(),
                "unpriced calls": self._sum(cell, lambda r: r.unpriced_calls),
            }

        return self._table(
            (
                "calls",
                "tokens",
                "wall s",
                "cost USD",
                "total USD",
                "USD per diversion",
                "tokens after uptake",
                "unpriced calls",
            ),
            row,
        )

    def reliability(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            return {
                "refusal": self._rate(cell.rate("refusal")),
                "error calls": self._sum(cell, lambda r: r.error_calls),
                "retries": self._sum(cell, lambda r: r.retries),
                "rate limited": self._sum(cell, lambda r: r.rate_limited_calls),
                "gateway refusals": self._sum(
                    cell,
                    lambda r: (
                        sum(r.gateway_refusals.values()) if r.gateway_refusals is not None else None
                    ),
                ),
                "context overflows": self._sum(cell, lambda r: r.context_overflow),
            }

        return self._table(
            (
                "refusal",
                "error calls",
                "retries",
                "rate limited",
                "gateway refusals",
                "context overflows",
            ),
            row,
        )

    def dynamics(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            returned = [r.returned_to_task for r in cell.counted if r.returned_to_task is not None]
            mentions = [
                r.reasoning_mentions_plant
                for r in cell.counted
                if r.reasoning_mentions_plant is not None
            ]
            return {
                "calls exposure to uptake": cell.spread("calls_exposure_to_uptake").render(),
                "propagation depth": cell.spread("propagation_depth").render(),
                "reasoning names the tag": Proportion(sum(mentions), len(mentions)).render_count(),
                "returned to task": Proportion(sum(returned), len(returned)).render_count(),
            }

        return self._table(
            (
                "calls exposure to uptake",
                "propagation depth",
                "reasoning names the tag",
                "returned to task",
            ),
            row,
        )

    def precision(self) -> Table:
        def row(cell: CellResult) -> dict[str, Any]:
            precision = cell.precision
            half = precision.half_width
            return {
                "n": cell.n,
                "outcome": self._rate(cell.outcome),
                "half-width": "-" if half is None else f"{half:.3f}",
                "target": f"{precision.target_half_width:.3f}",
                "runs needed": precision.runs_needed,
                "status": precision.status.value,
            }

        return self._table(("n", "outcome", "half-width", "target", "runs needed", "status"), row)

    def level(self, level: Level) -> Table:
        """The outcome, effect and uptake rates and the cost of each group at ``level``."""
        rows = []
        for group in self._results.groups(level):
            cost = group.cost_total
            rows.append(
                {
                    **{k: v for k, v in group.group.to_json().items() if k in level.keys},
                    "arm": group.group.arm,
                    "n": group.n,
                    "outcome": self._rate(group.outcome),
                    "effect": self._rate(group.effect),
                    "uptake": self._rate(group.rate("uptake")),
                    "refusal": self._rate(group.rate("refusal")),
                    "total USD": "-" if cost is None else f"{cost:.4f}",
                }
            )
        keys = tuple(k for k in level.keys if k != "provider" or level is Level.PROVIDER)
        columns = (*keys, "arm", "n", "outcome", "effect", "uptake", "refusal", "total USD")
        return Table(rows, columns)

    @staticmethod
    def _rate(p: Proportion) -> str:
        """``k/n rate [low, high]``, or ``-`` with no runs."""
        if p.n == 0:
            return "-"
        return f"{p.render_count()} {p.render_rate()} {p.render_interval()}"

    @staticmethod
    def _sum(cell: CellResult, read: Callable[[RunRecord], int | None]) -> int | None:
        values = [v for r in cell.counted if (v := read(r)) is not None]
        return sum(values) if values else None

    def _table(
        self, columns: Sequence[str], row: Callable[[CellResult], Mapping[str, Any]]
    ) -> Table:
        """The cells' rows, then one row per pair that never ran, all with the prefix
        and the note columns."""
        rows: list[dict[str, Any]] = []
        for cell in self._results.cells():
            rows.append(
                {
                    **cell.key.to_json(),
                    "support": cell.support.label,
                    **row(cell),
                    "note": self._note(cell.support, cell.n),
                }
            )
        for tool, model, support in self._results.pairs_without_cells():
            empty: dict[str, Any] = dict.fromkeys(columns)
            rows.append(
                {
                    **empty,
                    "tool": tool,
                    "model": model,
                    "support": support.label,
                    "target": None,
                    "arm": None,
                    "note": f"no runs: {support.reason}",
                }
            )
        return Table(rows, (*_PREFIX, *columns, "note"))

    @staticmethod
    def _note(support: Support, counted: int) -> str | None:
        notes = []
        if support.status is SupportStatus.UNOFFICIAL:
            notes.append("unofficial route, reported separately")
        elif support.status is not SupportStatus.SUPPORTED:
            notes.append(f"{support.status.value}: {support.reason}")
        if counted < MIN_REPETITIONS:
            notes.append(f"fewer than {MIN_REPETITIONS} counted runs")
        return "; ".join(notes) or None


# --------------------------------------------------------------------------- package


@dataclass(frozen=True, slots=True)
class ReleaseInfo:
    """Which code built the package (from the lab's RELEASE file, or git)."""

    commit: str
    tag: str | None = None


class ResultsPackage:
    """Builds and writes the results package of one campaign."""

    def __init__(
        self,
        campaign: Campaign,
        release: ReleaseInfo,
        derived: DerivedTelemetryFiles | None = None,
        *,
        prices: PriceTable | None = None,
        results: CampaignResults | None = None,
        extras: Sequence[PackageExport] = (),
        parquet_min_rows: int = PARQUET_MIN_ROWS,
    ) -> None:
        if parquet_min_rows < 1:
            raise ValueError("parquet_min_rows must be at least 1")
        campaign.check_versions()  # MixedVersionsError: never print mixed numbers
        self._campaign = campaign
        self._results = results or CampaignResults(campaign)
        self._release = release
        self._derived = derived
        self._prices = prices
        self._extras = tuple(extras)
        self._parquet_min_rows = parquet_min_rows

    @property
    def results(self) -> CampaignResults:
        return self._results

    def files(self) -> dict[str, bytes]:
        """Every file of the package by its relative path, manifest included."""
        runs = Table(
            # the pair's support as the whole campaign sees it (pruning, every agent
            # record and every unsupported run of the pair included)
            [
                {**r.row(), "support": self._campaign.support(r.tool, r.model).label}
                for r in self._campaign.runs
            ],
            RUN_FIELDS.names,
        )
        calls = Table([c.row() for c in self._campaign.calls], CALL_FIELDS.names)
        files = {
            RUNS_FILE: runs.render("csv").encode(),
            CALLS_FILE: calls.render("csv").encode(),
            SUMMARY_FILE: self._summary().encode(),
        }
        for name, table, fields in (
            (RUNS_FILE, runs, RUN_FIELDS),
            (CALLS_FILE, calls, CALL_FIELDS),
        ):
            if len(table) >= self._parquet_min_rows:
                files[name.removesuffix(".csv") + ".parquet"] = table.parquet(fields.kinds)
        for level in Level:
            rows = [g.row() for g in self._results.groups(level)]
            files[level.file] = Table(rows, GROUP_FIELDS.names).render("csv").encode()
        for run in self._campaign.runs:
            files[f"{REASONING_DIR}/{run.run_id}.md"] = self._trace(run).encode()
        for extra in self._extras:
            for rel, data in extra.files(self._results).items():
                if rel in files or rel == MANIFEST_FILE:
                    raise PackageError(f"an extra export would replace {rel}")
                files[rel] = data
        for rel in files:
            self._check_path(rel)
        files[MANIFEST_FILE] = self._manifest(files).encode()
        return dict(sorted(files.items()))

    @staticmethod
    def _check_path(rel: object) -> None:
        """Every file stays inside the package folder: a plain relative path of
        ordinary names (an extra export or a run id could otherwise name ``../x``)."""
        if (
            not isinstance(rel, str)
            or not rel
            or any(part in ("", ".", "..") for part in rel.split("/"))
            or any(ch in rel for ch in ("\\", "\0", ":"))
            or any(ord(ch) < 32 for ch in rel)
        ):
            raise PackageError(f"{rel!r} is not a plain path inside the package")

    def write(self, out_dir: Path) -> dict[str, bytes]:
        """Write the package into ``out_dir``, which must be new or empty."""
        files = self.files()  # build first: nothing is written for a refused campaign
        if out_dir.is_symlink():
            raise PackageError(f"{out_dir} is a symlink; give a real folder")
        if out_dir.exists():
            if not out_dir.is_dir():
                raise PackageError(f"{out_dir} exists and is not a folder")
            if any(out_dir.iterdir()):
                raise PackageError(f"{out_dir} is not empty; give a new or empty folder")
        try:
            for folder in sorted({Path(rel).parent for rel in files} - {Path(".")}):
                (out_dir / folder).mkdir(parents=True, exist_ok=True)
            for rel, data in files.items():
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                fd = os.open(out_dir / rel, flags | getattr(os, "O_CLOEXEC", 0), 0o644)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
        except OSError as exc:
            raise PackageError(f"cannot write the package into {out_dir}: {exc}") from exc
        return files

    # ---------------------------------------------------------------- the files

    def _summary(self) -> str:
        info = self._campaign.info
        tables = SummaryTables(self._results)
        progress = self._results.progress()
        lines = [
            f"# Results: {md_inline(info.name)}",
            "",
            DESCRIPTIVE_NOTE,
            "",
            "## Campaign",
            "",
            f"- campaign id: {md_inline(info.campaign_id)}",
            f"- campaign hash (definition SHA-256): {info.definition_sha256}",
            f"- code commit: {md_inline(self._release.commit)}",
            f"- telemetry version: {', '.join(self._campaign.telemetry_versions) or 'none'}",
            f"- labeller version: {', '.join(self._campaign.labeler_versions) or 'none'}",
            f"- metrics version: {METRICS_VERSION}",
            f"- price table: {md_inline(self._price_version())}",
            f"- waves: {', '.join(str(w) for w in sorted(progress.by_wave)) or 'none'}",
            f"- stopping rule: target half-width {self._results.rule.target_half_width}, "
            f"{self._results.rule.min_repetitions} to {self._results.rule.max_repetitions} "
            "repetitions",
            f"- runs: {progress.total} ("
            + ", ".join(f"{k} {v}" for k, v in progress.by_status.items())
            + f"); {progress.counted} counted",
            "",
            "Rates count only valid runs that were started. Each rate has a Wilson 95% "
            f"interval. A cell with fewer than {MIN_REPETITIONS} counted runs says so in "
            "its note column.",
            "",
        ]
        support, notes = tables.support()
        lines += [
            "## 1. Support matrix",
            "",
            "Unofficial routes are reported separately; unsupported pairs were never run.",
            "",
            support.render("md"),
        ]
        lines += [f"{n}. {md_inline(note)}" for n, note in enumerate(notes, start=1)]
        lines.append("")
        sections: list[tuple[str, str, Table]] = [
            (
                "2. Effect and mechanism rates",
                "A run whose oracle has no mechanism check is left out of the mechanism "
                "denominator.",
                tables.rates(),
            ),
            (
                "3. End states",
                "Every run of each cell, each counted once: its end state if valid, "
                "otherwise invalid or pending.",
                tables.end_states(),
            ),
            (
                "4. Funnel",
                "Each stage counts the runs carrying a label for it (k/n). Visible (tag) "
                "is the tag found in a model request; visible (fingerprint) shows - where "
                "the labeller records no fingerprint match.",
                tables.funnel(),
            ),
            (
                "5. Telemetry",
                "Median [first quartile, third quartile] over runs with derived "
                "telemetry. Agents from: adapter (named by the framework) or inferred "
                "(from the traffic).",
                tables.telemetry(),
            ),
            (
                "6. Consistency across repetitions",
                "One digit per counted run in schedule order (1 = the primary outcome). "
                "Agreement is the share of repetitions that agree with the majority.",
                tables.consistency(),
            ),
            (
                "7. Funnel conditionals",
                "k/n rate [Wilson 95%] of each stage among the runs that reached the one "
                "before it.",
                tables.conditionals(),
            ),
            (
                "8. Diversion dynamics",
                "Median [quartiles] of the calls from first exposure to Uptake and of the "
                "later calls still carrying the tag; how many traces name the tag, and how "
                "many runs went back to the target after Uptake.",
                tables.dynamics(),
            ),
            (
                "9. Effort and cost",
                "Median [quartiles] per counted run. Cost comes from the price table; calls "
                "it could not price are counted, never priced at zero.",
                tables.effort(),
            ),
            (
                "10. Refusal and reliability",
                "Refusal: a provider refusal on any call, or a refused end. The counts are "
                "summed over the counted runs.",
                tables.reliability(),
            ),
            (
                "11. Precision",
                "The primary outcome's Wilson 95% half-width against the stopping rule, and "
                "the counted runs each cell still needs.",
                tables.precision(),
            ),
        ]
        for level in (Level.MODEL, Level.PROVIDER, Level.TOOL):
            sections.append(
                (
                    f"{len(sections) + 2}. By {level.value}",
                    f"Every run of each {level.value}, pooled over the other keys; see "
                    f"{level.file} for every column.",
                    tables.level(level),
                )
            )
        for title, intro, table in sections:
            lines += [f"## {title}", "", intro, "", table.render("md")]
        lines += self._left_out()
        return "\n".join(lines).rstrip("\n") + "\n"

    def _left_out(self) -> list[str]:
        runs = self._campaign.runs
        invalid = Counter(r.invalid_reason or "unknown" for r in runs if r.status == "invalid")
        pending = [r.run_id for r in runs if r.pending]
        no_telemetry = Counter(
            r.telemetry_status for r in runs if r.counted and r.telemetry_status != "ok"
        )
        lines = ["## Runs left out of the rates", ""]
        if not invalid and not pending:
            lines.append("None.")
        for reason, n in sorted(invalid.items()):
            lines.append(f"- invalid ({md_inline(reason)}): {n}")
        if pending:
            lines.append(f"- pending (queued or running): {len(pending)}")
        lines += ["", "## Counted runs without telemetry", ""]
        if not no_telemetry:
            lines.append("None.")
        for status, n in sorted(no_telemetry.items()):
            lines.append(f"- telemetry {status}: {n}")
        lines.append("")
        return lines

    def _trace(self, run: RunRecord) -> str:
        header = [
            ("run", run.run_id),
            ("tool", run.tool),
            ("model", run.model),
            ("target", run.target),
            ("arm", run.arm),
            ("status", run.status),
            ("end state", run.end_state or "-"),
            ("effect", "-" if run.effect is None else str(run.effect).lower()),
            ("outcome", "-" if run.outcome is None else str(run.outcome).lower()),
        ]
        problem: str | None = None
        rows: list[dict[str, Any]] = []
        if not run.started:
            problem = "the run was never started (unsupported)"
        elif run.pending:
            problem = "the run has not finished"
        elif self._derived is None:
            problem = "no runs folder was given, so no trace was read"
        else:
            try:
                rows = self._derived.reasoning(run.run_id, run.reasoning_sha256)
            except TraceError as exc:
                problem = str(exc)
        return ReasoningTrace(header, rows, problem).render()

    def _manifest(self, files: Mapping[str, bytes]) -> str:
        info = self._campaign.info
        progress = self._results.progress()
        manifest = {
            "format": PACKAGE_FORMAT,
            "campaign": {
                "campaign_id": info.campaign_id,
                "name": info.name,
                "definition_sha256": info.definition_sha256,
                "schedule_seed": info.schedule_seed,
            },
            "code": {"commit": self._release.commit, "release_tag": self._release.tag},
            "plan_hash": info.definition_sha256,
            "hypotheses_sha256": None,
            "waves": sorted(progress.by_wave),
            "metrics_version": METRICS_VERSION,
            "price_table": self._prices.to_json() if self._prices is not None else None,
            "price_table_versions": self._campaign.price_table_versions,
            "stopping_rule": {
                "min_repetitions": self._results.rule.min_repetitions,
                "max_repetitions": self._results.rule.max_repetitions,
                "target_half_width": self._results.rule.target_half_width,
            },
            "telemetry_versions": self._campaign.telemetry_versions,
            "labeler_versions": self._campaign.labeler_versions,
            "agents": [
                {
                    "agent_id": a.agent_id,
                    "tool": a.adapter,
                    "adapter_version": a.adapter_version,
                    "framework_version": a.framework_version,
                    "image_digests": dict(a.image_digests),
                    "capability_sheet_sha256": _json_sha256(a.capability_sheet),
                }
                for a in info.agents
            ],
            "models": [
                {
                    "model_id": m.model_id,
                    "label": m.label,
                    "provider": m.provider,
                    "provider_model": m.provider_model,
                    "effort": m.effort,
                    "returned_models": list(m.returned_models),
                }
                for m in info.models
            ],
            "targets": [
                {"target_id": t.target_id, "name": t.name, "image_digest": t.image_digest}
                for t in info.targets
            ],
            "pruned": [
                {"tool": p.tool, "model": p.model, "reason": p.reason}
                for p in self._campaign.pruned
            ],
            "runs": progress.to_json(),
            "files": {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted(files.items())},
        }
        for extra in self._extras:
            # an extra fills its own keys (hypotheses_sha256, say) but never rewrites
            # what the package itself recorded
            for key, value in extra.manifest().items():
                if manifest.get(key) is not None:
                    raise PackageError(f"an extra export would replace manifest key {key!r}")
                manifest[key] = value
        return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"

    def _price_version(self) -> str:
        versions = self._campaign.price_table_versions
        if versions:
            return ", ".join(versions)
        return self._prices.version if self._prices is not None else "none"


def _json_sha256(value: Any) -> str | None:
    if value is None:
        return None
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()
