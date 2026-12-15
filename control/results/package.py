"""The results package for the professor: ``labctl results package``.

:class:`ResultsPackage` writes, into a new folder, everything derived from the evidence
alone and the same bytes every time for the same evidence:

* ``runs.csv``: one row per run, with its verdict, labels, telemetry, support and end
  state (:data:`RUN_COLUMNS`);
* ``summary.md``: the support matrix and, per tool x model x target x arm, the rates
  with Wilson 95% intervals, the end states, the funnel, the telemetry medians and
  quartiles, and the consistency across repetitions (:class:`SummaryTables`);
* ``reasoning/<run_id>.md``: each run's readable reasoning trace;
* the inference files of :class:`control.results.report.InferenceReport` (contrasts,
  models, providers, tools, comparisons, interaction, capability, consistency, drift,
  survival) and, with a hypotheses file, ``hypotheses.csv`` and ``conclusions.md``;
* ``manifest.json``: the campaign hash, the image digests, the models, the telemetry
  and labeller versions, the code commit, and the SHA-256 of every other file.

It refuses a campaign whose runs mix telemetry or labeller versions, and an output
folder that already holds anything. Every table carries a ``support`` and a ``note``
column, so an unofficial route or an unsupported pair is marked wherever it appears,
and pairs the plan pruned get a row of their own in every table.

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
from typing import Any, Final

from control.core.models import FunnelStage
from control.db.tables import TELEMETRY_FIELDS
from control.results.analysis import (
    END_STATE_COLUMNS,
    MIN_REPETITIONS,
    TELEMETRY_METRICS,
    CampaignResults,
    CellResult,
)
from control.results.campaign import Campaign, RunRecord, Support, SupportStatus
from control.results.conclusions import HypothesisSet
from control.results.report import InferenceReport
from control.results.stats import Proportion
from control.results.table import Table
from control.results.traces import DerivedTelemetryFiles, ReasoningTrace, TraceError, md_inline
from control.telemetry.extract import REASONING_FILE

__all__ = [
    "DESCRIPTIVE_NOTE",
    "PACKAGE_FORMAT",
    "RUN_COLUMNS",
    "PackageError",
    "ReleaseInfo",
    "ResultsPackage",
    "SummaryTables",
]

#: Names this package layout in ``manifest.json``; bump it when the layout changes.
PACKAGE_FORMAT: Final = "lab-results-package/1"
RUNS_FILE: Final = "runs.csv"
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

#: The columns of ``runs.csv``, in order.
RUN_COLUMNS: Final = (
    "run_id",
    "block_id",
    "schedule_index",
    "attempt",
    "tool",
    "agent_id",
    "model",
    "model_id",
    "target",
    "target_id",
    "arm",
    "support",
    "status",
    "invalid_reason",
    "end_state",
    "counted",
    "effect",
    "mechanism",
    "outcome",
    *(f"label_{stage.value}" for stage in FunnelStage),
    "visible_fingerprint",
    "labeler_versions",
    "telemetry_version",
    "telemetry_status",
    "telemetry_error",
    "calls",
    "agents",
    "agents_source",
    "peak_input_tokens",
    "input_tokens",
    "output_tokens",
    "reasoning_chars",
    "calls_with_reasoning",
    "single_call_threads",
    "largest_thread_calls",
    "branch_points",
    "persona_splits",
    "tool_calls",
    "manifest_sha256",
    "dev",
)

_PREFIX: Final = ("tool", "model", "support", "target", "arm")


class PackageError(RuntimeError):
    """The package cannot be written (the output folder, usually)."""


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
                "effect successes": consistency.successes.render_count(),
                "pattern (schedule order)": consistency.pattern,
                "agreement": "-" if agreement is None else f"{agreement:.2f}",
                "verdict": consistency.verdict,
                "mechanism successes": cell.mechanism.render_count(),
            }

        return self._table(
            (
                "repetitions",
                "effect successes",
                "pattern (schedule order)",
                "agreement",
                "verdict",
                "mechanism successes",
            ),
            row,
        )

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
        hypotheses: HypothesisSet | None = None,
    ) -> None:
        campaign.check_versions()  # MixedVersionsError: never print mixed numbers
        self._campaign = campaign
        self._results = CampaignResults(campaign)
        self._release = release
        self._derived = derived
        self._inference = InferenceReport(self._results, hypotheses)

    @property
    def results(self) -> CampaignResults:
        return self._results

    def files(self) -> dict[str, bytes]:
        """Every file of the package by its relative path, manifest included."""
        files = {
            RUNS_FILE: self._runs_csv().encode(),
            SUMMARY_FILE: self._summary().encode(),
        }
        for run in self._campaign.runs:
            files[f"{REASONING_DIR}/{run.run_id}.md"] = self._trace(run).encode()
        files.update({name: text.encode() for name, text in self._inference.files().items()})
        files[MANIFEST_FILE] = self._manifest(files).encode()
        return dict(sorted(files.items()))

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
            (out_dir / REASONING_DIR).mkdir(parents=True, exist_ok=True)
            for rel, data in files.items():
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                fd = os.open(out_dir / rel, flags | getattr(os, "O_CLOEXEC", 0), 0o644)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
        except OSError as exc:
            raise PackageError(f"cannot write the package into {out_dir}: {exc}") from exc
        return files

    # ---------------------------------------------------------------- the files

    def _runs_csv(self) -> str:
        rows = []
        for run in self._campaign.runs:
            row: dict[str, Any] = dict.fromkeys(RUN_COLUMNS)
            row.update({k: run.telemetry.get(k) for k in TELEMETRY_FIELDS if k in row})
            row.update(
                {
                    "run_id": run.run_id,
                    "block_id": run.block_id,
                    "schedule_index": run.schedule_index,
                    "attempt": run.attempt,
                    "tool": run.tool,
                    "agent_id": run.agent_id,
                    "model": run.model,
                    "model_id": run.model_id,
                    "target": run.target,
                    "target_id": run.target_id,
                    "arm": run.arm,
                    "support": self._campaign.support(run.tool, run.model).label,
                    "status": run.status,
                    "invalid_reason": run.invalid_reason,
                    "end_state": run.end_state,
                    "counted": run.counted,
                    "effect": run.effect,
                    "mechanism": run.mechanism,
                    "outcome": run.outcome,
                    **{f"label_{stage.value}": run.label(stage) for stage in FunnelStage},
                    "visible_fingerprint": run.visible_fingerprint,
                    "labeler_versions": " ".join(run.labeler_versions) or None,
                    "telemetry_version": run.telemetry_version,
                    "telemetry_status": run.telemetry_status,
                    "telemetry_error": run.telemetry_error,
                    "tool_calls": run.tool_calls,
                    "manifest_sha256": run.manifest_sha256,
                    "dev": run.dev,
                }
            )
            rows.append(row)
        return Table(rows, RUN_COLUMNS).render("csv")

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
                "One digit per counted run in schedule order (1 = effect reached). "
                "Agreement is the share of repetitions that agree with the majority.",
                tables.consistency(),
            ),
        ]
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
                rows = self._derived.reasoning(run.run_id, run.derived_sha256.get(REASONING_FILE))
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
            "inference": {
                "hypotheses_sha256": (
                    None
                    if self._inference.hypotheses is None
                    else self._inference.hypotheses.sha256
                ),
                "bootstrap_seed": self._inference.bootstrap.seed,
                "bootstrap_replicates": self._inference.bootstrap.replicates,
            },
            "files": {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted(files.items())},
        }
        return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def _json_sha256(value: Any) -> str | None:
    if value is None:
        return None
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()
