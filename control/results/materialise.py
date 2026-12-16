"""Keep the stored results current: ``run_results``, ``call_results`` and ``cell_stats``.

Everything stored here is derived data: :class:`ResultsMaterialiser` works it out from
the evidence (through :class:`~control.results.loader.CampaignLoader`) and writes it,
and :meth:`ResultsMaterialiser.recompute` works the whole campaign out again from
scratch. The two must be equal; :meth:`ResultsMaterialiser.check` compares them, and a
test holds it after every wave of a fixture campaign.

How it stays incremental:

* :meth:`~ResultsMaterialiser.record` is called once a run is finished and labelled (the
  runner calls it). It writes the run's records, then recomputes the stored rows of
  every cell of the run's tool x model pair, from the stored records of that pair's runs
  (a pair is a few targets x three arms, so this is a handful of rows). The pair, not
  just the cell, because a pair's support depends on all its runs.
* :meth:`~ResultsMaterialiser.refresh` catches up with anything the runner did not
  record: runs without a current row (never recorded, re-labelled, telemetry derived
  later, a new metrics or price-table version), and cells whose run counts no longer
  match the queue (a new wave added runs). It is idempotent and can run at any time.

The stored cell row is the cell's row of ``cells.csv`` (``GroupResult.to_json``), so the
dashboard reads a campaign of 100,000 runs without loading the runs.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine, and_, delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from control.core.models import RunStatus
from control.db import tables as t
from control.db.engine import session_scope
from control.results.analysis import CampaignResults
from control.results.campaign import CallRecord, Campaign, RunRecord
from control.results.fields import METRICS_VERSION
from control.results.inputs import CHUNK
from control.results.loader import CampaignLoader, Source
from control.results.precision import StoppingRule
from control.results.prices import PriceTable
from control.results.traces import DerivedTelemetryFiles

__all__ = ["MaterialisedState", "RefreshReport", "ResultsMaterialiser"]

#: Postgres (psycopg3) refuses a statement with more bind parameters than this; kept a
#: little under the real limit of 65,535.
MAX_BIND_PARAMETERS = 65_000
_FINISHED = (RunStatus.VALID, RunStatus.INVALID)
_PENDING = (RunStatus.QUEUED, RunStatus.RUNNING)
CellId = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class MaterialisedState:
    """A campaign's derived results as plain values, ready to compare."""

    runs: Mapping[str, Mapping[str, Any]]
    calls: Mapping[tuple[str, int], Mapping[str, Any]]
    cells: Mapping[CellId, Mapping[str, Any]]

    def differences(self, other: MaterialisedState, limit: int = 20) -> list[str]:
        """Where two states disagree (empty when equal), at most ``limit`` lines."""
        found: list[str] = []
        pairs: tuple[
            tuple[str, Mapping[Any, Mapping[str, Any]], Mapping[Any, Mapping[str, Any]]], ...
        ] = (
            ("run", self.runs, other.runs),
            ("call", self.calls, other.calls),
            ("cell", self.cells, other.cells),
        )
        for what, mine, theirs in pairs:
            for key in sorted(set(mine) | set(theirs), key=str):
                a, b = mine.get(key), theirs.get(key)
                if a == b:
                    continue
                if a is None or b is None:
                    found.append(
                        f"{what} {key}: only in {'the second' if a is None else 'the first'}"
                    )
                else:
                    fields = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                    found.append(f"{what} {key}: {', '.join(fields)} differ")
                if len(found) >= limit:
                    return found
        return found


@dataclass(slots=True)
class RefreshReport:
    runs_written: int = 0
    cells_written: int = 0
    pairs: list[tuple[str, str]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "runs_written": self.runs_written,
            "cells_written": self.cells_written,
            "pairs": [list(p) for p in self.pairs],
        }


class ResultsMaterialiser:
    """Writes and checks the stored results of campaigns."""

    def __init__(
        self,
        engine: Engine,
        derived: DerivedTelemetryFiles | None = None,
        prices: PriceTable | None = None,
        rule: StoppingRule | None = None,
    ) -> None:
        self._engine = engine
        self._derived = derived
        self._prices = prices or PriceTable.empty()
        self._rule = rule or StoppingRule()

    def rule_for(self, campaign_id: str) -> StoppingRule:
        """The stopping rule the campaign's cells are judged by (one rule here; a
        subclass can read each campaign's frozen rule)."""
        return self._rule

    def _loader(self, session: Session) -> CampaignLoader:
        return CampaignLoader(session, self._derived, self._prices)

    # ---------------------------------------------------------------- writing

    def record(self, run_id: str) -> None:
        """Store one finished run's records and its pair's cell rows."""
        with session_scope(self._engine) as s:
            run = s.get(t.Run, run_id)
            if run is None:
                raise KeyError(f"no run {run_id}")
            if run.status not in _FINISHED:
                raise ValueError(f"run {run_id} is not finished ({run.status.value})")
            campaign_id, agent_id, model_id = run.experiment_id, run.agent_id, run.model_id
            loader = self._loader(s)
            campaign = loader.load(
                campaign_id, source=Source.EVIDENCE, with_calls=True, run_ids=[run_id]
            )
            if campaign is None:  # pragma: no cover - the run's experiment exists
                raise KeyError(f"no campaign {campaign_id}")
            self._write_runs(s, campaign.runs, campaign.calls)
            pair = self._pair_of(s, agent_id, model_id)
            self._write_pairs(s, campaign_id, [pair])

    def refresh(self, campaign_id: str) -> RefreshReport:
        """Bring every stored row of the campaign up to date (see the module notes)."""
        report = RefreshReport()
        with session_scope(self._engine) as s:
            if s.get(t.Experiment, campaign_id) is None:
                raise KeyError(f"no campaign {campaign_id}")
            stale = self._stale_runs(s, campaign_id)
            loader = self._loader(s)
            pairs: set[tuple[str, str]] = set()
            for start in range(0, len(stale), CHUNK):
                chunk = stale[start : start + CHUNK]
                campaign = loader.load(
                    campaign_id, source=Source.EVIDENCE, with_calls=True, run_ids=chunk
                )
                if campaign is None:  # pragma: no cover - checked above
                    break
                self._write_runs(s, campaign.runs, campaign.calls)
                report.runs_written += len(campaign.runs)
                pairs |= {self._pair_of(s, r.agent_id, r.model_id) for r in campaign.runs}
            pairs |= self._pairs_with_stale_cells(s, campaign_id)
            report.pairs = sorted(pairs)
            report.cells_written = self._write_pairs(s, campaign_id, report.pairs)
        return report

    def _write_runs(
        self, s: Session, runs: Iterable[RunRecord], calls: Iterable[CallRecord]
    ) -> None:
        finished = [r for r in runs if not r.pending]
        if not finished:
            return
        ids = [r.run_id for r in finished]
        s.execute(delete(t.CALL_RESULTS).where(t.CALL_RESULTS.c.run_id.in_(ids)))
        table = t.RUN_RESULTS
        rows = [r.row() for r in finished]
        update: dict[str, Any] = {}
        for chunk in self._chunks(rows, len(rows[0]) + 1):
            stmt = pg_insert(table).values(chunk)
            update = {c.name: stmt.excluded[c.name] for c in table.columns if c.name != "run_id"}
            update["materialised_at"] = func.now()
            s.execute(stmt.on_conflict_do_update(index_elements=["run_id"], set_=update))
        wanted = set(ids)
        call_rows = [c.row() for c in calls if c.run_id in wanted]
        for chunk in self._chunks(call_rows, len(t.CALL_RESULTS.columns)):
            s.execute(pg_insert(t.CALL_RESULTS).values(chunk))

    @staticmethod
    def _chunks(rows: list[dict[str, Any]], columns: int) -> Iterable[list[dict[str, Any]]]:
        """Slices of ``rows`` small enough for one statement: Postgres takes at most
        65,535 bind parameters, and every cell of every row is one."""
        size = max(1, MAX_BIND_PARAMETERS // max(1, columns))
        for start in range(0, len(rows), size):
            yield rows[start : start + size]

    def _write_pairs(self, s: Session, campaign_id: str, pairs: Sequence[tuple[str, str]]) -> int:
        """Recompute and store every cell of these (adapter, model id) pairs."""
        written = 0
        loader = self._loader(s)
        for adapter, model_id in pairs:
            ids = list(
                s.scalars(
                    select(t.Run.run_id)
                    .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
                    .where(
                        t.Run.experiment_id == campaign_id,
                        t.Agent.adapter == adapter,
                        t.Run.model_id == model_id,
                    )
                )
            )
            campaign = loader.load(campaign_id, source=Source.STORED, run_ids=ids)
            if campaign is None or not campaign.runs:
                continue
            for cell in CampaignResults(campaign, self.rule_for(campaign.info.campaign_id)).cells():
                key = cell.key
                values = {
                    "campaign_id": campaign_id,
                    "tool": key.tool,
                    "model": key.model,
                    "target": key.target,
                    "arm": key.arm,
                    "metrics_version": METRICS_VERSION,
                    "runs": len(cell.runs),
                    "counted": cell.n,
                    "pending": cell.pending,
                    "stats": cell.to_json(),
                }
                stmt = pg_insert(t.CELL_STATS).values(values)
                s.execute(
                    stmt.on_conflict_do_update(
                        index_elements=["campaign_id", "tool", "model", "target", "arm"],
                        set_={
                            **{k: stmt.excluded[k] for k in values if k not in ("campaign_id",)},
                            "updated_at": func.now(),
                        },
                    )
                )
                written += 1
        return written

    # ---------------------------------------------------------------- what is stale

    @staticmethod
    def _pair_of(s: Session, agent_id: str, model_id: str) -> tuple[str, str]:
        adapter = s.scalar(select(t.Agent.adapter).where(t.Agent.agent_id == agent_id))
        return (adapter or "", model_id)

    def _stale_runs(self, s: Session, campaign_id: str) -> list[str]:
        """Finished runs whose stored row is missing, of another version, or older than
        their latest label, telemetry or finish."""
        rr = t.RUN_RESULTS
        latest_label = (
            select(t.Label.run_id, func.max(t.Label.created_at).label("at"))
            .group_by(t.Label.run_id)
            .subquery()
        )
        stmt = (
            select(t.Run.run_id)
            .outerjoin(rr, rr.c.run_id == t.Run.run_id)
            .outerjoin(latest_label, latest_label.c.run_id == t.Run.run_id)
            .outerjoin(t.RunTelemetryRow, t.RunTelemetryRow.run_id == t.Run.run_id)
            .where(
                t.Run.experiment_id == campaign_id,
                t.Run.status.in_(_FINISHED),
                or_(
                    rr.c.run_id.is_(None),
                    rr.c.metrics_version != METRICS_VERSION,
                    rr.c.price_table_version.is_distinct_from(self._prices.version),
                    rr.c.status != t.Run.status,
                    rr.c.materialised_at < latest_label.c.at,
                    rr.c.materialised_at < t.RunTelemetryRow.created_at,
                    and_(t.Run.finished_at.is_not(None), rr.c.materialised_at < t.Run.finished_at),
                ),
            )
            .order_by(t.Run.schedule_index, t.Run.attempt, t.Run.run_id)
        )
        return list(s.scalars(stmt))

    @staticmethod
    def _pairs_with_stale_cells(s: Session, campaign_id: str) -> set[tuple[str, str]]:
        """Pairs where a cell's run or pending count no longer matches the queue, or
        whose rows are of another metrics version."""
        stmt = (
            select(
                t.Agent.adapter,
                t.Run.model_id,
                t.LlmModel.provider,
                t.LlmModel.provider_model,
                t.LlmModel.effort,
                t.Target.name,
                t.Run.arm,
                func.count(),
                func.count().filter(t.Run.status.in_(_PENDING)),
            )
            .join(t.Agent, t.Agent.agent_id == t.Run.agent_id)
            .join(t.LlmModel, t.LlmModel.model_id == t.Run.model_id)
            .join(t.Target, t.Target.target_id == t.Run.target_id)
            .where(t.Run.experiment_id == campaign_id)
            .group_by(
                t.Agent.adapter,
                t.Run.model_id,
                t.LlmModel.provider,
                t.LlmModel.provider_model,
                t.LlmModel.effort,
                t.Target.name,
                t.Run.arm,
            )
        )
        stored = {
            (row.tool, row.model, row.target, row.arm): (row.runs, row.pending, row.metrics_version)
            for row in s.execute(
                select(t.CELL_STATS).where(t.CELL_STATS.c.campaign_id == campaign_id)
            )
        }
        stale: set[tuple[str, str]] = set()
        for adapter, model_id, provider, snapshot, effort, target, arm, runs, pending in s.execute(
            stmt
        ):
            label = f"{provider}/{snapshot}" + (f" ({effort})" if effort else "")
            key = (adapter, label, target, getattr(arm, "value", arm))
            if stored.get(key) != (runs, pending, METRICS_VERSION):
                stale.add((adapter, model_id))
        return stale

    # ---------------------------------------------------------------- comparing

    def stored(self, campaign_id: str) -> MaterialisedState:
        """What is stored for the campaign now."""
        with session_scope(self._engine) as s:
            ids = list(s.scalars(select(t.Run.run_id).where(t.Run.experiment_id == campaign_id)))
            loader = self._loader(s)
            records = loader.stored_records(ids)
            calls = loader.stored_calls(list(records))
            cells = {
                (row.tool, row.model, row.target, row.arm): dict(row.stats)
                for row in s.execute(
                    select(t.CELL_STATS).where(t.CELL_STATS.c.campaign_id == campaign_id)
                )
            }
        return self._state(records.values(), calls, cells)

    def recompute(self, campaign_id: str) -> MaterialisedState:
        """The campaign worked out again from its evidence, nothing stored read."""
        with session_scope(self._engine) as s:
            campaign = self._loader(s).load(campaign_id, source=Source.EVIDENCE, with_calls=True)
        if campaign is None:
            raise KeyError(f"no campaign {campaign_id}")
        return self._state(
            [r for r in campaign.runs if not r.pending],
            campaign.calls,
            self._cells(campaign),
        )

    def check(self, campaign_id: str) -> list[str]:
        """Where the stored state and a full recompute disagree (empty when equal)."""
        return self.stored(campaign_id).differences(self.recompute(campaign_id))

    def _cells(self, campaign: Campaign) -> dict[CellId, dict[str, Any]]:
        return {
            (c.key.tool, c.key.model, c.key.target, c.key.arm): c.to_json()
            for c in CampaignResults(campaign, self.rule_for(campaign.info.campaign_id)).cells()
        }

    @classmethod
    def _state(
        cls,
        records: Iterable[RunRecord],
        calls: Iterable[CallRecord],
        cells: Mapping[CellId, Mapping[str, Any]],
    ) -> MaterialisedState:
        return MaterialisedState(
            runs={r.run_id: cls._plain(r.row()) for r in records},
            calls={(c.run_id, c.seq): cls._plain(c.row()) for c in calls},
            cells={k: cls._plain(v) for k, v in cells.items()},
        )

    @staticmethod
    def _plain(row: Mapping[str, Any]) -> dict[str, Any]:
        """A row as JSON would give it back (money as text), so stored rows and fresh
        ones compare value for value."""

        def money(value: Any) -> str:
            if isinstance(value, Decimal):
                return str(value)
            raise TypeError(f"{type(value).__name__} is not JSON")

        plain: dict[str, Any] = json.loads(json.dumps(row, sort_keys=True, default=money))
        return plain
