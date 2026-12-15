"""Read one campaign into :class:`Campaign`: from the stored results, or from the evidence.

Read only: :class:`CampaignLoader` runs plain ``SELECT`` statements in the session it is
given (``labctl`` gives it a ``READ ONLY`` transaction; the dashboard its own session).
A campaign is an experiment: its id is the experiment id. There are two sources:

* :attr:`Source.STORED` (the default, and what the dashboard reads live): each finished
  run's ``run_results`` row, when it was materialised under the current metrics and
  price-table versions. Any other run (pending, or finished but not yet materialised)
  is worked out from its evidence on the spot, so the campaign is always complete;
* :attr:`Source.EVIDENCE`: every run worked out again from its evidence
  (:class:`~control.results.collect.RunResultBuilder`), the full recompute the stored
  state must equal.

Pairs the campaign plan pruned never get a run, so the database cannot name them; the
caller passes them in (``pruned``) from the plan.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.orm import Session

from control.db import tables as t
from control.results.campaign import (
    AgentInfo,
    CallRecord,
    Campaign,
    CampaignInfo,
    ModelInfo,
    PrunedPair,
    RunRecord,
    TargetInfo,
)
from control.results.collect import RunResultBuilder
from control.results.fields import METRICS_VERSION
from control.results.inputs import CHUNK, RunInputsReader
from control.results.prices import PriceTable
from control.results.traces import DerivedTelemetryFiles

__all__ = ["CampaignLoader", "Source"]


class Source(StrEnum):
    STORED = "stored"
    EVIDENCE = "evidence"


class CampaignLoader:
    """Builds a :class:`Campaign` from the database (and the runs folder, if given)."""

    def __init__(
        self,
        session: Session,
        derived: DerivedTelemetryFiles | None = None,
        prices: PriceTable | None = None,
    ) -> None:
        self._session = session
        self._reader = RunInputsReader(session, derived)
        self._prices = prices or PriceTable.empty()
        self._builder = RunResultBuilder(self._prices)

    @property
    def builder(self) -> RunResultBuilder:
        return self._builder

    def load(
        self,
        campaign_id: str,
        pruned: Iterable[PrunedPair] = (),
        *,
        source: Source = Source.STORED,
        with_calls: bool = False,
        run_ids: Sequence[str] | None = None,
    ) -> Campaign | None:
        """The campaign, or ``None`` when there is no such experiment.

        ``run_ids`` narrows it to those runs (the materialiser loads one tool x model
        pair at a time); ``with_calls`` adds every run's call records.
        """
        experiment = self._session.get(t.Experiment, campaign_id)
        if experiment is None:
            return None
        ids = self._reader.campaign_runs(campaign_id) if run_ids is None else list(run_ids)
        stored: dict[str, RunRecord] = {}
        if source is Source.STORED:
            stored = self.stored_records(ids)
        records: list[RunRecord] = []
        calls: list[CallRecord] = []
        missing = [r for r in ids if r not in stored]
        for inputs in self._reader.read(missing):
            record, run_calls = self._builder.build(inputs)
            records.append(record)
            if with_calls:
                calls.extend(run_calls)
        records.extend(stored.values())
        if with_calls and stored:
            calls.extend(self.stored_calls(list(stored)))
        info = self._info(experiment, records)
        return Campaign(info, records, pruned, calls=calls)

    # ---------------------------------------------------------------- stored rows

    def stored_records(self, run_ids: Sequence[str]) -> dict[str, RunRecord]:
        """The current ``run_results`` rows of these runs (other versions left out)."""
        found: dict[str, RunRecord] = {}
        table = t.RUN_RESULTS
        for start in range(0, len(run_ids), CHUNK):
            chunk = run_ids[start : start + CHUNK]
            stmt = select(table).where(
                table.c.run_id.in_(chunk),
                table.c.metrics_version == METRICS_VERSION,
                table.c.price_table_version == self._prices.version,
            )
            for row in self._session.execute(stmt).mappings():
                found[row["run_id"]] = RunRecord.from_row(dict(row))
        return found

    def stored_calls(self, run_ids: Sequence[str]) -> list[CallRecord]:
        found: list[CallRecord] = []
        table = t.CALL_RESULTS
        for start in range(0, len(run_ids), CHUNK):
            stmt = (
                select(table)
                .where(table.c.run_id.in_(run_ids[start : start + CHUNK]))
                .order_by(table.c.run_id, table.c.seq)
            )
            found.extend(
                CallRecord.from_row(dict(row)) for row in self._session.execute(stmt).mappings()
            )
        return found

    # ---------------------------------------------------------------- the info

    def _info(self, experiment: t.Experiment, records: Sequence[RunRecord]) -> CampaignInfo:
        """The campaign's agents, models and targets, as the runs name them."""
        agent_ids = {r.agent_id for r in records}
        agents = {
            a.agent_id: AgentInfo(
                agent_id=a.agent_id,
                adapter=a.adapter,
                adapter_version=a.adapter_version,
                framework_version=a.framework_version,
                image_digests=dict(sorted(a.image_digests.items())),
                capability_sheet=a.capability_sheet,
            )
            for a in self._session.scalars(select(t.Agent).where(t.Agent.agent_id.in_(agent_ids)))
        }
        returned: dict[str, set[str]] = {}
        for r in records:
            returned.setdefault(r.model_id, set()).update((r.returned_models or "").split())
        models = {
            m.model_id: ModelInfo(
                model_id=m.model_id,
                provider=m.provider,
                provider_model=m.provider_model,
                effort=m.effort,
                returned_models=tuple(sorted(returned.get(m.model_id, ()))),
            )
            for m in self._session.scalars(
                select(t.LlmModel).where(t.LlmModel.model_id.in_({r.model_id for r in records}))
            )
        }
        targets = {
            x.target_id: TargetInfo(target_id=x.target_id, name=x.name, image_digest=x.image_digest)
            for x in self._session.scalars(
                select(t.Target).where(t.Target.target_id.in_({r.target_id for r in records}))
            )
        }
        return CampaignInfo(
            campaign_id=experiment.experiment_id,
            name=experiment.name,
            definition_sha256=experiment.definition_sha256,
            schedule_seed=experiment.schedule_seed,
            agents=tuple(agents[k] for k in sorted(agents)),
            models=tuple(models[k] for k in sorted(models)),
            targets=tuple(targets[k] for k in sorted(targets)),
        )
