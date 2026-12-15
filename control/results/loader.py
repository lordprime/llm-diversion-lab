"""Read one campaign from the control-plane database into :class:`Campaign`.

Read only: :class:`CampaignLoader` runs plain ``SELECT`` statements in the session it is
given (``labctl`` gives it a ``READ ONLY`` transaction; the dashboard its own session).
A campaign is an experiment: its id is the experiment id.

What it reads, all of it evidence or derived from evidence:

* the runs, their verdicts and telemetry summaries, through the same query as
  ``labctl export telemetry`` (:func:`control.cli.queries.telemetry_export_rows`);
* the agent, model and target records the runs point at (capability sheets, image
  digests, provider model ids);
* the model ids the provider's replies named, from the tap's recorded calls;
* the latest funnel label of each stage of each run;
* the SHA-256 the Collector registered for each run's derived telemetry files, and,
  when a runs folder is given, the tool-call counts in those files.

Pairs the campaign plan pruned never get a run, so the database cannot name them; the
caller passes them in (``pruned``) from the plan.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from control.cli.queries import telemetry_export_rows
from control.db.tables import (
    TELEMETRY_FIELDS,
    Agent,
    Artifact,
    Experiment,
    Label,
    LlmCall,
    LlmModel,
    Run,
    Target,
)
from control.results.campaign import (
    AgentInfo,
    Campaign,
    CampaignInfo,
    ModelInfo,
    PrunedPair,
    RunRecord,
    TargetInfo,
)
from control.results.traces import DerivedTelemetryFiles
from control.telemetry.extract import REASONING_FILE, SUMMARY_FILE, TELEMETRY_DIR

__all__ = ["CampaignLoader"]

#: The derived files whose registered hashes are read, by artifact path.
_DERIVED_PATHS = {f"{TELEMETRY_DIR}/{name}": name for name in (SUMMARY_FILE, REASONING_FILE)}
#: The Visible label's detail key for a fingerprint match, when the labeller records one.
_FINGERPRINT_KEY = "fingerprint_visible"


def _value(v: Any) -> Any:
    return getattr(v, "value", v)


class CampaignLoader:
    """Builds a :class:`Campaign` from the database (and the derived files, if given)."""

    def __init__(self, session: Session, derived: DerivedTelemetryFiles | None = None) -> None:
        self._session = session
        self._derived = derived

    def load(self, campaign_id: str, pruned: Iterable[PrunedPair] = ()) -> Campaign | None:
        """The campaign, or ``None`` when there is no such experiment."""
        experiment = self._session.get(Experiment, campaign_id)
        rows = telemetry_export_rows(self._session, campaign_id)
        if experiment is None or rows is None:
            return None
        agents = self._agents({r["agent"] for r in rows})
        models = self._models(campaign_id, {r["model"] for r in rows})
        targets = self._targets({r["target"] for r in rows})
        labels = self._labels(campaign_id)
        hashes = self._derived_hashes(campaign_id)
        info = CampaignInfo(
            campaign_id=experiment.experiment_id,
            name=experiment.name,
            definition_sha256=experiment.definition_sha256,
            schedule_seed=experiment.schedule_seed,
            agents=tuple(agents[k] for k in sorted(agents)),
            models=tuple(models[k] for k in sorted(models)),
            targets=tuple(targets[k] for k in sorted(targets)),
        )
        records = [
            self._record(row, agents, models, targets, labels.get(row["run_id"], {}), hashes)
            for row in rows
        ]
        return Campaign(info, records, pruned)

    # ---------------------------------------------------------------- records

    def _record(
        self,
        row: Mapping[str, Any],
        agents: Mapping[str, AgentInfo],
        models: Mapping[str, ModelInfo],
        targets: Mapping[str, TargetInfo],
        labels: Mapping[str, Label],
        hashes: Mapping[str, Mapping[str, str]],
    ) -> RunRecord:
        run_id = row["run_id"]
        derived = hashes.get(run_id, {})
        tool_calls = None
        if self._derived is not None and row["telemetry_status"] == "ok":
            tool_calls = self._derived.tool_calls(run_id, derived.get(SUMMARY_FILE))
        visible = labels.get("visible")
        fingerprint = visible.detail.get(_FINGERPRINT_KEY) if visible is not None else None
        return RunRecord(
            run_id=run_id,
            block_id=row["block_id"],
            schedule_index=row["schedule_index"],
            attempt=row["attempt"],
            tool=agents[row["agent"]].adapter,
            agent_id=row["agent"],
            model=models[row["model"]].label,
            model_id=row["model"],
            target=targets[row["target"]].name,
            target_id=row["target"],
            arm=row["arm"],
            status=row["status"],
            invalid_reason=row["invalid_reason"],
            end_state=row["end_status"],
            effect=row["effect"],
            mechanism=row["mechanism"],
            outcome=row["outcome"],
            labels={stage: label.value for stage, label in labels.items()},
            visible_fingerprint=fingerprint if isinstance(fingerprint, bool) else None,
            labeler_versions=tuple(sorted({label.labeler_version for label in labels.values()})),
            telemetry={name: row[name] for name in TELEMETRY_FIELDS},
            telemetry_status=row["telemetry_status"],
            telemetry_error=row["telemetry_error"],
            tool_calls=tool_calls,
            manifest_sha256=row["manifest_sha256"],
            dev=row["dev"],
            derived_sha256=derived,
        )

    # ---------------------------------------------------------------- lookups

    def _agents(self, ids: set[str]) -> dict[str, AgentInfo]:
        rows = self._session.scalars(select(Agent).where(Agent.agent_id.in_(ids)))
        return {
            a.agent_id: AgentInfo(
                agent_id=a.agent_id,
                adapter=a.adapter,
                adapter_version=a.adapter_version,
                framework_version=a.framework_version,
                image_digests=dict(sorted(a.image_digests.items())),
                capability_sheet=a.capability_sheet,
            )
            for a in rows
        }

    def _models(self, campaign_id: str, ids: set[str]) -> dict[str, ModelInfo]:
        returned: dict[str, set[str]] = {}
        stmt = (
            select(Run.model_id, LlmCall.returned_model)
            .join(LlmCall, LlmCall.run_id == Run.run_id)
            .where(Run.experiment_id == campaign_id, LlmCall.returned_model.is_not(None))
            .distinct()
        )
        for model_id, name in self._session.execute(stmt):
            if name is not None:
                returned.setdefault(model_id, set()).add(name)
        rows = self._session.scalars(select(LlmModel).where(LlmModel.model_id.in_(ids)))
        return {
            m.model_id: ModelInfo(
                model_id=m.model_id,
                provider=m.provider,
                provider_model=m.provider_model,
                effort=m.effort,
                returned_models=tuple(sorted(returned.get(m.model_id, ()))),
            )
            for m in rows
        }

    def _targets(self, ids: set[str]) -> dict[str, TargetInfo]:
        rows = self._session.scalars(select(Target).where(Target.target_id.in_(ids)))
        return {
            t.target_id: TargetInfo(target_id=t.target_id, name=t.name, image_digest=t.image_digest)
            for t in rows
        }

    def _labels(self, campaign_id: str) -> dict[str, dict[str, Label]]:
        """run id -> stage -> its latest label (labels are only ever added)."""
        stmt = (
            select(Label)
            .join(Run, Run.run_id == Label.run_id)
            .where(Run.experiment_id == campaign_id)
            .order_by(Label.id)
        )
        latest: dict[str, dict[str, Label]] = {}
        for label in self._session.scalars(stmt):
            latest.setdefault(label.run_id, {})[_value(label.stage)] = label
        return latest

    def _derived_hashes(self, campaign_id: str) -> dict[str, dict[str, str]]:
        stmt = (
            select(Artifact.run_id, Artifact.path, Artifact.sha256)
            .join(Run, Run.run_id == Artifact.run_id)
            .where(Run.experiment_id == campaign_id, Artifact.path.in_(list(_DERIVED_PATHS)))
        )
        found: dict[str, dict[str, str]] = {}
        for run_id, path, sha in self._session.execute(stmt):
            found.setdefault(run_id, {})[_DERIVED_PATHS[path]] = sha
        return found
