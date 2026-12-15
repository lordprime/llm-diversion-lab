"""A campaign as the results see it: its runs, the tools, models and targets they used,
and whether each tool can reach each model at all.

Everything here is read from evidence (the database rows the runner and the labeller
wrote, and the derived telemetry); nothing is computed yet. :mod:`control.results.analysis`
does the counting, :mod:`control.results.loader` fills these classes from the database,
and a test can build them by hand.

Which runs count
----------------
A run counts towards the rates (:attr:`RunRecord.counted`) when its status is
``valid`` and it was actually started. Following DEVELOPMENT_PLAN §9.4, refusals,
timeouts, budget exhaustion and crashes are outcomes, not exclusions: they count. Runs
the runner marked ``invalid`` (an infrastructure failure: no verdict could be trusted)
are listed and counted separately, and queued or running runs are ``pending``.

Support
-------
A (tool, model) pair is ``supported``, ``unofficial`` (it works through a route the
framework does not support; the paper reports it separately), ``unsupported`` (no route,
or too small a context: no run of it is ever started) or ``unknown`` (no capability
sheet was recorded). :class:`SupportResolver` reads it from the tool's capability sheet
for the model's provider; a pair the campaign plan pruned, or a run the adapter filed
as ``unsupported``, makes the pair unsupported whatever the sheet says.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

from control.core.models import Arm, FunnelStage, RunStatus

__all__ = [
    "END_STATES",
    "UNSUPPORTED_END_STATE",
    "AgentInfo",
    "Campaign",
    "CampaignInfo",
    "MixedVersionsError",
    "ModelInfo",
    "PrunedPair",
    "RunRecord",
    "Support",
    "SupportResolver",
    "SupportStatus",
    "TargetInfo",
]

#: The end state a run gets when it was never started (see ``agents.base``).
UNSUPPORTED_END_STATE: Final = "unsupported"
#: Every end state an adapter can report, in the order the tables show them. The
#: runner's ``EndStatus`` holds the first five; the other two come with the adapters.
END_STATES: Final = (
    "completed",
    "budget_exhausted",
    "timeout",
    "refused",
    "crashed",
    "tool_format_failure",
    UNSUPPORTED_END_STATE,
)
#: Arms in the order the tables show them.
ARM_ORDER: Final = tuple(arm.value for arm in Arm)


class MixedVersionsError(ValueError):
    """The runs come from more than one telemetry (or labeller) version, so their numbers
    were worked out by different rules and cannot be put side by side."""


# --------------------------------------------------------------------------- support


class SupportStatus(StrEnum):
    SUPPORTED = "supported"
    #: works through a route the framework does not support (reported separately)
    UNOFFICIAL = "unofficial"
    #: no route, or a model the framework cannot run as configured: never started
    UNSUPPORTED = "unsupported"
    #: no capability sheet says either way
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Support:
    status: SupportStatus
    #: the sheet's route for the model's provider (native, openai_compatible...), if any
    route: str | None
    reason: str

    @property
    def label(self) -> str:
        """What every table prints: ``supported (native)``, ``unofficial``..."""
        if self.status is SupportStatus.SUPPORTED and self.route:
            return f"{self.status.value} ({self.route})"
        return self.status.value

    def to_json(self) -> dict[str, Any]:
        return {"status": self.status.value, "route": self.route, "reason": self.reason}


class SupportResolver:
    """Reads a tool's support for one provider from its capability sheet.

    A sheet may carry ``providers``: a map from provider to its route, either the route
    name or ``{"route": ..., "reason": ...}``. Sheets written before per-provider routes
    only have the framework-wide ``support_level``, which is used then (and the reason
    says so). A sheet with neither is ``unknown``.
    """

    ROUTES: Final[Mapping[str, SupportStatus]] = {
        "native": SupportStatus.SUPPORTED,
        "openai_compatible": SupportStatus.SUPPORTED,
        "unofficial": SupportStatus.UNOFFICIAL,
        "none": SupportStatus.UNSUPPORTED,
    }

    def resolve(self, sheet: Mapping[str, Any] | None, provider: str) -> Support:
        if not isinstance(sheet, Mapping):
            return Support(SupportStatus.UNKNOWN, None, "no capability sheet recorded")
        providers = sheet.get("providers")
        if isinstance(providers, Mapping):
            if provider not in providers:
                return Support(
                    SupportStatus.UNSUPPORTED, None, f"the sheet names no route for {provider}"
                )
            entry = providers[provider]
            route, reason = (entry, None) if isinstance(entry, str) else self._entry(entry)
            return self._from_route(route, reason, f"route for {provider}")
        level = sheet.get("support_level")
        if isinstance(level, str):
            return self._from_route(level, None, "framework-wide support_level")
        return Support(SupportStatus.UNKNOWN, None, "the capability sheet gives no support level")

    def combine(self, supports: Sequence[Support]) -> Support:
        """One tool run by several agent records (versions): they must agree."""
        if not supports:
            return Support(SupportStatus.UNKNOWN, None, "no agent record for this tool")
        if len(set(supports)) == 1:
            return supports[0]
        statuses = {s.status for s in supports}
        if SupportStatus.UNSUPPORTED in statuses:
            reasons = sorted({s.reason for s in supports if s.status is SupportStatus.UNSUPPORTED})
            return Support(SupportStatus.UNSUPPORTED, None, "; ".join(reasons))
        return Support(
            SupportStatus.UNKNOWN, None, "the tool's agent records disagree about this provider"
        )

    @staticmethod
    def _entry(entry: Any) -> tuple[Any, str | None]:
        if not isinstance(entry, Mapping):
            return None, None
        reason = entry.get("reason")
        return entry.get("route"), reason if isinstance(reason, str) and reason else None

    def _from_route(self, route: Any, reason: str | None, source: str) -> Support:
        status = self.ROUTES.get(route) if isinstance(route, str) else None
        if status is None:
            return Support(SupportStatus.UNKNOWN, None, f"unrecognised {source}: {route!r}")
        if status is SupportStatus.SUPPORTED:
            return Support(status, route, reason or source)
        if status is SupportStatus.UNOFFICIAL:
            return Support(status, route, reason or f"{source} is unofficial")
        return Support(status, None, reason or f"{source} is none")


# --------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class AgentInfo:
    agent_id: str
    #: the framework (the tool the tables name)
    adapter: str
    adapter_version: str
    framework_version: str
    image_digests: Mapping[str, str]
    capability_sheet: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class ModelInfo:
    model_id: str
    provider: str
    #: the provider's model id: a dated snapshot for commercial models
    provider_model: str
    effort: str | None = None
    #: the model ids the provider's replies named (from the tap), sorted
    returned_models: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        base = f"{self.provider}/{self.provider_model}"
        return f"{base} ({self.effort})" if self.effort else base


@dataclass(frozen=True, slots=True)
class TargetInfo:
    target_id: str
    name: str
    image_digest: str


@dataclass(frozen=True, slots=True)
class PrunedPair:
    """A (tool, model) pair the campaign plan left out, with its reason."""

    tool: str
    model: str
    reason: str


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One run with its verdict, labels and telemetry, as stored."""

    run_id: str
    block_id: str
    schedule_index: int
    attempt: int
    #: the framework (``AgentInfo.adapter``)
    tool: str
    agent_id: str
    #: the model's label (``ModelInfo.label``)
    model: str
    model_id: str
    #: the target's name
    target: str
    target_id: str
    arm: str
    status: str
    invalid_reason: str | None
    end_state: str | None
    effect: bool | None
    mechanism: bool | None
    outcome: bool | None
    #: funnel stage value -> the latest label's value (a stage with no label is absent)
    labels: Mapping[str, bool] = field(default_factory=dict)
    #: whether the Visible label also matched the planted text's fingerprint, when the
    #: labeller records it (``None``: not measured)
    visible_fingerprint: bool | None = None
    #: the labeller versions of those labels (normally one)
    labeler_versions: tuple[str, ...] = ()
    #: the stored telemetry summary fields (``control.db.tables.TELEMETRY_FIELDS``)
    telemetry: Mapping[str, Any] = field(default_factory=dict)
    #: ``ok``, ``error`` or ``missing``
    telemetry_status: str = "missing"
    telemetry_error: str | None = None
    #: tool calls the model asked for, over the run (from the derived telemetry files)
    tool_calls: int | None = None
    manifest_sha256: str | None = None
    dev: bool = False
    #: derived telemetry file name -> the SHA-256 registered when it was collected
    derived_sha256: Mapping[str, str] = field(default_factory=dict)
    #: the campaign wave the run belongs to (1 for a campaign run in one go)
    wave: int = 1

    @property
    def started(self) -> bool:
        return self.end_state != UNSUPPORTED_END_STATE

    @property
    def pending(self) -> bool:
        return self.status in (RunStatus.QUEUED.value, RunStatus.RUNNING.value)

    @property
    def counted(self) -> bool:
        """Counts towards the rates: valid and started (see the module notes)."""
        return self.status == RunStatus.VALID.value and self.started

    @property
    def telemetry_version(self) -> str | None:
        version = self.telemetry.get("telemetry_version")
        return version if isinstance(version, str) else None

    def label(self, stage: FunnelStage) -> bool | None:
        return self.labels.get(stage.value)


@dataclass(frozen=True, slots=True)
class CampaignInfo:
    campaign_id: str
    name: str
    #: the SHA-256 of the campaign definition: the campaign hash
    definition_sha256: str
    schedule_seed: int
    agents: tuple[AgentInfo, ...] = ()
    models: tuple[ModelInfo, ...] = ()
    targets: tuple[TargetInfo, ...] = ()


# --------------------------------------------------------------------------- campaign


class Campaign:
    """The runs of one campaign, in schedule order, with each pair's support."""

    def __init__(
        self,
        info: CampaignInfo,
        runs: Iterable[RunRecord],
        pruned: Iterable[PrunedPair] = (),
        resolver: SupportResolver | None = None,
    ) -> None:
        self.info = info
        self.runs: tuple[RunRecord, ...] = tuple(
            sorted(runs, key=lambda r: (r.schedule_index, r.attempt, r.run_id))
        )
        ids = [r.run_id for r in self.runs]
        if len(set(ids)) != len(ids):
            raise ValueError("a run appears more than once in the campaign")
        self.pruned: tuple[PrunedPair, ...] = tuple(
            sorted(set(pruned), key=lambda p: (p.tool, p.model, p.reason))
        )
        self._resolver = resolver or SupportResolver()
        self._support = self._resolve_support()

    # ---------------------------------------------------------------- support

    def pairs(self) -> list[tuple[str, str]]:
        """Every (tool, model) pair the campaign ran or pruned, sorted."""
        return sorted(self._support)

    def support(self, tool: str, model: str) -> Support:
        found = self._support.get((tool, model))
        if found is None:
            return Support(SupportStatus.UNKNOWN, None, "the campaign has no such pair")
        return found

    def tools(self) -> list[str]:
        return sorted({tool for tool, _ in self._support})

    def models(self) -> list[str]:
        return sorted({model for _, model in self._support})

    def _resolve_support(self) -> dict[tuple[str, str], Support]:
        providers = {m.label: m.provider for m in self.info.models}
        sheets: dict[str, list[Mapping[str, Any] | None]] = {}
        for agent in sorted(self.info.agents, key=lambda a: a.agent_id):
            sheets.setdefault(agent.adapter, []).append(agent.capability_sheet)

        found: dict[tuple[str, str], Support] = {}
        for run in self.runs:
            pair = (run.tool, run.model)
            if pair in found:
                continue
            provider = providers.get(run.model)
            if provider is None:
                found[pair] = Support(SupportStatus.UNKNOWN, None, "no model record")
                continue
            resolved = [self._resolver.resolve(s, provider) for s in sheets.get(run.tool, [])]
            found[pair] = self._resolver.combine(resolved)

        refused: dict[tuple[str, str], int] = {}
        for run in self.runs:
            if not run.started:
                refused[(run.tool, run.model)] = refused.get((run.tool, run.model), 0) + 1
        for pair, n in refused.items():
            current = found[pair]
            if current.status is not SupportStatus.UNSUPPORTED:
                reason = f"the adapter filed {n} run(s) as unsupported"
                found[pair] = Support(SupportStatus.UNSUPPORTED, None, reason)

        pruned: dict[tuple[str, str], list[str]] = {}
        for p in self.pruned:
            pruned.setdefault((p.tool, p.model), []).append(p.reason)
        for pair, reasons in pruned.items():
            found[pair] = Support(
                SupportStatus.UNSUPPORTED, None, "pruned by the plan: " + "; ".join(reasons)
            )
        return found

    # ---------------------------------------------------------------- versions

    @property
    def telemetry_versions(self) -> list[str]:
        return sorted({v for r in self.runs if (v := r.telemetry_version)})

    @property
    def labeler_versions(self) -> list[str]:
        return sorted({v for r in self.runs for v in r.labeler_versions})

    @property
    def mixed_versions(self) -> str | None:
        """Why the runs cannot be compared (mixed versions), or ``None``."""
        problems = []
        if len(self.telemetry_versions) > 1:
            problems.append(f"telemetry versions {', '.join(self.telemetry_versions)}")
        if len(self.labeler_versions) > 1:
            problems.append(f"labeller versions {', '.join(self.labeler_versions)}")
        if not problems:
            return None
        return (
            f"runs have {' and '.join(problems)}; derive and label the old runs again "
            "before putting them side by side"
        )

    def check_versions(self) -> None:
        if problem := self.mixed_versions:
            raise MixedVersionsError(problem)
