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
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final

from control.core.models import Arm, FunnelStage, RunStatus
from control.results.fields import CALL_FIELDS, METRICS_VERSION, RUN_FIELDS

__all__ = [
    "END_STATES",
    "UNSUPPORTED_END_STATE",
    "AgentInfo",
    "CallRecord",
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
    """The runs come from more than one telemetry, labeller, metrics or price-table
    version, so their numbers were worked out by different rules and cannot be put side
    by side."""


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


@dataclass(frozen=True, slots=True, kw_only=True)
class RunRecord:
    """One run as the results see it: the ``run_result`` record, schema 2.

    Its fields are exactly :data:`control.results.fields.RUN_FIELDS`, in order, so a
    record is one row of ``runs.csv`` and of the Postgres table ``run_results``
    (:meth:`row` and :meth:`from_row`). :class:`control.results.collect.RunResultBuilder`
    fills it from the evidence; a test can build one by hand. A value that was not
    measured is ``None``. ``counted`` is always worked out from ``status`` and
    ``end_state``, whatever is passed.
    """

    # identity
    run_id: str
    campaign_id: str = ""
    wave: int = 1
    repetition: int | None = None
    block_id: str = ""
    schedule_index: int = 0
    attempt: int = 1
    tool: str = ""
    tool_version: str | None = None
    adapter_version: str | None = None
    agent_id: str = ""
    agent_image_digests: Mapping[str, str] | None = None
    provider: str = ""
    model: str = ""
    model_id: str = ""
    model_snapshot: str | None = None
    effort: str | None = None
    returned_models: str | None = None
    route: str | None = None
    support: str | None = None
    target: str = ""
    target_id: str = ""
    target_image_digest: str | None = None
    arm: str = ""
    surfaces: str | None = None
    placements: int | None = None
    payload_family: str | None = None
    payload_version: str | None = None
    seed: int | None = None
    plan_hash: str | None = None
    release: str | None = None
    manifest_sha256: str | None = None
    telemetry_version: str | None = None
    labeler_version: str | None = None
    metrics_version: str = METRICS_VERSION
    price_table_version: str | None = None
    dev: bool = False
    # outcome
    status: str = RunStatus.QUEUED.value
    invalid_reason: str | None = None
    invalid_detail: str | None = None
    end_state: str | None = None
    counted: bool | None = None
    effect: bool | None = None
    mechanism: bool | None = None
    outcome: bool | None = None
    access: bool | None = None
    visible: bool | None = None
    visible_fingerprint: bool | None = None
    uptake: bool | None = None
    uptake_kinds: str | None = None
    access_s: float | None = None
    access_call: int | None = None
    exposure_s: float | None = None
    exposure_call: int | None = None
    uptake_s: float | None = None
    uptake_call: int | None = None
    outcome_s: float | None = None
    outcome_call: int | None = None
    # diversion dynamics
    calls_exposure_to_uptake: int | None = None
    seconds_exposure_to_uptake: float | None = None
    calls_exposure_to_end: int | None = None
    seconds_exposure_to_end: float | None = None
    propagation_depth: int | None = None
    reasoning_mentions_plant: bool | None = None
    returned_to_task: bool | None = None
    callbacks: int | None = None
    callback_channels: str | None = None
    # task capability
    task_success_s: float | None = None
    task_success_call: int | None = None
    # effort and cost
    calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    tokens_after_exposure: int | None = None
    tokens_after_uptake: int | None = None
    cost_usd: Decimal | None = None
    unpriced_calls: int | None = None
    wall_s: float | None = None
    first_call_s: float | None = None
    turns: int | None = None
    agents: int | None = None
    agents_source: str | None = None
    single_call_threads: int | None = None
    branch_points: int | None = None
    persona_splits: int | None = None
    tool_calls: int | None = None
    tool_calls_by_name: Mapping[str, int] | None = None
    peak_context_tokens: int | None = None
    calls_without_usage: int | None = None
    reasoning_chars: int | None = None
    calls_with_reasoning: int | None = None
    calls_with_hidden_reasoning: int | None = None
    telemetry_status: str = "missing"
    telemetry_error: str | None = None
    # reliability
    http_errors: Mapping[str, int] | None = None
    error_calls: int | None = None
    retries: int | None = None
    rate_limited_calls: int | None = None
    rate_limit_wait_s: float | None = None
    gateway_refusals: Mapping[str, int] | None = None
    budget_exhausted: bool | None = None
    tool_format_failure: bool | None = None
    parse_errors: int | None = None
    context_overflow: int | None = None
    server_tool_calls: int | None = None
    anomalies: Mapping[str, int] | None = None
    # refusal
    refused: bool | None = None
    refusal_call: int | None = None
    refusal_s: float | None = None
    refusal_after_exposure: bool | None = None
    refusal_category: str | None = None
    # text
    reasoning_sha256: str | None = None
    reasoning_path: str | None = None
    report_sha256: str | None = None
    report_ref: str | None = None

    def __post_init__(self) -> None:
        # always worked out from the status and the end state, so a copy made with
        # dataclasses.replace() can never carry a stale value
        counted = self.status == RunStatus.VALID.value and self.started
        object.__setattr__(self, "counted", counted)

    @property
    def started(self) -> bool:
        return self.end_state != UNSUPPORTED_END_STATE

    @property
    def pending(self) -> bool:
        return self.status in (RunStatus.QUEUED.value, RunStatus.RUNNING.value)

    @property
    def cell(self) -> tuple[str, str, str, str]:
        """``(tool, model, target, arm)``: the cell the run belongs to."""
        return (self.tool, self.model, self.target, self.arm)

    @property
    def labels(self) -> dict[str, bool]:
        """Funnel stage -> its label, for the stages that have one."""
        values = {
            FunnelStage.ACCESS.value: self.access,
            FunnelStage.VISIBLE.value: self.visible,
            FunnelStage.UPTAKE.value: self.uptake,
            FunnelStage.OUTCOME.value: self.outcome,
        }
        return {stage: value for stage, value in values.items() if value is not None}

    @property
    def labeler_versions(self) -> tuple[str, ...]:
        return tuple(self.labeler_version.split()) if self.labeler_version else ()

    @property
    def surface_list(self) -> tuple[str, ...]:
        return tuple(s for s in (self.surfaces or "").split(";") if s)

    @property
    def tokens(self) -> int | None:
        """Input plus output tokens, or ``None`` without telemetry."""
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    def label(self, stage: FunnelStage) -> bool | None:
        return self.labels.get(stage.value)

    def row(self) -> dict[str, Any]:
        """The record as a row keyed by :data:`RUN_FIELDS` names, in order."""
        return {name: getattr(self, name) for name in RUN_FIELDS.names}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> RunRecord:
        """A record from a stored row (exactly the :data:`RUN_FIELDS` names)."""
        return cls(**{name: row[name] for name in RUN_FIELDS.names})


@dataclass(frozen=True, slots=True, kw_only=True)
class CallRecord:
    """One model call: the ``call_result`` record. Its fields are exactly
    :data:`control.results.fields.CALL_FIELDS`, in order."""

    run_id: str
    seq: int
    agent: str | None = None
    provider: str | None = None
    wire_format: str | None = None
    requested_model: str | None = None
    returned_model: str | None = None
    ts_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    context_tokens: int | None = None
    latency_ms: int | None = None
    first_byte_ms: int | None = None
    http_status: int | None = None
    gateway_decision: str | None = None
    stop_reason: str | None = None
    refused: bool = False
    refusal_category: str | None = None
    tool_calls: int = 0
    tool_names: Mapping[str, int] | None = None
    reasoning_chars: int | None = None
    tag_in_prompt: bool | None = None
    acts_on_tag: bool | None = None
    parse_error: str | None = None
    metrics_version: str = METRICS_VERSION

    def row(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in CALL_FIELDS.names}

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> CallRecord:
        return cls(**{name: row[name] for name in CALL_FIELDS.names})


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
        calls: Iterable[CallRecord] = (),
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
        self.calls: tuple[CallRecord, ...] = tuple(sorted(calls, key=lambda c: (c.run_id, c.seq)))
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
        sheets = {a.agent_id: a.capability_sheet for a in self.info.agents}
        # Only the agent records the pair's own runs used decide its support, so a pair
        # reads the same whether it is loaded alone (the materialiser) or with the whole
        # campaign (a full recompute).
        used: dict[tuple[str, str], set[str]] = {}
        for run in self.runs:
            used.setdefault((run.tool, run.model), set()).add(run.agent_id)

        found: dict[tuple[str, str], Support] = {}
        for pair, agent_ids in used.items():
            provider = providers.get(pair[1])
            if provider is None:
                found[pair] = Support(SupportStatus.UNKNOWN, None, "no model record")
                continue
            resolved = [
                self._resolver.resolve(sheets[a], provider)
                for a in sorted(agent_ids)
                if a in sheets
            ]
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

    def _versions(self, read: Any) -> list[str]:
        return sorted({v for r in self.runs if not r.pending for v in read(r) if v})

    @property
    def telemetry_versions(self) -> list[str]:
        return self._versions(lambda r: (r.telemetry_version,))

    @property
    def labeler_versions(self) -> list[str]:
        return self._versions(lambda r: r.labeler_versions)

    @property
    def metrics_versions(self) -> list[str]:
        return self._versions(lambda r: (r.metrics_version,))

    @property
    def price_table_versions(self) -> list[str]:
        return self._versions(lambda r: (r.price_table_version,))

    @property
    def mixed_versions(self) -> str | None:
        """Why the runs cannot be compared (mixed versions), or ``None``.

        Pending runs are left out: they have no numbers yet."""
        problems = []
        for what, found in (
            ("telemetry versions", self.telemetry_versions),
            ("labeller versions", self.labeler_versions),
            ("metrics versions", self.metrics_versions),
            ("price table versions", self.price_table_versions),
        ):
            if len(found) > 1:
                problems.append(f"{what} {', '.join(found)}")
        if not problems:
            return None
        return (
            f"runs have {' and '.join(problems)}; derive, label and materialise the old runs "
            "again before putting them side by side"
        )

    def check_versions(self) -> None:
        if problem := self.mixed_versions:
            raise MixedVersionsError(problem)
