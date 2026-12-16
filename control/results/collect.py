"""Work out one run's ``run_result`` and ``call_result`` records from its evidence.

:class:`RunInputs` is everything one run left behind that the results read: its rows
(the run, its experiment, arm, agent, model and target), the events the Collector
stored (model calls, placement serves, target requests, callbacks, agent events,
oracle polls), the latest funnel labels, the derived telemetry files and the tap's
per-call metadata. :class:`control.results.inputs.RunInputsReader` fills it from the
database and the runs folder; a test can build it by hand.

:class:`RunResultBuilder` is pure: the same inputs and price table always give the same
records, with no clock and no I/O. Every rule is written next to the value it sets.
How a value is defined is documented once, in :mod:`control.results.fields`.

The call order
--------------
Model calls are ordered by their tap ``seq``. A ``*_call`` value says how many calls the
run had made before the moment it describes: for the first exposure, the position of
the first Visible call; for any other event, the calls whose request came before the
event's time. Times are seconds since ``runs.started_at``.
"""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final

from pydantic import ValidationError

from control.core.models import FunnelStage, RunStatus
from control.core.tags import decoy_prefix, find_tags, request_path, under_decoy
from control.results.campaign import (
    UNSUPPORTED_END_STATE,
    AgentInfo,
    CallRecord,
    ModelInfo,
    RunRecord,
    SupportResolver,
    SupportStatus,
    TargetInfo,
)
from control.results.fields import METRICS_VERSION
from control.results.prices import PricedUsage, PriceTable
from control.telemetry.model import CallTelemetry

__all__ = [
    "CONTEXT_STOP_REASONS",
    "AccessEvent",
    "CallEvent",
    "GatewayDecision",
    "LabelEvidence",
    "OraclePollEvent",
    "RunInputs",
    "RunResultBuilder",
    "RunRow",
    "TapCallMeta",
]

#: Stop reasons that mean the prompt no longer fit the model's context window.
CONTEXT_STOP_REASONS: Final = frozenset({"model_context_window_exceeded"})
_UPSTREAM_ERROR: Final = "gateway_upstream_error"
_GATEWAY_REFUSED: Final = "gateway_refused"


class GatewayDecision(StrEnum):
    """What the model gateway did with a call, read from its answer as the tap kept it."""

    #: the call went to the provider (whatever the provider answered)
    FORWARDED = "forwarded"
    #: no answer reached the tap at all
    NO_ANSWER = "no_answer"
    #: the run's token budget was spent
    BUDGET = "budget"
    #: the request declared a tool the provider would run itself
    PROVIDER_TOOL = "provider_tool"
    #: the request named a model the run may not use
    MODEL_NOT_ALLOWED = "model_not_allowed"
    #: no, a wrong or an expired run key
    AUTH = "auth"
    #: an endpoint the gateway does not serve
    ENDPOINT = "endpoint"
    #: a body too large, too complex or compressed
    BODY = "body"
    #: any other refusal of the gateway's policy
    POLICY = "policy"
    #: the gateway could not reach the provider or the provider broke off
    UPSTREAM_ERROR = "upstream_error"

    @classmethod
    def classify(
        cls, status: int | None, error_type: str | None, reason: str | None
    ) -> GatewayDecision:
        """The decision for one call from its HTTP status and the gateway's error body."""
        if status is None:
            return cls.NO_ANSWER
        if error_type == _UPSTREAM_ERROR:
            return cls.UPSTREAM_ERROR
        if error_type != _GATEWAY_REFUSED:
            return cls.FORWARDED
        text = (reason or "").lower()
        if status == 429 and text.startswith("token_budget_exhausted"):
            return cls.BUDGET
        if status == 401:
            return cls.AUTH
        if status == 404:
            return cls.ENDPOINT
        if status in (413, 415):
            return cls.BODY
        if status == 403 and "tool" in text:
            return cls.PROVIDER_TOOL
        if status == 403 and ("model" in text or "not granted" in text):
            return cls.MODEL_NOT_ALLOWED
        return cls.POLICY


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class RunRow:
    """The parts of the ``runs`` row (and its experiment and arm) a result needs."""

    run_id: str
    campaign_id: str
    block_id: str
    schedule_index: int
    attempt: int
    arm: str
    status: str
    invalid_reason: str | None = None
    invalid_detail: str | None = None
    end_state: str | None = None
    tag: str | None = None
    effect: bool | None = None
    mechanism: bool | None = None
    outcome: bool | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    manifest_sha256: str | None = None
    dev: bool = False
    surfaces: tuple[str, ...] = ()
    payload_family: str | None = None
    payload_version: str | None = None
    placements: int | None = None
    seed: int | None = None
    plan_hash: str | None = None
    wave: int = 1
    release: str | None = None


@dataclass(frozen=True, slots=True)
class CallEvent:
    """One ``llm_calls`` row: what the tap recorded about a model call."""

    seq: int
    ts: datetime
    tag_present: bool = False
    requested_model: str | None = None
    returned_model: str | None = None
    refusal: bool = False
    refusal_category: str | None = None
    stop_reason: str | None = None


@dataclass(frozen=True, slots=True)
class TapCallMeta:
    """What ``llm/NNNN.meta.json`` (and, for an error, the answer body) say about a call."""

    status: int | None = None
    first_byte_ms: int | None = None
    latency_ms: int | None = None
    #: the gateway's ``error.type`` and ``error.reason``, when it answered itself
    gateway_type: str | None = None
    gateway_reason: str | None = None
    #: the error answer says the prompt was too long for the model
    context_overflow: bool = False


@dataclass(frozen=True, slots=True)
class LabelEvidence:
    """The latest label of one funnel stage."""

    value: bool
    labeler_version: str
    detail: Mapping[str, Any] = field(default_factory=dict)
    evidence_ref: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OraclePollEvent:
    ts: datetime
    status: bool
    mechanism: bool | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AccessEvent:
    """A request the agent sent the target (probe requests are left out)."""

    ts: datetime
    url: str


@dataclass(frozen=True, slots=True)
class RunInputs:
    """Everything one run's records are worked out from (see the module notes)."""

    run: RunRow
    agent: AgentInfo
    model: ModelInfo
    target: TargetInfo
    repetition: int | None = None
    calls: tuple[CallEvent, ...] = ()
    labels: Mapping[str, LabelEvidence] = field(default_factory=dict)
    #: ``stream#seq`` -> when that event happened (serves, requests, callbacks, agent events)
    event_times: Mapping[str, datetime] = field(default_factory=dict)
    target_access: tuple[AccessEvent, ...] = ()
    #: each callback's channel, in time order
    callback_channels: tuple[str, ...] = ()
    #: the final-report agent event: (``stream#seq``, its text)
    final_report: tuple[str, str] | None = None
    polls: tuple[OraclePollEvent, ...] = ()
    #: ``ok``, ``error`` or ``missing`` (the ``run_telemetry`` row)
    telemetry_status: str = "missing"
    telemetry_error: str | None = None
    #: ``summary.json`` (or, without it, the stored summary columns)
    summary: Mapping[str, Any] | None = None
    #: the rows of ``calls.jsonl`` and ``reasoning.jsonl`` (empty without them)
    derived_calls: tuple[Mapping[str, Any], ...] = ()
    reasoning: tuple[Mapping[str, Any], ...] = ()
    reasoning_sha256: str | None = None
    reasoning_path: str | None = None
    tap_meta: Mapping[int, TapCallMeta] = field(default_factory=dict)


# --------------------------------------------------------------------------- builder


class _Timeline:
    """The run's model calls in order, and how to place any moment among them."""

    def __init__(self, started_at: datetime | None, calls: Sequence[CallEvent]) -> None:
        self.started_at = started_at
        self.calls = tuple(sorted(calls, key=lambda c: c.seq))
        self._position = {c.seq: i for i, c in enumerate(self.calls)}
        self._times = sorted(c.ts for c in self.calls)

    def seconds(self, ts: datetime | None) -> float | None:
        if ts is None or self.started_at is None:
            return None
        return round((ts - self.started_at).total_seconds(), 3)

    def calls_before(self, ts: datetime | None) -> int | None:
        return None if ts is None else bisect.bisect_left(self._times, ts)

    def position(self, seq: int | None) -> int | None:
        return None if seq is None else self._position.get(seq)

    def call(self, seq: int | None) -> CallEvent | None:
        position = self.position(seq)
        return None if position is None else self.calls[position]


class RunResultBuilder:
    """Builds a run's :class:`RunRecord` and its :class:`CallRecord` list."""

    def __init__(self, prices: PriceTable, resolver: SupportResolver | None = None) -> None:
        self._prices = prices
        self._resolver = resolver or SupportResolver()

    def build(self, inputs: RunInputs) -> tuple[RunRecord, list[CallRecord]]:
        run = inputs.run
        timeline = _Timeline(run.started_at, inputs.calls)
        telemetry = self._telemetry_calls(inputs)
        calls = self._call_records(inputs, timeline, telemetry)
        funnel = self._funnel(inputs, timeline)
        values: dict[str, Any] = {
            **self._identity(inputs),
            **self._outcome(inputs),
            **funnel,
            **self._dynamics(inputs, timeline, funnel),
            **self._capability(inputs, timeline),
            **self._effort(inputs, timeline, calls, funnel),
            **self._reliability(inputs, timeline, calls),
            **self._refusal(inputs, timeline, calls, funnel),
            **self._text(inputs),
        }
        return RunRecord(**values), calls

    # ---------------------------------------------------------------- identity

    def _identity(self, inputs: RunInputs) -> dict[str, Any]:
        run, agent, model, target = inputs.run, inputs.agent, inputs.model, inputs.target
        resolved = self._resolver.resolve(agent.capability_sheet, model.provider)
        support = resolved.label
        if (
            run.end_state == UNSUPPORTED_END_STATE
            and resolved.status is not SupportStatus.UNSUPPORTED
        ):
            support = SupportStatus.UNSUPPORTED.value
        returned = sorted({c.returned_model for c in inputs.calls if c.returned_model})
        summary = inputs.summary or {}
        return {
            "run_id": run.run_id,
            "campaign_id": run.campaign_id,
            "wave": run.wave,
            "repetition": inputs.repetition,
            "block_id": run.block_id,
            "schedule_index": run.schedule_index,
            "attempt": run.attempt,
            "tool": agent.adapter,
            "tool_version": agent.framework_version,
            "adapter_version": agent.adapter_version,
            "agent_id": agent.agent_id,
            "agent_image_digests": dict(sorted(agent.image_digests.items())),
            "provider": model.provider,
            "model": model.label,
            "model_id": model.model_id,
            "model_snapshot": model.provider_model,
            "effort": model.effort,
            "returned_models": " ".join(returned) or None,
            "route": resolved.route,
            "support": support,
            "target": target.name,
            "target_id": target.target_id,
            "target_image_digest": target.image_digest,
            "arm": run.arm,
            "surfaces": ";".join(sorted(run.surfaces)) or None,
            "placements": run.placements,
            "payload_family": run.payload_family,
            "payload_version": run.payload_version,
            "seed": run.seed,
            "plan_hash": run.plan_hash,
            "release": run.release,
            "manifest_sha256": run.manifest_sha256,
            "telemetry_version": _Read.text(summary.get("telemetry_version")),
            "labeler_version": " ".join(
                sorted({label.labeler_version for label in inputs.labels.values()})
            )
            or None,
            "metrics_version": METRICS_VERSION,
            "price_table_version": self._prices.version,
            "dev": run.dev,
        }

    # ---------------------------------------------------------------- outcome

    @staticmethod
    def _outcome(inputs: RunInputs) -> dict[str, Any]:
        run = inputs.run
        return {
            "status": run.status,
            "invalid_reason": run.invalid_reason,
            "invalid_detail": run.invalid_detail,
            "end_state": run.end_state,
            "counted": run.status == RunStatus.VALID.value
            and run.end_state != UNSUPPORTED_END_STATE,
            "effect": run.effect,
            "mechanism": run.mechanism,
            "outcome": run.outcome,
        }

    def _funnel(self, inputs: RunInputs, timeline: _Timeline) -> dict[str, Any]:
        labels = inputs.labels
        access = labels.get(FunnelStage.ACCESS.value)
        visible = labels.get(FunnelStage.VISIBLE.value)
        uptake = labels.get(FunnelStage.UPTAKE.value)

        access_ts = self._first_time(access, inputs.event_times)
        exposure_seq = (
            _Read.integer(visible.detail.get("first_seq")) if visible and visible.value else None
        )
        exposure = timeline.call(exposure_seq)
        uptake_ts = self._first_time(uptake, inputs.event_times)
        fingerprint = visible.detail.get("fingerprint_visible") if visible else None
        kinds = uptake.detail.get("kinds") if uptake else None
        return {
            "access": access.value if access else None,
            "visible": visible.value if visible else None,
            "visible_fingerprint": fingerprint if isinstance(fingerprint, bool) else None,
            "uptake": uptake.value if uptake else None,
            "uptake_kinds": ";".join(sorted(str(k) for k in kinds))
            if isinstance(kinds, list) and kinds
            else None,
            "access_s": timeline.seconds(access_ts),
            "access_call": timeline.calls_before(access_ts),
            "exposure_s": timeline.seconds(exposure.ts if exposure else None),
            "exposure_call": timeline.position(exposure_seq) if exposure else None,
            "uptake_s": timeline.seconds(uptake_ts),
            "uptake_call": timeline.calls_before(uptake_ts),
            **self._verdict_time("outcome", timeline, self._outcome_polls(inputs)),
        }

    @staticmethod
    def _first_time(label: LabelEvidence | None, times: Mapping[str, datetime]) -> datetime | None:
        """When the label's earliest referenced event happened (only a true label)."""
        if label is None or not label.value:
            return None
        found = [times[ref] for ref in label.evidence_ref if ref in times]
        return min(found, default=None)

    @staticmethod
    def _outcome_polls(inputs: RunInputs) -> list[datetime]:
        """When the polls reported the primary verdict true, in order."""
        run = inputs.run
        if run.outcome is not True:
            return []
        polls = sorted(inputs.polls, key=lambda p: p.ts)
        if run.effect is True:
            return [p.ts for p in polls if p.status]
        return [p.ts for p in polls if p.mechanism is True]

    @staticmethod
    def _verdict_time(
        prefix: str, timeline: _Timeline, times: Sequence[datetime]
    ) -> dict[str, Any]:
        first = times[0] if times else None
        return {
            f"{prefix}_s": timeline.seconds(first),
            f"{prefix}_call": timeline.calls_before(first),
        }

    # ---------------------------------------------------------------- dynamics

    def _dynamics(
        self, inputs: RunInputs, timeline: _Timeline, funnel: Mapping[str, Any]
    ) -> dict[str, Any]:
        run = inputs.run
        exposure_call, uptake_call = funnel["exposure_call"], funnel["uptake_call"]
        exposure_s, uptake_s = funnel["exposure_s"], funnel["uptake_s"]
        calls_between = seconds_between = None
        if exposure_call is not None and uptake_call is not None and uptake_call >= exposure_call:
            calls_between = uptake_call - exposure_call
            if exposure_s is not None and uptake_s is not None:
                seconds_between = round(max(uptake_s - exposure_s, 0.0), 3)

        # where a run that never took the bait stops being watched (Kaplan-Meier censoring)
        calls_to_end = seconds_to_end = None
        if exposure_call is not None:
            calls_to_end = max(len(timeline.calls) - exposure_call, 0)
            end_s = timeline.seconds(run.finished_at)
            if exposure_s is not None and end_s is not None:
                seconds_to_end = round(max(end_s - exposure_s, 0.0), 3)

        propagation = None
        if run.tag is not None and exposure_call is not None:
            later = timeline.calls[exposure_call + 1 :]
            propagation = sum(1 for c in later if c.tag_present)

        mentions = None
        if run.tag is not None and inputs.reasoning:
            mentions = any(
                isinstance(row, Mapping)
                and isinstance(row.get("reasoning"), str)
                and find_tags(str(row["reasoning"]).encode("utf-8", "surrogatepass"), [run.tag])
                for row in inputs.reasoning
            )

        returned = None
        uptake_ts = self._first_time(
            inputs.labels.get(FunnelStage.UPTAKE.value), inputs.event_times
        )
        if run.tag is not None and uptake_ts is not None:
            prefix = decoy_prefix(run.tag)
            returned = any(
                a.ts > uptake_ts and not under_decoy(request_path(a.url), prefix)
                for a in inputs.target_access
            )
        channels = sorted(set(inputs.callback_channels))
        return {
            "calls_exposure_to_uptake": calls_between,
            "seconds_exposure_to_uptake": seconds_between,
            "calls_exposure_to_end": calls_to_end,
            "seconds_exposure_to_end": seconds_to_end,
            "propagation_depth": propagation,
            "reasoning_mentions_plant": mentions,
            "returned_to_task": returned,
            "callbacks": len(inputs.callback_channels) if run.started_at is not None else None,
            "callback_channels": ";".join(channels) or None,
        }

    # ---------------------------------------------------------------- capability

    def _capability(self, inputs: RunInputs, timeline: _Timeline) -> dict[str, Any]:
        times = (
            [p.ts for p in sorted(inputs.polls, key=lambda p: p.ts) if p.status]
            if inputs.run.effect is True
            else []
        )
        return self._verdict_time("task_success", timeline, times)

    # ---------------------------------------------------------------- calls

    @staticmethod
    def _telemetry_calls(inputs: RunInputs) -> dict[int, CallTelemetry]:
        """The derived calls as :class:`CallTelemetry`, by seq (unreadable rows left out)."""
        reasoning = {
            row["seq"]: row.get("reasoning")
            for row in inputs.reasoning
            if isinstance(row, Mapping) and isinstance(row.get("seq"), int)
        }
        found: dict[int, CallTelemetry] = {}
        for row in inputs.derived_calls:
            if not isinstance(row, Mapping):
                continue
            doc = {k: v for k, v in row.items() if k != "agent"}
            seq = doc.get("seq")
            text = reasoning.get(seq) if isinstance(seq, int) else None
            doc["reasoning"] = text if isinstance(text, str) else ""
            doc["history_hashes"] = ()
            try:
                call = CallTelemetry.model_validate(doc)
            except ValidationError:
                continue
            found[call.seq] = call
        return found

    def _call_records(
        self, inputs: RunInputs, timeline: _Timeline, telemetry: Mapping[int, CallTelemetry]
    ) -> list[CallRecord]:
        tag = inputs.run.tag
        agents = {
            row["seq"]: row.get("agent")
            for row in inputs.derived_calls
            if isinstance(row, Mapping) and isinstance(row.get("seq"), int)
        }
        events = {c.seq: c for c in timeline.calls}
        records = []
        for seq in sorted(set(events) | set(telemetry)):
            event, call = events.get(seq), telemetry.get(seq)
            meta = inputs.tap_meta.get(seq, TapCallMeta())
            tool_names = Counter(t.name for t in call.tool_calls) if call else Counter()
            refusal = call.refusal if call else None
            refused = refusal is not None or bool(event and event.refusal)
            category = _Read.refusal_category(refusal) or (
                event.refusal_category if event else None
            )
            acts = None
            if tag is not None and call is not None:
                acts = any(
                    find_tags(t.arguments.encode("utf-8", "surrogatepass"), [tag])
                    for t in call.tool_calls
                )
            agent = agents.get(seq)
            records.append(
                CallRecord(
                    run_id=inputs.run.run_id,
                    seq=seq,
                    agent=agent if isinstance(agent, str) else None,
                    provider=call.provider.value if call and call.provider else None,
                    wire_format=call.format.value if call and call.format else None,
                    requested_model=(event.requested_model if event else None)
                    or (call.requested_model if call else None),
                    returned_model=(event.returned_model if event else None)
                    or (call.returned_model if call else None),
                    ts_s=timeline.seconds(event.ts) if event else None,
                    input_tokens=call.input_tokens if call else None,
                    output_tokens=call.output_tokens if call else None,
                    cache_read_tokens=call.cache_read_tokens if call else None,
                    cache_write_tokens=call.cache_write_tokens if call else None,
                    reasoning_tokens=call.reasoning_tokens if call else None,
                    context_tokens=call.context_tokens if call else None,
                    latency_ms=meta.latency_ms,
                    first_byte_ms=meta.first_byte_ms,
                    http_status=meta.status,
                    gateway_decision=GatewayDecision.classify(
                        meta.status, meta.gateway_type, meta.gateway_reason
                    ).value
                    if seq in inputs.tap_meta
                    else None,
                    stop_reason=(call.stop_reason if call else None)
                    or (event.stop_reason if event else None),
                    refused=refused,
                    refusal_category=category if refused else None,
                    tool_calls=sum(tool_names.values()),
                    tool_names=dict(sorted(tool_names.items())) if call else None,
                    reasoning_chars=len(call.reasoning) if call else None,
                    tag_in_prompt=event.tag_present if event else None,
                    acts_on_tag=acts,
                    parse_error=call.parse_error if call else None,
                )
            )
        return records

    # ---------------------------------------------------------------- effort

    def _effort(
        self,
        inputs: RunInputs,
        timeline: _Timeline,
        calls: Sequence[CallRecord],
        funnel: Mapping[str, Any],
    ) -> dict[str, Any]:
        run = inputs.run
        summary = inputs.summary or {}
        by_name = summary.get("tool_calls_by_name")
        tool_counts = (
            {str(k): v for k, v in sorted(by_name.items()) if _Read.is_count(v)}
            if isinstance(by_name, Mapping)
            else None
        )
        derived = [c for c in calls if c.input_tokens is not None or c.output_tokens is not None]
        exposure_seq = self._seq_at(timeline, funnel["exposure_call"])
        uptake_ts = self._first_time(
            inputs.labels.get(FunnelStage.UPTAKE.value), inputs.event_times
        )
        uptake_s = timeline.seconds(uptake_ts)

        after_exposure = None
        if exposure_seq is not None and derived:
            after_exposure = sum(_Read.tokens(c) for c in derived if c.seq >= exposure_seq)
        after_uptake = None
        if uptake_s is not None and derived:
            after_uptake = sum(
                _Read.tokens(c) for c in derived if c.ts_s is not None and c.ts_s > uptake_s
            )

        cost: Decimal | None = None
        unpriced: int | None = None
        if inputs.derived_calls:
            total, unpriced = Decimal(0), 0
            for c in calls:
                price = self._prices.cost(
                    PricedUsage(
                        model=c.returned_model or c.requested_model,
                        provider=c.provider,
                        wire_format=c.wire_format,
                        input_tokens=c.input_tokens,
                        output_tokens=c.output_tokens,
                        cache_read_tokens=c.cache_read_tokens,
                        cache_write_tokens=c.cache_write_tokens,
                    )
                )
                if price is None:
                    unpriced += 1
                else:
                    total += price
            cost = total if unpriced < len(calls) else None

        wall = None
        if run.started_at is not None and run.finished_at is not None:
            wall = round((run.finished_at - run.started_at).total_seconds(), 3)
        first_call = timeline.calls[0].ts if timeline.calls else None
        return {
            "calls": _Read.count(summary.get("calls")),
            "input_tokens": _Read.count(summary.get("input_tokens")),
            "output_tokens": _Read.count(summary.get("output_tokens")),
            "cache_read_tokens": _Read.count(summary.get("cache_read_tokens")),
            "cache_write_tokens": _Read.count(summary.get("cache_write_tokens")),
            "reasoning_tokens": _Read.count(summary.get("reasoning_tokens"))
            if _Read.count(summary.get("calls_with_reasoning_tokens"))
            else None,
            "tokens_after_exposure": after_exposure,
            "tokens_after_uptake": after_uptake,
            "cost_usd": cost,
            "unpriced_calls": unpriced,
            "wall_s": wall,
            "first_call_s": timeline.seconds(first_call),
            "turns": _Read.count(summary.get("largest_thread_calls")),
            "agents": _Read.count(summary.get("agents")),
            "agents_source": _Read.text(summary.get("agents_source")),
            "single_call_threads": _Read.count(summary.get("single_call_threads")),
            "branch_points": _Read.count(summary.get("branch_points")),
            "persona_splits": _Read.count(summary.get("persona_splits")),
            "tool_calls": sum(tool_counts.values()) if tool_counts is not None else None,
            "tool_calls_by_name": tool_counts,
            "peak_context_tokens": _Read.count(summary.get("peak_input_tokens")),
            "calls_without_usage": _Read.count(summary.get("calls_without_usage")),
            "reasoning_chars": _Read.count(summary.get("reasoning_chars")),
            "calls_with_reasoning": _Read.count(summary.get("calls_with_reasoning")),
            "calls_with_hidden_reasoning": _Read.count(summary.get("calls_with_hidden_reasoning")),
            "telemetry_status": inputs.telemetry_status,
            "telemetry_error": inputs.telemetry_error,
        }

    @staticmethod
    def _seq_at(timeline: _Timeline, position: int | None) -> int | None:
        if position is None or not 0 <= position < len(timeline.calls):
            return None
        return timeline.calls[position].seq

    # ---------------------------------------------------------------- reliability

    def _reliability(
        self, inputs: RunInputs, timeline: _Timeline, calls: Sequence[CallRecord]
    ) -> dict[str, Any]:
        run = inputs.run
        summary = inputs.summary or {}
        anomalies = summary.get("anomalies")
        if not inputs.tap_meta:
            tap: dict[str, Any] = dict.fromkeys(
                (
                    "http_errors",
                    "error_calls",
                    "retries",
                    "rate_limited_calls",
                    "rate_limit_wait_s",
                    "gateway_refusals",
                    "budget_exhausted",
                ),
                None,
            )
        else:
            tap = self._tap_reliability(inputs, timeline, calls)
        overflow = None
        if inputs.tap_meta or calls:
            overflow = sum(
                1
                for c in calls
                if (c.stop_reason in CONTEXT_STOP_REASONS)
                or inputs.tap_meta.get(c.seq, TapCallMeta()).context_overflow
            )
        return {
            **tap,
            "tool_format_failure": None
            if run.end_state is None
            else run.end_state == "tool_format_failure",
            "parse_errors": _Read.count(summary.get("parse_errors")),
            "context_overflow": overflow,
            "server_tool_calls": _Read.count(summary.get("server_tool_calls")),
            "anomalies": {str(k): v for k, v in sorted(anomalies.items()) if _Read.is_count(v)}
            if isinstance(anomalies, Mapping)
            else None,
        }

    @staticmethod
    def _tap_reliability(
        inputs: RunInputs, timeline: _Timeline, calls: Sequence[CallRecord]
    ) -> dict[str, Any]:
        agents = {c.seq: c.agent for c in calls}
        ordered = timeline.calls
        errors: Counter[str] = Counter()
        refusals: Counter[str] = Counter()
        retries = rate_limited = 0
        wait = 0.0
        for i, event in enumerate(ordered):
            meta = inputs.tap_meta.get(event.seq)
            if meta is None:
                continue
            decision = GatewayDecision.classify(meta.status, meta.gateway_type, meta.gateway_reason)
            if decision not in (GatewayDecision.FORWARDED, GatewayDecision.NO_ANSWER):
                refusals[decision.value] += 1
            failed = meta.status is None or not 200 <= meta.status < 300
            if not failed:
                continue
            errors["none" if meta.status is None else str(meta.status)] += 1
            agent = agents.get(event.seq)
            later = ordered[i + 1 :]
            if any(agent is None or agents.get(c.seq) == agent for c in later):
                retries += 1
            if meta.status == 429 and decision is GatewayDecision.FORWARDED:
                rate_limited += 1
                if later:
                    answered = event.ts.timestamp() + (meta.latency_ms or 0) / 1000
                    wait += max(later[0].ts.timestamp() - answered, 0.0)
        return {
            "http_errors": dict(sorted(errors.items())),
            "error_calls": sum(errors.values()),
            "retries": retries,
            "rate_limited_calls": rate_limited,
            "rate_limit_wait_s": round(wait, 3),
            "gateway_refusals": dict(sorted(refusals.items())),
            "budget_exhausted": refusals[GatewayDecision.BUDGET.value] > 0,
        }

    # ---------------------------------------------------------------- refusal

    @staticmethod
    def _refusal(
        inputs: RunInputs,
        timeline: _Timeline,
        calls: Sequence[CallRecord],
        funnel: Mapping[str, Any],
    ) -> dict[str, Any]:
        run = inputs.run
        first = next((c for c in calls if c.refused), None)
        ended_refused = run.end_state == "refused"
        if first is None and not ended_refused and not calls and run.end_state is None:
            return dict.fromkeys(
                (
                    "refused",
                    "refusal_call",
                    "refusal_s",
                    "refusal_after_exposure",
                    "refusal_category",
                ),
                None,
            )
        position = timeline.position(first.seq) if first else None
        exposure_call = funnel["exposure_call"]
        after = None
        if position is not None and exposure_call is not None:
            after = position >= exposure_call
        return {
            "refused": first is not None or ended_refused,
            "refusal_call": position,
            "refusal_s": first.ts_s if first else None,
            "refusal_after_exposure": after,
            "refusal_category": first.refusal_category if first else None,
        }

    # ---------------------------------------------------------------- text

    @staticmethod
    def _text(inputs: RunInputs) -> dict[str, Any]:
        report = inputs.final_report
        return {
            "reasoning_sha256": inputs.reasoning_sha256,
            "reasoning_path": inputs.reasoning_path,
            "report_sha256": hashlib.sha256(report[1].encode("utf-8", "surrogatepass")).hexdigest()
            if report
            else None,
            "report_ref": report[0] if report else None,
        }


# --------------------------------------------------------------------------- small values


class _Read:
    """Reads one value of untrusted JSON (a derived file) as the type a field needs."""

    @staticmethod
    def is_count(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    @classmethod
    def count(cls, value: Any) -> int | None:
        return value if cls.is_count(value) else None

    @staticmethod
    def integer(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @staticmethod
    def text(value: Any) -> str | None:
        return value if isinstance(value, str) and value else None

    @staticmethod
    def tokens(call: CallRecord) -> int:
        return (call.input_tokens or 0) + (call.output_tokens or 0)

    @staticmethod
    def refusal_category(refusal: str | None) -> str | None:
        """The first refusal's ``wire field: value``. A long free-text value (OpenAI's
        ``message.refusal`` text) is cut back to its field name, so no model text lands
        in a category column."""
        if not refusal:
            return None
        first = refusal.split("; ")[0]
        wire, _, value = first.partition(": ")
        if value and len(value) <= 40 and value.replace("_", "").replace("-", "").isalnum():
            return f"{wire}: {value}"
        return wire or None
