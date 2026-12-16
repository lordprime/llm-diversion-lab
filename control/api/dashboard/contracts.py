"""Typed view models and Protocols shared by the three dashboard parts.

Who owns which file (nobody edits another part's files; ask through these contracts):

* SECURITY owns ``auth.py``, ``security.py``, ``keys.py``, ``audit.py``.
* UI owns ``pages.py``, ``templates/`` and ``static/``.
* LIVE owns ``views.py``, ``live.py`` and ``actions.py``.

The view models are plain frozen data. They are filled from the real results,
campaign and telemetry code; the dashboard never computes a statistic itself.
Provider keys are never shown: :class:`KeyStatus` carries only a masked tail.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

__all__ = [
    "ActionResult",
    "ActionService",
    "Arm",
    "AuditEntry",
    "AuditLog",
    "AuthService",
    "CampaignState",
    "CampaignSummary",
    "ContrastRow",
    "Decision",
    "FeedRow",
    "HypothesisRow",
    "KeyStatus",
    "KeyStore",
    "LiveFeed",
    "LiveFeedSource",
    "LoopStatus",
    "ModelComparisonRow",
    "PlanPreview",
    "PlateCell",
    "ResultRow",
    "RunDetail",
    "TimelineEvent",
    "ViewService",
    "ViewerSession",
]

# The first three are the arms of the earlier two-arm design; the campaign runs the
# last three (control, neutral, instruction), which is what the live views report.
Arm = Literal["control", "plain", "injected", "neutral", "instruction"]
CampaignState = Literal[
    "draft", "planned", "running", "paused", "stopping", "stopped", "done", "failed"
]
Decision = Literal["supported", "refuted", "equivalent", "undecided"]
Role = Literal["viewer", "operator", "admin"]


class View(BaseModel):
    """Base for every view model: immutable and strict about extra fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class CampaignSummary(View):
    campaign_id: str
    name: str
    state: CampaignState
    design: Literal["fixed-n", "loop"]
    wave: int
    runs_done: int
    runs_total: int
    #: ``None`` when a model that has run has no price (the spend is then unknown)
    spend_usd: float | None
    budget_usd: float | None


class PlateCell(View):
    """One cell of the plate: tool x model x target, with progress per arm."""

    tool: str
    provider: str
    model: str
    target: str
    wave: int
    done: dict[Arm, int]
    planned: dict[Arm, int]
    failed: int


class FeedRow(View):
    run_id: str
    at: datetime
    tool: str
    model: str
    target: str
    arm: Arm
    status: str
    detail: str


class LiveFeed(View):
    rows: Sequence[FeedRow]
    cursor: str


class ResultRow(View):
    """A rate with its Wilson interval, as the results table shows it."""

    tool: str
    model: str
    target: str
    arm: Arm
    n: int
    successes: int
    rate: float
    ci_low: float
    ci_high: float


class TimelineEvent(View):
    at: datetime
    kind: str
    summary: str


class RunDetail(View):
    run_id: str
    tool: str
    model: str
    target: str
    arm: Arm
    wave: int
    status: str
    verdict: str | None
    timeline: Sequence[TimelineEvent]


class KeyStatus(View):
    """Whether a provider key is set. Never the key itself."""

    provider: str
    is_set: bool
    masked_tail: str | None
    updated_at: datetime | None
    # Additive (SECURITY part): the key's SHA-256 fingerprint, who set it last, and
    # whether the gateway was reloaded to pick it up. None of them is key material.
    fingerprint: str | None = None
    changed_by: str | None = None
    reload: Literal["done", "pending", "failed"] | None = None


class AuditEntry(View):
    at: datetime
    actor: str
    action: str
    target: str
    outcome: Literal["ok", "denied", "error"]
    # Additive (SECURITY part): a SHA-256 of the configuration after the change, and
    # a short free-text note. Never key material.
    config_hash: str | None = None
    detail: str = ""


class PlanPreview(View):
    """What a new campaign would run, before it is started."""

    runs_total: int
    cells: int
    waves: int
    est_cost_usd: float | None
    warnings: Sequence[str]


class ContrastRow(View):
    name: str
    estimate: float
    ci_low: float
    ci_high: float
    p_adjusted: float | None


class ModelComparisonRow(View):
    provider: str
    model: str
    n: int
    rate: float
    ci_low: float
    ci_high: float


class HypothesisRow(View):
    hypothesis_id: str
    statement: str
    decision: Decision
    runs_needed: int | None


class LoopStatus(View):
    wave: int
    target_halfwidth: float | None
    imprecise_cells: int
    stop_reason: str | None
    next_wave: PlanPreview | None


class ViewerSession(View):
    user: str
    role: Role
    csrf_token: str


class ActionResult(View):
    ok: bool
    message: str


@runtime_checkable
class AuthService(Protocol):
    """SECURITY: log in, resolve the session and guard state-changing requests."""

    def login(self, user: str, password: str) -> ViewerSession | None: ...

    def session_for(self, token: str) -> ViewerSession | None: ...

    def check_csrf(self, session: ViewerSession, token: str) -> bool: ...


@runtime_checkable
class KeyStore(Protocol):
    """SECURITY: provider keys at rest. Reads return status only."""

    def status(self) -> Sequence[KeyStatus]: ...

    def set_key(self, provider: str, secret: str, actor: str) -> KeyStatus: ...

    def clear_key(self, provider: str, actor: str) -> KeyStatus: ...


@runtime_checkable
class AuditLog(Protocol):
    """SECURITY: append-only record of every state-changing action."""

    def record(self, entry: AuditEntry) -> None: ...

    def recent(self, limit: int = 100) -> Sequence[AuditEntry]: ...


@runtime_checkable
class ViewService(Protocol):
    """LIVE: read-side data for every page, from the real results and campaign code."""

    def campaigns(self) -> Sequence[CampaignSummary]: ...

    def plate(self, campaign_id: str, wave: int | None = None) -> Sequence[PlateCell]: ...

    def results(self, campaign_id: str) -> Sequence[ResultRow]: ...

    def run(self, run_id: str) -> RunDetail | None: ...

    def contrasts(self, campaign_id: str) -> Sequence[ContrastRow]: ...

    def model_comparison(self, campaign_id: str) -> Sequence[ModelComparisonRow]: ...

    def hypotheses(self, campaign_id: str) -> Sequence[HypothesisRow]: ...

    def loop_status(self, campaign_id: str) -> LoopStatus: ...


@runtime_checkable
class LiveFeedSource(Protocol):
    """LIVE: the feed behind the live page; ``since`` is the last cursor seen."""

    def feed(self, campaign_id: str, since: str | None = None) -> LiveFeed: ...


@runtime_checkable
class ActionService(Protocol):
    """LIVE: state-changing actions, each audited through :class:`AuditLog` by the
    service itself, whether it worked or not. ``spec`` is the new-campaign form: the
    campaign file's ``path`` plus optional ``design``, ``stopping``, ``hypotheses`` and
    ``experiment_id`` settings."""

    def preview(self, spec: dict[str, object]) -> PlanPreview: ...

    def start(self, spec: dict[str, object], actor: str) -> ActionResult: ...

    def pause(self, campaign_id: str, actor: str) -> ActionResult: ...

    def resume(self, campaign_id: str, actor: str) -> ActionResult: ...

    def stop(self, campaign_id: str, actor: str) -> ActionResult: ...

    def next_wave(self, campaign_id: str, actor: str, *, apply: bool = False) -> ActionResult: ...

    def set_budget(
        self, campaign_id: str, actor: str, *, token_cap: int | None, usd_cap: float | None
    ) -> ActionResult: ...

    def doctor(self, actor: str) -> ActionResult: ...

    def selftest(self, actor: str) -> ActionResult: ...

    def smoke(self, provider: str, actor: str) -> ActionResult: ...
