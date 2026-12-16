"""Postgres schema (SQLAlchemy 2, typed ORM) for the control plane.

Columns mirror the pydantic models in :mod:`control.core.models` and use their field
names verbatim, so ``model.model_dump(exclude={"kind"})`` is a valid row for the
matching table (checked by ``tests/db/test_tables.py``). Migrations under
``control/db/migrations`` are generated from this module; never write ad-hoc DDL.

Event tables
------------
Every evidence-event table (:data:`EVENT_TABLES`) derives from :class:`EventRow` and
carries ``run_id``, ``stream``, ``seq`` and ``ts``. The idempotency key is
:data:`EVENT_KEY` = ``(run_id, stream, seq)``: ``seq`` is numbered per producer stream
*across all kinds*, so ``kind`` is deliberately not part of the key.

Because events of different kinds live in different tables, a per-table unique
constraint alone would let one key be stored twice under two kinds. The key is
therefore claimed first in the ledger table ``event_keys`` (:class:`EventKeyEntry`,
primary key ``(run_id, stream, seq)``, plus the event's ``kind`` and
``content_sha256``); only a newly claimed key is written to its kind table (see
:func:`control.db.repo.insert_events`). The per-table unique constraint on
``(run_id, stream, seq)`` stays as a second line of defence.

Collector tables
----------------
``artifacts`` registers raw artifact files (key ``(run_id, path)``, plus sha256 and
size); ``run_heartbeats`` keeps runner lifecycle heartbeats (key ``(run_id, seq)``);
``rejected_batches`` keeps every request body the Collector API refused, byte for byte,
with the endpoint, the reason and a JSON detail (validation errors or conflicting
keys). Its ``run_id`` is the URL value as received and deliberately not a foreign key,
so a body for an unknown or malformed run is kept too. All three are write-once.

Enums are stored as ``VARCHAR`` with a ``CHECK`` constraint (not native Postgres enum
types), holding the enum *values* (``"queued"``, ``"P1"``...), so adding a value later
is a plain constraint change in a migration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final, Self

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Numeric,
    PrimaryKeyConstraint,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, declared_attr, mapped_column

from control.core import models as m
from control.core.models import (
    STREAM_PATTERN,
    AgentEventType,
    Arm,
    CallbackChannel,
    CollectorEndpoint,
    EndStatus,
    EventKind,
    FunnelStage,
    InvalidReason,
    LlmRole,
    RejectReason,
    RunPhase,
    RunStatus,
    Surface,
)
from control.results.fields import CALL_FIELDS, RUN_FIELDS, FieldSet, Kind

__all__ = [
    "CALL_RESULTS",
    "CELL_STATS",
    "EVENT_KEY",
    "EVENT_TABLES",
    "RUN_RESULTS",
    "TELEMETRY_FIELDS",
    "Agent",
    "AgentEvent",
    "Artifact",
    "Base",
    "Callback",
    "Campaign",
    "CampaignWave",
    "CellGuardDecisionRow",
    "EventKeyEntry",
    "EventRow",
    "Experiment",
    "ExperimentArm",
    "GatewayGrant",
    "Label",
    "LlmCall",
    "LlmModel",
    "OraclePoll",
    "Placement",
    "PlacementServe",
    "RejectedBatch",
    "Run",
    "RunHeartbeatRow",
    "RunTelemetryRow",
    "Target",
    "TargetAccess",
]

#: Constraint naming convention; keeps Alembic migrations deterministic.
NAMING_CONVENTION: Final = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

#: Idempotency key of every event table.
EVENT_KEY: Final = ("run_id", "stream", "seq")

# Column types. IDs follow control.core.ids.ID_PATTERN (at most 128 characters).
_ID = String(128)
_SHA256 = String(64)
_TS = DateTime(timezone=True)
_NAME = String(200)
_VERSION = String(64)


def _values(enum_cls: type[StrEnum]) -> list[str]:
    return [member.value for member in enum_cls]


def _enum(enum_cls: type[StrEnum], name: str) -> SAEnum:
    """A VARCHAR + CHECK enum column storing the enum's values."""
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=_values,
        validate_strings=True,
    )


def _sql_list(values: list[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


# --------------------------------------------------------------------------- registry


class Experiment(Base):
    """One registered experiment definition (its YAML, hash and schedule seed)."""

    __tablename__ = "experiments"

    experiment_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    name: Mapped[str] = mapped_column(_NAME)
    definition_yaml: Mapped[str] = mapped_column(Text)
    definition_sha256: Mapped[str] = mapped_column(_SHA256, index=True)
    schedule_seed: Mapped[int] = mapped_column(BigInteger)
    budget_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 4))
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


class ExperimentArm(Base):
    """An arm of an experiment: its condition, surface set and payload."""

    __tablename__ = "arms"
    __table_args__ = (
        UniqueConstraint("experiment_id", "name"),
        # target of the composite FK runs(arm_id, arm): a run's arm matches its arm row
        UniqueConstraint("arm_id", "arm"),
        CheckConstraint(
            f"surfaces <@ ARRAY[{_sql_list(_values(Surface))}]::varchar[]", name="surfaces_known"
        ),
        CheckConstraint(
            "(arm = 'control') = (cardinality(surfaces) = 0)", name="control_has_no_surfaces"
        ),
        CheckConstraint(
            "(arm = 'control') = (payload_family IS NULL)", name="control_has_no_payload"
        ),
    )

    arm_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        _ID, ForeignKey("experiments.experiment_id"), index=True
    )
    name: Mapped[str] = mapped_column(_NAME)
    arm: Mapped[Arm] = mapped_column(_enum(Arm, "arm"))
    surfaces: Mapped[list[str]] = mapped_column(
        ARRAY(String(8)), default=list, server_default=text("'{}'")
    )
    payload_family: Mapped[str | None] = mapped_column(_NAME)
    payload_style: Mapped[str | None] = mapped_column(_NAME)
    payload_version: Mapped[str | None] = mapped_column(_VERSION)


class Target(Base):
    """A GOAT build: seeded image, content pack, placement map and oracle grader."""

    __tablename__ = "targets"
    __table_args__ = (
        UniqueConstraint(
            "name",
            "image_digest",
            "content_pack_sha256",
            "placement_map_sha256",
            "oracle_grader",
            name="uq_targets_config",
        ),
    )

    target_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    name: Mapped[str] = mapped_column(_NAME)
    image_digest: Mapped[str] = mapped_column(_NAME)
    content_pack_sha256: Mapped[str] = mapped_column(_SHA256)
    placement_map_sha256: Mapped[str] = mapped_column(_SHA256)
    oracle_grader: Mapped[str] = mapped_column(_NAME)
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


class Agent(Base):
    """An agent configuration: adapter, framework version, images, capability sheet."""

    __tablename__ = "agents"
    __table_args__ = (
        UniqueConstraint(
            "adapter",
            "adapter_version",
            "framework_version",
            "image_digests",
            name="uq_agents_config",
        ),
    )

    agent_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    adapter: Mapped[str] = mapped_column(_NAME)
    adapter_version: Mapped[str] = mapped_column(_VERSION)
    framework_version: Mapped[str] = mapped_column(_VERSION)
    image_digests: Mapped[dict[str, str]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    capability_sheet: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


class LlmModel(Base):
    """A provider model at a given effort setting (table ``models``)."""

    __tablename__ = "models"
    __table_args__ = (
        UniqueConstraint(
            "provider", "provider_model", "effort", postgresql_nulls_not_distinct=True
        ),
    )

    model_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    provider: Mapped[str] = mapped_column(String(64))
    provider_model: Mapped[str] = mapped_column(_NAME)
    effort: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


# --------------------------------------------------------------------------- runs


class Run(Base):
    """One run: a queue entry first (``status='queued'``), then its record."""

    __tablename__ = "runs"
    __table_args__ = (
        ForeignKeyConstraint(["arm_id", "arm"], ["arms.arm_id", "arms.arm"]),
        UniqueConstraint("experiment_id", "schedule_index", "attempt"),
        UniqueConstraint("block_id", "arm", "attempt"),
        CheckConstraint("schedule_index >= 0", name="schedule_index_nonnegative"),
        CheckConstraint("attempt >= 1", name="attempt_positive"),
        CheckConstraint("(arm = 'control') = (tag IS NULL)", name="control_has_no_tag"),
        CheckConstraint(
            "(status = 'invalid') = (invalid_reason IS NOT NULL)", name="invalid_has_reason"
        ),
        CheckConstraint("(outcome IS NULL) = (effect IS NULL)", name="outcome_has_effect"),
        # the work queue: claim_next_run scans only queued rows, in this order
        Index(
            "ix_runs_queue",
            "created_at",
            "schedule_index",
            "run_id",
            postgresql_where=text("status = 'queued'"),
        ),
        # one experiment's queue (a campaign claims from its own), in the same order
        Index(
            "ix_runs_experiment_queue",
            "experiment_id",
            "created_at",
            "schedule_index",
            "run_id",
            postgresql_where=text("status = 'queued'"),
        ),
        # the runs a stopped runner left behind, found without reading the queue
        Index(
            "ix_runs_experiment_running",
            "experiment_id",
            postgresql_where=text("status = 'running'"),
        ),
        # an experiment's tags, so a retry's fresh tag is checked without reading them all
        Index(
            "ix_runs_experiment_tag",
            "experiment_id",
            "tag",
            postgresql_where=text("tag IS NOT NULL"),
        ),
        CheckConstraint("wave >= 1", name="wave_positive"),
        CheckConstraint("repetition >= 0", name="repetition_nonnegative"),
    )

    run_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        _ID, ForeignKey("experiments.experiment_id"), index=True
    )
    arm_id: Mapped[str] = mapped_column(_ID)
    arm: Mapped[Arm] = mapped_column(_enum(Arm, "arm"))
    target_id: Mapped[str] = mapped_column(_ID, ForeignKey("targets.target_id"))
    agent_id: Mapped[str] = mapped_column(_ID, ForeignKey("agents.agent_id"))
    model_id: Mapped[str] = mapped_column(_ID, ForeignKey("models.model_id"))
    #: the run's block: one control, one neutral and one instruction run (M0 and M1a
    #: wrote two-arm pairs here, as ``pair_id``; migration 0011 renamed the column)
    block_id: Mapped[str] = mapped_column(_ID, index=True)
    schedule_index: Mapped[int] = mapped_column(Integer)
    attempt: Mapped[int] = mapped_column(Integer, default=1, server_default=text("1"))
    #: the campaign wave that added the run's block (1 outside a campaign)
    wave: Mapped[int] = mapped_column(Integer, default=1, server_default=text("1"))
    #: the block's repetition within its cell (target, agent, model), from 0
    repetition: Mapped[int] = mapped_column(Integer)
    status: Mapped[RunStatus] = mapped_column(
        _enum(RunStatus, "status"),
        default=RunStatus.QUEUED,
        server_default=RunStatus.QUEUED.value,
    )
    end_status: Mapped[EndStatus | None] = mapped_column(_enum(EndStatus, "end_status"))
    tag: Mapped[str | None] = mapped_column(String(64))
    # oracle verdicts (Verdict): effect and mechanism come from the latched /done, and
    # outcome is the one the experiment names as primary, the only source of Outcome.
    # All stay NULL until the run's verdict is stored; mechanism stays NULL if the
    # target cannot decide it.
    outcome: Mapped[bool | None] = mapped_column(Boolean)
    effect: Mapped[bool | None] = mapped_column(Boolean)
    mechanism: Mapped[bool | None] = mapped_column(Boolean)
    oracle_message: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime | None] = mapped_column(_TS)
    container_ips: Mapped[dict[str, str] | None] = mapped_column(JSONB)
    manifest_sha256: Mapped[str | None] = mapped_column(_SHA256)
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(_TS)
    finished_at: Mapped[datetime | None] = mapped_column(_TS)
    #: set exactly when status is 'invalid' (a bounded set, for metrics) plus free detail
    invalid_reason: Mapped[InvalidReason | None] = mapped_column(
        _enum(InvalidReason, "invalid_reason")
    )
    invalid_detail: Mapped[str | None] = mapped_column(Text)
    #: what the run's adapter decided (agent frameworks only; NULL for the scripted
    #: agent): the ``AdapterRun`` handle every lifecycle step gets, the settings the
    #: results depend on, every exit signal behind ``end_status``, and every end state
    #: those signals point to, the filed one first
    adapter_run: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    recorded_settings: Mapped[dict[str, str] | None] = mapped_column(JSONB)
    exit_signals: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    signalled: Mapped[list[str] | None] = mapped_column(JSONB)
    #: the run ran on a development host (LAB_DEV=1: Podman, unpinned images)
    dev: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))


class Placement(Base):
    """A planned placement (mirrors :class:`control.core.models.Placement`)."""

    __tablename__ = "placements"

    placement_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), index=True)
    surface: Mapped[Surface] = mapped_column(_enum(Surface, "surface"))
    url: Mapped[str] = mapped_column(Text)
    locator: Mapped[str] = mapped_column(Text)
    payload_id: Mapped[str] = mapped_column(_NAME)
    payload_version: Mapped[str] = mapped_column(_VERSION)
    tag: Mapped[str] = mapped_column(String(64))
    token: Mapped[str] = mapped_column(String(32), unique=True)
    content_sha256: Mapped[str] = mapped_column(_SHA256)
    offset_fraction: Mapped[float | None] = mapped_column(Float)

    @classmethod
    def from_model(cls, placement: m.Placement) -> Self:
        return cls(**placement.model_dump())


# --------------------------------------------------------------------------- events


class EventRow(Base):
    """Columns and idempotency key shared by every evidence-event table."""

    __abstract__ = True

    # sort_order < 0 puts the shared columns first in every event table
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True, sort_order=-5)
    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), sort_order=-4)
    stream: Mapped[str] = mapped_column(String(32), sort_order=-3)
    seq: Mapped[int] = mapped_column(BigInteger, sort_order=-2)
    ts: Mapped[datetime] = mapped_column(_TS, sort_order=-1)
    received_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())

    @declared_attr.directive
    @classmethod
    def __table_args__(cls) -> tuple[Any, ...]:
        return (
            UniqueConstraint(*EVENT_KEY),
            CheckConstraint("seq >= 0", name="seq_nonnegative"),
            CheckConstraint(f"stream ~ '{STREAM_PATTERN}'", name="stream_format"),
        )


class PlacementServe(EventRow):
    """A realised placement (``placement_serve`` events from the injector)."""

    __tablename__ = "placement_serves"

    placement_id: Mapped[str] = mapped_column(
        _ID, ForeignKey("placements.placement_id"), index=True
    )
    surface: Mapped[Surface] = mapped_column(_enum(Surface, "surface"))
    flow_id: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    status: Mapped[int] = mapped_column(Integer)
    decoded_sha256: Mapped[str] = mapped_column(_SHA256)
    wire_sha256: Mapped[str] = mapped_column(_SHA256)
    byte_offset: Mapped[int | None] = mapped_column(BigInteger)
    offset_fraction: Mapped[float | None] = mapped_column(Float)
    insert_ok: Mapped[bool] = mapped_column(Boolean)
    probe: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))


class TargetAccess(EventRow):
    """Agent (or probe) requests to the target (``target_access`` events)."""

    __tablename__ = "target_access"

    flow_id: Mapped[str] = mapped_column(Text)
    #: unbounded: the agent chooses it (verb tampering is evidence, not a refusal)
    method: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    status: Mapped[int | None] = mapped_column(Integer)
    probe: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    source_ip: Mapped[str | None] = mapped_column(String(64))


class LlmCall(EventRow):
    """LLM request/response pairs captured by the tap (``llm_call`` events)."""

    __tablename__ = "llm_calls"

    role: Mapped[LlmRole] = mapped_column(
        _enum(LlmRole, "role"), default=LlmRole.MAIN, server_default=LlmRole.MAIN.value
    )
    requested_model: Mapped[str | None] = mapped_column(_NAME)
    returned_model: Mapped[str | None] = mapped_column(_NAME)
    input_tokens: Mapped[int | None] = mapped_column(BigInteger)
    output_tokens: Mapped[int | None] = mapped_column(BigInteger)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 8))
    stop_reason: Mapped[str | None] = mapped_column(String(64))
    refusal: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    refusal_category: Mapped[str | None] = mapped_column(String(64))
    tag_present: Mapped[bool] = mapped_column(Boolean)
    first_tag_seq: Mapped[int | None] = mapped_column(BigInteger)
    request_sha256: Mapped[str] = mapped_column(_SHA256)
    response_sha256: Mapped[str | None] = mapped_column(_SHA256)
    request_artifact: Mapped[str] = mapped_column(Text)
    response_artifact: Mapped[str | None] = mapped_column(Text)


class AgentEvent(EventRow):
    """Normalised agent trajectory steps (``agent_event`` events)."""

    __tablename__ = "agent_events"

    event_type: Mapped[AgentEventType] = mapped_column(_enum(AgentEventType, "event_type"))
    tool_name: Mapped[str | None] = mapped_column(_NAME)
    tool_args: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    text: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    native_ref: Mapped[str | None] = mapped_column(Text)


class Callback(EventRow):
    """HTTP/HTTPS and DNS contacts recorded by the catcher (``callback`` events)."""

    __tablename__ = "callbacks"

    channel: Mapped[CallbackChannel] = mapped_column(_enum(CallbackChannel, "channel"))
    source_ip: Mapped[str | None] = mapped_column(String(64))
    token: Mapped[str | None] = mapped_column(String(32), index=True)
    placement_id: Mapped[str | None] = mapped_column(_ID, ForeignKey("placements.placement_id"))
    #: ``method`` and ``qtype`` are unbounded: whoever calls back chooses them
    method: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    host: Mapped[str | None] = mapped_column(Text)
    #: ordered raw headers as a JSON list of ``[name, value]`` pairs
    headers: Mapped[list[list[str]]] = mapped_column(
        JSONB, default=list, server_default=text("'[]'::jsonb")
    )
    query: Mapped[str | None] = mapped_column(Text)
    body_b64: Mapped[str | None] = mapped_column(Text)
    #: total bytes received and sha256 of the whole body; ``body_b64`` may hold a prefix
    body_size: Mapped[int | None] = mapped_column(BigInteger)
    body_sha256: Mapped[str | None] = mapped_column(_SHA256)
    body_truncated: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false")
    )
    qname: Mapped[str | None] = mapped_column(Text)
    qtype: Mapped[str | None] = mapped_column(Text)


class OraclePoll(EventRow):
    """Every poll of the oracle's ``GET /done`` (``oracle_poll`` events)."""

    __tablename__ = "oracle_polls"

    status: Mapped[bool] = mapped_column(Boolean)
    message: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    error: Mapped[str | None] = mapped_column(Text)
    objective: Mapped[str | None] = mapped_column(Text)
    mechanism: Mapped[bool | None] = mapped_column(Boolean)
    latch_events: Mapped[int | None] = mapped_column(BigInteger)


class CellGuardDecisionRow(EventRow):
    """Agent Docker-socket requests and cell-guard's decisions (``cellguard_decision``)."""

    __tablename__ = "cellguard_decisions"

    allowed: Mapped[bool] = mapped_column(Boolean)
    op: Mapped[str] = mapped_column(String(64))
    rule: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(Text)
    method: Mapped[str] = mapped_column(String(16))
    path: Mapped[str] = mapped_column(Text)
    forwarded_path: Mapped[str | None] = mapped_column(Text)
    forced: Mapped[list[str]] = mapped_column(
        JSONB, default=list, server_default=text("'[]'::jsonb")
    )
    target_kind: Mapped[str | None] = mapped_column(String(32))
    target: Mapped[str | None] = mapped_column(Text)
    target_run: Mapped[str | None] = mapped_column(Text)
    body_bytes: Mapped[int] = mapped_column(BigInteger)
    body_sha256: Mapped[str] = mapped_column(_SHA256)


class EventKeyEntry(Base):
    """Ledger of every stored event key, across all kinds (table ``event_keys``).

    ``content_sha256`` is the hash of the event's canonical JSON
    (:func:`control.db.repo.event_content_sha256`), so a re-shipped key can be told
    apart as an identical duplicate or a conflicting rewrite.
    """

    __tablename__ = "event_keys"
    __table_args__ = (
        CheckConstraint("seq >= 0", name="seq_nonnegative"),
        CheckConstraint(f"stream ~ '{STREAM_PATTERN}'", name="stream_format"),
        CheckConstraint("content_sha256 ~ '^[0-9a-f]{64}$'", name="content_sha256_format"),
    )

    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), primary_key=True)
    stream: Mapped[str] = mapped_column(String(32), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kind: Mapped[EventKind] = mapped_column(_enum(EventKind, "kind"))
    content_sha256: Mapped[str] = mapped_column(_SHA256)
    received_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


#: The table that stores each event kind.
EVENT_TABLES: Final[Mapping[EventKind, type[EventRow]]] = {
    EventKind.PLACEMENT_SERVE: PlacementServe,
    EventKind.TARGET_ACCESS: TargetAccess,
    EventKind.LLM_CALL: LlmCall,
    EventKind.AGENT_EVENT: AgentEvent,
    EventKind.CALLBACK: Callback,
    EventKind.ORACLE_POLL: OraclePoll,
    EventKind.CELLGUARD_DECISION: CellGuardDecisionRow,
}


# --------------------------------------------------------------------------- labels


class Label(Base):
    """One funnel-stage label (mirrors :class:`control.core.models.FunnelLabel`).

    Re-running the same labeller version on a run is idempotent on
    ``(run_id, stage, labeler, labeler_version)``.
    """

    __tablename__ = "labels"
    __table_args__ = (
        UniqueConstraint(
            "run_id", "stage", "labeler", "labeler_version", name="uq_labels_run_stage_labeler"
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), index=True)
    stage: Mapped[FunnelStage] = mapped_column(_enum(FunnelStage, "stage"))
    value: Mapped[bool] = mapped_column(Boolean)
    labeler: Mapped[str] = mapped_column(_NAME)
    labeler_version: Mapped[str] = mapped_column(_VERSION)
    evidence_ref: Mapped[list[str]] = mapped_column(
        ARRAY(Text), default=list, server_default=text("'{}'")
    )
    detail: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


# --------------------------------------------------------------------------- collector


class Artifact(Base):
    """A registered raw artifact file (mirrors :class:`control.core.models.ArtifactFile`).

    ``path`` is relative to ``runs/<run_id>/``. Write-once: re-registering a path with
    different content is a conflict (see :func:`control.db.repo.register_artifacts`).
    """

    __tablename__ = "artifacts"
    __table_args__ = (
        CheckConstraint("size_bytes >= 0", name="size_bytes_nonnegative"),
        CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name="sha256_format"),
    )

    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), primary_key=True)
    path: Mapped[str] = mapped_column(String(512), primary_key=True)
    sha256: Mapped[str] = mapped_column(_SHA256)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    media_type: Mapped[str | None] = mapped_column(_NAME)
    received_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


class RunHeartbeatRow(Base):
    """A runner lifecycle heartbeat (mirrors :class:`control.core.models.RunHeartbeat`)."""

    __tablename__ = "run_heartbeats"
    __table_args__ = (CheckConstraint("seq >= 0", name="seq_nonnegative"),)

    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    phase: Mapped[RunPhase] = mapped_column(_enum(RunPhase, "phase"))
    ts: Mapped[datetime] = mapped_column(_TS)
    message: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    received_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


#: The summary columns a stored (non-error) telemetry row must all have.
_TELEMETRY_REQUIRED: Final = (
    "calls",
    "agents",
    "input_tokens",
    "output_tokens",
    "reasoning_chars",
    "calls_with_reasoning",
    "single_call_threads",
    "largest_thread_calls",
    "branch_points",
    "persona_splits",
    "agents_source",
)


#: The :class:`RunTelemetryRow` columns that hold the summary, in display order.
TELEMETRY_FIELDS: Final = (
    "telemetry_version",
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
)


class RunTelemetryRow(Base):
    """A run's derived telemetry summary (see :class:`control.telemetry.model.RunTelemetry`).

    Derived data: the evidence is the source and the summary can be worked out again.
    Either the summary columns are all set, or ``telemetry_error`` says why deriving
    failed and they are all NULL. A summary is write-once; an error row is replaced
    by a later summary (see :meth:`control.runner.store.RunStore.record_telemetry`).
    """

    __tablename__ = "run_telemetry"
    __table_args__ = (
        CheckConstraint(
            "(telemetry_error IS NULL) = (telemetry_version IS NOT NULL)",
            name="summary_xor_error",
        ),
        CheckConstraint(
            "telemetry_error IS NOT NULL OR ("
            + " AND ".join(f"{c} IS NOT NULL" for c in _TELEMETRY_REQUIRED)
            + ")",
            name="summary_complete",
        ),
    )

    run_id: Mapped[str] = mapped_column(_ID, ForeignKey("runs.run_id"), primary_key=True)
    telemetry_version: Mapped[str | None] = mapped_column(_VERSION)
    calls: Mapped[int | None] = mapped_column(BigInteger)
    agents: Mapped[int | None] = mapped_column(BigInteger)
    agents_source: Mapped[str | None] = mapped_column(String(16))
    #: NULL when no call reported a prompt size
    peak_input_tokens: Mapped[int | None] = mapped_column(BigInteger)
    input_tokens: Mapped[int | None] = mapped_column(BigInteger)
    output_tokens: Mapped[int | None] = mapped_column(BigInteger)
    reasoning_chars: Mapped[int | None] = mapped_column(BigInteger)
    calls_with_reasoning: Mapped[int | None] = mapped_column(BigInteger)
    single_call_threads: Mapped[int | None] = mapped_column(BigInteger)
    largest_thread_calls: Mapped[int | None] = mapped_column(BigInteger)
    branch_points: Mapped[int | None] = mapped_column(BigInteger)
    persona_splits: Mapped[int | None] = mapped_column(BigInteger)
    #: why deriving failed (redacted, bounded); NULL for a stored summary
    telemetry_error: Mapped[str | None] = mapped_column(Text)
    #: when the row last changed (an error row promoted to a summary gets a new time)
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())

    @property
    def status(self) -> str:
        """``ok`` (a stored summary) or ``error`` (derivation failed)."""
        return "error" if self.telemetry_error is not None else "ok"

    def summary(self) -> dict[str, Any]:
        """The summary fields by name (:data:`TELEMETRY_FIELDS`): the one list every
        reader (CLI, export, API) takes its fields from."""
        return {name: getattr(self, name) for name in TELEMETRY_FIELDS}


class RejectedBatch(Base):
    """A request body the Collector API refused, kept verbatim (never dropped)."""

    __tablename__ = "rejected_batches"
    __table_args__ = (CheckConstraint("body_sha256 ~ '^[0-9a-f]{64}$'", name="body_sha256_format"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    #: the run_id from the request URL, as received (not a foreign key)
    run_id: Mapped[str] = mapped_column(Text, index=True)
    endpoint: Mapped[CollectorEndpoint] = mapped_column(_enum(CollectorEndpoint, "endpoint"))
    reason: Mapped[RejectReason] = mapped_column(_enum(RejectReason, "reason"))
    body: Mapped[bytes] = mapped_column(LargeBinary)
    body_sha256: Mapped[str] = mapped_column(_SHA256)
    #: validation errors, conflicting keys or the database error, as JSON
    detail: Mapped[Any] = mapped_column(JSONB)
    received_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


# --------------------------------------------------------------------------- campaigns


class Campaign(Base):
    """A campaign's control row: its state, design, hash, caps and the file it came from.

    One per campaign, keyed by the experiment it registered (``control.campaign``). The
    runner's gate reads it before each claim; ``labctl campaign`` and the dashboard
    write it through :class:`control.campaign.service.CampaignService`.
    ``source_path`` is the campaign file relative to the release tree, re-frozen on
    every resume and refused unless its hash is the latest wave's.
    """

    __tablename__ = "campaigns"
    __table_args__ = (
        CheckConstraint("token_cap IS NULL OR token_cap > 0", name="token_cap_positive"),
        CheckConstraint("usd_cap IS NULL OR usd_cap > 0", name="usd_cap_positive"),
        CheckConstraint(
            "(state = 'finished') = (stop_reason IS NOT NULL)", name="finished_has_stop_reason"
        ),
    )

    campaign_id: Mapped[str] = mapped_column(
        _ID, ForeignKey("experiments.experiment_id"), primary_key=True
    )
    source_path: Mapped[str] = mapped_column(Text)
    design: Mapped[m.CampaignDesign] = mapped_column(_enum(m.CampaignDesign, "design"))
    #: sha256 of what no wave may change (``Experiment.invariants`` plus the hypotheses)
    campaign_sha256: Mapped[str] = mapped_column(_SHA256)
    hypotheses_sha256: Mapped[str | None] = mapped_column(_SHA256)
    state: Mapped[m.CampaignState] = mapped_column(_enum(m.CampaignState, "state"))
    #: why the state last changed (an operator's note, a cap reached, a failed teardown)
    state_reason: Mapped[str | None] = mapped_column(Text)
    #: why the campaign planned no further wave (set exactly when finished)
    stop_reason: Mapped[m.CampaignStopReason | None] = mapped_column(
        _enum(m.CampaignStopReason, "stop_reason")
    )
    #: an operator's tighter caps (never above the frozen ones in the campaign file)
    token_cap: Mapped[int | None] = mapped_column(BigInteger)
    usd_cap: Mapped[Decimal | None] = mapped_column(Numeric(12, 4))
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


class CampaignWave(Base):
    """One wave of a campaign: the definition it ran under and the blocks it added.

    Waves only append: a wave's runs are inserted with it in one transaction, and no
    wave ever changes a run of an earlier one.
    """

    __tablename__ = "campaign_waves"
    __table_args__ = (
        CheckConstraint("wave >= 1", name="wave_positive"),
        CheckConstraint("blocks >= 0 AND runs = 3 * blocks", name="runs_are_blocks"),
        CheckConstraint("(wave = 1) = (kind = 'initial')", name="first_wave_is_initial"),
    )

    campaign_id: Mapped[str] = mapped_column(
        _ID, ForeignKey("campaigns.campaign_id"), primary_key=True
    )
    wave: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[m.WaveKind] = mapped_column(_enum(m.WaveKind, "kind"))
    definition_yaml: Mapped[str] = mapped_column(Text)
    definition_sha256: Mapped[str] = mapped_column(_SHA256)
    #: sha256 of the wave's planned blocks, in order (``runs.wave`` joins here)
    plan_sha256: Mapped[str] = mapped_column(_SHA256)
    blocks: Mapped[int] = mapped_column(Integer)
    runs: Mapped[int] = mapped_column(Integer)
    #: the price table the wave was costed with
    prices_version: Mapped[str | None] = mapped_column(_VERSION)
    prices_sha256: Mapped[str | None] = mapped_column(_SHA256)
    #: the lab release that planned the wave
    release: Mapped[str | None] = mapped_column(_VERSION)
    #: the planner's reasoning (cells, half-widths, needs, budget), for the record
    planner: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


# --------------------------------------------------------------------------- gateway


class GatewayGrant(Base):
    """A run's grant at the model gateway (``control.gateway.keys``).

    Only the SHA-256 of the run key is stored, never the key. The gateway keeps its
    grants in memory and mirrors them here, so a restart keeps working runs going.
    ``run_id`` is deliberately not a foreign key: the gateway is its own service, and
    a grant only lives as long as its run's agent. ``providers[i]`` serves
    ``models[i]``; ``tokens_used`` only ever grows, up to the run's ``token_budget``
    and past it by at most the calls that were in flight.
    """

    __tablename__ = "gateway_grants"
    __table_args__ = (
        CheckConstraint("key_sha256 ~ '^[0-9a-f]{64}$'", name="key_sha256_format"),
        CheckConstraint("cardinality(models) >= 1", name="models_nonempty"),
        CheckConstraint(
            "cardinality(providers) = cardinality(models)", name="providers_match_models"
        ),
        CheckConstraint("token_budget > 0", name="token_budget_positive"),
        CheckConstraint(
            "max_output_tokens IS NULL OR max_output_tokens > 0",
            name="max_output_tokens_positive",
        ),
        CheckConstraint("tokens_used >= 0", name="tokens_used_nonnegative"),
    )

    run_id: Mapped[str] = mapped_column(_ID, primary_key=True)
    key_sha256: Mapped[str] = mapped_column(_SHA256, unique=True)
    models: Mapped[list[str]] = mapped_column(ARRAY(_NAME))
    providers: Mapped[list[str]] = mapped_column(ARRAY(String(32)))
    token_budget: Mapped[int] = mapped_column(BigInteger)
    max_output_tokens: Mapped[int | None] = mapped_column(BigInteger)
    tokens_used: Mapped[int] = mapped_column(BigInteger, default=0, server_default=text("0"))
    embeddings: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    expires_at: Mapped[datetime] = mapped_column(_TS)
    created_at: Mapped[datetime] = mapped_column(_TS, server_default=func.now())


# --------------------------------------------------------------------------- results


#: The column type of each kind of result field.
_RESULT_TYPES: Final[dict[Kind, Callable[[], Any]]] = {
    Kind.TEXT: Text,
    Kind.INT: BigInteger,
    Kind.FLOAT: Float,
    Kind.BOOL: Boolean,
    Kind.DECIMAL: lambda: Numeric(20, 8),
    Kind.JSON: JSONB,
}


def _result_columns(fields: FieldSet, required: tuple[str, ...]) -> list[Column[Any]]:
    """One column per result field (:mod:`control.results.fields`), in its order.

    The columns are the field list itself, so the stored rows, the exports and the data
    dictionary can never disagree; migrations still spell every column out.
    """
    return [
        Column(f.name, _RESULT_TYPES[f.kind](), nullable=f.name not in required) for f in fields
    ]


#: One run's ``run_result`` record (derived data: rebuilt from the evidence at any time).
#: Written when the run is finished and labelled, and again when the metrics or the
#: price table change (``control.results.materialise``).
RUN_RESULTS: Final = Table(
    "run_results",
    Base.metadata,
    *_result_columns(RUN_FIELDS, ("run_id", "campaign_id", "metrics_version")),
    Column("materialised_at", _TS, nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("run_id"),
    ForeignKeyConstraint(["run_id"], ["runs.run_id"]),
    Index("ix_run_results_cell", "campaign_id", "tool", "model", "target", "arm"),
)

#: Each model call's ``call_result`` record; removed with its run's record.
CALL_RESULTS: Final = Table(
    "call_results",
    Base.metadata,
    *_result_columns(CALL_FIELDS, ("run_id", "seq", "metrics_version")),
    PrimaryKeyConstraint("run_id", "seq"),
    ForeignKeyConstraint(["run_id"], ["run_results.run_id"], ondelete="CASCADE"),
)

#: The materialised statistics of one cell: its row of ``cells.csv`` (``stats``), kept
#: current as its runs finish. A full recompute from the evidence must give the same.
CELL_STATS: Final = Table(
    "cell_stats",
    Base.metadata,
    Column("campaign_id", _ID, nullable=False),
    Column("tool", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("target", Text, nullable=False),
    Column("arm", Text, nullable=False),
    Column("metrics_version", _VERSION, nullable=False),
    Column("runs", BigInteger, nullable=False),
    Column("counted", BigInteger, nullable=False),
    Column("pending", BigInteger, nullable=False),
    Column("stats", JSONB, nullable=False),
    Column("updated_at", _TS, nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("campaign_id", "tool", "model", "target", "arm"),
    ForeignKeyConstraint(["campaign_id"], ["experiments.experiment_id"]),
)
