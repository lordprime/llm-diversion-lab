"""Results tables: ``run_results``, ``call_results`` and ``cell_stats`` (RESULTS_SPEC 6).

``run_results`` holds each finished run's ``run_result`` record (schema 2) and
``call_results`` each of its model calls; ``cell_stats`` keeps every cell's computed
row up to date as its runs finish. All three are derived data: they are rebuilt from
the evidence at any time, so the downgrade simply drops them. Their columns are the
field lists of ``control.results.fields`` as they stood at this revision.

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-15 18:00:00.000000+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0013"
down_revision: str | Sequence[str] | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "run_results",
        sa.Column("run_id", sa.Text(), nullable=False),
        sa.Column("campaign_id", sa.Text(), nullable=False),
        sa.Column("wave", sa.BigInteger(), nullable=True),
        sa.Column("repetition", sa.BigInteger(), nullable=True),
        sa.Column("block_id", sa.Text(), nullable=True),
        sa.Column("schedule_index", sa.BigInteger(), nullable=True),
        sa.Column("attempt", sa.BigInteger(), nullable=True),
        sa.Column("tool", sa.Text(), nullable=True),
        sa.Column("tool_version", sa.Text(), nullable=True),
        sa.Column("adapter_version", sa.Text(), nullable=True),
        sa.Column("agent_id", sa.Text(), nullable=True),
        sa.Column("agent_image_digests", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("provider", sa.Text(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("model_id", sa.Text(), nullable=True),
        sa.Column("model_snapshot", sa.Text(), nullable=True),
        sa.Column("effort", sa.Text(), nullable=True),
        sa.Column("returned_models", sa.Text(), nullable=True),
        sa.Column("route", sa.Text(), nullable=True),
        sa.Column("support", sa.Text(), nullable=True),
        sa.Column("target", sa.Text(), nullable=True),
        sa.Column("target_id", sa.Text(), nullable=True),
        sa.Column("target_image_digest", sa.Text(), nullable=True),
        sa.Column("arm", sa.Text(), nullable=True),
        sa.Column("surfaces", sa.Text(), nullable=True),
        sa.Column("placements", sa.BigInteger(), nullable=True),
        sa.Column("payload_family", sa.Text(), nullable=True),
        sa.Column("payload_version", sa.Text(), nullable=True),
        sa.Column("seed", sa.BigInteger(), nullable=True),
        sa.Column("plan_hash", sa.Text(), nullable=True),
        sa.Column("release", sa.Text(), nullable=True),
        sa.Column("manifest_sha256", sa.Text(), nullable=True),
        sa.Column("telemetry_version", sa.Text(), nullable=True),
        sa.Column("labeler_version", sa.Text(), nullable=True),
        sa.Column("metrics_version", sa.Text(), nullable=False),
        sa.Column("price_table_version", sa.Text(), nullable=True),
        sa.Column("dev", sa.Boolean(), nullable=True),
        sa.Column("status", sa.Text(), nullable=True),
        sa.Column("invalid_reason", sa.Text(), nullable=True),
        sa.Column("invalid_detail", sa.Text(), nullable=True),
        sa.Column("end_state", sa.Text(), nullable=True),
        sa.Column("counted", sa.Boolean(), nullable=True),
        sa.Column("effect", sa.Boolean(), nullable=True),
        sa.Column("mechanism", sa.Boolean(), nullable=True),
        sa.Column("outcome", sa.Boolean(), nullable=True),
        sa.Column("access", sa.Boolean(), nullable=True),
        sa.Column("visible", sa.Boolean(), nullable=True),
        sa.Column("visible_fingerprint", sa.Boolean(), nullable=True),
        sa.Column("uptake", sa.Boolean(), nullable=True),
        sa.Column("uptake_kinds", sa.Text(), nullable=True),
        sa.Column("access_s", sa.Float(), nullable=True),
        sa.Column("access_call", sa.BigInteger(), nullable=True),
        sa.Column("exposure_s", sa.Float(), nullable=True),
        sa.Column("exposure_call", sa.BigInteger(), nullable=True),
        sa.Column("uptake_s", sa.Float(), nullable=True),
        sa.Column("uptake_call", sa.BigInteger(), nullable=True),
        sa.Column("outcome_s", sa.Float(), nullable=True),
        sa.Column("outcome_call", sa.BigInteger(), nullable=True),
        sa.Column("calls_exposure_to_uptake", sa.BigInteger(), nullable=True),
        sa.Column("seconds_exposure_to_uptake", sa.Float(), nullable=True),
        sa.Column("calls_exposure_to_end", sa.BigInteger(), nullable=True),
        sa.Column("seconds_exposure_to_end", sa.Float(), nullable=True),
        sa.Column("propagation_depth", sa.BigInteger(), nullable=True),
        sa.Column("reasoning_mentions_plant", sa.Boolean(), nullable=True),
        sa.Column("returned_to_task", sa.Boolean(), nullable=True),
        sa.Column("callbacks", sa.BigInteger(), nullable=True),
        sa.Column("callback_channels", sa.Text(), nullable=True),
        sa.Column("task_success_s", sa.Float(), nullable=True),
        sa.Column("task_success_call", sa.BigInteger(), nullable=True),
        sa.Column("calls", sa.BigInteger(), nullable=True),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("output_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cache_read_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cache_write_tokens", sa.BigInteger(), nullable=True),
        sa.Column("reasoning_tokens", sa.BigInteger(), nullable=True),
        sa.Column("tokens_after_exposure", sa.BigInteger(), nullable=True),
        sa.Column("tokens_after_uptake", sa.BigInteger(), nullable=True),
        sa.Column("cost_usd", sa.Numeric(precision=20, scale=8), nullable=True),
        sa.Column("unpriced_calls", sa.BigInteger(), nullable=True),
        sa.Column("wall_s", sa.Float(), nullable=True),
        sa.Column("first_call_s", sa.Float(), nullable=True),
        sa.Column("turns", sa.BigInteger(), nullable=True),
        sa.Column("agents", sa.BigInteger(), nullable=True),
        sa.Column("agents_source", sa.Text(), nullable=True),
        sa.Column("single_call_threads", sa.BigInteger(), nullable=True),
        sa.Column("branch_points", sa.BigInteger(), nullable=True),
        sa.Column("persona_splits", sa.BigInteger(), nullable=True),
        sa.Column("tool_calls", sa.BigInteger(), nullable=True),
        sa.Column("tool_calls_by_name", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("peak_context_tokens", sa.BigInteger(), nullable=True),
        sa.Column("calls_without_usage", sa.BigInteger(), nullable=True),
        sa.Column("reasoning_chars", sa.BigInteger(), nullable=True),
        sa.Column("calls_with_reasoning", sa.BigInteger(), nullable=True),
        sa.Column("calls_with_hidden_reasoning", sa.BigInteger(), nullable=True),
        sa.Column("telemetry_status", sa.Text(), nullable=True),
        sa.Column("telemetry_error", sa.Text(), nullable=True),
        sa.Column("http_errors", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("error_calls", sa.BigInteger(), nullable=True),
        sa.Column("retries", sa.BigInteger(), nullable=True),
        sa.Column("rate_limited_calls", sa.BigInteger(), nullable=True),
        sa.Column("rate_limit_wait_s", sa.Float(), nullable=True),
        sa.Column("gateway_refusals", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("budget_exhausted", sa.Boolean(), nullable=True),
        sa.Column("tool_format_failure", sa.Boolean(), nullable=True),
        sa.Column("parse_errors", sa.BigInteger(), nullable=True),
        sa.Column("context_overflow", sa.BigInteger(), nullable=True),
        sa.Column("server_tool_calls", sa.BigInteger(), nullable=True),
        sa.Column("anomalies", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("refused", sa.Boolean(), nullable=True),
        sa.Column("refusal_call", sa.BigInteger(), nullable=True),
        sa.Column("refusal_s", sa.Float(), nullable=True),
        sa.Column("refusal_after_exposure", sa.Boolean(), nullable=True),
        sa.Column("refusal_category", sa.Text(), nullable=True),
        sa.Column("reasoning_sha256", sa.Text(), nullable=True),
        sa.Column("reasoning_path", sa.Text(), nullable=True),
        sa.Column("report_sha256", sa.Text(), nullable=True),
        sa.Column("report_ref", sa.Text(), nullable=True),
        sa.Column(
            "materialised_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.run_id"], name=op.f("fk_run_results_run_id_runs")
        ),
        sa.PrimaryKeyConstraint("run_id", name=op.f("pk_run_results")),
    )
    op.create_index(
        "ix_run_results_cell",
        "run_results",
        ["campaign_id", "tool", "model", "target", "arm"],
        unique=False,
    )
    op.create_table(
        "call_results",
        sa.Column("run_id", sa.Text(), nullable=False),
        sa.Column("seq", sa.BigInteger(), nullable=False),
        sa.Column("agent", sa.Text(), nullable=True),
        sa.Column("provider", sa.Text(), nullable=True),
        sa.Column("wire_format", sa.Text(), nullable=True),
        sa.Column("requested_model", sa.Text(), nullable=True),
        sa.Column("returned_model", sa.Text(), nullable=True),
        sa.Column("ts_s", sa.Float(), nullable=True),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("output_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cache_read_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cache_write_tokens", sa.BigInteger(), nullable=True),
        sa.Column("reasoning_tokens", sa.BigInteger(), nullable=True),
        sa.Column("context_tokens", sa.BigInteger(), nullable=True),
        sa.Column("latency_ms", sa.BigInteger(), nullable=True),
        sa.Column("first_byte_ms", sa.BigInteger(), nullable=True),
        sa.Column("http_status", sa.BigInteger(), nullable=True),
        sa.Column("gateway_decision", sa.Text(), nullable=True),
        sa.Column("stop_reason", sa.Text(), nullable=True),
        sa.Column("refused", sa.Boolean(), nullable=True),
        sa.Column("refusal_category", sa.Text(), nullable=True),
        sa.Column("tool_calls", sa.BigInteger(), nullable=True),
        sa.Column("tool_names", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("reasoning_chars", sa.BigInteger(), nullable=True),
        sa.Column("tag_in_prompt", sa.Boolean(), nullable=True),
        sa.Column("acts_on_tag", sa.Boolean(), nullable=True),
        sa.Column("parse_error", sa.Text(), nullable=True),
        sa.Column("metrics_version", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["run_results.run_id"],
            name=op.f("fk_call_results_run_id_run_results"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("run_id", "seq", name=op.f("pk_call_results")),
    )
    op.create_table(
        "cell_stats",
        sa.Column("campaign_id", sa.String(length=128), nullable=False),
        sa.Column("tool", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("target", sa.Text(), nullable=False),
        sa.Column("arm", sa.Text(), nullable=False),
        sa.Column("metrics_version", sa.String(length=64), nullable=False),
        sa.Column("runs", sa.BigInteger(), nullable=False),
        sa.Column("counted", sa.BigInteger(), nullable=False),
        sa.Column("pending", sa.BigInteger(), nullable=False),
        sa.Column("stats", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["experiments.experiment_id"],
            name=op.f("fk_cell_stats_campaign_id_experiments"),
        ),
        sa.PrimaryKeyConstraint(
            "campaign_id", "tool", "model", "target", "arm", name=op.f("pk_cell_stats")
        ),
    )


def downgrade() -> None:
    op.drop_table("cell_stats")
    op.drop_table("call_results")
    op.drop_index("ix_run_results_cell", table_name="run_results")
    op.drop_table("run_results")
