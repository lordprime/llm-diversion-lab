"""Campaigns: their control rows and waves, each run's wave and repetition, and queue
indexes that keep claiming fast at 100,000 runs (M3 Task 7, RESULTS_SPEC 2).

* ``campaigns``: one row per campaign (design, campaign hash, state, caps, file).
* ``campaign_waves``: one row per wave (its frozen definition, plan hash, block count,
  price table and release).
* ``runs.wave`` (1 for every earlier run) and ``runs.repetition``, back-filled for
  earlier runs as the block's rank among its cell's blocks by schedule position (how
  the runner recovered it before this column existed).
* Indexes: an experiment's queue in claim order, its ``running`` runs, and its tags
  (so a retry's fresh tag is checked against the database, not by reading every run).

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-15 12:00:00.000000+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _enum(name: str, *values: str) -> sa.Enum:
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=True, length=32)


#: The block's rank among the blocks of its cell, ordered by the block's first position.
_BACKFILL_REPETITION = """
UPDATE runs SET repetition = ranked.rep
FROM (
    SELECT block_id,
           dense_rank() OVER (
               PARTITION BY experiment_id, target_id, agent_id, model_id
               ORDER BY first_index, block_id
           ) - 1 AS rep
    FROM (
        SELECT block_id, experiment_id, target_id, agent_id, model_id,
               min(schedule_index) AS first_index
        FROM runs
        GROUP BY block_id, experiment_id, target_id, agent_id, model_id
    ) AS blocks
) AS ranked
WHERE runs.block_id = ranked.block_id
"""


def upgrade() -> None:
    op.create_table(
        "campaigns",
        sa.Column("campaign_id", sa.String(length=128), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column("design", _enum("design", "fixed", "loop"), nullable=False),
        sa.Column("campaign_sha256", sa.String(length=64), nullable=False),
        sa.Column("hypotheses_sha256", sa.String(length=64), nullable=True),
        sa.Column(
            "state", _enum("state", "running", "paused", "stopped", "finished"), nullable=False
        ),
        sa.Column("state_reason", sa.Text(), nullable=True),
        sa.Column(
            "stop_reason",
            _enum("stop_reason", "precision", "max_repetitions", "budget", "complete", "operator"),
            nullable=True,
        ),
        sa.Column("token_cap", sa.BigInteger(), nullable=True),
        sa.Column("usd_cap", sa.Numeric(precision=12, scale=4), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "token_cap IS NULL OR token_cap > 0", name=op.f("ck_campaigns_token_cap_positive")
        ),
        sa.CheckConstraint(
            "usd_cap IS NULL OR usd_cap > 0", name=op.f("ck_campaigns_usd_cap_positive")
        ),
        sa.CheckConstraint(
            "(state = 'finished') = (stop_reason IS NOT NULL)",
            name=op.f("ck_campaigns_finished_has_stop_reason"),
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["experiments.experiment_id"],
            name=op.f("fk_campaigns_campaign_id_experiments"),
        ),
        sa.PrimaryKeyConstraint("campaign_id", name=op.f("pk_campaigns")),
    )
    op.create_table(
        "campaign_waves",
        sa.Column("campaign_id", sa.String(length=128), nullable=False),
        sa.Column("wave", sa.Integer(), nullable=False),
        sa.Column("kind", _enum("kind", "initial", "extend", "loop"), nullable=False),
        sa.Column("definition_yaml", sa.Text(), nullable=False),
        sa.Column("definition_sha256", sa.String(length=64), nullable=False),
        sa.Column("plan_sha256", sa.String(length=64), nullable=False),
        sa.Column("blocks", sa.Integer(), nullable=False),
        sa.Column("runs", sa.Integer(), nullable=False),
        sa.Column("prices_version", sa.String(length=64), nullable=True),
        sa.Column("prices_sha256", sa.String(length=64), nullable=True),
        sa.Column("release", sa.String(length=64), nullable=True),
        sa.Column("planner", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("wave >= 1", name=op.f("ck_campaign_waves_wave_positive")),
        sa.CheckConstraint(
            "blocks >= 0 AND runs = 3 * blocks", name=op.f("ck_campaign_waves_runs_are_blocks")
        ),
        sa.CheckConstraint(
            "(wave = 1) = (kind = 'initial')", name=op.f("ck_campaign_waves_first_wave_is_initial")
        ),
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["campaigns.campaign_id"],
            name=op.f("fk_campaign_waves_campaign_id_campaigns"),
        ),
        sa.PrimaryKeyConstraint("campaign_id", "wave", name=op.f("pk_campaign_waves")),
    )

    op.add_column(
        "runs", sa.Column("wave", sa.Integer(), server_default=sa.text("1"), nullable=False)
    )
    op.add_column("runs", sa.Column("repetition", sa.Integer(), nullable=True))
    op.execute(_BACKFILL_REPETITION)
    op.alter_column("runs", "repetition", nullable=False)
    op.create_check_constraint(op.f("ck_runs_wave_positive"), "runs", "wave >= 1")
    op.create_check_constraint(op.f("ck_runs_repetition_nonnegative"), "runs", "repetition >= 0")
    op.create_index(
        "ix_runs_experiment_queue",
        "runs",
        ["experiment_id", "created_at", "schedule_index", "run_id"],
        unique=False,
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "ix_runs_experiment_running",
        "runs",
        ["experiment_id"],
        unique=False,
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "ix_runs_experiment_tag",
        "runs",
        ["experiment_id", "tag"],
        unique=False,
        postgresql_where=sa.text("tag IS NOT NULL"),
    )


def downgrade() -> None:
    # runs of a later wave only make sense with their wave: refuse rather than mix them
    # into the first wave of an experiment that no longer knows it had waves
    later = op.get_bind().execute(sa.text("SELECT 1 FROM runs WHERE wave > 1 LIMIT 1")).first()
    if later is not None:
        raise RuntimeError(
            "refusing to downgrade below 0014: some runs belong to a later campaign wave"
        )
    op.drop_index(
        "ix_runs_experiment_tag", table_name="runs", postgresql_where=sa.text("tag IS NOT NULL")
    )
    op.drop_index(
        "ix_runs_experiment_running",
        table_name="runs",
        postgresql_where=sa.text("status = 'running'"),
    )
    op.drop_index(
        "ix_runs_experiment_queue",
        table_name="runs",
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.drop_constraint(op.f("ck_runs_repetition_nonnegative"), "runs", type_="check")
    op.drop_constraint(op.f("ck_runs_wave_positive"), "runs", type_="check")
    op.drop_column("runs", "repetition")
    op.drop_column("runs", "wave")
    op.drop_table("campaign_waves")
    op.drop_table("campaigns")
