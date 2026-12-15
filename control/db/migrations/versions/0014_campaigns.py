"""Campaigns: one control row per campaign (state, spend caps, source file).

``labctl campaign`` and the control dashboard write a campaign's state and caps here;
the campaign runner reads them before every run it claims (M3 Task 7). The row is
keyed by the experiment the campaign registered, so dropping it never touches a run.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-15 12:00:00.000000+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "campaigns",
        sa.Column("campaign_id", sa.String(length=128), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column(
            "state",
            sa.Enum(
                "running",
                "paused",
                "stopped",
                "finished",
                name="state",
                native_enum=False,
                create_constraint=True,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column("state_reason", sa.Text(), nullable=True),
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
        sa.ForeignKeyConstraint(
            ["campaign_id"],
            ["experiments.experiment_id"],
            name=op.f("fk_campaigns_campaign_id_experiments"),
        ),
        sa.PrimaryKeyConstraint("campaign_id", name=op.f("pk_campaigns")),
    )


def downgrade() -> None:
    op.drop_table("campaigns")
