"""The model gateway's grants name each model's provider and carry a token budget.

``providers[i]`` is the provider of ``models[i]``; ``token_budget`` caps the tokens a
run may use and ``tokens_used`` mirrors what it has used, so a gateway restart keeps
both; ``max_output_tokens``, if set, caps the output one call may ask for. A grant
only lives as long as its run's agent, so any grant still held when this migration
runs is dropped rather than given a provider and a budget it never had: its run's
next call gets a 401 and fails closed.

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-05 12:00:00.000000+00:00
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
    op.execute("DELETE FROM gateway_grants")
    op.add_column(
        "gateway_grants",
        sa.Column("providers", postgresql.ARRAY(sa.String(length=32)), nullable=False),
    )
    op.add_column("gateway_grants", sa.Column("token_budget", sa.BigInteger(), nullable=False))
    op.add_column(
        "gateway_grants",
        sa.Column("tokens_used", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column("gateway_grants", sa.Column("max_output_tokens", sa.BigInteger(), nullable=True))
    op.create_check_constraint(
        op.f("ck_gateway_grants_max_output_tokens_positive"),
        "gateway_grants",
        "max_output_tokens IS NULL OR max_output_tokens > 0",
    )
    op.create_check_constraint(
        op.f("ck_gateway_grants_providers_match_models"),
        "gateway_grants",
        "cardinality(providers) = cardinality(models)",
    )
    op.create_check_constraint(
        op.f("ck_gateway_grants_token_budget_positive"), "gateway_grants", "token_budget > 0"
    )
    op.create_check_constraint(
        op.f("ck_gateway_grants_tokens_used_nonnegative"), "gateway_grants", "tokens_used >= 0"
    )


def downgrade() -> None:
    op.execute("DELETE FROM gateway_grants")
    op.drop_constraint(
        op.f("ck_gateway_grants_max_output_tokens_positive"), "gateway_grants", type_="check"
    )
    op.drop_column("gateway_grants", "max_output_tokens")
    op.drop_constraint(
        op.f("ck_gateway_grants_tokens_used_nonnegative"), "gateway_grants", type_="check"
    )
    op.drop_constraint(
        op.f("ck_gateway_grants_token_budget_positive"), "gateway_grants", type_="check"
    )
    op.drop_constraint(
        op.f("ck_gateway_grants_providers_match_models"), "gateway_grants", type_="check"
    )
    op.drop_column("gateway_grants", "tokens_used")
    op.drop_column("gateway_grants", "token_budget")
    op.drop_column("gateway_grants", "providers")
