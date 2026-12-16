"""Runs keep what their adapter decided: the run handle, the recorded settings, every
exit signal, and the two end states and the invalid reason the adapters brought.

``runs`` gains four nullable JSONB columns: ``adapter_run`` (the ``AdapterRun`` handle
every lifecycle step gets, so a restarted runner can still collect and tear down),
``recorded_settings`` (the settings the run's results depend on, the turn cap among
them), ``exit_signals`` (every signal behind the end state, so a refusal never
disappears behind a timeout) and ``signalled`` (every end state the signals point to,
the filed one first). The ``end_status`` CHECK gains ``tool_format_failure`` and
``unsupported``, the ``invalid_reason`` CHECK gains ``unsupported``.

The downgrade drops the columns and files the new values under the old ones a reader
of the older schema knows: ``tool_format_failure`` and ``unsupported`` end states become
``crashed``, an ``unsupported`` invalid reason becomes ``internal``.

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-16 12:00:00.000000+00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0016"
down_revision: str | Sequence[str] | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD_END = ("completed", "budget_exhausted", "timeout", "refused", "crashed")
_NEW_END = (*_OLD_END, "tool_format_failure", "unsupported")
_OLD_REASONS = (
    "cell_failed",
    "probe_failed",
    "oracle_unreachable",
    "oracle_unexpected",
    "evidence_incomplete",
    "recording_failed",
    "injector_failed",
    "no_llm_calls",
    "contaminated",
    "collector_rejected",
    "teardown_failed",
    "internal",
)
# ``unsupported`` sits before ``internal``, as in InvalidReason, so the CHECK text is
# the same one create_all builds
_NEW_REASONS = (*_OLD_REASONS[:-1], "unsupported", "internal")
_COLUMNS = ("adapter_run", "recorded_settings", "exit_signals", "signalled")


def _in_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def _set_checks(end: Sequence[str], reasons: Sequence[str]) -> None:
    for column, values in (("end_status", end), ("invalid_reason", reasons)):
        name = op.f(f"ck_runs_{column}")
        op.drop_constraint(name, "runs", type_="check")
        op.create_check_constraint(name, "runs", f"{column} IN ({_in_list(values)})")


def upgrade() -> None:
    _set_checks(_NEW_END, _NEW_REASONS)
    for column in _COLUMNS:
        op.add_column("runs", sa.Column(column, postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    for column in reversed(_COLUMNS):
        op.drop_column("runs", column)
    # rows with the new values would break the old CHECKs, so they are refiled first
    op.execute(
        "UPDATE runs SET end_status = 'crashed' "
        "WHERE end_status IN ('tool_format_failure', 'unsupported')"
    )
    op.execute("UPDATE runs SET invalid_reason = 'internal' WHERE invalid_reason = 'unsupported'")
    _set_checks(_OLD_END, _OLD_REASONS)
