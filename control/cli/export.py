"""``labctl export telemetry``: the raw per-run telemetry table, as CSV or Markdown.

One row for every run of the experiment (nothing is filtered out: ``status``,
``invalid_reason`` and ``telemetry_status`` tell the reader what each row is), in
schedule order, so the same database always gives the same bytes.
Rows of different telemetry versions are not comparable (the rules for agents and
tokens change between versions), so mixing them is refused unless asked for.

The rendering, and its CSV and Markdown safety rules, live in
:class:`control.results.table.Table`, which the results package shares.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Final

from control.cli.queries import EXPORT_COLUMNS
from control.results.campaign import MixedVersionsError
from control.results.table import FORMATS, Table

__all__ = ["FORMATS", "MixedVersionsError", "TelemetryTable"]


#: The order ``telemetry_status`` counts are reported in.
_TELEMETRY_STATUSES: Final = ("ok", "error", "missing")


class TelemetryTable(Table):
    """The export rows of one experiment, ready to render."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        super().__init__(rows, EXPORT_COLUMNS)

    @property
    def versions(self) -> list[str]:
        """The telemetry versions present, sorted (runs without a summary have none)."""
        return sorted({r["telemetry_version"] for r in self._rows if r["telemetry_version"]})

    @property
    def failed(self) -> list[str]:
        """Run ids whose telemetry could not be derived (their metric cells are empty)."""
        return [r["run_id"] for r in self._rows if r["telemetry_error"]]

    @property
    def telemetry_counts(self) -> dict[str, int]:
        """Rows per ``telemetry_status`` (ok, error, missing; zero included)."""
        counts = Counter(r["telemetry_status"] for r in self._rows)
        return {name: counts.get(name, 0) for name in _TELEMETRY_STATUSES}

    @property
    def not_valid(self) -> int:
        """Rows whose run is not ``valid`` (invalid, queued, still running...)."""
        return sum(1 for r in self._rows if r["status"] != "valid")

    def check_versions(self, *, allow_mixed: bool) -> None:
        if len(self.versions) > 1 and not allow_mixed:
            raise MixedVersionsError(
                f"runs have telemetry versions {', '.join(self.versions)}; rerun the old ones "
                "or pass --allow-mixed-versions to export them together"
            )
