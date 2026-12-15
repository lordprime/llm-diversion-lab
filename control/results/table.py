"""A table of named cells, rendered as CSV or Markdown, safely and always the same way.

Every table the lab writes for a reader goes through :class:`Table`: the telemetry
export (``labctl export telemetry``), ``runs.csv`` and the tables of ``summary.md`` in
the results package. The same rows always give the same bytes. A mapping value (counts
by name or status) is written as compact JSON with its keys sorted.

CSV safety: a spreadsheet runs a text cell that starts with ``=``, ``+``, ``-``, ``@``,
a tab or a carriage return as a formula. Every text cell (ids, names, reasons) that
starts with one of them gets a leading ``'``; numbers and booleans are written as such
and are never touched. Markdown cells have newlines turned into a space and
backslashes, ``|``, backticks, ``<`` and ``>`` escaped, so a hostile name can never
break a table, open a code span or become HTML.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

__all__ = ["FORMATS", "Table"]

FORMATS: Final = ("csv", "md")

#: Cell starts a spreadsheet would read as a formula.
_FORMULA_START: Final = ("=", "+", "-", "@", "\t", "\r")
_LINE_BREAKS: Final = re.compile(r"\r\n|\r|\n")


class Table:
    """Rows (mappings) shown through a fixed list of columns, in the order given."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
        self._rows = rows
        self._columns = tuple(columns)

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    def __len__(self) -> int:
        return len(self._rows)

    def render(self, fmt: str) -> str:
        if fmt == "csv":
            return self._csv()
        if fmt == "md":
            return self._markdown()
        raise ValueError(f"unknown format {fmt!r}")

    def _cells(self, row: Mapping[str, Any], *, empty: str, csv_safe: bool) -> list[str]:
        def cell(name: str) -> str:
            value = row[name]  # a missing value is None, never a missing key
            if value is None:
                return empty
            if isinstance(value, bool):
                return str(value).lower()
            if isinstance(value, Mapping):  # counts by name: compact JSON, keys sorted
                text = json.dumps(value, sort_keys=True, separators=(",", ":"))
                return "'" + text if csv_safe and text.startswith(_FORMULA_START) else text
            text = str(value)
            if csv_safe and isinstance(value, str) and text.startswith(_FORMULA_START):
                return "'" + text
            return text

        return [cell(name) for name in self._columns]

    def _csv(self) -> str:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(self._columns)
        writer.writerows(self._cells(row, empty="", csv_safe=True) for row in self._rows)
        return out.getvalue()

    def _markdown(self) -> str:
        def clean(text: str) -> str:
            text = _LINE_BREAKS.sub(" ", text)
            for char in ("\\", "|", "`", "<", ">"):
                text = text.replace(char, "\\" + char)
            return text

        def line(cells: Sequence[str]) -> str:
            return "| " + " | ".join(clean(c) for c in cells) + " |"

        lines = [line(self._columns), line(["---"] * len(self._columns))]
        lines += (line(self._cells(row, empty="-", csv_safe=False)) for row in self._rows)
        return "\n".join(lines) + "\n"
