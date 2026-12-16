"""A table of named cells, rendered as CSV, Markdown or Parquet, safely and always the same
way.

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

Parquet (:meth:`Table.parquet`) is for the large tables of the results package: the
columns are typed from :class:`~control.results.fields.Kind` (money as an exact decimal,
counts by name as the same compact JSON text as the CSV), compressed with zstd, and the
same rows give the same bytes for the same pyarrow version.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any, Final

from control.results.fields import Kind

__all__ = ["FORMATS", "Table"]

FORMATS: Final = ("csv", "md")

#: Cell starts a spreadsheet would read as a formula.
_FORMULA_START: Final = ("=", "+", "-", "@", "\t", "\r")
_LINE_BREAKS: Final = re.compile(r"\r\n|\r|\n")
#: Money in Parquet: the same 20 digits, 8 after the point, as the Postgres column.
_DECIMAL_PRECISION: Final = 20
_DECIMAL_SCALE: Final = 8
_DECIMAL_QUANTUM: Final = Decimal(1).scaleb(-_DECIMAL_SCALE)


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

    def parquet(self, kinds: Mapping[str, Kind]) -> bytes:
        """The table as a Parquet file, each column typed by its kind.

        ``kinds`` names the kind of every column (a field list gives it); a column
        without one is refused rather than guessed. Text is written as it is: Parquet is
        read by analysis tools, not opened as a spreadsheet, so no formula guard.
        """
        import pyarrow as pa  # heavy: only the package's large tables need it
        import pyarrow.parquet as pq

        missing = [c for c in self._columns if c not in kinds]
        if missing:
            raise ValueError(f"no kind for the columns {missing}")
        types: Mapping[Kind, tuple[Any, Callable[[Any], Any]]] = {
            Kind.TEXT: (pa.string(), str),
            Kind.INT: (pa.int64(), int),
            Kind.FLOAT: (pa.float64(), float),
            Kind.BOOL: (pa.bool_(), bool),
            Kind.DECIMAL: (
                pa.decimal128(_DECIMAL_PRECISION, _DECIMAL_SCALE),
                lambda v: Decimal(v).quantize(_DECIMAL_QUANTUM),
            ),
            Kind.JSON: (
                pa.string(),
                lambda v: json.dumps(v, sort_keys=True, separators=(",", ":")),
            ),
        }
        arrays = []
        for name in self._columns:
            arrow_type, convert = types[kinds[name]]
            values = [None if row[name] is None else convert(row[name]) for row in self._rows]
            arrays.append(pa.array(values, type=arrow_type))
        table = pa.Table.from_arrays(arrays, names=list(self._columns))
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression="zstd", write_statistics=True)
        return bytes(sink.getvalue().to_pybytes())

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
