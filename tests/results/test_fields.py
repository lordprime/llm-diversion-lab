"""The field lists: the records, the tables, the exports and the dictionary agree."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from control.db import tables as t
from control.results.analysis import CampaignResults, Level
from control.results.campaign import CallRecord, RunRecord
from control.results.fields import (
    CALL_FIELDS,
    GROUP_FIELDS,
    METRICS_VERSION,
    RUN_FIELDS,
    Field,
    FieldSet,
    Group,
    Kind,
    ResultsDictionary,
    Source,
)
from tests.results.fixture import fixture_campaign

DICTIONARY = Path(__file__).resolve().parents[2] / "docs" / "RESULTS_DICTIONARY.md"


def test_the_records_have_exactly_the_fields_in_order() -> None:
    assert tuple(f.name for f in dataclasses.fields(RunRecord)) == RUN_FIELDS.names
    assert tuple(f.name for f in dataclasses.fields(CallRecord)) == CALL_FIELDS.names


def test_the_tables_have_exactly_the_fields() -> None:
    run_columns = [c.name for c in t.RUN_RESULTS.columns]
    assert run_columns == [*RUN_FIELDS.names, "materialised_at"]
    assert [c.name for c in t.CALL_RESULTS.columns] == list(CALL_FIELDS.names)


@pytest.mark.parametrize("fields", [RUN_FIELDS, CALL_FIELDS, GROUP_FIELDS])
def test_every_field_is_described_and_typed(fields: FieldSet) -> None:
    for f in fields:
        assert f.description.strip() and f.description.endswith((".", ")")), f.name
        assert isinstance(f.kind, Kind) and isinstance(f.source, Source)
        assert f.name.isidentifier() and f.name == f.name.lower(), f.name


def test_every_group_row_has_exactly_the_group_fields() -> None:
    results = CampaignResults(fixture_campaign())
    for level in Level:
        for group in results.groups(level):
            assert tuple(group.row()) == GROUP_FIELDS.names


def test_a_field_named_twice_is_refused() -> None:
    twice = [Field("x", Kind.INT, Source.RUNNER, Group.KEY, "X.")] * 2
    with pytest.raises(ValueError, match="named twice"):
        FieldSet("t", "i", twice)


def test_a_field_set_reads_like_a_list() -> None:
    assert len(RUN_FIELDS) == len(RUN_FIELDS.names)
    assert "cost_usd" in RUN_FIELDS and "vibes" not in RUN_FIELDS
    assert RUN_FIELDS.get("cost_usd").unit == "USD"
    with pytest.raises(KeyError):
        RUN_FIELDS.get("vibes")


def test_the_committed_dictionary_is_the_generated_one() -> None:
    """Regenerate with ``uv run labctl results dictionary --out docs/RESULTS_DICTIONARY.md``."""
    assert DICTIONARY.read_text(encoding="utf-8") == ResultsDictionary().render()


def test_the_dictionary_documents_every_column_of_every_csv() -> None:
    text = ResultsDictionary().render()
    for fields in (RUN_FIELDS, CALL_FIELDS, GROUP_FIELDS):
        for f in fields:
            assert f"| `{f.name}` |" in text, f.name
    for level in Level:
        assert level.file in text
    assert METRICS_VERSION in text


def test_a_description_with_a_pipe_cannot_break_the_table() -> None:
    hostile = FieldSet("h", "i", [Field("x", Kind.TEXT, Source.TAP, Group.CALL, "A | b.")])
    line = next(row for row in ResultsDictionary([hostile]).render().splitlines() if "`x`" in row)
    assert "A \\| b." in line
