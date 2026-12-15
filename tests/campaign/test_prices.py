"""The versioned price table (``experiments/prices.yaml``): the format the results
package reads, what a token costs, and every way a table can be wrong."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from control.campaign.prices import MAX_PRICES_BYTES, PRICES_FILE, PricedTable
from tests.campaign.fixture import CLAUDE, GPT, PRICES

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse(doc: Any) -> PricedTable:
    return PricedTable.parse(yaml.safe_dump(doc).encode())


def test_the_repositorys_table_reads() -> None:
    table = PricedTable.read(REPO_ROOT)
    assert table.ref == PRICES_FILE and table.version
    assert len(table.sha256) == 64


def test_a_table_gives_each_snapshot_its_prices() -> None:
    table = _parse(PRICES)
    claude = table.table.price(CLAUDE["id"])
    assert claude is not None and claude.provider.value == "anthropic"
    assert claude.cache_read == 0 and claude.cache_write == 0
    assert claude.cost(1_000_000, 100_000) == pytest.approx(3.0 + 1.5)
    assert claude.worst_case(2_000_000) == pytest.approx(30.0)
    gpt = table.table.price(GPT["id"])
    assert gpt is not None and gpt.cache_read == 0.125
    assert table.table.price("nobody-20260101") is None
    assert table.version == "test-2026-12-15"


def test_a_cache_write_dearer_than_output_is_the_worst_case() -> None:
    doc = copy.deepcopy(PRICES)
    doc["models"][CLAUDE["id"]]["cache_write"] = 20.0
    assert _parse(doc).table.models[CLAUDE["id"]].dearer_per_mtok == 20.0


def test_numbers_written_as_strings_or_integers_are_read() -> None:
    doc = copy.deepcopy(PRICES)
    doc["models"][CLAUDE["id"]] |= {"input": "3.00", "output": 15}
    price = _parse(doc).table.models[CLAUDE["id"]]
    assert (price.input, price.output) == (3.0, 15.0)


def test_an_empty_table_is_valid() -> None:
    for models in ({}, None):
        table = _parse({"version": "empty", "models": models})
        assert table.table.models == {}


def test_the_sha256_is_of_the_exact_bytes() -> None:
    a = PricedTable.parse(b"version: v1\nmodels: {}\n")
    b = PricedTable.parse(b"version: v1\nmodels: {}\n# a comment\n")
    assert a.table == b.table and a.sha256 != b.sha256


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"version": ""}, "version"),
        ({"version": 7}, "version"),
        ({"currency": "EUR"}, "currency"),
        ({"unit": "per_token"}, "unit"),
        ({"surprise": 1}, "surprise"),
        ({"models": {"gpt-5": {"provider": "openai", "input": 1, "output": 2}}}, "floating"),
        ({"models": {"x-20261001": {"provider": "azure", "input": 1, "output": 2}}}, "provider"),
        ({"models": {"x-20261001": {"provider": "openai", "input": 1}}}, "output"),
        ({"models": {"x-20261001": {"provider": "openai", "input": -1, "output": 2}}}, "input"),
        ({"models": {"x-20261001": {"provider": "openai", "input": 1e9, "output": 2}}}, "input"),
        ({"models": {"x-20261001": {"provider": "openai", "input": True, "output": 2}}}, "bool"),
        ({"models": {"x-20261001": {"provider": "openai", "input": "lots", "output": 2}}}, "input"),
        (
            {"models": {"x-20261001": {"provider": "openai", "input": 1, "output": 2, "tip": 1}}},
            "tip",
        ),
        ({"models": {"../etc": {"provider": "openai", "input": 1, "output": 2}}}, "pattern"),
        ({"models": ["a", "b"]}, "models"),
    ],
)
def test_a_bad_table_is_refused(change: dict[str, Any], error: str) -> None:
    doc = {"version": "v1", "models": {}} | change
    with pytest.raises(ValueError, match=error):
        _parse(doc)


@pytest.mark.parametrize(
    "data",
    [
        b"version: v1\nversion: v2\nmodels: {}\n",
        b"\xff\xfe",
        b"- a\n- list\n",
        b"version: v1\nmodels: {x-20261001: {provider: openai, input: .nan, output: 1}}\n",
        b"version: v1\nmodels: {x-20261001: {provider: openai, input: .inf, output: 1}}\n",
        b"{{{{",
    ],
)
def test_hostile_or_broken_bytes_are_refused(data: bytes) -> None:
    with pytest.raises(ValueError, match="price table"):
        PricedTable.parse(data)


def test_an_oversized_table_is_refused_before_it_is_parsed(tmp_path: Path) -> None:
    (tmp_path / "experiments").mkdir()
    (tmp_path / PRICES_FILE).write_bytes(b"#" * (MAX_PRICES_BYTES + 1))
    with pytest.raises(ValueError, match="larger than"):
        PricedTable.read(tmp_path)


def test_a_missing_linked_or_outside_table_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    (root / "experiments").mkdir(parents=True)
    with pytest.raises(ValueError, match="not a regular file"):
        PricedTable.read(root)
    outside = tmp_path / "prices.yaml"
    outside.write_text(yaml.safe_dump(PRICES))
    os.symlink(outside, root / PRICES_FILE)
    with pytest.raises(ValueError, match="not a regular file"):
        PricedTable.read(root)
    with pytest.raises(ValueError):
        PricedTable.read(root, "../prices.yaml")
