"""The price table: what parses, what is refused, and what each call costs."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from control.results.prices import PRICES_FILE, PricedUsage, PriceError, PriceTable

REPO = Path(__file__).resolve().parents[2]
TABLE = b"""
version: "2026-12-15"
currency: USD
unit: per_million_tokens
models:
  claude-x-20261001:
    provider: anthropic
    input: 3
    output: 15
    cache_read: 0.30
    cache_write: 3.75
  gpt-x-2026-10-01:
    provider: openai
    input: "1.25"
    output: 10
    cache_read: 0.125
"""


@pytest.fixture
def table() -> PriceTable:
    return PriceTable.parse(TABLE)


def _usage(model: str, fmt: str, provider: str | None, **tokens: int | None) -> PricedUsage:
    return PricedUsage(
        model=model,
        provider=provider,
        wire_format=fmt,
        input_tokens=tokens.get("input_tokens"),
        output_tokens=tokens.get("output_tokens"),
        cache_read_tokens=tokens.get("cache_read_tokens"),
        cache_write_tokens=tokens.get("cache_write_tokens"),
    )


def test_the_committed_table_loads() -> None:
    table = PriceTable.load(REPO / PRICES_FILE)
    assert table.version and len(table.sha256) == 64


def test_anthropic_cached_tokens_are_priced_apart(table: PriceTable) -> None:
    usage = _usage(
        "claude-x-20261001",
        "anthropic_messages",
        "anthropic",
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_tokens=2_000_000,
        cache_write_tokens=1_000_000,
    )
    # 3 + 1.5 + 0.6 + 3.75
    assert table.cost(usage) == Decimal("8.85000000")


def test_openai_cached_tokens_are_inside_the_prompt(table: PriceTable) -> None:
    usage = _usage(
        "gpt-x-2026-10-01",
        "openai_chat",
        "openai",
        input_tokens=1_000_000,
        output_tokens=1_000,
        cache_read_tokens=400_000,
    )
    # 600k x 1.25 + 400k x 0.125 + 1k x 10, per million
    assert table.cost(usage) == Decimal("0.81000000")


def test_a_cache_count_larger_than_the_prompt_never_goes_negative(table: PriceTable) -> None:
    usage = _usage(
        "gpt-x-2026-10-01", "openai_chat", None, input_tokens=10, output_tokens=0,
        cache_read_tokens=1_000,
    )  # fmt: skip
    assert table.cost(usage) == Decimal("0.00000125")


@pytest.mark.parametrize(
    "usage",
    [
        _usage("unknown-model", "openai_chat", "openai", input_tokens=1, output_tokens=1),
        _usage("gpt-x-2026-10-01", "openai_chat", "gemini", input_tokens=1, output_tokens=1),
        _usage("gpt-x-2026-10-01", "openai_chat", "openai", input_tokens=None, output_tokens=1),
        _usage("gpt-x-2026-10-01", "openai_chat", "openai", input_tokens=1, output_tokens=None),
        PricedUsage(None, None, None, 1, 1),
    ],
)
def test_what_cannot_be_priced_is_none_never_zero(table: PriceTable, usage: PricedUsage) -> None:
    assert table.cost(usage) is None


def test_the_same_tokens_always_cost_the_same(table: PriceTable) -> None:
    usage = _usage("claude-x-20261001", "anthropic_messages", "anthropic", input_tokens=7,
                   output_tokens=3)  # fmt: skip
    assert {str(table.cost(usage)) for _ in range(5)} == {"0.00006600"}


def test_an_empty_table_prices_nothing() -> None:
    empty = PriceTable.empty()
    assert empty.version == "none"
    assert empty.cost(_usage("x", "openai_chat", None, input_tokens=1, output_tokens=1)) is None


def test_to_json_names_the_version_and_models(table: PriceTable) -> None:
    assert table.to_json()["models"] == ["claude-x-20261001", "gpt-x-2026-10-01"]
    assert table.to_json()["version"] == "2026-12-15"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (b"[1, 2]", "mapping"),
        (b"version: ''\n", "needs a version"),
        (b"models: {}\n", "needs a version"),
        (b"version: v\ncurrency: EUR\n", "USD"),
        (b"version: v\nunit: per_token\n", "per_million_tokens"),
        (b"version: v\nsurprise: 1\n", "unknown keys"),
        (b"version: v\nmodels: [a]\n", "mapping of snapshot"),
        (b"version: v\nmodels:\n  m: 3\n", "must be a mapping"),
        (b"version: v\nmodels:\n  m: {input: 1, output: 1}\n", "provider"),
        (b"version: v\nmodels:\n  m: {provider: p, output: 1}\n", "number for input"),
        (b"version: v\nmodels:\n  m: {provider: p, input: -1, output: 1}\n", "between 0"),
        (b"version: v\nmodels:\n  m: {provider: p, input: 1e9, output: 1}\n", "between 0"),
        (b"version: v\nmodels:\n  m: {provider: p, input: .nan, output: 1}\n", "between 0"),
        (b"version: v\nmodels:\n  m: {provider: p, input: true, output: 1}\n", "number for"),
        (b"version: v\nmodels:\n  m: {provider: p, input: one, output: 1}\n", "not a number"),
        (b"version: v\nmodels:\n  m: {provider: p, input: 1, output: 1, x: 1}\n", "unknown"),
        (b"version: v\nmodels:\n  '': {provider: p, input: 1, output: 1}\n", "non-empty"),
        (b"version: v\nversion: w\n", "not valid YAML"),
        (b"version: [\n", "not valid YAML"),
        (b"\xff\xfe", "not valid YAML"),
        (b"version: v\nx: !!python/object/apply:os.system [id]\n", "not valid YAML"),
    ],
)
def test_a_bad_table_is_refused_with_the_reason(text: bytes, message: str) -> None:
    with pytest.raises(PriceError, match=message):
        PriceTable.parse(text)


def test_a_missing_or_huge_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PriceError, match="cannot read"):
        PriceTable.load(tmp_path / "nope.yaml")
    big = tmp_path / "big.yaml"
    big.write_bytes(b"#" * (1024 * 1024 + 1))
    with pytest.raises(PriceError, match="larger than"):
        PriceTable.load(big)


def test_the_version_and_hash_follow_the_bytes(table: PriceTable) -> None:
    other = PriceTable.parse(TABLE.replace(b"output: 15", b"output: 16"))
    assert other.version == table.version and other.sha256 != table.sha256
