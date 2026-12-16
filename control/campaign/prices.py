"""The versioned price table: what each model snapshot costs (``experiments/prices.yaml``).

Prices change more often than campaigns, so they live in their own file with a
``version``, and each wave records the version and the file's sha256 it was costed
with. The file is the one the results package prices calls with (M3 Task 8), in the
same format, so a single file serves the plan, the spend caps and the results::

    version: "2026-12-15"
    currency: USD
    unit: per_million_tokens
    models:
      claude-example-20261001:
        provider: anthropic     # anthropic, openai or gemini
        input: 3.00             # uncached prompt tokens
        output: 15.00           # generated tokens, thinking included
        cache_read: 0.30        # prompt tokens read from a cache (default 0)
        cache_write: 3.75       # prompt tokens written to a cache (default 0)

Every model is a dated snapshot (one entry each, never an alias). The campaign planner
uses it for its estimates and to hold the spend caps. A model with no entry has no
price: a campaign with a dollar cap that would run it is blocked, because the cap could
not be kept.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from control.core.yaml_loader import UniqueKeyLoader
from control.gateway.policy import Provider
from control.runner.experiment import LABEL_PATTERN

__all__ = ["MTOK", "PRICES_FILE", "ModelPrice", "PriceTable", "PricedTable"]

#: Tokens per priced unit (prices are per million tokens).
MTOK: Final = 1_000_000
#: Where the price table lives in the tree.
PRICES_FILE: Final = "experiments/prices.yaml"
#: Largest price table read (the results package reads up to the same size).
MAX_PRICES_BYTES: Final = 1024 * 1024
#: The highest price per million tokens believed; anything above is a typo.
MAX_PRICE: Final = 10_000


def _no_bool(value: Any) -> Any:
    """YAML reads ``yes`` and ``true`` as booleans; a price is never one."""
    if isinstance(value, bool):
        raise ValueError("a price is a number, not a boolean")
    return value


Dollars = Annotated[
    float, BeforeValidator(_no_bool), Field(ge=0, le=MAX_PRICE, allow_inf_nan=False)
]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelPrice(_Frozen):
    """One model snapshot's list price in US dollars per million tokens."""

    provider: Provider
    input: Dollars
    output: Dollars
    cache_read: Dollars = 0.0
    cache_write: Dollars = 0.0

    @property
    def dearer_per_mtok(self) -> float:
        """The highest price any one token can have: a token's worst case."""
        return max(self.input, self.output, self.cache_read, self.cache_write)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """What ``input_tokens`` in and ``output_tokens`` out cost, in dollars, with
        every input token priced as uncached (the upper end when caching was used)."""
        return (input_tokens * self.input + output_tokens * self.output) / MTOK

    def worst_case(self, tokens: int) -> float:
        """The most ``tokens`` can cost, not knowing how they split (dollars)."""
        return tokens * self.dearer_per_mtok / MTOK


class PriceTable(_Frozen):
    """The whole price table."""

    version: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    currency: Literal["USD"] = "USD"
    unit: Literal["per_million_tokens"] = "per_million_tokens"
    models: dict[Annotated[str, StringConstraints(pattern=LABEL_PATTERN)], ModelPrice] = Field(
        default_factory=dict
    )

    @model_validator(mode="before")
    @classmethod
    def _models_may_be_empty(cls, data: Any) -> Any:
        """``models:`` with nothing under it (YAML's null) is an empty table."""
        if isinstance(data, dict) and data.get("models", {}) is None:
            return {**data, "models": {}}
        return data

    @model_validator(mode="after")
    def _snapshots(self) -> Self:
        for model, price in self.models.items():
            if price.provider.floating(model):
                raise ValueError(
                    f"{model} is a floating alias at {price.provider.value}: price the dated "
                    "snapshot"
                )
        return self

    def price(self, model: str) -> ModelPrice | None:
        return self.models.get(model)


@dataclass(frozen=True, slots=True)
class PricedTable:
    """A price table as read from its file, with the file's sha256."""

    table: PriceTable
    sha256: str
    ref: str

    @property
    def version(self) -> str:
        return self.table.version

    @classmethod
    def parse(cls, data: bytes, ref: str = PRICES_FILE) -> Self:
        """Check the table's bytes (``ValueError`` if they are not a price table)."""
        if len(data) > MAX_PRICES_BYTES:
            raise ValueError(f"price table {ref}: larger than {MAX_PRICES_BYTES} bytes")
        try:
            doc = yaml.load(data.decode("utf-8"), Loader=UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass
            table = PriceTable.model_validate(doc)
        except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
            raise ValueError(f"price table {ref}: {exc}") from None
        return cls(table, hashlib.sha256(data).hexdigest(), ref)

    @classmethod
    def read(cls, root: Path, ref: str = PRICES_FILE) -> Self:
        """Read and check the table at ``ref`` under ``root`` (``ValueError`` if bad)."""
        path = root / ref
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"price table {ref}: not a regular file under {root}")
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"price table {ref}: lies outside {root}")
            with path.open("rb") as fh:
                data = fh.read(MAX_PRICES_BYTES + 1)
        except OSError as exc:
            raise ValueError(f"price table {ref}: cannot read it: {exc}") from None
        return cls.parse(data, ref)
