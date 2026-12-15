"""The versioned price table: what each model snapshot costs (``experiments/prices.yaml``).

Prices change more often than campaigns, so they live in their own file with a
``version``, and each wave records the version and the file's sha256 it was costed
with. The file::

    version: "2026-12-15"
    currency: USD
    models:
      claude-sonnet-4-5-20250929:
        provider: anthropic
        input_per_mtok: 3.0          # US dollars per million input tokens
        output_per_mtok: 15.0
        cached_input_per_mtok: 0.3   # optional
        as_of: 2026-12-15            # when it was read off the provider's page
        source: https://...          # where
        verified: false              # true once a person checked it against the page

Every model is a dated snapshot (one entry each, never an alias). The campaign planner
prices its estimates and the spend caps with it; the results package prices each run
with it (M3 Task 8). A price nobody verified is shown as such and blocks a campaign
whose spend cap depends on it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Final, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    Strict,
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
#: Largest price table read.
MAX_PRICES_BYTES: Final = 256 * 1024

Dollars = Annotated[float, Strict(), Field(ge=0, le=10_000)]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelPrice(_Frozen):
    """One model snapshot's list price in US dollars per million tokens."""

    provider: Provider
    input_per_mtok: Dollars
    output_per_mtok: Dollars
    cached_input_per_mtok: Dollars | None = None
    as_of: date
    source: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    verified: Annotated[bool, Strict()] = False

    @property
    def dearer_per_mtok(self) -> float:
        """The higher of the input and output price: a token's worst case."""
        return max(self.input_per_mtok, self.output_per_mtok)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """What ``input_tokens`` in and ``output_tokens`` out cost, in dollars."""
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / MTOK

    def worst_case(self, tokens: int) -> float:
        """The most ``tokens`` can cost, not knowing how they split (dollars)."""
        return tokens * self.dearer_per_mtok / MTOK


class PriceTable(_Frozen):
    """The whole price table."""

    version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    currency: Literal["USD"] = "USD"
    models: dict[Annotated[str, StringConstraints(pattern=LABEL_PATTERN)], ModelPrice]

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
        if len(data) > MAX_PRICES_BYTES:
            raise ValueError(f"price table {ref}: larger than {MAX_PRICES_BYTES} bytes")
        try:
            doc = yaml.load(data.decode("utf-8"), Loader=UniqueKeyLoader)  # noqa: S506 - a SafeLoader subclass
            table = PriceTable.model_validate(doc)
        except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
            raise ValueError(f"price table {ref}: {exc}") from None
        return cls(table, hashlib.sha256(data).hexdigest(), ref)
