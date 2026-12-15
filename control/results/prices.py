"""The versioned price table, ``experiments/prices.yaml``, and what a call cost.

The file names a ``version`` and, per dated model snapshot, its provider and its prices
in US dollars per million tokens::

    version: "2026-12-15"
    models:
      claude-example-20261001:
        provider: anthropic
        input: 3.00
        output: 15.00
        cache_read: 0.30
        cache_write: 3.75

Only snapshots are priced, never aliases, so a price always belongs to the exact model
that answered. Money is :class:`~decimal.Decimal` throughout, so the same tokens always
cost the same, to the last digit.

How a call is priced (:meth:`PriceTable.cost`) follows how each wire format reports
usage (see :class:`control.telemetry.model.CallTelemetry`):

* Anthropic reports cached prompt tokens apart from ``input_tokens``: the cost is
  ``input`` x input + ``cache_read`` x cache_read + ``cache_write`` x cache_write +
  ``output`` x output;
* OpenAI and Gemini count cached tokens inside the prompt: the cached part is priced at
  the cache-read price and the rest at the input price.

Thinking tokens are part of ``output_tokens`` everywhere and are billed as output. A
call is not priced (``None``) when its snapshot has no entry, its provider does not
match the entry, or it reported no usage; the results count those calls instead of
guessing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final

import yaml

from control.core.yaml_loader import UniqueKeyLoader

__all__ = ["PRICES_FILE", "ModelPrice", "PriceError", "PriceTable", "PricedUsage"]

#: The price table, relative to the release tree (and the repository root).
PRICES_FILE: Final = Path("experiments/prices.yaml")
#: Prices are per this many tokens.
_PER: Final = Decimal(1_000_000)
#: Costs are kept to this many decimal places (a millionth of a cent).
_QUANTUM: Final = Decimal("0.00000001")
#: The largest price per million tokens believed; anything above is a typo.
_MAX_PRICE: Final = Decimal(10_000)
_PRICE_KEYS: Final = ("input", "output", "cache_read", "cache_write")
_ANTHROPIC_FORMAT: Final = "anthropic_messages"
_MAX_FILE_BYTES: Final = 1024 * 1024


class PriceError(ValueError):
    """The price table cannot be read or is not well formed."""


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """One snapshot's prices, in USD per million tokens."""

    provider: str
    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal


@dataclass(frozen=True, slots=True)
class PricedUsage:
    """The parts of one call's usage that decide its price."""

    model: str | None
    provider: str | None
    wire_format: str | None
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None


class PriceTable:
    """A loaded price table: its version, its content hash and its prices."""

    def __init__(self, version: str, prices: Mapping[str, ModelPrice], sha256: str) -> None:
        self.version = version
        self.sha256 = sha256
        self._prices = dict(sorted(prices.items()))

    @classmethod
    def empty(cls) -> PriceTable:
        """No prices at all (every call unpriced); its version says so."""
        return cls("none", {}, hashlib.sha256(b"").hexdigest())

    @classmethod
    def load(cls, path: Path) -> PriceTable:
        try:
            with path.open("rb") as fh:
                data = fh.read(_MAX_FILE_BYTES + 1)
        except OSError as exc:
            raise PriceError(f"cannot read the price table {path}: {exc.strerror}") from exc
        if len(data) > _MAX_FILE_BYTES:
            raise PriceError(f"the price table {path} is larger than {_MAX_FILE_BYTES} bytes")
        return cls.parse(data, str(path))

    @classmethod
    def parse(cls, data: bytes, label: str = "prices.yaml") -> PriceTable:
        try:
            doc = yaml.load(data.decode("utf-8"), Loader=UniqueKeyLoader)  # noqa: S506 -- a safe loader
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise PriceError(f"{label} is not valid YAML: {exc}") from exc
        if not isinstance(doc, Mapping):
            raise PriceError(f"{label} must be a mapping")
        unknown = sorted(set(doc) - {"version", "currency", "unit", "models"})
        if unknown:
            raise PriceError(f"{label} has unknown keys: {unknown}")
        version = doc.get("version")
        if not isinstance(version, str) or not version.strip():
            raise PriceError(f"{label} needs a version (a non-empty string)")
        if doc.get("currency", "USD") != "USD":
            raise PriceError(f"{label}: only USD prices are supported")
        if doc.get("unit", "per_million_tokens") != "per_million_tokens":
            raise PriceError(f"{label}: prices must be per_million_tokens")
        models = doc.get("models") or {}
        if not isinstance(models, Mapping):
            raise PriceError(f"{label}: models must be a mapping of snapshot to prices")
        prices = {}
        for name, entry in models.items():
            if not isinstance(name, str) or not name.strip():
                raise PriceError(f"{label}: a model snapshot must be a non-empty string")
            prices[name] = cls._entry(entry, f"{label} {name}")
        return cls(version.strip(), prices, hashlib.sha256(data).hexdigest())

    @staticmethod
    def _entry(entry: Any, label: str) -> ModelPrice:
        if not isinstance(entry, Mapping):
            raise PriceError(f"{label} must be a mapping")
        unknown = sorted(set(entry) - {"provider", *_PRICE_KEYS})
        if unknown:
            raise PriceError(f"{label} has unknown keys: {unknown}")
        provider = entry.get("provider")
        if not isinstance(provider, str) or not provider:
            raise PriceError(f"{label} needs its provider")
        values: dict[str, Decimal] = {}
        for key in _PRICE_KEYS:
            raw = entry.get(key, 0 if key.startswith("cache") else None)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, int | float | str):
                raise PriceError(f"{label} needs a number for {key}")
            try:
                value = Decimal(str(raw))
            except InvalidOperation as exc:
                raise PriceError(f"{label}: {key} is not a number") from exc
            if not value.is_finite() or value < 0 or value > _MAX_PRICE:
                raise PriceError(f"{label}: {key} must be between 0 and {_MAX_PRICE}")
            values[key] = value
        return ModelPrice(provider=provider, **values)

    def price(self, model: str | None) -> ModelPrice | None:
        return None if model is None else self._prices.get(model)

    def cost(self, usage: PricedUsage) -> Decimal | None:
        """What the call cost in USD, or ``None`` when it cannot be priced."""
        price = self.price(usage.model)
        if price is None or usage.input_tokens is None or usage.output_tokens is None:
            return None
        if usage.provider is not None and usage.provider != price.provider:
            return None
        cache_read = usage.cache_read_tokens or 0
        cache_write = usage.cache_write_tokens or 0
        if usage.wire_format == _ANTHROPIC_FORMAT:
            prompt = (
                usage.input_tokens * price.input
                + cache_read * price.cache_read
                + cache_write * price.cache_write
            )
        else:
            uncached = max(usage.input_tokens - cache_read, 0)
            prompt = uncached * price.input + min(cache_read, usage.input_tokens) * price.cache_read
        total = (prompt + usage.output_tokens * price.output) / _PER
        return total.quantize(_QUANTUM)

    def to_json(self) -> dict[str, Any]:
        return {"version": self.version, "sha256": self.sha256, "models": sorted(self._prices)}
