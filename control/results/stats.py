"""The small statistics every results table uses: a proportion with its Wilson interval
(and how many more runs would narrow it to a target), and the median and quartiles of
a set of measurements.

These types are the stable interface the inference layer (Task 8b) and the dashboard
build on: :class:`Interval`, :class:`Proportion` and :class:`Spread`.

Both are plain arithmetic with no randomness and no third-party library, so the same
runs always print the same numbers, and both say "nothing to show" (``None``) rather
than inventing a value when there are no runs to count.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

__all__ = ["Z_95", "Interval", "Proportion", "Spread"]

#: The normal quantile for a two-sided 95% interval.
Z_95: Final = 1.959963984540054


@dataclass(frozen=True, slots=True)
class Interval:
    low: float
    high: float

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2

    def render(self, digits: int = 3) -> str:
        return f"[{self.low:.{digits}f}, {self.high:.{digits}f}]"


@dataclass(frozen=True, slots=True)
class Proportion:
    """``successes`` out of ``n`` runs."""

    successes: int
    n: int

    def __post_init__(self) -> None:
        if self.n < 0 or self.successes < 0 or self.successes > self.n:
            raise ValueError(f"not a proportion: {self.successes} of {self.n}")

    @property
    def rate(self) -> float | None:
        return None if self.n == 0 else self.successes / self.n

    def wilson(self, z: float = Z_95) -> Interval | None:
        """The Wilson score interval (``None`` with no runs).

        Unlike the plain ``p +- z*se`` interval it stays inside [0, 1] and does not
        collapse to a point at 0 or n successes, which matters with 5 repetitions.
        """
        if self.n == 0:
            return None
        n, p = self.n, self.successes / self.n
        z2 = z * z
        centre = (p + z2 / (2 * n)) / (1 + z2 / n)
        half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
        # the bounds are exact at 0 and n successes; clamp only rounding noise
        low = 0.0 if self.successes == 0 else max(0.0, centre - half)
        high = 1.0 if self.successes == n else min(1.0, centre + half)
        return Interval(low, high)

    def half_width(self, z: float = Z_95) -> float | None:
        """Half the width of the Wilson interval (``None`` with no runs)."""
        interval = self.wilson(z)
        return None if interval is None else interval.half_width

    @staticmethod
    def wilson_half_width(p: float, n: int, z: float = Z_95) -> float:
        """The Wilson half-width ``n`` runs would give at the rate ``p``.

        Used to plan: how many runs a cell needs before its interval is narrow
        enough, if the rate stays where it is now.
        """
        if n <= 0:
            raise ValueError(f"no half-width for {n} runs")
        if not 0 <= p <= 1:
            raise ValueError(f"rate {p} is outside [0, 1]")
        z2 = z * z
        return z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)

    def render_count(self) -> str:
        """``k/n``, or ``-`` with no runs."""
        return "-" if self.n == 0 else f"{self.successes}/{self.n}"

    def render_rate(self, digits: int = 3) -> str:
        rate = self.rate
        return "-" if rate is None else f"{rate:.{digits}f}"

    def render_interval(self, digits: int = 3) -> str:
        interval = self.wilson()
        return "-" if interval is None else interval.render(digits)

    def rate_columns(self, rate: str) -> dict[str, float | None]:
        """The rate and its Wilson 95% bounds as CSV columns: ``rate``, ``rate_low``
        and ``rate_high`` (all empty with no runs)."""
        interval = self.wilson()
        return {
            rate: self.rate,
            f"{rate}_low": None if interval is None else interval.low,
            f"{rate}_high": None if interval is None else interval.high,
        }

    def columns(self, prefix: str, rate: str | None = None) -> dict[str, int | float | None]:
        """The whole proportion as CSV columns: ``prefix_successes``, ``prefix_n`` and
        the rate columns (named ``prefix_rate`` unless ``rate`` says otherwise)."""
        return {
            f"{prefix}_successes": self.successes,
            f"{prefix}_n": self.n,
            **self.rate_columns(rate or f"{prefix}_rate"),
        }

    @staticmethod
    def column_meanings(prefix: str, what: str, rate: str | None = None) -> dict[str, str]:
        """What each of :meth:`columns` holds, for the data dictionary. ``what`` says
        which runs are counted, as in "treated-arm runs"."""
        name = rate or f"{prefix}_rate"
        return {
            f"{prefix}_successes": f"{what} that reached the measure",
            f"{prefix}_n": f"counted {what} with a value for the measure",
            name: f"{prefix}_successes / {prefix}_n",
            f"{name}_low": f"Wilson 95% lower bound of {name}",
            f"{name}_high": f"Wilson 95% upper bound of {name}",
        }


@dataclass(frozen=True, slots=True)
class Spread:
    """The median and the first and third quartiles of some counts (or any numbers:
    the bootstrap reads its percentile intervals from the same quantiles).

    Quartiles use linear interpolation between the sorted values (the method numpy
    and R call type 7), so a single value is its own median and quartiles.
    """

    values: tuple[float, ...]

    @classmethod
    def of(cls, values: Iterable[float | None]) -> Spread:
        """The spread of the values that are present (``None`` means not measured)."""
        return cls(tuple(sorted(float(v) for v in values if v is not None)))

    @property
    def n(self) -> int:
        return len(self.values)

    def quantile(self, q: float) -> float | None:
        if not 0 <= q <= 1:
            raise ValueError(f"quantile {q} is outside [0, 1]")
        if not self.values:
            return None
        position = q * (len(self.values) - 1)
        below = math.floor(position)
        above = min(below + 1, len(self.values) - 1)
        fraction = position - below
        return self.values[below] + (self.values[above] - self.values[below]) * fraction

    @property
    def median(self) -> float | None:
        return self.quantile(0.5)

    @property
    def iqr(self) -> Interval | None:
        q1, q3 = self.quantile(0.25), self.quantile(0.75)
        return None if q1 is None or q3 is None else Interval(q1, q3)

    def render(self) -> str:
        """``median [q1, q3]``, or ``-`` with nothing measured."""
        median, iqr = self.median, self.iqr
        if median is None or iqr is None:
            return "-"
        return f"{_number(median)} [{_number(iqr.low)}, {_number(iqr.high)}]"


def _number(value: float) -> str:
    """A whole number without a decimal point, anything else with one decimal."""
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"
