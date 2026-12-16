"""The numerical methods behind the contrasts, the pooled tests and the conclusions.

Everything here is plain arithmetic on counts, written in the lab's own code so it can
be read and checked line by line: no third-party statistics library is used. Each
method is checked against values published in the literature (see
``tests/results/test_inference.py``, which names the source of every value).

* :class:`ChiSquare` and :class:`BetaDistribution`: the two distributions the tests
  need beyond the normal (the standard library's :class:`statistics.NormalDist`);
* :class:`TwoByTwo`: one treated-versus-control table, with the Newcombe hybrid-score
  interval for the risk difference, the risk and odds ratios on the log scale and
  Fisher's exact test;
* :class:`StratifiedTables`: several such tables pooled by Mantel-Haenszel, with the
  Cochran-Mantel-Haenszel test, the exact conditional test and the Breslow-Day test;
* :class:`Multiplicity`: Holm and Benjamini-Hochberg adjusted p-values;
* :class:`BetaBinomialPrior`: empirical-Bayes partial pooling of several rates;
* :class:`KaplanMeier`: survival curves for censored times to an event;
* :class:`ClusterBootstrap` and :class:`RankCorrelation`: seeded resampling and
  Spearman's rank correlation.

A value that cannot be computed (no runs, a zero variance, a degenerate table) is
``None``, never a made-up number, and every correction applied is flagged.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import ClassVar, Final, TypeVar

from control.results.stats import Interval, Proportion, Spread

__all__ = [
    "BetaBinomialPrior",
    "BetaDistribution",
    "ChiSquare",
    "ClusterBootstrap",
    "Estimate",
    "KaplanMeier",
    "KaplanMeierStep",
    "Multiplicity",
    "RankCorrelation",
    "StratifiedTables",
    "TestResult",
    "TwoByTwo",
    "z_for",
]

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")

#: Smallest number the continued fractions divide by, and their stopping tolerance.
_TINY: Final = 1e-300
_EPS: Final = 1e-15
_MAX_ITERATIONS: Final = 10_000
#: Two probabilities this close count as equal when an exact test sums the tail (the
#: same relative tolerance R's fisher.test and mantelhaen.test use).
_EXACT_TOLERANCE: Final = 1 + 1e-7
_STANDARD_NORMAL: Final = NormalDist()


def z_for(level: float) -> float:
    """The normal quantile of a two-sided interval at ``level`` (1.96 for 0.95)."""
    if not 0 < level < 1:
        raise ValueError(f"confidence level {level} is outside (0, 1)")
    return _STANDARD_NORMAL.inv_cdf(0.5 + level / 2)


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class Estimate:
    """A point estimate with its interval, the method that made it and any correction.

    ``value`` and ``interval`` are ``None`` when the data cannot give them (no runs, or
    every table degenerate). ``corrected`` says a Haldane 0.5 was added to every cell.
    """

    value: float | None
    interval: Interval | None
    level: float
    method: str
    corrected: bool = False

    @property
    def half_width(self) -> float | None:
        if self.interval is None:
            return None
        return (self.interval.high - self.interval.low) / 2

    @property
    def standard_error(self) -> float | None:
        """The interval's half-width over its z: exact for a Wald interval, and a close
        stand-in for the score intervals, which are nearly symmetric away from 0 and 1."""
        half = self.half_width
        return None if half is None else half / z_for(self.level)


@dataclass(frozen=True, slots=True)
class TestResult:
    """A test statistic, its degrees of freedom (``None`` for an exact test) and p."""

    name: str
    statistic: float
    df: int | None
    p_value: float


# --------------------------------------------------------------------------- distributions


class ChiSquare:
    """The chi-square distribution, through the regularised upper incomplete gamma."""

    @classmethod
    def sf(cls, x: float, df: int) -> float:
        """P(X >= x) for ``df`` degrees of freedom."""
        if df < 1:
            raise ValueError(f"degrees of freedom must be at least 1, not {df}")
        if math.isnan(x):
            raise ValueError("the statistic is not a number")
        if x <= 0:
            return 1.0
        return cls._upper_gamma(df / 2, x / 2)

    @staticmethod
    def _upper_gamma(a: float, x: float) -> float:
        """Q(a, x), by the series below a + 1 and by Lentz's continued fraction above
        (Press et al., Numerical Recipes, 3rd ed., section 6.2)."""
        log_front = -x + a * math.log(x) - math.lgamma(a)
        if x < a + 1:
            term = total = 1 / a
            ap = a
            for _ in range(_MAX_ITERATIONS):
                ap += 1
                term *= x / ap
                total += term
                if abs(term) < abs(total) * _EPS:
                    break
            return max(0.0, 1 - total * math.exp(log_front))
        b = x + 1 - a
        c = 1 / _TINY
        d = 1 / b
        h = d
        for i in range(1, _MAX_ITERATIONS):
            an = -i * (i - a)
            b += 2
            d = an * d + b
            d = _TINY if abs(d) < _TINY else d
            c = b + an / c
            c = _TINY if abs(c) < _TINY else c
            d = 1 / d
            step = d * c
            h *= step
            if abs(step - 1) < _EPS:
                break
        return min(1.0, math.exp(log_front) * h)


@dataclass(frozen=True, slots=True)
class BetaDistribution:
    """The beta distribution Beta(alpha, beta)."""

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if not (self.alpha > 0 and self.beta > 0) or math.isinf(self.alpha + self.beta):
            raise ValueError(f"not a beta distribution: Beta({self.alpha}, {self.beta})")

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def cdf(self, x: float) -> float:
        """The regularised incomplete beta I_x(alpha, beta) (Numerical Recipes 6.4)."""
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        a, b = self.alpha, self.beta
        log_front = (
            math.lgamma(a + b)
            - math.lgamma(a)
            - math.lgamma(b)
            + a * math.log(x)
            + b * math.log1p(-x)
        )
        if x < (a + 1) / (a + b + 2):
            return math.exp(log_front) * self._fraction(a, b, x) / a
        return 1 - math.exp(log_front) * self._fraction(b, a, 1 - x) / b

    def quantile(self, q: float) -> float:
        """The value below which a share ``q`` of the distribution lies (bisection)."""
        if not 0 <= q <= 1:
            raise ValueError(f"quantile {q} is outside [0, 1]")
        if q in (0, 1):
            return float(q)
        low, high = 0.0, 1.0
        for _ in range(200):
            middle = (low + high) / 2
            if self.cdf(middle) < q:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def interval(self, level: float) -> Interval:
        """The equal-tailed interval holding ``level`` of the distribution."""
        tail = (1 - level) / 2
        return Interval(self.quantile(tail), self.quantile(1 - tail))

    @staticmethod
    def _fraction(a: float, b: float, x: float) -> float:
        qab, qap, qam = a + b, a + 1, a - 1
        c = 1.0
        d = 1 - qab * x / qap
        d = 1 / (_TINY if abs(d) < _TINY else d)
        h = d
        for m in range(1, _MAX_ITERATIONS):
            m2 = 2 * m
            for numerator in (
                m * (b - m) * x / ((qam + m2) * (a + m2)),
                -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
            ):
                d = 1 + numerator * d
                d = 1 / (_TINY if abs(d) < _TINY else d)
                c = 1 + numerator / c
                c = _TINY if abs(c) < _TINY else c
                h *= d * c
            if abs(d * c - 1) < _EPS:
                break
        return h


# --------------------------------------------------------------------------- 2x2 tables


@dataclass(frozen=True, slots=True)
class TwoByTwo:
    """Successes in a treated group against successes in a control group.

    In the usual cell names, ``a`` and ``b`` are the treated successes and failures,
    ``c`` and ``d`` the control ones. The risk difference is treated minus control.
    """

    treated: Proportion
    control: Proportion

    @classmethod
    def of(cls, a: int, b: int, c: int, d: int) -> TwoByTwo:
        return cls(Proportion(a, a + b), Proportion(c, c + d))

    @property
    def cells(self) -> tuple[int, int, int, int]:
        t, c = self.treated, self.control
        return t.successes, t.n - t.successes, c.successes, c.n - c.successes

    @property
    def n(self) -> int:
        return self.treated.n + self.control.n

    @property
    def informative(self) -> bool:
        """Both groups have runs: anything less says nothing about a difference."""
        return self.treated.n > 0 and self.control.n > 0

    def expected(self) -> tuple[float, float, float, float]:
        """The cell counts expected if the arm made no difference."""
        a, b, c, d = self.cells
        n = self.n
        if n == 0:
            return 0.0, 0.0, 0.0, 0.0
        n1, n0, m1, m0 = a + b, c + d, a + c, b + d
        return n1 * m1 / n, n1 * m0 / n, n0 * m1 / n, n0 * m0 / n

    def risk_difference(self, level: float = 0.95) -> Estimate:
        """Newcombe's hybrid-score interval (Newcombe 1998, method 10): each rate's
        Wilson interval, combined. It behaves at 0 and n successes, unlike Wald."""
        p1, p0 = self.treated.rate, self.control.rate
        if p1 is None or p0 is None:
            return Estimate(None, None, level, "newcombe")
        z = z_for(level)
        w1, w0 = self.treated.wilson(z), self.control.wilson(z)
        if w1 is None or w0 is None:  # pragma: no cover - both groups have runs here
            return Estimate(None, None, level, "newcombe")
        difference = p1 - p0
        low = difference - math.sqrt((p1 - w1.low) ** 2 + (w0.high - p0) ** 2)
        high = difference + math.sqrt((w1.high - p1) ** 2 + (p0 - w0.low) ** 2)
        return Estimate(difference, Interval(max(-1.0, low), min(1.0, high)), level, "newcombe")

    def risk_ratio(self, level: float = 0.95) -> Estimate:
        return StratifiedTables((self,)).risk_ratio(level)

    def odds_ratio(self, level: float = 0.95) -> Estimate:
        return StratifiedTables((self,)).odds_ratio(level)

    def fisher(self) -> TestResult | None:
        """Fisher's exact test, two-sided: the exact conditional test of one table."""
        return StratifiedTables((self,)).exact()

    def with_haldane(self) -> tuple[float, float, float, float]:
        """The cells with 0.5 added to each (Haldane's correction)."""
        a, b, c, d = self.cells
        return a + 0.5, b + 0.5, c + 0.5, d + 0.5


class StratifiedTables:
    """Several 2x2 tables (strata) pooled by Mantel-Haenszel.

    Only tables with runs in both groups take part. With one table every pooled
    estimate is the plain one (the Mantel-Haenszel weights then cancel), which is how
    :class:`TwoByTwo` gets its ratios.
    """

    #: Below this expected count the exact test replaces the chi-square one.
    SMALL_EXPECTED: Final = 5.0

    def __init__(self, tables: Sequence[TwoByTwo]) -> None:
        self.tables: tuple[TwoByTwo, ...] = tuple(t for t in tables if t.informative)

    def __len__(self) -> int:
        return len(self.tables)

    def collapsed(self) -> TwoByTwo:
        """All strata added into one table."""
        a = sum(t.treated.successes for t in self.tables)
        n1 = sum(t.treated.n for t in self.tables)
        c = sum(t.control.successes for t in self.tables)
        n0 = sum(t.control.n for t in self.tables)
        return TwoByTwo(Proportion(a, n1), Proportion(c, n0))

    @property
    def small_expected(self) -> bool:
        """Cochran's rule on the pooled table: some expected count is below 5."""
        sums = [0.0, 0.0, 0.0, 0.0]
        for table in self.tables:
            for i, value in enumerate(table.expected()):
                sums[i] += value
        return min(sums) < self.SMALL_EXPECTED

    # ---------------------------------------------------------------- estimates

    def risk_difference(self, level: float = 0.95) -> Estimate:
        """The Mantel-Haenszel risk difference with Sato's (1989) variance, which stays
        right whether the strata are few and large or many and sparse. One stratum
        gets Newcombe's interval instead. A pooled variance of zero (every stratum at
        0 or at n in both arms) cannot give a Wald interval, so the collapsed table's
        Newcombe interval is used and the method says so."""
        if not self.tables:
            return Estimate(None, None, level, "mantel-haenszel")
        if len(self.tables) == 1:
            return self.tables[0].risk_difference(level)
        weights = numerator = p_sum = q_sum = 0.0
        for table in self.tables:
            a, b, c, d = table.cells
            n1, n0 = a + b, c + d
            n = n1 + n0
            weights += n1 * n0 / n
            numerator += (a * n0 - c * n1) / n
            p_sum += (n1 * n1 * c - n0 * n0 * a + n1 * n0 * (n0 - n1) / 2) / (n * n)
            q_sum += (a * (n0 - c) + c * (n1 - a)) / (2 * n)
        difference = numerator / weights
        variance = (difference * p_sum + q_sum) / (weights * weights)
        if variance <= 0:
            fallback = self.collapsed().risk_difference(level)
            return Estimate(difference, fallback.interval, level, "mantel-haenszel+newcombe")
        half = z_for(level) * math.sqrt(variance)
        interval = Interval(max(-1.0, difference - half), min(1.0, difference + half))
        return Estimate(difference, interval, level, "mantel-haenszel")

    def risk_ratio(self, level: float = 0.95) -> Estimate:
        """The Mantel-Haenszel risk ratio with the Greenland-Robins (1985) variance of
        its log; one stratum gives the usual log-scale (Katz) interval."""
        return self._ratio(level, self._risk_ratio_terms, "risk ratio")

    def odds_ratio(self, level: float = 0.95) -> Estimate:
        """The Mantel-Haenszel odds ratio with the Robins-Breslow-Greenland (1986)
        variance of its log; one stratum gives Woolf's interval."""
        return self._ratio(level, self._odds_ratio_terms, "odds ratio")

    def _ratio(
        self,
        level: float,
        terms: Callable[[Sequence[tuple[float, float, float, float]]], tuple[float, float]],
        name: str,
    ) -> Estimate:
        """A ratio and the variance of its log. When a zero cell leaves the ratio at 0,
        at infinity or without a variance, Haldane's 0.5 is added to every cell of every
        stratum, and the estimate is flagged as corrected."""
        if not self.tables:
            return Estimate(None, None, level, f"mantel-haenszel {name}")
        corrected = False
        found = terms([t.cells for t in self.tables])
        if not (math.isfinite(found[0]) and found[0] > 0 and math.isfinite(found[1])):
            corrected = True
            found = terms([t.with_haldane() for t in self.tables])
        ratio, log_variance = found
        half = z_for(level) * math.sqrt(log_variance)
        interval = Interval(math.exp(math.log(ratio) - half), math.exp(math.log(ratio) + half))
        return Estimate(ratio, interval, level, f"mantel-haenszel {name}", corrected)

    @staticmethod
    def _risk_ratio_terms(
        cells: Sequence[tuple[float, float, float, float]],
    ) -> tuple[float, float]:
        top = bottom = spread = 0.0
        for a, b, c, d in cells:
            n1, n0 = a + b, c + d
            n = n1 + n0
            top += a * n0 / n
            bottom += c * n1 / n
            spread += (n1 * n0 * (a + c) - a * c * n) / (n * n)
        if top == 0 or bottom == 0:
            return (0.0 if top == 0 else math.inf), math.inf
        return top / bottom, spread / (top * bottom)

    @staticmethod
    def _odds_ratio_terms(
        cells: Sequence[tuple[float, float, float, float]],
    ) -> tuple[float, float]:
        r_sum = s_sum = pr = ps_qr = qs = 0.0
        for a, b, c, d in cells:
            n = a + b + c + d
            r, s = a * d / n, b * c / n
            p, q = (a + d) / n, (b + c) / n
            r_sum += r
            s_sum += s
            pr += p * r
            ps_qr += p * s + q * r
            qs += q * s
        if r_sum == 0 or s_sum == 0:
            return (0.0 if r_sum == 0 else math.inf), math.inf
        variance = pr / (2 * r_sum**2) + ps_qr / (2 * r_sum * s_sum) + qs / (2 * s_sum**2)
        return r_sum / s_sum, variance

    # ---------------------------------------------------------------- tests

    def association(self) -> TestResult | None:
        """The test of "the arm makes no difference" the results report: the exact
        conditional test when an expected count is small, the CMH test otherwise."""
        if not self.tables:
            return None
        return self.exact() if self.small_expected else self.cmh()

    def cmh(self, *, correct: bool = False) -> TestResult | None:
        """The Cochran-Mantel-Haenszel test, 1 degree of freedom (``correct`` subtracts
        Yates' 0.5, as R's mantelhaen.test does by default). ``None`` when no stratum
        varies at all."""
        delta = variance = 0.0
        for table in self.tables:
            a, b, c, d = table.cells
            n1, n0, m1, m0 = a + b, c + d, a + c, b + d
            n = n1 + n0
            if n < 2:
                continue
            delta += a - n1 * m1 / n
            variance += n1 * n0 * m1 * m0 / (n * n * (n - 1))
        if variance <= 0:
            return None
        yates = 0.5 if correct and abs(delta) >= 0.5 else 0.0
        statistic = (abs(delta) - yates) ** 2 / variance
        name = "cmh (continuity corrected)" if correct else "cmh"
        return TestResult(name, statistic, 1, ChiSquare.sf(statistic, 1))

    def exact(self) -> TestResult | None:
        """The exact conditional test of a common odds ratio of 1, two-sided. The
        treated successes of each stratum are hypergeometric given its margins; their
        sum's distribution is the convolution, and the p-value adds every total no more
        likely than the one seen. One stratum is Fisher's exact test."""
        if not self.tables:
            return None
        density = [1.0]
        observed = offset = 0
        for table in self.tables:
            a, b, c, d = table.cells
            n1, n0, m1 = a + b, c + d, a + c
            low, high = max(0, m1 - n0), min(n1, m1)
            log_total = _log_choose(n1 + n0, m1)
            stratum = [
                math.exp(_log_choose(n1, x) + _log_choose(n0, m1 - x) - log_total)
                for x in range(low, high + 1)
            ]
            convolved = [0.0] * (len(density) + len(stratum) - 1)
            for i, left in enumerate(density):
                for j, right in enumerate(stratum):
                    convolved[i + j] += left * right
            density = convolved
            observed += a
            offset += low
        seen = density[observed - offset]
        p_value = sum(p for p in density if p <= seen * _EXACT_TOLERANCE)
        name = "fisher exact" if len(self.tables) == 1 else "exact conditional"
        return TestResult(name, float(observed), None, min(1.0, p_value))

    def breslow_day(self) -> TestResult | None:
        """The Breslow-Day test that every stratum shares the Mantel-Haenszel odds ratio
        (without Tarone's adjustment), K - 1 degrees of freedom over the strata whose
        margins all have runs. ``None`` with fewer than two such strata, or when the
        common odds ratio is 0 or infinite."""
        ratio, _ = self._odds_ratio_terms([t.cells for t in self.tables])
        if not (math.isfinite(ratio) and ratio > 0):
            return None
        statistic = 0.0
        used = 0
        for table in self.tables:
            a, b, c, d = table.cells
            n1, n0, m1 = a + b, c + d, a + c
            low, high = max(0, m1 - n0), min(n1, m1)
            if high <= low:
                continue  # the margins fix the table: it carries no information
            fitted = self._fitted_count(ratio, n1, n0, m1, low, high)
            cells = (fitted, n1 - fitted, m1 - fitted, n0 - m1 + fitted)
            if min(cells) <= 0:
                continue
            variance = 1 / sum(1 / x for x in cells)
            statistic += (a - fitted) ** 2 / variance
            used += 1
        if used < 2:
            return None
        return TestResult("breslow-day", statistic, used - 1, ChiSquare.sf(statistic, used - 1))

    @staticmethod
    def _fitted_count(ratio: float, n1: int, n0: int, m1: int, low: int, high: int) -> float:
        """The treated successes a stratum would have at the common odds ratio: the root
        in [low, high] of (1 - r)x^2 + (n0 - m1 + r(n1 + m1))x - r n1 m1 = 0."""
        if math.isclose(ratio, 1.0):
            return n1 * m1 / (n1 + n0)
        qa = 1 - ratio
        qb = n0 - m1 + ratio * (n1 + m1)
        qc = -ratio * n1 * m1
        root = math.sqrt(qb * qb - 4 * qa * qc)
        for x in ((-qb + root) / (2 * qa), (-qb - root) / (2 * qa)):
            if low - 1e-9 <= x <= high + 1e-9:
                return min(max(x, float(low)), float(high))
        raise ArithmeticError("no fitted count inside the table's margins")  # pragma: no cover


# --------------------------------------------------------------------------- multiplicity


class Multiplicity:
    """Adjusted p-values for a family of tests. A missing p-value (``None``) stays
    missing and does not count towards the family's size."""

    @staticmethod
    def holm(p_values: Sequence[float | None]) -> list[float | None]:
        """Holm's (1979) step-down adjustment: controls the family-wise error."""
        order = Multiplicity._order(p_values)
        m = len(order)
        adjusted: list[float | None] = [None] * len(p_values)
        running = 0.0
        for rank, (index, p) in enumerate(order):
            running = max(running, min(1.0, (m - rank) * p))
            adjusted[index] = running
        return adjusted

    @staticmethod
    def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
        """Benjamini and Hochberg's (1995) step-up adjustment: controls the false
        discovery rate."""
        order = Multiplicity._order(p_values)
        m = len(order)
        adjusted: list[float | None] = [None] * len(p_values)
        running = 1.0
        for rank in range(m - 1, -1, -1):
            index, p = order[rank]
            running = min(running, m * p / (rank + 1))
            adjusted[index] = min(1.0, running)
        return adjusted

    @staticmethod
    def _order(p_values: Sequence[float | None]) -> list[tuple[int, float]]:
        """(position, p) of the p-values present, smallest first (ties by position)."""
        present = [(i, p) for i, p in enumerate(p_values) if p is not None]
        for _, p in present:
            if not 0 <= p <= 1:  # also refuses NaN
                raise ValueError(f"not a p-value: {p}")
        return sorted(present, key=lambda item: (item[1], item[0]))


# --------------------------------------------------------------------------- partial pooling


@dataclass(frozen=True, slots=True)
class BetaBinomialPrior:
    """The population distribution of several groups' true rates, Beta(alpha, beta),
    estimated from the groups themselves (empirical Bayes).

    Each group's shrunk rate is its posterior Beta(alpha + k, beta + n - k): groups
    with few runs move towards the common mean, groups with many barely move.
    """

    alpha: float
    beta: float
    #: The prior's weight is capped just short of "no information at all".
    MAX_CORRELATION: ClassVar[float] = 1 - 1e-6

    @classmethod
    def from_moments(cls, mean: float, variance: float) -> BetaBinomialPrior:
        """The beta distribution with this mean and variance (method of moments)."""
        if not 0 < mean < 1:
            raise ValueError(f"a beta mean must be inside (0, 1), not {mean}")
        if not 0 < variance < mean * (1 - mean):
            raise ValueError(f"no beta distribution has mean {mean} and variance {variance}")
        total = mean * (1 - mean) / variance - 1
        return cls(mean * total, (1 - mean) * total)

    @classmethod
    def fit(cls, groups: Sequence[Proportion]) -> BetaBinomialPrior | None:
        """Moment estimate from the groups' observed rates (Kleinman 1973): the spread
        of the rates is the binomial noise of each group's n plus the true spread
        between groups, and only the latter goes into the prior. The intraclass
        correlation rho = 1 / (alpha + beta + 1) solves
        var(rates) = mean (1 - mean) (rho + (1 - rho) mean(1 / n)).
        ``None`` with fewer than two groups with runs, or when every group sits at 0
        or every one at 1."""
        present = [g for g in groups if g.n > 0]
        if len(present) < 2:
            return None
        rates = [g.successes / g.n for g in present]
        mean = sum(rates) / len(rates)
        if not 0 < mean < 1:
            return None
        spread = sum((r - mean) ** 2 for r in rates) / (len(rates) - 1)
        noise = sum(1 / g.n for g in present) / len(present)
        binomial = mean * (1 - mean)
        correlation = (spread / binomial - noise) / (1 - noise) if noise < 1 else 1.0
        # No spread beyond the binomial noise means complete pooling. The prior is then
        # worth at most every run of every group together (alpha + beta <= total), so
        # its interval is as wide as the pooled runs justify and never a false point.
        total = sum(g.n for g in present)
        correlation = min(max(correlation, 1 / (total + 1)), cls.MAX_CORRELATION)
        return cls.from_moments(mean, correlation * binomial)

    def posterior(self, group: Proportion, level: float = 0.95) -> Estimate:
        """The group's shrunk rate: the posterior mean and its equal-tailed interval."""
        beta = BetaDistribution(self.alpha + group.successes, self.beta + group.n - group.successes)
        return Estimate(beta.mean, beta.interval(level), level, "beta-binomial posterior")


# --------------------------------------------------------------------------- time to event


@dataclass(frozen=True, slots=True)
class KaplanMeierStep:
    """The curve at one time where an event happened."""

    time: float
    at_risk: int
    events: int
    censored: int
    survival: float
    #: Greenwood's standard error (``None`` once the curve reaches 0)
    standard_error: float | None


class KaplanMeier:
    """The Kaplan-Meier estimate of P(no event by time t), from times that either end
    in the event (``True``) or are censored (``False``: the run ended first). A run
    censored at the same time as an event is still at risk at that time."""

    def __init__(self, observations: Sequence[tuple[float, bool]]) -> None:
        for time, _ in observations:
            if not math.isfinite(time) or time < 0:
                raise ValueError(f"not a time to an event: {time}")
        self.n = len(observations)
        steps: list[KaplanMeierStep] = []
        at_risk = self.n
        survival = 1.0
        greenwood = 0.0
        for time in sorted({t for t, _ in observations}):
            events = sum(1 for t, e in observations if t == time and e)
            censored = sum(1 for t, e in observations if t == time and not e)
            if events:
                survival *= 1 - events / at_risk
                if at_risk > events:
                    greenwood += events / (at_risk * (at_risk - events))
                    error: float | None = survival * math.sqrt(greenwood)
                else:
                    error = None
                steps.append(KaplanMeierStep(time, at_risk, events, censored, survival, error))
            at_risk -= events + censored
        self.steps: tuple[KaplanMeierStep, ...] = tuple(steps)

    def survival_at(self, time: float) -> float:
        survival = 1.0
        for step in self.steps:
            if step.time > time:
                break
            survival = step.survival
        return survival

    @property
    def median(self) -> float | None:
        """The first time the curve reaches 0.5 or below (``None`` if it never does)."""
        for step in self.steps:
            if step.survival <= 0.5:
                return step.time
        return None


# --------------------------------------------------------------------------- resampling


class RankCorrelation:
    """Ranks with ties averaged, and Spearman's rank correlation."""

    @staticmethod
    def ranks(values: Sequence[float]) -> list[float]:
        """1 for the smallest value; tied values share the mean of their ranks."""
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start
            while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
                end += 1
            for position in range(start, end + 1):
                ranks[order[position]] = (start + end) / 2 + 1
            start = end + 1
        return ranks

    @classmethod
    def spearman(cls, x: Sequence[float], y: Sequence[float]) -> float | None:
        """Pearson's correlation of the ranks; ``None`` when either side is constant or
        there are fewer than two pairs."""
        if len(x) != len(y):
            raise ValueError("the two samples differ in length")
        if len(x) < 2:
            return None
        rx, ry = cls.ranks(x), cls.ranks(y)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
        sxx = sum((a - mx) ** 2 for a in rx)
        syy = sum((b - my) ** 2 for b in ry)
        if sxx == 0 or syy == 0:
            return None
        return sxy / math.sqrt(sxx * syy)


class ClusterBootstrap:
    """A seeded bootstrap that resamples whole clusters (cells) with replacement.

    The same seed, replicate count and input always give the same replicates: the
    clusters are drawn from one :class:`random.Random` in a fixed order.
    """

    def __init__(self, seed: int, replicates: int = 2000) -> None:
        if replicates < 1:
            raise ValueError("a bootstrap needs at least one replicate")
        self.seed = seed
        self.replicates = replicates

    def groups(
        self,
        clusters: Mapping[K, Sequence[T]],
        statistic: Callable[[Sequence[T]], float | None],
    ) -> list[dict[K, float | None]]:
        """Each replicate resamples every group's clusters on its own and computes the
        group's statistic: one mapping of group to value per replicate."""
        # reproducibility, not secrecy: the seed is published with the results
        rng = random.Random(self.seed)  # noqa: S311
        keys = sorted(clusters, key=repr)
        out = []
        for _ in range(self.replicates):
            replicate: dict[K, float | None] = {}
            for key in keys:
                items = clusters[key]
                sample = [items[rng.randrange(len(items))] for _ in items]
                replicate[key] = statistic(sample) if items else None
            out.append(replicate)
        return out

    def pooled(
        self,
        clusters: Sequence[T],
        statistic: Callable[[Sequence[T]], float | None],
    ) -> list[float | None]:
        """Resample one set of clusters together: one value per replicate."""
        return [r[0] for r in self.groups({0: clusters}, statistic)]

    @staticmethod
    def percentile_interval(values: Sequence[float | None], level: float) -> Interval | None:
        """The percentile interval of the replicates that gave a value."""
        spread = Spread.of(values)
        tail = (1 - level) / 2
        low, high = spread.quantile(tail), spread.quantile(1 - tail)
        return None if low is None or high is None else Interval(low, high)
