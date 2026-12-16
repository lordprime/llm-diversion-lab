"""Wilson intervals and medians/quartiles: known values, invariants, and refusals."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from control.results.stats import Z_95, Interval, Proportion, Spread

# --------------------------------------------------------------------------- Wilson


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        # published reference values (Newcombe 1998, Table I; Brown, Cai, DasGupta 2001)
        (0, 10, 0.0, 0.2775),
        (5, 10, 0.2366, 0.7634),
        (10, 10, 0.7225, 1.0),
        (81, 263, 0.2553, 0.3662),
        (1, 29, 0.0061, 0.1718),
        (0, 5, 0.0, 0.4345),
        (5, 5, 0.5655, 1.0),
    ],
)
def test_wilson_matches_reference_values(k: int, n: int, low: float, high: float) -> None:
    interval = Proportion(k, n).wilson()
    assert interval is not None
    assert interval.low == pytest.approx(low, abs=5e-4)
    assert interval.high == pytest.approx(high, abs=5e-4)


@given(
    st.integers(min_value=1, max_value=2000).flatmap(
        lambda n: st.tuples(st.just(n), st.integers(0, n))
    )
)
def test_wilson_bounds_solve_the_score_equation(case: tuple[int, int]) -> None:
    """Each bound p satisfies (p_hat - p)^2 = z^2 p (1 - p) / n, unless clamped at 0 or 1."""
    n, k = case
    interval = Proportion(k, n).wilson()
    assert interval is not None
    p_hat = k / n
    assert 0.0 <= interval.low <= p_hat <= interval.high <= 1.0
    for bound in (interval.low, interval.high):
        if bound in (0.0, 1.0):
            continue
        lhs = (p_hat - bound) ** 2
        rhs = Z_95**2 * bound * (1 - bound) / n
        assert math.isclose(lhs, rhs, rel_tol=1e-6, abs_tol=1e-12)


@given(st.integers(min_value=1, max_value=500))
def test_wilson_is_exact_at_zero_and_all_successes(n: int) -> None:
    none, every = Proportion(0, n).wilson(), Proportion(n, n).wilson()
    assert none is not None and every is not None
    assert none.low == 0.0 and every.high == 1.0
    assert none.high == pytest.approx(1 - every.low)  # the two are mirror images


def test_more_runs_give_a_narrower_interval() -> None:
    small, large = Proportion(3, 5).wilson(), Proportion(300, 500).wilson()
    assert small is not None and large is not None
    assert (large.high - large.low) < (small.high - small.low)


def test_no_runs_has_no_rate_and_no_interval() -> None:
    empty = Proportion(0, 0)
    assert empty.rate is None and empty.wilson() is None
    assert (empty.render_count(), empty.render_rate(), empty.render_interval()) == ("-", "-", "-")


@pytest.mark.parametrize(("k", "n"), [(6, 5), (-1, 5), (0, -1), (-3, -1)])
def test_something_that_is_not_a_proportion_is_refused(k: int, n: int) -> None:
    with pytest.raises(ValueError, match="not a proportion"):
        Proportion(k, n)


def test_rendering_is_fixed_to_three_decimals() -> None:
    p = Proportion(2, 3)
    assert (p.render_count(), p.render_rate(), p.render_interval()) == (
        "2/3",
        "0.667",
        "[0.208, 0.939]",
    )
    assert Interval(0.1, 0.25).render(1) == "[0.1, 0.2]"  # Python rounds half to even


def test_a_proportion_as_columns_carries_its_wilson_interval() -> None:
    p = Proportion(2, 3)
    interval = p.wilson()
    assert interval is not None
    assert p.columns("treated") == {
        "treated_successes": 2,
        "treated_n": 3,
        "treated_rate": pytest.approx(2 / 3),
        "treated_rate_low": interval.low,
        "treated_rate_high": interval.high,
    }
    # a rate column may be named on its own (interaction.csv's ``capability``)
    assert list(p.columns("capability", rate="capability")) == [
        "capability_successes",
        "capability_n",
        "capability",
        "capability_low",
        "capability_high",
    ]
    assert p.rate_columns("rate") == {
        "rate": pytest.approx(2 / 3),
        "rate_low": interval.low,
        "rate_high": interval.high,
    }


def test_no_runs_as_columns_are_empty_never_zero() -> None:
    assert Proportion(0, 0).columns("x") == {
        "x_successes": 0,
        "x_n": 0,
        "x_rate": None,
        "x_rate_low": None,
        "x_rate_high": None,
    }


@pytest.mark.parametrize("rate", [None, "capability"])
def test_every_column_of_a_proportion_has_a_meaning(rate: str | None) -> None:
    meanings = Proportion.column_meanings("capability", "control-arm runs", rate=rate)
    assert list(meanings) == list(Proportion(1, 2).columns("capability", rate=rate))
    assert all(text.strip() for text in meanings.values())


# --------------------------------------------------------------------------- spread


def test_median_and_quartiles_interpolate_linearly() -> None:
    spread = Spread.of([1, 2, 3, 4])
    assert spread.median == 2.5
    assert spread.iqr == Interval(1.75, 3.25)
    assert spread.render() == "2.5 [1.8, 3.2]"


def test_an_odd_count_has_a_middle_value() -> None:
    spread = Spread.of([9, 1, 5])  # order does not matter
    assert (spread.values, spread.median, spread.iqr) == ((1, 5, 9), 5, Interval(3, 7))
    assert spread.render() == "5 [3, 7]"


def test_a_single_value_is_its_own_median_and_quartiles() -> None:
    assert Spread.of([7]).render() == "7 [7, 7]"


def test_values_that_were_not_measured_are_left_out() -> None:
    spread = Spread.of([None, 4, None, 2])
    assert spread.n == 2 and spread.median == 3


@pytest.mark.parametrize("values", [[], [None], [None, None]])
def test_nothing_measured_renders_a_dash(values: list[int | None]) -> None:
    spread = Spread.of(values)
    assert spread.median is None and spread.iqr is None and spread.render() == "-"


@pytest.mark.parametrize("q", [-0.1, 1.5, math.inf])
def test_a_quantile_outside_zero_to_one_is_refused(q: float) -> None:
    with pytest.raises(ValueError, match="outside"):
        Spread.of([1, 2]).quantile(q)


@given(st.lists(st.integers(min_value=0, max_value=10**12), min_size=1, max_size=200))
def test_quartiles_are_ordered_and_inside_the_values(values: list[int]) -> None:
    spread = Spread.of(values)
    iqr, median = spread.iqr, spread.median
    assert iqr is not None and median is not None
    assert min(values) <= iqr.low <= median <= iqr.high <= max(values)


def test_huge_counts_render_without_scientific_notation() -> None:
    assert Spread.of([10**15]).render() == "1000000000000000 [1000000000000000, 1000000000000000]"
