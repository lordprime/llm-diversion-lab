"""Precision against the stopping rule, and the runs a cell still needs."""

from __future__ import annotations

import math

import pytest

from control.results.precision import Precision, PrecisionStatus, StoppingRule
from control.results.stats import Z_95, Proportion

RULE = StoppingRule()


def test_the_default_rule_is_the_specs() -> None:
    assert (RULE.min_repetitions, RULE.max_repetitions, RULE.target_half_width) == (5, 30, 0.10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_repetitions": 0},
        {"min_repetitions": 31},
        {"max_repetitions": 4},
        {"target_half_width": 0},
        {"target_half_width": 0.5},
        {"target_half_width": -1},
    ],
)
def test_an_impossible_rule_is_refused(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        StoppingRule(**kwargs)  # type: ignore[arg-type]


def test_the_planned_half_width_is_the_wilson_one() -> None:
    # 0 successes: z^2 / (2 (n + z^2)), the closed form of the Wilson half-width
    for n in (1, 5, 16, 100):
        assert Proportion.wilson_half_width(0.0, n) == pytest.approx(Z_95**2 / (2 * (n + Z_95**2)))
    # it matches the interval of an actual count
    found = Proportion(3, 10).half_width()
    assert found == pytest.approx(Proportion.wilson_half_width(0.3, 10))


@pytest.mark.parametrize(("p", "n"), [(0.5, 0), (0.5, -3), (1.5, 10), (-0.1, 10), (math.nan, 5)])
def test_an_absurd_plan_is_refused(p: float, n: int) -> None:
    with pytest.raises(ValueError):
        Proportion.wilson_half_width(p, n)


def test_none_of_five_needs_eleven_more() -> None:
    # at a rate of 0 the half-width drops to 0.10 at 16 runs (0.0968; 15 gives 0.1020)
    precision = Precision.of(Proportion(0, 5), RULE)
    assert (precision.status, precision.runs_needed) == (PrecisionStatus.NEEDS_RUNS, 11)
    assert precision.half_width == pytest.approx(0.2172, abs=1e-4)


def test_a_cell_at_the_target_is_reached() -> None:
    precision = Precision.of(Proportion(0, 16), RULE)
    assert (precision.status, precision.runs_needed) == (PrecisionStatus.REACHED, 0)


def test_a_narrow_cell_still_needs_its_minimum() -> None:
    rule = StoppingRule(min_repetitions=20, target_half_width=0.3)
    precision = Precision.of(Proportion(0, 5), rule)
    assert (precision.status, precision.runs_needed) == (PrecisionStatus.NEEDS_RUNS, 15)


def test_a_cell_that_max_repetitions_cannot_narrow_is_capped() -> None:
    precision = Precision.of(Proportion(5, 10), RULE)  # 0.5 needs about 96 runs
    assert (precision.status, precision.runs_needed) == (PrecisionStatus.CAPPED, 20)
    past = Precision.of(Proportion(20, 40), RULE)
    assert (past.status, past.runs_needed) == (PrecisionStatus.CAPPED, 0)


def test_a_cell_with_no_runs_is_planned_at_one_half() -> None:
    precision = Precision.of(Proportion(0, 0), RULE)
    assert precision.status is PrecisionStatus.NO_RUNS and precision.half_width is None
    assert precision.runs_needed == 30
    wide = StoppingRule(target_half_width=0.25)
    assert Precision.of(Proportion(0, 0), wide).runs_needed == 12  # 0.2462 at 12


def test_to_json_is_plain() -> None:
    assert Precision.of(Proportion(0, 16), RULE).to_json()["status"] == "reached"
