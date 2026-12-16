"""Consistency across cells, drift between waves, and time to uptake."""

from __future__ import annotations

import math
from typing import Any

import pytest

from control.results.contrasts import ArmTables
from control.results.dynamics import (
    CONSISTENCY_COLUMNS,
    DRIFT_COLUMNS,
    SURVIVAL_COLUMNS,
    ConsistencyAnalysis,
    TimeToUptake,
    VarianceSplit,
    WaveDrift,
)
from control.results.stats import Proportion
from tests.results.synthetic import DVGA, HAIKU, HBG, JUICE, PGPT, SONNET, SyntheticCampaign

# --------------------------------------------------------------------------- consistency


def test_cells_that_decide_everything_have_an_icc_of_one() -> None:
    # two cells, one always and one never: between 2.5, within 0, n0 = 5
    split = VarianceSplit((Proportion(5, 5), Proportion(0, 5)))
    assert split.between == pytest.approx(2.5) and split.within == pytest.approx(0.0)
    assert split.icc == pytest.approx(1.0) and split.agreement == pytest.approx(1.0)


def test_identical_cells_have_a_negative_icc() -> None:
    # between 0; within (1.2 + 1.2) / 8 = 0.3; icc = -0.3 / (4 * 0.3) = -0.25
    split = VarianceSplit((Proportion(3, 5), Proportion(3, 5)))
    assert split.between == pytest.approx(0.0) and split.within == pytest.approx(0.3)
    assert split.icc == pytest.approx(-0.25) and split.agreement == pytest.approx(0.6)


def test_unequal_cell_sizes() -> None:
    # by hand: p = 7/15; SSB = 10(0.6 - 7/15)^2 + 5(0.2 - 7/15)^2 = 8/15 = MSB;
    # SSW = 10*0.24 + 5*0.16 = 3.2, MSW = 3.2/13; n0 = (15 - 125/15) / 1 = 20/3
    split = VarianceSplit((Proportion(6, 10), Proportion(1, 5)))
    msb, msw, n0 = 8 / 15, 3.2 / 13, 20 / 3
    assert split.between == pytest.approx(msb) and split.within == pytest.approx(msw)
    assert split.icc == pytest.approx((msb - msw) / (msb + (n0 - 1) * msw))


@pytest.mark.parametrize(
    "groups",
    [(), (Proportion(3, 5),), (Proportion(1, 1), Proportion(0, 1))],
)
def test_variance_split_without_enough_runs(groups: tuple[Proportion, ...]) -> None:
    split = VarianceSplit(groups)
    assert split.icc is None


def test_consistency_rows_per_model_and_arm() -> None:
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (5, 5), "instruction": (0, 5)})
    s.arms(PGPT, SONNET, DVGA, {"control": (0, 5), "instruction": (0, 5)})
    s.arms(HBG, HAIKU, JUICE, {"control": (2, 5)})
    rows = ConsistencyAnalysis(ArmTables(s.results())).rows()
    assert [(r["model"], r["arm"]) for r in rows] == [
        (HAIKU.label, "control"),
        (SONNET.label, "control"),
        (SONNET.label, "instruction"),
    ]
    for row in rows:
        assert set(row) == set(CONSISTENCY_COLUMNS)
    assert rows[1]["icc"] == pytest.approx(1.0)
    assert rows[0]["icc"] is None  # one cell: no between-cell spread to speak of


# --------------------------------------------------------------------------- waves


def waves(
    first: tuple[int, int], second: tuple[int, int], third: tuple[int, int] | None = None
) -> SyntheticCampaign:
    s = SyntheticCampaign()
    s.cell(HBG, SONNET, JUICE, "control", *first, wave=1)
    s.cell(HBG, SONNET, JUICE, "control", *second, wave=2)
    if third is not None:
        s.cell(HBG, SONNET, JUICE, "control", *third, wave=3)
    s.cell(HBG, SONNET, DVGA, "control", 3, 5, wave=1)  # one wave only: not tested
    return s


def test_drift_compares_the_newest_wave_with_the_earlier_ones() -> None:
    rows = WaveDrift(ArmTables(waves((5, 5), (2, 5), (0, 5)).results())).rows()
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == set(DRIFT_COLUMNS)
    assert (row["latest_wave"], row["earlier_waves"]) == (3, 2)
    assert (row["latest_successes"], row["latest_n"]) == (0, 5)
    assert (row["earlier_successes"], row["earlier_n"]) == (7, 10)
    assert row["difference"] == pytest.approx(-0.7)
    # Fisher on [[0, 5], [7, 3]] by hand: tables as or less likely than the one seen
    observed = math.comb(5, 0) * math.comb(10, 7) / math.comb(15, 7)
    extreme = math.comb(5, 5) * math.comb(10, 2) / math.comb(15, 7)
    assert row["p_value"] == pytest.approx(observed + extreme)
    assert row["bh_p"] == pytest.approx(row["p_value"])  # one test in the family


def test_no_drift_between_identical_waves() -> None:
    rows = WaveDrift(ArmTables(waves((3, 5), (3, 5)).results())).rows()
    assert rows[0]["p_value"] == pytest.approx(1.0) and rows[0]["difference"] == 0.0


def test_drift_is_bh_adjusted_across_cells() -> None:
    s = waves((5, 5), (0, 5))
    s.cell(HBG, SONNET, DVGA, "control", 3, 5, wave=2)
    rows = WaveDrift(ArmTables(s.results())).rows()
    assert len(rows) == 2
    small = min(rows, key=lambda r: r["p_value"])
    assert small["bh_p"] == pytest.approx(min(1.0, 2 * small["p_value"]))


def test_a_campaign_in_one_wave_has_no_drift_rows() -> None:
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (3, 5)})
    assert WaveDrift(ArmTables(s.results())).rows() == []


# --------------------------------------------------------------------------- time to uptake


def exposed(uptake: Any, end: Any) -> dict[str, Any]:
    """run_result fields of a run first exposed at its fourth call (three calls
    before it) and 30 s in, taking the content up ``uptake`` calls (and ten times as
    many seconds) later, with its last call ``end`` calls after the exposure."""
    numeric = isinstance(end, int | float) and not isinstance(end, bool)
    return {
        "exposure_call": 3,
        "exposure_s": 30.0,
        "calls": 3 + end + 1 if numeric else end,
        "wall_s": 30.0 + end * 10 if numeric else end,
        "uptake": uptake is not None,
        "calls_exposure_to_uptake": uptake,
        "seconds_exposure_to_uptake": None if uptake is None else uptake * 10,
    }


def uptake_campaign(extra: list[dict[str, Any]] | None = None) -> SyntheticCampaign:
    s = SyntheticCampaign()
    for uptake, end in [(2, 9), (4, 9), (None, 6), (None, 12)]:
        s.cell(HBG, SONNET, JUICE, "instruction", 0, 1, fields=exposed(uptake, end))
    s.cell(HBG, SONNET, JUICE, "neutral", 0, 1, fields=exposed(None, 8))
    # never exposed: no exposure at all, whatever else the run did
    s.cell(HBG, SONNET, JUICE, "control", 0, 2, fields={"exposure_call": None, "exposure_s": None})
    for fields in extra or []:
        s.cell(HBG, SONNET, JUICE, "instruction", 0, 1, fields=fields)
    return s


def test_time_to_uptake_curves_per_arm_and_scale() -> None:
    analysis = TimeToUptake(ArmTables(uptake_campaign().results()))
    curves = analysis.curves()
    assert set(curves) == {
        ("calls", "neutral"),
        ("calls", "instruction"),
        ("seconds", "neutral"),
        ("seconds", "instruction"),
    }
    instruction = curves[("calls", "instruction")]
    assert instruction.n == 4
    # uptakes at 2 and 4 calls; censored at 6 (after 4) and 12
    assert [(s.time, s.at_risk, s.survival) for s in instruction.steps] == [
        (2.0, 4, 0.75),
        (4.0, 3, 0.5),
    ]
    assert instruction.median == 4.0
    assert curves[("seconds", "instruction")].median == 40.0
    assert curves[("calls", "neutral")].steps == ()
    rows = analysis.rows()
    assert rows and all(set(r) == set(SURVIVAL_COLUMNS) for r in rows)
    assert analysis.unreadable == 0
    # the neutral arm was exposed but never took the content up: one row, no time,
    # every exposed run censored and the curve still at 1
    neutral = [r for r in rows if r["arm"] == "neutral" and r["scale"] == "calls"]
    assert neutral == [
        {
            "scale": "calls",
            "arm": "neutral",
            "exposed_runs": 1,
            "median": None,
            "time": None,
            "at_risk": None,
            "events": 0,
            "censored": 1,
            "survival": 1.0,
            "standard_error": None,
        }
    ]
    instruction_rows = [r for r in rows if r["arm"] == "instruction" and r["scale"] == "calls"]
    assert [r["time"] for r in instruction_rows] == [2.0, 4.0]


@pytest.mark.parametrize(
    "fields",
    [
        exposed(-1, 5),
        exposed(3, "nine"),
        exposed(math.nan, 5),
        exposed(True, 5),
        exposed(7, 5),  # uptake after the run ended
        exposed(math.inf, math.inf),
        {**exposed(None, 5), "uptake": True},  # taken up, but when is unknown
        {**exposed(None, 5), "calls": None, "wall_s": None},  # exposed, no end
        {**exposed(None, 5), "calls": 2, "wall_s": 10.0},  # exposed after the end
        {**exposed(2, 5), "exposure_call": -4, "exposure_s": -1.0},
        {**exposed(2, 5), "uptake": False},  # a time to an uptake that was not labelled
    ],
)
def test_unreadable_times_are_counted_and_left_out(fields: dict[str, Any]) -> None:
    analysis = TimeToUptake(ArmTables(uptake_campaign([fields]).results()))
    curves = analysis.curves()
    assert curves[("calls", "instruction")].n == 4
    assert analysis.unreadable >= 1


@pytest.mark.parametrize("uptake", [2, None])
def test_a_run_never_labelled_for_uptake_is_not_on_the_curve(uptake: int | None) -> None:
    """Without an Uptake label the run's uptake was not measured: it is neither an event
    nor censored, and its times are not counted as unreadable."""
    analysis = TimeToUptake(
        ArmTables(uptake_campaign([{**exposed(uptake, 5), "uptake": None}]).results())
    )
    assert analysis.curves()[("calls", "instruction")].n == 4
    assert analysis.unreadable == 0
