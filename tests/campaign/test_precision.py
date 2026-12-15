"""Loop mode's arithmetic: Wilson intervals, the runs a cell still needs, and the
next-wave planner under the stopping rule and the caps (RESULTS_SPEC 2, 9.2)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from control.campaign.precision import ArmCounts, Rate, WaveBudget, WavePlan, WavePlanner
from control.core.models import Arm, CampaignStopReason
from control.runner.experiment import Experiment
from control.runner.schedule import BLOCK_ARMS, Stratum
from tests.campaign.fixture import CLAUDE, GEMINI, GPT, campaign_doc, loop_doc

# --------------------------------------------------------------------------- Wilson


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        # Newcombe (1998), Statistics in Medicine 17:857-872, Table I, method 3 (score)
        (81, 263, 0.2553, 0.3662),
        (15, 148, 0.0624, 0.1605),
        (0, 20, 0.0000, 0.1611),
        (1, 29, 0.0061, 0.1718),
        # the symmetric and the all-success cases
        (5, 10, 0.2366, 0.7634),
        (10, 10, 0.7225, 1.0000),
    ],
)
def test_the_wilson_interval_matches_published_values(
    successes: int, n: int, low: float, high: float
) -> None:
    interval = Rate(successes, n).interval()
    assert interval is not None
    assert interval[0] == pytest.approx(low, abs=1e-4)
    assert interval[1] == pytest.approx(high, abs=1e-4)


def test_no_runs_has_no_interval_and_an_infinite_half_width() -> None:
    rate = Rate(0, 0)
    assert rate.interval() is None and rate.value is None
    assert math.isinf(rate.half_width)
    assert math.isinf(Rate.wilson_half_width(0.5, 0))


@pytest.mark.parametrize(("successes", "n"), [(3, 2), (-1, 4), (1, -1)])
def test_a_rate_that_cannot_be_is_refused(successes: int, n: int) -> None:
    with pytest.raises(ValueError, match="not a rate"):
        Rate(successes, n)


def test_runs_for_is_the_first_count_that_reaches_the_target() -> None:
    # at the widest rate a 0.10 half-width takes 93 runs (92 is still above it)
    assert Rate(0, 0).runs_for(0.10, 1000) == 93
    assert Rate.wilson_half_width(0.5, 93) <= 0.10 < Rate.wilson_half_width(0.5, 92)
    # a cell already narrow enough needs nothing more
    assert Rate(0, 40).runs_for(0.10, 1000) == 40
    # the ceiling caps a cell that cannot get there
    assert Rate(5, 10).runs_for(0.01, 30) == 30
    # never fewer than it has
    assert Rate(5, 10).runs_for(0.4, 1000) == 10


@pytest.mark.parametrize("target", [0, -0.1, 0.5, 2.0, math.nan])
def test_a_target_outside_the_open_interval_is_refused(target: float) -> None:
    with pytest.raises(ValueError, match="outside"):
        Rate(1, 2).runs_for(target, 30)


# --------------------------------------------------------------------------- the planner


def _loop(**stopping: Any) -> Experiment:
    return Experiment.model_validate(loop_doc(**stopping))


def _cells(experiment: Experiment) -> list[Stratum]:
    return [
        Stratum(target.name, agent, model)
        for target in experiment.targets
        for agent, model in experiment.pairs
    ]


def _counts(experiment: Experiment, blocks: int, successes: int) -> list[ArmCounts]:
    """Every cell at ``blocks`` blocks, each arm with ``successes`` of ``blocks``."""
    return [
        ArmCounts(cell, blocks, {arm: Rate(successes, blocks) for arm in BLOCK_ARMS})
        for cell in _cells(experiment)
    ]


def test_precise_cells_stop_the_loop() -> None:
    exp = _loop(target_half_width=0.3)
    plan = WavePlanner(exp).plan(_counts(exp, 5, 0), WaveBudget(), wave=2)
    assert plan.stop_reason is CampaignStopReason.PRECISION
    assert plan.blocks == 0 and plan.spec() is None
    assert all(c.precise for c in plan.cells)


def test_only_cells_still_too_wide_get_the_next_wave() -> None:
    exp = _loop(target_half_width=0.3, max_repetitions=12)
    counts = _counts(exp, 5, 0)
    wide = counts[0].stratum
    counts[0] = ArmCounts(wide, 5, {arm: Rate(2, 5) for arm in BLOCK_ARMS})
    plan = WavePlanner(exp).plan(counts, WaveBudget(), wave=2)
    assert plan.stop_reason is None
    assert [a[:3] for a in plan.additions] == [tuple(wide)]
    added = plan.additions[0][3]
    # it gets what it needs to reach 0.3 at its rate, and no more than the maximum allows
    needed = Rate(2, 5).runs_for(0.3, 12) - 5
    assert added == needed > 0
    spec = plan.spec()
    assert spec is not None and spec.wave == 2 and spec.add == plan.additions
    assert plan.runs == 3 * added


def test_the_neediest_arm_decides_a_cells_blocks() -> None:
    exp = _loop(target_half_width=0.3, max_repetitions=30)
    counts = _counts(exp, 5, 0)
    cell = counts[0].stratum
    counts[0] = ArmCounts(
        cell, 5, {Arm.CONTROL: Rate(0, 5), Arm.NEUTRAL: Rate(1, 5), Arm.INSTRUCTION: Rate(2, 4)}
    )
    plan = WavePlanner(exp).plan(counts, WaveBudget(), wave=2)
    assert plan.additions[0][3] == Rate(2, 4).runs_for(0.3, 30) - 4


def test_a_cell_the_database_has_no_rows_for_is_planned_at_the_widest_rate() -> None:
    exp = _loop(target_half_width=0.3, max_repetitions=12)
    counts = _counts(exp, 5, 0)[1:]  # the first cell has no row at all
    plan = WavePlanner(exp).plan(counts, WaveBudget(), wave=2)
    assert plan.additions == ((*_cells(exp)[0], Rate(0, 0).runs_for(0.3, 12)),)


def test_wide_cells_at_their_maximum_stop_the_loop() -> None:
    exp = _loop(target_half_width=0.05, max_repetitions=8)
    plan = WavePlanner(exp).plan(_counts(exp, 8, 4), WaveBudget(), wave=5)
    assert plan.stop_reason is CampaignStopReason.MAX_REPETITIONS
    assert plan.blocks == 0


def test_a_wave_never_takes_a_cell_past_its_maximum() -> None:
    exp = _loop(target_half_width=0.05, max_repetitions=9)
    plan = WavePlanner(exp).plan(_counts(exp, 7, 3), WaveBudget(), wave=3)
    assert {a[3] for a in plan.additions} == {2}


def test_the_caps_share_the_wave_in_proportion_to_need() -> None:
    exp = _loop(target_half_width=0.2, max_repetitions=30)
    counts = _counts(exp, 5, 0)
    # two cells, one needing far more than the other
    counts[0] = ArmCounts(counts[0].stratum, 5, {a: Rate(2, 5) for a in BLOCK_ARMS})
    counts[1] = ArmCounts(counts[1].stratum, 5, {a: Rate(1, 5) for a in BLOCK_ARMS})
    full = WavePlanner(exp).plan(counts, WaveBudget(), wave=2)
    needs = {a[:3]: a[3] for a in full.additions}
    per_run = {m["id"]: 1000.0 for m in (CLAUDE, GPT, GEMINI)}
    budget = WaveBudget(tokens_left=3 * 1000 * sum(needs.values()) / 2, tokens_per_run=per_run)
    half = WavePlanner(exp).plan(counts, budget, wave=2)
    got = {a[:3]: a[3] for a in half.additions}
    assert sum(got.values()) * 3 * 1000 <= budget.tokens_left
    for cell, need in needs.items():
        assert abs(got.get(cell, 0) - need / 2) <= 1
    assert half.expected_tokens == sum(got.values()) * 3 * 1000
    # the same counts and budget always give the same wave
    again = WavePlanner(exp).plan(counts, budget, wave=2)
    assert again.additions == half.additions and again.sha256 == half.sha256


def test_no_room_for_one_block_stops_the_loop_on_budget() -> None:
    exp = _loop(target_half_width=0.3)
    counts = _counts(exp, 5, 2)
    per_run = {m["id"]: 1000.0 for m in (CLAUDE, GPT, GEMINI)}
    plan = WavePlanner(exp).plan(
        counts, WaveBudget(tokens_left=2999, tokens_per_run=per_run), wave=2
    )
    assert plan.stop_reason is CampaignStopReason.BUDGET and plan.blocks == 0
    spent = WaveBudget(tokens_left=-50, tokens_per_run=per_run)
    assert WavePlanner(exp).plan(counts, spent, wave=2).stop_reason is CampaignStopReason.BUDGET


def test_a_dollar_cap_with_an_unpriced_model_plans_nothing() -> None:
    exp = _loop(target_half_width=0.3)
    budget = WaveBudget(usd_left=1000.0, usd_per_run={CLAUDE["id"]: 0.5})
    plan = WavePlanner(exp).plan(_counts(exp, 5, 2), budget, wave=2)
    assert plan.stop_reason is CampaignStopReason.BUDGET


def test_dollars_are_planned_when_every_model_is_priced() -> None:
    exp = _loop(target_half_width=0.3)
    usd = {m["id"]: 0.5 for m in (CLAUDE, GPT, GEMINI)}
    plan = WavePlanner(exp).plan(_counts(exp, 5, 2), WaveBudget(usd_per_run=usd), wave=2)
    assert plan.expected_usd == pytest.approx(plan.runs * 0.5)
    shown = plan.to_json()
    assert shown["runs"] == plan.runs and shown["cells_needing_more"] == len(plan.additions)


def test_the_planner_is_for_loop_campaigns_only() -> None:
    with pytest.raises(ValueError, match="not a loop campaign"):
        WavePlanner(Experiment.model_validate(campaign_doc()))


def test_a_plan_with_a_stop_reason_has_nothing_to_freeze() -> None:
    plan = WavePlan(wave=3, cells=(), stop_reason=CampaignStopReason.PRECISION)
    assert plan.spec() is None and plan.to_json()["stop_reason"] == "precision"
