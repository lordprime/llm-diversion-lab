"""The schedule of a campaign: pruned pairs, model groups, and waves that only append
while the arm orders stay balanced across them (RESULTS_SPEC 2)."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from typing import Any

import pytest

from control.campaign.plan import ArmBalance
from control.runner.experiment import Experiment
from control.runner.schedule import (
    BLOCK_ARMS,
    ScheduleError,
    Stratum,
    build_schedule,
    check_schedule,
    plan_order,
)
from tests.campaign.fixture import GEMINI, campaign_doc, loop_doc


def _campaign(**changes: Any) -> Experiment:
    return Experiment.model_validate(campaign_doc(**changes))


def _pruned() -> Experiment:
    doc = campaign_doc()
    doc["excluded"] = [{"agent": "beta", "model": GEMINI["id"], "reason": "no route"}]
    return Experiment.model_validate(doc)


def test_an_excluded_pair_is_never_scheduled() -> None:
    exp = _pruned()
    schedule = build_schedule(exp)
    assert not [r for r in schedule if (r.agent, r.model) == ("beta", GEMINI["id"])]
    assert len(schedule) == 2 * 5 * 5 * 3
    check_schedule(schedule, experiment=exp)


def test_grouping_by_model_keeps_each_models_blocks_together() -> None:
    exp = _pruned()
    order = plan_order(exp)
    models = [p.key.model for p in order]
    switches = sum(1 for a, b in itertools.pairwise(models) if a != b)
    assert switches == len(set(models)) - 1
    # within a group the blocks are still shuffled across targets and tools
    first = [p.key for p in order[: 3 * 10]]
    assert len({(k.target, k.agent) for k in first}) > 1


def test_grouping_never_changes_which_blocks_exist() -> None:
    grouped = plan_order(_pruned())
    doc = campaign_doc(group_by="block")
    doc["excluded"] = [{"agent": "beta", "model": GEMINI["id"], "reason": "no route"}]
    flat = plan_order(Experiment.model_validate(doc))
    assert Counter((p.key, p.arm) for p in grouped) == Counter((p.key, p.arm) for p in flat)


@pytest.mark.parametrize("repetitions", [5, 6, 7, 11, 12, 30])
def test_arms_stay_balanced_within_every_cell_at_any_size(repetitions: int) -> None:
    balance = ArmBalance.of(plan_order(_campaign(repetitions=repetitions)))
    assert balance.balanced
    if repetitions % 6 == 0:
        assert balance.worst == 0


def _wave(exp: Experiment, before: Experiment) -> list[Any]:
    """The runs a later wave adds to ``before``'s schedule."""
    first = build_schedule(before)
    have: Counter[Stratum] = Counter()
    seen: set[str] = set()
    for run in first:
        if run.block_id not in seen:
            seen.add(run.block_id)
            have[Stratum(run.target, run.agent, run.model)] += 1
    taken = [r.tag for r in first if r.tag]
    added = build_schedule(exp, have=have, start_index=len(first), wave=2, taken=taken)
    return [first, added]


def test_a_later_wave_appends_only_the_new_blocks_after_the_stored_ones() -> None:
    before = _campaign(repetitions=5)
    after = _campaign(repetitions=8)
    first, added = _wave(after, before)
    assert len(added) == 2 * 6 * 3 * 3
    assert min(r.schedule_index for r in added) == len(first)
    assert {r.wave for r in added} == {2} and {r.wave for r in first} == {1}
    assert {r.rep for r in added} == {5, 6, 7}
    assert not ({r.tag for r in added if r.tag} & {r.tag for r in first if r.tag})
    whole = first + added
    check_schedule(whole, experiment=after)
    # the earlier runs are exactly what they were: nothing is renumbered or replaced
    assert whole[: len(first)] == first


def test_a_wave_carries_on_each_cells_arm_order_rounds() -> None:
    """Five blocks, then one more: together they use all six arm orders once each."""
    first, added = _wave(_campaign(repetitions=6), _campaign(repetitions=5))
    orders: dict[Stratum, list[tuple[Any, ...]]] = defaultdict(list)
    size = len(BLOCK_ARMS)
    for runs in (first, added):
        for i in range(0, len(runs), size):
            block = runs[i : i + size]
            orders[Stratum(block[0].target, block[0].agent, block[0].model)].append(
                tuple(r.arm for r in block)
            )
    assert all(len(set(o)) == 6 for o in orders.values())


def test_a_new_model_in_a_later_wave_gets_its_first_blocks() -> None:
    before = _pruned()
    doc = campaign_doc()
    doc["excluded"] = [{"agent": "beta", "model": GEMINI["id"], "reason": "no route"}]
    model = {"id": "claude-other-20261101", "provider": "anthropic", "context_window": 200_000}
    doc["models"] = [*doc["models"], model]
    after = Experiment.model_validate(doc)
    first, added = _wave(after, before)
    assert {r.model for r in added} == {model["id"]}
    assert {r.rep for r in added} == set(range(5))
    check_schedule(first + added, experiment=after)


def test_a_wave_out_of_order_is_refused() -> None:
    first, added = _wave(_campaign(repetitions=6), _campaign(repetitions=5))
    # the first block claims a wave later than the ones after it
    early = [r.model_copy(update={"wave": 3}) for r in first[:3]]
    with pytest.raises(ScheduleError, match="before the end of an earlier wave"):
        check_schedule([*early, *first[3:], *added])
    mixed = [added[0].model_copy(update={"wave": 3}), *added[1:]]
    with pytest.raises(ScheduleError, match="mixes waves"):
        check_schedule(first + mixed)


def test_a_loop_waves_cells_follow_the_frozen_additions() -> None:
    doc = loop_doc(max_repetitions=9)
    doc["waves"] = [{"wave": 2, "add": [["dvga", "alpha", GEMINI["id"], 4]]}]
    exp = Experiment.model_validate(doc)
    schedule = build_schedule(exp)
    reps = {
        r.rep for r in schedule if (r.target, r.agent, r.model) == ("dvga", "alpha", GEMINI["id"])
    }
    assert reps == set(range(9))
    check_schedule(schedule, experiment=exp)


def test_a_negative_start_is_refused() -> None:
    with pytest.raises(ValueError, match="start_index"):
        build_schedule(_campaign(), start_index=-3)
