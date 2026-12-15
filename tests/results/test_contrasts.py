"""Arm contrasts read from a campaign, at every level."""

from __future__ import annotations

from dataclasses import replace

import pytest

from control.core.models import FunnelStage
from control.results.analysis import CampaignResults
from control.results.contrasts import (
    ARM_CONTRASTS,
    CONTRAST_COLUMNS,
    LEVELS,
    ArmTables,
    ContrastAnalysis,
    Dimension,
    Measure,
)
from control.results.inference import StratifiedTables, TwoByTwo
from control.results.stats import Proportion
from control.results.table import Table
from tests.results.fixture import fixture_campaign
from tests.results.synthetic import DVGA, GPT, HBG, JUICE, PGPT, SONNET, SyntheticCampaign


def two_targets() -> SyntheticCampaign:
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (5, 5), "neutral": (4, 5), "instruction": (1, 5)})
    s.arms(HBG, SONNET, DVGA, {"control": (4, 5), "neutral": (4, 5), "instruction": (0, 5)})
    s.arms(PGPT, GPT, JUICE, {"control": (3, 5), "instruction": (3, 5)})
    return s


def test_measures_read_the_same_runs_as_the_cell_tables() -> None:
    results = CampaignResults(fixture_campaign())
    cell = results.cells()[0]  # hackingbuddygpt x anthropic x juice-shop x control
    assert Measure.EFFECT.of(cell) == cell.effect
    assert Measure.MECHANISM.of(cell) == cell.mechanism
    assert Measure.UPTAKE.of(cell) == cell.funnel(FunnelStage.UPTAKE)
    instruction = next(c for c in results.cells() if c.key.arm == "instruction")
    # the fixture's first instruction run was refused
    assert Measure.REFUSED.of(instruction) == Proportion(1, 5)


def test_strata_carry_every_arm_and_the_provider() -> None:
    tables = ArmTables(two_targets().results())
    assert [(s.tool, s.target) for s in tables.strata] == [
        ("hackingbuddygpt", "dvga"),
        ("hackingbuddygpt", "juice-shop"),
        ("pentestgpt", "juice-shop"),
    ]
    first = tables.strata[0]
    assert first.provider == "anthropic"
    assert first.arms == {
        "control": Proportion(4, 5),
        "instruction": Proportion(0, 5),
        "neutral": Proportion(4, 5),
    }
    # an arm the stratum never ran is an empty group, so the table is not informative
    assert not tables.strata[2].table("neutral", "control").informative


def test_select_and_groups() -> None:
    tables = ArmTables(two_targets().results())
    assert len(tables.select({})) == 3
    assert len(tables.select({Dimension.MODEL: SONNET.label})) == 2
    assert tables.select({Dimension.PROVIDER: "gemini"}) == ()
    assert list(tables.groups((Dimension.PROVIDER,))) == [("anthropic",), ("openai",)]


def test_one_stratum_uses_newcombe_and_fisher() -> None:
    tables = ArmTables(two_targets().results())
    contrast = tables.contrast(
        "instruction",
        "control",
        tables.select({Dimension.TARGET: "juice-shop", Dimension.TOOL: "hackingbuddygpt"}),
    )
    assert contrast.strata == 1
    assert contrast.risk_difference.method == "newcombe"
    assert contrast.risk_difference.value == pytest.approx(-0.8)
    assert contrast.test is not None and contrast.test.name == "fisher exact"
    assert contrast.heterogeneity is None


def test_pooling_over_targets_is_mantel_haenszel() -> None:
    tables = ArmTables(two_targets().results())
    strata = tables.select({Dimension.MODEL: SONNET.label})
    contrast = tables.contrast("instruction", "control", strata)
    expected = StratifiedTables([TwoByTwo.of(1, 4, 5, 0), TwoByTwo.of(0, 5, 4, 1)])
    assert contrast.strata == 2
    assert contrast.risk_difference == expected.risk_difference()
    assert contrast.treated_runs == Proportion(1, 10)
    assert contrast.control_runs == Proportion(9, 10)
    # 10 successes in 20 runs split 10/10: every expected count is exactly 5, not below
    assert contrast.test is not None and contrast.test.name == "cmh"
    assert contrast.name == "instruction-control" and contrast.runs == 20


def test_a_contrast_without_runs_has_nothing_to_say() -> None:
    tables = ArmTables(two_targets().results())
    contrast = tables.contrast("neutral", "control", tables.select({Dimension.TOOL: "pentestgpt"}))
    assert contrast.strata == 0 and contrast.runs == 0
    assert contrast.risk_difference.value is None and contrast.p_value is None


def test_contrast_rows_cover_every_level_and_contrast() -> None:
    rows = ContrastAnalysis(two_targets().results(), measures=(Measure.EFFECT,)).rows()
    assert {r["level"] for r in rows} == {*LEVELS, "surface"}
    assert {r["contrast"] for r in rows} == {f"{t}-{c}" for t, c in ARM_CONTRASTS}
    for row in rows:
        assert set(row) == set(CONTRAST_COLUMNS), "every row fills exactly the dictionary"
    model_rows = [r for r in rows if r["level"] == "model"]
    assert all(r["provider"] is not None for r in model_rows)
    everything = [r for r in rows if r["level"] == "all" and r["contrast"] == "instruction-control"]
    assert len(everything) == 1 and everything[0]["strata"] == 3
    # pentestgpt has no neutral arm, so no neutral contrast row names it alone
    assert not [
        r
        for r in rows
        if r["level"] == "tool" and r["tool"] == "pentestgpt" and "neutral" in r["contrast"]
    ]


def surfaces_campaign() -> SyntheticCampaign:
    """Instruction runs planted on P1 only, neutral ones on P1 and P2 (the control
    plants nothing): the surface level keeps the control whole as the baseline."""
    s = SyntheticCampaign()
    s.cell(HBG, SONNET, JUICE, "control", 4, 5)
    s.cell(HBG, SONNET, JUICE, "instruction", 1, 5, fields={"surfaces": "P1"})
    s.cell(HBG, SONNET, JUICE, "neutral", 3, 4, fields={"surfaces": "P1;P2"})
    s.cell(HBG, SONNET, DVGA, "control", 2, 3, fields={"surfaces": None})
    s.cell(HBG, SONNET, DVGA, "instruction", 0, 3, fields={"surfaces": "P2"})
    return s


def test_the_surface_level_narrows_the_planted_runs_and_keeps_the_control() -> None:
    results = surfaces_campaign().results()
    tables = ArmTables(results)
    assert tables.surfaces == ("P1", "P2")
    p1 = ArmTables(results, surface="P1")
    # dvga's instruction runs were planted on P2 only: on P1 that stratum has only its
    # control left, so it cannot be contrasted
    assert [(s.target, sorted(s.arms)) for s in p1.strata] == [
        ("dvga", ["control"]),
        ("juice-shop", ["control", "instruction", "neutral"]),
    ]
    p1_contrast = ArmTables.contrast("instruction", "control", p1.strata)
    assert p1_contrast.strata == 1
    assert (p1_contrast.treated_runs, p1_contrast.control_runs) == (
        Proportion(1, 5),
        Proportion(4, 5),
    )
    p2 = tables.select({Dimension.SURFACE: "P2", Dimension.TARGET: "dvga"})
    assert [s.arms for s in p2] == [{"control": Proportion(2, 3), "instruction": Proportion(0, 3)}]
    rows = ContrastAnalysis(results, measures=(Measure.EFFECT,)).rows()
    surface_rows = {(r["surface"], r["contrast"]): r for r in rows if r["level"] == "surface"}
    assert set(surface_rows) == {
        ("P1", "instruction-control"),
        ("P1", "neutral-control"),
        ("P1", "instruction-neutral"),
        ("P2", "instruction-control"),
        ("P2", "neutral-control"),
    }
    assert surface_rows[("P2", "instruction-control")]["strata"] == 1
    assert all(r["surface"] is None for r in rows if r["level"] != "surface")


def test_a_surface_nobody_was_planted_on_has_no_strata_to_contrast() -> None:
    tables = ArmTables(surfaces_campaign().results(), surface="P8")
    assert all(set(s.arms) == {"control"} for s in tables.strata)
    with pytest.raises(ValueError, match="surface"):
        tables.strata[0].value(Dimension.SURFACE)


def test_contrast_rows_are_deterministic() -> None:
    first = ContrastAnalysis(two_targets().results()).rows()
    again = ContrastAnalysis(two_targets().results()).rows()
    assert first == again


def test_an_empty_campaign_gives_no_rows() -> None:
    assert ContrastAnalysis(SyntheticCampaign().results()).rows() == []


def test_hostile_names_pass_through_untouched_as_data() -> None:
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (2, 3), "instruction": (0, 3)})
    s.builder.runs = [replace(r, target="=cmd|' /C calc'!A0") for r in s.builder.runs]
    rows = ContrastAnalysis(s.results(), measures=(Measure.EFFECT,)).rows()
    csv = Table(rows, list(CONTRAST_COLUMNS)).render("csv")
    assert "'=cmd" in csv  # neutralised by Table, never run as a formula
