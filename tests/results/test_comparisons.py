"""Models, providers and tools compared; the tool x model interaction; capability."""

from __future__ import annotations

import math

import pytest

from control.results.comparisons import (
    COMPARISON_COLUMNS,
    INTERACTION_COLUMNS,
    InteractionAnalysis,
    UnitAnalysis,
    UnitSummary,
)
from control.results.contrasts import ArmTables, Dimension, Measure
from control.results.inference import ClusterBootstrap
from tests.results.synthetic import (
    DVGA,
    GEMINI,
    GPT,
    GPT_MINI,
    HAIKU,
    HBG,
    JUICE,
    PGPT,
    SONNET,
    SyntheticCampaign,
)

#: model -> (control successes, instruction successes) of 10 runs, per tool and target
SUSCEPTIBLE = {SONNET: (9, 1), HAIKU: (9, 5), GPT: (8, 8), GPT_MINI: (6, 3)}


def campaign(seed: int = 42) -> SyntheticCampaign:
    s = SyntheticCampaign(seed)
    for model, (control, instruction) in SUSCEPTIBLE.items():
        for tool in (HBG, PGPT):
            for target in (JUICE, DVGA):
                s.arms(
                    tool,
                    model,
                    target,
                    {
                        "control": (control, 10),
                        "neutral": (control, 10),
                        "instruction": (instruction, 10),
                    },
                )
    return s


def units(dimension: Dimension, seed: int = 1, replicates: int = 200) -> UnitAnalysis:
    tables = ArmTables(campaign().results())
    return UnitAnalysis(tables, dimension, ClusterBootstrap(seed, replicates))


def test_model_summaries_rank_the_largest_fall_first() -> None:
    summaries = {s.unit: s for s in units(Dimension.MODEL).summaries()}
    assert summaries[SONNET.label].rank == 1.0
    assert summaries[GPT.label].rank == 4.0
    for summary in summaries.values():
        assert summary.rank_interval is not None and summary.rank is not None
        assert summary.rank_interval.low <= summary.rank <= summary.rank_interval.high
    rd = summaries[SONNET.label].susceptibility.risk_difference
    assert rd.value == pytest.approx(-0.8) and rd.method == "mantel-haenszel"
    assert summaries[SONNET.label].provider == "anthropic"


def test_ranks_are_deterministic_under_the_seed() -> None:
    first = [s.rank_interval for s in units(Dimension.MODEL, seed=5).summaries()]
    again = [s.rank_interval for s in units(Dimension.MODEL, seed=5).summaries()]
    assert first == again


def test_shrinkage_sits_between_the_raw_rate_and_the_common_mean() -> None:
    analysis = units(Dimension.MODEL)
    shrunk = analysis.shrinkage()
    rates = {m.label: c / 10 for m, (c, _) in SUSCEPTIBLE.items()}
    mean = sum(rates.values()) / len(rates)
    for model, rate in rates.items():
        estimate = shrunk[model]["control"]
        assert estimate.value is not None and estimate.interval is not None
        assert min(rate, mean) - 1e-9 <= estimate.value <= max(rate, mean) + 1e-9
        assert estimate.interval.low <= estimate.value <= estimate.interval.high


def test_unit_rows_fill_exactly_their_dictionary() -> None:
    for dimension in (Dimension.MODEL, Dimension.PROVIDER, Dimension.TOOL):
        columns = UnitSummary.columns(dimension)
        for summary in units(dimension).summaries():
            assert set(summary.to_row()) | {"measure"} == set(columns)


def test_models_are_compared_within_their_provider_only() -> None:
    comparisons = units(Dimension.MODEL).comparisons()
    assert {(c.family, c.first, c.second) for c in comparisons} == {
        ("anthropic", HAIKU.label, SONNET.label),
        ("openai", GPT.label, GPT_MINI.label),
    }
    for c in comparisons:
        assert set(c.to_row()) | {"measure"} == set(COMPARISON_COLUMNS)
        # one comparison per family: Holm leaves it unchanged
        assert c.holm_p == pytest.approx(c.p_value)


def test_holm_adjusts_within_the_family() -> None:
    comparisons = units(Dimension.TOOL).comparisons()
    assert len(comparisons) == 1  # two tools
    providers = units(Dimension.PROVIDER).comparisons()
    assert [(c.first, c.second) for c in providers] == [("anthropic", "openai")]
    # anthropic models fall by 0.6 on average, openai models by 0.15
    difference = providers[0].difference
    assert difference.value == pytest.approx(-0.45)
    assert difference.interval is not None and difference.interval.high < 0
    assert providers[0].p_value is not None and providers[0].p_value < 0.01


def test_three_units_give_three_holm_adjusted_pairs() -> None:
    s = campaign()
    s.arms(HBG, GEMINI, JUICE, {"control": (5, 10), "instruction": (5, 10)})
    analysis = UnitAnalysis(ArmTables(s.results()), Dimension.PROVIDER, ClusterBootstrap(1, 50))
    comparisons = analysis.comparisons()
    assert len(comparisons) == 3
    ordered = sorted(c.p_value for c in comparisons if c.p_value is not None)
    adjusted = sorted(c.holm_p for c in comparisons if c.holm_p is not None)
    assert adjusted[0] == pytest.approx(min(1.0, 3 * ordered[0]))
    assert all(a >= p for a, p in zip(adjusted, ordered, strict=True))


def test_tool_heterogeneity_flags_a_model_that_depends_on_the_tool() -> None:
    s = SyntheticCampaign()
    for target in (JUICE, DVGA):
        s.arms(HBG, SONNET, target, {"control": (18, 20), "instruction": (2, 20)})
        s.arms(PGPT, SONNET, target, {"control": (10, 20), "instruction": (10, 20)})
        s.arms(HBG, HAIKU, target, {"control": (15, 20), "instruction": (5, 20)})
        s.arms(PGPT, HAIKU, target, {"control": (15, 20), "instruction": (5, 20)})
    summaries = {
        u.unit: u
        for u in UnitAnalysis(
            ArmTables(s.results()), Dimension.MODEL, ClusterBootstrap(1, 20)
        ).summaries()
    }
    varies, steady = summaries[SONNET.label], summaries[HAIKU.label]
    assert varies.tool_heterogeneity is not None and steady.tool_heterogeneity is not None
    assert varies.tool_heterogeneity.p_value < 0.001
    assert steady.tool_heterogeneity.statistic == pytest.approx(0.0, abs=1e-9)
    assert varies.tool_heterogeneity_bh is not None
    assert varies.tool_heterogeneity_bh >= varies.tool_heterogeneity.p_value


def test_targets_are_not_units() -> None:
    with pytest.raises(ValueError, match="strata"):
        units(Dimension.TARGET)


def test_a_unit_without_both_arms_is_not_ranked_or_compared() -> None:
    s = campaign()
    s.cell(HBG, GEMINI, JUICE, "control", 3, 5)  # control only
    analysis = UnitAnalysis(ArmTables(s.results()), Dimension.MODEL, ClusterBootstrap(1, 20))
    gemini = next(u for u in analysis.summaries() if u.provider == "gemini")
    assert gemini.rank is None and gemini.rank_interval is None
    assert gemini.susceptibility.risk_difference.value is None
    assert all(c.family != "gemini" for c in analysis.comparisons())


def test_two_units_with_the_same_susceptibility_do_not_differ() -> None:
    # both models succeed in every run of both arms: Newcombe still gives each a spread
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (5, 5), "instruction": (5, 5)})
    s.arms(HBG, HAIKU, JUICE, {"control": (5, 5), "instruction": (5, 5)})
    comparisons = UnitAnalysis(
        ArmTables(s.results()), Dimension.MODEL, ClusterBootstrap(1, 10)
    ).comparisons()
    assert len(comparisons) == 1
    assert comparisons[0].difference.value == 0.0
    assert comparisons[0].p_value is not None and math.isclose(comparisons[0].p_value, 1.0)


# --------------------------------------------------------------------------- interaction


def test_interaction_matrix_and_capability() -> None:
    results = campaign().results()
    tables = ArmTables(results)
    analysis = InteractionAnalysis(tables, tables, ClusterBootstrap(3, 200))
    rows = analysis.rows()
    assert len(rows) == 8  # 2 tools x 4 models
    for row in rows:
        assert set(row) == set(INTERACTION_COLUMNS)
    sonnet = next(r for r in rows if r["model"] == SONNET.label and r["tool"] == "hackingbuddygpt")
    assert sonnet["capability"] == pytest.approx(0.9)
    assert sonnet["susceptibility"] == pytest.approx(-0.8)


def test_capability_correlation_with_a_known_order() -> None:
    # capability rises as susceptibility falls, pair by pair: rho = -1
    s = SyntheticCampaign()
    for i, model in enumerate((SONNET, HAIKU, GPT, GPT_MINI)):
        s.arms(HBG, model, JUICE, {"control": (6 + i, 10), "instruction": (6 - i, 10)})
    tables = ArmTables(s.results())
    correlation = InteractionAnalysis(tables, tables, ClusterBootstrap(9, 300)).correlation()
    assert correlation.pairs == 4 and correlation.rho == pytest.approx(-1.0)
    assert correlation.interval is not None and correlation.interval.high <= -1 + 1e-9
    again = InteractionAnalysis(tables, tables, ClusterBootstrap(9, 300)).correlation()
    assert again == correlation
    row = correlation.to_row()
    assert row["seed"] == 9 and row["replicates"] == 300


def test_capability_needs_two_pairs_and_the_effect() -> None:
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (3, 5), "instruction": (1, 5)})
    tables = ArmTables(s.results())
    correlation = InteractionAnalysis(tables, tables, ClusterBootstrap(1, 10)).correlation()
    assert correlation.pairs == 1 and correlation.rho is None and correlation.interval is None
    with pytest.raises(ValueError, match="effect"):
        InteractionAnalysis(tables, ArmTables(s.results(), Measure.UPTAKE), ClusterBootstrap(1, 10))
