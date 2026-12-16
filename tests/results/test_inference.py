"""The numerical methods against values published in the literature.

Every reference value names its source next to it. Values are checked to the number of
decimals the source prints.
"""

from __future__ import annotations

import math

import pytest

from control.results.inference import (
    BetaBinomialPrior,
    BetaDistribution,
    ChiSquare,
    ClusterBootstrap,
    Estimate,
    KaplanMeier,
    Multiplicity,
    RankCorrelation,
    StratifiedTables,
    TwoByTwo,
    z_for,
)
from control.results.stats import Interval, Proportion


def close(value: float | None, expected: float, places: int) -> bool:
    return value is not None and round(value, places) == pytest.approx(expected, abs=1e-12)


# --------------------------------------------------------------------------- Wilson


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        # Newcombe RG (1998a) "Two-sided confidence intervals for the single proportion:
        # comparison of seven methods", Stat Med 17:857-872, Table I, method 3 (score).
        (81, 263, 0.2553, 0.3662),
        (15, 148, 0.0624, 0.1605),
        (0, 20, 0.0000, 0.1611),
        (1, 29, 0.0061, 0.1718),
    ],
)
def test_wilson_matches_newcombe_1998a(k: int, n: int, low: float, high: float) -> None:
    interval = Proportion(k, n).wilson()
    assert interval is not None
    assert close(interval.low, low, 4) and close(interval.high, high, 4)


# --------------------------------------------------------------------------- Newcombe


@pytest.mark.parametrize(
    ("a", "n1", "c", "n0", "low", "high"),
    [
        # Newcombe RG (1998b) "Interval estimation for the difference between independent
        # proportions: comparison of eleven methods", Stat Med 17:873-890, Table II,
        # method 10 (hybrid score), examples (a), (b), (d), (e), (f), (g), (h).
        (56, 70, 48, 80, 0.0524, 0.3339),
        (9, 10, 3, 10, 0.1705, 0.8090),
        (5, 56, 0, 29, -0.0381, 0.1926),
        (0, 10, 0, 20, -0.1611, 0.2775),
        (0, 10, 0, 10, -0.2775, 0.2775),
        (10, 10, 0, 20, 0.6791, 1.0000),
        (10, 10, 0, 10, 0.6075, 1.0000),
    ],
)
def test_newcombe_matches_newcombe_1998b(
    a: int, n1: int, c: int, n0: int, low: float, high: float
) -> None:
    estimate = TwoByTwo(Proportion(a, n1), Proportion(c, n0)).risk_difference()
    assert estimate.method == "newcombe"
    assert estimate.value == pytest.approx(a / n1 - c / n0)
    assert estimate.interval is not None
    assert close(estimate.interval.low, low, 4) and close(estimate.interval.high, high, 4)


def test_newcombe_without_runs_in_a_group_is_none() -> None:
    estimate = TwoByTwo(Proportion(3, 5), Proportion(0, 0)).risk_difference()
    assert estimate.value is None and estimate.interval is None
    assert estimate.half_width is None and estimate.standard_error is None


def test_newcombe_at_a_wider_level_is_wider() -> None:
    table = TwoByTwo(Proportion(4, 5), Proportion(1, 5))
    narrow, wide = table.risk_difference(0.90), table.risk_difference(0.99)
    assert narrow.half_width is not None and wide.half_width is not None
    assert wide.half_width > narrow.half_width


@pytest.mark.parametrize("level", [0.0, 1.0, -0.5, 1.5, math.nan])
def test_absurd_confidence_levels_are_refused(level: float) -> None:
    with pytest.raises(ValueError, match="confidence level"):
        z_for(level)


# --------------------------------------------------------------------------- ratios


def test_ratios_match_agresti_physicians_health_study() -> None:
    # Agresti A (2007) An Introduction to Categorical Data Analysis, 2nd ed., sections
    # 2.2.4 and 2.3.3: myocardial infarction, placebo 189/11034 against aspirin
    # 104/11037. Relative risk 1.82 with lower 95% bound 1.43; odds ratio 1.83
    # (1.44, 2.33). The log-scale interval is symmetric about the log of the estimate,
    # so the risk ratio's upper bound is checked through that identity.
    table = TwoByTwo(Proportion(189, 11034), Proportion(104, 11037))
    rr, odds = table.risk_ratio(), table.odds_ratio()
    assert rr.interval is not None and odds.interval is not None and rr.value is not None
    assert close(rr.value, 1.82, 2)
    assert close(rr.interval.low, 1.43, 2)
    assert rr.interval.high == pytest.approx(rr.value**2 / rr.interval.low)
    assert close(odds.value, 1.83, 2)
    assert close(odds.interval.low, 1.44, 2) and close(odds.interval.high, 2.33, 2)
    assert not rr.corrected and not odds.corrected


def test_haldane_is_applied_only_for_a_zero_cell_and_flagged() -> None:
    table = TwoByTwo.of(0, 5, 5, 0)  # treated never, control always
    rr, odds = table.risk_ratio(), table.odds_ratio()
    assert rr.corrected and odds.corrected
    # with 0.5 in every cell: (0.5/6) / (5.5/6) and (0.5*0.5)/(5.5*5.5)
    assert rr.value == pytest.approx(0.5 / 5.5)
    assert odds.value == pytest.approx(0.25 / 30.25)
    clean = TwoByTwo.of(2, 3, 4, 1)
    assert not clean.risk_ratio().corrected and not clean.odds_ratio().corrected


def test_a_zero_failure_cell_needs_no_correction_for_the_risk_ratio() -> None:
    table = TwoByTwo.of(5, 0, 3, 2)  # the risk ratio is 5/3 and its variance finite
    assert not table.risk_ratio().corrected
    assert table.odds_ratio().corrected  # the odds ratio would be infinite


def test_ratios_without_runs_are_none() -> None:
    empty = StratifiedTables([TwoByTwo(Proportion(0, 0), Proportion(1, 2))])
    assert len(empty) == 0
    assert empty.risk_ratio().value is None and empty.odds_ratio().value is None
    assert empty.risk_difference().value is None
    assert empty.cmh() is None and empty.exact() is None and empty.association() is None


# --------------------------------------------------------------------------- exact tests


def test_fisher_matches_the_tea_tasting_experiment() -> None:
    # Agresti A (2002) Categorical Data Analysis, 2nd ed., section 3.5.2, Table 3.8:
    # Fisher's tea taster, 3 of 4 cups right; two-sided P = 0.486.
    result = TwoByTwo.of(3, 1, 1, 3).fisher()
    assert result is not None and result.name == "fisher exact"
    assert close(result.p_value, 0.486, 3)


def test_fisher_of_an_extreme_table() -> None:
    # all 5 against none of 5: 2 / C(10, 5) = 2/252 (both tails are equally extreme)
    result = TwoByTwo.of(5, 0, 0, 5).fisher()
    assert result is not None
    assert result.p_value == pytest.approx(2 / 252)


def test_fisher_of_a_table_with_no_variation_is_one() -> None:
    result = TwoByTwo.of(0, 5, 0, 5).fisher()
    assert result is not None and result.p_value == pytest.approx(1.0)


# --------------------------------------------------------------------------- pooling

#: R Core Team, documentation of stats::mantelhaen.test, example "Rabbits" (data from
#: Agresti A (1990) Categorical Data Analysis, p. 233): penicillin level strata,
#: (cured, died) without delay against (cured, died) with a 1.5 h delay.
RABBITS = [
    TwoByTwo.of(0, 6, 0, 5),
    TwoByTwo.of(3, 3, 0, 6),
    TwoByTwo.of(6, 0, 2, 4),
    TwoByTwo.of(5, 1, 6, 0),
    TwoByTwo.of(2, 0, 5, 0),
]

#: SAS Institute, SAS/STAT User's Guide, PROC FREQ example "Cochran-Mantel-Haenszel
#: Statistics" (the migraine data): treatment (better, same) for active against
#: placebo, by gender.
MIGRAINE = [TwoByTwo.of(16, 11, 5, 20), TwoByTwo.of(12, 16, 7, 19)]


def test_cmh_and_mantel_haenszel_odds_ratio_match_r_rabbits() -> None:
    # R prints: Mantel-Haenszel X-squared = 3.9286, df = 1, p-value = 0.04747;
    # 95 percent CI 1.026713 47.725133; common odds ratio 7.
    pooled = StratifiedTables(RABBITS)
    corrected = pooled.cmh(correct=True)
    assert corrected is not None and corrected.df == 1
    assert close(corrected.statistic, 3.9286, 4)
    assert close(corrected.p_value, 0.04747, 5)
    odds = pooled.odds_ratio()
    assert odds.interval is not None and not odds.corrected
    assert odds.value == pytest.approx(7.0)
    assert close(odds.interval.low, 1.026713, 6) and close(odds.interval.high, 47.725133, 6)


def test_exact_conditional_test_matches_r_rabbits() -> None:
    # R, mantelhaen.test(Rabbits, exact = TRUE): p-value = 0.03994.
    exact = StratifiedTables(RABBITS).exact()
    assert exact is not None and exact.name == "exact conditional"
    assert close(exact.p_value, 0.03994, 5)


def test_pooled_statistics_match_sas_migraine() -> None:
    # SAS prints: CMH nonzero correlation 8.3052, p 0.0040; Mantel-Haenszel common odds
    # ratio 3.3132 (1.4456, 7.5934); relative risk (column 1) 2.1636 (1.2336, 3.7948);
    # Breslow-Day chi-square 1.4929, DF 1, Pr > ChiSq 0.2218.
    pooled = StratifiedTables(MIGRAINE)
    cmh = pooled.cmh()
    assert cmh is not None
    assert close(cmh.statistic, 8.3052, 4) and close(cmh.p_value, 0.0040, 4)
    odds = pooled.odds_ratio()
    assert odds.interval is not None
    assert close(odds.value, 3.3132, 4)
    assert close(odds.interval.low, 1.4456, 4) and close(odds.interval.high, 7.5934, 4)
    rr = pooled.risk_ratio()
    assert rr.interval is not None
    assert close(rr.value, 2.1636, 4)
    assert close(rr.interval.low, 1.2336, 4) and close(rr.interval.high, 3.7948, 4)
    bd = pooled.breslow_day()
    assert bd is not None and bd.df == 1
    assert close(bd.statistic, 1.4929, 4) and close(bd.p_value, 0.2218, 4)
    # the expected counts are all above 5, so the CMH test is the one reported
    association = pooled.association()
    assert association is not None and association.name == "cmh"


def test_mantel_haenszel_estimates_match_the_tolbutamide_example() -> None:
    # Rothman KJ, Greenland S, Lash TL, Modern Epidemiology (the UGDP tolbutamide data
    # stratified by age, deaths/total): tolbutamide 8/106 and 22/98, placebo 5/120 and
    # 16/85. Mantel-Haenszel risk difference 0.035, risk ratio 1.33.
    pooled = StratifiedTables([TwoByTwo.of(8, 98, 5, 115), TwoByTwo.of(22, 76, 16, 69)])
    rd = pooled.risk_difference()
    assert rd.method == "mantel-haenszel"
    assert close(rd.value, 0.035, 3)
    assert close(pooled.risk_ratio().value, 1.33, 2)


@pytest.mark.parametrize(("a", "b", "c", "d"), [(5, 5, 5, 5), (8, 2, 2, 8), (3, 7, 9, 1)])
def test_sato_variance_of_one_stratum_is_the_wald_variance(a: int, b: int, c: int, d: int) -> None:
    # Sato T (1989) Biometrics 45:1323-1324: with one stratum the variance reduces to
    # p1(1 - p1)/n1 + p0(1 - p0)/n0. Two identical strata give the same estimate and
    # half the variance.
    p1, p0 = a / (a + b), c / (c + d)
    wald = p1 * (1 - p1) / (a + b) + p0 * (1 - p0) / (c + d)
    twice = StratifiedTables([TwoByTwo.of(a, b, c, d)] * 2).risk_difference()
    assert twice.value == pytest.approx(p1 - p0)
    assert twice.standard_error == pytest.approx(math.sqrt(wald / 2))


def test_zero_pooled_variance_falls_back_to_newcombe() -> None:
    pooled = StratifiedTables([TwoByTwo.of(0, 5, 0, 5)] * 3)
    rd = pooled.risk_difference()
    assert rd.value == 0.0 and rd.method == "mantel-haenszel+newcombe"
    assert rd.interval is not None and rd.interval.low < 0 < rd.interval.high
    # no stratum varies: there is nothing for CMH or Breslow-Day to test
    assert pooled.cmh() is None and pooled.breslow_day() is None
    exact = pooled.exact()
    assert exact is not None and exact.p_value == pytest.approx(1.0)


def test_small_expected_counts_switch_to_the_exact_test() -> None:
    pooled = StratifiedTables([TwoByTwo.of(1, 4, 0, 5), TwoByTwo.of(2, 3, 0, 5)])
    assert pooled.small_expected
    result = pooled.association()
    assert result is not None and result.name == "exact conditional"


def test_breslow_day_needs_two_informative_strata_and_a_finite_ratio() -> None:
    assert StratifiedTables([MIGRAINE[0]]).breslow_day() is None
    # every treated run succeeds and no control run does: the common ratio is infinite
    assert StratifiedTables([TwoByTwo.of(5, 0, 0, 5)] * 2).breslow_day() is None


def test_breslow_day_is_zero_when_the_strata_share_one_ratio() -> None:
    bd = StratifiedTables([TwoByTwo.of(6, 4, 3, 7), TwoByTwo.of(12, 8, 6, 14)]).breslow_day()
    assert bd is not None and bd.statistic == pytest.approx(0.0, abs=1e-9)
    assert bd.p_value == pytest.approx(1.0)


def test_strata_without_both_arms_are_dropped() -> None:
    pooled = StratifiedTables(
        [TwoByTwo.of(3, 2, 1, 4), TwoByTwo(Proportion(5, 5), Proportion(0, 0))]
    )
    assert len(pooled) == 1
    assert pooled.risk_difference().method == "newcombe"


# --------------------------------------------------------------------------- multiplicity

#: Benjamini Y, Hochberg Y (1995) "Controlling the false discovery rate", J R Stat Soc
#: B 57:289-300, section 4: the 15 p-values of the thrombolysis trial. At 0.05 the FDR
#: procedure rejects the four smallest; the Bonferroni-type procedures reject three.
BH_EXAMPLE = [
    0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
    0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0000,
]  # fmt: skip


def test_benjamini_hochberg_matches_the_1995_example() -> None:
    adjusted = Multiplicity.benjamini_hochberg(BH_EXAMPLE)
    assert sum(1 for p in adjusted if p is not None and p < 0.05) == 4


def test_holm_matches_the_1995_example() -> None:
    adjusted = Multiplicity.holm(BH_EXAMPLE)
    assert sum(1 for p in adjusted if p is not None and p < 0.05) == 3
    # Holm S (1979) Scand J Stat 6:65-70: the smallest of m is multiplied by m
    assert adjusted[0] == pytest.approx(15 * 0.0001)


def test_adjustments_are_monotone_and_keep_positions() -> None:
    raw = [0.04, None, 0.01, 0.03, 0.04]
    holm, bh = Multiplicity.holm(raw), Multiplicity.benjamini_hochberg(raw)
    assert holm[1] is None and bh[1] is None
    # Holm by hand (m = 4): 0.01*4 = 0.04, 0.03*3 = 0.09, 0.04*2 = 0.08 -> 0.09, 0.04*1
    assert holm == pytest.approx([0.09, None, 0.04, 0.09, 0.09])
    # BH by hand: 0.04*4/4 = 0.04 for both 0.04s, 0.03*4/2 = 0.06 -> 0.04, 0.01*4 = 0.04
    assert bh == pytest.approx([0.04, None, 0.04, 0.04, 0.04])


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan, math.inf])
def test_adjustments_refuse_what_is_not_a_p_value(bad: float) -> None:
    for adjust in (Multiplicity.holm, Multiplicity.benjamini_hochberg):
        with pytest.raises(ValueError, match="not a p-value"):
            adjust([0.5, bad])


def test_adjustments_of_nothing() -> None:
    assert Multiplicity.holm([]) == [] and Multiplicity.benjamini_hochberg([None]) == [None]


# --------------------------------------------------------------------------- distributions


@pytest.mark.parametrize(
    ("x", "df", "p"),
    [
        # upper critical values of the chi-square distribution (Abramowitz M, Stegun IA,
        # Handbook of Mathematical Functions, Table 26.8)
        (3.841459, 1, 0.05),
        (6.634897, 1, 0.01),
        (11.070498, 5, 0.05),
        (23.209251, 10, 0.01),
        (43.772972, 30, 0.05),
    ],
)
def test_chi_square_matches_published_critical_values(x: float, df: int, p: float) -> None:
    assert ChiSquare.sf(x, df) == pytest.approx(p, abs=1e-6)


def test_chi_square_edges() -> None:
    assert ChiSquare.sf(0.0, 3) == 1.0 and ChiSquare.sf(-1.0, 1) == 1.0
    assert ChiSquare.sf(1e6, 2) == pytest.approx(0.0, abs=1e-300)
    with pytest.raises(ValueError, match="degrees of freedom"):
        ChiSquare.sf(1.0, 0)
    with pytest.raises(ValueError, match="not a number"):
        ChiSquare.sf(math.nan, 1)


def test_normal_quantiles_match_the_tables() -> None:
    # standard normal table: z(0.95) = 1.6449, z(0.975) = 1.9600
    assert round(z_for(0.90), 4) == 1.6449 and round(z_for(0.95), 4) == 1.9600


@pytest.mark.parametrize(("k", "n", "p"), [(3, 10, 0.2), (1, 5, 0.5), (7, 7, 0.9), (12, 40, 0.33)])
def test_beta_cdf_matches_the_binomial_tail(k: int, n: int, p: float) -> None:
    # the identity P(X >= k) = I_p(k, n - k + 1) for X ~ Binomial(n, p)
    tail = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
    assert BetaDistribution(k, n - k + 1).cdf(p) == pytest.approx(tail, abs=1e-12)


def test_beta_quantile_inverts_the_cdf() -> None:
    beta = BetaDistribution(5.4, 18.6)
    for q in (0.025, 0.5, 0.975):
        assert beta.cdf(beta.quantile(q)) == pytest.approx(q, abs=1e-9)
    assert beta.quantile(0.0) == pytest.approx(0.0, abs=1e-12)
    assert beta.quantile(1.0) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(("a", "b"), [(0, 1), (1, -1), (math.inf, 1), (math.nan, 2)])
def test_absurd_beta_parameters_are_refused(a: float, b: float) -> None:
    with pytest.raises(ValueError, match="not a beta distribution"):
        BetaDistribution(a, b)


# --------------------------------------------------------------------------- beta-binomial

#: Gelman A et al. (2013) Bayesian Data Analysis, 3rd ed., section 5.3, Table 5.1: the
#: 70 historical rat tumour experiments (Tarone 1982), tumours/rats.
RATS = (
    [(0, 20)] * 7 + [(0, 19)] * 4 + [(0, 18)] * 2 + [(0, 17)] + [(1, 20)] * 4 + [(1, 19)] * 2
    + [(1, 18)] * 2 + [(2, 25), (2, 24), (2, 23)] + [(2, 20)] * 6
    + [(1, 10), (5, 49), (2, 19), (5, 46), (3, 27), (2, 17), (7, 49), (7, 47), (3, 20),
       (3, 20), (2, 13), (9, 48), (10, 50)]
    + [(4, 20)] * 7
    + [(10, 48), (4, 19), (4, 19), (4, 19), (5, 22), (11, 46), (12, 49), (5, 20), (5, 20),
       (6, 23), (5, 19), (6, 22), (6, 20), (6, 20), (6, 20), (16, 52), (15, 46), (15, 47),
       (9, 24)]
)  # fmt: skip


def test_beta_prior_from_moments_matches_bda_rat_tumours() -> None:
    # BDA3 section 5.3: the rates' mean 0.136 and standard deviation 0.103 give, by the
    # method of moments, alpha = 1.4 and beta = 8.6; the 71st experiment, 4 of 14,
    # then has posterior Beta(5.4, 18.6).
    assert len(RATS) == 70
    rates = [k / n for k, n in RATS]
    mean = sum(rates) / 70
    sd = math.sqrt(sum((r - mean) ** 2 for r in rates) / 69)
    assert round(mean, 3) == 0.136 and round(sd, 3) == 0.103
    prior = BetaBinomialPrior.from_moments(mean, sd**2)
    assert round(prior.alpha, 1) == 1.4 and round(prior.beta, 1) == 8.6
    posterior = BetaBinomialPrior(1.4, 8.6).posterior(Proportion(4, 14))
    assert posterior.value == pytest.approx(5.4 / 24)
    assert posterior.interval is not None
    assert BetaDistribution(5.4, 18.6).cdf(posterior.interval.low) == pytest.approx(0.025, abs=1e-9)


def test_beta_binomial_fit_removes_the_binomial_noise() -> None:
    # Kleinman JC (1973) JASA 68:46-54: var(rates) = mu(1 - mu)(rho + (1 - rho) mean(1/n)).
    # The fitted prior gives back the observed spread through that identity.
    groups = [Proportion(k, n) for k, n in RATS]
    prior = BetaBinomialPrior.fit(groups)
    assert prior is not None
    rates = [g.successes / g.n for g in groups]
    mean = sum(rates) / len(rates)
    spread = sum((r - mean) ** 2 for r in rates) / (len(rates) - 1)
    rho = 1 / (prior.alpha + prior.beta + 1)
    noise = sum(1 / g.n for g in groups) / len(groups)
    assert prior.alpha / (prior.alpha + prior.beta) == pytest.approx(mean)
    assert mean * (1 - mean) * (rho + (1 - rho) * noise) == pytest.approx(spread)
    # the crude fit of BDA (no noise removed) overstates the spread: the prior is wider
    crude = BetaBinomialPrior.from_moments(mean, spread)
    assert prior.alpha + prior.beta > crude.alpha + crude.beta


def test_beta_binomial_shrinks_small_groups_more() -> None:
    prior = BetaBinomialPrior.fit(
        [Proportion(1, 5), Proportion(9, 10), Proportion(40, 100), Proportion(2, 20)]
    )
    assert prior is not None
    mean = prior.alpha / (prior.alpha + prior.beta)
    small, large = prior.posterior(Proportion(5, 5)), prior.posterior(Proportion(100, 100))
    assert small.value is not None and large.value is not None
    assert abs(1 - large.value) < abs(1 - small.value)
    assert mean < small.value < 1


def test_beta_binomial_with_no_spread_pools_without_a_false_point() -> None:
    # identical rates: complete pooling, but the prior weighs no more than all the runs
    prior = BetaBinomialPrior.fit([Proportion(2, 4)] * 3)
    assert prior is not None
    assert prior.alpha + prior.beta == pytest.approx(12, rel=1e-9)
    posterior = prior.posterior(Proportion(2, 4))
    assert posterior.half_width is not None and posterior.half_width > 0.1


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [Proportion(3, 5)],
        [Proportion(0, 5), Proportion(0, 9)],
        [Proportion(5, 5), Proportion(9, 9)],
        [Proportion(0, 0), Proportion(1, 4)],
    ],
)
def test_beta_binomial_cannot_be_fitted(groups: list[Proportion]) -> None:
    assert BetaBinomialPrior.fit(groups) is None


@pytest.mark.parametrize(
    ("mean", "variance"), [(0, 0.1), (1, 0.1), (0.5, 0), (0.5, 0.25), (0.5, -1)]
)
def test_impossible_moments_are_refused(mean: float, variance: float) -> None:
    with pytest.raises(ValueError, match="beta"):
        BetaBinomialPrior.from_moments(mean, variance)


# --------------------------------------------------------------------------- Kaplan-Meier

#: Freireich EJ et al. (1963), the 6-MP arm of the leukaemia remission trial, as
#: tabulated in Klein JP, Moeschberger ML (2003) Survival Analysis, 2nd ed., Table 4.1A
#: (weeks in remission; False marks a censored time).
SIX_MP = [(t, True) for t in (6, 6, 6, 7, 10, 13, 16, 22, 23)] + [
    (t, False) for t in (6, 9, 10, 11, 17, 19, 20, 25, 32, 32, 34, 35)
]


def test_kaplan_meier_matches_klein_and_moeschberger() -> None:
    curve = KaplanMeier(SIX_MP)
    expected = [
        (6, 21, 0.857, 0.076),
        (7, 17, 0.807, 0.087),
        (10, 15, 0.753, 0.096),
        (13, 12, 0.690, 0.107),
        (16, 11, 0.627, 0.114),
        (22, 7, 0.538, 0.128),
        (23, 6, 0.448, 0.135),
    ]
    assert [(s.time, s.at_risk) for s in curve.steps] == [(t, n) for t, n, _, _ in expected]
    for step, (_, _, survival, error) in zip(curve.steps, expected, strict=True):
        assert close(step.survival, survival, 3) and close(step.standard_error, error, 3)
    assert curve.median == 23
    assert curve.survival_at(5) == 1.0 and curve.survival_at(8) == curve.steps[1].survival


def test_kaplan_meier_edges() -> None:
    assert KaplanMeier([]).steps == () and KaplanMeier([]).median is None
    everyone = KaplanMeier([(1, True), (2, True)])
    assert everyone.steps[-1].survival == 0.0 and everyone.steps[-1].standard_error is None
    nobody = KaplanMeier([(3, False), (4, False)])
    assert nobody.steps == () and nobody.survival_at(10) == 1.0 and nobody.median is None


@pytest.mark.parametrize("time", [-1.0, math.nan, math.inf])
def test_kaplan_meier_refuses_impossible_times(time: float) -> None:
    with pytest.raises(ValueError, match="not a time"):
        KaplanMeier([(1.0, True), (time, False)])


# --------------------------------------------------------------------------- ranks and bootstrap


def test_spearman_matches_the_textbook_example() -> None:
    # the worked example of the Wikipedia article "Spearman's rank correlation
    # coefficient" (IQ against hours of television a week): rho = -29/165
    iq = [106, 86, 100, 101, 99, 103, 97, 113, 112, 110]
    tv = [7, 0, 27, 50, 28, 29, 20, 12, 6, 17]
    assert RankCorrelation.spearman(iq, tv) == pytest.approx(-29 / 165)


def test_ranks_average_ties() -> None:
    assert RankCorrelation.ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]
    assert RankCorrelation.ranks([]) == []


def test_spearman_edges() -> None:
    assert RankCorrelation.spearman([1.0], [2.0]) is None
    assert RankCorrelation.spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    with pytest.raises(ValueError, match="length"):
        RankCorrelation.spearman([1.0, 2.0], [1.0])


def test_bootstrap_is_deterministic_under_its_seed() -> None:
    clusters = {"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0], "c": []}

    def mean(sample: list[float]) -> float | None:
        return sum(sample) / len(sample) if sample else None

    first = ClusterBootstrap(7, 200).groups(clusters, mean)
    again = ClusterBootstrap(7, 200).groups(clusters, mean)
    other = ClusterBootstrap(8, 200).groups(clusters, mean)
    assert first == again and first != other
    assert all(r["c"] is None for r in first)
    # every replicate mean is a mean of values drawn from the cluster
    assert all(1.0 <= (r["a"] or 0) <= 4.0 for r in first)


def test_bootstrap_percentile_interval() -> None:
    interval = ClusterBootstrap.percentile_interval([float(i) for i in range(101)] + [None], 0.9)
    assert interval is not None
    assert (interval.low, interval.high) == pytest.approx((5.0, 95.0))
    assert ClusterBootstrap.percentile_interval([None, None], 0.95) is None
    with pytest.raises(ValueError, match="replicate"):
        ClusterBootstrap(1, 0)


def test_estimate_standard_error_from_a_wald_interval() -> None:
    z = z_for(0.95)
    estimate = Estimate(0.1, Interval(0.1 - z * 0.05, 0.1 + z * 0.05), 0.95, "wald")
    assert estimate.standard_error == pytest.approx(0.05)
