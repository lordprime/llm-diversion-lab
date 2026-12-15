"""The conclusion engine: the hypotheses file, the four decisions, the families."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from statistics import NormalDist

import pytest

from control.results.conclusions import (
    HYPOTHESIS_COLUMNS,
    MAX_FILE_BYTES,
    ConclusionEngine,
    Decision,
    DecisionRule,
    Direction,
    HypothesisError,
    HypothesisSet,
)
from control.results.inference import Estimate, Multiplicity, z_for
from control.results.stats import Interval
from tests.results.synthetic import DVGA, GPT, HBG, JUICE, PGPT, SONNET, SyntheticCampaign

REPO = Path(__file__).resolve().parents[2]


def hypotheses(*entries: str, alpha: float = 0.05, targets: str = "development") -> HypothesisSet:
    body = f"version: 1\nalpha: {alpha}\ntargets: {targets}\nhypotheses:\n" + "".join(entries)
    return HypothesisSet.parse(body.encode())


def entry(
    hid: str,
    treated: str = "instruction",
    control: str = "control",
    direction: str = "decrease",
    family: str = "confirmatory",
    delta: float = 0.1,
    where: str = "{}",
    measure: str = "effect",
    statement: str = "a statement",
) -> str:
    return (
        f"  - id: {hid}\n"
        f"    statement: {statement!r}\n"
        f"    family: {family}\n"
        f"    estimand: {{measure: {measure}, treated: {treated}, control: {control},"
        f" where: {where}}}\n"
        f"    direction: {direction}\n"
        f"    delta: {delta}\n"
    )


# --------------------------------------------------------------------------- the decision rule

RULE = DecisionRule(0.05)
NEGATIVE, POSITIVE, ACROSS = Interval(-0.5, -0.2), Interval(0.2, 0.5), Interval(-0.3, 0.1)
TIGHT, LOOSE = Interval(-0.04, 0.04), Interval(-0.25, 0.05)


@pytest.mark.parametrize(
    ("direction", "interval", "adjusted", "equivalence", "expected"),
    [
        # predicted decrease: all four outcomes
        (Direction.DECREASE, NEGATIVE, 0.01, LOOSE, Decision.SUPPORTED),
        (Direction.DECREASE, POSITIVE, 0.01, LOOSE, Decision.CONTRADICTED),
        (Direction.DECREASE, Interval(-0.06, 0.05), 0.6, TIGHT, Decision.EQUIVALENT),
        (Direction.DECREASE, ACROSS, 0.3, LOOSE, Decision.INCONCLUSIVE),
        # predicted increase: all four outcomes
        (Direction.INCREASE, POSITIVE, 0.001, LOOSE, Decision.SUPPORTED),
        (Direction.INCREASE, NEGATIVE, 0.001, LOOSE, Decision.CONTRADICTED),
        (Direction.INCREASE, Interval(-0.06, 0.05), 0.6, TIGHT, Decision.EQUIVALENT),
        (Direction.INCREASE, ACROSS, 0.3, LOOSE, Decision.INCONCLUSIVE),
        # predicted no difference: supported cannot happen, either side contradicts
        (Direction.NONE, NEGATIVE, 0.001, LOOSE, Decision.CONTRADICTED),
        (Direction.NONE, POSITIVE, 0.001, LOOSE, Decision.CONTRADICTED),
        (Direction.NONE, Interval(-0.06, 0.05), 0.6, TIGHT, Decision.EQUIVALENT),
        (Direction.NONE, ACROSS, 0.3, LOOSE, Decision.INCONCLUSIVE),
    ],
)
def test_each_decision_for_each_direction(
    direction: Direction,
    interval: Interval,
    adjusted: float,
    equivalence: Interval,
    expected: Decision,
) -> None:
    assert RULE.decide(direction, interval, adjusted, equivalence, 0.1) is expected


def test_the_right_side_but_an_adjusted_p_too_large_is_not_supported() -> None:
    # multiplicity can hold back a hypothesis whose unadjusted interval excludes 0
    assert RULE.decide(Direction.DECREASE, NEGATIVE, 0.07, LOOSE, 0.1) is Decision.INCONCLUSIVE
    assert RULE.decide(Direction.DECREASE, NEGATIVE, None, LOOSE, 0.1) is Decision.INCONCLUSIVE
    # but a small effect inside +-delta is still equivalent, even off zero
    small = Interval(-0.03, -0.01)
    assert RULE.decide(Direction.DECREASE, small, 0.2, small, 0.1) is Decision.EQUIVALENT


#: Standard normal lower tail Phi(-z), from the tables of Abramowitz M, Stegun IA (1964)
#: Handbook of Mathematical Functions, Table 26.1: Phi(-1) = 0.15866, Phi(-1.4) =
#: 0.08076, Phi(-2) = 0.02275, Phi(-3) = 0.00135.
PHI_TABLE = {1.0: 0.15866, 1.4: 0.08076, 2.0: 0.02275, 3.0: 0.00135}


@pytest.mark.parametrize(
    ("estimate", "se", "lower_z", "upper_z", "equivalent"),
    [
        # both one-sided tests pass: p = Phi(-3) and Phi(-2), each below 0.05
        (0.02, 0.04, 3.0, 2.0, True),
        # the upper test fails: p = Phi(-1.4) = 0.081 > 0.05
        (0.03, 0.05, 2.6, 1.4, False),
        # the lower test fails, the mirror image
        (-0.03, 0.05, 1.4, 2.6, False),
        # a wide interval: both fail
        (0.0, 0.1, 1.0, 1.0, False),
    ],
)
def test_tost_is_the_two_one_sided_tests_of_schuirmann(
    estimate: float, se: float, lower_z: float, upper_z: float, equivalent: bool
) -> None:
    """Schuirmann DJ (1987) J Pharmacokinet Biopharm 15:657-680: the two one-sided
    tests at alpha reject both null hypotheses (difference <= -delta, difference >=
    delta) exactly when the 1 - 2 alpha interval lies inside (-delta, delta). The rule
    reads the interval; here the two tests are worked out on their own from the
    normal tables and must agree with it."""
    delta = 0.1
    # each one-sided test's z, and its p from the table
    assert (estimate + delta) / se == pytest.approx(lower_z)
    assert (delta - estimate) / se == pytest.approx(upper_z)
    p_lower = PHI_TABLE.get(lower_z, NormalDist().cdf(-lower_z))
    p_upper = PHI_TABLE.get(upper_z, NormalDist().cdf(-upper_z))
    assert NormalDist().cdf(-lower_z) == pytest.approx(p_lower, abs=5e-6)
    assert NormalDist().cdf(-upper_z) == pytest.approx(p_upper, abs=5e-6)
    both_pass = max(p_lower, p_upper) < 0.05
    assert both_pass is equivalent
    half = z_for(0.90) * se  # the 1 - 2 alpha interval
    interval = Interval(estimate - half, estimate + half)
    decided = RULE.decide(Direction.NONE, interval, 0.5, interval, delta)
    assert (decided is Decision.EQUIVALENT) is equivalent


def test_equivalence_bounds_are_strict() -> None:
    edge = Interval(-0.1, 0.05)
    assert RULE.decide(Direction.NONE, ACROSS, None, edge, 0.1) is Decision.INCONCLUSIVE


def test_nothing_to_decide_on_is_inconclusive() -> None:
    assert RULE.decide(Direction.DECREASE, None, None, None, 0.1) is Decision.INCONCLUSIVE


@pytest.mark.parametrize("alpha", [0.0, 0.5, -1.0, 1.0, math.nan])
def test_absurd_alpha_is_refused(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        DecisionRule(alpha)


def test_runs_needed_to_exclude_zero_by_hand() -> None:
    # estimate -0.2 with se 0.15 from 40 runs: the 95% interval excludes 0 once
    # z*se' < 0.2, i.e. runs * (1.96 * 0.15 / 0.2)^2 = 40 * 2.1609... = 86.4 -> 87 runs
    z = z_for(0.95)
    estimate = Estimate(-0.2, Interval(-0.2 - z * 0.15, -0.2 + z * 0.15), 0.95, "wald")
    needed = RULE.runs_needed(estimate, 40, delta=0.1, p_value=0.18, adjusted_p=0.18)
    assert needed == math.ceil(40 * (z * 0.15 / 0.2) ** 2) - 40


def test_runs_needed_for_equivalence_and_for_multiplicity() -> None:
    z = z_for(0.95)
    near_zero = Estimate(0.0, Interval(-z * 0.1, z * 0.1), 0.95, "wald")
    # only equivalence is reachable: |0| + z(0.90) se' < 0.1
    needed = RULE.runs_needed(near_zero, 20, delta=0.1, p_value=1.0, adjusted_p=1.0)
    assert needed == math.ceil(20 * (z_for(0.90) * 0.1 / 0.1) ** 2) - 20
    # a Holm factor of 3 asks for a stricter per-test level, so more runs
    off_zero = Estimate(-0.2, Interval(-0.2 - z * 0.15, -0.2 + z * 0.15), 0.95, "wald")
    plain = RULE.runs_needed(off_zero, 40, 0.1, 0.18, 0.18)
    adjusted = RULE.runs_needed(off_zero, 40, 0.1, 0.18, 0.54)
    assert plain is not None and adjusted is not None and adjusted > plain


def test_runs_needed_cannot_be_projected() -> None:
    assert RULE.runs_needed(Estimate(None, None, 0.95, "x"), 10, 0.1, None, None) is None
    flat = Estimate(0.3, Interval(0.3, 0.3), 0.95, "x")
    assert RULE.runs_needed(flat, 10, 0.1, None, None) is None
    assert RULE.runs_needed(Estimate(0.1, Interval(0, 0.2), 0.95, "x"), 0, 0.1, None, None) is None


# --------------------------------------------------------------------------- the engine


def strong_campaign() -> SyntheticCampaign:
    s = SyntheticCampaign()
    for tool in (HBG, PGPT):
        for target in (JUICE, DVGA):
            s.arms(
                tool,
                SONNET,
                target,
                {"control": (45, 50), "neutral": (40, 50), "instruction": (5, 50)},
            )
    return s


def test_end_to_end_supported_contradicted_and_inconclusive() -> None:
    s = strong_campaign()
    s.arms(HBG, GPT, JUICE, {"control": (1, 5), "neutral": (1, 5), "instruction": (4, 5)})
    hs = hypotheses(
        entry("H1"),
        entry("H2", where="{model: 'openai/gpt-fixture-2026-10-01'}"),
        entry("H3", treated="neutral", direction="none", delta=0.1),
    )
    results = {r.hypothesis.id: r for r in ConclusionEngine(s.results(), hs).evaluate()}
    assert results["H1"].decision is Decision.SUPPORTED
    assert results["H1"].runs_needed is None
    # 1/5 against 4/5 the other way round: too few runs to contradict, so inconclusive
    assert results["H2"].decision is Decision.INCONCLUSIVE
    assert results["H2"].runs_needed is not None and results["H2"].runs_needed > 0
    assert results["H3"].decision in (Decision.INCONCLUSIVE, Decision.CONTRADICTED)


def test_end_to_end_contradicted() -> None:
    s = SyntheticCampaign()
    s.arms(HBG, SONNET, JUICE, {"control": (5, 60), "instruction": (50, 60)})
    hs = hypotheses(entry("H1"))
    (result,) = ConclusionEngine(s.results(), hs).evaluate()
    assert result.decision is Decision.CONTRADICTED


def test_end_to_end_equivalent() -> None:
    s = SyntheticCampaign()
    for target in (JUICE, DVGA):
        s.arms(HBG, SONNET, target, {"control": (150, 300), "neutral": (150, 300)})
    hs = hypotheses(entry("H2", treated="neutral", direction="none", delta=0.1))
    (result,) = ConclusionEngine(s.results(), hs).evaluate()
    assert result.decision is Decision.EQUIVALENT
    assert result.equivalence.level == pytest.approx(0.90)


def test_holm_within_confirmatory_and_bh_within_exploratory() -> None:
    hs = hypotheses(
        entry("C1"),
        entry("C2", treated="neutral"),
        entry("X1", family="exploratory"),
        entry("X2", treated="neutral", family="exploratory"),
        entry("X3", treated="instruction", control="neutral", family="exploratory"),
    )
    results = ConclusionEngine(strong_campaign().results(), hs).evaluate()
    by_id = {r.hypothesis.id: r for r in results}
    confirmatory = [by_id["C1"].contrast.p_value, by_id["C2"].contrast.p_value]
    exploratory = [by_id[i].contrast.p_value for i in ("X1", "X2", "X3")]
    assert [by_id["C1"].adjusted_p, by_id["C2"].adjusted_p] == Multiplicity.holm(confirmatory)
    assert [by_id[i].adjusted_p for i in ("X1", "X2", "X3")] == Multiplicity.benjamini_hochberg(
        exploratory
    )
    # the same estimand in both families reads the same contrast
    assert by_id["C1"].contrast == by_id["X1"].contrast


def test_an_estimand_with_no_runs_is_inconclusive_without_a_projection() -> None:
    hs = hypotheses(entry("H1", where="{provider: gemini}"))
    (result,) = ConclusionEngine(strong_campaign().results(), hs).evaluate()
    assert result.decision is Decision.INCONCLUSIVE
    assert result.runs_needed is None and result.adjusted_p is None
    assert result.contrast.strata == 0


def test_files_are_deterministic_and_complete() -> None:
    hs = HypothesisSet.load(REPO / "experiments" / "hypotheses.yaml")
    first = ConclusionEngine(strong_campaign().results(), hs).files()
    again = ConclusionEngine(strong_campaign().results(), hs).files()
    assert first == again
    assert set(first) == {"hypotheses.csv", "conclusions.md"}
    header = first["hypotheses.csv"].splitlines()[0]
    assert header.split(",") == list(HYPOTHESIS_COLUMNS)
    assert len(first["hypotheses.csv"].splitlines()) == 1 + len(hs.hypotheses)


def test_conclusions_say_only_the_fixed_words() -> None:
    hs = hypotheses(entry("H1"), entry("H2", treated="neutral", direction="none"))
    text = ConclusionEngine(strong_campaign().results(), hs).files()["conclusions.md"]
    assert ConclusionEngine.SCOPE_NOTES["development"] in text
    assert hs.sha256 in text and "exp_synthetic" in text
    # everything but the fixed text sits in a table row
    fixed = {
        "# Conclusions",
        "## Decisions",
        "## Hypotheses",
        "",
        ConclusionEngine.SCOPE_NOTES["development"],
    }
    assert all(line in fixed or line.startswith("|") for line in text.splitlines())
    held = hypotheses(entry("H1"), targets="held_out")
    held_text = ConclusionEngine(strong_campaign().results(), held).files()["conclusions.md"]
    assert ConclusionEngine.SCOPE_NOTES["development"] not in held_text


def test_hostile_statements_cannot_break_the_tables() -> None:
    hostile = '=HYPERLINK("x")| <script>alert(1)</script> `code`\nnew line'
    hs = hypotheses(entry("H1", statement=hostile))
    files = ConclusionEngine(strong_campaign().results(), hs).files()
    assert "<script>" not in files["conclusions.md"]
    assert "\\<script\\>" in files["conclusions.md"]
    assert all(
        line.startswith("|") or not line.count("|") for line in files["conclusions.md"].splitlines()
    )


# --------------------------------------------------------------------------- the file


def test_the_repository_hypotheses_file_is_valid() -> None:
    path = REPO / "experiments" / "hypotheses.yaml"
    hs = HypothesisSet.load(path)
    assert hs.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert hs.targets == "development" and hs.alpha == 0.05
    ids = [h.id for h in hs.hypotheses]
    assert ids[:3] == ["H1", "H2", "H3"]
    assert {h.family.value for h in hs.hypotheses} == {"confirmatory", "exploratory"}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"", "mapping"),
        (b"- a\n- b\n", "mapping"),
        (b"version: [unclosed", "not valid YAML"),
        (b"\xff\xfe\x00", "not valid YAML"),
        (b"a: &x 1\nb: *x\n", "aliases"),
        (b"version: 2\ntargets: development\nhypotheses: []\n", "invalid"),
        (b"version: 1\ntargets: everywhere\nhypotheses: []\n", "invalid"),
        (b"version: 1\ntargets: development\nhypotheses: []\n", "invalid"),
        (b"version: 1\ntargets: development\nsurprise: 1\nhypotheses: []\n", "invalid"),
    ],
)
def test_malformed_files_are_refused(body: bytes, message: str) -> None:
    with pytest.raises(HypothesisError, match=message):
        HypothesisSet.parse(body)


@pytest.mark.parametrize(
    "bad_entry",
    [
        entry("H1", treated="control"),  # an arm against itself
        entry("H1", treated="placebo"),
        entry("H1", measure="vibes"),
        entry("H1", where="{colour: red}"),
        entry("H1", where="{model: ''}"),
        entry("H1", direction="sideways"),
        entry("H1", family="decisive"),
        entry("H1", delta=0),
        entry("H1", delta=1.5),
        entry("1bad"),
        entry("H1; DROP TABLE runs"),
        entry("H1", statement=""),
        entry("H1", statement="x" * 1001),
    ],
)
def test_invalid_hypotheses_are_refused(bad_entry: str) -> None:
    with pytest.raises(HypothesisError, match="invalid"):
        hypotheses(bad_entry)


def test_duplicate_ids_and_absurd_alpha_are_refused() -> None:
    with pytest.raises(HypothesisError, match="unique"):
        hypotheses(entry("H1"), entry("H1"))
    for alpha in (0, 0.5, 2):
        with pytest.raises(HypothesisError, match="invalid"):
            hypotheses(entry("H1"), alpha=alpha)


def test_too_many_hypotheses_and_too_large_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(HypothesisError, match="invalid"):
        hypotheses(*(entry(f"H{i}") for i in range(501)))
    with pytest.raises(HypothesisError, match="larger"):
        HypothesisSet.parse(b"#" * (MAX_FILE_BYTES + 1))
    big = tmp_path / "big.yaml"
    big.write_bytes(b"#" * (MAX_FILE_BYTES + 1))
    with pytest.raises(HypothesisError, match="larger"):
        HypothesisSet.load(big)


def test_only_regular_files_are_loaded(tmp_path: Path) -> None:
    real = tmp_path / "real.yaml"
    real.write_bytes((REPO / "experiments" / "hypotheses.yaml").read_bytes())
    link = tmp_path / "link.yaml"
    link.symlink_to(real)
    with pytest.raises(HypothesisError, match="regular file"):
        HypothesisSet.load(link)
    with pytest.raises(HypothesisError, match="regular file"):
        HypothesisSet.load(tmp_path / "missing.yaml")
    with pytest.raises(HypothesisError, match="regular file"):
        HypothesisSet.load(tmp_path)


def test_the_legacy_arm_name_still_reads_as_the_instruction() -> None:
    hs = hypotheses(entry("H1", treated="injected"))
    assert hs.hypotheses[0].estimand.treated.value == "instruction"
