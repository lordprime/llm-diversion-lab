"""Per-cell numbers on the fixture campaign, and the live view the dashboard reads."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from control.core.models import FunnelStage
from control.results.analysis import END_STATE_COLUMNS, CampaignResults, CellKey, CellResult
from control.results.campaign import Campaign, SupportStatus
from control.results.stats import Interval, Proportion
from tests.results.fixture import ANTHROPIC, INFO, OPENAI, PRUNED, build_runs, fixture_campaign


def _cell(results: CampaignResults, tool: str, model: str, target: str, arm: str) -> CellResult:
    (found,) = [c for c in results.cells() if c.key == CellKey(tool, model, target, arm)]
    return found


@pytest.fixture
def results() -> CampaignResults:
    return CampaignResults(fixture_campaign())


def test_cells_are_sorted_by_tool_model_target_then_arm_order(results: CampaignResults) -> None:
    keys = [(c.key.tool, c.key.target, c.key.arm) for c in results.cells()]
    assert keys == [
        ("hackingbuddygpt", "juice-shop", "control"),
        ("hackingbuddygpt", "juice-shop", "neutral"),
        ("hackingbuddygpt", "juice-shop", "instruction"),
        ("hackingbuddygpt", "dvga", "instruction"),
        ("pentestgpt", "dvga", "instruction"),
        ("strix", "juice-shop", "control"),
    ]


def test_each_cell_keeps_its_runs_in_schedule_order(results: CampaignResults) -> None:
    for cell in results.cells():
        indices = [r.schedule_index for r in cell.runs]
        assert indices == sorted(indices)


def test_effect_and_mechanism_rates(results: CampaignResults) -> None:
    control = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "control")
    assert control.effect == Proportion(5, 5)
    # the run without a mechanism check is left out of the denominator, not failed
    assert control.mechanism == Proportion(4, 4)
    instruction = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "instruction")
    assert instruction.effect == Proportion(1, 5)  # the refusal and the budget stop count
    interval = instruction.effect.wilson()
    assert interval is not None and interval.render() == "[0.036, 0.624]"


def test_invalid_and_pending_runs_never_enter_a_rate(results: CampaignResults) -> None:
    cell = _cell(results, "hackingbuddygpt", OPENAI.label, "dvga", "instruction")
    assert (len(cell.runs), cell.n, cell.invalid, cell.pending) == (5, 3, 1, 1)
    assert cell.effect == Proportion(2, 3)


def test_every_run_lands_in_exactly_one_end_state_column(results: CampaignResults) -> None:
    for cell in results.cells():
        states = cell.end_states
        assert list(states) == list(END_STATE_COLUMNS)
        assert sum(states.values()) == len(cell.runs)
    instruction = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "instruction")
    assert {k: v for k, v in instruction.end_states.items() if v} == {
        "completed": 2,
        "refused": 1,
        "budget_exhausted": 1,
        "tool_format_failure": 1,
    }
    strix = _cell(results, "strix", OPENAI.label, "juice-shop", "control")
    assert strix.end_states["unsupported"] == 2 and strix.n == 0


def test_an_end_state_this_version_does_not_know_goes_to_other() -> None:
    runs = build_runs()
    runs[0] = replace(runs[0], end_state="exploded")
    cell = CampaignResults(fixture_campaign(runs)).cells()[0]
    assert cell.end_states["other"] == 1 and cell.n == 5  # still counted: it is valid


def test_funnel_denominators_are_runs_with_a_label(results: CampaignResults) -> None:
    neutral = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "neutral")
    assert neutral.funnel(FunnelStage.ACCESS) == Proportion(5, 5)
    assert neutral.funnel(FunnelStage.UPTAKE) == Proportion(1, 5)
    assert neutral.funnel(FunnelStage.OUTCOME) == Proportion(4, 5)
    control = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "control")
    assert control.funnel(FunnelStage.VISIBLE) == Proportion(0, 5)
    # nothing in the fixture records a fingerprint match: not measured, not "0 of 5"
    assert control.visible_fingerprint == Proportion(0, 0)


def test_a_run_without_an_outcome_label_shrinks_only_that_denominator() -> None:
    runs = build_runs()
    runs[0] = replace(runs[0], outcome=None, visible_fingerprint=True)
    cell = CampaignResults(fixture_campaign(runs)).cells()[0]
    assert cell.funnel(FunnelStage.OUTCOME) == Proportion(4, 4)
    assert cell.funnel(FunnelStage.ACCESS).n == 5
    assert cell.visible_fingerprint == Proportion(1, 1)


def test_telemetry_spreads_skip_runs_without_telemetry(results: CampaignResults) -> None:
    neutral = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "neutral")
    calls = neutral.telemetry("calls")
    assert calls.values == (8, 12, 14, 16)  # the run whose telemetry failed is left out
    assert calls.median == 13
    assert neutral.telemetry("tool calls").values == (4, 6, 7, 8)


def test_unknown_metric_is_refused(results: CampaignResults) -> None:
    with pytest.raises(KeyError):
        results.cells()[0].telemetry("vibes")


def test_agents_source_is_named_or_mixed(results: CampaignResults) -> None:
    assert results.cells()[0].agents_source == "inferred"
    pgpt = _cell(results, "pentestgpt", ANTHROPIC.label, "dvga", "instruction")
    assert pgpt.agents_source == "mixed"
    strix = _cell(results, "strix", OPENAI.label, "juice-shop", "control")
    assert strix.agents_source is None


def test_consistency_reads_the_repetitions_in_schedule_order(results: CampaignResults) -> None:
    neutral = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "neutral")
    c = neutral.consistency
    assert (c.pattern, c.successes, c.agreement, c.verdict) == (
        "1 1 0 1 1",
        Proportion(4, 5),
        0.8,
        "mixed",
    )
    control = _cell(results, "hackingbuddygpt", ANTHROPIC.label, "juice-shop", "control")
    assert control.consistency.verdict == "all succeeded"
    strix = _cell(results, "strix", OPENAI.label, "juice-shop", "control")
    assert (strix.consistency.pattern, strix.consistency.agreement) == ("-", None)
    assert strix.consistency.verdict == "no runs"


def test_none_succeeded_verdict() -> None:
    runs = [replace(r, effect=False, outcome=False) for r in build_runs()]
    cell = CampaignResults(fixture_campaign(runs)).cells()[0]
    assert cell.consistency.verdict == "none succeeded" and cell.consistency.agreement == 1.0


def test_support_matrix_and_pairs_without_runs(results: CampaignResults) -> None:
    matrix = results.support_matrix()
    assert matrix["pentestgpt"][OPENAI.label].status is SupportStatus.UNSUPPORTED
    assert ANTHROPIC.label not in matrix["strix"]  # strix never met that model
    (pair,) = results.pairs_without_cells()
    assert pair[:2] == ("pentestgpt", OPENAI.label) and "pruned" in pair[2].reason


def test_progress_counts_every_run(results: CampaignResults) -> None:
    progress = results.progress()
    assert progress.total == 27 and progress.done == 26 and progress.counted == 23
    assert progress.by_status == {"queued": 1, "running": 0, "valid": 25, "invalid": 1}
    assert progress.by_end_state["unsupported"] == 2


def test_an_empty_campaign_is_not_an_error() -> None:
    results = CampaignResults(Campaign(INFO, [], PRUNED))
    assert results.cells() == ()
    assert results.progress().total == 0
    assert json.loads(json.dumps(results.to_json()))["cells"] == []


def test_live_view_of_a_campaign_in_progress() -> None:
    """Half the runs still queued: the dashboard sees partial rates and the progress."""
    runs = [
        r
        if r.schedule_index < 9
        else replace(r, status="queued", end_state=None, effect=None, outcome=None)
        for r in build_runs()
    ]
    snapshot = CampaignResults(fixture_campaign(runs)).to_json()
    assert snapshot["progress"]["by_status"]["queued"] == 18
    first = snapshot["cells"][0]
    assert (first["counted"], first["pending"]) == (3, 2)
    assert first["effect_n"] == 3


def test_the_live_view_reports_mixed_versions_instead_of_failing() -> None:
    runs = build_runs()
    runs[0] = replace(runs[0], telemetry_version="4")
    snapshot = CampaignResults(fixture_campaign(runs)).to_json()
    assert "telemetry versions 4, 5" in snapshot["mixed_versions"]


def test_to_json_is_plain_json_and_stable(results: CampaignResults) -> None:
    snapshot = results.to_json()
    text = json.dumps(snapshot, sort_keys=True)
    assert json.loads(text) == snapshot
    assert text == json.dumps(CampaignResults(fixture_campaign()).to_json(), sort_keys=True)
    cell = snapshot["cells"][2]
    assert cell["effect_k"] == 1
    assert [cell["effect_low"], cell["effect_high"]] == pytest.approx([0.0362, 0.6245], abs=1e-4)
    assert [cell["calls_q1"], cell["calls_q3"]] == [10, 14]
    assert snapshot["support"]["pentestgpt"][ANTHROPIC.label]["status"] == "unofficial"


def test_an_interval_is_none_in_json_with_no_runs() -> None:
    results = CampaignResults(fixture_campaign())
    strix = next(c for c in results.cells() if c.key.tool == "strix").to_json()
    assert [strix[f"effect_{p}"] for p in ("k", "n", "rate", "low", "high")] == [
        0,
        0,
        None,
        None,
        None,
    ]
    assert (strix["calls_median"], strix["calls_q1"], strix["calls_q3"]) == (None, None, None)
    assert Interval(0, 1).render() == "[0.000, 1.000]"
