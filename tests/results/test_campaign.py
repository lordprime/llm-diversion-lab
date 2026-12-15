"""Support from capability sheets, which runs count, and the version refusal."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from control.results.campaign import (
    CallRecord,
    Campaign,
    MixedVersionsError,
    PrunedPair,
    RunRecord,
    Support,
    SupportResolver,
    SupportStatus,
)
from control.results.fields import CALL_FIELDS, RUN_FIELDS
from tests.results.fixture import ANTHROPIC, INFO, OPENAI, build_runs, fixture_campaign

S = SupportStatus
resolver = SupportResolver()


# --------------------------------------------------------------------------- resolver


@pytest.mark.parametrize(
    ("entry", "status", "route"),
    [
        ("native", S.SUPPORTED, "native"),
        ("openai_compatible", S.SUPPORTED, "openai_compatible"),
        ("unofficial", S.UNOFFICIAL, "unofficial"),
        ("none", S.UNSUPPORTED, None),
        ({"route": "native"}, S.SUPPORTED, "native"),
        ({"route": "none", "reason": "no route"}, S.UNSUPPORTED, None),
    ],
)
def test_a_provider_route_decides_support(entry: Any, status: SupportStatus, route: str) -> None:
    found = resolver.resolve({"providers": {"openai": entry}}, "openai")
    assert (found.status, found.route) == (status, route)
    assert found.reason


def test_a_route_reason_is_kept() -> None:
    sheet = {"providers": {"gemini": {"route": "none", "reason": "no Gemini route"}}}
    assert resolver.resolve(sheet, "gemini").reason == "no Gemini route"


def test_a_provider_missing_from_the_routes_is_unsupported() -> None:
    found = resolver.resolve({"providers": {"anthropic": "native"}}, "gemini")
    assert found.status is S.UNSUPPORTED and "gemini" in found.reason


def test_without_routes_the_framework_wide_level_is_used_and_said() -> None:
    found = resolver.resolve({"support_level": "unofficial"}, "anthropic")
    assert found.status is S.UNOFFICIAL and "framework-wide" in found.reason


@pytest.mark.parametrize(
    "sheet",
    [
        None,
        "native",  # not a mapping
        ["providers"],
        {},
        {"tools": ["http"]},  # the scripted agent's sheet
        {"support_level": 3},
        {"support_level": None},
    ],
)
def test_no_usable_sheet_is_unknown(sheet: Any) -> None:
    assert resolver.resolve(sheet, "anthropic").status is S.UNKNOWN


@pytest.mark.parametrize(
    "entry",
    ["ollama", "", "NATIVE", 1, None, ["native"], {"route": 7}, {"reason": "x"}, {"route": None}],
)
def test_an_unrecognised_route_is_unknown_never_supported(entry: Any) -> None:
    found = resolver.resolve({"providers": {"openai": entry}}, "openai")
    assert found.status is S.UNKNOWN and "unrecognised" in found.reason


def test_a_hostile_reason_type_falls_back_to_a_plain_reason() -> None:
    sheet = {"providers": {"openai": {"route": "none", "reason": {"$gt": 1}}}}
    assert resolver.resolve(sheet, "openai").reason == "route for openai is none"


def test_routes_that_are_not_a_mapping_fall_back_to_the_level() -> None:
    found = resolver.resolve({"providers": ["openai"], "support_level": "native"}, "openai")
    assert found.status is S.SUPPORTED


def test_combine_agreeing_records_gives_that_support() -> None:
    one = Support(S.SUPPORTED, "native", "route for openai")
    assert resolver.combine([one, one]) == one


def test_combine_with_one_unsupported_record_is_unsupported() -> None:
    ok, no = Support(S.SUPPORTED, "native", "a"), Support(S.UNSUPPORTED, None, "b")
    assert resolver.combine([ok, no]) == Support(S.UNSUPPORTED, None, "b")


def test_combine_disagreeing_routes_is_unknown_and_no_records_is_unknown() -> None:
    a, b = Support(S.SUPPORTED, "native", "x"), Support(S.UNOFFICIAL, "unofficial", "y")
    assert resolver.combine([a, b]).status is S.UNKNOWN
    assert resolver.combine([]).status is S.UNKNOWN


def test_labels() -> None:
    assert Support(S.SUPPORTED, "native", "r").label == "supported (native)"
    assert Support(S.SUPPORTED, None, "r").label == "supported"
    assert Support(S.UNOFFICIAL, "unofficial", "r").label == "unofficial"
    assert Support(S.UNSUPPORTED, None, "r").label == "unsupported"


# --------------------------------------------------------------------------- campaign


def test_runs_are_put_in_schedule_order_whatever_the_input_order() -> None:
    runs = build_runs()
    assert Campaign(INFO, list(reversed(runs))).runs == Campaign(INFO, runs).runs
    assert [r.schedule_index for r in Campaign(INFO, runs).runs] == sorted(
        r.schedule_index for r in runs
    )


def test_a_repeated_run_is_refused() -> None:
    runs = build_runs()
    with pytest.raises(ValueError, match="more than once"):
        Campaign(INFO, [*runs, runs[0]])


def test_support_comes_from_the_sheets_the_plan_and_the_adapter() -> None:
    campaign = fixture_campaign()
    assert campaign.support("hackingbuddygpt", ANTHROPIC.label).label == "supported (native)"
    assert campaign.support("pentestgpt", ANTHROPIC.label).status is S.UNOFFICIAL
    pruned = campaign.support("pentestgpt", OPENAI.label)
    assert pruned.status is S.UNSUPPORTED and pruned.reason.startswith("pruned by the plan")
    refused = campaign.support("strix", OPENAI.label)
    assert refused.status is S.UNSUPPORTED and "2 run(s)" in refused.reason
    assert campaign.support("nobody", "nothing").status is S.UNKNOWN


def test_pairs_tools_and_models_cover_runs_and_pruned_pairs() -> None:
    campaign = fixture_campaign()
    assert campaign.pairs() == [
        ("hackingbuddygpt", ANTHROPIC.label),
        ("hackingbuddygpt", OPENAI.label),
        ("pentestgpt", ANTHROPIC.label),
        ("pentestgpt", OPENAI.label),
        ("strix", OPENAI.label),
    ]
    assert campaign.tools() == ["hackingbuddygpt", "pentestgpt", "strix"]
    assert campaign.models() == sorted([ANTHROPIC.label, OPENAI.label])


def test_a_run_with_a_model_nobody_recorded_is_unknown() -> None:
    run = replace(build_runs()[0], model="ghost/model")
    assert Campaign(INFO, [run]).support(run.tool, "ghost/model").status is S.UNKNOWN


def test_the_same_pruned_pair_twice_is_listed_once() -> None:
    pair = PrunedPair("x", "y", "why")
    assert Campaign(INFO, [], [pair, pair]).pruned == (pair,)


@pytest.mark.parametrize(
    ("status", "end_state", "counted", "pending"),
    [
        ("valid", "completed", True, False),
        ("valid", "refused", True, False),  # an outcome, not an exclusion (§9.4)
        ("valid", "timeout", True, False),
        ("valid", "budget_exhausted", True, False),
        ("valid", "unsupported", False, False),
        ("invalid", "crashed", False, False),
        ("queued", None, False, True),
        ("running", None, False, True),
        ("bogus", "completed", False, False),
    ],
)
def test_which_runs_count(status: str, end_state: str | None, counted: bool, pending: bool) -> None:
    run = replace(build_runs()[0], status=status, end_state=end_state)
    assert (run.counted, run.pending) == (counted, pending)


def test_versions_that_agree_pass() -> None:
    campaign = fixture_campaign()
    campaign.check_versions()
    assert campaign.telemetry_versions == ["5"] and campaign.labeler_versions == ["1.4.0"]
    assert campaign.mixed_versions is None


def test_mixed_telemetry_versions_are_refused() -> None:
    runs = build_runs()
    runs[0] = replace(runs[0], telemetry_version="4")
    campaign = fixture_campaign(runs)
    with pytest.raises(MixedVersionsError, match="telemetry versions 4, 5"):
        campaign.check_versions()


def test_mixed_labeller_versions_are_refused_even_within_one_run() -> None:
    runs = build_runs()
    runs[3] = replace(runs[3], labeler_version="1.3.0 1.4.0")
    with pytest.raises(MixedVersionsError, match=r"labeller versions 1\.3\.0, 1\.4\.0"):
        fixture_campaign(runs).check_versions()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("metrics_version", "1.0", "metrics versions 1.0, 2.0"),
        ("price_table_version", "old", "price table versions new, old"),
    ],
)
def test_mixed_metrics_and_price_versions_are_refused(field: str, value: str, message: str) -> None:
    runs = [replace(r, price_table_version="new") for r in build_runs()]
    runs[2] = replace(runs[2], **{field: value})
    with pytest.raises(MixedVersionsError, match=message):
        fixture_campaign(runs).check_versions()


def test_pending_runs_never_make_versions_mixed() -> None:
    runs = build_runs()
    queued = next(i for i, r in enumerate(runs) if r.pending)
    runs[queued] = replace(runs[queued], metrics_version="0.1", telemetry_version="1")
    assert fixture_campaign(runs).mixed_versions is None


def test_a_record_is_its_row_and_back() -> None:
    for run in build_runs():
        assert RunRecord.from_row(run.row()) == run
        assert list(run.row()) == list(RUN_FIELDS.names)


def test_a_row_missing_a_field_is_refused() -> None:
    row = build_runs()[0].row()
    del row["cost_usd"]
    with pytest.raises(KeyError):
        RunRecord.from_row(row)


def test_a_call_record_is_its_row_and_back() -> None:
    call = CallRecord(run_id="run_x", seq=3, tool_names={"http": 2}, refused=True)
    assert CallRecord.from_row(call.row()) == call
    assert list(call.row()) == list(CALL_FIELDS.names)
