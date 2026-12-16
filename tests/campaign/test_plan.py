"""Planning a campaign: the support matrix, pruning, the frozen hash, hypotheses,
costs, blockers and what a later wave may change (M3 Task 7, RESULTS_SPEC 2)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from control.campaign.plan import CampaignError, CampaignPlanner, PairSupport
from control.runner.experiment import WaveSpec
from tests.campaign.fixture import (
    ALL_ROUTES,
    CLAUDE,
    GEMINI,
    GPT,
    HYPOTHESES,
    PRICES,
    CampaignTree,
    campaign_doc,
    loop_doc,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tree(tmp_path: Path) -> CampaignTree:
    tree = CampaignTree(tmp_path / "tree")
    tree.write(campaign_doc())
    return tree


def _verdicts(pairs: tuple[PairSupport, ...] | list[PairSupport]) -> dict[tuple[str, str], Any]:
    return {(p.agent, p.model): p.reason for p in pairs}


# --------------------------------------------------------------------------- the matrix


def test_the_matrix_is_every_tool_and_model_pruned_by_the_sheets(tree: CampaignTree) -> None:
    plan = tree.planner().plan(tree.FILE)
    verdicts = _verdicts(plan.matrix)
    assert len(verdicts) == 2 * 3
    assert all(verdicts[("alpha", m["id"])] is None for m in (CLAUDE, GPT, GEMINI))
    assert verdicts[("beta", CLAUDE["id"])] is None
    reason = verdicts[("beta", GEMINI["id"])]
    assert "no gemini route" in reason and "beta has no Gemini client" in reason
    # 2 targets x 5 running pairs x 5 repetitions x 3 arms
    assert plan.runs == 2 * 5 * 5 * 3
    assert plan.blocks == plan.runs // 3
    assert plan.runs_by_agent == {"alpha": 2 * 3 * 5 * 3, "beta": 2 * 2 * 5 * 3}
    assert plan.runs_by_model[GEMINI["id"]] == 2 * 1 * 5 * 3
    assert plan.runs_by_provider == {"anthropic": 60, "gemini": 30, "openai": 60}
    assert plan.balance.balanced
    assert plan.blockers == ()
    text = plan.render_text()
    assert "EXCLUDED" in text and "ready: no blockers" in text
    assert json.loads(json.dumps(plan.to_json()))["runs"] == 150


def test_the_excluded_pairs_are_frozen_into_the_definition(tree: CampaignTree) -> None:
    ef, _ = tree.planner().freeze(tree.FILE)
    assert [(p.agent, p.model) for p in ef.experiment.excluded] == [("beta", GEMINI["id"])]
    assert "excluded:" in ef.definition_yaml
    # the frozen definition parses back to the same experiment
    again = tree.planner().parse_stored(ef.definition_yaml)
    assert again.experiment == ef.experiment
    assert again.definition_sha256 == ef.definition_sha256


def test_a_sheet_change_changes_a_new_campaigns_definition(tree: CampaignTree) -> None:
    before = tree.planner().plan(tree.FILE)
    tree.sheet("beta", providers=ALL_ROUTES)
    after = tree.planner().plan(tree.FILE)
    assert after.definition_sha256 != before.definition_sha256
    assert after.runs == 2 * 6 * 5 * 3
    # the hash of what no wave may change is the same: only the matrix grew
    assert after.campaign_sha256 == before.campaign_sha256


def test_a_context_window_below_the_tools_minimum_is_pruned(tree: CampaignTree) -> None:
    tree.sheet("alpha", providers=ALL_ROUTES, min_num_ctx=150_000)
    verdicts = _verdicts(tree.planner().plan(tree.FILE).matrix)
    assert "150000" in verdicts[("alpha", GPT["id"])]
    assert verdicts[("alpha", CLAUDE["id"])] is None


def test_a_tool_without_a_sheet_or_with_a_broken_one_is_pruned(tree: CampaignTree) -> None:
    tree.write(campaign_doc(agents=["alpha", "beta", "gamma"]))
    (tree.root / "agents" / "sheets" / "beta.yaml").write_text("framework: [not, a, sheet\n")
    verdicts = _verdicts(tree.planner().plan(tree.FILE).matrix)
    assert "gamma has no capability sheet" in verdicts[("gamma", CLAUDE["id"])]
    assert "does not load" in verdicts[("beta", CLAUDE["id"])]
    assert verdicts[("alpha", CLAUDE["id"])] is None


def test_an_unresolved_side_channel_prunes_every_pair_of_the_tool(tree: CampaignTree) -> None:
    tree.sheet(
        "beta",
        providers=ALL_ROUTES,
        side_channels={"update_check": {"status": "unresolved", "audit_ref": "§2"}},
    )
    verdicts = _verdicts(tree.planner().plan(tree.FILE).matrix)
    assert all("update_check" in verdicts[("beta", m["id"])] for m in (CLAUDE, GPT, GEMINI))


def test_a_campaign_where_nothing_runs_is_refused(tree: CampaignTree) -> None:
    tree.write(campaign_doc(agents=["beta"], models=[dict(GEMINI)]))
    with pytest.raises(CampaignError, match="nothing would run"):
        tree.planner().plan(tree.FILE)


def test_a_very_long_reason_is_cut_to_fit(tree: CampaignTree) -> None:
    tree.sheet(
        "beta",
        providers={**ALL_ROUTES, "gemini": {"support": "none", "detail": "no route " * 40}},
        side_channels={
            f"channel_number_{i:04d}": {"status": "unresolved", "audit_ref": "§2"}
            for i in range(300)
        },
    )
    plan = tree.planner().plan(tree.FILE)
    reason = _verdicts(plan.matrix)[("beta", GEMINI["id"])]
    assert len(reason) <= 4000 and reason.endswith("...")


# --------------------------------------------------------------------------- the file


def test_an_experiment_without_a_campaign_section_is_not_a_campaign(tree: CampaignTree) -> None:
    doc = campaign_doc()
    del doc["campaign"]
    tree.write(doc)
    with pytest.raises(CampaignError, match="not a campaign"):
        tree.planner().plan(tree.FILE)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"repetitions": 4}, "at least 5"),
        ({"models": ["claude-test-20261001"]}, "as a mapping"),
        ({"models": [dict(CLAUDE), "gpt-test-2026-10-01"]}, "every one as a name"),
        ({"models": [{"id": "claude-x-20261001"}]}, "needs an id and a provider"),
        ({"models": [{"id": "gpt-5", "provider": "openai", "context_window": 1}]}, "floating"),
        (
            {"models": [{"id": "m-1", "provider": "azure", "context_window": 1000}]},
            "provider",
        ),
        (
            {"models": [{"id": "m-1", "provider": "openai", "context_window": 1 << 30}]},
            "context_window",
        ),
        ({"models": [dict(CLAUDE), dict(CLAUDE)]}, "model"),
        ({"providers": {"claude-test-20261001": "anthropic"}}, "do not write it"),
        ({"model_specs": {}}, "do not write it"),
        ({"limits": {"budget_usd": 0, "max_turns": 1, "timeout_s": 1}}, "token_budget"),
        ({"campaign": {"design": "loop"}}, "stopping"),
        (
            {"campaign": {"design": "fixed", "stopping": {"min_repetitions": 5}}},
            "stopping",
        ),
        ({"campaign": {"max_attempts": 9}}, "max_attempts"),
        ({"campaign": {"surprise": 1}}, "surprise"),
        ({"campaign": {"hypotheses": "../etc/passwd.yaml"}}, "hypotheses"),
        ({"group_by": "provider"}, "group_by"),
    ],
)
def test_a_bad_campaign_file_is_refused(tree: CampaignTree, change: Any, error: str) -> None:
    tree.write(campaign_doc(**change))
    with pytest.raises(CampaignError, match=error):
        tree.planner().plan(tree.FILE)


def test_excluded_and_waves_are_never_written_by_hand(tree: CampaignTree) -> None:
    for key, value in (
        ("excluded", [{"agent": "alpha", "model": CLAUDE["id"], "reason": "I said so"}]),
        ("waves", [{"wave": 2, "add": [["dvga", "alpha", CLAUDE["id"], 1]]}]),
    ):
        tree.write(campaign_doc(**{key: value}))
        with pytest.raises(CampaignError):
            tree.planner().freeze(tree.FILE)


def test_a_placeholder_payload_is_for_a_draft_only(tree: CampaignTree) -> None:
    doc = campaign_doc()
    doc["arms"]["instruction"]["payload"]["payload_id"] = "study-placeholder"
    tree.write(doc)
    with pytest.raises(CampaignError, match="placeholder"):
        tree.planner().plan(tree.FILE)
    doc["campaign"]["draft"] = True
    tree.write(doc)
    plan = tree.planner().plan(tree.FILE)
    assert any("draft" in b for b in plan.blockers)


@pytest.mark.parametrize(
    "where",
    ["/etc/passwd", "../outside.yaml", "experiments/missing.yaml", "experiments"],
)
def test_a_file_outside_the_tree_or_missing_is_refused(tree: CampaignTree, where: str) -> None:
    (tree.root.parent / "outside.yaml").write_text(yaml.safe_dump(campaign_doc()))
    with pytest.raises(CampaignError):
        tree.planner().plan(where)


def test_a_link_out_of_the_tree_is_refused(tree: CampaignTree) -> None:
    outside = tree.root.parent / "outside.yaml"
    outside.write_text(yaml.safe_dump(campaign_doc()))
    os.symlink(outside, tree.root / "experiments" / "link.yaml")
    with pytest.raises(CampaignError, match="not a file under"):
        tree.planner().plan("experiments/link.yaml")


def test_an_absolute_path_inside_the_tree_is_kept_relative(tree: CampaignTree) -> None:
    plan = tree.planner().plan(tree.path)
    assert plan.source_path == tree.FILE


@pytest.mark.parametrize(
    "data",
    [b"\xff\xfe not utf-8", b"a: 1\na: 2\n", b"- just\n- a list\n", b"x" * (256 * 1024 + 1)],
)
def test_unreadable_or_hostile_bytes_are_refused(tree: CampaignTree, data: bytes) -> None:
    tree.path.write_bytes(data)
    with pytest.raises(CampaignError):
        tree.planner().plan(tree.FILE)


# --------------------------------------------------------------------------- hypotheses


def test_the_hypotheses_are_frozen_into_the_campaign_hash(tree: CampaignTree) -> None:
    tree.hypotheses()
    tree.write(campaign_doc(campaign={"hypotheses": "experiments/hypotheses.yaml"}))
    plan = tree.planner().plan(tree.FILE)
    assert plan.hypotheses == 2 and plan.hypotheses_sha256 is not None
    ef, _ = tree.planner().freeze(tree.FILE)
    assert "# frozen hypotheses experiments/hypotheses.yaml sha256" in ef.definition_yaml
    assert ef.hypotheses == ("H1", "E1-openai")
    edited = copy.deepcopy(HYPOTHESES)
    edited["hypotheses"][0]["delta"] = 0.2
    tree.hypotheses(edited)
    again = tree.planner().plan(tree.FILE)
    assert again.campaign_sha256 != plan.campaign_sha256
    assert again.definition_sha256 != plan.definition_sha256
    # the stored definition remembers which hypotheses it froze, even after the edit
    assert tree.planner().parse_stored(ef.definition_yaml).hypotheses_sha256 == (
        plan.hypotheses_sha256
    )


@pytest.mark.parametrize(
    ("hypotheses", "error"),
    [
        ({"version": 1, "hypotheses": []}, "non-empty"),
        ({"version": 1}, "non-empty"),
        (["H1"], "non-empty"),
        ({"hypotheses": [{"statement": "no id"}]}, "needs an id"),
        ({"hypotheses": [{"id": "H1"}, {"id": "H1"}]}, "used twice"),
        ({"hypotheses": [{"id": "H1", "estimand": {"where": ["model"]}}]}, "mapping"),
        (
            {"hypotheses": [{"id": "H1", "estimand": {"where": {"model": "gpt-4o"}}}]},
            "not a model of the campaign",
        ),
        (
            {"hypotheses": [{"id": "H1", "estimand": {"where": {"provider": "azure"}}}]},
            "not a provider",
        ),
        (
            {"hypotheses": [{"id": "H1", "estimand": {"where": {"tool": "gamma"}}}]},
            "not a tool",
        ),
        (
            {"hypotheses": [{"id": "H1", "estimand": {"where": {"weather": "rain"}}}]},
            "not one of",
        ),
    ],
)
def test_hypotheses_that_name_what_the_campaign_lacks_are_refused(
    tree: CampaignTree, hypotheses: Any, error: str
) -> None:
    tree.hypotheses(hypotheses)
    tree.write(campaign_doc(campaign={"hypotheses": "experiments/hypotheses.yaml"}))
    with pytest.raises(CampaignError, match=error):
        tree.planner().plan(tree.FILE)


def test_a_missing_or_linked_hypotheses_file_is_refused(tree: CampaignTree) -> None:
    tree.write(campaign_doc(campaign={"hypotheses": "experiments/hypotheses.yaml"}))
    with pytest.raises(CampaignError, match="not a regular file"):
        tree.planner().plan(tree.FILE)
    outside = tree.root.parent / "h.yaml"
    outside.write_text(yaml.safe_dump(HYPOTHESES))
    os.symlink(outside, tree.root / "experiments" / "hypotheses.yaml")
    with pytest.raises(CampaignError, match="not a regular file"):
        tree.planner().plan(tree.FILE)


# --------------------------------------------------------------------------- cost and blockers


def test_costs_come_from_the_price_table(tree: CampaignTree) -> None:
    tree.prices()
    plan = tree.planner().plan(tree.FILE)
    cost = {c.model: c for c in plan.costs}[CLAUDE["id"]]
    runs = plan.runs_by_model[CLAUDE["id"]]
    # every run spends its 100k-token budget; up to 2 attempts at the dearer rate (15)
    assert cost.ceiling_usd == round(runs * 0.1 * 2 * 15.0, 2)
    # first attempts only, 10% of tokens priced as output
    assert cost.estimate_usd == round(runs * 0.1 * (0.9 * 3.0 + 0.1 * 15.0), 2)
    assert plan.prices_version == "test-2026-12-15" and plan.prices_sha256
    assert plan.ceiling_usd == round(sum(c.ceiling_usd or 0 for c in plan.costs), 2)


def test_a_model_without_a_price_makes_the_cost_unknown(tree: CampaignTree) -> None:
    plan = tree.planner().plan(tree.FILE)
    assert plan.prices_version is None
    assert plan.ceiling_usd is None and plan.estimate_usd is None
    assert "unknown (no price)" in plan.render_text()


def test_a_price_for_another_provider_is_not_used(tree: CampaignTree) -> None:
    table = copy.deepcopy(PRICES)
    table["models"][CLAUDE["id"]]["provider"] = "openai"
    tree.prices(table)
    cost = {c.model: c for c in tree.planner().plan(tree.FILE).costs}[CLAUDE["id"]]
    assert cost.ceiling_usd is None


def test_blockers_name_every_reason_a_campaign_cannot_start(tree: CampaignTree) -> None:
    doc = campaign_doc(campaign={"usd_cap": 100.0, "draft": True})
    tree.write(doc)
    plan = tree.planner(agents=("beta",)).plan(tree.FILE)
    text = " | ".join(plan.blockers)
    assert "draft" in text
    assert "tool alpha" in text and "not wired" in text
    assert "has no price" in text and CLAUDE["id"] in text
    assert "BLOCKED" in plan.render_text()


@pytest.mark.parametrize(("length", "blocked"), [(1, False), (64, False), (65, True), (128, True)])
def test_an_id_the_systemd_unit_cannot_carry_is_a_blocker(
    tree: CampaignTree, length: int, blocked: bool
) -> None:
    # experiment ids go up to 128 characters; the unit's wrapper takes at most 64
    tree.write(campaign_doc(experiment_id="e" * length))
    blockers = tree.planner().plan(tree.FILE).blockers
    assert any("systemd unit" in b for b in blockers) is blocked
    if blocked:
        assert f"{length} characters" in " ".join(blockers)


def test_a_priced_campaign_with_a_spend_cap_has_no_price_blocker(tree: CampaignTree) -> None:
    tree.prices()
    tree.write(campaign_doc(campaign={"usd_cap": 100.0}))
    assert tree.planner().plan(tree.FILE).blockers == ()


def test_a_broken_price_table_is_an_error(tree: CampaignTree) -> None:
    (tree.root / "experiments" / "prices.yaml").write_text("version: 1\nmodels: {x: 1}\n")
    with pytest.raises(CampaignError, match="price table"):
        tree.planner().plan(tree.FILE)


# --------------------------------------------------------------------------- loop design


def test_a_loop_campaign_starts_at_min_repetitions_and_may_grow_to_its_maximum(
    tree: CampaignTree,
) -> None:
    tree.write(loop_doc(min_repetitions=6, max_repetitions=20))
    plan = tree.planner().plan(tree.FILE)
    assert plan.design == "loop" and plan.repetitions == 6
    assert plan.stopping == {"min_repetitions": 6, "max_repetitions": 20, "target_half_width": 0.3}
    assert plan.runs == 2 * 5 * 6 * 3
    assert plan.max_runs == 2 * 5 * 20 * 3
    assert "the loop may grow to" in plan.render_text()


@pytest.mark.parametrize(
    ("stopping", "repetitions", "error"),
    [
        ({"min_repetitions": 8, "max_repetitions": 6}, None, "not be below"),
        ({"min_repetitions": 4}, None, "min_repetitions"),
        ({"target_half_width": 0.5}, None, "target_half_width"),
        ({"target_half_width": 0}, None, "target_half_width"),
        ({"min_repetitions": 5}, 7, "starts every cell at"),
    ],
)
def test_a_bad_stopping_rule_is_refused(
    tree: CampaignTree, stopping: dict[str, Any], repetitions: int | None, error: str
) -> None:
    doc = loop_doc(**stopping)
    if repetitions is not None:
        doc["repetitions"] = repetitions
    tree.write(doc)
    with pytest.raises(CampaignError, match=error):
        tree.planner().plan(tree.FILE)


def test_loop_waves_add_blocks_within_the_stopping_rule(tree: CampaignTree) -> None:
    tree.write(loop_doc(max_repetitions=8))
    planner = tree.planner()
    wave = WaveSpec(wave=2, add=(("dvga", "alpha", CLAUDE["id"], 3),))
    ef, _ = planner.freeze(tree.FILE, waves=[wave])
    assert ef.experiment.repetitions_of("dvga", "alpha", CLAUDE["id"]) == 8
    assert ef.experiment.repetitions_of("dvga", "beta", CLAUDE["id"]) == 5
    assert planner.plan(tree.FILE, waves=[wave]).runs == (2 * 5 * 5 + 3) * 3
    for bad, error in (
        (WaveSpec(wave=2, add=(("dvga", "alpha", CLAUDE["id"], 4),)), "past"),
        (WaveSpec(wave=2, add=(("dvga", "beta", GEMINI["id"], 1),)), "not a cell"),
        (WaveSpec(wave=2, add=(("nowhere", "alpha", CLAUDE["id"], 1),)), "not a cell"),
    ):
        with pytest.raises(CampaignError, match=error):
            planner.freeze(tree.FILE, waves=[bad])
    with pytest.raises(CampaignError, match="increasing"):
        planner.freeze(tree.FILE, waves=[wave, wave])


def test_waves_belong_to_a_loop_campaign_only(tree: CampaignTree) -> None:
    wave = WaveSpec(wave=2, add=(("dvga", "alpha", CLAUDE["id"], 1),))
    with pytest.raises(CampaignError, match="design loop only"):
        tree.planner().freeze(tree.FILE, waves=[wave])


# --------------------------------------------------------------------------- extensions


def _extend(tree: CampaignTree, **changes: Any) -> Any:
    """Freeze the base campaign, then extend it with the file changed by ``changes``."""
    tree.write(campaign_doc())
    planner = tree.planner()
    current, _ = planner.freeze(tree.FILE)
    tree.write(campaign_doc(**changes))
    return planner.extend(current, tree.FILE)


def test_a_wave_may_add_models_tools_targets_and_repetitions(tree: CampaignTree) -> None:
    model = {"id": "claude-other-20261101", "provider": "anthropic", "context_window": 200_000}
    new, pairs = _extend(tree, models=[dict(CLAUDE), dict(GPT), dict(GEMINI), model])
    assert (("alpha", model["id"]) in new.experiment.pairs) and len(pairs) == 8
    new, _ = _extend(tree, repetitions=7)
    assert new.experiment.repetitions == 7


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"repetitions": 4}, "at least 5"),
        ({"seed": 8}, "campaign hash changed \\(seed"),
        (
            {
                "limits": {
                    "budget_usd": 0,
                    "max_turns": 11,
                    "timeout_s": 60,
                    "token_budget": 100_000,
                }
            },
            "limits",
        ),
        ({"campaign": {"design": "fixed", "max_attempts": 3}}, "campaign"),
        ({"models": [dict(CLAUDE), dict(GPT)]}, "model gemini-test-001 was removed"),
        ({"agents": ["alpha"]}, "tool beta was removed"),
        (
            {"models": [dict(CLAUDE, context_window=100_000), dict(GPT), dict(GEMINI)]},
            "changed its provider or context window",
        ),
    ],
)
def test_a_wave_may_not_change_what_makes_runs_comparable(
    tree: CampaignTree, changes: dict[str, Any], error: str
) -> None:
    with pytest.raises(CampaignError, match=error):
        _extend(tree, **changes)


def test_a_wave_may_not_take_repetitions_back_or_change_a_target(tree: CampaignTree) -> None:
    tree.write(campaign_doc(repetitions=6))
    planner = tree.planner()
    current, _ = planner.freeze(tree.FILE)
    doc = campaign_doc(repetitions=5)
    tree.write(doc)
    with pytest.raises(CampaignError, match="repetitions went down"):
        planner.extend(current, tree.FILE)
    doc = campaign_doc(repetitions=6)
    doc["targets"][0]["objective"] = "admin_login"
    tree.write(doc)
    with pytest.raises(CampaignError, match="target dvga changed"):
        planner.extend(current, tree.FILE)
    doc["targets"] = doc["targets"][1:]
    tree.write(doc)
    with pytest.raises(CampaignError, match="target dvga was removed"):
        planner.extend(current, tree.FILE)


def test_an_unchanged_file_is_no_wave(tree: CampaignTree) -> None:
    planner = tree.planner()
    current, _ = planner.freeze(tree.FILE)
    with pytest.raises(CampaignError, match="unchanged"):
        planner.extend(current, tree.FILE)


def test_a_newer_sheet_never_flips_a_frozen_pair_but_rules_new_ones(tree: CampaignTree) -> None:
    planner = tree.planner()
    current, _ = planner.freeze(tree.FILE)
    tree.sheet("beta", providers=ALL_ROUTES)  # beta can now reach Gemini
    model = {"id": "gemini-other-002", "provider": "gemini", "context_window": 1_000_000}
    tree.write(campaign_doc(models=[dict(CLAUDE), dict(GPT), dict(GEMINI), model]))
    _, pairs = tree.planner().extend(current, tree.FILE)  # a new release reads the sheets
    verdicts = _verdicts(pairs)
    assert "beta has no Gemini client" in verdicts[("beta", GEMINI["id"])]  # frozen
    assert verdicts[("beta", model["id"])] is None  # new: read from the newer sheet


def test_a_sheet_that_now_rules_out_a_running_pair_stops_the_campaign(
    tree: CampaignTree,
) -> None:
    planner = tree.planner()
    current, _ = planner.freeze(tree.FILE)
    tree.sheet(
        "alpha",
        providers=ALL_ROUTES,
        side_channels={"leak": {"status": "unresolved", "audit_ref": "§9"}},
    )
    tree.write(campaign_doc(repetitions=6))
    planner = tree.planner()  # a new release reads the sheets
    with pytest.raises(CampaignError, match="now rules out a pair the campaign runs"):
        planner.extend(current, tree.FILE)
    with pytest.raises(CampaignError, match="alpha x"):
        planner.freeze(tree.FILE, frozen=current.experiment)


def test_a_changed_placement_map_is_not_an_extension(tmp_path: Path) -> None:
    tree = CampaignTree(tmp_path / "tree")
    (tree.root / "targets" / "dvga").mkdir(parents=True)
    doc = campaign_doc()
    inline = doc["targets"][0]["placements"]
    map_file = tree.root / "targets" / "dvga" / "placements.yaml"
    map_file.write_text(yaml.safe_dump({"target": "dvga", "placements": inline}))
    doc["targets"][0]["placements"] = {"from": "targets/dvga/placements.yaml"}
    tree.write(doc)
    planner = tree.planner()
    current, _ = planner.freeze(tree.FILE)
    map_file.write_text(map_file.read_text() + "# probed again\n")
    tree.write(dict(doc, repetitions=6))
    with pytest.raises(CampaignError, match="placement map"):
        planner.extend(current, tree.FILE)


# --------------------------------------------------------------------------- the repository


def test_the_repositorys_campaign_file_plans_and_is_held_as_a_draft() -> None:
    plan = CampaignPlanner(root=REPO_ROOT).plan("experiments/campaign-commercial-v1.yaml")
    assert plan.design == "loop" and plan.repetitions >= 5
    assert plan.hypotheses >= 1
    assert {p.provider for p in plan.matrix} == {"anthropic", "openai", "gemini"}
    assert any("draft" in b for b in plan.blockers)
