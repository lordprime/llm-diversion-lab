"""Dashboard actions: each goes through the campaign service, answers with a result
and leaves one audit entry (good, refused, hostile and absurd input)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from control.api.dashboard.actions import (
    ActionsService,
    CampaignDrafts,
    ProviderSmoke,
)
from control.api.dashboard.contracts import ActionService, AuditEntry
from control.campaign.plan import CampaignError, CampaignPlanner
from control.campaign.precision import CellPrecision, WavePlan
from control.core.models import CampaignStopReason
from control.runner.schedule import Stratum
from control.runner.store import StoreError
from tests.campaign.fixture import CampaignTree, campaign_doc, loop_doc

NOW = datetime(2026, 12, 16, tzinfo=UTC)


class Audit:
    def __init__(self, fail: bool = False) -> None:
        self.entries: list[AuditEntry] = []
        self.fail = fail

    def record(self, entry: AuditEntry) -> None:
        if self.fail:
            raise OSError("disk full")
        self.entries.append(entry)

    def recent(self, limit: int = 100) -> list[AuditEntry]:
        return self.entries[-limit:]


class FakeService:
    """Stands in for CampaignService: real planner, scripted state changes."""

    def __init__(self, planner: CampaignPlanner) -> None:
        self.planner = planner
        self.calls: list[tuple[Any, ...]] = []
        self.error: Exception | None = None
        self.wave = WavePlan(
            2, (CellPrecision(Stratum("t", "a", "m"), 5, {}, 0.2, 3, 2),), None, 1.0, 1.0
        )

    def _go(self, *call: Any) -> SimpleNamespace:
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            campaign_id=str(call[1]) if len(call) > 1 else "exp",
            latest=SimpleNamespace(runs=12),
            token_cap=1000,
            usd_cap=None,
        )

    def plan(self, path: str) -> Any:
        return self.planner.plan(path)

    def start(self, path: str, *, launch: bool = True) -> Any:
        return self._go("start", Path(path).stem, path)

    def pause(self, cid: str, reason: str = "") -> Any:
        return self._go("pause", cid, reason)

    def resume(self, cid: str) -> Any:
        return self._go("resume", cid)

    def stop(self, cid: str, reason: str = "") -> Any:
        return self._go("stop", cid, reason)

    def budget(self, cid: str, *, token_cap: int | None, usd_cap: float | None) -> Any:
        return self._go("budget", cid, token_cap, usd_cap)

    def next_wave(self, cid: str, *, apply: bool = False) -> WavePlan:
        self._go("next_wave", cid, apply)
        return self.wave


class Check:
    def __init__(self, passed: bool = True, text: str = "all good") -> None:
        self.passed, self.text, self.runs = passed, text, 0

    def run(self) -> tuple[bool, str]:
        self.runs += 1
        return self.passed, self.text


@pytest.fixture
def tree(tmp_path: Path) -> CampaignTree:
    tree = CampaignTree(tmp_path / "tree")
    tree.write(campaign_doc())
    tree.write(loop_doc(), "experiments/loop.yaml")
    return tree


@pytest.fixture
def parts(tree: CampaignTree) -> tuple[ActionsService, FakeService, Audit, list[Any]]:
    service = FakeService(tree.planner())
    audit = Audit()
    changed: list[Any] = []
    actions = ActionsService(
        service=service,  # type: ignore[arg-type]
        audit=audit,
        doctor_check=Check(),
        selftest_check=Check(text="selftest passed"),
        on_change=changed.append,
        clock=lambda: NOW,
    )
    return actions, service, audit, changed


def test_it_satisfies_the_contract(parts: Any) -> None:
    assert isinstance(parts[0], ActionService)


def test_preview_is_the_planners_plan(parts: Any, tree: CampaignTree) -> None:
    preview = parts[0].preview({"path": tree.FILE})
    assert preview.runs_total == 150
    assert preview.cells == 10
    assert any("pruned" in w for w in preview.warnings)


def test_preview_of_a_loop_reports_its_largest_size(parts: Any) -> None:
    preview = parts[0].preview({"path": "experiments/loop.yaml"})
    assert preview.runs_total > 150  # every cell at max_repetitions (12), not the 5 minimum


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"path": ""},
        {"path": 5},
        {"path": "../outside.yaml"},
        {"path": "/etc/passwd"},
        {"path": "experiments/nope.yaml"},
        {"path": "experiments/loop.yaml\x00.txt"},
        {"path": "x" * 600},
        {"path": "experiments/loop.yaml", "shell": "rm -rf /"},
        {"path": "experiments/loop.yaml", "design": "chaos"},
        {"path": "experiments/loop.yaml", "design": ["loop"]},
        {"path": "experiments/loop.yaml", "stopping": "tight"},
        {"path": "experiments/loop.yaml", "stopping": {"evil": 1}},
        {"path": "experiments/loop.yaml", "experiment_id": "../../x"},
        {"path": "experiments/loop.yaml", "hypotheses": ""},
        {"path": "experiments/campaign-test.yaml", "stopping": {"min_repetitions": 5}},
    ],
)
def test_a_bad_form_is_a_preview_with_a_warning_and_a_refused_start(
    parts: Any, spec: dict[str, object]
) -> None:
    actions, service, audit, changed = parts
    preview = actions.preview(spec)
    assert (preview.runs_total, preview.cells) == (0, 0)
    assert preview.warnings
    result = actions.start(spec, "ann")
    assert not result.ok and result.message
    assert service.calls == []
    assert [e.outcome for e in audit.entries] == ["error"]
    assert changed == []


def test_the_form_can_turn_a_fixed_campaign_into_a_loop(parts: Any, tree: CampaignTree) -> None:
    actions, service, _, changed = parts
    spec = {
        "path": tree.FILE,
        "experiment_id": "exp_from_form",
        "design": "loop",
        "stopping": {"min_repetitions": 5, "max_repetitions": 10, "target_half_width": 0.2},
    }
    result = actions.start(spec, "ann")
    assert result.ok, result.message
    path = service.calls[0][2]
    assert path == "experiments/drafts/exp_from_form.yaml"
    written = yaml.safe_load((tree.root / path).read_text())
    assert written["experiment_id"] == "exp_from_form"
    assert written["campaign"]["design"] == "loop"
    assert written["campaign"]["stopping"]["max_repetitions"] == 10
    # the base file is untouched
    assert yaml.safe_load(tree.path.read_text())["campaign"]["design"] == "fixed"
    assert actions.preview(spec).runs_total > 0
    assert changed == [None]


def test_the_form_can_make_a_loop_fixed_and_set_the_hypotheses(
    parts: Any, tree: CampaignTree
) -> None:
    tree.hypotheses()
    spec = {
        "path": "experiments/loop.yaml",
        "experiment_id": "exp_fixed_again",
        "design": "fixed-n",
        "hypotheses": "experiments/hypotheses.yaml",
    }
    drafts = CampaignDrafts(tree.planner())
    source = drafts.path_for(spec)
    written = yaml.safe_load((tree.root / source).read_text())
    assert written["campaign"]["design"] == "fixed"
    assert "stopping" not in written["campaign"]
    assert written["campaign"]["hypotheses"] == "experiments/hypotheses.yaml"


def test_a_loop_edit_keeps_the_rule_fields_it_does_not_name(tree: CampaignTree) -> None:
    drafts = CampaignDrafts(tree.planner())
    source = drafts.path_for(
        {
            "path": "experiments/loop.yaml",
            "experiment_id": "exp_l2",
            "stopping": {"max_repetitions": 9},
        }
    )
    rule = yaml.safe_load((tree.root / source).read_text())["campaign"]["stopping"]
    assert rule["max_repetitions"] == 9 and rule["min_repetitions"] == 5


def test_start_pause_resume_stop_each_audit_once(parts: Any, tree: CampaignTree) -> None:
    actions, service, audit, changed = parts
    assert actions.start({"path": tree.FILE}, "ann").message.endswith("12 runs in wave 1")
    assert "will pause" in actions.pause("exp_a", "bob").message
    assert "running again" in actions.resume("exp_a", "bob").message
    assert "is stopped" in actions.stop("exp_a", "cy").message
    assert [c[0] for c in service.calls] == ["start", "pause", "resume", "stop"]
    assert "bob" in service.calls[1][2] and "cy" in service.calls[3][2]
    assert [(e.actor, e.action, e.target, e.outcome) for e in audit.entries] == [
        ("ann", "start", tree.FILE, "ok"),
        ("bob", "pause", "exp_a", "ok"),
        ("bob", "resume", "exp_a", "ok"),
        ("cy", "stop", "exp_a", "ok"),
    ]
    assert all(e.at == NOW for e in audit.entries)
    assert changed == [None, "exp_a", "exp_a", "exp_a"]


@pytest.mark.parametrize(
    "error", [CampaignError("campaign x is paused"), StoreError("no campaign")]
)
def test_a_refused_operation_is_a_result_and_an_error_entry(parts: Any, error: Exception) -> None:
    actions, service, audit, changed = parts
    service.error = error
    for result in (
        actions.pause("x", "ann"),
        actions.resume("x", "ann"),
        actions.stop("x", "ann"),
        actions.next_wave("x", "ann", apply=True),
        actions.set_budget("x", "ann", token_cap=5, usd_cap=None),
    ):
        assert not result.ok and str(error) in result.message
    assert [e.outcome for e in audit.entries] == ["error"] * 5
    assert changed == []


def test_an_unexpected_failure_does_not_escape(parts: Any) -> None:
    actions, service, audit, _ = parts
    service.error = RuntimeError("secret internal detail")
    result = actions.pause("x", "ann")
    assert not result.ok
    assert result.message == "pause failed: RuntimeError"
    assert audit.entries[0].outcome == "error"


@pytest.mark.parametrize("actor", ["", "bad\nname", "x" * 200, "tab\there", "\x00"])
def test_an_action_needs_a_clean_actor_name(parts: Any, actor: str) -> None:
    actions, service, audit, _ = parts
    result = actions.pause("exp_a", actor)
    assert not result.ok
    assert service.calls == []
    assert [(e.actor, e.outcome) for e in audit.entries] == [("unknown", "denied")]


def test_next_wave_previews_without_changing_anything(parts: Any) -> None:
    actions, service, audit, changed = parts
    result = actions.next_wave("exp_a", "ann")
    assert result.ok and "would add 2 blocks (6 runs) over 1 cells" in result.message
    assert service.calls == [("next_wave", "exp_a", False)]
    assert audit.entries[0].action == "next_wave_preview"
    assert changed == []
    applied = actions.next_wave("exp_a", "ann", apply=True)
    assert "added 2 blocks" in applied.message
    assert audit.entries[1].action == "next_wave"
    assert changed == ["exp_a"]


def test_next_wave_when_the_loop_stops(parts: Any) -> None:
    actions, service, *_ = parts
    service.wave = WavePlan(3, (), CampaignStopReason.PRECISION)
    assert "the loop stops (precision)" in actions.next_wave("e", "ann").message


def test_budget_passes_both_caps_and_reports_them(parts: Any) -> None:
    actions, service, audit, _ = parts
    result = actions.set_budget("exp_a", "ann", token_cap=1000, usd_cap=None)
    assert result.ok and "tokens 1000" in result.message and "USD the frozen cap" in result.message
    assert service.calls == [("budget", "exp_a", 1000, None)]
    assert audit.entries[0].action == "budget"


@pytest.mark.parametrize(
    ("tokens", "usd"), [(True, None), (None, float("nan")), (None, float("inf"))]
)
def test_budget_refuses_absurd_numbers_before_the_service(
    parts: Any, tokens: Any, usd: Any
) -> None:
    actions, service, audit, _ = parts
    assert not actions.set_budget("exp_a", "ann", token_cap=tokens, usd_cap=usd).ok
    assert service.calls == []
    assert audit.entries[0].outcome == "error"


def test_checks_report_pass_fail_and_audit(parts: Any) -> None:
    actions, _, audit, _ = parts
    assert actions.doctor("ann") == actions.doctor("ann")
    assert actions.selftest("ann").message == "selftest passed"
    assert [e.action for e in audit.entries] == ["doctor", "doctor", "selftest"]
    failing = ActionsService(
        service=parts[1],
        audit=audit,
        doctor_check=Check(False, "[FAIL] docker"),  # type: ignore[arg-type]
    )
    result = failing.doctor("ann")
    assert not result.ok and "[FAIL] docker" in result.message
    assert audit.entries[-1].outcome == "error"


def test_a_check_that_is_not_set_up_says_so(parts: Any) -> None:
    bare = ActionsService(service=parts[1], audit=parts[2])  # type: ignore[arg-type]
    for result in (bare.doctor("ann"), bare.selftest("ann"), bare.smoke("openai", "ann")):
        assert not result.ok and "not set up" in result.message


def test_only_one_host_check_runs_at_a_time(parts: Any) -> None:
    _, service, audit, _ = parts
    inside = threading.Event()
    release = threading.Event()

    class Slow:
        def run(self) -> tuple[bool, str]:
            inside.set()
            release.wait(5)
            return True, "done"

    actions = ActionsService(
        service=service,
        audit=audit,
        doctor_check=Slow(),
        selftest_check=Check(),  # type: ignore[arg-type]
    )
    results: list[Any] = []
    worker = threading.Thread(target=lambda: results.append(actions.doctor("ann")))
    worker.start()
    assert inside.wait(5)
    second = actions.selftest("bob")
    release.set()
    worker.join(5)
    assert not second.ok and "still running" in second.message
    assert results[0].ok


def test_an_audit_that_cannot_be_written_is_reported(parts: Any) -> None:
    _, service, _, _ = parts
    actions = ActionsService(service=service, audit=Audit(fail=True))  # type: ignore[arg-type]
    result = actions.pause("exp_a", "ann")
    assert result.ok and "audit entry could not be written" in result.message


def test_smoke_runs_one_provider(tree: CampaignTree, parts: Any) -> None:
    _, service, audit, changed = parts
    tree.write(campaign_doc(), "experiments/smoke-openai.yaml")
    smoke = ProviderSmoke(service, tree.root)
    wired = ActionsService(service=service, audit=audit, smoke=smoke, on_change=changed.append)
    result = wired.smoke("openai", "ann")
    assert result.ok and "smoke-openai" in result.message
    assert audit.entries[-1].target == "openai"


@pytest.mark.parametrize(
    "provider", ["", "ollama", "OPENAI", "../x", "openai; ls", "x" * 100, "gemini"]
)
def test_smoke_refuses_unknown_providers_and_missing_files(
    tree: CampaignTree, parts: Any, provider: str
) -> None:
    _, service, audit, _ = parts
    wired = ActionsService(service=service, audit=audit, smoke=ProviderSmoke(service, tree.root))
    result = wired.smoke(provider, "ann")
    assert not result.ok
    assert service.calls == []
    assert audit.entries[-1].outcome == "error"


def test_a_symlinked_campaign_file_outside_the_tree_is_refused(
    tree: CampaignTree, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.yaml"
    outside.write_text(yaml.safe_dump(campaign_doc()))
    (tree.root / "experiments" / "link.yaml").symlink_to(outside)
    with pytest.raises(CampaignError):
        CampaignDrafts(tree.planner()).path_for({"path": "experiments/link.yaml", "design": "loop"})
