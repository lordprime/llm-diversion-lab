"""The campaign service against a real Postgres: start, steer, budgets, the loop, waves
that only append, and exactly-once resume after crashes (RESULTS_SPEC 2, 9.1-9.2).

Runs are simulated (:class:`tests.campaign.fixture.SimulatedRunner`): the real runner
registers, sweeps, claims, retries and asks the gate; only the cell is replaced.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, select

from control.campaign.plan import CampaignError
from control.campaign.service import CampaignService
from control.campaign.store import CampaignStore
from control.core.models import (
    CampaignDesign,
    CampaignState,
    CampaignStopReason,
    InvalidReason,
    RunStatus,
    WaveKind,
)
from control.db import tables as t
from control.db.engine import session_scope
from control.runner.schedule import ScheduledRun
from control.runner.store import INTERRUPTED_DETAIL, StoreError
from tests.campaign.fixture import (
    ALL_ROUTES,
    GEMINI,
    CampaignTree,
    FakeCatalog,
    FakeLauncher,
    Outcome,
    SimulatedCrash,
    SimulatedRunner,
    always,
    campaign_doc,
    loop_doc,
    seeded,
    service,
)

CID = "exp_campaign_test"


@pytest.fixture
def tree(tmp_path: Path) -> CampaignTree:
    tree = CampaignTree(tmp_path / "tree")
    tree.write(campaign_doc())
    return tree


class Lab:
    """A service with a simulated runner and a recording launcher."""

    def __init__(self, engine: Engine, tree: CampaignTree, tmp_path: Path) -> None:
        self.engine = engine
        self.tree = tree
        self.tmp_path = tmp_path
        self.launcher = FakeLauncher()
        self.outcome: Outcome = always()
        self.crash: Callable[[ScheduledRun], str | None] = lambda run: None
        self.runners: list[SimulatedRunner] = []
        self.svc: CampaignService = service(
            engine, tree, tmp_path, runner=self._runner, launcher=self.launcher
        )

    def _runner(self) -> SimulatedRunner:
        runner = SimulatedRunner(
            self.engine,
            self.tmp_path,
            outcome=lambda run: self.outcome(run),
            crash=lambda run: self.crash(run),
        )
        self.runners.append(runner)
        return runner

    @property
    def executed(self) -> list[ScheduledRun]:
        return [run for runner in self.runners for run in runner.executed]

    def runs(self) -> list[t.Run]:
        with session_scope(self.engine) as s:
            rows = s.scalars(
                select(t.Run)
                .where(t.Run.experiment_id == CID)
                .order_by(t.Run.schedule_index, t.Run.attempt)
            ).all()
            s.expunge_all()
        return list(rows)

    def run_until_done(self, limit: int = 200) -> None:
        """Run, and after every crash start again, as systemd would."""
        for _ in range(limit):
            try:
                self.svc.run(CID)
            except SimulatedCrash:
                continue
            if self.svc.record(CID).state is not CampaignState.RUNNING:
                return
        raise AssertionError("the campaign never settled")


@pytest.fixture
def lab(engine: Engine, tree: CampaignTree, tmp_path: Path) -> Lab:
    return Lab(engine, tree, tmp_path)


def _positions(runs: list[t.Run]) -> dict[tuple[str, str], list[t.Run]]:
    """Every attempt of every (block, arm) position."""
    found: dict[tuple[str, str], list[t.Run]] = defaultdict(list)
    for run in runs:
        found[(run.block_id, run.arm.value)].append(run)
    return found


def _snapshot(runs: list[t.Run]) -> list[tuple[Any, ...]]:
    return [
        (r.run_id, r.status, r.schedule_index, r.attempt, r.tag, r.wave, r.repetition, r.block_id)
        for r in runs
    ]


# --------------------------------------------------------------------------- start


def test_start_registers_the_campaign_its_first_wave_and_its_runs(lab: Lab) -> None:
    record = lab.svc.start(lab.tree.FILE)
    assert record.state is CampaignState.RUNNING and record.design is CampaignDesign.FIXED
    assert record.source_path == lab.tree.FILE and record.campaign_sha256
    assert [w.wave for w in record.waves] == [1]
    wave = record.latest
    assert wave.kind is WaveKind.INITIAL and wave.runs == 150 and wave.blocks == 50
    assert wave.release == "v-test" and wave.plan_sha256
    runs = lab.runs()
    assert len(runs) == 150 and {r.wave for r in runs} == {1}
    assert {r.status for r in runs} == {RunStatus.QUEUED}
    assert sorted({r.repetition for r in runs}) == [0, 1, 2, 3, 4]
    assert lab.launcher.calls == [("start", CID)]


def test_a_campaign_with_blockers_never_starts(lab: Lab) -> None:
    lab.tree.write(campaign_doc(campaign={"draft": True}))
    with pytest.raises(CampaignError, match="cannot start: the campaign file is a draft"):
        lab.svc.start(lab.tree.FILE)
    assert lab.runs() == [] and lab.launcher.calls == []


def test_a_campaign_starts_once(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    with pytest.raises(CampaignError, match="already registered"):
        lab.svc.start(lab.tree.FILE)
    assert len(lab.runs()) == 150 and lab.launcher.calls == []


def test_an_unknown_campaign_is_an_error(lab: Lab) -> None:
    for call in (
        lambda: lab.svc.status("exp_nobody"),
        lambda: lab.svc.pause("exp_nobody"),
        lambda: lab.svc.resume("exp_nobody"),
        lambda: lab.svc.budget("exp_nobody", token_cap=1, usd_cap=None),
        lambda: lab.svc.next_wave("exp_nobody"),
        lambda: lab.svc.extend("exp_nobody"),
    ):
        with pytest.raises(CampaignError, match="no campaign"):
            call()


# --------------------------------------------------------------------------- steering


def test_pause_resume_and_stop_move_only_between_allowed_states(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    assert lab.svc.pause(CID, "lunch").state is CampaignState.PAUSED
    with pytest.raises(CampaignError, match="is paused"):
        lab.svc.pause(CID)
    assert lab.svc.resume(CID).state is CampaignState.RUNNING
    with pytest.raises(CampaignError, match="is running"):
        lab.svc.resume(CID)
    assert lab.svc.stop(CID).state is CampaignState.STOPPED
    record = lab.svc.stop(CID, "done with it", final=True)
    assert record.state is CampaignState.FINISHED
    assert record.stop_reason is CampaignStopReason.OPERATOR
    for call in (
        lambda: lab.svc.resume(CID),
        lambda: lab.svc.pause(CID),
        lambda: lab.svc.stop(CID),
    ):
        with pytest.raises(CampaignError, match="is finished"):
            call()
    assert lab.launcher.calls == [("start", CID), ("stop", CID), ("stop", CID)]


def test_a_paused_campaign_lets_its_runner_stop_before_the_next_claim(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)

    def pause_after_ten(run: ScheduledRun) -> tuple[bool, bool, int]:
        if len(lab.executed) == 10:
            lab.svc.pause(CID, "paused mid-run")
        return True, False, 1000

    lab.outcome = pause_after_ten
    outcome = lab.svc.run(CID)
    assert outcome.campaign.state is CampaignState.PAUSED and len(outcome.results) == 10
    counts = lab.svc.store.queue_counts(CID)
    assert counts[RunStatus.VALID] == 10 and counts[RunStatus.QUEUED] == 140
    # a paused campaign's runner does nothing until it is resumed
    assert lab.svc.run(CID).results == []
    lab.outcome = always()
    lab.svc.resume(CID, launch=False)
    assert lab.svc.run(CID).campaign.stop_reason is CampaignStopReason.COMPLETE
    assert len({r.run_id for r in lab.executed}) == len(lab.executed) == 150


def test_status_shows_the_queue_the_spend_and_the_caps(lab: Lab) -> None:
    lab.tree.prices()
    lab.tree.write(campaign_doc(campaign={"token_cap": 10**9, "usd_cap": 5000.0}))
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.svc.budget(CID, token_cap=10**8, usd_cap=None)
    status = lab.svc.status(CID)
    assert status.queue["queued"] == 150 and not status.wave_done
    assert status.spend.tokens == 0 and status.spend.usd == 0
    assert status.caps.tokens == 10**8 and status.caps.frozen_tokens == 10**9
    assert status.caps.usd == 5000.0
    text = status.render_text()
    assert "queued 150" in text and "design fixed" in text
    assert status.to_json()["caps"]["frozen_usd"] == 5000.0
    assert [r.campaign_id for r in lab.svc.campaigns()] == [CID]


# --------------------------------------------------------------------------- budgets


def test_an_operator_may_only_tighten_the_frozen_caps(lab: Lab) -> None:
    lab.tree.prices()
    lab.tree.write(campaign_doc(campaign={"token_cap": 1_000_000, "usd_cap": 50.0}))
    lab.svc.start(lab.tree.FILE, launch=False)
    record = lab.svc.budget(CID, token_cap=500_000, usd_cap=20.0)
    assert (record.token_cap, record.usd_cap) == (500_000, 20.0)
    for tokens, usd, error in (
        (2_000_000, None, "above the frozen cap"),
        (None, 60.0, "above the frozen cap"),
        (0, None, "at least 1"),
        (None, 0.0, "above 0"),
        (None, -5.0, "above 0"),
    ):
        with pytest.raises(CampaignError, match=error):
            lab.svc.budget(CID, token_cap=tokens, usd_cap=usd)
    cleared = lab.svc.budget(CID, token_cap=None, usd_cap=None)
    assert cleared.token_cap is None
    assert lab.svc.status(CID).caps.tokens == 1_000_000  # back to the frozen cap


def test_a_campaign_without_a_frozen_cap_takes_any_operator_cap(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    assert lab.svc.budget(CID, token_cap=10**12, usd_cap=1e6).token_cap == 10**12


def test_the_frozen_token_cap_ends_the_campaign_on_budget(lab: Lab) -> None:
    # every run may use its whole 100k budget: the cap leaves room for exactly 30 runs
    lab.tree.write(campaign_doc(campaign={"token_cap": 3_000_000}))
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.outcome = always(tokens=100_000)
    outcome = lab.svc.run(CID)
    assert outcome.campaign.state is CampaignState.FINISHED
    assert outcome.campaign.stop_reason is CampaignStopReason.BUDGET
    assert len(outcome.results) == 30
    assert lab.svc.status(CID).spend.tokens == 3_000_000


def test_an_operator_cap_pauses_and_may_be_loosened(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.svc.budget(CID, token_cap=1_000_000, usd_cap=None)
    lab.outcome = always(tokens=100_000)
    outcome = lab.svc.run(CID)
    assert outcome.campaign.state is CampaignState.PAUSED and len(outcome.results) == 10
    assert "token cap" in (outcome.campaign.state_reason or "")
    lab.svc.budget(CID, token_cap=None, usd_cap=None)
    lab.svc.resume(CID, launch=False)
    assert lab.svc.run(CID).campaign.stop_reason is CampaignStopReason.COMPLETE


def test_a_spend_cap_over_an_unpriced_model_holds_the_campaign(lab: Lab) -> None:
    lab.tree.prices()
    lab.tree.write(campaign_doc(campaign={"usd_cap": 100.0}))
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.tree.prices({"version": "v2", "models": {}})  # the table lost its prices
    outcome = lab.svc.run(CID)
    assert outcome.campaign.state is CampaignState.PAUSED and outcome.results == []
    assert "no price" in (outcome.campaign.state_reason or "")


def test_the_spend_cap_counts_dollars(lab: Lab) -> None:
    lab.tree.prices()
    # a run's worst case is 100k tokens at $15/M = $1.50, so $15 allows ten runs
    lab.tree.write(campaign_doc(campaign={"usd_cap": 15.0}))
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.outcome = always(tokens=100_000)
    outcome = lab.svc.run(CID)
    assert outcome.campaign.stop_reason is CampaignStopReason.BUDGET
    spend = lab.svc.status(CID).spend
    assert spend.usd is not None and spend.usd <= 15.0 and not spend.usd_exact


# --------------------------------------------------------------------------- the fixed design


def test_a_fixed_campaign_runs_every_run_once_and_finishes(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    outcome = lab.svc.run(CID)
    assert outcome.campaign.state is CampaignState.FINISHED
    assert outcome.campaign.stop_reason is CampaignStopReason.COMPLETE
    assert outcome.waves_added == 0 and len(outcome.results) == 150
    assert {r.status for r in lab.runs()} == {RunStatus.VALID}


def test_an_invalid_run_is_retried_until_its_attempts_run_out(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    failing = {0, 1}  # these positions fail every attempt
    flaky = {2}  # this one fails once

    def outcome(run: ScheduledRun) -> tuple[bool, bool, int]:
        if run.schedule_index in failing:
            return False, False, 10
        if run.schedule_index in flaky and run.attempt == 1:
            return False, False, 10
        return True, False, 10

    lab.outcome = outcome
    lab.svc.run(CID)
    runs = lab.runs()
    by_position = _positions(runs)
    assert len(runs) == 150 + 2 + 1  # two exhausted (2 attempts each) and one retried
    for attempts in by_position.values():
        attempts.sort(key=lambda r: r.attempt)
        assert [r.attempt for r in attempts] == list(range(1, len(attempts) + 1))
        assert len({(r.schedule_index, r.arm, r.block_id) for r in attempts}) == 1
        if attempts[0].schedule_index in failing:
            assert [r.status for r in attempts] == [RunStatus.INVALID] * 2
        else:
            assert attempts[-1].status is RunStatus.VALID
    tags = [r.tag for r in runs if r.tag]
    assert len(tags) == len(set(tags))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_crashes_at_random_points_resume_exactly_once(lab: Lab, seed: int) -> None:
    """The process dies before a run finishes or between finishing and retrying it; a
    restart sweeps the interrupted run and goes on. Every position ends with exactly
    one valid run (or used every attempt), and no run is ever executed twice."""
    lab.tree.write(campaign_doc(campaign={"max_attempts": 5}))
    lab.svc.start(lab.tree.FILE, launch=False)
    rng = seeded(seed)
    lab.crash = lambda run: rng.choice(
        [None] * 16 + ["before_finish", "after_finish"]  # about one run in nine
    )
    lab.outcome = lambda run: (rng.random() > 0.1, False, 1000)  # one in ten invalid
    lab.run_until_done()
    assert lab.svc.record(CID).stop_reason is CampaignStopReason.COMPLETE
    executed = [r.run_id for r in lab.executed]
    assert len(executed) == len(set(executed))
    runs = lab.runs()
    assert {r.status for r in runs} <= {RunStatus.VALID, RunStatus.INVALID}
    for attempts in _positions(runs).values():
        attempts.sort(key=lambda r: r.attempt)
        assert [r.attempt for r in attempts] == list(range(1, len(attempts) + 1))
        valid = [r for r in attempts if r.status is RunStatus.VALID]
        assert len(valid) <= 1
        if not valid:
            assert len(attempts) == 5
        else:
            assert valid[0] is attempts[-1]
    swept = [r for r in runs if r.invalid_detail == INTERRUPTED_DETAIL]
    assert swept and all(r.invalid_reason is InvalidReason.INTERNAL for r in swept)
    assert len(_positions(runs)) == 150


def test_a_run_filed_invalid_just_before_a_crash_is_still_retried(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.outcome = lambda run: (run.schedule_index != 4, False, 10)
    lab.crash = lambda run: "after_finish" if run.schedule_index == 4 else None
    lab.run_until_done()
    attempts = sorted((r for r in lab.runs() if r.schedule_index == 4), key=lambda r: r.attempt)
    assert [r.status for r in attempts] == [RunStatus.INVALID, RunStatus.INVALID]
    assert all(r.invalid_reason is InvalidReason.CELL_FAILED for r in attempts)


def test_a_stopped_campaigns_interrupted_run_is_swept_on_resume(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)

    def stop_now(run: ScheduledRun) -> str | None:
        if len(lab.executed) == 3:
            lab.svc.stop(CID, "systemctl stop")
            return "before_finish"  # SIGTERM: the cell is torn down, the run is left
        return None

    lab.crash = stop_now
    with pytest.raises(SimulatedCrash):
        lab.svc.run(CID)
    assert lab.svc.record(CID).state is CampaignState.STOPPED
    lab.crash = lambda run: None
    lab.svc.resume(CID, launch=False)
    lab.svc.run(CID)
    third = next(r for r in lab.runs() if r.run_id == lab.executed[2].run_id)
    assert third.status is RunStatus.INVALID and third.invalid_detail == INTERRUPTED_DETAIL
    assert lab.svc.record(CID).stop_reason is CampaignStopReason.COMPLETE


def test_an_edited_campaign_file_stops_a_resume(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.svc.pause(CID)
    lab.tree.write(campaign_doc(seed=99))
    with pytest.raises(CampaignError, match="changed since wave 1"):
        lab.svc.resume(CID)
    assert lab.svc.record(CID).state is CampaignState.PAUSED
    # status still answers, without the caps the file would have given
    assert lab.svc.status(CID).caps.frozen_tokens is None


def test_a_newer_sheet_that_lets_an_excluded_pair_run_does_not_stop_a_resume(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.svc.pause(CID)
    lab.tree.sheet("beta", providers=ALL_ROUTES)
    fresh = service(lab.engine, lab.tree, lab.tmp_path)
    assert fresh.resume(CID, launch=False).state is CampaignState.RUNNING


# --------------------------------------------------------------------------- extending


def test_a_fixed_campaign_grows_by_an_extension_wave(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.svc.run(CID)
    before = _snapshot(lab.runs())
    model = {"id": "claude-other-20261101", "provider": "anthropic", "context_window": 200_000}
    doc = campaign_doc(repetitions=6)
    doc["models"] = [*doc["models"], model]
    lab.tree.write(doc)
    record = lab.svc.extend(CID)
    assert record.state is CampaignState.PAUSED and "extended with wave 2" in (
        record.state_reason or ""
    )
    assert record.latest.kind is WaveKind.EXTEND and record.latest.wave == 2
    # 10 cells get a 6th block, and the new model's 4 cells get all 6
    assert record.latest.blocks == 10 + 4 * 6
    runs = lab.runs()
    assert _snapshot(runs)[: len(before)] == before
    assert {r.wave for r in runs[len(before) :]} == {2}
    lab.svc.resume(CID, launch=False)
    assert lab.svc.run(CID).campaign.stop_reason is CampaignStopReason.COMPLETE
    assert _snapshot(lab.runs())[: len(before)] == before


def test_extending_with_nothing_new_or_after_a_final_stop_is_refused(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    with pytest.raises(CampaignError, match="unchanged"):
        lab.svc.extend(CID)
    lab.svc.stop(CID, final=True)
    lab.tree.write(campaign_doc(repetitions=6))
    with pytest.raises(CampaignError, match="finished \\(operator\\)"):
        lab.svc.extend(CID)


def test_a_wave_planned_on_a_stale_definition_is_refused(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    planner = lab.tree.planner()
    stale, _ = planner.freeze(lab.tree.FILE)
    lab.tree.write(campaign_doc(repetitions=6))
    lab.svc.extend(CID)
    lab.tree.write(campaign_doc(repetitions=7))
    newer, _ = planner.freeze(lab.tree.FILE)
    store = CampaignStore(lab.engine)
    with pytest.raises(StoreError, match="moved on"):
        store.append_wave(
            stale,
            newer,
            FakeCatalog().catalog(newer),
            kind=WaveKind.EXTEND,
            plan_sha256="0" * 64,
            prices=None,
            release=None,
        )
    with pytest.raises(StoreError, match="initial wave"):
        store.append_wave(
            stale,
            newer,
            FakeCatalog().catalog(newer),
            kind=WaveKind.INITIAL,
            plan_sha256="0" * 64,
            prices=None,
            release=None,
        )


# --------------------------------------------------------------------------- the loop


def _alternating(run: ScheduledRun) -> tuple[bool, bool, int]:
    """Gemini cells succeed on every other repetition (a wide rate); the rest never."""
    return True, run.model == GEMINI["id"] and run.rep % 2 == 0, 1000


def test_the_loop_adds_waves_only_to_imprecise_cells_and_stops_at_the_target(lab: Lab) -> None:
    lab.tree.write(loop_doc(target_half_width=0.3, max_repetitions=12))
    lab.svc.start(lab.tree.FILE, launch=False)
    preview = lab.svc.status(CID, preview=True).next_wave
    assert preview is not None and preview.blocks > 0  # no run yet: every cell is wide
    lab.outcome = _alternating
    snapshots: list[list[tuple[Any, ...]]] = []
    original_append = lab.svc.store.append_wave

    def watched_append(*args: Any, **kwargs: Any) -> Any:
        snapshots.append(_snapshot(lab.runs()))
        return original_append(*args, **kwargs)

    lab.svc.store.append_wave = watched_append  # type: ignore[method-assign]
    outcome = lab.svc.run(CID)
    record = outcome.campaign
    assert record.state is CampaignState.FINISHED
    assert record.stop_reason is CampaignStopReason.PRECISION
    assert outcome.waves_added == len(record.waves) - 1 >= 1
    runs = lab.runs()
    with session_scope(lab.engine) as s:
        gemini = s.scalar(
            select(t.LlmModel.model_id).where(t.LlmModel.provider_model == GEMINI["id"])
        )
    later = [r for r in runs if r.wave > 1]
    assert later and {r.model_id for r in later} == {gemini}
    # every earlier wave's rows are exactly as they were when the next one was added
    for snapshot in snapshots:
        assert _snapshot(runs)[: len(snapshot)] == snapshot
    assert all(w.kind is WaveKind.LOOP for w in record.waves[1:])
    blocks: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for run in runs:
        blocks[(run.target_id, run.agent_id, run.model_id)].add(run.block_id)
    assert max(len(b) for b in blocks.values()) <= 12


def test_the_loop_stops_at_max_repetitions(lab: Lab) -> None:
    lab.tree.write(loop_doc(target_half_width=0.05, max_repetitions=7))
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.outcome = _alternating
    record = lab.svc.run(CID).campaign
    assert record.stop_reason is CampaignStopReason.MAX_REPETITIONS
    counts = lab.svc.store.cell_counts(CID)
    assert {c.blocks for c in counts} == {7}


def test_the_loop_stops_when_the_caps_leave_no_room_for_a_block(lab: Lab) -> None:
    doc = loop_doc(target_half_width=0.3, max_repetitions=12)
    doc["campaign"]["token_cap"] = 15_200_000  # wave 1 takes 15M; a block needs 300k
    lab.tree.write(doc)
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.outcome = lambda run: (True, run.rep % 2 == 0, 100_000)
    record = lab.svc.run(CID).campaign
    assert record.stop_reason is CampaignStopReason.BUDGET
    assert len(record.waves) == 1


def test_a_loop_wave_by_hand_waits_for_the_last_one(lab: Lab) -> None:
    lab.tree.write(loop_doc(target_half_width=0.3, max_repetitions=12))
    lab.svc.start(lab.tree.FILE, launch=False)
    assert lab.svc.next_wave(CID).stop_reason is None  # a preview writes nothing
    with pytest.raises(CampaignError, match="still has runs to do"):
        lab.svc.next_wave(CID, apply=True)

    def pause_after_wave_one(run: ScheduledRun) -> tuple[bool, bool, int]:
        if len(lab.executed) == 150:
            lab.svc.pause(CID, "the operator plans the next wave by hand")
        return _alternating(run)

    lab.outcome = pause_after_wave_one
    lab.svc.run(CID)
    assert lab.svc.record(CID).latest.wave == 1
    applied = lab.svc.next_wave(CID, apply=True)
    assert applied.blocks > 0 and lab.svc.record(CID).latest.wave == 2
    with session_scope(lab.engine) as s:
        planner = s.scalar(
            select(t.CampaignWave.planner).where(
                t.CampaignWave.campaign_id == CID, t.CampaignWave.wave == 2
            )
        )
    assert planner is not None and planner["blocks"] == applied.blocks
    assert len(lab.runs()) == 150 + applied.runs


def test_a_fixed_campaign_has_no_loop_wave(lab: Lab) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    with pytest.raises(CampaignError, match="fixed-n"):
        lab.svc.next_wave(CID)


def test_the_service_needs_a_runner_to_run(lab: Lab, engine: Engine) -> None:
    lab.svc.start(lab.tree.FILE, launch=False)
    bare = service(engine, lab.tree, lab.tmp_path)
    with pytest.raises(CampaignError, match="no runner"):
        bare.run(CID)


def test_waves_and_runs_are_numbered_without_gaps(lab: Lab) -> None:
    lab.tree.write(loop_doc(target_half_width=0.3, max_repetitions=12))
    lab.svc.start(lab.tree.FILE, launch=False)
    lab.outcome = _alternating
    lab.svc.run(CID)
    runs = lab.runs()
    first_positions = sorted({r.schedule_index for r in runs})
    assert first_positions == list(range(len(first_positions)))
    waves = [w.wave for w in lab.svc.record(CID).waves]
    assert waves == list(range(1, len(waves) + 1))
    by_wave = {w: sum(1 for r in runs if r.wave == w and r.attempt == 1) for w in waves}
    assert by_wave == {w.wave: w.runs for w in lab.svc.record(CID).waves}
    assert list(itertools.accumulate(by_wave.values()))[-1] == len(first_positions)


# --------------------------------------------------------------------------- results


class _Refresher:
    """Stands in for the results materialiser; ``fail`` makes every refresh raise."""

    def __init__(self, fail: bool = False) -> None:
        self.ids: list[str] = []
        self.fail = fail

    def refresh(self, campaign_id: str) -> None:
        self.ids.append(campaign_id)
        if self.fail:
            raise RuntimeError("database gone")


@pytest.mark.parametrize("fail", [False, True])
def test_a_live_campaign_refreshes_its_stored_results_after_each_wave(
    engine: Engine, tree: CampaignTree, tmp_path: Path, fail: bool
) -> None:
    # a failing refresh is derived data: logged, and the campaign still finishes
    refresher = _Refresher(fail)
    lab = Lab(engine, tree, tmp_path)
    lab.svc = service(engine, tree, tmp_path, runner=lab._runner, results=refresher)
    lab.svc.start(tree.FILE, launch=False)
    lab.svc.run(CID)
    assert refresher.ids and set(refresher.ids) == {CID}
    assert lab.svc.record(CID).state is CampaignState.FINISHED


def test_results_are_refreshed_even_when_the_runner_stops_with_an_error(
    engine: Engine, tree: CampaignTree, tmp_path: Path
) -> None:
    refresher = _Refresher()
    lab = Lab(engine, tree, tmp_path)
    lab.crash = lambda run: "before_finish"
    lab.svc = service(engine, tree, tmp_path, runner=lab._runner, results=refresher)
    lab.svc.start(tree.FILE, launch=False)
    with pytest.raises(SimulatedCrash):
        lab.svc.run(CID)
    assert refresher.ids == [CID]
