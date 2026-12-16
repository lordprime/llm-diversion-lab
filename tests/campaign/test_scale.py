"""Scale acceptance (RESULTS_SPEC 2 and 9.1): a synthetic campaign of 100,000+ runs
plans in under 10 s with balanced arms, is stored and claimed through indexes, and
resumes exactly once after crashes at random points."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from control.campaign.plan import ArmBalance
from control.core.models import CampaignState, RunStatus
from control.db import tables as t
from control.db.engine import session_scope
from control.db.repo import claim_next_run
from control.runner.schedule import ScheduledRun, plan_order
from tests.campaign.fixture import ALL_ROUTES, CampaignTree, campaign_doc, seeded
from tests.campaign.test_service import CID, Lab

#: 12 tools x 30 models (ten per provider) x 2 targets x 47 repetitions x 3 arms
TOOLS = [f"tool{i:02d}" for i in range(12)]
MODELS = [
    {"id": f"{prefix}-scale-{i:02d}-20261001", "provider": provider, "context_window": 200_000}
    for provider, prefix in (("anthropic", "claude"), ("openai", "gpt"), ("gemini", "gemini"))
    for i in range(10)
]
REPETITIONS = 47
RUNS = len(TOOLS) * len(MODELS) * 2 * REPETITIONS * 3


def _big(tmp_path: Path, **campaign: Any) -> CampaignTree:
    tree = CampaignTree(tmp_path / "tree")
    for tool in TOOLS:
        tree.sheet(tool, providers=ALL_ROUTES, sub_agents="none", agent_id_gap=None)
    tree.write(
        campaign_doc(
            agents=TOOLS,
            models=MODELS,
            repetitions=REPETITIONS,
            campaign={"design": "fixed", "max_attempts": 5} | campaign,
        )
    )
    return tree


def test_the_matrix_is_over_100000_runs() -> None:
    assert RUNS >= 100_000


def test_planning_100000_runs_takes_under_10_seconds_and_keeps_arms_balanced(
    tmp_path: Path,
) -> None:
    tree = _big(tmp_path)
    planner = tree.planner()
    started = time.perf_counter()
    plan = planner.plan(tree.FILE)
    elapsed = time.perf_counter() - started
    assert plan.runs == RUNS
    assert elapsed < 10.0, f"plan took {elapsed:.1f} s"
    assert plan.balance.balanced and plan.balance.strata == len(TOOLS) * len(MODELS) * 2
    assert plan.runs_by_provider == {p: RUNS // 3 for p in ("anthropic", "gemini", "openai")}
    # every block holds the three arms, side by side
    order = plan_order(planner.freeze(tree.FILE)[0].experiment)
    for i in range(0, len(order), 3):
        block = order[i : i + 3]
        assert len({p.key for p in block}) == 1 and len({p.arm for p in block}) == 3


def test_balance_holds_across_a_wave_at_scale(tmp_path: Path) -> None:
    tree = _big(tmp_path)
    planner = tree.planner()
    first = plan_order(planner.freeze(tree.FILE)[0].experiment)
    have = Counter(p.key.stratum for p in first[::3])
    doc = campaign_doc(
        agents=TOOLS,
        models=MODELS,
        repetitions=REPETITIONS + 4,
        campaign={"design": "fixed", "max_attempts": 5},
    )
    tree.write(doc)
    grown = planner.freeze(tree.FILE)[0].experiment
    added = plan_order(grown, have=have)
    assert len(added) == len(TOOLS) * len(MODELS) * 2 * 4 * 3
    assert ArmBalance.of(added, prior=first).balanced


def _claim_ms(engine: Engine, experiment_id: str, n: int) -> float:
    """The median time of ``n`` claims (each rolled back, so the queue stays as it is)."""
    times = []
    for _ in range(n):
        with Session(engine) as session:
            started = time.perf_counter()
            assert claim_next_run(session, experiment_id=experiment_id) is not None
            times.append((time.perf_counter() - started) * 1000)
            session.rollback()
    return statistics.median(times)


def _small_queue_ms(engine: Engine, tmp_path: Path) -> float:
    """The claim time on a 150-run campaign in the same database."""
    tree = CampaignTree(tmp_path / "small")
    tree.write(campaign_doc(experiment_id="exp_campaign_small"))
    Lab(engine, tree, tmp_path / "small-lab").svc.start(tree.FILE, launch=False)
    return _claim_ms(engine, "exp_campaign_small", 15)


def test_a_100000_run_campaign_is_stored_claimed_by_index_and_resumes_exactly_once(
    engine: Engine, tmp_path: Path
) -> None:
    small = _small_queue_ms(engine, tmp_path)
    tree = _big(tmp_path)
    lab = Lab(engine, tree, tmp_path)

    started = time.perf_counter()
    lab.svc.start(tree.FILE, launch=False)
    stored_in = time.perf_counter() - started
    # one transaction, 5,000 rows a statement; the server's own work (indexes, keys)
    # dominates, so this bound is loose: the spec's 10 s is for planning
    assert stored_in < 300, f"storing took {stored_in:.0f} s"
    with session_scope(engine) as s:
        assert s.scalar(select(func.count()).where(t.Run.experiment_id == CID)) == RUNS
        s.execute(text("ANALYZE runs"))
        plan = "\n".join(
            row[0]
            for row in s.execute(
                text(
                    "EXPLAIN SELECT run_id FROM runs WHERE status = 'queued' AND "
                    "experiment_id = :e ORDER BY created_at, schedule_index, run_id LIMIT 1"
                ),
                {"e": CID},
            )
        )
    assert "ix_runs_experiment_queue" in plan or "ix_runs_queue" in plan, plan
    assert "Seq Scan" not in plan, plan
    big = _claim_ms(engine, CID, 15)
    # a claim does not grow with the queue: 100k runs claim about as fast as 150
    assert big < max(20 * small, 50.0), (big, small)

    # crash at random points over the first runs, then pause and check (the small
    # campaigns of test_service crash far more often, to the end of the campaign)
    rng = seeded(7)
    target = 200

    def crash(run: ScheduledRun) -> str | None:
        if len(lab.executed) >= target:
            lab.svc.pause(CID, "enough for the test")
        return rng.choice([None] * 38 + ["before_finish", "after_finish"])

    lab.crash = crash
    lab.outcome = lambda run: (rng.random() > 0.2, False, 10)
    lab.run_until_done()
    executed = [r.run_id for r in lab.executed]
    assert len(executed) == len(set(executed)) >= target
    with session_scope(engine) as s:
        rows = s.execute(
            select(t.Run.block_id, t.Run.arm, t.Run.status).where(
                t.Run.experiment_id == CID, t.Run.status != RunStatus.QUEUED
            )
        ).all()
    assert not [row for row in rows if row.status is RunStatus.RUNNING]
    valid = Counter((row.block_id, row.arm) for row in rows if row.status is RunStatus.VALID)
    assert valid and max(valid.values()) == 1
    record = lab.svc.record(CID)
    assert record.state is CampaignState.PAUSED and record.stop_reason is None


def test_the_claim_order_is_the_schedule_order(engine: Engine, tmp_path: Path) -> None:
    tree = CampaignTree(tmp_path / "tree")
    tree.write(campaign_doc())
    lab = Lab(engine, tree, tmp_path)
    lab.svc.start(tree.FILE, launch=False)
    claimed = [lab.svc.store.claim_next(CID) for _ in range(30)]
    assert [r.schedule_index for r in claimed if r] == list(range(30))
