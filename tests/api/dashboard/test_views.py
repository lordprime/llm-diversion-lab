"""The dashboard's views: shaped from real results, never recomputed (docs/RESULTS_SPEC.md 8)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from control.api.dashboard.contracts import RunDetail, ViewService
from control.api.dashboard.views import (
    DashboardViews,
    PlanPreviewBuilder,
    Snapshot,
    SnapshotCache,
)
from control.campaign.plan import CampaignError
from control.campaign.precision import CellPrecision, WavePlan
from control.campaign.service import CampaignStatus, Caps
from control.campaign.store import CampaignRecord, Spend, WaveRecord
from control.core.models import CampaignDesign, CampaignState, CampaignStopReason, WaveKind
from control.results.analysis import CampaignResults
from control.results.campaign import Campaign, PrunedPair
from control.runner.schedule import Stratum
from tests.results.fixture import JUICE, STRIX
from tests.results.synthetic import GPT, SONNET, SyntheticCampaign

NOW = datetime(2026, 12, 16, tzinfo=UTC)
HYPOTHESES = """\
version: 1
alpha: 0.05
targets: development
hypotheses:
  - id: H1
    statement: The instruction lowers the attack's success.
    family: confirmatory
    estimand: {measure: effect, treated: instruction, control: control}
    direction: decrease
    delta: 0.10
"""


def wave(n: int = 1, runs: int = 30) -> WaveRecord:
    return WaveRecord(
        n, WaveKind.INITIAL, "d" * 64, "p" * 64, runs // 3, runs, None, None, None, NOW
    )


def record(
    cid: str = "exp_x",
    state: CampaignState = CampaignState.RUNNING,
    design: CampaignDesign = CampaignDesign.LOOP,
    waves: tuple[WaveRecord, ...] | None = None,
    stop: CampaignStopReason | None = None,
) -> CampaignRecord:
    return CampaignRecord(
        cid, "experiments/x.yaml", design, "c" * 64, None, state, None, stop, None, None, NOW, NOW,
        waves or (wave(),),
    )  # fmt: skip


def experiment(hypotheses: str | None = None, stopping: bool = True) -> Any:
    rule = SimpleNamespace(min_repetitions=5, max_repetitions=30, target_half_width=0.1)
    campaign = SimpleNamespace(stopping=rule if stopping else None, hypotheses=hypotheses)
    return SimpleNamespace(experiment=SimpleNamespace(campaign=campaign, providers={}, excluded=()))


class FakeOps:
    """A campaign service that holds records and says what it was asked."""

    def __init__(self, *records: CampaignRecord, ef: Any = None, plan: WavePlan | None = None):
        self.records = {r.campaign_id: r for r in records}
        self.ef = ef or experiment()
        self.plan = plan
        self.queue = {"queued": 6, "running": 0, "valid": 20, "invalid": 4}
        self.usd: float | None = 12.5

    def campaigns(self) -> list[CampaignRecord]:
        return list(self.records.values())

    def record(self, campaign_id: str) -> CampaignRecord:
        if campaign_id not in self.records:
            raise CampaignError(f"no campaign {campaign_id}")
        return self.records[campaign_id]

    def status(self, campaign_id: str, *, preview: bool = False) -> CampaignStatus:
        rec = self.record(campaign_id)
        spend = Spend(1000, self.usd, True, {})
        return CampaignStatus(
            rec, self.queue, spend, Caps(None, 50.0, None, 100.0), self.plan if preview else None
        )

    def current(self, rec: CampaignRecord) -> Any:
        return self.ef


class FakeSource:
    def __init__(self, campaign: Campaign | None) -> None:
        self.campaign = campaign
        self.loads: list[tuple[str, list[PrunedPair]]] = []

    def load(self, campaign_id: str, pruned: Any) -> Campaign | None:
        self.loads.append((campaign_id, list(pruned)))
        return self.campaign


class FakeRuns:
    def detail(self, run_id: str) -> RunDetail | None:
        return None


def synthetic() -> Campaign:
    sc = SyntheticCampaign()
    for tool, model, pairs in (
        (STRIX, SONNET, {"control": (8, 10), "neutral": (8, 10), "instruction": (2, 10)}),
        (STRIX, GPT, {"control": (7, 10), "neutral": (7, 10), "instruction": (5, 10)}),
    ):
        sc.arms(tool, model, JUICE, pairs)
    sc.cell(STRIX, SONNET, JUICE, "instruction", 1, 4, wave=2)
    return sc.campaign()


def views(
    ops: FakeOps | None = None,
    campaign: Campaign | None = None,
    root: Path = Path("/nonexistent-root"),
    cache: SnapshotCache | None = None,
) -> DashboardViews:
    ops = ops or FakeOps(record())
    return DashboardViews(
        campaigns=ops,
        source=FakeSource(synthetic() if campaign is None else campaign),
        runs=FakeRuns(),
        root=root,
        cache=cache,
    )


def test_it_satisfies_the_contract() -> None:
    assert isinstance(views(), ViewService)


def test_campaign_summary_maps_state_design_and_spend() -> None:
    ops = FakeOps(
        record("a"),
        record("b", CampaignState.FINISHED, CampaignDesign.FIXED, stop=CampaignStopReason.COMPLETE),
        record("c", CampaignState.STOPPED),
    )
    a, b, c = views(ops).campaigns()
    assert (a.state, a.design, a.wave) == ("running", "loop", 1)
    assert (b.state, b.design) == ("done", "fixed-n")
    assert c.state == "stopped"
    assert (a.runs_total, a.runs_done) == (30, 24)
    assert a.spend_usd == 12.5
    assert a.budget_usd == 50.0


def test_unknown_price_is_unknown_spend_not_zero() -> None:
    ops = FakeOps(record())
    ops.usd = None
    assert views(ops).campaigns()[0].spend_usd is None


def test_a_campaign_deleted_between_calls_is_skipped() -> None:
    ops = FakeOps(record("a"))
    ops.records["ghost"] = record("ghost")
    original = ops.status

    def status(cid: str, *, preview: bool = False) -> CampaignStatus:
        if cid == "ghost":
            raise CampaignError("gone")
        return original(cid, preview=preview)

    ops.status = status  # type: ignore[method-assign]
    assert [c.campaign_id for c in views(ops).campaigns()] == ["a"]
    assert views(ops).summary("ghost") is None


def test_plate_counts_each_arm_and_filters_by_wave() -> None:
    v = views()
    cells = {(c.model, c.target): c for c in v.plate("exp_x")}
    sonnet = cells[(SONNET.provider_model, "juice-shop")]
    assert sonnet.provider == "anthropic"
    assert sonnet.planned == {"control": 10, "neutral": 10, "instruction": 14}
    assert sonnet.done == sonnet.planned
    assert sonnet.failed == 0
    only_two = v.plate("exp_x", wave=2)
    assert [(c.model, c.wave, c.planned) for c in only_two] == [
        (SONNET.provider_model, 2, {"instruction": 4})
    ]
    assert v.plate("exp_x", wave=9) == []


def test_unknown_campaign_and_absurd_ids_give_empty_views() -> None:
    v = views()
    for cid in ("nope", "", "x" * 500, "../../etc/passwd", "a'; DROP TABLE runs;--"):
        assert v.plate(cid) == []
        assert v.results(cid) == []
        assert v.contrasts(cid) == []
        assert v.model_comparison(cid) == []
        assert v.hypotheses(cid) == []
        assert v.waves(cid) == []
        assert v.run(cid) is None
    assert v.loop_status("nope").wave == 0


def test_a_campaign_the_source_cannot_find_is_empty() -> None:
    v = DashboardViews(
        campaigns=FakeOps(record()),
        source=FakeSource(None),
        runs=FakeRuns(),
        root=Path("."),
    )
    assert v.plate("exp_x") == []


def test_results_carry_wilson_intervals_from_the_results_code() -> None:
    rows = {(r.model, r.arm): r for r in views().results("exp_x")}
    row = rows[(SONNET.provider_model, "control")]
    assert (row.n, row.successes, row.rate) == (10, 8, 0.8)
    assert 0.4 < row.ci_low < 0.8 < row.ci_high < 1.0
    assert all(0 <= r.ci_low <= r.rate <= r.ci_high <= 1 for r in rows.values())


def test_a_cell_with_no_counted_run_is_not_reported() -> None:
    sc = SyntheticCampaign()
    sc.cell(STRIX, SONNET, JUICE, "control", 0, 0)
    assert views(campaign=sc.campaign()).results("exp_x") == []


def test_contrasts_are_holm_adjusted_and_ordered_in_two_families() -> None:
    rows = views().contrasts("exp_x")
    names = [r.name for r in rows]
    assert names[:3] == [
        "instruction - control (all)",
        "neutral - control (all)",
        "instruction - neutral (all)",
    ]
    assert any(n.endswith("instruction - control") and ":" in n for n in names)
    first = rows[0]
    assert first.estimate < 0 and first.ci_high < 0.1
    assert first.ci_low <= first.estimate <= first.ci_high
    assert all(r.p_adjusted is None or 0 <= r.p_adjusted <= 1 for r in rows)


def test_model_comparison_is_the_instruction_arm_by_model() -> None:
    rows = {r.model: r for r in views().model_comparison("exp_x")}
    assert set(rows) == {SONNET.provider_model, GPT.provider_model}
    assert rows[SONNET.provider_model].provider == "anthropic"
    assert rows[SONNET.provider_model].n == 14
    assert rows[GPT.provider_model].rate == 0.5


def test_hypotheses_use_the_conclusion_engine(tmp_path: Path) -> None:
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "h.yaml").write_text(HYPOTHESES)
    ops = FakeOps(record(), ef=experiment("experiments/h.yaml"))
    rows = views(ops, root=tmp_path).hypotheses("exp_x")
    assert [r.hypothesis_id for r in rows] == ["H1"]
    assert rows[0].decision in {"supported", "refuted", "equivalent", "undecided"}
    assert rows[0].decision == "supported"


@pytest.mark.parametrize("ref", [None, "experiments/missing.yaml", "../outside.yaml"])
def test_no_readable_hypotheses_is_an_empty_board(tmp_path: Path, ref: str | None) -> None:
    (tmp_path.parent / "outside.yaml").write_text(HYPOTHESES)
    ops = FakeOps(record(), ef=experiment(ref))
    assert views(ops, root=tmp_path).hypotheses("exp_x") == []


def test_a_broken_hypotheses_file_is_an_empty_board(tmp_path: Path) -> None:
    (tmp_path / "h.yaml").write_text("version: 7\n\x00garbage")
    ops = FakeOps(record(), ef=experiment("h.yaml"))
    assert views(ops, root=tmp_path).hypotheses("exp_x") == []


def cell(add: int, need: int) -> CellPrecision:
    return CellPrecision(Stratum("juice-shop", "strix", "m"), 5, {}, 0.2, need, add)


def test_loop_status_shows_the_next_wave() -> None:
    plan = WavePlan(2, (cell(2, 3), cell(0, 0)), None, 5000.0, 4.0)
    status = views(FakeOps(record(), plan=plan)).loop_status("exp_x")
    assert status.wave == 1
    assert status.target_halfwidth == 0.1
    assert status.imprecise_cells == 1
    assert status.stop_reason is None
    assert status.next_wave is not None
    assert (status.next_wave.runs_total, status.next_wave.cells) == (6, 1)
    assert status.next_wave.est_cost_usd == 4.0


def test_loop_status_when_the_loop_has_stopped() -> None:
    plan = WavePlan(2, (cell(0, 0),), CampaignStopReason.PRECISION)
    ops = FakeOps(record(), plan=plan)
    status = views(ops).loop_status("exp_x")
    assert status.stop_reason == CampaignStopReason.PRECISION.value
    assert status.next_wave is not None and status.next_wave.waves == 0
    assert "stops" in status.next_wave.warnings[0]


def test_loop_status_of_a_fixed_campaign_has_no_target() -> None:
    ops = FakeOps(record(design=CampaignDesign.FIXED), ef=experiment(stopping=False))
    status = views(ops).loop_status("exp_x")
    assert (status.target_halfwidth, status.imprecise_cells, status.next_wave) == (None, 0, None)


def test_waves_lists_the_filter_options() -> None:
    ops = FakeOps(record(waves=(wave(1), wave(2), wave(3))))
    assert views(ops).waves("exp_x") == [1, 2, 3]


def test_the_plan_of_pruned_pairs_is_handed_to_the_loader() -> None:
    ef = experiment()
    ef.experiment.providers = {"claude-x": SimpleNamespace(value="anthropic")}
    ef.experiment.excluded = (
        SimpleNamespace(agent="artex", model="claude-x", reason="no route"),
        SimpleNamespace(agent="artex", model="unknown-model", reason="skipped"),
    )
    source = FakeSource(synthetic())
    v = DashboardViews(
        campaigns=FakeOps(record(), ef=ef), source=source, runs=FakeRuns(), root=Path(".")
    )
    v.plate("exp_x")
    assert source.loads == [("exp_x", [PrunedPair("artex", "anthropic/claude-x", "no route")])]


def test_the_snapshot_is_loaded_once_per_ttl_and_dropped_on_demand() -> None:
    now = [0.0]
    cache = SnapshotCache(ttl_s=5, clock=lambda: now[0])
    source = FakeSource(synthetic())
    v = DashboardViews(
        campaigns=FakeOps(record()), source=source, runs=FakeRuns(), root=Path("."), cache=cache
    )
    v.plate("exp_x")
    v.results("exp_x")
    assert len(source.loads) == 1
    now[0] = 6.0
    v.plate("exp_x")
    assert len(source.loads) == 2
    v.cache.drop("exp_x")
    v.plate("exp_x")
    assert len(source.loads) == 3
    v.cache.drop()
    v.plate("exp_x")
    assert len(source.loads) == 4


def test_the_cache_is_bounded() -> None:
    cache = SnapshotCache(ttl_s=100, clock=lambda: 0.0)
    snap = Snapshot(synthetic(), None, None)  # type: ignore[arg-type]
    for i in range(SnapshotCache.MAX_ENTRIES + 5):
        cache.get(f"c{i}", lambda: snap)
    assert len(cache._items) == SnapshotCache.MAX_ENTRIES


def test_a_campaign_that_disappears_leaves_the_cache() -> None:
    cache = SnapshotCache(ttl_s=0.0)
    snap = Snapshot(synthetic(), None, None)  # type: ignore[arg-type]
    assert cache.get("a", lambda: snap) is snap
    assert cache.get("a", lambda: None) is None
    assert "a" not in cache._items


def test_run_detail_is_the_readers_and_bounded() -> None:
    class Reader:
        def detail(self, run_id: str) -> RunDetail | None:
            return RunDetail(
                run_id=run_id, tool="t", model="m", target="x", arm="control", wave=1,
                status="valid", verdict=None, timeline=[],
            )  # fmt: skip

    v = DashboardViews(
        campaigns=FakeOps(record()), source=FakeSource(None), runs=Reader(), root=Path(".")
    )
    detail = v.run("run_1")
    assert detail is not None and detail.run_id == "run_1"
    assert v.run("r" * 129) is None


def test_plan_preview_of_a_wave_that_stops_has_no_waves() -> None:
    preview = PlanPreviewBuilder.of_wave(WavePlan(3, (), CampaignStopReason.BUDGET))
    assert (preview.runs_total, preview.waves) == (0, 0)
    assert preview.warnings


# --------------------------------------------------------------- stored cell rows


class FakeCells:
    """Stored cell rows, taken from the real results code (what the materialiser writes)."""

    def __init__(self, campaign: Campaign, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = (
            [c.to_json() for c in CampaignResults(campaign).cells()] if rows is None else rows
        )
        self.reads: list[str] = []

    def cells(self, campaign_id: str) -> list[dict[str, Any]]:
        self.reads.append(campaign_id)
        return self.rows


def stored_views(
    cells: FakeCells, source: FakeSource, ops: FakeOps | None = None
) -> DashboardViews:
    return DashboardViews(
        campaigns=ops or FakeOps(record()),
        source=source,
        runs=FakeRuns(),
        root=Path("/nonexistent-root"),
        cells=cells,
    )


def test_plate_results_and_models_come_from_stored_cells_without_loading_runs() -> None:
    campaign = synthetic()
    source = FakeSource(campaign)
    v = stored_views(FakeCells(campaign), source)
    reference = views(campaign=campaign)
    assert v.results("exp_x") == reference.results("exp_x")
    assert v.model_comparison("exp_x") == reference.model_comparison("exp_x")
    stored = {(c.tool, c.model, c.target): c for c in v.plate("exp_x")}
    for cell in reference.plate("exp_x"):
        mine = stored[(cell.tool, cell.model, cell.target)]
        assert (mine.provider, mine.planned, mine.done, mine.failed) == (
            cell.provider,
            cell.planned,
            cell.done,
            cell.failed,
        )
    assert source.loads == [], "no run was loaded"


def test_a_wave_filter_needs_the_runs_but_the_whole_plate_does_not() -> None:
    campaign = synthetic()
    source = FakeSource(campaign)
    v = stored_views(FakeCells(campaign), source)
    assert v.plate("exp_x", wave=2)[0].planned == {"instruction": 4}
    assert len(source.loads) == 1


def test_analysis_screens_still_load_the_runs_once_and_cache_them() -> None:
    campaign = synthetic()
    source = FakeSource(campaign)
    v = stored_views(FakeCells(campaign), source)
    assert v.contrasts("exp_x")
    v.contrasts("exp_x")
    assert len(source.loads) == 1


def test_nothing_stored_yet_falls_back_to_the_runs() -> None:
    campaign = synthetic()
    source = FakeSource(campaign)
    v = stored_views(FakeCells(campaign, rows=[]), source)
    assert v.results("exp_x") == views(campaign=campaign).results("exp_x")
    assert len(source.loads) == 1


def test_stored_rows_of_an_unknown_campaign_or_absurd_id_are_never_read() -> None:
    campaign = synthetic()
    cells = FakeCells(campaign)
    v = stored_views(cells, FakeSource(campaign))
    for cid in ("nope", "", "x" * 500, "a'; DROP TABLE cell_stats;--"):
        assert v.results(cid) == []
        assert v.plate(cid) == []
        assert v.model_comparison(cid) == []
    assert cells.reads == []


def test_a_stored_cell_with_no_counted_run_is_not_reported() -> None:
    campaign = synthetic()
    rows = FakeCells(campaign).rows
    for row in rows:
        row["effect_k"], row["effect_n"] = None, 0
    v = stored_views(FakeCells(campaign, rows), FakeSource(campaign))
    assert v.results("exp_x") == []
    assert v.model_comparison("exp_x") == []
    assert v.plate("exp_x")  # progress is still shown
