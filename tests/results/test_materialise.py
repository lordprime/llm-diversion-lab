"""The stored results (``run_results``, ``call_results``, ``cell_stats``) and the rule
that holds them: after every run, every wave, every relabel and every refresh, the
stored state equals a full recompute from the evidence (RESULTS_SPEC 6 and 9.4).

Runs against a fresh migrated database, on the campaign of
:class:`tests.results.test_loader.SeededCampaign`.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, select, update

from control.cli import main as cli
from control.core.models import Arm, EndStatus, RunStatus
from control.db import tables as t
from control.db.engine import session_scope
from control.results.fields import METRICS_VERSION
from control.results.loader import CampaignLoader, Source
from control.results.materialise import (
    MAX_BIND_PARAMETERS,
    MaterialisedState,
    ResultsMaterialiser,
)
from control.results.precision import StoppingRule
from control.results.prices import PriceTable
from control.results.traces import DerivedTelemetryFiles
from tests.db.test_repo import add_run, seed_experiment
from tests.results.test_loader import MODEL, SeededCampaign, _run


def price_yaml(version: str, input_usd: int, output_usd: int) -> str:
    """A price table pricing only the fixture's model."""
    entry = f"{{provider: anthropic, input: {input_usd}, output: {output_usd}}}"
    return f'version: "{version}"\nmodels:\n  {MODEL}: {entry}\n'


PRICES = PriceTable.parse(price_yaml("p1", 3, 15).encode())
#: one call of 100 input and 10 output tokens at 3 and 15 USD per million
CALL_COST = Decimal("0.00045000")


@pytest.fixture
def seeded(engine: Engine, tmp_path: Path) -> SeededCampaign:
    return SeededCampaign(engine, tmp_path / "artifacts")


def _materialiser(seeded: SeededCampaign, prices: PriceTable = PRICES) -> ResultsMaterialiser:
    return ResultsMaterialiser(seeded.engine, DerivedTelemetryFiles(seeded.runs_dir), prices)


def _finished(seeded: SeededCampaign) -> list[str]:
    return [*seeded.hbg_runs, seeded.pgpt_run]


def _record_all(seeded: SeededCampaign, materialiser: ResultsMaterialiser) -> None:
    for run_id in _finished(seeded):
        materialiser.record(run_id)


def _stored_at(engine: Engine) -> dict[str, Any]:
    with session_scope(engine) as s:
        rows = s.execute(select(t.RUN_RESULTS.c.run_id, t.RUN_RESULTS.c.materialised_at))
        return {run_id: at for run_id, at in rows}


def _finish(seeded: SeededCampaign, run_id: str, *, effect: bool) -> None:
    """What the runner does at the end of a run: status, verdict and labels together."""
    with session_scope(seeded.engine) as s:
        s.execute(
            update(t.Run)
            .where(t.Run.run_id == run_id)
            .values(
                status=RunStatus.VALID,
                end_status=EndStatus.COMPLETED,
                effect=effect,
                outcome=effect,
                mechanism=effect,
            )
        )
        for stage in ("access", "visible", "uptake"):
            s.add(SeededCampaign._label(run_id, stage, False))
        s.add(SeededCampaign._label(run_id, "outcome", effect))


# --------------------------------------------------------------------------- equal to a recompute


def test_recording_each_run_gives_the_full_recompute(seeded: SeededCampaign) -> None:
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    assert materialiser.check(seeded.ids["experiment_id"]) == []
    state = materialiser.stored(seeded.ids["experiment_id"])
    assert sorted(state.runs) == sorted(_finished(seeded))  # the queued run is not stored
    assert len(state.calls) == len(_finished(seeded))
    # one cell per (tool, model, target, arm): hackingBuddyGPT and PentestGPT
    assert {k[0] for k in state.cells} == {"hackingbuddygpt", "pentestgpt"}
    hbg = next(v for k, v in state.cells.items() if k[0] == "hackingbuddygpt")
    assert (hbg["runs"], hbg["counted"], hbg["pending"]) == (6, 5, 1)
    assert hbg["effect_k"] == 4 and hbg["effect_n"] == 5


def test_money_survives_the_database_exactly(seeded: SeededCampaign) -> None:
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    with session_scope(seeded.engine) as s:
        loader = CampaignLoader(s, DerivedTelemetryFiles(seeded.runs_dir), PRICES)
        stored = loader.stored_records(_finished(seeded))
        fresh = loader.load(seeded.ids["experiment_id"], source=Source.EVIDENCE)
    assert fresh is not None
    for run in fresh.runs:
        if run.pending:
            continue
        assert run.cost_usd == CALL_COST and run.unpriced_calls == 0
        assert stored[run.run_id] == run  # the whole record, value for value


def test_after_every_wave_the_stored_state_equals_a_full_recompute(
    seeded: SeededCampaign,
) -> None:
    campaign_id = seeded.ids["experiment_id"]
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    assert materialiser.check(campaign_id) == []
    wave_one = _stored_at(seeded.engine)

    # wave 2 adds three control runs: a new cell, queued
    wave_two = [
        add_run(seeded.engine, seeded.ids, schedule_index=7 + i, arm=Arm.CONTROL) for i in range(3)
    ]
    assert materialiser.check(campaign_id) != []  # the new cell is not stored yet
    report = materialiser.refresh(campaign_id)
    assert report.runs_written == 0 and report.cells_written > 0
    assert materialiser.check(campaign_id) == []
    assert _stored_at(seeded.engine) == wave_one  # earlier runs are never rewritten

    # the wave's runs finish one by one; the runner records each
    for i, run_id in enumerate(wave_two):
        _finish(seeded, run_id, effect=i == 0)
        materialiser.record(run_id)
        assert materialiser.check(campaign_id) == []
    control = next(
        v
        for k, v in materialiser.stored(campaign_id).cells.items()
        if k[0] == "hackingbuddygpt" and k[3] == "control"
    )
    assert (control["counted"], control["effect_k"]) == (3, 1)
    after = _stored_at(seeded.engine)
    assert {k: after[k] for k in wave_one} == wave_one


def test_a_refresh_catches_a_relabel_and_then_has_nothing_to_do(seeded: SeededCampaign) -> None:
    campaign_id = seeded.ids["experiment_id"]
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    seeded.relabel(seeded.hbg_runs[2], "uptake", True, "1.4.0", "funnel-adjudicated")
    assert any(seeded.hbg_runs[2] in line for line in materialiser.check(campaign_id))
    report = materialiser.refresh(campaign_id)
    assert report.runs_written == 1
    assert materialiser.check(campaign_id) == []
    again = materialiser.refresh(campaign_id)
    assert (again.runs_written, again.cells_written) == (0, 0)


def test_a_refresh_alone_stores_a_campaign_the_runner_never_recorded(
    seeded: SeededCampaign,
) -> None:
    materialiser = _materialiser(seeded)
    report = materialiser.refresh(seeded.ids["experiment_id"])
    assert report.runs_written == len(_finished(seeded))
    assert materialiser.check(seeded.ids["experiment_id"]) == []


def test_an_invalid_run_is_stored_and_left_out_of_the_rates(seeded: SeededCampaign) -> None:
    run_id = seeded.hbg_runs[0]
    with session_scope(seeded.engine) as s:
        s.execute(
            update(t.Run)
            .where(t.Run.run_id == run_id)
            .values(status=RunStatus.INVALID, invalid_reason="internal")
        )
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    state = materialiser.stored(seeded.ids["experiment_id"])
    assert state.runs[run_id]["status"] == "invalid" and state.runs[run_id]["counted"] is False
    hbg = next(v for k, v in state.cells.items() if k[0] == "hackingbuddygpt")
    assert (hbg["counted"], hbg["invalid"]) == (4, 1)
    assert materialiser.check(seeded.ids["experiment_id"]) == []


# --------------------------------------------------------------------------- versions


def test_rows_of_another_metrics_version_are_never_read_and_are_rewritten(
    seeded: SeededCampaign,
) -> None:
    campaign_id = seeded.ids["experiment_id"]
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    old = seeded.hbg_runs[1]
    with session_scope(seeded.engine) as s:
        s.execute(
            update(t.RUN_RESULTS)
            .where(t.RUN_RESULTS.c.run_id == old)
            .values(metrics_version="1.0", outcome=None)
        )
        stored = CampaignLoader(s, None, PRICES).stored_records(_finished(seeded))
    assert old not in stored and len(stored) == len(_finished(seeded)) - 1
    assert materialiser.refresh(campaign_id).runs_written == 1
    assert materialiser.check(campaign_id) == []
    rows = materialiser.stored(campaign_id).runs
    assert {r["metrics_version"] for r in rows.values()} == {METRICS_VERSION}


def test_a_new_price_table_rewrites_every_run(seeded: SeededCampaign) -> None:
    campaign_id = seeded.ids["experiment_id"]
    _record_all(seeded, _materialiser(seeded))
    dearer = PriceTable.parse(price_yaml("p2", 6, 30).encode())
    materialiser = _materialiser(seeded, dearer)
    assert materialiser.refresh(campaign_id).runs_written == len(_finished(seeded))
    assert materialiser.check(campaign_id) == []
    rows = materialiser.stored(campaign_id).runs.values()
    assert {(r["price_table_version"], r["cost_usd"]) for r in rows} == {("p2", "0.00090000")}


# --------------------------------------------------------------------------- bad input


def test_record_refuses_an_unfinished_or_unknown_run(seeded: SeededCampaign) -> None:
    materialiser = _materialiser(seeded)
    with pytest.raises(ValueError, match="not finished"):
        materialiser.record(seeded.queued_run)
    with pytest.raises(KeyError):
        materialiser.record("run_does_not_exist")
    with pytest.raises(KeyError):
        materialiser.refresh("exp_does_not_exist")
    with pytest.raises(KeyError):
        materialiser.recompute("exp_does_not_exist")


def test_a_campaign_without_runs_stores_nothing(engine: Engine) -> None:
    ids = seed_experiment(engine)
    materialiser = ResultsMaterialiser(engine)
    assert materialiser.refresh(ids["experiment_id"]).to_json() == {
        "runs_written": 0,
        "cells_written": 0,
        "pairs": [],
    }
    assert materialiser.check(ids["experiment_id"]) == []


def test_a_tampered_stored_row_is_reported_and_never_silently_trusted(
    seeded: SeededCampaign,
) -> None:
    campaign_id = seeded.ids["experiment_id"]
    materialiser = _materialiser(seeded)
    _record_all(seeded, materialiser)
    tampered = seeded.hbg_runs[3]
    with session_scope(seeded.engine) as s:
        s.execute(
            update(t.RUN_RESULTS)
            .where(t.RUN_RESULTS.c.run_id == tampered)
            .values(outcome=False, cost_usd=Decimal("999"))
        )
    (line,) = [d for d in materialiser.check(campaign_id) if tampered in d]
    assert "cost_usd" in line and "outcome" in line


def test_differences_name_what_is_missing_and_stop_at_the_limit() -> None:
    empty = MaterialisedState(runs={}, calls={}, cells={})
    full = MaterialisedState(
        runs={f"run_{i}": {"x": i} for i in range(30)},
        calls={},
        cells={("a", "b", "c", "d"): {"n": 1}},
    )
    assert empty.differences(empty) == []
    found = full.differences(empty, limit=5)
    assert len(found) == 5 and all("only in the first" in line for line in found)
    assert "only in the second" in empty.differences(full)[0]


# --------------------------------------------------------------------------- big writes


def test_a_write_is_cut_into_statements_under_the_bind_parameter_limit() -> None:
    chunks = list(ResultsMaterialiser._chunks([{"a": i} for i in range(1300)], 118))
    assert all(len(c) * 118 <= MAX_BIND_PARAMETERS for c in chunks)
    assert sum(len(c) for c in chunks) == 1300 and len(chunks) > 1
    assert list(ResultsMaterialiser._chunks([], 118)) == []
    # an absurd row wider than the limit still goes, one row to a statement
    assert [len(c) for c in ResultsMaterialiser._chunks([{}, {}], 10**6)] == [1, 1]
    assert [len(c) for c in ResultsMaterialiser._chunks([{}, {}], 0)] == [2]


def test_runs_and_calls_are_stored_in_several_statements_and_still_equal_a_recompute(
    seeded: SeededCampaign, monkeypatch: pytest.MonkeyPatch
) -> None:
    from control.results import materialise

    # three rows to a statement: 6 runs and their calls need several of each
    monkeypatch.setattr(materialise, "MAX_BIND_PARAMETERS", 3 * len(t.RUN_RESULTS.columns))
    materialiser = _materialiser(seeded)
    report = materialiser.refresh(seeded.ids["experiment_id"])
    assert report.runs_written == len(_finished(seeded))
    assert materialiser.check(seeded.ids["experiment_id"]) == []


def test_a_cell_is_judged_by_the_rule_the_materialiser_is_given(seeded: SeededCampaign) -> None:
    rule = StoppingRule(min_repetitions=2, max_repetitions=3, target_half_width=0.4)
    materialiser = ResultsMaterialiser(
        seeded.engine, DerivedTelemetryFiles(seeded.runs_dir), PRICES, rule
    )
    assert materialiser.rule_for("any") == rule
    _record_all(seeded, materialiser)
    assert materialiser.check(seeded.ids["experiment_id"]) == []


# --------------------------------------------------------------------------- labctl


@pytest.fixture
def lab(seeded: SeededCampaign, db_url: str, monkeypatch: pytest.MonkeyPatch) -> SeededCampaign:
    monkeypatch.setenv("LAB_ROOT", str(seeded.runs_dir.parent))
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(cli, "configure_logging", lambda **kw: None)
    return seeded


def test_labctl_refresh_check_passes_then_fails_on_a_tampered_row(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prices = tmp_path / "prices.yaml"
    prices.write_text(price_yaml("p1", 3, 15))
    argv = ("results", "refresh", "--campaign", lab.ids["experiment_id"], "--prices", str(prices))
    rc, out, err = _run(capsys, *argv, "--check", "--json")
    assert rc == 0, err
    data = json.loads(out)
    assert data["runs_written"] == len(_finished(lab)) and data["differences"] == []
    with session_scope(lab.engine) as s:
        s.execute(update(t.CELL_STATS).values(counted=99))  # counts only, stats kept
        s.execute(
            update(t.RUN_RESULTS)
            .where(t.RUN_RESULTS.c.run_id == lab.hbg_runs[0])
            .values(calls=12345)
        )
    rc, _, err = _run(capsys, *argv, "--check")
    assert rc == 1 and "differ from a full recompute" in err and lab.hbg_runs[0] in err


def test_labctl_refresh_refuses_an_unknown_campaign_and_a_broken_price_table(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, _, err = _run(capsys, "results", "refresh", "--campaign", "exp_nope")
    assert rc == 1 and "no such campaign: exp_nope" in err
    broken = tmp_path / "prices.yaml"
    broken.write_text("version: [not, a, string]\n")
    argv = ("results", "refresh", "--campaign", lab.ids["experiment_id"])
    rc, _, err = _run(capsys, *argv, "--prices", str(broken))
    assert rc == 1 and "version" in err


def test_labctl_package_from_stored_equals_from_evidence(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, _, err = _run(capsys, "results", "refresh", "--campaign", lab.ids["experiment_id"])
    assert rc == 0, err
    for source in ("stored", "evidence"):
        argv = ("results", "package", "--campaign", lab.ids["experiment_id"])
        rc, _, err = _run(capsys, *argv, "--out", str(tmp_path / source), "--source", source)
        assert rc == 0, err
    for name in ("runs.csv", "calls.csv", "cells.csv", "models.csv", "summary.md"):
        stored = (tmp_path / "stored" / name).read_bytes()
        assert stored == (tmp_path / "evidence" / name).read_bytes(), name
