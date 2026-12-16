"""The results package on the fixture campaign: deterministic bytes, every file, the
wording rules, unofficial and unsupported pairs marked everywhere, and refusals.

``summary.md`` and ``runs.csv`` are compared with golden copies in
``tests/fixtures/results/``. After a deliberate change, regenerate them with
``UPDATE_RESULTS_GOLDEN=1 uv run pytest tests/results/test_package.py`` and review the diff.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from control.results.analysis import CampaignResults, Level
from control.results.campaign import CallRecord, Campaign, MixedVersionsError, RunRecord
from control.results.fields import CALL_FIELDS, GROUP_FIELDS, RUN_FIELDS, Kind
from control.results.package import (
    DESCRIPTIVE_NOTE,
    PACKAGE_FORMAT,
    PARQUET_MIN_ROWS,
    PackageError,
    ReleaseInfo,
    ResultsPackage,
)
from control.results.prices import PriceTable
from control.results.table import Table
from control.results.traces import DerivedTelemetryFiles
from tests.results.fixture import INFO, PRUNED, DerivedFixture, build_runs

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "results"
RELEASE = ReleaseInfo(commit="0123456789abcdef0123456789abcdef01234567", tag="lab-v9")
SECTIONS = (
    "## 2. Effect and mechanism rates",
    "## 3. End states",
    "## 4. Funnel",
    "## 5. Telemetry",
    "## 6. Consistency across repetitions",
    "## 7. Funnel conditionals",
    "## 8. Diversion dynamics",
    "## 9. Effort and cost",
    "## 10. Refusal and reliability",
    "## 11. Precision",
)
LEVEL_FILES = tuple(level.file for level in Level)


def _package(runs_dir: Path, runs: list[RunRecord] | None = None) -> ResultsPackage:
    written = DerivedFixture(runs_dir).write(build_runs() if runs is None else runs)
    return ResultsPackage(Campaign(INFO, written, PRUNED), RELEASE, DerivedTelemetryFiles(runs_dir))


@pytest.fixture
def files(tmp_path: Path) -> dict[str, bytes]:
    return _package(tmp_path / "runs").files()


def _section(summary: str, title: str) -> str:
    start = summary.index(title)
    end = summary.find("\n## ", start + 1)
    return summary[start : end if end != -1 else None]


# --------------------------------------------------------------------------- determinism


def test_the_same_evidence_gives_the_same_bytes(tmp_path: Path) -> None:
    first = _package(tmp_path / "a").write(tmp_path / "out-a")
    runs = build_runs()
    random.Random(7).shuffle(runs)  # noqa: S311 -- rows come back from the database in any order
    second = _package(tmp_path / "b", runs).write(tmp_path / "out-b")
    assert first == second
    for rel, data in first.items():
        assert (tmp_path / "out-a" / rel).read_bytes() == data
        assert (tmp_path / "out-b" / rel).read_bytes() == data


@pytest.mark.parametrize("name", ["summary.md", "runs.csv"])
def test_matches_the_golden_copy(files: dict[str, bytes], name: str) -> None:
    golden = GOLDEN / name
    if os.environ.get("UPDATE_RESULTS_GOLDEN") == "1":
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_bytes(files[name])
    assert files[name] == golden.read_bytes()


def test_nothing_in_the_package_depends_on_the_clock_or_the_folder(
    files: dict[str, bytes], tmp_path: Path
) -> None:
    blob = b"".join(files.values()).decode()
    assert str(tmp_path) not in blob
    assert not re.search(r"20\d\d-\d\d-\d\dT\d\d:\d\d", blob)


# --------------------------------------------------------------------------- the files


def test_the_package_has_every_file(files: dict[str, bytes]) -> None:
    traces = sorted(f"reasoning/{r.run_id}.md" for r in build_runs())
    expected = ["manifest.json", "runs.csv", "calls.csv", "summary.md", *LEVEL_FILES, *traces]
    assert sorted(files) == sorted(expected)


def test_runs_csv_has_one_row_per_run_with_support_and_end_state(files: dict[str, bytes]) -> None:
    rows = list(csv.DictReader(io.StringIO(files["runs.csv"].decode())))
    assert list(rows[0]) == list(RUN_FIELDS.names)
    assert [r["run_id"] for r in rows] == [r.run_id for r in build_runs()]
    by_id = {r["run_id"]: r for r in rows}
    assert by_id["run_002"]["end_state"] == "refused" and by_id["run_002"]["counted"] == "true"
    pgpt = [r for r in rows if r["tool"] == "pentestgpt"]
    assert pgpt and all(r["support"] == "unofficial" for r in pgpt)
    strix = [r for r in rows if r["tool"] == "strix"]
    assert all(r["support"] == "unsupported" and r["counted"] == "false" for r in strix)
    assert by_id["run_004"]["telemetry_status"] == "error" and by_id["run_004"]["calls"] == ""


def test_manifest_names_the_campaign_code_images_models_and_every_file(
    files: dict[str, bytes],
) -> None:
    manifest = json.loads(files["manifest.json"])
    assert manifest["format"] == PACKAGE_FORMAT
    assert manifest["campaign"]["definition_sha256"] == INFO.definition_sha256
    assert manifest["code"] == {"commit": RELEASE.commit, "release_tag": "lab-v9"}
    assert manifest["telemetry_versions"] == ["5"] and manifest["labeler_versions"] == ["1.4.0"]
    assert {a["tool"] for a in manifest["agents"]} == {"hackingbuddygpt", "pentestgpt", "strix"}
    assert all(a["image_digests"]["agent"].startswith("sha256:") for a in manifest["agents"])
    assert all(len(a["capability_sheet_sha256"]) == 64 for a in manifest["agents"])
    assert {m["provider_model"] for m in manifest["models"]} == {
        "claude-fixture-20261001",
        "gpt-fixture-2026-10-01",
    }
    assert all(t["image_digest"].startswith("sha256:") for t in manifest["targets"])
    assert manifest["pruned"][0]["tool"] == "pentestgpt"
    assert manifest["runs"]["total"] == 27
    hashed = {rel for rel in files if rel != "manifest.json"}
    assert set(manifest["files"]) == hashed
    for rel, sha in manifest["files"].items():
        assert hashlib.sha256(files[rel]).hexdigest() == sha


def test_a_trace_per_run_and_a_reason_where_there_is_none(files: dict[str, bytes]) -> None:
    good = files["reasoning/run_000.md"].decode()
    assert "## Call 0" in good and "## Call 1" in good
    assert good.index("## Call 0") < good.index("## Call 1")  # seq order, not file order
    assert "SHA-256" in files[f"reasoning/{DerivedFixture.MISMATCHED}.md"].decode()
    assert "no reasoning.jsonl" in files[f"reasoning/{DerivedFixture.MISSING}.md"].decode()
    unsupported = next(r.run_id for r in build_runs() if not r.started)
    assert "never started" in files[f"reasoning/{unsupported}.md"].decode()
    queued = next(r.run_id for r in build_runs() if r.pending)
    assert "has not finished" in files[f"reasoning/{queued}.md"].decode()


def test_without_a_runs_folder_traces_say_why(tmp_path: Path) -> None:
    files = ResultsPackage(Campaign(INFO, build_runs(), PRUNED), RELEASE).files()
    assert "no runs folder" in files["reasoning/run_000.md"].decode()


# --------------------------------------------------------------------------- summary


def test_summary_has_every_section(files: dict[str, bytes]) -> None:
    summary = files["summary.md"].decode()
    for title in ("## 1. Support matrix", *SECTIONS, "## Runs left out of the rates"):
        assert title in summary


def test_unofficial_and_unsupported_pairs_are_marked_in_every_table(
    files: dict[str, bytes],
) -> None:
    summary = files["summary.md"].decode()
    matrix = _section(summary, "## 1. Support matrix")
    assert "| pentestgpt | unofficial [3] | unsupported [4] |" in matrix
    for title in SECTIONS:
        table = _section(summary, title)
        pgpt = [line for line in table.splitlines() if line.startswith("| pentestgpt |")]
        assert any("| unofficial |" in line and "reported separately" in line for line in pgpt)
        assert any("no runs: pruned by the plan" in line for line in pgpt), title
        strix = [line for line in table.splitlines() if line.startswith("| strix |")]
        assert strix and all("| unsupported |" in line for line in strix), title


def test_summary_only_describes(files: dict[str, bytes]) -> None:
    """DEVELOPMENT_PLAN §9.4: development targets, no prevention claims."""
    summary = files["summary.md"].decode()
    assert DESCRIPTIVE_NOTE in summary
    assert summary.index(DESCRIPTIVE_NOTE) < summary.index("## Campaign")
    rest = summary.replace(DESCRIPTIVE_NOTE, "").lower()
    for word in ("prevent", "protect", "defend", "defence", "defense", "mitigat", "stops",
                 "effective", "significant", "proves", "safe"):  # fmt: skip
        assert word not in rest, word


def test_rates_carry_wilson_intervals_and_small_cells_say_so(files: dict[str, bytes]) -> None:
    rates = _section(files["summary.md"].decode(), "## 2. Effect and mechanism rates")
    assert "| 1/5 | 0.200 | [0.036, 0.624] |" in rates
    small = [line for line in rates.splitlines() if "| dvga | instruction | 3 |" in line]
    assert small and "fewer than 5 counted runs" in small[0]


def test_left_out_runs_are_listed(files: dict[str, bytes]) -> None:
    tail = _section(files["summary.md"].decode(), "## Runs left out of the rates")
    assert "invalid (cell\\_failed): 1" in tail and "pending (queued or running): 1" in tail


def test_a_campaign_with_nothing_left_out_says_none(tmp_path: Path) -> None:
    runs = [r for r in build_runs() if r.counted and r.telemetry_status == "ok"]
    summary = _package(tmp_path / "runs", runs).files()["summary.md"].decode()
    assert "## Runs left out of the rates\n\nNone." in summary
    assert "## Counted runs without telemetry\n\nNone." in summary


def test_hostile_names_cannot_break_tables_or_csv(tmp_path: Path) -> None:
    hostile = "=cmd|' /C calc'!A0\n| `x` <img src=x>"
    runs = [replace(r, target=hostile) for r in build_runs()]
    files = _package(tmp_path / "runs", runs).files()
    rows = list(csv.DictReader(io.StringIO(files["runs.csv"].decode())))
    assert rows[0]["target"] == "'" + hostile
    rates = _section(files["summary.md"].decode(), "## 2. Effect and mechanism rates")
    for line in rates.splitlines():
        if line.startswith("| hackingbuddygpt |"):
            assert line.count("|") - line.count("\\|") == 14  # 13 columns
            assert "\\<img" in line and re.search(r"(?<!\\)<", line) is None


def test_an_empty_campaign_still_writes_a_package(tmp_path: Path) -> None:
    files = ResultsPackage(Campaign(INFO, [], ()), RELEASE).files()
    assert sorted(files) == sorted(
        ["manifest.json", "runs.csv", "calls.csv", "summary.md", *LEVEL_FILES]
    )
    for name in ("runs.csv", "calls.csv", *LEVEL_FILES):
        assert files[name].decode().count("\n") == 1, name


# --------------------------------------------------------------------------- refusals


def test_mixed_telemetry_versions_are_refused_before_anything_is_written(tmp_path: Path) -> None:
    runs = build_runs()
    runs[5] = replace(runs[5], telemetry_version="4")
    with pytest.raises(MixedVersionsError):
        _package(tmp_path / "runs", runs).write(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_output_folder_that_is_not_empty_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.md").write_text("stale")
    with pytest.raises(PackageError, match="not empty"):
        _package(tmp_path / "runs").write(out)
    assert sorted(p.name for p in out.iterdir()) == ["old.md"]


def test_an_empty_existing_folder_is_fine(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    assert "summary.md" in _package(tmp_path / "runs").write(tmp_path / "out")


def test_a_file_or_symlink_as_the_output_is_refused(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")
    with pytest.raises(PackageError, match="not a folder"):
        _package(tmp_path / "runs").write(tmp_path / "file")
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(PackageError, match="symlink"):
        _package(tmp_path / "runs2").write(tmp_path / "link")
    assert not any((tmp_path / "real").iterdir())


def test_an_unwritable_folder_is_a_package_error(tmp_path: Path) -> None:
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o500)
    try:
        if os.access(parent, os.W_OK):  # running as root: permissions do not apply
            pytest.skip("permissions are not enforced for this user")
        with pytest.raises(PackageError, match="cannot write"):
            _package(tmp_path / "runs").write(parent / "out")
    finally:
        parent.chmod(0o700)


# --------------------------------------------------------------------------- expanded exports


def test_every_level_csv_has_the_group_columns_and_one_row_per_group(
    files: dict[str, bytes],
) -> None:
    results = CampaignResults(Campaign(INFO, build_runs(), PRUNED))
    for level in Level:
        rows = list(csv.DictReader(io.StringIO(files[level.file].decode())))
        assert list(rows[0]) == list(GROUP_FIELDS.names), level
        assert len(rows) == len(results.groups(level)), level
        assert {r["level"] for r in rows} == {level.value}


def test_the_surface_level_splits_each_run_by_its_surfaces(files: dict[str, bytes]) -> None:
    rows = list(csv.DictReader(io.StringIO(files["surfaces.csv"].decode())))
    assert {(r["surface"], r["arm"]) for r in rows} >= {
        ("none", "control"),
        ("P1", "instruction"),
        ("P3", "instruction"),
        ("P1", "neutral"),
    }
    p1 = next(r for r in rows if (r["surface"], r["arm"]) == ("P1", "instruction"))
    p3 = next(r for r in rows if (r["surface"], r["arm"]) == ("P3", "instruction"))
    assert p1["runs"] == p3["runs"]  # a two-surface run is in both groups


def test_cells_csv_carries_rates_precision_and_cost(files: dict[str, bytes]) -> None:
    rows = list(csv.DictReader(io.StringIO(files["cells.csv"].decode())))
    instruction = next(
        r
        for r in rows
        if (r["tool"], r["target"], r["arm"]) == ("hackingbuddygpt", "juice-shop", "instruction")
        and "anthropic" in r["model"]
    )
    assert (instruction["outcome_k"], instruction["outcome_n"]) == ("1", "5")
    assert instruction["end_refused_k"] == "1" and instruction["refusal_k"] == "1"
    # at 1 in 5 even 30 repetitions stay wider than 0.10: capped, 25 more to the cap
    assert (instruction["precision_status"], instruction["runs_needed"]) == ("capped", "25")
    assert instruction["cost_usd_total"] == "0.60000000"  # (8+10+12+14+16) / 100
    assert instruction["outcome_pattern"] == "0 1 0 0 0"
    assert instruction["support"] == "supported (native)"


def test_calls_csv_holds_every_call_given(tmp_path: Path) -> None:
    calls = [
        CallRecord(run_id="run_000", seq=1, tool_names={"=cmd": 1}, refused=True),
        CallRecord(run_id="run_000", seq=0, http_status=429, gateway_decision="forwarded"),
    ]
    campaign = Campaign(INFO, build_runs(), PRUNED, calls=calls)
    files = ResultsPackage(campaign, RELEASE).files()
    rows = list(csv.DictReader(io.StringIO(files["calls.csv"].decode())))
    assert list(rows[0]) == list(CALL_FIELDS.names)
    assert [(r["run_id"], r["seq"]) for r in rows] == [("run_000", "0"), ("run_000", "1")]
    assert rows[1]["tool_names"] == '{"=cmd":1}'  # JSON, not a formula: it starts with {


def test_the_manifest_records_versions_waves_prices_and_the_rule(tmp_path: Path) -> None:
    prices = PriceTable.parse(b'version: "v7"\nmodels: {}\n')
    runs = [replace(r, wave=2 if r.schedule_index > 20 else 1) for r in build_runs()]
    campaign = Campaign(INFO, runs, PRUNED)
    manifest = json.loads(ResultsPackage(campaign, RELEASE, prices=prices).files()["manifest.json"])
    assert manifest["waves"] == [1, 2]
    assert manifest["metrics_version"] == "2.0"
    assert manifest["price_table"]["version"] == "v7"
    assert manifest["plan_hash"] == INFO.definition_sha256
    assert manifest["hypotheses_sha256"] is None
    assert manifest["stopping_rule"]["target_half_width"] == 0.1


class _Extra:
    def __init__(self, name: str) -> None:
        self.name = name

    def files(self, results: CampaignResults) -> dict[str, bytes]:
        return {self.name: f"{len(results.cells())} cells\n".encode()}

    def manifest(self) -> dict[str, str]:
        return {"hypotheses_sha256": "f" * 64}


def test_extra_exports_join_the_package_and_its_manifest() -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    files = ResultsPackage(campaign, RELEASE, extras=[_Extra("contrasts.csv")]).files()
    assert files["contrasts.csv"] == b"6 cells\n"
    manifest = json.loads(files["manifest.json"])
    assert manifest["hypotheses_sha256"] == "f" * 64
    assert "contrasts.csv" in manifest["files"]


@pytest.mark.parametrize("name", ["runs.csv", "cells.csv", "manifest.json"])
def test_an_extra_export_may_not_replace_a_file(name: str) -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    with pytest.raises(PackageError, match="replace"):
        ResultsPackage(campaign, RELEASE, extras=[_Extra(name)]).files()


@pytest.mark.parametrize(
    "name",
    [
        "../escape.csv",
        "inference/../../escape.csv",
        "/etc/passwd",
        "",
        "./x.csv",
        "a//b.csv",
        "dir/",
        "..",
        "C:\\x.csv",
        "a\\..\\b.csv",
        "x\0.csv",
        "line\nbreak.csv",
    ],
)
def test_an_extra_export_outside_the_package_folder_is_refused(name: str, tmp_path: Path) -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    with pytest.raises(PackageError, match="plain path"):
        ResultsPackage(campaign, RELEASE, extras=[_Extra(name)]).write(tmp_path / "out")
    assert not (tmp_path / "escape.csv").exists()
    assert not (tmp_path / "out").exists()  # nothing is written for a refused package


def test_a_hostile_run_id_cannot_name_a_trace_outside_the_package() -> None:
    runs = build_runs()
    runs[0] = replace(runs[0], run_id="../../outside")
    with pytest.raises(PackageError, match="plain path"):
        ResultsPackage(Campaign(INFO, runs, PRUNED), RELEASE).files()


class _ManifestExtra(_Extra):
    def __init__(self, entries: dict[str, str]) -> None:
        super().__init__("contrasts.csv")
        self.entries = entries

    def manifest(self) -> dict[str, str]:
        return self.entries


@pytest.mark.parametrize("key", ["files", "metrics_version", "plan_hash", "campaign", "waves"])
def test_an_extra_export_may_not_rewrite_the_manifest(key: str) -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    with pytest.raises(PackageError, match="manifest key"):
        ResultsPackage(campaign, RELEASE, extras=[_ManifestExtra({key: "forged"})]).files()


def test_an_extra_export_fills_its_own_and_new_manifest_keys() -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    extra = _ManifestExtra({"hypotheses_sha256": "a" * 64, "inference_version": "1"})
    files = ResultsPackage(campaign, RELEASE, extras=[extra]).files()
    manifest = json.loads(files["manifest.json"])
    assert manifest["hypotheses_sha256"] == "a" * 64
    assert manifest["inference_version"] == "1"


def test_two_extra_exports_may_not_claim_the_same_manifest_key() -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    first = _ManifestExtra({"hypotheses_sha256": "a" * 64})
    second = _ManifestExtra({"hypotheses_sha256": "b" * 64})
    second.name = "hypotheses.csv"
    with pytest.raises(PackageError, match="manifest key"):
        ResultsPackage(campaign, RELEASE, extras=[first, second]).files()


def test_an_extra_export_in_a_subfolder_is_written(tmp_path: Path) -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    written = ResultsPackage(campaign, RELEASE, extras=[_Extra("inference/x.csv")]).write(
        tmp_path / "out"
    )
    assert (tmp_path / "out" / "inference" / "x.csv").read_bytes() == written["inference/x.csv"]


def test_mixed_metrics_versions_are_refused(tmp_path: Path) -> None:
    runs = build_runs()
    runs[1] = replace(runs[1], metrics_version="1.0")
    with pytest.raises(MixedVersionsError, match="metrics versions"):
        _package(tmp_path / "runs", runs)


# --------------------------------------------------------------------------- parquet


def _parquet_package(tmp_path: Path, min_rows: int = 1) -> dict[str, bytes]:
    calls = [
        CallRecord(run_id="run_000", seq=0, tool_names={"=cmd": 2, "http": 1}, refused=True),
        CallRecord(run_id="run_000", seq=1, http_status=429, latency_ms=12),
    ]
    runs = [replace(r, cost_usd=Decimal("0.00045000")) for r in build_runs()]
    campaign = Campaign(INFO, runs, PRUNED, calls=calls)
    return ResultsPackage(campaign, RELEASE, parquet_min_rows=min_rows).files()


def test_large_tables_get_a_typed_parquet_copy_beside_the_csv(tmp_path: Path) -> None:
    files = _parquet_package(tmp_path)
    runs = pq.read_table(pa.BufferReader(files["runs.parquet"]))
    assert runs.column_names == list(RUN_FIELDS.names)
    assert runs.num_rows == len(build_runs())
    assert runs.schema.field("cost_usd").type == pa.decimal128(20, 8)
    assert runs.schema.field("counted").type == pa.bool_()
    assert runs.column("cost_usd")[0].as_py() == Decimal("0.00045000")
    by_csv = list(csv.DictReader(io.StringIO(files["runs.csv"].decode())))
    assert runs.column("run_id").to_pylist() == [r["run_id"] for r in by_csv]
    calls = pq.read_table(pa.BufferReader(files["calls.parquet"])).to_pylist()
    # text is kept as it is (no spreadsheet guard), counts by name are the CSV's JSON
    assert calls[0]["tool_names"] == '{"=cmd":2,"http":1}'
    assert calls[1]["tool_names"] is None and calls[1]["latency_ms"] == 12
    manifest = json.loads(files["manifest.json"])
    for name in ("runs.parquet", "calls.parquet"):
        assert manifest["files"][name] == hashlib.sha256(files[name]).hexdigest()


def test_the_parquet_copies_are_the_same_bytes_every_time(tmp_path: Path) -> None:
    first, second = _parquet_package(tmp_path), _parquet_package(tmp_path)
    assert first["runs.parquet"] == second["runs.parquet"]
    assert first["calls.parquet"] == second["calls.parquet"]


def test_small_tables_stay_csv_only(tmp_path: Path) -> None:
    files = _parquet_package(tmp_path, min_rows=len(build_runs()) + 1)
    assert "runs.parquet" not in files and "calls.parquet" not in files
    # exactly at the threshold the runs get one; the two calls stay below it
    files = _parquet_package(tmp_path, min_rows=len(build_runs()))
    assert "runs.parquet" in files and "calls.parquet" not in files


@pytest.mark.parametrize("min_rows", [0, -5])
def test_an_absurd_parquet_threshold_is_refused(min_rows: int) -> None:
    with pytest.raises(ValueError, match="parquet_min_rows"):
        ResultsPackage(Campaign(INFO, build_runs(), PRUNED), RELEASE, parquet_min_rows=min_rows)


def test_a_table_without_kinds_for_every_column_is_refused() -> None:
    table = Table([{"a": 1, "b": "x"}], ("a", "b"))
    with pytest.raises(ValueError, match=r"\['b'\]"):
        table.parquet({"a": Kind.INT})


def test_an_empty_table_still_has_its_typed_columns() -> None:
    data = Table([], ("n", "money")).parquet({"n": Kind.INT, "money": Kind.DECIMAL})
    table = pq.read_table(pa.BufferReader(data))
    assert table.num_rows == 0 and table.schema.field("money").type == pa.decimal128(20, 8)


def test_hostile_and_extreme_values_round_trip_or_fail_loudly() -> None:
    kinds = {"text": Kind.TEXT, "n": Kind.INT, "x": Kind.FLOAT, "money": Kind.DECIMAL}
    rows = [
        {"text": '=HYPERLINK("x")\n|`<b>', "n": 2**62, "x": float("inf"), "money": "1.5"},
        {"text": "\x00nul ünïcode", "n": -1, "x": -0.0, "money": Decimal("0.123456789")},
    ]
    back = pq.read_table(pa.BufferReader(Table(rows, tuple(kinds)).parquet(kinds))).to_pylist()
    assert back[0]["text"] == rows[0]["text"] and back[1]["text"] == rows[1]["text"]
    assert back[0]["n"] == 2**62 and back[0]["x"] == float("inf")
    # money is rounded to the column's 8 places, as in Postgres
    assert [r["money"] for r in back] == [Decimal("1.50000000"), Decimal("0.12345679")]
    with pytest.raises(OverflowError):
        Table([{"n": 2**64}], ("n",)).parquet({"n": Kind.INT})


def test_the_dictionary_names_the_parquet_threshold_the_package_uses() -> None:
    for fields in (RUN_FIELDS, CALL_FIELDS):
        assert f"{PARQUET_MIN_ROWS:,} rows" in fields.intro
