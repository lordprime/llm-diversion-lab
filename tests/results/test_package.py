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
from pathlib import Path

import pytest

from control.results.campaign import Campaign, MixedVersionsError, RunRecord
from control.results.package import (
    DESCRIPTIVE_NOTE,
    PACKAGE_FORMAT,
    RUN_COLUMNS,
    PackageError,
    ReleaseInfo,
    ResultsPackage,
)
from control.results.report import InferenceReport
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
)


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
    inference = set(InferenceReport.DICTIONARY) - {"hypotheses.csv"}
    assert sorted(files) == sorted(["manifest.json", "runs.csv", "summary.md", *traces, *inference])


def test_runs_csv_has_one_row_per_run_with_support_and_end_state(files: dict[str, bytes]) -> None:
    rows = list(csv.DictReader(io.StringIO(files["runs.csv"].decode())))
    assert list(rows[0]) == list(RUN_COLUMNS)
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
    inference = set(InferenceReport.DICTIONARY) - {"hypotheses.csv"}
    assert sorted(files) == sorted(["manifest.json", "runs.csv", "summary.md", *inference])
    assert files["runs.csv"].decode().count("\n") == 1


# --------------------------------------------------------------------------- refusals


def test_mixed_telemetry_versions_are_refused_before_anything_is_written(tmp_path: Path) -> None:
    runs = build_runs()
    runs[5] = replace(runs[5], telemetry={**runs[5].telemetry, "telemetry_version": "4"})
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
