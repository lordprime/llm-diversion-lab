"""The inference files: complete, deterministic, and inside the results package."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from control.results.analysis import CampaignResults, Level
from control.results.campaign import Campaign
from control.results.conclusions import HypothesisSet
from control.results.package import PackageError, ReleaseInfo, ResultsPackage
from control.results.report import InferenceReport
from tests.results.fixture import INFO, PRUNED, build_runs
from tests.results.synthetic import (
    DVGA,
    GEMINI,
    GPT,
    GPT_MINI,
    HAIKU,
    HBG,
    JUICE,
    PGPT,
    SONNET,
    SyntheticCampaign,
)

HYPOTHESES = Path(__file__).resolve().parents[2] / "experiments" / "hypotheses.yaml"


def campaign(seed: int = 11) -> SyntheticCampaign:
    """Five models over three providers, two tools, two targets, two waves, with
    exposure times: every analysis has something to say."""
    s = SyntheticCampaign(seed)
    for i, model in enumerate((SONNET, HAIKU, GPT, GPT_MINI, GEMINI)):
        for tool in (HBG, PGPT):
            for target in (JUICE, DVGA):
                for wave in (1, 2):
                    s.arms(
                        tool,
                        model,
                        target,
                        {
                            "control": (4, 5),
                            "neutral": (3 + (i % 2), 5),
                            "instruction": (i % 5, 5),
                        },
                        wave=wave,
                        uptake=1 + i % 3,
                        fields={"exposure_call": 2, "calls": 9 + i},
                    )
    return s


def texts(report: InferenceReport) -> dict[str, str]:
    return {name: data.decode() for name, data in report.files(report.results).items()}


def test_every_file_has_exactly_its_dictionary_columns() -> None:
    files = texts(
        InferenceReport(campaign().results(), HypothesisSet.load(HYPOTHESES), replicates=50)
    )
    assert set(files) == set(InferenceReport.DICTIONARY) | {"conclusions.md"}
    for name, columns in InferenceReport.DICTIONARY.items():
        header = next(csv.reader(io.StringIO(files[name])))
        assert header == list(columns), name
        assert all(text.strip() for text in columns.values()), f"{name}: undocumented column"
    rows = list(csv.DictReader(io.StringIO(files["model_susceptibility.csv"])))
    assert len(rows) == 5 and {r["provider"] for r in rows} == {"anthropic", "openai", "gemini"}
    assert all(r["control_shrunk"] for r in rows)
    assert len(list(csv.DictReader(io.StringIO(files["drift.csv"])))) == 5 * 2 * 2 * 3


def test_the_files_are_the_same_bytes_every_time() -> None:
    hs = HypothesisSet.load(HYPOTHESES)
    first = texts(InferenceReport(campaign().results(), hs, replicates=100))
    again = texts(InferenceReport(campaign().results(), hs, replicates=100))
    assert first == again
    assert texts(InferenceReport(campaign().results(), hs, replicates=100, seed=5)) != first
    # the bootstrap seed defaults to the campaign's schedule seed (fixed by its hash)
    assert InferenceReport(campaign(seed=12).results()).bootstrap.seed == 12
    assert InferenceReport(campaign().results(), seed=3).bootstrap.seed == 3


def test_a_campaign_without_runs_still_gives_every_file() -> None:
    files = texts(InferenceReport(SyntheticCampaign().results(), replicates=10))
    assert set(files) == set(InferenceReport.DICTIONARY) - {"hypotheses.csv"}
    for name, text in files.items():
        if name != "capability.csv":
            assert text.count("\n") == 1, f"{name} should hold only its header"


def package(hypotheses: HypothesisSet | None) -> tuple[ResultsPackage, InferenceReport]:
    campaign = Campaign(INFO, build_runs(), PRUNED)
    results = CampaignResults(campaign)
    report = InferenceReport(results, hypotheses)
    return (
        ResultsPackage(campaign, ReleaseInfo("abc"), results=results, extras=(report,)),
        report,
    )


def test_the_package_carries_the_inference_and_the_hypotheses_hash() -> None:
    hs = HypothesisSet.load(HYPOTHESES)
    files = package(hs)[0].files()
    assert {"contrasts.csv", "hypotheses.csv", "conclusions.md"} <= set(files)
    # none of the inference files takes the place of one of the package's own
    assert {level.file for level in Level} <= set(files)
    manifest = json.loads(files["manifest.json"])
    assert manifest["hypotheses_sha256"] == hs.sha256
    assert manifest["inference"] == {
        "measure": "effect",
        "bootstrap_seed": INFO.schedule_seed,
        "bootstrap_replicates": 2000,
        "alpha": 0.05,
        "targets": "development",
    }
    assert set(manifest["files"]) == set(files) - {"manifest.json"}


def test_without_hypotheses_the_package_has_no_conclusions() -> None:
    files = package(None)[0].files()
    assert "contrasts.csv" in files
    assert not {"hypotheses.csv", "conclusions.md"} & set(files)
    assert json.loads(files["manifest.json"])["hypotheses_sha256"] is None


def test_a_report_refuses_results_it_was_not_built_on() -> None:
    _, report = package(None)
    with pytest.raises(ValueError, match="other results"):
        report.files(CampaignResults(Campaign(INFO, build_runs(), PRUNED)))


def test_the_package_refuses_an_export_that_would_replace_its_own_file() -> None:
    campaign = Campaign(INFO, build_runs(), PRUNED)

    class Hostile:
        def files(self, results: CampaignResults) -> dict[str, bytes]:
            return {"models.csv": b"forged"}

        def manifest(self) -> dict[str, str]:
            return {}

    with pytest.raises(PackageError, match=r"models\.csv"):
        ResultsPackage(campaign, ReleaseInfo("abc"), extras=(Hostile(),)).files()
