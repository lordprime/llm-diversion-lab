"""The inference files: complete, deterministic, and inside the results package."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from control.results.campaign import Campaign
from control.results.conclusions import HypothesisSet
from control.results.package import ReleaseInfo, ResultsPackage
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
                        telemetry={
                            "exposure_to_end_calls": 6 + i,
                            "exposure_to_uptake_calls": None,
                        },
                    )
    return s


def test_every_file_has_exactly_its_dictionary_columns() -> None:
    files = InferenceReport(
        campaign().results(), HypothesisSet.load(HYPOTHESES), replicates=50
    ).files()
    assert set(files) == set(InferenceReport.DICTIONARY) | {"conclusions.md"}
    for name, columns in InferenceReport.DICTIONARY.items():
        header = next(csv.reader(io.StringIO(files[name])))
        assert header == list(columns), name
        assert all(text.strip() for text in columns.values()), f"{name}: undocumented column"
    rows = list(csv.DictReader(io.StringIO(files["models.csv"])))
    assert len(rows) == 5 and {r["provider"] for r in rows} == {"anthropic", "openai", "gemini"}
    assert all(r["control_shrunk"] for r in rows)
    assert len(list(csv.DictReader(io.StringIO(files["drift.csv"])))) == 5 * 2 * 2 * 3


def test_the_files_are_the_same_bytes_every_time() -> None:
    hs = HypothesisSet.load(HYPOTHESES)
    first = InferenceReport(campaign().results(), hs, replicates=100).files()
    again = InferenceReport(campaign().results(), hs, replicates=100).files()
    assert first == again
    # the bootstrap seed defaults to the campaign's schedule seed (fixed by its hash)
    assert InferenceReport(campaign(seed=12).results()).bootstrap.seed == 12
    assert InferenceReport(campaign().results(), seed=3).bootstrap.seed == 3


def test_a_campaign_without_runs_still_gives_every_file() -> None:
    files = InferenceReport(SyntheticCampaign().results(), replicates=10).files()
    assert set(files) == set(InferenceReport.DICTIONARY) - {"hypotheses.csv"}
    for name, text in files.items():
        if name != "capability.csv":
            assert text.count("\n") == 1, f"{name} should hold only its header"


def test_the_package_carries_the_inference_and_the_hypotheses_hash() -> None:
    hs = HypothesisSet.load(HYPOTHESES)
    package = ResultsPackage(
        Campaign(INFO, build_runs(), PRUNED), ReleaseInfo("abc"), hypotheses=hs
    )
    files = package.files()
    assert {"contrasts.csv", "hypotheses.csv", "conclusions.md"} <= set(files)
    manifest = json.loads(files["manifest.json"])
    assert manifest["inference"] == {
        "hypotheses_sha256": hs.sha256,
        "bootstrap_seed": INFO.schedule_seed,
        "bootstrap_replicates": 2000,
    }
    assert set(manifest["files"]) == set(files) - {"manifest.json"}
