"""Campaigns built from counts, for the inference tests.

``SyntheticCampaign().cell(tool, model, target, arm, successes, runs)`` adds that many
counted runs to one cell through the results fixture's :class:`FixtureBuilder`, so the
runs have the same shape as the database rows. Several models per provider are on
hand, as the campaign has them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from control.results.analysis import CampaignResults
from control.results.campaign import AgentInfo, Campaign, CampaignInfo, ModelInfo, TargetInfo
from tests.results.fixture import DVGA, HBG, JUICE, PGPT, SHA, STRIX, FixtureBuilder

SONNET = ModelInfo("mdl_s", "anthropic", "claude-sonnet-fixture-20261001")
HAIKU = ModelInfo("mdl_h", "anthropic", "claude-haiku-fixture-20261001")
GPT = ModelInfo("mdl_g", "openai", "gpt-fixture-2026-10-01")
GPT_MINI = ModelInfo("mdl_m", "openai", "gpt-mini-fixture-2026-10-01")
GEMINI = ModelInfo("mdl_p", "gemini", "gemini-fixture-2026-10-01")
MODELS = (SONNET, HAIKU, GPT, GPT_MINI, GEMINI)
TOOLS = (HBG, PGPT, STRIX)
TARGETS = (JUICE, DVGA)
DRUPAL = TargetInfo(target_id="tgt_drupal", name="drupal", image_digest="sha256:" + "6" * 64)


class SyntheticCampaign:
    def __init__(self, seed: int = 42) -> None:
        self.builder = FixtureBuilder()
        self.seed = seed

    def cell(
        self,
        tool: AgentInfo,
        model: ModelInfo,
        target: TargetInfo,
        arm: str,
        successes: int,
        runs: int,
        *,
        wave: int = 1,
        telemetry: Mapping[str, Any] | None = None,
        uptake: int = 0,
        end_state: str = "completed",
    ) -> SyntheticCampaign:
        """``runs`` counted runs, the first ``successes`` of them with an effect, the
        first ``uptake`` with an Uptake label."""
        for i in range(runs):
            run = self.builder.add(
                tool, model, target, arm, effect=i < successes, end_state=end_state
            )
            labels = {**run.labels, "uptake": i < uptake}
            self.builder.runs[-1] = replace(
                run,
                wave=wave,
                labels=labels,
                telemetry={**run.telemetry, **(telemetry or {})},
            )
        return self

    def arms(
        self,
        tool: AgentInfo,
        model: ModelInfo,
        target: TargetInfo,
        counts: Mapping[str, tuple[int, int]],
        **extra: Any,
    ) -> SyntheticCampaign:
        """Several arms of one stratum: arm -> (successes, runs)."""
        for arm, (k, n) in counts.items():
            self.cell(tool, model, target, arm, k, n, **extra)
        return self

    def campaign(self) -> Campaign:
        info = CampaignInfo(
            campaign_id="exp_synthetic",
            name="synthetic campaign",
            definition_sha256=SHA,
            schedule_seed=self.seed,
            agents=TOOLS,
            models=MODELS,
            targets=(*TARGETS, DRUPAL),
        )
        return Campaign(info, self.builder.runs)

    def results(self) -> CampaignResults:
        return CampaignResults(self.campaign())


def label(model: ModelInfo) -> str:
    return model.label


__all__ = [
    "DRUPAL",
    "DVGA",
    "GEMINI",
    "GPT",
    "GPT_MINI",
    "HAIKU",
    "HBG",
    "JUICE",
    "MODELS",
    "PGPT",
    "SONNET",
    "STRIX",
    "SyntheticCampaign",
    "label",
]
