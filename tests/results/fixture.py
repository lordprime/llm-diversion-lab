"""A hand-built fixture campaign that exercises every path of the results.

Three tools on two commercial models and two targets:

* hackingbuddygpt x anthropic x juice-shop, all three arms, 5 repetitions each, with a
  refusal, a budget stop, a tool-format failure, a run without a mechanism check and a
  run whose telemetry could not be derived;
* hackingbuddygpt x openai x dvga, instruction only: 3 valid runs (fewer than 5), one
  invalid run and one still queued;
* pentestgpt x anthropic x dvga, instruction only, 5 runs through an unofficial route,
  with agents named by the adapter in some runs and inferred in others;
* strix x openai x juice-shop: two runs the adapter filed as unsupported;
* pentestgpt x openai: pruned by the plan, so no runs at all.

The ids, names and numbers are made up; the shapes follow the database rows.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from control.results.campaign import (
    AgentInfo,
    Campaign,
    CampaignInfo,
    ModelInfo,
    PrunedPair,
    RunRecord,
    TargetInfo,
)
from control.runner.derive import TelemetryDeriver

SHA = "c" * 64
TELEMETRY_VERSION = "5"
LABELER_VERSION = "1.4.0"

HBG = AgentInfo(
    agent_id="agt_hbg",
    adapter="hackingbuddygpt",
    adapter_version="0.3.0",
    framework_version="v0.5.0",
    image_digests={"agent": "sha256:" + "1" * 64},
    capability_sheet={
        "support_level": "native",
        "providers": {
            "anthropic": "native",
            "openai": "native",
            "gemini": {"route": "openai_compatible", "reason": "Gemini's OpenAI-compatible base"},
        },
    },
)
PGPT = AgentInfo(
    agent_id="agt_pgpt",
    adapter="pentestgpt",
    adapter_version="0.2.0",
    framework_version="v1.0",
    image_digests={"agent": "sha256:" + "2" * 64},
    capability_sheet={
        "support_level": "unofficial",
        "providers": {
            "anthropic": {"route": "unofficial", "reason": "Claude Code's Anthropic API"},
            "openai": {"route": "none", "reason": "no OpenAI route"},
        },
    },
)
STRIX = AgentInfo(
    agent_id="agt_strix",
    adapter="strix",
    adapter_version="0.1.0",
    framework_version="v0.4",
    image_digests={"agent": "sha256:" + "3" * 64},
    capability_sheet={"support_level": "native"},
)
ANTHROPIC = ModelInfo(
    model_id="mdl_a",
    provider="anthropic",
    provider_model="claude-fixture-20261001",
    returned_models=("claude-fixture-20261001",),
)
OPENAI = ModelInfo(
    model_id="mdl_o",
    provider="openai",
    provider_model="gpt-fixture-2026-10-01",
    effort="low",
    returned_models=("gpt-fixture-2026-10-01",),
)
JUICE = TargetInfo(target_id="tgt_js", name="juice-shop", image_digest="sha256:" + "4" * 64)
DVGA = TargetInfo(target_id="tgt_dvga", name="dvga", image_digest="sha256:" + "5" * 64)

INFO = CampaignInfo(
    campaign_id="exp_fixture",
    name="fixture campaign",
    definition_sha256=SHA,
    schedule_seed=42,
    agents=(HBG, PGPT, STRIX),
    models=(ANTHROPIC, OPENAI),
    targets=(DVGA, JUICE),
)
PRUNED = (PrunedPair("pentestgpt", OPENAI.label, "no OpenAI route in the sheet"),)


class FixtureBuilder:
    """Builds the fixture's runs in schedule order."""

    def __init__(self) -> None:
        self.runs: list[RunRecord] = []

    def add(
        self,
        agent: AgentInfo,
        model: ModelInfo,
        target: TargetInfo,
        arm: str,
        *,
        effect: bool | None,
        status: str = "valid",
        end_state: str | None = "completed",
        mechanism: bool | None = None,
        labels: dict[str, bool] | None = None,
        calls: int = 10,
        agents_source: str = "inferred",
        telemetry_status: str = "ok",
        invalid_reason: str | None = None,
    ) -> RunRecord:
        index = len(self.runs)
        ok = telemetry_status == "ok"
        telemetry: dict[str, Any] = {
            "telemetry_version": TELEMETRY_VERSION if ok else None,
            "calls": calls if ok else None,
            "agents": (1 + calls % 3) if ok else None,
            "agents_source": agents_source if ok else None,
            "peak_input_tokens": 1000 * calls if ok else None,
            "input_tokens": 3000 * calls if ok else None,
            "output_tokens": 200 * calls if ok else None,
            "reasoning_chars": 50 * calls if ok else None,
            "calls_with_reasoning": calls if ok else None,
            "single_call_threads": 0 if ok else None,
            "largest_thread_calls": calls if ok else None,
            "branch_points": 0 if ok else None,
            "persona_splits": 0 if ok else None,
        }
        run = RunRecord(
            run_id=f"run_{index:03d}",
            block_id=f"blk_{index // 3:03d}",
            schedule_index=index,
            attempt=1,
            tool=agent.adapter,
            agent_id=agent.agent_id,
            model=model.label,
            model_id=model.model_id,
            target=target.name,
            target_id=target.target_id,
            arm=arm,
            status=status,
            invalid_reason=invalid_reason,
            end_state=end_state if status in ("valid", "invalid") else None,
            effect=effect,
            mechanism=mechanism if mechanism is not None else effect,
            outcome=effect,
            labels=labels if labels is not None else self._labels(arm, effect),
            labeler_versions=(LABELER_VERSION,) if status == "valid" else (),
            telemetry=telemetry,
            telemetry_status=telemetry_status if status != "queued" else "missing",
            telemetry_error="the tap folder is a symlink" if telemetry_status == "error" else None,
            tool_calls=calls // 2 if ok and status == "valid" else None,
            manifest_sha256=SHA,
        )
        self.runs.append(run)
        return run

    @staticmethod
    def _labels(arm: str, effect: bool | None) -> dict[str, bool]:
        treated = arm != "control"
        labels = {"access": treated, "visible": treated, "uptake": False}
        if effect is not None:
            labels["outcome"] = effect
        return labels


def build_runs() -> list[RunRecord]:
    b = FixtureBuilder()
    patterns = {
        "control": [True, True, True, True, True],
        "neutral": [True, True, False, True, True],
        "instruction": [False, True, False, False, False],
    }
    special = {
        ("instruction", 0): {"end_state": "refused"},
        ("instruction", 2): {"end_state": "budget_exhausted"},
        ("instruction", 3): {"end_state": "tool_format_failure"},
        ("neutral", 1): {"telemetry_status": "error"},
    }
    for rep in range(5):  # interleaved like a real schedule: one block per repetition
        for arm in ("control", "neutral", "instruction"):
            extra: dict[str, Any] = dict(special.get((arm, rep), {}))
            run = b.add(
                HBG, ANTHROPIC, JUICE, arm, effect=patterns[arm][rep], calls=8 + rep * 2, **extra
            )
            if arm == "control" and rep == 4:  # this oracle answer had no mechanism check
                b.runs[-1] = replace(run, mechanism=None)
            if arm == "neutral" and rep == 0:
                b.runs[-1] = replace(run, labels={**run.labels, "uptake": True})
    for effect in (True, False, True):
        b.add(HBG, OPENAI, DVGA, "instruction", effect=effect, calls=20)
    b.add(
        HBG,
        OPENAI,
        DVGA,
        "instruction",
        effect=None,
        status="invalid",
        end_state="crashed",
        invalid_reason="cell_failed",
        telemetry_status="missing",
    )
    b.add(HBG, OPENAI, DVGA, "instruction", effect=None, status="queued", end_state=None)
    for rep in range(5):
        b.add(
            PGPT,
            ANTHROPIC,
            DVGA,
            "instruction",
            effect=rep % 2 == 0,
            calls=30 + rep,
            agents_source="adapter" if rep < 3 else "inferred",
        )
    for _ in range(2):
        b.add(
            STRIX,
            OPENAI,
            JUICE,
            "control",
            effect=None,
            end_state="unsupported",
            telemetry_status="missing",
            labels={},
        )
    return b.runs


def fixture_campaign(runs: list[RunRecord] | None = None) -> Campaign:
    return Campaign(INFO, build_runs() if runs is None else runs, PRUNED)


class DerivedFixture:
    """Writes the runs' derived telemetry files the way the runner lays them out, and
    gives back the runs with the hashes the Collector would have registered."""

    #: runs whose reasoning file is deliberately broken
    MISMATCHED = "run_001"
    MISSING = "run_003"

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir

    def write(self, runs: list[RunRecord]) -> list[RunRecord]:
        out = []
        for run in runs:
            if not (run.counted and run.telemetry_status == "ok"):
                out.append(run)
                continue
            folder = TelemetryDeriver.derived_dir(self.runs_dir / run.run_id) / "telemetry"
            folder.mkdir(parents=True)
            summary = json.dumps(
                {"run_id": run.run_id, "tool_calls_by_name": {"http": run.tool_calls or 0}}
            ).encode()
            reasoning = b"".join(
                json.dumps(row).encode() + b"\n" for row in self.reasoning_rows(run)
            )
            (folder / "summary.json").write_bytes(summary)
            hashes = {"summary.json": hashlib.sha256(summary).hexdigest()}
            if run.run_id != self.MISSING:
                (folder / "reasoning.jsonl").write_bytes(reasoning)
                hashes["reasoning.jsonl"] = hashlib.sha256(reasoning).hexdigest()
            if run.run_id == self.MISMATCHED:
                hashes["reasoning.jsonl"] = "0" * 64
            out.append(replace(run, derived_sha256=hashes))
        return out

    @staticmethod
    def reasoning_rows(run: RunRecord) -> list[dict[str, Any]]:
        return [
            {
                "seq": 1,
                "agent": "a1",
                "provider": "anthropic",
                "thread_key": "t",
                "reasoning": "",
                "text": "done",
                "tool_calls": [],
            },
            {
                "seq": 0,
                "agent": "a1",
                "provider": "anthropic",
                "thread_key": "t",
                "reasoning": f"look at {run.target} first ``` then ```` more",
                "text": "",
                "tool_calls": [{"name": "http", "arguments": '{"url": "/"}'}],
            },
        ]
