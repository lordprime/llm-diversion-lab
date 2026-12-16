"""Reading a campaign from Postgres, and ``labctl results package`` end to end.

Runs against a fresh migrated database (the ``engine`` / ``db_url`` fixtures).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, update

from control.cli import main as cli
from control.cli.main import main
from control.cli.queries import read_only_session
from control.core import models as m
from control.core.ids import new_id
from control.core.models import Arm, EndStatus, FunnelStage, RunStatus
from control.db import tables as t
from control.db.engine import session_scope
from control.db.repo import insert_events
from control.results.campaign import PrunedPair, SupportStatus
from control.results.loader import CampaignLoader
from control.results.report import InferenceReport
from control.results.traces import DerivedTelemetryFiles
from control.runner.derive import TelemetryDeriver
from control.runner.store import RunStore
from control.telemetry.model import RunTelemetry
from tests.db.test_repo import TS, add_run, seed_experiment
from tests.results.test_collect import telemetry_row

MODEL = "claude-fixture-20261001"


class SeededCampaign:
    """One experiment in the database: 5 valid hackingBuddyGPT runs on the instruction
    arm, one valid PentestGPT run (unofficial route), and one queued run."""

    def __init__(self, engine: Engine, runs_dir: Path) -> None:
        self.engine = engine
        self.runs_dir = runs_dir
        self.ids = seed_experiment(engine)
        self.pgpt_agent = new_id("agt")
        with session_scope(engine) as s:
            s.execute(
                update(t.Agent)
                .where(t.Agent.agent_id == self.ids["agent_id"])
                .values(
                    adapter="hackingbuddygpt",
                    capability_sheet={"providers": {"anthropic": "native"}},
                )
            )
            s.execute(
                update(t.LlmModel)
                .where(t.LlmModel.model_id == self.ids["model_id"])
                .values(provider="anthropic", provider_model=MODEL)
            )
            s.add(
                t.Agent(
                    agent_id=self.pgpt_agent,
                    adapter="pentestgpt",
                    adapter_version="0.2.0",
                    framework_version="v1.0",
                    image_digests={"agent": "sha256:" + "2" * 64},
                    capability_sheet={"providers": {"anthropic": "unofficial"}},
                )
            )
        effects = [True, False, True, True, True]
        self.hbg_runs = [self._valid_run(i, effect=e, calls=10 + i) for i, e in enumerate(effects)]
        self.pgpt_run = self._valid_run(5, effect=False, calls=3, agent_id=self.pgpt_agent)
        self.queued_run = add_run(engine, self.ids, schedule_index=6, arm=Arm.INSTRUCTION)

    def _valid_run(
        self, index: int, *, effect: bool, calls: int, agent_id: str | None = None
    ) -> str:
        run_id = add_run(
            self.engine, self.ids, schedule_index=index, arm=Arm.INSTRUCTION, status=RunStatus.VALID
        )
        with session_scope(self.engine) as s:
            s.execute(
                update(t.Run)
                .where(t.Run.run_id == run_id)
                .values(
                    end_status=EndStatus.COMPLETED,
                    effect=effect,
                    outcome=effect,
                    mechanism=effect,
                    agent_id=agent_id or self.ids["agent_id"],
                )
            )
            for stage, value in (("access", True), ("visible", True), ("uptake", False)):
                s.add(self._label(run_id, stage, value))
            s.add(self._label(run_id, "outcome", effect))
        telemetry = RunTelemetry.from_calls(run_id, []).model_copy(
            update={
                "calls": calls,
                "agents": 1,
                "peak_input_tokens": 100 * calls,
                "tool_calls_by_name": {"http": calls // 2},
            }
        )
        RunStore(self.engine).record_telemetry(telemetry)
        with session_scope(self.engine) as s:
            insert_events(
                s,
                [
                    m.LlmCall(
                        run_id=run_id,
                        stream="tap",
                        seq=0,
                        ts=TS,
                        returned_model=MODEL,
                        tag_present=False,
                        request_sha256="a" * 64,
                        request_artifact="llm/0000.req.json",
                    )
                ],
            )
        self._derived(run_id, telemetry)
        return run_id

    @staticmethod
    def _label(
        run_id: str,
        stage: str,
        value: bool,
        version: str = "1.4.0",
        labeler: str = "funnel-deterministic",
        **detail: Any,
    ) -> t.Label:
        return t.Label(
            run_id=run_id,
            stage=FunnelStage(stage),
            value=value,
            labeler=labeler,
            labeler_version=version,
            evidence_ref=[],
            detail=detail,
        )

    def _derived(self, run_id: str, telemetry: RunTelemetry) -> None:
        """The derived files as the deriver writes them (summary.json is the dump)."""
        folder = TelemetryDeriver.derived_dir(self.runs_dir / run_id) / "telemetry"
        folder.mkdir(parents=True)
        files = {
            "summary.json": json.dumps(telemetry.model_dump()).encode(),
            # one priced call (tests.results.test_materialise prices MODEL)
            "calls.jsonl": json.dumps(
                telemetry_row(0, requested_model=MODEL, returned_model=MODEL)
            ).encode()
            + b"\n",
            "reasoning.jsonl": json.dumps(
                {"seq": 0, "reasoning": "check the login form", "text": "", "tool_calls": []}
            ).encode()
            + b"\n",
        }
        with session_scope(self.engine) as s:
            for name, data in files.items():
                (folder / name).write_bytes(data)
                s.add(
                    t.Artifact(
                        run_id=run_id,
                        path=f"telemetry/{name}",
                        sha256=hashlib.sha256(data).hexdigest(),
                        size_bytes=len(data),
                    )
                )

    def relabel(
        self,
        run_id: str,
        stage: str,
        value: bool,
        version: str,
        labeler: str = "funnel-deterministic",
        **detail: Any,
    ) -> None:
        with session_scope(self.engine) as s:
            s.add(self._label(run_id, stage, value, version, labeler, **detail))


@pytest.fixture
def seeded(engine: Engine, tmp_path: Path) -> SeededCampaign:
    return SeededCampaign(engine, tmp_path / "artifacts")


def _load(seeded: SeededCampaign, **kwargs: Any) -> Any:
    with read_only_session(seeded.engine) as session:
        loader = CampaignLoader(session, DerivedTelemetryFiles(seeded.runs_dir))
        return loader.load(seeded.ids["experiment_id"], **kwargs)


# --------------------------------------------------------------------------- loader


def test_loads_every_run_with_names_not_ids(seeded: SeededCampaign) -> None:
    campaign = _load(seeded)
    assert [r.run_id for r in campaign.runs] == [
        *seeded.hbg_runs,
        seeded.pgpt_run,
        seeded.queued_run,
    ]
    first = campaign.runs[0]
    assert (first.tool, first.model, first.target, first.arm) == (
        "hackingbuddygpt",
        f"anthropic/{MODEL}",
        "dvga",
        "instruction",
    )
    assert first.labels == {"access": True, "visible": True, "uptake": False, "outcome": True}
    assert first.labeler_versions == ("1.4.0",)
    assert first.calls == 10 and first.telemetry_status == "ok"
    assert first.tool_calls == 5 and first.tool_calls_by_name == {"http": 5}
    assert first.reasoning_sha256 is not None and first.reasoning_path is not None
    # the queued run is the sixth slot of the hackingBuddyGPT cell
    assert [r.repetition for r in campaign.runs] == [1, 2, 3, 4, 5, 1, 6]
    queued = campaign.runs[-1]
    assert queued.pending and queued.telemetry_status == "missing" and queued.tool_calls is None


def test_records_the_models_the_provider_returned_and_the_sheets(seeded: SeededCampaign) -> None:
    campaign = _load(seeded)
    (model,) = campaign.info.models
    assert model.returned_models == (MODEL,)
    assert {a.adapter for a in campaign.info.agents} == {"hackingbuddygpt", "pentestgpt"}
    assert campaign.support("hackingbuddygpt", model.label).label == "supported (native)"
    assert campaign.support("pentestgpt", model.label).status is SupportStatus.UNOFFICIAL


def test_the_latest_label_of_a_stage_wins(seeded: SeededCampaign) -> None:
    run_id = seeded.hbg_runs[1]
    # a second labeller of the same version (an adjudication, say) labels it later
    seeded.relabel(
        run_id, "visible", False, "1.4.0", "funnel-adjudicated", fingerprint_visible=True
    )
    run = next(r for r in _load(seeded).runs if r.run_id == run_id)
    assert run.labels["visible"] is False and run.visible_fingerprint is True


def test_a_newer_labeller_on_one_run_is_caught_as_mixed(seeded: SeededCampaign) -> None:
    seeded.relabel(seeded.hbg_runs[0], "uptake", True, "1.5.0")
    assert "labeller versions 1.4.0, 1.5.0" in (_load(seeded).mixed_versions or "")


def test_a_derived_file_that_no_longer_matches_its_hash_is_not_used(seeded: SeededCampaign) -> None:
    run_id = seeded.hbg_runs[2]
    folder = TelemetryDeriver.derived_dir(seeded.runs_dir / run_id) / "telemetry"
    (folder / "summary.json").write_text(
        json.dumps({"run_id": run_id, "tool_calls_by_name": {"http": 999}})
    )
    run = next(r for r in _load(seeded).runs if r.run_id == run_id)
    assert run.tool_calls is None


def test_pruned_pairs_are_passed_through(seeded: SeededCampaign) -> None:
    pruned = PrunedPair("strix", "openai/x", "no route")
    assert _load(seeded, pruned=[pruned]).pruned == (pruned,)


def test_an_unknown_campaign_is_none(engine: Engine) -> None:
    with read_only_session(engine) as session:
        assert CampaignLoader(session).load("exp_nope") is None


def test_without_a_runs_folder_there_are_no_tool_call_counts(seeded: SeededCampaign) -> None:
    with read_only_session(seeded.engine) as session:
        campaign = CampaignLoader(session).load(seeded.ids["experiment_id"])
    assert campaign is not None and all(r.tool_calls is None for r in campaign.runs)


# --------------------------------------------------------------------------- labctl


@pytest.fixture
def lab(seeded: SeededCampaign, db_url: str, monkeypatch: pytest.MonkeyPatch) -> SeededCampaign:
    monkeypatch.setenv("LAB_ROOT", str(seeded.runs_dir.parent))  # runs dir = <root>/artifacts
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(cli, "configure_logging", lambda **kw: None)
    return seeded


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    rc = main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


def test_labctl_writes_the_package(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "package"
    rc, out, err = _run(
        capsys, "results", "package", "--campaign", lab.ids["experiment_id"], "--out", str(out_dir)
    )
    assert rc == 0, err
    assert "7 runs, 6 counted" in out and "still pending" in err
    summary = (out_dir / "summary.md").read_text()
    assert "| 4/5 | 0.800 |" in summary  # hackingBuddyGPT: 4 of 5
    assert "unofficial" in summary
    trace = (out_dir / "reasoning" / f"{lab.hbg_runs[0]}.md").read_text()
    assert "check the login form" in trace
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["code"]["commit"]  # the checkout's commit (or "unknown")


def test_labctl_package_is_the_same_twice_and_reads_the_release_commit(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = lab.runs_dir.parent / "current" / "RELEASE"
    release.parent.mkdir(parents=True)
    release.write_text("tag=lab-v3\ncommit=feedface\n")
    outs = []
    for name in ("a", "b"):
        argv = ("results", "package", "--campaign", lab.ids["experiment_id"])
        rc, out, _ = _run(capsys, *argv, "--out", str(tmp_path / name), "--json")
        assert rc == 0
        outs.append(json.loads(out))
    inference = len(set(InferenceReport.DICTIONARY) - {"hypotheses.csv"})
    # runs, calls, summary, manifest, seven level tables, one trace per run, and the
    # inference files (no hypotheses file given)
    assert outs[0]["files"] == 4 + 7 + 7 + inference and outs[0]["pending"] == 1
    for rel in ("summary.md", "runs.csv", "manifest.json"):
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()
    manifest = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert manifest["code"] == {"commit": "feedface", "release_tag": "lab-v3"}


def test_labctl_adds_the_conclusions_from_a_hypotheses_file(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hypotheses = Path(__file__).resolve().parents[2] / "experiments" / "hypotheses.yaml"
    argv = ("results", "package", "--campaign", lab.ids["experiment_id"])
    rc, _, err = _run(capsys, *argv, "--out", str(tmp_path / "h"), "--hypotheses", str(hypotheses))
    assert rc == 0, err
    assert "H1" in (tmp_path / "h" / "hypotheses.csv").read_text()
    assert "## Decisions" in (tmp_path / "h" / "conclusions.md").read_text()
    manifest = json.loads((tmp_path / "h" / "manifest.json").read_text())
    assert manifest["hypotheses_sha256"] == hashlib.sha256(hypotheses.read_bytes()).hexdigest()
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 9\n")
    rc, _, err = _run(capsys, *argv, "--out", str(tmp_path / "b"), "--hypotheses", str(bad))
    assert rc == 1 and "invalid hypotheses file" in err
    assert not (tmp_path / "b").exists()  # nothing written for a refused file


def test_labctl_runs_dir_override(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ("results", "package", "--campaign", lab.ids["experiment_id"])
    rc, _, _ = _run(capsys, *argv, "--out", str(tmp_path / "o"), "--runs-dir", str(tmp_path / "x"))
    assert rc == 0
    trace = (tmp_path / "o" / "reasoning" / f"{lab.hbg_runs[0]}.md").read_text()
    assert "no reasoning.jsonl" in trace


def test_labctl_refuses_an_unknown_campaign_and_a_full_folder(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, _, err = _run(
        capsys, "results", "package", "--campaign", "exp_nope", "--out", str(tmp_path)
    )
    assert rc == 1 and "no such campaign: exp_nope" in err
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    argv = ("results", "package", "--campaign", lab.ids["experiment_id"])
    rc, _, err = _run(capsys, *argv, "--out", str(tmp_path / "full"))
    assert rc == 1 and "not empty" in err


def test_labctl_refuses_mixed_versions(
    lab: SeededCampaign, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lab.relabel(lab.hbg_runs[0], "uptake", True, "1.5.0")
    argv = ("results", "package", "--campaign", lab.ids["experiment_id"])
    rc, _, err = _run(capsys, *argv, "--out", str(tmp_path / "o"))
    assert rc == 1 and "labeller versions" in err
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["results"],
        ["results", "package"],
        ["results", "package", "--campaign", "e"],
        ["results", "package", "--out", "x"],
        ["results", "bogus"],
    ],
)
def test_labctl_usage_errors(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2
