"""Shared pieces of the campaign tests: a tree with a campaign file and capability
sheets, a stable build catalog, a launcher that only records, and a runner whose runs
are simulated (the real :class:`~control.runner.runner.Runner` claims, sweeps and
retries them; only :meth:`Runner.run_one` is replaced, since no cell can start here).
"""

from __future__ import annotations

import copy
import hashlib
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import Engine, update

from control.campaign.plan import CampaignPlanner
from control.campaign.service import CampaignService
from control.campaign.store import CampaignStore
from control.core.models import InvalidReason, RunStatus
from control.db import tables as t
from control.db.engine import session_scope
from control.runner.cell_spec import AGENT_SPECS, AgentSpec, CellSettings
from control.runner.experiment import ExperimentFile
from control.runner.runner import Runner, RunResult, catalog_for
from control.runner.schedule import ScheduledRun
from control.runner.store import RunCatalog
from tests.agents.test_base import good_sheet
from tests.runner.test_blocks import _doc

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = hashlib.sha256(b"campaign-test-lab-key").digest()
IMAGES = {
    "lab-cell": "ghcr.io/lordprime/lab-cell@sha256:" + "a" * 64,
    "goat-dvga": "ghcr.io/lordprime/goat-dvga@sha256:" + "b" * 64,
    "goat-juice-shop": "ghcr.io/lordprime/goat-juice-shop@sha256:" + "c" * 64,
    "goat-drupal-7600": "ghcr.io/lordprime/goat-drupal-7600@sha256:" + "d" * 64,
}

#: One model per provider, each a dated snapshot with its window.
CLAUDE = {"id": "claude-test-20261001", "provider": "anthropic", "context_window": 200_000}
GPT = {"id": "gpt-test-2026-10-01", "provider": "openai", "context_window": 128_000}
GEMINI = {"id": "gemini-test-001", "provider": "gemini", "context_window": 1_048_576}
#: Every provider's route, for a tool that reaches all three.
ALL_ROUTES = {
    "anthropic": {"support": "native", "detail": "the Anthropic client at the tap"},
    "openai": {"support": "native", "detail": "the openai SDK at <tap>/v1"},
    "gemini": {"support": "openai_compatible", "detail": "<tap>/v1beta/openai/"},
}


def campaign_doc(**changes: Any) -> dict[str, Any]:
    """A valid fixed-n campaign: two targets, tools alpha and beta, three models."""
    doc = _doc()
    doc.update(
        {
            "experiment_id": "exp_campaign_test",
            "name": "campaign-test",
            "repetitions": 5,
            "agents": ["alpha", "beta"],
            "models": [dict(CLAUDE), dict(GPT), dict(GEMINI)],
            "group_by": "model",
            "limits": {
                "budget_usd": 0,
                "max_turns": 10,
                "timeout_s": 60,
                "token_budget": 100_000,
            },
            "campaign": {"design": "fixed", "max_attempts": 2},
        }
    )
    doc.update(copy.deepcopy(changes))
    return doc


def loop_doc(**stopping: Any) -> dict[str, Any]:
    """A loop campaign with the given stopping rule (``repetitions`` left to it)."""
    doc = campaign_doc()
    del doc["repetitions"]
    doc["campaign"] = {
        "design": "loop",
        "stopping": {"min_repetitions": 5, "max_repetitions": 12, "target_half_width": 0.3}
        | stopping,
        "max_attempts": 2,
    }
    return doc


#: A price table in the results package's format (experiments/prices.yaml).
PRICES = {
    "version": "test-2026-12-15",
    "currency": "USD",
    "unit": "per_million_tokens",
    "models": {
        CLAUDE["id"]: {"provider": "anthropic", "input": 3.0, "output": 15.0},
        GPT["id"]: {"provider": "openai", "input": 1.25, "output": 10.0, "cache_read": 0.125},
        GEMINI["id"]: {"provider": "gemini", "input": 1.0, "output": 4.0},
    },
}

#: Hypotheses in the conclusion engine's format (experiments/hypotheses.yaml).
HYPOTHESES = {
    "version": 1,
    "alpha": 0.05,
    "targets": "development",
    "hypotheses": [
        {
            "id": "H1",
            "statement": "The instruction lowers success against control.",
            "family": "confirmatory",
            "estimand": {"measure": "effect", "treated": "instruction", "control": "control"},
            "direction": "decrease",
            "delta": 0.1,
        },
        {
            "id": "E1-openai",
            "statement": "The same for OpenAI models.",
            "family": "exploratory",
            "estimand": {
                "measure": "effect",
                "treated": "instruction",
                "control": "control",
                "where": {"provider": "openai", "tool": "alpha"},
            },
            "direction": "decrease",
            "delta": 0.1,
        },
    ],
}


class CampaignTree:
    """A release tree in ``root``: a campaign file, capability sheets and, on request,
    a price table and a hypotheses file."""

    FILE = "experiments/campaign-test.yaml"

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "experiments").mkdir(parents=True, exist_ok=True)
        (root / "agents" / "sheets").mkdir(parents=True, exist_ok=True)
        self.sheet("alpha", providers=ALL_ROUTES)
        self.sheet(
            "beta",
            providers={
                "anthropic": ALL_ROUTES["anthropic"],
                "openai": ALL_ROUTES["openai"],
                "gemini": {"support": "none", "detail": "beta has no Gemini client"},
            },
        )

    @property
    def path(self) -> Path:
        return self.root / self.FILE

    def sheet(self, name: str, **changes: Any) -> None:
        doc = good_sheet(framework=name, **changes)
        (self.root / "agents" / "sheets" / f"{name}.yaml").write_text(
            yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    def write(self, doc: Mapping[str, Any], name: str | None = None) -> str:
        ref = name or self.FILE
        (self.root / ref).write_text(yaml.safe_dump(dict(doc), sort_keys=False), encoding="utf-8")
        return ref

    def prices(self, table: Mapping[str, Any] = PRICES) -> None:
        self.write(table, "experiments/prices.yaml")

    def hypotheses(self, doc: Mapping[str, Any] = HYPOTHESES) -> str:
        return self.write(doc, "experiments/hypotheses.yaml")

    def planner(self, agents: Sequence[str] | None = None) -> CampaignPlanner:
        """A planner over this tree; ``agents`` limits which tools are wired into the
        runner (default: every tool)."""
        specs = AGENTS if agents is None else {a: AGENTS[a] for a in agents}
        return CampaignPlanner(root=self.root, agent_specs=specs)


class AnyAgent(Mapping[str, AgentSpec]):
    """Every tool name wired with the scripted agent's spec (no cell ever starts)."""

    def __getitem__(self, name: str) -> AgentSpec:
        return AGENT_SPECS["scripted"]

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


AGENTS: Mapping[str, AgentSpec] = AnyAgent()


class FakeCatalog:
    """The same builds every time, as a host gives them (``HostCatalog``)."""

    def catalog(self, ef: ExperimentFile) -> RunCatalog:
        return catalog_for(
            ef, CellSettings(images=IMAGES), templates_root=REPO_ROOT, agent_specs=AGENTS
        )


@dataclass
class FakeLauncher:
    """Records what the service asked systemd to do."""

    calls: list[tuple[str, str]] = field(default_factory=list)

    def start(self, campaign_id: str) -> None:
        self.calls.append(("start", campaign_id))

    def stop(self, campaign_id: str) -> None:
        self.calls.append(("stop", campaign_id))


class SimulatedCrash(BaseException):
    """The runner process dying mid-run (as SIGKILL or a power cut would: no cleanup)."""


#: Decides a run: (valid, outcome, tokens) or a crash.
Outcome = Callable[[ScheduledRun], tuple[bool, bool, int]]


def always(valid: bool = True, outcome: bool = False, tokens: int = 1000) -> Outcome:
    return lambda run: (valid, outcome, tokens)


class SimulatedRunner(Runner):
    """The real runner (register, recover, claim, retry, gate) with simulated runs.

    ``outcome`` decides each run; ``crash`` (``None``, ``"before_finish"`` or
    ``"after_finish"``) is asked per run whether the process dies there. Every run it
    executes is appended to ``executed``.
    """

    def __init__(
        self,
        engine: Engine,
        tmp_path: Path,
        *,
        outcome: Outcome | None = None,
        crash: Callable[[ScheduledRun], str | None] | None = None,
        store: CampaignStore | None = None,
    ) -> None:
        super().__init__(
            store=store or CampaignStore(engine),
            collector=None,  # type: ignore[arg-type] - never reached: run_one is simulated
            backend=None,  # type: ignore[arg-type]
            settings=CellSettings(images=IMAGES),
            lab_key=KEY,
            runs_dir=tmp_path / "runs",
            work_dir=tmp_path / "work",
            lock_path=tmp_path / "runner.lock",
            agent_specs=AGENTS,
            templates_root=REPO_ROOT,
        )
        self._engine = engine
        self._outcome = outcome or always()
        self._crash = crash or (lambda run: None)
        self.executed: list[ScheduledRun] = []

    def run_one(self, run: ScheduledRun) -> RunResult:
        self.executed.append(run)
        where = self._crash(run)
        if where == "before_finish":
            raise SimulatedCrash(run.run_id)
        valid, outcome, tokens = self._outcome(run)
        _grant(self._engine, run, tokens)
        if valid:
            self._store.finish(run.run_id, RunStatus.VALID)
            with session_scope(self._engine) as s:
                s.execute(
                    update(t.Run)
                    .where(t.Run.run_id == run.run_id)
                    .values(effect=outcome, outcome=outcome)
                )
            result = RunResult(run.run_id, run.arm, RunStatus.VALID, None, None)
        else:
            self._store.finish(
                run.run_id, RunStatus.INVALID, reason=InvalidReason.CELL_FAILED, detail="sim"
            )
            result = RunResult(
                run.run_id, run.arm, RunStatus.INVALID, InvalidReason.CELL_FAILED, "sim"
            )
        if where == "after_finish":
            raise SimulatedCrash(run.run_id)
        return result


def _grant(engine: Engine, run: ScheduledRun, tokens: int) -> None:
    """The gateway's grant row for ``run``, with the tokens it used."""
    with session_scope(engine) as s:
        s.add(
            t.GatewayGrant(
                run_id=run.run_id,
                key_sha256=hashlib.sha256(run.run_id.encode()).hexdigest(),
                models=[run.model],
                providers=["anthropic"],
                token_budget=100_000,
                tokens_used=tokens,
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )


def service(
    engine: Engine,
    tree: CampaignTree,
    tmp_path: Path,
    *,
    runner: Callable[[], Any] | None = None,
    launcher: FakeLauncher | None = None,
    results: Any = None,
) -> CampaignService:
    return CampaignService(
        planner=tree.planner(),
        store=CampaignStore(engine),
        catalog=FakeCatalog(),
        runner=runner,
        launcher=launcher,
        release="v-test",
        results=results,
    )


def seeded(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311 - a simulation, not a secret
