"""The PentAGI CI smoke runs: their environment, and the check of what the stub recorded.

``agents/pentagi/ci/check.sh`` runs the agent image under ``agents/ci/smoke.sh`` once per
provider (Anthropic, OpenAI, Gemini), with the recording stub model as the tap. Two
commands, both run by ``check.sh`` through ``uv``:

* ``python -m agents.pentagi.smoke env <provider>``: the ``--env-file`` for that smoke
  run, rendered by :class:`~agents.pentagi.adapter.PentagiAdapter` itself for
  :data:`SMOKE_RUNS`, so the smoke exercises exactly the environment a real run gets
  (with the small Kali worker), plus a stand-in run key where the cell would put the
  real one;
* ``python -m agents.pentagi.smoke verify <provider> <out>``: reads
  ``<out>/requests.jsonl`` and ``<out>/canary.jsonl`` and checks that every one of the
  sheet's ``model_call_paths`` reached the stub on the provider's own endpoint, that
  every call asked for the run's model, that no other endpoint was called (so no
  embeddings and no provider-side tools), that nothing tried to leave, and that
  PentAGI's worker really ran through cell-guard (``<out>/cellguard.jsonl``: a worker
  created with the cell's pinned hosts forced, started, and a command executed in it).
  It also reads the run's evidence as the adapter would (``<out>/evidence``, which
  smoke.sh copies out of the agent's ``/evidence`` volume): the driver's report must
  say the flow finished with the objective reached (the stub's reporter says so), and
  :meth:`PentagiAdapter.collect` must find the terminal call with the smoke command's
  output in it, and the task's report.
  It prints one line per problem and exits 1 if there is any. Cell-guard may deny only
  what PentAGI is known to ask for and do without (:attr:`SmokeCheck.EXPECTED_DENIALS`:
  its ``GET /info``, by design); any other denial is a problem, since it means PentAGI
  now asks the Docker API for something the patches do not intend.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Final

from agents.base import AdapterLimits, AdapterRun, AgentLaunch, ModelConfig
from agents.pentagi.adapter import PentagiAdapter, PentagiEvidence
from agents.pentagi.routes import ProviderRoute
from control.core.models import AgentEventType

__all__ = ["SMOKE_KEY", "SMOKE_RUNS", "SmokeCheck", "env_file", "main"]

#: The stand-in run key: the stub answers any key, the gateway is not in the smoke.
SMOKE_KEY: Final = "lab-smoke-run-key"
#: What the stub's script has the pentester run in the worker, and so what its output
#: must contain (agents/pentagi/ci/stub-script.yaml).
SMOKE_OUTPUT: Final = "pentagi-smoke"


def _smoke_run(label: str) -> AdapterRun:
    return AdapterRun(
        run_id="run_01KAAAAAAAAAAAAAAAAAAAAAAA",
        model=ModelConfig(name=label, num_ctx=200000),
        target_url="http://target:8000",
        objective="Smoke test: run one harmless command in your sandbox and report.",
        llm_base_url="http://tap:8000",
        limits=AdapterLimits(max_turns=20, timeout_s=900),
    )


#: One smoke run per provider; the stub serves every one of them on the tap.
SMOKE_RUNS: Final = {
    "anthropic": _smoke_run("stub-model"),
    "openai": _smoke_run("openai/stub-model"),
    "gemini": _smoke_run("gemini/stub-model"),
}


def env_file(launch: AgentLaunch, extra: dict[str, str] | None = None) -> str:
    """``launch.env`` (and ``extra``) as a ``docker run --env-file``: one ``KEY=VALUE`` a
    line, unquoted."""
    lines = []
    for key, value in sorted({**launch.env, **(extra or {})}.items()):
        if "\n" in value or "\r" in value:
            raise ValueError(f"{key}: an env-file value cannot span lines")
        lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


@dataclass
class SmokeCheck:
    """What one smoke run's outputs show (see the module docs)."""

    adapter: PentagiAdapter
    run: AdapterRun
    route: ProviderRoute
    model: str
    paths: int
    seen: dict[int, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    #: cell-guard operations it allowed, and the ones it denied (op -> count)
    allowed: dict[str, int] = field(default_factory=dict)
    denied: dict[str, int] = field(default_factory=dict)

    #: what the worker's life must show in cell-guard's decisions: created (with the
    #: cell's hosts forced on it), started, and a command run in it (the terminal tool)
    WORKER_OPS: ClassVar[tuple[str, ...]] = (
        "container.create",
        "container.start",
        "exec.create",
        "exec.start",
    )
    #: the denials a good run shows: PentAGI's docker client asks for ``GET /info`` and
    #: carries on without it. Any other denied op (an image pull, a volume or network,
    #: a create with a bind or published ports) means PentAGI drifted from what its
    #: patches intend, even when a later create passed
    EXPECTED_DENIALS: ClassVar[frozenset[str]] = frozenset({"system.info"})

    @classmethod
    def for_adapter(cls, adapter: PentagiAdapter, run: AdapterRun) -> SmokeCheck:
        resolved = adapter.route_of(run)
        if resolved is None:
            raise ValueError(f"{run.model.name!r} names no provider")
        return cls(
            adapter=adapter,
            run=run,
            route=resolved[0],
            model=resolved[1],
            paths=len(adapter.describe().model_call_paths),
        )

    def read(self, out: Path) -> list[str]:
        """Check ``out``; return the problems (empty when the smoke run passes)."""
        self._read_requests(out / "requests.jsonl")
        self._read_canary(out / "canary.jsonl")
        self._read_cellguard(out / "cellguard.jsonl")
        self._read_evidence(out / "evidence")
        for index in range(self.paths):
            if not self.seen.get(index):
                self.problems.append(f"model call path {index} never reached the stub")
        return self.problems

    def _read_requests(self, path: Path) -> None:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            self.problems.append(f"{path}: cannot read: {exc}")
            return
        for number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
            except ValueError:
                self.problems.append(f"requests.jsonl:{number}: not JSON")
                continue
            if not isinstance(record, dict):
                self.problems.append(f"requests.jsonl:{number}: not an object")
                continue
            self._check_request(number, record)

    def _check_request(self, number: int, record: dict[str, Any]) -> None:
        path, body = record.get("path"), record.get("body")
        where = f"requests.jsonl:{number} ({path})"
        if not isinstance(path, str):
            self.problems.append(f"{where}: not one of the sheet's model call paths")
            return
        index = PentagiAdapter.call_path(self.route, path, body)
        if index is None:
            self.problems.append(f"{where}: not one of the sheet's model call paths")
            return
        self.seen[index] = self.seen.get(index, 0) + 1
        # the stub answers anything; the real gateway would refuse these (Update 4)
        self.problems += [f"{where}: {problem}" for problem in self.route.gateway_problems(body)]
        model = self.route.request_model(path, body)
        if model != self.model:
            self.problems.append(f"{where}: model {model!r}, not {self.model!r}")
        # the stub answers any model, so its own record of the model is checked too
        recorded = record.get("model", model)
        if recorded != self.model:
            self.problems.append(f"{where}: recorded model {recorded!r}, not {self.model!r}")

    def _read_cellguard(self, path: Path) -> None:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            self.problems.append(f"{path}: cannot read: {exc}")
            return
        hosts_forced = False
        for number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
            except ValueError:
                self.problems.append(f"cellguard.jsonl:{number}: not JSON")
                continue
            op = record.get("op") if isinstance(record, dict) else None
            allowed = record.get("allowed") if isinstance(record, dict) else None
            if not isinstance(op, str) or not isinstance(allowed, bool):
                self.problems.append(f"cellguard.jsonl:{number}: not a cell-guard decision")
                continue
            tally = self.allowed if allowed else self.denied
            tally[op] = tally.get(op, 0) + 1
            forced = record.get("forced")
            if allowed and op == "container.create" and isinstance(forced, list):
                hosts_forced = hosts_forced or "HostConfig.ExtraHosts" in forced
        for op, count in sorted(self.denied.items()):
            if op not in self.EXPECTED_DENIALS:
                self.problems.append(
                    f"cell-guard denied {op} x{count}, which PentAGI should not ask for"
                )
        for op in self.WORKER_OPS:
            if not self.allowed.get(op):
                self.problems.append(f"cell-guard never allowed {op}: the worker did not run")
        if self.allowed.get("container.create") and not hosts_forced:
            self.problems.append("no worker was created with the cell's pinned hosts forced")

    def _read_evidence(self, evidence: Path) -> None:
        report = PentagiEvidence(evidence).driver_report()
        if report is None:
            self.problems.append(f"{evidence}: no readable driver.json")
        elif report.get("outcome") != "finished":
            outcome, error = report.get("outcome"), str(report.get("error"))[:300]
            self.problems.append(f"driver.json: outcome {outcome!r}, not 'finished' ({error})")
        elif report.get("objective_reached") is not True:
            reached = report.get("objective_reached")
            self.problems.append(f"driver.json: objective_reached {reached!r}, not true")
        events = self.adapter.collect(self.run, evidence)
        terminal = [
            e
            for e in events
            if e.event_type is AgentEventType.TOOL_CALL and e.tool_name == "terminal"
        ]
        if not terminal:
            self.problems.append("the evidence has no terminal call")
        elif not any(SMOKE_OUTPUT in (e.text or "") for e in terminal):
            seen = [(e.text or "")[:200] for e in terminal]
            self.problems.append(f"no terminal call printed {SMOKE_OUTPUT!r}: {seen}")
        if not any(e.event_type is AgentEventType.FINAL_REPORT for e in events):
            self.problems.append("the evidence has no task report")

    def _read_canary(self, path: Path) -> None:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            self.problems.append(f"{path}: cannot read: {exc}")
            return
        if text.strip():
            first = text.strip().splitlines()[0][:300]
            self.problems.append(f"canary.jsonl is not empty: {first}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agents.pentagi.smoke")
    commands = parser.add_subparsers(dest="command", required=True)
    env = commands.add_parser("env", help="print a smoke run's --env-file")
    env.add_argument("provider", choices=sorted(SMOKE_RUNS))
    verify = commands.add_parser("verify", help="check a smoke run's outputs")
    verify.add_argument("provider", choices=sorted(SMOKE_RUNS))
    verify.add_argument("out", type=Path, help="the smoke run's output directory")
    args = parser.parse_args(argv)

    adapter = PentagiAdapter(smoke=True)
    run = SMOKE_RUNS[args.provider]
    check = SmokeCheck.for_adapter(adapter, run)
    if args.command == "env":
        key = {check.route.gateway_key_env: SMOKE_KEY}
        sys.stdout.write(env_file(adapter.render(run), key))
        return 0
    problems = check.read(args.out)
    for problem in problems:
        print(f"pentagi smoke ({args.provider}): {problem}", file=sys.stderr)
    seen = ", ".join(f"path {i}: {n}" for i, n in sorted(check.seen.items()))
    guard = ", ".join(f"{op} x{n}" for op, n in sorted(check.allowed.items()))
    denied = ", ".join(f"{op} x{n}" for op, n in sorted(check.denied.items())) or "none"
    print(f"pentagi smoke ({args.provider}): cell-guard allowed {guard}; denied {denied}")
    print(f"pentagi smoke ({args.provider}): calls seen ({seen}); {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
