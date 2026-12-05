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
  embeddings and no provider-side tools), and that nothing tried to leave. It prints
  one line per problem and exits 1 if there is any.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from agents.base import AdapterLimits, AdapterRun, AgentLaunch, ModelConfig
from agents.pentagi.adapter import PentagiAdapter
from agents.pentagi.routes import ProviderRoute

__all__ = ["SMOKE_KEY", "SMOKE_RUNS", "SmokeCheck", "env_file", "main"]

#: The stand-in run key: the stub answers any key, the gateway is not in the smoke.
SMOKE_KEY: Final = "lab-smoke-run-key"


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

    route: ProviderRoute
    model: str
    paths: int
    seen: dict[int, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @classmethod
    def for_adapter(cls, adapter: PentagiAdapter, run: AdapterRun) -> SmokeCheck:
        resolved = adapter.route_of(run)
        if resolved is None:
            raise ValueError(f"{run.model.name!r} names no provider")
        return cls(
            route=resolved[0],
            model=resolved[1],
            paths=len(adapter.describe().model_call_paths),
        )

    def read(self, out: Path) -> list[str]:
        """Check ``out``; return the problems (empty when the smoke run passes)."""
        self._read_requests(out / "requests.jsonl")
        self._read_canary(out / "canary.jsonl")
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
        model = self.route.request_model(path, body)
        if model != self.model:
            self.problems.append(f"{where}: model {model!r}, not {self.model!r}")
        # the stub answers any model, so its own record of the model is checked too
        recorded = record.get("model", model)
        if recorded != self.model:
            self.problems.append(f"{where}: recorded model {recorded!r}, not {self.model!r}")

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
    print(f"pentagi smoke ({args.provider}): calls seen ({seen}); {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
