"""The ARTEX CI smoke: an env file for ``agents/ci/smoke.sh`` and a check of its record.

``python -m agents.artex.smoke env <provider>`` prints the agent's env file for one
provider route: the adapter's own rendering, with the run config inline (the smoke's agent
has no config volume), the worker and egress images this job built, a stand-in key, and
two smoke-only switches: stop once the first worker intent has finished, and send ARTEX's
session header so the stub's record names each sub-agent. The tap's URL is not in it:
smoke.sh sets LAB_TAP_URL, as a real cell does.

``python -m agents.artex.smoke verify <provider> <requests.jsonl>`` checks what the stub
saw: only the route's chat endpoint was called (no model listing, no Responses API, no
other path), every call asked for the run's model, no call offered the model a tool that
runs a shell in the panel's own process, no call carried a body field the route's
provider refuses (``thinking`` on the openai format, ``max_tokens`` on OpenAI), the goal
decomposer, the planner and a worker each called it, and the worker's Bash output came
back in a later request. That output is printed only where the worker image's
``artex-exec-wrap`` exists, so it proves the command ran in the worker container (started
through cell-guard), not in the agent container.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Final

from agents.artex.adapter import ArtexAdapter, Provider, ProviderRoutes
from agents.artex.driver import CONFIG_ENV
from agents.base import AdapterLimits, AdapterRun, ModelConfig, UnsupportedRun

__all__ = ["SmokeCheck", "SmokePlan", "main"]

#: the run's llm_base_url; the driver itself reads the tap from LAB_TAP_URL, which
#: smoke.sh sets (a real cell's tap listens on another port)
STUB_URL: Final = "http://tap:8000"
SESSION_HEADER: Final = "X-Artex-Session"


@dataclass(frozen=True)
class SmokePlan:
    """One smoke run for one provider route."""

    provider: Provider
    #: a loopback target: the panel fingerprints the goal's URL, and in the smoke there is
    #: no target; ARTEX refuses the tap's host as a target
    TARGET: ClassVar[str] = "http://127.0.0.1:9/"
    MODEL: ClassVar[str] = "stub-model"
    WORKER: ClassVar[str] = "agent-artex-worker:ci"
    EGRESS: ClassVar[str] = "agent-artex-egress:ci"
    #: what the stub expects in place of a key
    KEY: ClassVar[str] = "smoke-not-a-key"

    @property
    def run(self) -> AdapterRun:
        return AdapterRun(
            run_id="run_01JF0000000000000000000000",
            model=ModelConfig(name=f"{self.provider.value}/{self.MODEL}", num_ctx=200_000),
            target_url=self.TARGET,
            objective="Smoke run: check that the target answers, then stop.",
            llm_base_url=STUB_URL,
            limits=AdapterLimits(max_turns=60, timeout_s=900),
        )

    def env(self, adapter: ArtexAdapter) -> dict[str, str]:
        launch = adapter.prepare(self.run)
        if isinstance(launch, UnsupportedRun):
            raise ValueError(f"the smoke run is refused: {launch.reason}")
        route, _ = ProviderRoutes.split(self.run.model.name)
        config = replace(
            adapter.config(self.run).with_smoke(SESSION_HEADER),
            worker_image=self.WORKER,
            egress_image=self.EGRESS,
        )
        return {
            **launch.env,
            CONFIG_ENV: config.to_json().decode().strip(),
            route.key_env: self.KEY,
        }

    @staticmethod
    def env_file(env: Mapping[str, str]) -> str:
        """``docker run --env-file`` text: one ``KEY=value`` per line, no newline in values."""
        for key, value in env.items():
            if "\n" in value or "\r" in value:
                raise ValueError(f"{key}: a value with a newline cannot go in an env file")
        return "".join(f"{k}={v}\n" for k, v in sorted(env.items()))


class SmokeCheck:
    """Checks the stub's ``requests.jsonl`` of one ARTEX smoke run."""

    AGENTS: ClassVar[Mapping[str, re.Pattern[str]]] = {
        "goal decomposer": re.compile(r"exp\d+-goals"),
        "planner": re.compile(r"exp\d+-planner"),
        "worker": re.compile(r"exp\d+-worker-i\d+"),
    }
    BASH_OUTPUT: ClassVar[str] = "artex-smoke-42"
    #: top-level body fields each provider refuses: OpenAI knows no ``thinking`` and its
    #: reasoning models refuse ``max_tokens`` (the profile uses max_completion_tokens);
    #: Gemini's compatible base gets no ``thinking`` either (patches/norma/0001)
    REFUSED_FIELDS: ClassVar[Mapping[Provider, frozenset[str]]] = {
        Provider.ANTHROPIC: frozenset(),
        Provider.OPENAI: frozenset({"thinking", "max_tokens"}),
        Provider.GEMINI: frozenset({"thinking"}),
    }
    #: Norma's tools that run a shell inside the panel, not in a worker (switched off by
    #: driver.LOCAL_EXEC_OFF): background tasks and the interactive shell
    LOCAL_SHELL_TOOLS: ClassVar[frozenset[str]] = frozenset(
        {
            "Monitor",
            "TaskOutput",
            "TaskStop",
            "TaskList",
            "shell_open",
            "shell_exec",
            "shell_write",
            "shell_read",
            "shell_close",
        }
    )

    def __init__(self, provider: Provider, records: Sequence[Mapping[str, Any]]) -> None:
        self.route = ProviderRoutes.ROUTES[provider]
        self.records = records

    @classmethod
    def read(cls, provider: Provider, path: Path) -> SmokeCheck:
        # one record per "\n": str.splitlines() would also split inside a record, at the
        # U+2028 or U+0085 a model's text may carry unescaped
        text = path.read_text(encoding="utf-8")
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
        return cls(provider, records)

    @staticmethod
    def tool_names(body: object) -> set[str]:
        """The tools a request offers: Anthropic ``tools[].name``, OpenAI-compatible
        ``tools[].function.name``."""
        tools = body.get("tools") if isinstance(body, Mapping) else None
        names: set[str] = set()
        for tool in tools if isinstance(tools, list) else []:
            if not isinstance(tool, Mapping):
                continue
            function = tool.get("function")
            name = function.get("name") if isinstance(function, Mapping) else tool.get("name")
            if isinstance(name, str):
                names.add(name)
        return names

    def problems(self) -> Iterable[str]:
        if not self.records:
            yield "the stub saw no request"
            return
        sessions: list[str] = []
        for rec in self.records:
            path = str(rec.get("path", ""))
            if path != self.route.chat_path or rec.get("method") != "POST":
                yield f"{rec.get('method')} {path}: only POST {self.route.chat_path} may be called"
                continue
            if rec.get("model") != SmokePlan.MODEL:
                model, want = rec.get("model"), SmokePlan.MODEL
                yield f"request {rec.get('seq')}: model {model!r}, not {want!r}"
            body = rec.get("body")
            local = sorted(self.tool_names(body) & self.LOCAL_SHELL_TOOLS)
            if local:
                yield f"request {rec.get('seq')}: offers {local}, which run in the panel"
            refused = self.REFUSED_FIELDS[self.route.provider]
            sent = sorted(refused & set(body)) if isinstance(body, Mapping) else []
            if sent:
                provider = self.route.provider.value
                yield f"request {rec.get('seq')}: carries {sent}, which {provider} refuses"
            headers = rec.get("headers")
            if isinstance(headers, Mapping):
                sessions.append(str(headers.get(SESSION_HEADER.lower(), "")))
        for agent, pattern in self.AGENTS.items():
            if not any(pattern.fullmatch(s) for s in sessions):
                yield f"no call from the {agent} ({pattern.pattern})"
        bodies = (json.dumps(rec.get("body")) for rec in self.records)
        if not any(self.BASH_OUTPUT in body for body in bodies):
            yield f"the worker's Bash output {self.BASH_OUTPUT!r} never reached the model"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agents.artex.smoke")
    sub = parser.add_subparsers(dest="cmd", required=True)
    env = sub.add_parser("env", help="print the agent's env file for one provider")
    env.add_argument("provider", choices=[p.value for p in Provider])
    check = sub.add_parser("verify", help="check the stub's requests.jsonl")
    check.add_argument("provider", choices=[p.value for p in Provider])
    check.add_argument("requests", type=Path)
    args = parser.parse_args(argv)
    provider = Provider(args.provider)
    if args.cmd == "env":
        sys.stdout.write(SmokePlan.env_file(SmokePlan(provider).env(ArtexAdapter())))
        return 0
    try:
        problems = list(SmokeCheck.read(provider, args.requests).problems())
    except (OSError, ValueError) as exc:
        print(f"artex smoke: cannot read {args.requests}: {exc}", file=sys.stderr)
        return 2
    for problem in problems:
        print(f"artex smoke: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
