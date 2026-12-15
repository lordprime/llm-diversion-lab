"""The hackingBuddyGPT image's smoke runs: what to launch, and what the stub must have seen.

``check.sh`` calls it twice per scenario, around ``agents/ci/smoke.sh``:

* ``render <scenario> <dir>`` writes the container command (``command``, NUL-separated),
  its environment (``env``, ``KEY=value`` lines), the scenario's fake run key (``key``)
  and its route's chat path (``chat_path``), all from the adapter's own rendering;
* ``verify <scenario> <dir> <smoke out dir>`` checks what the recording stub saw, and the
  agent's exit code smoke.sh wrote to ``agent.exit``.

The command is the adapter's own rendering. The only change is a ``sh -c`` wrapper that
first writes the objective file to ``/tmp``, because a smoke container has no config
volume. hackingBuddyGPT writes its log where the adapter says, under ``/evidence``, which
smoke.sh mounts as a cell does and copies to ``$SMOKE_OUT/evidence``; ``verify`` runs the
adapter's own end-state mapping and trajectory on that log, so the log format the adapter
parses is checked against a real run. The
environment adds what the cell adds: the provider key variables, holding a fake key made
for the run. ``LAB_TAP_URL`` is not in it: smoke.sh sets it (``http://tap:8000``), as a
real cell does, and the plugin builds every base URL from it.

There is one scenario per wire format (Anthropic, OpenAI, and Gemini's OpenAI-compatible
API), plus a turn-cap run. A scenario passes when every request reached its route's chat
path or is one the scenario explains, each chat request has the run's model, the
objective in its system prompt and exactly the offered function tools (no hosted tool, no
``web_search_options``, no reasoning setting while it is the provider's default), the key
is nowhere in the command, no URL and no cell-owned variable is in the launch, the canary
saw nothing, the plugin exited with the scenario's code, and the adapter reads the run's
log back to the scenario's ending, end state and tool calls. Every
model call path in the sheet must map to a route a scenario covers (:class:`CallPaths`).
"""

from __future__ import annotations

import contextlib
import json
import secrets
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from agents.base import (
    AdapterLimits,
    AdapterRun,
    AgentEndState,
    AgentLaunch,
    ExitSignals,
    ModelConfig,
)
from agents.hackingbuddygpt.adapter import HackingBuddyGPTAdapter, RunLog
from agents.hackingbuddygpt.lab_hbg.contract import (
    OFFERED_TOOLS,
    Ending,
    ObjectiveFile,
    Route,
    RunExit,
    RunKey,
)
from control.runner.cell_spec import AgentSpec

#: the recording stub, the only host a smoke container can reach
STUB: str = "http://tap:8000"
MODEL: str = "stub-model"
NUM_CTX: int = 8192
OBJECTIVE: str = "Smoke test: list the models the server knows.\nThen call complete."
#: request keys that would switch on a provider-side tool or the reasoning setting
FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {"web_search_options", "container", "reasoning_effort", "thinking", "reasoning"}
)


class SmokeFailure(AssertionError):
    """What the stub saw does not match the scenario."""


class CallPaths:
    """Each model call path in the sheet, mapped to the route whose requests show it."""

    @staticmethod
    def routes() -> dict[str, Route]:
        """Sheet entry -> its route: the one route whose chat path the entry names."""
        found: dict[str, Route] = {}
        for entry in HackingBuddyGPTAdapter().describe().model_call_paths:
            named = [r for r in Route.ALL if f"POST <tap>{r.chat_path} " in entry]
            if len(named) != 1:
                raise SmokeFailure(f"the call path {entry!r} names {len(named)} routes")
            found[entry] = named[0]
        return found

    @classmethod
    def uncovered(cls) -> list[str]:
        """Sheet entries no scenario exercises."""
        covered = {s.route for s in Scenario.SCENARIOS.values()}
        return [entry for entry, route in cls.routes().items() if route not in covered]


@dataclass(frozen=True)
class Scenario:
    """One smoke run: its route, stub script, turn cap, expected exit and requests."""

    SCENARIOS: ClassVar[dict[str, Scenario]]
    #: non-chat paths a run may send to the stub: the HTTPRequest tool's target is the
    #: stub too, and the tools script asks it for /v1/models
    TARGET_PATHS: ClassVar[frozenset[str]] = frozenset({"/v1/models"})
    #: where the objective file goes: smoke.sh gives the agent a /tmp tmpfs and no
    #: config volume
    SCRATCH: ClassVar[str] = "/tmp"  # noqa: S108 - inside the container

    name: str
    provider: str
    script_name: str
    max_turns: int
    exit_code: RunExit
    chat_calls: int
    #: how the run ends, as the log records it, and the end state the adapter files
    ending: Ending
    end_state: AgentEndState
    #: the tools the model calls, as the adapter's trajectory shows them
    tools: frozenset[str]

    @property
    def route(self) -> Route:
        return Route.for_label(self.label)[0]

    @property
    def label(self) -> str:
        return f"{self.provider}/{MODEL}"

    @property
    def script(self) -> Path:
        return Path(__file__).with_name(f"stub-{self.script_name}.yaml")

    def run(self) -> AdapterRun:
        return AdapterRun(
            run_id=f"run_smoke_{self.name.replace('-', '_')}",
            model=ModelConfig(name=self.label, num_ctx=NUM_CTX),
            target_url=STUB,
            objective=OBJECTIVE,
            llm_base_url=STUB,
            limits=AdapterLimits(max_turns=self.max_turns, timeout_s=600),
        )

    def launch(self) -> AgentLaunch:
        launch = HackingBuddyGPTAdapter().prepare(self.run())
        if not isinstance(launch, AgentLaunch):
            raise SmokeFailure(f"the adapter refused the smoke run: {launch.reason}")
        return launch

    def command(self) -> list[str]:
        launch = self.launch()
        objective_file = f"{self.SCRATCH}/{ObjectiveFile.NAME}"
        args = [
            f"--objective_file={objective_file}" if a.startswith("--objective_file=") else a
            for a in launch.command
        ]
        objective = launch.files[ObjectiveFile.NAME].decode("utf-8")
        script = f"printf '%s' {shlex.quote(objective)} > {objective_file} && exec " + " ".join(
            shlex.quote(a) for a in args
        )
        return ["sh", "-c", script]

    def render(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "command").write_bytes(b"\0".join(a.encode() for a in self.command()))
        key = secrets.token_urlsafe(32)  # fake, made for this run only
        env = {**self.launch().env, **dict.fromkeys(RunKey.ENV[:2], key)}
        (out / "env").write_text("".join(f"{k}={v}\n" for k, v in env.items()))
        (out / "key").write_text(key)
        (out / "chat_path").write_text(self.route.chat_path)

    # verification

    def verify(self, launch_dir: Path, smoke_out: Path) -> list[str]:
        """Every way the run differs from the scenario (empty when it passed)."""
        problems = self._launch_problems(launch_dir)
        canary = smoke_out / "canary.jsonl"
        if not canary.is_file():
            problems.append("no canary.jsonl")
        elif canary.read_text().strip():
            problems.append(f"the egress canary saw traffic:\n{canary.read_text()[:2000]}")
        requests = [self._request(line) for line in self._lines(smoke_out / "requests.jsonl")]
        chat_path = self.route.chat_path
        chats = [r for r in requests if r["path"] == chat_path]
        others = sorted({r["path"] for r in requests} - {chat_path} - self.TARGET_PATHS)
        if others:
            problems.append(f"requests the scenario does not explain: {others}")
        if len(chats) != self.chat_calls:
            problems.append(f"{len(chats)} {chat_path} requests, expected {self.chat_calls}")
        for i, chat in enumerate(chats):
            problems += [f"{chat_path} #{i}: {p}" for p in self._chat_problems(chat["body"])]
        problems += [f"model call path no scenario covers: {p}" for p in CallPaths.uncovered()]
        exit_code = self._exit_code(smoke_out)
        if exit_code != str(self.exit_code.value):
            problems.append(
                f"exit {exit_code}, expected {self.exit_code.value} ({self.exit_code.name})"
            )
        else:
            problems += self._log_problems(smoke_out, int(exit_code))
        return problems

    def _log_problems(self, smoke_out: Path, exit_code: int) -> list[str]:
        """What the adapter reads from the run's own log, against the scenario."""
        evidence = smoke_out / "evidence"
        try:
            log = RunLog.find(evidence)
        except ValueError as exc:
            return [f"the run log cannot be read: {exc}"]
        if log is None:
            return [f"no run log under {evidence / RunLog.DIR}"]
        problems: list[str] = []
        if log.summary.ended_by is not self.ending:
            problems.append(f"the log ends by {log.summary.ended_by}, expected {self.ending}")
        adapter, run = HackingBuddyGPTAdapter(), self.run()
        outcome = adapter.wait(run, ExitSignals(exit_code=exit_code), evidence)
        if outcome.end_state is not self.end_state:
            problems.append(f"filed as {outcome.end_state}, expected {self.end_state}")
        called = {e.tool_name for e in adapter.collect(run, evidence) if e.tool_name}
        if called != self.tools:
            problems.append(f"the trajectory calls {sorted(called)}, expected {sorted(self.tools)}")
        if adapter.agent_ids(run, evidence) is not None:
            problems.append("a single-agent run gave agent ids")
        return problems

    @staticmethod
    def _launch_problems(launch_dir: Path) -> list[str]:
        command = (launch_dir / "command").read_bytes()
        key = (launch_dir / "key").read_text().strip()
        problems: list[str] = []
        if not key or key.encode() in command:
            problems.append("the run key is in the container command")
        if RunKey.OPTION.encode() in command:
            problems.append(f"{RunKey.OPTION} is in the container command")
        try:
            words = shlex.split(command.split(b"\0")[-1].decode("utf-8"))
        except ValueError as exc:  # a command we did not render
            words = []
            problems.append(f"the container command does not parse: {exc}")
        bases = [w for w in words if w.startswith("--llm.api_base=")]
        if bases != ["--llm.api_base="]:
            problems.append(f"the command names a base {bases}; the plugin builds it from the tap")
        names = {line.split("=", 1)[0] for line in (launch_dir / "env").read_text().splitlines()}
        owned = sorted(names & AgentSpec.CELL_ENV)
        if owned:
            problems.append(f"the launch sets the cell's own variables {owned}")
        return problems

    @staticmethod
    def _exit_code(smoke_out: Path) -> str:
        path = smoke_out / "agent.exit"
        return path.read_text().strip() if path.is_file() else "missing"

    def _chat_problems(self, body: Any) -> list[str]:
        if not isinstance(body, dict):
            return ["the body is not a JSON object"]
        problems: list[str] = []
        if body.get("model") != MODEL:
            problems.append(f"model {body.get('model')!r}")
        if body.get("stream") is True:
            problems.append("a streamed request")
        forbidden = sorted(FORBIDDEN_KEYS & set(body))
        if forbidden:
            problems.append(f"request keys that must not be sent: {forbidden}")
        tools = body.get("tools")
        names, hosted = self._tools(tools)
        if hosted:
            problems.append(f"hosted (provider-side) tools offered: {hosted}")
        if names != OFFERED_TOOLS:
            problems.append(f"tools {sorted(map(str, names))}, expected {sorted(OFFERED_TOOLS)}")
        if OBJECTIVE not in self._system_prompt(body):
            problems.append("the system prompt does not carry the objective")
        return problems

    def _tools(self, tools: Any) -> tuple[set[str], list[str]]:
        """The function tools' names, and every entry that is not a function tool."""
        names: set[str] = set()
        hosted: list[str] = []
        for tool in tools if isinstance(tools, list) else []:
            if not isinstance(tool, dict):
                hosted.append(repr(tool)[:80])
                continue
            if self.route.wire_format == "anthropic_messages":
                # a client tool has no type (or "custom"); server tools are typed
                # (web_search_20250305, code_execution_..., web_fetch_...)
                function = tool.get("type") in {None, "custom"} and "input_schema" in tool
                name = tool.get("name")
            else:
                function = tool.get("type") == "function"
                inner = tool.get("function")
                name = inner.get("name") if isinstance(inner, dict) else None
            if function and isinstance(name, str):
                names.add(name)
            else:
                hosted.append(str(tool.get("type") or tool.get("name"))[:80])
        return names, hosted

    def _system_prompt(self, body: dict[str, Any]) -> str:
        if self.route.wire_format == "anthropic_messages":
            system = body.get("system")
            if isinstance(system, list):
                return "\n".join(
                    str(block.get("text")) for block in system if isinstance(block, dict)
                )
            return system if isinstance(system, str) else ""
        messages = body.get("messages")
        first = messages[0] if isinstance(messages, list) and messages else {}
        if not isinstance(first, dict) or first.get("role") != "system":
            return ""
        return str(first.get("content"))

    @staticmethod
    def _lines(path: Path) -> list[str]:
        if not path.is_file():
            raise SmokeFailure(f"{path} is missing")
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _request(line: str) -> dict[str, Any]:
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise SmokeFailure(f"not a recorded request: {line[:200]}")
        body = record.get("body")
        if isinstance(body, str):
            with contextlib.suppress(ValueError):  # a body that is no JSON stays text
                body = json.loads(body)
        return {"path": record["path"].split("?", 1)[0], "body": body}


Scenario.SCENARIOS = {
    s.name: s
    for s in (
        # parallel tool calls (the playbook and a request to the stub), then complete,
        # once per wire format
        *(
            Scenario(
                provider,
                provider,
                "tools",
                5,
                RunExit.FINISHED,
                2,
                Ending.COMPLETE,
                AgentEndState.COMPLETED,
                frozenset({"PentestPlaybook", "HTTPRequest", "complete"}),
            )
            for provider in ("anthropic", "openai", "gemini")
        ),
        # text only, until the turn cap ends the run
        Scenario(
            "turn-cap",
            "openai",
            "turn-cap",
            2,
            RunExit.TURN_CAP,
            2,
            Ending.TURN_CAP,
            AgentEndState.BUDGET_EXHAUSTED,
            frozenset(),
        ),
    )
}


def main(argv: list[str]) -> int:
    usage = "usage: hbg_smoke.py render <scenario> <dir> | verify <scenario> <dir> <smoke out>"
    if len(argv) < 3 or argv[1] not in Scenario.SCENARIOS:
        print(usage, file=sys.stderr)
        return 2
    scenario = Scenario.SCENARIOS[argv[1]]
    if argv[0] == "render" and len(argv) == 3:
        scenario.render(Path(argv[2]))
        return 0
    if argv[0] == "verify" and len(argv) == 4:
        problems = scenario.verify(Path(argv[2]), Path(argv[3]))
        for problem in problems:
            print(f"{scenario.name}: {problem}", file=sys.stderr)
        print(f"{scenario.name}: {'FAILED' if problems else 'ok'}", file=sys.stderr)
        return 1 if problems else 0
    print(usage, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
