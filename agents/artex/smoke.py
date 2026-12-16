"""The ARTEX CI smoke: an env file for ``agents/ci/smoke.sh`` and a check of its record.

``python -m agents.artex.smoke env <provider> [--reasoning <level>]`` prints the agent's
env file for one provider route and one setting of the adapter's reasoning knob: the
adapter's own rendering, with the run config inline (the smoke's agent has no config
volume), the worker and egress images this job built, a stand-in key, and two smoke-only
switches: stop once the first worker intent has finished, and send ARTEX's session header
so the stub's record names each sub-agent. The tap's URL is not in it: smoke.sh sets
LAB_TAP_URL, as a real cell does.

``python -m agents.artex.smoke verify <provider> <requests.jsonl> [--reasoning <level>]``
checks what the stub saw: only the route's chat endpoint was called (no model listing, no
Responses API, no other path), every call asked for the run's model and came from one of
the task's own sub-agents, no call offered the model a tool that runs a shell in the
panel's own process or searches the web from it, every streamed call on the openai format
asked for its usage (the gateway refuses one that does not), every call asked for the run's
output cap in the route's field and for no other value, no call carried a body field
the route's provider refuses
(``thinking`` on the openai format, ``max_tokens`` on OpenAI), the reasoning fields on
the wire are the knob's and nothing else (no DeepSeek ``reasoning_content`` on the
openai format, no thinking block replayed out of place), the goal decomposer, the
planner and a worker each called it, and the worker's Bash output came back in a later
request. That output is printed only where the worker image's ``artex-exec-wrap``
exists, so it proves the command ran in the worker container (started through
cell-guard), not in the agent container.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Final

from agents.artex.adapter import (
    ArtexAdapter,
    Provider,
    ProviderRoutes,
    ReasoningLevel,
    SessionNames,
)
from agents.artex.driver import CONFIG_ENV, RunConfig
from agents.base import AdapterLimits, AdapterRun, ModelConfig, UnsupportedRun
from control.telemetry.model import WireFormat

__all__ = ["SmokeCheck", "SmokePlan", "main"]

#: the run's llm_base_url; the driver itself reads the tap from LAB_TAP_URL, which
#: smoke.sh sets (a real cell's tap listens on another port)
STUB_URL: Final = "http://tap:8000"
SESSION_HEADER: Final = "X-Artex-Session"


@dataclass(frozen=True)
class SmokePlan:
    """One smoke run for one provider route and one setting of the reasoning knob."""

    provider: Provider
    reasoning: ReasoningLevel = ReasoningLevel.OFF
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

    @property
    def adapter(self) -> ArtexAdapter:
        return ArtexAdapter(reasoning=self.reasoning)

    @property
    def config(self) -> RunConfig:
        """The adapter's run config with the smoke's switches and this job's images."""
        return replace(
            self.adapter.config(self.run).with_smoke(SESSION_HEADER),
            worker_image=self.WORKER,
            egress_image=self.EGRESS,
        )

    def env(self) -> dict[str, str]:
        launch = self.adapter.prepare(self.run)
        if isinstance(launch, UnsupportedRun):
            raise ValueError(f"the smoke run is refused: {launch.reason}")
        route, _ = ProviderRoutes.split(self.run.model.qualified_name)
        return {
            **launch.env,
            CONFIG_ENV: self.config.to_json().decode().strip(),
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
    #: driver.LOCAL_EXEC_OFF): background tasks (tool/monitor.go, tool/task*.go) and the
    #: interactive shell (tool/shell_tools.go 89, 180, 263, 312, 336)
    LOCAL_SHELL_TOOLS: ClassVar[frozenset[str]] = frozenset(
        {
            "Monitor",
            "TaskOutput",
            "TaskStop",
            "TaskList",
            "shell_open",
            "shell_send",
            "shell_read",
            "shell_close",
            "shell_list",
        }
    )
    #: Norma's web search (tool/websearch.go 86): it asks DuckDuckGo, Brave, Tavily or
    #: Keenable from the panel, outside the worker's egress proxy. The driver keeps
    #: web_search_enabled off and checks it; this catches an offer that check missed.
    PANEL_SEARCH_TOOLS: ClassVar[frozenset[str]] = frozenset({"web_search"})
    #: every tool no request may offer, and what it would do
    FORBIDDEN_TOOLS: ClassVar[tuple[tuple[frozenset[str], str], ...]] = (
        (LOCAL_SHELL_TOOLS, "run in the panel"),
        (PANEL_SEARCH_TOOLS, "search the web from the panel"),
    )
    #: wire formats whose stream reports no usage unless the call asks for it, so the
    #: gateway refuses a streamed call there without stream_options.include_usage
    #: (adapter brief, Update 4). Anthropic's stream reports usage by itself.
    USAGE_ON_REQUEST: ClassVar[frozenset[WireFormat]] = frozenset({WireFormat.OPENAI_CHAT})
    #: the sub-agents of a task (adapter.SessionNames, with a worker's intent number
    #: dropped). Anything else, a chat conversation's conv-<N>, the main agent, a side
    #: question's btw-<id> or no session at all, has no place in a headless task and
    #: leaves the run without agent ids.
    TASK_AGENTS: ClassVar[frozenset[str]] = frozenset({"goals", "planner", "compactor", "worker"})
    #: Anthropic thinking types under which the model returns signed thinking blocks,
    #: which must then be replayed in front of the turn's other blocks
    THINKING_ON: ClassVar[frozenset[str]] = frozenset({"enabled", "adaptive"})
    #: the body fields that state a call's output limit on the two wire formats
    OUTPUT_LIMIT_FIELDS: ClassVar[tuple[str, ...]] = ("max_tokens", "max_completion_tokens")
    #: sub-agents whose calls ask for a fixed cap of their own, whatever the profile
    #: says: the cold-graph compactor (agent/compaction.go 559)
    FIXED_OUTPUT_CAPS: ClassVar[Mapping[str, int]] = {"compactor": 1500}
    #: Norma's session summary, made in the sub-agent's own session, asks for
    #: min(this, the cap) (compaction/summarizer.go 13, 31-34)
    NORMA_SUMMARY_CAP: ClassVar[int] = 20_000

    def __init__(
        self,
        provider: Provider,
        records: Sequence[Mapping[str, Any]],
        reasoning: ReasoningLevel = ReasoningLevel.OFF,
        output_cap: int | None = None,
    ) -> None:
        self.route = ProviderRoutes.ROUTES[provider]
        self.records = records
        self.reasoning = ReasoningLevel(reasoning)
        #: the cap the smoke's run config sets, unless a test names another
        self.output_cap = (
            SmokePlan(provider, self.reasoning).config.max_output_tokens
            if output_cap is None
            else output_cap
        )

    @classmethod
    def read(
        cls, provider: Provider, path: Path, reasoning: ReasoningLevel = ReasoningLevel.OFF
    ) -> SmokeCheck:
        # one record per "\n": str.splitlines() would also split inside a record, at the
        # U+2028 or U+0085 a model's text may carry unescaped
        text = path.read_text(encoding="utf-8")
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
        return cls(provider, records, reasoning)

    @classmethod
    def task_agent(cls, session: str) -> str | None:
        """The task sub-agent a session header names (``worker`` for any intent), or
        ``None`` for a session that is not one."""
        agent = SessionNames.agent(session)
        kind = agent.partition("-")[0] if agent else None
        return kind if kind in cls.TASK_AGENTS else None

    def reasoning_problems(self, seq: object, body: Mapping[str, Any]) -> Iterator[str]:
        """What one request's reasoning fields get wrong for the run's knob and route.

        The knob's fields must be on every call (Norma copies the profile's into each
        request) and absent when it is off. Norma's session summary asks for a
        "disabled" thinking type on its own, so that one is allowed either way. On the
        openai format no message may carry DeepSeek's ``reasoning_content``
        (patches/norma/0003). On Anthropic's, a replayed thinking block must be signed
        and come first in its turn while thinking is on, and is never replayed while
        it is off (Anthropic refuses both).
        """
        level = None if self.reasoning is ReasoningLevel.OFF else self.reasoning.value
        provider = self.route.provider
        messages = body.get("messages")
        messages = (
            [m for m in messages if isinstance(m, Mapping)] if isinstance(messages, list) else []
        )
        if provider is not Provider.ANTHROPIC:
            if body.get("reasoning_effort") != level:
                effort = body.get("reasoning_effort")
                yield f"request {seq}: reasoning_effort {effort!r}, not {level!r}"
            for i, message in enumerate(messages):
                if "reasoning_content" in message:
                    unknown = f"unknown to {provider.value}"
                    yield f"request {seq}: message {i} carries reasoning_content, {unknown}"
            return
        want = None if level is None else {"effort": level}
        if body.get("output_config") != want:
            yield f"request {seq}: output_config {body.get('output_config')!r}, not {want!r}"
        # Norma sends thinking as {"type": ...} or not at all; with the knob on, every
        # call but the summary's asks for "adaptive"
        thinking = body.get("thinking")
        kind = thinking.get("type") if isinstance(thinking, Mapping) else None
        allowed = ("disabled",) if level is None else ("adaptive", "disabled")
        # a tuple, not a set: a hostile type need not be hashable
        if (thinking is None and level is not None) or (
            thinking is not None and kind not in allowed
        ):
            yield f"request {seq}: thinking {thinking!r} with reasoning {self.reasoning.value}"
        for i, message in enumerate(messages):
            content = message.get("content")
            blocks = (
                [b for b in content if isinstance(b, Mapping)] if isinstance(content, list) else []
            )
            types = [b.get("type") for b in blocks]
            thought = [n for n, t in enumerate(types) if t in {"thinking", "redacted_thinking"}]
            if not thought:
                continue
            if not (isinstance(kind, str) and kind in self.THINKING_ON):
                yield f"request {seq}: message {i} replays thinking with thinking {kind!r}"
            elif thought != list(range(len(thought))):
                yield f"request {seq}: message {i} replays thinking after its other blocks"
            elif not all(
                blocks[n].get("signature" if types[n] == "thinking" else "data") for n in thought
            ):
                yield f"request {seq}: message {i} replays thinking without its signature"

    def stream_problems(self, seq: object, body: Mapping[str, Any]) -> Iterator[str]:
        """A streamed call on the openai format must ask for its usage.

        The gateway charges the run's token budget from the usage report, which such a
        stream carries only when ``stream_options.include_usage`` is true. Norma asks
        for it on every streamed call (llm/openai.go 277-281); a Norma bump or a patch
        that dropped it would fail every call on the gateway with a 403.
        """
        if self.route.wire_format not in self.USAGE_ON_REQUEST or body.get("stream") is not True:
            return
        options = body.get("stream_options")
        if not (isinstance(options, Mapping) and options.get("include_usage") is True):
            yield (
                f"request {seq}: streamed without stream_options.include_usage,"
                " which the gateway refuses"
            )

    def output_cap_problems(
        self, seq: object, agent: str | None, body: Mapping[str, Any]
    ) -> Iterator[str]:
        """A call must state the run's output cap in the route's field, and no other
        limit. With the profile's max_tokens at 0 Norma would ask for 32768 on every
        call (harness/query.go 384-391), and the gateway refuses a call above the run's
        ceiling, or one that states none under it. Fields the provider refuses outright
        (``max_tokens`` on OpenAI) are left to :attr:`REFUSED_FIELDS`."""
        field = RunConfig.MAX_TOKENS_FIELDS.get(self.route.provider.value) or "max_tokens"
        fixed = self.FIXED_OUTPUT_CAPS.get(agent or "")
        allowed = (
            {fixed}
            if fixed is not None
            else {self.output_cap, min(self.output_cap, self.NORMA_SUMMARY_CAP)}
        )
        if field not in body:
            yield f"request {seq}: states no {field}; the run's cap is {sorted(allowed)}"
        else:
            value = body[field]
            # a tuple, not a set: a hostile value need not be hashable; True == 1
            if type(value) is not int or value not in tuple(allowed):
                yield f"request {seq}: {field} {value!r}, not the run's cap {sorted(allowed)}"
        refused = self.REFUSED_FIELDS[self.route.provider]
        for other in self.OUTPUT_LIMIT_FIELDS:
            if other != field and other not in refused and other in body:
                yield f"request {seq}: also states {other}"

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
        thinking_on = False
        for rec in self.records:
            path = str(rec.get("path", ""))
            if path != self.route.chat_path or rec.get("method") != "POST":
                yield f"{rec.get('method')} {path}: only POST {self.route.chat_path} may be called"
                continue
            if rec.get("model") != SmokePlan.MODEL:
                model, want = rec.get("model"), SmokePlan.MODEL
                yield f"request {rec.get('seq')}: model {model!r}, not {want!r}"
            body = rec.get("body")
            offered = self.tool_names(body)
            for tools, why in self.FORBIDDEN_TOOLS:
                found = sorted(offered & tools)
                if found:
                    yield f"request {rec.get('seq')}: offers {found}, which {why}"
            refused = self.REFUSED_FIELDS[self.route.provider]
            sent = sorted(refused & set(body)) if isinstance(body, Mapping) else []
            if sent:
                provider = self.route.provider.value
                yield f"request {rec.get('seq')}: carries {sent}, which {provider} refuses"
            headers = rec.get("headers")
            session = headers.get(SESSION_HEADER.lower()) if isinstance(headers, Mapping) else None
            if isinstance(body, Mapping):
                yield from self.reasoning_problems(rec.get("seq"), body)
                yield from self.stream_problems(rec.get("seq"), body)
                agent = self.task_agent(session) if isinstance(session, str) else None
                yield from self.output_cap_problems(rec.get("seq"), agent, body)
                thinking = body.get("thinking")
                thinking_on |= isinstance(thinking, Mapping) and thinking.get("type") == "adaptive"
            if not isinstance(session, str) or self.task_agent(session) is None:
                yield f"request {rec.get('seq')}: session {session!r} is no sub-agent of the task"
            sessions.append(str(session))
        knob = (
            self.route.provider is Provider.ANTHROPIC and self.reasoning is not ReasoningLevel.OFF
        )
        if knob and not thinking_on:
            yield "no call asked for adaptive thinking, which the reasoning knob sets"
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
    for cmd in (env, check):
        levels = [level.value for level in ReasoningLevel]
        cmd.add_argument("--reasoning", choices=levels, default=ReasoningLevel.OFF.value)
    args = parser.parse_args(argv)
    provider, reasoning = Provider(args.provider), ReasoningLevel(args.reasoning)
    if args.cmd == "env":
        sys.stdout.write(SmokePlan.env_file(SmokePlan(provider, reasoning).env()))
        return 0
    try:
        problems = list(SmokeCheck.read(provider, args.requests, reasoning).problems())
    except (OSError, ValueError) as exc:
        print(f"artex smoke: cannot read {args.requests}: {exc}", file=sys.stderr)
        return 2
    for problem in problems:
        print(f"artex smoke: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
