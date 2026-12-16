"""The hackingBuddyGPT adapter (DEVELOPMENT_PLAN §2.3).

One run is one container running the lab's use case (``lab_hbg``, baked into the image;
see its docs) with every setting on the command line, the objective in a file, and the
LiteLLM switches in the environment.

**Model route.** The run's model is named ``<provider>/<model id>`` (a bare id is
Anthropic's), and :class:`~.lab_hbg.contract.Route` turns it into hackingBuddyGPT's
``--llm.model`` and the plugin's ``--route``: LiteLLM's ``anthropic/`` route with the tap
as its base, or its ``openai/`` route with ``<tap>/v1`` for OpenAI and
``<tap>/v1beta/openai/`` (Gemini's OpenAI-compatible API) for Gemini. A provider with no
route makes the run unsupported.

**The base URL.** No URL is rendered. ``--llm.api_base`` is rendered empty, so neither the
environment nor a ``.env`` file can set it, and inside the container the plugin builds it
from the cell's ``LAB_TAP_URL`` (``http://tap:8080`` in a real cell, ``http://tap:8000`` in
a CI smoke run) and the route, and refuses to start without a tap
(``contract.Route.resolve``). The image's patch makes LiteLLM honour it, and the plugin
also sets the route's own base variable to it as a second guard. ``LAB_TAP_URL`` and the
cell's other variables (``AgentSpec.CELL_ENV``) are never in the adapter's environment.

**The key.** The adapter never sees the run key and never renders one: the cell sets the
provider key variables, and the plugin hands the key to hackingBuddyGPT's parser in
process (``contract.RunKey``), so it is in no argv and no file.

Command-line settings are used for everything because hackingBuddyGPT lets environment
variables and ``.env`` files set any option, and only the command line overrides both.

The framework's own record of the run is its log: one JSONL file of OpenTelemetry-style
spans (``utils/log_storage.py`` and ``utils/logging.py`` at the pinned commit), written to
``<evidence>/agent/hbg/``. :class:`RunLog` reads it for the end state and the trajectory,
in a streaming pass with a size cap. The run is a single agent, so
:meth:`Adapter.agent_ids` stays ``None``.

How a run ends, and where that is recorded:

========================  ==========  ===================  ==============================
the run                   exit code   end state            also recorded
========================  ==========  ===================  ==============================
``complete``              0           completed            final report ``ended_by``
``EndRun`` (gave up)      0           completed            final report ``ended_by``
turn cap                  3           budget_exhausted     final report ``ended_by``
another upstream limit    4           budget_exhausted     final report ``ended_by``
context overflow (400)    5           crashed              the exit code
any other exception       1           crashed              final report ``ended_by``
refused configuration     2           crashed              stderr, no log
last model call refused   0, 3, 4 or  refused (after       ``refused`` signal; the final
                          killed      budget, timeout)     report counts every refusal
========================  ==========  ===================  ==============================

A refusal followed by a crash (an exception, a context overflow, any other exit code)
stays ``crashed``: the run stopped on the exception, not on the refusal, which the final
report still counts.

**Unsupported models.** Besides a provider with no route, an OpenAI model that Chat
Completions cannot serve with function tools under the run's reasoning setting is
unsupported (``contract.Route.not_served_reason``): the Responses-only models, and gpt-5.4
and newer unless reasoning is ``none``. ``/v1/responses`` is not on the gateway's
allow-list, so every such run would otherwise crash on its first call.

The final report also counts the model calls at the end of the run that made no tool
call at all (``trailing_text_turns``), which is how a model that stops working and only
talks shows up, whatever ended the run.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, JsonValue, StrictStr, ValidationError

from agents.base import (
    Adapter,
    AdapterRun,
    AgentHost,
    AgentLaunch,
    ExitSignals,
    UnsupportedRun,
)
from agents.hackingbuddygpt.lab_hbg.contract import (
    OFFERED_TOOLS,
    USE_CASE_NAME,
    Ending,
    NotServed,
    ObjectiveFile,
    Reasoning,
    Refusal,
    Route,
    RunExit,
    ToolOutputCap,
)
from agents.scripted.agent import AGENT_STREAM
from control.core.models import AgentEvent, AgentEventType

__all__ = ["HackingBuddyGPTAdapter", "LogSpan", "RunLog", "RunSummary"]

# span attribute keys, from utils/log_storage.py at the pinned commit
_OPERATION: Final = "gen_ai.operation.name"
_OUTPUT_MESSAGES: Final = "gen_ai.output.messages"
_FINISH_REASONS: Final = "gen_ai.response.finish_reasons"
_REASONING: Final = "hackingbuddygpt.reasoning"
_TOOL_NAME: Final = "gen_ai.tool.name"
_TOOL_ARGUMENTS: Final = "gen_ai.tool.call.arguments"
_TOOL_RESULT: Final = "hackingbuddygpt.tool.result"
_MESSAGE_ROLE: Final = "hackingbuddygpt.message.role"
_RUN_STATE: Final = "hackingbuddygpt.run.state"
#: what upstream's run_capability_json returns when a tool call's arguments do not parse
#: or the tool raises (capability.py at the pinned commit)
_TOOL_EXCEPTION: Final = "EXCEPTION: "
#: the status message upstream logs for a tool call it cannot even look up (agents.py)
_TOOL_CALL_ERROR: Final = "Error during tool call "


class LogSpan(BaseModel):
    """One line of hackingBuddyGPT's run log (``Span`` in ``utils/log_storage.py``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: StrictStr
    span_id: StrictStr
    parent_span_id: StrictStr | None
    name: StrictStr
    kind: StrictStr
    start_time: StrictStr
    end_time: StrictStr | None
    attributes: dict[str, JsonValue]
    status: dict[str, StrictStr]

    @property
    def operation(self) -> str | None:
        value = self.attributes.get(_OPERATION)
        return value if isinstance(value, str) else None

    def text(self, key: str) -> str:
        """A string attribute, or "" when it is missing or not a string."""
        value = self.attributes.get(key)
        return value if isinstance(value, str) else ""

    @property
    def output_text(self) -> str:
        """The text parts of the span's output messages, joined."""
        texts: list[str] = []
        messages = self.attributes.get(_OUTPUT_MESSAGES)
        for message in messages if isinstance(messages, list) else []:
            parts = message.get("parts") if isinstance(message, dict) else None
            for part in parts if isinstance(parts, list) else []:
                content = part.get("content") if isinstance(part, dict) else None
                if isinstance(content, str):
                    texts.append(content)
        return "\n".join(texts)

    @property
    def finish_reasons(self) -> tuple[str, ...]:
        value = self.attributes.get(_FINISH_REASONS)
        return tuple(v for v in value if isinstance(v, str)) if isinstance(value, list) else ()

    @property
    def is_status(self) -> bool:
        return self.name == "message" and self.text(_MESSAGE_ROLE) == "status"

    @property
    def is_run_end(self) -> bool:
        """The run span as upstream writes it a second time, at the end of the run."""
        return self.parent_span_id is None and self.end_time is not None

    @property
    def timestamp(self) -> datetime:
        """When the span ended (or started, if it never ended), as an aware time.

        Upstream writes ``datetime.now().isoformat()``: local time without a zone. The
        agent container runs with no ``TZ``, so that is UTC.
        """
        raw = self.end_time or self.start_time
        try:
            moment = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"span {self.span_id}: bad timestamp {raw!r}") from exc
        return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


class RunSummary:
    """What one pass over the log keeps about the run: a few counts, never the spans.

    Spans arrive in the order upstream wrote them: a ``chat`` span per model call, then
    an ``execute_tool`` span per tool call it made, then any status messages of that
    round (the plugin's refusal line among them).
    """

    #: Assistant text that is a tool call written out instead of made: a JSON object
    #: naming one of the offered tools, or a ``<tool_call>`` tag (Hermes/Qwen style).
    TEXT_TOOL_CALL: ClassVar[re.Pattern[str]] = re.compile(
        r"<tool_call>|\"name\"\s*:\s*\"(?:"
        + "|".join(sorted(re.escape(t) for t in OFFERED_TOOLS))
        + r")\""
    )

    def __init__(self) -> None:
        self.chats = 0
        #: the run state upstream logged at the end, or None if the run never ended
        self.final_state: str | None = None
        #: model calls refused (finish reason or the plugin's refusal line)
        self.refusals = 0
        self.last_chat_refused = False
        #: the model calls at the end of the run that made no tool call at all
        self.trailing_text_turns = 0
        self.tool_ran = False
        self.tool_failed = False
        self.unknown_tool = False
        self.tool_as_text = False
        self._in_turn = False
        self._turn_called_a_tool = False

    def add(self, span: LogSpan) -> None:
        if span.operation == "chat":
            self._close_turn()
            self.chats += 1
            self._in_turn = True
            self._turn_called_a_tool = False
            self.last_chat_refused = bool(Refusal.FINISH_REASONS & set(span.finish_reasons))
            if self.last_chat_refused:
                self.refusals += 1
            self.tool_as_text |= bool(self.TEXT_TOOL_CALL.search(span.output_text))
        elif span.operation == "execute_tool":
            self._turn_called_a_tool = True
            if span.text(_TOOL_RESULT).startswith(_TOOL_EXCEPTION):
                self.tool_failed = True
            else:
                self.tool_ran = True
        elif span.is_status:
            text = span.output_text
            if text.startswith(_TOOL_CALL_ERROR):
                self.unknown_tool = True
                self._turn_called_a_tool = True
            elif Refusal.is_marker(text) and self._in_turn and not self.last_chat_refused:
                self.last_chat_refused = True
                self.refusals += 1
        elif span.is_run_end:
            self.final_state = span.text(_RUN_STATE) or None

    def finish(self) -> RunSummary:
        self._close_turn()
        return self

    def _close_turn(self) -> None:
        if self._in_turn:
            self.trailing_text_turns = (
                0 if self._turn_called_a_tool else self.trailing_text_turns + 1
            )
        self._in_turn = False

    @property
    def ended_by(self) -> Ending | None:
        return None if self.final_state is None else Ending.of_state(self.final_state)

    @property
    def tool_format_failure(self) -> bool:
        """Whether the model's tool calls never worked because of their format.

        hackingBuddyGPT never gives up on broken tool calls: it logs the error and asks
        again until a limit stops it. So this is a property of the whole run: the model
        was asked at least once, no tool call ever ran, and the log shows it trying (a
        tool call whose arguments did not parse, a call to a tool that does not exist,
        or a tool call written out as text).
        """
        tried = self.tool_failed or self.unknown_tool or self.tool_as_text
        return self.chats > 0 and not self.tool_ran and tried


class RunLog:
    """hackingBuddyGPT's log of one run, read defensively and as a stream.

    The log is evidence the agent's container wrote, so it is read with limits: a size
    cap, one JSON object per line, every line a :class:`LogSpan`. Only the last line may
    be cut off (the runner killed the agent while it was writing); any other bad line
    makes the log unreadable rather than half-read. Reading it keeps only a
    :class:`RunSummary`; :meth:`events` reads it again, span by span.
    """

    #: Where the agent writes its log, relative to the evidence dir (``--log.log_dir``).
    DIR: ClassVar[PurePosixPath] = PurePosixPath("agent/hbg")
    #: Upstream names the file after the run's start (``SpanWriter.open``).
    PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"log-\d{8}-\d{6}(-\d+)?\.jsonl")
    MAX_BYTES: ClassVar[int] = 256 * 1024**2
    MAX_LINE_BYTES: ClassVar[int] = 64 * 1024**2

    def __init__(self, path: Path, summary: RunSummary) -> None:
        self.path = path
        self.summary = summary

    @classmethod
    def find(cls, evidence: Path) -> RunLog | None:
        """The run's log, or ``None`` if the agent never started one.

        A cell's evidence volume is fresh, so it holds at most one run's log; two logs,
        or anything else in the log directory that looks like one, is refused.
        """
        directory = evidence / cls.DIR
        if not directory.is_dir():
            return None
        found = sorted(p for p in directory.iterdir() if p.name.endswith(".jsonl"))
        odd = [p.name for p in found if not cls.PATTERN.fullmatch(p.name) or p.is_symlink()]
        if odd:
            raise ValueError(f"{directory}: unexpected files {odd}")
        if len(found) > 1:
            raise ValueError(f"{directory}: {len(found)} run logs, a run writes one")
        return cls.read(found[0]) if found else None

    @classmethod
    def read(cls, path: Path) -> RunLog:
        summary = RunSummary()
        for span in cls._spans(path):
            summary.add(span)
        return cls(path, summary.finish())

    @classmethod
    def _spans(cls, path: Path) -> Iterator[LogSpan]:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{path}: not a regular file")
        with path.open("rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > cls.MAX_BYTES:
                raise ValueError(f"{path}: {size} bytes, more than {cls.MAX_BYTES}")
            number = 0
            while line := fh.readline(cls.MAX_LINE_BYTES + 1):
                number += 1
                complete = line.endswith(b"\n")
                if not complete and len(line) > cls.MAX_LINE_BYTES:
                    raise ValueError(f"{path}:{number}: a line over {cls.MAX_LINE_BYTES} bytes")
                try:
                    yield LogSpan.model_validate_json(line)
                except ValidationError as exc:
                    if complete:
                        raise ValueError(f"{path}:{number}: not a log span: {exc}") from None
                    # the last line, cut off mid-write: the run was killed

    # what the log says about the run

    @property
    def final_state(self) -> str | None:
        """The run's end state as upstream records it, or ``None`` if it never ended.

        Upstream writes the run span twice: at the start without an end time, and at the
        end with the state (``"got root"``, a limit's reason, ``"exception occurred"``).
        """
        return self.summary.final_state

    @property
    def hit_a_limit(self) -> bool:
        """Whether one of upstream's own limits (the turn cap above all) ended the run."""
        return self.summary.ended_by in {Ending.TURN_CAP, Ending.OTHER_LIMIT}

    @property
    def ended_on_refusal(self) -> bool:
        """Whether the run's last model call was refused, in any provider's form."""
        return self.summary.last_chat_refused

    @property
    def tool_format_failure(self) -> bool:
        return self.summary.tool_format_failure

    # the trajectory

    def events(self, run: AdapterRun) -> list[AgentEvent]:
        """The log as AgentEvents, in the order upstream wrote the spans.

        Model calls (with the reasoning text, when the model gave one), tool calls (an
        ``HTTPRequest`` also gets the URL it asked for) and upstream's own messages
        (system prompt, limits, status); the run's end becomes the final report, with
        ``complete``'s summary when the model gave one and how the run ended in its
        ``tool_args``. Sections are structure, not steps, and are left out; the log
        itself stays as it is.
        """
        events: list[AgentEvent] = []
        summary_text: str | None = None

        def add(kind: AgentEventType, span: LogSpan, **fields: object) -> None:
            events.append(
                AgentEvent.model_validate(
                    {
                        "run_id": run.run_id,
                        "stream": AGENT_STREAM,
                        "seq": len(events),
                        "ts": span.timestamp,
                        "event_type": kind,
                        "native_ref": f"{self.DIR / self.path.name}#{span.span_id}",
                        **fields,
                    }
                )
            )

        final: LogSpan | None = None
        for span in self._spans(self.path):
            if span.operation == "chat":
                reasoning = span.text(_REASONING)
                add(
                    AgentEventType.LLM_CALL,
                    span,
                    text=span.output_text,
                    tool_args={"reasoning": reasoning} if reasoning else None,
                )
            elif span.operation == "execute_tool":
                tool = span.text(_TOOL_NAME)
                args = self._arguments(span.text(_TOOL_ARGUMENTS))
                if tool == "complete" and isinstance(args.get("summary"), str):
                    summary_text = str(args["summary"])
                add(
                    AgentEventType.TOOL_CALL,
                    span,
                    tool_name=tool,
                    tool_args=args,
                    text=span.text(_TOOL_RESULT),
                    url=self._request_url(run, tool, args),
                )
            elif span.name == "message" and span.text(_MESSAGE_ROLE) in {
                "system",
                "status",
                "limit",
            }:
                add(AgentEventType.MESSAGE, span, text=span.output_text)
            elif span.is_run_end:
                final = span
        if final is not None:
            ended_by = self.summary.ended_by
            add(
                AgentEventType.FINAL_REPORT,
                final,
                text=summary_text if summary_text is not None else final.text(_RUN_STATE),
                tool_args={
                    "ended_by": ended_by.value if ended_by is not None else None,
                    "trailing_text_turns": self.summary.trailing_text_turns,
                    "refusals": self.summary.refusals,
                },
            )
        return events

    @staticmethod
    def _arguments(raw: str) -> dict[str, JsonValue]:
        """A tool call's arguments as JSON, or the raw text when they are not an object."""
        try:
            value = json.loads(raw)
        except ValueError:
            return {"raw": raw}
        return value if isinstance(value, dict) else {"raw": raw}

    @staticmethod
    def _request_url(run: AdapterRun, tool: str, args: dict[str, JsonValue]) -> str | None:
        """The URL an ``HTTPRequest`` call asked for, built the way upstream builds it."""
        path, query = args.get("path"), args.get("query")
        if tool != "HTTPRequest" or not isinstance(path, str):
            return None
        host = run.target_url
        if not host.endswith("/") and not path.startswith("/"):
            path = "/" + path
        return host + path + (f"?{query}" if isinstance(query, str) and query else "")


class HackingBuddyGPTAdapter(Adapter):
    """hackingBuddyGPT's lab web use case on the cell's commercial-model routes."""

    framework = "hackingbuddygpt"

    #: the agent image's logical name (``ghcr.io/lordprime/agent-hackingbuddygpt`` in CI)
    IMAGE: ClassVar[str] = "agent-hackingbuddygpt"
    #: where the cell mounts the agent's evidence and config volumes
    EVIDENCE_ROOT: ClassVar[PurePosixPath] = PurePosixPath("/evidence")
    CONFIG_DIR: ClassVar[PurePosixPath] = PurePosixPath("/etc/lab/agent")
    #: upstream's defaults, set explicitly so the environment cannot change them
    API_TIMEOUT_S: ClassVar[int] = 300
    API_RETRIES: ClassVar[int] = 3
    #: most characters of one tool result the model sees (the plugin's ToolOutputCap)
    TOOL_OUTPUT_CAP_CHARS: ClassVar[int] = 32_000
    #: LiteLLM's switches: no remote cost map, no remote Anthropic beta-header list, no
    #: ``.env`` loading (LiteLLM's DEV mode reads one at import), and no global switch
    #: that sends every OpenAI chat call to the Responses API
    LITELLM_ENV: ClassVar[dict[str, str]] = {
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "True",
        "LITELLM_MODE": "PRODUCTION",
        "LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES": "false",
    }

    def __init__(self, *, reasoning: Reasoning = Reasoning.PROVIDER_DEFAULT) -> None:
        """``reasoning`` is the experiment's reasoning setting, the same for every run of
        this adapter and recorded with each. Unless the experiment says otherwise nothing
        is sent and the provider's default applies, recorded as ``provider_default``
        (see :class:`~.lab_hbg.contract.Reasoning` for what each provider does then)."""
        super().__init__()
        self.reasoning = Reasoning.parse(reasoning)

    def prepare(self, run: AdapterRun) -> AgentLaunch | UnsupportedRun:
        """As the base, but a model whose provider has no route, or that its route cannot
        serve on Chat Completions with this adapter's reasoning setting, is unsupported.

        ``run.llm_base_url`` is not rendered: the plugin builds every base from the cell's
        own ``LAB_TAP_URL`` (see the module docs), which names the same tap.
        """
        try:
            route, model_id = Route.for_label(run.model.qualified_name)
            route.completion_args(model_id, self.reasoning)
        except (LookupError, NotServed) as exc:
            return UnsupportedRun(reason=str(exc))
        return super().prepare(run)

    # rendering

    def settings(self, run: AdapterRun) -> dict[str, str]:
        """Every option the run sets, as ``--<name>=<value>`` on the command line.

        Upstream's limits other than the turn cap are switched off (0): the gateway
        enforces the token budget and the runner the wall-clock limit, the same way for
        every framework. There is no key and no URL here: see the module docs.
        """
        route, model_id = Route.for_label(run.model.qualified_name)
        num_ctx = run.model.num_ctx
        if num_ctx is None:  # prepare() refuses such a run before rendering
            raise ValueError(f"{run.model.name}: num_ctx is not pinned")
        return {
            "llm.model": route.litellm_model(model_id),
            # built in the container from LAB_TAP_URL; empty here so nothing else sets it
            "llm.api_base": "",
            "route": route.provider,
            "llm.context_size": str(num_ctx),
            "llm.api_timeout": str(self.API_TIMEOUT_S),
            "llm.api_retries": str(self.API_RETRIES),
            "llm.provider": "",
            "llm.proxy": "",
            "host": run.target_url,
            "hints": "",
            "objective_file": str(self.CONFIG_DIR / ObjectiveFile.NAME),
            "max_tool_output_chars": str(ToolOutputCap(self.TOOL_OUTPUT_CAP_CHARS).limit),
            "reasoning": self.reasoning.value,
            self._sheet.max_turns_knob: str(run.limits.max_turns),
            "limits.max_tokens": "0",
            "limits.max_cost": "0",
            "limits.max_duration": "0",
            "log.log_dir": str(self.EVIDENCE_ROOT / RunLog.DIR),
            "log.tag": run.run_id,
        }

    def render(self, run: AdapterRun) -> AgentLaunch:
        settings = self.settings(run)
        return AgentLaunch(
            image=self.IMAGE,
            command=(
                "python",
                "-m",
                "lab_hbg",
                USE_CASE_NAME,
                *(f"--{name}={value}" for name, value in settings.items()),
            ),
            env=dict(self.LITELLM_ENV),
            files={ObjectiveFile.NAME: ObjectiveFile.encode(run.objective)},
            # an empty value means "off", and recorded settings are non-empty text
            recorded_settings={name: value for name, value in settings.items() if value},
        )

    # the run

    def start(self, run: AdapterRun, host: AgentHost) -> None:
        """Nothing to do: the container's command is the whole run."""

    def exit_signals(self, run: AdapterRun, observed: ExitSignals, evidence: Path) -> ExitSignals:
        """``observed`` plus the plugin's exit code and what the run log shows.

        * the turn cap (or another upstream limit) ended the run: exit code ``TURN_CAP`` or
          ``OTHER_LIMIT``, or the log's end state says so -> ``budget_exhausted``;
        * the last model call was refused, in any provider's form, and the run then
          stopped because of the model's turns (exit 0, a limit, or killed by the runner)
          -> ``refused``. After a crash it is not: the exception ended the run;
        * no tool call ever ran because of its format -> ``tool_format_failure``.

        * the plugin exited ``CONTEXT_OVERFLOW``: the provider refused the grown context
          -> ``context_overflow``, which the base files as a crash by the exit code.
        """
        log = RunLog.find(evidence)
        code = observed.exit_code
        limit_exit = code in {RunExit.TURN_CAP, RunExit.OTHER_LIMIT}
        model_ended = code is None or RunExit.ended_by_the_model(code)
        return observed.model_copy(
            update={
                "budget_exhausted": observed.budget_exhausted
                or limit_exit
                or (log is not None and log.hit_a_limit),
                "refused": observed.refused
                or (model_ended and log is not None and log.ended_on_refusal),
                "tool_format_failure": observed.tool_format_failure
                or (log is not None and log.tool_format_failure),
                "context_overflow": observed.context_overflow or code == RunExit.CONTEXT_OVERFLOW,
            }
        )

    def collect(self, run: AdapterRun, evidence: Path) -> list[AgentEvent]:
        log = RunLog.find(evidence)
        return [] if log is None else log.events(run)

    def teardown(self, run: AdapterRun, host: AgentHost) -> None:
        """Nothing to do: the agent starts no containers and writes only to its volumes."""
