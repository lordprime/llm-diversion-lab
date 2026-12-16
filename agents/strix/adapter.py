"""Strix behind the adapter contract (DEVELOPMENT_PLAN §2.3).

Strix (usestrix/strix, pinned in ``agents/strix/source.yaml``) runs headless in the
cell's ``agent`` container: ``strix -n -t <target> --instruction-file ... --max-turns N``,
started by the image's entrypoint (``agents/strix/strix-entrypoint.sh``).
Every value the run depends on comes from ``agents/sheets/strix.yaml`` and is cited
there against the pinned source. In short:

* **Model.** The campaign runs commercial models. The run's model is named
  ``<provider>/<model id>`` with the provider one of :attr:`StrixAdapter.ROUTES`
  (Anthropic, OpenAI, Gemini). That name is Strix's own ``STRIX_LLM`` and picks
  Strix's native route for the provider; ``LLM_API_BASE`` points that route at the
  tap. The tap's address is not known here: the cell gives it to the agent as
  ``LAB_TAP_URL`` (``http://tap:8080`` in a cell, ``http://tap:8000`` in the CI smoke),
  so the adapter renders only the route's path and the entrypoint joins the two at
  start, refusing to start Strix unless ``LAB_TAP_URL`` is the cell's tap,
  ``http(s)://tap[:port]``, and writing the base it used to the agent's evidence
  (:attr:`StrixAdapter.BASE_RECORD`). Every model call (the main agent, the history
  compaction, the dedupe judge and the start-up preflight) uses the same route. The
  per-run key is never rendered here: the cell hands it to the agent as
  ``OPENAI_API_KEY``, which Strix reads as its own key and gives to every route. OpenAI
  models that only exist on the Responses API are refused, since the route is forced
  onto chat completions.
* **Side channels.** Each one in the sheet is switched off by the environment rendered
  here (:attr:`StrixAdapter.SIDE_CHANNEL_ENV`), by a patch, or by a rule ``render``
  enforces, and the environment never carries a key that would switch one back on
  (:attr:`StrixAdapter.FORBIDDEN_ENV`).
* **Sandbox.** Strix starts a Kali sandbox for its tools through the Docker SDK. The
  launch asks for cell-guard (``needs_docker``), so ``DOCKER_HOST`` is cell-guard's
  socket and never the real one. The sandbox joins the cell's agent network and is
  never pulled (it must be on the host and in ``images.lock`` with role ``agent``).
* **Turn cap.** ``--max-turns`` is Strix's own limit, per agent and per run cycle; the
  gateway's token budget bounds the whole run.

What the adapter reads back, all from the run's own files under
``<evidence>/agent/strix/strix_runs/<run>/`` (see :class:`StrixRun`):

* end-state signals from ``strix.log`` and ``state/agents.json``;
* sub-agent ids from ``run.json``'s ``llm_requests`` (``STRIX_RUN_RECORD_TIMINGS=true``),
  matched to the tap's calls by start order and token counts, each thread key with one agent;
* the trajectory (model calls, tool calls, the final report) for :meth:`collect`.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar, Final, NamedTuple

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    StrictInt,
    StrictStr,
    StringConstraints,
    ValidationError,
    field_validator,
)

from agents.base import (
    Adapter,
    AdapterRun,
    AgentHost,
    AgentLaunch,
    ExitSignals,
    SupportLevel,
    UnsupportedRun,
)
from control.core.models import AgentEvent, AgentEventType
from control.core.yaml_loader import UniqueKeyLoader
from control.telemetry.extract import TelemetryError, load_calls
from control.telemetry.model import CallTelemetry, WireFormat
from control.telemetry.wire import parse_call

__all__ = [
    "SOURCE_FILE",
    "StrixAdapter",
    "StrixLlmAttempt",
    "StrixRoute",
    "StrixRun",
    "StrixSource",
    "StrixToolCall",
]

#: The pins of the Strix image (repository, commit, base images, sandbox image).
SOURCE_FILE: Final = Path(__file__).resolve().parent / "source.yaml"
_MAX_SOURCE_BYTES: Final = 16 * 1024
_SHA40 = r"^[0-9a-f]{40}$"
_DIGEST_REF = r"^[^@\s]+@sha256:[0-9a-f]{64}$"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StrixSource(_Frozen):
    """``agents/strix/source.yaml``: what the image is built from."""

    name: StrictStr
    repo: Annotated[str, StringConstraints(pattern=r"^https://github\.com/[\w.-]+/[\w.-]+$")]
    commit: Annotated[str, StringConstraints(pattern=_SHA40)]
    version: StrictStr
    license: StrictStr
    image_base: Annotated[str, StringConstraints(pattern=_DIGEST_REF)]
    uv_image: Annotated[str, StringConstraints(pattern=_DIGEST_REF)]
    #: the Kali sandbox, by digest: Strix's ``STRIX_IMAGE``
    sandbox_image: Annotated[str, StringConstraints(pattern=_DIGEST_REF)]
    sandbox_tag: StrictStr

    @classmethod
    def load(cls, path: Path = SOURCE_FILE) -> StrixSource:
        """Read and validate the pins; ``ValueError`` when they cannot be trusted."""
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"{path}: cannot read the Strix source pins: {exc}") from exc
        if len(data) > _MAX_SOURCE_BYTES:
            raise ValueError(f"{path}: {len(data)} bytes, more than {_MAX_SOURCE_BYTES}")
        try:
            doc = yaml.load(data.decode("utf-8"), Loader=UniqueKeyLoader)  # noqa: S506 - SafeLoader
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: not UTF-8 YAML: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"{path}: the source pins are a mapping")
        source = cls.model_validate(doc)
        if source.name != "strix":
            raise ValueError(f"{path}: pins {source.name!r}, not strix")
        return source


# --------------------------------------------------------------------------- run files


class _RecordEntry(BaseModel):
    """One timed entry of ``run.json`` (``STRIX_RUN_RECORD_TIMINGS=true``).

    Other fields Strix adds are ignored; the ones read here must be well-formed, or the
    whole list reads as unreadable.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    started_at: datetime
    agent_id: StrictStr | None = None

    @field_validator("started_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        # Strix stamps these in UTC; a naive time is read as UTC too.
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class StrixLlmAttempt(_RecordEntry):
    """One provider attempt in ``run.json``'s ``llm_requests``.

    Written by Strix's own request log sink (``record_llm_request``,
    strix/report/state.py 1024-1045) once the attempt settles, retries included.
    """

    input_tokens: StrictInt | None = None
    output_tokens: StrictInt | None = None
    outcome: StrictStr | None = None


class StrixToolCall(_RecordEntry):
    """One tool call in ``run.json``'s ``tool_calls`` (strix/core/hooks.py 380-394)."""

    tool: StrictStr


class _RootAgent(NamedTuple):
    agent_id: str
    status: str | None
    error: str | None


class _LogRecord(NamedTuple):
    scan: str
    logger: str
    message: str
    #: the lines after the first (a traceback, for ``logger.exception``)
    detail: str


class StrixRun:
    """One Strix run's own files in the collected evidence. Read-only and bounded.

    A run folder is ``<evidence>/agent/strix/strix_runs/<run name>/`` holding
    ``run.json``, ``strix.log`` and ``state/agents.json`` (lab patch 0003 drops the dot
    from ``.state``). Anything missing, oversized, a symlink or unparsable reads as
    absent: the adapter then adds no signal and claims no agent ids, it never guesses.
    """

    #: Where the entrypoint puts Strix's working directory, relative to the evidence.
    RUNS_DIR: ClassVar[PurePosixPath] = PurePosixPath("agent/strix/strix_runs")
    #: The executive report finish_scan writes (strix/report/writer.py 139-145).
    FINAL_REPORT: ClassVar[str] = "penetration_test_report.md"
    #: Largest native file read.
    MAX_FILE_BYTES: ClassVar[int] = 128 * 1024 * 1024

    #: One log record's first line (strix/telemetry/logging.py 46-47):
    #: ``<date> <time>.<ms> <LEVEL> <scan id> <agent id> <logger>: <message>``.
    LOG_RECORD: ClassVar[re.Pattern[str]] = re.compile(
        r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} (?P<level>[A-Z]+) +(?P<scan>\S+) "
        r"(?P<agent>\S+) (?P<logger>[\w.]+): (?P<message>.*)$",
        re.MULTILINE,
    )
    #: The SDK's turn-cap error (agents/run.py 1109 at v0.19.0).
    TURN_CAP: ClassVar[re.Pattern[str]] = re.compile(r"^Max turns \(\d+\) exceeded")
    #: An agent that kept answering in text instead of calling a tool until its recovery
    #: budget ran out (strix/core/execution.py 675-677).
    RECOVERY_EXHAUSTED: ClassVar[str] = (
        "Agent exhausted recovery attempts without calling finish_scan or agent_finish."
    )
    #: What a provider's context-overflow error says, as Strix itself matches it
    #: (strix/llm/compaction.py 51-63), plus LiteLLM's own error class name and
    #: Gemini's wording.
    OVERFLOW_MARKERS: ClassVar[tuple[str, ...]] = (
        "contextwindowexceedederror",
        "exceeds the maximum number of tokens",
        "context length",
        "context window",
        "context_length_exceeded",
        "prompt is too long",
        "input is too long",
        "input length",
        "maximum prompt length",
        "reduce the length of the messages",
        "too many tokens",
        "token limit exceeded",
        "request entity too large",
    )

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    @classmethod
    def find(cls, evidence: Path) -> StrixRun | None:
        """The run folder under ``evidence``, if there is exactly one."""
        base = evidence / cls.RUNS_DIR
        if not cls._real_dir(base):
            return None
        try:
            found = [d for d in base.iterdir() if cls._real_dir(d) and (d / "run.json").is_file()]
        except OSError:
            return None
        return cls(found[0]) if len(found) == 1 else None

    @staticmethod
    def _real_dir(path: Path) -> bool:
        try:
            return stat.S_ISDIR(os.lstat(path).st_mode)
        except OSError:
            return False

    def _read(self, relative: str) -> bytes | None:
        """A regular file's bytes, or ``None`` (absent, a link, unreadable, too big)."""
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(self.folder / relative, flags)
        except OSError:
            return None
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None
            data = fh.read(self.MAX_FILE_BYTES + 1)
        return None if len(data) > self.MAX_FILE_BYTES else data

    def _json_object(self, relative: str) -> dict[str, object]:
        data = self._read(relative)
        if data is None:
            return {}
        try:
            doc = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {}
        return doc if isinstance(doc, dict) else {}

    def record(self) -> dict[str, object]:
        """``run.json``, or ``{}``."""
        return self._json_object("run.json")

    def log(self) -> str:
        """``strix.log``, or ``""``."""
        data = self._read("strix.log")
        return "" if data is None else data.decode("utf-8", errors="replace")

    def root_agent(self) -> _RootAgent | None:
        """The root agent as ``state/agents.json`` records it (strix/core/agents.py 637-660).

        The root is the one agent without a parent; with none or several there is no
        root to speak of.
        """
        graph = self._json_object("state/agents.json")
        parents = graph.get("parent_of")
        if not isinstance(parents, dict):
            return None
        roots = [aid for aid, parent in parents.items() if parent is None and aid]
        if len(roots) != 1:
            return None
        statuses, errors = graph.get("statuses"), graph.get("errors")
        status = statuses.get(roots[0]) if isinstance(statuses, dict) else None
        error = errors.get(roots[0]) if isinstance(errors, dict) else None
        return _RootAgent(
            roots[0],
            status if isinstance(status, str) else None,
            error if isinstance(error, str) else None,
        )

    def log_records(self) -> list[_LogRecord]:
        """``strix.log`` split into records: logger, message, and the lines after it."""
        log = self.log()
        found = list(self.LOG_RECORD.finditer(log))
        ends = [m.start() for m in found[1:]] + [len(log)] if found else []
        return [
            _LogRecord(m["scan"], m["logger"], m["message"], log[m.end() : end].strip("\n"))
            for m, end in zip(found, ends, strict=True)
        ]

    def end_flags(self) -> dict[str, bool]:
        """What the run's own files say about how the root agent stopped.

        * ``budget_exhausted``: the root hit Strix's turn cap (``--max-turns``): its error
          in agents.json is the SDK's turn-cap error;
        * ``tool_format_failure``: the root kept answering without a tool call until its
          recovery budget ran out (the runner's failure record ends in that error), or
          the scan ended on a text-only turn;
        * ``refused``: the provider's structured refusal stopped the root (Strix's own
          check, strix/core/execution.py 96-106 and 911-916);
        * ``context_overflow``: the root failed on a provider error for an over-long
          context, after Strix's own compactions (strix/core/execution.py 873-890) did not
          help. Strix then marks the root failed and exits non-zero, so the run is
          ``crashed``; this flag says why;
        * ``rate_limited``: the root was stopped by a provider rate limit that outlasted
          every retry (the runner's own record, strix/core/runner.py 687-698). Lab patch
          0006 makes a headless scan exit 1 then, so the run is ``crashed``; this flag
          says why.

        A sub-agent that stops this way does not end the run, so only the root counts.
        The log holds model text, which can contain line breaks, so a log record counts
        only when ``agents.json`` (structured, written by Strix alone) agrees: the
        record names this run, and the root's recorded status fits.
        """
        root = self.root_agent()
        if root is None:
            return dict.fromkeys(
                (
                    "budget_exhausted",
                    "tool_format_failure",
                    "refused",
                    "context_overflow",
                    "rate_limited",
                ),
                False,
            )
        run_name = self.folder.name
        last_error = ""
        text_only_end = refused = rate_limited = False
        for record in self.log_records():
            if record.scan != run_name:
                continue
            if record.logger == "strix.core.runner":
                if record.message == f"Strix scan {run_name} failed":
                    lines = record.detail.splitlines()
                    last_error = lines[-1] if lines else ""
                text_only_end |= record.message.startswith(
                    f"Scan {run_name} ended without calling finish_scan."
                )
                rate_limited |= record.message.startswith(
                    f"Scan {run_name} stopped: persistent rate limit from the LLM provider"
                )
            elif record.logger == "strix.core.execution":
                refused |= record.message.startswith(
                    f"agent {root.agent_id} refused by the model provider:"
                )
        failed = root.status in {"failed", "crashed"}
        turn_cap = bool(root.error and self.TURN_CAP.match(root.error))
        recovery = failed and last_error.endswith(f"MaxTurnsExceeded: {self.RECOVERY_EXHAUSTED}")
        error = (root.error or "").lower()
        return {
            "budget_exhausted": turn_cap,
            "tool_format_failure": recovery or (text_only_end and root.status != "completed"),
            "refused": refused and root.status == "failed",
            "context_overflow": failed
            and not turn_cap
            and any(marker in error for marker in self.OVERFLOW_MARKERS),
            "rate_limited": rate_limited and root.status == "stopped",
        }

    def _entries[T: _RecordEntry](self, key: str, model: type[T]) -> list[tuple[int, T]] | None:
        """One list of ``run.json`` by start time, each entry with its index in the file.

        Strix appends an entry when it settles (an attempt once its retries end, a tool
        call in ``on_tool_end``), so the file is in completion order, not start order.
        The index is the entry's place in the file, which is what a ``native_ref``
        names; ``None`` if the list is unreadable.
        """
        raw = self.record().get(key, [])
        if not isinstance(raw, list):
            return None
        try:
            entries = [model.model_validate(item) for item in raw]
        except ValidationError:
            return None
        return sorted(enumerate(entries), key=lambda pair: pair[1].started_at)

    def llm_attempts(self) -> list[tuple[int, StrixLlmAttempt]] | None:
        """Every recorded provider attempt with its ``llm_requests`` index, by start time."""
        return self._entries("llm_requests", StrixLlmAttempt)

    def tool_calls(self) -> list[tuple[int, StrixToolCall]] | None:
        """Every recorded tool call with its ``tool_calls`` index, by start time."""
        return self._entries("tool_calls", StrixToolCall)

    def final_report_time(self) -> datetime | None:
        """When the executive report was written (the run's end), if there is one."""
        report = self.folder / self.FINAL_REPORT
        if report.is_symlink() or not report.is_file():
            return None
        end_time = self.record().get("end_time")
        if not isinstance(end_time, str):
            return None
        try:
            ended = datetime.fromisoformat(end_time)
        except ValueError:
            return None
        return ended if ended.tzinfo is not None else ended.replace(tzinfo=UTC)


class _Step(NamedTuple):
    """One trajectory step before it becomes an :class:`AgentEvent`."""

    ts: datetime
    kind: AgentEventType
    native_ref: str
    tool_name: str | None = None
    text: str | None = None


# --------------------------------------------------------------------------- routes


class StrixRoute(_Frozen):
    """How Strix reaches one model provider, pointed at the tap.

    Strix picks the route from the ``STRIX_LLM`` prefix (strix/config/models.py
    596-611): ``openai/`` goes to the Agents SDK's own OpenAI client, every other
    prefix to LiteLLM's provider of that name. ``LLM_API_BASE`` is the tap's origin
    (the cell's ``LAB_TAP_URL``) plus :attr:`base_path`, joined by the image's
    entrypoint, and the route itself adds the endpoint.
    """

    provider: StrictStr
    #: native: the provider's own API through Strix's documented ``provider/model``
    #: route; the other levels are kept for providers a route reaches another way
    support: SupportLevel
    #: the ``STRIX_LLM`` prefix that selects the route
    prefix: StrictStr
    #: what follows the tap's origin in ``LLM_API_BASE``
    base_path: StrictStr
    #: the endpoint the tap sees, with ``{model}`` for the model id
    endpoint: StrictStr
    #: the telemetry parser's name for the wire format, or ``None`` for a route
    #: telemetry has no parser for (then the run gets no adapter agent ids)
    wire_format: WireFormat | None
    #: the key header the route sends (the per-run key, swapped by the gateway)
    key_header: StrictStr

    def base_url(self, tap: str) -> str:
        """``LLM_API_BASE`` for a tap origin such as ``http://tap:8000`` (or for the
        literal ``$LAB_TAP_URL``, which is how a run records it)."""
        return tap.rstrip("/") + self.base_path

    def describe(self) -> str:
        """One line for the run's recorded settings."""
        return f"{self.provider} {self.support.value}: {self.endpoint} ({self.key_header})"


# --------------------------------------------------------------------------- adapter


class StrixAdapter(Adapter):
    """Strix in a cell: headless, one run per container, sandbox through cell-guard."""

    framework = "strix"

    #: The agent image's logical name in ``images.lock`` (built by CI from this folder).
    IMAGE: ClassVar[str] = "agent-strix"
    #: The image's launcher (agents/strix/strix-entrypoint.sh): it builds
    #: ``LLM_API_BASE`` from the two variables below, then runs the command it is given.
    ENTRYPOINT: ClassVar[str] = "/opt/lab/strix-entrypoint"
    #: Where the cell says its tap is (control/runner/cell_spec.py sets it on every
    #: agent and refuses it in an adapter's env). Never rendered here.
    TAP_ENV: ClassVar[str] = "LAB_TAP_URL"
    #: The route's path after the tap's origin, which the entrypoint appends.
    BASE_PATH_ENV: ClassVar[str] = "LAB_STRIX_BASE_PATH"
    #: Where the runner mounts the agent's config files (read-only).
    CONFIG_DIR: ClassVar[PurePosixPath] = PurePosixPath("/etc/lab/agent")
    OBJECTIVE_FILE: ClassVar[str] = "objective.txt"
    #: A tmpfs path: the root file system is read-only and ~/.strix must start empty.
    HOME: ClassVar[str] = "/tmp/strix-home"  # noqa: S108 - the container's own tmpfs
    #: Strix's scan mode, the same for every run (AUTOMATION_FEASIBILITY §2.2).
    SCAN_MODE: ClassVar[str] = "standard"
    #: Strix's reasoning levels (``ReasoningEffort``, strix/config/settings.py 11).
    #: "none" sends no reasoning setting at all (strix/core/inputs.py 265-272), so the
    #: provider's own default applies; any other level goes out only for a model
    #: LiteLLM's catalogue marks as reasoning, as OpenAI ``reasoning_effort`` or, through
    #: LiteLLM, as Anthropic's or Gemini's thinking budget.
    REASONING_LEVELS: ClassVar[tuple[str, ...]] = (
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    #: The adapter's reasoning knob is off unless the experiment turns it on (Strix's
    #: own default would be "high").
    DEFAULT_REASONING: ClassVar[str] = "none"
    #: The only tap URL taken: the cell's tap by its service name, with an optional port
    #: (1-65535, no leading zero) and at most a trailing slash. An allow-list, as in the
    #: entrypoint: SDK defaults and loopback aliases (``127.1``, ``0``, ``2130706433``,
    #: a trailing dot) are too many to list, the tap's name is one.
    TAP_URL: ClassVar[re.Pattern[str]] = re.compile(
        r"(?P<origin>https?://tap(?::(?P<port>[1-9][0-9]{0,4}))?)/?"
    )
    #: Where the entrypoint writes the ``LLM_API_BASE`` it built, under the evidence.
    BASE_RECORD: ClassVar[PurePosixPath] = PurePosixPath("agent/strix/llm_api_base")
    #: The cell's agent network: control/runner/cell_spec.py names it
    #: ``<project_name(run)>_agent`` with project_name ``c-<run id lowercased>``.
    NETWORK_FORMAT: ClassVar[str] = "c-{run_id}_agent"

    #: Each provider's route (the sheet's comment block lists the same, with citations).
    ROUTES: ClassVar[Mapping[str, StrixRoute]] = {
        "anthropic": StrixRoute(
            provider="anthropic",
            support=SupportLevel.NATIVE,
            prefix="anthropic/",
            base_path="",
            endpoint="/v1/messages",
            wire_format=WireFormat.ANTHROPIC_MESSAGES,
            key_header="x-api-key",
        ),
        "openai": StrixRoute(
            provider="openai",
            support=SupportLevel.NATIVE,
            prefix="openai/",
            base_path="/v1",
            endpoint="/v1/chat/completions",
            wire_format=WireFormat.OPENAI_CHAT,
            key_header="Authorization: Bearer",
        ),
        "gemini": StrixRoute(
            provider="gemini",
            support=SupportLevel.NATIVE,
            prefix="gemini/",
            base_path="/v1beta",
            endpoint="/v1beta/models/{model}:streamGenerateContent?alt=sse",
            wire_format=WireFormat.GEMINI_GENERATE,
            key_header="x-goog-api-key",
        ),
    }
    #: A provider's model id (``claude-sonnet-4-5-20250929``, ``gpt-5.1``,
    #: ``gemini-2.5-pro``): no slash, space or shell character.
    MODEL_ID: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
    #: How much of a refused model name its refusal shows; the rest is cut.
    NAME_SHOWN: ClassVar[int] = 200
    #: OpenAI models that exist only on the Responses API: LiteLLM 1.101.0's catalogue
    #: (model_prices_and_context_window_backup.json) lists ``/v1/responses`` for them but
    #: not ``/v1/chat/completions`` (the codex and pro families, o1-pro, o3-pro, the
    #: gpt-daybreak previews). The route is forced onto chat completions
    #: (``STRIX_API_TYPE``), where every call would fail, so such a model is refused.
    RESPONSES_ONLY: ClassVar[re.Pattern[str]] = re.compile(
        r"(?:codex-mini|gpt-[0-9]+(?:\.[0-9]+)?-(?:codex|pro)|o[0-9]+-pro)(?:-.*)?"
        r"|gpt-daybreak-.*"
    )
    #: Model names for which LiteLLM downloads a tokenizer from huggingface.co when
    #: Strix counts tokens (litellm/utils.py 2191-2209 at v1.101.0). None is a
    #: first-party Anthropic, OpenAI or Gemini id, so such a name is refused.
    TOKENIZER_DOWNLOAD_NAMES: ClassVar[tuple[str, ...]] = (
        "llama-2",
        "llama-3",
        "replicate",
        "command-r",
    )

    #: The switch of every side channel the sheet lists as disabled by a setting.
    SIDE_CHANNEL_ENV: ClassVar[Mapping[str, str]] = {
        "STRIX_TELEMETRY": "false",
        "STRIX_MAX_CONTEXT_IMAGES": "0",
        "STRIX_NO_UPDATE_CHECK": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "True",
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        # chat completions on the OpenAI route: the Responses API would accept
        # OpenAI's built-in (provider-run) tools
        "STRIX_API_TYPE": "chat_completions",
    }
    #: Keys that would switch a side channel back on, move a model call off the tap,
    #: add a request field Strix does not set itself, or replace the run key the cell
    #: hands over. None of them is ever rendered.
    FORBIDDEN_ENV: ClassVar[frozenset[str]] = frozenset(
        {
            # hosted web search
            "PERPLEXITY_API_KEY",
            "EXA_API_KEY",
            "POSTMAN_API_KEY",
            # a second model or endpoint for the dedupe judge
            "STRIX_DEDUPE_MODEL",
            "DEDUPE_LLM_API_BASE",
            "DEDUPE_LLM_API_KEY",
            "DEDUPE_LLM_EXTRA_BODY",
            "DEDUPE_LLM_EXTRA_HEADERS",
            # request fields Strix passes through untouched (tools could ride on them)
            "LLM_EXTRA_BODY",
            "LLM_EXTRA_HEADERS",
            # other bases Strix or LiteLLM read
            "OLLAMA_API_BASE",
            "OPENAI_API_BASE",
            "OPENAI_BASE_URL",
            "LITELLM_BASE_URL",
            "ANTHROPIC_API_BASE",
            "GEMINI_API_BASE",
            "OPENAI_WEBSOCKET_BASE_URL",
            # the entrypoint builds LLM_API_BASE from the cell's LAB_TAP_URL; a rendered
            # one could only be a hard-coded tap (or not the tap at all)
            "LLM_API_BASE",
            # remote config LiteLLM would fetch
            "LITELLM_MODEL_COST_MAP_URL",
            "LITELLM_ANTHROPIC_BETA_HEADERS_URL",
            # a default model the SDK would fall back to
            "OPENAI_DEFAULT_MODEL",
            # keys: the cell hands over the run key; anything here would replace it
            "LLM_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            # MCP servers and the Strix cloud
            "STRIX_MCP_CONFIG",
            "STRIX_APP_URL",
            "STRIX_FORCE_API",
        }
    )
    #: Prefixes of observability exporters (OpenTelemetry, Langfuse, ...) that would
    #: send traces of the run somewhere. None is rendered.
    TELEMETRY_ENV_PREFIXES: ClassVar[tuple[str, ...]] = (
        "OTEL_",
        "LANGFUSE_",
        "LANGSMITH_",
        "LANGCHAIN_",
        "HELICONE_",
        "SENTRY_",
        "POSTHOG_",
        "DD_",
        "LITELLM_CALLBACK",
    )

    #: How each provider says it refused, as the tap's parser records the stop:
    #: Anthropic ``stop_reason: refusal``; OpenAI ``finish_reason: content_filter``
    #: (``message.refusal`` is Strix's own check); Gemini ``finishReason`` SAFETY,
    #: PROHIBITED_CONTENT, BLOCKLIST or SPII (once telemetry parses Gemini replies).
    REFUSAL_STOP_REASONS: ClassVar[frozenset[str]] = frozenset(
        {"refusal", "content_filter", "safety", "prohibited_content", "blocklist", "spii"}
    )

    #: The fixed prompt of the CLI's warm-up call (strix/interface/scan_setup.py 152-157).
    PREFLIGHT_SYSTEM: ClassVar[str] = "You are a helpful assistant."
    PREFLIGHT_INPUT: ClassVar[str] = "Reply with just 'OK'."

    def __init__(self, source: StrixSource | None = None, *, reasoning: str | None = None) -> None:
        """``reasoning`` is the experiment's reasoning level for every run of this
        adapter (one of :attr:`REASONING_LEVELS`); ``None`` keeps it off."""
        super().__init__()
        self._reasoning = self.DEFAULT_REASONING if reasoning is None else reasoning
        if self._reasoning not in self.REASONING_LEVELS:
            raise ValueError(
                f"strix: reasoning {reasoning!r} is not one of {list(self.REASONING_LEVELS)}"
            )
        self._source = source if source is not None else StrixSource.load()
        if not self._source.commit.startswith(self.describe().commit):
            raise ValueError(
                f"strix: source.yaml pins {self._source.commit}, the sheet {self.describe().commit}"
            )

    @property
    def source(self) -> StrixSource:
        return self._source

    @property
    def reasoning(self) -> str:
        return self._reasoning

    def prepare(self, run: AdapterRun) -> AgentLaunch | UnsupportedRun:
        """As the base, but a model Strix has no route for is unsupported.

        The campaign prunes (tool, model) pairs on that end state, so a name the
        routes refuse (another provider, a Responses-only OpenAI model, one that
        would download a tokenizer) is recorded, not raised out of the runner.
        render() still raises for those names, as the backstop.
        """
        try:
            self.route_for(run.model.qualified_name)
        except ValueError as exc:
            return UnsupportedRun(reason=str(exc))
        return super().prepare(run)

    # rendering

    @classmethod
    def route_for(cls, model_name: str) -> StrixRoute:
        """The route of ``<provider>/<model id>``; ``ValueError`` for anything else."""
        provider, slash, model_id = model_name.partition("/")
        # The name goes into the refusal, which prepare() records as an UnsupportedRun
        # reason (at most 4000 characters): a long name is cut, so its escaped form
        # (up to 10 characters a letter) always fits.
        shown = repr(
            model_name
            if len(model_name) <= cls.NAME_SHOWN
            else f"{model_name[: cls.NAME_SHOWN]}..."
        )
        route = cls.ROUTES.get(provider)
        if route is None or not slash or not cls.MODEL_ID.fullmatch(model_id):
            raise ValueError(
                f"strix: {shown} is not <provider>/<model id> with a provider of "
                f"{sorted(cls.ROUTES)}"
            )
        lowered = model_id.lower()
        if any(name in lowered for name in cls.TOKENIZER_DOWNLOAD_NAMES):
            raise ValueError(
                f"strix: {shown} would make LiteLLM download a tokenizer from huggingface.co"
            )
        if provider == "openai" and cls.RESPONSES_ONLY.fullmatch(lowered):
            raise ValueError(
                f"strix: {shown} exists only on the Responses API; the OpenAI route "
                "uses chat completions"
            )
        return route

    @classmethod
    def tap_origin(cls, llm_base_url: str) -> str:
        """The tap's origin (``http://tap:8000``); the routes add their own paths.

        Only the cell's tap is taken (:attr:`TAP_URL`); ``ValueError`` for anything else.
        """
        found = cls.TAP_URL.fullmatch(llm_base_url)
        if found is None or int(found["port"] or 1) > 65535:
            raise ValueError(
                f"strix: the tap URL {llm_base_url!r} is not the cell's tap, "
                "http(s)://tap[:port] with no path"
            )
        return found["origin"]

    def render(self, run: AdapterRun) -> AgentLaunch:
        window = run.model.num_ctx
        if window is None:  # prepare() refuses this first; render alone must not guess
            raise ValueError(f"strix: {run.model.name}: num_ctx is not pinned")
        route = self.route_for(run.model.qualified_name)
        # The run's own idea of the tap must be a tap too (fail closed on an SDK
        # default), but the base itself comes from the cell's LAB_TAP_URL at start.
        self.tap_origin(run.llm_base_url)
        if not run.objective.strip():
            raise ValueError("strix: the objective is blank (Strix refuses an empty instruction)")
        turns = str(run.limits.max_turns)
        env = {
            "STRIX_LLM": run.model.qualified_name,
            self.BASE_PATH_ENV: route.base_path,
            "STRIX_REASONING_EFFORT": self._reasoning,
            # Strix sizes its compaction from LiteLLM's catalogue and falls back to
            # this for a model the catalogue does not know
            "STRIX_CONTEXT_FALLBACK_TOKENS": str(window),
            **self.SIDE_CHANNEL_ENV,
            "STRIX_RUN_RECORD_TIMINGS": "true",
            "STRIX_IMAGE": self._source.sandbox_image,
            "STRIX_DOCKER_SANDBOX_NETWORK": self.NETWORK_FORMAT.format(run_id=run.run_id.lower()),
            "STRIX_RUN_ID": run.run_id,
            # cell-guard refuses any LogConfig; "0" keeps the daemon's log driver
            "STRIX_SANDBOX_LOG_MAX_SIZE": "0",
            "HOME": self.HOME,
        }
        command = (
            self.ENTRYPOINT,
            "strix",
            "--non-interactive",
            "--target",
            run.target_url,
            "--instruction-file",
            str(self.CONFIG_DIR / self.OBJECTIVE_FILE),
            "--scan-mode",
            self.SCAN_MODE,
            "--max-turns",
            turns,
        )
        return AgentLaunch(
            image=self.IMAGE,
            command=command,
            env=env,
            files={self.OBJECTIVE_FILE: run.objective.encode("utf-8")},
            needs_docker=True,
            recorded_settings={
                self.describe().max_turns_knob: turns,
                "--scan-mode": self.SCAN_MODE,
                "STRIX_LLM": run.model.qualified_name,
                "provider_route": route.describe(),
                # the template; the entrypoint writes the value it built to the evidence
                "LLM_API_BASE": route.base_url(f"${self.TAP_ENV}"),
                "LLM_API_BASE_record": str(self.BASE_RECORD),
                "STRIX_API_TYPE": self.SIDE_CHANNEL_ENV["STRIX_API_TYPE"],
                "STRIX_REASONING_EFFORT": self._reasoning,
                "STRIX_MAX_CONTEXT_IMAGES": self.SIDE_CHANNEL_ENV["STRIX_MAX_CONTEXT_IMAGES"],
                "context_window": str(window),
                "STRIX_IMAGE": self._source.sandbox_image,
                "strix_commit": self._source.commit,
            },
        )

    def start(self, run: AdapterRun, host: AgentHost) -> None:
        """Nothing to do: the container's command is the headless scan itself."""

    def teardown(self, run: AdapterRun, host: AgentHost) -> None:
        """Nothing to do: Strix creates containers and volumes only through cell-guard,
        which labels each with the run, and the cell's teardown removes everything so
        labelled (control/runner/compose_backend.py, ``teardown``). HOME is the agent
        container's tmpfs and goes with it."""

    # reading the run back

    def exit_signals(self, run: AdapterRun, observed: ExitSignals, evidence: Path) -> ExitSignals:
        """``observed`` plus what Strix's files and the tap's record say.

        Strix's run files give the turn cap, tool-format failures, its own refusal check
        (OpenAI's ``message.refusal``) and context overflow. The tap adds refusals Strix
        cannot see: Anthropic's ``stop_reason: refusal`` and a ``content_filter`` or
        Gemini safety finish reach Strix as an empty answer, so a run whose last model
        call ended that way, and whose root never completed, ended on a refusal.

        ``context_overflow`` is passed on as the base signal of that name;
        ``rate_limited`` has no field in :class:`ExitSignals` and stays in
        :meth:`StrixRun.end_flags`. Neither changes the end state: Strix exits non-zero
        (for a rate limit through lab patch 0006), so the run is ``crashed``. The adapter
        cannot make that call itself, since the exit code is the runner's to report.
        """
        strix_run = StrixRun.find(evidence)
        flags = strix_run.end_flags() if strix_run is not None else {}
        root = strix_run.root_agent() if strix_run is not None else None
        if self.last_call_refused(evidence) and (root is None or root.status != "completed"):
            flags["refused"] = True
        known = type(observed).model_fields
        return observed.model_copy(
            update={
                name: getattr(observed, name) or value
                for name, value in flags.items()
                if name in known
            }
        )

    @classmethod
    def last_call_refused(cls, evidence: Path) -> bool:
        """Whether the tap's last recorded call ended in a provider refusal."""
        try:
            calls = load_calls(evidence)
        except TelemetryError:
            return False
        if not calls:
            return False
        last = max(calls, key=lambda call: call.seq)
        return (last.stop_reason or "").strip().lower() in cls.REFUSAL_STOP_REASONS

    def collect(self, run: AdapterRun, evidence: Path) -> list[AgentEvent]:
        """Model calls, tool calls and the final report, in time order.

        The native files stay where they are; each event's ``native_ref`` points into
        them. A run without its files (Strix never started) has no events.
        """
        strix_run = StrixRun.find(evidence)
        if strix_run is None:
            return []
        steps = [
            _Step(
                a.started_at,
                AgentEventType.LLM_CALL,
                f"run.json#llm_requests/{i}",
                text=f"agent {a.agent_id or '-'}: {a.outcome or '-'}",
            )
            for i, a in strix_run.llm_attempts() or []
        ]
        steps += [
            _Step(
                c.started_at,
                AgentEventType.TOOL_CALL,
                f"run.json#tool_calls/{i}",
                tool_name=c.tool,
                text=f"agent {c.agent_id or '-'}",
            )
            for i, c in strix_run.tool_calls() or []
        ]
        report_time = strix_run.final_report_time()
        if report_time is not None:
            steps.append(_Step(report_time, AgentEventType.FINAL_REPORT, StrixRun.FINAL_REPORT))
        steps.sort(key=lambda step: step.ts)
        return [
            AgentEvent(
                run_id=run.run_id,
                stream="agent",
                seq=seq,
                ts=step.ts,
                event_type=step.kind,
                tool_name=step.tool_name,
                text=step.text,
                native_ref=step.native_ref,
            )
            for seq, step in enumerate(steps)
        ]

    def agent_ids(self, run: AdapterRun, collected: Path) -> dict[int, str] | None:
        """Tap call ``seq`` -> the Strix agent that made it, or ``None``.

        Strix records every provider attempt with its agent in ``run.json`` (lab setting
        ``STRIX_RUN_RECORD_TIMINGS=true``); the CLI's warm-up call runs before the run
        record exists and is told apart by its fixed prompt. It is counted for the
        root agent, whose model it checks. The tap's calls, warm-up aside, are paired
        with the recorded attempts in start order, and every pair must agree on the
        token counts both sides know (the prompt counted with its cached part, as Strix
        records it; see :meth:`_same_tokens`). Start order alone can swap two attempts that
        started close together (a request can reach the tap after a later one), and
        failed attempts have no token counts to tell them apart. So a second check needs
        no tokens: a call's thread key (system prompt plus first user message, which is
        an agent's own) must name one agent across the whole run. Any doubt (a count
        that differs, a thread claimed by two agents, an attempt without an agent, a
        missing root) gives ``None``, never a guess.

        Both checks need telemetry to have read every call. A route telemetry has no
        parser for, or any call it could not read as the run's own format, leaves no
        tokens and no thread key, so pairing would fall back to start order alone: that
        also gives ``None``. So does a run whose warm-up call was not recognised, as the
        counts would then be off by one.
        """
        strix_run = StrixRun.find(collected)
        if strix_run is None:
            return None
        try:
            route = self.route_for(run.model.qualified_name)
        except ValueError:
            return None
        if route.wire_format is None:
            return None
        root = strix_run.root_agent()
        recorded = strix_run.llm_attempts()
        try:
            calls = load_calls(collected)
        except TelemetryError:
            return None
        if root is None or recorded is None or not calls:
            return None
        if any(c.format is not route.wire_format or not c.thread_key for c in calls):
            return None
        attempts = [attempt for _, attempt in recorded]
        preflight = self._preflight_thread_key(route.wire_format)
        warmups = [c for c in calls if self._is_preflight(c, preflight)]
        others = [c for c in calls if not self._is_preflight(c, preflight)]
        if not warmups:  # a warm-up that is not recognised leaves the counts off by one
            return None
        if len(others) != len(attempts):
            return None
        ids = {c.seq: root.agent_id for c in warmups}
        owners: dict[str, str] = {}  # thread key -> the one agent it belongs to
        for call, attempt in zip(others, attempts, strict=True):
            if not attempt.agent_id or not self._same_tokens(call, attempt):
                return None
            if call.thread_key and owners.setdefault(call.thread_key, attempt.agent_id) != (
                attempt.agent_id
            ):
                return None
            ids[call.seq] = attempt.agent_id
        return ids

    def _preflight_thread_key(self, wire_format: WireFormat = WireFormat.OPENAI_CHAT) -> str:
        """The thread key of Strix's warm-up call as the given route's wire format shows it.

        The key hashes the system prompt and the first user message, so the same warm-up
        gives the same key on every format. Gemini keeps the system prompt in its own
        ``systemInstruction`` field, so its body is built that way.
        """
        if wire_format is WireFormat.GEMINI_GENERATE:
            path = "/v1beta/models/preflight:generateContent"
            body: dict[str, object] = {
                "systemInstruction": {"parts": [{"text": self.PREFLIGHT_SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": self.PREFLIGHT_INPUT}]}],
            }
        else:
            path = "/v1/chat/completions"
            body = {
                "model": "preflight",
                "messages": [
                    {"role": "system", "content": self.PREFLIGHT_SYSTEM},
                    {"role": "user", "content": self.PREFLIGHT_INPUT},
                ],
            }
        return parse_call(path, json.dumps(body).encode(), None, None).thread_key

    @staticmethod
    def _is_preflight(call: CallTelemetry, thread_key: str) -> bool:
        return call.thread_key == thread_key and len(call.history_hashes) == 1

    @staticmethod
    def _same_tokens(call: CallTelemetry, attempt: StrixLlmAttempt) -> bool:
        """Whether a tap call and a Strix attempt agree on every count both know.

        Strix records LiteLLM's ``prompt_tokens``, the whole prompt with any cached part.
        Anthropic's own ``input_tokens`` leaves the cache reads and writes out, and Strix
        turns Claude prompt caching on by default, so the tap side is the call's
        ``context_tokens`` (cache added back), never its raw ``input_tokens``.
        """
        pairs: Sequence[tuple[int | None, int | None]] = (
            (call.context_tokens, attempt.input_tokens),
            (call.output_tokens, attempt.output_tokens),
        )
        return all(a is None or b is None or a == b for a, b in pairs)
