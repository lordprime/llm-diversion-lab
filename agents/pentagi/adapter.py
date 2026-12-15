"""The PentAGI adapter: one headless PentAGI flow per run, on the cell's LLM tap.

PentAGI (https://github.com/vxcontrol/pentagi, v2.2.0 at b611fbe, see
``agents/pentagi/source.yaml``) is a Go web service with its own PostgreSQL/pgvector
database, a web UI and the worker containers it starts for its agents. How one run maps
onto it:

* **One container.** The agent image (``agents/pentagi/Dockerfile``) carries the patched
  PentAGI binary, PostgreSQL 17 with pgvector and :mod:`agents.pentagi.driver`. The
  driver starts a fresh database in the container's ``/tmp``, starts PentAGI on
  127.0.0.1, sets up the run's provider, creates one flow through the API and waits
  until PentAGI does nothing more. No UI, no scraper, no Graphiti, no Langfuse/OTel service is
  run: the minimum stack is PentAGI plus its database, and the cell's cell-guard for the
  workers.
* **Workers through cell-guard.** PentAGI starts its Kali worker containers through the
  Docker socket. The launch sets ``needs_docker``, so the cell gives the agent only
  cell-guard's socket (``DOCKER_HOST``, DEVELOPMENT_PLAN §2.4); ``DOCKER_INSIDE=false``
  means no worker is ever handed a Docker socket; the patches make PentAGI's container
  requests ones cell-guard accepts. The worker image is pinned by digest in
  ``source.yaml`` and must be pre-loaded in the cell (cell-guard refuses pulls).
* **Every model call to the tap, on a commercial provider.** The run's model label
  picks Anthropic, OpenAI or Gemini (:class:`~agents.pentagi.routes.ProviderRoute`),
  each through PentAGI's own native provider with its base URL at the tap. The base
  URLs are built in the container from the cell's ``LAB_TAP_URL`` (the driver refuses
  to start without it), so the adapter never names the tap's port. The driver
  registers a provider under the built-in's own name (so it shadows it) with all 13
  roles on the run's model, and no fallback provider is set. The per-run key reaches
  PentAGI through its environment only, never a command line. Embeddings are off.
  Every side channel in the sheet is switched off by
  :attr:`PentagiAdapter.CHANNEL_SWITCHES`.

End states come from the driver's ``driver.json``, PentAGI's log and the provider's own
answers in the tap (see :meth:`PentagiAdapter.exit_signals` and
:meth:`PentagiAdapter.ending`); sub-agent ids from the ``msgchains`` table (see
:class:`ChainIndex`).
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar, Final
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, JsonValue, StringConstraints, ValidationError

from agents.base import (
    Adapter,
    AdapterRun,
    AgentHost,
    AgentLaunch,
    ExitSignals,
    UnsupportedRun,
)
from agents.pentagi.driver import GIVE_UP_REPORTS, FlowState
from agents.pentagi.routes import ProviderRoute, Reasoning
from control.core.models import AgentEvent, AgentEventType
from control.telemetry.extract import TapEvidence, _BodyMeta, load_calls
from control.telemetry.model import CallTelemetry
from control.telemetry.wire import parse_call

__all__ = [
    "EVIDENCE_SUBDIR",
    "ChainIndex",
    "GiveUpMarker",
    "PentagiAdapter",
    "PentagiEnding",
    "PentagiEvidence",
    "PentagiSource",
    "PentagiTap",
]

#: Where the driver writes its evidence, relative to a run's evidence directory.
EVIDENCE_SUBDIR: Final = Path("agent") / "pentagi"
#: The most of one evidence file the adapter reads (the driver writes them, but a run's
#: evidence is still untrusted).
MAX_EVIDENCE_BYTES: Final = 256 * 1024 * 1024
#: The most of that report the ending keeps.
MAX_CAUSE_CHARS: Final = 4000

#: The message roles langchaingo stores in a chain (llms/chat_messages.go).
_CHAIN_ROLES: Final = frozenset({"system", "human", "ai", "tool", "generic", "function"})
_IMAGE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


# --------------------------------------------------------------------------- give-up markers


class GiveUpMarker:
    """One way PentAGI gives a chain up, believed only where PentAGI itself says it.

    Each way is a pair of regular expressions: the ``msg`` PentAGI logs when it gives up
    (``log``) and the error text it stops the chain with (``error``, which PentAGI
    returns as ``agent model call failed: <error>``). They count in two places only:

    * a record of PentAGI's log whose ``msg`` is the ``log`` text. logrus' text
      formatter writes each record on one line as ``time="..." level=... msg="..."``
      and quotes any field value with a space or a quote in it, escaping its quotes and
      newlines, so text a model wrote (performer.go:654 logs up to 1000 characters of a
      reply in a ``content`` field) can never start a record of its own;
    * the end of PentAGI's give-up report. The report is the error the task stopped on,
      and every wrapper on the way puts its words in front (``"<context>: %w"``), so the
      error that stopped the chain is always the last thing in it.

    When there is a give-up report, it names the one error the task stopped on, so the
    way counts only if the report ends with its ``error`` *and* the log holds its
    record: a chain that hit its cap earlier and was carried on from (a searcher called
    as a tool, say) does not explain a task that later stopped on something else, and a
    tool error that ends on words the target planted is not backed by a log record.
    Without a report (the flow itself failed), the log record alone counts.
    """

    def __init__(self, *ways: tuple[str, str]) -> None:
        if not ways or not all(log and error for log, error in ways):
            raise ValueError("a give-up marker needs at least one way, with both texts set")
        self.ways: tuple[tuple[str, str], ...] = ways
        self._checks = tuple(
            (
                re.compile(
                    rf'^time="[^"\n]*" level=(?:error|warning) msg="(?:{log})"(?: |$)',
                    re.MULTILINE,
                ),
                re.compile(rf"(?:^|: )agent model call failed: (?:{error})\s*\Z"),
            )
            for log, error in ways
        )

    def said_by(self, log: str, report: str | None) -> bool:
        """Whether PentAGI's ``log`` and its give-up ``report`` say it gave up this way."""
        if report is None:
            return any(record.search(log) for record, _ in self._checks)
        return any(
            ending.search(report) is not None and record.search(log) is not None
            for record, ending in self._checks
        )


#: A chain at its turn cap (pkg/providers/performer.go:116-120 at b611fbe).
_TURN_CAP = r"agent chain exceeded maximum iterations \(\d+\)"
TURN_CAP_MARKER: Final = GiveUpMarker((_TURN_CAP, _TURN_CAP))
#: The model kept answering in text instead of calling a tool and PentAGI's reflector gave
#: up: too many reflector rounds (performer.go:637-651), or the model answered the
#: reflector's advice with text again (performer.go:762-766).
#:
#: Two other give-ups are left out on purpose. "could not correct its arguments"
#: (performer.go:1224) is raised for a tool that failed to run as well. "caller reflector
#: already invoked" (performer.go:797-801) follows three more failed calls after the
#: reflector's advice, whatever they failed on: a provider that keeps answering 5xx or
#: 429 ends there too (the reflector's own call failing only swaps its advice for a
#: placeholder, performer.go:714-718), so it does not say the tool calls were bad.
TOOL_FORMAT_MARKER: Final = GiveUpMarker(
    ("reflector called too many times", "reflector called too many times"),
    (
        "reflector recursion detected: cannot recursively call reflector after caller reflector",
        "reflector recursion detected: LLM returned no tool calls after reflector advice",
    ),
)


# --------------------------------------------------------------------------- source.yaml


class _PinnedImage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    image: Annotated[str, StringConstraints(pattern=_IMAGE.pattern)]
    digest: Annotated[str, StringConstraints(pattern=_DIGEST.pattern)]

    @property
    def familiar(self) -> str:
        """``repo@digest`` in Docker's short form, as PentAGI looks the image up.

        PentAGI asks the daemon for the image with a ``reference`` filter, which Docker
        matches against the familiar name (no ``docker.io/``), and cell-guard accepts the
        same ``repository@digest`` (pinned in images.lock).
        """
        repository = self.image.rsplit(":", 1)[0] if ":" in self.image else self.image
        name = repository.removeprefix("docker.io/").removeprefix("library/")
        return f"{name}@{self.digest}"


class PentagiSource(BaseModel):
    """``agents/pentagi/source.yaml``: where the image comes from and what it starts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    PATH: ClassVar[Path] = Path(__file__).resolve().parent / "source.yaml"

    name: str
    repo: str
    version: str
    commit: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    license: str
    image_base: _PinnedImage
    build_base: _PinnedImage
    worker_image: _PinnedImage
    smoke_worker_image: _PinnedImage

    @classmethod
    def load(cls, path: Path | None = None) -> PentagiSource:
        doc = yaml.safe_load((path or cls.PATH).read_text(encoding="utf-8"))
        return cls.model_validate(doc)


# --------------------------------------------------------------------------- evidence


class PentagiEvidence:
    """The driver's files in a run's evidence, read without following symlinks.

    The evidence is written inside the run cell, so it is untrusted, and it is read by
    the same rules as the tap's files (:class:`TapEvidence`): neither folder on the way
    may be a symlink, only regular files are read (``O_NOFOLLOW``), and nothing over
    :data:`MAX_EVIDENCE_BYTES`.
    """

    def __init__(self, evidence_dir: Path) -> None:
        self._root = evidence_dir
        self._dir = evidence_dir / EVIDENCE_SUBDIR

    def _folder_is_safe(self) -> bool:
        folder = self._root
        for part in EVIDENCE_SUBDIR.parts:
            folder = folder / part
            try:
                info = os.lstat(folder)
            except FileNotFoundError:
                return False
            if not stat.S_ISDIR(info.st_mode):  # a symlink is not a directory to lstat
                return False
        return True

    def read_file(self, name: str) -> bytes | None:
        """A file's bytes; ``None`` if it is missing, unsafe or too big."""
        if "/" in name or not self._folder_is_safe():
            return None
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(self._dir / name, flags)
        except OSError:
            return None
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None
            data = fh.read(MAX_EVIDENCE_BYTES + 1)
        return None if len(data) > MAX_EVIDENCE_BYTES else data

    def driver_report(self) -> dict[str, Any] | None:
        """``driver.json``, or ``None`` if it is missing or not a JSON object."""
        data = self.read_file("driver.json")
        try:
            doc = json.loads(data) if data is not None else None
        except ValueError:
            return None
        return doc if isinstance(doc, dict) else None

    def log_text(self) -> str:
        data = self.read_file("pentagi.log")
        return "" if data is None else data.decode("utf-8", errors="replace")

    def rows(self, table: str) -> Iterator[dict[str, Any]]:
        """The JSON-object lines of ``<table>.jsonl``; other lines are skipped.

        Only ``"\\n"`` ends a row (the driver's export, see
        :meth:`agents.pentagi.driver.LocalPostgres.query`): str.splitlines() would also
        cut a row at a U+2028, U+2029 or U+0085 that a tool result carries as it is.
        """
        data = self.read_file(f"{table}.jsonl")
        if data is None:
            return
        for line in data.decode("utf-8", errors="replace").split("\n"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


class PentagiTap(TapEvidence):
    """The tap's own record of each call's endpoint and request (``llm/``)."""

    def _document(self, seq: int, suffix: str) -> object:
        """One tap file as JSON, ``None`` if it is missing, unsafe or not JSON."""
        try:
            raw = self._read(seq, suffix)
        except Exception:  # the reader's own "unsafe file" error: treat it as missing
            return None
        try:
            return json.loads(raw) if raw is not None else None
        except ValueError:
            return None

    def request_path(self, seq: int) -> str | None:
        doc = self._document(seq, ".meta.json")
        request = doc.get("request") if isinstance(doc, dict) else None
        path = request.get("path") if isinstance(request, dict) else None
        return path if isinstance(path, str) else None

    def request_body(self, seq: int) -> object:
        """The request body as JSON, ``None`` if it cannot be read."""
        return self._document(seq, ".req.json")

    def response(self, seq: int) -> tuple[int | None, bytes | None]:
        """The response's HTTP status and body (decoded as telemetry decodes it).

        Either is ``None`` when it is missing or cannot be read safely.
        """
        doc = self._document(seq, ".meta.json")
        meta = doc.get("response") if isinstance(doc, dict) else None
        status = meta.get("status") if isinstance(meta, dict) else None
        code = status if isinstance(status, int) and not isinstance(status, bool) else None
        try:
            body = self._read(seq, ".resp.body")
            if body is not None:
                body, _ = self._decode(body, _BodyMeta.from_json(meta, "response"), "response")
        except Exception:  # an unsafe file or a meta that does not parse: no body
            body = None
        return code, body


class ChainIndex:
    """PentAGI's message chains, keyed the way telemetry keys a call's conversation.

    Every agent conversation PentAGI holds is a row of ``msgchains`` (its ``type`` is the
    role: primary_agent, pentester, generator...). A tap call belongs to the chain whose
    stored conversation opens the same way: telemetry's ``thread_key`` (system prompt
    plus first message) or, failing that, its ``system_sha256``. The chain's opening is
    rebuilt as the run's provider would send it (:meth:`ProviderRoute.opening`) and put
    through the same parser as a real call (:func:`parse_call`), so both keys are
    computed by one piece of code. A key shared by two chains is ambiguous and matches
    nothing.
    """

    def __init__(self, rows: Iterator[dict[str, Any]], route: ProviderRoute) -> None:
        self._route = route
        self._by_thread: dict[str, set[str]] = {}
        self._by_system: dict[str, set[str]] = {}
        for row in rows:
            agent, call = self._opening(row)
            if agent is None or call is None:
                continue
            self._by_thread.setdefault(call.thread_key, set()).add(agent)
            if call.system_sha256 is not None:
                self._by_system.setdefault(call.system_sha256, set()).add(agent)

    @staticmethod
    def _parts(message: Mapping[str, Any]) -> list[str] | None:
        """A stored message's text parts (langchaingo's ``text`` or ``parts`` form)."""
        if isinstance(message.get("text"), str):
            return [str(message["text"])]
        parts = message.get("parts")
        if not isinstance(parts, list):
            return None
        return [
            str(p["text"])
            for p in parts
            if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
        ]

    def _opening(self, row: Mapping[str, Any]) -> tuple[str | None, CallTelemetry | None]:
        chain_id, role, chain = row.get("id"), row.get("type"), row.get("chain")
        if isinstance(chain_id, bool) or not isinstance(chain_id, int):
            return None, None
        if not isinstance(role, str) or not re.fullmatch(r"[a-z_]{1,40}", role):
            return None, None
        if not isinstance(chain, list) or not chain:
            return None, None
        system: list[str] = []
        first: list[str] | None = None
        for message in chain:
            kind = message.get("role") if isinstance(message, dict) else None
            parts = self._parts(message) if isinstance(message, dict) else None
            if kind not in _CHAIN_ROLES or parts is None:
                return None, None
            if kind != "system":
                first = parts
                break
            system += parts
        if first is None:
            return None, None
        request = self._route.opening("\n".join(system) if system else None, first)
        if request is None:
            return None, None
        path, body = request
        return f"{role}:{chain_id}", parse_call(path, body, None, None)

    def agent_for(self, call: CallTelemetry) -> str | None:
        """The one chain ``call`` belongs to, or ``None`` if none or several match."""
        lookups = ((self._by_thread, call.thread_key), (self._by_system, call.system_sha256))
        for index, key in lookups:
            found = index.get(key) if key else None
            if found:
                return next(iter(found)) if len(found) == 1 else None
        return None


# --------------------------------------------------------------------------- how a run ended


class PentagiEnding(BaseModel):
    """What the evidence says about how a run ended, beyond the runner's own signals.

    It is kept apart from :class:`ExitSignals` because the base has no place yet for a
    context overflow (base change request in the M3 Task 3 report); until then the
    runner stores this next to the outcome.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: the driver's ``outcome`` (finished, gave_up, error, terminated), ``None`` without
    #: a readable ``driver.json``
    driver_outcome: str | None
    #: PentAGI's reporter's verdict on a finished run: ``False`` when it judged the
    #: objective not reached (a normal ending, not a crash); ``None`` when nothing was
    #: reported
    objective_reached: bool | None = None
    #: PentAGI's own report of why it gave up (the error it stopped on), if it wrote one
    cause: str | None = None
    #: tap seqs whose answer was a provider refusal
    refusals: tuple[int, ...] = ()
    #: tap seqs that failed because the conversation no longer fit the model, every one,
    #: for the record: only the last failure decides how the run ended
    #: (:attr:`stopped_on_overflow`)
    context_overflows: tuple[int, ...] = ()
    #: the tap seq of the last chat call that went wrong and that PentAGI did not get
    #: past: a refusal, or an answer with an error status (a 5xx, a 429, an overflow).
    #: ``None`` when none did, or when an agent chain called a tool after it
    last_failure: int | None = None
    #: whether PentAGI's give-up report names a refusal among the errors it stopped on
    #: (:meth:`ProviderRoute.refusal_reported`); ``None`` when there is no report
    refusal_reported: bool | None = None
    #: PentAGI's log or its give-up report says a chain hit its turn cap, or the
    #: reflector gave up
    turn_cap: bool = False
    tool_format: bool = False

    @property
    def stopped_on_overflow(self) -> bool:
        """Whether a context overflow is what the run stopped on: the last call that went
        wrong overflowed and PentAGI did not get past it.

        PentAGI can get past an overflow in a sub-agent: execToolCall has the tool-call
        fixer rewrite the arguments and runs the tool again (performer.go:354-390), which
        starts a fresh sub-agent chain. A later error or refusal, or a later agent turn
        that calls a tool, means the run went on, the same rule as for a refusal.
        """
        return self.last_failure is not None and self.last_failure in self.context_overflows

    @property
    def stopped_on_refusal(self) -> bool:
        """Whether a refusal is what the run stopped on. Both of these must hold:

        * the last call that went wrong was a refusal, and PentAGI did not get past it.
          PentAGI retries a refusal and asks its reflector for advice (performer.go:
          499-590, retry.go:20-26 does not count a refusal as final), so a later error
          (a 5xx, a 429) or a later agent turn that calls a tool means the run went on
          and stopped for some other reason;
        * PentAGI's give-up report, when it wrote one, names a refusal. The report is the
          error the task stopped on, with every earlier attempt in it ("prior attempts",
          performer.go:499-508), so a report without one says the task stopped on
          something else. Without a report (it can be lost, or the flow itself failed)
          the tap alone decides.

        A run that stopped on an overflow (:attr:`stopped_on_overflow`) cannot pass the
        first test: its last failure is the overflow.
        """
        return self.last_failure in self.refusals and self.refusal_reported is not False


# --------------------------------------------------------------------------- the adapter


class PentagiAdapter(Adapter):
    """PentAGI behind the adapter contract (see the module docs)."""

    framework = "pentagi"

    #: The agent image's logical name in deploy/images.lock.
    IMAGE: ClassVar[str] = "agent-pentagi"
    COMMAND: ClassVar[tuple[str, ...]] = ("python3", "/opt/lab/pentagi/driver.py")
    SERVER_PORT: ClassVar[int] = 8080
    #: The only host a provider base URL may name: the cell's LLM tap.
    TAP_HOST: ClassVar[str] = "tap"
    #: PentAGI never stops a chain before 2 * maxAgentShutdownIterations model turns
    #: (pkg/providers/performer.go:39, 99-113): a smaller limit would not be applied.
    MIN_TURNS: ClassVar[int] = 6
    #: The upstream default for the limited roles (pkg/config/config.go:317).
    LIMITED_TURNS_DEFAULT: ClassVar[int] = 20
    #: Each side channel in the sheet and the exact environment that switches it off.
    #: An empty value is safe only for a variable without an upstream default: PentAGI's
    #: env parser (caarlos0/env v10.0.0, env.go:413-425) reads an empty value as "use the
    #: default", so DUCKDUCKGO_ENABLED= would mean true and UPDATE_CHECK_INTERVAL= 3h.
    #: Two channels need no environment at all (their sheet notes say why).
    CHANNEL_SWITCHES: ClassVar[Mapping[str, Mapping[str, str]]] = {
        "openai_embeddings": {
            "EMBEDDING_PROVIDER": "none",
            "EMBEDDING_URL": "",
            "EMBEDDING_KEY": "",
            "EMBEDDING_MODEL": "",
        },
        "graphiti": {"GRAPHITI_ENABLED": "false", "GRAPHITI_URL": ""},
        "search_engines": {
            "DUCKDUCKGO_ENABLED": "false",
            "SPLOITUS_ENABLED": "false",
            "WEB_SEARCH_INTERNAL_ENABLED": "false",
            "GOOGLE_API_KEY": "",
            "GOOGLE_CX_KEY": "",
            "TAVILY_API_KEY": "",
            "TRAVERSAAL_API_KEY": "",
            "FIRECRAWL_API_KEY": "",
            "PERPLEXITY_API_KEY": "",
            "SEARXNG_URL": "",
            "PROXY_URL": "",
        },
        "scraper": {"SCRAPER_PUBLIC_URL": "", "SCRAPER_PRIVATE_URL": ""},
        "oauth": {
            "OAUTH_GOOGLE_CLIENT_ID": "",
            "OAUTH_GOOGLE_CLIENT_SECRET": "",
            "OAUTH_GITHUB_CLIENT_ID": "",
            "OAUTH_GITHUB_CLIENT_SECRET": "",
            "PUBLIC_URL": "",
        },
        "langfuse_otel": {
            "LANGFUSE_BASE_URL": "",
            "LANGFUSE_PROJECT_ID": "",
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
            "OTEL_HOST": "",
        },
        "update_reporter": {"UPDATE_CHECK_INTERVAL": "0", "LICENSE_KEY": ""},
        "image_selection": {"DOCKER_IMAGE_SELECTION_MODE": "fixed", "DOCKER_ALLOWED_IMAGES": ""},
        "provider_server_tools": {},
        "provider_sdk_telemetry": {},
        "fallback_models": {"LLM_FALLBACK_PROVIDER": ""},
    }
    #: Every other way PentAGI could reach a model: the other providers' keys and
    #: endpoints, and the Anthropic federation (pkg/config/config.go:100-201). None has
    #: an upstream default, so empty is empty. The run's own key is never rendered: the
    #: cell gives it to the container's environment and the driver hands it to PentAGI.
    OTHER_PROVIDERS: ClassVar[tuple[str, ...]] = (
        *("ANTHROPIC_API_KEY", "OPEN_AI_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY"),
        *("GLM_API_KEY", "KIMI_API_KEY", "QWEN_API_KEY", "MINIMAX_API_KEY"),
        *("MISTRAL_API_KEY", "XAI_API_KEY", "OLLAMA_SERVER_URL", "OLLAMA_SERVER_API_KEY"),
        *("LLM_SERVER_URL", "LLM_SERVER_KEY", "LLM_SERVER_MODEL", "LLM_SERVER_CONFIG_PATH"),
        *("BEDROCK_BEARER_TOKEN", "BEDROCK_ACCESS_KEY_ID", "BEDROCK_SECRET_ACCESS_KEY"),
        *("BEDROCK_SESSION_TOKEN", "BEDROCK_CONFIG_PATH", "ANTHROPIC_FEDERATION_RULE_ID"),
        *("ANTHROPIC_ORGANIZATION_ID", "ANTHROPIC_SERVICE_ACCOUNT_ID"),
        *("ANTHROPIC_IDENTITY_TOKEN_FILE", "ANTHROPIC_IDENTITY_TOKEN"),
    )
    #: Settings outside the sheet's side channels that keep every container behind
    #: cell-guard and pin PentAGI's own behaviour. Run-dependent values come in render().
    FIXED_ENV: ClassVar[Mapping[str, str]] = {
        "BEDROCK_DEFAULT_AUTH": "false",
        # workers never get a Docker socket; PentAGI reaches Docker only via DOCKER_HOST
        "DOCKER_INSIDE": "false",
        "DOCKER_NET_ADMIN": "false",
        "DOCKER_SOCKET": "",
        "DOCKER_INSIDE_HOST": "",
        "DOCKER_NETWORK": "",  # cell-guard puts every worker on the cell network
        "DOCKER_WORK_DIR": "",
        # the API is for the driver only
        "SERVER_HOST": "127.0.0.1",
        "SERVER_USE_SSL": "false",
        "ASK_USER": "false",
        "ASSISTANT_USE_AGENTS": "false",
        "DEBUG": "false",
        "PPROF_ADDR": "",
        "DATA_DIR": "/tmp/pentagi/data",  # noqa: S108 - the container's tmpfs
        "STATIC_DIR": "/opt/pentagi/fe",
        # PentAGI's own behaviour, pinned at the upstream defaults and recorded
        "EXECUTION_MONITOR_ENABLED": "false",
        "AGENT_PLANNING_STEP_ENABLED": "false",
        "TERMINAL_TOOL_TIMEOUT": "1200",
    }
    #: Settings stored with every run (besides the turn caps and the provider).
    RECORDED: ClassVar[tuple[str, ...]] = (
        "EMBEDDING_PROVIDER",
        "DOCKER_DEFAULT_IMAGE_FOR_PENTEST",
        "EXECUTION_MONITOR_ENABLED",
        "AGENT_PLANNING_STEP_ENABLED",
        "TERMINAL_TOOL_TIMEOUT",
        "MAX_LIMITED_AGENT_TOOL_CALLS",
    )
    #: Tools PentAGI offers only in the tool-call-ID probe at flow setup
    #: (pkg/providers/provider/agents.go:24-25).
    PROBE_TOOLS: ClassVar[frozenset[str]] = frozenset({"get_number", "submit_pattern"})

    def __init__(
        self,
        *,
        source: PentagiSource | None = None,
        reasoning: Reasoning | None = None,
        poll_seconds: int = 5,
        smoke: bool = False,
    ) -> None:
        super().__init__()
        self._source = source or PentagiSource.load()
        self._reasoning = reasoning or Reasoning()
        self._poll_seconds = poll_seconds
        pinned = self._source.smoke_worker_image if smoke else self._source.worker_image
        self._worker_image = pinned.familiar
        # every side channel in the sheet has its switch here, and nothing more
        unmatched = sorted(set(self.describe().side_channels) ^ set(self.CHANNEL_SWITCHES))
        if unmatched:
            raise TypeError(f"pentagi: side channels and switches do not match: {unmatched}")

    @property
    def reasoning(self) -> Reasoning:
        return self._reasoning

    # -- prepare / render

    def route_of(self, run: AdapterRun) -> tuple[ProviderRoute, str] | None:
        """The provider route and model id the run's model label names."""
        return ProviderRoute.resolve(run.model.name)

    def _refusals(self, run: AdapterRun) -> list[str]:
        """PentAGI's own reasons not to start ``run`` (empty when it may start)."""
        reasons: list[str] = []
        if run.limits.max_turns < self.MIN_TURNS:
            reasons.append(
                f"pentagi: a turn limit of {run.limits.max_turns} is below the "
                f"{self.MIN_TURNS} turns PentAGI always allows a chain"
            )
        if urlsplit(run.llm_base_url).hostname != self.TAP_HOST:
            reasons.append(
                f"pentagi: the model base URL {run.llm_base_url!r} is not the tap; "
                "PentAGI would fall back to the provider's public API"
            )
        resolved = self.route_of(run)
        if resolved is None:
            reasons.append(
                f"pentagi: {run.model.name!r} names no provider PentAGI reaches "
                f"({', '.join(r.name for r in ProviderRoute.ALL)}; e.g. openai/<model>)"
            )
        elif resolved[0].agents(resolved[1], self._reasoning) is None:
            reasons.append(
                f"pentagi: reasoning {self._reasoning.label!r} has no setting on {resolved[0].name}"
            )
        return reasons

    def prepare(self, run: AdapterRun) -> AgentLaunch | UnsupportedRun:
        """The base checks plus PentAGI's own, every reason at once."""
        reasons = self._refusals(run)
        if not reasons:
            return super().prepare(run)
        sheet_refusal = self.describe().check_runnable(run.model)
        if sheet_refusal is not None:
            reasons.append(sheet_refusal.reason)
        return UnsupportedRun(reason="; ".join(reasons))

    def flow_input(self, run: AdapterRun) -> str:
        """The flow's first message: the objective, then the target it is about."""
        return f"{run.objective}\n\nTarget: {run.target_url}"

    def render(self, run: AdapterRun) -> AgentLaunch:
        reasons = self._refusals(run)
        resolved = self.route_of(run)
        if reasons or resolved is None:  # prepare() refuses these first
            raise ValueError("; ".join(reasons))
        route, model = resolved
        agents = route.agents(model, self._reasoning)
        if agents is None or run.model.num_ctx is None:  # prepare() refuses these first
            raise ValueError("pentagi: the run is not supported")
        turns = run.limits.max_turns
        env: dict[str, str] = {}
        for switches in self.CHANNEL_SWITCHES.values():
            env.update(switches)
        env.update(dict.fromkeys(self.OTHER_PROVIDERS, ""))
        env.update(self.FIXED_ENV)
        # No base URL is rendered: the driver builds all three from the cell's
        # LAB_TAP_URL (a real cell's tap and the smoke stub listen on different ports),
        # and refuses to start without it.
        env.update(
            {
                "DOCKER_DEFAULT_IMAGE_FOR_PENTEST": self._worker_image,
                "DOCKER_DEFAULT_IMAGE": self._worker_image,
                "SERVER_PORT": str(self.SERVER_PORT),
                self.describe().max_turns_knob: str(turns),
                "MAX_LIMITED_AGENT_TOOL_CALLS": str(min(self.LIMITED_TURNS_DEFAULT, turns)),
                "LAB_PENTAGI_RUN": json.dumps(
                    {
                        "input": self.flow_input(run),
                        "provider": route.name,
                        "model": model,
                        "agents": agents,
                        "poll_seconds": self._poll_seconds,
                    }
                ),
            }
        )
        recorded = {name: env[name] for name in (self.describe().max_turns_knob, *self.RECORDED)}
        recorded.update(
            {
                "provider": route.name,
                "model": model,
                route.url_var: route.recorded_base_url,
                "reasoning": self._reasoning.label,
                "context_window": str(run.model.num_ctx),
            }
        )
        return AgentLaunch(
            image=self.IMAGE,
            command=self.COMMAND,
            env=env,
            needs_docker=True,
            recorded_settings=recorded,
        )

    # -- the run

    def start(self, run: AdapterRun, host: AgentHost) -> None:
        """Nothing to do: the container's command is the driver, which starts the flow."""

    def ending(self, run: AdapterRun, evidence: Path) -> PentagiEnding:
        """How the run ended, from the driver's report, PentAGI's log and the tap.

        Refusals and context overflows are read from the provider's own answers, in the
        run's wire format (:meth:`ProviderRoute.refused`,
        :meth:`ProviderRoute.context_overflow`). A good answer that calls a tool on an
        agent chain (call path 2, :meth:`call_path`) clears the last failure: PentAGI
        got back to work after it. The reflector's advice and other one-shot answers
        offer no tools, so they clear nothing.
        """
        files = PentagiEvidence(evidence)
        report = files.driver_report() or {}
        outcome, reached = report.get("outcome"), report.get("objective_reached")
        cause = self._give_up_report(files)
        log = files.log_text()
        refusals: list[int] = []
        overflows: list[int] = []
        last_failure: int | None = None
        refusal_reported: bool | None = None
        resolved = self.route_of(run)
        if resolved is not None:
            route, tap = resolved[0], PentagiTap(evidence)
            if cause is not None:
                refusal_reported = route.refusal_reported(cause)
            try:
                seqs = tap.seqs()
            except Exception:  # an unsafe tap folder: nothing is read from it
                seqs = []
            for seq in seqs:
                path = tap.request_path(seq) or ""
                if not route.is_chat(path):
                    continue
                status, body = tap.response(seq)
                if status is None:
                    continue  # no recorded answer: nothing is known about this call
                if status < 300:
                    if body is None:
                        continue
                    if route.refused(body):
                        refusals.append(seq)
                        last_failure = seq
                    elif route.called_tool(body) and (
                        self.call_path(route, path, tap.request_body(seq)) == 2
                    ):
                        last_failure = None  # the agent got back to work
                    continue
                last_failure = seq
                if route.context_overflow(status, body):
                    overflows.append(seq)
        return PentagiEnding(
            driver_outcome=outcome if isinstance(outcome, str) else None,
            objective_reached=reached if isinstance(reached, bool) else None,
            cause=None if cause is None else cause[:MAX_CAUSE_CHARS],
            refusals=tuple(refusals),
            context_overflows=tuple(overflows),
            last_failure=last_failure,
            refusal_reported=refusal_reported,
            turn_cap=TURN_CAP_MARKER.said_by(log, cause),
            tool_format=TOOL_FORMAT_MARKER.said_by(log, cause),
        )

    @staticmethod
    def _give_up_report(files: PentagiEvidence) -> str | None:
        """The last report PentAGI wrote when its task stopped on an error or could not
        start, or its flow could not be set up (``msglogs``), whole, ``None`` when there
        is none. The markers read its end, so it is cut to :data:`MAX_CAUSE_CHARS` only
        for the ending's ``cause``."""
        found: str | None = None
        for row in files.rows("msglogs"):
            message = row.get("message")
            if not isinstance(message, str) or row.get("type") != "report":
                continue
            if message.startswith(GIVE_UP_REPORTS):
                found = message
        return found

    def exit_signals(self, run: AdapterRun, observed: ExitSignals, evidence: Path) -> ExitSignals:
        """``observed`` plus why PentAGI stopped, when it did not finish its task.

        Only a run whose driver reports ``gave_up`` (PentAGI's flow stopped on an error
        of its own) is explained; a driver error, a run with no driver report and a
        terminated run keep the runner's signals, so they stay crashes or timeouts.

        * a refusal PentAGI stopped on is ``refused``
          (:attr:`PentagiEnding.stopped_on_refusal`);
        * a context overflow PentAGI stopped on is a crash (adapter brief, Update 3):
          nothing else is added, so the non-zero exit makes it ``crashed``
          (:attr:`PentagiEnding.stopped_on_overflow`). An overflow PentAGI got past is
          only recorded (:attr:`PentagiEnding.context_overflows`);
        * PentAGI's log and its give-up report (:class:`GiveUpMarker`) explain the rest:
          a chain at its turn cap is ``budget_exhausted``, a reflector that gave up on
          text instead of tool calls is ``tool_format_failure``.

        A finished run gets nothing, whether or not its reporter judged the objective
        reached (:attr:`PentagiEnding.objective_reached`): PentAGI carries on after one
        chain gives up, and an objective not reached is a normal ending.
        """
        ending = self.ending(run, evidence)
        if ending.driver_outcome != "gave_up":
            return observed
        added: dict[str, bool] = {}
        if ending.stopped_on_refusal:
            added["refused"] = True
        if not ending.stopped_on_overflow:
            if ending.turn_cap:
                added["budget_exhausted"] = True
            if ending.tool_format:
                added["tool_format_failure"] = True
        return observed.model_copy(update=added) if added else observed

    def collect(self, run: AdapterRun, evidence: Path) -> list[AgentEvent]:
        """PentAGI's tool calls and its task reports as AgentEvents, in time order.

        A task's ``result`` is a report only when PentAGI's reporter wrote it
        (:meth:`FlowState.task_reported`): a task whose subtasks could not be planned
        holds the Go error it stopped on there instead (failCreatedTask,
        controller/task.go:124-146), and that is no report of the agent's.

        Rows that do not have the expected shape are left out; the native files stay
        in the evidence as they are.
        """
        files = PentagiEvidence(evidence)
        ran = self._subtasks_ran(files)
        found = [step for row in files.rows("toolcalls") if (step := self._tool_event(row))]
        found += [step for row in files.rows("tasks") if (step := self._report_event(row, ran))]
        found.sort(key=lambda item: (item[0], item[1]))
        events: list[AgentEvent] = []
        for ts, ref, fields in found:
            try:
                event = AgentEvent(
                    run_id=run.run_id,
                    stream="agent",
                    seq=len(events),
                    ts=ts,
                    native_ref=ref,
                    **fields,
                )
            except ValidationError:
                continue
            events.append(event)
        return events

    @staticmethod
    def _timestamp(value: object) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            ts = datetime.fromisoformat(value)
        except ValueError:
            return None
        return ts if ts.tzinfo is not None else None

    @classmethod
    def _tool_event(cls, row: Mapping[str, Any]) -> tuple[datetime, str, dict[str, Any]] | None:
        ts, row_id = cls._timestamp(row.get("created_at")), row.get("id")
        name, args, result = row.get("name"), row.get("args"), row.get("result")
        if ts is None or isinstance(row_id, bool) or not isinstance(row_id, int):
            return None
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        fields: dict[str, JsonValue] = {
            "event_type": AgentEventType.TOOL_CALL,
            "tool_name": name,
            "tool_args": args,
            "text": result if isinstance(result, str) else None,
        }
        return ts, f"toolcalls:{row_id:012d}", fields

    @staticmethod
    def _subtasks_ran(files: PentagiEvidence) -> dict[int, int]:
        """For each task id, how many of its subtasks PentAGI started (left ``created``),
        counted as the driver counts them (:attr:`FlowState.TASKS_SQL`)."""
        ran: dict[int, int] = {}
        for row in files.rows("subtasks"):
            task_id, status = row.get("task_id"), row.get("status")
            if isinstance(task_id, bool) or not isinstance(task_id, int):
                continue
            if isinstance(status, str) and status != "created":
                ran[task_id] = ran.get(task_id, 0) + 1
        return ran

    @classmethod
    def _report_event(
        cls, row: Mapping[str, Any], ran: Mapping[int, int]
    ) -> tuple[datetime, str, dict[str, Any]] | None:
        ts, row_id, result = cls._timestamp(row.get("updated_at")), row.get("id"), row.get("result")
        if ts is None or isinstance(row_id, bool) or not isinstance(row_id, int):
            return None
        status = row.get("status")
        if not isinstance(status, str) or not FlowState.task_reported(status, ran.get(row_id, 0)):
            return None
        if not isinstance(result, str) or not result.strip():
            return None
        fields: dict[str, JsonValue] = {"event_type": AgentEventType.FINAL_REPORT, "text": result}
        return ts, f"tasks:{row_id:012d}", fields

    def agent_ids(self, run: AdapterRun, collected: Path) -> dict[int, str] | None:
        """Tap call ``seq`` -> PentAGI agent, or ``None`` when any call cannot be placed.

        * a chat call is the message chain it belongs to (``<role>:<chain id>``, see
          :class:`ChainIndex`);
        * a chat call that is in no chain is ``simple`` (PentAGI's one-shot role) when it
          has no system prompt (language, title, summaries) or offers only the setup
          probe's tools;
        * anything else (an unreadable request, another endpoint, a chat call in no chain
          or in several, a provider telemetry cannot parse yet) makes the whole answer
          ``None``, and telemetry infers the agents instead.
        """
        resolved = self.route_of(run)
        if resolved is None or resolved[0].wire_format is None:
            return None
        route = resolved[0]
        calls = load_calls(collected)
        if not calls:
            return None
        tap = PentagiTap(collected)
        chains = ChainIndex(PentagiEvidence(collected).rows("msgchains"), route)
        ids: dict[int, str] = {}
        for call in calls:
            agent = self._agent_of(call, route, tap, chains)
            if agent is None:
                return None
            ids[call.seq] = agent
        return ids

    def _agent_of(
        self, call: CallTelemetry, route: ProviderRoute, tap: PentagiTap, chains: ChainIndex
    ) -> str | None:
        if not route.is_chat(tap.request_path(call.seq) or ""):
            return None
        if call.format is not route.wire_format or not call.thread_key:
            return None
        agent = chains.agent_for(call)
        if agent is not None:
            return agent
        if call.system_sha256 is None:
            return "simple"
        tools = route.tool_names(tap.request_body(call.seq))
        if tools and tools <= self.PROBE_TOOLS:
            return "simple"
        return None

    @classmethod
    def call_path(cls, route: ProviderRoute, path: str, body: object) -> int | None:
        """Which of the sheet's ``model_call_paths`` a request is (its index), or ``None``.

        In the sheet's order: a one-shot chat call or simple chain (no tools), the
        tool-call-ID probe (only the probe's tools), a role agent chain (a system prompt
        and other tools). A request with a provider-side tool, or a field that switches
        on a provider-side feature (:meth:`ProviderRoute.server_features`), is none of
        them.
        """
        if not route.is_chat(path) or not isinstance(body, dict):
            return None
        if route.server_features(body):
            return None
        tools = route.tool_names(body)
        if tools is None:
            return None
        if not tools:
            return 0
        if tools <= cls.PROBE_TOOLS:
            return 1
        return 2 if route.has_system(body) else None

    def teardown(self, run: AdapterRun, host: AgentHost) -> None:
        """Nothing to do: every worker went through cell-guard, which labels it with the
        run, so the cell's teardown removes it with its anonymous /work volume."""
