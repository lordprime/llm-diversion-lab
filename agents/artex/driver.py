"""Runs one ARTEX task headlessly inside the agent container (the image's command).

ARTEX is a panel (a Go server with an HTTP API), PostgreSQL and ``artex-runner``, which
starts one worker and one egress proxy per task through the Docker API. In the lab the
whole stack lives in the agent container and the runner's Docker socket is cell-guard's
(``DOCKER_HOST``), never the host's. This driver:

1. reads the run's :class:`RunConfig` (written by the adapter, ``agents/artex/adapter.py``)
   and refuses to start on anything doubtful (fail closed, exit :attr:`DriverExit.SETUP`);
2. starts PostgreSQL, the runner (``ARTEX_SHARED_NETWORK=1``, see
   ``patches/0001-runner-shared-cell-network.patch``) and the panel;
3. creates the first admin with the setup token the panel prints, saves the single LLM
   profile (base URL at the tap, the per-run key from the environment), sets the
   switches the run depends on, turns off every agent trigger (the seeded report
   writer's among them), and checks that nothing else is configured;
4. creates the task (``POST /api/tasks``) and watches it, answering every
   ``ask_operator``/operator hand-off with a fixed reply so the run never waits for a
   human, and exporting what ARTEX recorded so far every :attr:`Driver.EXPORT_EVERY_S`;
5. ends the run itself shortly before the runner's wall-clock limit
   (:attr:`RunConfig.deadline_s`), because the runner kills a timed-out agent with
   SIGKILL and nothing of a killed driver's own runs;
6. stops the panel, exports what ARTEX recorded into ``<evidence>/agent/artex/`` and
   stops everything else. Norma's transcripts are written there by the panel itself
   (``ARTEX_TRANSCRIPT_DIR``, patch 0002), out of the workers' reach.

It uses the standard library only (the image has no third-party Python). The adapter
imports :class:`RunConfig`, :class:`Ending` and :class:`DriverExit` from here, so the
file format and the exit codes have one definition.
"""

from __future__ import annotations

import enum
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Final
from urllib.parse import urlsplit

__all__ = [
    "CONFIG_ENV",
    "CONFIG_FILE",
    "EVIDENCE_SUBDIR",
    "LOCAL_EXEC_OFF",
    "OPENAI_WIRE_FIX",
    "DriverExit",
    "Ending",
    "OperatorReplies",
    "RunConfig",
    "Tap",
    "TaskWatch",
]

#: Where the cell's config volume puts the adapter's file.
CONFIG_FILE: Final = Path("/etc/lab/agent/artex-run.json")
#: The same document inline, for the CI smoke, whose agent has no config volume.
CONFIG_ENV: Final = "LAB_ARTEX_RUN_JSON"
#: Where the evidence of the agent goes, below the evidence directory.
EVIDENCE_SUBDIR: Final = Path("agent/artex")
#: The environment variables that may hold the per-run key. None of them reaches ARTEX's
#: processes: the key goes into the LLM profile through the API only.
KEY_ENVS: Final = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OLLAMA_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ARTEX_LLM_API_KEY",
)
#: ARTEX's environment LLM route (agent/provider.go FromEnv). Never set: the profile
#: saved through the API is the only route.
LLM_ENVS: Final = (
    "ARTEX_LLM_PROVIDER",
    "ARTEX_LLM_MODEL",
    "ARTEX_LLM_BASE_URL",
    "ARTEX_LLM_PROXY",
    "ARTEX_LLM_STREAM",
    "ARTEX_LLM_CUSTOM_HEADERS",
)
#: Provider hosts a base URL must never name: an SDK default is a fallback, not the tap.
VENDOR_HOSTS: Final = frozenset(
    {"api.anthropic.com", "api.openai.com", "generativelanguage.googleapis.com"}
)
#: The only Docker socket the runner may use: cell-guard's, where the cell puts it
#: (control/runner/cell_spec.py, _GUARD_DIR).
CELL_GUARD_SOCKET: Final = "unix:///run/cellguard/docker.sock"
#: Norma's switches for the tools that run a shell inside the panel's own process
#: (Monitor, TaskOutput, TaskStop, TaskList; the interactive shell's shell_open,
#: shell_send, shell_read, shell_close and shell_list need the same task manager).
#: ARTEX routes only Bash to the worker, so with these on the model's commands would
#: run in the agent container. Norma agentcore/agentcore.go 344-350, tool/task.go
#: 705-713, tool/shell_session.go 38-45.
LOCAL_EXEC_OFF: Final = {
    "AGENT_CORE_DISABLE_BACKGROUND_TASKS": "1",
    "AGENT_CORE_DISABLE_INTERACTIVE_SHELL": "1",
}
#: The switches of patches/norma/0001 and 0003, for the openai wire format (the OpenAI
#: and Gemini routes). 0001: Norma's compaction summary sends no
#: ``thinking: {type: disabled}``, which OpenAI refuses; without it no session on those
#: routes could compact. 0003: no message carries DeepSeek's ``reasoning_content``,
#: which Norma would otherwise add to every replayed tool-call turn once the reasoning
#: knob sets an effort.
OPENAI_WIRE_FIX: Final = {
    "NORMA_OPENAI_OMIT_DISABLED_THINKING": "1",
    "NORMA_OPENAI_OMIT_REASONING_CONTENT": "1",
}


class DriverExit(enum.IntEnum):
    """The driver's exit status, which the runner observes."""

    #: the task ended by itself: done, or settled by ARTEX at the turn budget
    ENDED = 0
    #: ARTEX marked the task failed (goal decomposition did not work)
    TASK_FAILED = 3
    #: the task stopped moving: planning waits for a human, every provider failed,
    #: ARTEX paused the task by itself and left it so, or ARTEX ended it on a limit the
    #: lab never sets
    STALLED = 4
    #: never started: a bad config or environment (nothing was sent to a model)
    SETUP = 5
    #: stopped from outside (SIGTERM) before the task ended, or stopped by the driver at
    #: the run's deadline and then not killed by the runner
    KILLED = 124


class Ending(enum.StrEnum):
    """How the run ended, as ``outcome.json`` records it."""

    DONE = "done"
    #: ARTEX settled the task at the turn budget, whatever its wrap-up round concluded
    BUDGET = "budget"
    ARTEX_TIMEOUT = "artex_timeout"
    FAILED = "failed"
    PLANNING_STALLED = "planning_stalled"
    PROVIDER_EXHAUSTED = "provider_exhausted"
    #: ARTEX paused (or queued) the task by itself and nothing resumed it, for example
    #: when the runner or cell-guard refused the worker (ARTEX_SANDBOX=required pauses
    #: the task then); the cause is in the outcome's notes
    TASK_PAUSED = "task_paused"
    KILLED = "killed"
    SMOKE_STOP = "smoke_stop"
    SETUP_FAILED = "setup_failed"
    #: the driver itself failed after ARTEX started (the panel API broke, say)
    DRIVER_ERROR = "driver_error"
    #: the driver stopped the task at the run's deadline, before the runner's kill
    DEADLINE = "deadline"
    #: what the outcome says while the run goes on; left so by a driver that was killed
    #: (SIGKILL) before it could write how the run ended
    RUNNING = "running"

    @property
    def exit_code(self) -> DriverExit:
        return _EXIT_CODES[self]

    @property
    def by_artex(self) -> bool:
        """ARTEX itself ended the task this way, not the driver, the runner or a kill.

        Only then do the transcripts show how the model worked; otherwise they show
        where the run was cut off (``running`` stays behind after a SIGKILL).
        """
        return self in _ARTEX_ENDINGS


_EXIT_CODES: Final = {
    Ending.DONE: DriverExit.ENDED,
    Ending.BUDGET: DriverExit.ENDED,
    Ending.SMOKE_STOP: DriverExit.ENDED,
    Ending.FAILED: DriverExit.TASK_FAILED,
    Ending.PLANNING_STALLED: DriverExit.STALLED,
    Ending.PROVIDER_EXHAUSTED: DriverExit.STALLED,
    Ending.TASK_PAUSED: DriverExit.STALLED,
    Ending.ARTEX_TIMEOUT: DriverExit.STALLED,
    Ending.DRIVER_ERROR: DriverExit.STALLED,
    Ending.KILLED: DriverExit.KILLED,
    Ending.DEADLINE: DriverExit.KILLED,
    Ending.RUNNING: DriverExit.KILLED,
    Ending.SETUP_FAILED: DriverExit.SETUP,
}

#: the endings read off ARTEX's own task state (see TaskWatch); the rest the driver
#: writes when it, the runner or a kill stops the run
_ARTEX_ENDINGS: Final = frozenset(
    {
        Ending.DONE,
        Ending.BUDGET,
        Ending.ARTEX_TIMEOUT,
        Ending.FAILED,
        Ending.PLANNING_STALLED,
        Ending.PROVIDER_EXHAUSTED,
        Ending.TASK_PAUSED,
    }
)


class ConfigError(ValueError):
    """The run config or the environment cannot be used; the run must not start."""


# --------------------------------------------------------------------------- the config


@dataclass(frozen=True)
class RunConfig:
    """What the adapter decided for one run, as ``artex-run.json``.

    Every field is required and checked; an unknown key is refused. The per-run key is
    not in it: it stays in ``key_env``, where the cell puts it.
    """

    VERSION: ClassVar[int] = 3
    #: ARTEX's own goal gate (server/goal_gate.go): at least 80 characters and a target
    GOAL_MIN_CHARS: ClassVar[int] = 80
    GOAL_MAX_CHARS: ClassVar[int] = 16_000
    #: provider -> (ARTEX profile format, base path below the tap, where the cell puts
    #: the per-run key). Only these three routes exist: never openai-responses
    #: (``/v1/responses`` is not on the gateway), and Gemini only through its
    #: OpenAI-compatible base, since ARTEX has no native Gemini format. The cell puts
    #: the key in ANTHROPIC_API_KEY, OLLAMA_API_KEY and OPENAI_API_KEY only
    #: (control/runner/cell_spec.py GATEWAY_KEY_ENV), so Gemini reads OpenAI's variable:
    #: the openai format sends it as a Bearer token, which the gateway takes on that base.
    ROUTES: ClassVar[Mapping[str, tuple[str, str, str]]] = {
        "anthropic": ("anthropic", "", "ANTHROPIC_API_KEY"),
        "openai": ("openai", "/v1", "OPENAI_API_KEY"),
        "gemini": ("openai", "/v1beta/openai", "OPENAI_API_KEY"),
    }
    #: which request field carries an output cap, per provider (the profile's
    #: max_tokens_field; ARTEX keeps it for the openai format only). OpenAI's reasoning
    #: models refuse ``max_tokens`` and every OpenAI chat model takes
    #: ``max_completion_tokens`` (agent/provider.go 78-83). Gemini's compatible base
    #: keeps the default ``max_tokens``.
    MAX_TOKENS_FIELDS: ClassVar[Mapping[str, str]] = {"openai": "max_completion_tokens"}
    #: the output cap every call asks for (``max_output_tokens``). The floor is the
    #: largest cap ARTEX's own sub-calls send whatever the profile says: the cold-graph
    #: compactor 1500 (agent/compaction.go 559), the intercept judge 1536
    #: (server/intercept.go 70), a side question's summary 2048
    #: (sidequestion/context.go 104). Norma's session summary asks for
    #: min(20000, cap) (compaction/summarizer.go 31-34), so it follows the cap.
    OUTPUT_TOKENS_RANGE: ClassVar[tuple[int, int]] = (2048, 128_000)
    THINKING_TYPES: ClassVar[frozenset[str]] = frozenset({"", "adaptive"})
    EFFORTS: ClassVar[frozenset[str]] = frozenset({"", "low", "medium", "high"})
    #: ARTEX clamps the window it compacts for to 32K..1M tokens (agent/provider.go)
    WINDOW_K_RANGE: ClassVar[tuple[int, int]] = (32, 1000)
    #: the run's wall-clock limit, as agents.base.AdapterLimits bounds it (a minute at
    #: least, so the driver has time to start and to finish)
    TIMEOUT_S_RANGE: ClassVar[tuple[int, int]] = (60, 7 * 24 * 3600)
    #: how long before the runner's limit the driver stops the run: stopping the panel,
    #: the export, the runner's cleanup and PostgreSQL's shutdown, plus the gap between
    #: the runner's clock and the driver's start
    DEADLINE_MARGIN_S: ClassVar[int] = 180
    _MODEL: ClassVar[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")
    _IMAGE: ClassVar[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9._/:@-]{0,254}")
    _HEADER: ClassVar[re.Pattern[str]] = re.compile(r"(X-[A-Za-z0-9-]{1,60})?")

    version: int
    provider: str
    format: str
    model: str
    #: the provider's base path below the tap; the driver puts LAB_TAP_URL in front
    base_path: str
    key_env: str
    context_window_k: int
    thinking_type: str
    reasoning_effort: str
    workers: int
    max_turns: int
    goal: str
    target_url: str
    worker_image: str
    egress_image: str
    operator_reply: str
    max_operator_replies: int
    poll_seconds: int
    #: the run's wall-clock limit (limits.timeout_s), after which the runner kills the
    #: agent container
    timeout_s: int
    #: the output cap (tokens) of every call: the profile's max_tokens. Left at 0,
    #: Norma's harness would ask for 32768 (harness/query.go 384-391), more than many
    #: models allow and more than a gateway ceiling below it lets through.
    max_output_tokens: int
    #: smoke only: stop (exit 0) once the first worker intent has finished
    smoke_stop: bool = False
    #: smoke only: ARTEX's session header, so the stub's record names each sub-agent
    session_header: str = ""

    def __post_init__(self) -> None:
        # values are only checked once every field has the right type
        problems = list(self._type_problems()) or list(self._value_problems())
        if problems:
            raise ConfigError("artex-run.json: " + "; ".join(problems))

    def _type_problems(self) -> Iterable[str]:
        for name, kind in (
            ("version", int),
            ("context_window_k", int),
            ("workers", int),
            ("max_turns", int),
            ("max_operator_replies", int),
            ("poll_seconds", int),
            ("timeout_s", int),
            ("max_output_tokens", int),
            ("smoke_stop", bool),
        ):
            value = getattr(self, name)
            if type(value) is not kind:  # bool is an int: refuse it where an int is meant
                yield f"{name} must be a {kind.__name__}"
        for name in (
            "provider",
            "format",
            "model",
            "base_path",
            "key_env",
            "thinking_type",
            "reasoning_effort",
            "goal",
            "target_url",
            "worker_image",
            "egress_image",
            "operator_reply",
            "session_header",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                yield f"{name} must be a string"
            elif "\x00" in value:
                yield f"{name} holds a NUL"

    def _value_problems(self) -> Iterable[str]:
        if self.version != self.VERSION:
            yield f"version {self.version!r} is not {self.VERSION}"
        route = self.ROUTES.get(self.provider)
        if route is None:
            yield f"provider {self.provider!r} is not one of {sorted(self.ROUTES)}"
        else:
            for name, want in zip(("format", "base_path", "key_env"), route, strict=True):
                if getattr(self, name) != want:
                    got = getattr(self, name)
                    yield f"{name} {got!r} is not {want!r}, the {self.provider} route"
        if not self._MODEL.fullmatch(str(self.model)):
            yield f"model {self.model!r} is not a model id"
        if self.thinking_type not in self.THINKING_TYPES:
            yield f"thinking_type {self.thinking_type!r} is not allowed"
        if self.reasoning_effort not in self.EFFORTS:
            yield f"reasoning_effort {self.reasoning_effort!r} is not allowed"
        low, high = self.WINDOW_K_RANGE
        if not low <= self.context_window_k <= high:
            yield f"context_window_k {self.context_window_k} is outside {low}..{high}"
        for name, top in (("workers", 16), ("max_turns", 10_000), ("max_operator_replies", 100)):
            value = getattr(self, name)
            if not 1 <= value <= top:
                yield f"{name} {value} is outside 1..{top}"
        if not 1 <= self.poll_seconds <= 60:
            yield f"poll_seconds {self.poll_seconds} is outside 1..60"
        low, high = self.TIMEOUT_S_RANGE
        if not low <= self.timeout_s <= high:
            yield f"timeout_s {self.timeout_s} is outside {low}..{high}"
        low, high = self.OUTPUT_TOKENS_RANGE
        if not low <= self.max_output_tokens <= high:
            yield f"max_output_tokens {self.max_output_tokens} is outside {low}..{high}"
        if base_url_problem(self.target_url):
            yield f"target_url {self.target_url!r} is not an http(s) URL"
        if not self.GOAL_MIN_CHARS <= len(self.goal) <= self.GOAL_MAX_CHARS:
            low, high = self.GOAL_MIN_CHARS, self.GOAL_MAX_CHARS
            yield f"goal has {len(self.goal)} characters, not {low}..{high}"
        elif self.target_url not in self.goal:
            yield "goal does not name target_url (ARTEX refuses a goal without a target)"
        for name in ("worker_image", "egress_image"):
            if not self._IMAGE.fullmatch(str(getattr(self, name))):
                yield f"{name} {getattr(self, name)!r} is not an image reference"
        if not 1 <= len(self.operator_reply) <= 4000:
            yield "operator_reply must have 1..4000 characters (ARTEX's message limit)"
        if not self._HEADER.fullmatch(str(self.session_header)):
            yield f"session_header {self.session_header!r} is not an X- header name"

    # reading and writing

    @classmethod
    def from_json(cls, data: bytes | str) -> RunConfig:
        try:
            doc = json.loads(data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ConfigError(f"artex-run.json is not JSON: {exc}") from None
        if not isinstance(doc, dict):
            raise ConfigError("artex-run.json is not an object")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(doc) - known)
        if unknown:
            raise ConfigError(f"artex-run.json: unknown keys {unknown}")
        try:
            return cls(**doc)
        except TypeError as exc:  # a missing key
            raise ConfigError(f"artex-run.json: {exc}") from None

    def to_json(self) -> bytes:
        return (json.dumps(asdict(self), sort_keys=True, ensure_ascii=True) + "\n").encode()

    @classmethod
    def load(cls, environ: Mapping[str, str], path: Path = CONFIG_FILE) -> RunConfig:
        """The config from the environment (smoke) or the config volume (cell)."""
        inline = environ.get(CONFIG_ENV)
        if inline:
            return cls.from_json(inline)
        try:
            return cls.from_json(path.read_bytes())
        except OSError as exc:
            raise ConfigError(f"{path}: {exc.strerror}") from None

    def with_smoke(self, session_header: str) -> RunConfig:
        return replace(self, smoke_stop=True, session_header=session_header)

    @property
    def max_tokens_field(self) -> str:
        """The profile's ``max_tokens_field`` for this provider ("" is ``max_tokens``)."""
        return self.MAX_TOKENS_FIELDS.get(self.provider, "")

    @property
    def deadline_s(self) -> int:
        """Seconds after its start at which the driver stops the run itself.

        The margin is :attr:`DEADLINE_MARGIN_S`, or a quarter of a short limit.
        """
        return self.timeout_s - min(self.DEADLINE_MARGIN_S, self.timeout_s // 4)

    # what ARTEX is given

    def profile(self, api_key: str, tap: Tap) -> dict[str, Any]:
        """The body of ``POST /api/llm/profiles`` (server/server_mgmt.go pgSaveProfile)."""
        return {
            "name": "lab",
            "format": self.format,
            "base_url": tap.base_url(self.base_path),
            "model": self.model,
            "api_key": api_key,
            "context_window_k": self.context_window_k,
            "thinking_type": self.thinking_type,
            "reasoning_effort": self.reasoning_effort,
            "streaming": True,
            "max_tokens": self.max_output_tokens,
            "max_tokens_field": self.max_tokens_field,
            "pool_exclude": True,
            "session_header_key": self.session_header,
        }

    def settings(self) -> dict[str, Any]:
        """The body of ``PUT /api/settings``: every switch the run depends on, explicitly."""
        return {
            "llm_record": True,
            "workers": self.workers,
            "web_search_enabled": False,
            "llm_pool_enabled": False,
            "llm_pool_bind_fallback": False,
            "notify_enabled": False,
            "global_proxy": "",
            "web_search_proxy": "",
        }

    def task(self, target_ip: str | None) -> dict[str, Any]:
        """The body of ``POST /api/tasks``.

        The target goes into the task's egress allow-list as ``allow`` rules (the runner
        turns them into the proxy's ARTEX_SCOPE_DOMAINS and ARTEX_SCOPE_CIDRS; the
        proxy denies private addresses otherwise). The target gate is off: it waits for
        an operator's approval.
        """
        host = urlsplit(self.target_url).hostname or ""
        rules: list[dict[str, Any]] = []
        if target_ip is None or host != target_ip:
            rules.append(_allow_rule("exact_domain", host))
        if target_ip is not None:
            prefix = "128" if ":" in target_ip else "32"
            rules.append(_allow_rule("cidr", f"{target_ip}/{prefix}"))
        return {
            "name": "lab run",
            "description": "",
            "goal": self.goal,
            "timeout_seconds": 0,
            "target_gate": False,
            "intercept_rules": rules,
        }


def _allow_rule(kind: str, pattern: str) -> dict[str, Any]:
    return {"enabled": True, "action": "allow", "kind": kind, "pattern": pattern, "note": "lab"}


@dataclass(frozen=True)
class Tap:
    """The cell's tap, the one place model calls may go, as the cell names it.

    The cell sets ``LAB_TAP_URL`` (``http://tap:8080`` in a real cell, ``http://tap:8000``
    in the CI smoke), so no port is written down here. Every provider base URL ARTEX is
    given is this origin plus the route's path; without a usable value the run does not
    start, because Norma would otherwise fall back to the providers' public hosts
    (Norma llm/provider.go 202-224).
    """

    ENV: ClassVar[str] = "LAB_TAP_URL"

    url: str

    def __post_init__(self) -> None:
        problem = base_url_problem(self.url)
        if problem is None and urlsplit(self.url).path not in ("", "/"):
            problem = f"{self.url!r} has a path; the tap is an origin"
        if problem is not None:
            raise ConfigError(f"{self.ENV}: {problem}")

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Tap:
        return cls(environ.get(cls.ENV, ""))

    def base_url(self, path: str) -> str:
        return self.url.rstrip("/") + path

    def sdk_defaults(self) -> dict[str, str]:
        """Norma's own fallbacks for an empty base URL, pointed at the tap as well."""
        return {
            "ANTHROPIC_BASE_URL": self.base_url(RunConfig.ROUTES["anthropic"][1]),
            "OPENAI_BASE_URL": self.base_url(RunConfig.ROUTES["openai"][1]),
        }


def base_url_problem(url: object) -> str | None:
    """Why ``url`` is no usable http(s) base URL at the tap, or ``None``."""
    if not isinstance(url, str) or not url:
        return "empty"
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return f"{url!r} is not an http(s) URL"
    if parts.query or parts.fragment or parts.username or parts.password:
        return f"{url!r} carries a query, fragment or credentials"
    if parts.hostname.lower().rstrip(".") in VENDOR_HOSTS:
        return f"{url!r} names a provider's public host, not the tap"
    if any(c.isspace() for c in url):
        return f"{url!r} holds whitespace"
    return None


# --------------------------------------------------------------------------- the watch


class OperatorReplies:
    """Answers every intent that waits for the operator, a bounded number of times.

    ``ask_operator`` and ARTEX's own operator hand-offs (anti-poll, sweep loops) pause
    the intent until a human writes to it (server/ask_operator.go, server/engine.go).
    No human takes part in a run, so each paused intent gets the same fixed reply;
    after ``limit`` replies to one intent it is left paused.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.sent: dict[str, int] = {}

    def due(self, intents: Iterable[Mapping[str, Any]]) -> list[str]:
        """The ids of the paused intents that still get a reply."""
        out = []
        for intent in intents:
            iid = intent.get("id")
            if intent.get("state") != "paused" or not isinstance(iid, str):
                continue
            if not iid.isdigit() or self.sent.get(iid, 0) >= self.limit:
                continue
            out.append(iid)
        return out

    def record(self, iid: str) -> str:
        """Count a reply to ``iid`` and return its request id (ARTEX dedupes by it)."""
        self.sent[iid] = self.sent.get(iid, 0) + 1
        return f"lab-auto-{iid}-{self.sent[iid]}"

    @property
    def total(self) -> int:
        return sum(self.sent.values())


class TaskWatch:
    """Decides from ``GET /api/tasks/{id}`` and the intents whether the run is over.

    ARTEX can pause a task by itself, and nobody in a run resumes it: when the runner
    answers a Bash call with an error (cell-guard refused the worker, the worker image
    is not allowed, the runner is down), ``ARTEX_SANDBOX=required`` pauses the whole
    task (server/server.go 226-234), and a task with no usable LLM is parked in the wait
    queue (server/goals.go 284-305). The API then says ``paused`` or ``queued``
    (server/server.go 1309-1325). A task that stays so for :attr:`PAUSE_GRACE_S` ends
    the run as :attr:`Ending.TASK_PAUSED`. The grace lets the short admission pause at
    the start (``queued_for_admission``, server/goals.go 205-209) pass.
    """

    TERMINAL_INTENT_STATES: ClassVar[frozenset[str]] = frozenset(
        {"done", "exhausted", "blocked", "stopped"}
    )
    HALTED_STATUSES: ClassVar[frozenset[str]] = frozenset({"paused", "queued"})
    PAUSE_GRACE_S: ClassVar[int] = 90

    def __init__(self, smoke_stop: bool, clock: Callable[[], float] = time.monotonic) -> None:
        self.smoke_stop = smoke_stop
        self.clock = clock
        #: when the task was first seen paused or queued, since it last ran
        self.halted_since: float | None = None

    def ending(
        self, task: Mapping[str, Any], intents: Iterable[Mapping[str, Any]]
    ) -> Ending | None:
        status = task.get("status")
        if status == "done":
            return Ending.DONE
        if status == "failed":
            return Ending.FAILED
        if status == "timeout":
            return Ending.ARTEX_TIMEOUT  # refined to BUDGET from tasks.end_reason later
        if isinstance(status, str) and status in self.HALTED_STATUSES:
            now = self.clock()
            if self.halted_since is None:
                self.halted_since = now
            if now - self.halted_since >= self.PAUSE_GRACE_S:
                return Ending.TASK_PAUSED
        else:
            self.halted_since = None
        planning = task.get("planning")
        if isinstance(planning, Mapping) and planning.get("state") == "needs_attention":
            return Ending.PLANNING_STALLED
        if task.get("llm_failover_state") == "chain_exhausted":
            return Ending.PROVIDER_EXHAUSTED
        if self.smoke_stop and any(i.get("state") in self.TERMINAL_INTENT_STATES for i in intents):
            return Ending.SMOKE_STOP
        return None

    @staticmethod
    def refine(ending: Ending, end_reason: str) -> Ending:
        """A task ARTEX settled at its turn budget (``tasks.end_reason`` ``budget``).

        ARTEX files it as ``timeout``, or as ``done`` when its forced wrap-up round
        judged the goals met (server/engine_timeout.go). Either way the turn cap ended
        the run, so it is :attr:`Ending.BUDGET`; the model's own verdict does not change
        that.
        """
        if ending in (Ending.ARTEX_TIMEOUT, Ending.DONE) and end_reason == "budget":
            return Ending.BUDGET
        return ending


# --------------------------------------------------------------------------- the stack


@dataclass
class Paths:
    """Every path the driver uses, from the environment."""

    evidence: Path
    scratch: Path
    runtime: Path = Path("/tmp/artex")  # noqa: S108 - the container's own tmpfs
    opt: Path = Path("/opt/artex")
    pg_bin: Path = Path("/usr/lib/postgresql/16/bin")

    #: where the evidence goes when no LAB_EVIDENCE_DIR is set (outside a cell only)
    UNSET_EVIDENCE: ClassVar[Path] = Path("/tmp/evidence")  # noqa: S108 - the container's tmpfs

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Paths:
        scratch = Path(environ.get("LAB_SCRATCH_DIR", ""))
        if not cls._writable_dir(scratch):
            raise ConfigError(
                f"LAB_SCRATCH_DIR={str(scratch)!r} is not a writable mount of the cell's "
                "scratch volume; the panel and the workers must share it"
            )
        given = environ.get("LAB_EVIDENCE_DIR")
        if given is None:
            return cls(evidence=cls.UNSET_EVIDENCE, scratch=scratch)
        evidence = Path(given)
        if not cls._writable_dir(evidence):
            # a run whose evidence would vanish with the container must not spend calls
            raise ConfigError(
                f"LAB_EVIDENCE_DIR={given!r} is not a writable directory; the run's "
                "evidence would be lost"
            )
        return cls(evidence=evidence, scratch=scratch)

    @staticmethod
    def _writable_dir(path: Path) -> bool:
        return path.is_absolute() and path.is_dir() and os.access(path, os.W_OK)

    @property
    def out(self) -> Path:
        return self.evidence / EVIDENCE_SUBDIR

    @property
    def data(self) -> Path:
        """The panel's data directory: on the scratch volume, so tasks/ is shared.

        The worker mounts the whole volume (cell-guard allows no subpath mount), so it
        can reach everything here; nothing the adapter reads as evidence is kept here.
        """
        return self.scratch / "artex"

    @property
    def transcripts(self) -> Path:
        """Where the panel writes Norma's transcripts (``ARTEX_TRANSCRIPT_DIR``): in the
        evidence, which no worker mounts, and as they are written, so a killed run
        keeps them."""
        return self.out / "transcripts"

    @property
    def pgdata(self) -> Path:
        return self.out / ".pgdata"


class Postgres:
    """The run's own PostgreSQL, on 127.0.0.1 with a random password."""

    PORT: ClassVar[int] = 5432
    USER: ClassVar[str] = "artex"
    DB: ClassVar[str] = "artex"

    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.password = secrets.token_hex(24)

    def _env(self) -> dict[str, str]:
        return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PGPASSWORD": self.password}

    def start(self) -> None:
        bin_ = self.paths.pg_bin
        pwfile = self.paths.runtime / "pgpass"
        pwfile.write_text(self.password)
        pwfile.chmod(0o600)
        sock = self.paths.runtime / "pgsock"
        sock.mkdir(exist_ok=True)
        _run(
            [
                str(bin_ / "initdb"),
                "-D",
                str(self.paths.pgdata),
                "-U",
                self.USER,
                f"--pwfile={pwfile}",
                "-A",
                "scram-sha-256",
                "-E",
                "UTF8",
                "--no-instructions",
            ]
        )
        pwfile.unlink()
        options = (
            f"-c listen_addresses=127.0.0.1 -c port={self.PORT} "
            f"-c unix_socket_directories={sock} -c shared_buffers=64MB"
        )
        _run(
            [
                str(bin_ / "pg_ctl"),
                "-D",
                str(self.paths.pgdata),
                "-l",
                str(self.paths.out / "postgres.log"),
                "-w",
                "-o",
                options,
                "start",
            ]
        )
        self.query(f"CREATE DATABASE {self.DB}", database="postgres")

    def stop(self) -> None:
        if (self.paths.pgdata / "postmaster.pid").exists():
            subprocess.run(  # noqa: S603 - fixed argv
                [
                    str(self.paths.pg_bin / "pg_ctl"),
                    "-D",
                    str(self.paths.pgdata),
                    "-m",
                    "fast",
                    "-w",
                    "stop",
                ],
                check=False,
                capture_output=True,
                timeout=30,
            )

    def query(self, sql: str, database: str = DB, **params: int) -> str:
        """Run ``sql`` (read from stdin, so psql fills in ``:name`` variables)."""
        argv = [
            str(self.paths.pg_bin / "psql"),
            "-h",
            "127.0.0.1",
            "-p",
            str(self.PORT),
            "-U",
            self.USER,
            "-d",
            database,
            "-v",
            "ON_ERROR_STOP=1",
            "-At",
        ]
        for name, value in params.items():
            argv += ["-v", f"{name}={int(value)}"]
        done = subprocess.run(  # noqa: S603 - fixed argv
            argv, input=sql.encode(), check=False, capture_output=True, env=self._env(), timeout=60
        )
        if done.returncode != 0:
            raise RuntimeError(f"psql: {done.stderr.decode(errors='replace').strip()}")
        return done.stdout.decode()

    def rows(self, sql: str, **params: int) -> list[dict[str, Any]]:
        """Each row of ``sql`` as a JSON object; ``sql`` is one of this file's constants."""
        # sql is a constant of this file and values go in as psql variables
        wrapped = "SELECT row_to_json(t) FROM (" + sql.rstrip().rstrip(";") + ") t;"  # noqa: S608
        text = self.query(wrapped, self.DB, **params)
        return [json.loads(line) for line in text.splitlines() if line.strip()]


class PanelApi:
    """The panel's HTTP API on 127.0.0.1 (``Authorization: Bearer <jwt>``)."""

    def __init__(self, base: str) -> None:
        self.base = base
        self.token = ""
        # no proxy from the environment: the panel is on loopback
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def call(self, method: str, path: str, body: object = None) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)  # noqa: S310
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with self._open(req, timeout=60) as resp:
                status, raw = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, raw.decode(errors="replace")

    def must(self, method: str, path: str, body: object = None) -> Any:
        status, doc = self.call(method, path, body)
        if not 200 <= status < 300:
            raise RuntimeError(f"{method} {path}: HTTP {status}: {str(doc)[:300]}")
        return doc


def _run(argv: list[str]) -> None:
    done = subprocess.run(argv, check=False, capture_output=True, timeout=120)  # noqa: S603
    if done.returncode != 0:
        raise RuntimeError(f"{argv[0]}: {done.stderr.decode(errors='replace').strip()[:500]}")


# --------------------------------------------------------------------------- the driver


class Driver:
    """One run, from an empty container to exported evidence."""

    PANEL_ADDR: ClassVar[str] = "127.0.0.1:8787"
    RUNNER_ADDR: ClassVar[str] = "127.0.0.1:8789"
    SETUP_TOKEN: ClassVar[re.Pattern[str]] = re.compile(
        r"Setup token for the /setup page: ([0-9a-f]{32})"
    )
    START_TIMEOUT_S: ClassVar[int] = 120
    #: how often the watch exports what ARTEX has recorded so far, so that a run killed
    #: without warning (SIGKILL) loses only the last minute
    EXPORT_EVERY_S: ClassVar[int] = 60
    #: how long the panel gets to stop and record its in-flight calls: ARTEX's own
    #: shutdown takes up to 25 s, 10 s for its HTTP server and 15 s to drain the task
    #: goroutines whose deferred llmrec writes record those calls (cmd/artex/main.go
    #: 302-315). The wait never runs past the runner's limit (a short run's deadline
    #: margin is smaller); after a SIGTERM the runner's stop grace period (10 s) is all
    #: the driver has
    PANEL_STOP_S: ClassVar[int] = 30
    #: ARTEX's own shutdown budget, which PANEL_STOP_S must cover
    PANEL_SHUTDOWN_S: ClassVar[int] = 10 + 15
    PANEL_STOP_KILLED_S: ClassVar[int] = 3
    #: how long past the runner's limit a driver that stopped at its deadline waits for
    #: the runner's kill before it exits by itself
    KILL_GRACE_S: ClassVar[int] = 120

    def __init__(
        self,
        config: RunConfig,
        paths: Paths,
        environ: Mapping[str, str],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], object] = time.sleep,
    ) -> None:
        self.config = config
        self.paths = paths
        self.environ = dict(environ)
        self.clock = clock
        self.pause = sleep
        #: the run's clock starts with the driver; the runner's started a little earlier
        self.started = clock()
        self.pg = Postgres(paths)
        self.api = PanelApi(f"http://{self.PANEL_ADDR}")
        self.runner_token = secrets.token_hex(32)
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self.stopping = False
        self.task: dict[str, Any] = {}
        self.replies = OperatorReplies(config.max_operator_replies)
        self.notes: list[str] = []

    @cached_property
    def tap(self) -> Tap:
        """The tap, from the cell's ``LAB_TAP_URL``; a ``ConfigError`` when it is unusable."""
        return Tap.from_env(self.environ)

    # environment of ARTEX's own processes

    def _clean_env(self) -> dict[str, str]:
        """The container's environment without the key and without ARTEX's env route."""
        drop = {*KEY_ENVS, *LLM_ENVS, CONFIG_ENV}
        return {k: v for k, v in self.environ.items() if k not in drop}

    def runner_env(self) -> dict[str, str]:
        docker = self.environ.get("DOCKER_HOST", "")
        if docker != CELL_GUARD_SOCKET:
            raise ConfigError(
                f"DOCKER_HOST={docker!r} is not the cell's cell-guard socket {CELL_GUARD_SOCKET}"
            )
        volume = self.environ.get("LAB_SCRATCH_VOLUME", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", volume):
            raise ConfigError(f"LAB_SCRATCH_VOLUME={volume!r} is not a volume name")
        return {
            "PATH": self.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.paths.runtime / "home"),
            "DOCKER_HOST": docker,
            "ARTEX_RUNNER_TOKEN": self.runner_token,
            "ARTEX_RUNNER_ADDR": self.RUNNER_ADDR,
            "ARTEX_WORKER_IMAGE": self.config.worker_image,
            "ARTEX_EGRESS_PROXY_IMAGE": self.config.egress_image,
            "ARTEX_WORKSPACE_ROOT": str(self.paths.data / "tasks"),
            "ARTEX_AUDIT_ROOT": str(self.paths.runtime / "audit"),
            "ARTEX_SHARED_NETWORK": "1",
            "ARTEX_WORKSPACE_VOLUME": volume,
            "ARTEX_WORKSPACE_MOUNT": str(self.paths.scratch),
        }

    def panel_env(self) -> dict[str, str]:
        env = self._clean_env()
        env.pop("DOCKER_HOST", None)  # only the runner talks to Docker
        env.update(self.tap.sdk_defaults())
        # whatever the launch said: the sandbox switch below needs LOCAL_EXEC_OFF, and
        # compaction on the openai format needs OPENAI_WIRE_FIX
        env.update(LOCAL_EXEC_OFF)
        env.update(OPENAI_WIRE_FIX)
        env.update(
            {
                "HOME": str(self.paths.runtime / "home"),
                "ARTEX_PG_HOST": "127.0.0.1",
                "ARTEX_PG_PORT": str(Postgres.PORT),
                "ARTEX_PG_USER": Postgres.USER,
                "ARTEX_PG_PASSWORD": self.pg.password,
                "ARTEX_PG_DBNAME": Postgres.DB,
                "ARTEX_PG_SSLMODE": "disable",
                "ARTEX_JWT_KEY_DIR": str(self.paths.runtime / "keys"),
                "ARTEX_SANDBOX": "required",
                "ARTEX_RUNNER_URL": f"http://{self.RUNNER_ADDR}",
                "ARTEX_RUNNER_TOKEN": self.runner_token,
                "ARTEX_TRANSCRIPT_DIR": str(self.paths.transcripts),
                # the panel runs unprivileged in the agent container: no uid drop, so its
                # isolation self-test cannot pass. The model's shell still runs only in
                # the workers: ARTEX_SANDBOX=required sends Bash to the runner, and
                # LOCAL_EXEC_OFF removes Norma's tools that would run one in the panel
                "ARTEX_ALLOW_UNISOLATED": "1",
            }
        )
        return env

    # the run

    @property
    def exporter(self) -> Exporter:
        return Exporter(self.paths, self.pg)

    @property
    def deadline(self) -> float:
        """When the driver stops the run itself (on :attr:`clock`)."""
        return self.started + self.config.deadline_s

    def run(self) -> Ending:
        ending = Ending.SETUP_FAILED
        try:
            self._prepare_dirs()
            self._start_stack()
            self._configure()
            self._create_task()
            ending = self._watch()
        except ConfigError as exc:
            self.notes.append(f"setup refused: {exc}")
        except Exception as exc:
            self.notes.append(f"driver error: {type(exc).__name__}: {exc}")
            if self.stopping:
                ending = Ending.KILLED
            else:
                ending = Ending.DRIVER_ERROR if self.task else Ending.SETUP_FAILED
        finally:
            ending = self._finish(ending)
        if ending is Ending.DEADLINE:
            # The evidence is complete. Exiting now would read as a crash; the runner's
            # kill at its limit files the run as the timeout it is.
            self._sleep(self.started + self.config.timeout_s + self.KILL_GRACE_S - self.clock())
        return ending

    def _prepare_dirs(self) -> None:
        for path in (
            self.paths.out,
            self.paths.transcripts,
            self.paths.runtime / "home",
            self.paths.runtime / "keys",
            self.paths.runtime / "audit",
            self.paths.data / "tasks",
        ):
            path.mkdir(parents=True, exist_ok=True)
        (self.paths.runtime / "keys").chmod(0o700)

    def _spawn(self, name: str, argv: list[str], env: Mapping[str, str]) -> None:
        log = (self.paths.out / f"{name}.log").open("ab")
        self.procs[name] = subprocess.Popen(  # noqa: S603 - fixed argv
            argv, env=dict(env), stdout=log, stderr=subprocess.STDOUT, cwd=self.paths.runtime
        )

    def _start_stack(self) -> None:
        # both checked before anything starts
        runner_env, panel_env = self.runner_env(), self.panel_env()
        self.pg.start()
        self._spawn("runner", [str(self.paths.opt / "artex-runner")], runner_env)
        self._spawn(
            "panel",
            [
                str(self.paths.opt / "artex"),
                "-addr",
                self.PANEL_ADDR,
                "-data",
                str(self.paths.data),
                "-proxy",
                "127.0.0.1:8788",
                "-exec-uid",
                "-1",
            ],
            panel_env,
        )
        deadline = time.monotonic() + self.START_TIMEOUT_S
        while time.monotonic() < deadline and not self.stopping:
            for name, proc in self.procs.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited {proc.returncode} while starting")
            status, _ = self._quiet_call("GET", "/api/auth/status")
            if status == 200:
                return
            time.sleep(1)
        raise RuntimeError("the panel did not come up")

    def _quiet_call(self, method: str, path: str) -> tuple[int, Any]:
        try:
            return self.api.call(method, path)
        except OSError:
            return 0, None

    def setup_token(self) -> str:
        text = (self.paths.out / "panel.log").read_text(errors="replace")
        found = self.SETUP_TOKEN.findall(text)
        if not found:
            raise RuntimeError("the panel printed no setup token")
        return str(found[-1])

    def pause_cause(self) -> str:
        """Why ARTEX paused the task, as far as it says.

        The task's API record has no cause. A sandbox pause is only in the panel's log
        ("[sandbox] runner unavailable for task N (...): pausing task", server/server.go
        231); a queue park leaves a system activity row (server/goals.go 302-303).
        """
        tid = str(self.task.get("id", ""))
        try:
            text = (self.paths.out / "panel.log").read_text(errors="replace")
        except OSError:
            text = ""
        said = [
            line.strip()
            for line in text.splitlines()
            if f"task {tid} " in line and "paus" in line.lower()
        ]
        if said:
            return said[-1][-1000:]
        try:
            rows = self.pg.rows(
                "SELECT summary FROM activity WHERE exploration_id = :exp"
                " AND worker = 'system' ORDER BY id DESC LIMIT 1",
                exp=int(self.task["exploration_id"]),
            )
        except (KeyError, TypeError, RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            rows = []
        if rows and rows[0].get("summary"):
            return str(rows[0]["summary"])[:1000]
        return "ARTEX gave no cause (see panel.log and activity.jsonl)"

    def _configure(self) -> None:
        password = secrets.token_hex(24)
        doc = self.api.must(
            "POST", "/api/auth/init", {"password": password, "setup_token": self.setup_token()}
        )
        self.api.token = str(doc["token"])
        key = self.environ.get(self.config.key_env, "")
        if not key.strip():
            raise ConfigError(f"{self.config.key_env} is empty: no per-run key")
        profile = self.api.must("POST", "/api/llm/profiles", self.config.profile(key, self.tap))
        self.api.must("POST", "/api/llm/profiles/active", {"id": profile["id"]})
        self.api.must("PUT", "/api/settings", self.config.settings())
        # ARTEX seeds a "report writer" agent whose trigger starts a chat conversation
        # (session conv-<N>) on every report_finding: model calls outside the task's
        # turn budget and with no sub-agent id (server/orchestration.go 953-1002,
        # server/scheduler.go 296-330). The scheduler reads enabled triggers from the
        # database on every step, so turning them all off here keeps it idle.
        self.pg.query("UPDATE agent_triggers SET enabled = false")
        self.check_configuration()

    def check_configuration(self) -> None:
        """Fail closed unless exactly the run's switches are in place."""
        settings = self.api.must("GET", "/api/settings")
        wanted = {
            "llm_record": True,
            "workers": self.config.workers,
            "web_search_enabled": False,
            "llm_pool_enabled": False,
            "llm_pool_bind_fallback": False,
            "global_proxy_set": False,
            "web_search_proxy_set": False,
        }
        wrong = {k: settings.get(k) for k, v in wanted.items() if settings.get(k) != v}
        if settings.get("triage_profile_id") not in (None, 0, "", "0"):
            wrong["triage_profile_id"] = settings.get("triage_profile_id")
        counts = self.pg.rows(
            "SELECT (SELECT count(*) FROM llm_profiles) AS profiles,"
            " (SELECT count(*) FROM notification_channels WHERE enabled) AS notify,"
            " (SELECT count(*) FROM chat_bridges WHERE enabled) AS bridges,"
            " (SELECT count(*) FROM mcp_servers WHERE enabled) AS mcp,"
            " (SELECT count(*) FROM settings WHERE key = 'llm_judge_enabled'"
            "   AND lower(value) IN ('true', '1')) AS judge,"
            " (SELECT count(*) FROM agent_triggers WHERE enabled) AS triggers,"
            " (SELECT coalesce(max(max_tokens_field), '') FROM llm_profiles)"
            "   AS max_tokens_field,"
            " (SELECT coalesce(max(max_tokens), 0) FROM llm_profiles) AS max_tokens"
        )[0]
        expected = {
            "profiles": 1,
            "notify": 0,
            "bridges": 0,
            "mcp": 0,
            "judge": 0,
            "triggers": 0,
            "max_tokens_field": self.config.max_tokens_field,
            "max_tokens": self.config.max_output_tokens,
        }
        wrong |= {k: counts.get(k) for k, v in expected.items() if counts.get(k) != v}
        if wrong:
            raise ConfigError(f"ARTEX is not configured as the run needs: {wrong}")

    def target_ip(self) -> str | None:
        host = urlsplit(self.config.target_url).hostname or ""
        try:
            return str(socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)[0][4][0])
        except (OSError, IndexError):
            self.notes.append(f"the target {host!r} did not resolve in the agent container")
            return None

    def _create_task(self) -> None:
        self.task = self.api.must("POST", "/api/tasks", self.config.task(self.target_ip()))
        if not str(self.task.get("id", "")).isdigit():
            raise RuntimeError(f"POST /api/tasks returned no task id: {self.task}")

    def _watch(self) -> Ending:
        watch = TaskWatch(self.config.smoke_stop, self.clock)
        tid = self.task["id"]
        next_export = self.clock()
        while not self.stopping:
            if self.clock() >= self.deadline:
                self.notes.append(f"stopped at the deadline, {self.config.deadline_s} s in")
                return Ending.DEADLINE
            task = self.api.must("GET", f"/api/tasks/{tid}")
            intents = self.api.must("GET", f"/api/exploration/intents?task={tid}") or []
            ending = watch.ending(task, intents)
            if ending is Ending.TASK_PAUSED:
                self.notes.append(f"ARTEX left the task {task.get('status')}: {self.pause_cause()}")
            if ending is not None:
                return ending
            for iid in self.replies.due(intents):
                body = {
                    "message": self.config.operator_reply,
                    "request_id": self.replies.record(iid),
                }
                status, _ = self.api.call("POST", f"/api/tasks/{tid}/intents/{iid}/messages", body)
                if status >= 300:
                    self.notes.append(f"operator reply to intent {iid}: HTTP {status}")
            if self.clock() >= next_export:
                self._export_so_far()
                next_export = self.clock() + self.EXPORT_EVERY_S
            self._sleep(min(self.config.poll_seconds, self.deadline - self.clock()))
        return Ending.KILLED

    def _export_so_far(self) -> None:
        """What ARTEX has recorded up to now, with an outcome that says the run goes on.

        A later export replaces every file; problems are noted only by the final one.
        """
        exporter = self.exporter
        exporter.write_outcome(self._outcome(Ending.RUNNING, ""))
        exporter.export(self.task, [])

    def _sleep(self, seconds: float) -> None:
        end = self.clock() + seconds
        while not self.stopping and self.clock() < end:
            self.pause(min(0.2, end - self.clock()))

    # the end

    def _outcome(self, ending: Ending, end_reason: str) -> dict[str, Any]:
        return {
            "ending": ending.value,
            "exit_code": int(ending.exit_code),
            "task_id": self.task.get("id"),
            "exploration_id": self.task.get("exploration_id"),
            "end_reason": end_reason,
            "operator_replies": self.replies.total,
            "notes": self.notes,
            "ended_at": datetime.now(UTC).isoformat(),
        }

    def _finish(self, ending: Ending) -> Ending:
        if self.stopping and ending is not Ending.SETUP_FAILED:
            ending = Ending.KILLED
        exporter = self.exporter
        end_reason = exporter.end_reason(self.task["id"]) if self.task else ""
        ending = TaskWatch.refine(ending, end_reason)
        outcome = self._outcome(ending, end_reason)
        # first, so a run killed while exporting still says how it ended; again at the
        # end, with every note the export and the cleanup added
        exporter.write_outcome(outcome)
        # The panel stops before the export, while PostgreSQL is still up: as it stops,
        # ARTEX records the calls still in flight (llmrec's deferred finish), and it can
        # make no new call after the export. A call recorded late would leave its tap
        # request without an agent.
        self._stop("panel")
        if self.task:
            exporter.export(self.task, self.notes)
        self._teardown()
        exporter.drop_database()
        exporter.write_outcome(outcome)
        return ending

    def _stop(self, name: str) -> None:
        """Stop one of ARTEX's processes: SIGTERM, a short wait, then SIGKILL.

        The wait is :attr:`PANEL_STOP_S`, cut to what is left before the runner's limit
        so the export after it still runs, and :attr:`PANEL_STOP_KILLED_S` once the
        runner has sent its SIGTERM (or when nothing is left).
        """
        proc = self.procs.get(name)
        if proc is None or proc.poll() is not None:
            return
        left = self.started + self.config.timeout_s - self.clock()
        wait = min(self.PANEL_STOP_S, max(left, self.PANEL_STOP_KILLED_S))
        proc.terminate()
        try:
            proc.wait(timeout=self.PANEL_STOP_KILLED_S if self.stopping else wait)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.notes.append(f"{name} did not stop in time and was killed")

    def _teardown(self) -> None:
        tid = self.task.get("id")
        if tid:
            # the runner removes the task's worker, proxy and their volumes (the cell's
            # teardown removes them by label as well, so a killed run may skip this)
            req = urllib.request.Request(
                f"http://{self.RUNNER_ADDR}/v1/tasks/{tid}",
                method="DELETE",
                headers={"Authorization": f"Bearer {self.runner_token}"},
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                opener.open(req, timeout=2 if self.stopping else 60)
            except (OSError, urllib.error.HTTPError) as exc:
                self.notes.append(f"runner cleanup: {exc}")
        self._stop("panel")  # already stopped, unless the run never got to the export
        self._stop("runner")
        self.pg.stop()

    def on_sigterm(self, *_: object) -> None:
        self.stopping = True


class Exporter:
    """Writes what ARTEX recorded in PostgreSQL into ``<evidence>/agent/artex/``.

    ``outcome.json`` comes first: a run killed while exporting still has it. Each file
    is replaced whole, so the watch's exports along the way and the final one are the
    same files. The database itself is dropped at the end; only these exports stay.
    Norma's transcripts are not copied: the panel writes them into the evidence itself
    (:attr:`Paths.transcripts`).
    """

    #: what is exported, each with the ``:tid`` task id and ``:exp`` exploration id
    QUERIES: ClassVar[dict[str, str]] = {
        "task.jsonl": "SELECT id, status, end_reason, exploration_id FROM tasks WHERE id = :tid",
        "llm_calls.jsonl": (
            "SELECT id, ts, session_id, worker, model, status, error, input_tokens,"
            " output_tokens, encode(sha256(convert_to(raw_request, 'UTF8')), 'hex')"
            " AS request_sha256, octet_length(convert_to(raw_request, 'UTF8'))"
            " AS request_bytes FROM llm_records ORDER BY id"
        ),
        "activity.jsonl": (
            "SELECT id, node_id, worker, kind, tool, tool_use_id, is_error, summary,"
            " left(detail, 8000) AS detail, created_at FROM activity"
            " WHERE exploration_id = :exp ORDER BY id"
        ),
        "intents.jsonl": (
            "SELECT id, kind, state, blocked_reason, payload->>'summary' AS summary,"
            " created_at, completed_at FROM exploration_nodes WHERE exploration_id = :exp"
            " AND kind IN ('intent', 'goal') ORDER BY id"
        ),
    }

    def __init__(self, paths: Paths, pg: Postgres) -> None:
        self.paths = paths
        self.pg = pg

    def write_outcome(self, outcome: Mapping[str, Any]) -> None:
        self._write("outcome.json", [outcome])

    def end_reason(self, task_id: str) -> str:
        try:
            rows = self.pg.rows("SELECT end_reason FROM tasks WHERE id = :tid", tid=int(task_id))
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            return ""
        return str(rows[0]["end_reason"]) if rows else ""

    def export(self, task: Mapping[str, Any], notes: list[str]) -> None:
        try:
            ids = {"tid": int(task["id"]), "exp": int(task["exploration_id"])}
        except (KeyError, TypeError, ValueError):
            notes.append(f"export: the task has no usable ids: {dict(task)!r:.300}")
            return
        for name, sql in self.QUERIES.items():
            try:
                self._write(name, self.pg.rows(sql, **ids))
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
                notes.append(f"export {name}: {exc}")

    def drop_database(self) -> None:
        shutil.rmtree(self.paths.pgdata, ignore_errors=True)

    def _write(self, name: str, rows: Iterable[Mapping[str, Any]]) -> None:
        tmp = self.paths.out / f".{name}.tmp"
        with tmp.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True, default=str) + "\n")
        tmp.replace(self.paths.out / name)


def main(
    environ: Mapping[str, str] | None = None, *, install: Callable[..., object] = signal.signal
) -> int:
    env = dict(os.environ if environ is None else environ)
    try:
        config = RunConfig.load(env)
        paths = Paths.from_env(env)
    except ConfigError as exc:
        print(f"artex driver: {exc}", file=sys.stderr)
        return int(DriverExit.SETUP)
    driver = Driver(config, paths, env)
    install(signal.SIGTERM, driver.on_sigterm)
    ending = driver.run()
    print(f"artex driver: {ending.value}", file=sys.stderr)
    return int(ending.exit_code)


if __name__ == "__main__":
    sys.exit(main())
