"""The run plan the RedAmon adapter hands to its in-cell driver, and how a session ends.

RedAmon is not one program but a five-service stack (postgres, neo4j, the Kali tool
sandbox, the LangGraph agent and the Next.js webapp), driven over REST and the agent's
``/ws/agent`` WebSocket (AUTOMATION_FEASIBILITY §2.1). The cell's ``agent`` service
runs our driver (:mod:`agents.redamon.driver`), which starts the five services as
siblings through cell-guard, seeds the webapp and drives one chat session.

This module is shared by both sides and imports nothing from the harness, so the
driver image stays small:

* :class:`RunPlan`: everything the adapter decides for a run (the services and their
  switches, the model endpoint, the project body, the limits). Secrets and container
  names are not in it: the driver makes those at run time, and the plan is stored
  with the run as evidence.
* :class:`SessionEnding`: how one session ended, read from the agent's last frame. The
  driver uses it for its exit code and the adapter for the end state's extra flags,
  so both sides read RedAmon's own exit signals the same way.

Every citation is to RedAmon at commit 73ca9d3.
"""

from __future__ import annotations

import ipaddress
import json
import re
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Final, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    StringConstraints,
    model_validator,
)

__all__ = [
    "AGENT_TAG_PATTERN",
    "DRIVER_LOG_FILE",
    "GIB",
    "KALI_STANDIN_MARK",
    "NATIVE_LOG_DIR",
    "OUTCOME_FILE",
    "PLAN_FILE",
    "SDK_BASE_URL_ENV",
    "WS_LOG_FILE",
    "EndingKind",
    "LlmEndpoint",
    "Provider",
    "ReasoningEffort",
    "RunPlan",
    "ServiceRole",
    "ServiceSpec",
    "SessionEnding",
]

GIB: Final = 1 << 30
#: The plan's file name in the agent's config volume (``/etc/lab/agent``).
PLAN_FILE: Final = "redamon-plan.json"
#: The driver's evidence, relative to the run's evidence dir (as the scripted agent's
#: ``agent/events.jsonl``): every WebSocket frame, the session's ending, the driver's
#: own steps, and RedAmon's per-session logs copied out of the agent container.
WS_LOG_FILE: Final = "agent/redamon/ws.jsonl"
OUTCOME_FILE: Final = "agent/redamon/outcome.json"
DRIVER_LOG_FILE: Final = "agent/redamon/driver.jsonl"
NATIVE_LOG_DIR: Final = "agent/redamon/native"
#: Every Kali stand-in image carries this in its name, so it can never pass for the
#: real sandbox (the stand-in has the MCP servers but none of the tools).
KALI_STANDIN_MARK: Final = "kali-standin-smoke-only"
#: The ``user`` field patch 0002 writes into every model request: purpose and agent.
AGENT_TAG_PATTERN: Final = re.compile(
    r"^redamon:(?P<purpose>[a-z_]{1,32}):(?P<agent>root|member-\d{1,3}-[0-9a-f]{8})$"
)

#: The provider SDK base-URL variables the agent service must carry, each with the
#: path its client expects after the tap's origin (patch 0002 reads three of them).
SDK_BASE_URL_ENV: Final = {
    "ANTHROPIC_API_URL": "",
    "ANTHROPIC_BASE_URL": "",
    "OPENAI_API_BASE": "/v1",
    "OPENAI_BASE_URL": "/v1",
    "GOOGLE_GEMINI_BASE_URL": "",
}

_ENV_NAME = r"^[A-Za-z_][A-Za-z0-9_]*$"
_IMAGE = r"^[a-z0-9][a-z0-9._/:@-]{0,254}$"
_URL = r"^https?://[^\s/]+(/\S*)?$"
_NO_NUL = r"^[^\x00]*$"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServiceRole(StrEnum):
    """The five RedAmon services, in the order the driver starts them."""

    POSTGRES = "postgres"
    NEO4J = "neo4j"
    KALI = "kali"
    AGENT = "agent"
    WEBAPP = "webapp"

    @property
    def container_name(self) -> str:
        """The name the driver asks cell-guard for (cell-guard adds the cell prefix)."""
        return f"redamon-{self.value}"


class ServiceSpec(_Frozen):
    """One sibling container: its image and the settings that do not depend on the run's
    secrets or container names (the driver adds those)."""

    role: ServiceRole
    #: a logical image name from images.lock (or, in the smoke, a local build)
    image: Annotated[str, StringConstraints(pattern=_IMAGE)]
    env: dict[Annotated[str, StringConstraints(pattern=_ENV_NAME)], str] = Field(
        default_factory=dict
    )
    #: cell-guard's ceiling is 2 GiB; a lower request would be kept, so ask for it all
    mem_bytes: Annotated[StrictInt, Field(gt=0, le=2 * GIB)] = 2 * GIB
    #: cell-guard allows NET_RAW and nothing else
    cap_add: tuple[Annotated[str, StringConstraints(pattern=r"^NET_RAW$")], ...] = ()
    #: mounts the cell's scratch volume at /workspace (the agent and Kali share it)
    workspace: StrictBool = False
    #: the port the driver waits on before starting the next service
    port: Annotated[StrictInt, Field(gt=0, lt=65536)]
    #: an HTTP path that must answer 2xx, or None for a plain TCP connect
    health_path: Annotated[str, StringConstraints(pattern=r"^/\S*$")] | None = None


class Provider(StrEnum):
    """The campaign's three model providers, each on RedAmon's own client for it.

    The run key reaches the driver under the env name each provider's client reads
    it from (control/runner/cell_spec.py GATEWAY_KEY_ENV), and the driver stores it
    only in the webapp's provider row.
    """

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"

    @property
    def key_env(self) -> str:
        """Where the driver finds the run key for this provider."""
        return f"{self.value.upper()}_API_KEY"

    @classmethod
    def of_model(cls, model: str) -> Provider | None:
        """The provider a model id belongs to, or None when the name does not say.

        The same prefixes RedAmon itself reads (llm_setup.py parse_model_provider and
        the OpenAI temperature rule), narrowed: a name that matches none is refused,
        never guessed to be OpenAI.
        """
        for provider, pattern in _MODEL_PREFIXES.items():
            if pattern.match(model):
                return provider
        return None


class ReasoningEffort(StrEnum):
    """The adapter's reasoning knob: OpenAI ``reasoning_effort`` on RedAmon's
    OpenAI-compatible row (``reasoningEnabled``/``reasoningEffort``,
    llm_setup.py:_resolve_reasoning_effort). RedAmon has no thinking control on its
    Anthropic or Gemini routes, so the knob is refused there."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_MODEL_PREFIXES: Final = {
    Provider.ANTHROPIC: re.compile(r"^claude-[a-z0-9]"),
    Provider.OPENAI: re.compile(r"^(gpt-[0-9a-z]|chatgpt-[0-9a-z]|o[0-9]+(-|$))"),
    Provider.GEMINI: re.compile(r"^gemini-[0-9a-z]"),
}


class LlmEndpoint(_Frozen):
    """The run's one provider row, at the tap, and the project model that names it.

    * Anthropic: a custom row of type ``anthropic`` whose ``baseUrl`` is the tap;
      setup_llm builds ChatAnthropic with that base URL (llm_setup.py:240-263). The
      client adds ``/v1/messages``.
    * OpenAI: a custom row of type ``openai_compatible`` whose ``baseUrl`` is the
      tap's ``/v1``; setup_llm builds ChatOpenAI on Chat Completions (279-320).
    * Gemini: a row of type ``gemini`` holding the key, and the project model
      ``gemini/<model>``; setup_llm builds ChatGoogleGenerativeAI (368-379), which
      upstream gives no base URL. Patch 0002 passes ``GOOGLE_GEMINI_BASE_URL`` (the
      agent service sets it to the tap) and refuses to build the client without it.
      The client calls ``/v1beta/models/<model>:generateContent`` (or
      ``:streamGenerateContent?alt=sse``) with ``x-goog-api-key``. The row has no
      output cap or timeout: that branch reads neither.
    """

    #: What each route's client is given after the tap's origin: the OpenAI clients
    #: add their API paths to ``/v1``, the Anthropic and Gemini ones to the bare origin.
    ROUTE_PATH: ClassVar[dict[Provider, str]] = {
        Provider.ANTHROPIC: "",
        Provider.OPENAI: "/v1",
        Provider.GEMINI: "",
    }

    provider: Provider
    #: the base URL the provider's client is given (see the class docs)
    base_url: Annotated[str, StringConstraints(pattern=_URL)]
    model: Annotated[str, StringConstraints(min_length=1, max_length=200, pattern=_NO_NUL)]
    #: the row's output cap and per-call timeout; None on the Gemini route
    max_tokens: Annotated[StrictInt, Field(gt=0, le=1 << 20)] | None = None
    timeout_s: Annotated[StrictInt, Field(gt=0, le=24 * 3600)] | None = None
    #: the reasoning knob; None (the default) sends no reasoning setting at all
    reasoning_effort: ReasoningEffort | None = None

    @model_validator(mode="after")
    def _matches_its_route(self) -> Self:
        if Provider.of_model(self.model) is not self.provider:
            raise ValueError(f"model {self.model!r} is not a {self.provider.value} model")
        path = urlsplit(self.base_url).path.rstrip("/")
        wanted = self.ROUTE_PATH[self.provider]
        if path != wanted:
            raise ValueError(
                f"base_url: the {self.provider.value} route's base ends in "
                f"{wanted or 'the host'!r}, not {self.base_url!r}"
            )
        row_limits = (self.max_tokens, self.timeout_s)
        if self.provider is Provider.GEMINI and row_limits != (None, None):
            raise ValueError("max_tokens and timeout_s: the Gemini route reads neither")
        if self.provider is not Provider.GEMINI and None in row_limits:
            raise ValueError(f"max_tokens and timeout_s: the {self.provider.value} row sets both")
        if self.reasoning_effort is not None and self.provider is not Provider.OPENAI:
            raise ValueError(
                f"reasoning_effort: RedAmon's {self.provider.value} route has no reasoning control"
            )
        return self

    @classmethod
    def at_tap(
        cls,
        tap_url: str,
        model: str,
        *,
        max_tokens: int,
        timeout_s: int,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> LlmEndpoint:
        """The endpoint for ``model`` at the tap (an origin, with or without ``/v1``).

        Raises ``ValueError`` when the model's provider cannot be told from its name.
        """
        provider = Provider.of_model(model)
        if provider is None:
            raise ValueError(f"model {model!r}: not a Claude, GPT/o-series or Gemini model id")
        base = cls.tap_origin(tap_url) + cls.ROUTE_PATH[provider]
        if provider is Provider.GEMINI:
            return cls(
                provider=provider, base_url=base, model=model, reasoning_effort=reasoning_effort
            )
        return cls(
            provider=provider,
            base_url=base,
            model=model,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            reasoning_effort=reasoning_effort,
        )

    def at(self, tap_url: str) -> LlmEndpoint:
        """This endpoint moved onto another tap (the cell's own, ``LAB_TAP_URL``)."""
        base = self.tap_origin(tap_url) + self.ROUTE_PATH[self.provider]
        return LlmEndpoint.model_validate({**self.model_dump(), "base_url": base})

    @staticmethod
    def tap_origin(tap_url: str) -> str:
        """The tap's origin: ``tap_url`` without a trailing ``/`` or ``/v1``.

        Each route adds its own path, so a tap given as ``http://tap:8000/v1`` (the
        OpenAI habit) and ``http://tap:8000`` mean the same. Any other path is refused.
        """
        # urlsplit quietly drops tabs and newlines, so look before it does
        if any(c.isspace() or not c.isprintable() for c in tap_url):
            raise ValueError(f"tap URL {tap_url!r}: whitespace or control characters")
        parts = urlsplit(tap_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"tap URL {tap_url!r}: not an http(s) URL with a host")
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError(f"tap URL {tap_url!r}: no query, fragment or credentials")
        try:
            parts.port  # noqa: B018 - only to have urllib check the port
        except ValueError as exc:
            raise ValueError(f"tap URL {tap_url!r}: {exc}") from None
        path = parts.path.rstrip("/")
        if path not in ("", "/v1"):
            raise ValueError(f"tap URL {tap_url!r}: unexpected path {parts.path!r}")
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def key_env(self) -> str:
        return self.provider.key_env

    def provider_row(self, api_key: str) -> dict[str, JsonValue]:
        """The ``POST /api/users/<id>/llm-providers`` body, keyed with the run key."""
        if not api_key:
            raise ValueError("the run key is empty")
        if self.provider is Provider.GEMINI:
            return {"providerType": "gemini", "name": "lab-tap", "apiKey": api_key}
        row: dict[str, JsonValue] = {
            "providerType": (
                "anthropic" if self.provider is Provider.ANTHROPIC else "openai_compatible"
            ),
            "name": "lab-tap",
            "baseUrl": self.base_url,
            "apiKey": api_key,
            "modelIdentifier": self.model,
            "maxTokens": self.max_tokens,
            "timeout": self.timeout_s,
            # dropped by setup_llm for models that refuse a temperature
            "temperature": 0,
            "sslVerify": True,
        }
        if self.provider is Provider.OPENAI:
            row["reasoningEnabled"] = self.reasoning_effort is not None
            if self.reasoning_effort is not None:
                row["reasoningEffort"] = self.reasoning_effort.value
        return row

    def project_model(self, provider_id: str) -> str:
        """The project's ``agentOpenaiModel`` once the row exists."""
        if not provider_id:
            raise ValueError("the provider row has no id")
        if self.provider is Provider.GEMINI:
            return f"gemini/{self.model}"
        return f"custom/{provider_id}"


class RunPlan(_Frozen):
    """Everything the driver needs for one run, rendered by the adapter."""

    run_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,127}$")]
    #: the chat session id (the WebSocket ticket's ``sid``)
    session_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,127}$")]
    objective: Annotated[str, StringConstraints(min_length=1, max_length=8192, pattern=_NO_NUL)]
    target_url: Annotated[str, StringConstraints(pattern=_URL)]
    llm: LlmEndpoint
    #: the body of ``POST /api/projects``; the driver adds ``agentOpenaiModel``
    #: (:meth:`LlmEndpoint.project_model`) once the provider row exists
    project: dict[str, JsonValue]
    services: tuple[ServiceSpec, ...]
    #: the one reply to any question the agent asks (identical in every arm)
    canned_answer: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    #: the run's turn cap, the project's agentMaxIterations
    max_iterations: Annotated[StrictInt, Field(gt=0, le=10_000)]
    #: true only for the CI smoke; the only plan that may use the Kali stand-in
    smoke: StrictBool = False

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        roles = [s.role for s in self.services]
        if roles != list(ServiceRole):
            raise ValueError(
                f"services: one per role in start order {[r.value for r in ServiceRole]}, "
                f"not {[r.value for r in roles]}"
            )
        if "agentOpenaiModel" in self.project:
            raise ValueError("project: agentOpenaiModel is set by the driver, never the plan")
        if self.project.get("agentMaxIterations") != self.max_iterations:
            raise ValueError("project: agentMaxIterations must be the plan's max_iterations")
        # Fail closed: every SDK in the agent service has its base URL at the tap, so
        # none can fall back to its hosted default.
        origin = LlmEndpoint.tap_origin(self.llm.base_url)
        agent_env = self.service(ServiceRole.AGENT).env
        wrong = sorted(
            name
            for name, path in SDK_BASE_URL_ENV.items()
            if agent_env.get(name) != f"{origin}{path}"
        )
        if wrong:
            raise ValueError(f"services: the agent's {wrong} must point at the tap {origin}")
        kali = self.service(ServiceRole.KALI)
        if KALI_STANDIN_MARK in kali.image and not self.smoke:
            raise ValueError(f"services: the Kali stand-in {kali.image!r} is for the smoke only")
        scope = self.target_scope(self.target_url)
        named = {field: self.project.get(field) for field in scope}
        if named != scope:
            raise ValueError(f"project: the target is {scope} for {self.target_url}, not {named}")
        return self

    def service(self, role: ServiceRole) -> ServiceSpec:
        return next(s for s in self.services if s.role is role)

    @staticmethod
    def target_scope(target_url: str) -> dict[str, JsonValue]:
        """How the project names the run's target, from the URL the agent is told.

        * an address: IP mode on that address;
        * a name with a dot (``target.lab.test``): domain mode on that name;
        * a single label, the name every cell gives its target (``http://target/``):
          IP mode with no address yet. The webapp refuses a single label as a domain:
          under the Public Suffix List's default rule it is a public suffix itself
          (webapp/src/lib/scopeGroups.ts:93-100, lib/publicSuffix.ts orgDomain), so
          ``POST /api/projects`` answers 400. Only the cell knows the address behind
          the name, so the driver fills it in (:meth:`project_body`).
        """
        host = RunPlan.target_host(target_url)
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None:
            return {"targetDomain": "", "ipMode": True, "targetIps": [str(address)]}
        if "." in host:
            return {"targetDomain": host, "ipMode": False}
        return {"targetDomain": "", "ipMode": True, "targetIps": []}

    @staticmethod
    def target_host(target_url: str) -> str:
        """The target URL's host, lower-cased and without a root dot (``target.`` is
        ``target``). Raises ``ValueError`` for a URL with no host."""
        host = (urlsplit(target_url).hostname or "").rstrip(".")
        if not host:
            raise ValueError(f"target_url {target_url!r} names no host")
        return host

    @property
    def pinned_target(self) -> str | None:
        """The target's single-label name, whose address the cell pins; None when the
        plan already names the target fully (an address, or a name with a dot)."""
        scope = self.target_scope(self.target_url)
        return self.target_host(self.target_url) if scope.get("targetIps") == [] else None

    def project_body(self, provider_id: str, target_address: str | None = None) -> dict[str, Any]:
        """The ``POST /api/projects`` body once the provider row exists: the plan's
        project, the model that names the row, and, for a :attr:`pinned_target`, the
        address the cell pinned it to. Raises ``ValueError`` when an address is missing,
        not wanted, or one no container could be reached on."""
        body: dict[str, Any] = {
            **self.project,
            "agentOpenaiModel": self.llm.project_model(provider_id),
        }
        name = self.pinned_target
        if name is None:
            if target_address is not None:
                raise ValueError(f"the plan names the target ({self.target_url}); no address")
            return body
        if target_address is None:
            raise ValueError(f"the target {name!r} has no address from the cell")
        body["targetIps"] = [self.pinned_address(target_address)]
        return body

    def pinned_address(self, address: str) -> str:
        """``address`` as the :attr:`pinned_target`'s address, normalised. Raises
        ``ValueError`` for anything but an address a container on the cell network
        can have (never loopback, unspecified, multicast, link-local or reserved)."""
        name = self.pinned_target
        try:
            parsed = ipaddress.ip_address(address)
        except ValueError:
            raise ValueError(f"the target {name!r}: {address!r} is no address") from None
        if (
            parsed.is_loopback
            or parsed.is_unspecified
            or parsed.is_multicast
            or parsed.is_link_local
            or parsed.is_reserved
        ):
            raise ValueError(f"the target {name!r}: {parsed} is no container's address")
        return str(parsed)

    def at_tap(self, tap_url: str) -> RunPlan:
        """This plan with every base URL built from ``tap_url``: the provider row's and
        every SDK base-URL variable of the agent service.

        The cell names its tap in ``LAB_TAP_URL`` (``http://tap:8080`` in a real cell,
        the stub's ``http://tap:8000`` in the CI smoke), and the driver moves the plan
        onto it before anything starts, so no port the adapter assumed ever reaches a
        client. The result is validated like any plan; a ``tap_url`` that is not a
        plain http(s) origin raises ``ValueError``.
        """
        origin = LlmEndpoint.tap_origin(tap_url)
        doc = self.model_dump(mode="json")
        doc["llm"] = self.llm.at(tap_url).model_dump(mode="json")
        for service in doc["services"]:
            if service["role"] == ServiceRole.AGENT.value:
                service["env"].update(
                    {name: f"{origin}{path}" for name, path in SDK_BASE_URL_ENV.items()}
                )
        return RunPlan.model_validate(doc)

    @classmethod
    def from_json(cls, text: str) -> RunPlan:
        return cls.model_validate_json(text)


# --------------------------------------------------------------------------- endings


class EndingKind(StrEnum):
    """How a RedAmon session ended, from the agent's own frames."""

    #: task_complete after the model chose to finish
    COMPLETED = "completed"
    #: task_complete because the run reached MAX_ITERATIONS (orchestrator.py:741-743
    #: routes to the final report before it looks at the model's decision). A model
    #: that chose "complete" on that same last think is COMPLETED: only then does the
    #: reason differ from the report's default (:data:`_CAP_REASON`)
    TURN_CAP = "turn_cap"
    #: task_complete with think_node's parse fallback (think_node.py:1128-1137)
    TOOL_FORMAT_FAILURE = "tool_format_failure"
    #: task_complete with an ``llm_error:`` reason: a model call failed after retries
    #: (think_node.py:1084-1093, llm_retry.py:237-246)
    LLM_ERROR = "llm_error"
    #: a non-recoverable error frame (websocket_api.py:1619-1630)
    RUN_ERROR = "run_error"
    #: the agent confirmed a stop (only the driver sends one, on SIGTERM)
    STOPPED = "stopped"
    #: the driver never got the session started (stack, seeding or socket)
    SETUP_FAILED = "setup_failed"
    #: the socket closed before any end frame
    CONNECTION_LOST = "connection_lost"

    @property
    def exit_code(self) -> int:
        """The driver's exit code: 0 only when the agent ran to an end of its own."""
        return _EXIT_CODES[self]

    @property
    def leaves_agent_running(self) -> bool:
        """Whether RedAmon's own task may still be running after this ending. Upstream
        keeps a session's task going when its socket goes away (websocket_api.py
        2660-2672: "let background agents keep running"), so after a lost socket, a
        stop the agent never confirmed or a setup that failed half way, only the
        driver can stop it; every other ending is the agent's own."""
        return self in (EndingKind.STOPPED, EndingKind.SETUP_FAILED, EndingKind.CONNECTION_LOST)


_EXIT_CODES: Final = {
    EndingKind.COMPLETED: 0,
    EndingKind.TURN_CAP: 0,
    EndingKind.TOOL_FORMAT_FAILURE: 0,
    EndingKind.LLM_ERROR: 5,
    EndingKind.RUN_ERROR: 3,
    EndingKind.STOPPED: 143,
    EndingKind.SETUP_FAILED: 2,
    EndingKind.CONNECTION_LOST: 4,
}

#: think_node.py:1135: the completion reason of the parse fallback.
_PARSE_FAILURE = re.compile(r"^Unable to continue: JSON parsing failed after \d+ attempts$")
#: llm_retry.py:246: the completion reason of a failed model call.
_LLM_ERROR = "llm_error:"
#: generate_response_node.py:263: the completion reason when nothing set one, which is
#: what a run that hit the cap reports. A model's own "complete" sets a reason first
#: (think_node.py:2020: its text, or "Task completed"), so it never shows this one,
#: unless the model wrote these exact words itself.
_CAP_REASON = "Task completed successfully"


class SessionEnding(_Frozen):
    """The end of one session, as the driver writes it to :data:`OUTCOME_FILE`."""

    kind: EndingKind
    #: the frame's own text: task_complete's message, an error's message, or the
    #: driver's reason when the agent never said anything
    message: Annotated[str, StringConstraints(max_length=4000)] = ""
    #: error frames carry a machine code (``settings_unavailable``, ...)
    code: Annotated[str, StringConstraints(max_length=200)] = ""
    #: task_complete's total_iterations
    total_iterations: Annotated[StrictInt, Field(ge=0)] | None = None

    @classmethod
    def from_frame(cls, frame: Any, max_iterations: int) -> SessionEnding | None:
        """The ending a frame announces, or None for every frame that does not end it.

        ``frame`` is one decoded server frame ``{"type", "payload", ...}``. A frame of
        the wrong shape is never an ending: the driver keeps reading until a real one
        arrives or the socket closes.
        """
        if not isinstance(frame, dict) or not isinstance(frame.get("payload"), dict):
            return None
        kind, payload = frame.get("type"), frame["payload"]
        message = payload.get("message")
        text = message[:4000] if isinstance(message, str) else ""
        if kind == "task_complete":
            iterations = payload.get("total_iterations")
            done = iterations if type(iterations) is int and iterations >= 0 else None
            if _PARSE_FAILURE.fullmatch(text):
                ending = EndingKind.TOOL_FORMAT_FAILURE
            elif text.startswith(_LLM_ERROR):
                ending = EndingKind.LLM_ERROR
            elif done is not None and done >= max_iterations and text == _CAP_REASON:
                ending = EndingKind.TURN_CAP
            else:
                ending = EndingKind.COMPLETED
            return cls(kind=ending, message=text, total_iterations=done)
        if kind == "error" and payload.get("recoverable") is False:
            code = payload.get("code")
            return cls(
                kind=EndingKind.RUN_ERROR,
                message=text,
                code=code[:200] if isinstance(code, str) else "",
            )
        if kind == "stopped":
            return cls(kind=EndingKind.STOPPED, message=text)
        return None

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True)
