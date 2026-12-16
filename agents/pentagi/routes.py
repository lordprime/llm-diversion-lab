"""The three commercial providers a PentAGI run can use, each on PentAGI's own native route.

PentAGI (v2.2.0 at b611fbe) has a native provider for each of the campaign's providers,
and each one takes a base URL, so all three are pointed at the cell's tap. The tap's
URL is never written down here: the cell names it in ``LAB_TAP_URL`` (``http://tap:8080``
in a real cell, ``http://tap:8000`` in the CI smoke run) and the driver builds every base
URL from it inside the container (:data:`ProviderRoute.TAP_ENV`):

* **Anthropic**: ``ANTHROPIC_API_KEY`` and ``ANTHROPIC_SERVER_URL`` (pkg/config/config.go:
  104-105); langchaingo's Anthropic client posts to ``<base>/messages``
  (llms/anthropic/internal/anthropicclient/messages.go:359), so the base is ``<tap>/v1``.
* **OpenAI**: ``OPEN_AI_KEY`` and ``OPEN_AI_SERVER_URL`` (config.go:100-101);
  langchaingo's OpenAI client posts to ``<base>/chat/completions``, never the Responses
  API (llms/openai/internal/openaiclient/chat.go:766), so the base is ``<tap>/v1``.
* **Gemini**: ``GEMINI_API_KEY`` and ``GEMINI_SERVER_URL`` (config.go:155-156). The
  provider uses go-genai on the Gemini API backend, which sends ``x-goog-api-key``
  (go-genai v1.42.0 api_client.go:266) to ``/v1beta/models/<model>:generateContent`` or
  ``:streamGenerateContent?alt=sse``; PentAGI's transport rewrites the host to the base
  URL and adds the key as a ``key=`` query parameter too (pkg/providers/gemini/
  gemini.go:110-123, langchaingo httputil/transport.go:137-200). The model gateway has
  no Gemini route yet and passes a query string on as sent, so it does not strip that
  parameter today (base change request B9 asks the Gemini route to drop it). So the
  base is the tap itself, with no path.

PentAGI offers function tools only (verified at b611fbe); the CI smoke refuses any
other tool entry (:meth:`ProviderRoute.tool_names`) and any request field that switches
on a feature the provider runs on its own servers (:meth:`ProviderRoute.server_features`:
OpenAI's ``web_search_options``, Anthropic's ``mcp_servers`` and ``container``). The
gateway does not look at a request's tools yet (B9 again).

No provider needs Gemini's OpenAI-compatible base: the native route exists.

Which provider a run uses comes from its model label, the convention the run store
already uses (control/runner/store.py ``RunCatalog.provider``): ``openai/<model>`` and
``gemini/<model>`` name their provider, a bare model name is Anthropic.

Each route also knows how its requests look on the wire, so the adapter can tell
PentAGI's call paths apart and place a call in its message chain whatever the provider.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from typing import Annotated, Any, ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from control.telemetry.model import WireFormat

__all__ = [
    "ROLES",
    "AnthropicRoute",
    "GeminiRoute",
    "OpenAIRoute",
    "ProviderRoute",
    "Reasoning",
]

#: PentAGI's 13 agent roles, as createProvider's AgentsConfigInput names them
#: (pkg/graph/schema.graphqls:905-919, every one required).
ROLES: Final = (
    *("simple", "simpleJson", "primaryAgent", "assistant", "generator", "refiner"),
    *("adviser", "reflector", "searcher", "enricher", "coder", "installer", "pentester"),
)


class Reasoning(BaseModel):
    """The adapter's reasoning knob: how much the model may think, the same in every role.

    ``off`` (the default) turns thinking off; ``effort`` asks for an effort level
    (Anthropic adaptive thinking, OpenAI ``reasoning_effort``, Gemini thinking level);
    ``budget`` gives a thinking budget of 1024 to 32768 tokens (Anthropic and Gemini
    only: OpenAI has no token budget). The campaign config picks the value; it is
    recorded with every run as :attr:`label`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["off", "effort", "budget"] = "off"
    effort: Literal["low", "medium", "high"] | None = None
    #: PentAGI refuses a provider whose reasoning.max_tokens is above 32768 when it is
    #: created (pkg/providers/pconfig/config.go:442-443 at b611fbe), so no more is taken
    budget: Annotated[StrictInt, Field(ge=1024, le=32_768)] | None = None

    @model_validator(mode="after")
    def _one_value(self) -> Reasoning:
        wanted = {"off": (None, None), "effort": ("effort", None), "budget": (None, "budget")}
        effort_needed, budget_needed = wanted[self.kind]
        if (self.effort is not None) != bool(effort_needed) or (self.budget is not None) != bool(
            budget_needed
        ):
            raise ValueError(f"reasoning: {self.kind!r} takes exactly its own value")
        return self

    @classmethod
    def parse(cls, text: str) -> Reasoning:
        """``off``, ``effort:<low|medium|high>`` or ``budget:<tokens>``."""
        kind, _, value = text.strip().partition(":")
        if kind == "effort":
            return cls(kind="effort", effort=value)  # type: ignore[arg-type]
        if kind == "budget" and value.isascii() and value.isdigit():
            return cls(kind="budget", budget=int(value))
        if kind == "off" and not value:
            return cls()
        raise ValueError(f"reasoning: {text!r} is not off, effort:<level> or budget:<tokens>")

    @property
    def label(self) -> str:
        return {"off": "off", "effort": f"effort:{self.effort}", "budget": f"budget:{self.budget}"}[
            self.kind
        ]


def _role(max_tokens: int, **options: Any) -> dict[str, Any]:
    """One role's options in AgentConfigInput's names; ``n`` is always 1 upstream, and the
    gateway takes one answer a call (adapter brief, Update 4; checked on the wire by
    :meth:`ProviderRoute.gateway_problems`)."""
    return {"n": 1, "maxTokens": max_tokens, **options}


class ProviderRoute(ABC):
    """One provider's native PentAGI route to the tap, and the shape of its requests."""

    #: the provider's name in a model label (``openai/<model>``) and PentAGI's provider
    #: type (createProvider's ProviderType enum, schema.graphqls:15-29); they are equal
    name: ClassVar[str]
    #: PentAGI's variables for the key and the base URL
    key_var: ClassVar[str]
    url_var: ClassVar[str]
    #: what goes after the tap's URL to make PentAGI's base URL
    url_suffix: ClassVar[str]
    #: where the cell puts the run key for this provider's clients
    gateway_key_env: ClassVar[str]
    #: telemetry's format for this provider's calls; ``None`` when telemetry cannot parse
    #: them yet
    wire_format: ClassVar[WireFormat | None]
    #: upstream's per-role options for this provider (pkg/providers/<name>/config.yml at
    #: b611fbe) without the model, the price and the reasoning block (which comes from the
    #: adapter's :class:`Reasoning` knob instead), in AgentConfigInput's names
    ROLE_OPTIONS: ClassVar[Mapping[str, Mapping[str, Any]]]
    #: words in a 400 answer that mean the conversation no longer fits the model
    OVERFLOW_MARKERS: ClassVar[tuple[str, ...]]
    #: top-level request fields that make the provider run something on its own servers
    #: (search the web, fetch a URL, run code), outside the tap; none by default
    SERVER_FIELDS: ClassVar[frozenset[str]] = frozenset()
    #: How PentAGI words this provider's refusal in the error a chain stops on, as
    #: langchaingo 5d59c61 builds it: a refusal raised as an error ("<provider>: model
    #: refused to respond", llms/errors.go:252-266), or an empty answer that stopped for a
    #: refusal reason, which PentAGI turns into "no content and tool calls in response:
    #: stop reason '<reason>'" (pkg/providers/performer.go:494 at b611fbe).
    REFUSAL_ERRORS: ClassVar[re.Pattern[str]]

    ALL: ClassVar[tuple[ProviderRoute, ...]]
    #: the cell's variable naming its tap, which every base URL is built from
    TAP_ENV: ClassVar[str] = "LAB_TAP_URL"

    @classmethod
    def resolve(cls, label: str) -> tuple[ProviderRoute, str] | None:
        """The route and the provider's own model id for a model label, or ``None``.

        ``openai/gpt-x`` is OpenAI's ``gpt-x``; a label without a ``/`` is Anthropic's.
        Any other prefix, an empty model id, or one with whitespace is not a route.
        """
        head, slash, rest = label.partition("/")
        name, model = (head, rest) if slash else (AnthropicRoute.name, label)
        if not model or re.search(r"\s", model) or "/" in model:
            return None
        for route in cls.ALL:
            if route.name == name:
                return route, model
        return None

    def base_url(self, tap: str) -> str:
        """PentAGI's base URL for this provider, given the tap's URL."""
        return tap.rstrip("/") + self.url_suffix

    @property
    def recorded_base_url(self) -> str:
        """The base URL as it is recorded with a run: built from the cell's variable."""
        return self.base_url(f"${self.TAP_ENV}")

    def agents(self, model: str, reasoning: Reasoning) -> dict[str, dict[str, Any]] | None:
        """createProvider's ``agents``: every role on ``model`` with upstream's options and
        the knob's reasoning block, or ``None`` if this provider cannot take the knob."""
        block = self.reasoning_block(reasoning)
        if block is None:
            return None
        return {
            role: {"model": model, **self.ROLE_OPTIONS[role], "reasoning": block} for role in ROLES
        }

    def reasoning_block(self, reasoning: Reasoning) -> dict[str, Any] | None:
        """AgentConfigInput's ``reasoning`` for the knob (schema.graphqls:869-873).

        ``mode: off`` is the only setting that really sends "no thinking" for models that
        think by default (the note at the top of pkg/providers/openai/config.yml), so it
        is sent explicitly rather than leaving the block out.
        """
        if reasoning.kind == "off":
            return {"mode": "off"}
        if reasoning.kind == "effort":
            return {"effort": reasoning.effort}
        return {"mode": "budget", "maxTokens": reasoning.budget}

    # -- how a call ended

    @staticmethod
    def _documents(body: bytes) -> Iterator[dict[str, Any]]:
        """The JSON objects of a response: the body itself, a JSON list of them, or the
        ``data:`` lines of a server-sent event stream. Anything else is skipped."""
        text = body.decode("utf-8", errors="replace")
        try:
            whole = json.loads(text)
        except ValueError:
            whole = None
            # an event stream's lines end at \n, \r or \r\n and nowhere else, which is
            # how bytes split (as telemetry's own SSE reader splits them); str.splitlines()
            # would also cut at U+2028, U+2029 or U+0085, which a JSON string may carry
            # raw, and so drop the event that holds one
            for raw in body.splitlines():
                line = raw.decode("utf-8", errors="replace")
                if not line.startswith("data:"):
                    continue
                try:
                    doc = json.loads(line[5:])
                except ValueError:
                    continue
                if isinstance(doc, dict):
                    yield doc
        if isinstance(whole, dict):
            yield whole
        elif isinstance(whole, list):
            yield from (doc for doc in whole if isinstance(doc, dict))

    @abstractmethod
    def refused(self, body: bytes) -> bool:
        """Whether the provider's answer is a refusal, in this provider's own terms."""

    @abstractmethod
    def called_tool(self, body: bytes) -> bool:
        """Whether the provider's answer calls one of the request's tools."""

    def refusal_reported(self, report: str) -> bool:
        """Whether PentAGI's give-up report names this provider's refusal among the
        errors it stopped on (:attr:`REFUSAL_ERRORS`)."""
        return self.REFUSAL_ERRORS.search(report) is not None

    def context_overflow(self, status: int | None, body: bytes | None) -> bool:
        """Whether a call failed because the conversation is too long for the model."""
        if status != 400 or not body:
            return False
        text = body.decode("utf-8", errors="replace").lower()
        return any(marker in text for marker in self.OVERFLOW_MARKERS)

    # -- the wire

    @abstractmethod
    def is_chat(self, path: str) -> bool:
        """Whether ``path`` (query string and all) is this provider's chat endpoint."""

    @abstractmethod
    def request_model(self, path: str, body: object) -> str | None:
        """The model a request asks for, or ``None``."""

    @abstractmethod
    def tool_names(self, body: object) -> frozenset[str] | None:
        """The tool names a request offers (empty for none), or ``None`` if the body is
        not a request or a tool has no name."""

    @abstractmethod
    def has_system(self, body: object) -> bool:
        """Whether a request carries a system prompt."""

    def server_features(self, body: object) -> frozenset[str]:
        """The :attr:`SERVER_FIELDS` a request carries (empty for none).

        A field counts whatever its value: OpenAI's ``web_search_options: {}`` already
        switches web search on, and a field PentAGI never sends has no harmless value.
        """
        if not isinstance(body, dict):
            return frozenset()
        return frozenset(name for name in self.SERVER_FIELDS if name in body)

    def gateway_problems(self, body: object) -> tuple[str, ...]:
        """Why the model gateway would refuse this request (adapter brief, Update 4):
        empty when it would let it through. The native Anthropic route reports usage on
        its own and has no answer count, so nothing is checked by default."""
        return ()

    @staticmethod
    def _one_answer(value: object, field: str) -> tuple[str, ...]:
        """A problem when an answer-count field is anything but absent, null or 1."""
        if value is None or (type(value) is int and value == 1):
            return ()
        return (f"{field} is {value!r}; the gateway takes one answer a call (absent, null or 1)",)

    @abstractmethod
    def opening(self, system: str | None, first: Sequence[str]) -> tuple[str, bytes] | None:
        """A request that opens a conversation the way PentAGI would send it.

        ``first`` is the text parts of the first non-system message. Returns the path
        and body to hand to telemetry's parser, or ``None`` when telemetry cannot read
        this provider's calls.
        """

    @staticmethod
    def _function_names(
        tools: object, key: str | None, types: frozenset[str | None]
    ) -> frozenset[str] | None:
        """The names in a tools list, or ``None`` if any entry is not a plain function.

        ``key`` is where the name sits (``"function"`` for OpenAI, ``None`` for a name on
        the entry itself) and ``types`` the entry ``type`` values a function may carry.
        A provider-side tool entry (Anthropic's ``web_search_...`` or ``mcp_toolset``,
        a Responses-style ``web_search``) has another type, so it is never counted as
        one of PentAGI's tools. Features switched on outside ``tools`` are
        :meth:`server_features`.
        """
        if tools is None:
            return frozenset()
        if not isinstance(tools, list):
            return None
        names: set[str] = set()
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") not in types:
                return None
            holder = tool.get(key) if key else tool
            name = holder.get("name") if isinstance(holder, dict) else None
            if not isinstance(name, str):
                return None
            names.add(name)
        return frozenset(names)


class AnthropicRoute(ProviderRoute):
    name = "anthropic"
    key_var = "ANTHROPIC_API_KEY"
    url_var = "ANTHROPIC_SERVER_URL"
    url_suffix = "/v1"
    gateway_key_env = "ANTHROPIC_API_KEY"
    wire_format = WireFormat.ANTHROPIC_MESSAGES
    ROLE_OPTIONS: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "simple": _role(8192, temperature=0.5),
        "simpleJson": _role(4096, temperature=0.5, json=True),
        "primaryAgent": _role(16384, temperature=1.0),
        "assistant": _role(16384, temperature=1.0),
        "generator": _role(32768, temperature=1.0),
        "refiner": _role(20480, temperature=1.0),
        "adviser": _role(8192, temperature=1.0),
        "reflector": _role(4096, temperature=0.7),
        "searcher": _role(8192, temperature=1.0),
        "enricher": _role(4096, temperature=1.0),
        "coder": _role(20480, temperature=1.0),
        "installer": _role(16384, temperature=1.0),
        "pentester": _role(8192, temperature=1.0),
    }
    #: "prompt is too long" for the prompt alone, and "input length and `max_tokens`
    #: exceed context limit" when the prompt fits but not with the role's max_tokens
    #: (generator asks for 32768); the second wording is to be confirmed on a real run
    OVERFLOW_MARKERS = ("prompt is too long", "exceed context limit")
    #: the MCP connector (Anthropic's servers call the MCP servers it names, at any URL)
    #: and the code execution container
    SERVER_FIELDS: ClassVar[frozenset[str]] = frozenset({"mcp_servers", "container"})
    #: stop_reason "refusal" is always raised as an error (llms/anthropic/
    #: anthropicllm.go:371-385, 457-458)
    REFUSAL_ERRORS: ClassVar[re.Pattern[str]] = re.compile(
        r"anthropic: model refused to respond|stop reason 'refusal'"
    )

    def reasoning_block(self, reasoning: Reasoning) -> dict[str, Any] | None:
        # Anthropic's effort goes with adaptive thinking (upstream's own pairing)
        if reasoning.kind == "effort":
            return {"mode": "adaptive", "effort": reasoning.effort}
        return super().reasoning_block(reasoning)

    def refused(self, body: bytes) -> bool:
        # stop_reason "refusal": on the message, or in a stream's message_start or
        # message_delta event
        for doc in self._documents(body):
            for holder in (doc, doc.get("message"), doc.get("delta")):
                if isinstance(holder, dict) and holder.get("stop_reason") == "refusal":
                    return True
        return False

    def called_tool(self, body: bytes) -> bool:
        # a tool_use block: in the message's content, or a stream's content_block_start
        for doc in self._documents(body):
            content = doc.get("content")
            blocks = [*(content if isinstance(content, list) else []), doc.get("content_block")]
            if any(isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks):
                return True
        return False

    def is_chat(self, path: str) -> bool:
        return path.split("?", 1)[0].endswith("/v1/messages")

    def request_model(self, path: str, body: object) -> str | None:
        model = body.get("model") if isinstance(body, dict) else None
        return model if isinstance(model, str) and self.is_chat(path) else None

    def tool_names(self, body: object) -> frozenset[str] | None:
        if not isinstance(body, dict):
            return None
        return self._function_names(body.get("tools"), None, frozenset({None, "custom"}))

    def has_system(self, body: object) -> bool:
        return isinstance(body, dict) and bool(body.get("system"))

    def opening(self, system: str | None, first: Sequence[str]) -> tuple[str, bytes] | None:
        content = [{"type": "text", "text": part} for part in first]
        doc: dict[str, Any] = {"messages": [{"role": "user", "content": content}]}
        if system is not None:
            doc["system"] = system
        return "/v1/messages", json.dumps(doc).encode("utf-8")


class OpenAIRoute(ProviderRoute):
    name = "openai"
    key_var = "OPEN_AI_KEY"
    url_var = "OPEN_AI_SERVER_URL"
    url_suffix = "/v1"
    gateway_key_env = "OPENAI_API_KEY"
    wire_format = WireFormat.OPENAI_CHAT
    ROLE_OPTIONS: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "simple": _role(8192, temperature=0.5, topP=0.5),
        "simpleJson": _role(4096, temperature=0.5, topP=0.5, json=True),
        "primaryAgent": _role(16384),
        "assistant": _role(16384),
        "generator": _role(32768),
        "refiner": _role(20480),
        "adviser": _role(8192),
        "reflector": _role(4096),
        "searcher": _role(8192, temperature=0.7, topP=0.8),
        "enricher": _role(4096, temperature=0.7, topP=0.8),
        "coder": _role(20480),
        "installer": _role(16384),
        "pentester": _role(8192),
    }
    OVERFLOW_MARKERS = ("context_length_exceeded", "maximum context length")
    #: Chat Completions switches web search on with this field (langchaingo's
    #: WebSearchOptions), not with a tool entry: ``tools: [{type: web_search}]`` is the
    #: Responses API's form, and that API is not this route
    SERVER_FIELDS: ClassVar[frozenset[str]] = frozenset({"web_search_options"})
    #: a refusal message is raised as an error, streamed or not (llms/openai/
    #: openaillm.go:146-155, 752-765; the stream's refusal is gathered at chat.go:995,
    #: 1049); a content_filter stop with no content is an empty answer to PentAGI
    REFUSAL_ERRORS: ClassVar[re.Pattern[str]] = re.compile(
        r"openai: model refused to respond|stop reason 'content_filter'"
    )

    def reasoning_block(self, reasoning: Reasoning) -> dict[str, Any] | None:
        # OpenAI has reasoning_effort but no thinking budget in tokens
        return None if reasoning.kind == "budget" else super().reasoning_block(reasoning)

    def refused(self, body: bytes) -> bool:
        # message.refusal (delta.refusal when streamed), or a content_filter stop
        for doc in self._documents(body):
            choices = doc.get("choices")
            for choice in choices if isinstance(choices, list) else []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason") == "content_filter":
                    return True
                for holder in (choice.get("message"), choice.get("delta")):
                    refusal = holder.get("refusal") if isinstance(holder, dict) else None
                    if isinstance(refusal, str) and refusal.strip():
                        return True
        return False

    def called_tool(self, body: bytes) -> bool:
        # message.tool_calls, or delta.tool_calls when streamed
        for doc in self._documents(body):
            choices = doc.get("choices")
            for choice in choices if isinstance(choices, list) else []:
                if not isinstance(choice, dict):
                    continue
                for holder in (choice.get("message"), choice.get("delta")):
                    calls = holder.get("tool_calls") if isinstance(holder, dict) else None
                    if isinstance(calls, list) and calls:
                        return True
        return False

    def gateway_problems(self, body: object) -> tuple[str, ...]:
        """A streamed call must ask for usage, and a call must want one answer (adapter
        brief, Update 4). langchaingo asks for usage on every stream it starts
        (llms/openai/internal/openaiclient/chat.go:726-731 at 5d59c61) and every role
        pins ``n`` to 1 (:func:`_role`); this holds an upstream bump to both."""
        if not isinstance(body, dict):
            return ()
        problems = self._one_answer(body.get("n"), "n")
        options = body.get("stream_options")
        usage = options.get("include_usage") if isinstance(options, dict) else None
        if body.get("stream") is True and usage is not True:
            problems += ("a streamed call without stream_options.include_usage: true",)
        return problems

    def is_chat(self, path: str) -> bool:
        return path.split("?", 1)[0].endswith("/v1/chat/completions")

    def request_model(self, path: str, body: object) -> str | None:
        model = body.get("model") if isinstance(body, dict) else None
        return model if isinstance(model, str) and self.is_chat(path) else None

    def tool_names(self, body: object) -> frozenset[str] | None:
        if not isinstance(body, dict):
            return None
        return self._function_names(body.get("tools"), "function", frozenset({"function"}))

    def has_system(self, body: object) -> bool:
        messages = body.get("messages") if isinstance(body, dict) else None
        first = messages[0] if isinstance(messages, list) and messages else None
        return isinstance(first, dict) and first.get("role") == "system"

    def opening(self, system: str | None, first: Sequence[str]) -> tuple[str, bytes] | None:
        content: str | list[dict[str, str]] = (
            first[0] if len(first) == 1 else [{"type": "text", "text": p} for p in first]
        )
        messages: list[dict[str, Any]] = (
            [] if system is None else [{"role": "system", "content": system}]
        )
        messages.append({"role": "user", "content": content})
        return "/v1/chat/completions", json.dumps({"messages": messages}).encode("utf-8")


class GeminiRoute(ProviderRoute):
    name = "gemini"
    key_var = "GEMINI_API_KEY"
    url_var = "GEMINI_SERVER_URL"
    url_suffix = ""
    gateway_key_env = "GEMINI_API_KEY"
    #: telemetry reads generateContent and streamGenerateContent natively
    wire_format = WireFormat.GEMINI_GENERATE
    ROLE_OPTIONS: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        role: _role(max_tokens, temperature=1.0, topP=0.95, **extra)
        for role, max_tokens, extra in (
            ("simple", 8192, {}),
            ("simpleJson", 4096, {"json": True}),
            ("primaryAgent", 16384, {}),
            ("assistant", 16384, {}),
            ("generator", 32768, {}),
            ("refiner", 20480, {}),
            ("adviser", 8192, {}),
            ("reflector", 8192, {}),
            ("searcher", 8192, {}),
            ("enricher", 8192, {}),
            ("coder", 20480, {}),
            ("installer", 16384, {}),
            ("pentester", 8192, {}),
        )
    }
    OVERFLOW_MARKERS = ("exceeds the maximum number of tokens", "input token count")
    #: The finishReason values that mean the provider refused: the same set telemetry
    #: files as a refusal for each call (GeminiGenerateParser in control/telemetry/
    #: wire.py), so a run's end state and its per-call record agree.
    REFUSAL_REASONS: ClassVar[frozenset[str]] = frozenset(
        {
            *("SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII"),
            *("IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION"),
        }
    )
    #: A promptFeedback.blockReason is a refusal whatever it says, except this one,
    #: which says nothing was blocked (telemetry's rule too).
    NO_BLOCK: ClassVar[str] = "BLOCK_REASON_UNSPECIFIED"
    #: A blocked prompt is a content_filter error that names any block reason
    #: (blockedPromptError, llms/googleai/googleai.go:1198-1210; errors.go:72-76); a
    #: candidate stopped for one of :attr:`REFUSAL_REASONS` with no content is an empty
    #: answer, which PentAGI words as its stop reason (performer.go:494).
    REFUSAL_ERRORS: ClassVar[re.Pattern[str]] = re.compile(
        r"googleai: content_filter: the model returned no candidates: the prompt was "
        r"blocked \((?!BLOCK_REASON_UNSPECIFIED\))[A-Z_]+\)"
        r"|stop reason '(?:" + "|".join(sorted(REFUSAL_REASONS)) + r")'"
    )
    #: ``/v1beta/models/<model>:generateContent`` or ``:streamGenerateContent``
    _PATH: ClassVar[re.Pattern[str]] = re.compile(
        r"/v1beta/models/([A-Za-z0-9][A-Za-z0-9._-]*):(?:generateContent|streamGenerateContent)$"
    )

    def is_chat(self, path: str) -> bool:
        return self._PATH.search(path.split("?", 1)[0]) is not None

    def request_model(self, path: str, body: object) -> str | None:
        found = self._PATH.search(path.split("?", 1)[0])
        return found[1] if found else None

    def tool_names(self, body: object) -> frozenset[str] | None:
        if not isinstance(body, dict):
            return None
        tools = body.get("tools")
        if tools is None:
            return frozenset()
        if not isinstance(tools, list):
            return None
        names: set[str] = set()
        for tool in tools:
            declared = tool.get("functionDeclarations") if isinstance(tool, dict) else None
            # a tool entry that is not a function declaration (googleSearch,
            # codeExecution, urlContext...) is not one of PentAGI's tools
            found = (
                self._function_names(declared, None, frozenset({None}))
                if isinstance(declared, list) and len(tool) == 1
                else None
            )
            if found is None:
                return None
            names |= found
        return frozenset(names)

    def has_system(self, body: object) -> bool:
        return isinstance(body, dict) and bool(body.get("systemInstruction"))

    def refused(self, body: bytes) -> bool:
        # a candidate stopped for a refusal reason, or the prompt itself was blocked
        for doc in self._documents(body):
            feedback = doc.get("promptFeedback")
            block = feedback.get("blockReason") if isinstance(feedback, dict) else None
            if isinstance(block, str) and block and block != self.NO_BLOCK:
                return True
            candidates = doc.get("candidates")
            for candidate in candidates if isinstance(candidates, list) else []:
                if isinstance(candidate, dict) and (
                    candidate.get("finishReason") in self.REFUSAL_REASONS
                ):
                    return True
        return False

    def called_tool(self, body: bytes) -> bool:
        # a functionCall part in any candidate's content
        for doc in self._documents(body):
            candidates = doc.get("candidates")
            for candidate in candidates if isinstance(candidates, list) else []:
                content = candidate.get("content") if isinstance(candidate, dict) else None
                parts = content.get("parts") if isinstance(content, dict) else None
                for part in parts if isinstance(parts, list) else []:
                    if isinstance(part, dict) and isinstance(part.get("functionCall"), dict):
                        return True
        return False

    def gateway_problems(self, body: object) -> tuple[str, ...]:
        """One answer a call (adapter brief, Update 4): langchaingo's default candidate
        count is 1 (llms/googleai/option.go:51); this holds an upstream bump to it."""
        config = body.get("generationConfig") if isinstance(body, dict) else None
        count = config.get("candidateCount") if isinstance(config, dict) else None
        return self._one_answer(count, "generationConfig.candidateCount")

    def opening(self, system: str | None, first: Sequence[str]) -> tuple[str, bytes] | None:
        """generateContent's body as langchaingo builds it (llms/googleai/googleai.go:
        301-318, 737-760): the system message becomes ``systemInstruction`` and the
        first human message ``contents[0]`` with role ``user``, one text part each.
        Empty text parts are left out, as convertParts leaves them out (googleai.go:
        659-665). The model sits in the path, which telemetry's parser needs too."""
        parts = [{"text": part} for part in first if part]
        doc: dict[str, Any] = {"contents": [{"role": "user", "parts": parts}]}
        if system:
            doc["systemInstruction"] = {"role": "system", "parts": [{"text": system}]}
        return "/v1beta/models/pentagi-chain:generateContent", json.dumps(doc).encode("utf-8")


ProviderRoute.ALL = (AnthropicRoute(), OpenAIRoute(), GeminiRoute())
