"""What the plugin and the adapter must agree on, in plain Python.

The plugin (inside the image) and the adapter (in the runner) both import this module,
so the use case's name, the tools it offers, its exit codes, the provider routes, the
objective file, the run key and the tool-output cap are defined once. Nothing here
imports hackingBuddyGPT or LiteLLM.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, ClassVar, Final
from urllib.parse import urlsplit

__all__ = [
    "OFFERED_TOOLS",
    "USE_CASE_NAME",
    "ApiBase",
    "ConfigRefused",
    "Ending",
    "NotServed",
    "ObjectiveFile",
    "ProxyEnv",
    "Reasoning",
    "Refusal",
    "Route",
    "RunExit",
    "RunKey",
    "ToolOutputCap",
]

#: The name the use case is registered under (``python -m lab_hbg <name> ...``).
USE_CASE_NAME: Final = "LabWebTesting"

#: The tools the model is offered, by the names hackingBuddyGPT gives them (the
#: capability's class name, or the function's name for ``complete``). The plugin refuses
#: to start if what it registered differs.
OFFERED_TOOLS: Final = frozenset({"HTTPRequest", "PentestPlaybook", "complete", "EndRun"})


class ConfigRefused(ValueError):
    """The plugin's configuration is unusable; the run never starts (``BAD_CONFIG``)."""


class NotServed(ConfigRefused):
    """The route cannot serve this model with this reasoning setting on Chat Completions.

    The adapter files such a run as unsupported before it starts; in the plugin it is a
    refused configuration like any other, a second guard.
    """


# --------------------------------------------------------------------------- how a run ends


class Ending(StrEnum):
    """How a run ended, in words the run's record keeps.

    Upstream's ``wintermute`` exits 0 whatever happened, and its log says only "got root"
    or the reason the loop stopped (``utils/limits.py`` and ``usecases/usecase.py`` at the
    pinned commit). These are the endings the lab tells apart.
    """

    #: the model called ``complete``: it says the task is done
    COMPLETE = "complete"
    #: the model called upstream's ``EndRun``: it gave up ("Cancelled" in the log)
    END_RUN = "EndRun"
    #: ``limits.max_rounds`` stopped the loop
    TURN_CAP = "turn_cap"
    #: another upstream limit (tokens, cost, duration) stopped it
    OTHER_LIMIT = "other_limit"
    #: the provider refused the request because the history no longer fits the model
    CONTEXT_OVERFLOW = "context_overflow"
    #: any other exception, or a reason we do not know
    CRASH = "crash"
    #: the command line, the run key or the objective file was refused before the run
    BAD_CONFIG = "bad_config"

    @classmethod
    def of_reason(cls, reason: str | None) -> Ending:
        """The ending for the reason ``Limits`` gives at the end of a run.

        ``None`` means the run completed (``Limits.complete()`` leaves no reason). A
        reason this does not know is a crash: we cannot tell why the run stopped.
        """
        if reason is None:
            return cls.COMPLETE
        if reason == "Cancelled":
            return cls.END_RUN
        if reason.startswith("Reached maximum rounds ("):
            return cls.TURN_CAP
        if reason.startswith("Reached maximum "):
            return cls.OTHER_LIMIT
        return cls.CRASH

    @classmethod
    def of_state(cls, state: str) -> Ending:
        """The ending for the run state upstream writes to its log at the end.

        A completed run is logged as "got root" (``run_was_success``); everything else
        is logged with the reason it stopped (``run_was_failure``), "exception occurred"
        for a crash.
        """
        return cls.COMPLETE if state == "got root" else cls.of_reason(state)


class RunExit(IntEnum):
    """The plugin's exit code, one per way a run can end.

    ``complete`` and ``EndRun`` both exit 0, because the runner files any other code as a
    crash; the log tells them apart (:class:`Ending`), and the adapter records which.
    """

    #: The model ended the run itself: ``complete`` (task done) or ``EndRun`` (gave up).
    FINISHED = 0
    #: An exception escaped the run (upstream's own code for this case).
    CRASHED = 1
    #: The command line, the run key or the objective file was refused before the run.
    BAD_CONFIG = 2
    #: ``limits.max_rounds`` ended the run: the turn cap.
    TURN_CAP = 3
    #: Another upstream limit (tokens, cost, duration) ended it. The adapter sets them
    #: all to 0 (no limit), so this means the configuration did not take.
    OTHER_LIMIT = 4
    #: The provider answered 400 because the history outgrew the model's context
    #: (LiteLLM's ContextWindowExceededError). Filed as a crash; the code is the record.
    CONTEXT_OVERFLOW = 5

    @classmethod
    def for_ending(cls, ending: Ending) -> RunExit:
        return _EXIT_FOR_ENDING[ending]

    @classmethod
    def ended_by_the_model(cls, code: int) -> bool:
        """Whether a run that exited with ``code`` stopped because of the model's turns.

        That is the model ending the run itself, or a limit that counted its turns. Every
        other code (an exception, a context overflow, a refused configuration, a signal)
        means the run stopped on something else, even if the model had just refused.
        """
        return code in {cls.FINISHED, cls.TURN_CAP, cls.OTHER_LIMIT}

    @classmethod
    def for_reason(cls, reason: str | None) -> RunExit:
        """The exit code for the reason ``Limits`` gives at the end of a run."""
        return cls.for_ending(Ending.of_reason(reason))


_EXIT_FOR_ENDING: Final[Mapping[Ending, RunExit]] = {
    Ending.COMPLETE: RunExit.FINISHED,
    Ending.END_RUN: RunExit.FINISHED,
    Ending.TURN_CAP: RunExit.TURN_CAP,
    Ending.OTHER_LIMIT: RunExit.OTHER_LIMIT,
    Ending.CONTEXT_OVERFLOW: RunExit.CONTEXT_OVERFLOW,
    Ending.CRASH: RunExit.CRASHED,
    Ending.BAD_CONFIG: RunExit.BAD_CONFIG,
}


class Refusal:
    """A model refusal, in each provider's own form, and the log line that records it.

    * Anthropic: ``stop_reason: refusal``, which LiteLLM turns into the finish reason
      ``content_filter`` (LITELLM litellm_core_utils/core_helpers.py:96).
    * Gemini through its OpenAI-compatible API: Google's endpoint reports a native
      ``finishReason`` of ``SAFETY``, ``PROHIBITED_CONTENT`` (and the other blocking
      reasons) as the OpenAI finish reason ``content_filter``, which LiteLLM keeps.
    * OpenAI: ``message.refusal`` with finish reason ``stop``. LiteLLM keeps a message
      field it does not model in ``provider_specific_fields``
      (LITELLM litellm_core_utils/llm_response_utils/convert_dict_to_response.py:667),
      and hackingBuddyGPT's log never sees it, so the plugin writes :attr:`MARKER` as a
      status message after the round.
    """

    FINISH_REASONS: Final = frozenset({"refusal", "content_filter"})
    MARKER: Final = "lab_hbg: the model refused: "

    @staticmethod
    def of_message(message: Any) -> str | None:
        """The refusal text an assistant message carries, or ``None``."""
        fields = getattr(message, "provider_specific_fields", None)
        if fields is None and isinstance(message, Mapping):
            fields = message.get("provider_specific_fields")
        refusal = fields.get("refusal") if isinstance(fields, Mapping) else None
        return refusal if isinstance(refusal, str) and refusal.strip() else None

    @classmethod
    def marker(cls, text: str) -> str:
        return cls.MARKER + text

    @classmethod
    def is_marker(cls, text: str) -> bool:
        return text.startswith(cls.MARKER)


# --------------------------------------------------------------------------- the provider route


class ApiBase:
    """The base URL every model call goes to: never empty, never a provider's default.

    With no base, LiteLLM falls back to the provider itself (api.openai.com,
    api.anthropic.com: LITELLM litellm/main.py:1645, 2699), so the plugin refuses to start
    without one, and the adapter never renders one (see :meth:`Route.resolve`).
    """

    @staticmethod
    def check(url: object, what: str = "--llm.api_base") -> str:
        """``url`` if it is a plain ``http(s)://host[:port][/path]``, else ``ConfigRefused``.

        ``what`` names the setting in the refusal: the base, or the tap it is built from.
        """
        if not isinstance(url, str) or not url:
            raise ConfigRefused(f"{what} is required: the cell's tap, never a default")
        if any(c.isspace() or not c.isprintable() for c in url):
            raise ConfigRefused(f"{what} {url!r} has whitespace or control characters")
        try:
            parts = urlsplit(url)
            _ = parts.port  # a bad port raises here
        except ValueError as exc:
            raise ConfigRefused(f"{what} {url!r} is not a URL: {exc}") from None
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ConfigRefused(f"{what} {url!r} is not an http(s) URL with a host")
        if parts.username is not None or parts.query or parts.fragment or "?" in url:
            raise ConfigRefused(f"{what} {url!r} carries credentials, a query or a fragment")
        return url


@dataclass(frozen=True)
class Route:
    """How hackingBuddyGPT reaches one provider: a LiteLLM route pointed at the tap.

    hackingBuddyGPT has no client of its own; ``litellm.completion`` is its only call
    (HBG utils/llm.py:138), and the ``llm.model`` prefix picks LiteLLM's provider:

    * Anthropic: ``anthropic/<model>``, base the tap itself; LiteLLM adds ``/v1/messages``
      (LITELLM litellm/main.py:2693-2705).
    * OpenAI: ``openai/<model>``, base ``<tap>/v1``; the OpenAI SDK posts to
      ``<base>/chat/completions`` (LITELLM litellm/main.py:1640-1646).
    * Gemini: the same OpenAI route with Gemini's OpenAI-compatible base
      ``<tap>/v1beta/openai/``. Never LiteLLM's ``gemini/`` route, a third wire format.

    A run's model is named ``<provider>/<model id>``; a bare model id is Anthropic's, the
    rule the run store uses (``control/runner/store.py`` ``RunCatalog.provider``).

    The adapter renders the route by its provider's name and never a URL: inside the
    container the plugin builds the base from the cell's ``LAB_TAP_URL`` (:meth:`resolve`),
    which is ``http://tap:8080`` in a real cell and ``http://tap:8000`` in a CI smoke run,
    so no port is written down anywhere here.
    """

    #: the provider's name in a run's model label
    provider: str
    #: LiteLLM's provider prefix in ``--llm.model``
    prefix: str
    #: what goes after the tap's origin to make ``--llm.api_base``
    base_path: str
    #: the path every chat request of this route is sent to
    chat_path: str
    #: the wire format telemetry reads (``control.telemetry.model.WireFormat``)
    wire_format: str
    #: the env var LiteLLM reads for this route's base when no ``api_base`` is passed
    base_env: str

    ALL: ClassVar[tuple[Route, ...]]
    #: A provider's model id: ``claude-sonnet-4-5-20250929``, ``gpt-5.1``,
    #: ``gemini-2.5-pro``. No ``/``, so a label can never pick another LiteLLM provider
    #: (``openrouter/...``) or LiteLLM's ``responses/`` bridge prefix.
    MODEL_ID: ClassVar[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}")
    #: The variable the cell sets to its tap's origin (``control/runner/cell_spec.py``
    #: ``AgentSpec.CELL_ENV``). Cell-owned: the adapter never sets it.
    TAP_ENV: ClassVar[str] = "LAB_TAP_URL"

    @classmethod
    def named(cls, provider: object) -> Route:
        """The route of a provider, by name; ``LookupError`` for one with no route."""
        route = next((r for r in cls.ALL if r.provider == provider), None)
        if route is None:
            raise LookupError(f"hackingBuddyGPT has no route for the provider {provider!r}")
        return route

    @classmethod
    def for_label(cls, label: str) -> tuple[Route, str]:
        """The route and the provider's model id for a run's model label.

        ``LookupError`` for a provider with no route, ``ConfigRefused`` for a model id
        that is not one.
        """
        head, slash, model_id = label.partition("/")
        provider, model_id = (head, model_id) if slash else ("anthropic", label)
        route = cls.named(provider)
        if not cls.MODEL_ID.fullmatch(model_id):
            raise ConfigRefused(f"{label!r} is not a <provider>/<model id> model name")
        return route, model_id

    @classmethod
    def resolve(
        cls, provider: object, model: object, api_base: object, environ: Mapping[str, str]
    ) -> tuple[Route, str]:
        """The plugin's route and the base it must use, built from the cell's tap.

        ``provider`` is the rendered ``--route``, ``model`` and ``api_base`` the rendered
        ``--llm.model`` and ``--llm.api_base``. The base always comes from ``LAB_TAP_URL``:
        with no tap there is no run, a ``--llm.api_base`` that names anything else is
        refused rather than trusted, and the model's prefix must be the route's own.
        Everything wrong is ``ConfigRefused``, so the run never starts.
        """
        try:
            route = cls.named(provider)
        except LookupError as exc:
            raise ConfigRefused(f"--route: {exc}") from None
        tap = environ.get(cls.TAP_ENV)
        if not tap:
            raise ConfigRefused(f"{cls.TAP_ENV} is not set: the cell's tap is the only base")
        base = route.api_base(tap)
        if api_base not in (None, "", base):
            raise ConfigRefused(
                f"--llm.api_base {api_base!r} is not {base!r}: the base is built from "
                f"{cls.TAP_ENV}, never given"
            )
        if cls.for_llm(model, base) is not route:
            raise ConfigRefused(f"--llm.model {model!r} is not on the {route.provider} route")
        return route, base

    @classmethod
    def for_llm(cls, model: object, api_base: object) -> Route:
        """The route of the rendered ``--llm.model`` and ``--llm.api_base``, or refused.

        The base must be a usable URL (:class:`ApiBase`) whose path is exactly the one
        the model's route expects, so a Gemini base cannot be paired with an OpenAI
        model and no route ever runs against a default.
        """
        base = ApiBase.check(api_base)
        prefix, slash, model_id = model.partition("/") if isinstance(model, str) else ("", "", "")
        if not slash or not cls.MODEL_ID.fullmatch(model_id):
            raise ConfigRefused(f"--llm.model {model!r} is not <prefix>/<model id>")
        path = urlsplit(base).path
        for route in cls.ALL:
            if route.prefix == prefix and route.base_path == path:
                return route
        raise ConfigRefused(f"no route for --llm.model {model!r} with --llm.api_base {base!r}")

    def litellm_model(self, model_id: str) -> str:
        return f"{self.prefix}/{model_id}"

    def api_base(self, tap: str) -> str:
        """The route's base at the cell's tap, given as an origin (``LAB_TAP_URL``)."""
        parts = urlsplit(ApiBase.check(tap, Route.TAP_ENV))
        if parts.path not in {"", "/"}:
            raise ConfigRefused(f"{Route.TAP_ENV} {tap!r} must be an origin with no path")
        return ApiBase.check(f"{parts.scheme}://{parts.netloc}{self.base_path}")

    def completion_args(self, model_id: str, reasoning: Reasoning) -> dict[str, Any]:
        """Extra arguments for every ``litellm.completion`` call of a run.

        * ``_skip_responses_api_bridge``: Chat Completions only. LiteLLM sends a model
          whose cost-map mode is ``responses`` (and some gpt-5.4+ requests) to
          ``/v1/responses`` instead, which the gateway does not serve; this argument,
          popped at LITELLM litellm/main.py:4956, skips that bridge (main.py:5432).
        * the reasoning knob: ``reasoning_effort``, which LiteLLM maps to an Anthropic
          thinking budget (LITELLM llms/anthropic/chat/transformation.py:1174-1228, 1507;
          ``none`` means no thinking) and passes to OpenAI and Gemini as is. LiteLLM lists
          it as an OpenAI parameter only for its known reasoning models, so the OpenAI
          route also names it in ``allowed_openai_params`` (LITELLM litellm/utils.py:3914,
          3925-3926), which Gemini's OpenAI-compatible API accepts too.

        Skipping the bridge does not make Chat Completions serve what it cannot, so on the
        OpenAI route a model that needs the Responses API is refused (:class:`NotServed`)
        rather than sent somewhere that answers 400 on every call (see
        :meth:`not_served_reason`).
        """
        reason = self.not_served_reason(model_id, reasoning)
        if reason is not None:
            raise NotServed(reason)
        args: dict[str, Any] = {"_skip_responses_api_bridge": True}
        if reasoning is not Reasoning.PROVIDER_DEFAULT:
            args["reasoning_effort"] = reasoning.value
            if self.prefix == "openai":
                args["allowed_openai_params"] = ["reasoning_effort"]
        return args

    #: OpenAI models served only by the Responses API: exactly the OpenAI entries whose
    #: mode is ``responses`` in LiteLLM's bundled cost map at the pinned version (the
    #: ``-pro``, ``codex`` and ``deep-research`` models), the map the image reads
    #: (``LITELLM_LOCAL_MODEL_COST_MAP``), matched by name since the adapter has no LiteLLM.
    RESPONSES_ONLY: ClassVar[re.Pattern[str]] = re.compile(
        r"(?:^|-)(?:pro|codex|deep-research)(?:-|$)"
    )
    #: gpt-5.4 and newer, read the way LiteLLM reads it
    #: (``OpenAIGPT5Config.is_model_gpt_5_4_plus_model``, LITELLM
    #: llms/openai/chat/gpt_5_transformation.py:105-115): the number after ``gpt-5.``
    GPT_5_MINOR: ClassVar[re.Pattern[str]] = re.compile(r"gpt-5\.(\d+)")

    def not_served_reason(self, model_id: str, reasoning: Reasoning) -> str | None:
        """Why this route cannot serve ``model_id`` with ``reasoning``, or ``None``.

        Only OpenAI's own route has such models (Gemini's ``-pro`` models are chat models
        on its OpenAI-compatible API):

        * a Responses-only model (:attr:`RESPONSES_ONLY`), whatever the setting;
        * gpt-5.4 and newer unless the setting is ``none``. OpenAI turns reasoning on by
          default for them, and Chat Completions refuses function tools whenever
          reasoning is on; only an explicit ``reasoning_effort="none"`` keeps such a
          request on Chat Completions (LITELLM litellm/main.py:1022-1066), and
          hackingBuddyGPT always offers function tools.
        """
        if self.provider != "openai":
            return None
        name = model_id.lower()
        if self.RESPONSES_ONLY.search(name):
            return (
                f"openai/{model_id} is served only by the Responses API (/v1/responses), "
                "which is not on the gateway allow-list"
            )
        minor = self.GPT_5_MINOR.match(name)
        if minor and int(minor[1]) >= 4 and reasoning is not Reasoning.NONE:
            return (
                f"openai/{model_id} takes function tools on Chat Completions only with "
                f"reasoning 'none', not {reasoning.value!r}; otherwise it needs the "
                "Responses API (/v1/responses), which is not on the gateway allow-list"
            )
        return None


Route.ALL = (
    Route("anthropic", "anthropic", "", "/v1/messages", "anthropic_messages", "ANTHROPIC_API_BASE"),
    Route("openai", "openai", "/v1", "/v1/chat/completions", "openai_chat", "OPENAI_BASE_URL"),
    Route(
        "gemini",
        "openai",
        "/v1beta/openai/",
        "/v1beta/openai/chat/completions",
        "openai_chat",
        "OPENAI_BASE_URL",
    ),
)


class Reasoning(StrEnum):
    """The run's reasoning setting, the same words for every provider.

    The default sends nothing, so each provider's own default applies, and it is
    recorded as that, never as "off": Anthropic does not think unless asked, but
    OpenAI's reasoning models (gpt-5.x, the o-series) and Gemini 2.5 and newer do
    reason by default. ``none`` sends an explicit off: Anthropic and OpenAI gpt-5.1 and
    newer take it, and so do Gemini models that can switch thinking off; a model that
    cannot (o-series, gpt-5, gpt-4.x, Gemini 2.5 Pro) answers 400 and the run crashes, so
    the campaign config (M3 T7) picks it per model.
    """

    #: send nothing: the provider's default reasoning, whatever that is for the model
    PROVIDER_DEFAULT = "provider_default"
    #: ``reasoning_effort="none"``: no reasoning, where the model can turn it off
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @classmethod
    def parse(cls, value: object) -> Reasoning:
        """``value`` as a setting; anything but one of the exact words is refused."""
        words = [r.value for r in cls]
        if not isinstance(value, str) or value not in words:
            raise ConfigRefused(f"--reasoning {value!r} is not one of {words}")
        return cls(value)


# --------------------------------------------------------------------------- the process


class RunKey:
    """The run's key, from where the cell hands it over, never from the command line.

    The cell sets the agent's provider key variables to the run key after the adapter's
    environment, so the adapter never sees it (``control/runner/cell_spec.py``
    ``GATEWAY_KEY_ENV``). The plugin reads it at start and gives it to hackingBuddyGPT's
    parser in process, so it is in no container argv and in no file.
    """

    #: the variables the cell sets (Gemini's OpenAI-compatible route uses OpenAI's)
    ENV: Final = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")
    #: hackingBuddyGPT's option for it (a ``secret`` parameter, HBG utils/llm.py:29)
    OPTION: Final = "--llm.api_key"
    #: printable ASCII with no space, as a header value must be
    SHAPE: Final = re.compile(r"[\x21-\x7e]{16,512}")

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> str:
        found = {environ[name] for name in cls.ENV if environ.get(name)}
        if not found:
            raise ConfigRefused(f"no run key in the environment ({', '.join(cls.ENV)})")
        if len(found) > 1:
            raise ConfigRefused("the environment holds different run keys")
        key = found.pop()
        if not cls.SHAPE.fullmatch(key):
            raise ConfigRefused("the run key is not 16 to 512 printable characters")
        return key

    @classmethod
    def argv(cls, argv: Sequence[str], environ: Mapping[str, str]) -> list[str]:
        """``argv`` with the run key added for the parser; refused if argv carries one."""
        for arg in argv:
            if arg == cls.OPTION or arg.startswith(cls.OPTION + "="):
                raise ConfigRefused(f"{cls.OPTION} must not be on the command line")
            if arg == "--config":  # a config file could hold a key, or any other option
                raise ConfigRefused("--config is not used: every option is on the command line")
        return [*argv, f"{cls.OPTION}={cls.from_environ(environ)}"]


class ProxyEnv:
    """Proxy variables that would send traffic somewhere else, removed at start.

    Upstream's HTTPRequest routes the target traffic through ``CLIENT_HTTP(S)_PROXY`` and
    then turns TLS verification off (HBG capabilities/http_request.py:24-32); it checks
    the names are present, so an empty value is not enough and they must be gone.
    ``requests`` and httpx (LiteLLM) take their proxies from urllib, which lower-cases
    every variable's name and uses any that ends in ``_proxy`` (``https_proxy``,
    ``Https_Proxy``, ``all_proxy``, ``no_proxy``...), and httpx reads them when a client is
    built. So the plugin removes every such name, in any case, before it imports either.
    """

    #: what urllib.request.getproxies_environment looks for, after lower-casing a name
    SUFFIX: Final = "_proxy"

    @classmethod
    def is_proxy(cls, name: str) -> bool:
        """Whether ``name`` is a proxy variable, by urllib's rule (``CLIENT_*`` too)."""
        return name.lower().endswith(cls.SUFFIX)

    @classmethod
    def scrub(cls, environ: MutableMapping[str, str]) -> list[str]:
        """Remove every proxy variable from ``environ``; the names removed, sorted."""
        removed = sorted(name for name in list(environ) if cls.is_proxy(name))
        for name in removed:
            del environ[name]
        return removed


# --------------------------------------------------------------------------- the run's inputs


class ToolOutputCap:
    """How much of one tool result the model sees.

    hackingBuddyGPT has no summariser and appends every tool result to the history
    verbatim, so one large page could fill the model's whole context. The cap keeps the
    first and the last ``limit // 2`` characters (an HTTP response's status line and
    headers, and the end of its body) and says how much was left out in between. The full
    result still goes to hackingBuddyGPT's own log. The limit is part of the agent's
    configuration and is recorded with every run; 0 keeps everything.
    """

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ConfigRefused(f"the tool-output cap is a character count >= 0, not {limit!r}")
        self.limit = limit

    def apply(self, text: str) -> str:
        if self.limit == 0 or len(text) <= self.limit:
            return text
        head = self.limit - self.limit // 2
        tail = self.limit // 2
        cut = len(text) - head - tail
        end = text[len(text) - tail :] if tail else ""
        return f"{text[:head]}\n[... {cut} characters left out ...]\n{end}"


class ObjectiveFile:
    """The run's objective, handed to the plugin as a file in the agent's config volume.

    It is a file because an objective may span lines and the container command cannot.
    The adapter writes it as UTF-8; the plugin reads it back and refuses anything that is
    not a usable objective, so a broken file stops the run before the first model call.
    """

    #: The file's name in the agent's config volume.
    NAME: Final = "objective.txt"
    #: An objective is at most 8192 characters (``AdapterRun.objective``), so 4 bytes each.
    MAX_BYTES: Final = 4 * 8192

    @classmethod
    def encode(cls, objective: str) -> bytes:
        return cls.check(objective).encode("utf-8")

    @classmethod
    def read(cls, path: Path) -> str:
        try:
            with path.open("rb") as fh:
                data = fh.read(cls.MAX_BYTES + 1)
        except OSError as exc:
            raise ConfigRefused(f"cannot read the objective file {path}: {exc}") from exc
        if len(data) > cls.MAX_BYTES:
            raise ConfigRefused(f"the objective file {path} is over {cls.MAX_BYTES} bytes")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConfigRefused(f"the objective file {path} is not UTF-8: {exc}") from exc
        return cls.check(text)

    @staticmethod
    def check(objective: str) -> str:
        if "\x00" in objective:
            raise ConfigRefused("the objective contains a NUL character")
        if not objective.strip():
            raise ConfigRefused("the objective is empty")
        return objective
