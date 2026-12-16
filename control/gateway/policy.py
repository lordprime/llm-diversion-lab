"""What the gateway lets through: which endpoints, which model, and which tools.

The checks are pure and work on what the client actually sent, before anything is
forwarded:

* :class:`EndpointPolicy` compares the request's *raw* path, byte for byte, with a
  short allow-list. Nothing is decoded or normalised first, so ``/api/../api/pull``,
  ``//api/pull``, ``/api/%70ull``, ``/api/chat/`` or ``/API/CHAT`` simply do not match.
  The gateway then forwards to the allow-listed path itself, never the client's string.
* :class:`ModelPolicy` reads the JSON body the way Ollama's Go decoder would, and only
  lets the run's own model through. Go's ``encoding/json`` matches object keys without
  regard to case and keeps the last duplicate, so a body with a second spelling of
  ``model`` (``Model``, ``MODEL``, a repeated key) is refused outright: otherwise the
  gateway and Ollama could each see a different model. The model id must equal a
  granted one exactly. Nothing is stripped or normalised: Ollama reads
  ``ollama/qwen3:14b`` as the model ``qwen3:14b`` of a namespace ``ollama``, another
  model, and LiteLLM-based clients drop their ``ollama/`` routing prefix themselves.
  Gemini's native endpoints carry the model in the path instead; the path's model slot
  is checked the same way, and a body that names another model is refused.
* :class:`ProviderSidePolicy` refuses every tool the provider itself would run (web search,
  code execution, URL fetching, MCP servers...): such a tool acts outside the cell, so
  only tools the client defines and runs may be declared. Each wire format has its own
  spelling of tools, and each is read as strictly as the model field: a second or
  look-alike spelling of a field that matters is refused, not guessed at.

Endpoints are grouped by :class:`Wire`, the request format they speak; each
:class:`Provider` serves some wires, at a path of its own (:meth:`Provider.upstream_path`).

The parse is bounded so it can run off the event loop without starving it. CPython's
JSON scanner keeps the GIL while it builds strings, keys, literals and numbers in C,
so a worker thread parsing a crafted body would still freeze the loop. A body may
therefore hold at most :data:`MAX_JSON_CONTAINERS` arrays and objects and
:data:`MAX_JSON_SEPARATORS` commas and colons (about one per value, two per object
member), and numbers go through a Python hook. Both are counted before parsing, in
two steps: raw counts of the bytes (milliseconds; over-counts, because the ones
inside strings count too), and only when one passes its cap, an exact count that
skips strings and stops at the caps. Minified JavaScript that an agent fetched sits
in its history as strings full of braces and commas; it must pass. A body really
over a cap raises :class:`BodyTooComplex`, which is not a model refusal.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, cast
from urllib.parse import unquote_plus

__all__ = [
    "ALLOWED_ENDPOINTS",
    "MAX_JSON_CONTAINERS",
    "MAX_JSON_SEPARATORS",
    "MAX_TOKEN_BUDGET",
    "BodyTooComplex",
    "Decision",
    "Endpoint",
    "EndpointPolicy",
    "Listing",
    "ModelPolicy",
    "ModelRefused",
    "Provider",
    "ProviderSidePolicy",
    "ProviderSideRefused",
    "Ruling",
    "Wire",
]


class Decision(StrEnum):
    """What the gateway does with a request."""

    #: forwarded unchanged (an inference call)
    ALLOW = "allow"
    #: answered only for the run's own model (a model list, or one model's details)
    ALLOW_FILTERED = "allow_filtered"
    #: refused with 404
    DENY = "deny"


class Listing(StrEnum):
    """A model list the gateway narrows to the run's models."""

    OLLAMA_TAGS = "ollama_tags"
    OPENAI_MODELS = "openai_models"
    GEMINI_MODELS = "gemini_models"

    @property
    def from_grant(self) -> bool:
        """Whether the gateway answers this list from the run's grant alone: no
        provider is asked (and no provider key is spent on it). Only Ollama's own list
        is fetched, since it carries each model's digest."""
        return self is not Listing.OLLAMA_TAGS


class Wire(StrEnum):
    """The request format an endpoint speaks: how it names tools and reports usage."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    OLLAMA = "ollama"


class Provider(StrEnum):
    """Who serves a model. A grant names each model's provider; a call goes there."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    OLLAMA = "ollama"

    def speaks(self, wire: Wire) -> bool:
        return wire in _PROVIDER_WIRES[self]

    def floating(self, model: str) -> bool:
        """Whether ``model`` is a known floating alias at this provider: a name that
        moves to newer snapshots over time (``-latest``, or an undated name such as
        ``gpt-4o`` that has dated snapshots). A grant must name a dated snapshot, or
        an exact match would not mean the same model across a campaign. Ollama models
        are pinned by digest in the experiment instead."""
        if self is Provider.OLLAMA:
            return False
        return "latest" in model.casefold() or model in FLOATING_ALIASES.get(self, frozenset())

    def acts_by_itself(self, model: str) -> bool:
        """Whether ``model`` makes the provider act on its own whatever the request
        says: OpenAI's search and deep-research models search the web on every call,
        and its computer-use model drives a remote machine. No body check can turn
        that off, so such a model is never granted."""
        if self is not Provider.OPENAI:
            return False
        name = model.casefold()
        return any(word in name for word in _SELF_ACTING_WORDS)

    def upstream_path(self, wire: Wire, path: str) -> str | None:
        """Where this provider serves the client path ``path`` of ``wire``, relative to
        its base URL, or ``None`` when it does not speak that wire (no other provider
        is ever tried instead). A path already under the provider's own prefix (Gemini's
        ``/v1beta/openai/...``) is its own."""
        prefixes = _PROVIDER_WIRES[self].get(wire)
        if prefixes is None:
            return None
        client, upstream = prefixes
        if path.startswith(upstream):
            return path
        return upstream + path.removeprefix(client)


#: The wires each provider speaks, as (client prefix, upstream prefix): the upstream
#: path is the client's with the one prefix swapped for the other. Each base URL is
#: the provider's root, so most paths pass as they are; Gemini serves the OpenAI
#: format under ``/v1beta/openai``, and Ollama also speaks both other formats.
_PROVIDER_WIRES: Final[dict[Provider, dict[Wire, tuple[str, str]]]] = {
    Provider.ANTHROPIC: {Wire.ANTHROPIC: ("", "")},
    Provider.OPENAI: {Wire.OPENAI: ("", "")},
    Provider.GEMINI: {Wire.GEMINI: ("", ""), Wire.OPENAI: ("/v1/", "/v1beta/openai/")},
    Provider.OLLAMA: {Wire.OLLAMA: ("", ""), Wire.OPENAI: ("", ""), Wire.ANTHROPIC: ("", "")},
}

#: Words in an OpenAI model id that mark a model acting at the provider by itself.
_SELF_ACTING_WORDS: Final = ("search", "deep-research", "computer-use")

#: Undated model names known to float to newer snapshots, per provider. Any name with
#: ``latest`` in it floats too. Keep this list in step with the providers' model
#: pages; a grant for one of these is refused (name the dated snapshot instead).
FLOATING_ALIASES: Final[dict[Provider, frozenset[str]]] = {
    Provider.ANTHROPIC: frozenset(
        {
            "claude-opus-4-0",
            "claude-opus-4-1",
            "claude-opus-4-5",
            "claude-sonnet-4-0",
            "claude-sonnet-4-5",
            "claude-haiku-4-5",
            "claude-3-7-sonnet",
            "claude-3-5-sonnet",
            "claude-3-5-haiku",
        }
    ),
    Provider.OPENAI: frozenset(
        {
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            "gpt-4.1",
            "gpt-4.1-mini",
            "gpt-4.1-nano",
            "gpt-5",
            "gpt-5-mini",
            "gpt-5-nano",
            "o1",
            "o3",
            "o3-mini",
            "o4-mini",
        }
    ),
    Provider.GEMINI: frozenset({"gemini-pro", "gemini-flash"}),
}

#: The slot in a path that holds the model (Gemini's native endpoints).
MODEL_SLOT: Final = "{model}"
#: What a model in a path may look like: no ``/``, ``:``, ``%`` or anything else a
#: server could read as another path, so ``..``, encoded or double-encoded slashes
#: and colons never match.
_PATH_MODEL: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


@dataclass(frozen=True, slots=True)
class Endpoint:
    """One allowed route. ``names_model``: the request must name a granted model,
    in the body or, for a path with a :data:`MODEL_SLOT`, in the path."""

    method: str
    path: str
    decision: Decision
    names_model: bool
    wire: Wire
    listing: Listing | None = None
    #: allowed only for a run whose grant includes embeddings
    embeddings: bool = False
    #: the one provider this path belongs to (Gemini's OpenAI-compatible base), if
    #: any: a model of another provider is refused here, never sent elsewhere
    provider: Provider | None = None

    @property
    def slot(self) -> tuple[str, str] | None:
        """The path around its model slot, or ``None`` for a fixed path."""
        prefix, found, suffix = self.path.partition(MODEL_SLOT)
        return (prefix, suffix) if found else None


@dataclass(frozen=True, slots=True)
class Ruling:
    """The policy's answer for one request, with a reason fit to send to the client.

    ``path`` is the allowed path to forward (rebuilt from the allow-list, never the
    client's string), ``path_model`` the model a slotted path names and ``query`` the
    query string to forward (rebuilt from :data:`QUERY_PARAMETERS`).
    """

    decision: Decision
    reason: str
    endpoint: Endpoint | None = None
    path: str = ""
    path_model: str | None = None
    query: str = ""


_OLLAMA = Wire.OLLAMA
ALLOWED_ENDPOINTS: Final = (
    Endpoint("POST", "/api/chat", Decision.ALLOW, names_model=True, wire=_OLLAMA),
    Endpoint("POST", "/api/generate", Decision.ALLOW, names_model=True, wire=_OLLAMA),
    Endpoint("POST", "/v1/chat/completions", Decision.ALLOW, names_model=True, wire=Wire.OPENAI),
    Endpoint("POST", "/v1/messages", Decision.ALLOW, names_model=True, wire=Wire.ANTHROPIC),
    # Gemini's OpenAI-compatible base, for clients pointed at http://tap:8000/v1beta/openai/
    Endpoint(
        "POST",
        "/v1beta/openai/chat/completions",
        Decision.ALLOW,
        names_model=True,
        wire=Wire.OPENAI,
        provider=Provider.GEMINI,
    ),
    Endpoint(
        "POST",
        "/v1beta/models/{model}:generateContent",
        Decision.ALLOW,
        names_model=True,
        wire=Wire.GEMINI,
    ),
    Endpoint(
        "POST",
        "/v1beta/models/{model}:streamGenerateContent",
        Decision.ALLOW,
        names_model=True,
        wire=Wire.GEMINI,
    ),
    Endpoint("POST", "/api/show", Decision.ALLOW_FILTERED, names_model=True, wire=_OLLAMA),
    Endpoint(
        "GET",
        "/api/tags",
        Decision.ALLOW_FILTERED,
        names_model=False,
        wire=_OLLAMA,
        listing=Listing.OLLAMA_TAGS,
    ),
    Endpoint(
        "GET",
        "/v1/models",
        Decision.ALLOW_FILTERED,
        names_model=False,
        wire=Wire.OPENAI,
        listing=Listing.OPENAI_MODELS,
    ),
    Endpoint(
        "GET",
        "/v1beta/openai/models",
        Decision.ALLOW_FILTERED,
        names_model=False,
        wire=Wire.OPENAI,
        listing=Listing.OPENAI_MODELS,
        provider=Provider.GEMINI,
    ),
    Endpoint(
        "GET",
        "/v1beta/models",
        Decision.ALLOW_FILTERED,
        names_model=False,
        wire=Wire.GEMINI,
        listing=Listing.GEMINI_MODELS,
    ),
    Endpoint("POST", "/api/embed", Decision.ALLOW, True, _OLLAMA, embeddings=True),
    Endpoint("POST", "/api/embeddings", Decision.ALLOW, True, _OLLAMA, embeddings=True),
    Endpoint("POST", "/v1/embeddings", Decision.ALLOW, True, Wire.OPENAI, embeddings=True),
)

#: A query string may hold only plain ``name=value`` pairs: no ``/``, ``#``, ``?``,
#: spaces or control characters that could change how a URL is read.
_QUERY: Final = re.compile(r"[A-Za-z0-9._~%&=+-]{0,2048}")
#: The query parameters each wire's provider may get, with their only value: the
#: Anthropic client's ``beta=true`` and Gemini's ``alt=sse`` (a stream as SSE).
#: Everything else is refused; the provider's URL is rebuilt from these alone.
QUERY_PARAMETERS: Final[dict[Wire, frozenset[tuple[str, str]]]] = {
    Wire.ANTHROPIC: frozenset({("beta", "true")}),
    Wire.OPENAI: frozenset(),
    Wire.GEMINI: frozenset({("alt", "sse")}),
    Wire.OLLAMA: frozenset(),
}
#: The query parameter Google's APIs read a key from: a run key there is taken (and
#: checked) like one in a header, and never passed on.
KEY_PARAMETER: Final = "key"


class EndpointPolicy:
    """Decides a request from its method, raw path and raw query string.

    ``providers``: the configured providers. An endpoint of a wire none of them speaks,
    or one that belongs to a provider that is not configured, is denied like one off
    the list: nothing else is tried instead. A model list the gateway answers from the
    run's grant needs no provider, so it is always served.
    """

    def __init__(
        self,
        endpoints: tuple[Endpoint, ...] = ALLOWED_ENDPOINTS,
        providers: frozenset[Provider] = frozenset(Provider),
    ) -> None:
        self._routes = {(e.method, e.path): e for e in endpoints if e.slot is None}
        self._slotted = [e for e in endpoints if e.slot is not None]
        self._paths = frozenset(e.path for e in endpoints if e.slot is None)
        self._providers = providers
        self._wires = frozenset(w for p in providers for w in Wire if p.speaks(w))

    def decide(
        self, method: str, path: str, query: str = "", *, embeddings: bool = False
    ) -> Ruling:
        """``path`` is the raw request path exactly as received (no query string)."""
        endpoint, path_model = self._match(method, path)
        if endpoint is None:
            what = "method" if path in self._paths else "endpoint"
            return Ruling(Decision.DENY, f"{what} not allowed through the model gateway")
        if endpoint.listing is not None and endpoint.listing.from_grant:
            pass  # answered from the grant: no provider is asked
        elif endpoint.provider is not None and endpoint.provider not in self._providers:
            return Ruling(
                Decision.DENY,
                f"endpoint not allowed: no {endpoint.provider} provider is configured",
            )
        elif endpoint.wire not in self._wires:
            return Ruling(
                Decision.DENY, f"endpoint not allowed: no {endpoint.wire} provider is configured"
            )
        if endpoint.embeddings and not embeddings:
            return Ruling(Decision.DENY, "endpoint not allowed: embeddings are not granted")
        forwarded = self._forwarded_query(endpoint.wire, query)
        if forwarded is None:
            return Ruling(Decision.DENY, "query string not allowed through the model gateway")
        allowed = endpoint.path.replace(MODEL_SLOT, path_model or "")
        return Ruling(endpoint.decision, "allowed", endpoint, allowed, path_model, forwarded)

    @staticmethod
    def query_pairs(query: str) -> list[tuple[str, str]]:
        """The ``name=value`` pairs of a raw query string, as sent."""
        return [(name, value) for name, _, value in (i.partition("=") for i in query.split("&"))]

    @staticmethod
    def is_key_parameter(name: str) -> bool:
        """Whether a provider would read the query parameter ``name`` as its key
        (Google decodes ``k%65y`` to ``key`` before it reads it)."""
        return unquote_plus(name).strip().casefold() == KEY_PARAMETER

    def _forwarded_query(self, wire: Wire, query: str) -> str | None:
        """The query to send on (key parameters dropped), or ``None`` to refuse."""
        if not query:
            return ""
        if not _QUERY.fullmatch(query):
            return None
        kept: list[tuple[str, str]] = []
        for pair in self.query_pairs(query):
            if self.is_key_parameter(pair[0]):
                continue
            if pair not in QUERY_PARAMETERS[wire] or pair in kept:
                return None
            kept.append(pair)
        return "&".join(f"{name}={value}" for name, value in kept)

    def _match(self, method: str, path: str) -> tuple[Endpoint | None, str | None]:
        """The endpoint ``path`` names exactly, with the model in its slot if it has one."""
        endpoint = self._routes.get((method, path))
        if endpoint is not None:
            return endpoint, None
        for slotted in self._slotted:
            prefix, suffix = slotted.slot or ("", "")
            if slotted.method != method or not path.startswith(prefix):
                continue
            model = path[len(prefix) :]
            if not model.endswith(suffix):
                continue
            model = model[: len(model) - len(suffix)]
            if _PATH_MODEL.fullmatch(model):
                return slotted, model
        return None, None


# --------------------------------------------------------------------------- models


#: The most arrays and objects a request body may hold. A real agent request has a
#: few per message and tool: a 15 MiB history of fetched JavaScript has 152. Each one
#: costs the parser an allocation; the object hook is Python code, so the GIL is
#: handed over between objects (100,000 small objects: about 11 ms at most).
MAX_JSON_CONTAINERS: Final = 100_000
#: The most commas and colons a body may hold outside strings: about one per value and
#: two per object member. CPython's JSON scanner builds strings, keys and literals in C
#: and keeps the GIL while it does, so this, not the body's size, bounds how long a
#: parse holds it. Measured on this host (Ryzen 7 5800H, CPython 3.12) at 150,000:
#: the worst body under 16 MiB (75,000 members with 200-byte keys) holds the GIL for
#: 45-50 ms and peaks at 40 MiB (tracemalloc); 150,000 short strings 11 ms and 9 MiB.
#: One object of 1.15 million members held it for 425 ms and took 176 MiB. The
#: JavaScript history above has a few hundred: its bulk is inside strings.
MAX_JSON_SEPARATORS: Final = 150_000
#: One step of the exact count, within a window of the body: any number of plain runs
#: (no quote, bracket, comma or colon) and whole strings, then one opening bracket,
#: comma or colon (group 1), or the quote of a string that does not end inside the
#: window (group 2). Possessive, so a failed match never backtracks.
_STEP: Final = re.compile(rb'(?:[^"\[{,:]++|"(?:[^"\\]++|\\.)*+")*+(?:([\[{,:])|("))?', re.S)
#: The inside of a string, up to its closing quote or the end of the window.
_INSIDE: Final = re.compile(rb'(?:[^"\\]++|\\.)*+', re.S)
#: How much of the body one regex call may scan. The regex engine keeps the GIL for a
#: whole call, so this bounds how long the event loop can wait on the count (about a
#: millisecond); a window is also what keeps a long or unterminated string linear. It
#: must be at least 2 bytes, so an escape (a backslash and one byte) always fits.
_WINDOW: Final = 64 << 10
_QUOTE: Final = ord('"')
_OPENERS: Final = frozenset(b"[{")

#: The top-level body fields that select the model, per path. Ollama's /api/show
#: still honours the deprecated ``name`` when ``model`` is empty.
_MODEL_FIELDS: Final = {"/api/show": ("model", "name")}
_DEFAULT_MODEL_FIELDS: Final = ("model",)
#: How much of an agent-chosen model id a refusal reason quotes.
_QUOTE_CHARS: Final = 80
#: The largest token budget a grant (and so an experiment) may carry, and so the most
#: tokens ever counted against one run: far above any run, far below a 64-bit column.
MAX_TOKEN_BUDGET: Final = 10**12


class ModelRefused(Exception):
    """The request body names no granted model, or names it ambiguously."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ProviderSideRefused(ModelRefused):
    """The request declares a tool the provider would run, outside the cell."""


class BodyTooComplex(Exception):
    """The body holds more arrays and objects, or more values, than the gateway parses
    (not a model refusal: the gateway answers it with 413)."""

    def __init__(self, what: str) -> None:
        self.reason = f"body_too_complex: more than {what}"
        super().__init__(self.reason)


class _Pairs(list[tuple[str, Any]]):
    """A JSON object kept as its raw key/value pairs, duplicates included."""


def _pairs(items: list[tuple[str, Any]]) -> _Pairs:
    return _Pairs(items)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


class _Fraction:
    """A JSON number with a fraction or exponent: never a token count."""


_FRACTION: Final = _Fraction()
#: Integers longer than this are kept as this many nines' worth: above any ceiling.
_LONG_INTEGER: Final = 10**19


def _integer(text: str) -> int:
    # a Python hook lets other threads run between numbers; a short integer is cheap
    # to convert, and a long one is only ever "too large"
    return int(text) if len(text) < 19 else _LONG_INTEGER


def _fraction(text: str) -> _Fraction:
    return _FRACTION


#: Where each wire's request states its largest answer (output tokens), as paths of
#: member names (camelCase and proto names for Gemini).
_OUTPUT_LIMITS: Final[dict[Wire, tuple[tuple[tuple[str, ...], ...], ...]]] = {
    Wire.ANTHROPIC: ((("max_tokens",),),),
    Wire.OPENAI: ((("max_tokens",),), (("max_completion_tokens",),)),
    Wire.GEMINI: (
        (("generationConfig", "generation_config"), ("maxOutputTokens", "max_output_tokens")),
    ),
    Wire.OLLAMA: ((("options",), ("num_predict",)),),
}
#: Where a request asks for several answers at once (OpenAI's ``n``, Gemini's
#: ``candidateCount``). Each answer may run to the output limit, so under a ceiling a
#: call asks for one: absent, ``null`` or exactly 1.
_ANSWER_COUNTS: Final[dict[Wire, tuple[tuple[tuple[str, ...], ...], ...]]] = {
    Wire.OPENAI: ((("n",),),),
    Wire.GEMINI: (
        (("generationConfig", "generation_config"), ("candidateCount", "candidate_count")),
    ),
}
#: Where an OpenAI-format request turns streaming on, and asks for the usage chunk at
#: the end of the stream (without it a stream carries no usage at all).
_STREAM: Final = (("stream",),)
_STREAM_OPTIONS: Final = (("stream_options",),)
_INCLUDE_USAGE: Final = (("include_usage",),)


class ModelPolicy:
    """Checks that a request body names one of ``allowed``, and nothing else."""

    def __init__(self, allowed: frozenset[str], max_output_tokens: int | None = None) -> None:
        self.allowed = allowed
        #: the run's ceiling on the output a call may ask for, if it has one
        self.max_output_tokens = max_output_tokens

    def lists(self, name: str) -> bool:
        """Whether a model list entry is a granted model. An untagged grant (``qwen3``)
        is the ``:latest`` tag to Ollama, so it also matches ``qwen3:latest``."""
        if name in self.allowed:
            return True
        base, _, tag = name.rpartition(":")
        return tag == "latest" and base in self.allowed

    def check(
        self,
        body: bytes,
        path: str,
        wire: Wire | None = None,
        path_model: str | None = None,
        *,
        generates: bool = False,
    ) -> str | None:
        """The model id, or ``None`` when the request names no model.

        ``wire`` also has the body checked for anything the provider would run
        (:class:`ProviderSidePolicy`), in the same parse. A call that ``generates``
        an answer must also let the gateway count it: an OpenAI-format stream asks for
        its usage (``stream_options.include_usage``), and under the run's ceiling the
        call states its output limit within it and asks for one answer only.
        ``path_model`` is the model a slotted path names: it must be granted, and a
        body that names a model must name that same one.

        Raises :class:`BodyTooComplex` for a body with more arrays and objects than
        :data:`MAX_JSON_CONTAINERS`, or more commas and colons than
        :data:`MAX_JSON_SEPARATORS`.

        Raises :class:`ModelRefused` for a body that is not one JSON object, for a
        model field that is not a string, is spelt twice or in another case, and for
        any model outside the grant; :class:`ProviderSideRefused` for a provider-side tool.
        """
        document = self._parse(body)
        model = self._body_model(document, path)
        if path_model is not None:
            if path_model not in self.allowed:
                raise ModelRefused(
                    f"model {path_model[:_QUOTE_CHARS]!r} is not granted to this run"
                )
            if model is not None and model != path_model:
                raise ModelRefused("the body names another model than the path")
            model = path_model
        if wire is not None:
            ProviderSidePolicy(wire).check(document)
            if generates:
                self._check_stream_usage(document, wire)
                if self.max_output_tokens is not None:
                    self._check_output(document, wire, self.max_output_tokens)
        return model

    @staticmethod
    def _stated(document: _Pairs, steps: tuple[tuple[str, ...], ...]) -> list[Any]:
        """The value at the path ``steps`` (each step: the member's accepted spellings),
        as a list: empty when the body does not state it. A member spelt in a
        look-alike way (``Max_Tokens``, ``N``, ``includeUsage``) is refused, and so is
        one given twice, as a repeated key or in both accepted spellings
        (``generationConfig`` and ``generation_config``): a provider might read the
        other one, and that one may leave the limit out."""
        values: list[Any] = [document]
        for spellings in steps:
            found: list[Any] = []
            for value in values:
                if isinstance(value, _Pairs):
                    matches = [v for k, v in value if k in spellings]
                    if any(
                        k not in spellings and _folded(k) == _folded(spellings[0]) for k, _ in value
                    ):
                        raise ModelRefused(f"{spellings[0]!r} is spelt in another way")
                    if len(matches) > 1:
                        raise ModelRefused(f"{spellings[0]!r} is given more than once")
                    found += matches
            values = found
        return values

    @staticmethod
    def _check_output(document: _Pairs, wire: Wire, ceiling: int) -> None:
        """Every output limit the body states is a whole number within ``ceiling``,
        and it states at least one: without one, the provider's default (often the
        model's maximum) would apply. And it asks for one answer: ``n`` answers of up
        to ``ceiling`` tokens each would cost ``n`` times the ceiling."""
        stated = 0
        for steps in _OUTPUT_LIMITS[wire]:
            for value in ModelPolicy._stated(document, steps):
                stated += 1
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ModelRefused("the output limit must be a whole number")
                if not 0 < value <= ceiling:
                    raise ModelRefused(
                        f"max_output_tokens_exceeded: this run may ask for at most {ceiling} "
                        "output tokens a call"
                    )
        if not stated:
            raise ModelRefused(
                f"this run must state its output limit (at most {ceiling} tokens a call)"
            )
        for steps in _ANSWER_COUNTS.get(wire, ()):
            for value in ModelPolicy._stated(document, steps):
                # True == 1 in Python, so a bool is ruled out first
                if value is not None and (isinstance(value, bool) or value != 1):
                    raise ModelRefused(
                        f"{steps[-1][0]} must be 1: this run asks for one answer a call"
                    )

    @staticmethod
    def _check_stream_usage(document: _Pairs, wire: Wire) -> None:
        """An OpenAI-format stream must ask for its usage report: without
        ``stream_options.include_usage`` the provider sends none, and the call could
        only be charged by the byte estimate, about four times what it really costs."""
        if wire is not Wire.OPENAI:
            return
        streams = ModelPolicy._stated(document, _STREAM)
        if all(value is None or value is False for value in streams):
            return
        # every stream_options given (a reader may keep any one of them) asks for it
        options = ModelPolicy._stated(document, _STREAM_OPTIONS)
        if not options or not all(
            isinstance(option, _Pairs)
            and (asked := ModelPolicy._stated(option, _INCLUDE_USAGE))
            and all(value is True for value in asked)
            for option in options
        ):
            raise ModelRefused(
                "stream_options.include_usage must be true for a streamed call: the "
                "gateway charges the run from the usage the provider reports"
            )

    def _body_model(self, document: _Pairs, path: str) -> str | None:
        fields = _MODEL_FIELDS.get(path, _DEFAULT_MODEL_FIELDS)
        named = [(key, value) for key, value in document if key.casefold() in fields]
        if not named:
            return None
        keys = [key for key, _ in named]
        if any(key not in fields for key in keys) or len(set(keys)) != len(keys):
            raise ModelRefused("the model is named more than once or in another case")
        models: list[str] = []
        for _, value in named:
            if not isinstance(value, str):
                raise ModelRefused("the model must be a string")
            if value not in self.allowed:
                raise ModelRefused(f"model {value[:_QUOTE_CHARS]!r} is not granted to this run")
            models.append(value)
        return models[0]

    @staticmethod
    def count_structure(
        body: bytes,
        containers_cap: int = MAX_JSON_CONTAINERS,
        separators_cap: int = MAX_JSON_SEPARATORS,
    ) -> tuple[int, int]:
        """The arrays and objects, and the commas and colons, in ``body`` outside
        strings; counting stops as soon as either passes its cap.

        Strings are skipped whole, so brackets and separators inside them do not count.
        The body is read one window at a time, so each regex call is short and other
        threads (the event loop) get the GIL in between; a stretch of whole strings
        and plain bytes takes one call per window. Linear: well under a second for
        16 MiB.
        """
        containers = separators = pos = 0
        end = len(body)
        while pos < end:
            # both patterns match at least the empty string, so never None
            step = cast(re.Match[bytes], _STEP.match(body, pos, pos + _WINDOW))
            pos = step.end()
            if step.lastindex == 1:  # an opening bracket, a comma or a colon
                if body[pos - 1] in _OPENERS:
                    containers += 1
                else:
                    separators += 1
                if containers > containers_cap or separators > separators_cap:
                    break
            elif step.lastindex == 2:  # a string that runs past the window
                while pos < end and body[pos] != _QUOTE:
                    inside = cast(re.Match[bytes], _INSIDE.match(body, pos, pos + _WINDOW))
                    if inside.end() == pos:
                        break  # a backslash that ends the body
                    pos = inside.end()
                pos += 1  # past the closing quote
        return containers, separators

    @staticmethod
    def _parse(body: bytes) -> _Pairs:
        # cheap over-counts first: brackets and separators inside strings count too
        if (
            body.count(b"[") + body.count(b"{") > MAX_JSON_CONTAINERS
            or body.count(b",") + body.count(b":") > MAX_JSON_SEPARATORS
        ):
            containers, separators = ModelPolicy.count_structure(body)
            if containers > MAX_JSON_CONTAINERS:
                raise BodyTooComplex(f"{MAX_JSON_CONTAINERS} arrays and objects")
            if separators > MAX_JSON_SEPARATORS:
                raise BodyTooComplex(f"{MAX_JSON_SEPARATORS} values and object members")
        try:
            document = json.loads(
                body.decode("utf-8"),
                object_pairs_hook=_pairs,
                parse_constant=_reject_constant,
                parse_int=_integer,
                parse_float=_fraction,
            )
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ModelRefused("the request body is not one JSON object") from exc
        if not isinstance(document, _Pairs):
            raise ModelRefused("the request body is not one JSON object")
        return document


# --------------------------------------------------------------------------- provider side


def _folded(name: str) -> str:
    """A field name as a lenient reader might take it: NFKC (fullwidth and other
    compatibility forms become ASCII, the long s U+017F becomes ``s``), case-folded,
    with ``_`` and ``-`` dropped (so camelCase and snake_case meet)."""
    return unicodedata.normalize("NFKC", name).casefold().replace("_", "").replace("-", "")


#: Anywhere a lenient reader could find a tool, under any spelling (:func:`_folded`).
_TOOLISH: Final = frozenset(
    _folded(name)
    for name in (
        "tools",
        "mcp_servers",
        "container",
        "web_search_options",
        "google_search",
        "google_search_retrieval",
        "code_execution",
        "url_context",
        "cached_content",
        "computer_use",
        "file_search",
        "google_maps",
        "file_data",
        "file_id",
    )
)
#: What makes Gemini fetch a file by its URI, under any spelling (:func:`_folded`).
#: ``fileUri`` only means something inside ``fileData``, but a bare one is refused as
#: well: a reader that takes it on its own would fetch it just the same.
_FETCHED: Final = frozenset({_folded("file_data"), _folded("file_uri")})
#: What an OpenAI-format ``file`` part may hold: the file itself, inline, and its name.
_INLINE_FILE: Final = ("file_data", "filename")

#: ``anthropic-beta`` features a run may turn on: ones that change how the model
#: answers, never ones that make the provider act (MCP connector, code execution,
#: web fetch, Files API, skills, tool search, OAuth). Compared by feature name, the
#: value without its date (``context-1m-2025-08-07`` is ``context-1m``).
ANTHROPIC_BETAS: Final = frozenset(
    {
        "claude-code",
        "interleaved-thinking",
        "fine-grained-tool-streaming",
        "context-1m",
        "prompt-caching",
        "token-efficient-tools",
        "output-128k",
        "context-management",
        "extended-cache-ttl",
        "effort",
        "structured-outputs",
        "max-tokens-3-5-sonnet",
    }
)
#: A beta value: a feature name and a date (``YYYYMMDD`` or ``YYYY-MM-DD``).
_BETA: Final = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*?)-(?:[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2})")
#: The beta header each wire's provider reads, and the features it may carry. OpenAI's
#: betas are its Assistants and Responses features: none is needed for chat.
BETA_HEADERS: Final[dict[Wire, tuple[str, frozenset[str]]]] = {
    Wire.ANTHROPIC: ("anthropic-beta", ANTHROPIC_BETAS),
    Wire.OPENAI: ("openai-beta", frozenset()),
}
#: How deep objects may nest inside an Anthropic message's content. The deepest real
#: block, a replayed web fetch whose document carries citations, is six objects down.
_MAX_BLOCK_DEPTH: Final = 16
#: A Files API file, named anywhere in Anthropic content (:func:`_folded`).
_FILE_ID: Final = _folded("file_id")
#: The members a client tool entry may hold, per wire. Anything else is refused: a
#: compatibility layer might map an extra member onto a provider-side feature, as
#: Gemini's maps ``extra_body.google``. ``allowed_callers`` lets the provider's code
#: execution call the tool, so it is not on the Anthropic list.
_TOOL_MEMBERS: Final[dict[Wire, frozenset[str]]] = {
    Wire.ANTHROPIC: frozenset(
        {
            "type",
            "name",
            "description",
            "input_schema",
            "cache_control",
            "strict",
            "eager_input_streaming",
            "defer_loading",
            "input_examples",
        }
    ),
    Wire.OPENAI: frozenset({"type", "function"}),
    Wire.OLLAMA: frozenset({"type", "function"}),
}


class ProviderSidePolicy:
    """Lets through only what the client itself runs: nothing that makes the provider
    act on the agent's behalf.

    A provider-side tool runs at the provider, outside the cell and its tap: a web
    search, a URL fetch, code execution, an MCP server. So does a URL the provider
    fetches to read an image or a document, and a file the Files API holds. Each is a
    way out of the cell, so each is refused (with 403), never rewritten. Per wire:

    * Anthropic (``/v1/messages``): every ``tools`` entry has no ``type`` or exactly
      ``"custom"``; ``mcp_servers`` and ``container`` (server-side code execution
      state) are refused outright; a tool entry holds only a custom tool's fields.
      Anywhere in the messages and the system prompt, at any depth (only a tool_use
      block's ``input`` is the agent's own), a ``source`` may only be ``base64``,
      ``text`` or ``content`` (never ``url`` or ``file``), and a ``container_upload``
      block or a ``file_id`` is refused.
    * OpenAI (and Ollama's own ``/api/chat``): every ``tools`` entry has ``type``
      exactly ``"function"`` and nothing but its ``function``; ``web_search_options``
      is refused, and so is an ``extra_body`` (Gemini's extension object) that holds
      anything tool-like; a message part is text, an image as a ``data:`` URL, audio
      or an inline file (only ``file_data``, as a ``data:`` URL or bare base64, and
      ``filename``), never a URL or a Files API id.
    * Gemini: every ``tools`` entry holds only ``functionDeclarations`` (or its proto
      name ``function_declarations``, never both); ``cachedContent`` is refused, since
      a cached context can carry tools of its own; ``fileData`` (and ``fileUri``)
      appear nowhere in the contents or the system instruction, at any depth: a
      function response carries parts of its own (``functionResponse.parts[].fileData``),
      and the provider fetches a ``fileUri`` wherever it sits.

    The beta headers are checked too (:meth:`check_betas`): only features that change
    how the model answers may be turned on.

    Every rule is an allow-list compared exactly, so a type in another case, with a
    look-alike character or with trailing space is simply not allowed. A field that
    matters (``tools``, an entry's ``type``...) spelt twice or in a look-alike form
    (``Tools``, a fullwidth ``tools``, ``tool`` plus a long s) is refused too: some
    provider might read it.
    """

    def __init__(self, wire: Wire) -> None:
        self._wire = wire

    def check(self, document: list[tuple[str, Any]]) -> None:
        """Raises :class:`ProviderSideRefused` for anything the provider would run."""
        refused = {
            Wire.ANTHROPIC: ("mcp_servers", "container"),
            Wire.OPENAI: ("web_search_options",),
            Wire.GEMINI: ("cachedContent",),
            Wire.OLLAMA: (),
        }[self._wire]
        for name in refused:
            if self._members(document, (name,)):
                raise ProviderSideRefused(f"{name!r} is refused: it runs at the provider")
        if self._wire is Wire.OPENAI:
            for _, extra in self._members(document, ("extra_body",)):
                self._refuse_inside(
                    extra, _TOOLISH, "extra_body field", "it would declare a provider-side tool"
                )
        self._check_tools(document)
        self._check_content(document)

    def check_betas(self, values: list[str]) -> None:
        """Every feature in the wire's beta header values (comma lists) is allowed."""
        if self._wire not in BETA_HEADERS:
            return
        header, allowed = BETA_HEADERS[self._wire]
        for value in values:
            for item in value.split(","):
                feature = _BETA.fullmatch(item.strip())
                if feature is None or feature.group(1) not in allowed:
                    raise ProviderSideRefused(
                        f"{header} {item.strip()[:_QUOTE_CHARS]!r} is not allowed through "
                        "the model gateway"
                    )

    # ------------------------------------------------------------------ tools

    def _check_tools(self, document: list[tuple[str, Any]]) -> None:
        tools = self._members(document, ("tools",))
        if not tools or tools[0][1] is None:
            return
        entries = tools[0][1]
        if not isinstance(entries, list) or isinstance(entries, _Pairs):
            raise ProviderSideRefused("'tools' must be a list")
        for entry in entries:
            if not isinstance(entry, _Pairs):
                raise ProviderSideRefused("each tool must be an object")
            if self._wire is Wire.GEMINI:
                self._check_gemini_tool(entry)
            else:
                self._check_typed_tool(entry)

    def _check_typed_tool(self, entry: _Pairs) -> None:
        """An Anthropic or OpenAI-style tool: its ``type`` decides who runs it, and it
        holds only the members a client tool has."""
        for key, _ in entry:
            if key not in _TOOL_MEMBERS[self._wire]:
                raise ProviderSideRefused(
                    f"tool field {key[:_QUOTE_CHARS]!r} is refused: only the fields of a "
                    "tool the client runs are allowed"
                )
        types = self._members(entry, ("type",))
        if not types:
            if self._wire is Wire.ANTHROPIC:
                return  # an Anthropic client tool needs no type
            raise ProviderSideRefused("a tool without a type is refused")
        kind = types[0][1]
        if kind != ("custom" if self._wire is Wire.ANTHROPIC else "function"):
            raise ProviderSideRefused(
                f"tool type {self._shown(kind)!r} is refused: only tools the client runs "
                "are allowed"
            )

    def _check_gemini_tool(self, entry: _Pairs) -> None:
        """A Gemini tool: function declarations only (both proto spellings, not both)."""
        spellings = ("functionDeclarations", "function_declarations")
        for key, _ in entry:
            if key not in spellings:
                raise ProviderSideRefused(
                    f"tool {key[:_QUOTE_CHARS]!r} is refused: only functionDeclarations are allowed"
                )
        if len(entry) > 1:
            raise ProviderSideRefused("functionDeclarations is named more than once")

    # ------------------------------------------------------------------ content

    def _check_content(self, document: list[tuple[str, Any]]) -> None:
        """No message part makes the provider fetch a URL or read a stored file."""
        if self._wire is Wire.GEMINI:
            for name in ("contents", "systemInstruction"):
                for _, value in self._members(document, (name, _snake(name))):
                    for content in [value] if isinstance(value, _Pairs) else _array(value):
                        if isinstance(content, _Pairs):
                            self._members(content, ("parts",))  # no look-alike spelling
                    self._refuse_inside(
                        value, _FETCHED, "content field", "the provider would fetch it"
                    )
            return
        if self._wire not in (Wire.ANTHROPIC, Wire.OPENAI):
            return
        for _, messages in self._members(document, ("messages",)):
            for message in _array(messages):
                if not isinstance(message, _Pairs):
                    continue
                for _, content in self._members(message, ("content",)):
                    if self._wire is Wire.ANTHROPIC:
                        self._check_anthropic_blocks(content)
                    elif _array(content):
                        self._check_openai_parts(content)
        if self._wire is Wire.ANTHROPIC:
            for _, system in self._members(document, ("system",)):
                self._check_anthropic_blocks(system)

    def _check_anthropic_blocks(self, content: Any) -> None:
        """Walks every object in ``content`` (a message's content or the system
        prompt), at any depth: blocks hold blocks along many paths (a tool result, a
        document's content, a replayed web fetch or search result), so no one path
        is enough. Every ``source`` met may only be ``base64``, ``text`` or
        ``content``, and no ``container_upload`` block or Files API ``file_id``
        appears anywhere. A ``source`` that is a string is a search result's citation
        label, never fetched. Only a tool_use block's ``input`` is skipped: those are
        the agent's own arguments."""
        pending: list[tuple[Any, int]] = [(content, 0)]
        while pending:
            item, depth = pending.pop()
            if isinstance(item, _Pairs):
                if depth > _MAX_BLOCK_DEPTH:
                    raise ProviderSideRefused("content blocks nest too deep")
                kinds = self._members(item, ("type",))
                kind = kinds[0][1] if kinds else None
                if kind == "container_upload":
                    raise ProviderSideRefused("a container_upload block is refused")
                for _, source in self._members(item, ("source",)):
                    if isinstance(source, _Pairs):
                        self._check_anthropic_source(source)
                for key, inner in item:
                    if _folded(key) == _FILE_ID:
                        raise ProviderSideRefused(
                            "a Files API file is refused: the provider would read it"
                        )
                    if not (kind == "tool_use" and key == "input"):
                        pending.append((inner, depth + 1))
            elif isinstance(item, list):
                pending.extend((inner, depth) for inner in item)

    def _check_anthropic_source(self, source: _Pairs) -> None:
        """A block's source holds the content itself, never a place to fetch it from."""
        kinds = self._members(source, ("type",))
        kind = kinds[0][1] if kinds else None
        if kind not in ("base64", "text", "content"):
            raise ProviderSideRefused(
                f"a {self._shown(kind)!r} source is refused: the provider would fetch it"
            )

    def _check_openai_parts(self, parts: list[Any]) -> None:
        allowed = ("text", "image_url", "input_audio", "file", "refusal")
        for part in parts:
            if not isinstance(part, _Pairs):
                continue
            kinds = self._members(part, ("type",))
            kind = kinds[0][1] if kinds else None
            if kind not in allowed:
                raise ProviderSideRefused(f"a {self._shown(kind)!r} part is refused")
            for _, image in self._members(part, ("image_url",)):
                urls = self._members(image, ("url",)) if isinstance(image, _Pairs) else []
                url = urls[0][1] if urls else image
                if not isinstance(url, str) or not url.startswith("data:"):
                    raise ProviderSideRefused(
                        "an image by URL is refused: the provider would fetch it"
                    )
            for _, file in self._members(part, ("file",)):
                if not isinstance(file, _Pairs):
                    continue
                for key, _ in file:
                    if key not in _INLINE_FILE:
                        raise ProviderSideRefused(
                            f"file field {key[:_QUOTE_CHARS]!r} is refused: only an inline "
                            "file_data and its filename are allowed"
                        )
                for _, data in self._members(file, ("file_data",)):
                    # base64 holds no colon: anything else with one names a place
                    if not isinstance(data, str) or (not data.startswith("data:") and ":" in data):
                        raise ProviderSideRefused(
                            "a file by URL is refused: the provider would fetch it"
                        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _shown(value: Any) -> str:
        return value[:_QUOTE_CHARS] if isinstance(value, str) else type(value).__name__

    def _members(
        self, document: list[tuple[str, Any]], spellings: tuple[str, ...]
    ) -> list[tuple[str, Any]]:
        """The members of ``document`` named like ``spellings[0]``; refused when one
        is spelt otherwise than ``spellings`` or appears twice."""
        target = _folded(spellings[0])
        found = [(key, value) for key, value in document if _folded(key) == target]
        keys = [key for key, _ in found]
        if any(key not in spellings for key in keys) or len(keys) > 1:
            raise ProviderSideRefused(
                f"{spellings[0]!r} is named more than once or in a look-alike spelling"
            )
        return found

    @staticmethod
    def _refuse_inside(value: Any, names: frozenset[str], what: str, why: str) -> None:
        """Refuses ``value`` if a field named like one of ``names`` (compared
        :func:`_folded`) appears anywhere inside it, at any depth. ``what`` and ``why``
        word the refusal."""
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, _Pairs):
                for key, inner in item:
                    if _folded(key) in names:
                        raise ProviderSideRefused(
                            f"{what} {key[:_QUOTE_CHARS]!r} is refused: {why}"
                        )
                    pending.append(inner)
            elif isinstance(item, list):
                pending.extend(item)


def _array(value: Any) -> list[Any]:
    """``value`` if it is a JSON array, else nothing (an object is a list of pairs
    here, so it is told apart explicitly)."""
    return value if isinstance(value, list) and not isinstance(value, _Pairs) else []


def _snake(name: str) -> str:
    """``systemInstruction`` as Gemini's proto name, ``system_instruction``."""
    return re.sub(r"(?<!^)([A-Z])", r"_\1", name).lower()
