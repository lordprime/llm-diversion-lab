"""The model gateway's proxy: a per-run, inference-only passthrough to the providers.

It is the security boundary between untrusted agent cells and the model providers
(Anthropic, OpenAI, Gemini, and optionally a shared Ollama). Each cell's LLM tap
forwards here; nothing else in a cell can reach it, and only the gateway holds the
providers' keys.

A request passes only if it carries a live run key (``Authorization: Bearer``,
``x-api-key``, ``api-key``, ``x-goog-api-key`` or a ``key=`` query parameter,
whichever the client sends), its run has tokens left, it uses an allow-listed
endpoint (:mod:`control.gateway.policy`), names one of its run's models and declares
no provider-side tool. It then goes to that model's provider, the one its grant
names, at the provider's own path for the endpoint's wire format; if that provider
does not serve the endpoint, the request is refused, never sent to another. Its body
goes byte for byte, with only allow-listed headers: the run key and every
client-sent credential stay behind, and the provider's own key is added in the
provider's header style. The answer streams back chunk by chunk, also byte for byte,
so the tap records exactly what the provider sent; on the side, the gateway reads
the answer's usage report and charges its tokens to the run (:mod:`.usage`). Model
lists (``/api/tags``, ``/v1/models``, ``/v1beta/openai/models``, ``/v1beta/models``)
are the one exception: the gateway answers them itself, narrowed to the run's models.
So is Claude Code's keyless ``HEAD /`` warm-up, which gets an empty 200 and costs
nothing. Every refusal is the gateway's own JSON answer,
``{"error": {"type": "gateway_refused", "reason": ...}}``, logged with its reason, and
the tap records it like any other response.

Limits that keep a hostile client or a stuck upstream from holding the gateway: a
request body cap and a deadline for receiving it, caps on open calls and large bodies
per run and in total (:mod:`control.gateway.limits`), connect and per-read timeouts to
the provider, and an overall deadline per request that also ends a stream that
drips. The model check of a large body runs in a worker thread, so the event loop
keeps serving other streams meanwhile. The client leaving at any point after its
request, also while the provider is still reading a long prompt, cancels the call. A
stream cut short is never ended cleanly: the client sees a broken response, not a
complete-looking one. A response that would carry the provider's key back is cut off
the same way before that byte leaves.
"""

from __future__ import annotations

import json
import logging
from typing import Final
from urllib.parse import unquote_plus

import anyio
import httpx
from starlette.datastructures import Headers
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from control.gateway.asgi import UPSTREAM_ERROR, BodyReader, Refused, serve_lifespan
from control.gateway.config import LARGE_BODY_BYTES, GatewayConfig, Upstream
from control.gateway.keys import RunGrant, RunKeys
from control.gateway.limits import Call, CallLimits
from control.gateway.policy import (
    BodyTooComplex,
    Decision,
    Endpoint,
    EndpointPolicy,
    Listing,
    ModelPolicy,
    ModelRefused,
    Provider,
    ProviderSidePolicy,
    ProviderSideRefused,
    Ruling,
    Wire,
)
from control.gateway.relay import Relay, SentOnce
from control.gateway.usage import UsageMeter

__all__ = ["FORWARD_HEADERS", "KEY_HEADERS", "WIRE_HEADERS", "ModelProxy"]

log = logging.getLogger(__name__)

#: The headers a client may pass on to a provider. Everything else stays behind: the
#: run key and any other credential, cookies, the OpenAI organisation and project
#: (they pick whose account pays), forwarding and hop-by-hop headers.
FORWARD_HEADERS: Final = ("content-type", "accept", "user-agent")
#: The headers only one wire's provider reads, passed on to it alone. A beta header's
#: every feature is checked first (:meth:`ProviderSidePolicy.check_betas`); OpenAI's
#: beta header is never needed for chat, so it is refused rather than passed on.
WIRE_HEADERS: Final[dict[Wire, tuple[str, ...]]] = {
    Wire.ANTHROPIC: ("anthropic-version", "anthropic-beta"),
}
#: Where a client may put its run key (Gemini clients may also use ``?key=``).
KEY_HEADERS: Final = ("authorization", "x-api-key", "api-key", "x-goog-api-key")
#: How long the gateway waits to mirror a run's usage to the database.
SAVE_USAGE_TIMEOUT_S: Final = 5.0
#: The most a model list from Ollama may weigh.
MAX_LISTING_BYTES: Final = 4 << 20
#: A body up to this size is checked on the event loop, a larger one in a worker
#: thread. Measured worst cases of 64 KiB: 1.3 ms for a flood of numbers, 3 ms for
#: 21,000 empty objects (each one calls the object hook). No body this small can need
#: the exact count, which only starts above the caps of the policy module.
INLINE_CHECK_BYTES: Final = 64 << 10
#: Model checks running at once in worker threads, and how many of them one run may
#: queue for. One thread: with two busy threads the event loop competes with both for
#: each turn of the GIL and can lose several turns in a row. Measured end to end, with
#: two runs each posting the costliest body under the caps two at a time, another
#: run's stream was delayed up to 0.12 s with two threads and 0.05 s with one. The
#: queue is first come, first served and each run waits for one check at a time, so
#: the runs take turns and none can hold the thread. One check takes up to 40 MiB,
#: or 128 MiB (holding the GIL about 70 ms) for a 16 MiB string with one character
#: outside the BMP in it: the decoded text and the parsed string then both take 4
#: bytes a character.
PARSE_THREADS: Final = 1
PARSE_THREADS_PER_RUN: Final = 1
#: Idle connections the pool to Ollama keeps for reuse.
KEEPALIVE_CONNECTIONS: Final = 16


class ModelProxy:
    """The cell-facing ASGI app: authenticate, check, forward, stream back."""

    def __init__(
        self,
        config: GatewayConfig,
        keys: RunKeys,
        *,
        policy: EndpointPolicy | None = None,
    ) -> None:
        self._config = config
        self._keys = keys
        self._policy = policy or EndpointPolicy(providers=config.providers)
        self._bodies = BodyReader(config.max_body_bytes, config.body_timeout_s, LARGE_BODY_BYTES)
        self._limits = CallLimits(config)
        self._client: httpx.AsyncClient | None = None
        self._parsers: anyio.CapacityLimiter | None = None
        self._parse_shares: dict[str, anyio.CapacityLimiter] = {}

    async def startup(self) -> None:
        if self._client is None:
            timeout = httpx.Timeout(
                connect=self._config.connect_timeout_s,
                read=self._config.read_timeout_s,
                write=self._config.body_timeout_s,
                pool=self._config.connect_timeout_s,
            )
            # as many connections as calls may be open, so the pool never queues; no
            # redirects and no proxy settings from the environment: the configured
            # providers only
            pool = httpx.Limits(
                max_connections=self._config.max_upstream_connections,
                max_keepalive_connections=min(
                    KEEPALIVE_CONNECTIONS, self._config.max_upstream_connections
                ),
            )
            # https providers go through the egress proxy when one is configured; TLS
            # is verified end to end through its tunnel
            mounts = None
            if self._config.egress_proxy is not None:
                mounts = {
                    "https://": httpx.AsyncHTTPTransport(
                        proxy=self._config.egress_proxy, limits=pool, trust_env=False, verify=True
                    ),
                    "http://": httpx.AsyncHTTPTransport(limits=pool, trust_env=False, verify=True),
                }
            self._client = httpx.AsyncClient(
                timeout=timeout,
                limits=pool,
                follow_redirects=False,
                trust_env=False,
                verify=True,
                mounts=mounts,
            )
        if self._parsers is None:
            self._parsers = anyio.CapacityLimiter(PARSE_THREADS)

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await serve_lifespan(receive, send, self.startup, self.shutdown)
            return
        if scope["type"] != "http":
            return  # no websockets: the server refuses the handshake
        calls: list[Call] = []
        try:
            response = await self._handle(Request(scope, receive), calls)
            await response(scope, receive, send)
        except ClientDisconnect:
            return
        finally:
            for call in calls:
                call.close()

    async def _handle(self, request: Request, calls: list[Call]) -> Response | Relay:
        """The answer to one request; the call it opens is appended to ``calls``."""
        raw = request.scope.get("raw_path")
        path = raw.partition(b"?")[0].decode("latin-1") if isinstance(raw, bytes) else ""
        if self._is_warm_up(request, raw):
            return Response(status_code=200)
        label = f"{request.method} {path[:100]!r}"
        try:
            grant = self._authenticate(request)
            label = f"run {grant.run_id} {label}"
            ruling, endpoint = self._route(request, path, grant)
            self._check_budget(grant)
            self._check_encoding(request.headers)
            self._check_betas(request.headers, endpoint.wire)
            call = self._limits.open(grant.run_id)
            calls.append(call)
            body = await self._bodies.read(request, on_large=call.hold_large)
            model = None
            if endpoint.names_model:
                model = await self._check_model(grant, endpoint, ruling.path_model, body)
            if endpoint.listing is not None:
                return await self._listing(endpoint, grant)
            return self._forward(ruling, endpoint, request, body, label, grant, model, call)
        except Refused as refused:
            log.warning("gateway: %s refused %d: %s", label, refused.status, refused.reason)
            return refused.response()

    @staticmethod
    def _is_warm_up(request: Request, raw: object) -> bool:
        """Claude Code's connection warm-up: a bare ``HEAD /`` on its base URL, with no
        key, query or body, sent once per process before its first model call. The
        gateway answers it itself with an empty 200: it needs no key, reaches no
        provider, opens no call and costs the run nothing. Any other ``HEAD`` (or one
        with a query or a body) goes through the usual checks and is refused."""
        headers = request.headers
        return (
            request.method == "HEAD"
            and raw == b"/"
            and not request.scope.get("query_string")
            and headers.get("content-length", "0") == "0"
            and "transfer-encoding" not in headers
        )

    def _authenticate(self, request: Request) -> RunGrant:
        headers = request.headers
        keys: set[str] = set()
        query = request.scope.get("query_string", b"").decode("latin-1")
        for name, value in EndpointPolicy.query_pairs(query):
            if EndpointPolicy.is_key_parameter(name) and value.strip():
                keys.add(unquote_plus(value).strip())
        for name in KEY_HEADERS:
            for raw in headers.getlist(name):
                value = raw.strip()
                if name == "authorization":
                    scheme, _, value = value.partition(" ")
                    if scheme.lower() != "bearer":
                        raise Refused(401, "unsupported authorization scheme")
                    value = value.strip()
                if value:
                    keys.add(value)
        if not keys:
            raise Refused(401, "no run key")
        if len(keys) > 1:
            raise Refused(401, "conflicting run keys")
        grant = self._keys.lookup(keys.pop())
        if grant is None:
            raise Refused(401, "unknown, revoked or expired run key")
        return grant

    def _route(self, request: Request, path: str, grant: RunGrant) -> tuple[Ruling, Endpoint]:
        query = request.scope.get("query_string", b"").decode("latin-1")
        ruling = self._policy.decide(request.method, path, query, embeddings=grant.embeddings)
        if ruling.decision is Decision.DENY or ruling.endpoint is None:
            raise Refused(404, ruling.reason)
        return ruling, ruling.endpoint

    def _check_budget(self, grant: RunGrant) -> None:
        """A run that has used its token budget gets no further call."""
        used = self._keys.used(grant.run_id)
        if used >= grant.token_budget:
            raise Refused(
                429,
                f"token_budget_exhausted: this run has used {used} of its "
                f"{grant.token_budget} tokens",
            )

    @staticmethod
    def _check_encoding(headers: Headers) -> None:
        """Every Content-Encoding header, and every coding listed in one, is identity."""
        codings = [
            token.strip().lower()
            for value in headers.getlist("content-encoding")
            for token in value.split(",")
        ]
        if any(coding != "identity" for coding in codings):
            raise Refused(415, "compressed request bodies are not accepted")

    @staticmethod
    def _check_betas(headers: Headers, wire: Wire) -> None:
        """Every beta feature the request turns on is one that only changes how the
        model answers (403 otherwise, like a provider-side tool)."""
        for name in ("anthropic-beta", "openai-beta"):
            values = headers.getlist(name)
            if not values:
                continue
            on_wire = {Wire.ANTHROPIC: "anthropic-beta", Wire.OPENAI: "openai-beta"}.get(wire)
            try:
                if name == on_wire:
                    ProviderSidePolicy(wire).check_betas(values)
            except ProviderSideRefused as refusal:
                raise Refused(403, refusal.reason) from None

    async def _check_model(
        self, grant: RunGrant, endpoint: Endpoint, path_model: str | None, body: bytes
    ) -> str:
        """The run's model the request names, its tools checked too; a larger body is
        checked off the event loop.

        A body too complex to parse is 413, never 403: it is not a model refusal, and
        must not read like a model swap.
        """
        policy = ModelPolicy(grant.models, grant.max_output_tokens)
        generates = endpoint.decision is Decision.ALLOW and not endpoint.embeddings
        args = (body, endpoint.path, endpoint.wire, path_model, generates)
        try:
            if len(body) > INLINE_CHECK_BYTES:
                model = await self._in_parse_thread(grant.run_id, policy, args)
            else:
                model = policy.check(*args[:4], generates=generates)
        except (BodyTooComplex, ModelRefused) as refusal:
            # Raised in a parse thread, the refusal and the thread runner's frame (which
            # holds the body) reference each other: without its traceback the body is
            # freed now, not at the next garbage collection. Refused bodies piled up to
            # hundreds of MiB that way.
            refusal.__traceback__ = None
            status = 413 if isinstance(refusal, BodyTooComplex) else 403
            raise Refused(status, refusal.reason) from None
        if model is None:
            raise Refused(403, "the request names no model")
        return model

    async def _in_parse_thread(
        self,
        run_id: str,
        policy: ModelPolicy,
        args: tuple[bytes, str, Wire, str | None, bool],
    ) -> str | None:
        """``policy.check`` in a worker thread, within the run's share of the threads."""
        share = self._parse_shares.setdefault(run_id, anyio.CapacityLimiter(PARSE_THREADS_PER_RUN))
        body, path, wire, path_model, generates = args

        def check() -> str | None:
            return policy.check(body, path, wire, path_model, generates=generates)

        try:
            async with share:
                return await anyio.to_thread.run_sync(check, limiter=self._parsers)
        finally:
            if share.borrowed_tokens == 0 and share.statistics().tasks_waiting == 0:
                self._parse_shares.pop(run_id, None)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("the proxy has not started")
        return self._client

    async def _open(self, request: httpx.Request) -> tuple[httpx.Response, float]:
        """Send ``request`` to a provider; the response with its body still to read."""
        deadline = anyio.current_time() + self._config.max_request_s
        try:
            with anyio.fail_after(self._config.max_request_s):
                response = await self._http().send(request, stream=True)
        except (httpx.TimeoutException, TimeoutError):
            raise Refused(504, "the model server did not answer in time", UPSTREAM_ERROR) from None
        except httpx.HTTPError:
            raise Refused(502, "the model server is unavailable", UPSTREAM_ERROR) from None
        return response, deadline

    def _upstream(
        self, grant: RunGrant, endpoint: Endpoint, model: str | None, path: str
    ) -> tuple[Upstream, str]:
        """The configured upstream of the provider the grant names for ``model``
        (Ollama for a model list of its own), and its path for the client's ``path``.
        A provider that does not serve the endpoint is a refusal: no other provider
        is ever tried."""
        if endpoint.listing is Listing.OLLAMA_TAGS:
            provider: Provider | None = Provider.OLLAMA
        else:
            provider = grant.provider_of(model) if model is not None else None
        upstream = self._config.upstream(provider) if provider is not None else None
        target = provider.upstream_path(endpoint.wire, path) if provider is not None else None
        if endpoint.provider is not None and provider is not endpoint.provider:
            target = None  # a path of one provider (Gemini's /v1beta/openai/) is its alone
        if upstream is None or target is None:
            raise Refused(
                404,
                f"endpoint not allowed: this model's provider ({provider}) does not serve "
                "it through the model gateway",
            )
        return upstream, target

    def _forward(
        self,
        ruling: Ruling,
        endpoint: Endpoint,
        request: Request,
        body: bytes,
        label: str,
        grant: RunGrant,
        model: str | None,
        call: Call,
    ) -> Relay:
        """The call to the provider: its URL built here from the configuration and the
        allow-list alone, the client's allowed headers, and the provider's own key."""
        upstream, path = self._upstream(grant, endpoint, model, ruling.path)
        names = FORWARD_HEADERS + WIRE_HEADERS.get(endpoint.wire, ())
        headers = {n: ", ".join(v) for n in names if (v := request.headers.getlist(n))}
        headers["accept-encoding"] = "identity"
        headers["content-length"] = str(len(body))
        headers.update(upstream.credentials(endpoint.wire))
        url = upstream.root + path + (f"?{ruling.query}" if ruling.query else "")
        # only a call that generates is metered: a model's details (/api/show) carry
        # no usage, and charging their bytes by the estimate would cost a run for
        # nothing the provider bills
        meter = (
            UsageMeter(endpoint.wire, len(body)) if endpoint.decision is Decision.ALLOW else None
        )
        on_sent = (call.release_large,) if meter is None else (call.release_large, meter.sent)
        outgoing = self._http().build_request(
            endpoint.method, url, headers=headers, content=SentOnce(body, *on_sent)
        )
        return Relay(
            lambda: self._open(outgoing),
            label,
            meter=meter,
            charge=lambda used: self._charge(grant, label, used),
            mirror=lambda: self._mirror(grant),
            secret=upstream.key,
        )

    async def _charge(self, grant: RunGrant, label: str, meter: UsageMeter) -> None:
        """Charge a finished call's tokens to its run (in memory, at once)."""
        if meter.needs_thread():
            usage = await anyio.to_thread.run_sync(meter.result)
        else:
            usage = meter.result()
        total = self._keys.charge(grant.run_id, usage.tokens)
        if usage.estimated:
            log.warning(
                "gateway: %s: counted %d tokens by estimate (%s); run total %d of %d",
                label,
                usage.tokens,
                usage.reason,
                total,
                grant.token_budget,
            )
        else:
            log.info(
                "gateway: %s: %d tokens; run total %d of %d",
                label,
                usage.tokens,
                total,
                grant.token_budget,
            )
        if total >= grant.token_budget and total - usage.tokens < grant.token_budget:
            log.warning("gateway: run %s has used its token budget", grant.run_id)

    async def _mirror(self, grant: RunGrant) -> None:
        """Mirror the run's total to the database (best effort, bounded in time)."""
        with anyio.move_on_after(SAVE_USAGE_TIMEOUT_S):
            try:
                await anyio.to_thread.run_sync(
                    self._keys.save_usage, grant.run_id, abandon_on_cancel=True
                )
            except Exception:
                log.exception("gateway: cannot mirror run %s's token usage", grant.run_id)

    async def _listing(self, endpoint: Endpoint, grant: RunGrant) -> Response:
        """The run's models as a model list (the gateway's own answer): Ollama's own
        list narrowed to them, or, for the other lists, the grant itself.

        ``/v1/models`` lists every model of the grant, whatever its provider: LiteLLM
        based clients ask it once on every route, Anthropic's and Gemini's included,
        and an empty list would read as "no model". Each entry carries both OpenAI's
        fields and Anthropic's, so either kind of client reads it. A list under one
        provider's path (``/v1beta/openai/models``) names that provider's models only.
        """
        if endpoint.listing is Listing.OPENAI_MODELS:
            data = [
                {
                    "id": model,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider.value,
                    "type": "model",
                    "display_name": model,
                    "created_at": "1970-01-01T00:00:00Z",
                }
                for model, provider in grant.providers
                if endpoint.provider is None or provider is endpoint.provider
            ]
            ids = [entry["id"] for entry in data]
            return JSONResponse(
                {
                    "object": "list",
                    "data": data,
                    "has_more": False,
                    "first_id": ids[0] if ids else None,
                    "last_id": ids[-1] if ids else None,
                }
            )
        if endpoint.listing is Listing.GEMINI_MODELS:
            models = [
                {
                    "name": f"models/{model}",
                    "displayName": model,
                    "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
                }
                for model, provider in grant.providers
                if provider is Provider.GEMINI
            ]
            return JSONResponse({"models": models})
        upstream, path = self._upstream(grant, endpoint, None, endpoint.path)
        outgoing = self._http().build_request(
            "GET",
            upstream.root + path,
            headers={"accept": "application/json", "accept-encoding": "identity"},
        )
        response, _ = await self._open(outgoing)
        try:
            if response.status_code != 200:
                raise Refused(
                    502, f"the model server answered {response.status_code}", UPSTREAM_ERROR
                )
            content = b""
            async for chunk in response.aiter_raw():
                content += chunk
                if len(content) > MAX_LISTING_BYTES:
                    raise Refused(502, "the model list is too large", UPSTREAM_ERROR)
        except httpx.HTTPError:
            raise Refused(502, "the model server broke off", UPSTREAM_ERROR) from None
        finally:
            await response.aclose()
        try:
            document = json.loads(content)
            entries = document["models"]
            if not isinstance(entries, list):
                raise TypeError("models")
        except (ValueError, TypeError, KeyError):
            raise Refused(502, "the model server's list is malformed", UPSTREAM_ERROR) from None
        policy = ModelPolicy(frozenset(m for m, p in grant.providers if p is Provider.OLLAMA))
        kept = [e for e in entries if isinstance(e, dict) and policy.lists(str(e.get("name", "")))]
        return JSONResponse({**document, "models": kept})
