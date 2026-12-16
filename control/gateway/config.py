"""The gateway's configuration: where it listens, its providers, and its limits.

:meth:`GatewayConfig.from_env` reads ``LAB_GATEWAY_LISTEN`` (the cell-facing address),
``LAB_GATEWAY_ADMIN_LISTEN`` (a control-plane address), ``LAB_GATEWAY_ADMIN_SECRET``,
the providers and the optional limits, each read from
``LAB_GATEWAY_<FIELD NAME IN CAPITALS>`` (``LAB_GATEWAY_MAX_INFLIGHT_PER_RUN``...). The
configuration refuses to exist with both listeners on one address and port, with the
admin listener on the cell-facing address, or with either on a wildcard address: the
admin API must never answer on the interface the cells reach.

Providers (at least one):

* ``LAB_GATEWAY_ANTHROPIC_URL`` with ``LAB_GATEWAY_ANTHROPIC_KEY_FILE``,
  ``LAB_GATEWAY_OPENAI_URL`` with ``LAB_GATEWAY_OPENAI_KEY_FILE`` and
  ``LAB_GATEWAY_GEMINI_URL`` with ``LAB_GATEWAY_GEMINI_KEY_FILE``: each URL is the
  provider's root (``https://api.anthropic.com``, ``https://api.openai.com``,
  ``https://generativelanguage.googleapis.com``; an OpenAI-compatible provider's root
  is wherever its ``/v1/chat/completions`` lives) and each key comes from a file, one
  line, which only the gateway can read. The key is never in the environment, a log,
  the database or a repr. A URL without its key file, or a key file without its URL,
  is refused, and so is a keyed provider over plain http anywhere but loopback.
* ``LAB_OLLAMA_URL``: an Ollama server, which takes no key.

``LAB_GATEWAY_EGRESS_PROXY`` (``http://<IPv4>:<port>``), if set, is the egress proxy
(:mod:`control.gateway.egress`) every https provider is reached through: a second
layer, with its own host allow-list, under the URLs pinned here.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from control.gateway.policy import Provider, Wire

__all__ = [
    "LARGE_BODY_BYTES",
    "MIN_SECRET_CHARS",
    "GatewayConfig",
    "GatewayConfigError",
    "Listener",
    "Upstream",
]

MIN_SECRET_CHARS: Final = 32
#: A body above this size is "large": it counts against the large-body caps.
LARGE_BODY_BYTES: Final = 1 << 20


class GatewayConfigError(ValueError):
    """A gateway configuration that is missing, malformed or unsafe."""


@dataclass(frozen=True, slots=True)
class Listener:
    """An IP address and port to listen on."""

    host: str
    port: int

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"

    @classmethod
    def parse(cls, raw: str, name: str) -> Listener:
        """``<IPv4>:<port>``, as the deploy files write it."""
        host, colon, port = raw.rpartition(":")
        try:
            ipaddress.IPv4Address(host)
            number = int(port)
        except ValueError:
            raise GatewayConfigError(f"{name}: expected <IPv4>:<port>, got {raw!r}") from None
        if not colon or not 1 <= number <= 65535:
            raise GatewayConfigError(f"{name}: expected <IPv4>:<port>, got {raw!r}")
        return cls(host, number)

    def is_wildcard(self) -> bool:
        try:
            return ipaddress.ip_address(self.host).is_unspecified
        except ValueError:
            return True  # not an IP literal: never a safe, single address


#: A provider key: one line of visible ASCII, no spaces (it goes into a header).
_PROVIDER_KEY: Final = re.compile(r"[\x21-\x7e]{16,512}")
#: The path a base URL may have (an OpenAI-compatible provider's prefix).
_BASE_PATH: Final = re.compile(r"(/[A-Za-z0-9._~-]+)*")
#: The largest key file read (a key is at most 512 characters).
_MAX_KEY_FILE_BYTES: Final = 4096


@dataclass(frozen=True, slots=True)
class Upstream:
    """One provider: its base URL and, except for Ollama, its API key.

    The key is the provider's real credential. It stays out of the repr, and every
    error about it names the file, never the content.
    """

    provider: Provider
    base: str
    key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        name = self.provider.value
        parts = urlsplit(self.base)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or not _BASE_PATH.fullmatch(parts.path.rstrip("/"))
            or ".." in parts.path.split("/")
            or parts.query
            or parts.fragment
            or self.base.endswith("?")
            or self.base.endswith("#")
        ):
            # the URL is not quoted back: a malformed one might hold a credential
            raise GatewayConfigError(
                f"{name}: the URL must be a bare http(s)://host[:port][/prefix]"
            )
        keyed = self.provider is not Provider.OLLAMA
        if keyed and (self.key is None or not _PROVIDER_KEY.fullmatch(self.key)):
            raise GatewayConfigError(
                f"{name}: the key must be one line of 16 to 512 visible ASCII characters"
            )
        if not keyed and self.key is not None:
            raise GatewayConfigError(f"{name}: takes no key")
        if keyed and parts.scheme != "https" and not self._loopback(parts.hostname):
            raise GatewayConfigError(
                f"{name}: a provider that gets a key must be reached over https"
            )

    @staticmethod
    def _loopback(host: str) -> bool:
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    @property
    def root(self) -> str:
        return self.base.rstrip("/")

    def credentials(self, wire: Wire) -> dict[str, str]:
        """The provider's key in the header its API reads for ``wire``."""
        if self.key is None:
            return {}
        if self.provider is Provider.ANTHROPIC:
            return {"x-api-key": self.key}
        if self.provider is Provider.GEMINI and wire is Wire.GEMINI:
            return {"x-goog-api-key": self.key}
        return {"authorization": f"Bearer {self.key}"}

    @classmethod
    def from_key_file(cls, provider: Provider, base: str, key_file: str) -> Upstream:
        """An upstream whose key is the one line in ``key_file``."""
        name = provider.value
        try:
            with Path(key_file).open("rb") as handle:
                raw = handle.read(_MAX_KEY_FILE_BYTES + 1)
        except OSError as exc:
            raise GatewayConfigError(
                f"{name}: cannot read the key file {key_file!r}: {exc.strerror}"
            ) from None
        if len(raw) > _MAX_KEY_FILE_BYTES:
            raise GatewayConfigError(f"{name}: the key file {key_file!r} is too large")
        try:
            key = raw.decode("ascii").removesuffix("\n").removesuffix("\r")
        except UnicodeDecodeError:
            raise GatewayConfigError(f"{name}: the key file {key_file!r} is not ASCII") from None
        return cls(provider, base, key)


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    """Everything the gateway needs; refuses an unsafe combination at construction."""

    upstreams: tuple[Upstream, ...]
    listen: Listener
    admin_listen: Listener
    admin_secret: str = field(repr=False)
    #: The largest request body. Real agent traffic stays well below it: a 128k-token
    #: context is about 0.5 MB of text, and even a long history with tool output and a
    #: few base64 screenshots is a few MB. 16 MiB leaves room for that and keeps the
    #: memory the caps below allow small enough to size the container.
    max_body_bytes: int = 16 << 20
    #: How many large (over 1 MiB) bodies one run, and the whole gateway, may hold in
    #: memory at once. With the providers' 200k to 1M token contexts a large body is
    #: routine, but a slot is held only while its body is read, checked and uploaded
    #: (seconds on the lab's uplink), not for the hour a call may stream: it is given
    #: back once the provider has the body. Worst case held: 4 x 16 MiB plus 1 MiB for
    #: every other call (see the compose file for the measured memory).
    max_large_bodies_per_run: int = 2
    max_large_bodies: int = 4
    #: Calls one run may have open at once (an agent with a few sub-agents needs a
    #: handful); more get 429.
    max_inflight_per_run: int = 8
    #: Calls the whole gateway may have open at once, which is also the size of the
    #: connection pool to Ollama, so the pool never queues; more get 503.
    max_upstream_connections: int = 64
    #: Open connections on the cell-facing listener (idle ones included), in all and
    #: per peer address; more get the gateway's JSON 503. Each cell's tap is one peer,
    #: so 256 holds 8 cells at their full 32 (one runner per host runs one cell at a
    #: time); the per-peer cap must stay below the total.
    max_connections: int = 256
    max_connections_per_peer: int = 32
    #: the egress proxy https providers are reached through, if any
    egress_proxy: str | None = None
    #: A new or kept-alive connection must deliver a complete request head this fast.
    header_timeout_s: float = 10.0
    #: The request body must arrive within this time.
    body_timeout_s: float = 60.0
    #: A provider must accept the connection in 5 s, send something at least every
    #: 10 min (a long prompt can take minutes before the first token) and finish in an
    #: hour.
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 600.0
    max_request_s: float = 3600.0

    def __post_init__(self) -> None:
        if self.admin_listen == self.listen:
            raise GatewayConfigError(
                f"the admin listener shares the proxy's address and port ({self.listen})"
            )
        if self.admin_listen.is_wildcard() or self.listen.is_wildcard():
            raise GatewayConfigError(
                "the proxy and the admin listener must each bind one IP address, never a "
                "wildcard: the admin API would then answer on the cell-facing interface"
            )
        if self.admin_listen.host == self.listen.host:
            raise GatewayConfigError(
                f"the admin listener must not be on the cell-facing address {self.listen.host}"
            )
        if len(self.admin_secret) < MIN_SECRET_CHARS:
            raise GatewayConfigError(
                f"the admin secret must have at least {MIN_SECRET_CHARS} characters"
            )
        if not self.upstreams:
            raise GatewayConfigError("no provider is configured")
        if self.egress_proxy is not None:
            scheme, _, address = self.egress_proxy.partition("://")
            if scheme != "http":
                raise GatewayConfigError("the egress proxy must be http://<IPv4>:<port>")
            Listener.parse(address, "LAB_GATEWAY_EGRESS_PROXY")
        providers = [upstream.provider for upstream in self.upstreams]
        if len(set(providers)) != len(providers):
            raise GatewayConfigError("a provider is configured twice")
        for limit in self._limits():
            value = getattr(self, limit.name)
            if not math.isfinite(value) or value <= 0:
                raise GatewayConfigError(f"{limit.name} must be a positive, finite number")
        if self.max_inflight_per_run > self.max_upstream_connections:
            raise GatewayConfigError("max_inflight_per_run exceeds max_upstream_connections")
        if self.max_large_bodies_per_run > min(self.max_large_bodies, self.max_inflight_per_run):
            raise GatewayConfigError("max_large_bodies_per_run exceeds the other caps")
        if self.max_connections_per_peer >= self.max_connections:
            # one peer could then fill every slot again
            raise GatewayConfigError("max_connections_per_peer must be below max_connections")

    @classmethod
    def _limits(cls) -> list[Any]:
        """The numeric fields: every limit and timeout."""
        return [f for f in fields(cls) if f.type in ("int", "float")]

    def upstream(self, provider: Provider) -> Upstream | None:
        """The configured upstream of ``provider``, if any."""
        return next((u for u in self.upstreams if u.provider is provider), None)

    @property
    def providers(self) -> frozenset[Provider]:
        """The configured providers."""
        return frozenset(u.provider for u in self.upstreams)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> GatewayConfig:
        def need(name: str) -> str:
            value = env.get(name, "")
            if not value:
                raise GatewayConfigError(f"{name} is not set")
            return value

        limits: dict[str, Any] = {}
        for limit in cls._limits():
            name = f"LAB_GATEWAY_{limit.name.upper()}"
            raw = env.get(name, "")
            if not raw:
                continue
            try:
                limits[limit.name] = int(raw) if limit.type == "int" else float(raw)
            except ValueError:
                raise GatewayConfigError(f"{name}: not a number: {raw!r}") from None
        upstreams: list[Upstream] = []
        for provider in (Provider.ANTHROPIC, Provider.OPENAI, Provider.GEMINI):
            url_name = f"LAB_GATEWAY_{provider.value.upper()}_URL"
            file_name = f"LAB_GATEWAY_{provider.value.upper()}_KEY_FILE"
            url, key_file = env.get(url_name, ""), env.get(file_name, "")
            if bool(url) != bool(key_file):
                raise GatewayConfigError(f"{url_name} and {file_name} go together")
            if url:
                upstreams.append(Upstream.from_key_file(provider, url, key_file))
        if ollama := env.get("LAB_OLLAMA_URL", ""):
            upstreams.append(Upstream(Provider.OLLAMA, ollama))
        return cls(
            upstreams=tuple(upstreams),
            egress_proxy=env.get("LAB_GATEWAY_EGRESS_PROXY") or None,
            listen=Listener.parse(need("LAB_GATEWAY_LISTEN"), "LAB_GATEWAY_LISTEN"),
            admin_listen=Listener.parse(
                need("LAB_GATEWAY_ADMIN_LISTEN"), "LAB_GATEWAY_ADMIN_LISTEN"
            ),
            admin_secret=need("LAB_GATEWAY_ADMIN_SECRET"),
            **limits,
        )
