"""Write-only provider keys for the gateway.

A key is a one-line file, ``<LAB_ROOT>/secrets/providers/<provider>.key``, which is
exactly where the gateway reads it from (``LAB_GATEWAY_<PROVIDER>_KEY_FILE``, see
deploy/compose/control-plane.yml). A key is checked with the gateway's own rule
(:class:`control.gateway.config.Upstream`), so the dashboard cannot save a key the
gateway would refuse to start with.

The dashboard can set and clear a key but never read one back. What it shows is the
status: set or not, the SHA-256 fingerprint, who changed it and when. The gateway
reads its key files when it starts, so after a change the store runs the configured
reload command (``LAB_DASHBOARD_GATEWAY_RELOAD_CMD``, a JSON list, for example the
compose restart of the gateway service). Without one the status says ``pending``.

Inside the collector container the key directory is not mounted (only the gateway may
mount it), so there :class:`SpooledKeyStore` is used: it queues a request in a state
subpath the dashboard can write, and the root-side ``secrets.sh apply-spool`` writes the
key file, keeps ``LAB_ENABLE_<PROVIDER>`` in step, restarts the gateway and publishes
the key status (fingerprints only) that the dashboard shows.

Every change is audited with the SHA-256 of the whole key configuration. No error,
log line or response carries key material.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request

from control.api.dashboard.auth import require_role
from control.api.dashboard.contracts import AuditEntry, AuditLog, KeyStatus, KeyStore, ViewerSession
from control.api.dashboard.security import SecuritySuite
from control.gateway.config import GatewayConfigError, Upstream
from control.gateway.policy import Provider

__all__ = [
    "KEY_PROVIDERS",
    "CommandReloader",
    "GatewayReloader",
    "KeyRejected",
    "NoReloader",
    "ProviderKeyStore",
    "SpooledKeyStore",
    "keys_router",
]

log = logging.getLogger(__name__)

#: The providers that take a key (Ollama takes none).
KEY_PROVIDERS: Final = (Provider.ANTHROPIC, Provider.OPENAI, Provider.GEMINI)
Reload = Literal["done", "pending", "failed"]
_MAX_BODY_BYTES: Final = 4096


class KeyRejected(ValueError):
    """The provider or the key is not acceptable. The message never quotes the key."""


class GatewayReloader(Protocol):
    """Makes the gateway read its key files again."""

    def reload(self) -> Reload: ...


class NoReloader:
    """No reload command is configured: the operator restarts the gateway."""

    def reload(self) -> Reload:
        return "pending"


class CommandReloader:
    """Runs a fixed command (no shell) and reports whether it succeeded."""

    def __init__(self, argv: list[str], timeout_s: float = 60.0) -> None:
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(a, str) and a for a in argv)
        ):
            raise ValueError("the reload command must be a non-empty list of words")
        self._argv = list(argv)
        self._timeout = timeout_s

    def reload(self) -> Reload:
        try:
            done = subprocess.run(  # noqa: S603  # fixed argv from the host's config
                self._argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return "failed"
        return "done" if done.returncode == 0 else "failed"


class ProviderKeyStore(KeyStore):
    """:class:`KeyStore` on the gateway's key files."""

    def __init__(
        self,
        providers_dir: Path,
        meta_file: Path,
        audit: AuditLog,
        reloader: GatewayReloader | None = None,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._dir = providers_dir
        self._meta = meta_file
        self._audit = audit
        self._reloader = reloader or NoReloader()
        self._clock = clock

    @classmethod
    def from_env(cls, env: Mapping[str, str], lab_root: Path, audit: AuditLog) -> ProviderKeyStore:
        spool = env.get("LAB_DASHBOARD_KEY_SPOOL", "")
        if spool:
            return SpooledKeyStore(Path(spool), audit)
        raw = env.get("LAB_DASHBOARD_GATEWAY_RELOAD_CMD", "")
        reloader: GatewayReloader = NoReloader()
        if raw:
            try:
                reloader = CommandReloader(json.loads(raw))
            except (ValueError, TypeError):
                raise ValueError("LAB_DASHBOARD_GATEWAY_RELOAD_CMD must be a JSON list") from None
        return cls(
            lab_root / "secrets" / "providers",
            Path(env.get("LAB_DASHBOARD_STATE_DIR") or lab_root / "state") / "dashboard-keys.json",
            audit,
            reloader,
        )

    # -- the KeyStore contract ---------------------------------------------------

    def status(self) -> Sequence[KeyStatus]:
        meta = self._read_meta()
        return [self._status_of(provider, meta) for provider in KEY_PROVIDERS]

    def set_key(self, provider: str, secret: str, actor: str) -> KeyStatus:
        name = self._provider(provider)
        self._check(name, secret)
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        after = hashlib.sha256(secret.encode("ascii")).hexdigest()
        tmp = self._write_temp(secret)
        try:
            self._commit(name, actor, "key.set", lambda: os.replace(tmp, self._path(name)), after)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
        return self._finish(name, actor, "key.set")

    def clear_key(self, provider: str, actor: str) -> KeyStatus:
        name = self._provider(provider)
        path = self._path(name)

        def remove() -> None:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()

        self._commit(name, actor, "key.clear", remove, None)
        return self._finish(name, actor, "key.clear")

    # -- steps -------------------------------------------------------------------

    def _commit(
        self,
        name: str,
        actor: str,
        action: str,
        change: Callable[[], None],
        after: str | None,
    ) -> None:
        """Audit first (a change that cannot be audited does not happen), then change."""
        self._record(actor, action, name, "ok", "requested", after=(name, after))
        try:
            change()
        except OSError as exc:
            self._record(actor, action, name, "error", f"write failed: {exc.strerror}")
            raise KeyRejected("the key file could not be written") from None

    def _finish(self, name: str, actor: str, action: str) -> KeyStatus:
        meta = self._read_meta()
        meta[name] = {"by": actor, "at": self._clock().isoformat()}
        self._write_meta(meta)
        outcome = self._reloader.reload()
        if outcome != "done":
            self._record(
                actor, "gateway.reload", name, "error" if outcome == "failed" else "ok", outcome
            )
        status = self._status_of(Provider(name), meta)
        return status.model_copy(update={"reload": outcome})

    def _record(
        self,
        actor: str,
        action: str,
        target: str,
        outcome: str,
        detail: str,
        after: tuple[str, str | None] | None = None,
    ) -> None:
        self._audit.record(
            AuditEntry(
                at=self._clock(),
                actor=actor,
                action=action,
                target=f"provider:{target}",
                outcome=outcome,  # type: ignore[arg-type]
                config_hash=self.config_hash(after),
                detail=detail,
            )
        )

    def config_hash(self, after: tuple[str, str | None] | None = None) -> str:
        """SHA-256 over every provider's key fingerprint (or its absence). With
        ``after`` it is the hash the configuration will have once that provider's
        fingerprint is the one given."""
        changed = dict([after]) if after else {}
        lines = [
            f"{p.value}={(changed[p.value] if p.value in changed else self._fingerprint(p)) or '-'}"
            for p in KEY_PROVIDERS
        ]
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()

    # -- files -------------------------------------------------------------------

    def _path(self, name: str) -> Path:
        return self._dir / f"{name}.key"

    def _fingerprint(self, provider: Provider) -> str | None:
        try:
            raw = self._path(provider.value).read_bytes()[:_MAX_BODY_BYTES]
        except OSError:
            return None
        return hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest() if raw else None

    def _status_of(self, provider: Provider, meta: Mapping[str, Mapping[str, str]]) -> KeyStatus:
        fingerprint = self._fingerprint(provider)
        held = meta.get(provider.value, {})
        at: datetime | None = None
        if fingerprint is not None:
            try:
                at = datetime.fromisoformat(held["at"])
            except (KeyError, ValueError):
                at = datetime.fromtimestamp(self._path(provider.value).stat().st_mtime, UTC)
        return KeyStatus(
            provider=provider.value,
            is_set=fingerprint is not None,
            masked_tail=None,  # not even a tail of a key leaves the file
            updated_at=at,
            fingerprint=fingerprint,
            changed_by=held.get("by"),
        )

    def _write_temp(self, secret: str) -> str:
        """The key in a new 0600 file beside its target, owned like the directory."""
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=".key-")
        try:
            os.fchmod(fd, 0o600)
            info = self._dir.stat()
            with contextlib.suppress(PermissionError, OSError):
                os.fchown(fd, info.st_uid, info.st_gid)
            os.write(fd, secret.encode("ascii") + b"\n")
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            os.unlink(tmp)
            raise
        os.close(fd)
        return tmp

    def _read_meta(self) -> dict[str, dict[str, str]]:
        try:
            data = json.loads(self._meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return (
            {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}
        )

    def _write_meta(self, meta: Mapping[str, Mapping[str, str]]) -> None:
        self._meta.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._meta.parent, prefix=".keys-meta-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(meta, handle)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._meta)

    # -- checks ------------------------------------------------------------------

    @staticmethod
    def _provider(provider: str) -> str:
        if provider not in {p.value for p in KEY_PROVIDERS}:
            raise KeyRejected("unknown provider")
        return provider

    @staticmethod
    def _check(name: str, secret: str) -> None:
        """The gateway's own rule for a key (it also refuses non-ASCII, spaces, newlines)."""
        if not secret.isascii():
            raise KeyRejected("the key is not acceptable: one line of 16 to 512 visible ASCII")
        try:
            Upstream(Provider(name), "https://provider.invalid", secret)
        except GatewayConfigError:
            raise KeyRejected(
                "the key is not acceptable: one line of 16 to 512 visible ASCII"
            ) from None


class SpooledKeyStore(ProviderKeyStore):
    """:class:`KeyStore` for a dashboard that cannot touch the key files.

    A change is a request file (one per provider, 0600) in ``spool_dir``. The root-side
    ``secrets.sh apply-spool`` applies it, and writes ``keys-status.json`` beside the spool: per
    provider the key's fingerprint, who changed it and when. The status here is that file,
    so a request that is still waiting shows as ``pending``.
    """

    def __init__(
        self,
        spool_dir: Path,
        audit: AuditLog,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        super().__init__(spool_dir, spool_dir.parent / "keys-status.json", audit, None, clock=clock)

    def set_key(self, provider: str, secret: str, actor: str) -> KeyStatus:
        name = self._provider(provider)
        self._check(name, secret)
        after = hashlib.sha256(secret.encode("ascii")).hexdigest()
        self._commit(
            name, actor, "key.set", lambda: self._enqueue(name, "set", actor, secret), after
        )
        return self._finish(name, actor, "key.set")

    def clear_key(self, provider: str, actor: str) -> KeyStatus:
        name = self._provider(provider)
        if self._fingerprint(Provider(name)) is None and not self._queued(name):
            raise KeyRejected("no key is set for this provider")
        self._commit(name, actor, "key.clear", lambda: self._enqueue(name, "clear", actor), None)
        return self._finish(name, actor, "key.clear")

    def status(self) -> Sequence[KeyStatus]:
        return [self._pending(status) for status in super().status()]

    def _finish(self, name: str, actor: str, action: str) -> KeyStatus:
        status = self._status_of(Provider(name), self._read_meta())
        return status.model_copy(update={"reload": "pending"})

    def _pending(self, status: KeyStatus) -> KeyStatus:
        return (
            status.model_copy(update={"reload": "pending"})
            if self._queued(status.provider)
            else status
        )

    def _queued(self, name: str) -> bool:
        return self._request_path(name).exists()

    def _request_path(self, name: str) -> Path:
        return self._dir / f"{name}.req"

    def _fingerprint(self, provider: Provider) -> str | None:
        held = self._read_meta().get(provider.value, {})
        value = held.get("fingerprint", "")
        return value if len(value) == 64 and all(c in "0123456789abcdef" for c in value) else None

    def _enqueue(self, name: str, action: str, actor: str, secret: str | None = None) -> None:
        """Write the request atomically; the host helper never sees a half-written one."""
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        body: dict[str, str] = {"action": action, "by": actor, "at": self._clock().isoformat()}
        if secret is not None:
            body["key"] = secret
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=".req-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as handle:
                json.dump(body, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self._request_path(name))
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise


keys_router = APIRouter(prefix="/dashboard/keys", tags=["dashboard-keys"])
_Reader = Annotated[ViewerSession, Depends(require_role("operator", group="keys-read"))]
_Admin = Annotated[ViewerSession, Depends(require_role("admin", group="keys", limit=10))]


@keys_router.get("")
def key_status(request: Request, _: _Reader) -> list[KeyStatus]:
    """Which provider keys are set. Never a key."""
    return list(SecuritySuite.of(request).keys.status())


@keys_router.put("/{provider}")
async def set_key(
    provider: str,
    request: Request,
    session: _Admin,
) -> KeyStatus:
    """Store a provider key from ``{"key": "..."}``. The body is parsed by hand so no
    validation error can quote it back."""
    suite = SecuritySuite.of(request)
    if int(request.headers.get("content-length", "0") or 0) > _MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="body too large")
    raw = (await request.body())[: _MAX_BODY_BYTES + 1]
    try:
        body = json.loads(raw)
        secret = body["key"]
        if len(body) != 1 or not isinstance(secret, str):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise HTTPException(status_code=422, detail='expected {"key": "<string>"}') from None
    try:
        return suite.keys.set_key(provider, secret, session.user)
    except KeyRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@keys_router.delete("/{provider}")
def clear_key(
    provider: str,
    request: Request,
    session: _Admin,
) -> KeyStatus:
    try:
        return SecuritySuite.of(request).keys.clear_key(provider, session.user)
    except KeyRejected as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
