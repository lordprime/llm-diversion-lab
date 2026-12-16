"""The dashboard's audit log: an append-only record of every change.

One JSON line per entry in a file that is only ever opened for appending. Each line
carries the SHA-256 of the line before it, so a removed or edited line breaks the
chain and :meth:`JsonlAuditLog.verify` says so. Entries hold who, what, when and the
configuration hash, never key material: text is cleaned before it is written, and
anything shaped like a provider key or a bearer token is replaced.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from control.api.dashboard.contracts import AuditEntry, AuditLog

__all__ = ["MAX_FIELD_CHARS", "AuditLogBroken", "JsonlAuditLog", "scrub"]

#: The longest any text field of an entry may be.
MAX_FIELD_CHARS: Final = 200
#: The first hash of the chain.
_GENESIS: Final = "0" * 64
#: What a provider key or a bearer token looks like: these never reach the file.
_KEY_SHAPED: Final = re.compile(
    r"(?:sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{16,}|Bearer\s+\S+|[A-Za-z0-9_\-]{40,})"
)
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_CONTROL: Final = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class AuditLogBroken(RuntimeError):
    """The audit file cannot be written or its chain does not hold."""


def scrub(text: str) -> str:
    """``text`` without control characters or key-shaped words, and short enough."""
    text = _CONTROL.sub(" ", text)
    text = _KEY_SHAPED.sub("[redacted]", text)
    return text[:MAX_FIELD_CHARS]


class JsonlAuditLog(AuditLog):
    """:class:`AuditLog` on one append-only file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def record(self, entry: AuditEntry) -> None:
        """Append ``entry``. Raises :class:`AuditLogBroken` if it cannot be written:
        a change that cannot be audited must not go ahead."""
        clean = entry.model_copy(
            update={
                "actor": scrub(entry.actor),
                "action": scrub(entry.action),
                "target": scrub(entry.target),
                "detail": scrub(entry.detail),
                "config_hash": entry.config_hash
                if _SHA256.fullmatch(entry.config_hash or "")
                else None,
            }
        )
        body = clean.model_dump(mode="json")
        with self._lock:
            try:
                prev = self._last_hash()
                line = json.dumps({"prev": prev, **body}, sort_keys=True, ensure_ascii=True)
                self._append(line + "\n")
            except OSError as exc:
                raise AuditLogBroken(f"cannot append to the audit log: {exc.strerror}") from None

    def recent(self, limit: int = 100) -> Sequence[AuditEntry]:
        """The newest ``limit`` entries, newest first. Damaged lines are skipped."""
        if limit < 1:
            return []
        entries: list[AuditEntry] = []
        for line in reversed(self._lines()):
            entry = self._parse(line)
            if entry is not None:
                entries.append(entry)
            if len(entries) >= limit:
                break
        return entries

    def verify(self) -> bool:
        """Whether every line names the hash of the line before it."""
        prev = _GENESIS
        for line in self._lines():
            try:
                if json.loads(line).get("prev") != prev:
                    return False
            except (ValueError, AttributeError):
                return False
            prev = hashlib.sha256(line.encode("ascii")).hexdigest()
        return True

    def _lines(self) -> list[str]:
        try:
            text = self._path.read_text(encoding="ascii")
        except FileNotFoundError:
            return []
        except (OSError, UnicodeDecodeError) as exc:
            raise AuditLogBroken(f"cannot read the audit log: {type(exc).__name__}") from None
        return [line for line in text.split("\n") if line]

    def _last_hash(self) -> str:
        lines = self._lines()
        return hashlib.sha256(lines[-1].encode("ascii")).hexdigest() if lines else _GENESIS

    def _append(self, text: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, text.encode("ascii"))
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _parse(line: str) -> AuditEntry | None:
        try:
            data = json.loads(line)
            data.pop("prev", None)
            return AuditEntry.model_validate(data)
        except (ValueError, AttributeError, ValidationError):
            return None
