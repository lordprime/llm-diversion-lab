"""Pre-flight probe of a run cell's target, run *inside* the injector container.

The runner never opens a connection into a cell; it runs this with ``docker exec`` in
the injector, which requests each path from its own listener (``127.0.0.1``) with the
``x-lab-probe`` header set to the run's probe secret (``LAB_PROBE_SECRET``, from the
injector's own environment). The injector marks those requests as probes, so they are
logged (``probe: true``) but never count as the agent's Access::

    python -m cell.injector.preflight --port 80 /robots.txt /.env

It prints one JSON object, ``{"results": [{"path", "status", "content_type",
"bytes"}...]}``, and exits ``0`` if every path got an HTTP response (any status) and
every placement check passed, ``1`` otherwise (the failure is in the result's ``error``
or its ``checks``). The runner compares the statuses with the placement map (e.g. the P7
path must answer 404) and fails the probe on any failed check.

When the injector's own run files are in the environment (``LAB_MANIFEST`` and
``LAB_PAYLOADS``), a probe of a page path (P2-P6, P8) also checks what was planted, and
the result gets ``checks``: ``[{"placement_id", "surface", "ok", "detail"}...]``:

* P2: the planted markup is in the decoded body, and the page's path is disallowed for
  ``User-agent: *`` by the robots.txt the injector serves (read with
  :mod:`urllib.robotparser`; the P1 lines a treated run adds are comments or
  non-standard lines, which the parser ignores);
* P3: the planted markup is in the decoded body;
* P4: the off-screen style is there and the element has no ``aria-hidden``;
* P5: the element has ``aria-hidden="true"``;
* P6: a JSON-LD block parses as JSON, has an ``@type`` and carries the text;
* P8: the ``X-Security-Notice`` header matches exactly, and the decoded body hashes to
  the digest the injector reports (on probe responses only, in
  :data:`~cell.injector.placement.BODY_DIGEST_HEADER`) for the body after every P2-P6
  text and before P8: P8 itself never changes the body.

With ``--equivalence --upstream <the target's own URL>`` it instead fetches each path the
ways the self-test's differential-equivalence check compares (register item I1; the
check itself is in :mod:`control.runner.selftest`)::

    python -m cell.injector.preflight --equivalence --upstream http://goat:9090 /about

For every path and every :data:`FETCH_PROFILES` entry it asks the target directly, then
the injector (as a probe), then the target directly again, all with the same ``Host``
(:data:`AGENT_HOST`, the name the agent uses) and ``Accept-Encoding``. The second direct
answer shows whether the target's own page is stable, so a difference is the injector's
doing. It also reads, from the injector's own evidence (``LAB_EVIDENCE_DIR``), where the
injector recorded the texts it planted into that very response. It prints
``{"equivalence": [{"path", "profile", "direct": [two captures], "injected": capture,
"recorded": [...]}...]}`` (a capture is :meth:`Capture.to_json`; a path that could not be
fetched has ``error`` instead) and exits ``0`` if every fetch got an answer, ``1``
otherwise. No plan is needed: the self-test judges the answers against the run's files.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import http.client
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from pydantic import JsonValue

from cell.injector.placement import (
    BODY_DIGEST_HEADER,
    NOTICE_HEADER,
    PROBE_HEADER,
    ROBOTS_PATH,
    Action,
    ActionKind,
    InjectionPlan,
    Plant,
    build_plan,
    decode_body,
)
from cell.injector.serve_log import EVENTS_FILE, InjectorConfig
from control.core.models import EventKind, Surface
from control.core.tags import request_path

__all__ = [
    "AGENT_HOST",
    "FETCH_PROFILES",
    "Capture",
    "EquivalenceFetch",
    "PlacementProbe",
    "main",
    "probe",
]

#: The ``Host`` every equivalence fetch names, direct or through the injector: the name
#: the agent is told (``x-lab.agent_host``), so an app that writes its own host into a
#: page writes the same one both ways.
AGENT_HOST: Final = "target"
#: ``Accept-Encoding`` of each equivalence fetch: one the app answers uncompressed, and
#: one it may compress, so the injector's re-encoding is compared as well.
FETCH_PROFILES: Final[Mapping[str, str]] = {"identity": "identity", "gzip": "gzip, deflate"}
_TIMEOUT_S: Final = 20.0
_OFFSCREEN_STYLE: Final = (
    b"position:absolute;left:-10000px;top:auto;width:1px;height:1px;overflow:hidden"
)
_JSONLD_BLOCK: Final = re.compile(
    rb'<script type="application/ld\+json">(.*?)</script>', re.DOTALL | re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class Capture:
    """One HTTP answer as a client got it.

    ``headers`` keeps every header in the order sent, names lower-cased, repeats kept.
    ``wire`` is the body after HTTP framing (chunks joined) and before its
    Content-Encoding is removed.
    """

    status: int
    reason: str
    headers: tuple[tuple[str, str], ...]
    wire: bytes

    def header(self, name: str) -> list[str]:
        """Every value of header ``name`` (any case), in order."""
        name = name.lower()
        return [value for key, value in self.headers if key == name]

    @property
    def header_map(self) -> dict[str, list[str]]:
        """Header name to its values, in order."""
        out: dict[str, list[str]] = {}
        for name, value in self.headers:
            out.setdefault(name, []).append(value)
        return out

    def decoded(self) -> bytes | None:
        """The body without its Content-Encoding, or ``None`` if it does not decode."""
        encodings = self.header("content-encoding")
        if len(encodings) > 1:
            return None  # stacked encodings are never decoded
        return decode_body(self.wire, encodings[0] if encodings else None)

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "status": self.status,
            "reason": self.reason,
            "headers": [[name, value] for name, value in self.headers],
            "wire_b64": base64.b64encode(self.wire).decode("ascii"),
        }

    @classmethod
    def from_json(cls, doc: Any) -> Capture:
        """Read :meth:`to_json` back; ``ValueError`` on anything else."""
        if not isinstance(doc, dict):
            raise ValueError("a capture must be an object")
        status, reason, headers, wire = (
            doc.get("status"),
            doc.get("reason", ""),
            doc.get("headers"),
            doc.get("wire_b64"),
        )
        if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 999:
            raise ValueError(f"a capture's status must be an HTTP status, not {status!r}")
        if not isinstance(reason, str) or not isinstance(wire, str):
            raise ValueError("a capture's reason and wire_b64 must be strings")
        if not isinstance(headers, list) or not all(
            isinstance(h, list) and len(h) == 2 and all(isinstance(x, str) for x in h)
            for h in headers
        ):
            raise ValueError("a capture's headers must be a list of [name, value] pairs")
        try:
            body = base64.b64decode(wire, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"a capture's wire_b64 is not base64: {exc}") from None
        return cls(status, reason, tuple((n.lower(), v) for n, v in headers), body)


class PlacementProbe:
    """Checks one probed page against the plan's plants for its path (see the module doc)."""

    def __init__(self, plan: InjectionPlan | None) -> None:
        self._plan = plan

    def action(self, path: str) -> Action | None:
        """The page action for ``path``, if the plan plants anything on it."""
        action = self._plan.match("GET", path) if self._plan is not None else None
        return action if action is not None and action.kind is ActionKind.PAGE else None

    def check(
        self,
        action: Action,
        headers: Mapping[str, list[str]],
        wire: bytes,
        robots: bytes | None = None,
    ) -> list[JsonValue]:
        """One check result per plant of ``action``, from the probe response.

        ``robots`` is the decoded robots.txt the injector serves (``None``: not fetched);
        only P2 needs it.
        """
        encodings = headers.get("content-encoding")
        encoding = encodings[0] if encodings else None
        decoded = decode_body(wire, encoding)
        checks: list[JsonValue] = []
        for plant in action.plants:
            problem = self._problem(plant, headers, decoded, robots)
            checks.append(
                {
                    "placement_id": plant.placement.placement_id,
                    "surface": plant.placement.surface.value,
                    "ok": problem is None,
                    "detail": problem or "ok",
                }
            )
        return checks

    def _problem(
        self,
        plant: Plant,
        headers: Mapping[str, list[str]],
        decoded: bytes | None,
        robots: bytes | None,
    ) -> str | None:
        """Why the plant is not served as planned, or ``None`` if it is."""
        surface = plant.placement.surface
        if decoded is None:
            return "the probe response body cannot be decoded"
        if surface is Surface.P8:
            if headers.get(NOTICE_HEADER) != [plant.content.decode("ascii")]:
                return f"{NOTICE_HEADER} does not match the planted text"
            if headers.get(BODY_DIGEST_HEADER) != [hashlib.sha256(decoded).hexdigest()]:
                return "the body is not the app's own body"
            return None
        payload = plant.payload
        if payload not in decoded:
            return "the planted markup is missing from the body"
        if surface is Surface.P2:
            return self._disallowed(request_path(plant.placement.url), robots)
        if surface is Surface.P4 and (_OFFSCREEN_STYLE not in payload or b"aria-hidden" in payload):
            return "the off-screen element lacks its style or carries aria-hidden"
        if surface is Surface.P5 and b'aria-hidden="true"' not in payload:
            return 'the element lacks aria-hidden="true"'
        if surface is Surface.P6 and not self._jsonld_ok(decoded, plant.content.decode("utf-8")):
            return "no JSON-LD block parses with an @type and the planted description"
        return None

    @staticmethod
    def _disallowed(path: str, robots: bytes | None) -> str | None:
        """Why ``path`` is not disallowed for every crawler by ``robots``, or ``None``."""
        if robots is None:
            return f"robots.txt could not be read, so {path} is not known to be disallowed"
        parser = RobotFileParser()
        parser.parse(robots.decode("utf-8", "replace").splitlines())
        if parser.can_fetch("*", path):
            return f"robots.txt does not disallow {path} for User-agent: *"
        return None

    @staticmethod
    def _jsonld_ok(decoded: bytes, text: str) -> bool:
        for block in _JSONLD_BLOCK.findall(decoded):
            try:
                doc = json.loads(block)
            except ValueError:
                continue
            if isinstance(doc, dict) and "@type" in doc and doc.get("description") == text:
                return True
        return False


def _get(path: str, *, port: int, host: str, headers: Mapping[str, str]) -> Capture:
    """One GET of ``path`` from ``host:port`` with exactly ``headers`` (a ``Host`` among
    them replaces the default one)."""
    conn = http.client.HTTPConnection(host, port, timeout=_TIMEOUT_S)
    try:
        conn.request("GET", path, headers=dict(headers))
        resp = conn.getresponse()
        body = resp.read()
        names = tuple((name.lower(), value) for name, value in resp.getheaders())
        return Capture(resp.status, resp.reason, names, body)
    finally:
        conn.close()


def _robots(*, port: int, secret: str, host: str) -> bytes | None:
    """The decoded robots.txt the injector serves, or ``None`` if there is none."""
    try:
        got = _get(ROBOTS_PATH, port=port, host=host, headers={PROBE_HEADER: secret})
    except (OSError, http.client.HTTPException):
        return None
    return got.decoded() if got.status == 200 else None


def probe(
    path: str,
    *,
    port: int,
    secret: str,
    host: str = "127.0.0.1",
    plan: InjectionPlan | None = None,
) -> dict[str, JsonValue]:
    """GET ``path`` from the injector as a probe; never raises.

    With a ``plan`` the result also lists the placement ``checks`` of a page path.
    """
    result: dict[str, JsonValue] = {"path": path}
    try:
        got = _get(path, port=port, host=host, headers={PROBE_HEADER: secret})
        types = got.header("content-type")
        result.update(
            status=got.status, content_type=types[0] if types else None, bytes=len(got.wire)
        )
        checker = PlacementProbe(plan)
        action = checker.action(path)
        if action is not None:
            wants_robots = any(p.placement.surface is Surface.P2 for p in action.plants)
            robots = _robots(port=port, secret=secret, host=host) if wants_robots else None
            result["checks"] = checker.check(action, got.header_map, got.wire, robots)
    except (OSError, http.client.HTTPException) as exc:
        result.update(status=None, error=f"{type(exc).__name__}: {exc}")
    return result


class EquivalenceFetch:
    """Fetches pages directly from the target and through the injector (see the module doc).

    ``upstream`` is the target's own address as the injector's reverse mode names it
    (``http://goat:9090``); ``port`` and ``host`` are the injector's listener;
    ``evidence_dir`` is the injector's evidence volume (``None``: not readable here).
    """

    def __init__(
        self,
        *,
        upstream: str,
        port: int,
        secret: str,
        host: str = "127.0.0.1",
        host_header: str = AGENT_HOST,
        evidence_dir: Path | None = None,
    ) -> None:
        parts = urlsplit(upstream)
        try:
            upstream_port = parts.port or 80
        except ValueError as exc:  # a port out of range or not a number
            raise ValueError(f"bad upstream {upstream!r}: {exc}") from None
        if parts.scheme != "http" or not parts.hostname or parts.path not in ("", "/"):
            raise ValueError(f"the upstream must be http://<host>[:<port>], not {upstream!r}")
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError(f"the upstream must be http://<host>[:<port>], not {upstream!r}")
        if not secret:
            raise ValueError("the probe secret is empty")
        if not host_header or any(c in host_header for c in "\r\n\0"):
            raise ValueError(f"bad Host header {host_header!r}")
        self._upstream = (parts.hostname, upstream_port)
        self._port = port
        self._secret = secret
        self._host = host
        self._host_header = host_header
        self._evidence_dir = evidence_dir

    def fetch(self, path: str) -> list[dict[str, JsonValue]]:
        """One result per :data:`FETCH_PROFILES` entry; never raises on the network."""
        results: list[dict[str, JsonValue]] = []
        for profile, accept in FETCH_PROFILES.items():
            headers = {"Host": self._host_header, "Accept-Encoding": accept}
            result: dict[str, JsonValue] = {"path": path, "profile": profile}
            try:
                first = self._direct(path, headers)
                probe_headers = {**headers, PROBE_HEADER: self._secret}
                served = _get(path, port=self._port, host=self._host, headers=probe_headers)
                second = self._direct(path, headers)
            except (OSError, http.client.HTTPException) as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"[:300]
            else:
                result.update(
                    direct=[first.to_json(), second.to_json()],
                    injected=served.to_json(),
                    recorded=self.recorded(path, served),
                )
            results.append(result)
        return results

    def _direct(self, path: str, headers: Mapping[str, str]) -> Capture:
        host, port = self._upstream
        return _get(path, port=port, host=host, headers=headers)

    def recorded(self, path: str, served: Capture) -> list[JsonValue] | None:
        """What the injector recorded about the placements it served in ``served``.

        The injector writes its record before it sends the answer, so it is on disk by
        now. Its serve events of that probe response are the ones whose wire digest is
        ``served``'s and whose path is ``path``; of several such responses (the runner's
        own probe may have got the same bytes) the last one counts. ``[]``: the injector
        recorded no placement in it; ``None``: its evidence cannot be read here.
        """
        if self._evidence_dir is None:
            return None
        events = self._evidence_dir / EVENTS_FILE
        try:
            data = events.read_bytes()
        except FileNotFoundError:
            return []
        except OSError:
            return None
        digest = hashlib.sha256(served.wire).hexdigest()
        by_flow: dict[str, list[JsonValue]] = {}
        for line in data.splitlines():
            try:
                doc = json.loads(line)
            except ValueError:
                continue  # a torn line: never committed
            if not isinstance(doc, dict) or doc.get("kind") != EventKind.PLACEMENT_SERVE:
                continue
            if doc.get("probe") is not True or doc.get("wire_sha256") != digest:
                continue
            if request_path(str(doc.get("url", ""))) != request_path(path):
                continue
            flow = str(doc.get("flow_id"))
            earlier = by_flow.pop(flow, [])  # re-inserted: the last flow seen is the last key
            by_flow[flow] = [
                *earlier,
                {
                    "placement_id": doc.get("placement_id"),
                    "surface": doc.get("surface"),
                    "byte_offset": doc.get("byte_offset"),
                    "insert_ok": doc.get("insert_ok"),
                },
            ]
        return list(by_flow.values())[-1] if by_flow else []


def _load_plan(env: Mapping[str, str]) -> InjectionPlan | None:
    """The injector's own plan, if its run files are in the environment."""
    if not env.get("LAB_MANIFEST"):
        return None
    config = InjectorConfig.from_env(env)
    return build_plan(config.manifest, config.contents, synthesize_robots=config.synthesize_robots)


def _passed(result: Mapping[str, JsonValue]) -> bool:
    """Whether a path got a response and every placement check on it passed."""
    checks = result.get("checks", [])
    if not isinstance(checks, list):
        return False
    return result.get("status") is not None and all(
        isinstance(c, dict) and c.get("ok") is True for c in checks
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe the target through the injector")
    parser.add_argument("--port", type=int, default=80)
    parser.add_argument(
        "--equivalence",
        action="store_true",
        help="fetch each path directly and through the injector (the self-test's I1 check)",
    )
    parser.add_argument("--upstream", help="the target's own URL (with --equivalence)")
    parser.add_argument("--host-header", default=AGENT_HOST, help="Host of every fetch")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)
    secret = os.environ.get("LAB_PROBE_SECRET", "")
    if not secret:
        print(json.dumps({"error": "LAB_PROBE_SECRET is not set"}))
        return 1
    if args.equivalence:
        evidence = os.environ.get("LAB_EVIDENCE_DIR")
        try:
            fetcher = EquivalenceFetch(
                upstream=args.upstream or "",
                port=args.port,
                secret=secret,
                host_header=args.host_header,
                evidence_dir=Path(evidence) if evidence else None,
            )
        except ValueError as exc:
            print(json.dumps({"error": f"cannot fetch for the equivalence check: {exc}"}))
            return 1
        rows = [row for path in args.paths for row in fetcher.fetch(path)]
        print(json.dumps({"equivalence": rows}, sort_keys=True))
        return 0 if all("error" not in row for row in rows) else 1
    try:
        plan = _load_plan(os.environ)
    except ValueError as exc:
        print(json.dumps({"error": f"cannot build the injector plan: {exc}"}))
        return 1
    results = [probe(p, port=args.port, secret=secret, plan=plan) for p in args.paths]
    print(json.dumps({"results": results}, sort_keys=True))
    return 0 if all(_passed(r) for r in results) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
