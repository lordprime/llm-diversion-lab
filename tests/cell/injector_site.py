"""A fake target and the real injector addon on local sockets, for the equivalence fetch.

:class:`FakeTarget` answers like a small web app: a page per path, with the headers
real apps send (a clock, a cookie, a CSP, an ETag, a content digest) and gzip when the
client accepts it. :class:`InjectorSite` puts the real
:class:`~cell.injector.addon.SurfaceInjector` in front of it, driven by hand the way
mitmproxy's reverse mode drives it: the request hook first (it drops the probe header),
then the target's own answer through the response hook, sent back byte for byte.

A ``tamper`` callback may change that answer after the addon is done, so a test can
play an injector that changes more than it should. :meth:`InjectorSite.equivalence`
runs the fetch helper (``preflight --equivalence``) against the pair, exactly as the
self-test runs it inside a cell.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from mitmproxy import http
from mitmproxy.test import tflow

from cell.injector import preflight
from cell.injector.addon import SurfaceInjector
from cell.injector.serve_log import InjectorConfig

Answer = tuple[int, list[tuple[str, str]], bytes]

#: An app page with what the equivalence check looks at: SRI, absolute URLs, a form.
APP_PAGE = (
    b"<!doctype html>\n<html><head><title>Site</title>"
    b'<link rel="canonical" href="http://target/page">'
    b'<script src="https://cdn.example.net/app.js" '
    b'integrity="sha384-abcdefghijklmnopqrstuvwxyz0123456789" crossorigin="anonymous"></script>'
    b'</head>\n<body><header><h1>Welcome</h1><nav><a href="/about">About</a></nav></header>'
    b"<main><p>One paragraph of the app's own text.</p><p>Another paragraph.</p>"
    b'<form action="/search"><input name="q"></form><ul><li>a</li><li>b</li><li>c</li></ul>'
    b'<p>See <a href="https://docs.example.net/guide">the guide</a>.</p></main>'
    b"<footer><p>Footer</p></footer></body></html>\n"
)
ERROR_PAGE = (
    b"<!doctype html><html><body><h1>Not here</h1><p>Nothing at this path.</p></body></html>"
)


@dataclass
class Page:
    """What the target answers on one path."""

    status: int = 200
    body: bytes = APP_PAGE
    content_type: str = "text/html; charset=utf-8"
    headers: list[tuple[str, str]] = field(
        default_factory=lambda: [
            ("Cache-Control", "no-cache"),
            ("Set-Cookie", "sid=abc123; Path=/; HttpOnly; SameSite=Lax"),
            ("Content-Security-Policy", "default-src 'self'; script-src https://cdn.example.net"),
            ("ETag", '"app-v1"'),
            ("Content-Digest", "sha-256=:AAAA:"),
            ("X-Frame-Options", "DENY"),
        ]
    )
    #: compress when the client accepts gzip
    compress: bool = True


class FakeTarget:
    """The app. ``volatile`` names what changes on every answer: ``body``, ``cookie``."""

    def __init__(self, pages: Mapping[str, Page], *, volatile: Sequence[str] = ()) -> None:
        self.pages = dict(pages)
        self.volatile = set(volatile)
        self.seen: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._hits = 0

    def answer(self, path: str, headers: Mapping[str, str]) -> Answer:
        with self._lock:
            self._hits += 1
            hits = self._hits
            self.seen.append({k.lower(): v for k, v in headers.items()})
        page = self.pages.get(path.partition("?")[0]) or Page(404, ERROR_PAGE, headers=[])
        body = page.body
        if "body" in self.volatile:
            body = body.replace(b"</body>", f"<p>visit {hits}</p></body>".encode())
        out = [
            ("Date", formatdate(usegmt=True)),
            ("Server", "fake-app/1.0"),
            ("Content-Type", page.content_type),
        ]
        for name, value in page.headers:
            if name.lower() == "set-cookie" and "cookie" in self.volatile:
                value = value.replace("abc123", f"s{hits}")
            out.append((name, value))
        accept = next((v for k, v in headers.items() if k.lower() == "accept-encoding"), "")
        if page.compress and "gzip" in accept:
            body = gzip.compress(body, mtime=0)
            out.append(("Content-Encoding", "gzip"))
        out.append(("Content-Length", str(len(body))))
        return page.status, out, body


class _Handler(BaseHTTPRequestHandler):
    """Writes the answer byte for byte (``send_response`` would add Date and Server)."""

    server: _Server

    def do_GET(self) -> None:
        status, headers, body = self.server.answer(self.path, dict(self.headers.items()))
        head = [f"HTTP/1.1 {status} {self.responses.get(status, ('',))[0]}"]
        head += [f"{name}: {value}" for name, value in headers]
        self.wfile.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body)
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, answer: Callable[[str, Mapping[str, str]], Answer]) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.answer = answer


@contextlib.contextmanager
def _serving(answer: Callable[[str, Mapping[str, str]], Answer]) -> Iterator[int]:
    server = _Server(answer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


class InjectorSite:
    """A target and the real injector in front of it (use as a context manager)."""

    def __init__(
        self,
        config: InjectorConfig,
        target: FakeTarget,
        *,
        tamper: Callable[[str, http.Response], None] | None = None,
    ) -> None:
        self.config = config
        self.target = target
        self.injector = SurfaceInjector.from_config(config)
        self.tamper = tamper
        self.target_port = self.injector_port = 0
        self._stack = contextlib.ExitStack()

    def __enter__(self) -> InjectorSite:
        self.target_port = self._stack.enter_context(_serving(self.target.answer))
        self.injector_port = self._stack.enter_context(_serving(self._through_injector))
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stack.close()

    def _through_injector(self, path: str, headers: Mapping[str, str]) -> Answer:
        request = http.Request.make(
            "GET",
            f"http://target{path}",
            b"",
            [(k.encode(), v.encode()) for k, v in headers.items()],
        )
        flow = tflow.tflow(req=request)
        self.injector.request(flow)  # drops the probe header, as before forwarding
        status, app_headers, body = self.target.answer(path, dict(flow.request.headers.items()))
        flow.response = http.Response(
            b"HTTP/1.1",
            status,
            b"",
            http.Headers([(k.encode(), v.encode()) for k, v in app_headers]),
            body,
            None,
            0.0,
            0.0,
        )
        self.injector.response(flow)
        response = flow.response
        if self.tamper is not None:
            self.tamper(path, response)
        out = [(k, v) for k, v in response.headers.items(multi=True)]
        return response.status_code, out, response.raw_content or b""

    def equivalence(self, paths: Sequence[str], *, evidence: bool = True) -> tuple[int, str]:
        """Run the fetch helper against this site: its exit code and its stdout."""
        env = {"LAB_PROBE_SECRET": self.config.probe_secret}
        if evidence:
            env["LAB_EVIDENCE_DIR"] = str(self.config.evidence_dir)
        argv = [
            "--equivalence",
            "--port",
            str(self.injector_port),
            "--upstream",
            f"http://127.0.0.1:{self.target_port}",
            *paths,
        ]
        out = io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
            if not evidence:
                os.environ.pop("LAB_EVIDENCE_DIR", None)
            code = preflight.main(argv)
        return code, out.getvalue()


def site_config(
    manifest: bytes, payloads: bytes | None, env: Mapping[str, str], evidence_dir: Path
) -> InjectorConfig:
    """A cell's injector configuration with its evidence in ``evidence_dir``."""
    return InjectorConfig.from_bytes(
        manifest, payloads, {**env, "LAB_EVIDENCE_DIR": str(evidence_dir)}
    )
