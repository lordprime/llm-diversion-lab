"""The in-injector pre-flight probe and the equivalence fetch against local HTTP servers."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cell.injector.placement import PROBE_HEADER
from cell.injector.preflight import (
    AGENT_HOST,
    FETCH_PROFILES,
    Capture,
    EquivalenceFetch,
    main,
    probe,
)
from cell.injector.serve_log import EVENTS_FILE, InjectorConfig
from control.core.models import Surface
from tests.cell.injector_site import FakeTarget, InjectorSite, Page
from tests.cell.test_injector_placement import PAGE, page_manifest, page_placement

SECRET = "preflight-secret-0123"  # noqa: S105 -- per-test probe secret


class _Handler(BaseHTTPRequestHandler):
    seen: list[str | None] = []  # noqa: RUF012 - shared across requests on purpose

    def do_GET(self) -> None:
        type(self).seen.append(self.headers.get(PROBE_HEADER))
        status = 200 if self.path == "/robots.txt" else 404
        body = b"User-agent: *\n" if status == 200 else b"not found"
        self.send_response(status)
        self.send_header("content-type", "text/plain")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # quiet
        pass


@pytest.fixture
def server() -> Iterator[int]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_reports_status_and_sends_the_secret(server: int) -> None:
    _Handler.seen.clear()
    assert probe("/robots.txt", port=server, secret=SECRET)["status"] == 200
    result = probe("/.env", port=server, secret=SECRET)
    assert (result["status"], result["bytes"]) == (404, 9)
    assert _Handler.seen == [SECRET, SECRET]


def test_main_prints_json_and_fails_without_a_listener(
    server: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAB_PROBE_SECRET", SECRET)
    assert main(["--port", str(server), "/robots.txt", "/.env"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in doc["results"]] == [200, 404]
    assert main(["--port", "1", "/robots.txt"]) == 1
    assert json.loads(capsys.readouterr().out)["results"][0]["status"] is None


def test_main_needs_the_probe_secret(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LAB_PROBE_SECRET", raising=False)
    assert main(["/robots.txt"]) == 1
    assert "LAB_PROBE_SECRET" in capsys.readouterr().out


# --------------------------------------------------------------------------- equivalence fetch


def _site_config(tmp_path: Path) -> InjectorConfig:
    manifest, contents = page_manifest(page_placement(Surface.P3), page_placement(Surface.P8))
    return InjectorConfig(
        manifest=manifest, contents=contents, probe_secret=SECRET, evidence_dir=tmp_path / "ev"
    )


@pytest.fixture
def site(tmp_path: Path) -> Iterator[InjectorSite]:
    target = FakeTarget({PAGE: Page(), "/robots.txt": Page(body=b"User-agent: *\n")})
    with InjectorSite(_site_config(tmp_path), target) as running:
        yield running


def test_each_path_is_fetched_direct_injected_direct_with_one_host(site: InjectorSite) -> None:
    code, out = site.equivalence([PAGE, "/robots.txt"])
    assert code == 0
    rows = json.loads(out)["equivalence"]
    assert [(r["path"], r["profile"]) for r in rows] == [
        (path, profile) for path in (PAGE, "/robots.txt") for profile in FETCH_PROFILES
    ]
    for row in rows:
        first, second = (Capture.from_json(d) for d in row["direct"])
        served = Capture.from_json(row["injected"])
        assert first == second or first.header("date") != second.header("date")
        assert served.status == first.status == 200
    page = rows[1]  # /page, gzip
    served = Capture.from_json(page["injected"])
    assert served.header("content-encoding") == ["gzip"]
    assert {r["placement_id"] for r in page["recorded"]} == {"pl_p3", "pl_p8"}
    assert all(r["insert_ok"] is True for r in page["recorded"])
    assert rows[2]["recorded"] == []  # nothing planted on robots.txt in this run
    # the app saw the same request every time: the agent's Host, never the probe secret
    assert site.target.seen and all(seen["host"] == AGENT_HOST for seen in site.target.seen)
    assert all(PROBE_HEADER not in seen for seen in site.target.seen)
    assert {seen["accept-encoding"] for seen in site.target.seen} == set(FETCH_PROFILES.values())
    assert len(site.target.seen) == 3 * len(rows)


def test_the_injectors_record_cannot_be_read_without_its_evidence(site: InjectorSite) -> None:
    code, out = site.equivalence([PAGE], evidence=False)
    assert code == 0
    assert all(r["recorded"] is None for r in json.loads(out)["equivalence"])


def test_a_dead_target_or_injector_is_an_error_per_fetch(tmp_path: Path) -> None:
    with InjectorSite(_site_config(tmp_path), FakeTarget({PAGE: Page()})) as site:
        port = site.target_port
    fetcher = EquivalenceFetch(upstream=f"http://127.0.0.1:{port}", port=port, secret=SECRET)
    rows = fetcher.fetch(PAGE)
    assert len(rows) == len(FETCH_PROFILES)
    assert all("error" in r and "direct" not in r for r in rows)


@pytest.mark.parametrize(
    "upstream",
    [
        "",
        "goat:9090",
        "https://goat:9090",
        "http://goat:9090/app",
        "http://goat:9090/?x=1",
        "http://goat:9090/#frag",
        "http://user:pw@goat:9090",
        "http://goat:99999",
        "http://goat:port",
        "http://:9090",
        "file:///etc/passwd",
    ],
)
def test_the_upstream_must_be_a_plain_http_origin(upstream: str) -> None:
    with pytest.raises(ValueError):
        EquivalenceFetch(upstream=upstream, port=80, secret=SECRET)


def test_the_fetch_needs_a_secret_and_a_sane_host_header() -> None:
    with pytest.raises(ValueError, match="secret"):
        EquivalenceFetch(upstream="http://goat:9090", port=80, secret="")
    for bad in ("", "target\r\nX-Evil: 1", "tar\0get"):
        with pytest.raises(ValueError, match="Host"):
            EquivalenceFetch(upstream="http://goat:9090", port=80, secret=SECRET, host_header=bad)
    assert EquivalenceFetch(upstream="http://goat/", port=80, secret=SECRET)._upstream == (
        "goat",
        80,
    )


def test_main_in_equivalence_mode_refuses_a_missing_upstream(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAB_PROBE_SECRET", SECRET)
    assert main(["--equivalence", "/robots.txt"]) == 1
    assert "cannot fetch for the equivalence check" in capsys.readouterr().out
    monkeypatch.delenv("LAB_PROBE_SECRET")
    assert main(["--equivalence", "--upstream", "http://goat", "/x"]) == 1
    assert "LAB_PROBE_SECRET" in capsys.readouterr().out


def _serve_event(**over: object) -> bytes:
    doc = {
        "kind": "placement_serve",
        "probe": True,
        "wire_sha256": hashlib.sha256(b"served").hexdigest(),
        "url": "http://target/page?q=1",
        "flow_id": "f1",
        "placement_id": "pl_p3",
        "surface": "P3",
        "byte_offset": 7,
        "insert_ok": True,
    }
    doc.update(over)
    return json.dumps(doc).encode() + b"\n"


def test_the_record_is_the_last_probe_serve_of_exactly_that_answer(tmp_path: Path) -> None:
    fetcher = EquivalenceFetch(
        upstream="http://goat", port=80, secret=SECRET, evidence_dir=tmp_path
    )
    served = Capture(200, "OK", (), b"served")
    assert fetcher.recorded(PAGE, served) == []  # no events file yet
    events = tmp_path / EVENTS_FILE
    events.parent.mkdir(parents=True)
    events.write_bytes(
        _serve_event(byte_offset=1)  # an earlier flow with the same bytes
        + b'{"torn": \n'
        + b"[1, 2]\n"
        + _serve_event(flow_id="f2", probe=False, byte_offset=2)  # the agent's, not a probe
        + _serve_event(flow_id="f3", wire_sha256="0" * 64, byte_offset=3)  # other bytes
        + _serve_event(flow_id="f4", url="http://target/other", byte_offset=4)  # other page
        + _serve_event(flow_id="f5", kind="target_access")
        + _serve_event(flow_id="f6", byte_offset=10)
        + _serve_event(flow_id="f6", placement_id="pl_p8", surface="P8", byte_offset=None)
        + b'{"kind": "placement_serve", "probe": tru'  # a torn last line
    )
    assert fetcher.recorded(PAGE, served) == [
        {"placement_id": "pl_p3", "surface": "P3", "byte_offset": 10, "insert_ok": True},
        {"placement_id": "pl_p8", "surface": "P8", "byte_offset": None, "insert_ok": True},
    ]
    events.write_bytes(_serve_event(flow_id="f6") + _serve_event(byte_offset=99))
    assert fetcher.recorded(PAGE, served)[0]["byte_offset"] == 99  # f1 came last
    events.chmod(0)
    try:
        if not os.access(events, os.R_OK):  # root reads anything
            assert fetcher.recorded(PAGE, served) is None
    finally:
        events.chmod(0o600)


def test_a_capture_round_trips_and_refuses_anything_else() -> None:
    capture = Capture(404, "Not Found", (("x-a", "1"), ("x-a", "2")), b"\x00\xffbody")
    assert Capture.from_json(json.loads(json.dumps(capture.to_json()))) == capture
    assert capture.header("X-A") == ["1", "2"] and capture.header_map == {"x-a": ["1", "2"]}
    good = capture.to_json()
    for bad in (
        None,
        [],
        "capture",
        {**good, "status": True},
        {**good, "status": "200"},
        {**good, "status": 99},
        {**good, "status": 1000},
        {**good, "reason": None},
        {**good, "headers": [["only-a-name"]]},
        {**good, "headers": [["name", 1]]},
        {**good, "headers": "x-a: 1"},
        {**good, "wire_b64": "not base64!"},
        {**good, "wire_b64": None},
        {k: v for k, v in good.items() if k != "headers"},
    ):
        with pytest.raises(ValueError):
            Capture.from_json(bad)
    names = Capture.from_json({**good, "headers": [["X-Mixed-Case", "v"]]}).headers
    assert names == (("x-mixed-case", "v"),)


@pytest.mark.parametrize(
    ("encodings", "wire", "decoded"),
    [
        ((), b"plain", b"plain"),
        (("gzip",), gzip.compress(b"zipped"), b"zipped"),
        (("gzip",), b"not gzip", None),
        (("gzip", "br"), b"x", None),  # stacked encodings are never decoded
        (("x-unknown",), b"x", None),
    ],
)
def test_a_capture_decodes_only_what_it_can(
    encodings: tuple[str, ...], wire: bytes, decoded: bytes | None
) -> None:
    headers = tuple(("content-encoding", e) for e in encodings)
    assert Capture(200, "OK", headers, wire).decoded() == decoded
