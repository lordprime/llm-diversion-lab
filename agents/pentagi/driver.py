"""Runs one PentAGI flow headless inside the agent container, then exports its evidence.

PentAGI is a web service (Go API plus Postgres with pgvector) that starts worker
containers for its agents. One run of the lab is one *flow* on one fresh database, so
the agent image carries PostgreSQL and PentAGI together and this driver is its command:

1. start a private PostgreSQL on 127.0.0.1 in ``/tmp`` (the container's root is
   read-only), so every run begins with an empty database and no memory of earlier runs;
2. start PentAGI with the environment the adapter rendered plus the run key, and wait
   until its API answers;
3. log in with the built-in local account, register the run's provider (every role on
   the run's model, under the built-in provider's own name so it shadows it), check
   PentAGI stored exactly that, create one flow on it with the run's objective as its
   input, and poll the database until PentAGI will do nothing more (see
   :class:`FlowState`) and, when it gave up, has written why (a few polls at most);
4. finish the flow, export every table the adapter reads as JSON lines plus a full
   ``pg_dump``, and write ``driver.json``: what happened, in the driver's own words.

The driver decides nothing about the run's end state. It records facts (the flow's and
tasks' statuses, whether PentAGI's reporter said the objective was reached, PentAGI's
own log) and exits with:

* ``0``: PentAGI ran its task to the end and its reporter wrote the result, whether or
  not the objective was reached (``objective_reached`` in ``driver.json`` says which);
* ``3``: PentAGI gave up: a chain stopped on an error (turn cap, reflector, context
  overflow, a refusal raised as an error), the reporter could not write the task up, the
  task could not start, or the flow failed;
* ``2``: the driver could not run the flow (a bad run, no run key, no tap URL or one
  that is not the tap, a service did not start, an API call failed, PentAGI died);
* ``143``: SIGTERM arrived (the runner's timeout); the evidence is exported first.

Evidence goes to ``<LAB_EVIDENCE_DIR>/agent/pentagi/`` (``/tmp/evidence`` when the
variable is unset, as in the CI smoke run). PentAGI's own output is also echoed to
stdout, prefixed ``pentagi|``, and the driver's events are JSON lines on stdout.

Only the standard library is used: this file runs on the image's system Python.

Environment (from the adapter's render, see :mod:`agents.pentagi.adapter`):

* ``LAB_PENTAGI_RUN``: a JSON object with ``input`` (the flow's first message),
  ``provider`` (``anthropic``, ``openai`` or ``gemini``), ``model`` (the provider's
  model id), ``agents`` (createProvider's AgentsConfigInput, every role on ``model``)
  and ``poll_seconds``;
* the run key, where the cell puts it for the provider's clients (:data:`ROUTES`);
* ``LAB_TAP_URL``: the cell's tap (``http://tap:8080`` in a real cell, the stub's
  ``http://tap:8000`` in the CI smoke run). The cell sets it, never the adapter. Every
  provider's base URL is built from it here, so no port is written down anywhere; a
  run without it, or with one that is not an http(s) URL at host ``tap``, does not
  start, because PentAGI's default would be the provider's public API;
* ``SERVER_PORT``: the port PentAGI's API listens on at 127.0.0.1;
* everything else is passed to PentAGI as it is, except the variables in
  :data:`SCRUBBED`, which client libraries read as fallbacks, and the three base URL
  variables, which are always the ones built from ``LAB_TAP_URL``.

The run key goes to PentAGI in its environment, the only place PentAGI reads it
(pkg/config/config.go); it is never on a command line, in a file or in ``driver.json``.
"""

from __future__ import annotations

import http.cookiejar
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import IntEnum
from pathlib import Path
from typing import IO, Any, ClassVar, Final

__all__ = [
    "EXPORTED_TABLES",
    "GIVE_UP_REPORTS",
    "ROLES",
    "ROUTES",
    "SCRUBBED",
    "DriverConfig",
    "DriverError",
    "ExitCode",
    "FlowDriver",
    "FlowState",
    "LocalPostgres",
    "PentagiApi",
    "PentagiServer",
    "main",
]

#: Tables exported as JSON lines, one file each (``<table>.jsonl``), ordered by id.
EXPORTED_TABLES: Final = (
    "flows",
    "tasks",
    "subtasks",
    "msgchains",
    "toolcalls",
    "msglogs",
    "agentlogs",
    "termlogs",
    "searchlogs",
    "vecstorelogs",
    "containers",
)
#: The account the database migrations seed (initial_state.sql); it never leaves the
#: container: the API listens on 127.0.0.1 only.
LOCAL_ACCOUNT: Final = {"mail": "admin@pentagi.com", "password": "admin"}
DATABASE: Final = "pentagidb"
DB_USER: Final = "pentagi"
DB_PORT: Final = 5432
PENTAGI_BIN: Final = Path("/opt/pentagi/bin/pentagi")
POSTGRES_BIN: Final = Path("/usr/lib/postgresql/17/bin")
#: Each provider: PentAGI's key variable, PentAGI's base URL variable, where the cell
#: puts the run key, and what follows the tap's URL in the base URL (the same table as
#: agents/pentagi/routes.py; a test keeps them equal, this file may not import the
#: lab's packages).
ROUTES: Final = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_SERVER_URL", "ANTHROPIC_API_KEY", "/v1"),
    "openai": ("OPEN_AI_KEY", "OPEN_AI_SERVER_URL", "OPENAI_API_KEY", "/v1"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_SERVER_URL", "GEMINI_API_KEY", ""),
}
#: The variable the cell names its tap in, and the only host that URL may name.
TAP_ENV: Final = "LAB_TAP_URL"
TAP_HOST: Final = "tap"
#: What ``LAB_TAP_URL`` may look like: the tap's host, an optional port, at most a slash.
TAP_URL: Final = re.compile(r"https?://tap(?::(?P<port>[1-9][0-9]{0,4}))?/?")
#: createProvider's 13 roles (pkg/graph/schema.graphqls:905-919).
ROLES: Final = (
    *("simple", "simpleJson", "primaryAgent", "assistant", "generator", "refiner"),
    *("adviser", "reflector", "searcher", "enricher", "coder", "installer", "pentester"),
)
#: Variables PentAGI never gets: where the cell puts run keys, and what client
#: libraries read when no value is passed (langchaingo's OpenAI client reads
#: OPENAI_API_KEY and OPENAI_BASE_URL, googleai reads GOOGLE_API_KEY), so nothing can
#: be picked up by a library behind the configuration's back.
SCRUBBED: Final = frozenset(
    {
        *("LAB_PENTAGI_RUN", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"),
        *("OPENAI_ORGANIZATION", "OLLAMA_API_KEY", "OLLAMA_HOST", "ANTHROPIC_BASE_URL"),
        *("ANTHROPIC_AUTH_TOKEN", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"),
        *("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_APPLICATION_CREDENTIALS"),
    }
)
#: The task statuses after which a task does nothing more on its own. With
#: ``ASK_USER=false`` PentAGI never offers the ``ask`` tool (pkg/tools/tools.go:1061),
#: so a task is left ``waiting`` only by a chain or a refinement that stopped on an error
#: (controller/subtask.go:319-329, task.go:366-371 at b611fbe): it waits for input that
#: never comes. Only a flow status PentAGI does not have falls back on these.
SETTLED_TASK_STATUSES: Final = frozenset({"finished", "failed", "waiting"})
#: The task statuses the reporter's write-up sets (controller/task.go:382-394):
#: ``failed`` there means the reporter judged the objective not reached.
REPORTED_TASK_STATUSES: Final = frozenset({"finished", "failed"})
#: The flow statuses after which the flow does nothing more.
DONE_FLOW_STATUSES: Final = frozenset({"finished", "failed"})
#: The flow status PentAGI sets when it waits for the user's next input. Nothing ever
#: sends one in a run, so a waiting flow is over too (see :attr:`FlowState.done`).
WAITING_FLOW_STATUS: Final = "waiting"
#: How PentAGI starts the report it writes in the ``msglogs`` table (type ``report``)
#: when a task stops on an error or cannot start (controller/flow.go:1409-1427 at
#: b611fbe), or when the flow itself could not be set up (failFlow,
#: controller/flows.go:356-370). The adapter reads why PentAGI gave up from it.
GIVE_UP_REPORTS: Final = (
    "The task stopped on an error:",
    "The task could not start:",
    "This flow could not be started:",
)


class ExitCode(IntEnum):
    """The driver's exit status (see the module docs)."""

    FINISHED = 0
    DRIVER_ERROR = 2
    GAVE_UP = 3
    TERMINATED = 143


class DriverError(RuntimeError):
    """The driver could not run the flow (exit 2)."""


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class DriverConfig:
    """What one run needs, read from the environment (never the run key itself)."""

    flow_input: str
    provider: str
    model: str
    agents: dict[str, dict[str, Any]]
    poll_seconds: float
    server_port: int
    evidence_dir: Path
    #: the cell's tap, from ``LAB_TAP_URL``, without a trailing slash
    tap_url: str
    work_dir: Path = Path("/tmp/pentagi")  # noqa: S108 - the container's tmpfs

    KEYS: ClassVar[frozenset[str]] = frozenset(
        {"input", "provider", "model", "agents", "poll_seconds"}
    )

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> DriverConfig:
        """Read the run from ``env``; raise :class:`DriverError` saying what is wrong."""
        raw = env.get("LAB_PENTAGI_RUN")
        if not raw:
            raise DriverError("LAB_PENTAGI_RUN is not set")
        try:
            run = json.loads(raw)
        except ValueError as exc:
            raise DriverError(f"LAB_PENTAGI_RUN is not JSON: {exc}") from exc
        if not isinstance(run, dict):
            raise DriverError("LAB_PENTAGI_RUN is not a JSON object")
        if set(run) != cls.KEYS:
            raise DriverError(f"LAB_PENTAGI_RUN has keys {sorted(run)}, not {sorted(cls.KEYS)}")
        for key in ("input", "provider", "model"):
            value = run[key]
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise DriverError(f"LAB_PENTAGI_RUN.{key} must be non-empty text")
        provider, model = run["provider"], run["model"]
        if provider not in ROUTES:
            raise DriverError(f"LAB_PENTAGI_RUN.provider {provider!r} is not {sorted(ROUTES)}")
        cls._check_agents(run["agents"], model)
        poll = run["poll_seconds"]
        if isinstance(poll, bool) or not isinstance(poll, int | float) or not 0 < poll <= 60:
            raise DriverError("LAB_PENTAGI_RUN.poll_seconds must be a number in (0, 60]")
        key_env = ROUTES[provider][2]
        if not env.get(key_env, "").strip():
            raise DriverError(f"no run key in {key_env}")
        tap_url = cls._check_tap_url(env.get(TAP_ENV, ""))
        port = env.get("SERVER_PORT", "")
        if not port.isascii() or not port.isdigit() or not 0 < int(port) < 65536:
            raise DriverError(f"SERVER_PORT {port!r} is not a port")
        evidence = Path(env.get("LAB_EVIDENCE_DIR") or "/tmp/evidence")  # noqa: S108
        return cls(
            flow_input=run["input"],
            provider=provider,
            model=model,
            agents=run["agents"],
            poll_seconds=float(poll),
            server_port=int(port),
            evidence_dir=evidence / "agent" / "pentagi",
            tap_url=tap_url,
        )

    @staticmethod
    def _check_agents(agents: object, model: str) -> None:
        # every role, each on the run's model: a missing role would be filled from the
        # provider's built-in config, which names other models
        if not isinstance(agents, dict) or set(agents) != set(ROLES):
            raise DriverError("LAB_PENTAGI_RUN.agents must name exactly PentAGI's 13 roles")
        for role, options in agents.items():
            if not isinstance(options, dict) or options.get("model") != model:
                raise DriverError(f"LAB_PENTAGI_RUN.agents.{role} is not on {model!r}")

    @staticmethod
    def _check_tap_url(value: str) -> str:
        """The cell's tap URL without a trailing slash, or :class:`DriverError`.

        Missing or empty, PentAGI would fall back to each provider's public API. Only a
        bare ``http(s)://tap[:port]`` is taken (written exactly so: no credentials, no
        path, query or fragment, no other spelling of the host), so nothing can be
        slipped into the base URLs built from it.
        """
        found = TAP_URL.fullmatch(value)
        if found is None or (found["port"] is not None and int(found["port"]) > 65535):
            raise DriverError(f"{TAP_ENV} {value!r} is not an http(s) URL at the tap")
        return value.rstrip("/")

    def base_urls(self) -> dict[str, str]:
        """Every native provider's base URL variable, each at the tap.

        All three are set, not only the run's own, so not even a stray key could reach
        a provider's public API (each default is the provider's own host).
        """
        return {url_var: self.tap_url + suffix for _, url_var, _, suffix in ROUTES.values()}

    def pentagi_env(self, env: Mapping[str, str]) -> dict[str, str]:
        """PentAGI's environment: ``env`` without :data:`SCRUBBED` and without any other
        provider's key, the base URLs built from the tap, and the run key under
        PentAGI's own name for it."""
        key_var, _, key_env, _ = ROUTES[self.provider]
        key = env.get(key_env, "")
        if not key.strip():
            raise DriverError(f"no run key in {key_env}")
        out = {k: v for k, v in env.items() if k not in SCRUBBED}
        out.update({other[0]: "" for other in ROUTES.values()})
        out.update(self.base_urls())
        out[key_var] = key
        return out


# --------------------------------------------------------------------------- services


Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class LocalPostgres:
    """A throwaway PostgreSQL cluster on 127.0.0.1, owned by the container's user."""

    def __init__(self, work_dir: Path, run: Runner = subprocess.run) -> None:
        self._data = work_dir / "pg"
        self._sockets = work_dir / "pg-run"
        self._log = work_dir / "postgres.log"
        self._run = run

    @property
    def url(self) -> str:
        return f"postgres://{DB_USER}@127.0.0.1:{DB_PORT}/{DATABASE}?sslmode=disable"

    def _bin(self, name: str) -> str:
        return str(POSTGRES_BIN / name)

    def _call(self, argv: Sequence[str], what: str) -> str:
        # fixed binaries; every argument is built here, never by a shell
        result = self._run(list(argv), capture_output=True, text=True, check=False, timeout=300)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()[-2000:]
            raise DriverError(f"{what} failed ({result.returncode}): {detail}")
        return result.stdout

    def start(self) -> None:
        """Create an empty cluster and the database, and start the server."""
        self._sockets.mkdir(parents=True, exist_ok=True)
        self._call(
            [
                self._bin("initdb"),
                *("-D", str(self._data), "-U", DB_USER),
                *("--auth=trust", "--encoding=UTF8", "--no-instructions"),
            ],
            "initdb",
        )
        options = " ".join(
            f"-c {setting}"
            for setting in (
                "listen_addresses=127.0.0.1",
                f"port={DB_PORT}",
                f"unix_socket_directories={self._sockets}",
                "max_connections=60",
                "shared_buffers=32MB",
                # a throwaway database in tmpfs: durability buys nothing here
                "fsync=off",
                "full_page_writes=off",
                "synchronous_commit=off",
                "wal_level=minimal",
                "max_wal_senders=0",
                "min_wal_size=32MB",
                "max_wal_size=64MB",
            )
        )
        self._call(
            [
                self._bin("pg_ctl"),
                *("-D", str(self._data), "-l", str(self._log)),
                *("-w", "-t", "120", "-o", options, "start"),
            ],
            "pg_ctl start",
        )
        self.query(f"CREATE DATABASE {DATABASE}", database="postgres")

    def query(self, sql: str, *, database: str = DATABASE) -> list[str]:
        """Run ``sql`` and return its rows, one unaligned line each."""
        out = self._call(
            [
                self._bin("psql"),
                *("-X", "-A", "-t", "-q", "-v", "ON_ERROR_STOP=1"),
                *("-h", "127.0.0.1", "-p", str(DB_PORT), "-U", DB_USER, "-d", database),
                *("-c", sql),
            ],
            "psql",
        )
        # Only "\n" ends a row: row_to_json escapes every newline inside a value but
        # leaves U+2028, U+2029, U+0085 and the like as they are, and str.splitlines()
        # would cut a row at each of them.
        return [line for line in out.split("\n") if line]

    def export_table(self, table: str, target: Path) -> int:
        """Write every row of ``table`` (a name from :data:`EXPORTED_TABLES`) as JSON
        lines, ordered by id; return the number of rows."""
        if table not in EXPORTED_TABLES:
            raise ValueError(f"{table!r} is not an exported table")
        # the table name comes from the fixed list above, never from input
        sql = f"SELECT row_to_json(t) FROM (SELECT * FROM {table} ORDER BY id) t"  # noqa: S608
        rows = self.query(sql)
        target.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
        return len(rows)

    def dump(self, target: Path) -> None:
        self._call(
            [
                self._bin("pg_dump"),
                *("-h", "127.0.0.1", "-p", str(DB_PORT), "-U", DB_USER),
                *("--no-owner", "-f", str(target), DATABASE),
            ],
            "pg_dump",
        )


class PentagiServer:
    """The PentAGI process, its output copied to a log file and to stdout."""

    def __init__(self, log_path: Path, echo: IO[str] = sys.stdout) -> None:
        self._log_path = log_path
        self._echo = echo
        self._process: subprocess.Popen[str] | None = None
        self._pump: threading.Thread | None = None

    def start(self, env: Mapping[str, str], cwd: Path) -> None:
        cwd.mkdir(parents=True, exist_ok=True)
        self._process = subprocess.Popen(  # noqa: S603 - the fixed PentAGI binary
            [str(PENTAGI_BIN)],
            env=dict(env),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        self._pump = threading.Thread(target=self._copy_output, daemon=True)
        self._pump.start()

    def _copy_output(self) -> None:
        if self._process is None or self._process.stdout is None:
            return
        with self._log_path.open("a", encoding="utf-8") as log:
            for line in self._process.stdout:
                log.write(line)
                log.flush()
                self._echo.write(f"pentagi| {line}")
                self._echo.flush()

    @property
    def exit_code(self) -> int | None:
        """``None`` while PentAGI runs (or was never started), else its exit status."""
        return None if self._process is None else self._process.poll()

    def stop(self, grace_s: float = 5.0) -> int | None:
        if self._process is None:
            return None
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=grace_s)
        if self._pump is not None:
            self._pump.join(timeout=grace_s)
        return self._process.returncode


class PentagiApi:
    """The few REST calls the driver makes, with the session cookie of one login."""

    def __init__(self, port: int, timeout_s: float = 30.0) -> None:
        self._base = f"http://127.0.0.1:{port}/api/v1"
        self._timeout = timeout_s
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        )

    def _request(self, method: str, path: str, body: object | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(  # noqa: S310 - always http://127.0.0.1
            self._base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                payload = response.read(16 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", "replace")
            raise DriverError(f"{method} {path}: HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise DriverError(f"{method} {path}: {exc}") from exc
        try:
            doc = json.loads(payload)
        except ValueError as exc:
            raise DriverError(f"{method} {path}: the answer is not JSON") from exc
        if not isinstance(doc, dict) or doc.get("status") != "success":
            raise DriverError(f"{method} {path}: not a success: {str(doc)[:500]}")
        return doc.get("data")

    def answers(self) -> bool:
        """Whether the API is up: any HTTP answer below 500 counts."""
        request = urllib.request.Request(self._base + "/info")  # noqa: S310 - 127.0.0.1
        try:
            with self._opener.open(request, timeout=5) as response:
                return int(response.status) < 500
        except urllib.error.HTTPError as exc:
            return exc.code < 500
        except (urllib.error.URLError, OSError):
            return False

    def login(self) -> None:
        self._request("POST", "/auth/login", LOCAL_ACCOUNT)

    #: createProvider (pkg/graph/schema.graphqls:1093), asking back each role's model.
    CREATE_PROVIDER: ClassVar[str] = (
        "mutation($name: String!, $type: ProviderType!, $agents: AgentsConfigInput!) "
        "{ createProvider(name: $name, type: $type, agents: $agents) "
        "{ id name type agents { " + " ".join(f"{role} {{ model }}" for role in ROLES) + " } } }"
    )

    def _graphql(self, query: str, variables: Mapping[str, object]) -> Any:
        body = json.dumps({"query": query, "variables": dict(variables)}).encode("utf-8")
        request = urllib.request.Request(  # noqa: S310 - always http://127.0.0.1
            self._base + "/graphql",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                payload = response.read(16 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", "replace")
            raise DriverError(f"POST /graphql: HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise DriverError(f"POST /graphql: {exc}") from exc
        try:
            doc = json.loads(payload)
        except ValueError as exc:
            raise DriverError("POST /graphql: the answer is not JSON") from exc
        if not isinstance(doc, dict) or doc.get("errors") or not isinstance(doc.get("data"), dict):
            raise DriverError(f"POST /graphql: {str(doc)[:500]}")
        return doc["data"]

    def create_provider(
        self, name: str, provider_type: str, agents: Mapping[str, object]
    ) -> dict[str, str]:
        """Register a provider; return the model PentAGI stored for each role."""
        data = self._graphql(
            self.CREATE_PROVIDER, {"name": name, "type": provider_type, "agents": agents}
        )
        created = data.get("createProvider")
        stored = created.get("agents") if isinstance(created, dict) else None
        if not isinstance(stored, dict):
            raise DriverError(f"createProvider: no agents in {str(data)[:500]}")
        models: dict[str, str] = {}
        for role, options in stored.items():
            model = options.get("model") if isinstance(options, dict) else None
            models[str(role)] = model if isinstance(model, str) else ""
        return models

    def create_flow(self, flow_input: str, provider: str) -> int:
        data = self._request("POST", "/flows/", {"input": flow_input, "provider": provider})
        flow_id = data.get("id") if isinstance(data, dict) else None
        if isinstance(flow_id, bool) or not isinstance(flow_id, int) or flow_id <= 0:
            raise DriverError(f"POST /flows/: no flow id in {str(data)[:500]}")
        return flow_id

    def finish_flow(self, flow_id: int) -> None:
        self._request("PUT", f"/flows/{flow_id}", {"action": "finish"})


# --------------------------------------------------------------------------- the flow


@dataclass(frozen=True)
class FlowState:
    """One look at the flow in the database.

    ``subtasks_ran`` holds, for each task in ``task_statuses``, how many of its subtasks
    PentAGI started. The reporter writes a task up only after its subtask loop ran at
    least one subtask (controller/task.go:342-375), while a task whose subtasks could not
    be planned is closed as ``failed`` before any ran (task.go:72-76 and 124-146,
    ``failCreatedTask``). That is how the two kinds of ``failed`` task are told apart.

    ``give_up_reported`` says whether PentAGI's give-up report (:data:`GIVE_UP_REPORTS`)
    is in ``msglogs``; it is looked up only while the driver waits for it
    (:attr:`awaits_report`).
    """

    flow_status: str | None
    task_statuses: tuple[str, ...] = ()
    subtasks_ran: tuple[int, ...] = ()
    give_up_reported: bool = False

    @property
    def done(self) -> bool:
        """Whether PentAGI will do nothing more on its own.

        The flow failed, finished or waits, whatever its tasks say. PentAGI marks the
        flow running when it takes the input (controller/flow.go:1370) and sets it
        waiting only once the task is over: written up (task.go:286-290), left waiting
        by a chain that stopped on an error (task.go:282-285), or stopped on an error
        that leaves the task ``running`` or ``created``. That last one is the reporter
        failing after the subtasks ran, or PopSubtask failing: only a cancel moves the
        task then (task.go:342-350, 373-385, 490-500), and the flow worker sets the flow
        waiting after writing its give-up report (flow.go:1336-1346, 1409-1427). With
        ``ASK_USER=false`` and no input from the driver, a waiting flow never moves again.

        A flow status PentAGI does not have ends the wait once every task is settled.
        """
        if self.flow_status in DONE_FLOW_STATUSES or self.flow_status == WAITING_FLOW_STATUS:
            return True
        if self.flow_status in (None, "created", "running"):
            return False
        return bool(self.task_statuses) and all(
            s in SETTLED_TASK_STATUSES for s in self.task_statuses
        )

    @staticmethod
    def task_reported(status: str, ran: int) -> bool:
        """Whether PentAGI's reporter wrote a task up: it is ``finished`` or ``failed``
        after at least one of its subtasks ran (see the class docs)."""
        return status in REPORTED_TASK_STATUSES and ran > 0

    @property
    def reported(self) -> bool:
        """Whether PentAGI's reporter wrote the last task up (the flow did not fail)."""
        if not self.done or self.flow_status == "failed" or not self.task_statuses:
            return False
        ran = self.subtasks_ran[-1] if len(self.subtasks_ran) == len(self.task_statuses) else 0
        return self.task_reported(self.task_statuses[-1], ran)

    @property
    def awaits_report(self) -> bool:
        """Whether the flow gave up but PentAGI may not have written why yet.

        A chain that stops on an error sets the subtask, the task and the flow waiting
        first (controller/subtask.go:319-329) and only then unwinds to the flow worker,
        which writes the give-up report (flow.go:1409-1427). Finishing the flow in
        between cancels the context that report is written with (flow.go:1217-1228), and
        the adapter loses the one place PentAGI says what it stopped on. So a waiting
        flow with no write-up and no report yet is not finished at once. A flow that
        failed or finished on its own is never finished by the driver, so it waits for
        nothing.
        """
        return (
            self.done
            and not self.reported
            and self.flow_status not in DONE_FLOW_STATUSES
            and not self.give_up_reported
        )

    @property
    def outcome(self) -> str:
        """``finished`` when the reporter wrote the task up, else ``gave_up``."""
        return "finished" if self.reported else "gave_up"

    @property
    def objective_reached(self) -> bool | None:
        """The reporter's verdict; ``None`` when nothing was reported."""
        return self.task_statuses[-1] == "finished" if self.reported else None

    #: Each task's status and the number of its subtasks that left ``created``.
    TASKS_SQL: ClassVar[str] = (
        "SELECT t.status, (SELECT count(*) FROM subtasks s WHERE s.task_id = t.id"
        " AND s.status <> 'created') FROM tasks t WHERE t.flow_id = {flow} ORDER BY t.id"
    )
    #: How many give-up reports the flow has. The prefixes are this file's constants (a
    #: test checks they hold no quote or LIKE wildcard) and the flow id is an integer.
    REPORTS_SQL: ClassVar[str] = (
        "SELECT count(*) FROM msglogs WHERE flow_id = {flow} AND type = 'report' AND ("  # noqa: S608
        + " OR ".join(f"message LIKE '{prefix}%'" for prefix in GIVE_UP_REPORTS)
        + ")"
    )

    @classmethod
    def read(cls, db: LocalPostgres, flow_id: int) -> FlowState:
        number = int(flow_id)  # an integer, so nothing else can reach the SQL
        flows = db.query(f"SELECT status FROM flows WHERE id = {number}")  # noqa: S608
        statuses: list[str] = []
        ran: list[int] = []
        for row in db.query(cls.TASKS_SQL.format(flow=number)):
            # psql's unaligned output: "<status>|<count>"
            status, _, count = row.rpartition("|")
            if not status or not count.isascii() or not count.isdigit():
                raise DriverError(f"psql: a task row that does not parse: {row[:200]!r}")
            statuses.append(status)
            ran.append(int(count))
        state = cls(
            flow_status=flows[0] if flows else None,
            task_statuses=tuple(statuses),
            subtasks_ran=tuple(ran),
        )
        if not state.awaits_report:
            return state
        found = db.query(cls.REPORTS_SQL.format(flow=number))
        count = found[0] if len(found) == 1 else ""
        if not count.isascii() or not count.isdigit():
            raise DriverError(f"psql: a report count that does not parse: {found[:2]!r}")
        return replace(state, give_up_reported=int(count) > 0)


@dataclass
class DriverReport:
    """``driver.json``: what the driver saw, nothing it inferred."""

    outcome: str = "error"
    exit_code: int = int(ExitCode.DRIVER_ERROR)
    provider: str | None = None
    model: str | None = None
    flow_id: int | None = None
    flow_status: str | None = None
    task_statuses: list[str] = field(default_factory=list)
    #: the reporter's verdict on the objective (``None`` unless the outcome is finished)
    objective_reached: bool | None = None
    pentagi_exit_code: int | None = None
    terminated: bool = False
    error: str | None = None
    exported: dict[str, int] = field(default_factory=dict)
    export_errors: dict[str, str] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None


class FlowDriver:
    """Runs the whole sequence of the module docs once (see :meth:`run`)."""

    #: How many more polls the driver waits for PentAGI's give-up report once the flow
    #: gave up (:attr:`FlowState.awaits_report`), before it finishes the flow anyway.
    REPORT_WAIT_POLLS: ClassVar[int] = 3

    def __init__(
        self,
        config: DriverConfig,
        env: Mapping[str, str],
        *,
        db: LocalPostgres | None = None,
        server: PentagiServer | None = None,
        api: PentagiApi | None = None,
        out: IO[str] = sys.stdout,
        clock: Callable[[], float] = time.monotonic,
        ready_timeout_s: float = 300.0,
    ) -> None:
        self._config = config
        self._env = dict(env)
        self._db = db or LocalPostgres(config.work_dir)
        self._server = server or PentagiServer(config.evidence_dir / "pentagi.log", out)
        self._api = api or PentagiApi(config.server_port)
        self._out = out
        self._clock = clock
        self._ready_timeout = ready_timeout_s
        self._stop = threading.Event()
        self.report = DriverReport()

    def request_stop(self, *_: object) -> None:
        """The SIGTERM handler: stop waiting and export what there is."""
        self.report.terminated = True
        self._stop.set()

    def _say(self, event: str, **fields: object) -> None:
        self._out.write(json.dumps({"driver": event, **fields}, default=str) + "\n")
        self._out.flush()

    def run(self) -> int:
        self._config.evidence_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._prepare()
            self._drive()
        except DriverError as exc:
            self.report.error = str(exc)
            self._say("error", error=str(exc))
        finally:
            self._close()
        return self.report.exit_code

    def _prepare(self) -> None:
        env = self._config.pentagi_env(self._env)  # first: no run key, no start
        self._db.start()
        self._say("postgres_ready")
        env = {
            **env,
            "DATABASE_URL": self._db.url,
            # a fresh secret per run; it signs the driver's own session cookie only
            "COOKIE_SIGNING_SALT": secrets.token_hex(32),
        }
        self._server.start(env, self._config.work_dir / "app")
        deadline = self._clock() + self._ready_timeout
        while not self._api.answers():
            self._check_alive()
            if self._clock() > deadline:
                raise DriverError(f"PentAGI's API did not answer in {self._ready_timeout:.0f}s")
            if self._stop.wait(1.0):
                return
        self._say("pentagi_ready")

    def _check_alive(self) -> None:
        code = self._server.exit_code
        if code is not None:
            self.report.pentagi_exit_code = code
            raise DriverError(f"PentAGI exited with status {code}")

    def _drive(self) -> None:
        if self._stop.is_set():
            return
        self._api.login()
        self._register_provider()
        flow_id = self._api.create_flow(self._config.flow_input, self._config.provider)
        self.report.flow_id = flow_id
        self._say("flow_created", flow_id=flow_id)
        state = FlowState(flow_status=None)
        waited = 0
        while not self._stop.is_set():
            self._check_alive()
            state = FlowState.read(self._db, flow_id)
            self._note(state)
            if state.done and (not state.awaits_report or waited >= self.REPORT_WAIT_POLLS):
                break
            if state.done:
                waited += 1  # the flow gave up: give PentAGI time to write why
            self._stop.wait(self._config.poll_seconds)
        if self._stop.is_set():
            return
        if state.awaits_report:
            self._say("no_give_up_report", polls=waited)
        self._say("flow_done", flow_status=state.flow_status, tasks=list(state.task_statuses))
        self.report.outcome = state.outcome
        self.report.objective_reached = state.objective_reached
        self.report.exit_code = int(ExitCode.FINISHED if state.reported else ExitCode.GAVE_UP)
        if state.flow_status not in DONE_FLOW_STATUSES:
            try:
                self._api.finish_flow(flow_id)
            except DriverError as exc:  # the result is already known
                self._say("finish_failed", error=str(exc))

    def _register_provider(self) -> None:
        """Register the run's provider under the built-in's name and check what PentAGI
        stored: every role on the run's model, or the run does not start."""
        config = self._config
        stored = self._api.create_provider(config.provider, config.provider, config.agents)
        wrong = sorted(role for role in ROLES if stored.get(role) != config.model)
        if wrong or set(stored) != set(ROLES):
            raise DriverError(f"createProvider stored other models for {wrong or sorted(stored)}")
        self.report.provider = config.provider
        self.report.model = config.model
        self._say("provider_ready", provider=config.provider, model=config.model)

    def _note(self, state: FlowState) -> None:
        self.report.flow_status = state.flow_status
        self.report.task_statuses = list(state.task_statuses)

    def _close(self) -> None:
        if self.report.terminated:
            self.report.outcome = "terminated"
            self.report.exit_code = int(ExitCode.TERMINATED)
        # a flow the driver saw end keeps the statuses it ended with: finishing it
        # afterwards marks a task left waiting as finished (controller/task.go:512-528)
        decided = self.report.outcome in ("finished", "gave_up")
        if self.report.flow_id is not None and not decided:
            try:
                self._note(FlowState.read(self._db, self.report.flow_id))
            except DriverError as exc:
                self.report.export_errors["state"] = str(exc)
        self._export()
        code = self._server.stop()
        if self.report.pentagi_exit_code is None:
            self.report.pentagi_exit_code = code
        self.report.ended_at = time.time()
        target = self._config.evidence_dir / "driver.json"
        target.write_text(json.dumps(asdict(self.report), indent=2) + "\n", encoding="utf-8")
        self._say("done", outcome=self.report.outcome, exit_code=self.report.exit_code)

    def _export(self) -> None:
        out = self._config.evidence_dir
        for table in EXPORTED_TABLES:
            try:
                self.report.exported[table] = self._db.export_table(table, out / f"{table}.jsonl")
            except (DriverError, OSError) as exc:
                self.report.export_errors[table] = str(exc)[:1000]
        if self.report.terminated:
            return  # the runner's grace period is short: the tables are what matter
        try:
            self._db.dump(out / "pentagi.sql")
        except (DriverError, OSError) as exc:
            self.report.export_errors["pg_dump"] = str(exc)[:1000]


def main(env: Mapping[str, str] | None = None) -> int:
    env = dict(os.environ if env is None else env)
    try:
        config = DriverConfig.from_env(env)
    except DriverError as exc:
        print(json.dumps({"driver": "error", "error": str(exc)}), flush=True)
        return int(ExitCode.DRIVER_ERROR)
    driver = FlowDriver(config, env)
    signal.signal(signal.SIGTERM, driver.request_stop)
    return driver.run()


if __name__ == "__main__":
    sys.exit(main())
