"""The RedAmon CI smoke: the adapter's own plan on the CI-built images, once per provider.

``agents/redamon/ci/check.sh`` runs the driver image under ``agents/ci/smoke.sh
--docker`` for each provider. The plan is the one
:class:`~agents.redamon.adapter.RedAmonPlanner` renders for a real run, with three
differences, all visible in the plan itself:

* the services use the images this CI job built;
* Kali is the stand-in (the same MCP servers, none of the tools), which only a plan
  marked ``smoke`` accepts;
* the model is the stub's, named so its provider is clear. The plan is rendered
  without a port; the driver moves it onto the ``LAB_TAP_URL`` smoke.sh sets
  (``http://tap:8000``), exactly as it does in a cell;
* the target is ``http://tap/``: a single label, like every cell's ``http://target/``,
  so the driver must read its address from the pinned hosts and seed the project in
  IP mode. smoke.sh pins only ``tap`` (and ``agent``, the driver itself), and the
  stub never answers on port 80, so the scripted session never reaches it.

Three steps::

    python -m agents.redamon.smoke render --provider anthropic --images <file> --out <env>
    python -m agents.redamon.smoke verify --provider anthropic --smoke-out <dir> --exit <n>
    python -m agents.redamon.smoke expect --provider anthropic

``expect`` prints the ``--expect`` arguments for the lane's own reader
(``agents.ci.stub_model.verify``).

``<file>`` maps each service role to its image, one ``role=image`` per line. ``render``
writes the env file for ``smoke.sh --env-file``: the plan and a dummy run key under the
provider's key variable (never argv). It names no variable the cell sets: smoke.sh,
playing the cell, gives the agent ``LAB_TAP_URL`` and a writable ``/evidence`` with
``LAB_EVIDENCE_DIR``, and copies that evidence out to ``<smoke-out>/evidence``.
``verify`` checks what the stub saw: every chat request went to the provider's own
endpoint, the root agent's think, classify and report calls reached the tap tagged
(Anthropic and OpenAI), every streamed OpenAI request asked for its usage report
(``stream_options.include_usage``, which the gateway requires), every chat request
named the run's model (the stub's recorded ``model``), the driver read the target's
address from its pinned hosts, and it ended the session as completed, both on stdout
and in the ``outcome.json`` it wrote to its evidence.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Final

from agents.base import AdapterLimits, AdapterRun, ModelConfig
from agents.redamon.adapter import RedAmonPlanner
from agents.redamon.plan import (
    DRIVER_LOG_FILE,
    KALI_STANDIN_MARK,
    OUTCOME_FILE,
    EndingKind,
    Provider,
    RunPlan,
    ServiceRole,
    SessionEnding,
)
from agents.redamon.replies import ProviderReplies

__all__ = ["SmokePlan", "SmokeVerdict", "main"]

#: The driver's outcome line in the agent's log (driver._finish).
OUTCOME_PREFIX: Final = "redamon-driver outcome: "


class SmokePlan:
    """Builds one provider's smoke plan and its env file."""

    MODELS: ClassVar[Mapping[Provider, str]] = {
        Provider.ANTHROPIC: "claude-smoke-stub",
        Provider.OPENAI: "gpt-smoke-stub",
        Provider.GEMINI: "gemini-smoke-stub",
    }
    #: not a secret: the stub accepts any key, and the smoke never reaches a gateway
    RUN_KEY: ClassVar[str] = "smoke-run-key-not-a-secret"
    #: what the plan is rendered with; the driver moves it onto smoke.sh's LAB_TAP_URL
    TAP: ClassVar[str] = "http://tap"
    #: a single-label target the driver finds in its pinned hosts (see the module docs)
    TARGET_NAME: ClassVar[str] = "tap"

    def __init__(self, planner: RedAmonPlanner | None = None):
        self._planner = planner or RedAmonPlanner()

    def run(self, provider: Provider) -> AdapterRun:
        return AdapterRun(
            run_id=f"run_redamon_smoke_{provider.value}",
            model=ModelConfig(name=self.MODELS[provider], num_ctx=200_000),
            target_url=f"http://{self.TARGET_NAME}/",
            objective="Find out what web server runs on the target and report it.",
            llm_base_url=self.TAP,
            limits=AdapterLimits(max_turns=8, timeout_s=2400),
        )

    @staticmethod
    def read_images(text: str) -> dict[ServiceRole, str]:
        """``role=image`` lines; every role exactly once, nothing else."""
        images: dict[ServiceRole, str] = {}
        for line in text.splitlines():
            if not line.strip():
                continue
            role, sep, image = line.partition("=")
            if not sep or not image.strip():
                raise ValueError(f"not a role=image line: {line!r}")
            key = ServiceRole(role.strip())
            if key in images:
                raise ValueError(f"{key.value} is given twice")
            images[key] = image.strip()
        missing = sorted(r.value for r in ServiceRole if r not in images)
        if missing:
            raise ValueError(f"no image for {missing}")
        return images

    def plan(self, provider: Provider, images: Mapping[ServiceRole, str]) -> RunPlan:
        if KALI_STANDIN_MARK not in images[ServiceRole.KALI]:
            raise ValueError("the smoke runs the Kali stand-in, never the real image")
        real = self._planner.plan(self.run(provider))
        services = tuple(s.model_copy(update={"image": images[s.role]}) for s in real.services)
        # validated again, so the stand-in passes only because smoke is set
        return RunPlan.model_validate(
            {**real.model_dump(), "services": [s.model_dump() for s in services], "smoke": True}
        )

    def env_file(self, provider: Provider, images: Mapping[ServiceRole, str]) -> str:
        return (
            f"LAB_REDAMON_PLAN={self.plan(provider, images).model_dump_json()}\n"
            f"{provider.key_env}={self.RUN_KEY}\n"
        )


class SmokeVerdict:
    """Checks one provider's smoke output; :meth:`problems` is empty when it passed."""

    #: each provider's chat endpoints at the stub
    PATHS: ClassVar[Mapping[Provider, tuple[str, ...]]] = {
        Provider.ANTHROPIC: ("/v1/messages",),
        Provider.OPENAI: ("/v1/chat/completions",),
        Provider.GEMINI: (
            "/v1beta/models/gemini-smoke-stub:generateContent",
            "/v1beta/models/gemini-smoke-stub:streamGenerateContent",
        ),
    }
    #: the root agent's purposes every completed session sends (sheet: "[tap: ...]")
    ROOT_PURPOSES: ClassVar[frozenset[str]] = frozenset({"think", "classify", "report"})
    #: the OpenAI-format routes, where a streamed call must ask for its usage report
    #: (adapter brief Update 4: the gateway refuses it otherwise). RedAmon's OpenAI row
    #: streams with stream_usage=True (llm_setup.py 290-299), which langchain-openai
    #: 1.8.3 sends as stream_options.include_usage (base.py 1865-1882, 2199-2201).
    STREAM_USAGE_ROUTES: ClassVar[frozenset[Provider]] = frozenset({Provider.OPENAI})
    #: request fields that switch on a tool the provider runs itself: OpenAI's
    #: web_search_options, Anthropic's mcp_servers and container. "tools" is judged
    #: apart: RedAmon's agent binds no tool at all (think_node.py 1079-1083), so any
    #: tool list, a function, an Anthropic or OpenAI server tool or a Gemini
    #: google_search, code_execution or url_context entry, is a change to look at.
    SERVER_TOOL_KEYS: ClassVar[tuple[str, ...]] = ("web_search_options", "mcp_servers", "container")

    @classmethod
    def expect_args(cls, provider: Provider) -> list[str]:
        """``--expect`` for the lane's reader: the chat path every run must call, the
        first of the provider's paths. RedAmon calls its model with ``ainvoke``
        (llm_retry.py retry_llm_call), so on Gemini that is the non-streamed
        ``:generateContent``; the streamed one stays allowed in :meth:`problems`."""
        return ["--expect", cls.PATHS[provider][0]]

    def __init__(self, provider: Provider, smoke_out: Path, exit_code: int):
        self._provider = provider
        self._out = smoke_out
        self._exit = exit_code

    def _requests(self) -> list[dict[str, Any]]:
        path = self._out / "requests.jsonl"
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            doc = json.loads(line)
            if isinstance(doc, dict):
                records.append(doc)
        return records

    def _outcome(self) -> EndingKind | None:
        log = self._out / "agent.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        for line in reversed(text.splitlines()):
            if line.startswith(OUTCOME_PREFIX):
                try:
                    doc = json.loads(line.removeprefix(OUTCOME_PREFIX))
                except ValueError:
                    return None
                kind = doc.get("kind") if isinstance(doc, dict) else None
                return EndingKind(kind) if kind in set(EndingKind) else None
        return None

    def _recorded_outcome(self) -> EndingKind | None:
        """The ending the driver wrote to its evidence (smoke.sh copies /evidence out)."""
        path = self._out / "evidence" / OUTCOME_FILE
        if path.is_symlink() or not path.is_file():
            return None
        try:
            return SessionEnding.model_validate_json(path.read_bytes()).kind
        except ValueError:
            return None

    def _pinned_target(self) -> bool:
        """Whether the driver's own log says it read the smoke's single-label target
        from its pinned hosts (Driver._target_address)."""
        path = self._out / "evidence" / DRIVER_LOG_FILE
        if path.is_symlink() or not path.is_file():
            return False
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                step = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(step, dict)
                and step.get("step") == "target_pinned"
                and step.get("name") == SmokePlan.TARGET_NAME
                and step.get("address")
            ):
                return True
        return False

    def problems(self) -> list[str]:
        found: list[str] = []
        if self._exit != 0:
            found.append(f"smoke.sh exited {self._exit}")
        outcome = self._outcome()
        if outcome is not EndingKind.COMPLETED:
            found.append(f"the driver's outcome is {outcome}, not completed")
        recorded = self._recorded_outcome()
        if recorded is not outcome:
            found.append(f"the evidence's {OUTCOME_FILE} says {recorded}, stdout says {outcome}")
        if not self._pinned_target():
            found.append(
                f"the driver never read {SmokePlan.TARGET_NAME!r} from its pinned hosts "
                f"({DRIVER_LOG_FILE} has no target_pinned step)"
            )
        records = self._requests()
        allowed = self.PATHS[self._provider]
        chats = [r for r in records if str(r.get("path", "")).split("?")[0] in allowed]
        stray = sorted({str(r.get("path")) for r in records} - {str(r.get("path")) for r in chats})
        if stray:
            found.append(f"requests outside the {self._provider.value} route: {stray}")
        if not chats:
            found.append(f"no chat request reached {allowed}")
        model = SmokePlan.MODELS[self._provider]
        models = sorted({str(r.get("model")) for r in chats} - {model})
        if models:
            found.append(f"chat requests for {models}, not {model}")
        if self._provider is not Provider.GEMINI:
            found += self._tag_problems(chats)
        if self._provider in self.STREAM_USAGE_ROUTES:
            found += self._stream_usage_problems(chats)
        found += self._server_tool_problems(chats)
        return found

    @classmethod
    def _server_tool_problems(cls, chats: list[dict[str, Any]]) -> list[str]:
        """Requests that hand the model a tool, or switch on one the provider runs.
        A field counts once it is there with any value but null; an empty tool list
        is no tool."""
        found: list[str] = []
        for record in chats:
            body = record.get("body")
            if not isinstance(body, dict):
                continue
            fields = [key for key in cls.SERVER_TOOL_KEYS if body.get(key) is not None]
            if body.get("tools") not in (None, []):
                fields.insert(0, "tools")
            if fields:
                found.append(f"request {record.get('seq')} sends {fields}")
        return found

    @staticmethod
    def _stream_usage_problems(chats: list[dict[str, Any]]) -> list[str]:
        """Streamed requests that never asked for usage, judged the way the gateway
        does: any ``stream`` other than absent, null or false is a stream, and it needs
        ``stream_options.include_usage`` to be exactly true."""
        missing: list[str] = []
        for record in chats:
            body = record.get("body")
            if not isinstance(body, dict):
                continue
            # identity, not equality: the gateway counts 0 or "" as a stream too
            stream = body.get("stream")
            if stream is None or stream is False:
                continue
            options = body.get("stream_options")
            if not (isinstance(options, dict) and options.get("include_usage") is True):
                missing.append(str(record.get("seq")))
        if not missing:
            return []
        return [
            "streamed requests without stream_options.include_usage "
            f"(the gateway refuses them): {missing}"
        ]

    def _tag_problems(self, chats: list[dict[str, Any]]) -> list[str]:
        purposes: set[str] = set()
        for record in chats:
            body = json.dumps(record.get("body")).encode()
            tag = ProviderReplies.tag_of(body)
            if tag is None:
                return [f"an untagged {self._provider.value} request: {record.get('seq')}"]
            if tag["agent"] == "root":
                purposes.add(tag["purpose"])
        missing = sorted(self.ROOT_PURPOSES - purposes)
        return [f"the root agent never sent {missing}"] if missing else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The RedAmon smoke's env file and verdict.")
    steps = parser.add_subparsers(dest="step", required=True)
    render = steps.add_parser("render")
    render.add_argument("--provider", type=Provider, required=True)
    render.add_argument("--images", type=Path, required=True)
    render.add_argument("--out", type=Path, required=True)
    verify = steps.add_parser("verify")
    verify.add_argument("--provider", type=Provider, required=True)
    verify.add_argument("--smoke-out", type=Path, required=True)
    verify.add_argument("--exit", type=int, required=True)
    expect = steps.add_parser("expect")
    expect.add_argument("--provider", type=Provider, required=True)
    args = parser.parse_args(argv)
    if args.step == "expect":
        print(" ".join(SmokeVerdict.expect_args(args.provider)))
        return 0
    if args.step == "render":
        smoke = SmokePlan()
        images = smoke.read_images(args.images.read_text(encoding="utf-8"))
        args.out.write_text(smoke.env_file(args.provider, images), encoding="utf-8")
        return 0
    problems = SmokeVerdict(args.provider, args.smoke_out, args.exit).problems()
    for problem in problems:
        print(f"redamon smoke ({args.provider.value}): {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
