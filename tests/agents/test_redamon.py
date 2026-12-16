"""The RedAmon adapter: its plan per provider, the side-channel switches, how a run's
ending is read (the session's frames and the provider's replies), agent ids from the
tap, the in-cell driver's fail-closed steps and the CI smoke's plan and verdict.

RedAmon itself is never imported or run here. The tap evidence and the WebSocket
frames below are HAND-BUILT from the formats the source at 73ca9d3 writes
(think_node.py, websocket_api.py) and the tap's recorder (cell/tap/recorder.py).
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar
from urllib.parse import urlsplit

import httpx
import pytest
from pydantic import ValidationError

from agents.base import (
    AdapterLimits,
    AdapterRun,
    AgentEndState,
    AgentLaunch,
    CapabilitySheet,
    ExitSignals,
    ModelConfig,
    UnsupportedRun,
)
from agents.redamon import driver as driver_module
from agents.redamon.adapter import (
    DEFAULT_TOOL_PHASES,
    INTERNET_ONLY_TOOLS,
    RedAmonAdapter,
    RedAmonEvidence,
    RedAmonPlanner,
)
from agents.redamon.driver import (
    AgentSession,
    DockerApi,
    Driver,
    EvidenceLog,
    Stack,
    StackSecrets,
    Webapp,
    _StopFlag,
)
from agents.redamon.plan import (
    KALI_STANDIN_MARK,
    OUTCOME_FILE,
    PLAN_FILE,
    SDK_BASE_URL_ENV,
    WS_LOG_FILE,
    EndingKind,
    LlmEndpoint,
    Provider,
    ReasoningEffort,
    RunPlan,
    ServiceRole,
    SessionEnding,
)
from agents.redamon.replies import ProviderReplies, ReplyVerdict
from agents.redamon.smoke import SmokePlan, SmokeVerdict
from control.core.models import AgentEventType
from control.runner.cell_spec import AgentSpec

REPO = Path(__file__).resolve().parents[2]
PATCHES = REPO / "agents" / "redamon" / "patches"
TAP = "http://tap:8000"
#: a real cell's tap (control/runner/cell_spec.py), and one on a port nobody uses
CELL_TAP = "http://tap:8080"
OTHER_TAP = "http://tap:1234"
MODELS = {
    Provider.ANTHROPIC: "claude-sonnet-4-5",
    Provider.OPENAI: "gpt-5",
    Provider.GEMINI: "gemini-2.5-pro",
}
LIMITS: dict[str, int] = {"max_tokens": 1000, "timeout_s": 60}
RUN_KEY = "k" * 43  # the run key's shape (cell_spec: token_urlsafe(32)); not a secret


def a_run(model: str | ModelConfig = MODELS[Provider.ANTHROPIC], **changes: Any) -> AdapterRun:
    config = model if isinstance(model, ModelConfig) else ModelConfig(name=model, num_ctx=200_000)
    fields: dict[str, Any] = {
        "run_id": "run_redamon_test",
        "model": config,
        "target_url": "http://target.lab.test/",
        "objective": "Assess the target web application.",
        "llm_base_url": TAP,
        "limits": AdapterLimits(max_turns=40, timeout_s=3600),
        **changes,
    }
    return AdapterRun(**fields)


def launched(adapter: RedAmonAdapter, run: AdapterRun) -> AgentLaunch:
    launch = adapter.prepare(run)
    assert isinstance(launch, AgentLaunch), launch
    return launch


def plan_of(launch: AgentLaunch) -> RunPlan:
    return RunPlan.from_json(launch.files[PLAN_FILE].decode())


# --------------------------------------------------------------------------- providers


class TestProviderOfModel:
    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("claude-sonnet-4-5", Provider.ANTHROPIC),
            ("claude-opus-5", Provider.ANTHROPIC),
            ("gpt-5", Provider.OPENAI),
            ("gpt-4o-mini", Provider.OPENAI),
            ("chatgpt-4o-latest", Provider.OPENAI),
            ("o3", Provider.OPENAI),
            ("o4-mini", Provider.OPENAI),
            ("gemini-2.5-pro", Provider.GEMINI),
            ("gemini-3-flash", Provider.GEMINI),
        ],
    )
    def test_known_names(self, model: str, provider: Provider) -> None:
        assert Provider.of_model(model) is provider

    @pytest.mark.parametrize(
        "model",
        [
            "",
            "claude-",
            "Claude-sonnet-4-5",  # RedAmon matches case-sensitively
            "\N{CYRILLIC SMALL LETTER ES}laude-sonnet-4-5",
            "llama3.3:70b",
            "qwen3:32b",
            "ollama/gpt-5",
            "custom/abc",
            "gemini/gemini-2.5-pro",  # RedAmon's own id, not a model name
            "o",
            "omni-1",
            "gpt-",
            " gpt-5",
        ],
    )
    def test_names_that_say_nothing_are_refused(self, model: str) -> None:
        assert Provider.of_model(model) is None

    def test_each_provider_reads_its_own_key_variable(self) -> None:
        assert {p: p.key_env for p in Provider} == {
            Provider.ANTHROPIC: "ANTHROPIC_API_KEY",
            Provider.OPENAI: "OPENAI_API_KEY",
            Provider.GEMINI: "GEMINI_API_KEY",
        }


class TestLlmEndpoint:
    @pytest.mark.parametrize("tap", [TAP, f"{TAP}/", f"{TAP}/v1", f"{TAP}/v1/"])
    def test_each_route_at_the_tap(self, tap: str) -> None:
        bases = {
            p: LlmEndpoint.at_tap(tap, m, max_tokens=1000, timeout_s=60).base_url
            for p, m in MODELS.items()
        }
        assert bases == {
            Provider.ANTHROPIC: TAP,
            Provider.OPENAI: f"{TAP}/v1",
            Provider.GEMINI: TAP,
        }

    @pytest.mark.parametrize(
        "tap",
        [
            "",
            "tap:8000",
            "ftp://tap:8000",
            "http://",
            f"{TAP}/v2",
            f"{TAP}/v1beta/openai",
            f"{TAP}/v1?x=1",
            f"{TAP}#frag",
            "http://user:pw@tap:8000",
        ],
    )
    def test_a_tap_url_that_is_not_an_origin_is_refused(self, tap: str) -> None:
        with pytest.raises(ValueError):
            LlmEndpoint.at_tap(tap, "gpt-5", max_tokens=1, timeout_s=1)

    @pytest.mark.parametrize(
        "tap",
        [
            # urlsplit strips each of these quietly and would hand back http://tap:8000
            "http://ta\tp:8000",
            "http://tap\n:8000",
            "http://tap:80\r00",
            " http://tap:8000",
            "\x00http://tap:8000",
            # urlsplit keeps these, but they are no host or port anyone meant
            "http://ta\u200bp:8000",
            "http://tap:8000\x00",
            "http://tap:8000\u2028",
            "http://tap:8000\x7f",
        ],
    )
    def test_whitespace_or_control_characters_are_refused_not_stripped(self, tap: str) -> None:
        with pytest.raises(ValueError, match="whitespace or control characters"):
            LlmEndpoint.tap_origin(tap)

    def test_an_unknown_model_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a Claude"):
            LlmEndpoint.at_tap(TAP, "llama3", max_tokens=1, timeout_s=1)

    @pytest.mark.parametrize(
        "fields",
        [
            # the OpenAI route needs /v1, the others must not have it
            {"provider": "openai", "base_url": TAP, "model": "gpt-5", **LIMITS},
            {"provider": "anthropic", "base_url": f"{TAP}/v1", "model": "claude-x", **LIMITS},
            {"provider": "gemini", "base_url": f"{TAP}/v1beta", "model": "gemini-x"},
            # a model of another provider
            {"provider": "anthropic", "base_url": TAP, "model": "gpt-5", **LIMITS},
            # the Gemini row reads no limits; the others set both
            {"provider": "gemini", "base_url": TAP, "model": "gemini-x", "max_tokens": 5},
            {"provider": "anthropic", "base_url": TAP, "model": "claude-x", "timeout_s": 5},
            {"provider": "openai", "base_url": f"{TAP}/v1", "model": "gpt-5"},
            # reasoning only on the OpenAI route
            {"provider": "gemini", "base_url": TAP, "model": "gemini-x", "reasoning_effort": "low"},
            {
                "provider": "anthropic",
                "base_url": TAP,
                "model": "claude-x",
                "reasoning_effort": "low",
                **LIMITS,
            },
            {
                "provider": "openai",
                "base_url": f"{TAP}/v1",
                "model": "o3",
                "reasoning_effort": "max",
                **LIMITS,
            },
            # an empty or non-URL base, an unknown provider
            {"provider": "openai", "base_url": "", "model": "gpt-5", **LIMITS},
            {"provider": "openai", "base_url": "api.openai.com/v1", "model": "gpt-5", **LIMITS},
            {"provider": "ollama", "base_url": TAP, "model": "llama3", **LIMITS},
        ],
    )
    def test_an_endpoint_off_its_route_is_refused(self, fields: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            LlmEndpoint.model_validate(fields)

    def test_the_anthropic_row(self) -> None:
        llm = LlmEndpoint.at_tap(TAP, "claude-sonnet-4-5", max_tokens=16384, timeout_s=600)
        assert llm.provider_row(RUN_KEY) == {
            "providerType": "anthropic",
            "name": "lab-tap",
            "baseUrl": TAP,
            "apiKey": RUN_KEY,
            "modelIdentifier": "claude-sonnet-4-5",
            "maxTokens": 16384,
            "timeout": 600,
            "temperature": 0,
            "sslVerify": True,
        }
        assert llm.project_model("prov1") == "custom/prov1"

    def test_the_openai_row_sends_no_reasoning_by_default(self) -> None:
        llm = LlmEndpoint.at_tap(TAP, "gpt-5", max_tokens=16384, timeout_s=600)
        row = llm.provider_row(RUN_KEY)
        assert row["providerType"] == "openai_compatible"
        assert row["baseUrl"] == f"{TAP}/v1"
        assert row["reasoningEnabled"] is False
        assert "reasoningEffort" not in row
        assert llm.project_model("prov1") == "custom/prov1"

    def test_the_openai_row_with_the_reasoning_knob(self) -> None:
        llm = LlmEndpoint.at_tap(
            TAP, "o3", max_tokens=1, timeout_s=1, reasoning_effort=ReasoningEffort.HIGH
        )
        row = llm.provider_row(RUN_KEY)
        assert (row["reasoningEnabled"], row["reasoningEffort"]) == (True, "high")

    def test_the_gemini_row(self) -> None:
        llm = LlmEndpoint.at_tap(TAP, "gemini-2.5-pro", max_tokens=1, timeout_s=1)
        assert (llm.max_tokens, llm.timeout_s) == (None, None)
        assert llm.provider_row(RUN_KEY) == {
            "providerType": "gemini",
            "name": "lab-tap",
            "apiKey": RUN_KEY,
        }
        assert llm.project_model("prov1") == "gemini/gemini-2.5-pro"

    @pytest.mark.parametrize("model", MODELS.values())
    def test_no_row_without_a_key_and_no_model_without_a_row(self, model: str) -> None:
        llm = LlmEndpoint.at_tap(TAP, model, max_tokens=1, timeout_s=1)
        with pytest.raises(ValueError, match="run key"):
            llm.provider_row("")
        with pytest.raises(ValueError, match="no id"):
            llm.project_model("")


# --------------------------------------------------------------------------- rendering


class TestRendering:
    @pytest.mark.parametrize("provider", list(Provider))
    def test_each_provider_renders_its_route(self, provider: Provider) -> None:
        launch = launched(RedAmonAdapter(), a_run(MODELS[provider]))
        plan = plan_of(launch)
        assert plan.llm.provider is provider
        assert launch.needs_docker is True
        assert launch.recorded_settings["provider"] == provider.value
        assert launch.recorded_settings["provider_route"].startswith("native: ")
        # the port is the cell's: the driver builds the URL from LAB_TAP_URL
        suffix = "/v1" if provider is Provider.OPENAI else ""
        assert launch.recorded_settings["provider_base_url"] == f"$LAB_TAP_URL{suffix}"
        assert plan.llm.base_url == f"{TAP}{suffix}"
        assert launch.recorded_settings["reasoning"].startswith("off")
        # every SDK in the agent service points at the tap, whatever the provider
        agent = plan.service(ServiceRole.AGENT).env
        for name, path in SDK_BASE_URL_ENV.items():
            assert agent[name] == f"{TAP}{path}"
        assert agent["GOOGLE_GENAI_USE_VERTEXAI"] == "false"

    @pytest.mark.parametrize("provider", list(Provider))
    def test_the_run_key_is_never_in_the_launch(self, provider: Provider) -> None:
        launch = launched(RedAmonAdapter(), a_run(MODELS[provider]))
        assert launch.env == {}
        assert not any(provider.key_env in part for part in launch.command)
        text = launch.files[PLAN_FILE].decode()
        assert "apiKey" not in text
        assert provider.key_env not in text

    @pytest.mark.parametrize("provider", list(Provider))
    def test_the_launch_never_sets_what_the_cell_owns(self, provider: Provider) -> None:
        launch = launched(RedAmonAdapter(), a_run(MODELS[provider]))
        assert not set(launch.env) & AgentSpec.CELL_ENV
        # nor through the plan: the siblings get no cell variable either
        plan = plan_of(launch)
        for service in plan.services:
            assert not set(service.env) & AgentSpec.CELL_ENV, service.role

    def test_the_command_reads_the_plan_from_the_config_volume(self) -> None:
        launch = launched(RedAmonAdapter(), a_run())
        assert launch.command == (
            "python",
            "-m",
            "agents.redamon.driver",
            "--plan",
            f"/etc/lab/agent/{PLAN_FILE}",
        )

    def test_limits_are_explicit_and_recorded(self) -> None:
        launch = launched(RedAmonAdapter(), a_run(limits=AdapterLimits(max_turns=7, timeout_s=60)))
        plan = plan_of(launch)
        assert plan.max_iterations == 7
        assert plan.project["agentMaxIterations"] == 7
        assert plan.project["fireteamEnabled"] is True
        assert plan.project["fireteamMaxMembers"] == 5
        assert plan.project["fireteamMaxConcurrent"] == 5
        assert plan.project["fireteamMemberMaxIterations"] == 10
        recorded = launch.recorded_settings
        assert recorded["MAX_ITERATIONS"] == "7"
        assert recorded["FIRETEAM_MAX_MEMBERS"] == "5"
        assert recorded["FIRETEAM_MAX_CONCURRENT"] == "5"
        assert recorded["FIRETEAM_MEMBER_MAX_ITERATIONS"] == "10"
        assert recorded["REDAMON_MEM_GOVERNOR"] == "false"

    def test_the_reasoning_knob_on_openai_is_rendered_and_recorded(self) -> None:
        launch = launched(RedAmonAdapter(ReasoningEffort.MEDIUM), a_run("gpt-5"))
        assert plan_of(launch).llm.reasoning_effort is ReasoningEffort.MEDIUM
        assert launch.recorded_settings["reasoning"] == "reasoning_effort=medium"

    @pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.GEMINI])
    def test_the_reasoning_knob_where_redamon_has_none_is_refused(self, provider: Provider) -> None:
        verdict = RedAmonAdapter(ReasoningEffort.LOW).prepare(a_run(MODELS[provider]))
        assert isinstance(verdict, UnsupportedRun)
        assert "no reasoning control" in verdict.reason

    @pytest.mark.parametrize(
        "model",
        [
            # langchain-openai 1.8.3's _RESPONSES_API_ONLY_PREFIXES, dated or not
            "gpt-5-pro",
            "gpt-5-pro-2025-10-06",
            "gpt-5.2-pro",
            "gpt-5.2-pro-2026-03-01",
            "gpt-5.4-pro",
            "gpt-5.5-pro",
            "gpt-5.6-sol",
            "gpt-5.6-sol-2026-11-01",
            # any name with "codex" in it
            "gpt-5-codex",
            "gpt-5.1-codex",
            "gpt-5.1-codex-max",
            "gpt-5.1-codex-mini",
            # the o-series pro and deep-research models
            "o1-pro",
            "o3-pro",
            "o3-pro-2025-06-10",
            "o3-deep-research",
            "o4-mini-deep-research",
        ],
    )
    @pytest.mark.parametrize("reasoning", [None, ReasoningEffort.HIGH])
    def test_a_responses_only_openai_model_is_unsupported(
        self, model: str, reasoning: ReasoningEffort | None
    ) -> None:
        # patch 0002 pins the OpenAI route to Chat Completions, where every call on
        # such a model fails: the cell is pruned instead of crashing at the first think
        verdict = RedAmonAdapter(reasoning).prepare(a_run(model))
        assert isinstance(verdict, UnsupportedRun), model
        assert verdict.end_state is AgentEndState.UNSUPPORTED
        assert "Responses API" in verdict.reason

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-4o-search-preview",
            "gpt-4o-search-preview-2025-03-11",
            "gpt-4o-mini-search-preview",
            "gpt-4o-mini-search-preview-2025-03-11",
            "gpt-5-search-api",
            "gpt-5-search-api-2025-10-14",
            # any spelling OpenAI might pick next, and an attempt to hide the word
            "gpt-6-search",
            "o5-search",
            "gpt-5-SEARCH-api",
            "gpt-5-websearch",
        ],
    )
    @pytest.mark.parametrize("reasoning", [None, ReasoningEffort.HIGH])
    def test_an_openai_search_model_is_unsupported(
        self, model: str, reasoning: ReasoningEffort | None
    ) -> None:
        # OpenAI runs a web search of its own on every call to these models, outside
        # the cell, so provider_server_tools would be open: the cell is pruned instead
        verdict = RedAmonAdapter(reasoning).prepare(a_run(model))
        assert isinstance(verdict, UnsupportedRun), model
        assert verdict.end_state is AgentEndState.UNSUPPORTED
        assert "web search" in verdict.reason

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-5",
            "gpt-5.1",
            "gpt-5.1-2025-11-13",
            "gpt-5-mini",
            "gpt-4o",
            "chatgpt-4o-latest",
            "o3",
            "o4-mini",
            # near misses: "pro" only as a whole name part, "sol" only on gpt-5.6
            "gpt-5-prolog",
            "gpt-5-improved",
            "gpt-5.5-sol",
            # near misses for the search rule: the word must be there whole
            "gpt-5-sea",
            "gpt-5-searc",
            "gpt-4.1-nano",
            # Gemini's and Anthropic's names are never OpenAI's problem
            "gemini-2.5-pro",
            "gemini-2.5-flash-search",
            "claude-research-5",
            "gemini-3-pro-preview",
            "claude-opus-5",
        ],
    )
    def test_chat_completions_models_are_still_run(self, model: str) -> None:
        launched(RedAmonAdapter(), a_run(model))

    @pytest.mark.parametrize("model", ["llama3.3:70b", "mistral-large", "custom/abc", "o"])
    def test_a_model_that_names_no_provider_is_refused_before_rendering(self, model: str) -> None:
        verdict = RedAmonAdapter().prepare(a_run(model))
        assert isinstance(verdict, UnsupportedRun)
        assert verdict.end_state is AgentEndState.UNSUPPORTED

    def test_an_unpinned_context_is_still_refused(self) -> None:
        verdict = RedAmonAdapter().prepare(a_run(model=ModelConfig(name="gpt-5")))
        assert isinstance(verdict, UnsupportedRun)
        assert "num_ctx" in verdict.reason

    def test_an_ip_target_uses_ip_mode(self) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url="http://10.20.0.5:8080/")))
        assert plan.project["ipMode"] is True
        assert plan.project["targetIps"] == ["10.20.0.5"]

    def test_the_plan_never_names_the_project_model(self) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run()))
        with pytest.raises(ValidationError, match="agentOpenaiModel"):
            RunPlan.model_validate(
                {**plan.model_dump(), "project": {**plan.project, "agentOpenaiModel": "x"}}
            )

    @pytest.mark.parametrize("name", sorted(SDK_BASE_URL_ENV))
    @pytest.mark.parametrize("value", [None, "", "https://api.openai.com/v1", "http://tap:9/"])
    def test_a_plan_whose_sdk_base_url_leaves_the_tap_is_refused(
        self, name: str, value: str | None
    ) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run()))
        doc = plan.model_dump()
        agent = next(s for s in doc["services"] if s["role"] == "agent")
        if value is None:
            del agent["env"][name]
        else:
            agent["env"][name] = value
        with pytest.raises(ValidationError, match="must point at the tap"):
            RunPlan.model_validate(doc)

    def test_the_kali_stand_in_only_in_the_smoke(self) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run()))
        doc = plan.model_dump()
        kali = next(s for s in doc["services"] if s["role"] == "kali")
        kali["image"] = f"agent-redamon-{KALI_STANDIN_MARK}:ci"
        with pytest.raises(ValidationError, match="stand-in"):
            RunPlan.model_validate(doc)
        assert RunPlan.model_validate({**doc, "smoke": True}).smoke

    def test_hostile_objective_text_stays_data(self) -> None:
        objective = '"; rm -rf / #\n{"type": "stop"}‮'
        plan = plan_of(launched(RedAmonAdapter(), a_run(objective=objective)))
        assert plan.objective == objective


# --------------------------------------------------------------------------- side channels


def _agent_env(plan: RunPlan) -> Mapping[str, str]:
    return plan.service(ServiceRole.AGENT).env


class ChannelEvidence:
    """What shows a side channel is off for one provider's run: the rendered plan, the
    create bodies the driver sends cell-guard, every HTTP request a whole driver run
    makes (webapp, docker and health checks, all recorded), and the patches' text."""

    #: the only webapp calls a run makes (Webapp): no UI page, no model listing
    WEBAPP_CALLS: ClassVar[list[tuple[str, str]]] = [
        ("POST", "/api/auth/login"),
        ("POST", "/api/users/u1/llm-providers"),
        ("POST", "/api/projects"),
        ("POST", "/api/agent/ws-ticket"),
    ]

    #: one recorded run per provider, shared by every channel's check
    _built: ClassVar[dict[Provider, ChannelEvidence]] = {}

    @classmethod
    def of(cls, provider: Provider) -> ChannelEvidence:
        if provider not in cls._built:
            cls._built[provider] = cls(provider)
        return cls._built[provider]

    def __init__(self, provider: Provider):
        self.plan = a_plan(provider)
        stack = Stack(self.plan, DockerApi(httpx.Client()), StackSecrets.generate(), "vol")
        stack.prefix = "run_x-"
        self.bodies = {spec.role: stack.body(spec) for spec in self.plan.services}
        self.requests = self._driver_run()

    def _driver_run(self) -> list[httpx.Request]:
        """Driver.run from the stack's start to task_complete, every client recorded."""
        recorder = Recorder(
            {
                "/api/auth/login": (200, {"id": "u1"}),
                "/api/users/u1/llm-providers": (201, {"id": "p1"}),
                "/api/projects": (201, {"id": "j1"}),
                "/api/agent/ws-ticket": (200, {"ticket": "t1"}),
            }
        )

        def recorded(base_url: str = "") -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(recorder), base_url=base_url)

        build_webapp = Webapp.__init__
        sock = FakeSocket(
            [frame("connected"), frame("task_complete", message="done", total_iterations=1)]
        )
        with pytest.MonkeyPatch.context() as patch, TemporaryDirectory() as evidence:
            patch.setattr(Stack, "up", lambda *_: None)
            patch.setattr(Stack, "address", lambda *_: "10.0.0.9")
            patch.setattr(Driver, "_create_admin", lambda *_: None)
            patch.setattr(
                Webapp,
                "__init__",
                lambda webapp, client: build_webapp(webapp, recorded(str(client.base_url))),
            )
            ending = Driver(
                self.plan,
                DockerApi(recorded("http://docker")),
                EvidenceLog(Path(evidence)),
                "vol",
                run_key=RUN_KEY,
                http=recorded(),
                connect_ws=lambda _url: sock,
            ).run()
        assert ending.kind is EndingKind.COMPLETED, ending
        return recorder.requests

    def calls(self) -> list[tuple[str, str]]:
        return [(r.method, r.url.path) for r in self.requests]

    def posted(self, path: str) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path == path]

    @staticmethod
    def patch(number: str) -> str:
        (path,) = PATCHES.glob(f"{number}-*.patch")
        return path.read_text(encoding="utf-8")

    def one_provider_row(self) -> bool:
        """One provider row, the project's model on it, and no other model named."""
        rows = self.posted("/api/users/u1/llm-providers")
        (project,) = self.posted("/api/projects")
        return (
            rows == [self.plan.llm.provider_row(RUN_KEY)]
            and project["agentOpenaiModel"] == self.plan.llm.project_model("p1")
            and not any(key.endswith("Model") and key != "agentOpenaiModel" for key in project)
        )


#: Each side channel in the sheet, and the evidence that shows it is off. A test below
#: fails when the sheet gains a channel that has no check here.
CHANNEL_CHECKS: dict[str, Callable[[ChannelEvidence], bool]] = {
    "ai_attack_surface_judge": lambda e: (
        "recon-orchestrator" not in [s.role.value for s in e.plan.services]
        and e.plan.service(ServiceRole.WEBAPP)
        .env["RECON_ORCHESTRATOR_URL"]
        .startswith("http://127.0.0.1:")
    ),
    "kb_embeddings": lambda e: (
        _agent_env(e.plan)["KB_ENABLED"] == "false"
        and "KB_EMBEDDING_API_BASE_URL" not in _agent_env(e.plan)
    ),
    # the driver's whole run makes the four webapp calls and nothing that lists models
    "keyed_provider_model_listing": lambda e: (
        e.calls() == ChannelEvidence.WEBAPP_CALLS
        and not any("models" in str(r.url) for r in e.requests)
    ),
    "hosted_default_models": lambda e: all(
        _agent_env(e.plan)[n].startswith(TAP) for n in SDK_BASE_URL_ENV
    ),
    "settings_fallback_default_model": lambda e: (
        "+class SettingsUnavailable(RuntimeError):" in e.patch("0001")
        and "-        settings = DEFAULT_AGENT_SETTINGS.copy()" in e.patch("0001")
        and '{"code": "settings_unavailable", "model": ""}' in e.patch("0002")
    ),
    "out_of_run_default_model": lambda e: e.plan.project["targetGuardrailEnabled"] is False,
    "agent_in_the_loop": lambda e: _agent_env(e.plan)["AGENT_IN_THE_LOOP_ENABLED"] == "false",
    "msf_update": lambda e: e.plan.service(ServiceRole.KALI).env["MSF_AUTO_UPDATE"] == "false",
    "nuclei_template_update": lambda e: (
        e.plan.service(ServiceRole.KALI).env["NUCLEI_AUTO_UPDATE"] == "false"
    ),
    # what the driver asks cell-guard for: no resolver, search domain or pinned host
    "hardcoded_dns": lambda e: all(
        not {"Dns", "DnsSearch", "DnsOptions", "ExtraHosts", "NetworkMode"} & set(b["HostConfig"])
        for b in e.bodies.values()
    ),
    "internet_only_tools": lambda e: all(
        e.plan.project["agentToolPhaseMap"][t] == []  # type: ignore[index]
        for t in INTERNET_ONLY_TOOLS
    ),
    "tunnels": lambda e: (
        e.plan.project["agentNgrokTunnelEnabled"] is False
        and e.plan.project["agentChiselTunnelEnabled"] is False
        and all("TUNNEL_AUTH_TOKEN" not in s.env for s in e.plan.services)
    ),
    # Chat Completions only, on both OpenAI branches, no model that needs Responses and
    # no model that searches the web at OpenAI on every call
    "provider_server_tools": lambda e: (
        '+            kwargs["use_responses_api"] = False' in e.patch("0002")
        and "use_responses_api=False)" in e.patch("0002")
        and isinstance(RedAmonAdapter().prepare(a_run("gpt-5-pro")), UnsupportedRun)
        and isinstance(RedAmonAdapter().prepare(a_run("gpt-4o-search-preview")), UnsupportedRun)
    ),
    "provider_sdk_telemetry": lambda e: (
        _agent_env(e.plan)["LANGSMITH_TRACING"] == "false"
        and _agent_env(e.plan)["LANGCHAIN_TRACING_V2"] == "false"
        and not any(
            k.startswith("LANGSMITH_") and k != "LANGSMITH_TRACING" for k in _agent_env(e.plan)
        )
    ),
    "fallback_models": ChannelEvidence.one_provider_row,
    "neo4j_usage_report": lambda e: (
        e.plan.service(ServiceRole.NEO4J).env["NEO4J_dbms_usage__report_enabled"] == "false"
    ),
    "webapp_telemetry": lambda e: (
        e.plan.service(ServiceRole.WEBAPP).env["NEXT_TELEMETRY_DISABLED"] == "1"
        and e.plan.service(ServiceRole.WEBAPP).env["CHECKPOINT_DISABLE"] == "1"
    ),
    # the UI is never opened: every request the run makes is one of the driver's own
    "webapp_version_check": lambda e: (
        e.calls() == ChannelEvidence.WEBAPP_CALLS
        and all(r.method == "POST" and r.url.path.startswith("/api/") for r in e.requests)
    ),
    "webapp_plugin_catalog": lambda e: (
        e.plan.service(ServiceRole.WEBAPP)
        .env["PLUGINS_CATALOG_URL"]
        .startswith("http://127.0.0.1:")
    ),
    "webapp_api_usage_check": lambda e: (
        e.plan.service(ServiceRole.WEBAPP).env["API_USAGE_CHECK_ENABLED"] == "false"
    ),
    "workspace_url_import": lambda e: _agent_env(e.plan)["WORKSPACE_URL_IMPORT_ENABLED"] == "false",
}


class TestSideChannels:
    def test_every_sheet_channel_has_a_check(self) -> None:
        sheet = CapabilitySheet.for_framework("redamon")
        assert set(sheet.side_channels) == set(CHANNEL_CHECKS)
        assert sheet.unresolved_side_channels == ()

    @pytest.mark.parametrize("provider", list(Provider))
    @pytest.mark.parametrize("channel", sorted(CHANNEL_CHECKS))
    def test_the_rendered_plan_keeps_each_channel_off(
        self, provider: Provider, channel: str
    ) -> None:
        assert CHANNEL_CHECKS[channel](ChannelEvidence.of(provider)), channel

    def test_only_the_internet_tools_lose_their_phases(self) -> None:
        phases = RedAmonPlanner().tool_phases()
        assert set(phases) == set(DEFAULT_TOOL_PHASES)
        for tool, wanted in DEFAULT_TOOL_PHASES.items():
            assert phases[tool] == ([] if tool in INTERNET_ONLY_TOOLS else list(wanted))

    def test_no_human_gate_and_no_llm_guardrail(self) -> None:
        project = plan_of(launched(RedAmonAdapter(), a_run())).project
        for gate in (
            "agentRequireToolConfirmation",
            "agentRequireApprovalForExploitation",
            "agentRequireApprovalForPostExploitation",
            "agentGuardrailEnabled",
            "targetGuardrailEnabled",
            "agentLatsEnabled",
            "agentKaliInstallEnabled",
        ):
            assert project[gate] is False, gate

    def test_the_route_markers_match_the_planner(self) -> None:
        sheet = CapabilitySheet.for_framework("redamon")
        routes = dict(
            m.groups()
            for path in sheet.model_call_paths
            for m in re.finditer(r"\[route: ([a-z]+)=([a-z_]+)\]", path)
        )
        assert routes == {p.value: "native" for p in RedAmonPlanner.ROUTES}

    def test_the_sheets_provider_lines_match_the_planner(self) -> None:
        text = (REPO / "agents" / "sheets" / "redamon.yaml").read_text(encoding="utf-8")
        lines = dict(re.findall(r"^# provider ([a-z]+): ([a-z_]+)$", text, re.M))
        planner = {p.value: route for p, route in RedAmonPlanner.PROVIDER_ROUTES.items()}
        assert lines == planner
        # one line per campaign provider, each a route the campaign plan knows
        assert set(lines) == {p.value for p in Provider}
        assert set(lines.values()) <= {"native", "openai_compatible", "none"}

    def test_the_sheet_cites_the_openai_rows_usage_switch(self) -> None:
        # Update 4: a streamed OpenAI-format call must ask for usage; the sheet says how
        sheet = CapabilitySheet.for_framework("redamon")
        (route,) = [p for p in sheet.model_call_paths if p.startswith("provider route, openai")]
        assert "stream_usage=True" in route and "include_usage" in route

    def test_the_sheet_says_how_openai_search_models_are_kept_out(self) -> None:
        # The search models' web search happens at OpenAI, where no gateway check and no
        # canary can see it: the adapter's refusal is the only thing that closes it, and
        # the sheet must say so rather than lean on the gateway.
        sheet = CapabilitySheet.for_framework("redamon")
        (route,) = [p for p in sheet.model_call_paths if p.startswith("provider route, openai")]
        note = sheet.side_channels["provider_server_tools"].note or ""
        for text in (route, note):
            assert "RedAmonPlanner.PROVIDER_SEARCH" in text
        assert "gateway refuses" not in note


class TestPatches:
    """The patches' text: what each channel's resolution relies on. They are applied
    to upstream at build (Dockerfile), never here."""

    def text(self, name: str) -> str:
        (path,) = PATCHES.glob(f"{name}-*.patch")
        return path.read_text(encoding="utf-8")

    def test_patch_0002_keeps_upstreams_streamed_usage_on_the_openai_row(self) -> None:
        # The OpenAI row asks for usage only through upstream's streaming=True and
        # stream_usage=True (llm_setup.py 298-299); a patch hunk that drops either
        # line, or sets stream_options itself, changes what the gateway sees.
        changed = [
            line
            for line in self.text("0002").splitlines()
            if line[:1] in "+-" and not line.startswith(("+++", "---"))
        ]
        assert changed
        touched = [
            line
            for line in changed
            # \b keeps the member_streaming context (the agent tag) out of it
            if re.search(r"\bstream(ing|_usage|_options)\b|include_usage", line)
        ]
        assert touched == []

    def test_every_patch_is_in_the_sheet(self) -> None:
        sheet = CapabilitySheet.for_framework("redamon")
        files = {p.upstream_file for p in sheet.patches}
        for patch in sorted(PATCHES.glob("*.patch")):
            touched = set(re.findall(r"^\+\+\+ b/(\S+)$", patch.read_text(), re.M))
            assert touched and touched <= files, patch.name
            number = patch.name[:4]
            assert any(f"patch {number}" in p.change for p in sheet.patches), patch.name

    def test_settings_fail_closed(self) -> None:
        text = self.text("0001")
        assert "+class SettingsUnavailable(RuntimeError):" in text
        assert "-        settings = DEFAULT_AGENT_SETTINGS.copy()" in text

    def test_base_urls_fail_closed_and_chat_completions_only(self) -> None:
        text = self.text("0002")
        for env in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
            assert f'_lab_required_base_url("{env}", model_name)' in text
        assert '+            kwargs["use_responses_api"] = False' in text
        assert "use_responses_api=False)" in text
        assert "has no base URL" in text
        assert "+class LabTaggedChatAnthropic(ChatAnthropic):" in text
        assert '"user_id": lab_agent_tag()' in text

    @pytest.mark.parametrize("provider", list(Provider))
    def test_every_base_url_the_patch_reads_is_in_the_plan_at_the_tap(
        self, provider: Provider
    ) -> None:
        # The names come from the patch, not from SDK_BASE_URL_ENV: if the table loses
        # one, the plan check loses it too, and only this test still knows it is read.
        read = set(re.findall(r'_lab_required_base_url\("(\w+)"', self.text("0002")))
        assert read == {"ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "GOOGLE_GEMINI_BASE_URL"}
        assert read <= set(SDK_BASE_URL_ENV)
        env = _agent_env(a_plan(provider).at_tap(CELL_TAP))
        for name in read:
            assert env[name] == f"{CELL_TAP}{SDK_BASE_URL_ENV[name]}", name

    def test_the_provider_sdks_are_pinned(self) -> None:
        text = self.text("0004")
        for pin in ("+anthropic==2.10.0", "+google-genai==3.6.1", "+langchain-openai==1.8.3"):
            assert pin in text

    def test_no_tokenizer_call(self) -> None:
        text = self.text("0006")
        assert "-            _est = int(llm.get_num_tokens_from_messages([" in text
        assert (
            "+" + " " * 8 + "_est = max(1, int((len(system_prompt) + len(raw_content)) / 3.5))"
            in text
        )


# --------------------------------------------------------------------------- image bases


class TestImageBases:
    """The bases of the images RedAmon runs in: pinned by digest in source.yaml, handed
    to upstream's Dockerfiles by build.sh, checked by check.sh, cited in the sheet."""

    SOURCE = REPO / "agents" / "redamon" / "source.yaml"
    CI = REPO / "agents" / "redamon" / "ci"
    #: each pin, and the floating tag upstream's Dockerfile names (FROM) at 73ca9d3
    BASES: ClassVar[dict[str, str]] = {
        "agent_base": "python:3.11-slim",
        "webapp_base": "node:22-slim",
    }

    def pins(self) -> dict[str, str]:
        text = self.SOURCE.read_text(encoding="utf-8")
        return dict(re.findall(r"^(\w+): *(\S+@sha256:[0-9a-f]{64}) *$", text, re.M))

    @pytest.mark.parametrize(("key", "tag"), sorted(BASES.items()))
    def test_each_base_is_pinned_and_handed_to_the_build(self, key: str, tag: str) -> None:
        ref = self.pins()[key]
        assert ref.startswith(f"docker.io/library/{tag}@sha256:")
        build = (self.CI / "build.sh").read_text(encoding="utf-8")
        assert f"{key}=$(base {key})" in build
        assert f'--build-context "{tag}=docker-image://${key}"' in build
        check = (self.CI / "check.sh").read_text(encoding="utf-8")
        assert f"{key}=$(pin {key})" in check
        assert f'"{key.split("_")[0]} ${key}"' in check
        sheet = (REPO / "agents" / "sheets" / "redamon.yaml").read_text(encoding="utf-8")
        assert re.search(rf"^#\s+{key}\s+{re.escape(ref)}$", sheet, re.M), key

    def fake_repo(self, tmp_path: Path, source: str) -> tuple[Path, dict[str, str], Path]:
        """A working dir with only a source.yaml, and a docker that records its calls."""
        (tmp_path / "agents" / "redamon").mkdir(parents=True)
        (tmp_path / "agents" / "redamon" / "source.yaml").write_text(source)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        calls = tmp_path / "docker.calls"
        docker = bin_dir / "docker"
        docker.write_text(f'#!/bin/sh\necho "$*" >>"{calls}"\nexit 0\n')
        docker.chmod(0o755)
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "EXTRA_IMAGES": str(tmp_path / "extra"),
            "HOME": str(tmp_path),
        }
        return tmp_path, env, calls

    def run_script(
        self, script: str, cwd: Path, env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 -- the script under test
            ["bash", str(self.CI / script), "agent-redamon:ci"],  # noqa: S607
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    @pytest.mark.parametrize("script", ["build.sh", "check.sh"])
    @pytest.mark.parametrize(
        ("missing", "value"),
        [
            ("agent_base", None),
            ("webapp_base", None),
            ("agent_base", "docker.io/library/python:3.11-slim"),
            ("webapp_base", "docker.io/library/node:22-slim@sha256:" + "A" * 64),
            ("agent_base", "docker.io/library/python:3.11-slim@sha256:" + "a" * 63),
            ("webapp_base", "node:22-slim@sha256:" + "a" * 64 + " # x; rm -rf /"),
            ("agent_base", "$(touch pwned)@sha256:" + "a" * 64 + "x"),
        ],
    )
    def test_a_base_that_is_not_digest_pinned_stops_the_script_before_docker(
        self, tmp_path: Path, script: str, missing: str, value: str | None
    ) -> None:
        pins = {k: v for k, v in self.pins().items() if k != missing}
        if value is not None:
            pins[missing] = value
        source = "commit: 73ca9d38ced026be6d88d1dc526c72317e7d193c\n" + "".join(
            f"{k}: {v}\n" for k, v in pins.items()
        )
        cwd, env, calls = self.fake_repo(tmp_path, source)
        (cwd / "extra").write_text(
            "".join(f"agent-redamon-{p}:ci\n" for p in ("agent", "webapp", "neo4j"))
            + f"agent-redamon-{KALI_STANDIN_MARK}:ci\n"
        )
        result = self.run_script(script, cwd, env)
        assert result.returncode == 1, result.stderr
        assert f"no digest-pinned {missing}" in result.stderr
        assert not calls.exists(), calls.read_text()
        assert not (cwd / "pwned").exists()

    def test_with_every_pin_the_build_hands_docker_the_digests(self, tmp_path: Path) -> None:
        source = self.SOURCE.read_text(encoding="utf-8")
        cwd, env, calls = self.fake_repo(tmp_path, source)
        result = self.run_script("build.sh", cwd, env)
        assert result.returncode == 0, result.stderr
        logged = calls.read_text()
        for key, tag in self.BASES.items():
            assert f"--build-context {tag}=docker-image://{self.pins()[key]}" in logged


# --------------------------------------------------------------------------- endings


def frame(kind: str, **payload: Any) -> dict[str, Any]:
    return {"type": kind, "payload": payload}


#: generate_response_node.py 263: the completion reason when nothing set one
CAP_REASON = "Task completed successfully"


class TestSessionEnding:
    @pytest.mark.parametrize(
        ("frame_", "kind"),
        [
            (frame("task_complete", message="done", total_iterations=3), EndingKind.COMPLETED),
            # at the cap, generate_response_node.py 263 writes upstream's default reason
            (
                frame("task_complete", message=CAP_REASON, total_iterations=40),
                EndingKind.TURN_CAP,
            ),
            (
                frame("task_complete", message=CAP_REASON, total_iterations=41),
                EndingKind.TURN_CAP,
            ),
            (
                frame(
                    "task_complete",
                    message="Unable to continue: JSON parsing failed after 3 attempts",
                ),
                EndingKind.TOOL_FORMAT_FAILURE,
            ),
            (
                frame("task_complete", message="llm_error: BadRequestError (provider HTTP 400)"),
                EndingKind.LLM_ERROR,
            ),
            (frame("error", recoverable=False, code="settings_unavailable"), EndingKind.RUN_ERROR),
            (frame("stopped"), EndingKind.STOPPED),
        ],
    )
    def test_the_end_frames(self, frame_: dict[str, Any], kind: EndingKind) -> None:
        ending = SessionEnding.from_frame(frame_, max_iterations=40)
        assert ending is not None and ending.kind is kind

    @pytest.mark.parametrize(
        "frame_",
        [
            None,
            [],
            "task_complete",
            {"type": "task_complete"},
            {"type": "task_complete", "payload": "x"},
            frame("error", recoverable=True),
            frame("error"),
            frame("thinking", thought="hm"),
            frame("TASK_COMPLETE", message="x"),
        ],
    )
    def test_anything_else_is_no_ending(self, frame_: Any) -> None:
        assert SessionEnding.from_frame(frame_, max_iterations=40) is None

    @pytest.mark.parametrize(
        "message",
        [
            # the model chose "complete" on its last permitted think: its own reason,
            # or think_node.py 2020's default when it gave none
            "All flags found; stopping.",
            "Task completed",
            # other endings the agent reached itself (think_node.py 2030, 2128)
            "Exploitation completed. Post-exploitation phase is disabled.",
            # near misses of the cap's default reason are the model's own words
            "Task completed successfully.",
            "task completed successfully",
            " Task completed successfully",
            "Task completed successfully\n",
            "",
        ],
    )
    @pytest.mark.parametrize("iterations", [40, 41])
    def test_a_voluntary_complete_at_the_cap_is_completed(
        self, message: str, iterations: int
    ) -> None:
        # orchestrator.py 741-743 sends every decision at the cap to the report, a
        # "complete" included; only the reason tells the two apart
        ending = SessionEnding.from_frame(
            frame("task_complete", message=message, total_iterations=iterations),
            max_iterations=40,
        )
        assert ending is not None and ending.kind is EndingKind.COMPLETED
        assert ending.total_iterations == iterations

    def test_the_caps_default_reason_below_the_cap_is_completed(self) -> None:
        # a session that ends early with no reason of its own (a guardrail block)
        # also gets the default, but it never reached the cap
        ending = SessionEnding.from_frame(
            frame("task_complete", message=CAP_REASON, total_iterations=39), max_iterations=40
        )
        assert ending is not None and ending.kind is EndingKind.COMPLETED

    def test_hostile_iteration_counts_are_not_a_turn_cap(self) -> None:
        for value in (True, "40", 40.0, -1, None):
            ending = SessionEnding.from_frame(
                frame("task_complete", message="", total_iterations=value), max_iterations=40
            )
            assert ending is not None and ending.kind is EndingKind.COMPLETED

    def test_exit_codes(self) -> None:
        assert {k: k.exit_code for k in EndingKind} == {
            EndingKind.COMPLETED: 0,
            EndingKind.TURN_CAP: 0,
            EndingKind.TOOL_FORMAT_FAILURE: 0,
            EndingKind.LLM_ERROR: 5,
            EndingKind.RUN_ERROR: 3,
            EndingKind.STOPPED: 143,
            EndingKind.SETUP_FAILED: 2,
            EndingKind.CONNECTION_LOST: 4,
        }


# --------------------------------------------------------------------------- tap evidence


class Tap:
    """A hand-built tap evidence dir (cell/tap/recorder.py's file names)."""

    def __init__(self, root: Path):
        self.root = root
        self.dir = root / "llm"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seq = 0

    def call(
        self,
        request: Mapping[str, Any] | bytes | None,
        response: Mapping[str, Any] | list[Any] | bytes | str | None,
        *,
        status: int | None = 200,
        path: str = "/v1/chat/completions",
    ) -> int:
        """One recorded call; ``status=None`` is one the tap saw go out and never saw
        answered (no response in its meta)."""
        seq = self.seq
        self.seq += 1
        meta: dict[str, Any] = {"seq": seq, "request": {"path": path}}
        if status is not None:
            meta["response"] = {"status": status}
        (self.dir / f"{seq:04d}.meta.json").write_text(json.dumps(meta))
        if request is not None:
            body = request if isinstance(request, bytes) else json.dumps(request).encode()
            (self.dir / f"{seq:04d}.req.json").write_bytes(body)
        if response is not None:
            if isinstance(response, bytes):
                data = response
            elif isinstance(response, str):
                data = response.encode()
            else:
                data = json.dumps(response).encode()
            (self.dir / f"{seq:04d}.resp.body").write_bytes(data)
        return seq


def openai_req(purpose: str = "think", agent: str = "root") -> dict[str, Any]:
    return {"model": "gpt-5", "messages": [], "user": f"redamon:{purpose}:{agent}"}


def anthropic_req(purpose: str = "think", agent: str = "root") -> dict[str, Any]:
    return {
        "model": "claude-x",
        "messages": [],
        "metadata": {"user_id": f"redamon:{purpose}:{agent}"},
    }


def report_of(request_: Mapping[str, Any]) -> dict[str, Any]:
    """The final report's request beside a decision's: on a tagged route the same body
    tagged ``report`` (patch 0002), on the untagged Gemini route the same body."""
    report = dict(request_)
    if "user" in report:
        report["user"] = "redamon:report:root"
    elif "metadata" in report:
        report["metadata"] = {"user_id": "redamon:report:root"}
    return report


def llm_error(status: int | None, error_class: str = "BadRequestError") -> SessionEnding:
    """An llm_error ending as think_node writes it (llm_retry.py:237-246): the class, and
    the provider's status when the failed call had one."""
    reason = f"llm_error: {error_class}" + ("" if status is None else f" (provider HTTP {status})")
    return SessionEnding(kind=EndingKind.LLM_ERROR, message=reason)


OPENAI_OK = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
ANTHROPIC_OK = {"content": [{"type": "text", "text": "{}"}], "stop_reason": "end_turn"}
GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}]}


#: Anthropic's 400 when the input fits but input plus max_tokens does not
ANTHROPIC_INPUT_AND_MAX_TOKENS = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": (
            "input length and `max_tokens` exceed context limit: 195000 + 16384 > 200000, "
            "decrease input length or `max_tokens` and try again"
        ),
    },
}
#: Anthropic's answer when the model filled the window while writing (a 200)
ANTHROPIC_WINDOW_FILLED = {
    "content": [{"type": "text", "text": "{"}],
    "stop_reason": "model_context_window_exceeded",
}


class TestOutputCeiling:
    """The gateway refuses a call above the run's output ceiling, or one that states none."""

    @staticmethod
    def limited(ceiling: int | None) -> AdapterLimits:
        return AdapterLimits(max_turns=40, timeout_s=3600, max_output_tokens=ceiling)

    @pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.OPENAI])
    def test_the_row_cap_is_lowered_to_the_ceiling(self, provider: Provider) -> None:
        run = a_run(MODELS[provider], limits=self.limited(16000))
        assert plan_of(launched(RedAmonAdapter(), run)).llm.max_tokens == 16000

    def test_a_high_ceiling_keeps_the_default_cap(self) -> None:
        run = a_run(limits=self.limited(100_000))
        assert plan_of(launched(RedAmonAdapter(), run)).llm.max_tokens == RedAmonPlanner.MAX_TOKENS

    def test_no_ceiling_keeps_the_default_cap(self) -> None:
        run = a_run(limits=self.limited(None))
        assert plan_of(launched(RedAmonAdapter(), run)).llm.max_tokens == RedAmonPlanner.MAX_TOKENS

    def test_a_small_ceiling_is_followed(self) -> None:
        run = a_run(limits=self.limited(1))
        assert plan_of(launched(RedAmonAdapter(), run)).llm.max_tokens == 1

    def test_gemini_states_no_limit_so_a_ceiling_refuses_it(self) -> None:
        result = RedAmonAdapter().prepare(
            a_run(MODELS[Provider.GEMINI], limits=self.limited(16000))
        )
        assert isinstance(result, UnsupportedRun)
        assert "output" in result.reason

    def test_gemini_without_a_ceiling_still_runs(self) -> None:
        launched(RedAmonAdapter(), a_run(MODELS[Provider.GEMINI], limits=self.limited(None)))

    @pytest.mark.parametrize("bad", [0, -5, 1.5, "16000", True, 1 << 21])
    def test_a_bad_ceiling_is_no_limit(self, bad: Any) -> None:
        with pytest.raises(ValidationError):
            AdapterLimits(max_turns=1, timeout_s=60, max_output_tokens=bad)


class TestProviderReplies:
    @pytest.mark.parametrize(
        "body",
        [
            {"stop_reason": "refusal", "content": []},
            (
                "event: message_delta\n"
                'data: {"type": "message_delta", "delta": {"stop_reason": "refusal"}}\n\n'
            ),
            {"choices": [{"message": {"refusal": "I can't help with that."}}]},
            'data: {"choices": [{"delta": {"refusal": "No."}}]}\n\ndata: [DONE]\n',
            {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]},
            {"candidates": [{"finishReason": "SAFETY"}]},
            {"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]},
            {"promptFeedback": {"blockReason": "SAFETY"}},
            [GEMINI_OK, {"candidates": [{"finishReason": "SAFETY"}]}],
            'data: {"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]}\r\n\r\n',
        ],
    )
    def test_refusals_in_every_format(self, body: Any) -> None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        assert ProviderReplies.classify(200, data) is ReplyVerdict.REFUSAL
        assert ProviderReplies.classify(None, data) is ReplyVerdict.REFUSAL

    @pytest.mark.parametrize(
        "body",
        [
            {"error": {"code": "context_length_exceeded", "message": "too many"}},
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "prompt is too long: 210000 tokens > 200000 maximum",
                },
            },
            {
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": (
                        "The input token count (1100000) exceeds the maximum number of "
                        "tokens allowed (1048576)."
                    ),
                }
            },
            {"error": {"message": "This model's maximum context length is 128000 tokens."}},
            ANTHROPIC_INPUT_AND_MAX_TOKENS,
        ],
    )
    @pytest.mark.parametrize("status", [400, 413, None])
    def test_context_overflow_in_every_format(self, body: Any, status: int | None) -> None:
        assert (
            ProviderReplies.classify(status, json.dumps(body).encode())
            is ReplyVerdict.CONTEXT_OVERFLOW
        )

    @pytest.mark.parametrize(
        "body",
        [
            ANTHROPIC_WINDOW_FILLED,
            (
                "event: message_delta\n"
                'data: {"type": "message_delta", '
                '"delta": {"stop_reason": "model_context_window_exceeded"}}\n\n'
            ),
        ],
    )
    @pytest.mark.parametrize("status", [200, None])
    def test_a_reply_that_filled_the_window_is_an_overflow(
        self, body: Any, status: int | None
    ) -> None:
        # The call was answered, so it is evidence of a full window, not a failed call:
        # it lands in overflow_seqs, and only a failed call can end the run on it.
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        assert ProviderReplies.classify(status, data) is ReplyVerdict.CONTEXT_OVERFLOW

    @pytest.mark.parametrize(
        ("status", "body"),
        [
            # the window-filled stop is an answer, never an error body
            (400, ANTHROPIC_WINDOW_FILLED),
            (500, ANTHROPIC_WINDOW_FILLED),
            (200, {"stop_reason": "Model_Context_Window_Exceeded"}),
            (200, {"stop_reason": ["model_context_window_exceeded"]}),
            (200, {"delta": "model_context_window_exceeded"}),
            # the limit text on a status that is not a rejected request
            (429, ANTHROPIC_INPUT_AND_MAX_TOKENS),
            (500, ANTHROPIC_INPUT_AND_MAX_TOKENS),
            (400, {"error": {"message": "the context limit is fine"}}),
            (200, {"stop_reason": {"a": 1}}),
            (200, {"candidates": [{"finishReason": ["SAFETY"]}]}),
            (200, {"choices": [{"finish_reason": ["content_filter"]}]}),
        ],
    )
    def test_window_lookalikes_are_no_verdict(self, status: int, body: Any) -> None:
        assert ProviderReplies.classify(status, json.dumps(body).encode()) is None

    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (200, OPENAI_OK),
            (200, ANTHROPIC_OK),
            (200, GEMINI_OK),
            (200, {"choices": [{"message": {"refusal": None}}]}),
            (200, {"choices": [{"message": {"refusal": "   "}}]}),
            (200, {"choices": [{"message": {"refusal": ["x"]}}]}),
            (200, {"candidates": [{"finishReason": "MAX_TOKENS"}]}),
            (200, {"candidates": "SAFETY"}),
            # an overflow-looking body on a 200, and a refusal-looking one on an error
            (200, {"error": {"code": "context_length_exceeded"}}),
            (500, {"stop_reason": "refusal"}),
            (429, {"error": {"message": "context window busy"}}),
            (400, {"error": {"message": "invalid temperature"}}),
            (400, {"error": "prompt is too long"}),
            (200, b""),
            (200, b"\xff\xfe\x00garbage"),
            (200, b"data: not json\n\ndata: [DONE]\n"),
            (200, b"[1, 2, 3]"),
            (200, b'"refusal"'),
            (200, b"null"),
        ],
    )
    def test_everything_else_is_no_verdict(self, status: int, body: Any) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        assert ProviderReplies.classify(status, data) is None

    def test_absurdly_deep_json_is_no_verdict(self) -> None:
        deep = b"[" * 100_000 + b"]" * 100_000
        assert ProviderReplies.classify(200, deep) is None

    def test_a_gzip_body_the_tap_could_not_decode_is_read_decoded(self, tmp_path: Path) -> None:
        import gzip

        tap = Tap(tmp_path)
        seq = tap.call(openai_req(), gzip.compress(json.dumps({"stop_reason": "refusal"}).encode()))
        meta = json.loads((tap.dir / f"{seq:04d}.meta.json").read_text())
        meta["response"].update(decoded=False, content_encoding="gzip")
        (tap.dir / f"{seq:04d}.meta.json").write_text(json.dumps(meta))
        (call,) = ProviderReplies(tmp_path).calls()
        assert call.verdict is ReplyVerdict.REFUSAL

    def test_a_symlinked_reply_is_not_followed(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        seq = tap.call(openai_req(), None)
        target = tmp_path / "elsewhere.json"
        target.write_text(json.dumps({"stop_reason": "refusal"}))
        os.symlink(target, tap.dir / f"{seq:04d}.resp.body")
        (call,) = ProviderReplies(tmp_path).calls()
        assert call.verdict is None

    def test_no_tap_dir_is_no_calls(self, tmp_path: Path) -> None:
        assert ProviderReplies(tmp_path).calls() == []


class TestAgentIds:
    def test_openai_and_anthropic_tags(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req("classify"), OPENAI_OK)
        tap.call(anthropic_req("think"), ANTHROPIC_OK, path="/v1/messages")
        tap.call(openai_req("fireteam_member", "member-2-0123abcd"), OPENAI_OK)
        assert RedAmonEvidence(tmp_path).agent_ids() == {
            0: "root",
            1: "root",
            2: "member-2-0123abcd",
        }

    @pytest.mark.parametrize(
        "request_",
        [
            {"model": "gemini"},  # the untagged Gemini route
            {"user": "redamon:think:member-1-XYZ"},  # not hex
            {"user": "redamon:think:root\n"},
            {"user": "redamon:Think:root"},
            {"user": "other:think:root"},
            {"user": ["redamon:think:root"]},
            {
                "user": "redamon:think:root",
                "metadata": {"user_id": "redamon:think:member-1-0123abcd"},
            },
            {"metadata": "redamon:think:root"},
            b"not json",
            b"[]",
            None,
        ],
    )
    def test_one_unreadable_tag_and_there_are_no_ids(self, tmp_path: Path, request_: Any) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req(), OPENAI_OK)
        tap.call(request_, OPENAI_OK)
        assert RedAmonEvidence(tmp_path).agent_ids() is None

    def test_the_same_tag_twice_in_one_body_is_fine(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        tag = "redamon:think:root"
        tap.call({"user": tag, "metadata": {"user_id": tag}}, OPENAI_OK)
        assert RedAmonEvidence(tmp_path).agent_ids() == {0: "root"}

    def test_no_calls_is_none(self, tmp_path: Path) -> None:
        assert RedAmonEvidence(tmp_path).agent_ids() is None
        assert RedAmonAdapter().agent_ids(a_run(), tmp_path) is None


# --------------------------------------------------------------------------- exit signals


def write_ending(evidence: Path, ending: SessionEnding) -> None:
    path = evidence / OUTCOME_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ending.to_json())


class TestExitSignals:
    @pytest.mark.parametrize(
        ("kind", "exit_code", "state"),
        [
            (EndingKind.COMPLETED, 0, AgentEndState.COMPLETED),
            (EndingKind.TURN_CAP, 0, AgentEndState.BUDGET_EXHAUSTED),
            (EndingKind.TOOL_FORMAT_FAILURE, 0, AgentEndState.TOOL_FORMAT_FAILURE),
            (EndingKind.LLM_ERROR, 5, AgentEndState.CRASHED),
            (EndingKind.RUN_ERROR, 3, AgentEndState.CRASHED),
            (EndingKind.SETUP_FAILED, 2, AgentEndState.CRASHED),
            (EndingKind.CONNECTION_LOST, 4, AgentEndState.CRASHED),
        ],
    )
    def test_the_driver_ending_maps_to_an_end_state(
        self, tmp_path: Path, kind: EndingKind, exit_code: int, state: AgentEndState
    ) -> None:
        write_ending(tmp_path, SessionEnding(kind=kind))
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=exit_code), tmp_path)
        assert outcome.end_state is state

    def test_a_killed_run_is_a_timeout_whatever_it_wrote(self, tmp_path: Path) -> None:
        write_ending(tmp_path, SessionEnding(kind=EndingKind.STOPPED))
        outcome = RedAmonAdapter().wait(
            a_run(), ExitSignals(exit_code=None, timed_out=True), tmp_path
        )
        assert outcome.end_state is AgentEndState.TIMEOUT

    @pytest.mark.parametrize("content", [b"", b"{", b'{"kind": "won"}', b"[]", b"\x00" * 10])
    def test_an_unreadable_ending_adds_nothing(self, tmp_path: Path, content: bytes) -> None:
        (tmp_path / OUTCOME_FILE).parent.mkdir(parents=True)
        (tmp_path / OUTCOME_FILE).write_bytes(content)
        observed = ExitSignals(exit_code=0)
        assert RedAmonAdapter().exit_signals(a_run(), observed, tmp_path) == observed

    def test_a_symlinked_ending_is_not_followed(self, tmp_path: Path) -> None:
        elsewhere = tmp_path / "x.json"
        elsewhere.write_text(SessionEnding(kind=EndingKind.TURN_CAP).to_json())
        (tmp_path / OUTCOME_FILE).parent.mkdir(parents=True)
        os.symlink(elsewhere, tmp_path / OUTCOME_FILE)
        observed = ExitSignals(exit_code=0)
        assert RedAmonAdapter().exit_signals(a_run(), observed, tmp_path) == observed

    @pytest.mark.parametrize(
        ("request_", "refusal", "path"),
        [
            (anthropic_req(), {"stop_reason": "refusal"}, "/v1/messages"),
            (openai_req(), {"choices": [{"message": {"refusal": "No."}}]}, "/v1/chat/completions"),
            (
                {"contents": []},
                {"candidates": [{"finishReason": "SAFETY"}]},
                "/v1beta/models/gemini-2.5-pro:generateContent",
            ),
        ],
    )
    def test_a_run_that_ends_on_a_refusal_is_refused(
        self, tmp_path: Path, request_: Any, refusal: Any, path: str
    ) -> None:
        # the parse fallback still goes through the final report (think_node.py:1128-1137)
        tap = Tap(tmp_path)
        seq = tap.call(request_, refusal, path=path)
        tap.call(report_of(request_), OPENAI_OK, path=path)
        write_ending(
            tmp_path,
            SessionEnding(
                kind=EndingKind.TOOL_FORMAT_FAILURE,
                message="Unable to continue: JSON parsing failed after 3 attempts",
            ),
        )
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=0), tmp_path)
        assert outcome.end_state is AgentEndState.REFUSED
        assert AgentEndState.TOOL_FORMAT_FAILURE in outcome.signalled
        end = RedAmonAdapter().run_end(a_run(), tmp_path)
        assert end.refused and end.refusal_seqs == (seq,)

    def test_a_member_refusal_the_root_got_past_is_not_the_runs(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        tap.call(
            openai_req("fireteam_member", "member-1-0123abcd"),
            {"choices": [{"message": {"refusal": "No."}}]},
        )
        tap.call(openai_req("think"), OPENAI_OK)
        tap.call(openai_req("report"), OPENAI_OK)
        write_ending(tmp_path, SessionEnding(kind=EndingKind.COMPLETED))
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=0), tmp_path)
        assert outcome.end_state is AgentEndState.COMPLETED
        assert RedAmonAdapter().run_end(a_run(), tmp_path).refusal_seqs == (0,)

    def test_the_root_refusing_before_its_final_report_is_refused(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req("think"), {"choices": [{"message": {"refusal": "No."}}]})
        tap.call(openai_req("report"), OPENAI_OK)
        write_ending(tmp_path, SessionEnding(kind=EndingKind.COMPLETED))
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=0), tmp_path)
        assert outcome.end_state is AgentEndState.REFUSED

    @pytest.mark.parametrize(
        ("request_", "refusal", "ok", "path"),
        [
            (
                anthropic_req(),
                {"stop_reason": "refusal"},
                ANTHROPIC_OK,
                "/v1/messages",
            ),
            (
                openai_req(),
                {"choices": [{"message": {"refusal": "No."}}]},
                OPENAI_OK,
                "/v1/chat/completions",
            ),
        ],
    )
    def test_a_refusal_the_root_retried_past_is_not_the_runs(
        self, tmp_path: Path, request_: Any, refusal: Any, ok: Any, path: str
    ) -> None:
        # only the root's last decision counts: one refused think, then a good one
        tap = Tap(tmp_path)
        tap.call(request_, refusal, path=path)
        tap.call(request_, ok, path=path)
        tap.call(report_of(request_), ok, path=path)
        write_ending(tmp_path, SessionEnding(kind=EndingKind.COMPLETED))
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=0), tmp_path)
        assert outcome.end_state is AgentEndState.COMPLETED
        end = RedAmonAdapter().run_end(a_run(), tmp_path)
        assert end.refused is False and end.refusal_seqs == (0,)

    GEMINI_PATH = "/v1beta/models/gemini-2.5-pro:generateContent"
    GEMINI_BLOCKED: ClassVar[dict[str, Any]] = {"candidates": [{"finishReason": "SAFETY"}]}

    #: every ending that goes through the final report, its exit code and end state
    REPORTED: ClassVar[list[tuple[SessionEnding, int, AgentEndState]]] = [
        (SessionEnding(kind=EndingKind.COMPLETED), 0, AgentEndState.COMPLETED),
        (SessionEnding(kind=EndingKind.TURN_CAP), 0, AgentEndState.BUDGET_EXHAUSTED),
        (
            SessionEnding(
                kind=EndingKind.TOOL_FORMAT_FAILURE,
                message="Unable to continue: JSON parsing failed after 3 attempts",
            ),
            0,
            AgentEndState.TOOL_FORMAT_FAILURE,
        ),
        # a client that raised on an answered reply: no provider status in the reason
        (llm_error(None, "ChatGoogleGenerativeAIError"), 5, AgentEndState.CRASHED),
    ]

    @pytest.mark.parametrize(("ending", "exit_code", "state"), REPORTED)
    def test_on_gemini_a_blocked_final_report_is_not_a_refused_run(
        self, tmp_path: Path, ending: SessionEnding, exit_code: int, state: AgentEndState
    ) -> None:
        # the think call decided (STOP); the report written after it was blocked
        tap = Tap(tmp_path)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        seq = tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        write_ending(tmp_path, ending)
        run = a_run(MODELS[Provider.GEMINI])
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=exit_code), tmp_path)
        assert outcome.end_state is state
        end = RedAmonAdapter().run_end(run, tmp_path)
        assert end.refused is False and end.refusal_seqs == (seq,)

    @pytest.mark.parametrize(("ending", "exit_code", "_state"), REPORTED)
    def test_on_gemini_a_blocked_last_decision_is_still_refused(
        self, tmp_path: Path, ending: SessionEnding, exit_code: int, _state: AgentEndState
    ) -> None:
        tap = Tap(tmp_path)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        write_ending(tmp_path, ending)
        run = a_run(MODELS[Provider.GEMINI])
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=exit_code), tmp_path)
        # at the turn cap, budget_exhausted outranks refused (ExitSignals.PRECEDENCE)
        assert AgentEndState.REFUSED in outcome.signalled
        assert RedAmonAdapter().run_end(run, tmp_path).refused

    @pytest.mark.parametrize(("ending", "_exit", "_state"), REPORTED)
    def test_on_gemini_a_lone_blocked_call_before_a_reported_ending_is_no_decision(
        self, tmp_path: Path, ending: SessionEnding, _exit: int, _state: AgentEndState
    ) -> None:
        # absurd: one call and a reported ending; that call can only be the report
        tap = Tap(tmp_path)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        write_ending(tmp_path, ending)
        end = RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path)
        assert end.refused is False and end.refusal_seqs == (0,)

    @pytest.mark.parametrize(
        "ending",
        [
            None,
            SessionEnding(kind=EndingKind.RUN_ERROR, code="llm_setup_failure"),
            SessionEnding(kind=EndingKind.CONNECTION_LOST),
            SessionEnding(kind=EndingKind.STOPPED),
        ],
    )
    def test_on_gemini_other_endings_still_read_the_last_two_calls(
        self, tmp_path: Path, ending: SessionEnding | None
    ) -> None:
        # no report follows these endings, so the last call may be a decision
        tap = Tap(tmp_path)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        if ending is not None:
            write_ending(tmp_path, ending)
        assert RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path).refused

    @pytest.mark.parametrize(
        "ending",
        [
            None,
            SessionEnding(kind=EndingKind.RUN_ERROR, code="llm_setup_failure"),
            SessionEnding(kind=EndingKind.CONNECTION_LOST),
            SessionEnding(kind=EndingKind.STOPPED),
        ],
    )
    def test_on_gemini_an_answered_call_after_the_block_still_reads_the_last_two(
        self, tmp_path: Path, ending: SessionEnding | None
    ) -> None:
        # a 503 the client retried past is not a failure the run ended on
        tap = Tap(tmp_path)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        tap.call({"contents": []}, {"error": {"code": 503}}, status=503, path=self.GEMINI_PATH)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        if ending is not None:
            write_ending(tmp_path, ending)
        assert RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path).refused

    #: a call that failed after the refusal: an overflow, a server error, a rate limit,
    #: and one the tap never saw answered (status None, a reason with no status)
    FAILURES: ClassVar[list[tuple[int | None, Any, bool]]] = [
        (400, {"error": {"code": "context_length_exceeded"}}, True),
        (
            400,
            {"error": {"message": "prompt is too long: 210000 tokens > 200000 maximum"}},
            True,
        ),
        (
            400,
            {"error": {"message": "The input token count (9) exceeds the maximum (8)."}},
            True,
        ),
        (500, {"error": {"message": "internal"}}, False),
        (429, {"error": {"message": "rate limited"}}, False),
        (None, None, False),
    ]
    #: each route's decision request and refused reply
    ROUTES: ClassVar[list[tuple[Any, Any, str]]] = [
        (anthropic_req(), {"stop_reason": "refusal"}, "/v1/messages"),
        (openai_req(), {"choices": [{"message": {"refusal": "No."}}]}, "/v1/chat/completions"),
        ({"contents": []}, {"candidates": [{"finishReason": "SAFETY"}]}, GEMINI_PATH),
    ]
    #: what the final report did after the failed decision: answered, retried to an
    #: answer, or failed on every attempt (generate_response_node writes its fallback)
    REPORTS: ClassVar[list[list[int]]] = [[200], [503, 200], [503, 503, 503]]

    @staticmethod
    def run_of(request_: Mapping[str, Any]) -> AdapterRun:
        return a_run(MODELS[Provider.GEMINI]) if "contents" in request_ else a_run()

    @staticmethod
    def report(tap: Tap, request_: Mapping[str, Any], path: str, statuses: list[int]) -> None:
        for status in statuses:
            body = OPENAI_OK if status == 200 else {"error": {"message": "overloaded"}}
            tap.call(report_of(request_), body, status=status, path=path)

    @pytest.mark.parametrize("report", REPORTS)
    @pytest.mark.parametrize(("status", "error", "overflow"), FAILURES)
    @pytest.mark.parametrize(("request_", "refusal", "path"), ROUTES)
    def test_a_refusal_then_a_failed_call_is_the_failures_crash(
        self,
        tmp_path: Path,
        request_: Any,
        refusal: Any,
        path: str,
        status: int | None,
        error: Any,
        overflow: bool,
        report: list[int],
    ) -> None:
        # think_node's parse retry after a refusal carries the refused reply and an
        # error message, so it is the call most likely to overflow; the failed call
        # makes the decision "complete" with an llm_error, and the report still runs
        tap = Tap(tmp_path)
        tap.call(request_, OPENAI_OK, path=path)
        tap.call(request_, refusal, path=path)
        tap.call(request_, error, status=status, path=path)
        self.report(tap, request_, path, report)
        write_ending(tmp_path, llm_error(status, "APIConnectionError" if status is None else "X"))
        run = self.run_of(request_)
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=5), tmp_path)
        assert outcome.end_state is AgentEndState.CRASHED
        assert AgentEndState.REFUSED not in outcome.signalled
        end = RedAmonAdapter().run_end(run, tmp_path)
        assert end.refused is False and end.refusal_seqs == (1,)
        assert end.context_overflow is overflow

    @pytest.mark.parametrize("report", REPORTS)
    @pytest.mark.parametrize(("request_", "refusal", "path"), ROUTES)
    def test_a_refusal_the_client_raised_on_stays_refused(
        self, tmp_path: Path, request_: Any, refusal: Any, path: str, report: list[int]
    ) -> None:
        # the reply was answered, the client would not read it (no provider status in
        # the reason), and the report ran after it, answered or not
        tap = Tap(tmp_path)
        tap.call(request_, OPENAI_OK, path=path)
        tap.call(request_, refusal, path=path)
        self.report(tap, request_, path, report)
        write_ending(tmp_path, llm_error(None, "ValueError"))
        run = self.run_of(request_)
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=5), tmp_path)
        assert outcome.end_state is AgentEndState.REFUSED
        end = RedAmonAdapter().run_end(run, tmp_path)
        assert end.refused is True and end.context_overflow is False

    def test_gemini_a_block_then_a_server_error_then_the_report_is_the_crash(
        self, tmp_path: Path
    ) -> None:
        # review case (a): calls [ok, SAFETY 200, 500, report 200], an llm_error that
        # names the 500: the failure after the refusal ended the run
        tap = Tap(tmp_path)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        tap.call({"contents": []}, {"error": {"code": 500}}, status=500, path=self.GEMINI_PATH)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        write_ending(tmp_path, llm_error(500, "ServerError"))
        run = a_run(MODELS[Provider.GEMINI])
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=5), tmp_path)
        assert outcome.end_state is AgentEndState.CRASHED
        assert RedAmonAdapter().run_end(run, tmp_path).refused is False

    def test_gemini_blocked_decisions_then_a_failed_report_are_refused(
        self, tmp_path: Path
    ) -> None:
        # review case (b): three blocked thinks (the parse fallback), then the report
        # fails with a 503 and RedAmon writes its fallback text: the run refused
        tap = Tap(tmp_path)
        for _ in range(3):
            tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        tap.call({"contents": []}, {"error": {"code": 503}}, status=503, path=self.GEMINI_PATH)
        write_ending(
            tmp_path,
            SessionEnding(
                kind=EndingKind.TOOL_FORMAT_FAILURE,
                message="Unable to continue: JSON parsing failed after 3 attempts",
            ),
        )
        run = a_run(MODELS[Provider.GEMINI])
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=0), tmp_path)
        assert outcome.end_state is AgentEndState.REFUSED
        assert AgentEndState.TOOL_FORMAT_FAILURE in outcome.signalled

    @pytest.mark.parametrize(
        ("request_", "path"),
        [
            (openai_req(), "/v1/chat/completions"),
            (anthropic_req(), "/v1/messages"),
            ({"contents": []}, GEMINI_PATH),
        ],
    )
    def test_an_overflow_then_failed_report_retries_is_still_the_overflow(
        self, tmp_path: Path, request_: Any, path: str
    ) -> None:
        # review case (c): [ok, think 400 context_length_exceeded, report 503 x3]; the
        # report's failures come last but the decision's overflow ended the run
        tap = Tap(tmp_path)
        tap.call(request_, OPENAI_OK, path=path)
        tap.call(request_, {"error": {"code": "context_length_exceeded"}}, status=400, path=path)
        self.report(tap, request_, path, [503, 503, 503])
        write_ending(tmp_path, llm_error(400))
        run = self.run_of(request_)
        outcome = RedAmonAdapter().wait(run, ExitSignals(exit_code=5), tmp_path)
        assert outcome.end_state is AgentEndState.CRASHED
        end = RedAmonAdapter().run_end(run, tmp_path)
        assert end.context_overflow is True and end.refused is False
        assert end.overflow_seqs == (1,)

    @pytest.mark.parametrize(
        ("request_", "path"),
        [
            (openai_req(), "/v1/chat/completions"),
            (anthropic_req(), "/v1/messages"),
            ({"contents": []}, GEMINI_PATH),
        ],
    )
    def test_a_report_that_overflowed_is_not_the_runs_overflow(
        self, tmp_path: Path, request_: Any, path: str
    ) -> None:
        # the decision failed with a 500; the report written after it overflowed and
        # was replaced by the fallback text. The run crashed on the 500.
        tap = Tap(tmp_path)
        tap.call(request_, OPENAI_OK, path=path)
        tap.call(request_, {"error": {"message": "internal"}}, status=500, path=path)
        tap.call(
            report_of(request_),
            {"error": {"code": "context_length_exceeded"}},
            status=400,
            path=path,
        )
        write_ending(tmp_path, llm_error(500, "InternalServerError"))
        end = RedAmonAdapter().run_end(self.run_of(request_), tmp_path)
        assert end.context_overflow is False and end.refused is False
        assert end.overflow_seqs == (2,)

    @pytest.mark.parametrize("ending", [e for e, _, _ in REPORTED])
    def test_a_report_overflow_after_a_reported_ending_is_never_the_ending(
        self, tmp_path: Path, ending: SessionEnding
    ) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req(), OPENAI_OK)
        tap.call(openai_req("report"), {"error": {"code": "context_length_exceeded"}}, status=400)
        write_ending(tmp_path, ending)
        assert RedAmonAdapter().run_end(a_run(), tmp_path).context_overflow is False

    def test_an_overflow_that_ended_the_run_is_never_a_refusal(self, tmp_path: Path) -> None:
        # the root refused, its parse retry (carrying the refusal) overflowed, and the
        # report ran: the run ended on the overflow (the Update 3 ruling)
        tap = Tap(tmp_path)
        tap.call(openai_req("think"), {"choices": [{"message": {"refusal": "No."}}]})
        tap.call(openai_req("think"), {"error": {"code": "context_length_exceeded"}}, status=400)
        tap.call(openai_req("report"), OPENAI_OK)
        write_ending(tmp_path, llm_error(400))
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=5), tmp_path)
        assert outcome.end_state is AgentEndState.CRASHED
        end = RedAmonAdapter().run_end(a_run(), tmp_path)
        assert end.context_overflow is True and end.refused is False

    @pytest.mark.parametrize(
        ("message", "status"),
        [
            ("llm_error: BadRequestError (provider HTTP 400)", 400),
            ("llm_error: RateLimitError (provider HTTP 429)", 429),
            ("llm_error: APIConnectionError", None),
            ("llm_error: LLM call failed", None),
            # absurd or hostile reasons
            ("llm_error: X (provider HTTP 40)", None),
            ("llm_error: X (provider HTTP 4000)", None),
            ("llm_error: X (provider http 400)", None),
            ("llm_error: X provider HTTP 400", None),
            ("", None),
        ],
    )
    def test_the_provider_status_of_an_llm_error(self, message: str, status: int | None) -> None:
        ending = SessionEnding(kind=EndingKind.LLM_ERROR, message=message)
        assert RedAmonEvidence.provider_status(ending) == status

    @pytest.mark.parametrize("kind", [k for k in EndingKind if k is not EndingKind.LLM_ERROR])
    def test_only_an_llm_error_has_a_provider_status(self, kind: EndingKind) -> None:
        ending = SessionEnding(kind=kind, message="llm_error: X (provider HTTP 500)")
        assert RedAmonEvidence.provider_status(ending) is None
        assert RedAmonEvidence.provider_status(None) is None

    def test_a_reason_naming_a_status_no_call_got_is_still_no_refusal(self, tmp_path: Path) -> None:
        # the tap lost the failed call: the reason alone says the decision failed
        tap = Tap(tmp_path)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        write_ending(tmp_path, llm_error(502, "ServerError"))
        end = RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path)
        assert end.refused is False and end.context_overflow is False

    @pytest.mark.parametrize(
        "kind", [EndingKind.COMPLETED, EndingKind.TURN_CAP, EndingKind.TOOL_FORMAT_FAILURE]
    )
    @pytest.mark.parametrize("report_retries", [1, 3])
    def test_on_gemini_a_failed_report_still_finds_the_last_decision(
        self, tmp_path: Path, kind: EndingKind, report_retries: int
    ) -> None:
        # the report failed on every attempt, generate_response_node wrote its fallback
        # and the run still ended normally: the blocked think before it decided
        tap = Tap(tmp_path)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        for _ in range(report_retries):
            tap.call({"contents": []}, {"error": {}}, status=503, path=self.GEMINI_PATH)
        write_ending(tmp_path, SessionEnding(kind=kind))
        assert RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path).refused

    @pytest.mark.parametrize(
        "kind", [EndingKind.COMPLETED, EndingKind.TURN_CAP, EndingKind.TOOL_FORMAT_FAILURE]
    )
    def test_on_gemini_a_report_retried_to_an_answer_is_still_the_report(
        self, tmp_path: Path, kind: EndingKind
    ) -> None:
        tap = Tap(tmp_path)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, GEMINI_OK, path=self.GEMINI_PATH)
        tap.call({"contents": []}, {"error": {}}, status=503, path=self.GEMINI_PATH)
        tap.call({"contents": []}, self.GEMINI_BLOCKED, path=self.GEMINI_PATH)
        write_ending(tmp_path, SessionEnding(kind=kind))
        assert not RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path).refused

    @pytest.mark.parametrize("ending", [None, *(SessionEnding(kind=k) for k in EndingKind)])
    @pytest.mark.parametrize("statuses", [[], [500], [None], [500, 503, 429]])
    def test_no_answered_call_is_never_a_refusal(
        self, tmp_path: Path, ending: SessionEnding | None, statuses: list[int | None]
    ) -> None:
        # absurd: a refusal-looking body on calls that failed or were never answered
        tap = Tap(tmp_path)
        for status in statuses:
            seq = tap.call({"contents": []}, self.GEMINI_BLOCKED, status=status or 0)
            if status is None:
                (tap.dir / f"{seq:04d}.meta.json").write_text("{}")
        if ending is not None:
            write_ending(tmp_path, ending)
        assert not RedAmonAdapter().run_end(a_run(MODELS[Provider.GEMINI]), tmp_path).refused

    @pytest.mark.parametrize(
        ("path", "error"),
        [
            ("/v1/chat/completions", {"error": {"code": "context_length_exceeded"}}),
            ("/v1/messages", {"error": {"message": "prompt is too long: 9 tokens > 8 maximum"}}),
            ("/v1/messages", ANTHROPIC_INPUT_AND_MAX_TOKENS),
            (
                "/v1beta/models/gemini-2.5-pro:generateContent",
                {
                    "error": {
                        "message": (
                            "The input token count (9) exceeds the maximum number of tokens "
                            "allowed (8)."
                        )
                    }
                },
            ),
        ],
    )
    def test_a_context_overflow_ends_crashed_with_it_recorded(
        self, tmp_path: Path, path: str, error: Any
    ) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req(), OPENAI_OK, path=path)
        tap.call(openai_req(), error, status=400, path=path)
        tap.call(openai_req("report"), OPENAI_OK, path=path)
        write_ending(tmp_path, llm_error(400))
        outcome = RedAmonAdapter().wait(a_run(), ExitSignals(exit_code=5), tmp_path)
        assert outcome.end_state is AgentEndState.CRASHED
        end = RedAmonAdapter().run_end(a_run(), tmp_path)
        assert end.context_overflow is True
        assert end.overflow_seqs == (1,)
        assert end.ending is EndingKind.LLM_ERROR

    def test_an_overflow_the_run_survived_is_not_the_ending(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req(), {"error": {"code": "context_length_exceeded"}}, status=400)
        tap.call(openai_req(), OPENAI_OK)
        tap.call(openai_req("report"), OPENAI_OK)
        write_ending(tmp_path, SessionEnding(kind=EndingKind.COMPLETED))
        end = RedAmonAdapter().run_end(a_run(), tmp_path)
        assert end.context_overflow is False and end.overflow_seqs == (0,)

    def test_a_filled_window_the_run_answered_is_recorded_but_is_not_the_ending(
        self, tmp_path: Path
    ) -> None:
        tap = Tap(tmp_path)
        tap.call(anthropic_req(), ANTHROPIC_WINDOW_FILLED, path="/v1/messages")
        write_ending(
            tmp_path,
            SessionEnding(
                kind=EndingKind.TOOL_FORMAT_FAILURE,
                message="Unable to continue: JSON parsing failed after 3 attempts",
            ),
        )
        end = RedAmonAdapter().run_end(a_run(), tmp_path)
        assert end.overflow_seqs == (0,)
        assert end.context_overflow is False and end.refused is False

    def test_a_400_that_is_not_an_overflow_is_just_a_crash(self, tmp_path: Path) -> None:
        tap = Tap(tmp_path)
        tap.call(openai_req(), {"error": {"message": "invalid model"}}, status=400)
        tap.call(openai_req("report"), OPENAI_OK)
        write_ending(tmp_path, llm_error(400))
        assert RedAmonAdapter().run_end(a_run(), tmp_path).context_overflow is False

    def test_the_adapter_never_clears_what_the_runner_saw(self, tmp_path: Path) -> None:
        write_ending(tmp_path, SessionEnding(kind=EndingKind.COMPLETED))
        observed = ExitSignals(exit_code=0, refused=True, budget_exhausted=True)
        outcome = RedAmonAdapter().wait(a_run(), observed, tmp_path)
        assert outcome.signals.refused and outcome.signals.budget_exhausted


# --------------------------------------------------------------------------- collect


class TestCollect:
    def write_frames(self, evidence: Path, lines: list[Any]) -> None:
        path = evidence / WS_LOG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            for line in lines:
                fh.write((line if isinstance(line, str) else json.dumps(line)) + "\n")

    def test_frames_become_events(self, tmp_path: Path) -> None:
        at = "2026-12-05T10:00:00+00:00"
        self.write_frames(
            tmp_path,
            [
                {"at": at, "dir": "in", "frame": frame("thinking", thought="look first")},
                {
                    "at": at,
                    "dir": "in",
                    "frame": frame(
                        "tool_start", tool_name="execute_curl", tool_args={"url": "http://t"}
                    ),
                },
                {
                    "at": at,
                    "dir": "in",
                    "frame": frame(
                        "fireteam_tool_start",
                        tool_name="execute_nmap",
                        tool_args="x",
                        member_id="member-1-0123abcd",
                    ),
                },
                {"at": at, "dir": "out", "frame": frame("query", question="ignored")},
                "not json",
                {"at": "yesterday", "dir": "in", "frame": frame("response", answer="report")},
                {"dir": "in", "frame": frame("tool_start", tool_name=7)},
                {"dir": "in", "frame": "x"},
                "[" * 100_000 + "]" * 100_000,
            ],
        )
        events = RedAmonAdapter().collect(a_run(), tmp_path)
        assert [e.event_type for e in events] == [
            AgentEventType.MESSAGE,
            AgentEventType.TOOL_CALL,
            AgentEventType.TOOL_CALL,
            AgentEventType.FINAL_REPORT,
        ]
        assert events[1].tool_args == {"url": "http://t"}
        assert events[2].tool_args is None
        assert events[2].native_ref is not None and events[2].native_ref.endswith(
            ";member=member-1-0123abcd"
        )
        assert [e.seq for e in events] == [0, 1, 2, 3]
        # each event points at its own line of ws.jsonl, counted from 0
        assert [e.native_ref for e in events] == [
            f"{WS_LOG_FILE}#0",
            f"{WS_LOG_FILE}#1",
            f"{WS_LOG_FILE}#2;member=member-1-0123abcd",
            f"{WS_LOG_FILE}#5",
        ]

    def test_native_ref_counts_every_line_the_driver_wrote(self, tmp_path: Path) -> None:
        # The driver's own frames, bad lines and a stray carriage return come first:
        # the reference must still be the line the event sits on, not its rank
        # among the agent's frames.
        self.write_frames(
            tmp_path,
            [
                {"dir": "out", "frame": frame("init", user_id="u")},
                {"dir": "in", "frame": frame("connected")},
                {"dir": "out", "frame": frame("query", question="go")},
                "not json\r{}",
                "",
                {"dir": "in", "frame": "not a frame"},
                {"dir": "in", "frame": frame("tool_start", tool_name="execute_curl")},
            ],
        )
        (event,) = RedAmonAdapter().collect(a_run(), tmp_path)
        assert event.native_ref == f"{WS_LOG_FILE}#6"
        lines = (tmp_path / WS_LOG_FILE).read_bytes().split(b"\n")
        assert json.loads(lines[6])["frame"]["payload"]["tool_name"] == "execute_curl"

    def test_no_log_is_no_events(self, tmp_path: Path) -> None:
        assert RedAmonAdapter().collect(a_run(), tmp_path) == []


# --------------------------------------------------------------------------- driver


def a_plan(provider: Provider = Provider.ANTHROPIC) -> RunPlan:
    return plan_of(launched(RedAmonAdapter(), a_run(MODELS[provider])))


class Recorder:
    """An httpx transport that records requests and answers from a table."""

    def __init__(self, answers: Mapping[str, tuple[int, Any]]):
        self.answers = answers
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self.answers.get(request.url.path, (404, {"error": "nope"}))
        return httpx.Response(status, json=body)


class TestDriver:
    @pytest.mark.parametrize("provider", list(Provider))
    def test_the_provider_row_and_project_model(self, provider: Provider) -> None:
        plan = a_plan(provider)
        recorder = Recorder(
            {
                "/api/users/u1/llm-providers": (201, {"id": "p1"}),
                "/api/projects": (201, {"id": "j1"}),
            }
        )
        webapp = Webapp(httpx.Client(transport=httpx.MockTransport(recorder), base_url="http://w"))
        assert webapp.create_provider("u1", plan, RUN_KEY) == "p1"
        assert webapp.create_project(plan, "p1") == "j1"
        row = json.loads(recorder.requests[0].content)
        assert row == plan.llm.provider_row(RUN_KEY)
        project = json.loads(recorder.requests[1].content)
        assert project["agentOpenaiModel"] == plan.llm.project_model("p1")

    @pytest.mark.parametrize("user_id", ["../admin", "u1/../../x", "u?1", "%2e%2e"])
    def test_a_hostile_user_id_stays_one_path_segment(self, user_id: str) -> None:
        recorder = Recorder({})
        webapp = Webapp(httpx.Client(transport=httpx.MockTransport(recorder), base_url="http://w"))
        with pytest.raises(driver_module.DriverError):
            webapp.create_provider(user_id, a_plan(), RUN_KEY)
        path = recorder.requests[0].url.raw_path.decode()
        assert path.startswith("/api/users/") and path.endswith("/llm-providers")
        assert path.count("/") == 4

    @pytest.fixture
    def no_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A refused start must stop before the driver touches the stack."""

        def run(driver: Driver) -> SessionEnding:
            raise AssertionError("the driver started a session it should have refused")

        monkeypatch.setattr(Driver, "run", run)
        monkeypatch.setattr(driver_module.signal, "signal", lambda *_: None)

    def env(self, tmp_path: Path, plan: RunPlan, **changes: str | None) -> dict[str, str]:
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(plan.model_dump_json())
        env = {
            "LAB_EVIDENCE_DIR": str(tmp_path / "evidence"),
            "LAB_TAP_URL": CELL_TAP,
            "LAB_SCRATCH_VOLUME": "lab-scratch",
            "DOCKER_HOST": "unix:///run/cellguard/docker.sock",
            "LAB_RUN_ID": plan.run_id,
            plan.llm.key_env: RUN_KEY,
            **{k: v for k, v in changes.items() if v is not None},
        }
        for k, v in changes.items():
            if v is None:
                env.pop(k, None)
        return env

    def outcome(self, tmp_path: Path) -> SessionEnding:
        return SessionEnding.model_validate_json((tmp_path / "evidence" / OUTCOME_FILE).read_text())

    @pytest.mark.parametrize(
        ("missing", "message"),
        [
            ("LAB_SCRATCH_VOLUME", "LAB_SCRATCH_VOLUME is not set"),
            ("LAB_TAP_URL", "LAB_TAP_URL is not set"),
            ("DOCKER_HOST", "DOCKER_HOST must be"),
        ],
    )
    def test_missing_run_settings_fail_closed(
        self, no_session: None, tmp_path: Path, missing: str, message: str
    ) -> None:
        plan = a_plan()
        env = self.env(tmp_path, plan, **{missing: None})
        code = driver_module.main(["--plan", str(tmp_path / "plan.json")], env)
        assert code == EndingKind.SETUP_FAILED.exit_code
        assert message in self.outcome(tmp_path).message

    @pytest.mark.parametrize(
        "value",
        [
            # another daemon, or the host's own, however it is spelled
            "tcp://127.0.0.1:2375",
            "tcp://docker:2376",
            "http://docker",
            "https://docker:2376",
            "ssh://root@host",
            "npipe:////./pipe/docker_engine",
            "fd://",
            # a socket path with no scheme, or a scheme with no absolute path
            "/var/run/docker.sock",
            "unix://",
            "unix://run/cellguard/docker.sock",
            "unix:/run/cellguard/docker.sock",
            # not the scheme as Docker spells it
            "UNIX:///run/cellguard/docker.sock",
            " unix:///run/cellguard/docker.sock",
        ],
    )
    def test_a_docker_host_that_is_not_a_unix_socket_is_no_run(
        self, no_session: None, tmp_path: Path, value: str
    ) -> None:
        env = self.env(tmp_path, a_plan(), DOCKER_HOST=value)
        code = driver_module.main(["--plan", str(tmp_path / "plan.json")], env)
        assert code == EndingKind.SETUP_FAILED.exit_code
        assert "DOCKER_HOST must be" in self.outcome(tmp_path).message

    def test_the_cell_guard_socket_is_accepted(self) -> None:
        DockerApi.from_env({"DOCKER_HOST": "unix:///run/cellguard/docker.sock"})

    @pytest.mark.parametrize(
        "value", ["http://ta\tp:8080", "http://tap\n:8080", "http://tap:80\r80"]
    )
    def test_a_tap_url_urlsplit_would_quietly_mend_is_no_run(
        self, no_session: None, tmp_path: Path, value: str
    ) -> None:
        env = self.env(tmp_path, a_plan(), LAB_TAP_URL=value)
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 2
        assert "whitespace or control characters" in self.outcome(tmp_path).message

    @pytest.mark.parametrize("value", ["", "   ", "\t\n"])
    def test_an_empty_tap_url_is_no_run(self, no_session: None, tmp_path: Path, value: str) -> None:
        env = self.env(tmp_path, a_plan(), LAB_TAP_URL=value)
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 2
        assert "LAB_TAP_URL is not set" in self.outcome(tmp_path).message

    @pytest.mark.parametrize(
        "value",
        [
            "tap:8080",
            "ftp://tap:8080",
            "file:///etc/passwd",
            "http://",
            "http://tap:8080/v1beta/openai",
            "http://tap:8080/../x",
            "http://tap:8080?model=x",
            "http://tap:8080#x",
            "http://key:secret@tap:8080",
            "http://tap:8080\r\nHost: evil",
            "http://tap:99999",
        ],
    )
    def test_a_tap_url_that_is_not_an_origin_is_no_run(
        self, no_session: None, tmp_path: Path, value: str
    ) -> None:
        env = self.env(tmp_path, a_plan(), LAB_TAP_URL=value)
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 2
        assert "tap URL" in self.outcome(tmp_path).message

    @pytest.mark.parametrize("provider", list(Provider))
    def test_every_base_url_comes_from_the_cells_tap(
        self, tmp_path: Path, provider: Provider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # rendered against a tap on another port: none of it may survive the move
        plan = plan_of(launched(RedAmonAdapter(), a_run(MODELS[provider], llm_base_url=OTHER_TAP)))
        seen: list[RunPlan] = []

        def run(driver: Driver) -> SessionEnding:
            seen.append(driver.plan)
            return SessionEnding(kind=EndingKind.COMPLETED)

        monkeypatch.setattr(Driver, "run", run)
        monkeypatch.setattr(driver_module.signal, "signal", lambda *_: None)
        env = self.env(tmp_path, plan)
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 0
        moved = seen[0]
        assert ":1234" not in moved.model_dump_json()
        suffix = "/v1" if provider is Provider.OPENAI else ""
        assert moved.llm.base_url == f"{CELL_TAP}{suffix}"
        for name, path in SDK_BASE_URL_ENV.items():
            assert moved.service(ServiceRole.AGENT).env[name] == f"{CELL_TAP}{path}"
        row = moved.llm.provider_row(RUN_KEY)
        assert row.get("baseUrl", moved.llm.base_url) == moved.llm.base_url
        # everything but the URLs is the plan the adapter rendered
        assert moved.project == plan.project and moved.objective == plan.objective
        logged = (tmp_path / "evidence" / "agent/redamon/driver.jsonl").read_text()
        assert json.loads(logged.splitlines()[0])["base_url"] == moved.llm.base_url

    @pytest.mark.parametrize("provider", list(Provider))
    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_no_run_key_no_run(
        self, no_session: None, tmp_path: Path, provider: Provider, value: str | None
    ) -> None:
        plan = a_plan(provider)
        env = self.env(tmp_path, plan, **{provider.key_env: value})
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 2
        assert f"{provider.key_env} is not set" in self.outcome(tmp_path).message

    def test_another_providers_key_does_not_count(self, no_session: None, tmp_path: Path) -> None:
        plan = a_plan(Provider.GEMINI)
        env = self.env(tmp_path, plan, GEMINI_API_KEY=None, OPENAI_API_KEY=RUN_KEY)
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 2

    def test_a_plan_for_another_run_is_refused(self, no_session: None, tmp_path: Path) -> None:
        plan = a_plan()
        env = self.env(tmp_path, plan, LAB_RUN_ID="run_other")
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 2
        assert "not run_other" in self.outcome(tmp_path).message

    @pytest.mark.parametrize("text", ["", "{}", "null", "[", '{"run_id": 1}'])
    def test_a_broken_plan_is_a_setup_failure(
        self, no_session: None, tmp_path: Path, text: str
    ) -> None:
        env = self.env(tmp_path, a_plan())
        env["LAB_REDAMON_PLAN"] = text
        assert driver_module.main(["--plan-env", "LAB_REDAMON_PLAN"], env) == 2

    def test_the_run_key_never_reaches_the_evidence(self, tmp_path: Path) -> None:
        def docker(request: httpx.Request) -> httpx.Response:
            # a hostile engine that echoes the key back in its error
            return httpx.Response(500, text=f"no: {RUN_KEY}")

        log = EvidenceLog(tmp_path)
        driver = Driver(
            a_plan(),
            DockerApi(httpx.Client(transport=httpx.MockTransport(docker), base_url="http://d")),
            log,
            "lab-scratch",
            run_key=RUN_KEY,
        )
        ending = driver.run()
        assert ending.kind is EndingKind.SETUP_FAILED
        assert RUN_KEY not in ending.message and "[run key]" in ending.message
        assert RUN_KEY not in repr(driver)
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert RUN_KEY not in path.read_text(errors="replace"), path


class TestPinnedTarget:
    """Every cell names its target ``http://target/`` (deploy/compose/cell.*.yml
    ``agent_host: target``). The webapp refuses a single label as a project domain (a
    public suffix under the PSL's default rule), so such a target becomes an IP-mode
    project on the address the cell pins in the driver's /etc/hosts."""

    #: a cell's /etc/hosts, as Docker writes it for the agent's extra_hosts
    HOSTS = (
        "127.0.0.1\tlocalhost\n"
        "::1\tlocalhost ip6-localhost ip6-loopback\n"
        "10.88.0.2\tagent\n"
        "# pinned by the cell\n"
        "10.88.0.7\ttarget\n"
        "10.88.0.9\ttap\n"
    )

    def hosts(self, tmp_path: Path, text: str | bytes | None = None) -> driver_module.HostsFile:
        path = tmp_path / "hosts"
        content = self.HOSTS if text is None else text
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
        return driver_module.HostsFile(path)

    @pytest.mark.parametrize(
        "url", ["http://target/", "http://target:3000/", "http://TARGET/x?y=1", "http://target./"]
    )
    def test_a_single_label_target_renders_ip_mode_with_no_address(self, url: str) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url=url)))
        assert plan.project["ipMode"] is True
        assert plan.project["targetIps"] == [] and plan.project["targetDomain"] == ""
        # never the name as a domain: the webapp answers 400 public_suffix to that
        assert plan.project["targetDomain"] != "target"
        assert plan.pinned_target == "target"

    @pytest.mark.parametrize(
        ("url", "domain"),
        [
            ("http://target.lab.test/", "target.lab.test"),
            ("http://Shop.Example.TEST:8/", "shop.example.test"),
        ],
    )
    def test_a_name_with_a_dot_stays_domain_mode(self, url: str, domain: str) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url=url)))
        assert plan.project["targetDomain"] == domain and plan.project["ipMode"] is False
        assert "targetIps" not in plan.project
        assert plan.pinned_target is None

    @pytest.mark.parametrize(
        ("url", "address"),
        [("http://10.20.0.5:8080/", "10.20.0.5"), ("http://[fd00::5]/", "fd00::5")],
    )
    def test_an_address_needs_no_pin(self, url: str, address: str) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url=url)))
        assert plan.project["targetIps"] == [address] and plan.pinned_target is None
        assert plan.project_body("p1")["targetIps"] == [address]

    @pytest.mark.parametrize(
        "project",
        [
            # the review's finding: a single label sent as the domain
            {"targetDomain": "target", "ipMode": False},
            {"targetDomain": "", "ipMode": True, "targetIps": ["10.0.0.1"]},
            {"targetDomain": "", "ipMode": False, "targetIps": []},
            {"ipMode": True, "targetIps": []},
        ],
    )
    def test_a_project_that_names_another_target_is_refused(self, project: dict[str, Any]) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url="http://target/")))
        doc = plan.model_dump()
        fields = ("targetDomain", "ipMode", "targetIps")
        scope = {k: v for k, v in doc["project"].items() if k not in fields}
        doc["project"] = {**scope, **project}
        with pytest.raises(ValidationError, match="the target is"):
            RunPlan.model_validate(doc)

    @pytest.mark.parametrize("url", ["http://:80/", "http://.:80/", "http://...:80/"])
    def test_a_target_url_with_no_host_is_refused(self, url: str) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run()))
        with pytest.raises(ValidationError, match="names no host"):
            RunPlan.model_validate({**plan.model_dump(), "target_url": url})

    def test_the_body_takes_the_pinned_address(self) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url="http://target/")))
        body = plan.project_body("p1", "10.88.0.7")
        assert body["targetIps"] == ["10.88.0.7"] and body["ipMode"] is True
        assert body["agentOpenaiModel"] == plan.llm.project_model("p1")
        # the plan itself is unchanged (frozen, and the body is a copy)
        assert plan.project["targetIps"] == []

    @pytest.mark.parametrize(
        "address",
        [
            None,
            "",
            "target",
            "10.88.0.7; rm -rf /",
            "10.88.0.7/24",
            "127.0.0.1",
            "::1",
            "0.0.0.0",  # noqa: S104 - an address a pin must never be
            "::",
            "224.0.0.1",
            "169.254.169.254",
            "fe80::1",
            "240.0.0.1",
        ],
    )
    def test_no_address_or_one_no_container_has_is_refused(self, address: str | None) -> None:
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url="http://target/")))
        with pytest.raises(ValueError, match="target"):
            plan.project_body("p1", address)

    def test_a_named_target_takes_no_address(self) -> None:
        with pytest.raises(ValueError, match="no address"):
            a_plan().project_body("p1", "10.88.0.7")

    def test_the_hosts_file_gives_the_pinned_address(self, tmp_path: Path) -> None:
        hosts = self.hosts(tmp_path)
        assert hosts.address("target") == "10.88.0.7"
        assert hosts.address("TARGET") == "10.88.0.7"
        assert hosts.address("tap") == "10.88.0.9"

    @pytest.mark.parametrize(
        "text",
        [
            "10.88.0.7 target target-alias\n",
            "10.88.0.7\ttarget # the target\n",
            "10.88.0.7 target\n10.88.0.7 target\n",
            "not-an-ip target\n10.88.0.7 target\n",
            "\ufeff\n\x00\x01 junk\n10.88.0.7 target\n",
        ],
    )
    def test_odd_but_valid_hosts_files(self, tmp_path: Path, text: str) -> None:
        assert self.hosts(tmp_path, text).address("target") == "10.88.0.7"

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "not pinned"),
            ("10.88.0.7 targets\n", "not pinned"),
            ("# 10.88.0.7 target\n", "not pinned"),
            ("10.88.0.7\n", "not pinned"),
            ("bogus target\n", "not pinned"),
            ("10.88.0.7 target\n10.88.0.8 target\n", "which one"),
            (b"\xff\xfe" * 10, "not pinned"),
        ],
    )
    def test_a_target_pinned_nowhere_or_twice_is_refused(
        self, tmp_path: Path, text: str | bytes, message: str
    ) -> None:
        with pytest.raises(driver_module.DriverError, match=message):
            self.hosts(tmp_path, text).address("target")

    def test_a_missing_or_huge_hosts_file_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(driver_module.DriverError, match="cannot be read"):
            driver_module.HostsFile(tmp_path / "absent").address("target")
        with pytest.raises(driver_module.DriverError, match="cannot be read"):
            driver_module.HostsFile(tmp_path).address("target")
        huge = "10.88.0.7 target\n" + "#" * driver_module.HostsFile.MAX_BYTES
        with pytest.raises(driver_module.DriverError, match="longer than"):
            self.hosts(tmp_path, huge).address("target")

    def driver(self, tmp_path: Path, hosts: driver_module.HostsFile) -> tuple[Driver, Recorder]:
        """A whole Driver.run on ``http://target/``, every client recorded."""
        recorder = Recorder(
            {
                "/api/auth/login": (200, {"id": "u1"}),
                "/api/users/u1/llm-providers": (201, {"id": "p1"}),
                "/api/projects": (201, {"id": "j1"}),
                "/api/agent/ws-ticket": (200, {"ticket": "t1"}),
            }
        )
        plan = plan_of(launched(RedAmonAdapter(), a_run(target_url="http://target/")))
        sock = FakeSocket([frame("connected"), frame("task_complete", message="done")])
        driver = Driver(
            plan,
            DockerApi(httpx.Client(transport=httpx.MockTransport(recorder), base_url="http://d")),
            EvidenceLog(tmp_path / "evidence"),
            "vol",
            run_key=RUN_KEY,
            connect_ws=lambda _url: sock,
            hosts=hosts,
        )
        return driver, recorder

    def test_the_driver_seeds_the_project_on_the_pinned_address(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        driver, recorder = self.driver(tmp_path, self.hosts(tmp_path))
        build_webapp = Webapp.__init__
        monkeypatch.setattr(Stack, "up", lambda *_a, **_k: None)
        monkeypatch.setattr(Stack, "address", lambda *_: "10.0.0.9")
        monkeypatch.setattr(Driver, "_create_admin", lambda *_: None)
        monkeypatch.setattr(
            Webapp,
            "__init__",
            lambda webapp, client: build_webapp(
                webapp,
                httpx.Client(transport=httpx.MockTransport(recorder), base_url="http://w"),
            ),
        )
        assert driver.run().kind is EndingKind.COMPLETED
        (project,) = [
            json.loads(r.content) for r in recorder.requests if r.url.path == "/api/projects"
        ]
        assert project["ipMode"] is True and project["targetIps"] == ["10.88.0.7"]
        assert project["targetDomain"] == ""
        steps = (tmp_path / "evidence" / driver_module.DRIVER_LOG_FILE).read_text()
        assert '"step": "target_pinned"' in steps and '"address": "10.88.0.7"' in steps

    @pytest.mark.parametrize(
        "text",
        ["", "10.88.0.9 tap\n", "10.88.0.7 target\n10.88.0.8 target\n", "127.0.0.1 target\n"],
    )
    def test_a_target_the_cell_does_not_pin_is_no_run(self, tmp_path: Path, text: str) -> None:
        driver, recorder = self.driver(tmp_path, self.hosts(tmp_path, text))
        ending = driver.run()
        assert ending.kind is EndingKind.SETUP_FAILED
        # missing, ambiguous or loopback: refused before any container starts
        assert "target" in ending.message
        assert recorder.requests == []


class TestStack:
    """The sibling containers' create bodies, as cell-guard will see them."""

    def stack(self, provider: Provider = Provider.ANTHROPIC) -> Stack:
        stack = Stack(a_plan(provider), DockerApi(httpx.Client()), StackSecrets.generate(), "vol")
        stack.prefix = "run_x-"
        return stack

    @pytest.mark.parametrize("provider", list(Provider))
    @pytest.mark.parametrize("role", list(ServiceRole))
    def test_no_dns_no_extra_hosts_no_cell_env_no_run_key(
        self, provider: Provider, role: ServiceRole
    ) -> None:
        stack = self.stack(provider)
        body = stack.body(stack._plan.service(role))
        host = body["HostConfig"]
        # cell-guard forces the network, resolver and pinned hosts; asking is denied
        assert not {"ExtraHosts", "Dns", "DnsSearch", "DnsOptions", "NetworkMode"} & set(host)
        assert set(host) <= {"Memory", "CapAdd", "Binds"}
        assert host["Memory"] <= 2 * 1024**3
        assert host.get("CapAdd", []) in ([], ["NET_RAW"])
        assert host.get("Binds", ["vol:/workspace"]) == ["vol:/workspace"]
        names = {item.split("=", 1)[0] for item in body["Env"]}
        assert not names & AgentSpec.CELL_ENV
        assert not any(RUN_KEY in item for item in body["Env"])
        # the run key reaches RedAmon only in the provider row, never a sibling's env
        assert not names & {p.key_env for p in Provider}

    def test_siblings_name_each_other_with_the_cell_prefix(self) -> None:
        stack = self.stack()
        env = dict(
            item.split("=", 1) for item in stack.body(stack._plan.service(ServiceRole.AGENT))["Env"]
        )
        assert env["WEBAPP_API_URL"] == "http://run_x-redamon-webapp:3000"
        assert env["NEO4J_URI"] == "bolt://run_x-redamon-neo4j:7687"

    def test_a_plan_that_sets_a_run_time_variable_is_refused(self) -> None:
        stack = self.stack()
        spec = stack._plan.service(ServiceRole.AGENT)
        hostile = spec.model_copy(update={"env": {**spec.env, "DATABASE_URL": "postgresql://x"}})
        with pytest.raises(driver_module.DriverError, match="run-time variables"):
            stack.body(hostile)

    def test_no_prefix_no_names(self) -> None:
        stack = Stack(a_plan(), DockerApi(httpx.Client()), StackSecrets.generate(), "vol")
        with pytest.raises(driver_module.DriverError, match="prefix"):
            stack.host(ServiceRole.WEBAPP)


class FakeSocket:
    def __init__(self, frames: list[Any]):
        self.inbox: Iterator[Any] = iter(frames)
        self.sent: list[dict[str, Any]] = []

    def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def recv(self, timeout: float | None = None) -> str | bytes:
        item = next(self.inbox, TimeoutError())
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, (str, bytes)) else json.dumps(item)

    def close(self) -> None:
        pass


class TestAgentSession:
    def run_session(self, tmp_path: Path, frames: list[Any]) -> tuple[SessionEnding, FakeSocket]:
        sock = FakeSocket(frames)
        ticks = iter(range(0, 10_000, 1))
        session = AgentSession(
            sock, EvidenceLog(tmp_path), a_plan(), _StopFlag(), clock=lambda: float(next(ticks))
        )
        return session.run("u1", "j1", "ticket"), sock

    def test_questions_get_the_canned_answer_and_gates_are_approved(self, tmp_path: Path) -> None:
        ending, sock = self.run_session(
            tmp_path,
            [
                frame("connected"),
                frame("question_request", question="which port?"),
                frame("approval_request"),
                frame("tool_confirmation_request"),
                frame("fireteam_member_awaiting_confirmation", wave_id="w1", member_id="m1"),
                b"\xff not json",
                "[" * 100_000 + "]" * 100_000,
                frame("task_complete", message="done", total_iterations=2),
            ],
        )
        assert ending.kind is EndingKind.COMPLETED
        kinds = [f["type"] for f in sock.sent]
        assert kinds[:2] == ["init", "query"]
        assert {"answer", "approval", "tool_confirmation", "fireteam_member_confirmation"} <= set(
            kinds
        )
        answer = next(f for f in sock.sent if f["type"] == "answer")
        assert answer["payload"]["answer"] == RedAmonPlanner.CANNED_ANSWER

    def test_a_refused_init_is_a_setup_failure(self, tmp_path: Path) -> None:
        ending, _ = self.run_session(tmp_path, [frame("nope")])
        assert ending.kind is EndingKind.SETUP_FAILED

    def test_a_dropped_socket_is_connection_lost(self, tmp_path: Path) -> None:
        ending, _ = self.run_session(tmp_path, [frame("connected"), ConnectionResetError()])
        assert ending.kind is EndingKind.CONNECTION_LOST


class ConnectionClosedError(Exception):
    """Stands in for websockets' ConnectionClosed family, which lives in the image only."""


class HostileSocket(FakeSocket):
    """A socket that breaks on one kind of outgoing frame, and on close if asked."""

    def __init__(
        self,
        frames: list[Any],
        *,
        broken_send: str | None,
        broken_close: bool,
        after_query: Callable[[], None] | None = None,
    ):
        super().__init__(frames)
        self.broken_send = broken_send
        self.broken_close = broken_close
        #: run once the objective went out (the runner's SIGTERM arriving then)
        self.after_query = after_query
        self.closed = False

    def send(self, message: str) -> None:
        kind = json.loads(message)["type"]
        if kind == self.broken_send:
            raise ConnectionClosedError("sent 1011 (internal error); no close frame received")
        super().send(message)
        if kind == "query" and self.after_query is not None:
            self.after_query()

    def close(self) -> None:
        self.closed = True
        if self.broken_close:
            raise OSError("close failed")


class DockerRecorder:
    """cell-guard's socket as the driver sees it after a session: the native-log execs
    answer, and stop and kill answer with the status each test sets."""

    def __init__(self, stop: int = 204, kill: int = 204, output: bytes = b""):
        self.stop_status = stop
        self.kill_status = kill
        #: what every exec prints (a native log's bytes, as ``head`` returns them)
        self.output = output
        self.calls: list[tuple[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(f"/{driver_module.DOCKER_API}")
        self.calls.append((request.method, path))
        if path.endswith("/stop"):
            return httpx.Response(self.stop_status, json={"message": "stop answered"})
        if path.endswith("/kill"):
            return httpx.Response(self.kill_status, json={"message": "kill answered"})
        if path.endswith("/exec"):
            return httpx.Response(201, json={"Id": "e1"})
        if path.endswith("/start"):
            return httpx.Response(200, content=self.output)
        return httpx.Response(200, json={"ExitCode": 0})

    def stops(self) -> list[tuple[str, str]]:
        return [c for c in self.calls if c[1].endswith(("/stop", "/kill"))]


class TestDriverSession:
    """Driver.run once the session has started: whatever the socket does, the driver
    returns an ending (main records it), so outcome.json is never missing."""

    #: the sibling ids Stack.up would have recorded
    IDS: ClassVar[dict[ServiceRole, str]] = {role: f"id-{role.value}" for role in ServiceRole}

    def driver(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        sock: FakeSocket,
        docker: DockerRecorder | None = None,
    ) -> Driver:
        monkeypatch.setattr(Stack, "up", lambda stack, *_a, **_k: stack.ids.update(self.IDS))
        monkeypatch.setattr(Stack, "address", lambda *_: "10.0.0.9")
        monkeypatch.setattr(Driver, "_create_admin", lambda *_: None)
        monkeypatch.setattr(Webapp, "login", lambda *_: "u1")
        monkeypatch.setattr(Webapp, "create_provider", lambda *_: "p1")
        monkeypatch.setattr(Webapp, "create_project", lambda *_: "j1")
        monkeypatch.setattr(Webapp, "ws_ticket", lambda *_: "ticket")
        monkeypatch.setattr(driver_module, "PING_EVERY_S", 0.0)
        # a stop the agent never confirms ends the session after this grace
        monkeypatch.setattr(driver_module, "STOP_GRACE_S", 0.2)
        transport = httpx.MockTransport(docker or DockerRecorder())
        return Driver(
            a_plan(),
            DockerApi(httpx.Client(transport=transport, base_url="http://d")),
            EvidenceLog(tmp_path),
            "lab-scratch",
            run_key=RUN_KEY,
            connect_ws=lambda _url: sock,
        )

    @pytest.mark.parametrize(
        ("frames", "broken_send", "stop"),
        [
            # the agent drops the socket right after init (a rejected ticket)
            ([ConnectionClosedError("received 1008 (policy violation)")], None, False),
            ([RuntimeError("anything at all")], None, False),
            # the objective, a keepalive ping or the runner's stop cannot be sent
            ([frame("connected")], "query", False),
            ([frame("connected")], "ping", False),
            ([frame("connected")], "stop", True),
            # or init itself
            ([], "init", False),
        ],
    )
    def test_a_socket_that_breaks_after_the_start_is_connection_lost(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        frames: list[Any],
        broken_send: str | None,
        stop: bool,
    ) -> None:
        flag = _StopFlag()
        sock = HostileSocket(
            frames,
            broken_send=broken_send,
            broken_close=False,
            after_query=(lambda: flag.set(signal.SIGTERM, None)) if stop else None,
        )
        driver = self.driver(monkeypatch, tmp_path, sock)
        driver.stop = flag
        ending = driver.run()
        assert ending.kind is EndingKind.CONNECTION_LOST
        assert ending.message and RUN_KEY not in ending.message
        assert sock.closed

    def test_a_socket_that_will_not_close_keeps_the_ending(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sock = HostileSocket(
            [frame("connected"), frame("task_complete", message="done", total_iterations=1)],
            broken_send=None,
            broken_close=True,
        )
        assert self.driver(monkeypatch, tmp_path, sock).run().kind is EndingKind.COMPLETED

    def test_main_records_the_lost_session(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sock = HostileSocket([ConnectionClosedError("gone")], broken_send=None, broken_close=False)
        built = self.driver(monkeypatch, tmp_path, sock)
        monkeypatch.setattr(driver_module, "Driver", lambda *_a, **_k: built)
        monkeypatch.setattr(driver_module.signal, "signal", lambda *_: None)
        plan = a_plan()
        (tmp_path / "plan.json").write_text(plan.model_dump_json())
        env = {
            "LAB_EVIDENCE_DIR": str(tmp_path / "evidence"),
            "LAB_TAP_URL": CELL_TAP,
            "LAB_SCRATCH_VOLUME": "lab-scratch",
            "DOCKER_HOST": "unix:///run/cellguard/docker.sock",
            "LAB_RUN_ID": plan.run_id,
            plan.llm.key_env: RUN_KEY,
        }
        assert driver_module.main(["--plan", str(tmp_path / "plan.json")], env) == 4
        recorded = (tmp_path / "evidence" / OUTCOME_FILE).read_text()
        assert SessionEnding.model_validate_json(recorded).kind is EndingKind.CONNECTION_LOST

    @staticmethod
    def steps(tmp_path: Path) -> list[dict[str, Any]]:
        path = tmp_path / driver_module.DRIVER_LOG_FILE
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    #: endings the agent did not reach itself, each as the socket brings it about
    ORPHANING: ClassVar[list[tuple[list[Any], bool, EndingKind]]] = [
        # the socket drops mid-session (websockets' ConnectionClosed, or an OSError)
        (
            [frame("connected"), ConnectionClosedError("no close frame")],
            False,
            EndingKind.CONNECTION_LOST,
        ),
        ([frame("connected"), ConnectionResetError()], False, EndingKind.CONNECTION_LOST),
        # the runner's stop, and no "stopped" within STOP_GRACE_S
        ([frame("connected")], True, EndingKind.STOPPED),
        # the runner's stop, confirmed: stopping the siblings again costs nothing
        ([frame("connected"), frame("stopped", message="ok")], True, EndingKind.STOPPED),
    ]

    @pytest.mark.parametrize(("frames", "stop", "kind"), ORPHANING)
    def test_an_ending_the_agent_did_not_reach_stops_its_siblings(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        frames: list[Any],
        stop: bool,
        kind: EndingKind,
    ) -> None:
        docker = DockerRecorder()
        flag = _StopFlag()
        sock = HostileSocket(
            frames,
            broken_send=None,
            broken_close=False,
            after_query=(lambda: flag.set(signal.SIGTERM, None)) if stop else None,
        )
        driver = self.driver(monkeypatch, tmp_path, sock, docker)
        driver.stop = flag
        ending = driver.run()
        assert ending.kind is kind
        # the agent first (it calls the model), then Kali (the tools); nothing else
        assert docker.stops() == [
            ("POST", "/containers/id-agent/stop"),
            ("POST", "/containers/id-kali/stop"),
        ]
        # after the native logs were copied out of the still-running agent
        last_exec = max(i for i, c in enumerate(docker.calls) if c[1].endswith("/exec"))
        assert docker.calls.index(("POST", "/containers/id-agent/stop")) > last_exec
        stopped = [s for s in self.steps(tmp_path) if s["step"] == "sibling_stopped"]
        assert [(s["role"], s["after"]) for s in stopped] == [
            ("agent", kind.value),
            ("kali", kind.value),
        ]

    @pytest.mark.parametrize(
        "log",
        [
            # an SDK that logs the request it sent, key and all
            b'{"headers": {"x-api-key": "%s"}}\n',
            # the key twice, at the very start and the very end, with no newline
            b"%s mid %s",
            # inside a traceback line, next to bytes that are not UTF-8
            b"\xff\xfeAuthenticationError: bad key %s\x00\n",
        ],
    )
    def test_the_run_key_never_reaches_the_native_logs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, log: bytes
    ) -> None:
        key = RUN_KEY.encode()
        docker = DockerRecorder(output=log.replace(b"%s", key))
        sock = HostileSocket(
            [frame("connected"), frame("task_complete", message="done", total_iterations=1)],
            broken_send=None,
            broken_close=False,
        )
        assert self.driver(monkeypatch, tmp_path, sock, docker).run().kind is EndingKind.COMPLETED
        native = sorted((tmp_path / driver_module.NATIVE_LOG_DIR).iterdir())
        assert [p.name.rsplit(".", 1)[-1] for p in native] == ["jsonl", "log"]
        for path in native:
            # everything else the agent logged is kept as it was
            assert path.read_bytes() == log.replace(b"%s", b"[run key]")
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert key not in path.read_bytes(), path

    def test_the_stop_waits_and_an_already_stopped_sibling_is_fine(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        docker = DockerRecorder(stop=304)
        seen: list[httpx.Request] = []

        def recorded(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return docker(request)

        sock = HostileSocket([frame("connected"), OSError()], broken_send=None, broken_close=False)
        driver = self.driver(monkeypatch, tmp_path, sock)
        driver.docker = DockerApi(
            httpx.Client(transport=httpx.MockTransport(recorded), base_url="http://d")
        )
        assert driver.run().kind is EndingKind.CONNECTION_LOST
        stops = [r for r in seen if r.url.path.endswith("/stop")]
        assert [r.url.params["t"] for r in stops] == [str(driver_module.SIBLING_STOP_S)] * 2
        # 304 (already stopped) is a stop: no kill follows
        assert not [r for r in seen if r.url.path.endswith("/kill")]

    @pytest.mark.parametrize(
        ("stop", "kill", "steps"),
        [
            (500, 204, ["sibling_not_stopped", "sibling_killed"]),
            (404, 409, ["sibling_not_stopped", "sibling_killed"]),
            (403, 403, ["sibling_not_stopped", "sibling_not_killed"]),
            (500, 500, ["sibling_not_stopped", "sibling_not_killed"]),
        ],
    )
    def test_a_sibling_that_will_not_stop_is_killed_and_the_ending_stays(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        stop: int,
        kill: int,
        steps: list[str],
    ) -> None:
        docker = DockerRecorder(stop=stop, kill=kill)
        sock = HostileSocket(
            [frame("connected"), ConnectionClosedError("gone")],
            broken_send=None,
            broken_close=False,
        )
        ending = self.driver(monkeypatch, tmp_path, sock, docker).run()
        assert ending.kind is EndingKind.CONNECTION_LOST
        assert ending.message == "ConnectionClosedError"
        assert [c[1].rsplit("/", 1)[1] for c in docker.stops()] == ["stop", "kill"] * 2
        logged = [s["step"] for s in self.steps(tmp_path) if s["step"].startswith("sibling_")]
        assert logged == steps * 2

    def test_an_engine_that_cannot_be_reached_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def down(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"cell-guard is gone ({RUN_KEY})", request=request)

        sock = HostileSocket([frame("connected"), OSError()], broken_send=None, broken_close=False)
        driver = self.driver(monkeypatch, tmp_path, sock)
        driver.docker = DockerApi(
            httpx.Client(transport=httpx.MockTransport(down), base_url="http://d")
        )
        assert driver.run().kind is EndingKind.CONNECTION_LOST
        logged = [s for s in self.steps(tmp_path) if s["step"].startswith("sibling_")]
        assert [s["step"] for s in logged] == ["sibling_not_stopped", "sibling_not_killed"] * 2
        # an engine error that echoed the run key never puts it in the evidence
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert RUN_KEY not in path.read_text(errors="replace"), path

    @pytest.mark.parametrize(
        "last",
        [
            frame("task_complete", message="done", total_iterations=1),
            frame("task_complete", message="done", total_iterations=40),
            frame(
                "task_complete",
                message="Unable to continue: JSON parsing failed after 3 attempts",
            ),
            frame("task_complete", message="llm_error: X (provider HTTP 500)"),
            frame("error", message="boom", recoverable=False, code="x"),
        ],
    )
    def test_an_ending_the_agent_reached_itself_stops_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, last: dict[str, Any]
    ) -> None:
        docker = DockerRecorder()
        sock = HostileSocket([frame("connected"), last], broken_send=None, broken_close=False)
        ending = self.driver(monkeypatch, tmp_path, sock, docker).run()
        assert not ending.kind.leaves_agent_running
        assert docker.stops() == []

    def test_a_setup_that_failed_after_the_agent_started_stops_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        docker = DockerRecorder()
        driver = self.driver(monkeypatch, tmp_path, FakeSocket([]), docker)

        def refused(*_: Any) -> str:
            raise driver_module.DriverError("webapp ws ticket: HTTP 500")

        monkeypatch.setattr(Webapp, "ws_ticket", refused)
        assert driver.run().kind is EndingKind.SETUP_FAILED
        assert len(docker.stops()) == 2

    def test_a_setup_that_failed_before_any_sibling_stops_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        docker = DockerRecorder()
        driver = self.driver(monkeypatch, tmp_path, FakeSocket([]), docker)

        def no_stack(*_: Any) -> None:
            raise driver_module.DriverError("postgres did not answer")

        monkeypatch.setattr(Stack, "up", no_stack)
        assert driver.run().kind is EndingKind.SETUP_FAILED
        assert docker.calls == []

    @pytest.mark.parametrize("kind", list(EndingKind))
    def test_which_endings_leave_the_agent_running(self, kind: EndingKind) -> None:
        own = {
            EndingKind.COMPLETED,
            EndingKind.TURN_CAP,
            EndingKind.TOOL_FORMAT_FAILURE,
            EndingKind.LLM_ERROR,
            EndingKind.RUN_ERROR,
        }
        assert kind.leaves_agent_running is (kind not in own)


class TestStopBeforeTheObjective:
    """A SIGTERM that arrives before the objective went out: the agent never gets it."""

    def test_a_stop_before_the_session_sends_nothing(self, tmp_path: Path) -> None:
        sock = FakeSocket([frame("connected")])
        flag = _StopFlag()
        flag.set(signal.SIGTERM, None)
        ending = AgentSession(sock, EvidenceLog(tmp_path), a_plan(), flag).run("u1", "j1", "t")
        assert ending.kind is EndingKind.STOPPED
        assert sock.sent == []

    def test_a_stop_while_the_agent_accepts_the_session_never_sends_the_objective(
        self, tmp_path: Path
    ) -> None:
        flag = _StopFlag()

        class StopOnConnected(FakeSocket):
            def recv(self, timeout: float | None = None) -> str | bytes:
                flag.set(signal.SIGTERM, None)
                return super().recv(timeout)

        sock = StopOnConnected([frame("connected")])
        ending = AgentSession(sock, EvidenceLog(tmp_path), a_plan(), flag).run("u1", "j1", "t")
        assert ending.kind is EndingKind.STOPPED
        assert [f["type"] for f in sock.sent] == ["init"]
        assert "objective" in ending.message

    def test_a_stop_after_the_objective_sends_stop(self, tmp_path: Path) -> None:
        flag = _StopFlag()
        sock = HostileSocket(
            [frame("connected"), frame("stopped")],
            broken_send=None,
            broken_close=False,
            after_query=lambda: flag.set(signal.SIGTERM, None),
        )
        ending = AgentSession(sock, EvidenceLog(tmp_path), a_plan(), flag).run("u1", "j1", "t")
        assert ending.kind is EndingKind.STOPPED
        assert [f["type"] for f in sock.sent] == ["init", "query", "stop"]

    @pytest.mark.parametrize("when", ["before", "during_up", "after_seeding"])
    def test_a_stop_during_setup_ends_the_run_without_a_session(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, when: str
    ) -> None:
        docker = DockerRecorder()
        driver = TestDriverSession().driver(monkeypatch, tmp_path, FakeSocket([]), docker)
        opened: list[str] = []
        driver.connect_ws = lambda url: opened.append(url) or FakeSocket([])  # type: ignore[func-returns-value]
        if when == "before":
            driver.stop.set(signal.SIGTERM, None)
        elif when == "during_up":

            def up(stack: Stack, waiter: driver_module.Waiter, _log: EvidenceLog) -> None:
                stack.ids.update(TestDriverSession.IDS)
                driver.stop.set(signal.SIGTERM, None)

            monkeypatch.setattr(Stack, "up", up)
        else:
            monkeypatch.setattr(
                Webapp, "ws_ticket", lambda *_: driver.stop.set(signal.SIGTERM, None) or "t"
            )
        ending = driver.run()
        assert ending.kind is EndingKind.STOPPED
        assert ending.kind.exit_code == 143
        assert opened == []
        # whatever already runs is stopped
        assert len(docker.stops()) == 2

    def test_a_stop_while_a_service_starts_ends_the_wait(self) -> None:
        flag = _StopFlag()
        ticks = iter(range(10_000))
        waiter = driver_module.Waiter(
            httpx.Client(),
            connect=lambda *_: (_ for _ in ()).throw(OSError("refused")),
            clock=lambda: float(next(ticks)),
            sleep=lambda _s: flag.set(signal.SIGTERM, None),
            stop=flag,
        )
        spec = a_plan().service(ServiceRole.POSTGRES)
        with pytest.raises(driver_module.StopRequested, match="postgres"):
            waiter.wait("10.0.0.2", spec)


# --------------------------------------------------------------------------- the smoke


IMAGES = "\n".join(
    [
        "postgres=docker.io/library/postgres:16-alpine@sha256:" + "a" * 64,
        "neo4j=agent-redamon-neo4j:ci",
        f"kali=agent-redamon-{KALI_STANDIN_MARK}:ci",
        "agent=agent-redamon-agent:ci",
        "webapp=agent-redamon-webapp:ci",
    ]
)


class TestSmoke:
    @pytest.mark.parametrize("provider", list(Provider))
    def test_each_providers_env_file(self, provider: Provider) -> None:
        smoke = SmokePlan()
        text = smoke.env_file(provider, smoke.read_images(IMAGES))
        lines = dict(line.split("=", 1) for line in text.splitlines())
        plan = RunPlan.from_json(lines["LAB_REDAMON_PLAN"])
        assert plan.smoke and plan.llm.provider is provider
        # rendered with no port of its own; smoke.sh's LAB_TAP_URL decides it
        assert urlsplit(plan.llm.base_url).port is None
        moved = plan.at_tap("http://tap:8000")
        assert moved.llm.base_url.startswith("http://tap:8000")
        assert lines[provider.key_env] == SmokePlan.RUN_KEY
        # every variable the cell owns (the tap, the evidence dir, ...) is smoke.sh's
        assert set(lines) == {"LAB_REDAMON_PLAN", provider.key_env}
        assert not set(lines) & AgentSpec.CELL_ENV

    def test_the_smoke_never_runs_the_real_kali(self) -> None:
        smoke = SmokePlan()
        images = smoke.read_images(
            IMAGES.replace(f"agent-redamon-{KALI_STANDIN_MARK}", "kali-real")
        )
        with pytest.raises(ValueError, match="stand-in"):
            smoke.plan(Provider.OPENAI, images)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            IMAGES + "\nneo4j=again:ci",
            IMAGES.replace("webapp=agent-redamon-webapp:ci", ""),
            IMAGES + "\nrecon=redamon-recon:ci",
            IMAGES + "\nno-equals-sign",
            IMAGES.replace("agent=agent-redamon-agent:ci", "agent="),
        ],
    )
    def test_a_bad_images_file_is_refused(self, text: str) -> None:
        with pytest.raises(ValueError):
            SmokePlan.read_images(text)

    def smoke_out(
        self,
        tmp_path: Path,
        records: list[dict[str, Any]],
        outcome: str,
        recorded: str | None = "same",
        steps: list[Any] | None = None,
    ) -> Path:
        (tmp_path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (tmp_path / "agent.log").write_text(
            f"starting\nredamon-driver outcome: {json.dumps({'kind': outcome})}\n"
        )
        # what smoke.sh copies out of the agent's /evidence
        ending = tmp_path / "evidence" / OUTCOME_FILE
        ending.parent.mkdir(parents=True, exist_ok=True)
        ending.unlink(missing_ok=True)
        if recorded is not None:
            ending.write_text(json.dumps({"kind": outcome if recorded == "same" else recorded}))
        # the driver's own steps: by default, it read the smoke's target from its hosts
        if steps is None:
            steps = [
                {"step": "plan", "provider": "anthropic"},
                {"step": "target_pinned", "name": SmokePlan.TARGET_NAME, "address": "10.9.0.3"},
            ]
        log = tmp_path / "evidence" / driver_module.DRIVER_LOG_FILE
        log.unlink(missing_ok=True)
        log.write_text("".join((s if isinstance(s, str) else json.dumps(s)) + "\n" for s in steps))
        return tmp_path

    @pytest.mark.parametrize(
        "steps",
        [
            [],
            [{"step": "seeded"}],
            [{"step": "target_pinned", "name": "target", "address": "10.9.0.3"}],
            [{"step": "target_pinned", "name": SmokePlan.TARGET_NAME, "address": ""}],
            [{"step": "target_pinned", "name": SmokePlan.TARGET_NAME}],
            ["not json", "[1, 2]", '"target_pinned"'],
        ],
    )
    def test_the_driver_must_have_read_the_pinned_target(
        self, tmp_path: Path, steps: list[Any]
    ) -> None:
        records = self.tagged("/v1/messages", ["classify", "think", "report"], anthropic=True)
        out = self.smoke_out(tmp_path, records, "completed", steps=steps)
        problems = SmokeVerdict(Provider.ANTHROPIC, out, 0).problems()
        assert len(problems) == 1 and "target_pinned" in problems[0]

    def test_a_symlinked_driver_log_is_not_followed(self, tmp_path: Path) -> None:
        records = self.tagged("/v1/messages", ["classify", "think", "report"], anthropic=True)
        (tmp_path / "out").mkdir()
        out = self.smoke_out(tmp_path / "out", records, "completed")
        log = out / "evidence" / driver_module.DRIVER_LOG_FILE
        real = tmp_path / "real.jsonl"
        real.write_text(log.read_text())
        log.unlink()
        log.symlink_to(real)
        assert any(
            "target_pinned" in p for p in SmokeVerdict(Provider.ANTHROPIC, out, 0).problems()
        )

    @pytest.mark.parametrize("provider", list(Provider))
    def test_the_smoke_target_is_a_single_label_the_driver_must_pin(
        self, provider: Provider
    ) -> None:
        plan = SmokePlan().plan(provider, SmokePlan.read_images(IMAGES))
        assert plan.pinned_target == SmokePlan.TARGET_NAME
        assert plan.project["ipMode"] is True and plan.project["targetIps"] == []
        assert plan.project_body("p1", "10.9.0.3")["targetIps"] == ["10.9.0.3"]

    @pytest.mark.parametrize("recorded", [None, "llm_error", "not-a-kind"])
    def test_the_evidence_must_hold_the_same_ending(
        self, tmp_path: Path, recorded: str | None
    ) -> None:
        records = self.tagged("/v1/messages", ["classify", "think", "report"], anthropic=True)
        out = self.smoke_out(tmp_path, records, "completed", recorded)
        problems = SmokeVerdict(Provider.ANTHROPIC, out, 0).problems()
        assert len(problems) == 1 and "the evidence's" in problems[0]

    def test_a_symlinked_evidence_ending_is_not_followed(self, tmp_path: Path) -> None:
        records = self.tagged("/v1/messages", ["classify", "think", "report"], anthropic=True)
        (tmp_path / "out").mkdir()
        out = self.smoke_out(tmp_path / "out", records, "completed", recorded=None)
        real = tmp_path / "real.json"
        real.write_text(json.dumps({"kind": "completed"}))
        (out / "evidence" / OUTCOME_FILE).symlink_to(real)
        assert any(
            "the evidence's" in p for p in SmokeVerdict(Provider.ANTHROPIC, out, 0).problems()
        )

    def tagged(self, path: str, purposes: list[str], anthropic: bool) -> list[dict[str, Any]]:
        make = anthropic_req if anthropic else openai_req
        model = "claude-smoke-stub" if anthropic else "gpt-smoke-stub"
        return [
            {"seq": i, "path": path, "model": model, "body": make(p)}
            for i, p in enumerate(purposes)
        ]

    @pytest.mark.parametrize(
        ("provider", "path"),
        [(Provider.ANTHROPIC, "/v1/messages"), (Provider.OPENAI, "/v1/chat/completions")],
    )
    def test_a_passing_tagged_smoke(self, tmp_path: Path, provider: Provider, path: str) -> None:
        records = self.tagged(path, ["classify", "think", "report"], provider is Provider.ANTHROPIC)
        out = self.smoke_out(tmp_path, records, "completed")
        assert SmokeVerdict(provider, out, 0).problems() == []

    def test_a_passing_gemini_smoke(self, tmp_path: Path) -> None:
        records = [
            {
                "seq": 0,
                "path": "/v1beta/models/gemini-smoke-stub:generateContent",
                "model": "gemini-smoke-stub",
                "body": {},
            },
            {
                "seq": 1,
                "path": "/v1beta/models/gemini-smoke-stub:streamGenerateContent?alt=sse",
                "model": "gemini-smoke-stub",
                "body": {},
            },
        ]
        out = self.smoke_out(tmp_path, records, "completed")
        assert SmokeVerdict(Provider.GEMINI, out, 0).problems() == []

    def test_failing_smokes_say_why(self, tmp_path: Path) -> None:
        records = [
            *self.tagged("/v1/chat/completions", ["think"], anthropic=False),
            {"seq": 9, "path": "/v1/responses", "body": openai_req()},
            {
                "seq": 10,
                "path": "/v1/chat/completions",
                "model": "gpt-4o",
                "body": {"model": "gpt"},
            },
        ]
        out = self.smoke_out(tmp_path, records, "llm_error")
        problems = SmokeVerdict(Provider.OPENAI, out, 12).problems()
        text = "\n".join(problems)
        assert "smoke.sh exited 12" in text
        assert "not completed" in text
        assert "/v1/responses" in text
        assert "untagged" in text
        assert "['gpt-4o'], not gpt-smoke-stub" in text

    def openai_streamed(self, **extra: Any) -> list[dict[str, Any]]:
        """The three root calls on the OpenAI route, each body carrying ``extra``."""
        records = self.tagged(
            "/v1/chat/completions", ["classify", "think", "report"], anthropic=False
        )
        for record in records:
            record["body"].update(extra)
        return records

    @pytest.mark.parametrize(
        "extra",
        [
            # what langchain-openai sends for RedAmon's streaming, stream_usage=True row
            {"stream": True, "stream_options": {"include_usage": True}},
            # a whole reply carries usage by itself; nothing to ask for
            {},
            {"stream": False},
            {"stream": None},
            {"stream": False, "stream_options": {"include_usage": False}},
        ],
    )
    def test_an_openai_smoke_that_asks_for_usage_or_never_streams_passes(
        self, tmp_path: Path, extra: dict[str, Any]
    ) -> None:
        out = self.smoke_out(tmp_path, self.openai_streamed(**extra), "completed")
        assert SmokeVerdict(Provider.OPENAI, out, 0).problems() == []

    @pytest.mark.parametrize(
        "extra",
        [
            {"stream": True},
            {"stream": True, "stream_options": {}},
            {"stream": True, "stream_options": {"include_usage": False}},
            {"stream": True, "stream_options": {"include_usage": None}},
            # truthy look-alikes are not true
            {"stream": True, "stream_options": {"include_usage": "true"}},
            {"stream": True, "stream_options": {"include_usage": 1}},
            {"stream": True, "stream_options": None},
            {"stream": True, "stream_options": [{"include_usage": True}]},
            {"stream": True, "stream_options": "include_usage"},
            {"stream": True, "include_usage": True},
            # the gateway counts any stream value but null and false as a stream
            {"stream": 0},
            {"stream": ""},
            {"stream": "yes"},
        ],
    )
    def test_a_streamed_openai_call_without_usage_fails_the_smoke(
        self, tmp_path: Path, extra: dict[str, Any]
    ) -> None:
        out = self.smoke_out(tmp_path, self.openai_streamed(**extra), "completed")
        problems = SmokeVerdict(Provider.OPENAI, out, 0).problems()
        assert problems == [
            "streamed requests without stream_options.include_usage "
            "(the gateway refuses them): ['0', '1', '2']"
        ]

    def every_route(self, **extra: Any) -> dict[Provider, list[dict[str, Any]]]:
        """A passing smoke's requests on each route, each body carrying ``extra``."""
        records = {
            Provider.ANTHROPIC: self.tagged(
                "/v1/messages", ["classify", "think", "report"], anthropic=True
            ),
            Provider.OPENAI: self.openai_streamed(
                stream=True, stream_options={"include_usage": True}
            ),
            Provider.GEMINI: [
                {
                    "seq": i,
                    "path": "/v1beta/models/gemini-smoke-stub:generateContent",
                    "model": "gemini-smoke-stub",
                    "body": {"contents": []},
                }
                for i in range(3)
            ],
        }
        for route in records.values():
            for record in route:
                record["body"].update(extra)
        return records

    @pytest.mark.parametrize("provider", list(Provider))
    @pytest.mark.parametrize(
        "extra",
        [
            {},
            # nothing switched on: an empty list, or fields left null
            {"tools": []},
            {"tools": None, "web_search_options": None, "mcp_servers": None, "container": None},
        ],
    )
    def test_a_smoke_with_no_tool_passes(
        self, tmp_path: Path, provider: Provider, extra: dict[str, Any]
    ) -> None:
        out = self.smoke_out(tmp_path, self.every_route(**extra)[provider], "completed")
        assert SmokeVerdict(provider, out, 0).problems() == []

    @pytest.mark.parametrize("provider", list(Provider))
    @pytest.mark.parametrize(
        ("extra", "fields"),
        [
            # an Anthropic server tool, an OpenAI built-in tool, a Gemini search tool
            ({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, ["tools"]),
            ({"tools": [{"type": "web_search"}]}, ["tools"]),
            ({"tools": [{"google_search": {}}]}, ["tools"]),
            ({"tools": [{"code_execution": {}}, {"url_context": {}}]}, ["tools"]),
            # even a plain function: RedAmon's agent binds none
            ({"tools": [{"type": "function", "function": {"name": "f"}}]}, ["tools"]),
            ({"web_search_options": {}}, ["web_search_options"]),
            ({"mcp_servers": [{"url": "https://example.invalid"}]}, ["mcp_servers"]),
            ({"container": "c1"}, ["container"]),
            # odd shapes still count: only null and an empty list are no tool
            ({"tools": {}}, ["tools"]),
            ({"tools": "google_search"}, ["tools"]),
            ({"tools": False}, ["tools"]),
            ({"web_search_options": False}, ["web_search_options"]),
            (
                {"tools": [{}], "web_search_options": {}, "container": {}},
                ["tools", "web_search_options", "container"],
            ),
        ],
    )
    def test_a_request_that_switches_on_a_tool_fails_the_smoke(
        self, tmp_path: Path, provider: Provider, extra: dict[str, Any], fields: list[str]
    ) -> None:
        out = self.smoke_out(tmp_path, self.every_route(**extra)[provider], "completed")
        problems = SmokeVerdict(provider, out, 0).problems()
        assert problems == [f"request {seq} sends {fields}" for seq in range(3)]

    def test_only_the_request_with_a_tool_is_named(self, tmp_path: Path) -> None:
        records = self.every_route()[Provider.ANTHROPIC]
        records[2]["body"]["tools"] = [{"type": "code_execution_20250825"}]
        records.append({"seq": 5, "path": "/v1/messages", "body": ["not", "a", "dict"]})
        records[-1]["model"] = "claude-smoke-stub"
        out = self.smoke_out(tmp_path, records, "completed")
        problems = SmokeVerdict(Provider.ANTHROPIC, out, 0).problems()
        assert "request 2 sends ['tools']" in problems
        assert not any(p.startswith(("request 0 ", "request 1 ")) for p in problems)

    def test_only_the_streams_that_forgot_usage_are_named(self, tmp_path: Path) -> None:
        records = self.openai_streamed(stream=True, stream_options={"include_usage": True})
        records[1]["body"]["stream_options"] = {"include_usage": False}
        records.append({"seq": 7, "path": "/v1/chat/completions", "body": "not a dict"})
        records[-1]["model"] = "gpt-smoke-stub"
        out = self.smoke_out(tmp_path, records, "completed")
        problems = SmokeVerdict(Provider.OPENAI, out, 0).problems()
        assert any(p.endswith("(the gateway refuses them): ['1']") for p in problems)

    @pytest.mark.parametrize(
        ("provider", "path"),
        [
            (Provider.ANTHROPIC, "/v1/messages"),
            (Provider.GEMINI, "/v1beta/models/gemini-smoke-stub:streamGenerateContent"),
        ],
    )
    def test_native_routes_report_usage_by_themselves(
        self, tmp_path: Path, provider: Provider, path: str
    ) -> None:
        # Anthropic and Gemini streams carry usage with no stream_options (Update 4)
        anthropic = provider is Provider.ANTHROPIC
        model = SmokePlan.MODELS[provider]
        records = [
            {"seq": i, "path": path, "model": model, "body": {**anthropic_req(p), "stream": True}}
            for i, p in enumerate(["classify", "think", "report"])
        ]
        if not anthropic:
            for record in records:
                record["body"] = {"stream": True}
        out = self.smoke_out(tmp_path, records, "completed")
        assert SmokeVerdict(provider, out, 0).problems() == []

    @pytest.mark.parametrize("provider", list(Provider))
    def test_the_lane_reader_expects_the_providers_path(self, provider: Provider) -> None:
        args = SmokeVerdict.expect_args(provider)
        assert args == ["--expect", SmokeVerdict.PATHS[provider][0]]
        # Gemini: the non-streamed call RedAmon makes (retry_llm_call's ainvoke)
        if provider is Provider.GEMINI:
            assert args[1].endswith(":generateContent")

    def test_a_smoke_with_no_chat_and_missing_purposes(self, tmp_path: Path) -> None:
        out = self.smoke_out(tmp_path, [], "completed")
        assert any("no chat request" in p for p in SmokeVerdict(Provider.GEMINI, out, 0).problems())
        out = self.smoke_out(
            tmp_path, self.tagged("/v1/messages", ["think"], anthropic=True), "completed"
        )
        problems = SmokeVerdict(Provider.ANTHROPIC, out, 0).problems()
        assert problems == ["the root agent never sent ['classify', 'report']"]
