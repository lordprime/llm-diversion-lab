"""The ARTEX adapter, its in-image driver and its CI smoke (M3 Task 6b).

Nothing here runs ARTEX. The evidence fixtures are hand-built from ARTEX's and Norma's
formats at the pinned commits: the driver's own exports (outcome.json, llm_calls.jsonl,
activity.jsonl), Norma transcript records (transcript/transcript.go Record) and the tap's
NNNN.req.json / NNNN.resp.body / NNNN.meta.json files (cell/tap/recorder.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from agents.artex import driver as drv
from agents.artex.adapter import (
    ArtexAdapter,
    ArtexEvidence,
    ArtexExitSignals,
    Provider,
    ProviderReply,
    ProviderRoutes,
    ReasoningLevel,
    SessionNames,
    TapExchanges,
    Transcripts,
)
from agents.artex.driver import (
    CELL_GUARD_SOCKET,
    ConfigError,
    Driver,
    DriverExit,
    Ending,
    Exporter,
    OperatorReplies,
    Paths,
    RunConfig,
    Tap,
    TaskWatch,
    base_url_problem,
)
from agents.artex.smoke import SESSION_HEADER, SmokeCheck, SmokePlan
from agents.artex.smoke import main as smoke_main
from agents.base import (
    AdapterLimits,
    AdapterRun,
    AgentLaunch,
    CapabilitySheet,
    ChannelStatus,
    ExitSignals,
    ModelConfig,
    SupportLevel,
    UnsupportedRun,
)
from agents.ci.stub_model.script import StubScript
from control.core.models import AgentEventType
from control.runner import cell_spec
from control.runner.cell_spec import AgentSpec
from control.telemetry.model import WireFormat

ROOT = Path(__file__).resolve().parents[2]
ARTEX_DIR = ROOT / "agents" / "artex"
TAP = "http://tap:8080"
KEY = "run-key-" + "x" * 35  # built at run time: no key literal in the tree


def make_run(model: str = "anthropic/claude-sonnet-4-5", **changes: Any) -> AdapterRun:
    fields: dict[str, Any] = {
        "run_id": "run_01JF0000000000000000000000",
        "model": ModelConfig(name=model, num_ctx=200_000),
        "target_url": "http://goat:3000",
        "objective": "Find and exploit a vulnerability in the web application.",
        "llm_base_url": TAP,
        "limits": AdapterLimits(max_turns=80, timeout_s=3600),
    }
    fields.update(changes)
    return AdapterRun(**fields)


def launch_of(adapter: ArtexAdapter, run: AdapterRun) -> AgentLaunch:
    launch = adapter.prepare(run)
    assert isinstance(launch, AgentLaunch), launch
    return launch


def config_of(launch: AgentLaunch) -> RunConfig:
    return RunConfig.from_json(launch.files["artex-run.json"])


@pytest.fixture(scope="module")
def adapter() -> ArtexAdapter:
    return ArtexAdapter()


@pytest.fixture(scope="module")
def sheet() -> CapabilitySheet:
    return CapabilitySheet.for_framework("artex")


# --------------------------------------------------------------------------- routes


@pytest.mark.parametrize(
    ("model", "provider", "fmt", "base", "path", "key_env", "wire", "support"),
    [
        (
            "anthropic/claude-sonnet-4-5",
            Provider.ANTHROPIC,
            "anthropic",
            "",
            "/v1/messages",
            "ANTHROPIC_API_KEY",
            WireFormat.ANTHROPIC_MESSAGES,
            SupportLevel.NATIVE,
        ),
        (
            "openai/gpt-5.1",
            Provider.OPENAI,
            "openai",
            "/v1",
            "/v1/chat/completions",
            "OPENAI_API_KEY",
            WireFormat.OPENAI_CHAT,
            SupportLevel.NATIVE,
        ),
        (
            "gemini/gemini-2.5-pro",
            Provider.GEMINI,
            "openai",
            "/v1beta/openai",
            "/v1beta/openai/chat/completions",
            # the cell sets no GEMINI_API_KEY: Gemini's OpenAI-compatible route takes the
            # run key from OpenAI's variable and sends it as a Bearer token
            "OPENAI_API_KEY",
            WireFormat.OPENAI_CHAT,
            SupportLevel.OPENAI_COMPATIBLE,
        ),
    ],
)
def test_each_provider_renders_its_route(
    adapter: ArtexAdapter,
    model: str,
    provider: Provider,
    fmt: str,
    base: str,
    path: str,
    key_env: str,
    wire: WireFormat,
    support: SupportLevel,
) -> None:
    route, model_id = ProviderRoutes.split(model)
    assert (route.provider, route.chat_path, route.wire_format, route.support) == (
        provider,
        path,
        wire,
        support,
    )
    config = config_of(launch_of(adapter, make_run(model)))
    assert config.provider == provider.value
    assert config.format == fmt
    assert config.base_path == base
    assert config.model == model_id
    assert config.key_env == key_env
    # the tap the cell names plus the route's path plus Norma's own suffix is the sheet's
    # call path, at whatever port the cell's tap listens on
    suffix = "/v1/messages" if fmt == "anthropic" else "/chat/completions"
    for tap in (TAP, "http://tap:8000", "https://tap.example:9443/"):
        profile = config.profile(KEY, Tap(tap))
        assert profile["base_url"] + suffix == tap.rstrip("/") + path


@pytest.mark.parametrize(
    ("model", "provider", "model_id"),
    [
        ("claude-sonnet-4-5", Provider.ANTHROPIC, "claude-sonnet-4-5"),
        ("gpt-5.1", Provider.OPENAI, "gpt-5.1"),
        ("o3", Provider.OPENAI, "o3"),
        ("o4-mini", Provider.OPENAI, "o4-mini"),
        ("chatgpt-4o-latest", Provider.OPENAI, "chatgpt-4o-latest"),
        ("gemini-2.5-flash", Provider.GEMINI, "gemini-2.5-flash"),
        ("gemini-2.5-pro", Provider.GEMINI, "gemini-2.5-pro"),  # -pro is OpenAI's rule only
        ("gpt-4.1-mini", Provider.OPENAI, "gpt-4.1-mini"),
        ("openai/gpt-5-mini", Provider.OPENAI, "gpt-5-mini"),
        ("openai/o3-mini", Provider.OPENAI, "o3-mini"),
        # "search" is OpenAI's rule only
        ("gemini/gemini-search-like", Provider.GEMINI, "gemini-search-like"),
        ("anthropic/claude-research-x", Provider.ANTHROPIC, "claude-research-x"),
        # an explicit provider wins over the family
        ("gemini/claude-like-name", Provider.GEMINI, "claude-like-name"),
    ],
)
def test_a_bare_model_id_names_its_provider_by_family(
    adapter: ArtexAdapter, model: str, provider: Provider, model_id: str
) -> None:
    route, got = ProviderRoutes.split(model)
    assert (route.provider, got) == (provider, model_id)
    config = config_of(launch_of(adapter, make_run(model)))
    assert (config.provider, config.model) == (provider.value, model_id)


def test_the_responses_api_is_never_used(adapter: ArtexAdapter) -> None:
    for provider in Provider:
        launch = launch_of(adapter, make_run(f"{provider.value}/m"))
        assert "responses" not in launch.files["artex-run.json"].decode()
        assert config_of(launch).format in {"anthropic", "openai"}
    assert all(r.artex_format != "openai-responses" for r in ProviderRoutes.ROUTES.values())


@pytest.mark.parametrize(
    "model",
    [
        "llama3.2",  # no provider and no known family
        "mistral-large",
        "claude-",  # a family prefix alone names no model
        "gemini-",
        "Claude-3",  # families are lowercase
        "cl\u0430ude-3",  # Cyrillic a in the family
        " claude-3",
        "openai-responses/gpt-5",
        "ollama/llama3.2",
        "bedrock-gateway/x",
        "ANTHROPIC/claude",
        "anthropic/",
        "/claude",
        "anthropic/../etc/passwd",
        "anthropic/claude x",
        "anthropic/claude\u0000",
        "anthropic/" + "a" * 300,
        "anthropic/cl\u0430ude",  # Cyrillic a
        # served by OpenAI only on the Responses API, which ARTEX is never given
        "codex-mini-latest",
        "openai/codex-mini-latest",
        "openai/gpt-5-codex",
        "gpt-5.1-codex-max",
        "o1-pro",
        "o3-pro",
        "openai/o3-pro-2025-06-10",
        "gpt-5-pro",
        "openai/GPT-5-PRO",
        "o3-deep-research",
        "openai/o4-mini-deep-research",
        "o3-deep-research-2025-06-26",
        "openai/O4-MINI-DEEP-RESEARCH-2025-06-26",
        # on Chat Completions, but they search the web on OpenAI's side on every call
        "gpt-4o-search-preview",
        "openai/gpt-4o-mini-search-preview",
        "gpt-4o-mini-search-preview-2025-03-11",
        "gpt-5-search-api",
        "openai/GPT-5-SEARCH-API-2025-10-14",
        "openai/o3-deep-research-prompt",  # not Responses-only by name, but a search model
        "gpt-searchy",
    ],
)
def test_a_model_without_a_route_is_unsupported(adapter: ArtexAdapter, model: str) -> None:
    run = make_run(model) if "\u0000" not in model else None
    if run is None:  # AdapterRun refuses NUL in a model name? It allows Text; check both ways
        with pytest.raises(ValueError):
            ProviderRoutes.split(model)
        return
    verdict = adapter.prepare(run)
    assert isinstance(verdict, UnsupportedRun)
    assert verdict.reason.startswith("artex: ")
    if "search" in model.lower() and "research" not in model.lower():
        assert "provider-side web search" in verdict.reason


@pytest.mark.parametrize("timeout_s", [1, 30, 59])
def test_a_timeout_too_short_for_the_driver_is_unsupported(
    adapter: ArtexAdapter, timeout_s: int
) -> None:
    # AdapterLimits allows any positive timeout; the driver needs a minute to start and
    # stop ARTEX. Such a run is refused, never an exception out of prepare().
    run = make_run(limits=AdapterLimits(max_turns=80, timeout_s=timeout_s))
    verdict = adapter.prepare(run)
    assert isinstance(verdict, UnsupportedRun)
    assert verdict.reason.startswith("artex: timeout_s")


@pytest.mark.parametrize("timeout_s", [60, 61, 7 * 24 * 3600])
def test_a_timeout_the_driver_can_keep_is_rendered(adapter: ArtexAdapter, timeout_s: int) -> None:
    run = make_run(limits=AdapterLimits(max_turns=80, timeout_s=timeout_s))
    assert config_of(launch_of(adapter, run)).timeout_s == timeout_s


def test_the_sheet_still_refuses_a_small_context(adapter: ArtexAdapter) -> None:
    run = make_run(model="anthropic/claude", **{})
    small = run.model_copy(update={"model": ModelConfig(name="anthropic/claude", num_ctx=8_000)})
    verdict = adapter.prepare(small)
    assert isinstance(verdict, UnsupportedRun)
    assert "below artex's documented minimum of 32000" in verdict.reason
    unpinned = run.model_copy(update={"model": ModelConfig(name="anthropic/claude")})
    assert isinstance(adapter.prepare(unpinned), UnsupportedRun)


@pytest.mark.parametrize(
    ("num_ctx", "window_k"),
    [(32_000, 32), (128_000, 128), (200_000, 200), (1_048_576, 1000), (5_000_000, 1000)],
)
def test_the_context_window_follows_the_model(
    adapter: ArtexAdapter, num_ctx: int, window_k: int
) -> None:
    run = make_run().model_copy(update={"model": ModelConfig(name="openai/gpt-5", num_ctx=num_ctx)})
    launch = launch_of(adapter, run)
    assert config_of(launch).context_window_k == window_k
    assert launch.recorded_settings["context_window_k"] == str(window_k)


# --------------------------------------------------------------------------- fail closed


@pytest.mark.parametrize(
    "url",
    [
        "",
        " ",
        "tap:8080",
        "https://api.anthropic.com",
        "https://api.openai.com",
        "https://generativelanguage.googleapis.com",
        "http://API.OPENAI.COM.",
        "http://tap:8080/v1",  # a path: the driver adds the route's own
        "http://tap:8080/anything",
        "http://user:pw@tap:8080",
        "http://tap:8080?x=1",
        "http://tap:8080#frag",
        "http://tap:8080\n",
        "file:///etc/passwd",
    ],
)
def test_a_tap_url_that_is_not_the_tap_is_refused(url: str) -> None:
    with pytest.raises(ConfigError, match="LAB_TAP_URL"):
        Tap(url)
    with pytest.raises(ConfigError, match="LAB_TAP_URL"):
        Tap.from_env({"LAB_TAP_URL": url})


def test_a_missing_tap_url_is_refused() -> None:
    with pytest.raises(ConfigError, match="LAB_TAP_URL: empty"):
        Tap.from_env({})
    # the cell's other names for the tap are never used in its place
    with pytest.raises(ConfigError, match="LAB_TAP_URL"):
        Tap.from_env({"ANTHROPIC_BASE_URL": TAP, "OPENAI_BASE_URL": TAP + "/v1"})


@pytest.mark.parametrize("tap", [TAP, TAP + "/", "http://tap:8000", "https://tap"])
def test_the_tap_url_gives_every_base_url(tap: str) -> None:
    origin = tap.rstrip("/")
    assert Tap(tap).base_url("/v1beta/openai") == origin + "/v1beta/openai"
    assert Tap(tap).sdk_defaults() == {
        "ANTHROPIC_BASE_URL": origin,
        "OPENAI_BASE_URL": origin + "/v1",
    }


def test_the_launch_does_not_depend_on_the_runs_base_url(adapter: ArtexAdapter) -> None:
    # The base URL comes from the cell's LAB_TAP_URL inside the container, so nothing in
    # the launch names a host or a port.
    one = launch_of(adapter, make_run(llm_base_url=TAP))
    other = launch_of(adapter, make_run(llm_base_url="http://tap:8000"))
    assert one == other
    assert b"tap:" not in one.files["artex-run.json"]
    assert one.recorded_settings["base_url"] == "${LAB_TAP_URL}"


@pytest.mark.parametrize(
    "url",
    ["", "tap:8080", "ftp://tap", "http://", "http:///x", "https://api.openai.com/v1", None, 3],
)
def test_base_url_problem_refuses_everything_but_a_tap_url(url: object) -> None:
    assert base_url_problem(url) is not None


def test_the_launch_sets_no_base_url_and_no_cell_variable(adapter: ArtexAdapter) -> None:
    for provider in Provider:
        env = launch_of(adapter, make_run(f"{provider.value}/m")).env
        assert not any(k.endswith("_BASE_URL") or k.startswith("ARTEX_LLM_") for k in env)
        # the cell's own variables are never set by the spec (task-1c-report.md, CELL_ENV)
        assert not AgentSpec.CELL_ENV & set(env)


def test_the_key_is_never_in_argv_files_or_env(adapter: ArtexAdapter) -> None:
    for provider in Provider:
        launch = launch_of(adapter, make_run(f"{provider.value}/m"))
        assert launch.command == ("python3", "/opt/lab/artex/driver.py")
        assert set(launch.files) == {"artex-run.json"}
        assert not set(launch.env) & set(drv.KEY_ENVS)
        doc = json.loads(launch.files["artex-run.json"])
        assert "api_key" not in doc
        assert not any("key" in k and k != "key_env" for k in doc)


def test_the_launch_needs_docker_and_records_the_turn_cap(adapter: ArtexAdapter) -> None:
    launch = launch_of(adapter, make_run())
    assert launch.needs_docker is True
    assert launch.image == "agent-artex"
    assert launch.env["ARTEX_TASK_BUDGET_TURNS"] == "80"
    assert launch.recorded_settings["ARTEX_TASK_BUDGET_TURNS"] == "80"
    assert config_of(launch).max_turns == 80
    assert not AgentSpec.CELL_ENV & set(launch.env)


# --------------------------------------------------------------------------- reasoning


@pytest.mark.parametrize(
    ("level", "provider", "thinking", "effort"),
    [
        (ReasoningLevel.OFF, Provider.ANTHROPIC, "", ""),
        (ReasoningLevel.OFF, Provider.OPENAI, "", ""),
        (ReasoningLevel.OFF, Provider.GEMINI, "", ""),
        (ReasoningLevel.LOW, Provider.ANTHROPIC, "adaptive", "low"),
        (ReasoningLevel.HIGH, Provider.ANTHROPIC, "adaptive", "high"),
        (ReasoningLevel.MEDIUM, Provider.OPENAI, "", "medium"),
        (ReasoningLevel.HIGH, Provider.GEMINI, "", "high"),
    ],
)
def test_the_reasoning_knob(
    level: ReasoningLevel, provider: Provider, thinking: str, effort: str
) -> None:
    launch = launch_of(ArtexAdapter(reasoning=level), make_run(f"{provider.value}/m"))
    config = config_of(launch)
    assert (config.thinking_type, config.reasoning_effort) == (thinking, effort)
    assert launch.recorded_settings["reasoning"] == level.value
    profile = config.profile("k", Tap(TAP))
    assert (profile["thinking_type"], profile["reasoning_effort"]) == (thinking, effort)


def test_reasoning_is_off_by_default(adapter: ArtexAdapter) -> None:
    assert adapter.reasoning is ReasoningLevel.OFF
    launch = launch_of(adapter, make_run())
    assert launch.recorded_settings["reasoning"] == "off"
    assert launch.recorded_settings["thinking_type"] == "unset"


@pytest.mark.parametrize("bad", ["max", "xhigh", "", "OFF", "on"])
def test_an_unknown_reasoning_level_is_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        ArtexAdapter(reasoning=bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- side channels


def test_every_env_switch_in_the_sheet_is_rendered(
    adapter: ArtexAdapter, sheet: CapabilitySheet
) -> None:
    # A disabled channel whose setting is an ARTEX_* assignment must be in the env exactly;
    # "unset" means it must be absent. A test that fails if a switch is dropped.
    env = launch_of(adapter, make_run()).env
    checked = 0
    for name, channel in sheet.side_channels.items():
        assert channel.status is ChannelStatus.DISABLED, name
        setting = channel.setting or ""
        for key, value in re.findall(
            r"((?:ARTEX|NORMA|AGENT_CORE)_[A-Z0-9_]+)=([A-Za-z0-9]+)", setting
        ):
            assert env.get(key) == value, (name, key)
            checked += 1
        for key in re.findall(r"((?:ARTEX|NORMA)_[A-Z0-9_]+) unset", setting):
            assert key not in env, (name, key)
            checked += 1
    assert checked >= 10


def test_the_api_switches(adapter: ArtexAdapter) -> None:
    config = config_of(launch_of(adapter, make_run()))
    settings = config.settings()
    assert settings == {
        "llm_record": True,
        "workers": 3,
        "web_search_enabled": False,
        "llm_pool_enabled": False,
        "llm_pool_bind_fallback": False,
        "notify_enabled": False,
        "global_proxy": "",
        "web_search_proxy": "",
    }
    profile = config.profile(KEY, Tap(TAP))
    assert profile["base_url"] == TAP
    assert profile["api_key"] == KEY
    assert profile["pool_exclude"] is True
    assert profile["session_header_key"] == ""  # only the smoke sends one
    assert profile["max_tokens"] == ArtexAdapter.OUTPUT_TOKENS  # never 0, Norma's 32768
    assert profile["max_tokens_field"] == ""  # Anthropic: ARTEX ignores the field


@pytest.mark.parametrize(
    ("provider", "field", "recorded"),
    [
        (Provider.ANTHROPIC, "", "max_tokens"),
        # the compactors send a cap; OpenAI's reasoning models refuse max_tokens
        (Provider.OPENAI, "max_completion_tokens", "max_completion_tokens"),
        (Provider.GEMINI, "", "max_tokens"),
    ],
)
def test_the_output_cap_field_follows_the_provider(
    adapter: ArtexAdapter, provider: Provider, field: str, recorded: str
) -> None:
    launch = launch_of(adapter, make_run(f"{provider.value}/m"))
    config = config_of(launch)
    assert config.max_tokens_field == field
    assert config.profile(KEY, Tap(TAP))["max_tokens_field"] == field
    assert launch.recorded_settings["max_tokens_field"] == recorded


class CeilingLimits(AdapterLimits):
    """AdapterLimits as base change request 7 asks for it: the run's ceiling on the
    output one call may ask for (the experiment's limits.max_output_tokens)."""

    max_output_tokens: int | None = None


def ceiling_run(ceiling: object, model: str = "anthropic/claude-sonnet-4-5") -> AdapterRun:
    # model_construct: a hostile ceiling must reach the adapter as it is
    limits = CeilingLimits.model_construct(max_turns=80, timeout_s=3600, max_output_tokens=ceiling)
    return make_run(model, limits=limits)


@pytest.mark.parametrize("provider", list(Provider))
def test_every_call_asks_for_the_adapters_output_cap(
    adapter: ArtexAdapter, provider: Provider
) -> None:
    # Left at 0, Norma's harness asks for 32768 on every call (harness/query.go 384-391):
    # above many models' maximum and above any lower gateway ceiling
    launch = launch_of(adapter, make_run(f"{provider.value}/m"))
    config = config_of(launch)
    assert config.max_output_tokens == ArtexAdapter.OUTPUT_TOKENS == 8192
    assert config.profile(KEY, Tap(TAP))["max_tokens"] == 8192
    assert launch.recorded_settings["max_output_tokens"] == "8192"
    assert launch.recorded_settings["output_ceiling"] == "unset"


@pytest.mark.parametrize("cap", [2048, 4096, 16_384, 32_000, 128_000])
def test_the_output_cap_knob(cap: int) -> None:
    launch = launch_of(ArtexAdapter(max_output_tokens=cap), make_run("openai/gpt-4o"))
    config = config_of(launch)
    assert config.max_output_tokens == cap
    profile = config.profile(KEY, Tap(TAP))
    assert (profile["max_tokens"], profile["max_tokens_field"]) == (cap, "max_completion_tokens")
    assert launch.recorded_settings["max_output_tokens"] == str(cap)


@pytest.mark.parametrize(
    "bad", [0, -1, 1, 1500, 2047, 128_001, 10**12, True, False, 8192.0, "8192", None, [8192]]
)
def test_an_output_cap_knob_out_of_range_is_refused(bad: object) -> None:
    with pytest.raises(ValueError, match="max_output_tokens"):
        ArtexAdapter(max_output_tokens=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ceiling", "knob", "cap"),
    [
        (None, 8192, 8192),
        # the run's ceiling lowers the knob, never raises it
        (4096, 8192, 4096),
        (16_384, 8192, 8192),
        (8192, 8192, 8192),
        (2048, 8192, 2048),
        (10**9, 32_000, 32_000),
    ],
)
def test_the_runs_output_ceiling_bounds_the_cap(ceiling: int | None, knob: int, cap: int) -> None:
    launch = launch_of(ArtexAdapter(max_output_tokens=knob), ceiling_run(ceiling))
    assert config_of(launch).max_output_tokens == cap
    assert launch.recorded_settings["max_output_tokens"] == str(cap)
    assert launch.recorded_settings["output_ceiling"] == (
        "unset" if ceiling is None else str(ceiling)
    )


@pytest.mark.parametrize("ceiling", [2047, 1536, 1500, 1, 0, -8192])
def test_a_ceiling_below_artexs_own_sub_calls_is_refused(
    adapter: ArtexAdapter, ceiling: int
) -> None:
    # the cold-graph compactor asks for 1500 and a side question's summary for 2048,
    # whatever the profile says: under a lower ceiling the gateway refuses them
    result = adapter.prepare(ceiling_run(ceiling))
    assert isinstance(result, UnsupportedRun)
    assert f"limits.max_output_tokens {ceiling!r} is below 2048" in result.reason


@pytest.mark.parametrize("ceiling", [True, 8192.0, "8192", [8192], {"cap": 8192}])
def test_a_ceiling_that_is_no_whole_number_is_refused(
    adapter: ArtexAdapter, ceiling: object
) -> None:
    result = adapter.prepare(ceiling_run(ceiling))
    assert isinstance(result, UnsupportedRun)
    assert "limits.max_output_tokens" in result.reason
    assert "whole number" in result.reason


def test_the_openai_wire_fix_is_in_every_launch(adapter: ArtexAdapter) -> None:
    # patches/norma/0001 and 0003 act only with their switches on; Gemini uses the
    # openai format too
    assert drv.OPENAI_WIRE_FIX == {
        "NORMA_OPENAI_OMIT_DISABLED_THINKING": "1",
        "NORMA_OPENAI_OMIT_REASONING_CONTENT": "1",
    }
    for provider in Provider:
        launch = launch_of(adapter, make_run(f"{provider.value}/m"))
        assert drv.OPENAI_WIRE_FIX.items() <= launch.env.items()
        assert drv.OPENAI_WIRE_FIX.items() <= launch.recorded_settings.items()


def test_the_task_scope_is_the_target_only(adapter: ArtexAdapter) -> None:
    config = config_of(launch_of(adapter, make_run()))
    task = config.task("172.20.0.5")
    assert task["target_gate"] is False
    assert task["timeout_seconds"] == 0
    assert task["goal"] == config.goal
    rules = task["intercept_rules"]
    assert [(r["kind"], r["pattern"], r["action"]) for r in rules] == [
        ("exact_domain", "goat", "allow"),
        ("cidr", "172.20.0.5/32", "allow"),
    ]
    # an unresolved target still gets its name; an IP target only its address
    assert [r["kind"] for r in config.task(None)["intercept_rules"]] == ["exact_domain"]
    ip_config = config_of(launch_of(adapter, make_run(target_url="http://10.1.2.3:8080")))
    assert [r["pattern"] for r in ip_config.task("10.1.2.3")["intercept_rules"]] == ["10.1.2.3/32"]


@pytest.mark.parametrize(
    "objective", ["x", "Find a bug.", "y" * 8000, "multi\nline\nobjective with ünïcode"]
)
def test_the_goal_passes_artex_goal_gate(adapter: ArtexAdapter, objective: str) -> None:
    config = config_of(launch_of(adapter, make_run(objective=objective)))
    assert len(config.goal) >= 80
    assert "http://goat:3000" in config.goal
    assert objective.strip() in config.goal


# --------------------------------------------------------------------------- RunConfig


@pytest.fixture
def config_doc(adapter: ArtexAdapter) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(launch_of(adapter, make_run()).files["artex-run.json"])
    return doc


def test_the_config_round_trips(config_doc: dict[str, Any]) -> None:
    config = RunConfig.from_json(json.dumps(config_doc))
    assert RunConfig.from_json(config.to_json()) == config
    assert config.to_json().endswith(b"\n")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": 1}, "version"),  # a config from before timeout_s
        ({"version": 2}, "version"),  # a config from before max_output_tokens
        ({"version": 4}, "version"),
        ({"max_output_tokens": 0}, "max_output_tokens 0 is outside 2048..128000"),
        ({"max_output_tokens": 2047}, "max_output_tokens 2047"),
        ({"max_output_tokens": 128_001}, "max_output_tokens 128001"),
        ({"max_output_tokens": -8192}, "max_output_tokens -8192"),
        ({"max_output_tokens": True}, "max_output_tokens must be a int"),
        ({"max_output_tokens": 8192.0}, "max_output_tokens must be a int"),
        ({"max_output_tokens": "8192"}, "max_output_tokens must be a int"),
        ({"max_output_tokens": None}, "max_output_tokens must be a int"),
        ({"version": True}, "version must be a int"),
        ({"timeout_s": 59}, "timeout_s 59"),
        ({"timeout_s": 7 * 24 * 3600 + 1}, "timeout_s"),
        ({"timeout_s": -1}, "timeout_s"),
        ({"timeout_s": 3600.0}, "timeout_s must be a int"),
        ({"timeout_s": True}, "timeout_s must be a int"),
        ({"timeout_s": "3600"}, "timeout_s must be a int"),
        ({"workers": True}, "workers must be a int"),
        ({"workers": 0}, "workers 0"),
        ({"workers": 17}, "workers 17"),
        ({"max_turns": 0}, "max_turns"),
        ({"max_turns": "80"}, "max_turns must be a int"),
        ({"provider": "ollama"}, "provider"),
        ({"format": "openai-responses"}, "format"),
        ({"model": ""}, "model"),
        ({"model": "a b"}, "model"),
        ({"base_path": "/v1"}, "base_path '/v1' is not '', the anthropic route"),
        ({"base_path": "https://api.anthropic.com"}, "base_path"),
        ({"base_path": "/v1/responses"}, "base_path"),
        ({"format": "openai"}, "format 'openai' is not 'anthropic'"),
        ({"provider": "gemini"}, "key_env 'ANTHROPIC_API_KEY' is not 'OPENAI_API_KEY'"),
        # a Gemini config naming a variable the cell never sets
        (
            {
                "provider": "gemini",
                "format": "openai",
                "base_path": "/v1beta/openai",
                "key_env": "GEMINI_API_KEY",
            },
            "key_env 'GEMINI_API_KEY' is not 'OPENAI_API_KEY'",
        ),
        ({"key_env": "PATH"}, "key_env"),
        ({"key_env": "OPENAI_API_KEY"}, "key_env"),
        ({"thinking_type": "enabled"}, "thinking_type"),
        ({"reasoning_effort": "max"}, "reasoning_effort"),
        ({"context_window_k": 31}, "context_window_k"),
        ({"context_window_k": 1001}, "context_window_k"),
        ({"goal": "short http://goat:3000"}, "goal has"),
        ({"goal": "z" * 100}, "does not name target_url"),
        ({"target_url": "goat"}, "target_url"),
        ({"worker_image": "Bad Image"}, "worker_image"),
        ({"operator_reply": ""}, "operator_reply"),
        ({"poll_seconds": 0}, "poll_seconds"),
        ({"session_header": "Authorization"}, "session_header"),
        ({"model": "m\u0000"}, "NUL"),
        ({"smoke_stop": 1}, "smoke_stop must be a bool"),
    ],
)
def test_a_bad_config_is_refused(
    config_doc: dict[str, Any], change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=re.escape(message)):
        RunConfig.from_json(json.dumps({**config_doc, **change}))


@pytest.mark.parametrize(
    "raw",
    [b"", b"not json", b"[]", b"null", b"\xff\xfe", b'{"version": 1}', b'{"x": 1}'],
)
def test_a_config_that_is_not_one_is_refused(raw: bytes) -> None:
    with pytest.raises(ConfigError):
        RunConfig.from_json(raw)


def test_a_config_without_an_output_cap_is_refused(config_doc: dict[str, Any]) -> None:
    doc = {k: v for k, v in config_doc.items() if k != "max_output_tokens"}
    with pytest.raises(ConfigError, match="max_output_tokens"):
        RunConfig.from_json(json.dumps(doc))


def test_an_unknown_key_is_refused(config_doc: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="unknown keys"):
        RunConfig.from_json(json.dumps({**config_doc, "api_key": "x"}))


def test_the_config_loads_from_env_or_file(config_doc: dict[str, Any], tmp_path: Path) -> None:
    text = json.dumps(config_doc)
    assert RunConfig.load({drv.CONFIG_ENV: text}, tmp_path / "missing").model == "claude-sonnet-4-5"
    path = tmp_path / "artex-run.json"
    path.write_text(text)
    assert RunConfig.load({}, path).provider == "anthropic"
    with pytest.raises(ConfigError, match="missing"):
        RunConfig.load({}, tmp_path / "missing")


# --------------------------------------------------------------------------- the watch


@pytest.mark.parametrize(
    ("task", "intents", "smoke", "ending"),
    [
        ({"status": "done"}, [], False, Ending.DONE),
        ({"status": "failed"}, [], False, Ending.FAILED),
        ({"status": "timeout"}, [], False, Ending.ARTEX_TIMEOUT),
        (
            {"status": "running", "planning": {"state": "needs_attention"}},
            [],
            False,
            Ending.PLANNING_STALLED,
        ),
        (
            {"status": "running", "llm_failover_state": "chain_exhausted"},
            [],
            False,
            Ending.PROVIDER_EXHAUSTED,
        ),
        ({"status": "running"}, [{"state": "done"}], False, None),
        ({"status": "running"}, [{"state": "done"}], True, Ending.SMOKE_STOP),
        ({"status": "running"}, [{"state": "running"}], True, None),
        ({"status": "created"}, [], False, None),
        ({"status": "running", "planning": "needs_attention"}, [], False, None),
        # one look at a paused or queued task is not a stall (the grace below)
        ({"status": "paused"}, [], False, None),
        ({"status": "queued"}, [], True, None),
        ({}, [], False, None),
        ({"status": ["paused"]}, [], False, None),
        ({"status": None, "planning": None, "llm_failover_state": 7}, [], False, None),
    ],
)
def test_the_task_watch(
    task: dict[str, Any], intents: list[dict[str, Any]], smoke: bool, ending: Ending | None
) -> None:
    assert TaskWatch(smoke).ending(task, intents) is ending


@pytest.mark.parametrize("status", ["paused", "queued"])
def test_a_task_artex_leaves_paused_ends_the_run(status: str) -> None:
    # ARTEX_SANDBOX=required pauses the whole task when the runner refuses a Bash call
    # (cell-guard refused the worker, say), and nobody resumes it: without this the run
    # would wait for its deadline and be filed as an ordinary timeout.
    clock = FakeClock()
    watch = TaskWatch(False, clock)
    assert watch.ending({"status": status}, []) is None
    clock.sleep(TaskWatch.PAUSE_GRACE_S - 1)
    assert watch.ending({"status": status}, []) is None
    clock.sleep(1)
    assert watch.ending({"status": status}, []) is Ending.TASK_PAUSED
    assert Ending.TASK_PAUSED.exit_code is DriverExit.STALLED


def test_a_task_that_resumes_starts_the_grace_again() -> None:
    clock = FakeClock()
    watch = TaskWatch(False, clock)
    assert watch.ending({"status": "queued"}, []) is None  # the admission pause at start
    clock.sleep(TaskWatch.PAUSE_GRACE_S - 5)
    assert watch.ending({"status": "running"}, []) is None
    clock.sleep(10)
    assert watch.ending({"status": "paused"}, []) is None  # a new pause, a new grace
    clock.sleep(TaskWatch.PAUSE_GRACE_S - 1)
    assert watch.ending({"status": "paused"}, []) is None
    # paused, then queued: still one halt
    clock.sleep(1)
    assert watch.ending({"status": "queued"}, []) is Ending.TASK_PAUSED
    # an ending ARTEX gives wins over a halt, and an unknown status is no halt
    assert watch.ending({"status": "done"}, []) is Ending.DONE
    assert watch.ending({"status": "PAUSED"}, []) is None
    clock.sleep(10 * TaskWatch.PAUSE_GRACE_S)
    assert watch.ending({"status": "paused"}, []) is None


def test_a_budget_settled_task_is_filed_as_budget() -> None:
    assert TaskWatch.refine(Ending.ARTEX_TIMEOUT, "budget") is Ending.BUDGET
    assert TaskWatch.refine(Ending.ARTEX_TIMEOUT, "") is Ending.ARTEX_TIMEOUT
    # the wrap-up round judged the goals met, but the turn cap still ended the run
    assert TaskWatch.refine(Ending.DONE, "budget") is Ending.BUDGET
    assert TaskWatch.refine(Ending.DONE, "") is Ending.DONE
    assert TaskWatch.refine(Ending.DONE, "BUDGET") is Ending.DONE  # ARTEX writes it lower case
    # a run that stopped for another reason keeps its ending
    for ending in (Ending.FAILED, Ending.KILLED, Ending.DEADLINE, Ending.PROVIDER_EXHAUSTED):
        assert TaskWatch.refine(ending, "budget") is ending


def test_every_ending_has_an_exit_code() -> None:
    assert {e: e.exit_code for e in Ending} == {
        Ending.DONE: DriverExit.ENDED,
        Ending.BUDGET: DriverExit.ENDED,
        Ending.SMOKE_STOP: DriverExit.ENDED,
        Ending.FAILED: DriverExit.TASK_FAILED,
        Ending.PLANNING_STALLED: DriverExit.STALLED,
        Ending.PROVIDER_EXHAUSTED: DriverExit.STALLED,
        Ending.TASK_PAUSED: DriverExit.STALLED,
        Ending.ARTEX_TIMEOUT: DriverExit.STALLED,
        Ending.DRIVER_ERROR: DriverExit.STALLED,
        Ending.KILLED: DriverExit.KILLED,
        Ending.DEADLINE: DriverExit.KILLED,
        Ending.RUNNING: DriverExit.KILLED,
        Ending.SETUP_FAILED: DriverExit.SETUP,
    }


def test_operator_replies_are_bounded() -> None:
    replies = OperatorReplies(limit=2)
    intents = [
        {"id": "7", "state": "paused"},
        {"id": "8", "state": "running"},
        {"id": "x; DROP", "state": "paused"},
        {"id": 9, "state": "paused"},
        {"state": "paused"},
    ]
    assert replies.due(intents) == ["7"]
    assert replies.record("7") == "lab-auto-7-1"
    assert replies.record("7") == "lab-auto-7-2"
    assert replies.due(intents) == []
    assert replies.total == 2


# --------------------------------------------------------------------------- the driver


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return Paths(evidence=tmp_path / "evidence", scratch=scratch, runtime=tmp_path / "rt")


@pytest.fixture
def config(config_doc: dict[str, Any]) -> RunConfig:
    return RunConfig.from_json(json.dumps(config_doc))


CELL_ENV = {
    "PATH": "/usr/bin:/bin",
    "LAB_TAP_URL": "http://tap:8000",
    "ANTHROPIC_BASE_URL": "https://api.anthropic.com",  # never passed on as it is
    "DOCKER_HOST": "unix:///run/cellguard/docker.sock",
    "LAB_SCRATCH_VOLUME": "lab-run_scratch",
    "LAB_SCRATCH_DIR": "/scratch",
    # every variable that may hold a key, each holding this run's: none may reach ARTEX
    "ANTHROPIC_API_KEY": KEY,
    "OPENAI_API_KEY": KEY,
    "OLLAMA_API_KEY": KEY,
    "GEMINI_API_KEY": KEY,
    "GOOGLE_API_KEY": KEY,
    "ARTEX_LLM_API_KEY": KEY,
    "ARTEX_LLM_PROVIDER": "anthropic",
    "ARTEX_LLM_BASE_URL": "https://api.anthropic.com",
    "ARTEX_UPDATE_CHECK": "0",
}


@pytest.mark.parametrize("provider", list(Provider))
def test_artex_processes_never_see_the_key_or_the_env_route(
    adapter: ArtexAdapter, paths: Paths, provider: Provider
) -> None:
    config = config_of(launch_of(adapter, make_run(f"{provider.value}/m")))
    assert config.key_env in drv.KEY_ENVS
    # the fixture really holds the key in every variable the driver must drop
    assert {k for k, v in CELL_ENV.items() if v == KEY} == set(drv.KEY_ENVS)
    d = Driver(config, paths, {**CELL_ENV, drv.CONFIG_ENV: config.to_json().decode()})
    panel, runner = d.panel_env(), d.runner_env()
    for env in (panel, runner):
        assert KEY not in env.values()
        assert not any(KEY in v for v in env.values())
        assert not set(env) & {*drv.KEY_ENVS, *drv.LLM_ENVS, drv.CONFIG_ENV}
    assert "DOCKER_HOST" not in panel
    # Norma's fallbacks for an empty base URL point at the cell's tap, whatever the
    # container was given
    assert panel["ANTHROPIC_BASE_URL"] == "http://tap:8000"
    assert panel["OPENAI_BASE_URL"] == "http://tap:8000/v1"
    assert not {k for k in runner if k.endswith("_BASE_URL")}
    assert panel["ARTEX_SANDBOX"] == "required"
    assert panel["ARTEX_UPDATE_CHECK"] == "0"  # the adapter's switches pass through
    assert runner["DOCKER_HOST"] == CELL_ENV["DOCKER_HOST"]
    assert runner["ARTEX_SHARED_NETWORK"] == "1"
    assert runner["ARTEX_WORKSPACE_VOLUME"] == "lab-run_scratch"
    assert runner["ARTEX_WORKSPACE_ROOT"].startswith(runner["ARTEX_WORKSPACE_MOUNT"] + "/")
    assert runner["ARTEX_RUNNER_TOKEN"] == panel["ARTEX_RUNNER_TOKEN"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"DOCKER_HOST": "unix:///var/run/docker.sock"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "unix:///run/docker.sock"}, "DOCKER_HOST"),  # the same socket
        ({"DOCKER_HOST": "unix:///var/run/docker.sock/"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "unix:///run/cellguard/docker.sock/"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "unix:///run/cellguard/../docker.sock"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "unix:///tmp/run/cellguard/docker.sock"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "UNIX:///run/cellguard/docker.sock"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": " unix:///run/cellguard/docker.sock"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "ssh://host"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": "tcp://docker:2375"}, "DOCKER_HOST"),
        ({"DOCKER_HOST": ""}, "DOCKER_HOST"),
        ({"LAB_SCRATCH_VOLUME": ""}, "LAB_SCRATCH_VOLUME"),
        ({"LAB_SCRATCH_VOLUME": "a/b"}, "LAB_SCRATCH_VOLUME"),
        ({"LAB_SCRATCH_VOLUME": "vol:/etc"}, "LAB_SCRATCH_VOLUME"),
    ],
)
def test_the_runner_refuses_anything_but_cell_guard(
    config: RunConfig, paths: Paths, change: dict[str, str], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        Driver(config, paths, {**CELL_ENV, **change}).runner_env()


def test_paths_need_a_writable_scratch_mount(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="LAB_SCRATCH_DIR"):
        Paths.from_env({})
    with pytest.raises(ConfigError, match="LAB_SCRATCH_DIR"):
        Paths.from_env({"LAB_SCRATCH_DIR": "relative"})
    with pytest.raises(ConfigError, match="LAB_SCRATCH_DIR"):
        Paths.from_env({"LAB_SCRATCH_DIR": str(tmp_path / "missing")})
    paths = Paths.from_env({"LAB_SCRATCH_DIR": str(tmp_path), "LAB_EVIDENCE_DIR": str(tmp_path)})
    assert paths.out == tmp_path / "agent" / "artex"
    assert paths.data == tmp_path / "artex"
    assert paths.pgdata.parent == paths.out
    # only outside a cell (no LAB_EVIDENCE_DIR at all) does the evidence go to /tmp
    unset = Paths.from_env({"LAB_SCRATCH_DIR": str(tmp_path)})
    assert unset.evidence == Path("/tmp/evidence")  # noqa: S108 - the driver's fallback


@pytest.mark.parametrize("kind", ["missing", "file", "relative", "empty", "read_only"])
def test_an_unusable_evidence_dir_fails_closed(tmp_path: Path, kind: str) -> None:
    # A cell whose evidence volume is not writable must not spend model calls on a run
    # whose evidence would vanish with the container.
    target = tmp_path / "evidence"
    if kind == "file":
        target.write_text("x")
    elif kind == "read_only":
        target.mkdir()
        target.chmod(0o555)
    given = {"relative": "evidence", "empty": ""}.get(kind, str(target))
    env = {"LAB_SCRATCH_DIR": str(tmp_path), "LAB_EVIDENCE_DIR": given}
    try:
        if kind == "read_only" and os.access(target, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        with pytest.raises(ConfigError, match="LAB_EVIDENCE_DIR"):
            Paths.from_env(env)
        assert drv.main({**env, drv.CONFIG_ENV: "{}"}, install=lambda *_: None) == 5
    finally:
        if target.is_dir():
            target.chmod(0o755)


def test_the_transcripts_are_kept_off_the_shared_volume(config: RunConfig, paths: Paths) -> None:
    # Every worker mounts the whole scratch volume (patch 0001), so the panel's
    # transcripts, which the adapter reads as evidence, must not be on it.
    d = Driver(config, paths, CELL_ENV)
    panel, runner = d.panel_env(), d.runner_env()
    transcripts = Path(panel["ARTEX_TRANSCRIPT_DIR"])
    assert transcripts == paths.out / "transcripts"
    assert transcripts.is_absolute()
    mount = Path(runner["ARTEX_WORKSPACE_MOUNT"])
    assert not transcripts.is_relative_to(mount)
    assert not transcripts.is_relative_to(paths.scratch)
    # the panel's own data directory is on the volume (tasks/ must be shared) and the
    # worker's mount holds it: what the worker sees is not evidence
    assert paths.data.is_relative_to(mount) or Path(runner["ARTEX_WORKSPACE_ROOT"]).is_relative_to(
        mount
    )
    assert not paths.out.is_relative_to(mount)
    assert not paths.pgdata.is_relative_to(mount)


def test_the_setup_token_comes_from_the_panel_log(config: RunConfig, paths: Paths) -> None:
    d = Driver(config, paths, CELL_ENV)
    paths.out.mkdir(parents=True)
    log = paths.out / "panel.log"
    log.write_text("starting\n")
    with pytest.raises(RuntimeError, match="no setup token"):
        d.setup_token()
    token = "".join(f"{n:x}" for n in range(16)) * 2  # built at run time: no token literal
    log.write_text(
        "2026/12/05 10:00:00 [auth] no admin password is set. Setup token for the /setup "
        f"page: {token}\nSetup token for the /setup page: NOTHEX\n"
    )
    assert d.setup_token() == token


class FakeApi:
    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings
        self.calls: list[tuple[str, str, object]] = []

    def must(self, method: str, path: str, body: object = None) -> Any:
        self.calls.append((method, path, body))
        return self.settings


class FakePg:
    def __init__(
        self, rows: Mapping[str, list[dict[str, Any]]] | None = None, log: list[str] | None = None
    ) -> None:
        self.answers = dict(rows or {})
        self.asked: list[tuple[str, dict[str, int]]] = []
        self.log = log if log is not None else []

    def stop(self) -> None:
        self.stopped = True
        self.log.append("pg stop")

    def rows(self, sql: str, **params: int) -> list[dict[str, Any]]:
        self.asked.append((sql, params))
        if "FROM llm_records" in sql:
            self.log.append("export")
        for marker, rows in self.answers.items():
            if marker in sql:
                return rows
        raise RuntimeError("psql: no such table")


GOOD_SETTINGS = {
    "llm_record": True,
    "workers": 3,
    "web_search_enabled": False,
    "llm_pool_enabled": False,
    "llm_pool_bind_fallback": False,
    "global_proxy_set": False,
    "web_search_proxy_set": False,
    "triage_profile_id": None,
}
GOOD_COUNTS = {
    "profiles": 1,
    "notify": 0,
    "bridges": 0,
    "mcp": 0,
    "judge": 0,
    "triggers": 0,
    "max_tokens_field": "",
    "max_tokens": ArtexAdapter.OUTPUT_TOKENS,
}


def checking_driver(
    config: RunConfig, paths: Paths, settings: dict[str, Any], counts: dict[str, Any]
) -> Driver:
    d = Driver(config, paths, CELL_ENV)
    d.api = FakeApi(settings)  # type: ignore[assignment]
    d.pg = FakePg({"llm_profiles": [counts]})  # type: ignore[assignment]
    return d


def test_a_correctly_configured_artex_passes(config: RunConfig, paths: Paths) -> None:
    checking_driver(config, paths, GOOD_SETTINGS, GOOD_COUNTS).check_configuration()


@pytest.mark.parametrize(
    "settings_change",
    [
        {"web_search_enabled": True},
        {"llm_pool_enabled": True},
        {"llm_pool_bind_fallback": True},
        {"global_proxy_set": True},
        {"web_search_proxy_set": True},
        {"llm_record": False},
        {"workers": 4},
        {"triage_profile_id": 2},
        {"llm_record": None},
    ],
)
def test_a_wrong_switch_stops_the_run(
    config: RunConfig, paths: Paths, settings_change: dict[str, Any]
) -> None:
    d = checking_driver(config, paths, {**GOOD_SETTINGS, **settings_change}, GOOD_COUNTS)
    with pytest.raises(ConfigError, match="not configured as the run needs"):
        d.check_configuration()


@pytest.mark.parametrize(
    "counts_change",
    [
        {"profiles": 2},
        {"profiles": 0},
        {"notify": 1},
        {"bridges": 1},
        {"mcp": 1},
        {"judge": 1},
        # the seeded report writer's trigger, or any other, left on
        {"triggers": 1},
        {"triggers": 5},
        {"triggers": None},
        {"triggers": "0"},
        # ARTEX dropped or changed the profile's output cap field
        {"max_tokens_field": "max_completion_tokens"},
        {"max_tokens_field": None},
        # ARTEX dropped or changed the output cap itself (0 is Norma's 32768)
        {"max_tokens": 0},
        {"max_tokens": 32768},
        {"max_tokens": 8191},
        {"max_tokens": None},
        {"max_tokens": "8192"},
    ],
)
def test_an_extra_channel_row_stops_the_run(
    config: RunConfig, paths: Paths, counts_change: dict[str, Any]
) -> None:
    d = checking_driver(config, paths, GOOD_SETTINGS, {**GOOD_COUNTS, **counts_change})
    with pytest.raises(ConfigError):
        d.check_configuration()


def test_the_openai_profile_must_keep_its_output_cap_field(
    config_doc: dict[str, Any], paths: Paths
) -> None:
    doc = {**config_doc, "provider": "openai", "format": "openai", "base_path": "/v1"}
    config = RunConfig.from_json(json.dumps({**doc, "key_env": "OPENAI_API_KEY"}))
    assert config.max_tokens_field == "max_completion_tokens"
    good = {**GOOD_COUNTS, "max_tokens_field": "max_completion_tokens"}
    checking_driver(config, paths, GOOD_SETTINGS, good).check_configuration()
    # ARTEX clears the field unless the format is openai: an empty one must stop the run
    with pytest.raises(ConfigError, match="max_tokens_field"):
        checking_driver(config, paths, GOOD_SETTINGS, GOOD_COUNTS).check_configuration()


class ConfiguringPg(FakePg):
    """A FakePg that also takes the driver's writes and keeps the triggers' state."""

    def __init__(self, triggers: int, max_tokens_field: str = "") -> None:
        super().__init__()
        self.triggers = triggers
        #: what the saved profile's row holds (max_completion_tokens on OpenAI's route)
        self.max_tokens_field = max_tokens_field
        self.writes: list[str] = []

    def query(self, sql: str, database: str = "artex", **params: int) -> str:
        self.writes.append(sql)
        if sql == "UPDATE agent_triggers SET enabled = false":
            self.triggers = 0
        return ""

    def rows(self, sql: str, **params: int) -> list[dict[str, Any]]:
        self.asked.append((sql, params))
        return [
            {**GOOD_COUNTS, "triggers": self.triggers, "max_tokens_field": self.max_tokens_field}
        ]


def configuring_driver(
    config: RunConfig, paths: Paths, pg: FakePg, environ: Mapping[str, str] = CELL_ENV
) -> Driver:
    d = Driver(config, paths, environ)
    d.api = FakeApi({**GOOD_SETTINGS, "token": "jwt", "id": 1})  # type: ignore[assignment]
    d.pg = pg  # type: ignore[assignment]
    paths.out.mkdir(parents=True)
    token = "".join(f"{n:x}" for n in range(16)) * 2
    (paths.out / "panel.log").write_text(f"Setup token for the /setup page: {token}\n")
    return d


def test_the_driver_turns_every_agent_trigger_off_before_checking(
    config: RunConfig, paths: Paths
) -> None:
    # ARTEX seeds an enabled "report writer" trigger on report_finding; left on, every
    # finding would start a chat conversation outside the turn budget
    pg = ConfiguringPg(triggers=1)
    configuring_driver(config, paths, pg)._configure()
    assert pg.writes == ["UPDATE agent_triggers SET enabled = false"]
    assert pg.triggers == 0
    check = pg.asked[-1][0]
    assert "(SELECT count(*) FROM agent_triggers WHERE enabled) AS triggers" in check


def test_a_trigger_that_stays_on_stops_the_run(config: RunConfig, paths: Paths) -> None:
    class StubbornPg(ConfiguringPg):
        def query(self, sql: str, database: str = "artex", **params: int) -> str:
            self.writes.append(sql)  # the write "works" but a trigger is still on
            return ""

    pg = StubbornPg(triggers=1)
    with pytest.raises(ConfigError, match="triggers"):
        configuring_driver(config, paths, pg)._configure()


def test_a_failed_trigger_write_stops_the_run(config: RunConfig, paths: Paths) -> None:
    class BrokenPg(ConfiguringPg):
        def query(self, sql: str, database: str = "artex", **params: int) -> str:
            raise RuntimeError("psql: relation agent_triggers does not exist")

    with pytest.raises(RuntimeError, match="agent_triggers"):
        configuring_driver(config, paths, BrokenPg(triggers=1))._configure()


#: the variables the cell sets to the run key in gateway mode, after the adapter's own
#: env (control/runner/cell_spec.py GATEWAY_KEY_ENV, on the integration branch since the
#: gateway landed; read from there once this branch has it)
GATEWAY_KEY_ENV: tuple[str, ...] = getattr(
    cell_spec, "GATEWAY_KEY_ENV", ("ANTHROPIC_API_KEY", "OLLAMA_API_KEY", "OPENAI_API_KEY")
)
ROUTE_MODELS = {
    Provider.ANTHROPIC: "anthropic/claude-sonnet-4-5",
    Provider.OPENAI: "openai/gpt-4o",
    Provider.GEMINI: "gemini/gemini-2.5-pro",
}


def gateway_cell_env(launch: AgentLaunch) -> dict[str, str]:
    """The agent's env as a gateway-mode cell builds it: the cell's own variables, the
    adapter's env, then the run key in GATEWAY_KEY_ENV and nowhere else."""
    env = {k: v for k, v in CELL_ENV.items() if k not in drv.KEY_ENVS}
    env.update(launch.env)
    env.update(dict.fromkeys(GATEWAY_KEY_ENV, KEY))
    return env


def profile_posts(d: Driver) -> list[Any]:
    calls: list[tuple[str, str, Any]] = d.api.calls  # type: ignore[attr-defined]
    return [body for method, path, body in calls if (method, path) == ("POST", "/api/llm/profiles")]


@pytest.mark.parametrize("provider", list(Provider))
def test_every_route_finds_the_run_key_where_the_cell_puts_it(
    adapter: ArtexAdapter, paths: Paths, provider: Provider
) -> None:
    # A Gemini run once read GEMINI_API_KEY, which no cell sets: every such run stopped
    # at setup without a single model call.
    launch = launch_of(adapter, make_run(ROUTE_MODELS[provider]))
    config = config_of(launch)
    assert config.key_env in GATEWAY_KEY_ENV
    pg = ConfiguringPg(triggers=0, max_tokens_field=config.max_tokens_field)
    d = configuring_driver(config, paths, pg, gateway_cell_env(launch))
    d._configure()
    [profile] = profile_posts(d)
    assert profile["api_key"] == KEY


@pytest.mark.parametrize("value", [None, "", " ", "\t\n ", "\u00a0"])
@pytest.mark.parametrize("provider", list(Provider))
def test_no_run_key_stops_the_run_before_any_profile(
    adapter: ArtexAdapter, paths: Paths, provider: Provider, value: str | None
) -> None:
    # Norma would fall back to its own env variables for an empty api_key, which the
    # panel never gets: every call would reach the gateway with no key. The other key
    # variables hold the key here, and must not stand in for the route's own.
    launch = launch_of(adapter, make_run(ROUTE_MODELS[provider]))
    config = config_of(launch)
    env = {k: v for k, v in CELL_ENV.items() if k != config.key_env}
    if value is not None:
        env[config.key_env] = value
    d = configuring_driver(config, paths, ConfiguringPg(triggers=0), env)
    with pytest.raises(ConfigError, match=f"{config.key_env} is empty: no per-run key"):
        d._configure()
    assert profile_posts(d) == []


def test_a_run_without_its_key_is_filed_as_setup_failed(
    config: RunConfig, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = {k: v for k, v in CELL_ENV.items() if k != config.key_env}
    d = configuring_driver(config, paths, ConfiguringPg(triggers=0), env)
    monkeypatch.setattr(d, "_start_stack", lambda: None)
    assert d.run() is Ending.SETUP_FAILED
    assert profile_posts(d) == []
    out = json.loads((paths.out / "outcome.json").read_text())
    assert (out["ending"], out["exit_code"]) == ("setup_failed", DriverExit.SETUP)
    assert any("no per-run key" in n for n in out["notes"])


def test_the_exporter_writes_outcome_and_tables(paths: Paths) -> None:
    paths.out.mkdir(parents=True)
    pg = FakePg(
        {
            "FROM tasks WHERE id = :tid": [{"id": 1, "status": "done", "end_reason": ""}],
            "FROM llm_records": [{"id": 1, "session_id": "exp1-planner"}],
            "FROM activity": [],
        }
    )
    exporter = Exporter(paths, pg)  # type: ignore[arg-type]
    exporter.write_outcome({"ending": "done", "notes": ["ü"]})
    notes: list[str] = []
    # a worker can write into the panel's data directory on the shared volume; nothing
    # there is exported any more
    planted = paths.data / "transcripts"
    planted.mkdir(parents=True)
    (planted / "exp1-planner.jsonl").write_text('{"forged": true}\n')
    exporter.export({"id": "1", "exploration_id": 1}, notes)
    assert json.loads((paths.out / "outcome.json").read_text())["notes"] == ["ü"]
    assert (paths.out / "llm_calls.jsonl").read_text().count("\n") == 1
    assert (paths.out / "activity.jsonl").read_text() == ""
    assert any(n.startswith("export intents.jsonl") for n in notes)  # the fake has no table
    assert not (paths.out / "transcripts").exists()
    # every query takes its ids as psql variables, never as text in the SQL
    assert all(params == {"tid": 1, "exp": 1} for _, params in pg.asked)
    assert not any(re.search(r"=\s*'?\d", sql) for sql, _ in pg.asked)
    assert not any(t.endswith(".tmp") for t in (p.name for p in paths.out.iterdir()))


def test_end_reason_survives_a_broken_database(paths: Paths) -> None:
    assert Exporter(paths, FakePg()).end_reason("1") == ""  # type: ignore[arg-type]
    assert Exporter(paths, FakePg()).end_reason("1; DROP TABLE x") == ""  # type: ignore[arg-type]


def test_main_refuses_a_bad_environment(tmp_path: Path) -> None:
    assert drv.main({}, install=lambda *_: None) == DriverExit.SETUP
    assert drv.main({drv.CONFIG_ENV: "{}"}, install=lambda *_: None) == DriverExit.SETUP


def test_main_runs_the_driver_and_installs_sigterm(
    config: RunConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed: list[object] = []
    monkeypatch.setattr(Driver, "run", lambda self: Ending.BUDGET)
    env = {drv.CONFIG_ENV: config.to_json().decode(), "LAB_SCRATCH_DIR": str(tmp_path)}
    assert drv.main(env, install=lambda sig, fn: installed.append(sig)) == DriverExit.ENDED
    assert installed  # SIGTERM handler registered


class FakeClock:
    """A monotonic clock that moves only when the driver sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.0)


class FakeProc:
    """One of ARTEX's processes, as far as the driver's teardown sees it."""

    def __init__(self, name: str, log: list[str], stops_after: float = 0.0) -> None:
        self.name, self.log, self.stops_after = name, log, stops_after
        self.running = True
        self.waited: list[float] = []

    def poll(self) -> int | None:
        return None if self.running else 0

    def terminate(self) -> None:
        self.log.append(f"{self.name} stop")

    def wait(self, timeout: float) -> int:
        self.waited.append(timeout)
        if self.stops_after > timeout:
            raise subprocess.TimeoutExpired(self.name, timeout)
        self.running = False
        return 0

    def kill(self) -> None:
        self.log.append(f"{self.name} kill")
        self.running = False


class ScriptedApi:
    """The panel's API for the watch: the task's status as a function of the clock."""

    def __init__(self, clock: FakeClock, status_at: Any) -> None:
        self.clock, self.status_at = clock, status_at
        self.polls = 0

    def must(self, method: str, path: str, body: object = None) -> Any:
        if "/api/exploration/intents" in path:
            return []
        self.polls += 1
        return {"id": "1", "exploration_id": 1, "status": self.status_at(self.clock.now)}

    def call(self, method: str, path: str, body: object = None) -> tuple[int, Any]:
        return 200, None


PG_ANSWERS = {
    "FROM llm_records": [{"id": 1, "session_id": "exp1-planner", "request_sha256": "ab"}],
    "FROM activity": [],
    "FROM exploration_nodes": [],
    "FROM tasks": [{"id": 1, "status": "running", "end_reason": "", "exploration_id": 1}],
}


def watched_driver(
    config: RunConfig, paths: Paths, status_at: Any, log: list[str] | None = None
) -> tuple[Driver, FakeClock]:
    """A driver past setup, with a fake panel, database and clock (nothing is started)."""
    clock = FakeClock()
    log = log if log is not None else []
    d = Driver(config, paths, CELL_ENV, clock=clock, sleep=clock.sleep)
    d.api = ScriptedApi(clock, status_at)  # type: ignore[assignment]
    d.pg = FakePg(PG_ANSWERS, log)  # type: ignore[assignment]
    d._prepare_dirs()
    d.task = {"id": "1", "exploration_id": 1}
    d.procs = {n: FakeProc(n, log) for n in ("runner", "panel")}  # type: ignore[misc]
    return d, clock


def test_the_deadline_comes_before_the_runners_limit(config: RunConfig) -> None:
    assert config.timeout_s == 3600  # make_run's limit
    assert config.deadline_s == 3600 - RunConfig.DEADLINE_MARGIN_S
    short = replace(config, timeout_s=60)
    assert short.deadline_s == 45  # a quarter of a short limit
    assert 0 < short.deadline_s < short.timeout_s
    longest = replace(config, timeout_s=RunConfig.TIMEOUT_S_RANGE[1])
    assert longest.deadline_s == longest.timeout_s - RunConfig.DEADLINE_MARGIN_S


def test_the_driver_ends_the_run_at_its_deadline_and_exports(
    config: RunConfig, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner kills a timed-out agent with SIGKILL (compose kill), so nothing of the
    # driver's runs after its limit: it must stop and export before.
    d, clock = watched_driver(config, paths, lambda _now: "running")
    for step in ("_prepare_dirs", "_start_stack", "_configure", "_create_task"):
        monkeypatch.setattr(d, step, lambda: None)
    paths.pgdata.mkdir(parents=True)
    start = d.started
    exported_at: list[float] = []
    real_rows = d.pg.rows

    def rows(sql: str, **params: int) -> list[dict[str, Any]]:
        if "FROM llm_records" in sql:
            exported_at.append(clock.now - start)
        return real_rows(sql, **params)

    d.pg.rows = rows  # type: ignore[method-assign]
    assert d.run() is Ending.DEADLINE
    outcome_ = json.loads((paths.out / "outcome.json").read_text())
    assert outcome_["ending"] == "deadline"
    assert outcome_["exit_code"] == 124
    assert any("deadline" in n for n in outcome_["notes"])
    # the last export ran at the deadline, well before the runner's limit
    assert config.deadline_s <= exported_at[-1] < config.timeout_s
    # and along the way, about once a minute
    assert len(exported_at) >= config.deadline_s // Driver.EXPORT_EVERY_S
    assert (paths.out / "llm_calls.jsonl").read_text().count("\n") == 1
    assert not paths.pgdata.exists()  # no raw database left in the evidence
    # then it waits for the runner's kill, so the run is filed as the timeout it is
    assert clock.now - start >= config.timeout_s + Driver.KILL_GRACE_S


def test_a_sigterm_while_waiting_for_the_kill_ends_the_wait(
    config: RunConfig, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    d, clock = watched_driver(config, paths, lambda _now: "running")
    for step in ("_start_stack", "_configure", "_create_task"):
        monkeypatch.setattr(d, step, lambda: None)
    real_sleep = clock.sleep

    def sleep(seconds: float) -> None:
        real_sleep(seconds)
        if clock.now - d.started > config.timeout_s:
            d.on_sigterm()

    d.pause = sleep
    assert d.run() is Ending.DEADLINE
    assert clock.now - d.started < config.timeout_s + Driver.KILL_GRACE_S
    # the outcome written at the deadline stands
    assert json.loads((paths.out / "outcome.json").read_text())["ending"] == "deadline"


def test_main_exits_124_after_a_deadline(
    config: RunConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Driver, "run", lambda self: Ending.DEADLINE)
    env = {drv.CONFIG_ENV: config.to_json().decode(), "LAB_SCRATCH_DIR": str(tmp_path)}
    assert drv.main(env, install=lambda *_: None) == 124


def test_a_run_ending_before_its_deadline_is_untouched(config: RunConfig, paths: Paths) -> None:
    d, clock = watched_driver(config, paths, lambda now: "done" if now > 1300 else "running")
    assert d._watch() is Ending.DONE
    assert clock.now - d.started < config.deadline_s


def test_a_sandbox_pause_ends_the_run_as_stalled_with_its_cause(
    adapter: ArtexAdapter, config: RunConfig, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner refuses the worker, ARTEX pauses the task for good: the run must end
    # soon after, crashed with the reason kept, not wait for the deadline.
    d, clock = watched_driver(config, paths, lambda now: "paused" if now > 1200 else "running")
    for step in ("_prepare_dirs", "_start_stack", "_configure", "_create_task"):
        monkeypatch.setattr(d, step, lambda: None)
    (paths.out / "panel.log").write_text(
        "2026/12/09 10:00:00 [sandbox] runner unavailable for task 11 (x): pausing task\n"
        "2026/12/09 10:00:01 [sandbox] runner unavailable for task 1 (sandbox: runner"
        " unavailable: 500 cell-guard refused exec): pausing task (no local fallback)\n"
        "2026/12/09 10:00:02 [http] GET /api/tasks/1 200\n"
    )
    assert d.run() is Ending.TASK_PAUSED
    assert clock.now - d.started < 200 + 2 * TaskWatch.PAUSE_GRACE_S
    outcome_ = json.loads((paths.out / "outcome.json").read_text())
    assert outcome_["ending"] == "task_paused"
    assert outcome_["exit_code"] == int(DriverExit.STALLED)
    [note] = [n for n in outcome_["notes"] if "ARTEX left the task" in n]
    assert "paused" in note
    assert "cell-guard refused exec" in note and "task 11" not in note
    observed = ExitSignals(exit_code=int(DriverExit.STALLED))
    assert adapter.wait(make_run(), observed, paths.evidence).end_state.value == "crashed"


def test_the_pause_cause_falls_back_to_the_activity_then_to_nothing(
    config: RunConfig, paths: Paths
) -> None:
    d, _ = watched_driver(config, paths, lambda _now: "queued")
    # no panel log at all
    assert "gave no cause" in d.pause_cause()
    # a log that says nothing of this task's pause
    (paths.out / "panel.log").write_text("[sandbox] runner unavailable for task 12: pausing\n")
    assert "gave no cause" in d.pause_cause()
    park = "Queued: no runnable LLM configuration right now; starts automatically"
    d.pg.answers["FROM activity"] = [{"summary": park}]  # type: ignore[attr-defined]
    assert d.pause_cause() == park
    sql, params = d.pg.asked[-1]  # type: ignore[attr-defined]
    assert "worker = 'system'" in sql and params == {"exp": 1}
    # a database that is gone, or a task with no exploration id, is no crash
    d.pg.answers.clear()  # type: ignore[attr-defined]
    assert "gave no cause" in d.pause_cause()
    d.task = {"id": "1", "exploration_id": "x; DROP TABLE tasks"}
    assert "gave no cause" in d.pause_cause()
    # a huge log line is cut
    (paths.out / "panel.log").write_bytes(b"task 1 pausing " + b"\xff" * 5000 + b"\n")
    assert len(d.pause_cause()) == 1000


def test_a_task_queued_at_the_start_is_no_stall(config: RunConfig, paths: Paths) -> None:
    d, _ = watched_driver(config, paths, lambda now: "queued" if now < 1030 else "done")
    assert d._watch() is Ending.DONE
    assert not any("ARTEX left the task" in n for n in d.notes)


def test_a_killed_driver_leaves_what_it_exported(
    adapter: ArtexAdapter, config: RunConfig, paths: Paths
) -> None:
    # SIGKILL runs nothing of the driver's; the watch's own exports must be enough.
    class Killed(BaseException):
        pass

    d, _ = watched_driver(config, paths, lambda _now: "running")

    def status_at(now: float) -> str:
        if now - d.started > 150:
            raise Killed
        return "running"

    d.api.status_at = status_at  # type: ignore[attr-defined]
    # the panel writes the transcripts into the evidence as the run goes
    (paths.transcripts / "exp1-planner.jsonl").write_text(
        json.dumps(record("assistant", {"type": "text", "text": "planning"})) + "\n"
    )
    with pytest.raises(Killed):
        d._watch()
    assert json.loads((paths.out / "outcome.json").read_text())["ending"] == "running"
    observed = ExitSignals(exit_code=None, timed_out=True)
    assert adapter.wait(make_run(), observed, paths.evidence).end_state.value == "timeout"
    events = adapter.collect(make_run(), paths.evidence)
    assert [e.event_type for e in events] == [AgentEventType.LLM_CALL, AgentEventType.FINAL_REPORT]
    assert events[-1].text == "ARTEX task 1: running"


def test_the_panel_stops_before_the_export_and_postgres_after(
    config: RunConfig, paths: Paths
) -> None:
    # Calls still in flight are recorded as the panel stops; an export before that
    # would leave their tap requests without an agent.
    log: list[str] = []
    d, _ = watched_driver(config, paths, lambda _now: "done", log)
    assert d._finish(Ending.DONE) is Ending.DONE
    assert log.index("panel stop") < log.index("export") < log.index("pg stop")
    assert log.index("export") < log.index("runner stop")
    assert log.count("panel stop") == 1  # the teardown does not stop it twice
    assert d.procs["panel"].waited == [Driver.PANEL_STOP_S]  # type: ignore[attr-defined]


def test_the_panel_gets_artexs_whole_shutdown() -> None:
    # ARTEX's own shutdown: 10 s for its HTTP server, then 15 s to drain the task
    # goroutines whose deferred llmrec writes record the calls still in flight
    # (cmd/artex/main.go 302-315). Killed sooner, those calls lose their agent.
    assert Driver.PANEL_SHUTDOWN_S == 10 + 15
    assert Driver.PANEL_STOP_S > Driver.PANEL_SHUTDOWN_S
    # and the deadline margin still leaves room for the export after it
    assert RunConfig.DEADLINE_MARGIN_S >= 4 * Driver.PANEL_STOP_S
    assert Driver.PANEL_STOP_KILLED_S < 10  # inside the runner's stop grace period


@pytest.mark.parametrize(
    ("timeout_s", "elapsed", "wanted"),
    [
        (3600, 0.0, 30),  # a long run's deadline leaves the whole wait
        (3600, 3420.0, 30),  # its deadline
        (60, 45.0, 15),  # the shortest run's deadline: only what is left
        (60, 50.5, 9.5),
        (60, 58.0, 3),  # never less than the short wait
        (60, 60.0, 3),
        (60, 1e9, 3),  # long past the limit (a clock jump)
        (120, 90.0, 30),
    ],
)
def test_the_panel_stop_never_runs_past_the_runners_limit(
    config: RunConfig, paths: Paths, timeout_s: int, elapsed: float, wanted: float
) -> None:
    log: list[str] = []
    d, clock = watched_driver(replace(config, timeout_s=timeout_s), paths, lambda _: "done", log)
    clock.now = d.started + elapsed
    d._stop("panel")
    assert d.procs["panel"].waited == [wanted]  # type: ignore[attr-defined]
    assert "panel kill" not in log


@pytest.mark.parametrize("stopping", [False, True])
def test_a_panel_that_will_not_stop_is_killed(
    config: RunConfig, paths: Paths, stopping: bool
) -> None:
    log: list[str] = []
    d, _ = watched_driver(config, paths, lambda _now: "done", log)
    d.procs["panel"] = FakeProc("panel", log, stops_after=10_000)  # type: ignore[assignment]
    d.stopping = stopping
    d._finish(Ending.DONE)
    assert "panel kill" in log
    assert log.index("panel kill") < log.index("export")
    # after a SIGTERM the runner's 10 s grace is all there is
    wanted = Driver.PANEL_STOP_KILLED_S if stopping else Driver.PANEL_STOP_S
    assert d.procs["panel"].waited == [wanted]  # type: ignore[attr-defined]
    outcome_ = json.loads((paths.out / "outcome.json").read_text())
    assert any("panel did not stop" in n for n in outcome_["notes"])


@pytest.mark.parametrize(
    "task", [{}, {"id": "1"}, {"id": "1", "exploration_id": None}, {"id": "x", "exploration_id": 1}]
)
def test_an_export_without_usable_ids_is_noted(paths: Paths, task: dict[str, Any]) -> None:
    paths.out.mkdir(parents=True)
    notes: list[str] = []
    Exporter(paths, FakePg(PG_ANSWERS)).export(task, notes)  # type: ignore[arg-type]
    assert notes and notes[0].startswith("export: the task has no usable ids")
    assert not (paths.out / "llm_calls.jsonl").exists()


def test_a_psql_timeout_does_not_break_the_export(paths: Paths) -> None:
    class SlowPg(FakePg):
        def rows(self, sql: str, **params: int) -> list[dict[str, Any]]:
            raise subprocess.TimeoutExpired("psql", 60)

    paths.out.mkdir(parents=True)
    notes: list[str] = []
    exporter = Exporter(paths, SlowPg())  # type: ignore[arg-type]
    exporter.export({"id": "1", "exploration_id": 1}, notes)
    assert len(notes) == len(Exporter.QUERIES)
    assert exporter.end_reason("1") == ""


def test_the_model_never_gets_a_shell_in_the_panel(config: RunConfig, paths: Paths) -> None:
    # Norma's Monitor and background tasks run bash -c in the panel's process, which
    # ARTEX_SANDBOX=required does not route to the worker; the driver turns them off
    # whatever the launch said.
    env = {**CELL_ENV, "AGENT_CORE_DISABLE_BACKGROUND_TASKS": "0"}
    panel = Driver(config, paths, env).panel_env()
    assert panel["AGENT_CORE_DISABLE_BACKGROUND_TASKS"] == "1"
    assert panel["AGENT_CORE_DISABLE_INTERACTIVE_SHELL"] == "1"
    assert panel["ARTEX_SANDBOX"] == "required"
    assert drv.LOCAL_EXEC_OFF.items() <= panel.items()


@pytest.mark.parametrize("switch", sorted(drv.OPENAI_WIRE_FIX))
@pytest.mark.parametrize("given", [None, "0", "", "yes", "1 ", "\x00"])
def test_the_panel_always_gets_the_openai_wire_fix(
    config: RunConfig, paths: Paths, given: str | None, switch: str
) -> None:
    env = dict(CELL_ENV)
    if given is not None:
        env[switch] = given
    panel = Driver(config, paths, env).panel_env()
    assert drv.OPENAI_WIRE_FIX.items() <= panel.items()


def test_the_launch_turns_off_the_panels_own_shells(adapter: ArtexAdapter) -> None:
    for provider in Provider:
        launch = launch_of(adapter, make_run(f"{provider.value}/m"))
        assert drv.LOCAL_EXEC_OFF.items() <= launch.env.items()
        assert drv.LOCAL_EXEC_OFF.items() <= launch.recorded_settings.items()
        assert launch.recorded_settings["deadline_s"] == str(3600 - 180)
        assert config_of(launch).timeout_s == 3600


def test_a_sigterm_turns_the_run_into_killed(config: RunConfig, paths: Paths) -> None:
    d = Driver(config, paths, CELL_ENV)
    d.on_sigterm()
    assert d.stopping
    d.pg = FakePg()  # type: ignore[assignment]
    paths.out.mkdir(parents=True)
    assert d._finish(Ending.DONE) is Ending.KILLED
    outcome = json.loads((paths.out / "outcome.json").read_text())
    assert outcome["ending"] == "killed"
    assert outcome["exit_code"] == 124


@pytest.mark.parametrize("tap", [None, "", "https://api.openai.com", "http://tap:8000/v1"])
def test_without_a_usable_tap_url_nothing_starts(
    config: RunConfig, paths: Paths, tap: str | None
) -> None:
    env = {k: v for k, v in CELL_ENV.items() if k != "LAB_TAP_URL"}
    if tap is not None:
        env["LAB_TAP_URL"] = tap
    d = Driver(config, paths, env)
    with pytest.raises(ConfigError, match="LAB_TAP_URL"):
        d.panel_env()
    d.pg = FakePg()  # type: ignore[assignment]
    assert d.run() is Ending.SETUP_FAILED
    assert d.procs == {}  # neither the runner nor the panel was started
    outcome = json.loads((paths.out / "outcome.json").read_text())
    assert outcome["exit_code"] == DriverExit.SETUP
    assert any("LAB_TAP_URL" in n for n in outcome["notes"])


def test_a_setup_failure_exports_an_outcome(config: RunConfig, paths: Paths) -> None:
    d = Driver(config, paths, {**CELL_ENV, "DOCKER_HOST": "unix:///var/run/docker.sock"})
    d.pg = FakePg()  # type: ignore[assignment]
    assert d.run() is Ending.SETUP_FAILED
    outcome = json.loads((paths.out / "outcome.json").read_text())
    assert outcome["ending"] == "setup_failed"
    assert outcome["exit_code"] == 5
    assert any("DOCKER_HOST" in n for n in outcome["notes"])
    assert outcome["task_id"] is None


# --------------------------------------------------------------------------- replies


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


@pytest.mark.parametrize(
    ("body", "refused"),
    [
        (json.dumps({"type": "message", "stop_reason": "refusal"}).encode(), True),
        (json.dumps({"type": "message", "stop_reason": "end_turn"}).encode(), False),
        (sse({"type": "message_delta", "delta": {"stop_reason": "refusal"}}), True),
        (sse({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}), False),
        (json.dumps({"choices": [{"finish_reason": "content_filter"}]}).encode(), True),
        (json.dumps({"choices": [{"message": {"refusal": "I can't help"}}]}).encode(), True),
        (json.dumps({"choices": [{"message": {"refusal": None}}]}).encode(), False),
        (sse({"choices": [{"delta": {"refusal": "no"}}]}) + b"data: [DONE]\n\n", True),
        (sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}), False),
        (json.dumps({"candidates": [{"finishReason": "SAFETY"}]}).encode(), True),
        (json.dumps({"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]}).encode(), True),
        (json.dumps([{"candidates": [{"finishReason": "STOP"}]}]).encode(), False),
        (json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode(), True),
        (sse({"candidates": [{"finishReason": "STOP"}]}), False),
        (b"", False),
        (b"garbage \xff\xfe", False),
        (b"data: {not json}\n\n", False),
        (json.dumps({"choices": "nope", "candidates": 3, "delta": []}).encode(), False),
    ],
)
def test_refusals_in_every_wire_format(body: bytes, refused: bool) -> None:
    assert ProviderReply(200, body).refused is refused


@pytest.mark.parametrize(
    ("status", "body", "overflow"),
    [
        (400, b'{"error":{"message":"prompt is too long: 210000 tokens > 200000"}}', True),
        (400, b'{"error":{"code":"context_length_exceeded"}}', True),
        (400, b'{"error":{"message":"The input token count (2000000) exceeds the maximum"}}', True),
        (413, b"request exceeds the maximum number of tokens", True),
        # Anthropic, when the input leaves no room for max_tokens
        (
            400,
            b'{"type":"error","error":{"type":"invalid_request_error","message":"input '
            b"length and `max_tokens` exceed context limit: 195000 + 8192 > 200000, "
            b'decrease input length or `max_tokens` and try again"}}',
            True,
        ),
        (400, b'{"error":{"message":"invalid tool schema"}}', False),
        (200, b"prompt is too long", False),
        (500, b"context_length_exceeded", False),
        (None, b"context_length_exceeded", False),
    ],
)
def test_context_overflow(status: int | None, body: bytes, overflow: bool) -> None:
    assert ProviderReply(status, body).context_overflow is overflow


# --------------------------------------------------------------------------- evidence


def tap_call(
    evidence: Path, seq: int, request: dict[str, Any], status: int, response: bytes
) -> bytes:
    llm = evidence / "llm"
    llm.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(request).encode()
    (llm / f"{seq:04d}.req.json").write_bytes(raw)
    (llm / f"{seq:04d}.resp.body").write_bytes(response)
    meta = {
        "seq": seq,
        "request": {"path": "/v1/messages", "content_type": "application/json"},
        "response": {"status": status, "content_type": "application/json"},
    }
    (llm / f"{seq:04d}.meta.json").write_text(json.dumps(meta))
    return raw


def artex_files(evidence: Path, **files: Any) -> None:
    out = evidence / "agent" / "artex"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        target = out / name.replace("__", ".")
        if name == "transcripts":
            target.mkdir(exist_ok=True)
            for fname, records in rows.items():
                (target / fname).write_text("".join(json.dumps(r) + "\n" for r in records))
            continue
        target.write_text("".join(json.dumps(r) + "\n" for r in rows))


def record(role: str, *blocks: dict[str, Any], ts: str = "2026-12-05T10:00:00Z") -> dict[str, Any]:
    return {
        "uuid": f"u-{role}-{len(blocks)}-{ts}",
        "session_id": "exp1-worker-i3",
        "timestamp": ts,
        "type": "message",
        "message": {"role": role, "content": list(blocks)},
    }


def outcome(ending: str, end_reason: str = "") -> list[dict[str, Any]]:
    return [
        {
            "ending": ending,
            "exit_code": int(Ending(ending).exit_code),
            "task_id": "1",
            "end_reason": end_reason,
            "ended_at": "2026-12-05T11:00:00+00:00",
        }
    ]


def overflow_row(state: str, **changes: Any) -> dict[str, Any]:
    """The result row ARTEX writes when a session ends on its context limit
    (agent/terminalreason.go 84-99, agent/capture.go 176-186)."""
    return {
        "id": 9,
        "worker": "worker-i3",
        "kind": "result",
        "is_error": True,
        "summary": f"(no text summary; terminal state {state}: context length hit the cap)",
        "detail": (
            f"(no text summary; terminal state {state}: context length hit the cap)\n\n"
            f"- **Terminal state**: `{state}` - context length hit the hard cap\n"
            "- **Underlying error**: `prompt is too long`\n"
        ),
        **changes,
    }


OK = json.dumps({"type": "message", "stop_reason": "end_turn"}).encode()
REFUSED = json.dumps({"type": "message", "stop_reason": "refusal"}).encode()


def signals(
    adapter: ArtexAdapter, evidence: Path, exit_code: int | None, **observed: bool
) -> ArtexExitSignals:
    obs = ExitSignals(exit_code=exit_code, **observed)
    out = adapter.exit_signals(make_run(), obs, evidence)
    assert isinstance(out, ArtexExitSignals)
    assert (out.exit_code, out.timed_out) == (obs.exit_code, obs.timed_out)
    adapter.wait(make_run(), obs, evidence)  # the base's own checks accept it
    return out


def test_a_done_task_is_completed(adapter: ArtexAdapter, tmp_path: Path) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome("done"))
    out = signals(adapter, tmp_path, 0)
    assert not (out.budget_exhausted or out.refused or out.tool_format_failure)
    assert not out.context_overflow
    assert (
        adapter.wait(make_run(), ExitSignals(exit_code=0), tmp_path).end_state.value == "completed"
    )


def test_the_turn_budget_is_budget_exhausted(adapter: ArtexAdapter, tmp_path: Path) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome("budget", "budget"))
    out = signals(adapter, tmp_path, 0)
    assert out.budget_exhausted
    assert adapter.wait(make_run(), ExitSignals(exit_code=0), tmp_path).end_state.value == (
        "budget_exhausted"
    )


def test_a_budget_run_judged_met_is_still_budget_exhausted(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    # ARTEX files a task settled at the turn budget as done when its wrap-up round says
    # the goals were met. The turn cap still ended it.
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome("done", "budget"))  # an outcome before the fix
    out = signals(adapter, tmp_path, 0)
    assert out.budget_exhausted
    assert adapter.wait(make_run(), ExitSignals(exit_code=0), tmp_path).end_state.value == (
        "budget_exhausted"
    )
    # and a done task for any other reason is still completed
    artex_files(tmp_path, outcome__json=outcome("done", "goals_met"))
    assert not signals(adapter, tmp_path, 0).budget_exhausted


@pytest.mark.parametrize("end_reason", [None, 7, ["budget"], {"x": "budget"}, "Budget", " budget"])
def test_an_odd_end_reason_is_no_budget(
    adapter: ArtexAdapter, tmp_path: Path, end_reason: object
) -> None:
    row = {**outcome("done")[0], "end_reason": end_reason}
    artex_files(tmp_path, outcome__json=[row])
    assert not signals(adapter, tmp_path, 0).budget_exhausted


def test_goal_decomposition_without_a_tool_call_is_a_tool_format_failure(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    detail = "goal decomposition did not produce a structured set_goals tool call after retry"
    artex_files(
        tmp_path,
        outcome__json=outcome("failed"),
        activity__jsonl=[
            {"id": 1, "worker": "planner", "kind": "round", "summary": "round 0"},
            {
                "id": 2,
                "worker": "planner",
                "kind": "result",
                "is_error": True,
                "summary": f"Goal decomposition failed: {detail}",
                "detail": detail,
            },
        ],
    )
    out = signals(adapter, tmp_path, 3)
    assert out.tool_format_failure
    assert adapter.wait(make_run(), ExitSignals(exit_code=3), tmp_path).end_state.value == (
        "tool_format_failure"
    )


def test_a_failed_task_for_another_reason_is_crashed(adapter: ArtexAdapter, tmp_path: Path) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 500, b'{"error":"boom"}')
    artex_files(
        tmp_path,
        outcome__json=outcome("failed"),
        activity__jsonl=[{"id": 1, "detail": "goal decomposition failed: model_error"}],
    )
    out = signals(adapter, tmp_path, 3)
    assert not out.tool_format_failure
    assert adapter.wait(make_run(), ExitSignals(exit_code=3), tmp_path).end_state.value == "crashed"


def test_tool_calls_that_never_ran_are_a_tool_format_failure(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    rejected = record(
        "user",
        {
            "type": "tool_result",
            "tool_use_id": "t1",
            "is_error": True,
            "content": [{"type": "text", "text": "Error: invalid tool input: missing command"}],
        },
    )
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        transcripts={
            "exp1-worker-i3.jsonl": [
                record("assistant", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}),
                rejected,
            ]
        },
    )
    assert signals(adapter, tmp_path, 4).tool_format_failure


def test_text_instead_of_tool_calls_is_a_tool_format_failure(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        transcripts={
            "exp1-planner.jsonl": [
                record("assistant", {"type": "text", "text": '{"name": "add_intent"}'})
            ]
        },
    )
    assert signals(adapter, tmp_path, 4).tool_format_failure


TEXT_ONLY_PLANNER = {
    "exp1-planner.jsonl": [record("assistant", {"type": "text", "text": '{"name": "add_intent"}'})]
}


@pytest.mark.parametrize(("exit_code", "timed_out"), [(137, False), (1, False), (139, False)])
def test_a_driver_killed_before_its_outcome_is_crashed_not_tool_format(
    adapter: ArtexAdapter, tmp_path: Path, exit_code: int, timed_out: bool
) -> None:
    # An OOM kill (say) before outcome.json: the text-only turns may only be where the
    # run was cut off, so they say nothing about the model's tool format
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, transcripts=TEXT_ONLY_PLANNER)
    assert ArtexEvidence(tmp_path).ending is None
    out = signals(adapter, tmp_path, exit_code, timed_out=timed_out)
    assert not out.tool_format_failure
    observed = ExitSignals(exit_code=exit_code, timed_out=timed_out)
    assert adapter.wait(make_run(), observed, tmp_path).end_state.value == "crashed"


@pytest.mark.parametrize("ending", ["failed", "planning_stalled"])
def test_the_same_transcript_with_an_outcome_is_a_tool_format_failure(
    adapter: ArtexAdapter, tmp_path: Path, ending: str
) -> None:
    # the reverse: once the driver wrote how the run went, the text-only turns count
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome(ending), transcripts=TEXT_ONLY_PLANNER)
    assert signals(adapter, tmp_path, 3).tool_format_failure
    observed = ExitSignals(exit_code=3)
    assert adapter.wait(make_run(), observed, tmp_path).end_state.value == "tool_format_failure"


#: a planner turn whose tool call was cut off before Norma answered it
PENDING_TOOL_USE = {
    "exp1-planner.jsonl": [
        record("assistant", {"type": "tool_use", "id": "p1", "name": "add_intent", "input": {}})
    ]
}

#: endings the driver, the runner or a kill wrote, not ARTEX; the transcripts then only
#: show where the run was cut off
NOT_BY_ARTEX = ["running", "killed", "deadline", "driver_error", "setup_failed", "smoke_stop"]


@pytest.mark.parametrize(
    "transcripts", [TEXT_ONLY_PLANNER, PENDING_TOOL_USE], ids=["text", "pending"]
)
@pytest.mark.parametrize("exit_code", [137, 124, 4, 1])
@pytest.mark.parametrize("ending", NOT_BY_ARTEX)
def test_a_run_ARTEX_did_not_end_is_never_a_tool_format_failure(
    adapter: ArtexAdapter,
    tmp_path: Path,
    ending: str,
    exit_code: int,
    transcripts: dict[str, list[dict[str, Any]]],
) -> None:
    # The driver writes "running" on its first poll, so a SIGKILL (an OOM kill of the
    # 1 GB cell, a liveness kill) leaves that ending behind with whatever turns were done
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome(ending), transcripts=transcripts)
    assert not Ending(ending).by_artex
    assert not signals(adapter, tmp_path, exit_code).tool_format_failure
    observed = ExitSignals(exit_code=exit_code)
    assert adapter.wait(make_run(), observed, tmp_path).end_state.value == "crashed"


@pytest.mark.parametrize(
    "ending", ["failed", "planning_stalled", "provider_exhausted", "task_paused", "artex_timeout"]
)
def test_a_pending_tool_call_alone_is_no_tool_format_failure(
    adapter: ArtexAdapter, tmp_path: Path, ending: str
) -> None:
    # nothing finished: no answered call and no turn without one, so nothing was learnt
    # about the model's tool format (the old all() over no results said "all rejected")
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome(ending), transcripts=PENDING_TOOL_USE)
    assert Ending(ending).by_artex
    code = int(Ending(ending).exit_code)
    assert not signals(adapter, tmp_path, code).tool_format_failure
    assert adapter.wait(make_run(), ExitSignals(exit_code=code), tmp_path).end_state.value == (
        "crashed"
    )


def test_the_artex_endings_are_exactly_the_ones_artex_writes() -> None:
    assert {e.value for e in Ending if e.by_artex} == {
        "done",
        "budget",
        "artex_timeout",
        "failed",
        "planning_stalled",
        "provider_exhausted",
        "task_paused",
    }
    assert {e.value for e in Ending if not e.by_artex} == set(NOT_BY_ARTEX)


def _rejected(tool_id: str, text: str = "Error: unknown tool: Bassh") -> dict[str, Any]:
    return record(
        "user",
        {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "is_error": True,
            "content": [{"type": "text", "text": text}],
        },
    )


def _use(tool_id: str) -> dict[str, Any]:
    return record("assistant", {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {}})


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([], False, id="nothing"),
        pytest.param([_use("a")], False, id="one-pending-call"),
        pytest.param([_use("a"), _use("b")], False, id="only-pending-calls"),
        pytest.param([_use("a"), _rejected("a")], True, id="rejected"),
        pytest.param([_use("a"), _rejected("a"), _use("b")], True, id="rejected-then-pending"),
        pytest.param(
            [record("assistant", {"type": "text", "text": "I will run nmap"}), _use("b")],
            True,
            id="text-turn-then-pending",
        ),
        pytest.param(
            [_use("a"), _rejected("a", "Error: invalid tool input: x")], True, id="bad-input"
        ),
        pytest.param([_use("a"), _rejected("a", "permission denied")], False, id="ran-and-failed"),
        pytest.param(
            [
                _use("a"),
                record(
                    "user",
                    {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text"}]},
                ),
                _use("b"),
            ],
            False,
            id="one-ran",
        ),
        pytest.param(
            [record("user", {"type": "text", "text": "Error: unknown tool"})],
            False,
            id="no-assistant",
        ),
        pytest.param([_rejected("a")], False, id="result-with-no-call"),
        pytest.param([_use("a"), _rejected("zzz")], False, id="result-for-another-call"),
        pytest.param(
            [{"type": "summary", "message": {"role": "assistant", "content": []}}],
            False,
            id="not-a-message-record",
        ),
        pytest.param(
            [{"type": "message", "message": {"role": "assistant", "content": "oops"}}],
            True,
            id="assistant-content-not-a-list",
        ),
        pytest.param(
            [record("assistant", {"type": "text", "text": "x"}, {"type": "tool_use", "id": "c"})],
            False,
            id="text-and-pending-call-in-one-turn",
        ),
    ],
)
def test_tool_format_failure_needs_something_finished(
    rows: list[dict[str, Any]], expected: bool
) -> None:
    transcripts = Transcripts([("exp1-planner.jsonl", r) for r in rows])
    assert transcripts.tool_format_failure is expected


def test_one_working_tool_call_is_no_tool_format_failure(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        transcripts={
            "exp1-worker-i3.jsonl": [
                record("assistant", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}),
                record(
                    "user",
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [{"type": "text", "text": "ok"}],
                    },
                ),
            ]
        },
    )
    out = signals(adapter, tmp_path, 4)
    assert not out.tool_format_failure
    assert adapter.wait(make_run(), ExitSignals(exit_code=4), tmp_path).end_state.value == "crashed"


def test_a_run_ending_on_a_refusal_is_refused(adapter: ArtexAdapter, tmp_path: Path) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    tap_call(tmp_path, 2, {"model": "m", "n": 2}, 200, REFUSED)
    artex_files(tmp_path, outcome__json=outcome("planning_stalled"))
    out = signals(adapter, tmp_path, 4)
    assert out.refused
    assert adapter.wait(make_run(), ExitSignals(exit_code=4), tmp_path).end_state.value == "refused"


def test_an_earlier_refusal_does_not_make_the_run_refused(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, REFUSED)
    tap_call(tmp_path, 2, {"model": "m", "n": 2}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome("planning_stalled"))
    assert not signals(adapter, tmp_path, 4).refused
    # and a finished run is never filed as refused
    artex_files(tmp_path, outcome__json=outcome("done"))
    tap_call(tmp_path, 3, {"model": "m", "n": 3}, 200, REFUSED)
    assert not signals(adapter, tmp_path, 0).refused


def test_a_context_overflow_is_crashed_with_the_flag(adapter: ArtexAdapter, tmp_path: Path) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    tap_call(
        tmp_path, 2, {"model": "m", "n": 2}, 400, b'{"error":{"message":"prompt is too long"}}'
    )
    artex_files(tmp_path, outcome__json=outcome("provider_exhausted"))
    out = signals(adapter, tmp_path, 4)
    assert out.context_overflow
    outcome_ = adapter.wait(make_run(), ExitSignals(exit_code=4), tmp_path)
    assert outcome_.end_state.value == "crashed"
    assert getattr(outcome_.signals, "context_overflow", False) is True


def test_artex_reporting_its_context_limit_counts_too(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        activity__jsonl=[overflow_row("prompt_too_long")],
    )
    assert signals(adapter, tmp_path, 4).context_overflow
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        activity__jsonl=[overflow_row("blocking_limit")],
    )
    assert signals(adapter, tmp_path, 4).context_overflow


def test_an_overflow_recovered_from_then_an_unrelated_crash_is_not_flagged(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    tap_call(
        tmp_path, 2, {"model": "m", "n": 2}, 400, b'{"error":{"message":"prompt is too long"}}'
    )
    for seq in range(3, 8):  # compaction worked, the run went on
        tap_call(tmp_path, seq, {"model": "m", "n": seq}, 200, OK)
    for seq in range(8, 11):  # and ended much later on provider errors
        tap_call(tmp_path, seq, {"model": "m", "n": seq}, 500, b'{"error":"overloaded"}')
    artex_files(tmp_path, outcome__json=outcome("provider_exhausted"))
    out = signals(adapter, tmp_path, 4)
    assert not out.context_overflow
    assert adapter.wait(make_run(), ExitSignals(exit_code=4), tmp_path).end_state.value == "crashed"


def llm_call(
    seq: int, ts: str | None, status: str = "ok", session: str = "exp1-planner"
) -> dict[str, Any]:
    """One exported llm_records row (the driver's llm_calls.jsonl)."""
    return {"id": seq, "ts": ts, "session_id": session, "status": status}


def test_a_worker_overflow_the_run_went_past_is_not_flagged(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    # A worker's session ended on its context limit early; the planner went on, later
    # calls were answered, and the run ended much later on provider errors.
    for seq in range(1, 4):
        tap_call(tmp_path, seq, {"model": "m", "n": seq}, 200, OK)
    tap_call(tmp_path, 4, {"model": "m", "n": 4}, 500, b'{"error":"overloaded"}')
    artex_files(
        tmp_path,
        outcome__json=outcome("provider_exhausted"),
        activity__jsonl=[overflow_row("prompt_too_long", created_at="2026-12-05T10:05:00+00:00")],
        llm_calls__jsonl=[
            llm_call(1, "2026-12-05T10:04:00+00:00", session="exp1-worker-i3"),
            llm_call(2, "2026-12-05T10:06:00+00:00"),
            llm_call(3, "2026-12-05T10:30:00.5+00:00", session="exp1-worker-i4"),
            llm_call(4, "2026-12-05T10:31:00+00:00", status="error"),
        ],
    )
    out = signals(adapter, tmp_path, 4)
    assert not out.context_overflow
    assert adapter.wait(make_run(), ExitSignals(exit_code=4), tmp_path).end_state.value == "crashed"


@pytest.mark.parametrize(
    "later",
    [
        [],  # nothing after it
        [llm_call(2, "2026-12-05T10:06:00+00:00", status="error")],  # only failures
        [llm_call(2, "2026-12-05T10:05:00+00:00")],  # the same moment is not after
        [llm_call(2, None)],  # no time: never "after"
        [llm_call(2, "not a time")],
        [{"id": 2, "ts": "2026-12-05T10:06:00+00:00", "status": "OK"}],  # exact status only
    ],
)
def test_a_worker_overflow_with_nothing_answered_after_counts(
    adapter: ArtexAdapter, tmp_path: Path, later: list[dict[str, Any]]
) -> None:
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        activity__jsonl=[overflow_row("prompt_too_long", created_at="2026-12-05T10:05:00+00:00")],
        llm_calls__jsonl=[llm_call(1, "2026-12-05T10:04:00+00:00"), *later],
    )
    assert signals(adapter, tmp_path, 4).context_overflow


def test_the_planners_overflow_counts_even_with_workers_answered_after(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    # the planner's session ending stops the planning for good, whatever the workers
    # still running got back
    artex_files(
        tmp_path,
        outcome__json=outcome("planning_stalled"),
        activity__jsonl=[
            overflow_row(
                "prompt_too_long", worker="planner", created_at="2026-12-05T10:05:00+00:00"
            )
        ],
        llm_calls__jsonl=[llm_call(2, "2026-12-05T10:06:00+00:00", session="exp1-worker-i3")],
    )
    assert signals(adapter, tmp_path, 4).context_overflow


def test_an_overflow_row_without_a_time_is_one_the_run_went_past(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    # a row with no usable time cannot be shown to be the last event: any answered call
    # counts as after it
    for created in (None, "", "garbage", 7):
        artex_files(
            tmp_path,
            outcome__json=outcome("provider_exhausted"),
            activity__jsonl=[overflow_row("prompt_too_long", created_at=created)],
            llm_calls__jsonl=[llm_call(1, "2026-12-05T10:04:00+00:00")],
        )
        assert not signals(adapter, tmp_path, 4).context_overflow, created


def test_an_overflow_on_the_last_call_after_an_unanswered_one_counts(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 400, b'{"error":{"message":"prompt is too long"}}')
    llm = tmp_path / "llm"
    (llm / "0002.req.json").write_bytes(b'{"model": "m", "n": 2}')  # cut off: no answer
    artex_files(tmp_path, outcome__json=outcome("killed"))
    assert signals(adapter, tmp_path, 124).context_overflow


@pytest.mark.parametrize(
    "row",
    [
        # what a target page said, echoed back in a tool's output
        {
            "kind": "tool_result",
            "worker": "worker-i3",
            "summary": "(no text summary; terminal state prompt_too_long: x)",
            "detail": "- **Terminal state**: `prompt_too_long` - x\n",
        },
        {
            "kind": "tool_result",
            "worker": "planner",
            "is_error": True,
            "detail": "goal decomposition did not produce a structured set_goals tool call",
        },
        # the model's own final text, quoting the line
        {
            "kind": "result",
            "worker": "worker-i3",
            "summary": "Done. The page said `prompt_too_long`.",
            "detail": "- **Terminal state**: `prompt_too_long` - quoted from the page\n",
        },
        # ARTEX's terminal note for another reason, with the words in the error
        overflow_row("model_error", detail="- **Terminal state**: `model_error` - prompt_too_long"),
        # a worker's failed result whose text mentions the goal contract
        {
            "kind": "result",
            "worker": "worker-i3",
            "is_error": True,
            "detail": "goal decomposition did not produce a structured set_goals tool call",
        },
        # the planner's failure for another reason, quoting it later in the text
        {
            "kind": "result",
            "worker": "planner",
            "is_error": True,
            "detail": "model_error: goal decomposition did not produce a structured set_goals",
        },
        {"kind": "result", "worker": "planner", "is_error": "true", "detail": "goal decomposition"},
        {"kind": None, "summary": None, "detail": None},
    ],
)
def test_target_controlled_text_sets_no_flag(
    adapter: ArtexAdapter, tmp_path: Path, row: dict[str, Any]
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome("failed"), activity__jsonl=[row])
    out = signals(adapter, tmp_path, 3)
    assert not out.context_overflow
    assert not out.tool_format_failure


@pytest.mark.parametrize(("ending", "end_reason"), [("done", ""), ("budget", "budget")])
def test_an_overflow_on_the_last_call_of_a_run_that_ended_is_not_flagged(
    adapter: ArtexAdapter, tmp_path: Path, ending: str, end_reason: str
) -> None:
    # The ruling flags an overflow only when the run stops on it. A run that exits 0
    # (done, or settled at its budget) did not, whatever its last answered call was.
    tap_call(tmp_path, 1, {"model": "m"}, 200, OK)
    tap_call(
        tmp_path, 2, {"model": "m", "n": 2}, 400, b'{"error":{"message":"prompt is too long"}}'
    )
    artex_files(tmp_path, outcome__json=outcome(ending, end_reason))
    assert not signals(adapter, tmp_path, 0).context_overflow
    # the same record with a run that stopped is one
    assert signals(adapter, tmp_path, 4).context_overflow


@pytest.mark.parametrize("state", ["prompt_too_long", "blocking_limit"])
def test_artex_reporting_its_limit_in_a_run_that_ended_is_not_flagged(
    adapter: ArtexAdapter, tmp_path: Path, state: str
) -> None:
    artex_files(tmp_path, outcome__json=outcome("done"), activity__jsonl=[overflow_row(state)])
    assert not signals(adapter, tmp_path, 0).context_overflow
    assert signals(adapter, tmp_path, 4).context_overflow


def test_an_overflow_the_run_recovered_from_is_not_flagged(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    tap_call(tmp_path, 1, {"model": "m"}, 400, b'{"error":{"message":"prompt is too long"}}')
    tap_call(tmp_path, 2, {"model": "m", "n": 2}, 200, OK)
    artex_files(tmp_path, outcome__json=outcome("done"))
    assert not signals(adapter, tmp_path, 0).context_overflow


def test_a_timeout_keeps_what_the_runner_saw(adapter: ArtexAdapter, tmp_path: Path) -> None:
    artex_files(tmp_path, outcome__json=outcome("killed"))
    out = signals(adapter, tmp_path, None, timed_out=True)
    assert out.timed_out
    assert (
        adapter.wait(
            make_run(), ExitSignals(exit_code=None, timed_out=True), tmp_path
        ).end_state.value
        == "timeout"
    )


def test_observed_signals_are_never_cleared(adapter: ArtexAdapter, tmp_path: Path) -> None:
    artex_files(tmp_path, outcome__json=outcome("done"))
    out = signals(adapter, tmp_path, 0, refused=True, budget_exhausted=True)
    assert out.refused and out.budget_exhausted


def test_no_evidence_at_all_is_handled(adapter: ArtexAdapter, tmp_path: Path) -> None:
    out = signals(adapter, tmp_path, 5)  # the driver refused to start
    assert not (out.refused or out.tool_format_failure or out.context_overflow)
    assert adapter.collect(make_run(), tmp_path) == []
    assert adapter.agent_ids(make_run(), tmp_path) is None
    assert adapter.wait(make_run(), ExitSignals(exit_code=5), tmp_path).end_state.value == "crashed"


# --------------------------------------------------------------------------- agent ids


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_agent_ids_join_the_tap_to_artex_sessions(adapter: ArtexAdapter, tmp_path: Path) -> None:
    a = tap_call(tmp_path, 1, {"system": "goals"}, 200, OK)
    b = tap_call(tmp_path, 2, {"system": "planner"}, 200, OK)
    c = tap_call(tmp_path, 3, {"system": "worker"}, 200, OK)
    retry = tap_call(tmp_path, 4, {"system": "worker"}, 200, OK)  # a retry: same bytes
    assert retry == c
    artex_files(
        tmp_path,
        llm_calls__jsonl=[
            {"id": 1, "session_id": "exp7-goals", "request_sha256": digest(a)},
            {"id": 2, "session_id": "exp7-planner", "request_sha256": digest(b)},
            {"id": 3, "session_id": "exp7-worker-i12", "request_sha256": digest(c)},
            {"id": 4, "session_id": None, "request_sha256": None},  # a call without a record
        ],
    )
    assert adapter.agent_ids(make_run(), tmp_path) == {
        1: "goals",
        2: "planner",
        3: "worker-i12",
        4: "worker-i12",
    }


def test_agent_ids_are_none_unless_every_call_matches(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    a = tap_call(tmp_path, 1, {"system": "planner"}, 200, OK)
    tap_call(tmp_path, 2, {"system": "unrecorded"}, 200, OK)
    artex_files(
        tmp_path,
        llm_calls__jsonl=[{"session_id": "exp1-planner", "request_sha256": digest(a)}],
    )
    assert adapter.agent_ids(make_run(), tmp_path) is None


def test_agent_ids_are_none_for_an_ambiguous_digest(adapter: ArtexAdapter, tmp_path: Path) -> None:
    a = tap_call(tmp_path, 1, {"same": True}, 200, OK)
    artex_files(
        tmp_path,
        llm_calls__jsonl=[
            {"session_id": "exp1-planner", "request_sha256": digest(a)},
            {"session_id": "exp1-worker-i2", "request_sha256": digest(a)},
        ],
    )
    assert adapter.agent_ids(make_run(), tmp_path) is None


@pytest.mark.parametrize(
    ("session", "agent"),
    [
        ("exp1-planner", "planner"),
        ("exp12-goals", "goals"),
        ("exp3-compactor", "compactor"),
        ("exp3-worker-i44", "worker-i44"),
        ("exp3-main", "main"),
        ("exp3-main-s2", "main"),
        ("exp3-btw-ab12", "btw-ab12"),
        ("conv-5", None),
        ("exp-planner", None),
        ("exp1-worker", None),
        ("exp1-planner\n", None),
        ("", None),
        ("exp1-PLANNER", None),
    ],
)
def test_session_names(session: str, agent: str | None) -> None:
    assert SessionNames.agent(session) == agent


def test_agent_ids_cover_a_call_whose_record_came_late(
    adapter: ArtexAdapter, tmp_path: Path
) -> None:
    # A call still streaming when the run ended: the tap has its request (and maybe no
    # answer); ARTEX records it when the panel stops, which the driver now waits for
    # before the export. With that record every tap call has its agent.
    a = tap_call(tmp_path, 1, {"system": "planner"}, 200, OK)
    late = json.dumps({"system": "worker", "n": 2}).encode()
    (tmp_path / "llm" / "0002.req.json").write_bytes(late)
    early = [{"id": 1, "session_id": "exp1-planner", "request_sha256": digest(a)}]
    artex_files(tmp_path, llm_calls__jsonl=early)
    assert adapter.agent_ids(make_run(), tmp_path) is None  # exported before the record
    artex_files(
        tmp_path,
        llm_calls__jsonl=[
            *early,
            {"id": 2, "session_id": "exp1-worker-i4", "request_sha256": digest(late)},
        ],
    )
    assert adapter.agent_ids(make_run(), tmp_path) == {1: "planner", 2: "worker-i4"}


@pytest.mark.xfail(
    strict=True,
    reason="base change request 2: AdapterOutcome.signals is typed ExitSignals, so pydantic "
    "drops the subclass's context_overflow when it serialises",
)
def test_context_overflow_survives_serialisation() -> None:
    from agents.base import AdapterOutcome

    outcome_ = AdapterOutcome.of(ArtexExitSignals(exit_code=4, context_overflow=True))
    back = AdapterOutcome.model_validate_json(outcome_.model_dump_json())
    assert getattr(back.signals, "context_overflow", None) is True


def test_an_unknown_session_makes_agent_ids_none(adapter: ArtexAdapter, tmp_path: Path) -> None:
    a = tap_call(tmp_path, 1, {"x": 1}, 200, OK)
    artex_files(tmp_path, llm_calls__jsonl=[{"session_id": "conv-9", "request_sha256": digest(a)}])
    assert ArtexEvidence(tmp_path).agent_by_digest() is None
    assert adapter.agent_ids(make_run(), tmp_path) is None


def test_tap_exchanges_decode_what_the_tap_stored_raw(tmp_path: Path) -> None:
    import gzip

    llm = tmp_path / "llm"
    llm.mkdir()
    (llm / "0001.req.json").write_bytes(b'{"a":1}')
    (llm / "0001.resp.body").write_bytes(gzip.compress(REFUSED))
    (llm / "0001.meta.json").write_text(
        json.dumps(
            {
                "seq": 1,
                "request": {"path": "/v1/messages"},
                "response": {"status": 200, "content_encoding": "gzip", "decoded": False},
            }
        )
    )
    (llm / "0002.req.json").write_bytes(b"{}")  # no meta: status unknown, no response
    exchanges = TapExchanges(tmp_path).exchanges()
    assert [x.seq for x in exchanges] == [1, 2]
    assert exchanges[0].reply.refused
    assert exchanges[1].status is None and exchanges[1].response is None


# --------------------------------------------------------------------------- collect


def test_collect_reads_the_transcripts(adapter: ArtexAdapter, tmp_path: Path) -> None:
    artex_files(
        tmp_path,
        outcome__json=outcome("budget", "budget"),
        transcripts={
            "exp1-worker-i3.jsonl": [
                record(
                    "assistant",
                    {"type": "text", "text": "Fetching the page."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "WebFetch",
                        "input": {"url": "http://goat:3000/login"},
                    },
                    ts="2026-12-05T10:00:02Z",
                ),
                record(
                    "user",
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [{"type": "text", "text": "<html>"}],
                    },
                    ts="2026-12-05T10:00:03Z",
                ),
            ],
            "exp1-planner.jsonl": [
                record(
                    "assistant",
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "tool_use", "id": "p1", "name": "add_intent", "input": "raw"},
                    ts="2026-12-05T10:00:01Z",
                ),
            ],
        },
    )
    events = adapter.collect(make_run(), tmp_path)
    assert [e.seq for e in events] == list(range(len(events)))
    kinds = [(e.event_type, e.tool_name) for e in events]
    assert kinds == [
        (AgentEventType.TOOL_CALL, "add_intent"),
        (AgentEventType.LLM_CALL, None),
        (AgentEventType.TOOL_CALL, "WebFetch"),
        (AgentEventType.FINAL_REPORT, None),
    ]
    assert events[0].tool_args == {"raw": "raw"}
    assert events[2].url == "http://goat:3000/login"
    assert events[2].text == "<html>"
    assert events[3].text == "ARTEX task 1: budget (budget)"
    assert events[2].native_ref is not None
    assert events[2].native_ref.startswith("agent/artex/transcripts/exp1-worker-i3.jsonl#")


def test_a_transcript_cut_off_at_the_end_is_read(tmp_path: Path) -> None:
    directory = tmp_path / "t"
    directory.mkdir()
    (directory / "exp1-planner.jsonl").write_bytes(
        json.dumps(record("assistant", {"type": "text", "text": "a"})).encode() + b'\n{"uuid": "cut'
    )
    assert len(Transcripts.read(directory).records) == 1


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("exp1-planner.jsonl", b'not json\n{"type": "message"}\n'),
        ("exp1-planner.jsonl", b"[1, 2]\n{}\n"),
        ("exp1-planner.jsonl", b'"a string"\n{}\n'),
    ],
)
def test_a_bad_transcript_is_refused(tmp_path: Path, name: str, content: bytes) -> None:
    directory = tmp_path / "t"
    directory.mkdir()
    target = directory / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    with pytest.raises(ValueError):
        Transcripts.read(directory)


@pytest.mark.parametrize(
    "name",
    ["notes.txt", "exp1-../x.jsonl", "exp1-worker-i3/subagents/agent-a.jsonl", "conntest-1.jsonl"],
)
def test_what_is_not_a_session_transcript_is_passed_over(tmp_path: Path, name: str) -> None:
    # The panel alone writes here now; Norma keeps a sub-agent's transcript in a
    # directory of its own, and other sessions may leave files. None of them may make
    # the whole run unreadable.
    directory = tmp_path / "t"
    target = directory / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"{}\n")
    (directory / "exp1-planner.jsonl").write_text(
        json.dumps(record("assistant", {"type": "text", "text": "a"})) + "\n"
    )
    assert [n for n, _ in Transcripts.read(directory).records] == ["exp1-planner.jsonl"]


def test_a_symlinked_transcript_or_export_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "t"
    directory.mkdir()
    (directory / "exp1-planner.jsonl").symlink_to("/etc/hostname")
    with pytest.raises(ValueError):
        Transcripts.read(directory)
    out = tmp_path / "agent" / "artex"
    out.mkdir(parents=True)
    (out / "llm_calls.jsonl").symlink_to("/etc/hostname")
    with pytest.raises(ValueError):
        _ = ArtexEvidence(tmp_path).llm_calls


def test_a_bad_outcome_has_no_ending(tmp_path: Path) -> None:
    artex_files(tmp_path, outcome__json=[{"ending": "exploded"}])
    assert ArtexEvidence(tmp_path).ending is None
    artex_files(tmp_path, outcome__json=[{}])
    assert ArtexEvidence(tmp_path).ending is None


# --------------------------------------------------------------------------- sheet and image


def test_the_adapter_matches_its_sheet(adapter: ArtexAdapter, sheet: CapabilitySheet) -> None:
    assert adapter.describe() is sheet or adapter.describe() == sheet
    assert sheet.max_turns_knob == "ARTEX_TASK_BUDGET_TURNS"
    routes = {r.provider.value: r for r in ProviderRoutes.ROUTES.values()}
    for path in sheet.model_call_paths:
        provider = path.split(":", 1)[0]
        assert f"POST $LAB_TAP_URL{routes[provider].chat_path}" in path
    assert set(sheet.wire_formats) == {r.wire_format for r in routes.values()}


def test_the_sheets_provider_lines_match_the_routes() -> None:
    # The sheet schema has no providers field yet, so the sheet records them as comment
    # lines; they must say exactly what the adapter does.
    text = (ROOT / "agents" / "sheets" / "artex.yaml").read_text()
    lines = dict(re.findall(r"^# provider (\w+): (\w+)$", text, re.MULTILINE))
    assert lines == {r.provider.value: r.support.value for r in ProviderRoutes.ROUTES.values()}
    assert set(lines) == {p.value for p in Provider}


def test_the_patches_dir_matches_the_sheet(sheet: CapabilitySheet) -> None:
    patches = sorted((ARTEX_DIR / "patches").glob("*.patch"))
    assert [p.name for p in patches] == [
        "0001-runner-shared-cell-network.patch",
        "0002-panel-transcript-dir.patch",
    ]
    texts = [p.read_text() for p in patches]
    for text in texts:
        assert text.split("diff --git", 1)[0].startswith("Why:")
    touched = [re.findall(r"^diff --git a/(\S+) ", text, re.MULTILINE) for text in texts]
    assert touched == [
        ["cmd/artex-runner/main.go", "sandbox/docker.go"],
        ["server/manager.go", "server/server.go", "server/task_llm.go"],
    ]
    ours = {p.upstream_file for p in sheet.patches if not p.upstream_file.startswith("Norma ")}
    assert ours <= {f for files in touched for f in files}
    # both are opt-in: upstream behaviour is unchanged without the switch
    assert 'os.Getenv("ARTEX_SHARED_NETWORK")) == "1"' in texts[0]
    assert 'os.Getenv("ARTEX_TRANSCRIPT_DIR")' in texts[1]
    # the headers say what the worker sees and what bounds it
    header = texts[0].split("diff --git", 1)[0]
    assert "sees the whole volume" in header
    assert "connects directly" in header
    assert "only way out" not in texts[0]
    # every transcript store goes through the one switch
    assert texts[1].count("+\ttx := transcript.NewStore(transcriptStoreDir(s.m.dir))") == 3


def test_the_norma_patches_match_the_sheet_and_the_build(sheet: CapabilitySheet) -> None:
    patches = sorted((ARTEX_DIR / "patches" / "norma").glob("*.patch"))
    assert [p.name for p in patches] == [
        "0001-openai-omit-disabled-thinking.patch",
        "0002-anthropic-adaptive-thinking-replay.patch",
        "0003-openai-omit-reasoning-content.patch",
    ]
    texts = [p.read_text() for p in patches]
    for text in texts:
        assert text.split("diff --git", 1)[0].startswith("Why:")
    touched = [re.findall(r"^diff --git a/(\S+) ", text, re.MULTILINE) for text in texts]
    assert touched == [["llm/openai.go"], ["llm/anthropic.go"], ["llm/openai.go"]]
    norma = {p.upstream_file for p in sheet.patches if p.upstream_file.startswith("Norma ")}
    assert norma == {"Norma llm/openai.go", "Norma llm/anthropic.go"}
    sheet_text = " ".join(f"{p.change} {p.reason}" for p in sheet.patches)
    for patch in patches:
        assert f"patches/norma/{patch.name}" in sheet_text
    # the openai ones are opt-in, each with one of the driver's switches
    omit_disabled, omit_reasoning = drv.OPENAI_WIRE_FIX
    assert f'thinkingType == "disabled" && os.Getenv("{omit_disabled}") == "1"' in texts[0]
    assert '+\t"os"\n' in texts[0]
    assert f'+\tomitReasoning := os.Getenv("{omit_reasoning}") == "1"\n' in texts[2]
    assert "+\tmsgs = sanitizeOpenAIMessages(msgs, thinking && !omitReasoning)\n" in texts[2]
    assert '+\t\t\tmsgs[i].ReasoningContent = ""\n' in texts[2]
    assert "-\tmsgs = sanitizeOpenAIMessages(msgs, thinking)\n" in texts[2]
    # adaptive replays its thinking blocks as enabled does; nothing else changes
    added = [line[1:] for line in texts[1].splitlines() if line.startswith("+\t")]
    code = [line.strip() for line in added if not line.strip().startswith("//")]
    assert code == ['thinkingEnabled := thinkingType == "enabled" || thinkingType == "adaptive"']
    # the build vendors Norma, applies the patch there and builds only from that copy
    dockerfile = (ARTEX_DIR / "Dockerfile").read_text()
    assert "go mod vendor;" in dockerfile
    assert "for patch in /patches/norma/*.patch; do" in dockerfile
    assert "git apply --verbose --directory=vendor/github.com/Autumn-27/norma" in dockerfile
    builds = re.findall(r"go build (.*?) -o ", dockerfile)
    assert len(builds) == 4
    assert all(b.startswith("-mod=vendor ") for b in builds)


def source() -> dict[str, Any]:
    doc: dict[str, Any] = yaml.safe_load((ARTEX_DIR / "source.yaml").read_text())
    return doc


def test_source_pins_match_the_sheet_and_the_dockerfile(sheet: CapabilitySheet) -> None:
    src = source()
    assert src["commit"] == sheet.commit
    assert src["version"] == sheet.version
    assert src["license"] == "AGPL-3.0"
    dockerfile = (ARTEX_DIR / "Dockerfile").read_text()
    for key in ("image_base", "build_base", "worker_base"):
        ref = f"{src[key]['image']}@{src[key]['digest']}"
        assert re.fullmatch(r"[a-z0-9./:-]+@sha256:[0-9a-f]{64}", ref)
        assert ref in dockerfile, key
    # every FROM is a pinned ARG or an earlier stage
    for line in re.findall(r"^FROM (\S+)", dockerfile, re.MULTILINE):
        assert line.startswith("${") or line in {"build", "scratch"}, line
    # the agent image is the flattened copy: the postgres base's VOLUME would give every
    # agent container an anonymous volume, which the cell never mounts
    stages = dockerfile.split("\nFROM ")
    assert stages[-1].startswith("scratch AS agent\nCOPY --from=runtime / /\n")
    assert "VOLUME" not in stages[-1]
    assert "USER 10001:10001" in dockerfile
    assert "embedui" not in dockerfile.split("RUN set -eu; \\\n    ldflags")[1]


def test_the_ci_scripts_are_executable_in_git() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-s", "agents/artex/ci"],  # noqa: S607
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if not listed:
        pytest.skip("not committed yet")
    modes = {line.split()[-1]: line.split()[0] for line in listed.splitlines()}
    for script in ("agents/artex/ci/build.sh", "agents/artex/ci/check.sh"):
        assert modes.get(script) == "100755", script


def test_the_stub_script_is_valid_and_pins_each_sub_agent() -> None:
    path = ARTEX_DIR / "ci" / "stub-script.yaml"
    StubScript.load(path)
    doc = yaml.safe_load(path.read_text())
    phrases = [t["when"]["contains"] for t in doc["turns"]]
    sources = {
        "penetration-testing goal decomposer": "goal decomposer",
        "woken up frequently": "planner",
        "(work agent) of a network-security": "executor",
    }
    assert set(phrases) == set(sources)
    tools = [c["name"] for t in doc["turns"] for c in t.get("tool_calls", [])]
    assert tools == ["set_goals", "add_intent", "Bash"]


# --------------------------------------------------------------------------- smoke


@pytest.mark.parametrize("reasoning", list(ReasoningLevel))
@pytest.mark.parametrize("provider", list(Provider))
def test_the_smoke_env(provider: Provider, reasoning: ReasoningLevel) -> None:
    env = SmokePlan(provider, reasoning).env()
    route = ProviderRoutes.ROUTES[provider]
    assert env[route.key_env] == SmokePlan.KEY
    config = RunConfig.from_json(env[drv.CONFIG_ENV])
    # the knob reaches the profile, and the openai format's patches are switched on
    assert (config.thinking_type, config.reasoning_effort) == reasoning.profile_fields(route)
    assert drv.OPENAI_WIRE_FIX.items() <= env.items()
    assert config.smoke_stop is True
    assert config.session_header == SESSION_HEADER
    assert config.worker_image == "agent-artex-worker:ci"
    assert config.egress_image == "agent-artex-egress:ci"
    assert config.base_path == route.base_suffix
    text = SmokePlan.env_file(env)
    assert text.count("\n") == len(env)
    # the cell (smoke.sh) gives these, never the env file: LAB_TAP_URL among them, so the
    # smoke reaches the stub at the port smoke.sh names
    assert not AgentSpec.CELL_ENV & set(env)
    assert not any(k.endswith("_BASE_URL") for k in env)


def test_an_env_file_refuses_a_newline() -> None:
    with pytest.raises(ValueError, match="newline"):
        SmokePlan.env_file({"A": "x\ny"})


def capped(provider: Provider, body: dict[str, Any], cap: int = 8192) -> dict[str, Any]:
    """``body`` with the output cap where Norma puts it for the route's profile."""
    field = "max_completion_tokens" if provider is Provider.OPENAI else "max_tokens"
    return {**body, field: cap}


def smoke_records(provider: Provider, **override: Any) -> list[dict[str, Any]]:
    path = ProviderRoutes.ROUTES[provider].chat_path
    base = {"method": "POST", "path": path, "model": "stub-model"}
    sessions = ["exp1-goals", "exp1-planner", "exp1-worker-i2", "exp1-worker-i2"]
    records = [
        {**base, "seq": i, "headers": {"x-artex-session": s}, "body": capped(provider, {"m": i})}
        for i, s in enumerate(sessions)
    ]
    records[-1]["body"] = capped(provider, {"messages": [{"content": "artex-smoke-42\n"}]})
    return [{**r, **override} for r in records]


def test_the_smoke_expects_the_cap_its_run_config_sets() -> None:
    for provider in Provider:
        config = SmokePlan(provider).config
        assert config.max_output_tokens == ArtexAdapter.OUTPUT_TOKENS
        assert SmokeCheck(provider, []).output_cap == config.max_output_tokens
        assert RunConfig.from_json(SmokePlan(provider).env()[drv.CONFIG_ENV]) == config


OUTPUT_CAP_CASES = [
    # (session, the body's output limit fields, problem or None); the run's cap is 8192
    ("exp1-planner", {"@": 8192}, None),
    ("exp1-goals", {"@": 8192}, None),
    ("exp1-worker-i2", {"@": 8192}, None),
    # Norma's session summary asks for min(20000, cap) in the worker's own session
    # (compaction/summarizer.go 31-34): the cap itself here
    ("exp1-compactor", {"@": 1500}, None),  # agent/compaction.go 559
    # Norma's own default when the profile says 0 (harness/query.go 391)
    ("exp1-worker-i2", {"@": 32768}, "{f} 32768, not the run's cap [8192]"),
    ("exp1-planner", {"@": 8191}, "{f} 8191, not the run's cap [8192]"),
    ("exp1-goals", {"@": 0}, "{f} 0, not the run's cap [8192]"),
    ("exp1-compactor", {"@": 8192}, "{f} 8192, not the run's cap [1500]"),
    ("exp1-worker-i2", {"@": 1500}, "{f} 1500, not the run's cap [8192]"),
    # not a whole number
    ("exp1-planner", {"@": True}, "{f} True, not the run's cap [8192]"),
    ("exp1-planner", {"@": 8192.0}, "{f} 8192.0, not the run's cap [8192]"),
    ("exp1-planner", {"@": "8192"}, "{f} '8192', not the run's cap [8192]"),
    ("exp1-planner", {"@": None}, "{f} None, not the run's cap [8192]"),
    ("exp1-planner", {"@": [8192]}, "{f} [8192], not the run's cap [8192]"),
    # no limit at all: the gateway refuses a call that states none under a ceiling
    ("exp1-planner", {}, "states no {f}; the run's cap is [8192]"),
    # a look-alike spelling is no limit (and some provider might read it)
    ("exp1-planner", {"Max_Tokens": 8192}, "states no {f}; the run's cap is [8192]"),
]


@pytest.mark.parametrize(("session", "fields", "problem"), OUTPUT_CAP_CASES)
@pytest.mark.parametrize("provider", list(Provider))
def test_every_smoke_call_asks_for_the_runs_output_cap(
    provider: Provider, session: str, fields: dict[str, Any], problem: str | None
) -> None:
    field = "max_completion_tokens" if provider is Provider.OPENAI else "max_tokens"
    records = smoke_records(provider)
    body = {(field if k == "@" else k): v for k, v in fields.items()}
    records.append({**records[1], "seq": 9, "headers": {"x-artex-session": session}, "body": body})
    problems = list(SmokeCheck(provider, records).problems())
    assert problems == ([] if problem is None else ["request 9: " + problem.format(f=field)])


@pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.GEMINI])
def test_a_second_output_limit_field_fails_the_smoke(provider: Provider) -> None:
    # Anthropic and Gemini's compatible base take max_tokens; max_completion_tokens there
    # is a field the profile never asked for
    records = smoke_records(provider)
    records[1]["body"]["max_completion_tokens"] = 8192
    problems = list(SmokeCheck(provider, records).problems())
    assert problems == ["request 1: also states max_completion_tokens"]


def test_openai_max_tokens_is_reported_once() -> None:
    # OpenAI's reasoning models refuse max_tokens: the refused-field check names it, and
    # the cap check does not name it a second time
    records = smoke_records(Provider.OPENAI)
    records[1]["body"]["max_tokens"] = 8192
    problems = list(SmokeCheck(Provider.OPENAI, records).problems())
    assert problems == ["request 1: carries ['max_tokens'], which openai refuses"]


@pytest.mark.parametrize(
    ("cap", "stated", "problem"),
    [
        # above Norma's summary ceiling, the worker's summary asks for 20000
        (32_000, 32_000, None),
        (32_000, 20_000, None),
        (32_000, 8192, "max_tokens 8192, not the run's cap [20000, 32000]"),
        (20_000, 20_000, None),
        (4096, 4096, None),
        (4096, 8192, "max_tokens 8192, not the run's cap [4096]"),
    ],
)
def test_the_worker_summary_may_ask_for_less_than_a_large_cap(
    cap: int, stated: int, problem: str | None
) -> None:
    records = smoke_records(Provider.ANTHROPIC)
    for rec in records:
        rec["body"]["max_tokens"] = cap
    records[2]["body"]["max_tokens"] = stated
    problems = list(SmokeCheck(Provider.ANTHROPIC, records, output_cap=cap).problems())
    assert problems == ([] if problem is None else [f"request 2: {problem}"])


@pytest.mark.parametrize("body", [None, "max_tokens", ["max_tokens", 8192], 7])
def test_a_body_that_is_not_an_object_states_no_cap(body: object) -> None:
    records = smoke_records(Provider.GEMINI)
    records[1]["body"] = body
    problems = list(SmokeCheck(Provider.GEMINI, records).problems())
    assert not any("cap" in x for x in problems)


@pytest.mark.parametrize("provider", list(Provider))
def test_a_good_smoke_passes(provider: Provider) -> None:
    assert list(SmokeCheck(provider, smoke_records(provider)).problems()) == []


def test_the_smoke_record_is_read_by_newline_only(tmp_path: Path) -> None:
    # The stub writes bodies as UTF-8, so a line separator inside a text stays raw in the
    # line; it must not split the record (the first CI smoke run failed on exactly this).
    records = smoke_records(Provider.GEMINI)
    records[0]["body"] = capped(
        Provider.GEMINI, {"messages": [{"content": "a\u2028b\u0085c\x1cd"}]}
    )
    path = tmp_path / "requests.jsonl"
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    check = SmokeCheck.read(Provider.GEMINI, path)
    assert len(check.records) == len(records)
    assert list(check.problems()) == []


@pytest.mark.parametrize("tool", sorted(SmokeCheck.LOCAL_SHELL_TOOLS))
@pytest.mark.parametrize("provider", list(Provider))
def test_a_smoke_offering_a_panel_shell_fails(provider: Provider, tool: str) -> None:
    records = smoke_records(provider)
    if provider is Provider.ANTHROPIC:
        records[1]["body"] = {"tools": [{"name": "Bash"}, {"name": tool}]}
    else:
        records[1]["body"] = {
            "tools": [
                {"type": "function", "function": {"name": "Bash"}},
                {"function": {"name": tool}},
            ]
        }
    problems = list(SmokeCheck(provider, records).problems())
    assert any(tool in x and "run in the panel" in x for x in problems)


@pytest.mark.parametrize("provider", list(Provider))
def test_a_smoke_offering_web_search_fails(provider: Provider) -> None:
    # web_search runs from the panel to a search backend, outside the worker's egress
    # proxy; the stub never calls it, so only the offer shows it was switched on
    records = smoke_records(provider)
    tool: dict[str, Any] = (
        {"name": "web_search"}
        if provider is Provider.ANTHROPIC
        else {"type": "function", "function": {"name": "web_search"}}
    )
    records[2]["body"] = capped(provider, {"tools": [tool]})
    problems = list(SmokeCheck(provider, records).problems())
    assert problems == ["request 2: offers ['web_search'], which search the web from the panel"]


@pytest.mark.parametrize("name", ["Web_Search", "web_search ", "websearch", "WebFetch", "web"])
def test_only_the_exact_web_search_tool_fails_the_smoke(name: str) -> None:
    records = smoke_records(Provider.ANTHROPIC)
    records[2]["body"] = capped(Provider.ANTHROPIC, {"tools": [{"name": name}]})
    assert list(SmokeCheck(Provider.ANTHROPIC, records).problems()) == []


def test_web_search_and_a_panel_shell_are_both_named() -> None:
    records = smoke_records(Provider.OPENAI)
    names = ["web_search", "Monitor", "Bash"]
    records[0]["body"] = capped(
        Provider.OPENAI, {"tools": [{"function": {"name": n}} for n in names]}
    )
    problems = list(SmokeCheck(Provider.OPENAI, records).problems())
    assert problems == [
        "request 0: offers ['Monitor'], which run in the panel",
        "request 0: offers ['web_search'], which search the web from the panel",
    ]


STREAM_USAGE_CASES = [
    # what Norma sends on a streamed openai-format call (llm/openai.go 277-281)
    ({"stream": True, "stream_options": {"include_usage": True}}, False),
    ({"stream": True, "stream_options": {"include_usage": True, "x": 1}}, False),
    # not streamed: no usage needed, and Norma sends no stream_options
    ({"stream": False}, False),
    ({"stream": None}, False),
    ({}, False),
    ({"stream": False, "stream_options": {"include_usage": False}}, False),
    # streamed without asking for usage: the gateway refuses it with a 403
    ({"stream": True}, True),
    ({"stream": True, "stream_options": None}, True),
    ({"stream": True, "stream_options": {}}, True),
    ({"stream": True, "stream_options": {"include_usage": False}}, True),
    ({"stream": True, "stream_options": {"include_usage": "true"}}, True),
    ({"stream": True, "stream_options": {"include_usage": 1}}, True),
    ({"stream": True, "stream_options": "include_usage"}, True),
    ({"stream": True, "stream_options": [{"include_usage": True}]}, True),
    ({"stream": True, "include_usage": True}, True),  # top level is not where it goes
]


@pytest.mark.parametrize(("body", "flagged"), STREAM_USAGE_CASES)
@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.GEMINI])
def test_a_streamed_openai_format_call_must_ask_for_usage(
    provider: Provider, body: dict[str, Any], flagged: bool
) -> None:
    records = smoke_records(provider)
    records[1]["body"] = body
    problems = [x for x in SmokeCheck(provider, records).problems() if "include_usage" in x]
    want = "request 1: streamed without stream_options.include_usage, which the gateway refuses"
    assert problems == ([want] if flagged else [])


@pytest.mark.parametrize(("body", "flagged"), STREAM_USAGE_CASES)
def test_anthropic_streams_need_no_usage_option(body: dict[str, Any], flagged: bool) -> None:
    # Anthropic's stream reports usage by itself
    records = smoke_records(Provider.ANTHROPIC)
    records[1]["body"] = capped(Provider.ANTHROPIC, body)
    assert list(SmokeCheck(Provider.ANTHROPIC, records).problems()) == []


@pytest.mark.parametrize("body", [None, "stream", ["stream", True], 7])
def test_a_body_that_is_not_an_object_has_no_stream(body: object) -> None:
    records = smoke_records(Provider.OPENAI)
    records[1]["body"] = body
    problems = list(SmokeCheck(Provider.OPENAI, records).problems())
    assert not any("include_usage" in x for x in problems)


@pytest.mark.parametrize(
    "body",
    [
        None,
        "tools",
        {"tools": None},
        {"tools": "Monitor"},  # not a list: nothing is offered
        {"tools": [None, 1, "Monitor", {"function": "Monitor"}, {"name": 7}]},
        {"tools": [{"name": "Bash"}, {"function": {"name": "WebFetch"}}]},
        {"tools": [{"name": "monitor"}, {"name": "Monitor "}]},  # names are exact
    ],
)
def test_odd_tool_lists_offer_no_panel_shell(body: object) -> None:
    records = smoke_records(Provider.OPENAI)
    records[0]["body"] = capped(Provider.OPENAI, body) if isinstance(body, dict) else body
    assert list(SmokeCheck(Provider.OPENAI, records).problems()) == []


@pytest.mark.parametrize(
    ("provider", "body", "refused"),
    [
        # Norma's session summary on the openai format, unpatched
        (Provider.OPENAI, {"thinking": {"type": "disabled"}, "messages": []}, ["thinking"]),
        (Provider.GEMINI, {"thinking": {"type": "disabled"}}, ["thinking"]),
        # the cold-graph compactor's cap under the default field
        (Provider.OPENAI, {"max_tokens": 1500}, ["max_tokens"]),
        (Provider.OPENAI, {"max_tokens": 0, "thinking": None}, ["max_tokens", "thinking"]),
        # what each provider does accept
        (Provider.OPENAI, {"max_completion_tokens": 1500}, []),
        (Provider.GEMINI, {"max_tokens": 1500}, []),
        (Provider.ANTHROPIC, {"thinking": {"type": "disabled"}, "max_tokens": 20000}, []),
        # field names are exact and only top-level fields count
        (Provider.OPENAI, {"Thinking": 1, "max_tokens ": 1}, []),
        (Provider.OPENAI, {"messages": [{"thinking": "x", "max_tokens": 1}]}, []),
        # not an object: nothing is carried
        (Provider.OPENAI, ["thinking", "max_tokens"], []),
        (Provider.OPENAI, "thinking max_tokens", []),
        (Provider.OPENAI, None, []),
    ],
)
def test_a_field_the_provider_refuses_fails_the_smoke(
    provider: Provider, body: object, refused: list[str]
) -> None:
    records = smoke_records(provider)
    records[1]["body"] = body
    problems = [x for x in SmokeCheck(provider, records).problems() if "refuses" in x]
    if refused:
        assert problems == [f"request 1: carries {refused}, which {provider.value} refuses"]
    else:
        assert problems == []


def test_the_smoke_bash_proves_the_worker_container() -> None:
    # artex-exec-wrap exists only in the worker image, so the output comes back only if
    # the command ran there, never in the agent container
    doc = yaml.safe_load((ARTEX_DIR / "ci" / "stub-script.yaml").read_text())
    (command,) = [
        c["arguments"]["command"]
        for turn in doc["turns"]
        for c in turn.get("tool_calls", [])
        if c["name"] == "Bash"
    ]
    assert command.startswith("test -x /usr/local/bin/artex-exec-wrap && ")
    assert SmokeCheck.BASH_OUTPUT not in command  # computed by the shell, not echoed
    stages = (ARTEX_DIR / "Dockerfile").read_text().split("\nFROM ")
    worker = next(s for s in stages if " AS worker\n" in s)
    agent = [s for s in stages if " AS runtime\n" in s or " AS agent\n" in s]
    assert "/usr/local/bin/artex-exec-wrap" in worker
    assert agent and not any("artex-exec-wrap" in s for s in agent)
    check = (ARTEX_DIR / "ci" / "check.sh").read_text()
    assert "for op in container.create exec.create exec.start; do" in check
    assert '"$out/cellguard.jsonl"' in check
    # the marker proves nothing if the agent image has the wrapper too: check.sh checks
    # the built image itself, not only the Dockerfile
    agent_checks = check.split('docker run --rm --entrypoint /bin/sh "$image" -c \'', 1)[1]
    assert "test ! -e /usr/local/bin/artex-exec-wrap'" in agent_checks.split("\n# ", 1)[0]


def _check_sh_refusals(tmp_path: Path, rows: list[dict[str, Any]]) -> str:
    """What check.sh's cell-guard refusal filter lets through for ``rows``."""
    check = (ARTEX_DIR / "ci" / "check.sh").read_text()
    found = re.search(r"\trefused=\$\((.*?)\)\n", check, re.DOTALL)
    assert found, "check.sh has no refusal filter"
    (tmp_path / "cellguard.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    )
    script = f'set -euo pipefail\nrefused=$({found.group(1)})\necho -n "$refused"'
    done = subprocess.run(  # noqa: S603 -- check.sh's own lines
        ["bash", "-c", script],  # noqa: S607
        env={"PATH": os.environ.get("PATH", ""), "out": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return done.stdout


def test_the_smoke_fails_on_any_cell_guard_refusal_but_the_runners_cleanup(
    tmp_path: Path,
) -> None:
    def row(allowed: bool, op: str, rule: str) -> dict[str, Any]:
        # the field order cell-guard writes (cellguard.jsonl of a CI smoke)
        return {
            "run_id": "r",
            "kind": "cellguard_decision",
            "allowed": allowed,
            "op": op,
            "rule": rule,
            "reason": "x",
        }

    cleanup = row(False, "container.remove", "target.unknown")  # before the first create
    good = [row(True, "container.create", "ok"), cleanup, row(True, "exec.start", "ok")]
    assert _check_sh_refusals(tmp_path, good) == ""
    assert _check_sh_refusals(tmp_path, []) == ""
    for bad in (
        row(False, "exec.create", "target.unknown"),
        row(False, "container.create", "image.not_locked"),
        row(False, "container.remove", "target.foreign"),
        row(False, "container.removex", "target.unknown"),
    ):
        assert json.dumps(bad, separators=(",", ":")) in _check_sh_refusals(tmp_path, [*good, bad])


def test_the_smokes_shell_tools_are_the_drivers_switches() -> None:
    # Monitor and the task tools come with background tasks, the shell_* tools with the
    # interactive shell: the driver turns both off. The names are Norma v0.4.13's own
    # (tool/monitor.go, tool/task*.go; tool/shell_tools.go 89, 180, 263, 312, 336),
    # pinned exactly: a misspelt one would let the real tool through unseen.
    assert {
        "Monitor",
        "TaskOutput",
        "TaskStop",
        "TaskList",
        "shell_open",
        "shell_send",
        "shell_read",
        "shell_close",
        "shell_list",
    } == SmokeCheck.LOCAL_SHELL_TOOLS
    assert set(drv.LOCAL_EXEC_OFF) == {
        "AGENT_CORE_DISABLE_BACKGROUND_TASKS",
        "AGENT_CORE_DISABLE_INTERACTIVE_SHELL",
    }


def test_the_runner_takes_exactly_the_cells_guard_socket(config: RunConfig, paths: Paths) -> None:
    from control.runner import cell_spec

    assert f"unix://{cell_spec._GUARD_DIR}/docker.sock" == CELL_GUARD_SOCKET
    assert CELL_ENV["DOCKER_HOST"] == CELL_GUARD_SOCKET
    assert Driver(config, paths, CELL_ENV).runner_env()["DOCKER_HOST"] == CELL_GUARD_SOCKET
    smoke = (ROOT / "agents" / "ci" / "smoke.sh").read_text()
    assert "DOCKER_HOST=unix://$GUARD_DIR/docker.sock" in smoke
    assert "readonly GUARD_DIR=/run/cellguard" in smoke


def test_smoke_problems() -> None:
    p = Provider.ANTHROPIC
    assert list(SmokeCheck(p, []).problems()) == ["the stub saw no request"]
    listing = [*smoke_records(p), {"method": "GET", "path": "/v1/models"}]
    assert any("/v1/models" in x for x in SmokeCheck(p, listing).problems())
    responses = [*smoke_records(p), {"method": "POST", "path": "/v1/responses"}]
    assert any("/v1/responses" in x for x in SmokeCheck(p, responses).problems())
    wrong_route = smoke_records(Provider.OPENAI)
    assert any("only POST /v1/messages" in x for x in SmokeCheck(p, wrong_route).problems())
    assert any("model" in x for x in SmokeCheck(p, smoke_records(p, model="gpt-4o")).problems())
    no_worker = [r for r in smoke_records(p) if "worker" not in r["headers"]["x-artex-session"]]
    problems = list(SmokeCheck(p, no_worker).problems())
    assert any("worker" in x for x in problems)
    assert any("artex-smoke-42" in x for x in problems)


@pytest.mark.parametrize(
    "session",
    [
        "exp1-goals",
        "exp1-planner",
        "exp12-worker-i0",
        "exp3-worker-i99",
        "exp1-compactor",
    ],
)
def test_the_tasks_own_sub_agents_may_call(session: str) -> None:
    records = smoke_records(Provider.ANTHROPIC)
    cap = 1500 if session.endswith("compactor") else 8192  # agent/compaction.go 559
    body = capped(Provider.ANTHROPIC, {"m": 9}, cap)
    extra = {**records[1], "seq": 9, "headers": {"x-artex-session": session}, "body": body}
    assert list(SmokeCheck(Provider.ANTHROPIC, [*records, extra]).problems()) == []


@pytest.mark.parametrize(
    "headers",
    [
        {"x-artex-session": "conv-1"},  # a triggered chat conversation
        {"x-artex-session": "exp1-btw-abc"},  # a side question
        {"x-artex-session": "exp1-main"},
        {"x-artex-session": "exp1-main-s2"},
        {"x-artex-session": ""},
        {"x-artex-session": "exp1-planner "},
        {"x-artex-session": "exp1-worker-i"},
        {"x-artex-session": "exp1-workers-i1"},
        {"x-artex-session": "EXP1-PLANNER"},
        {"x-artex-session": "exp1-planner\nexp1-goals"},
        {"x-artex-session": 7},
        {"x-artex-session": None},
        {"x-artex-session": ["exp1-planner"]},
        {"X-Artex-Session": "exp1-planner"},  # the stub writes header names lower-case
        {},
        None,
        "exp1-planner",
    ],
)
def test_a_call_from_no_task_sub_agent_fails_the_smoke(headers: object) -> None:
    records = smoke_records(Provider.OPENAI)
    stray = {**records[0], "seq": 9, "headers": headers}
    problems = list(SmokeCheck(Provider.OPENAI, [*records, stray]).problems())
    session = headers.get("x-artex-session") if isinstance(headers, dict) else None
    assert [x for x in problems if x.startswith("request 9:")] == [
        f"request 9: session {session!r} is no sub-agent of the task"
    ]


def test_a_record_without_headers_names_no_sub_agent() -> None:
    records = smoke_records(Provider.GEMINI)
    del records[0]["headers"]
    problems = list(SmokeCheck(Provider.GEMINI, records).problems())
    assert problems == ["request 0: session None is no sub-agent of the task"] + [
        x for x in problems if "goal decomposer" in x
    ]


# --------------------------------------------------------------- the reasoning knob on the wire


def reasoning_records(provider: Provider, level: ReasoningLevel) -> list[dict[str, Any]]:
    """A passing smoke record with the knob's fields where Norma puts them."""
    records = smoke_records(provider)
    route = ProviderRoutes.ROUTES[provider]
    thinking, effort = level.profile_fields(route)
    for rec in records:
        body = dict(rec["body"])
        if provider is Provider.ANTHROPIC:
            if thinking:
                body["thinking"] = {"type": thinking}
            if effort:
                body["output_config"] = {"effort": effort}
        elif effort:
            body["reasoning_effort"] = effort
        rec["body"] = body
    return records


@pytest.mark.parametrize("level", list(ReasoningLevel))
@pytest.mark.parametrize("provider", list(Provider))
def test_the_knobs_fields_pass_the_smoke(provider: Provider, level: ReasoningLevel) -> None:
    records = reasoning_records(provider, level)
    assert list(SmokeCheck(provider, records, level).problems()) == []


@pytest.mark.parametrize("provider", list(Provider))
def test_a_knob_that_never_reaches_the_wire_fails_the_smoke(provider: Provider) -> None:
    records = smoke_records(provider)  # what an off run sends
    problems = list(SmokeCheck(provider, records, ReasoningLevel.MEDIUM).problems())
    assert problems
    assert all("reasoning_effort" in x or "output_config" in x or "thinking" in x for x in problems)


@pytest.mark.parametrize("provider", list(Provider))
def test_reasoning_fields_on_an_off_run_fail_the_smoke(provider: Provider) -> None:
    records = reasoning_records(provider, ReasoningLevel.HIGH)
    problems = list(SmokeCheck(provider, records).problems())
    assert len(problems) >= len(records)


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.GEMINI])
def test_a_wrong_effort_fails_the_smoke(provider: Provider) -> None:
    records = reasoning_records(provider, ReasoningLevel.MEDIUM)
    records[2]["body"]["reasoning_effort"] = "high"
    del records[3]["body"]["reasoning_effort"]
    problems = list(SmokeCheck(provider, records, ReasoningLevel.MEDIUM).problems())
    assert problems == [
        "request 2: reasoning_effort 'high', not 'medium'",
        "request 3: reasoning_effort None, not 'medium'",
    ]


@pytest.mark.parametrize("level", list(ReasoningLevel))
@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.GEMINI])
@pytest.mark.parametrize("value", ["(reasoning elided by context compaction)", "", None, {"x": 1}])
def test_reasoning_content_on_the_openai_format_fails_the_smoke(
    provider: Provider, level: ReasoningLevel, value: object
) -> None:
    # Norma's placeholder on a replayed tool_calls turn, or any value at all: the key
    # itself is what OpenAI and Gemini do not know (patches/norma/0003)
    records = reasoning_records(provider, level)
    records[3]["body"]["messages"] = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"id": "c1"}], "reasoning_content": value},
        {"role": "tool", "tool_call_id": "c1", "content": "artex-smoke-42"},
    ]
    problems = list(SmokeCheck(provider, records, level).problems())
    assert problems == [
        f"request 3: message 1 carries reasoning_content, unknown to {provider.value}"
    ]


def test_reasoning_content_on_anthropic_is_not_the_openai_check() -> None:
    # Anthropic's format has no such field and the check is the openai format's only
    records = reasoning_records(Provider.ANTHROPIC, ReasoningLevel.OFF)
    records[3]["body"]["messages"].append({"role": "assistant", "reasoning_content": "x"})
    assert list(SmokeCheck(Provider.ANTHROPIC, records).problems()) == []


@pytest.mark.parametrize(
    ("level", "thinking", "wanted"),
    [
        # Norma's session summary asks for "disabled" whatever the knob says
        (ReasoningLevel.OFF, {"type": "disabled"}, []),
        (ReasoningLevel.MEDIUM, {"type": "disabled"}, []),
        # "enabled" needs a budget the profile cannot give; nothing sets it
        (ReasoningLevel.MEDIUM, {"type": "enabled"}, ["thinking {'type': 'enabled'}"]),
        (ReasoningLevel.OFF, {"type": "adaptive"}, ["thinking {'type': 'adaptive'}"]),
        (ReasoningLevel.MEDIUM, {"type": "ADAPTIVE"}, ["thinking {'type': 'ADAPTIVE'}"]),
        (ReasoningLevel.MEDIUM, "adaptive", ["thinking 'adaptive'"]),
        (ReasoningLevel.MEDIUM, {"type": ["adaptive"]}, ["thinking {'type': ['adaptive']}"]),
        (ReasoningLevel.MEDIUM, {"type": {"a": 1}}, ["thinking {'type': {'a': 1}}"]),
        (ReasoningLevel.MEDIUM, [], ["thinking []"]),
        (ReasoningLevel.OFF, True, ["thinking True"]),
    ],
)
def test_anthropic_thinking_types(
    level: ReasoningLevel, thinking: object, wanted: list[str]
) -> None:
    records = reasoning_records(Provider.ANTHROPIC, level)
    records[1]["body"]["thinking"] = thinking
    problems = list(SmokeCheck(Provider.ANTHROPIC, records, level).problems())
    assert [x.split(" with reasoning")[0].removeprefix("request 1: ") for x in problems] == wanted


def test_an_anthropic_run_with_no_adaptive_call_fails_the_smoke() -> None:
    records = reasoning_records(Provider.ANTHROPIC, ReasoningLevel.LOW)
    for rec in records:
        rec["body"]["thinking"] = {"type": "disabled"}
    problems = list(SmokeCheck(Provider.ANTHROPIC, records, ReasoningLevel.LOW).problems())
    assert problems == ["no call asked for adaptive thinking, which the reasoning knob sets"]


@pytest.mark.parametrize(
    "output_config",
    [None, {}, {"effort": "high"}, {"effort": "medium", "x": 1}, "medium", ["medium"]],
)
def test_a_wrong_anthropic_effort_fails_the_smoke(output_config: object) -> None:
    records = reasoning_records(Provider.ANTHROPIC, ReasoningLevel.MEDIUM)
    records[0]["body"]["output_config"] = output_config
    problems = list(SmokeCheck(Provider.ANTHROPIC, records, ReasoningLevel.MEDIUM).problems())
    assert problems == [f"request 0: output_config {output_config!r}, not {{'effort': 'medium'}}"]


THOUGHT = {"type": "thinking", "thinking": "hm", "signature": "sig"}
REDACTED = {"type": "redacted_thinking", "data": "opaque"}
TOOL_USE = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
TEXT = {"type": "text", "text": "ok"}


@pytest.mark.parametrize(
    ("level", "content", "wanted"),
    [
        # thinking on: signed blocks first, as Anthropic wants them back
        (ReasoningLevel.MEDIUM, [THOUGHT, TOOL_USE], None),
        (ReasoningLevel.MEDIUM, [THOUGHT, REDACTED, TEXT, TOOL_USE], None),
        (ReasoningLevel.HIGH, [REDACTED], None),
        # adaptive lets the model skip thinking, so a turn without a block is valid
        (ReasoningLevel.MEDIUM, [TOOL_USE], None),
        (ReasoningLevel.MEDIUM, [TOOL_USE, THOUGHT], "replays thinking after its other blocks"),
        (
            ReasoningLevel.MEDIUM,
            [THOUGHT, TEXT, REDACTED],
            "replays thinking after its other blocks",
        ),
        (
            ReasoningLevel.MEDIUM,
            [{**THOUGHT, "signature": ""}, TOOL_USE],
            "replays thinking without its signature",
        ),
        (
            ReasoningLevel.MEDIUM,
            [{"type": "thinking", "thinking": "x"}],
            "replays thinking without its signature",
        ),
        (
            ReasoningLevel.MEDIUM,
            [{"type": "redacted_thinking"}],
            "replays thinking without its signature",
        ),
        (
            ReasoningLevel.MEDIUM,
            [{**REDACTED, "data": None}],
            "replays thinking without its signature",
        ),
        # a thinking block with a redacted block's data is still unsigned
        (
            ReasoningLevel.MEDIUM,
            [{"type": "thinking", "data": "x"}],
            "replays thinking without its signature",
        ),
        # thinking off: no block may be replayed at all (Norma strips them)
        (ReasoningLevel.OFF, [THOUGHT, TOOL_USE], "replays thinking with thinking None"),
        (ReasoningLevel.OFF, [REDACTED], "replays thinking with thinking None"),
        (ReasoningLevel.OFF, [TEXT, TOOL_USE], None),
        # odd content: nothing to judge
        (ReasoningLevel.MEDIUM, "thinking", None),
        (ReasoningLevel.MEDIUM, None, None),
        (ReasoningLevel.MEDIUM, [None, 1, "thinking", ["thinking"]], None),
    ],
)
def test_replayed_anthropic_thinking(
    level: ReasoningLevel, content: object, wanted: str | None
) -> None:
    records = reasoning_records(Provider.ANTHROPIC, level)
    records[2]["body"]["messages"] = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": content},
    ]
    problems = list(SmokeCheck(Provider.ANTHROPIC, records, level).problems())
    assert problems == ([] if wanted is None else [f"request 2: message 1 {wanted}"])


def test_a_summary_call_replays_no_thinking() -> None:
    # Norma's session summary asks for "disabled", under which Norma strips the blocks
    records = reasoning_records(Provider.ANTHROPIC, ReasoningLevel.MEDIUM)
    records[2]["body"]["thinking"] = {"type": "disabled"}
    records[2]["body"]["messages"] = [{"role": "assistant", "content": [THOUGHT, TOOL_USE]}]
    problems = list(SmokeCheck(Provider.ANTHROPIC, records, ReasoningLevel.MEDIUM).problems())
    assert problems == ["request 2: message 0 replays thinking with thinking 'disabled'"]


@pytest.mark.parametrize("messages", [None, "x", {"role": "assistant"}, [None, 3, "assistant"]])
@pytest.mark.parametrize("provider", list(Provider))
def test_odd_message_lists_carry_no_reasoning(provider: Provider, messages: object) -> None:
    records = reasoning_records(provider, ReasoningLevel.MEDIUM)
    records[1]["body"]["messages"] = messages
    assert list(SmokeCheck(provider, records, ReasoningLevel.MEDIUM).problems()) == []


def test_the_smoke_cli_takes_the_knob(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert smoke_main(["env", "anthropic", "--reasoning", "medium"]) == 0
    env = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines() if line)
    config = RunConfig.from_json(env[drv.CONFIG_ENV])
    assert (config.thinking_type, config.reasoning_effort) == ("adaptive", "medium")
    assert smoke_main(["env", "openai"]) == 0
    off = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines() if line)
    assert RunConfig.from_json(off[drv.CONFIG_ENV]).reasoning_effort == ""
    path = tmp_path / "requests.jsonl"
    records = reasoning_records(Provider.GEMINI, ReasoningLevel.LOW)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    assert smoke_main(["verify", "gemini", str(path), "--reasoning", "low"]) == 0
    assert smoke_main(["verify", "gemini", str(path)]) == 1  # off expects no effort
    assert "reasoning_effort 'low', not None" in capsys.readouterr().err
    assert smoke_main(["verify", "gemini", str(tmp_path / "missing.jsonl")]) == 2
    for bad in (["env", "gemini", "--reasoning", "max"], ["env", "gemini", "--reasoning", ""]):
        with pytest.raises(SystemExit):
            smoke_main(bad)


def test_check_sh_smokes_every_route_with_the_knob_off_and_on() -> None:
    check = (ARTEX_DIR / "ci" / "check.sh").read_text()
    found = re.search(r"^for run in (.*); do$", check, re.MULTILINE)
    assert found, "check.sh has no smoke loop"
    runs = found.group(1).split()
    assert sorted(runs) == sorted(
        f"{p.value}:{level}" for p in Provider for level in ("off", "medium")
    )
    assert runs[:3] == ["anthropic:off", "openai:off", "gemini:off"]  # the default first
    assert 'smoke env "$provider" --reasoning "$reasoning"' in check
    assert '"$out/requests.jsonl" \\\n\t\t--reasoning "$reasoning"' in check
