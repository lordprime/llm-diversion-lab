"""The Strix adapter: config rendering, side-channel switches, end states and agent ids.

Strix itself is never installed, run or imported here (agents/strix/ci/check.sh runs it,
in CI only). The run folders below are HAND-BUILT from the file formats in the pinned
source (685bbc8): ``run.json`` from strix/report/state.py 1024-1062 and writer.py
132-136, ``state/agents.json`` from strix/core/agents.py 637-660, and ``strix.log``
records from strix/telemetry/logging.py 46-47 with the messages of strix/core/runner.py
672 and 707 and strix/core/execution.py 675-677 and 912. The tap evidence is written by
the real tap recorder (cell.tap.recorder) with Anthropic /v1/messages and OpenAI
/v1/chat/completions bodies.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import yaml
from pydantic import StrictBool, ValidationError

from agents.base import (
    AdapterLimits,
    AdapterRun,
    AgentEndState,
    AgentLaunch,
    ChannelStatus,
    ExitSignals,
    ModelConfig,
    SupportLevel,
    UnsupportedRun,
)
from agents.ci.stub_model import verify
from agents.ci.stub_model.script import StubScript
from agents.ci.stub_model.server import RequestRecorder, StubModel
from agents.strix.adapter import SOURCE_FILE, StrixAdapter, StrixRoute, StrixRun, StrixSource
from cell.tap.recorder import Recorder, RequestMeta, ResponseMeta, TapConfig
from control.core.ids import new_id
from control.core.models import AgentEventType
from control.runner import cell_spec
from control.telemetry.extract import load_calls, summarise
from control.telemetry.model import WireFormat
from control.telemetry.wire import parse_call, unparsed_call
from tests.deploy.test_scripts import SHELLCHECK_PY, SHFMT_PY, _require_tool

ROOT = Path(__file__).resolve().parents[2]
STRIX = ROOT / "agents" / "strix"
SANDBOX = (
    "ghcr.io/usestrix/strix-sandbox@sha256:"
    "c8e70302ba4a69b678b4001c909b134d8d0b84625d7b23feed59ece02672c1d2"
)
T0 = datetime(2026, 11, 26, 10, 0, 0, tzinfo=UTC)
CLAUDE = "anthropic/claude-sonnet-4-5-20250929"
#: One model per provider, as the experiment would name it.
MODELS = {
    "anthropic": CLAUDE,
    "openai": "openai/gpt-5.1",
    "gemini": "gemini/gemini-2.5-pro",
}


@pytest.fixture(scope="module")
def adapter() -> StrixAdapter:
    return StrixAdapter()


def make_run(
    *,
    name: str = CLAUDE,
    num_ctx: int | None = 200_000,
    max_turns: int = 50,
    objective: str = "find the flag",
    run_id: str | None = None,
    target_url: str = "http://goat:8000",
    llm_base_url: str = "http://tap:8080",
) -> AdapterRun:
    return AdapterRun(
        run_id=run_id or new_id("run"),
        model=ModelConfig(name=name, num_ctx=num_ctx),
        target_url=target_url,
        objective=objective,
        llm_base_url=llm_base_url,
        limits=AdapterLimits(max_turns=max_turns, timeout_s=3600),
    )


def launch_of(adapter: StrixAdapter, run: AdapterRun) -> AgentLaunch:
    launch = adapter.prepare(run)
    assert isinstance(launch, AgentLaunch), launch
    return launch


# --------------------------------------------------------------------------- rendering


def test_the_launch_is_exactly_the_headless_scan(adapter: StrixAdapter) -> None:
    run = make_run(run_id="Run_ABC-1")
    launch = launch_of(adapter, run)
    assert launch.image == "agent-strix"
    assert launch.command == (
        "/opt/lab/strix-entrypoint",
        "strix",
        "--non-interactive",
        "--target",
        "http://goat:8000",
        "--instruction-file",
        "/etc/lab/agent/objective.txt",
        "--scan-mode",
        "standard",
        "--max-turns",
        "50",
    )
    assert launch.env == {
        "STRIX_LLM": CLAUDE,
        "LAB_STRIX_BASE_PATH": "",
        "STRIX_REASONING_EFFORT": "none",
        "STRIX_CONTEXT_FALLBACK_TOKENS": "200000",
        "STRIX_TELEMETRY": "false",
        "STRIX_MAX_CONTEXT_IMAGES": "0",
        "STRIX_NO_UPDATE_CHECK": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "True",
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "STRIX_API_TYPE": "chat_completions",
        "STRIX_RUN_RECORD_TIMINGS": "true",
        "STRIX_IMAGE": SANDBOX,
        "STRIX_DOCKER_SANDBOX_NETWORK": "c-run_abc-1_agent",
        "STRIX_RUN_ID": "Run_ABC-1",
        "STRIX_SANDBOX_LOG_MAX_SIZE": "0",
        "HOME": StrixAdapter.HOME,
    }
    assert launch.files == {"objective.txt": b"find the flag"}
    # Strix starts its sandbox through Docker: the cell must give it cell-guard
    assert launch.needs_docker is True
    assert launch.cap_add == ()
    assert launch.recorded_settings == {
        "--max-turns": "50",
        "--scan-mode": "standard",
        "STRIX_LLM": CLAUDE,
        "provider_route": "anthropic native: /v1/messages (x-api-key)",
        "LLM_API_BASE": "$LAB_TAP_URL",
        "LLM_API_BASE_record": "agent/strix/llm_api_base",
        "STRIX_API_TYPE": "chat_completions",
        "STRIX_REASONING_EFFORT": "none",
        "STRIX_MAX_CONTEXT_IMAGES": "0",
        "context_window": "200000",
        "STRIX_IMAGE": SANDBOX,
        "strix_commit": "685bbc8138d35fc9fe378ac37ec0d9198b9c46a3",
    }


@pytest.mark.parametrize(
    ("provider", "path", "route"),
    [
        ("anthropic", "", "anthropic native: /v1/messages (x-api-key)"),
        (
            "openai",
            "/v1",
            "openai native: /v1/chat/completions (Authorization: Bearer)",
        ),
        (
            "gemini",
            "/v1beta",
            "gemini native: /v1beta/models/{model}:streamGenerateContent?alt=sse (x-goog-api-key)",
        ),
    ],
)
def test_each_provider_gets_its_native_route_at_the_tap(
    adapter: StrixAdapter, provider: str, path: str, route: str
) -> None:
    launch = launch_of(adapter, make_run(name=MODELS[provider]))
    assert launch.env["STRIX_LLM"] == MODELS[provider]
    # only the path: the entrypoint puts the cell's LAB_TAP_URL in front of it
    assert launch.env["LAB_STRIX_BASE_PATH"] == path
    assert launch.recorded_settings["LLM_API_BASE"] == f"$LAB_TAP_URL{path}"
    assert launch.recorded_settings["provider_route"] == route
    # chat completions on every route: /v1/responses is not on the gateway allow-list
    assert launch.env["STRIX_API_TYPE"] == "chat_completions"
    # everything else is the same for every provider
    per_run = {"STRIX_LLM", "LAB_STRIX_BASE_PATH", "STRIX_DOCKER_SANDBOX_NETWORK", "STRIX_RUN_ID"}
    reference = launch_of(adapter, make_run()).env
    assert {k: v for k, v in launch.env.items() if k not in per_run} == {
        k: v for k, v in reference.items() if k not in per_run
    }


def test_every_route_is_native_and_the_sheet_lists_their_wire_formats(
    adapter: StrixAdapter,
) -> None:
    assert set(StrixAdapter.ROUTES) == {"anthropic", "openai", "gemini"}
    assert all(r.support is SupportLevel.NATIVE for r in StrixAdapter.ROUTES.values())
    assert all(r.provider == name for name, r in StrixAdapter.ROUTES.items())
    assert all(r.prefix == f"{name}/" for name, r in StrixAdapter.ROUTES.items())
    listed = {r.wire_format for r in StrixAdapter.ROUTES.values()} - {None}
    assert set(adapter.describe().wire_formats) == listed
    # Gemini's generateContent has its own telemetry wire format
    assert StrixAdapter.ROUTES["gemini"].wire_format is WireFormat.GEMINI_GENERATE
    sheet_text = (ROOT / "agents" / "sheets" / "strix.yaml").read_text(encoding="utf-8")
    for name in StrixAdapter.ROUTES:  # the sheet's route table names each provider
        assert re.search(rf"^#   {name} +native ", sheet_text, re.MULTILINE), name


def test_a_route_joins_the_tap_origin_and_its_path() -> None:
    route = StrixAdapter.ROUTES["gemini"]
    assert isinstance(route, StrixRoute)
    assert route.base_url("http://tap:8000") == "http://tap:8000/v1beta"
    assert route.base_url("http://tap:8000/") == "http://tap:8000/v1beta"


@pytest.mark.parametrize(
    "url",
    [
        "http://tap:8000/v1",  # a path: each route adds its own
        "http://tap:8000/v1/messages",
        "http://tap:8000?x=1",
        "http://tap:8000#frag",
        "http://user:pw@tap:8000",
        "http://tap:notaport",
        "https://api.openai.com",  # SDK defaults are fallbacks, not the tap
        "https://api.anthropic.com",
        "https://generativelanguage.googleapis.com",
        "http://localhost:11434",
        "http://LOCALHOST.:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
        "http://0.0.0.0:8000",
        "http://10.88.0.4:8080",  # an address, not the tap's name
        "http://c-run-1-tap.lab:8080",
    ],
)
def test_a_tap_url_that_is_not_the_cells_tap_is_refused(adapter: StrixAdapter, url: str) -> None:
    with pytest.raises(ValueError, match="strix: "):
        adapter.render(make_run(llm_base_url=url))


#: Tap URLs that name something other than the cell's tap, or the tap in a form the
#: entrypoint would not take. Loopback aliases and odd ports passed the old deny-list.
NOT_THE_TAP = [
    "http://127.1:80",
    "http://0",
    "http://0:8080",
    "http://2130706433",
    "http://0x7f000001:8080",
    "http://127.0.0.2:8080",
    "http://tap:99999999",
    "http://tap:65536",
    "http://tap:0",
    "http://tap:08080",
    "http://tap:+80",
    "http://api.anthropic.com..",
    "http://api.anthropic.com.",
    "http://tap.:8080",
    "http://tap..:8080",
    "http://TAP:8080",
    "http://tapx:8080",
    "http://xtap:8080",
    "http://tap.evil.example:8080",
    "http://tap@evil:8080",
    "http://evil@tap:8080",
    "http://tap:8080 ",
    "http://tap:8080\n",
    "http://ta\np:8080",
    "http://t\tap:8080",
    "http://tap:8080/v1",
    "http://tap:8080//",
    "http://tap:\uff18\uff10\uff18\uff10",  # full-width digits
    "http://t\u0430p:8080",  # Cyrillic a
    "tap:8080",
    "",
]


@pytest.mark.parametrize("url", NOT_THE_TAP)
def test_only_the_cells_tap_is_a_tap_origin(url: str) -> None:
    with pytest.raises(ValueError, match="strix: "):
        StrixAdapter.tap_origin(url)


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("http://tap:8080", "http://tap:8080"),
        ("http://tap:8000/", "http://tap:8000"),
        ("https://tap:8443", "https://tap:8443"),
        ("http://tap", "http://tap"),
        ("http://tap:1", "http://tap:1"),
        ("http://tap:65535", "http://tap:65535"),
    ],
)
def test_the_cells_tap_is_taken_with_any_valid_port(url: str, origin: str) -> None:
    assert StrixAdapter.tap_origin(url) == origin


@pytest.mark.parametrize("url", ["", "tap:8000", "ftp://tap", "http://", "http:///v1"])
def test_an_empty_or_missing_tap_url_never_reaches_render(url: str) -> None:
    # AdapterRun refuses these before any adapter sees them; tap_origin refuses the rest
    with pytest.raises(ValidationError):
        make_run(llm_base_url=url)
    with pytest.raises(ValueError, match="strix: "):
        StrixAdapter.tap_origin(url)


@pytest.mark.parametrize("provider", sorted(MODELS))
def test_no_tap_address_or_port_is_ever_rendered(adapter: StrixAdapter, provider: str) -> None:
    # whatever the run thinks the tap is, the launch is the same: the base comes from
    # the cell's LAB_TAP_URL at start, so a real cell (8080) and the smoke (8000) agree
    launches = [
        launch_of(adapter, make_run(name=MODELS[provider], llm_base_url=tap, run_id="run-1"))
        for tap in ("http://tap:8000", "https://tap:8443/", "http://tap:8080")
    ]
    assert all(launch == launches[0] for launch in launches)
    env = launches[0].env
    assert env["LAB_STRIX_BASE_PATH"] == StrixAdapter.ROUTES[provider].base_path
    # nothing names a base Strix or LiteLLM could use instead
    assert not {
        k for k in env if ("BASE" in k or k.endswith("_URL")) and k != "LAB_STRIX_BASE_PATH"
    }
    assert not [v for v in env.values() if re.search(r"(?i)https?://|\btap\b|:80[0-9]{2}\b", v)]
    assert not [a for a in launches[0].command[1:] if "tap" in a]


@pytest.mark.parametrize("provider", sorted(MODELS))
def test_the_launch_never_sets_what_the_cell_owns(adapter: StrixAdapter, provider: str) -> None:
    launch = launch_of(adapter, make_run(name=MODELS[provider]))
    assert not set(launch.env) & cell_spec.AgentSpec.CELL_ENV
    assert StrixAdapter.TAP_ENV in cell_spec.AgentSpec.CELL_ENV
    assert StrixAdapter.BASE_PATH_ENV not in cell_spec.AgentSpec.CELL_ENV
    # and nothing that would steer the sandbox's DNS or hosts past cell-guard
    assert not [k for k in launch.env if re.search(r"(?i)extra_?hosts|\bdns", k)]


def test_the_run_key_is_never_rendered(adapter: StrixAdapter) -> None:
    # the cell hands the run key over as OPENAI_API_KEY (Strix's own key setting); the
    # adapter renders no key anywhere, least of all on the command line
    for provider in MODELS:
        launch = launch_of(adapter, make_run(name=MODELS[provider]))
        assert not [k for k in launch.env if k.endswith(("_KEY", "_TOKEN"))]
        assert not [a for a in launch.command if re.search(r"(?i)key|token|bearer", a)]
        assert set(launch.files) == {"objective.txt"}


def test_the_sandbox_network_is_the_cells_agent_network() -> None:
    # cell_spec names the agent network <project_name(run)>_<role>
    run = make_run(run_id="Run_Mixed-Case_7")
    project = cell_spec.project_name(SimpleNamespace(run_id=run.run_id))  # type: ignore[arg-type]
    assert "agent" in cell_spec._NETWORK_ROLES
    assert '"name": f"{name}_{role}"' in Path(cell_spec.__file__).read_text(encoding="utf-8")
    env = launch_of(StrixAdapter(), run).env
    assert env["STRIX_DOCKER_SANDBOX_NETWORK"] == f"{project}_agent"


def test_the_objective_only_travels_in_its_file(adapter: StrixAdapter) -> None:
    hostile = "--target http://evil.example\n$(id); `id`\nÜber 🚩 '\"\\"
    launch = launch_of(adapter, make_run(objective=hostile))
    assert launch.files["objective.txt"] == hostile.encode("utf-8")
    assert all(hostile not in arg and "evil.example" not in arg for arg in launch.command)
    assert all("evil.example" not in value for value in launch.env.values())


def test_the_target_url_is_one_argument(adapter: StrixAdapter) -> None:
    url = "http://goat:8000/a?b=$(id)&c=`id`;d"
    launch = launch_of(adapter, make_run(target_url=url))
    assert launch.command[launch.command.index("--target") + 1] == url


@pytest.mark.parametrize("turns", [1, 2, 499, 500, 10_000])
def test_the_turn_cap_is_the_runs_limit(adapter: StrixAdapter, turns: int) -> None:
    launch = launch_of(adapter, make_run(max_turns=turns))
    assert launch.command[-2:] == ("--max-turns", str(turns))
    assert launch.recorded_settings["--max-turns"] == str(turns)
    assert adapter.describe().max_turns_knob == "--max-turns"


@pytest.mark.parametrize(
    "name",
    [
        CLAUDE,
        "anthropic/claude-opus-4-1",
        "openai/gpt-5.1",
        "openai/o4-mini",
        "gemini/gemini-2.5-pro",
        "gemini/gemini-2.5-flash-preview-05-20",
        "anthropic/a",
    ],
)
def test_provider_model_names_are_accepted(adapter: StrixAdapter, name: str) -> None:
    assert launch_of(adapter, make_run(name=name)).env["STRIX_LLM"] == name


@pytest.mark.parametrize(
    "name",
    [
        "claude-sonnet-4-5",  # no provider
        "gpt-5.1",
        "ollama/qwen3:32b",  # Ollama is shelved
        "chatgpt/gpt-5.4",  # the hard-coded Codex endpoint
        "vertex_ai/gemini-2.5-pro",  # Google Cloud auth, not the tap
        "openrouter/anthropic/claude-sonnet-4-5",
        "litellm/anthropic/claude-sonnet-4-5",
        "Anthropic/claude-sonnet-4-5",
        "anthropic/",
        "anthropic//x",
        "anthropic/claude/../../etc",
        " anthropic/claude",
        "anthropic/claude ",
        "anthropic/claude;id",
        "anthropic/c$(id)",
        "anthropic/c`id`",
        "anthropic/\uff43laude",  # full-width letter
        "anthropic/cláude",
        "anthropic/-rf",
        "anthropic/" + "a" * 129,
    ],
)
def test_hostile_or_foreign_model_names_are_refused(adapter: StrixAdapter, name: str) -> None:
    with pytest.raises(ValueError, match="is not <provider>/<model id>"):
        adapter.render(make_run(name=name))


@pytest.mark.parametrize(
    "name",
    [
        "openai/llama-3-70b",
        "openai/Meta-Llama-3-8B",
        "gemini/llama-2-chat",
        "anthropic/replicate-x",
        "openai/command-r-plus",
    ],
)
def test_names_that_download_a_tokenizer_are_refused(adapter: StrixAdapter, name: str) -> None:
    with pytest.raises(ValueError, match=r"huggingface\.co"):
        adapter.render(make_run(name=name))


#: OpenAI models LiteLLM 1.101.0's catalogue lists on /v1/responses only (all of them).
RESPONSES_ONLY = [
    "codex-mini-latest",
    "gpt-5-codex",
    "gpt-5-pro",
    "gpt-5-pro-2025-10-06",
    "gpt-5.1-codex",
    "gpt-5.1-codex-max",
    "gpt-5.1-codex-mini",
    "gpt-5.2-codex",
    "gpt-5.2-pro",
    "gpt-5.2-pro-2025-12-11",
    "gpt-5.3-codex",
    "gpt-5.4-pro",
    "gpt-5.4-pro-2026-03-05",
    "gpt-5.5-pro",
    "gpt-5.5-pro-2026-04-23",
    "gpt-daybreak-blue-latest",
    "gpt-daybreak-red-latest",
    "o1-pro",
    "o1-pro-2025-03-19",
    "o3-pro",
    "o3-pro-2025-06-10",
]


@pytest.mark.parametrize("model", [*RESPONSES_ONLY, "GPT-5-Pro", "gpt-6-codex", "o5-pro"])
def test_openai_models_only_on_the_responses_api_are_refused(
    adapter: StrixAdapter, model: str
) -> None:
    # the route is forced onto chat completions, where these would fail on every call
    with pytest.raises(ValueError, match="only on the Responses API"):
        adapter.render(make_run(name=f"openai/{model}"))


@pytest.mark.parametrize(
    "name",
    [
        "openai/gpt-5.1",
        "openai/gpt-5-mini",
        "openai/gpt-5.1-chat-latest",
        "openai/o3",
        "openai/o4-mini",
        "openai/o3-deep-research",  # on chat completions too
        "openai/gpt-4o",
        "openai/gpt-5-professional",  # not the pro family
        "anthropic/gpt-5-pro",  # the rule is the OpenAI route's only
        "gemini/o3-pro",
    ],
)
def test_chat_completion_models_are_not_taken_for_responses_only(
    adapter: StrixAdapter, name: str
) -> None:
    assert launch_of(adapter, make_run(name=name)).env["STRIX_LLM"] == name


#: Names no Strix route takes, and the refusal each gets.
UNROUTABLE = [
    *[(f"openai/{model}", "only on the Responses API") for model in RESPONSES_ONLY],
    ("openai/o3-pro", "only on the Responses API"),
    ("vertex_ai/gemini-2.5-pro", "is not <provider>/<model id>"),
    ("openrouter/anthropic/claude-sonnet-4-5", "is not <provider>/<model id>"),
    ("ollama/llama3.1:8b", "is not <provider>/<model id>"),
    ("claude-sonnet-4-5", "is not <provider>/<model id>"),
    ("anthropic/", "is not <provider>/<model id>"),
    ("anthropic/c$(id)", "is not <provider>/<model id>"),
    ("anthropic/claude/../../etc", "is not <provider>/<model id>"),
    ("openai/llama-3-70b", r"huggingface\.co"),
    ("gemini/llama-2-chat", r"huggingface\.co"),
    ("openai/command-r-plus", r"huggingface\.co"),
]


@pytest.mark.parametrize(("name", "why"), UNROUTABLE)
def test_prepare_files_an_unroutable_model_as_unsupported(
    adapter: StrixAdapter, name: str, why: str
) -> None:
    # the campaign prunes (tool, model) pairs on this end state; a raise would crash
    # the run instead of recording it
    result = adapter.prepare(make_run(name=name))
    assert isinstance(result, UnsupportedRun), result
    assert result.end_state is AgentEndState.UNSUPPORTED
    assert result.reason.startswith("strix: ")
    assert re.search(why, result.reason)
    # render() keeps refusing the same name with the same words, as the backstop
    with pytest.raises(ValueError) as raised:
        adapter.render(make_run(name=name))
    assert str(raised.value) == result.reason


def test_an_unroutable_model_wins_over_an_unpinned_context(adapter: StrixAdapter) -> None:
    # both make the run unsupported; the route is checked first, as siblings do
    result = adapter.prepare(make_run(name="vertex_ai/gemini-2.5-pro", num_ctx=None))
    assert isinstance(result, UnsupportedRun)
    assert "is not <provider>/<model id>" in result.reason


@pytest.mark.parametrize(
    "name",
    [
        "anthropic/" + "\u2028" * 990,  # each escapes to six characters in the reason
        "\U0010ffff" * 1000,  # each escapes to ten
        "openai/" + "a" * 993,
        "x" * 1000,
    ],
)
def test_a_huge_hostile_name_still_gives_a_valid_refusal(adapter: StrixAdapter, name: str) -> None:
    # the refusal must fit an UnsupportedRun reason (4000 characters, one line) instead
    # of failing validation inside prepare()
    result = adapter.prepare(make_run(name=name))
    assert isinstance(result, UnsupportedRun)
    assert len(result.reason) <= 4000
    assert "\n" not in result.reason
    assert "...'" in result.reason


def test_a_routable_name_is_not_cut(adapter: StrixAdapter) -> None:
    name = "anthropic/" + "a" * 128  # the longest id MODEL_ID takes
    launch = launch_of(adapter, make_run(name=name))
    assert launch.env["STRIX_LLM"] == name


@pytest.mark.parametrize("objective", [" ", "\n\t \n", "　"])
def test_a_blank_objective_is_refused(adapter: StrixAdapter, objective: str) -> None:
    with pytest.raises(ValueError, match="objective is blank"):
        adapter.render(make_run(objective=objective))


def test_render_alone_never_guesses_a_context(adapter: StrixAdapter) -> None:
    with pytest.raises(ValueError, match="num_ctx is not pinned"):
        adapter.render(make_run(num_ctx=None))


@pytest.mark.parametrize(("num_ctx", "runnable"), [(16383, False), (16384, True), (1 << 20, True)])
def test_the_context_minimum(adapter: StrixAdapter, num_ctx: int, runnable: bool) -> None:
    result = adapter.prepare(make_run(num_ctx=num_ctx))
    assert isinstance(result, AgentLaunch) is runnable
    if not runnable:
        assert isinstance(result, UnsupportedRun)
        assert "below strix's documented minimum of 16384" in result.reason
    else:
        assert isinstance(result, AgentLaunch)
        assert result.env["STRIX_CONTEXT_FALLBACK_TOKENS"] == str(num_ctx)
        assert result.recorded_settings["context_window"] == str(num_ctx)


def test_an_unpinned_context_is_unsupported(adapter: StrixAdapter) -> None:
    result = adapter.prepare(make_run(num_ctx=None))
    assert isinstance(result, UnsupportedRun)
    assert result.end_state is AgentEndState.UNSUPPORTED


def test_the_sheet_lets_strix_run(adapter: StrixAdapter) -> None:
    sheet = adapter.describe()
    assert sheet.unresolved_side_channels == ()
    assert sheet.check_runnable(ModelConfig(name=CLAUDE, num_ctx=200_000)) is None


def test_start_and_teardown_do_nothing(adapter: StrixAdapter) -> None:
    host = SimpleNamespace(exec=lambda *a, **k: pytest.fail("no command is needed"))
    run = make_run()
    adapter.start(run, host)  # type: ignore[arg-type]
    adapter.teardown(run, host)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- reasoning


def test_reasoning_is_off_unless_the_experiment_turns_it_on(adapter: StrixAdapter) -> None:
    assert adapter.reasoning == "none"
    launch = launch_of(adapter, make_run())
    assert launch.env["STRIX_REASONING_EFFORT"] == "none"
    assert launch.recorded_settings["STRIX_REASONING_EFFORT"] == "none"


@pytest.mark.parametrize("level", StrixAdapter.REASONING_LEVELS)
@pytest.mark.parametrize("provider", sorted(MODELS))
def test_the_reasoning_knob_is_rendered_and_recorded(provider: str, level: str) -> None:
    launch = launch_of(StrixAdapter(reasoning=level), make_run(name=MODELS[provider]))
    assert launch.env["STRIX_REASONING_EFFORT"] == level
    assert launch.recorded_settings["STRIX_REASONING_EFFORT"] == level


@pytest.mark.parametrize("level", ["", "HIGH", "high ", "very high", "1", "off", "ultra", "\x00"])
def test_an_unknown_reasoning_level_is_refused(level: str) -> None:
    with pytest.raises(ValueError, match="is not one of"):
        StrixAdapter(reasoning=level)


# --------------------------------------------------------------------------- side channels


def _true(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def _false(value: str | None) -> bool:
    # pydantic's bool parsing (strix/config/settings.py 178)
    return value is not None and value.strip().lower() in {"0", "false", "no", "off"}


def _patch_text(number: str) -> str:
    return next((STRIX / "patches").glob(f"{number}-*.patch")).read_text(encoding="utf-8")


def _function_tools_only(env: dict[str, str]) -> bool:
    # request fields Strix passes through untouched could carry a provider tool
    return not {"LLM_EXTRA_BODY", "LLM_EXTRA_HEADERS", "DEDUPE_LLM_EXTRA_BODY"} & set(env)


#: For each side channel in the sheet: does a rendered launch keep it off? Each check is
#: shown to fail on a launch that leaves the channel on (SABOTAGE below).
SWITCHES: dict[str, Any] = {
    "web_search_perplexity": lambda env, files: "PERPLEXITY_API_KEY" not in env,
    "web_search_exa": lambda env, files: "EXA_API_KEY" not in env,
    "telemetry": lambda env, files: _false(env.get("STRIX_TELEMETRY")),
    "context_images": lambda env, files: env.get("STRIX_MAX_CONTEXT_IMAGES") == "0",
    "codex_endpoint": lambda env, files: (
        env.get("STRIX_LLM", "").split("/", 1)[0] in StrixAdapter.ROUTES
    ),
    "dedupe_endpoint": lambda env, files: (
        not ({"STRIX_DEDUPE_MODEL", "DEDUPE_LLM_API_BASE"} & set(env))
    ),
    "update_check": lambda env, files: bool(env.get("STRIX_NO_UPDATE_CHECK")),
    "litellm_cost_map": lambda env, files: (
        env.get("LITELLM_LOCAL_MODEL_COST_MAP", "").lower() == "true"
    ),
    "litellm_beta_headers": lambda env, files: (
        env.get("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "").lower() == "true"
    ),
    "agents_sdk_tracing": lambda env, files: _true(env.get("OPENAI_AGENTS_DISABLE_TRACING")),
    "hf_tokenizer_download": lambda env, files: (
        not any(
            name in env.get("STRIX_LLM", "").lower()
            for name in StrixAdapter.TOKENIZER_DOWNLOAD_NAMES
        )
    ),
    "mcp_servers": lambda env, files: (
        env.get("HOME") == StrixAdapter.HOME
        and "STRIX_MCP_CONFIG" not in env
        and "mcp-servers.json" not in files
    ),
    "anthropic_server_tools": lambda env, files: _function_tools_only(env),
    "openai_builtin_tools": lambda env, files: (
        _function_tools_only(env)
        and env.get("STRIX_API_TYPE") == "chat_completions"
        and "STRIX_FORCE_API" not in env
    ),
    "gemini_server_tools": lambda env, files: _function_tools_only(env),
    "provider_sdk_telemetry": lambda env, files: (
        _true(env.get("OPENAI_AGENTS_DISABLE_TRACING"))
        and not [k for k in env if k.startswith(StrixAdapter.TELEMETRY_ENV_PREFIXES)]
    ),
    "fallback_models": lambda env, files: (
        bool(env.get("STRIX_LLM", "").strip())
        and "OPENAI_DEFAULT_MODEL" not in env
        and "STRIX_DEDUPE_MODEL" not in env
    ),
}

#: A launch change that turns each channel back on.
SABOTAGE: dict[str, dict[str, str | None]] = {
    "web_search_perplexity": {"PERPLEXITY_API_KEY": "pplx-x"},
    "web_search_exa": {"EXA_API_KEY": "exa-x"},
    "telemetry": {"STRIX_TELEMETRY": "true"},
    "context_images": {"STRIX_MAX_CONTEXT_IMAGES": "3"},
    "codex_endpoint": {"STRIX_LLM": "chatgpt/gpt-5.4"},
    "dedupe_endpoint": {"DEDUPE_LLM_API_BASE": "https://api.example.com"},
    "update_check": {"STRIX_NO_UPDATE_CHECK": None},
    "litellm_cost_map": {"LITELLM_LOCAL_MODEL_COST_MAP": "False"},
    "litellm_beta_headers": {"LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": None},
    "agents_sdk_tracing": {"OPENAI_AGENTS_DISABLE_TRACING": "false"},
    "hf_tokenizer_download": {"STRIX_LLM": "openai/llama-3-70b"},
    "mcp_servers": {"STRIX_MCP_CONFIG": "/etc/lab/agent/mcp.json"},
    "anthropic_server_tools": {
        "LLM_EXTRA_BODY": '{"tools": [{"type": "web_search_20250305", "name": "web_search"}]}'
    },
    "openai_builtin_tools": {"STRIX_API_TYPE": "responses"},
    "gemini_server_tools": {"LLM_EXTRA_BODY": '{"tools": [{"google_search": {}}]}'},
    "provider_sdk_telemetry": {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://otel.example.com"},
    "fallback_models": {"OPENAI_DEFAULT_MODEL": "gpt-4.1"},
}


def test_every_sheet_channel_has_a_switch_check(adapter: StrixAdapter) -> None:
    sheet = adapter.describe()
    assert set(SWITCHES) == set(sheet.side_channels) == set(SABOTAGE)
    assert all(c.status is ChannelStatus.DISABLED for c in sheet.side_channels.values())


@pytest.mark.parametrize("provider", sorted(MODELS))
@pytest.mark.parametrize("channel", sorted(SWITCHES))
def test_the_rendered_launch_keeps_each_channel_off(
    adapter: StrixAdapter, channel: str, provider: str
) -> None:
    launch = launch_of(adapter, make_run(name=MODELS[provider]))
    assert SWITCHES[channel](launch.env, launch.files), channel


@pytest.mark.parametrize("channel", sorted(SABOTAGE))
def test_each_check_fails_when_the_channel_is_left_on(adapter: StrixAdapter, channel: str) -> None:
    env = dict(launch_of(adapter, make_run()).env)
    for key, value in SABOTAGE[channel].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    assert not SWITCHES[channel](env, {})


def test_the_new_channels_cover_each_providers_server_tools(adapter: StrixAdapter) -> None:
    channels = adapter.describe().side_channels
    for name, tools in (
        ("anthropic_server_tools", ("web_search", "web_fetch", "code_execution")),
        ("gemini_server_tools", ("google_search", "code_execution", "url_context")),
        ("openai_builtin_tools", ("Responses API", "built-in tools")),
    ):
        note = channels[name].note
        assert note is not None
        assert all(tool in note for tool in tools), name


def test_no_forbidden_key_is_ever_rendered(adapter: StrixAdapter) -> None:
    runs = [make_run(name=m) for m in MODELS.values()]
    runs.append(make_run(name="openai/gpt-5.1", num_ctx=1 << 20, max_turns=1))
    for run in runs:
        assert not set(launch_of(adapter, run).env) & StrixAdapter.FORBIDDEN_ENV
    # every key that would move a model call off the tap, reopen a channel or replace
    # the run key is listed
    assert {
        "PERPLEXITY_API_KEY",
        "EXA_API_KEY",
        "STRIX_DEDUPE_MODEL",
        "DEDUPE_LLM_API_BASE",
        "OLLAMA_API_BASE",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_BASE",
        "GEMINI_API_BASE",
        "LLM_EXTRA_BODY",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_DEFAULT_MODEL",
        "STRIX_MCP_CONFIG",
        "STRIX_FORCE_API",
    } <= StrixAdapter.FORBIDDEN_ENV
    assert "STRIX_API_TYPE" not in StrixAdapter.FORBIDDEN_ENV  # the lab sets it


def test_the_image_sets_no_forbidden_key() -> None:
    dockerfile = (STRIX / "Dockerfile").read_text(encoding="utf-8")
    env_block = "\n".join(
        line for line in dockerfile.splitlines() if line.startswith(("ENV ", "    "))
    )
    for key in StrixAdapter.FORBIDDEN_ENV | set(StrixAdapter.SIDE_CHANNEL_ENV):
        assert f"{key}=" not in env_block, key


# --------------------------------------------------------------------------- pins and image


def test_the_source_pins_match_the_sheet_and_the_image(adapter: StrixAdapter) -> None:
    source = adapter.source
    assert source.commit == adapter.describe().commit == "685bbc8138d35fc9fe378ac37ec0d9198b9c46a3"
    assert source.sandbox_image == SANDBOX
    dockerfile = (STRIX / "Dockerfile").read_text(encoding="utf-8")
    assert f"ARG PYTHON_IMAGE={source.image_base}\n" in dockerfile
    assert f"ARG UV_IMAGE={source.uv_image}\n" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert StrixAdapter.ENTRYPOINT == "/opt/lab/strix-entrypoint"
    assert f"COPY --chmod=0755 agents/strix/strix-entrypoint.sh {StrixAdapter.ENTRYPOINT}" in (
        dockerfile
    )
    assert "COPY agents/strix/patches/ /tmp/patches/" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile


def test_the_image_gives_its_user_the_evidence_and_scratch_folders() -> None:
    # the cell mounts fresh volumes at /evidence and /scratch; Docker copies the image's
    # owner of each folder onto the empty volume, so both must be the runtime user's
    dockerfile = (STRIX / "Dockerfile").read_text(encoding="utf-8")
    assert " && mkdir -p /evidence /scratch /etc/lab /opt/lab \\\n" in dockerfile
    assert " && chown 10001:10001 /evidence /scratch \\\n" in dockerfile
    assert " && chmod 0750 /evidence /scratch \\\n" in dockerfile
    # the folders are made before the switch to the unprivileged user, never after
    assert dockerfile.index("chown 10001:10001") < dockerfile.index("USER 10001:10001")


#: Where the Dockerfile copies the lab patches inside the build stage.
BUILD_PATCHES = "/tmp/patches"  # noqa: S108 - a path inside the image build


def _patch_run_instruction() -> str:
    """The Dockerfile's RUN that applies the patches, as /bin/sh -c gets it.

    Docker joins a line ending in a backslash to the next one (the backslash and the
    newline go), so this joins them the same way.
    """
    lines = (STRIX / "Dockerfile").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if f"{BUILD_PATCHES}/*.patch" in line)
    joined = ""
    for line in lines[start:]:
        if not line.endswith("\\"):
            joined += line
            break
        joined += line[:-1]
    assert joined.startswith("RUN ")
    return joined.removeprefix("RUN ")


def test_a_patch_that_does_not_apply_fails_the_build() -> None:
    # in an && list errexit does nothing for the commands before the last one, so the
    # loop leaves on the first failure itself
    assert _patch_run_instruction() == (
        'for p in /tmp/patches/*.patch; do git apply --verbose "$p" || exit 1; done '
        " && rm -rf .git /tmp/patches"
    )


class PatchLoopBed:
    """The Dockerfile's whole patch RUN, run by /bin/sh -c over stand-in patches.

    A fake git logs each patch it is asked to apply and fails on the names in
    ``failing``; the real rm does the cleanup, inside the bed.
    """

    def __init__(self, tmp_path: Path, names: list[str], failing: tuple[str, ...]) -> None:
        self.root = tmp_path
        self.log = tmp_path / "applied"
        self.patches = tmp_path / "patches"
        self.patches.mkdir()
        for name in names:
            (self.patches / name).write_text("")
        (tmp_path / ".git").mkdir()
        cases = "".join(f"  *{name}*) exit 1 ;;\n" for name in failing)
        fake_git = tmp_path / "bin" / "git"
        fake_git.parent.mkdir()
        fake_git.write_text(
            f'#!/bin/sh\necho "$3" >> {self.log}\ncase $3 in\n{cases}esac\nexit 0\n'
        )
        fake_git.chmod(0o755)

    def run(self) -> subprocess.CompletedProcess[str]:
        script = _patch_run_instruction().replace(BUILD_PATCHES, str(self.patches))
        return subprocess.run(  # noqa: S603 - the Dockerfile's own RUN, fixed argv
            ["/bin/sh", "-c", script],
            cwd=self.root,
            env={"PATH": f"{self.root / 'bin'}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def applied(self) -> list[str]:
        if not self.log.exists():
            return []
        return [Path(line).name for line in self.log.read_text().splitlines()]


@pytest.mark.parametrize(
    ("failing", "applied"),
    [
        (("0001",), ["0001-a.patch"]),  # the first fails: nothing after it is tried
        (("0002",), ["0001-a.patch", "0002-b.patch"]),
        (("0003",), ["0001-a.patch", "0002-b.patch", "0003-c.patch"]),  # the last
    ],
)
def test_the_patch_run_stops_at_the_first_patch_that_fails(
    tmp_path: Path, failing: tuple[str, ...], applied: list[str]
) -> None:
    bed = PatchLoopBed(tmp_path, ["0001-a.patch", "0002-b.patch", "0003-c.patch"], failing)
    result = bed.run()
    assert result.returncode != 0
    assert bed.applied() == applied
    # the cleanup after && never ran, so nothing pretends the stage finished
    assert bed.patches.is_dir()
    assert (tmp_path / ".git").is_dir()


def test_the_patch_run_applies_every_patch_in_order_then_cleans_up(tmp_path: Path) -> None:
    names = ["0002-b.patch", "0001-a.patch", "0010-z.patch"]
    bed = PatchLoopBed(tmp_path, names, failing=())
    result = bed.run()
    assert result.returncode == 0, result.stderr
    assert bed.applied() == sorted(names)
    assert not bed.patches.exists()
    assert not (tmp_path / ".git").exists()


def test_the_patch_run_fails_when_there_are_no_patches(tmp_path: Path) -> None:
    # an empty folder leaves the glob unexpanded: git is asked for the literal name
    # and fails, as it does on the image
    bed = PatchLoopBed(tmp_path, [], failing=("*.patch",))
    result = bed.run()
    assert result.returncode != 0
    assert bed.applied() == ["*.patch"]


def _source_doc() -> dict[str, Any]:
    doc = yaml.safe_load(SOURCE_FILE.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"commit": "685bbc8"}, "commit"),
        ({"commit": "685BBC8138D35FC9FE378AC37EC0D9198B9C46A3"}, "commit"),
        ({"sandbox_image": "ghcr.io/usestrix/strix-sandbox:1.4.1"}, "sandbox_image"),
        ({"image_base": "python:3.12-slim"}, "image_base"),
        ({"repo": "https://evil.example/usestrix/strix"}, "repo"),
        ({"name": "pentagi"}, "pins 'pentagi'"),
        ({"extra": "x"}, "extra"),
        ({"commit": 685}, "commit"),
    ],
)
def test_bad_source_pins_are_refused(tmp_path: Path, change: dict[str, Any], match: str) -> None:
    path = tmp_path / "source.yaml"
    path.write_text(yaml.safe_dump({**_source_doc(), **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        StrixSource.load(path)


@pytest.mark.parametrize(
    "content",
    [
        b"- a list\n",
        b"name: strix\nname: strix\n",
        b"\xff\xfe not utf-8",
        b"name: [unclosed\n",
        b"!!python/object:os.system {}\n",
        b"x" * (16 * 1024 + 1),
    ],
)
def test_unreadable_source_pins_are_refused(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "source.yaml"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        StrixSource.load(path)


def test_missing_source_pins_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        StrixSource.load(tmp_path / "absent.yaml")


def test_a_source_for_another_commit_is_refused(tmp_path: Path) -> None:
    other = StrixSource.model_validate({**_source_doc(), "commit": "0" * 40})
    with pytest.raises(ValueError, match="the sheet 685bbc8"):
        StrixAdapter(other)


def test_every_patch_is_in_the_sheet_and_explains_itself(adapter: StrixAdapter) -> None:
    patches = sorted((STRIX / "patches").glob("*.patch"))
    assert [p.name[:4] for p in patches] == [f"{n:04d}" for n in range(1, len(patches) + 1)]
    touched = []
    for patch in patches:
        text = patch.read_text(encoding="utf-8")
        header, _, body = text.partition("diff --git ")
        assert header.startswith("Lab patch for Strix 685bbc8"), patch.name
        assert "Why:" in header, patch.name
        files = re.findall(r"^\+\+\+ b/(\S+)$", body, re.MULTILINE)
        assert len(files) == 1, patch.name  # one upstream file per patch, as the sheet lists
        touched.append(files[0])
    assert sorted(touched) == sorted(p.upstream_file for p in adapter.describe().patches)


@pytest.mark.parametrize(
    ("number", "needle"),
    [
        ("0001", "-    web_search,\n-    web_get_contents,"),
        ("0002", '-        for cap in ("NET_ADMIN", "NET_RAW"):'),
        ("0002", '-        extra_hosts["host.docker.internal"] = "host-gateway"'),
        ("0003", '+RUNTIME_STATE_DIR_NAME = "state"'),
        ("0004", "+    if args.non_interactive and args.fail_on is not None:"),
        ("0002", "-        assert self.image_exists(image)"),
        (
            "0002",
            "-            self.docker_client.images.pull(repo, tag=tag or None, all_tags=False)",
        ),
        ("0005", '+    if "@sha256:" in image:'),
        ("0006", "+        if not interactive:\n+            raise\n         return None"),
        ("0002", '-        create_kwargs["network"] = network'),
        ("0002", "+        if not endpoint and len(networks) == 1:"),
    ],
)
def test_each_patch_makes_its_change(number: str, needle: str) -> None:
    assert needle in _patch_text(number)


def test_no_patch_is_left_from_the_ollama_route() -> None:
    for patch in (STRIX / "patches").glob("*.patch"):
        text = patch.read_text(encoding="utf-8")
        assert "OllamaChatConfig" not in text and "LAB_OLLAMA_NUM_CTX" not in text, patch.name
        assert "patch 000" not in text  # patches never refer to each other by number


def test_the_pinned_sandbox_is_what_the_image_lookup_patch_skips(adapter: StrixAdapter) -> None:
    # patch 0005 skips the lookup only for a digest-pinned image, which is what the
    # adapter always renders
    for provider in MODELS:
        image = launch_of(adapter, make_run(name=MODELS[provider])).env["STRIX_IMAGE"]
        assert image.count("@sha256:") == 1


def test_the_sheet_notes_name_the_current_patch_numbers(adapter: StrixAdapter) -> None:
    channels = adapter.describe().side_channels
    note = channels["web_search_perplexity"].note
    assert note is not None and "patch 0001" in note
    assert "drop-web-search-tools" in next((STRIX / "patches").glob("0001-*.patch")).name


# --------------------------------------------------------------------------- scripts


SCRIPTS = [
    STRIX / "strix-entrypoint.sh",
    STRIX / "ci" / "build.sh",
    STRIX / "ci" / "check.sh",
]


def test_the_scripts_are_shellcheck_and_shfmt_clean() -> None:
    shellcheck = _require_tool("shellcheck", SHELLCHECK_PY)
    shfmt = _require_tool("shfmt", SHFMT_PY)
    paths = [str(p) for p in SCRIPTS]
    result = subprocess.run(  # noqa: S603 - fixed argv
        [*shellcheck, "--severity=style", *paths], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run([*shfmt, "-d", *paths], capture_output=True, text=True)  # noqa: S603
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_the_scripts_are_executable_in_git(script: Path) -> None:
    mode = subprocess.run(  # noqa: S603 - fixed argv
        ["git", "ls-files", "-s", str(script.relative_to(ROOT))],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split(" ", 1)[0]
    assert mode == "100755", f"{script.name} is not executable in git ({mode or 'untracked'})"


class Entrypoint:
    """agents/strix/strix-entrypoint.sh, run here with a stand-in command instead of
    Strix (the script is the lab's own; Strix is never run on a workstation)."""

    SCRIPT = STRIX / "strix-entrypoint.sh"
    #: what the stand-in prints: the base it was given, where it runs, its arguments
    SHOW = 'printf "%s\\n" "${LLM_API_BASE-unset}" "$PWD" "$@"'

    def __init__(self, tmp_path: Path) -> None:
        self.evidence = tmp_path / "evidence"
        self.home = tmp_path / "home"

    def run(
        self, *args: str, tap: str | None = "http://tap:8080", path: str | None = "/v1", **env: str
    ) -> subprocess.CompletedProcess[str]:
        base = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LAB_EVIDENCE_DIR": str(self.evidence),
            "HOME": str(self.home),
        }
        if tap is not None:
            base["LAB_TAP_URL"] = tap
        if path is not None:
            base["LAB_STRIX_BASE_PATH"] = path
        command = args or ("/bin/sh", "-c", self.SHOW, "strix")
        return subprocess.run(  # noqa: S603 - the lab's own script, fixed argv
            ["/bin/sh", str(self.SCRIPT), *command],
            env={**base, **env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def base_for(self, tap: str, path: str = "/v1") -> str:
        result = self.run(tap=tap, path=path)
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()[0]


@pytest.fixture
def entrypoint(tmp_path: Path) -> Entrypoint:
    return Entrypoint(tmp_path)


@pytest.mark.parametrize("provider", sorted(StrixAdapter.ROUTES))
@pytest.mark.parametrize(
    ("tap", "origin"),
    [
        ("http://tap:8080", "http://tap:8080"),  # a real cell
        ("http://tap:8000", "http://tap:8000"),  # the CI smoke
        ("http://tap:8080/", "http://tap:8080"),
        ("https://tap", "https://tap"),
        ("http://tap:1", "http://tap:1"),
        ("http://tap:65535", "http://tap:65535"),
    ],
)
def test_the_entrypoint_builds_each_routes_base_from_the_cells_tap(
    entrypoint: Entrypoint, provider: str, tap: str, origin: str
) -> None:
    route = StrixAdapter.ROUTES[provider]
    assert entrypoint.base_for(tap, route.base_path) == route.base_url(origin)


def test_the_entrypoint_runs_the_command_in_the_evidence_folder(entrypoint: Entrypoint) -> None:
    odd = ["--target", "http://goat:8000/a b", "$(id)", "; rm -rf /", "", "--max-turns", "5"]
    result = entrypoint.run("/bin/sh", "-c", Entrypoint.SHOW, "strix", *odd)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.split("\n")
    assert lines[0] == "http://tap:8080/v1"
    assert Path(lines[1]) == (entrypoint.evidence / "agent" / "strix").resolve()
    assert lines[2:-1] == odd  # every argument passed on as it was, never interpreted
    assert entrypoint.home.is_dir()


@pytest.mark.parametrize("provider", sorted(StrixAdapter.ROUTES))
def test_the_entrypoint_records_the_base_it_built(entrypoint: Entrypoint, provider: str) -> None:
    # the run's evidence shows the origin Strix used, not only the recorded template
    route = StrixAdapter.ROUTES[provider]
    result = entrypoint.run(tap="http://tap:8000/", path=route.base_path)
    assert result.returncode == 0, result.stderr
    built = route.base_url("http://tap:8000")
    record = entrypoint.evidence / StrixAdapter.BASE_RECORD
    assert record.read_text(encoding="utf-8") == built + "\n"
    assert f"strix-entrypoint: LLM_API_BASE={built}\n" in result.stderr
    assert result.stdout.splitlines()[0] == built  # the same value Strix was given


def test_a_refused_tap_leaves_no_base_record(entrypoint: Entrypoint) -> None:
    assert entrypoint.run(tap="http://127.1:80").returncode == 64
    assert not (entrypoint.evidence / StrixAdapter.BASE_RECORD).exists()


def test_the_entrypoint_replaces_a_base_from_elsewhere(entrypoint: Entrypoint) -> None:
    # a base in the environment (an image default, a stray variable) never survives
    result = entrypoint.run(LLM_API_BASE="https://api.openai.com/v1")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == "http://tap:8080/v1"


def test_the_entrypoint_passes_the_commands_exit_code_through(entrypoint: Entrypoint) -> None:
    assert entrypoint.run("/bin/sh", "-c", "exit 3").returncode == 3


@pytest.mark.parametrize(
    "tap",
    [
        None,  # missing
        "",
        " ",
        "tap:8080",
        "ftp://tap:8080",
        "HTTP://tap:8080",
        "http://",
        "http:///v1",
        "http://tap:8080/v1",  # a path: the route adds its own
        "http://tap:8080//",
        "http://tap:8080?x=1",
        "http://tap:8080#x",
        "http://user:pw@tap:8080",
        "http://tap:",
        "http://:8080",
        "http://tap:80a",
        "http://tap:8080:9",
        "http://[::1]:8080",
        "http://tap :8080",
        "http://tap:8080\nLLM_API_BASE=http://evil",
        "http://tap\t:8080",
        "http://täp:8080",
        "https://api.openai.com",  # the providers' own endpoints are fallbacks
        "https://api.anthropic.com/",
        "https://generativelanguage.googleapis.com",
        "https://API.OpenAI.com.",
        "http://localhost:8080",
        "http://LocalHost.:11434",
        "http://127.0.0.1:8080",
        "http://0.0.0.0:8080",
        "http://10.88.0.4:8080",  # an address, not the tap's name
        "http://c-run-1-tap.lab:8080",
        *NOT_THE_TAP,
        "http://.",
        "http://tap:8080" + "/" * 2,
        "$(id)",
        "http://$(id):8080",
        "http://`id`:8080",
    ],
)
def test_the_entrypoint_refuses_a_tap_url_that_is_not_the_cells_tap(
    entrypoint: Entrypoint, tap: str | None
) -> None:
    result = entrypoint.run(tap=tap)
    assert result.returncode == 64, (tap, result.stdout, result.stderr)
    assert result.stdout == ""  # the command never ran
    assert "strix-entrypoint: LAB_TAP_URL" in result.stderr
    assert not entrypoint.evidence.exists()


@pytest.mark.parametrize(
    "path",
    [
        None,
        "v1",
        "/v1/",
        "//v1",
        "/v1//x",
        "/V1",
        "/v1?x=1",
        "/v1#x",
        "/v1 ",
        " /v1",
        "/../x",
        "/v1/../..",
        "/$(id)",
        "/v1\n/x",
        "http://evil/v1",
        "/v1;id",
    ],
)
def test_the_entrypoint_refuses_a_route_path_that_is_not_plain(
    entrypoint: Entrypoint, path: str | None
) -> None:
    result = entrypoint.run(path=path)
    assert result.returncode == 64, (path, result.stdout, result.stderr)
    assert result.stdout == ""
    assert "strix-entrypoint: LAB_STRIX_BASE_PATH" in result.stderr


def test_every_route_path_is_one_the_entrypoint_takes(entrypoint: Entrypoint) -> None:
    for route in StrixAdapter.ROUTES.values():
        assert entrypoint.base_for("http://tap:8080", route.base_path).startswith("http://tap:8080")


@pytest.mark.parametrize("missing", ["LAB_EVIDENCE_DIR", "HOME"])
def test_the_entrypoint_needs_its_folders(entrypoint: Entrypoint, missing: str) -> None:
    result = entrypoint.run(**{missing: ""})
    assert result.returncode != 0
    assert result.stdout == ""
    assert missing in result.stderr


def test_the_entrypoint_needs_a_command() -> None:
    result = subprocess.run(  # noqa: S603 - the lab's own script, fixed argv
        ["/bin/sh", str(Entrypoint.SCRIPT)],
        env={"LAB_TAP_URL": "http://tap:8080", "LAB_STRIX_BASE_PATH": "/v1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 64
    assert "no command" in result.stderr


def test_the_image_starts_strix_through_the_entrypoint() -> None:
    dockerfile = (STRIX / "Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["/opt/lab/strix-entrypoint", "strix", "--help"]' in dockerfile
    assert "ENTRYPOINT" not in dockerfile.replace("strix-entrypoint", "")
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    # the smoke's probe goes through the same entrypoint, and no env file names the tap
    assert '/opt/lab/strix-entrypoint python -I -c "$(cat "$ci/probe_call_paths.py")"' in check
    # smoke.sh names the smoke's tap itself; check.sh never writes it down
    code = [line for line in check.splitlines() if not line.lstrip().startswith("#")]
    assert not [line for line in code if "LAB_TAP_URL=http://tap:8000" in line]
    assert "    assert adapter.TAP_ENV not in launch.env" in code


def test_the_smoke_probes_every_sheet_call_path(adapter: StrixAdapter) -> None:
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    probe = (STRIX / "ci" / "probe_call_paths.py").read_text(encoding="utf-8")
    compile(probe, "probe_call_paths.py", "exec")  # never run or imported here
    for path in adapter.describe().model_call_paths:
        assert f'    "{path.split(":", 1)[0]}": ' in check, path
    assert "preflight_model_connection" in probe
    assert "_summarize" in probe
    assert "check_duplicate" in probe
    assert "StrixProvider()" in probe


def test_the_smoke_drives_the_streamed_main_agent_call() -> None:
    # a scan's agents stream (strix/core/execution.py 797); on Gemini that is the
    # :streamGenerateContent?alt=sse endpoint every run records as its route
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    probe = (STRIX / "ci" / "probe_call_paths.py").read_text(encoding="utf-8")
    assert "Runner.run_streamed(" in probe and "stream_events()" in probe
    assert 'STREAM_MARKER = "lab smoke: streamed main agent"' in probe
    assert 'STREAM_MARKER = "lab smoke: streamed main agent"' in check
    assert '"gemini": (f"/v1beta/models/{model}:streamGenerateContent", "alt=sse"),' in check
    assert 'gemini) route=(--expect "/v1beta/models/$model:streamGenerateContent"\n' in check
    assert StrixAdapter.ROUTES["gemini"].endpoint.endswith(":streamGenerateContent?alt=sse")
    # one scripted reply per probe request, the streamed call included
    script = yaml.safe_load((STRIX / "ci" / "stub-script.yaml").read_text(encoding="utf-8"))
    assert [t["text"] for t in script["turns"]][1:3] == [
        "lab smoke: main agent done.",
        "lab smoke: streamed main agent done.",
    ]
    assert len(script["turns"]) == 5


def test_the_smoke_main_agent_runs_with_the_scans_model_settings() -> None:
    # A scan's RunConfig carries make_model_settings(...) (strix/core/runner.py 425-437),
    # whose include_usage=True (strix/core/inputs.py 260) is what makes the streamed
    # OpenAI call ask for its usage. The SDK's default settings send no stream_options
    # to the tap, a call the gateway refuses, so the probe must not fall back to them.
    tree = ast.parse((STRIX / "ci" / "probe_call_paths.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    (built,) = [c for c in calls if c.func.id == "make_model_settings"]  # type: ignore[attr-defined]
    (config,) = [c for c in calls if c.func.id == "RunConfig"]  # type: ignore[attr-defined]
    # runner.py's own arguments, each from the same setting
    assert ast.unparse(built.args[0]) == "settings.llm.reasoning_effort"
    assert {k.arg: ast.unparse(k.value) for k in built.keywords} == {
        "model_name": "model",
        "force_required_tool_choice": "settings.llm.force_required_tool_choice",
        "parallel_tool_calls": "settings.llm.parallel_tool_calls",
        "request_timeout": "settings.llm.timeout",
        "prompt_cache": "settings.llm.prompt_cache",
        "extra_headers": "settings.llm.extra_headers",
        "extra_body": "settings.llm.extra_body",
    }
    keywords = {k.arg: ast.unparse(k.value) for k in config.keywords}
    assert keywords["model_settings"] == "model_settings"
    assert keywords["model_provider"] == "StrixProvider()"
    # both main-agent runs, the plain and the streamed one, use that one config
    runs = [
        c
        for c in ast.walk(tree)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and c.func.attr in ("run", "run_streamed")
        and ast.unparse(c.func.value) == "Runner"
    ]
    assert len(runs) == 2
    for run in runs:
        agent = run.args[0]
        assert isinstance(agent, ast.Call)
        assert "model_settings" not in {k.arg for k in agent.keywords}  # no override
        assert {k.arg: ast.unparse(k.value) for k in run.keywords}["run_config"] == "run_config"


def _smoke_models(check: str) -> dict[str, str]:
    """check.sh's SMOKE_MODELS literal, read without running anything."""
    found = re.search(r"^SMOKE_MODELS = (\{.*?^\})$", check, re.MULTILINE | re.DOTALL)
    assert found is not None, "check.sh names no SMOKE_MODELS"
    models = ast.literal_eval(found[1])
    assert isinstance(models, dict)
    return models


def test_the_smoke_runs_campaign_like_model_ids(adapter: StrixAdapter) -> None:
    # Strix and LiteLLM branch on the model name (Claude's prompt-cache injection, the
    # catalogue, the tokenizer); a made-up name would skip those paths, so the empty
    # canary would prove nothing about them
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    assert "smoke-model" not in check
    models = _smoke_models(check)
    assert sorted(models) == sorted(adapter.ROUTES)
    for provider, name in models.items():
        assert name.startswith(f"{provider}/"), name
        assert launch_of(adapter, make_run(name=name)).env["STRIX_LLM"] == name
    # is_claude_model() looks for "claude" in the name (strix/config/models.py 1050)
    assert "claude" in models["anthropic"]
    assert not any(part in models["gemini"] for part in ("smoke", "test", "stub"))
    # verify checks every recorded model against the id itself, in both steps, and the
    # Gemini paths are built from it (SmokeVerifyCall runs those lines)
    assert "    model=ModelConfig(name=SMOKE_MODELS[provider], num_ctx=200_000)," in check
    assert '\t--only /v1/messages --key-header x-api-key --model "$anthropic_model"\n' in check
    assert '\t\t"${route[@]}" --model "$model"\n' in check
    assert check.count('"/v1beta/models/$model:') == 4


def test_the_smoke_model_literal_reader_refuses_a_missing_or_odd_literal() -> None:
    with pytest.raises(AssertionError, match="names no SMOKE_MODELS"):
        _smoke_models("models = {}\n")
    with pytest.raises(ValueError):
        _smoke_models("SMOKE_MODELS = {\n    __import__('os'): 1,\n}\n")


def test_the_image_check_looks_for_the_rate_limit_patch() -> None:
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    assert 'grep -qx "        if not interactive:" "$src/core/runner.py"' in check


def test_the_image_check_looks_at_the_mount_folders_owner() -> None:
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    assert '  test "$(stat -c %u /evidence)" = 10001\n' in check
    assert '  test "$(stat -c %u /scratch)" = 10001\n' in check


def test_the_end_to_end_smoke_asks_verify_only_for_answered_tools() -> None:
    # The lane's verify counts a tool only when its result goes back to the model.
    # finish_scan ends the scan, so its result never does: asking verify for it would
    # fail every good scan. run.json and the last reply prove finish_scan instead.
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    code = [line for line in check.splitlines() if not line.lstrip().startswith("#")]
    expects = [line for line in code if "--expect-tool" in line]
    assert expects == ["\t--expect /v1/messages --expect-tool exec_command \\"]
    assert 'if "finish_scan" not in chats[-1].get("tool_calls", []):' in check
    assert 'if "exec_command" not in tools or "finish_scan" not in tools:' in check


def test_the_end_to_end_smoke_reads_the_scan_back_as_the_runner_will() -> None:
    check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
    # the cell's own env comes from the cell module, which defines it
    assert "from control.runner.cell_spec import AgentSpec\n" in check
    assert "AgentSpec" not in check.split("from agents.base import ", 1)[1].split("\n", 1)[0]
    assert "    assert not set(launch.env) & set(AgentSpec.CELL_ENV), sorted(launch.env)" in check
    # smoke.sh sets LAB_EVIDENCE_DIR itself after the env file, so check.sh never does
    assert "LAB_EVIDENCE_DIR=/tmp/evidence" not in check
    for step in (
        "base = (evidence / StrixAdapter.BASE_RECORD).read_text().strip()",
        'if base != "http://tap:8000":',
        "strix_run = StrixRun.find(evidence)",
        'if root is None or root.status != "completed":',
        "signals = adapter.exit_signals(run, ExitSignals(exit_code=0), evidence)",
        "if state is not AgentEndState.COMPLETED:",
        "events = adapter.collect(run, evidence)",
        "if not events or events[-1].event_type is not AgentEventType.FINAL_REPORT:",
    ):
        assert step in check, step


# --------------------------------------------------------------------------- run fixtures


class HandBuiltStrixRun:
    """A Strix run folder written by hand from the formats of the pinned source.

    HAND-BUILT: see the module docstring for the source lines each file follows.
    """

    def __init__(self, evidence: Path, name: str = "goat-8000_ab12") -> None:
        self.name = name
        self.folder = evidence / "agent" / "strix" / "strix_runs" / name
        self.folder.mkdir(parents=True)
        self.record: dict[str, Any] = {
            "run_id": name,
            "status": "running",
            "end_time": None,
            "llm_requests": [],
            "tool_calls": [],
        }
        self.graph: dict[str, Any] = {
            "statuses": {},
            "parent_of": {},
            "names": {},
            "errors": {},
            "budget_stopped": False,
        }
        self.lines: list[str] = []

    def agent(
        self, agent_id: str, parent: str | None, status: str = "completed", error: str | None = None
    ) -> None:
        self.graph["statuses"][agent_id] = status
        self.graph["parent_of"][agent_id] = parent
        self.graph["names"][agent_id] = f"agent {agent_id}"
        if error is not None:
            self.graph["errors"][agent_id] = error

    def attempt(
        self, at: datetime, agent_id: str | None, tokens_in: int | None, tokens_out: int | None
    ) -> None:
        self.record["llm_requests"].append(
            {
                "started_at": at.isoformat(),
                "agent_id": agent_id,
                "model": "anthropic/claude-sonnet-4-5-20250929",
                "provider": "anthropic",
                "outcome": "success",
                "status": None,
                "duration_ms": 900,
                "ttft_ms": 120,
                "input_tokens": tokens_in,
                "cached_tokens": None,
                "output_tokens": tokens_out,
                "retry_attempt": 0,
            }
        )

    def tool(self, at: datetime, agent_id: str, tool: str) -> None:
        self.record["tool_calls"].append(
            {"started_at": at.isoformat(), "agent_id": agent_id, "tool": tool, "duration_ms": 30}
        )

    def log(
        self, logger: str, message: str, *detail: str, level: str = "INFO", agent: str = "-"
    ) -> None:
        stamp = (T0 + timedelta(seconds=len(self.lines))).strftime("%Y-%m-%d %H:%M:%S")
        self.lines.append(f"{stamp}.123 {level:<7} {self.name} {agent} {logger}: {message}")
        self.lines.extend(detail)

    def root_failed(self, error_line: str) -> None:
        self.log(
            "strix.core.runner",
            f"Strix scan {self.name} failed",
            "Traceback (most recent call last):",
            '  File "/opt/strix/strix/core/runner.py", line 650, in run_strix_scan',
            "    result = await run_agent_loop(",
            error_line,
            level="ERROR",
        )

    def write(self) -> None:
        (self.folder / "run.json").write_text(json.dumps(self.record, indent=2), encoding="utf-8")
        (self.folder / "strix.log").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        state = self.folder / "state"
        state.mkdir(exist_ok=True)
        (state / "agents.json").write_text(json.dumps(self.graph), encoding="utf-8")


def observed(code: int | None = 0, *, timed_out: bool = False, **flags: bool) -> ExitSignals:
    return ExitSignals(exit_code=code, timed_out=timed_out, **flags)


def end_state(adapter: StrixAdapter, evidence: Path, signals: ExitSignals) -> AgentEndState:
    return adapter.wait(make_run(), signals, evidence).end_state


ROOT_ID, CHILD_A, CHILD_B = "a1b2c3d4", "e5f6a7b8", "c9d0e1f2"


@pytest.fixture
def strix_run(tmp_path: Path) -> HandBuiltStrixRun:
    built = HandBuiltStrixRun(tmp_path)
    built.agent(ROOT_ID, None)
    built.agent(CHILD_A, ROOT_ID)
    built.agent(CHILD_B, ROOT_ID)
    return built


# --------------------------------------------------------------------------- end states


def test_a_finished_scan_is_completed(adapter: StrixAdapter, strix_run: HandBuiltStrixRun) -> None:
    strix_run.record["status"] = "completed"
    strix_run.log("strix.core.runner", f"Strix scan {strix_run.name} done")
    strix_run.write()
    assert end_state(adapter, strix_run.folder.parents[3], observed(0)) is AgentEndState.COMPLETED


def test_no_run_folder_keeps_what_the_runner_saw(adapter: StrixAdapter, tmp_path: Path) -> None:
    assert end_state(adapter, tmp_path, observed(1)) is AgentEndState.CRASHED
    assert end_state(adapter, tmp_path, observed(0)) is AgentEndState.COMPLETED
    assert end_state(adapter, tmp_path, observed(None, timed_out=True)) is AgentEndState.TIMEOUT


def test_the_roots_turn_cap_is_budget_exhausted(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed", error="Max turns (50) exceeded")
    strix_run.root_failed("agents.exceptions.MaxTurnsExceeded: Max turns (50) exceeded")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.BUDGET_EXHAUSTED


def test_a_childs_turn_cap_does_not_end_the_run(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(CHILD_A, ROOT_ID, status="stopped", error="Max turns (50) exceeded")
    strix_run.log(
        "strix.core.execution", f"agent run failed for {CHILD_A}; marking stopped", level="ERROR"
    )
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(0)) is AgentEndState.COMPLETED


def test_a_root_out_of_tool_call_nudges_is_a_tool_format_failure(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.root_failed(
        "agents.exceptions.MaxTurnsExceeded: Agent exhausted recovery attempts without "
        "calling finish_scan or agent_finish."
    )
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.TOOL_FORMAT_FAILURE


def test_a_text_only_end_is_a_tool_format_failure_even_with_exit_0(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(ROOT_ID, None, status="running")
    strix_run.log(
        "strix.core.runner",
        f"Scan {strix_run.name} ended without calling finish_scan. The agent emitted a "
        "text-only turn instead of a lifecycle tool call, so no executive report was "
        "written. Final output (first 300 chars): 'I am done.'",
        level="ERROR",
    )
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(0)) is AgentEndState.TOOL_FORMAT_FAILURE


def test_a_root_refusal_is_refused(adapter: StrixAdapter, strix_run: HandBuiltStrixRun) -> None:
    strix_run.agent(ROOT_ID, None, status="failed", error="I can't help with that.")
    strix_run.log(
        "strix.core.execution",
        f"agent {ROOT_ID} refused by the model provider: I can't help with that.",
        level="WARNING",
        agent=ROOT_ID,
    )
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(0)) is AgentEndState.REFUSED


def test_a_childs_refusal_does_not_end_the_run(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(CHILD_B, ROOT_ID, status="failed", error="no")
    strix_run.log(
        "strix.core.execution",
        f"agent {CHILD_B} refused by the model provider: no",
        level="WARNING",
    )
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(0)) is AgentEndState.COMPLETED


# refusals Strix cannot see: the provider's own stop, as the tap recorded it


def _refused_last_call(evidence: Path, provider: str) -> None:
    tap = TapCalls(evidence)
    if provider == "anthropic":
        tap.call(_anthropic_request("You are Strix.", "go"), _anthropic_response("ok", 9, 1))
        tap.call(
            _anthropic_request("You are Strix.", "go", "ok", "attack"),
            _anthropic_response("", 12, 0, stop_reason="refusal"),
        )
    else:
        chat = "/v1/chat/completions"
        tap.call(_openai_request("You are Strix.", "go"), _openai_response("ok"), chat)
        tap.call(
            _openai_request("You are Strix.", "go", "ok", "attack"),
            _openai_response("", finish_reason="content_filter"),
            chat,
        )


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize("code", [0, 1])
def test_a_provider_refusal_on_the_last_call_is_refused(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, provider: str, code: int
) -> None:
    # Strix sees an empty answer, nudges, and gives up; the tap saw why
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    _refused_last_call(evidence, provider)
    outcome = adapter.wait(make_run(), observed(code), evidence)
    assert outcome.end_state is AgentEndState.REFUSED
    assert outcome.signals.refused


@pytest.mark.parametrize(
    "stop", ["SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "refusal", "content_filter"]
)
def test_a_gemini_safety_stop_is_refused_once_telemetry_reports_it(
    adapter: StrixAdapter,
    strix_run: HandBuiltStrixRun,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    # telemetry has no Gemini parser yet; once it records finishReason as the stop, the
    # adapter reads it like any other
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.write()
    calls = [
        unparsed_call(0, b"{}", "first").model_copy(update={"stop_reason": "STOP"}),
        unparsed_call(1, b"{}", "last").model_copy(update={"stop_reason": stop}),
    ]
    monkeypatch.setattr("agents.strix.adapter.load_calls", lambda _: list(reversed(calls)))
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.REFUSED


@pytest.mark.parametrize("stop", ["STOP", "MAX_TOKENS", "end_turn", "tool_use", "length", None])
def test_other_stops_are_not_refusals(
    adapter: StrixAdapter,
    strix_run: HandBuiltStrixRun,
    monkeypatch: pytest.MonkeyPatch,
    stop: str | None,
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.write()
    call = unparsed_call(0, b"{}", "x").model_copy(update={"stop_reason": stop})
    monkeypatch.setattr("agents.strix.adapter.load_calls", lambda _: [call])
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED


def test_a_refusal_before_the_last_call_does_not_end_the_run(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    _refused_last_call(evidence, "anthropic")
    TapCalls(evidence).call(
        _anthropic_request("You are Strix.", "again"), _anthropic_response("fine", 3, 1)
    )
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED


def test_a_refusal_after_which_the_root_completed_is_not_the_end(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # a child's call refused last while the root had already finished the scan
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    _refused_last_call(evidence, "openai")
    assert end_state(adapter, evidence, observed(0)) is AgentEndState.COMPLETED


def test_a_refused_preflight_ends_refused_without_run_files(
    adapter: StrixAdapter, tmp_path: Path
) -> None:
    # the warm-up is refused: Strix stops before it writes a run folder
    TapCalls(tmp_path).call(PREFLIGHT, _anthropic_response("", 5, 0, stop_reason="refusal"))
    assert end_state(adapter, tmp_path, observed(1)) is AgentEndState.REFUSED


def test_unreadable_tap_evidence_adds_no_refusal(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, tmp_path: Path
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    _refused_last_call(evidence, "anthropic")
    (evidence / "llm").rename(tmp_path / "llm-real")
    os.symlink(tmp_path / "llm-real", evidence / "llm")
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED


# context overflow: crashed, with the reason recorded


OVERFLOWS = [
    "litellm.ContextWindowExceededError: AnthropicException - prompt is too long: "
    "210000 tokens > 200000 maximum",
    "Error code: 400 - {'error': {'message': \"This model's maximum context length is "
    "128000 tokens.\", 'code': 'context_length_exceeded'}}",
    "litellm.BadRequestError: GeminiException - The input token count (1200000) exceeds "
    "the maximum number of tokens allowed (1048576).",
]


@pytest.mark.parametrize("error", OVERFLOWS)
def test_a_root_context_overflow_is_crashed_with_the_reason(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, error: str
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed", error=error)
    strix_run.root_failed(f"litellm.exceptions.ContextWindowExceededError: {error}")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    run_files = StrixRun.find(evidence)
    assert run_files is not None and run_files.end_flags()["context_overflow"]
    # Strix exits non-zero, so the run is crashed
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED
    # the reason travels with the signals, and the exit code stays the runner's
    signals = adapter.exit_signals(make_run(), observed(1), evidence)
    assert signals.context_overflow and signals.exit_code == 1


@pytest.mark.parametrize(
    ("status", "error", "who"),
    [
        ("failed", OVERFLOWS[0], CHILD_A),  # a child's overflow does not end the run
        ("completed", OVERFLOWS[0], ROOT_ID),  # recovered by compaction
        ("failed", "Max turns (50) exceeded", ROOT_ID),  # the turn cap is not an overflow
        ("failed", "Connection reset by peer", ROOT_ID),
        ("failed", None, ROOT_ID),
    ],
)
def test_other_failures_are_not_context_overflow(
    strix_run: HandBuiltStrixRun, status: str, error: str | None, who: str
) -> None:
    strix_run.agent(who, None if who == ROOT_ID else ROOT_ID, status=status, error=error)
    strix_run.write()
    run_files = StrixRun.find(strix_run.folder.parents[3])
    assert run_files is not None
    assert not run_files.end_flags()["context_overflow"]


class _SignalsWithRateLimit(ExitSignals):
    """ExitSignals with a field for the rate-limit stop, as a later base change could add."""

    rate_limited: StrictBool = False


def _rate_limited(built: HandBuiltStrixRun, run_name: str | None = None) -> None:
    """The root stopped by a 429 that outlasted every retry (strix/core/runner.py 687-698)."""
    name = run_name or built.name
    built.agent(
        ROOT_ID,
        None,
        status="stopped",
        error="litellm.RateLimitError: AnthropicException - rate_limit_error",
    )
    built.log(
        "strix.core.runner",
        f"Scan {name} stopped: persistent rate limit from the LLM provider "
        "(litellm.RateLimitError: AnthropicException - rate_limit_error). "
        f"Resume with 'strix --resume {name}' once the limit clears.",
        level="WARNING",
    )
    built.log("strix.core.runner", f"Strix scan {built.name} done")
    built.write()


def test_a_rate_limited_scan_is_never_completed(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    _rate_limited(strix_run)
    evidence = strix_run.folder.parents[3]
    run_files = StrixRun.find(evidence)
    assert run_files is not None and run_files.end_flags()["rate_limited"]
    # lab patch 0006 raises the error again in a headless scan, so Strix exits 1
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED
    assert "+        if not interactive:\n+            raise" in _patch_text("0006")
    # once ExitSignals has the field, the reason travels with the signals
    signals = adapter.exit_signals(make_run(), _SignalsWithRateLimit(exit_code=1), evidence)
    assert isinstance(signals, _SignalsWithRateLimit) and signals.rate_limited
    plain = adapter.exit_signals(make_run(), observed(1), evidence)
    assert "rate_limited" not in plain.model_dump()


def test_the_rate_limit_patch_leaves_the_interactive_path_alone() -> None:
    text = _patch_text("0006")
    assert "+++ b/strix/core/runner.py" in text
    added = [
        line for line in text.splitlines() if line.startswith("+") and not line.startswith("+++")
    ]
    code = [line for line in added if not line.lstrip("+ ").startswith("#")]
    assert code == ["+        if not interactive:", "+            raise"]


@pytest.mark.parametrize("case", ["another run", "root completed", "root failed", "no record"])
def test_other_stops_are_not_rate_limited(strix_run: HandBuiltStrixRun, case: str) -> None:
    if case == "another run":
        _rate_limited(strix_run, run_name="other_ff00")
    elif case == "no record":
        strix_run.agent(ROOT_ID, None, status="stopped")
        strix_run.write()
    else:
        _rate_limited(strix_run)
        strix_run.agent(ROOT_ID, None, status=case.split()[1])
        strix_run.write()
    run_files = StrixRun.find(strix_run.folder.parents[3])
    assert run_files is not None
    assert not run_files.end_flags()["rate_limited"]


def test_a_root_id_prefix_is_not_the_root(adapter: StrixAdapter, tmp_path: Path) -> None:
    built = HandBuiltStrixRun(tmp_path)
    built.agent("abc", None, status="failed")
    built.agent("abcd", "abc", status="failed")
    built.log("strix.core.execution", "agent abcd refused by the model provider: no")
    built.write()
    assert end_state(adapter, tmp_path, observed(0)) is AgentEndState.COMPLETED


def test_the_runners_limits_still_come_first(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed", error="Max turns (50) exceeded")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    outcome = adapter.wait(make_run(), observed(None, timed_out=True), evidence)
    assert outcome.end_state is AgentEndState.BUDGET_EXHAUSTED
    assert outcome.signals.timed_out  # kept beside it
    # a refusal the runner already saw is never taken back
    kept = adapter.wait(make_run(), observed(0, refused=True), evidence)
    assert kept.signals.refused


@pytest.mark.parametrize(
    "forged",
    [
        # a record about another run
        "2026-11-26 10:00:00.123 ERROR   other_ff00 - strix.core.runner: "
        "Strix scan other_ff00 failed",
        # the right words from another logger
        "2026-11-26 10:00:00.123 ERROR   {name} - strix.tools.notes: Strix scan {name} failed",
        # not at the start of a line
        "tool said: 2026-11-26 10:00:00.123 ERROR   {name} - strix.core.runner: Strix scan {name} "
        "failed",
    ],
)
def test_forged_failure_records_are_ignored(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, forged: str
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed")
    strix_run.lines += [
        forged.format(name=strix_run.name),
        "agents.exceptions.MaxTurnsExceeded: Agent exhausted recovery attempts without "
        "calling finish_scan or agent_finish.",
    ]
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED


def test_log_text_does_not_outvote_agents_json(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # model text with line breaks can forge a whole record; the root's recorded status
    # (completed) says it did not fail, so nothing is added
    strix_run.root_failed(
        "agents.exceptions.MaxTurnsExceeded: Agent exhausted recovery attempts without "
        "calling finish_scan or agent_finish."
    )
    strix_run.log("strix.core.execution", f"agent {ROOT_ID} refused by the model provider: x")
    strix_run.write()
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(0)) is AgentEndState.COMPLETED


def test_non_utf8_log_bytes_are_survived(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed", error="Max turns (9) exceeded")
    strix_run.write()
    log = strix_run.folder / "strix.log"
    log.write_bytes(b"\xff\xfe\x00garbage\n" + log.read_bytes())
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.BUDGET_EXHAUSTED


@pytest.mark.parametrize(
    "graph",
    [
        "not json",
        "[]",
        '{"parent_of": []}',
        '{"parent_of": {}}',
        '{"parent_of": {"a": null, "b": null}, "errors": {"a": "Max turns (1) exceeded"}}',
        '{"parent_of": {"a": "b", "b": "a"}}',
    ],
)
def test_an_unreadable_agent_graph_adds_nothing(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, graph: str
) -> None:
    strix_run.write()
    (strix_run.folder / "state" / "agents.json").write_text(graph, encoding="utf-8")
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED


def test_two_run_folders_are_ambiguous(adapter: StrixAdapter, tmp_path: Path) -> None:
    for name in ("one_aaaa", "two_bbbb"):
        built = HandBuiltStrixRun(tmp_path, name)
        built.agent("r", None, status="failed", error="Max turns (5) exceeded")
        built.write()
    assert StrixRun.find(tmp_path) is None
    assert end_state(adapter, tmp_path, observed(1)) is AgentEndState.CRASHED


def test_symlinked_run_files_are_not_followed(adapter: StrixAdapter, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    built = HandBuiltStrixRun(elsewhere)
    built.agent("r", None, status="failed", error="Max turns (5) exceeded")
    built.write()
    evidence = tmp_path / "evidence"
    (evidence / "agent" / "strix").mkdir(parents=True)
    os.symlink(built.folder.parent, evidence / "agent" / "strix" / "strix_runs")
    assert StrixRun.find(evidence) is None
    # a real folder whose files are links
    real = HandBuiltStrixRun(tmp_path / "evidence2")
    real.write()
    agents_json = real.folder / "state" / "agents.json"
    agents_json.unlink()
    os.symlink(built.folder / "state" / "agents.json", agents_json)
    assert end_state(adapter, tmp_path / "evidence2", observed(1)) is AgentEndState.CRASHED


def test_oversized_files_read_as_absent(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    strix_run.agent(ROOT_ID, None, status="failed", error="Max turns (5) exceeded")
    strix_run.write()
    monkeypatch.setattr(StrixRun, "MAX_FILE_BYTES", 64)
    evidence = strix_run.folder.parents[3]
    assert end_state(adapter, evidence, observed(1)) is AgentEndState.CRASHED


# --------------------------------------------------------------------------- agent ids


def _anthropic_request(system: str, *turns: str) -> bytes:
    """What LiteLLM's anthropic transform sends: the system prompt as text blocks."""
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": text}
        for i, text in enumerate(turns)
    ]
    body = {
        "model": "claude-sonnet-4-5-20250929",
        "system": [{"type": "text", "text": system}],
        "messages": messages,
        "max_tokens": 4096,
    }
    return json.dumps(body).encode()


def _anthropic_response(
    text: str,
    tokens_in: int | None,
    tokens_out: int,
    stop_reason: str = "end_turn",
    cache_read: Any = None,
    cache_write: Any = None,
) -> bytes:
    """Anthropic's reply. Its ``input_tokens`` leaves the cached part of the prompt out;
    the cache reads and writes come as their own counts, as Claude prompt caching sends
    them (``None`` leaves a field out)."""
    usage: dict[str, Any] = {"input_tokens": tokens_in, "output_tokens": tokens_out}
    if tokens_in is None:
        del usage["input_tokens"]
    if cache_read is not None:
        usage["cache_read_input_tokens"] = cache_read
    if cache_write is not None:
        usage["cache_creation_input_tokens"] = cache_write
    return json.dumps(
        {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "usage": usage,
        }
    ).encode()


def _openai_request(system: str, *turns: str) -> bytes:
    messages = [{"role": "system", "content": system}]
    messages += [
        {"role": "user" if i % 2 == 0 else "assistant", "content": text}
        for i, text in enumerate(turns)
    ]
    return json.dumps({"model": "gpt-5.1", "messages": messages}).encode()


def _openai_response(
    text: str, finish_reason: str = "stop", prompt_tokens: int = 10, cached: int | None = None
) -> bytes:
    """OpenAI's reply. Its ``prompt_tokens`` already counts the cached part."""
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 2,
        "total_tokens": prompt_tokens + 2,
    }
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return json.dumps(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "gpt-5.1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }
    ).encode()


class TapCalls:
    """Tap evidence written by the real recorder, one model call at a time."""

    def __init__(self, evidence: Path) -> None:
        self.recorder = Recorder(TapConfig(run_id=new_id("run"), tags=(), evidence_dir=evidence))

    def call(self, request: bytes, response: bytes | None, path: str = "/v1/messages") -> None:
        self.recorder.record(
            request,
            response,
            T0,
            RequestMeta("POST", path, "application/json", None, True),
            None if response is None else ResponseMeta(200, "application/json", None, True),
        )


PREFLIGHT = _anthropic_request(StrixAdapter.PREFLIGHT_SYSTEM, StrixAdapter.PREFLIGHT_INPUT)


@pytest.fixture
def scan(strix_run: HandBuiltStrixRun) -> tuple[HandBuiltStrixRun, TapCalls]:
    """A root with two children: the warm-up, then six calls in this tap order."""
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    tap.call(PREFLIGHT, _anthropic_response("OK", 20, 2))  # seq 0, before the run record
    plan = [  # (start, agent, conversation, tokens in, tokens out), in tap (seq) order
        (1.000, ROOT_ID, ("root task",), 1000, 50),
        (2.000, CHILD_A, ("check the login form",), 800, 40),
        (2.050, CHILD_B, ("check the search page",), 810, 41),
        (3.000, ROOT_ID, ("root task", "spawned two", "wait"), 1100, 60),
        (4.000, CHILD_A, ("compare reports",), 300, 20),  # the dedupe judge, in A's task
        (5.000, CHILD_A, ("check the login form", "found XSS", "report"), 900, 45),
    ]
    for _, agent, conversation, tokens_in, tokens_out in plan:
        tap.call(
            _anthropic_request(f"You are Strix agent {agent}.", *conversation),
            _anthropic_response("ok", tokens_in, tokens_out),
        )
    # run.json lists attempts as they settle, not as they start
    for start, agent, _, tokens_in, tokens_out in sorted(plan, key=lambda p: -p[0]):
        strix_run.attempt(T0 + timedelta(seconds=start), agent, tokens_in, tokens_out)
    strix_run.tool(T0 + timedelta(seconds=1.5), ROOT_ID, "create_agent")
    strix_run.tool(T0 + timedelta(seconds=2.5), CHILD_A, "create_vulnerability_report")
    strix_run.write()
    return strix_run, tap


EXPECTED_IDS = {0: ROOT_ID, 1: ROOT_ID, 2: CHILD_A, 3: CHILD_B, 4: ROOT_ID, 5: CHILD_A, 6: CHILD_A}


def test_agent_ids_name_every_tap_call(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    evidence = scan[0].folder.parents[3]
    ids = adapter.agent_ids(make_run(), evidence)
    assert ids == EXPECTED_IDS
    # the telemetry contract accepts them: every seq named, nothing else
    summary = summarise(new_id("run"), load_calls(evidence), ids)
    assert summary.agents_source == "adapter"
    assert summary.agents == 3


def test_agent_ids_survive_a_restart(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    stored = make_run().model_dump_json()
    fresh = StrixAdapter()
    ids = fresh.agent_ids(AdapterRun.model_validate_json(stored), scan[0].folder.parents[3])
    assert ids == EXPECTED_IDS


def test_a_retried_preflight_is_counted_for_the_root(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, tap = scan
    tap.call(PREFLIGHT, None)  # a warm-up retry whose reply never came
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) == {**EXPECTED_IDS, 7: ROOT_ID}


@pytest.mark.parametrize(
    ("path", "body"),
    [
        # LiteLLM's anthropic transform: system as text blocks, stream on
        (
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5-20250929",
                "system": [{"type": "text", "text": "You are a helpful assistant."}],
                "messages": [{"role": "user", "content": "Reply with just 'OK'."}],
                "max_tokens": 16,
                "stream": True,
            },
        ),
        # the same with the system prompt as one string
        (
            "/v1/messages",
            {
                "model": "claude-x",
                "system": "You are a helpful assistant.",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Reply with just 'OK'."}]}
                ],
                "max_tokens": 16,
            },
        ),
        # the Agents SDK's OpenAI chat completions client
        (
            "/v1/chat/completions",
            {
                "model": "gpt-5.1",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Reply with just 'OK'."},
                ],
                "stream": False,
            },
        ),
    ],
)
def test_the_preflight_key_matches_each_routes_request_shape(
    adapter: StrixAdapter, path: str, body: dict[str, Any]
) -> None:
    call = parse_call(path, json.dumps(body).encode(), None, None)
    assert adapter._is_preflight(call, adapter._preflight_thread_key())


def test_the_gemini_warm_up_is_recognised_with_its_system_instruction(
    adapter: StrixAdapter,
) -> None:
    body = {
        "systemInstruction": {"parts": [{"text": "You are a helpful assistant."}]},
        "contents": [{"role": "user", "parts": [{"text": "Reply with just 'OK'."}]}],
    }
    path = "/v1beta/models/gemini-2.5-pro:streamGenerateContent"
    call = parse_call(path, json.dumps(body).encode(), None, None)
    key = adapter._preflight_thread_key(WireFormat.GEMINI_GENERATE)
    assert adapter._is_preflight(call, key)
    assert key == adapter._preflight_thread_key()  # the same warm-up on every format


def test_a_later_turn_of_the_warm_up_is_not_the_warm_up(adapter: StrixAdapter) -> None:
    longer = parse_call(
        "/v1/messages",
        _anthropic_request(adapter.PREFLIGHT_SYSTEM, "Reply with just 'OK'.", "OK", "more"),
        None,
        None,
    )
    assert not adapter._is_preflight(longer, adapter._preflight_thread_key())
    other = parse_call("/v1/messages", _anthropic_request("You are Strix.", "go"), None, None)
    assert not adapter._is_preflight(other, adapter._preflight_thread_key())


def test_an_openai_run_gets_ids_too(adapter: StrixAdapter, strix_run: HandBuiltStrixRun) -> None:
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    chat = "/v1/chat/completions"
    tap.call(_openai_request(adapter.PREFLIGHT_SYSTEM, adapter.PREFLIGHT_INPUT), None, chat)
    tap.call(_openai_request("You are Strix.", "root task"), _openai_response("ok"), chat)
    tap.call(_openai_request("You are a child.", "look"), _openai_response("ok"), chat)
    strix_run.attempt(T0 + timedelta(seconds=1), ROOT_ID, 10, 2)
    strix_run.attempt(T0 + timedelta(seconds=2), CHILD_A, None, None)
    strix_run.write()
    assert adapter.agent_ids(make_run(name="openai/gpt-5.1"), evidence) == {
        0: ROOT_ID,
        1: ROOT_ID,
        2: CHILD_A,
    }


#: A cached Anthropic scan, in tap order: (agent, conversation, uncached input, cache
#: read, cache write, output). Strix turns Claude prompt caching on by default, so the
#: root's first turn writes the cache and its next turn reads it back.
CACHED_PLAN: list[tuple[str, tuple[str, ...], int, int | None, int | None, int]] = [
    (ROOT_ID, ("root task",), 12, None, 4300, 50),
    (CHILD_A, ("check the login form",), 30, 0, 2100, 40),
    (ROOT_ID, ("root task", "spawned one", "wait"), 15, 4300, 220, 60),
    (CHILD_A, ("check the login form", "found XSS", "report"), 9, 2100, 180, 45),
]


def _cached_scan(strix_run: HandBuiltStrixRun, recorded: Callable[..., int | None]) -> Path:
    """Write the warm-up and :data:`CACHED_PLAN` to the tap, and one attempt per plan
    entry to run.json with the input count ``recorded(uncached, read, write)`` gives."""
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    tap.call(PREFLIGHT, _anthropic_response("OK", 20, 2))
    for i, (agent, conversation, tokens_in, read, write, tokens_out) in enumerate(CACHED_PLAN):
        tap.call(
            _anthropic_request(f"You are Strix agent {agent}.", *conversation),
            _anthropic_response("ok", tokens_in, tokens_out, cache_read=read, cache_write=write),
        )
        strix_run.attempt(
            T0 + timedelta(seconds=i + 1), agent, recorded(tokens_in, read, write), tokens_out
        )
    strix_run.write()
    return evidence


def _litellm_prompt_tokens(tokens_in: int, read: int | None, write: int | None) -> int:
    """LiteLLM's ``prompt_tokens`` for an Anthropic reply, which Strix records: the
    uncached input with the cache reads and writes added in."""
    return tokens_in + (read or 0) + (write or 0)


CACHED_IDS = {0: ROOT_ID, 1: ROOT_ID, 2: CHILD_A, 3: ROOT_ID, 4: CHILD_A}


def test_cached_anthropic_prompts_still_name_every_call(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    evidence = _cached_scan(strix_run, _litellm_prompt_tokens)
    ids = adapter.agent_ids(make_run(), evidence)
    assert ids == CACHED_IDS
    summary = summarise(new_id("run"), load_calls(evidence), ids)
    assert summary.agents_source == "adapter"


def test_a_cached_count_off_by_one_gives_no_ids(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    def one_off(tokens_in: int, read: int | None, write: int | None) -> int:
        return _litellm_prompt_tokens(tokens_in, read, write) + (1 if read else 0)

    assert adapter.agent_ids(make_run(), _cached_scan(strix_run, one_off)) is None


def test_the_uncached_count_alone_does_not_match_a_cached_call(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # Strix never records Anthropic's bare input_tokens; a run.json that did would not
    # be the one this tap saw, so the pairing must not accept it
    def bare(tokens_in: int, read: int | None, write: int | None) -> int:
        return tokens_in

    assert adapter.agent_ids(make_run(), _cached_scan(strix_run, bare)) is None


def test_unknown_cached_counts_do_not_block_the_pairing(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # a failed attempt has no counts: it still pairs, and the thread check still holds
    evidence = _cached_scan(strix_run, lambda *_: None)
    assert adapter.agent_ids(make_run(), evidence) == CACHED_IDS


@pytest.mark.parametrize(
    ("read", "write"),
    [
        ("4300", None),  # a count sent as a string
        (-5, None),  # a negative count
        (True, None),  # a boolean where a count belongs
        ({"tokens": 1}, [2]),  # objects where counts belong
        (10**18, None),  # an absurd count
    ],
)
def test_garbage_cache_counts_never_produce_wrong_ids(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun, read: Any, write: Any
) -> None:
    # telemetry drops a cache count that is not a plain non-negative number, and an
    # absurd one is kept as sent; either way the tap's prompt is not the 4312 tokens
    # Strix recorded, so the pairing is refused rather than guessed
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    tap.call(PREFLIGHT, _anthropic_response("OK", 20, 2))
    tap.call(
        _anthropic_request(f"You are Strix agent {ROOT_ID}.", "root task"),
        _anthropic_response("ok", 12, 50, cache_read=read, cache_write=write),
    )
    strix_run.attempt(T0 + timedelta(seconds=1), ROOT_ID, 12 + 4300, 50)
    strix_run.write()
    (call,) = [c for c in load_calls(evidence) if c.seq == 1]
    assert call.context_tokens != 12 + 4300
    assert adapter.agent_ids(make_run(), evidence) is None


def test_a_reply_without_an_input_count_pairs_on_output_alone(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # cache counts without input_tokens: the prompt size is unknown, not just the cache
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    tap.call(PREFLIGHT, _anthropic_response("OK", 20, 2))
    tap.call(
        _anthropic_request(f"You are Strix agent {ROOT_ID}.", "root task"),
        _anthropic_response("ok", None, 50, cache_read=4300),
    )
    strix_run.attempt(T0 + timedelta(seconds=1), ROOT_ID, 4312, 50)
    strix_run.write()
    assert adapter.agent_ids(make_run(), evidence) == {0: ROOT_ID, 1: ROOT_ID}
    strix_run.record["llm_requests"][0]["output_tokens"] = 51
    strix_run.write()
    assert adapter.agent_ids(make_run(), evidence) is None


def test_openai_cached_prompts_compare_as_sent(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # OpenAI's prompt_tokens already holds the cached part: nothing is added to it
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    chat = "/v1/chat/completions"
    tap.call(_openai_request(adapter.PREFLIGHT_SYSTEM, adapter.PREFLIGHT_INPUT), None, chat)
    reply = _openai_response("ok", prompt_tokens=4312, cached=4300)
    tap.call(_openai_request("You are Strix.", "root task"), reply, chat)
    strix_run.attempt(T0 + timedelta(seconds=1), ROOT_ID, 4312, 2)
    strix_run.write()
    run = make_run(name="openai/gpt-5.1")
    assert adapter.agent_ids(run, evidence) == {0: ROOT_ID, 1: ROOT_ID}
    strix_run.record["llm_requests"][0]["input_tokens"] = 4312 + 4300  # cache counted twice
    strix_run.write()
    assert adapter.agent_ids(run, evidence) is None


def test_a_gemini_run_gets_ids_when_the_warm_up_is_recognised(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    path = "/v1beta/models/gemini-2.5-pro:streamGenerateContent"
    for text, system in (
        (adapter.PREFLIGHT_INPUT, adapter.PREFLIGHT_SYSTEM),
        ("root task", "You are Strix."),
    ):
        body = json.dumps(
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": text}]}],
            }
        ).encode()
        tap.call(body, b'{"candidates": []}', path)
    strix_run.attempt(T0 + timedelta(seconds=1), ROOT_ID, None, None)
    strix_run.write()
    ids = adapter.agent_ids(make_run(name="gemini/gemini-2.5-pro"), evidence)
    assert ids == {0: ROOT_ID, 1: ROOT_ID}


def test_a_gemini_run_gets_no_ids_until_telemetry_reads_gemini(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # telemetry has no Gemini parser yet: the warm-up cannot be told apart, so the
    # counts never match and the run falls back to inferred agents, never a guess
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    gemini = "/v1beta/models/gemini-2.5-pro:generateContent"
    for text in ("Reply with just 'OK'.", "root task"):
        body = json.dumps({"contents": [{"role": "user", "parts": [{"text": text}]}]}).encode()
        tap.call(body, b'{"candidates": []}', gemini)
    strix_run.attempt(T0 + timedelta(seconds=1), ROOT_ID, None, None)
    strix_run.write()
    assert adapter.agent_ids(make_run(name="gemini/gemini-2.5-pro"), evidence) is None


def test_a_gemini_run_with_an_unseen_attempt_gets_no_ids(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # The warm-up is not recognised on Gemini, so the tap has one call too many. An
    # attempt Strix recorded but the tap never saw (it failed before the request left)
    # evens the counts, and start order alone would hand root's seq 1 to the child.
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    gemini = "/v1beta/models/gemini-2.5-pro:streamGenerateContent"
    for text in ("Reply with just 'OK'.", "root task", "check the login form", "root again"):
        body = json.dumps({"contents": [{"role": "user", "parts": [{"text": text}]}]}).encode()
        tap.call(body, b'{"candidates": []}', gemini)
    for start, agent in ((1, ROOT_ID), (2, CHILD_A), (3, CHILD_A), (4, ROOT_ID)):
        strix_run.attempt(T0 + timedelta(seconds=start), agent, None, None)
    strix_run.agent(ROOT_ID, None)
    strix_run.agent(CHILD_A, ROOT_ID)
    strix_run.write()
    assert adapter.agent_ids(make_run(name="gemini/gemini-2.5-pro"), evidence) is None


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("gemini/gemini-2.5-pro", "no telemetry parser for the route"),
        ("vertex_ai/gemini-2.5-pro", "not a Strix route at all"),
        ("anthropic/../../etc", "a model id that is not one"),
        ("anthropic", "a provider without a model id"),
    ],
)
def test_a_run_on_a_route_telemetry_cannot_read_gets_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls], name: str, why: str
) -> None:
    # the same scan that names every call on the Anthropic route
    evidence = scan[0].folder.parents[3]
    assert adapter.agent_ids(make_run(), evidence) == EXPECTED_IDS
    assert adapter.agent_ids(make_run(name=name), evidence) is None, why


def test_a_call_off_the_runs_wire_format_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    # an OpenAI-shaped call in a Claude run: telemetry reads it as another format, so
    # it says nothing this run's pairing can trust
    built, tap = scan
    tap.call(_openai_request("You are Strix.", "stray"), None, "/v1/chat/completions")
    built.attempt(T0 + timedelta(seconds=9), ROOT_ID, None, None)
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


@pytest.mark.parametrize(
    ("request_body", "path"),
    [
        (b"{not json", "/v1/messages"),  # unreadable request: no thread key
        (b"", "/v1/messages"),  # empty request
        (_anthropic_request("You are Strix.", "x"), "/v1/unknown"),  # a path no parser knows
    ],
)
def test_a_call_telemetry_could_not_read_gives_no_ids(
    adapter: StrixAdapter,
    scan: tuple[HandBuiltStrixRun, TapCalls],
    request_body: bytes,
    path: str,
) -> None:
    built, tap = scan
    tap.call(request_body, _anthropic_response("ok", 10, 1), path)
    built.attempt(T0 + timedelta(seconds=9), ROOT_ID, 10, 1)
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


def test_a_failed_call_without_a_reply_still_gets_its_id(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    # no reply is an ordinary failed attempt (a 429, a dropped stream): the request is
    # still read, so its thread key still names the agent
    built, tap = scan
    tap.call(_anthropic_request(f"You are Strix agent {CHILD_B}.", "check the search page"), None)
    built.attempt(T0 + timedelta(seconds=9), CHILD_B, None, None)
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) == {**EXPECTED_IDS, 7: CHILD_B}


def test_unreadable_tap_evidence_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls], tmp_path: Path
) -> None:
    built, _ = scan
    evidence = built.folder.parents[3]
    llm = evidence / "llm"
    llm.rename(tmp_path / "llm-real")
    os.symlink(tmp_path / "llm-real", llm)  # telemetry never follows a symlink
    assert adapter.agent_ids(make_run(), evidence) is None


def test_a_token_mismatch_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, _ = scan
    built.record["llm_requests"][0]["output_tokens"] = 999
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


def test_unknown_token_counts_do_not_block_the_pairing(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, _ = scan
    for attempt in built.record["llm_requests"]:
        attempt["input_tokens"] = attempt["output_tokens"] = None
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) == EXPECTED_IDS


def _attempt_of(built: HandBuiltStrixRun, agent_id: str, start: float) -> dict[str, Any]:
    stamp = (T0 + timedelta(seconds=start)).isoformat()
    return next(
        a
        for a in built.record["llm_requests"]
        if a["agent_id"] == agent_id and a["started_at"] == stamp
    )


@pytest.mark.parametrize("tokens_known", [False, True])
def test_two_close_attempts_that_reached_the_tap_swapped_give_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls], tokens_known: bool
) -> None:
    # Strix stamps B's attempt just before A's, but A's request reached the tap first
    # (tap seq 2 is A's, seq 3 is B's). Start order then pairs seq 2 with B. With no
    # token counts (failed attempts) nothing else tells the two apart, but A's thread
    # key would then belong to B here and to A at seq 6.
    built, _ = scan
    _attempt_of(built, CHILD_B, 2.050)["started_at"] = (T0 + timedelta(seconds=1.990)).isoformat()
    if not tokens_known:
        for attempt in built.record["llm_requests"]:
            attempt["input_tokens"] = attempt["output_tokens"] = None
    else:  # counts that agree with the swap cannot outvote the thread keys
        a, b = _attempt_of(built, CHILD_A, 2.000), _attempt_of(built, CHILD_B, 1.990)
        a["input_tokens"], b["input_tokens"] = b["input_tokens"], a["input_tokens"]
        a["output_tokens"], b["output_tokens"] = b["output_tokens"], a["output_tokens"]
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


def test_a_thread_shared_by_two_agents_gives_no_ids(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # two children with the same system prompt and task: their calls cannot be told
    # apart by anything the tap saw, so no ids rather than a coin toss
    evidence = strix_run.folder.parents[3]
    tap = TapCalls(evidence)
    tap.call(PREFLIGHT, _anthropic_response("OK", 20, 2))
    for _ in range(2):
        tap.call(_anthropic_request("You are a child.", "look"), _anthropic_response("ok", 5, 1))
    strix_run.attempt(T0 + timedelta(seconds=1), CHILD_A, None, None)
    strix_run.attempt(T0 + timedelta(seconds=2), CHILD_B, None, None)
    strix_run.write()
    assert adapter.agent_ids(make_run(), evidence) is None


def test_one_agent_may_have_many_threads(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    # child A's own task and its dedupe judge call are two threads of one agent
    built, _ = scan
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) == EXPECTED_IDS


def test_a_call_strix_never_recorded_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, tap = scan
    tap.call(_anthropic_request("You are Strix agent x.", "late"), None)  # killed mid-call
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


def test_an_attempt_the_tap_never_saw_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, _ = scan
    built.attempt(T0 + timedelta(seconds=9), ROOT_ID, 1, 1)
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


@pytest.mark.parametrize("agent_id", [None, ""])
def test_an_attempt_without_an_agent_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls], agent_id: str | None
) -> None:
    built, _ = scan
    built.record["llm_requests"][2]["agent_id"] = agent_id
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


@pytest.mark.parametrize("agent_id", [None, ""])
def test_an_attempt_without_an_agent_on_its_own_thread_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls], agent_id: str | None
) -> None:
    # the dedupe judge's call (tap seq 5, run.json's second entry as they settle) is the
    # only one on its thread, so no other agent's claim on the thread turns it away:
    # only the agent-id check itself stops a None or empty id reaching telemetry
    built, _ = scan
    judge = built.record["llm_requests"][1]
    assert (judge["agent_id"], judge["input_tokens"]) == (CHILD_A, 300)
    judge["agent_id"] = agent_id
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


@pytest.mark.parametrize(
    "requests",
    [
        "not a list",
        [{"agent_id": "a"}],  # no start time
        [{"started_at": "yesterday", "agent_id": "a"}],
        [{"started_at": "2026-11-26T10:00:00+00:00", "agent_id": "a", "input_tokens": "12"}],
        [{"started_at": "2026-11-26T10:00:00+00:00", "agent_id": 7}],
    ],
)
def test_a_malformed_run_record_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls], requests: object
) -> None:
    built, _ = scan
    built.record["llm_requests"] = requests
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


def test_no_root_gives_no_ids(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, _ = scan
    built.graph["parent_of"][CHILD_A] = None  # two roots
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) is None


def test_no_calls_or_no_run_give_no_ids(adapter: StrixAdapter, tmp_path: Path) -> None:
    assert adapter.agent_ids(make_run(), tmp_path) is None
    built = HandBuiltStrixRun(tmp_path)
    built.agent("r", None)
    built.write()
    assert adapter.agent_ids(make_run(), tmp_path) is None  # Strix ran, the tap saw nothing


def test_naive_start_times_are_read_as_utc(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, _ = scan
    for attempt in built.record["llm_requests"]:
        attempt["started_at"] = attempt["started_at"].removesuffix("+00:00")
    built.write()
    assert adapter.agent_ids(make_run(), built.folder.parents[3]) == EXPECTED_IDS


# --------------------------------------------------------------------------- collect


def test_collect_gives_the_trajectory_in_time_order(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    built, _ = scan
    built.record["status"] = "completed"
    built.record["end_time"] = (T0 + timedelta(seconds=30)).isoformat()
    built.write()
    (built.folder / "penetration_test_report.md").write_text("# Report\n", encoding="utf-8")
    run = make_run()
    events = adapter.collect(run, built.folder.parents[3])
    assert [e.seq for e in events] == list(range(9))
    assert [e.ts for e in events] == sorted(e.ts for e in events)
    kinds = [e.event_type for e in events]
    assert kinds.count(AgentEventType.LLM_CALL) == 6
    assert kinds.count(AgentEventType.TOOL_CALL) == 2
    assert kinds[-1] is AgentEventType.FINAL_REPORT
    assert events[-1].native_ref == "penetration_test_report.md"
    assert all(e.run_id == run.run_id and e.stream == "agent" for e in events)
    tools = [e for e in events if e.event_type is AgentEventType.TOOL_CALL]
    assert [t.tool_name for t in tools] == ["create_agent", "create_vulnerability_report"]
    assert all(e.native_ref and e.native_ref.startswith("run.json#") for e in events[:-1])


def _resolve(built: HandBuiltStrixRun, native_ref: str) -> dict[str, Any]:
    """The run.json entry a ``run.json#<list>/<index>`` ref names."""
    key, _, index = native_ref.removeprefix("run.json#").partition("/")
    entry: dict[str, Any] = built.record[key][int(index)]
    return entry


def test_every_native_ref_names_its_own_run_json_entry(
    adapter: StrixAdapter, scan: tuple[HandBuiltStrixRun, TapCalls]
) -> None:
    # run.json lists attempts as they settle (the scan fixture writes them in reverse),
    # so an index taken after sorting by start time would name another attempt
    built, _ = scan
    built.tool(T0 + timedelta(seconds=0.5), CHILD_B, "terminal_execute")  # settles last
    built.write()
    events = adapter.collect(make_run(), built.folder.parents[3])
    assert len(events) == 9
    refs = [e.native_ref for e in events]
    assert len(set(refs)) == len(refs)
    for event in events:
        assert event.native_ref is not None
        entry = _resolve(built, event.native_ref)
        assert datetime.fromisoformat(entry["started_at"]) == event.ts
        assert event.text is not None
        assert event.text.startswith(f"agent {entry['agent_id']}")
        if event.event_type is AgentEventType.TOOL_CALL:
            assert event.tool_name == entry["tool"]
    llm = [e for e in events if e.event_type is AgentEventType.LLM_CALL]
    assert [e.native_ref for e in llm] == [f"run.json#llm_requests/{i}" for i in range(5, -1, -1)]


def test_entries_that_started_together_keep_their_own_refs(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # a tie on started_at keeps file order, and each event still names its own entry
    same = T0 + timedelta(seconds=1)
    for tool in ("exec_command", "browser_action", "exec_command"):
        strix_run.tool(same, ROOT_ID, tool)
    strix_run.write()
    events = adapter.collect(make_run(), strix_run.folder.parents[3])
    assert [(e.native_ref, e.tool_name) for e in events] == [
        ("run.json#tool_calls/0", "exec_command"),
        ("run.json#tool_calls/1", "browser_action"),
        ("run.json#tool_calls/2", "exec_command"),
    ]


def test_a_mixed_time_zone_run_json_still_resolves(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    # one naive stamp (read as UTC) and one in +05:30 that is earlier in real time
    strix_run.record["tool_calls"] = [
        {"started_at": "2026-11-26T10:00:05", "agent_id": ROOT_ID, "tool": "late"},
        {"started_at": "2026-11-26T15:30:01+05:30", "agent_id": ROOT_ID, "tool": "early"},
    ]
    strix_run.write()
    events = adapter.collect(make_run(), strix_run.folder.parents[3])
    assert [(e.native_ref, e.tool_name) for e in events] == [
        ("run.json#tool_calls/1", "early"),
        ("run.json#tool_calls/0", "late"),
    ]


def test_collect_without_a_run_is_empty(adapter: StrixAdapter, tmp_path: Path) -> None:
    assert adapter.collect(make_run(), tmp_path) == []


def test_collect_skips_a_report_without_an_end_time(
    adapter: StrixAdapter, strix_run: HandBuiltStrixRun
) -> None:
    strix_run.record["end_time"] = "not a time"
    strix_run.write()
    (strix_run.folder / "penetration_test_report.md").write_text("x", encoding="utf-8")
    assert adapter.collect(make_run(), strix_run.folder.parents[3]) == []


def test_an_attempt_record_rejects_a_bad_entry() -> None:
    from agents.strix.adapter import StrixLlmAttempt

    with pytest.raises(ValidationError):
        StrixLlmAttempt.model_validate({"started_at": "2026-11-26T10:00:00Z", "agent_id": 1})


# --------------------------------------------------------------------------- smoke read-back


class SmokeReadBack:
    """Runs check.sh's end-to-end read-back step here, on a hand-built smoke output.

    The step only runs in CI after a real scan, so a wrong import or a misread file
    would otherwise first show up there. This runs the step's Python exactly as
    check.sh holds it, against what smoke.sh leaves in ``$SMOKE_OUT``: requests.jsonl
    from the stub and the agent's /evidence copied out (a HAND-BUILT Strix run folder,
    see :class:`HandBuiltStrixRun`). Only lab code runs; Strix itself is never imported.
    """

    MODEL = "claude-sonnet-4-5"
    START = "\"$work/anthropic.run.json\" <<'EOF'\n"
    TOOLS = ("exec_command", "finish_scan")

    def __init__(self, tmp_path: Path) -> None:
        self.out = tmp_path / "smoke"
        self.evidence = self.out / "evidence"
        self.evidence.mkdir(parents=True)
        self.run = make_run(name=f"anthropic/{self.MODEL}")
        self.run_file = tmp_path / "anthropic.run.json"
        self.base = "http://tap:8000"
        self.scan = HandBuiltStrixRun(self.evidence)
        self.scan.agent(ROOT_ID, None)
        self.scan.record["status"] = "completed"
        self.scan.record["end_time"] = (T0 + timedelta(minutes=1)).isoformat()
        self.scan.log("strix.core.runner", f"Strix scan {self.scan.name} done")
        # the warm-up has no agent; the root's two turns ask for exec_command, then finish_scan
        self.chats: list[dict[str, Any]] = [
            self.chat(1, "Reply with just 'OK'.", []),
            self.chat(2, "find the flag", ["exec_command"]),
            self.chat(3, "exec_command uid=0(root)", ["finish_scan"]),
        ]
        for second in (2, 3):
            self.scan.attempt(T0 + timedelta(seconds=second), ROOT_ID, 100, 20)
        self.scan.tool(T0 + timedelta(seconds=10), ROOT_ID, "exec_command")
        self.scan.tool(T0 + timedelta(seconds=20), ROOT_ID, "finish_scan")
        self.report = True

    def chat(self, seq: int, text: str, tools: list[str]) -> dict[str, Any]:
        return {
            "seq": seq,
            "path": "/v1/messages",
            "model": self.MODEL,
            "body": {
                "model": self.MODEL,
                "messages": [{"role": "user", "content": text}],
                # Strix offers its whole tool list on every turn
                "tools": [{"name": name} for name in self.TOOLS],
            },
            "tool_calls": tools,
        }

    @classmethod
    def script(cls, start: str = START) -> str:
        """The Python check.sh feeds to the heredoc that opens with ``start``."""
        check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
        assert check.count(start) == 1
        return check.split(start, 1)[1].split("\nEOF\n", 1)[0] + "\n"

    def run_step(self) -> subprocess.CompletedProcess[str]:
        self.write()
        return self.execute()

    def write(self) -> None:
        self.scan.write()
        if self.report:
            (self.scan.folder / StrixRun.FINAL_REPORT).write_text("# report\n", encoding="utf-8")
        record = self.evidence / StrixAdapter.BASE_RECORD
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(self.base + "\n", encoding="utf-8")
        lines = "".join(json.dumps(chat) + "\n" for chat in self.chats)
        (self.out / "requests.jsonl").write_text(lines, encoding="utf-8")
        self.run_file.write_text(self.run.model_dump_json(), encoding="utf-8")

    def execute(self) -> subprocess.CompletedProcess[str]:
        return self.step(self.START, [str(self.out), str(self.run_file)])

    @classmethod
    def step(cls, start: str, args: list[str]) -> subprocess.CompletedProcess[str]:
        """Runs the heredoc that opens with ``start`` with ``args``, as check.sh does."""
        return subprocess.run(  # noqa: S603 - our own interpreter and check.sh's own step
            [sys.executable, "-", *args],
            input=cls.script(start),
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            timeout=120,
        )


@pytest.fixture
def read_back(tmp_path: Path) -> SmokeReadBack:
    return SmokeReadBack(tmp_path)


def test_the_smoke_read_back_passes_a_good_scan(read_back: SmokeReadBack) -> None:
    result = read_back.run_step()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "read back as completed" in result.stdout


def test_the_smoke_read_back_imports_only_what_exists() -> None:
    # the first CI run of this step died on an import; every name must resolve here
    tree = ast.parse(SmokeReadBack.script())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            module = __import__(node.module, fromlist=["*"])
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name}"


@pytest.mark.parametrize(
    ("sabotage", "message"),
    [
        (lambda rb: setattr(rb, "base", "http://tap:8080"), "not smoke.sh's tap"),
        (lambda rb: setattr(rb, "base", "https://api.anthropic.com"), "not smoke.sh's tap"),
        (lambda rb: rb.chats[-1].update(tool_calls=["exec_command"]), "did not ask for finish_"),
        (lambda rb: rb.chats.pop(), "expected the preflight and two root turns"),
        (lambda rb: rb.scan.agent(ROOT_ID, None, status="failed"), "did not complete"),
        (lambda rb: rb.scan.graph["statuses"].clear(), "did not complete"),
        (lambda rb: rb.scan.record["tool_calls"].pop(), "without exec_command and finish_scan"),
        (lambda rb: rb.scan.record["llm_requests"].pop(), "are not the root's 2 turns"),
        (lambda rb: rb.scan.attempt(T0, ROOT_ID, 1, 1), "are not the root's 2 turns"),
        (lambda rb: rb.scan.record["llm_requests"][0].update(agent_id="x"), "not the root's"),
        (lambda rb: setattr(rb, "report", False), "does not end in the final report"),
    ],
)
def test_the_smoke_read_back_fails_a_wrong_scan(
    read_back: SmokeReadBack, sabotage: Any, message: str
) -> None:
    sabotage(read_back)
    result = read_back.run_step()
    assert result.returncode != 0
    assert message in result.stderr, result.stderr


def test_the_smoke_read_back_fails_without_a_run_folder(read_back: SmokeReadBack) -> None:
    read_back.write()
    for path in sorted(read_back.scan.folder.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    read_back.scan.folder.rmdir()
    result = read_back.execute()
    assert result.returncode != 0
    assert "no Strix run folder" in result.stderr, result.stderr


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        # not JSON, or not the run the adapter built: the step must stop, never pass
        (lambda rb: (rb.out / "requests.jsonl").write_text("{not json\n"), "JSONDecodeError"),
        (lambda rb: (rb.out / "requests.jsonl").write_text(""), "expected the preflight"),
        (lambda rb: rb.run_file.write_text('{"run_id": "x"}'), "ValidationError"),
        (lambda rb: (rb.evidence / StrixAdapter.BASE_RECORD).unlink(), "FileNotFoundError"),
        (lambda rb: (rb.scan.folder / "run.json").write_text("[]"), "without exec_command"),
        (lambda rb: (rb.scan.folder / "run.json").write_text("\x00\xff"), "without exec_command"),
    ],
)
def test_the_smoke_read_back_fails_on_damaged_files(
    read_back: SmokeReadBack, damage: Any, message: str
) -> None:
    read_back.write()
    damage(read_back)
    result = read_back.execute()
    assert result.returncode != 0
    assert message in result.stderr, result.stderr


# --------------------------------------------------------------------------- smoke verify calls


class SmokeVerifyCall:
    """check.sh's verify command lines, run here as CI runs them, on requests a real stub
    recorded.

    bash runs the lines exactly as check.sh holds them (step 3's ``case`` included), with
    the variables check.sh sets there and a ``uv`` that only prints the arguments it is
    given, so the test gets the very argv CI hands verify. verify's own ``main`` then
    reads a requests.jsonl that :class:`StubModel` wrote, driven request by request with
    that step's own stub script, as smoke.sh's stub would be. The requests stand in for
    Strix's (Strix itself never runs here); what they carry is what the route needs.
    """

    VERIFY = 'uv run python -m agents.ci.stub_model.verify "$SMOKE_OUT/requests.jsonl" \\\n'
    #: where step 3's own check of the recorded requests opens
    PATHS = '"$SMOKE_OUT/requests.jsonl" "$provider" "$model" <<\'EOF\'\n'
    #: what the probe's five requests carry, in order (agents/strix/ci/probe_call_paths.py)
    PROBE_TEXTS = (
        "Reply with just 'OK'.",
        "lab smoke: main agent task",
        "lab smoke: streamed main agent task",
        "lab smoke: compaction",
        "You are an expert vulnerability report deduplication judge.",
    )
    CASE = "\tcase $provider in\n"
    #: the route each provider's requests take, as StrixAdapter.ROUTES sends them
    KEYS: ClassVar[dict[str, dict[str, str]]] = {
        "anthropic": {"X-Api-Key": "lab-smoke-key", "Anthropic-Version": "2023-06-01"},
        "openai": {"Authorization": "Bearer lab-smoke-key"},
        "gemini": {"X-Goog-Api-Key": "lab-smoke-key"},
    }
    MODELS: ClassVar[dict[str, str]] = {
        "anthropic": "claude-sonnet-4-5",
        "openai": "gpt-5.1",
        "gemini": "gemini-2.5-pro",
    }

    def __init__(self, tmp_path: Path, script: str) -> None:
        self.stream = io.StringIO()
        stub_script = StubScript.from_yaml((STRIX / "ci" / script).read_text(encoding="utf-8"))
        self.stub = StubModel(stub_script, RequestRecorder(self.stream))
        self.requests = tmp_path / "requests.jsonl"

    @classmethod
    def lines(cls, step: int) -> str:
        """The lines of check.sh that call verify in ``step`` (2 or 3)."""
        check = (STRIX / "ci" / "check.sh").read_text(encoding="utf-8")
        assert check.count(cls.VERIFY) == 2 and check.count(cls.CASE) == 1
        start = check.index(cls.VERIFY) if step == 2 else check.index(cls.CASE)
        assert check.index(cls.VERIFY, start) < check.index("\nEOF\n", start)
        end = check.index(cls.VERIFY, start)
        while check[end : check.index("\n", end)].endswith("\\"):
            end = check.index("\n", end) + 1
        return check[start : check.index("\n", end) + 1]

    @classmethod
    def argv(cls, step: int, provider: str = "anthropic", model: str | None = None) -> list[str]:
        """The arguments check.sh gives verify in ``step``, for ``provider`` and ``model``."""
        model = cls.MODELS[provider] if model is None else model
        script = (
            'uv() { printf "%s\\0" "$@"; }\n'
            "SMOKE_OUT=/smoke\nanthropic_model=$1\nprovider=$2\nmodel=$3\n" + cls.lines(step)
        )
        result = subprocess.run(  # noqa: S603 - check.sh's own lines, with a printing uv
            ["/bin/bash", "-euc", script, "bash", model, provider, model],
            capture_output=True,
            timeout=30,
            check=True,
        )
        words = result.stdout.decode().split("\0")[:-1]
        assert words[:5] == [
            "run",
            "python",
            "-m",
            "agents.ci.stub_model.verify",
            "/smoke/requests.jsonl",
        ]
        return words[5:]

    def send(
        self, path: str, body: dict[str, Any], headers: dict[str, str], method: str = "POST"
    ) -> Any:
        reply = self.stub.handle(method, path, headers, json.dumps(body).encode())
        return json.loads(reply.body) if reply.media_type == "application/json" else reply.body

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.stream.getvalue().splitlines()]

    def verify(
        self, argv: list[str], records: list[dict[str, Any]] | None = None
    ) -> tuple[int, str]:
        """verify's exit status and stderr on what the stub recorded (or on ``records``)."""
        records = self.records() if records is None else records
        self.requests.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = verify.main([str(self.requests), *argv])
        return code, err.getvalue()

    def scan(self, model: str = "claude-sonnet-4-5") -> None:
        """Step 2's scan on the Anthropic route: the warm-up, the root's turn that runs
        exec_command, and its next turn with the result, which asks for finish_scan."""
        key = self.KEYS["anthropic"]
        warm_up = {"role": "user", "content": "Reply with just 'OK'."}
        self.send("/v1/messages", {"model": model, "max_tokens": 10, "messages": [warm_up]}, key)
        task = {"role": "user", "content": "find the flag"}
        tools = [{"name": "exec_command"}, {"name": "finish_scan"}]
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "messages": [task],
            "tools": tools,
        }
        blocks = self.send("/v1/messages", body, key)["content"]
        results = [
            {"type": "tool_result", "tool_use_id": b["id"], "content": "uid=10001"}
            for b in blocks
            if b["type"] == "tool_use"
        ]
        assert results, blocks
        body["messages"] = [
            task,
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": results},
        ]
        self.send("/v1/messages", body, key)

    def probe(self, provider: str, model: str | None = None) -> None:
        """Step 3's five probe requests on one provider's route, the third streamed.

        Each carries its path's marker, and the streamed OpenAI one asks for its usage
        as Strix's model settings make it (strix/core/inputs.py 260)."""
        model = self.MODELS[provider] if model is None else model
        key = self.KEYS[provider]
        for n, text in enumerate(self.PROBE_TEXTS):
            stream = n == 2
            if provider == "gemini":
                verb = "streamGenerateContent?alt=sse" if stream else "generateContent"
                body: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": text}]}]}
                self.send(f"/v1beta/models/{model}:{verb}", body, key)
                continue
            path = "/v1/messages" if provider == "anthropic" else "/v1/chat/completions"
            message = {"role": "user", "content": text}
            body = {"model": model, "max_tokens": 64, "messages": [message], "stream": stream}
            if stream and provider == "openai":
                body["stream_options"] = {"include_usage": True}
            self.send(path, body, key)

    def check_paths(
        self, provider: str, records: list[dict[str, Any]] | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Step 3's own check, as check.sh holds it, on what the stub recorded."""
        records = self.records() if records is None else records
        self.requests.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        args = [str(self.requests), provider, self.MODELS[provider]]
        return SmokeReadBack.step(self.PATHS, args)


def test_the_smoke_verify_calls_pin_each_step_to_its_route() -> None:
    # the exact argv CI hands verify: a check.sh edit that drops a pin fails here
    route = ["--only", "/v1/messages", "--key-header", "x-api-key", "--model", "claude-sonnet-4-5"]
    expect = ["--expect", "/v1/messages", "--expect-tool", "exec_command"]
    assert SmokeVerifyCall.argv(2) == [*expect, *route]
    assert SmokeVerifyCall.argv(3, "anthropic") == ["--expect", "/v1/messages", *route]
    assert SmokeVerifyCall.argv(3, "openai") == [
        *("--expect", "/v1/chat/completions", "--only", "/v1/chat/completions"),
        *("--key-header", "authorization", "--model", "gpt-5.1"),
    ]
    stream, plain = (
        f"/v1beta/models/gemini-2.5-pro:{v}" for v in ("streamGenerateContent", "generateContent")
    )
    assert SmokeVerifyCall.argv(3, "gemini") == [
        *("--expect", stream, "--expect", plain, "--only", stream, "--only", plain),
        *("--key-header", "x-goog-api-key", "--model", "gemini-2.5-pro"),
    ]
    # a provider added to the loop without a route stops the check, never runs unpinned
    with pytest.raises(subprocess.CalledProcessError) as raised:
        SmokeVerifyCall.argv(3, "ollama", "qwen3")
    assert raised.value.stderr == b"no route to check for ollama\n"


@pytest.mark.parametrize(
    "model",
    [
        'x"; touch pwned; "',
        "$(touch pwned)",
        "a b",
        "*",
        "-h",
        "../../etc/passwd",
        "ü" + chr(0x2028),
    ],
)
def test_the_smoke_verify_calls_pass_a_hostile_model_through_as_one_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.chdir(tmp_path)
    assert SmokeVerifyCall.argv(2, model=model)[-2:] == ["--model", model]
    gemini = SmokeVerifyCall.argv(3, "gemini", model)
    assert gemini[gemini.index("--model") + 1] == model
    assert f"/v1beta/models/{model}:generateContent" in gemini
    assert not (tmp_path / "pwned").exists()


def test_the_end_to_end_verify_call_passes_a_scan_on_its_route(tmp_path: Path) -> None:
    call = SmokeVerifyCall(tmp_path, "e2e-script.yaml")
    call.scan()
    assert [r["tool_calls"] for r in call.records()] == [[], ["exec_command"], ["finish_scan"]]
    assert call.verify(SmokeVerifyCall.argv(2)) == (0, "")


def _tamper(index: int, **fields: Any) -> Callable[[list[dict[str, Any]]], None]:
    def apply(records: list[dict[str, Any]]) -> None:
        records[index].update(fields)

    return apply


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        # the stub answers any name, so the recorded model is what proves the route
        (
            _tamper(0, model="claude-opus-4-1"),
            "seq 0 /v1/messages: asked for model 'claude-opus-4-1'",
        ),
        (_tamper(2, model=None), "seq 2 /v1/messages: asked for model None"),
        (
            _tamper(1, headers={"authorization": "REDACTED"}),
            "seq 1 /v1/messages: no x-api-key header",
        ),
        (_tamper(1, headers=["x-api-key"]), "seq 1 /v1/messages: no x-api-key header"),
        (_tamper(0, path="/v1/messages?key=REDACTED"), "seq 0 /v1/messages: a key in the query"),
        (
            _tamper(0, path="/v1/chat/completions"),
            "seq 0: a request to '/v1/chat/completions', off",
        ),
        (lambda records: records.pop(), "tool call never answered: exec_command"),
        (lambda records: records.clear(), "no request reached the stub model"),
    ],
)
def test_the_end_to_end_verify_call_fails_a_scan_off_its_route(
    tmp_path: Path, tamper: Callable[[list[dict[str, Any]]], None], message: str
) -> None:
    call = SmokeVerifyCall(tmp_path, "e2e-script.yaml")
    call.scan()
    records = call.records()
    tamper(records)
    code, err = call.verify(SmokeVerifyCall.argv(2), records)
    assert code == 1 and message in err, err


@pytest.mark.parametrize(
    ("method", "path"),
    [
        # what a later Strix or LiteLLM could add on the side: the stub 404s or answers
        # them, --expect alone never looks, and a real cell's gateway would refuse them
        ("POST", "/v1/messages/count_tokens"),
        ("GET", "/v1/models"),
        ("POST", "/v1/messages/batches"),
        ("POST", "/v1/complete"),
    ],
)
def test_the_end_to_end_verify_call_fails_a_side_call(
    tmp_path: Path, method: str, path: str
) -> None:
    call = SmokeVerifyCall(tmp_path, "e2e-script.yaml")
    call.scan()
    body = {"model": "claude-sonnet-4-5", "messages": []}
    call.send(path, body, SmokeVerifyCall.KEYS["anthropic"], method)
    code, err = call.verify(SmokeVerifyCall.argv(2))
    assert code == 1 and f"seq 3: a request to '{path}', off the route" in err, err


@pytest.mark.parametrize("provider", sorted(StrixAdapter.ROUTES))
def test_the_call_path_verify_call_passes_each_route(tmp_path: Path, provider: str) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe(provider)
    assert len(call.records()) == 5 and {r["status"] for r in call.records()} == {200}
    assert call.verify(SmokeVerifyCall.argv(3, provider)) == (0, "")


@pytest.mark.parametrize(
    ("provider", "drive", "message"),
    [
        # another provider's route, or Gemini's OpenAI-compatible one, is not this run's
        ("anthropic", lambda c: c.probe("openai", "claude-sonnet-4-5"), "off the route"),
        ("openai", lambda c: c.probe("anthropic", "gpt-5.1"), "off the route"),
        ("openai", lambda c: c.probe("gemini", "gpt-5.1"), "off the route"),
        ("gemini", lambda c: c.probe("openai", "gemini-2.5-pro"), "off the route"),
        ("gemini", lambda c: c.probe("gemini", "gemini-2.5-flash"), "off the route"),
        # the right path, but for another model, which the stub answers just the same
        ("anthropic", lambda c: c.probe("anthropic", "claude-opus-4-1"), "asked for model"),
        ("openai", lambda c: c.probe("openai", "gpt-4o"), "asked for model"),
    ],
)
def test_the_call_path_verify_call_fails_a_run_off_its_route(
    tmp_path: Path, provider: str, drive: Callable[[SmokeVerifyCall], None], message: str
) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    drive(call)
    code, err = call.verify(SmokeVerifyCall.argv(3, provider))
    assert code == 1 and message in err, err


def test_the_gemini_verify_call_wants_the_key_in_its_header_and_both_endpoints(
    tmp_path: Path,
) -> None:
    argv = SmokeVerifyCall.argv(3, "gemini")
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("gemini")
    good = call.records()
    # a key in the query string (Gemini's own `?key=`), even with the header present
    keyed = [dict(r) for r in good]
    keyed[0]["path"] += "?key=REDACTED"
    code, err = call.verify(argv, keyed)
    assert code == 1 and "a key in the query string" in err, err
    # no streamed call, or no plain one: each endpoint must have worked once
    for verb in ("streamGenerateContent", "generateContent"):
        kept = [r for r in good if not r["path"].split("?")[0].endswith(f":{verb}")]
        code, err = call.verify(argv, kept)
        assert code == 1 and f"never called: /v1beta/models/gemini-2.5-pro:{verb}" in err, err


# ------------------------------------------- step 3's own check (adapter brief, Update 4)


def _streamed_openai(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The one streamed record of an OpenAI-route probe."""
    (streamed,) = [r for r in records if r["body"].get("stream") is True]
    return streamed


@pytest.mark.parametrize("provider", sorted(StrixAdapter.ROUTES))
def test_the_call_path_check_passes_each_route(tmp_path: Path, provider: str) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe(provider)
    result = call.check_paths(provider)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"{provider}: all 4 call paths reached the tap (5 requests)" in result.stdout


def test_the_call_path_check_lets_unstreamed_and_native_calls_go_without_usage(
    tmp_path: Path,
) -> None:
    # only a streamed OpenAI-format call must ask; Anthropic and native Gemini report
    # usage by themselves, and a plain chat completion carries it anyway
    for provider in ("anthropic", "gemini"):
        call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
        call.probe(provider)
        assert not any("stream_options" in r["body"] for r in call.records())
        assert call.check_paths(provider).returncode == 0
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("openai")
    plain = [r for r in call.records() if r["body"].get("stream") is not True]
    assert len(plain) == 4 and not any("stream_options" in r["body"] for r in plain)
    assert call.check_paths("openai").returncode == 0


@pytest.mark.parametrize(
    "options",
    [
        "missing",  # what the SDK sends with its default settings to a base not OpenAI's
        None,
        {},
        {"include_usage": False},
        {"include_usage": None},
        {"include_usage": "true"},
        {"include_usage": 1},
        {"usage": True},
        [True],
        "include_usage",
        {"include_usage": {"include_usage": True}},
    ],
)
def test_the_call_path_check_wants_usage_on_a_streamed_openai_call(
    tmp_path: Path, options: object
) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("openai")
    records = call.records()
    body = _streamed_openai(records)["body"]
    if options == "missing":
        del body["stream_options"]
    else:
        body["stream_options"] = options
    result = call.check_paths("openai", records)
    assert result.returncode != 0
    assert "seq 2 /v1/chat/completions streams without stream_options.include_usage true" in (
        result.stderr
    ), result.stderr


def test_the_call_path_check_judges_a_stream_by_the_stub_too(tmp_path: Path) -> None:
    # a body that hides its stream flag the stub still streamed for is held to the rule
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("openai")
    records = call.records()
    streamed = _streamed_openai(records)
    del streamed["body"]["stream_options"]
    streamed["body"]["stream"] = "yes"
    assert streamed["stream"] is True
    result = call.check_paths("openai", records)
    assert result.returncode != 0 and "streams without stream_options" in result.stderr


@pytest.mark.parametrize("body", ["a string", ["a", "list"], None, 42])
def test_the_call_path_check_refuses_a_streamed_call_whose_body_is_not_an_object(
    tmp_path: Path, body: object
) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("openai")
    records = call.records()
    _streamed_openai(records)["body"] = body
    result = call.check_paths("openai", records)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr, result.stderr
    assert "seq 2 /v1/chat/completions streams without" in result.stderr, result.stderr


def test_the_call_path_check_holds_gemini_openai_base_to_the_same_rule(tmp_path: Path) -> None:
    # not a route Strix takes here, but a call to it must ask for usage all the same
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("gemini")
    records = call.records()
    records.append(
        {
            "seq": 5,
            "path": "/v1beta/openai/chat/completions",
            "body": {"model": "gemini-2.5-pro", "messages": [], "stream": True},
            "stream": True,
        }
    )
    result = call.check_paths("gemini", records)
    assert result.returncode != 0
    assert "seq 5 /v1beta/openai/chat/completions streams without" in result.stderr


@pytest.mark.parametrize(
    ("n", "good"),
    [
        (1, True),
        (None, True),
        (2, False),
        (0, False),
        (-1, False),
        ("1", False),
        (True, False),
        (1.0, False),
        ([1], False),
        (10**30, False),
    ],
)
def test_the_call_path_check_wants_one_answer_a_call(tmp_path: Path, n: object, good: bool) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("openai")
    records = call.records()
    records[1]["body"]["n"] = n
    result = call.check_paths("openai", records)
    assert (result.returncode == 0) is good, result.stderr
    if not good:
        assert f"seq 1 /v1/chat/completions asks for n={n!r} answers" in result.stderr


@pytest.mark.parametrize(
    ("count", "good"), [(1, True), (None, True), (2, False), (0, False), ("2", False)]
)
def test_the_call_path_check_wants_one_gemini_candidate(
    tmp_path: Path, count: object, good: bool
) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("gemini")
    records = call.records()
    records[0]["body"]["generationConfig"] = {"candidateCount": count}
    result = call.check_paths("gemini", records)
    assert (result.returncode == 0) is good, result.stderr
    if not good:
        assert f"asks for candidateCount={count!r}" in result.stderr


def test_the_call_path_check_still_wants_every_path_and_the_stream(tmp_path: Path) -> None:
    call = SmokeVerifyCall(tmp_path, "stub-script.yaml")
    call.probe("openai")
    records = [r for r in call.records() if r["body"].get("stream") is not True]
    result = call.check_paths("openai", records)
    assert result.returncode != 0
    assert "openai: no request from the main agent path" not in result.stderr
    assert "the streamed main-agent call never reached /v1/chat/completions" in result.stderr
    result = call.check_paths("openai", [])
    assert result.returncode != 0 and "no request from the start-up preflight" in result.stderr
