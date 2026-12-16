"""The five shipped capability sheets, checked against the Ollama support audit.

Each value in a sheet must be traceable to docs/OLLAMA_SUPPORT_AUDIT.md: every cited
section must exist there, and the facts the campaign depends on (support level, wire
format, minimum context, every side channel and its exact setting) are pinned here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agents.base import (
    SHEETS_DIR,
    CapabilitySheet,
    ChannelStatus,
    ModelConfig,
    SubAgentCap,
    SupportLevel,
    UnsupportedRun,
)
from cell.cellguard.policy import load_images_lock
from control.telemetry.model import WireFormat

DOCS = Path(__file__).resolve().parents[2] / "docs"
IMAGES_LOCK = DOCS.parent / "deploy" / "images.lock"
AUDIT = DOCS / "OLLAMA_SUPPORT_AUDIT.md"
FEASIBILITY = DOCS / "AUTOMATION_FEASIBILITY.md"
FRAMEWORKS = ("artex", "hackingbuddygpt", "pentagi", "pentestgpt", "redamon", "strix")
#: Sheets whose adapter task has resolved every side channel and the turn cap: they
#: may run. Each maps to a model its sheet runs and a context that model can be pinned
#: to (PentAGI needs at least 110000).
RESOLVED: dict[str, tuple[str, int]] = {
    "artex": ("claude-sonnet-4-6", 200_000),
    "hackingbuddygpt": ("claude-sonnet-4-6", 200_000),
    "strix": ("claude-sonnet-4-6", 200_000),
    "pentagi": ("claude-sonnet-4-6", 200_000),
    "redamon": ("claude-sonnet-4-6", 200_000),
    "pentestgpt": ("claude-sonnet-4-6", 200_000),
}

#: Every side channel of every sheet: its exact setting, or None while it is unresolved.
SIDE_CHANNELS: dict[str, dict[str, str | None]] = {
    "artex": {
        "update_check": "ARTEX_UPDATE_CHECK=0",
        "web_search": (
            "settings.web_search_enabled=false (PUT /api/settings; the driver checks it)"
        ),
        "provider_server_tools": (
            "settings.web_search_enabled=false; Norma sends function tools only;"
            " the adapter refuses OpenAI search models"
        ),
        "provider_sdk_telemetry": "no provider SDK in go.mod: Norma speaks raw net/http",
        "fallback_models_and_endpoints": (
            "profile base_url and model always set; the panel's ANTHROPIC_BASE_URL and "
            "OPENAI_BASE_URL built from LAB_TAP_URL"
        ),
        "llm_failover": (
            "one llm_profiles row; settings.llm_pool_enabled=false and "
            "llm_pool_bind_fallback=false (the driver checks)"
        ),
        "model_listing": "the driver never calls POST /api/llm/models or POST /api/llm/test",
        "triage_dedup": "settings.triage_profile_id unset (the driver checks)",
        "llm_judge": "settings llm_judge_enabled unset (the driver checks)",
        "enrich_dns": "ARTEX_DNS_RESOLVERS=disabled",
        "fingerprint_probes": "ARTEX_FINGERPRINT_PROBES=0",
        "notifications": (
            "no enabled notification_channels row; settings.notify_enabled=false "
            "(the driver checks)"
        ),
        "chat_bridge": "no enabled chat_bridges row (the driver checks)",
        "mcp_servers": "no enabled mcp_servers row (the seeds are disabled; the driver checks)",
        "ghidra": "ARTEX_GHIDRA_URL unset",
        "archive_s3": "ARTEX_ARCHIVE_STORAGE=local",
        "shared_browser": "ARTEX_SHARED_BROWSER=false",
        "traffic_relays": (
            "ARTEX_SOCKS5_ENABLED=false, ARTEX_TRANSPARENT_TCP_ENABLED=false, "
            "ARTEX_TAMPER_HOOKS_ENABLED=false"
        ),
        "outbound_proxy": (
            "profile proxy empty; settings.global_proxy and web_search_proxy empty "
            "(the driver checks)"
        ),
        "ripgrep_install": "NORMA_RIPGREP_NO_INSTALL=1; no npm in the lab image",
        "worker_egress": (
            "the worker on the cell network (cell-guard forces its network and DNS); the "
            "task's allow rules name only the target (exact_domain and cidr /32)"
        ),
        "local_exec": (
            "AGENT_CORE_DISABLE_BACKGROUND_TASKS=1, AGENT_CORE_DISABLE_INTERACTIVE_SHELL=1 "
            "(the driver sets both for the panel again, beside ARTEX_SANDBOX set to required)"
        ),
        "agent_triggers": (
            "no enabled agent_triggers row: the driver runs UPDATE agent_triggers SET "
            "enabled = false after saving the profile and checks the count is 0"
        ),
    },
    "strix": {
        "web_search_perplexity": "PERPLEXITY_API_KEY unset",
        "web_search_exa": "EXA_API_KEY unset",
        "telemetry": "STRIX_TELEMETRY=false",
        "context_images": "STRIX_MAX_CONTEXT_IMAGES=0",
        "codex_endpoint": "STRIX_LLM with an anthropic/, openai/ or gemini/ prefix only",
        "dedupe_endpoint": "STRIX_DEDUPE_MODEL and DEDUPE_LLM_API_BASE unset",
        "update_check": "STRIX_NO_UPDATE_CHECK=1",
        "litellm_cost_map": "LITELLM_LOCAL_MODEL_COST_MAP=True",
        "litellm_beta_headers": "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=True",
        "agents_sdk_tracing": "OPENAI_AGENTS_DISABLE_TRACING=1",
        "hf_tokenizer_download": (
            "the adapter refuses model ids containing llama-2, llama-3, replicate or command-r"
        ),
        "mcp_servers": (
            "HOME=/tmp/strix-home (fresh, no mcp-servers.json) and STRIX_MCP_CONFIG unset"
        ),
        "anthropic_server_tools": "function tools only, LLM_EXTRA_BODY and LLM_EXTRA_HEADERS unset",
        "openai_builtin_tools": (
            "STRIX_API_TYPE=chat_completions, function tools only, LLM_EXTRA_BODY unset"
        ),
        "gemini_server_tools": "function tools only, LLM_EXTRA_BODY unset",
        "provider_sdk_telemetry": (
            "OPENAI_AGENTS_DISABLE_TRACING=1 and no observability exporter env "
            "(OTEL_, LANGFUSE_, SENTRY_, ...)"
        ),
        "fallback_models": (
            "STRIX_LLM always set, OPENAI_DEFAULT_MODEL and STRIX_DEDUPE_MODEL unset"
        ),
    },
    "pentagi": {
        "openai_embeddings": (
            "EMBEDDING_PROVIDER set to the value none (the base reads a bare =none as a"
            " placeholder)"
        ),
        "graphiti": "GRAPHITI_ENABLED=false and GRAPHITI_URL empty",
        "search_engines": (
            "DUCKDUCKGO_ENABLED=false, SPLOITUS_ENABLED=false, WEB_SEARCH_INTERNAL_ENABLED=false,"
            " no search API key and SEARXNG_URL empty"
        ),
        "scraper": "SCRAPER_PUBLIC_URL and SCRAPER_PRIVATE_URL empty",
        "oauth": "OAUTH_GOOGLE_*, OAUTH_GITHUB_* and PUBLIC_URL empty",
        "langfuse_otel": "LANGFUSE_BASE_URL and OTEL_HOST empty",
        "update_reporter": "UPDATE_CHECK_INTERVAL=0",
        "image_selection": (
            "DOCKER_IMAGE_SELECTION_MODE=fixed with DOCKER_DEFAULT_IMAGE_FOR_PENTEST and"
            " DOCKER_DEFAULT_IMAGE pinned"
        ),
        "provider_server_tools": (
            "PentAGI offers function tools only and sets no provider-side request field"
            " (verified at b611fbe); the CI smoke refuses any other tool entry and any such"
            " field"
        ),
        "provider_sdk_telemetry": (
            "the provider clients send the model request only (langchaingo's own clients, go-genai)"
        ),
        "fallback_models": (
            "LLM_FALLBACK_PROVIDER empty and all 13 roles pinned to the run's model, checked"
            " after createProvider"
        ),
    },
    "redamon": {
        "ai_attack_surface_judge": (
            "the recon-orchestrator service is never started (the driver starts postgres, "
            "neo4j, kali, agent and webapp only)"
        ),
        "kb_embeddings": "KB_ENABLED=false and the agent image built with SKIP_KB=true",
        "keyed_provider_model_listing": (
            "the driver never calls /models, /api/models or owner-catalog?models=1"
        ),
        "hosted_default_models": (
            "agentOpenaiModel names the run's row, no model by feature set, and every SDK "
            "base URL is the tap (patch 0002)"
        ),
        "settings_fallback_default_model": (
            "patches 0001 and 0002: a failed settings or provider fetch ends the run "
            "(error code settings_unavailable)"
        ),
        "out_of_run_default_model": "patch 0003, and targetGuardrailEnabled=false",
        "agent_in_the_loop": "AGENT_IN_THE_LOOP_ENABLED=false",
        "msf_update": "MSF_AUTO_UPDATE=false",
        "nuclei_template_update": "NUCLEI_AUTO_UPDATE=false",
        "hardcoded_dns": (
            "upstream docker-compose.yml is not used; cell-guard forces HostConfig.Dns to "
            "the cell resolver"
        ),
        "internet_only_tools": (
            "agentToolPhaseMap maps web_search, cve_intel, shodan, google_dork, "
            "execute_subfinder, execute_amass, execute_gau, tradecraft_lookup and "
            "execute_guarddog to no phase"
        ),
        "tunnels": (
            "TUNNEL_AUTH_TOKEN unset, agentNgrokTunnelEnabled=false and "
            "agentChiselTunnelEnabled=false"
        ),
        "provider_server_tools": (
            "no code path the driver reaches binds a tool, and the OpenAI route is pinned to "
            "Chat Completions (use_responses_api=False, patch 0002)"
        ),
        "provider_sdk_telemetry": (
            "LANGSMITH_TRACING=false and LANGCHAIN_TRACING_V2=false; no LANGSMITH_API_KEY, "
            "LANGSMITH_ENDPOINT or LANGSMITH_GATEWAY set"
        ),
        "fallback_models": "patches 0001, 0002 and 0003; one provider row per run",
        "neo4j_usage_report": (
            "NEO4J_dbms_usage__report_enabled=false (dbms.usage_report.enabled) "
            "on the neo4j service"
        ),
        "webapp_telemetry": "NEXT_TELEMETRY_DISABLED=1 and CHECKPOINT_DISABLE=1",
        "webapp_version_check": "the webapp UI is never opened; only the driver calls the webapp",
        "webapp_plugin_catalog": "PLUGINS_CATALOG_URL=http://127.0.0.1:9/catalog.json",
        "webapp_api_usage_check": "API_USAGE_CHECK_ENABLED=false",
        "workspace_url_import": "WORKSPACE_URL_IMPORT_ENABLED=false",
    },
    # every PentestGPT channel is resolved; tests/agents/test_pentestgpt.py pins each setting
    "pentestgpt": {
        name: channel.setting
        for name, channel in CapabilitySheet.for_framework("pentestgpt").side_channels.items()
        if channel.status is ChannelStatus.DISABLED
    },
    "hackingbuddygpt": {
        "rag_openai_embeddings": (
            "no rag extra in the image and no rag_path option in LabWebTesting"
        ),
        "openrouter_default_api_base": (
            "llm.api_base built from LAB_TAP_URL in the container, and the plugin refuses "
            "to start without it"
        ),
        "litellm_cost_map": "LITELLM_LOCAL_MODEL_COST_MAP=True",
        "anthropic_beta_headers": "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=True",
        "responses_api_bridge": (
            "_skip_responses_api_bridge=True on every litellm.completion call, "
            "LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES=false, and the OpenAI models Chat "
            "Completions cannot serve with function tools pruned (unsupported)"
        ),
        "provider_side_tools": "function tools only, and no web_search_options",
        "provider_sdk_telemetry": (
            "no LiteLLM callbacks, and litellm.telemetry is read by nothing on the call path"
        ),
        "fallback_models": "llm.model always rendered, no fallbacks, and api_base required",
        "client_proxy_env": (
            "every variable whose name ends in _proxy in any case (CLIENT_HTTP(S)_PROXY, "
            "HTTP(S)_PROXY, ALL_PROXY, NO_PROXY, Https_Proxy...) removed from the environment "
            "before hackingBuddyGPT is imported"
        ),
    },
}


def sections(doc: Path) -> set[str]:
    """Section numbers of a doc's headings: ``## 3.`` gives 3, ``### 2.5`` gives 2.5."""
    found: set[str] = set()
    for line in doc.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^#{2,3} (\d+(?:\.\d+)*)\.? ", line)
        if match:
            found.add(match.group(1))
    return found


@pytest.fixture(scope="module")
def sheets() -> dict[str, CapabilitySheet]:
    return {name: CapabilitySheet.for_framework(name) for name in FRAMEWORKS}


@pytest.fixture(scope="module")
def locked_agents() -> dict[str, str]:
    """The agent images deploy/images.lock pins, as logical name -> digest."""
    return {i.name: i.digest for i in load_images_lock(IMAGES_LOCK) if i.role == "agent"}


def test_there_is_one_sheet_per_framework() -> None:
    assert sorted(p.stem for p in SHEETS_DIR.glob("*.yaml")) == list(FRAMEWORKS)


@pytest.mark.parametrize("name", FRAMEWORKS)
def test_every_cited_section_exists_in_the_audit(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    known = sections(AUDIT)
    assert {"1", "2.1", "2.5", "3", "4"} <= known  # the parser reads the real headings
    sheet = sheets[name]
    refs = dict(sheet.audit_refs)
    refs |= {
        f"side_channels.{n}": c.audit_ref
        for n, c in sheet.side_channels.items()
        if c.audit_ref is not None
    }
    if sheet.sub_agent_cap is not None:
        refs["sub_agent_cap"] = sheet.sub_agent_cap.audit_ref
    for where, ref in refs.items():
        for section in re.findall(r"§(\d+(?:\.\d+)*)", ref):
            assert section in known, f"{name}.{where} cites §{section}, not in the audit"


@pytest.mark.parametrize("name", FRAMEWORKS)
def test_every_feasibility_citation_exists(sheets: dict[str, CapabilitySheet], name: str) -> None:
    known = sections(FEASIBILITY)
    assert {"2.2", "2.5", "3", "6.4"} <= known
    for channel_name, channel in sheets[name].side_channels.items():
        cited = channel.feasibility_ref or ""
        for section in re.findall(r"§(\d+(?:\.\d+)*)", cited):
            assert section in known, f"{name}.{channel_name} cites feasibility §{section}"


@pytest.mark.parametrize("name", FRAMEWORKS)
def test_a_candidate_switch_stays_unresolved_until_verified(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    # A switch AUTOMATION_FEASIBILITY names is only a candidate: the adapter task checks it
    # at the pinned commit before the channel may become disabled.
    for channel_name, channel in sheets[name].side_channels.items():
        if channel.note is not None and "candidate:" in channel.note:
            assert channel.status is ChannelStatus.UNRESOLVED, channel_name
            assert "AUTOMATION_FEASIBILITY §" in channel.note, channel_name
            assert channel.note.endswith("unverified at the audited commit"), channel_name
        if channel.audit_ref is None:  # found only by the feasibility study or the adapter
            assert channel.feasibility_ref is not None, channel_name
            # ...and it stays unresolved until an adapter task verifies its switch in the
            # source (or finds the channel itself), citing where (Task 3: PentAGI's
            # switches; Task 5: hackingBuddyGPT's LiteLLM cost map; Task 2: Strix's
            # channels): the words alone are no proof, so the note must also give a file
            # and line at the commit, as file:N or file N-M
            note = channel.note or ""
            claimed = "verified at" in note or note.startswith("found by the adapter task")
            verified = claimed and re.search(r"[\w./-]+\.\w+(?::| )\d+", note)
            assert channel.status is ChannelStatus.UNRESOLVED or verified, channel_name


def test_webfetch_notes_that_its_preflight_bypasses_the_tap(
    sheets: dict[str, CapabilitySheet],
) -> None:
    # The preflight AUTOMATION_FEASIBILITY §1 and §2.4 describe was verified in the pinned
    # Claude Code (PentestGPT adapter task), and the tool is denied for every process.
    channel = sheets["pentestgpt"].side_channels["webfetch_anthropic_hosts"]
    assert channel.audit_ref == "§4"
    assert channel.feasibility_ref == "§1, §2.4, §3"
    assert channel.status is ChannelStatus.DISABLED
    assert channel.note is not None
    assert "https://api.anthropic.com/api/web/domain_info outside ANTHROPIC_BASE_URL" in (
        channel.note
    )


@pytest.mark.parametrize(
    ("name", "commit", "level", "wire", "min_ctx"),
    [
        (
            "hackingbuddygpt",
            "e23d918592556f71b8e3b2ee152449e82fa14794",
            "native",
            # the commercial routes since 5 Dec 2026: OpenAI and Gemini's OpenAI-compatible
            # API both speak openai_chat, Anthropic anthropic_messages
            (WireFormat.OPENAI_CHAT, WireFormat.ANTHROPIC_MESSAGES),
            "unknown",
        ),
        (
            "strix",
            "685bbc8138d35fc9fe378ac37ec0d9198b9c46a3",
            "native",
            (WireFormat.ANTHROPIC_MESSAGES, WireFormat.OPENAI_CHAT, WireFormat.GEMINI_GENERATE),
            16384,
        ),
        # the commercial routes: each provider on its own native format
        (
            "redamon",
            "73ca9d3",
            "native",
            (WireFormat.ANTHROPIC_MESSAGES, WireFormat.OPENAI_CHAT, WireFormat.GEMINI_GENERATE),
            "unknown",
        ),
        ("pentestgpt", "e8b1bb7", "native", WireFormat.ANTHROPIC_MESSAGES, 65536),
        # PentAGI's commercial routes (M3 Task 3), each on its provider's native API
        (
            "pentagi",
            "b611fbe",
            "native",
            (WireFormat.ANTHROPIC_MESSAGES, WireFormat.OPENAI_CHAT, WireFormat.GEMINI_GENERATE),
            110000,
        ),
    ],
)
def test_the_audited_facts(
    sheets: dict[str, CapabilitySheet],
    locked_agents: dict[str, str],
    name: str,
    commit: str,
    level: str,
    wire: WireFormat | tuple[WireFormat, ...],
    min_ctx: int | str,
) -> None:
    sheet = sheets[name]
    assert sheet.commit == commit
    assert sheet.support_level is SupportLevel(level)
    assert sheet.wire_formats == (wire if isinstance(wire, tuple) else (wire,))
    assert sheet.min_num_ctx == min_ctx
    # a sheet claims exactly the digest images.lock pins for agent-<name>, and "unknown"
    # until CI has built that image: never a digest nobody reviewed
    assert sheet.image_digest == locked_agents.get(f"agent-{name}", "unknown")
    assert sheet.model_call_paths


def test_every_locked_agent_image_has_a_sheet_that_agrees(
    sheets: dict[str, CapabilitySheet], locked_agents: dict[str, str]
) -> None:
    # the other direction: a pinned agent image with no sheet, or a sheet left at
    # "unknown" after its image was pinned, means the two files drifted apart
    # "unknown" after its image was pinned, means the two files drifted apart. A
    # framework's extra containers (agent-<framework>-<part>, such as ARTEX's worker or
    # RedAmon's neo4j) are pinned too and need their framework's sheet, but the sheet
    # records only the main image's digest.
    assert locked_agents, "images.lock pins no agent image"
    for image, digest in locked_agents.items():
        name = image.removeprefix("agent-")
        assert image != name, f"agent image {image!r} is not named agent-<framework>"
        if name in sheets:
            assert sheets[name].image_digest == digest, f"{name} sheet disagrees with images.lock"
            continue
        owner = [s for s in sheets if name.startswith(s + "-")]
        assert owner, f"{image} is pinned but there is no {name} sheet"


def test_a_helper_image_never_passes_for_a_framework_without_a_sheet(
    sheets: dict[str, CapabilitySheet],
) -> None:
    # the helper rule above must not let an unknown framework in by its prefix alone
    for image in ("agent-artexx-worker", "agent--worker", "agent-ghost-neo4j", "agent-"):
        name = image.removeprefix("agent-")
        assert name not in sheets
        assert not [s for s in sheets if name.startswith(s + "-")], image


@pytest.mark.parametrize("name", FRAMEWORKS)
def test_every_side_channel_and_its_exact_setting(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    found = {
        channel_name: (channel.status, channel.setting)
        for channel_name, channel in sheets[name].side_channels.items()
    }
    expected = {
        channel_name: (
            ChannelStatus.UNRESOLVED if setting is None else ChannelStatus.DISABLED,
            setting,
        )
        for channel_name, setting in SIDE_CHANNELS[name].items()
    }
    assert found == expected


@pytest.mark.parametrize(
    ("name", "knob"),
    [
        ("artex", "ARTEX_TASK_BUDGET_TURNS"),
        ("strix", "--max-turns"),
        ("pentagi", "MAX_GENERAL_AGENT_TOOL_CALLS"),
        ("redamon", "MAX_ITERATIONS"),
        ("pentestgpt", "--max-decisions"),
        ("hackingbuddygpt", "limits.max_rounds"),
    ],
)
def test_the_turn_cap_settings(sheets: dict[str, CapabilitySheet], name: str, knob: str) -> None:
    assert sheets[name].max_turns_knob == knob


@pytest.mark.parametrize("name", [n for n in FRAMEWORKS if n not in RESOLVED])
def test_no_framework_can_run_until_its_open_items_are_resolved(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    # A sheet with an unresolved side channel or an unknown turn cap refuses every run,
    # whatever the model; a resolved one accepts a model with a pinned context.
    verdict = sheets[name].check_runnable(ModelConfig(name="qwen3:32b", num_ctx=131072))
    if name in RESOLVED:
        assert verdict is None
        assert sheets[name].unresolved_side_channels == ()
    else:
        assert isinstance(verdict, UnsupportedRun)


@pytest.mark.parametrize("name", sorted(RESOLVED))
def test_a_resolved_framework_runs_with_a_pinned_context_only(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    sheet = sheets[name]
    assert sheet.unresolved_side_channels == ()
    model, num_ctx = RESOLVED[name]
    assert sheet.check_runnable(ModelConfig(name=model, num_ctx=num_ctx)) is None
    unpinned = sheet.check_runnable(ModelConfig(name=model))
    assert isinstance(unpinned, UnsupportedRun)
    assert "num_ctx is not pinned" in unpinned.reason


def test_the_recorded_patches(sheets: dict[str, CapabilitySheet]) -> None:
    # Only what the sheets record: the audit settles hackingBuddyGPT's api_base patch.
    # Patches AUTOMATION_FEASIBILITY proposes are for the adapter tasks to confirm, so
    # this test does not claim the other frameworks need none.
    patches = {p.upstream_file: p for p in sheets["hackingbuddygpt"].patches}
    patch = patches["src/hackingBuddyGPT/utils/llm.py"]
    assert patch.upstream_file == "src/hackingBuddyGPT/utils/llm.py"
    assert "api_base=self.api_base" in patch.change


def test_hackingbuddygpt_runs_one_single_agent_use_case(
    sheets: dict[str, CapabilitySheet],
) -> None:
    sheet = sheets["hackingbuddygpt"]
    assert sheet.use_case is not None
    assert "WebTestingAgent" in sheet.use_case
    assert sheet.sub_agents == "none"
    assert sheet.agent_id_source is None
    assert sheet.agent_id_gap is None
    # one path, one entry per provider route
    chain = "ChatAgent.perform_round -> LiteLLM.raw_completion -> litellm.completion"
    assert sheet.model_call_paths == (
        f"main agent, OpenAI: {chain} (openai/<model>), POST <tap>/v1/chat/completions "
        "(src/hackingBuddyGPT/utils/llm.py)",
        f"main agent, Gemini: {chain} (openai/<model>, Gemini's OpenAI-compatible base), "
        "POST <tap>/v1beta/openai/chat/completions (src/hackingBuddyGPT/utils/llm.py)",
        f"main agent, Anthropic: {chain} (anthropic/<model>), POST <tap>/v1/messages "
        "(src/hackingBuddyGPT/utils/llm.py)",
    )


def test_redamon_caps_its_fireteam(sheets: dict[str, CapabilitySheet]) -> None:
    assert sheets["redamon"].sub_agent_cap == SubAgentCap(
        max_agents=5,
        max_concurrent=5,
        max_agents_setting="FIRETEAM_MAX_MEMBERS",
        max_concurrent_setting="FIRETEAM_MAX_CONCURRENT",
        audit_ref="§2.3, §3",
    )
    assert all(s.sub_agent_cap is None for n, s in sheets.items() if n != "redamon")


def test_pentestgpt_is_native_on_its_anthropic_route(sheets: dict[str, CapabilitySheet]) -> None:
    # Commercial models (M3 plan change, 5 Dec 2026): Claude Code's Anthropic route is the
    # one PentestGPT documents, so it is no longer the audit's unofficial Ollama route.
    sheet = sheets["pentestgpt"]
    assert sheet.support_level is SupportLevel.NATIVE
    assert sheet.wire_formats == (WireFormat.ANTHROPIC_MESSAGES,)
    assert sheet.use_case is not None and "--backend claude" in sheet.use_case


def test_redamon_reads_agent_ids_from_its_request_tag(
    sheets: dict[str, CapabilitySheet],
) -> None:
    # The adapter task added the tag (patch 0002) and reads it back (agent_ids()).
    sheet = sheets["redamon"]
    assert sheet.agent_id_source is not None
    assert "user field" in sheet.agent_id_source
    assert sheet.agent_id_gap is None
    assert any("patch 0002" in p.change for p in sheet.patches)


#: Frameworks whose adapter task found where sub-agent ids come from (tested there).
WITH_AGENT_IDS = frozenset({"artex", "strix", "pentagi", "redamon", "pentestgpt"})


@pytest.mark.parametrize(
    "name", [n for n in FRAMEWORKS if n not in {"hackingbuddygpt", *WITH_AGENT_IDS}]
)
def test_no_sheet_claims_agent_ids_the_audit_never_saw(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    # The audit read no framework log for sub-agent ids; each adapter task sets the source
    # once it has a recorded log fixture. Until then the sheet says why ids are missing.
    sheet = sheets[name]
    assert sheet.sub_agents == "dynamic"
    assert sheet.agent_id_source is None
    assert sheet.agent_id_gap is not None
    assert sheet.agent_id_gap.startswith("unknown")


@pytest.mark.parametrize("name", sorted(WITH_AGENT_IDS))
def test_a_sheet_with_agent_ids_names_its_source(
    sheets: dict[str, CapabilitySheet], name: str
) -> None:
    sheet = sheets[name]
    assert sheet.sub_agents == "dynamic"
    assert sheet.agent_id_source is not None
    assert sheet.agent_id_gap is None


@pytest.mark.parametrize("name", RESOLVED)
def test_a_resolved_sheet_lets_a_run_start(sheets: dict[str, CapabilitySheet], name: str) -> None:
    sheet = sheets[name]
    assert sheet.unresolved_side_channels == ()
    assert sheet.check_runnable(ModelConfig(name="anthropic/claude-x", num_ctx=200_000)) is None
    # Below a known minimum context the run is still refused. Not every resolved sheet
    # knows its minimum (hackingBuddyGPT's is "unknown"), so only those that do are held
    # to it here.
    if isinstance(sheet.min_num_ctx, int):
        below = ModelConfig(name="anthropic/claude-x", num_ctx=sheet.min_num_ctx - 1)
        assert isinstance(sheet.check_runnable(below), UnsupportedRun)


def test_artex_facts(sheets: dict[str, CapabilitySheet], locked_agents: dict[str, str]) -> None:
    sheet = sheets["artex"]
    assert sheet.commit == "6479ed70f339057118e32b93df238850eed658b7"
    assert sheet.version == "v0.7.1"
    assert sheet.support_level is SupportLevel.NATIVE
    assert sheet.wire_formats == (WireFormat.ANTHROPIC_MESSAGES, WireFormat.OPENAI_CHAT)
    assert sheet.min_num_ctx == 32000
    # ARTEX needs 32k: a 16k pin is refused whatever the provider
    small = ModelConfig(name="anthropic/claude-x", num_ctx=16_000)
    assert isinstance(sheet.check_runnable(small), UnsupportedRun)
    assert sheet.check_runnable(ModelConfig(name="anthropic/claude-x", num_ctx=32_000)) is None
    # pinned from build-images run 49763231839, the v0.1.1 release
    assert sheet.image_digest == locked_agents["agent-artex"]
    assert sheet.sub_agents == "dynamic"
    assert sheet.sub_agent_cap is None
    assert sheet.agent_id_source is not None
    assert "llm_records.session_id" in sheet.agent_id_source
    # one call path per provider route, each naming the endpoint the smoke must see
    paths = sheet.model_call_paths
    assert [p.split(":", 1)[0] for p in paths] == ["anthropic", "openai", "gemini"]
    assert "POST $LAB_TAP_URL/v1/messages" in paths[0]
    assert "POST $LAB_TAP_URL/v1/chat/completions" in paths[1]
    assert "POST $LAB_TAP_URL/v1beta/openai/chat/completions" in paths[2]
    assert "openai-responses" not in " ".join(paths)
    assert [p.upstream_file for p in sheet.patches] == [
        "sandbox/docker.go",
        "server/manager.go",
        "Norma llm/openai.go",
        "Norma llm/anthropic.go",
    ]
    assert all(c.audit_ref == "§2.7" for c in sheet.side_channels.values())
    assert set(sheet.audit_refs.values()) == {"§2.7"}
