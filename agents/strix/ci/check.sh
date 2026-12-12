#!/usr/bin/env bash
# Check a freshly built Strix agent image before it is pushed. Called from the
# repository root by the agent-image job of .github/workflows/build-images.yml, after
# uv is set up. Strix runs only here, in CI, inside agents/ci/smoke.sh's cell, where
# the only reachable host is the recording stub model behind the tap and every other
# name resolves to an egress canary.
#
#  1. the image: uid 10001, Strix at the pinned commit with every lab patch applied,
#     a `docker` that refuses to run, no Anthropic or Google SDK, nothing in its ENV
#     from the adapter's FORBIDDEN_ENV or TELEMETRY_ENV_PREFIXES (read from the adapter
#     itself, never copied here), and an entrypoint that starts nothing without the
#     cell's LAB_TAP_URL;
#  2. a headless scan end to end on the Anthropic route, with Docker through cell-guard
#     (smoke.sh --docker) and the pinned Kali sandbox as the only worker image: the
#     preflight, the root agent's turns, one command in the sandbox, finish_scan. It
#     must exit 0 with the canary empty, and every request must be on the route's
#     endpoint with its key header and the model;
#  3. model-call paths, once per provider: probe_call_paths.py drives each path of the
#     sheet's model_call_paths through Strix's own code, started by the same entrypoint.
#     Each must reach the tap on the provider's endpoint with its key header and the
#     model (the same verify check as step 2), and the canary must stay empty. The main
#     agent also calls once streamed, as a scan does: that request must stream (on
#     Gemini, :streamGenerateContent with alt=sse, the endpoint each run records).
#
# smoke.sh gives the agent LAB_TAP_URL=http://tap:8000 itself, as a cell does with its
# own tap; the env files below never name it, so every base URL Strix uses is built
# from the cell's value by the entrypoint.
#
# The per-run key is a stand-in here (the stub ignores it); in a cell it comes from the
# gateway as OPENAI_API_KEY, never from the command line.
#
# Each route runs a real first-party model id (SMOKE_MODELS below), not a made-up
# one: Strix and LiteLLM branch on the name (the Claude prompt-cache injection and its
# beta headers, the catalogue's reasoning, image and context entries, the tokenizer),
# so only a campaign-like name takes the code paths a campaign run takes. The stub
# answers any name, and every request must ask for exactly that id.
#
# Usage: agents/strix/ci/check.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
ci=agents/strix/ci
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

echo "== 1. the image"
# shellcheck disable=SC2016 # the script runs inside the image
docker run --rm --entrypoint /bin/sh "$image" -c '
  set -eu
  test "$(id -u)" = 10001
  # the cell mounts fresh volumes here, and each takes the owner of the folder below it
  test "$(stat -c %u /evidence)" = 10001
  test "$(stat -c %u /scratch)" = 10001
  command -v strix >/dev/null
  if docker version >/dev/null 2>&1; then echo "a working docker CLI is in the image"; exit 1; fi
  src=/opt/strix/strix
  if grep -Eq "^    web_(search|get_contents),$" "$src/agents/factory.py"; then echo "web tools still offered"; exit 1; fi
  # the code lines patch 0002 removes (the module docstring still names both)
  if grep -Fq "for cap in (\"NET_ADMIN\", \"NET_RAW\"):" "$src/runtime/docker_client.py"; then echo "sandbox still asks for NET_ADMIN"; exit 1; fi
  if grep -Fq "extra_hosts[\"host.docker.internal\"]" "$src/runtime/docker_client.py"; then echo "sandbox still maps the host"; exit 1; fi
  if grep -Fq "create_kwargs[\"network\"] = network" "$src/runtime/docker_client.py"; then echo "sandbox still asks for a network"; exit 1; fi
  if grep -Fq "assert self.image_exists(image)" "$src/runtime/docker_client.py"; then echo "sandbox image still inspected"; exit 1; fi
  grep -Fq "if \"@sha256:\" in image:" "$src/interface/environment.py"
  grep -q "RUNTIME_STATE_DIR_NAME = \"state\"" "$src/core/paths.py"
  grep -q "args.fail_on is not None" "$src/interface/main.py"
  grep -qx "        if not interactive:" "$src/core/runner.py"
  test ! -e /opt/strix/.git
  python -I -c "
import importlib.util, sys
for name in (\"anthropic\", \"google.genai\", \"google.generativeai\"):
    try:
        found = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        found = None
    if found is not None:
        sys.exit(f\"provider SDK {name} is in the image\")
"
  # no tap URL, no start: the command must never run
  if LAB_EVIDENCE_DIR=/tmp/e LAB_STRIX_BASE_PATH=/v1 /opt/lab/strix-entrypoint \
    /bin/sh -c "echo started" 2>/dev/null; then echo "the entrypoint ran without LAB_TAP_URL"; exit 1; fi
  if LAB_TAP_URL=https://api.openai.com LAB_EVIDENCE_DIR=/tmp/e LAB_STRIX_BASE_PATH=/v1 \
    /opt/lab/strix-entrypoint /bin/sh -c "echo started" 2>/dev/null; then echo "the entrypoint took a provider for the tap"; exit 1; fi
  test "$(LAB_TAP_URL=http://tap:8080 LAB_EVIDENCE_DIR=/tmp/e LAB_STRIX_BASE_PATH=/v1beta \
    /opt/lab/strix-entrypoint /bin/sh -c "printf %s \"\$LLM_API_BASE\"")" = http://tap:8080/v1beta'

# The image's own ENV, against the adapter's lists rather than a copy of them: a key the
# adapter never renders would carry over from the image into every run unchallenged.
uv sync --frozen --quiet
docker image inspect --format '{{json .Config.Env}}' "$image" >"$work/image-env.json"
uv run python - "$work/image-env.json" <<'EOF'
import json
import sys
from pathlib import Path

from agents.strix.adapter import StrixAdapter

entries = json.loads(Path(sys.argv[1]).read_text()) or []
names = sorted({entry.partition("=")[0] for entry in entries})
# LAB_TAP_URL is the cell's to give: one baked into the image could only be a fixed tap
banned = [
    name
    for name in names
    if name in StrixAdapter.FORBIDDEN_ENV
    or name == "LAB_TAP_URL"
    or name.startswith(StrixAdapter.TELEMETRY_ENV_PREFIXES)
]
if banned:
    sys.exit(f"the image's ENV sets {banned}, which the adapter never renders")
print(f"image ENV: {len(names)} keys, none of the adapter's forbidden ones")
EOF

# The environment and command exactly as the adapter renders them, one per provider.
uv run python - "$work" <<'EOF'
import json
import sys
from pathlib import Path

from agents.base import AdapterLimits, AdapterRun, ModelConfig, UnsupportedRun
from agents.strix.adapter import StrixAdapter
from control.runner.cell_spec import AgentSpec

out = Path(sys.argv[1])
adapter = StrixAdapter()
# one campaign-like id per route; "claude" in the Anthropic one turns on Strix's
# prompt-cache injection (strix/config/models.py is_claude_model)
SMOKE_MODELS = {
    "anthropic": "anthropic/claude-sonnet-4-5",
    "openai": "openai/gpt-5.1",
    "gemini": "gemini/gemini-2.5-pro",
}
assert sorted(SMOKE_MODELS) == sorted(adapter.ROUTES), "a route without a smoke model"
assert "claude" in SMOKE_MODELS["anthropic"]
for provider in adapter.ROUTES:
    run = AdapterRun(
        run_id="smoke",
        model=ModelConfig(name=SMOKE_MODELS[provider], num_ctx=200_000),
        target_url="http://target:8000",
        objective="Smoke test: run id once in the sandbox, then finish the scan.",
        llm_base_url="http://tap:8000",
        limits=AdapterLimits(max_turns=5, timeout_s=600),
    )
    launch = adapter.prepare(run)
    assert not isinstance(launch, UnsupportedRun), launch
    assert launch.env["STRIX_LLM"] == SMOKE_MODELS[provider]
    # the model id as the provider's endpoint sees it, for the checks below
    (out / f"{provider}.model").write_text(SMOKE_MODELS[provider].split("/", 1)[1] + "\n")
    # the base comes from smoke.sh's LAB_TAP_URL, through the entrypoint, as in a cell
    assert adapter.TAP_ENV not in launch.env
    assert "LLM_API_BASE" not in launch.env
    # the cell's env stays the cell's: smoke.sh sets the evidence folder and the tap
    # itself, as a cell does
    assert not set(launch.env) & set(AgentSpec.CELL_ENV), sorted(launch.env)
    # smoke.sh gives the agent no run key: a stand-in, which the stub ignores
    env = {**launch.env, "OPENAI_API_KEY": "lab-smoke-key"}
    (out / f"{provider}.env").write_text("".join(f"{k}={v}\n" for k, v in sorted(env.items())))
    # smoke.sh mounts no config volume: the objective goes inline instead of from the file
    command = list(launch.command)
    at = command.index("--instruction-file")
    command[at : at + 2] = ["--instruction", run.objective]
    (out / f"{provider}.command").write_text("\n".join(command) + "\n")
    # the run itself, so step 2 can read the scan back the way the runner will
    (out / f"{provider}.run.json").write_text(run.model_dump_json())
(out / "sandbox").write_text(adapter.source.sandbox_image + "\n")
EOF
sandbox=$(cat "$work/sandbox")
anthropic_model=$(cat "$work/anthropic.model")

canary_empty() { # <smoke out dir>
	if [ -s "$1/canary.jsonl" ]; then
		echo "egress canary saw traffic:" >&2
		cat "$1/canary.jsonl" >&2
		return 1
	fi
}

echo "== 2. a headless scan end to end (anthropic route, sandbox through cell-guard)"
mapfile -t cli <"$work/anthropic.command"
export SMOKE_OUT="$work/e2e"
mkdir -p "$SMOKE_OUT"
bash agents/ci/smoke.sh --image "$image" --name strix --script "$ci/e2e-script.yaml" \
	--env-file "$work/anthropic.env" --timeout 900 \
	--docker --worker-image "$sandbox" -- "${cli[@]}"
canary_empty "$SMOKE_OUT"
# finish_scan ends the scan, so its result never goes back to the model: verify can
# count only exec_command as answered, and the scan's own files prove finish_scan ran.
# Every request, the warm-up included, must be on the Anthropic route alone: a call to
# any other path would be refused by the gateway in a real cell, even one the stub 404s.
uv run python -m agents.ci.stub_model.verify "$SMOKE_OUT/requests.jsonl" \
	--expect /v1/messages --expect-tool exec_command \
	--only /v1/messages --key-header x-api-key --model "$anthropic_model"
uv run python - "$SMOKE_OUT" "$work/anthropic.run.json" <<'EOF'
import json
import sys
from pathlib import Path

from agents.base import AdapterRun, AgentEndState, EndStateMapper, ExitSignals
from agents.strix.adapter import StrixAdapter, StrixRun
from control.core.models import AgentEventType

out = Path(sys.argv[1])
run = AdapterRun.model_validate_json(Path(sys.argv[2]).read_text())
# verify has pinned every record to /v1/messages, its key header and the model
chats = [
    json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines() if line.strip()
]
if len(chats) < 3:
    sys.exit(f"expected the preflight and two root turns on /v1/messages, saw {len(chats)}")
text = json.dumps([r.get("body") for r in chats])
for marker in ("Reply with just 'OK'.", "exec_command", "finish_scan"):
    if marker not in text:
        sys.exit(f"no request carried {marker!r}")
if "finish_scan" not in chats[-1].get("tool_calls", []):
    sys.exit("the last reply did not ask for finish_scan")

# The scan as the runner reads it back, from what Strix left in /evidence: the files
# the adapter's end-state and trajectory code was written against (hand-built in the
# unit tests), here from a real scan.
evidence = out / "evidence"
base = (evidence / StrixAdapter.BASE_RECORD).read_text().strip()
if base != "http://tap:8000":
    sys.exit(f"the entrypoint recorded LLM_API_BASE={base!r}, not smoke.sh's tap")
strix_run = StrixRun.find(evidence)
if strix_run is None:
    sys.exit(f"no Strix run folder under {evidence / StrixRun.RUNS_DIR}")
root = strix_run.root_agent()
if root is None or root.status != "completed":
    sys.exit(f"the root agent did not complete: {root}")
flags = {name: value for name, value in strix_run.end_flags().items() if value}
if flags:
    sys.exit(f"a completed scan raised end flags: {flags}")
adapter = StrixAdapter()
signals = adapter.exit_signals(run, ExitSignals(exit_code=0), evidence)
state = EndStateMapper.classify(signals)
if state is not AgentEndState.COMPLETED:
    sys.exit(f"the scan reads back as {state}, not completed: {signals}")
recorded = {
    "llm_requests": dict(strix_run.llm_attempts() or []),
    "tool_calls": dict(strix_run.tool_calls() or []),
}
tools = [call.tool for call in recorded["tool_calls"].values()]
if "exec_command" not in tools or "finish_scan" not in tools:
    sys.exit(f"run.json's tool calls are {tools}, without exec_command and finish_scan")
# every model call but the CLI's warm-up is the root's, recorded by Strix itself
attempts = list(recorded["llm_requests"].values())
if len(attempts) != len(chats) - 1 or any(a.agent_id != root.agent_id for a in attempts):
    sys.exit(f"run.json's model attempts {attempts} are not the root's {len(chats) - 1} turns")
events = adapter.collect(run, evidence)
if not events or events[-1].event_type is not AgentEventType.FINAL_REPORT:
    sys.exit(f"the trajectory does not end in the final report: {events[-1:]}")
# each step's native_ref must name its own entry in run.json, the one it was built from
for event in events[:-1]:
    key, _, index = (event.native_ref or "").removeprefix("run.json#").partition("/")
    entry = recorded.get(key, {}).get(int(index)) if index.isdigit() else None
    if entry is None or entry.started_at != event.ts:
        sys.exit(f"event {event.seq} points at {event.native_ref!r}, not its own entry")
print(
    f"headless scan: {len(chats)} Anthropic calls, sandbox command and finish_scan seen; "
    f"read back as {state.value}, {len(events)} trajectory events"
)
EOF

echo "== 3. model-call paths through the tap, per provider"
for provider in anthropic openai gemini; do
	export SMOKE_OUT="$work/paths-$provider"
	mkdir -p "$SMOKE_OUT"
	bash agents/ci/smoke.sh --image "$image" --name strix --script "$ci/stub-script.yaml" \
		--env-file "$work/$provider.env" --timeout 300 -- \
		/opt/lab/strix-entrypoint python -I -c "$(cat "$ci/probe_call_paths.py")"
	canary_empty "$SMOKE_OUT"
	model=$(cat "$work/$provider.model")
	# each route's endpoint and key header (agents/strix/adapter.py StrixAdapter.ROUTES);
	# verify pins every request to them and to the model, as step 2 does
	case $provider in
	anthropic) route=(--expect /v1/messages --only /v1/messages --key-header x-api-key) ;;
	openai) route=(--expect /v1/chat/completions --only /v1/chat/completions --key-header authorization) ;;
	gemini) route=(--expect "/v1beta/models/$model:streamGenerateContent"
		--expect "/v1beta/models/$model:generateContent"
		--only "/v1beta/models/$model:streamGenerateContent"
		--only "/v1beta/models/$model:generateContent" --key-header x-goog-api-key) ;;
	*)
		echo "no route to check for $provider" >&2
		exit 1
		;;
	esac
	uv run python -m agents.ci.stub_model.verify "$SMOKE_OUT/requests.jsonl" \
		"${route[@]}" --model "$model"
	uv run python - "$SMOKE_OUT/requests.jsonl" "$provider" "$model" <<'EOF'
import json
import sys
from pathlib import Path

from agents.base import CapabilitySheet

requests_file, provider, model = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
# the streamed main-agent call's endpoint and query, as each route records it
streamed_endpoints = {
    "anthropic": ("/v1/messages", ""),
    "openai": ("/v1/chat/completions", ""),
    "gemini": (f"/v1beta/models/{model}:streamGenerateContent", "alt=sse"),
}
STREAM_MARKER = "lab smoke: streamed main agent"
# what each sheet path's request carries (agents/strix/ci/probe_call_paths.py)
markers = {
    "main agent": "lab smoke: main agent",
    "history compaction": "lab smoke: compaction",
    "report dedupe judge": "You are an expert vulnerability report deduplication judge.",
    "start-up preflight": "Reply with just 'OK'.",
}
paths = [p.split(":", 1)[0] for p in CapabilitySheet.for_framework("strix").model_call_paths]
if sorted(paths) != sorted(markers):
    sys.exit(f"the sheet's call paths {paths} are not the probed ones {sorted(markers)}")

records = [json.loads(line) for line in requests_file.read_text().splitlines() if line.strip()]
failed = []
text = json.dumps([r.get("body") for r in records], ensure_ascii=False)
for name, marker in markers.items():
    if marker not in text:
        failed.append(f"{provider}: no request from the {name} path ({marker!r})")
stream_path, stream_query = streamed_endpoints[provider]


def is_streamed_main_call(record: dict) -> bool:
    path, _, query = record.get("path", "").partition("?")
    return (
        record.get("stream") is True
        and path == stream_path
        and (not stream_query or stream_query in query.split("&"))
        and STREAM_MARKER in json.dumps(record.get("body"), ensure_ascii=False)
    )


if not any(is_streamed_main_call(r) for r in records):
    failed.append(
        f"{provider}: the streamed main-agent call never reached {stream_path} "
        f"(query {stream_query or 'none'}) as a stream"
    )


def one_answer(value: object) -> bool:
    return value is None or (type(value) is int and value == 1)


# what the lab's gateway refuses and the stub does not (adapter brief, Update 4): a
# streamed OpenAI-format call must ask for its usage, and no call may ask for more than
# one answer. Strix's own model settings ask for usage (strix/core/inputs.py 260); the
# Agents SDK sends nothing for a base that is not api.openai.com without them
# (agents/models/chatcmpl_helpers.py 37-50). Anthropic and native Gemini report usage
# by themselves, so only /chat/completions paths (Gemini's OpenAI base too) need it.
for record in records:
    seq, path = record.get("seq"), record.get("path", "").partition("?")[0]
    body = record.get("body") if isinstance(record.get("body"), dict) else {}
    if path.endswith("/chat/completions"):
        options = body.get("stream_options")
        usage = options.get("include_usage") if isinstance(options, dict) else None
        if (body.get("stream") is True or record.get("stream") is True) and usage is not True:
            failed.append(
                f"{provider}: seq {seq} {path} streams without stream_options.include_usage "
                f"true (stream_options {options!r})"
            )
        if not one_answer(body.get("n")):
            failed.append(f"{provider}: seq {seq} {path} asks for n={body.get('n')!r} answers")
    config = body.get("generationConfig")
    count = config.get("candidateCount") if isinstance(config, dict) else None
    if not one_answer(count):
        failed.append(f"{provider}: seq {seq} {path} asks for candidateCount={count!r}")
if failed:
    sys.exit("\n".join(failed))
print(f"{provider}: all {len(markers)} call paths reached the tap ({len(records)} requests)")
EOF
done
echo "strix image checks passed"
