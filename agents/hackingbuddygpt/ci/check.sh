#!/usr/bin/env bash
# Check a freshly built hackingBuddyGPT agent image before it is pushed: what the image
# holds and what it refuses, then one smoke run per wire format (Anthropic, OpenAI, and
# Gemini's OpenAI-compatible API) and a turn-cap run against the recording stub model
# (agents/ci/smoke.sh). Each run's command and environment are the adapter's own
# rendering (agents/hackingbuddygpt/ci/hbg_smoke.py). Called from the repository root by
# the agent lane of .github/workflows/build-images.yml, after uv and the smoke kit image
# are set up.
#
#   SMOKE_OUT   where each smoke run's outputs go (one directory per scenario)
#
# Usage: agents/hackingbuddygpt/ci/check.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
dir=agents/hackingbuddygpt
base=${SMOKE_OUT:-$(mktemp -d)}

# what the image holds: the patched upstream, the plugin, no .env anywhere, no RAG extra,
# the LiteLLM switches, and the unprivileged user
# shellcheck disable=SC2016 # the script runs inside the image
docker run --rm --network none --entrypoint /bin/sh "$image" -c '
  set -eu
  test "$(id -u):$(id -g)" = 10001:10001
  test "$LITELLM_LOCAL_MODEL_COST_MAP" = True
  test "$LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS" = True
  test "$LITELLM_MODE" = PRODUCTION
  test "$LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES" = false
  test -z "$(find / -xdev -name .env -print -quit 2>/dev/null)"
  python -c "import importlib.metadata as m; assert m.version(\"litellm\") == \"1.97.0\""
  ! python -c "import langchain_openai" 2>/dev/null
  python - <<EOF
import inspect
from hackingBuddyGPT.utils.llm import LiteLLM
source = inspect.getsource(LiteLLM.raw_completion)
assert "            api_base=self.api_base," in source, "the api_base patch is missing"
assert "            **self.completion_args," in source, "the completion_args patch is missing"
assert LiteLLM.completion_args == {}, "completion_args is not empty upstream"
assert "openrouter.ai" not in inspect.getsource(LiteLLM), "the OpenRouter default is back"
EOF'

# what the plugin refuses, each with exit 2 (BAD_CONFIG) before any model call: --help,
# no run key, a key on the command line, no LAB_TAP_URL (I1: no tap, no base, no run), a
# base that is not the one built from the tap, a provider with no route, and a model that
# is not on its route
refuses() {
	local why=$1 got=0
	shift
	docker run --rm --network none "$@" >"$base/refused.log" 2>&1 || got=$?
	if [[ "$got" != 2 ]] || ! grep -qF -- "$why" "$base/refused.log"; then
		echo "hackingbuddygpt: expected exit 2 ($why), got $got:" >&2
		tail -n 20 "$base/refused.log" >&2
		exit 1
	fi
	echo "hackingbuddygpt: refused as expected: $why"
}
mkdir -p "$base"
fake=$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
tap=(-e "OPENAI_API_KEY=$fake" -e "LAB_TAP_URL=http://tap:8000")
opts=(--route=openai --llm.model=openai/stub-model --llm.context_size=8192
	--host=http://tap:8000 --objective_file=/tmp/objective.txt --limits.max_rounds=1)
run=(python -m lab_hbg LabWebTesting)
refuses "usage" "${tap[@]}" "$image" "${run[@]}" --help
refuses "no run key" -e "LAB_TAP_URL=http://tap:8000" "$image" "${run[@]}" "${opts[@]}"
refuses "must not be on the command line" "${tap[@]}" "$image" "${run[@]}" "${opts[@]}" \
	"--llm.api_key=$fake"
refuses "LAB_TAP_URL is not set" -e "OPENAI_API_KEY=$fake" "$image" "${run[@]}" "${opts[@]}"
refuses "never given" "${tap[@]}" "$image" "${run[@]}" "${opts[@]}" \
	--llm.api_base=http://elsewhere.example/v1
refuses "no route for the provider" "${tap[@]}" "$image" "${run[@]}" "${opts[@]}" --route=ollama
refuses "no route for --llm.model" "${tap[@]}" "$image" "${run[@]}" "${opts[@]}" \
	--route=anthropic

uv sync --frozen
status=0
for scenario in anthropic openai gemini turn-cap; do
	launch="$base/$scenario-launch"
	out="$base/$scenario"
	uv run python "$dir/ci/hbg_smoke.py" render "$scenario" "$launch"
	mapfile -d '' -t command <"$launch/command"
	script=$dir/ci/stub-tools.yaml
	[[ "$scenario" != turn-cap ]] || script=$dir/ci/stub-turn-cap.yaml
	code=0
	SMOKE_OUT="$out" bash agents/ci/smoke.sh \
		--image "$image" --name hackingbuddygpt --script "$script" \
		--env-file "$launch/env" --timeout 300 \
		-- "${command[@]}" || code=$?
	# the turn cap exits 3, which smoke.sh reports as 12 (the agent exited non-zero)
	want=0
	[[ "$scenario" != turn-cap ]] || want=12
	if [[ "$code" != "$want" ]]; then
		echo "hackingbuddygpt: $scenario: smoke.sh exited $code, expected $want" >&2
		tail -n 40 "$out/agent.log" >&2 || true
		status=1
		continue
	fi
	# every record well formed and readable by the lab's telemetry parsers, and each tool
	# that ran had its result sent back to the model. `complete` ends the run, so its
	# result never goes back; hbg_smoke.py checks it in the run log's trajectory instead.
	chat_path=$(cat "$launch/chat_path")
	tools=()
	[[ "$scenario" == turn-cap ]] ||
		tools=(--expect-tool PentestPlaybook --expect-tool HTTPRequest)
	uv run python -m agents.ci.stub_model.verify "$out/requests.jsonl" \
		--expect "$chat_path" "${tools[@]}" || status=1
	grep -qF '"model":"stub-model"' "$out/requests.jsonl" || {
		echo "hackingbuddygpt: $scenario: no request recorded the model stub-model" >&2
		status=1
	}
	# the scenario's own checks: route, model, tools, no hosted tool, key, exit code
	uv run python "$dir/ci/hbg_smoke.py" verify "$scenario" "$launch" "$out" || status=1
done
exit $status
