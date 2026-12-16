#!/usr/bin/env bash
# Check a freshly built RedAmon driver image before it is pushed: what the image holds,
# then one smoke run per provider (Anthropic, OpenAI, Gemini) against the recording
# stub model, with the driver starting RedAmon's five services through cell-guard
# (agents/ci/smoke.sh --docker). Each run's plan is the adapter's own rendering
# (agents/redamon/smoke.py); the run key is a dummy in the env file, never argv.
# Called from the repository root by .github/workflows/build-images.yml after
# ci/build.sh, with uv set up.
#
#   REDAMON_SMOKE_PROVIDERS   providers to run (default: "anthropic openai gemini")
#
# Usage: agents/redamon/ci/check.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
dir=agents/redamon
name=${image%:ci}
# an image pinned by digest in source.yaml, or no check
pin() {
	local ref
	ref=$(sed -n "s/^$1: *\([^ ]*@sha256:[0-9a-f]\{64\}\) *\$/\1/p" "$dir/source.yaml")
	[ -n "$ref" ] || {
		echo "$dir/source.yaml: no digest-pinned $1" >&2
		exit 1
	}
	echo "$ref"
}
postgres=$(pin postgres_image)
agent_base=$(pin agent_base)
webapp_base=$(pin webapp_base)
for part in agent webapp neo4j kali-standin-smoke-only; do
	grep -qxF "$name-$part:ci" "${EXTRA_IMAGES:?the lane lists the extra images here}" || {
		echo "build.sh built no $name-$part:ci" >&2
		exit 2
	}
done
images=$(mktemp)
cat >"$images" <<IMAGES
postgres=$postgres
neo4j=$name-neo4j:ci
kali=$name-kali-standin-smoke-only:ci
agent=$name-agent:ci
webapp=$name-webapp:ci
IMAGES

# what the driver image holds: the driver, the unprivileged user, and none of RedAmon
# shellcheck disable=SC2016 # the script runs inside the image
docker run --rm --network none --entrypoint /bin/sh "$image" -c '
  set -eu
  test "$(id -u):$(id -g)" = 10001:10001
  python -c "import agents.redamon.driver, websockets.sync.client"
  test ! -e /opt/lab/agents/redamon/adapter.py
  test -z "$(find / -xdev -name .env -print -quit 2>/dev/null)"'

# the agent and webapp images start with their pinned bases' layers, so build.sh's
# named contexts took the digests and not upstream's floating tags
for pair in "agent $agent_base" "webapp $webapp_base"; do
	read -r part ref <<<"$pair"
	docker pull -q "$ref" >/dev/null
	want=$(docker image inspect --format '{{join .RootFS.Layers " "}}' "$ref")
	have=$(docker image inspect --format '{{join .RootFS.Layers " "}}' "$name-$part:ci")
	[[ -n "$want" && "$have" == "$want"* ]] || {
		echo "$name-$part:ci is not built on $ref (source.yaml)" >&2
		exit 1
	}
	echo "$name-$part:ci is built on $ref"
done

# what the agent image holds: the patches, and the pinned SDKs
agent_image=$name-agent:ci
docker run --rm --network none --entrypoint /bin/sh "$agent_image" -c '
  set -eu
  grep -q "class LabTaggedChatAnthropic" orchestrator_helpers/llm_setup.py
  grep -q "class SettingsUnavailable" project_settings.py
  python -c "import importlib.metadata as m; assert m.version(\"google-genai\") == \"3.6.1\"; assert m.version(\"anthropic\") == \"2.10.0\"; assert m.version(\"langchain-openai\") == \"1.8.3\""'

# neo4j listens on its own host name, never 0.0.0.0 (images/neo4j.Dockerfile)
docker run --rm --network none --entrypoint /bin/sh "$name-neo4j:ci" -c '
  set -eu
  grep -q "NEO4J_server_default__listen__address" /startup/lab-entrypoint.sh
  test -f /var/lib/neo4j/plugins/apoc-*-core.jar'

worker_args=()
while IFS='=' read -r _role ref; do
	[ -n "$ref" ] && worker_args+=(--worker-image "$ref")
done <"$images"

# One session takes minutes (five services up, one iteration); three of them must fit
# the lane's 90-minute job beside the image builds.
smoke_timeout=900
uv sync --frozen
status=0
for provider in ${REDAMON_SMOKE_PROVIDERS:-anthropic openai gemini}; do
	out=$(mktemp -d)
	uv run python -m agents.redamon.smoke render --provider "$provider" \
		--images "$images" --out "$out/env"
	set +e
	SMOKE_OUT="$out/smoke" bash agents/ci/smoke.sh \
		--image "$image" --name redamon \
		--script "$dir/ci/stub-complete.yaml" \
		--env-file "$out/env" --timeout "$smoke_timeout" \
		--docker "${worker_args[@]}" \
		-- python -m agents.redamon.driver --plan-env LAB_REDAMON_PLAN
	code=$?
	set -e
	uv run python -m agents.redamon.smoke verify --provider "$provider" \
		--smoke-out "$out/smoke" --exit "$code" || status=1
	# the lane's own reader: every record well formed, and the provider's chat path
	# (and, for Anthropic and OpenAI, every reply through the lab's parsers)
	read -r -a expect <<<"$(uv run python -m agents.redamon.smoke expect --provider "$provider")"
	uv run python -m agents.ci.stub_model.verify "$out/smoke/requests.jsonl" \
		"${expect[@]}" || status=1
	# kept for the lane's artifact upload
	mkdir -p "${SMOKE_OUT:-$out}/$provider" && cp -r "$out/smoke/." "${SMOKE_OUT:-$out}/$provider/"
done
exit $status
