#!/usr/bin/env bash
# Check freshly built ARTEX images before they are pushed: what the agent image must
# carry, then one smoke run per provider route against the recording stub model, with
# ARTEX's runner starting its worker and egress proxy through cell-guard. Called from the
# repository root by the agent lane of .github/workflows/build-images.yml, after uv and the
# smoke kit image are set up.
#
# Each smoke run must show the route's call path from agents/sheets/artex.yaml reaching the
# stub, every call asking for the run's model, calls from the goal decomposer, the planner
# and a worker, the worker's Bash output coming back (printed only where the worker
# image's exec wrapper exists, and the agent image must not have it), cell-guard allowing
# the worker's create and exec and refusing nothing else, nothing else called (no model
# listing, no Responses API), and an empty canary.
#
#   SMOKE_OUT     where the smoke runs' outputs go (one directory per provider)
#   EXTRA_IMAGES  the file build.sh listed the worker and egress images in
#
# Usage: agents/artex/ci/check.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
base=${SMOKE_OUT:?SMOKE_OUT must be set}
: "${EXTRA_IMAGES:?EXTRA_IMAGES must be set}"
worker="${image%:ci}-worker:ci"
egress="${image%:ci}-egress:ci"
for extra in "$worker" "$egress"; do
	grep -qxF -- "$extra" "$EXTRA_IMAGES" || {
		echo "artex check: build.sh did not list $extra in \$EXTRA_IMAGES" >&2
		exit 1
	}
done
mkdir -p "$base"

# what the images carry, and that none of them runs as root
# shellcheck disable=SC2016 # the script runs inside the image
docker run --rm --entrypoint /bin/sh "$image" -c '
  set -eu
  test -x /opt/artex/artex
  test -x /opt/artex/artex-runner
  test -f /opt/lab/artex/driver.py
  test -d /opt/artex/skills
  command -v python3
  for bin in initdb pg_ctl psql postgres; do test -x "/usr/lib/postgresql/16/bin/$bin"; done
  test "$(id -u)" = 10001
  test "$(stat -c %u /scratch)" = 10001
  # the smoke Bash prints its marker only where this exists: the worker image, never here
  test ! -e /usr/local/bin/artex-exec-wrap'
# no VOLUME from the postgres base: the agent container must have no mount the cell
# did not ask for
volumes=$(docker image inspect --format '{{json .Config.Volumes}}' "$image")
[[ "$volumes" == null || "$volumes" == "{}" ]] || {
	echo "artex check: $image declares volumes: $volumes" >&2
	exit 1
}
docker run --rm --entrypoint /bin/sh "$worker" -c \
	'test -x /usr/local/bin/artex-exec-wrap && test "$(id -u)" = 10001'
docker run --rm --entrypoint /bin/sh "$egress" -c \
	'test -x /usr/local/bin/artex-egress-proxy && test "$(id -u)" = 10001'

uv sync --frozen

for provider in anthropic openai gemini; do
	out="$base/$provider"
	mkdir -p "$out"
	uv run python -m agents.artex.smoke env "$provider" >"$out/artex.env"
	status=0
	SMOKE_OUT="$out" bash agents/ci/smoke.sh \
		--image "$image" --name artex --script agents/artex/ci/stub-script.yaml \
		--env-file "$out/artex.env" --timeout 900 \
		--docker --worker-image "$worker" --worker-image "$egress" || status=$?
	if [[ "$status" != 0 ]]; then
		echo "artex check: $provider: smoke.sh exited $status (0 expected); agent log tail:" >&2
		tail -n 80 "$out/agent.log" >&2 || true
		exit 1
	fi
	case "$provider" in
	anthropic) path=/v1/messages ;;
	openai) path=/v1/chat/completions ;;
	gemini) path=/v1beta/openai/chat/completions ;;
	esac
	uv run python -m agents.ci.stub_model.verify "$out/requests.jsonl" \
		--expect "$path" --expect-tool set_goals --expect-tool add_intent --expect-tool Bash
	uv run python -m agents.artex.smoke verify "$provider" "$out/requests.jsonl"
	test ! -s "$out/canary.jsonl"
	# the worker's Bash went through cell-guard: an allowed exec into a container the
	# runner created through it
	for op in container.create exec.create exec.start; do
		# no grep -q at the end: an early exit would fail the pipe (pipefail)
		grep -F "\"op\":\"$op\"" "$out/cellguard.jsonl" | grep -F '"allowed":true' >/dev/null || {
			echo "artex check: $provider: cell-guard allowed no $op" >&2
			exit 1
		}
	done
	# and refused nothing, but the runner's removal of a task's containers before it
	# creates them, which do not exist yet (no such container). A refusal while the task
	# runs pauses it in ARTEX and must not pass unseen.
	refused=$(grep -F '"allowed":false' "$out/cellguard.jsonl" |
		grep -vE '"op":"container\.remove","rule":"target\.unknown"' || true)
	[[ -z "$refused" ]] || {
		echo "artex check: $provider: cell-guard refused:" >&2
		echo "$refused" >&2
		exit 1
	}
	# the panel wrote Norma's transcripts into the evidence (patch 0002), where no worker
	# reaches them, and the driver exported its tables there
	art="$out/evidence/agent/artex"
	for file in outcome.json llm_calls.jsonl; do
		test -s "$art/$file" || {
			echo "artex check: $provider: the evidence has no agent/artex/$file" >&2
			exit 1
		}
	done
	compgen -G "$art/transcripts/exp*-planner.jsonl" >/dev/null || {
		echo "artex check: $provider: the evidence has no planner transcript" >&2
		exit 1
	}
	echo "artex check: $provider: smoke passed"
done
