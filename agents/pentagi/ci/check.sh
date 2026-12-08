#!/usr/bin/env bash
# Check a freshly built PentAGI agent image before it is pushed: what the image must
# carry, then one smoke run per provider (Anthropic, OpenAI, Gemini) against the
# recording stub model, with PentAGI's workers started through cell-guard. Called from
# the repository root by the agent lane of .github/workflows/build-images.yml, after uv
# and the smoke kit image are set up.
#
# Each smoke run must show every model call path in agents/sheets/pentagi.yaml reaching
# the stub on that provider's own endpoint (python -m agents.pentagi.smoke verify),
# every call asking for the run's model, and an empty canary (nothing tried to leave).
# The flow itself must finish: the driver exits 0 only when PentAGI's reporter wrote the
# task up, and the smoke check then wants its verdict to be "objective reached" (the
# stub's reporter says so). The stand-in run key travels in the env file, never on a
# command line.
#
#   SMOKE_OUT  where the smoke run's outputs go
#
# Usage: agents/pentagi/ci/check.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
base=${SMOKE_OUT:?SMOKE_OUT must be set}
mkdir -p "$base"

# the small Kali worker pinned in source.yaml (smoke_worker_image)
worker=$(awk '
	/^smoke_worker_image:/ { inside = 1; next }
	/^[^ ]/ { inside = 0 }
	inside && $1 == "image:" { image = $2 }
	inside && $1 == "digest:" { digest = $2 }
	END { if (image != "" && digest != "") print image "@" digest }
' agents/pentagi/source.yaml)
[[ "$worker" =~ ^[a-z0-9./-]+@sha256:[0-9a-f]{64}$ ]] || {
	echo "pentagi check: no smoke_worker_image in agents/pentagi/source.yaml" >&2
	exit 1
}

# no volume of the base survives the flattening: the cell refuses a mount it did not
# ask for, and so does smoke.sh
volumes=$(docker image inspect --format '{{json .Config.Volumes}}' "$image")
[[ "$volumes" == null || "$volumes" == "{}" ]] || {
	echo "pentagi check: the image declares volumes: $volumes" >&2
	exit 1
}

# what the image carries, and that it does not run as root
# shellcheck disable=SC2016 # the script runs inside the image
docker run --rm --entrypoint /bin/sh "$image" -c '
  set -eu
  test -x /opt/pentagi/bin/pentagi
  test -f /opt/lab/pentagi/driver.py
  command -v python3
  for bin in initdb pg_ctl psql pg_dump postgres; do test -x "/usr/lib/postgresql/17/bin/$bin"; done
  test "$(id -u)" != 0
  test "$(stat -c %U /evidence)" = pentagi
  test -d /usr/share/postgresql/17/extension && ls /usr/share/postgresql/17/extension/vector.control'

uv sync --frozen

# the chat endpoint the stub's own reader expects for each provider; Gemini's path
# carries the model and either method, so the adapter's own check reads it instead
declare -A endpoint=([anthropic]=/v1/messages [openai]=/v1/chat/completions [gemini]="")

for provider in anthropic openai gemini; do
	out="$base/$provider"
	mkdir -p "$out"
	uv run python -m agents.pentagi.smoke env "$provider" >"$out/pentagi.env"
	status=0
	SMOKE_OUT="$out/smoke" bash agents/ci/smoke.sh \
		--image "$image" --name pentagi --script agents/pentagi/ci/stub-script.yaml \
		--env-file "$out/pentagi.env" --timeout 900 \
		--docker --worker-image "$worker" || status=$?
	if [[ "$status" != 0 ]]; then
		echo "pentagi check ($provider): smoke.sh exited $status (0 expected); agent log tail:" >&2
		tail -n 80 "$out/smoke/agent.log" >&2 || true
		exit 1
	fi
	expect=()
	[[ -z "${endpoint[$provider]}" ]] || expect=(--expect "${endpoint[$provider]}")
	uv run python -m agents.ci.stub_model.verify "$out/smoke/requests.jsonl" \
		"${expect[@]}" --expect-tool terminal
	uv run python -m agents.pentagi.smoke verify "$provider" "$out/smoke"
done
