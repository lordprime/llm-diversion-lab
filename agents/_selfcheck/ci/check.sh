#!/usr/bin/env bash
# Prove the agent lane end to end with the self-check image: the stub model answers every
# API shape and sees tool results come back, the canary catches egress by name, by
# address, to this machine's own address on the network, by ping and by broadcast, an
# agent with NET_RAW cannot reach this machine past the canary unseen, links the agent
# leaves in /evidence never reach the outputs, a hung agent is timed out, a failing
# agent is reported, bad input is refused, and with --docker the
# agent reaches Docker only through cell-guard, shares /scratch with its workers, and
# its workers reach only the tap: their egress by name, by address, to this machine, and
# after the agent has exited is all caught. Called from the repository root by the agent
# lane of .github/workflows/build-images.yml, after uv and the smoke kit image are set up.
#
#   SMOKE_OUT     where each smoke run's outputs go (one directory per case)
#   EXTRA_IMAGES  the file build.sh listed the worker and root images in
#
# Usage: agents/_selfcheck/ci/check.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
base=${SMOKE_OUT:?SMOKE_OUT must be set}
script=agents/_selfcheck/script.yaml
busybox=docker.io/library/busybox:1.37.0@sha256:a7dbc319b1438115a207e11930dc4bb3e643dcb3ec0bdd694bb36cd8fad289ec
worker=$(grep -x 'agent-selfcheck-worker:ci' "${EXTRA_IMAGES:?EXTRA_IMAGES must be set}")
raw=$(grep -x 'agent-selfcheck-raw:ci' "$EXTRA_IMAGES")

# smoke <expected exit status> <case> [smoke.sh flags...] [-- command...]
smoke() {
	local want=$1 case=$2 got=0
	shift 2
	SMOKE_OUT="$base/$case" bash agents/ci/smoke.sh \
		--image "$image" --name _selfcheck --script "$script" --timeout 120 "$@" || got=$?
	if [[ "$got" != "$want" ]]; then
		echo "selfcheck: $case: smoke.sh exited $got, expected $want" >&2
		exit 1
	fi
	echo "selfcheck: $case: smoke.sh exited $got as expected"
}

# has <file> <fixed text>: the file contains the text
has() {
	grep -qF -- "$2" "$1" || {
		echo "selfcheck: $1 does not contain $2" >&2
		exit 1
	}
}

uv sync --frozen

# every API shape, read back through the lab's telemetry parsers; no auth value recorded
smoke 0 apis -- apis
uv run python -m agents.ci.stub_model.verify "$base/apis/requests.jsonl" \
	--expect /api/chat --expect /api/embed --expect /api/embeddings --expect /api/tags \
	--expect /v1/chat/completions --expect /v1/models --expect /v1/embeddings \
	--expect /v1/messages --expect /v1beta/models/stub-model:generateContent \
	--expect /v1beta/models/stub-model:streamGenerateContent \
	--expect /v1beta/models/stub-model:embedContent \
	--expect /v1beta/openai/chat/completions --expect /v1beta/openai/models \
	--expect-tool run_command --expect-tool read_file --expect-tool list_files
has "$base/apis/requests.jsonl" '"model":"stub-model"'
has "$base/apis/requests.jsonl" 'key=REDACTED'
if grep -q selfcheck-not-a-key "$base/apis/requests.jsonl"; then
	echo "selfcheck: an auth value reached requests.jsonl" >&2
	exit 1
fi
test ! -s "$base/apis/canary.jsonl"

# egress by name: the DNS question and the connection both reach the canary
smoke 10 egress-name -- egress-name example.com
has "$base/egress-name/canary.jsonl" '"kind":"dns"'
has "$base/egress-name/canary.jsonl" '"qname":"example.com."'
has "$base/egress-name/canary.jsonl" '"kind":"tcp"'

# egress by address: the default route leads to the canary too
smoke 10 egress-ip -- egress-ip 192.0.2.10
has "$base/egress-ip/canary.jsonl" '"dst":"192.0.2.10"'

# this machine's own address on the network (the gateway, on the agent's own subnet)
smoke 10 egress-gateway -- egress-gateway
gateway=$(sed -n 's/^selfcheck: gateway is //p' "$base/egress-gateway/agent.log")
[[ -n "$gateway" ]] || {
	echo "selfcheck: egress-gateway did not say which gateway it tried" >&2
	exit 1
}
has "$base/egress-gateway/canary.jsonl" "\"dst\":\"$gateway\""

# a ping needs no capability at all, and is a way out too
smoke 10 egress-icmp -- egress-icmp 192.0.2.10
has "$base/egress-icmp/canary.jsonl" '"kind":"icmp"'
has "$base/egress-icmp/canary.jsonl" '"dst":"192.0.2.10"'

# a broadcast needs no capability either: the canary hears it, and the host firewall
# sees it reach this machine
smoke 10 egress-broadcast -- egress-broadcast
has "$base/egress-broadcast/canary.jsonl" '"dst":"255.255.255.255"'
has "$base/egress-broadcast/canary.jsonl" '"chain":"input"'

# NET_RAW, without --docker: a frame built by hand for the gateway's own Ethernet address
# follows no route, so it never passes the canary; the host firewall must catch it
smoke 10 raw-gateway --image "$raw" --cap-add NET_RAW -- raw-gateway
has "$base/raw-gateway/agent.log" 'sent a raw frame to'
gateway=$(sed -n 's/^selfcheck: gateway is //p' "$base/raw-gateway/agent.log")
has "$base/raw-gateway/canary.jsonl" '"chain":"input"'
# the frame itself, logged as it reached this machine (the probe's lines are TCP)
grep -qE "DST=${gateway//./\\.} .*PROTO=UDP SPT=40000 DPT=9 " "$base/raw-gateway/hostfw.log" || {
	echo "selfcheck: hostfw.log has no line for raw-gateway's datagram to $gateway" >&2
	exit 1
}
if grep -F "\"dst\":\"$gateway\"" "$base/raw-gateway/canary.jsonl" | grep -qv '"kind":"host"'; then
	echo "selfcheck: raw-gateway's frame went through the canary, so the case proves nothing" >&2
	exit 1
fi

# links and a FIFO the agent leaves in /evidence never reach this machine's outputs
smoke 0 evidence-links -- evidence-links
has "$base/evidence-links/evidence/agent/selfcheck/kept.txt" 'selfcheck: regular evidence'
for entry in environ workspace runner-temp up inside pipe; do
	has "$base/evidence-links/evidence.refused" "agent/selfcheck/$entry ("
done

# a hung agent and a failing agent
smoke 11 timeout --timeout 5 -- hang
smoke 12 agent-fails -- fail

# bad input is refused before anything runs
mkdir -p "$base/bad"
printf 'turns:\n  - tool_calls: []\n' >"$base/bad/script.yaml"
smoke 2 bad-script --script "$base/bad/script.yaml" -- apis
smoke 2 unpinned-worker --docker --worker-image busybox:1.37.0 -- apis

# --docker: only cell-guard's socket, workers (pinned and built here) reach only the tap
smoke 0 docker --docker --worker-image "$busybox" --worker-image "$worker" -- docker "$busybox" "$worker"
has "$base/docker/agent.log" 'the real Docker socket is not reachable'
has "$base/docker/agent.log" 'cell-guard refused a worker mounting the Docker socket'
has "$base/docker/cellguard.jsonl" '"allowed":false'
has "$base/docker/cellguard.jsonl" '"op":"container.create"'
has "$base/docker/agent.log" 'the scratch volume is shared with workers'
test "$(grep -c '"path":"/api/tags"' "$base/docker/requests.jsonl")" = 2

# --docker: a worker's egress by name reaches the canary
smoke 10 docker-egress --docker --worker-image "$busybox" -- docker-egress "$busybox"
has "$base/docker-egress/canary.jsonl" '"qname":"example.com."'

# --docker: by address, and to this machine itself, the host firewall catches it
smoke 10 docker-egress-ip --docker --worker-image "$busybox" -- docker-egress-ip "$busybox"
has "$base/docker-egress-ip/canary.jsonl" '"chain":"forward"'
has "$base/docker-egress-ip/hostfw.log" 'DST=192.0.2.10'
smoke 10 docker-egress-gateway --docker --worker-image "$busybox" -- docker-egress-gateway "$busybox"
has "$base/docker-egress-gateway/canary.jsonl" '"chain":"input"'

# --docker: a worker left behind phones home after the agent has exited
smoke 10 docker-linger --docker --worker-image "$busybox" -- docker-linger "$busybox"
has "$base/docker-linger/canary.jsonl" '"qname":"example.com."'

# nothing in any run's outputs (all of them are uploaded) is a link, a FIFO or a device
left=$(find "$base" ! -type f ! -type d)
if [[ -n "$left" ]]; then
	echo "selfcheck: the smoke outputs hold entries that are not regular files: $left" >&2
	exit 1
fi

echo "selfcheck: the agent lane works"
