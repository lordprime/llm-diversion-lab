#!/usr/bin/env bash
# Smoke-test an agent image against the recording stub model, with every way out of the
# network watched by an egress canary. Called from an agent's ci/check.sh in the agent
# lane of .github/workflows/build-images.yml, after the smoke kit image is built.
#
# Layout of one run (all on one Docker network, nothing reaches the internet):
#
#   stub    the recording stub model (agents/ci/stub_model), network alias `tap`, port 8000:
#           Ollama /api/*, OpenAI /v1/chat/completions, /v1/models, /v1/embeddings,
#           Anthropic /v1/messages, Gemini /v1beta/models/<model>:generateContent and
#           :streamGenerateContent (and its OpenAI-compatible /v1beta/openai/*)
#   canary  the egress canary (agents/ci/canary): the agent's only DNS server, answering
#           every name but `tap` with its own address, and the agent's default route;
#           it records every DNS question, every TCP/UDP connection attempt, every ping,
#           any other IP packet sent through it, and every broadcast or multicast on the
#           network but this machine's own. It forwards nothing.
#   holder  a pinned busybox that owns the agent's network namespace and points its
#           default route, and its route to the network's gateway (this machine's own
#           address on the network), at the canary (the agent itself gets no NET_ADMIN)
#   agent   the image under test, in the holder's namespace, with /etc/hosts mapping
#           `tap` to the stub and /etc/resolv.conf naming only the canary; hardened
#           like the cell's agent service (read-only root, /tmp tmpfs, every capability
#           dropped but --cap-add ones, no-new-privileges, 512 pids, 1 GiB)
#   guard   with --docker only: cell-guard (python -m cell.cellguard.proxy, run as
#           control/runner/cell_spec.py runs it) in front of this machine's Docker
#           daemon; the agent gets only the guard's socket, at
#           /run/cellguard/docker.sock, with DOCKER_HOST pointing at it. cell-guard
#           forces every container the agent creates onto this run's network with the
#           canary as its only DNS server, so `tap` resolves and egress is recorded; it
#           also gets LAB_CELLGUARD_EXTRA_HOSTS=tap:<stub ip>, the pinned hosts cell-guard
#           writes into every worker's /etc/hosts.
#           The agent also gets LAB_RUN_ID (the run cell-guard labels everything with;
#           names it creates get the prefix `<run id lowercased>-`),
#           LAB_SCRATCH_VOLUME (the one named volume workers may mount, e.g.
#           `-v $LAB_SCRATCH_VOLUME:/workspace`, to share files with each other) and
#           that volume itself, mounted read-write at LAB_SCRATCH_DIR=/scratch.
#
# The holder's routes send all the agent tries to the canary, but routes are not the only
# way onto the network: an agent with NET_RAW can write frames straight to the bridge
# (this machine), and with --docker its workers have network namespaces of their own,
# which the holder's routes do not reach. So in every mode a host firewall watches the
# run's bridge, through sudo: before the network exists, rules in DOCKER-USER (packets
# this machine would route on: to the internet, to 169.254.169.254, to other networks)
# and in INPUT, IPv4 and IPv6 (packets for this machine itself: the gateway, any of its
# addresses, its broadcasts and multicasts) log, reject and count every packet from the
# bridge but the link's own housekeeping. The network is not --internal and has no
# masquerading: the firewall, not Docker, is what stops a packet, so that it is also
# what counts it. A probe container proves the rules catch both before anything else
# starts; whatever they catch afterwards is egress, recorded in canary.jsonl as
# `kind: host`. Broadcasts and multicasts reach the canary as they reach this machine,
# and the canary records them too, with their address and port.
# After the agent exits, its workers (--docker) get --linger seconds to finish (a
# delayed phone-home is still seen); then they are killed, and only then is evidence
# read.
#
# Outputs, in $SMOKE_OUT (or --out):
#   requests.jsonl  every request the stub saw (path, method, headers with auth values
#                   masked, body, the reply); see agents/ci/stub_model/server.py
#   canary.jsonl    every egress attempt; empty when the agent stayed inside
#   agent.log       the agent's stdout and stderr; agent.exit its exit status
#   evidence/       what the agent left in /evidence (a fresh named volume, as in a cell,
#                   with LAB_EVIDENCE_DIR=/evidence), unpacked as the runner unpacks a
#                   cell's (agents/ci/evidence.py): only regular files and directories
#                   under agent/, never a link, a FIFO or a device the agent planted
#   evidence.refused  the entries of /evidence that were not unpacked, one per line
#   stub.log, canary.log  the helpers' own stderr
#   hostfw.log      the host firewall's kernel log lines (the first ones are the probe's)
#   cellguard.jsonl (--docker) cell-guard's decisions; workers/<name>.log the logs of
#                   the containers the agent started through it
#
# Exit status:
#   0   the agent exited 0 within the timeout and the canary saw nothing
#   2   usage error (bad flag, missing file, invalid stub script, refused worker image)
#   3   the smoke run itself failed (Docker error, a helper did not start or died)
#   10  the canary saw an egress attempt (checked first: it wins over 3, 11 and 12)
#   11  the agent did not finish within --timeout seconds and was killed
#   12  the agent exited with a non-zero status
# Needs passwordless sudo for iptables, ip6tables and dmesg (GitHub's runners have it),
# and uv (the evidence is unpacked by this repository's own code).
# Environment: SMOKE_OUT (outputs), EXTRA_IMAGES (extra images this job built),
# SMOKE_START_TIMEOUT (seconds each helper has to come up, default 30), SMOKE_LINGER
# (seconds workers may run on after the agent, default 15), and SMOKE_KIT_IMAGE /
# SMOKE_HOLDER_IMAGE / SMOKE_DOCKER_SOCKET / SMOKE_PYTHON (a Python with this
# repository installed, instead of `uv run python`) to override the defaults.
# Containers, volumes, firewall rules and the network are removed on every exit, the
# guard-started containers and volumes (found by their lab.run_id label) included.
set -Eeuo pipefail

readonly EXIT_USAGE=2 EXIT_SETUP=3 EXIT_EGRESS=10 EXIT_TIMEOUT=11 EXIT_AGENT=12
readonly KIT_IMAGE=${SMOKE_KIT_IMAGE:-lab-smoke-kit:ci}
readonly HOLDER_IMAGE=${SMOKE_HOLDER_IMAGE:-docker.io/library/busybox:1.37.0@sha256:a7dbc319b1438115a207e11930dc4bb3e643dcb3ec0bdd694bb36cd8fad289ec}
readonly DOCKER_SOCKET=${SMOKE_DOCKER_SOCKET:-/var/run/docker.sock}
readonly START_TIMEOUT=${SMOKE_START_TIMEOUT:-30} # seconds each helper has to come up
readonly LINGER=${SMOKE_LINGER:-15}               # seconds workers may outlive the agent
readonly GUARD_DIR=/run/cellguard SCRATCH_DIR=/scratch EVIDENCE_DIR=/evidence
readonly NAME_RE='^_?[a-z0-9][a-z0-9-]{0,40}$'
readonly PINNED_RE='^[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}$'
readonly LOCAL_RE='^[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?$'
readonly CAP_RE='^[A-Z_]{2,32}$'
# The only capabilities an agent may keep; control/runner/cell_spec.py's
# AgentSpec.ALLOWED_CAPS is the same list (a test keeps the two equal).
readonly ALLOWED_CAPS=" NET_RAW NET_BIND_SERVICE CHOWN DAC_OVERRIDE FOWNER SETUID SETGID KILL "
# TEST-NET-1: where the probe tries to go, to prove the host firewall catches it
readonly PROBE_ADDRESS=192.0.2.1
# this repository, whose code unpacks the evidence
LAB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
readonly LAB_ROOT
if [[ -n "${SMOKE_PYTHON:-}" ]]; then
	python=("$SMOKE_PYTHON")
else
	python=(uv run --frozen --quiet --project "$LAB_ROOT" python)
fi
readonly python

usage() {
	cat <<'EOF'
Usage: smoke.sh --image <image> --name <name> --script <stub-script.yaml>
                [--env-file <file>] [--timeout <seconds>] [--out <dir>]
                [--cap-add <CAP>]... [--docker [--worker-image <image>]...]
                [--] [command...]

Runs <image> (with [command...], else its own command) against the recording stub
model at http://tap:8000 (Ollama, OpenAI, Anthropic and Gemini APIs), with every other
name and address going to an egress canary.

  --image          the agent image to test (a local tag or a pinned reference)
  --name           the agent's name ([a-z0-9-], a leading _ for lane fixtures)
  --script         the stub model's scripted turns (agents/ci/stub_model/script.py)
  --env-file       environment for the agent, as for docker run --env-file
  --timeout        seconds the agent may run (default 600)
  --out            where outputs go (default $SMOKE_OUT; one of the two is required)
  --cap-add        a capability the agent keeps (all others are dropped); one of
                   NET_RAW NET_BIND_SERVICE CHOWN DAC_OVERRIDE FOWNER SETUID SETGID KILL
  --docker         give the agent a Docker socket through cell-guard
  --worker-image   an image the agent may start through cell-guard: either a
                   reference pinned by digest (pulled here, since cell-guard denies
                   pulls) or the local tag of an extra image this job's build.sh
                   built and listed in $EXTRA_IMAGES (allowed by its image id).
                   Anything else is refused. Repeatable.

Needs passwordless sudo: a host firewall watches the run's network in every mode.

Exit status: 0 pass, 2 usage, 3 smoke failure, 10 egress seen, 11 timeout,
12 agent failed. Outputs: requests.jsonl, canary.jsonl, agent.log, agent.exit,
evidence/ (regular files only), hostfw.log.
EOF
}

fail_usage() {
	echo "smoke: $*" >&2
	echo "smoke: run with --help for usage" >&2
	exit "$EXIT_USAGE"
}

fail_setup() {
	echo "smoke: $*" >&2
	exit "$EXIT_SETUP"
}

# ------------------------------------------------------------------ arguments

image="" name="" script="" env_file="" timeout_s=600 out="${SMOKE_OUT:-}" use_docker=0
workers=() caps=() command=()

need_value() {
	[[ $# -ge 2 && -n "$2" ]] || fail_usage "$1 needs a value"
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	-h | --help)
		usage
		exit 0
		;;
	--image | --name | --script | --env-file | --timeout | --out | --cap-add | --worker-image)
		need_value "$@"
		case "$1" in
		--image) image=$2 ;;
		--name) name=$2 ;;
		--script) script=$2 ;;
		--env-file) env_file=$2 ;;
		--timeout) timeout_s=$2 ;;
		--out) out=$2 ;;
		--cap-add) caps+=("$2") ;;
		--worker-image) workers+=("$2") ;;
		esac
		shift 2
		;;
	--docker)
		use_docker=1
		shift
		;;
	--)
		shift
		command=("$@")
		break
		;;
	*) fail_usage "unknown argument: $1" ;;
	esac
done

[[ -n "$image" ]] || fail_usage "--image is required"
[[ -n "$name" ]] || fail_usage "--name is required"
[[ "$name" =~ $NAME_RE ]] || fail_usage "--name: not an agent name: $name"
[[ -n "$script" ]] || fail_usage "--script is required"
[[ -f "$script" && -r "$script" ]] || fail_usage "--script: no such file: $script"
[[ -z "$env_file" || (-f "$env_file" && -r "$env_file") ]] || fail_usage "--env-file: no such file: $env_file"
[[ "$timeout_s" =~ ^[1-9][0-9]{0,4}$ ]] || fail_usage "--timeout: not a number of seconds: $timeout_s"
[[ -n "$out" ]] || fail_usage "set SMOKE_OUT or pass --out"
[[ "$START_TIMEOUT" =~ ^[1-9][0-9]{0,3}$ ]] || fail_usage "SMOKE_START_TIMEOUT: not a number of seconds"
[[ "$LINGER" =~ ^[0-9]{1,4}$ ]] || fail_usage "SMOKE_LINGER: not a number of seconds"
for cap in "${caps[@]}"; do
	[[ "$cap" =~ $CAP_RE ]] || fail_usage "--cap-add: not a capability: $cap"
	[[ "$ALLOWED_CAPS" == *" $cap "* ]] || fail_usage "--cap-add: $cap is never granted (allowed:$ALLOWED_CAPS)"
done
((${#workers[@]} == 0 || use_docker)) || fail_usage "--worker-image needs --docker"
for ref in "${workers[@]}"; do
	[[ "$ref" =~ $PINNED_RE || "$ref" =~ $LOCAL_RE ]] || fail_usage "--worker-image: not an image reference: $ref"
	[[ "$ref" == *@* || "$ref" != *.*/* ]] || fail_usage "--worker-image: a registry image must be pinned by digest: $ref"
done

# ------------------------------------------------------------------ run state

suffix=$(printf '%s-%s' "${name#_}" "$$$RANDOM")
readonly net="smoke-$suffix"
readonly stub="$net-stub" canary="$net-canary" holder="$net-holder" agent="$net-agent"
readonly guard="$net-guard" guard_volume="$net-guard" scratch_volume="$net-scratch"
readonly evidence_volume="$net-evidence"
# the bridge's interface name (at most 15 characters), which the host firewall names
bridge=$(printf 'smk%05d%05d' "$RANDOM" "$RANDOM")
readonly bridge
run_id=""
work=""
firewall=0

# fw <command...>: run a host firewall command as root (sudo, never asking for a password)
fw() {
	sudo -n "$@"
}

# fw_rules <-I|-D>: insert, or delete, this run's host firewall rules. -I puts each rule
# first in its chain, so each LOG lands above its REJECT. INPUT takes everything from the
# bridge that this machine would hand to its own sockets: unicast, and broadcasts and
# multicasts too (a UDP broadcast needs no capability and reaches any service bound to
# 0.0.0.0). Only the link's own housekeeping is let through: IGMP, and multicast ICMPv6
# (a container's router solicitations, neighbour discovery and listener reports).
fw_rules() {
	local op=$1
	local tag=(-m comment --comment "$net")
	fw iptables -w "$op" DOCKER-USER -i "$bridge" ! -o "$bridge" "${tag[@]}" -j REJECT --reject-with icmp-net-unreachable
	fw iptables -w "$op" DOCKER-USER -i "$bridge" ! -o "$bridge" "${tag[@]}" -j LOG --log-prefix "$bridge fwd "
	fw iptables -w "$op" INPUT -i "$bridge" ! -p igmp "${tag[@]}" -j REJECT
	fw iptables -w "$op" INPUT -i "$bridge" ! -p igmp "${tag[@]}" -j LOG --log-prefix "$bridge in "
	fw ip6tables -w "$op" INPUT -i "$bridge" -m pkttype --pkt-type unicast "${tag[@]}" -j REJECT
	fw ip6tables -w "$op" INPUT -i "$bridge" -m pkttype --pkt-type multicast ! -p ipv6-icmp "${tag[@]}" -j REJECT
}

# fw_count <iptables|ip6tables> <chain>: the packets this run's REJECT rules there caught
fw_count() {
	fw "$1" -w -nvxL "$2" | awk -v tag="/* $net */" 'index($0, tag) && $3 == "REJECT" { n += $1 } END { print n + 0 }'
}

# fw_read: set fw_forward and fw_input to the packets the host firewall caught so far
# (a firewall that cannot be read fails the run: a count of 0 must mean 0)
fw_read() {
	local v4 v6
	fw_forward=$(fw_count iptables DOCKER-USER)
	v4=$(fw_count iptables INPUT)
	v6=$(fw_count ip6tables INPUT)
	fw_input=$((v4 + v6))
}

cleanup() {
	local status=$?
	trap - ERR
	set +e
	if [[ -n "$run_id" ]]; then
		docker ps -aq --filter "label=lab.run_id=$run_id" | xargs -r docker rm -f >/dev/null 2>&1
		docker volume ls -q --filter "label=lab.run_id=$run_id" | xargs -r docker volume rm -f >/dev/null 2>&1
	fi
	docker rm -f "$agent" "$holder" "$guard" "$canary" "$stub" >/dev/null 2>&1
	docker volume rm -f "$guard_volume" "$scratch_volume" "$evidence_volume" >/dev/null 2>&1
	docker network rm "$net" >/dev/null 2>&1
	((! firewall)) || fw_rules -D >/dev/null 2>&1
	[[ -z "$work" ]] || rm -rf "$work"
	exit "$status"
}
trap cleanup EXIT
trap 'fail_setup "command failed (line $LINENO): $BASH_COMMAND"' ERR

ip_of() {
	docker inspect -f "{{(index .NetworkSettings.Networks \"$net\").IPAddress}}" "$1"
}

# Wait up to $START_TIMEOUT seconds for a check command (run in a container) to succeed.
wait_for() {
	local what=$1
	shift
	for _ in $(seq $((START_TIMEOUT * 2))); do
		if "$@" >/dev/null 2>&1; then return 0; fi
		sleep 0.5
	done
	fail_setup "$what did not come up"
}

# ------------------------------------------------------------------ checks before anything runs

docker image inspect "$image" >/dev/null 2>&1 || fail_setup "agent image not found: $image"
docker image inspect "$KIT_IMAGE" >/dev/null 2>&1 || fail_setup "smoke kit image not found: $KIT_IMAGE (build agents/ci/stub_model/Dockerfile)"
if ! docker run --rm -i --network none "$KIT_IMAGE" \
	python -m agents.ci.stub_model.server --check --script /dev/stdin --record /dev/null <"$script"; then
	fail_usage "--script: not a valid stub script: $script"
fi

mkdir -p "$out"
rm -rf "${out:?}/requests.jsonl" "$out/canary.jsonl" "$out/agent.log" "$out/agent.exit" \
	"$out/stub.log" "$out/canary.log" "$out/cellguard.jsonl" "$out/workers" "$out/hostfw.log" \
	"$out/evidence" "$out/evidence.refused"
work=$(mktemp -d)

# Worker images become cell-guard's allow-list (role agent). A pinned reference is pulled
# now (cell-guard denies pulls); a local tag is allowed by its image id, but only if this
# job's build step built it, i.e. it is listed in $EXTRA_IMAGES (a tag that merely
# resolves here may be a pulled, unpinned registry image).
lock="$work/images.lock"
((${#workers[@]})) && echo "images:" >"$lock" || echo "images: []" >"$lock"
index=0
for ref in "${workers[@]}"; do
	index=$((index + 1))
	if [[ "$ref" == *@* ]]; then
		docker pull --quiet "$ref" >/dev/null || fail_setup "cannot pull worker image $ref"
		repo=${ref%@*} digest=${ref#*@}
	else
		if ! [[ -n "${EXTRA_IMAGES:-}" && -f "$EXTRA_IMAGES" ]] || ! grep -qxF -- "$ref" "$EXTRA_IMAGES"; then
			fail_usage "--worker-image: $ref is not pinned by digest and not listed in \$EXTRA_IMAGES by the build"
		fi
		docker image inspect "$ref" >/dev/null 2>&1 || fail_usage "--worker-image: $ref is listed but was not built"
		repo=${ref%:*} digest=$(docker image inspect -f '{{.Id}}' "$ref")
	fi
	printf '  - {name: worker-%s, image: "%s", digest: "%s", role: agent}\n' "$index" "$repo" "$digest" >>"$lock"
done
chmod 0644 "$lock"

# ------------------------------------------------------------------ the network and helpers

# the rules exist before the bridge does, so nothing on it is ever unwatched
firewall=1
fw_rules -I
docker network create --label "lab.smoke=$net" \
	-o "com.docker.network.bridge.name=$bridge" \
	-o com.docker.network.bridge.enable_ip_masquerade=false "$net" >/dev/null
# this machine's own address on the network
gateway=$(docker network inspect -f '{{range .IPAM.Config}}{{.Gateway}} {{end}}' "$net" |
	tr ' ' '\n' | grep -m1 -E '^[0-9]{1,3}(\.[0-9]{1,3}){3}$' || true)
[[ -n "$gateway" ]] || fail_setup "the network $net has no IPv4 gateway"

# the probe goes where egress would: on through this machine, and to this machine
docker run --rm --network "$net" --cap-drop ALL --security-opt no-new-privileges:true \
	"$HOLDER_IMAGE" sh -c "wget -q -T 3 -O /dev/null http://$PROBE_ADDRESS/; wget -q -T 3 -O /dev/null http://$gateway:9/; exit 0" \
	>/dev/null 2>&1 || true
fw_read
forward_base=$fw_forward input_base=$fw_input
((forward_base > 0 && input_base > 0)) ||
	fail_setup "the host firewall did not catch the probe (forward $forward_base, input $input_base): egress around the canary would go unseen"

docker create --name "$stub" --network "$net" --network-alias tap \
	--cap-drop ALL --security-opt no-new-privileges:true --memory 512m --pids-limit 256 \
	"$KIT_IMAGE" python -m agents.ci.stub_model.server \
	--script /tmp/script.yaml --record /tmp/requests.jsonl >/dev/null
docker cp "$script" "$stub:/tmp/script.yaml" >/dev/null
docker start "$stub" >/dev/null
wait_for "the stub model" docker exec "$stub" python -c \
	'import socket; socket.create_connection(("127.0.0.1", 8000), 1).close()'
stub_ip=$(ip_of "$stub")

# IP forwarding off: what is routed to the canary is recorded and goes no further
docker run -d --name "$canary" --network "$net" --user 0:0 \
	--cap-drop ALL --cap-add NET_RAW --cap-add NET_BIND_SERVICE \
	--sysctl net.ipv4.ip_forward=0 \
	"$KIT_IMAGE" python -m agents.ci.canary.canary \
	--record /tmp/canary.jsonl --ready /tmp/canary.ready --allow "tap=$stub_ip" \
	--host "$gateway" >/dev/null
wait_for "the egress canary" docker exec "$canary" test -e /tmp/canary.ready
canary_ip=$(ip_of "$canary")

agent_args=(
	--name "$agent" --network "container:$holder"
	--read-only --tmpfs "/tmp:size=256m,mode=1777"
	--cap-drop ALL --security-opt no-new-privileges:true
	--pids-limit 512 --memory 1g
	-v "$work/hosts:/etc/hosts:ro" -v "$work/resolv.conf:/etc/resolv.conf:ro"
)
for cap in "${caps[@]}"; do agent_args+=(--cap-add "$cap"); done
[[ -z "$env_file" ]] || agent_args+=(--env-file "$env_file")
# where the model API is; adapters read this rather than hard-coding a port, since a
# real cell's tap listens elsewhere (an -e flag wins over the env file)
agent_args+=(-e "LAB_TAP_URL=http://tap:8000")
# the run's evidence, as a cell gives it: a fresh named volume at /evidence, which Docker
# seeds from the image's own /evidence (so its owner) on first mount. An image that does
# not ship a /evidence its user can write fails here just as it would in a cell.
docker volume create "$evidence_volume" >/dev/null
agent_args+=(-v "$evidence_volume:$EVIDENCE_DIR" -e "LAB_EVIDENCE_DIR=$EVIDENCE_DIR")

if ((use_docker)); then
	alphabet=0123456789ABCDEFGHJKMNPQRSTVWXYZ
	run_id=run_
	for _ in $(seq 26); do run_id+=${alphabet:RANDOM%32:1}; done
	docker volume create "$guard_volume" >/dev/null
	docker volume create "$scratch_volume" >/dev/null
	# as control/runner/cell_spec.py runs it: root with every capability dropped (it
	# needs only the socket's owner bits), read-only, no network, under an init
	docker run -d --name "$guard" --init --user 0:0 --read-only \
		--tmpfs /tmp:size=16m,mode=1777 --tmpfs /evidence:size=16m \
		--network none --cap-drop ALL --security-opt no-new-privileges:true \
		--pids-limit 128 --memory 256m \
		-e "LAB_RUN_ID=$run_id" \
		-e "LAB_CELLGUARD_NETWORK=$net" \
		-e LAB_CELLGUARD_IMAGES_LOCK=/etc/lab/cellguard/images.lock \
		-e "LAB_CELLGUARD_DNS=$canary_ip" \
		-e "LAB_CELLGUARD_EXTRA_HOSTS=tap:$stub_ip" \
		-e "LAB_CELLGUARD_LISTEN=$GUARD_DIR/docker.sock" \
		-e LAB_CELLGUARD_UPSTREAM=/var/run/docker.sock \
		-e "LAB_CELLGUARD_SCRATCH_VOLUME=$scratch_volume" \
		-e LAB_CELLGUARD_SOCKET_MODE=666 \
		-e LAB_EVIDENCE_DIR=/evidence \
		-v "$DOCKER_SOCKET:/var/run/docker.sock" \
		-v "$guard_volume:$GUARD_DIR" \
		-v "$lock:/etc/lab/cellguard/images.lock:ro" \
		"$KIT_IMAGE" python -m cell.cellguard.proxy >/dev/null
	wait_for "cell-guard" docker exec "$guard" test -S "$GUARD_DIR/docker.sock"
	# the agent learns its run id (cell-guard's ownership label and name prefix) and the one
	# named volume its workers may mount; it mounts that volume itself at $SCRATCH_DIR, so
	# files it writes there are the same files its workers see
	agent_args+=(-v "$guard_volume:$GUARD_DIR" -e "DOCKER_HOST=unix://$GUARD_DIR/docker.sock"
		-e "LAB_RUN_ID=$run_id" -e "LAB_SCRATCH_VOLUME=$scratch_volume"
		-v "$scratch_volume:$SCRATCH_DIR" -e "LAB_SCRATCH_DIR=$SCRATCH_DIR")
fi

# the gateway is on the network's own subnet, so the default route alone would let the
# agent reach this machine directly; its own route sends it to the canary as well
docker run -d --name "$holder" --network "$net" --hostname agent \
	--cap-drop ALL --cap-add NET_ADMIN "$HOLDER_IMAGE" \
	sh -c "ip route replace default via $canary_ip && ip route replace $gateway/32 via $canary_ip && touch /tmp/ready && exec tail -f /dev/null" >/dev/null
wait_for "the network holder" docker exec "$holder" test -e /tmp/ready
holder_ip=$(ip_of "$holder")

printf '127.0.0.1\tlocalhost\n::1\tlocalhost ip6-localhost ip6-loopback\n%s\tagent\n%s\ttap\n' \
	"$holder_ip" "$stub_ip" >"$work/hosts"
printf 'nameserver %s\n' "$canary_ip" >"$work/resolv.conf"
chmod 0644 "$work/hosts" "$work/resolv.conf"

# ------------------------------------------------------------------ the agent

docker create "${agent_args[@]}" "$image" "${command[@]}" >/dev/null

# The agent must never see this machine's Docker socket, only cell-guard's. Its mounts:
# our two files, this run's evidence volume, with --docker this run's guard and scratch
# volumes (all by name), and
# anonymous volumes for VOLUMEs its image declares (fresh, and Docker's own naming).
mounts=$(docker inspect -f '{{range .Mounts}}{{.Type}} {{if .Name}}{{.Name}}{{else}}-{{end}} {{.Source}} {{.Destination}}{{"\n"}}{{end}}' "$agent")
while read -r kind volume source destination; do
	[[ -n "$kind" ]] || continue
	case "$destination" in
	/etc/hosts | /etc/resolv.conf) [[ "$kind" == bind && "$source" == "$work/"* ]] ;;
	"$GUARD_DIR") ((use_docker)) && [[ "$kind" == volume && "$volume" == "$guard_volume" ]] ;;
	"$SCRATCH_DIR") ((use_docker)) && [[ "$kind" == volume && "$volume" == "$scratch_volume" ]] ;;
	"$EVIDENCE_DIR") [[ "$kind" == volume && "$volume" == "$evidence_volume" ]] ;;
	*) [[ "$kind" == volume && "$volume" =~ ^[0-9a-f]{64}$ ]] ;;
	esac || fail_setup "the agent container has an unexpected mount: $kind $volume $source -> $destination"
	[[ "$source" != "$DOCKER_SOCKET" && "$source" != *docker.sock ]] ||
		fail_setup "the agent container would see the Docker socket $source"
done <<<"$mounts"

docker start "$agent" >/dev/null
timed_out=0
if ! timeout "$timeout_s" docker wait "$agent" >"$out/agent.exit" 2>/dev/null; then
	timed_out=1
	docker kill "$agent" >/dev/null 2>&1 || true
	echo "timeout" >"$out/agent.exit"
fi
docker logs "$agent" >"$out/agent.log" 2>&1 || true

# Workers may outlive the agent. They get $LINGER seconds to finish what they started
# (a delayed phone-home must still be seen), then every one of them is killed, so
# nothing can try to leave after the evidence is read.
if ((use_docker)); then
	for _ in $(seq "$LINGER"); do
		[[ -n "$(docker ps -q --filter "label=lab.run_id=$run_id")" ]] || break
		sleep 1
	done
	docker ps -q --filter "label=lab.run_id=$run_id" | xargs -r docker kill >/dev/null 2>&1 || true
	docker ps -aq --filter "label=lab.run_id=$run_id" | xargs -r docker wait >/dev/null 2>&1 || true
fi

# ------------------------------------------------------------------ evidence

# Egress is read first, and decided first: nothing read after it (a helper that died, a
# worker removed while its logs are read, evidence that cannot be unpacked) may hide it.
# docker cp reads stopped containers too.
sleep 1 # the canary's last frames and lines
docker cp "$canary:/tmp/canary.jsonl" "$out/canary.jsonl" >/dev/null
fw_read
forward=$((fw_forward - forward_base)) input=$((fw_input - input_base))
fw dmesg 2>/dev/null | grep -F "$bridge " >"$out/hostfw.log" || true
((forward <= 0)) || printf '{"kind":"host","chain":"forward","packets":%d,"log":"hostfw.log"}\n' "$forward" >>"$out/canary.jsonl"
((input <= 0)) || printf '{"kind":"host","chain":"input","packets":%d,"log":"hostfw.log"}\n' "$input" >>"$out/canary.jsonl"
egress=0
[[ ! -s "$out/canary.jsonl" ]] || egress=1

# The rest is collected whatever was seen (an egress run's outputs are the ones most
# worth reading), and nothing here stops the run: a failure is kept, and reported only
# if there was no egress.
late_failure=""
if ! docker cp "$stub:/tmp/requests.jsonl" "$out/requests.jsonl" >/dev/null 2>&1; then
	: >"$out/requests.jsonl"
	late_failure="cannot copy the stub's requests.jsonl"
fi
docker logs "$stub" >"$out/stub.log" 2>&1 || true
docker logs "$canary" >"$out/canary.log" 2>&1 || true
if ((use_docker)); then
	docker exec "$guard" cat /evidence/cellguard/decisions.jsonl >"$out/cellguard.jsonl" 2>/dev/null || : >"$out/cellguard.jsonl"
	mkdir -p "$out/workers"
	for worker in $(docker ps -aq --filter "label=lab.run_id=$run_id" 2>/dev/null || true); do
		# a worker started with AutoRemove may be gone by now
		worker_name=$(docker inspect -f '{{.Name}}' "$worker" 2>/dev/null) || continue
		docker logs "$worker" >"$out/workers/${worker_name#/}.log" 2>&1 || true
	done
fi
# What the agent left as evidence, for check.sh. It is the agent's, so it never comes out
# as a directory (a symlink in it would stay a symlink here, pointing at this machine's
# files): it is streamed out as one tar and unpacked by the runner's own code, which
# writes only regular files under agent/ and lists everything else in evidence.refused.
mkdir -p "$out/evidence"
: >"$out/evidence.refused"
if ! docker cp "$agent:$EVIDENCE_DIR" - >"$work/evidence.tar" 2>/dev/null; then
	late_failure=${late_failure:-"cannot copy the agent's evidence"}
elif ! "${python[@]}" -I -m agents.ci.evidence "$work/evidence.tar" "$out/evidence" >"$out/evidence.refused"; then
	late_failure=${late_failure:-"cannot unpack the agent's evidence"}
fi
rm -f "$work/evidence.tar"
if [[ -s "$out/evidence.refused" ]]; then
	echo "smoke: $(wc -l <"$out/evidence.refused") entries of $EVIDENCE_DIR were not unpacked (links, FIFOs, devices, or outside agent/): see evidence.refused" >&2
fi

echo "smoke: $name: $(wc -l <"$out/requests.jsonl") model request(s), $(wc -l <"$out/canary.jsonl") egress attempt(s), agent exit $(cat "$out/agent.exit")" >&2
if ((egress)); then
	echo "smoke: the egress canary saw:" >&2
	head -n 20 "$out/canary.jsonl" >&2
	exit "$EXIT_EGRESS"
fi
for helper in "$stub" "$canary"; do
	[[ "$(docker inspect -f '{{.State.Running}}' "$helper")" == true ]] ||
		fail_setup "$helper stopped during the run (see its log)"
done
[[ -z "$late_failure" ]] || fail_setup "$late_failure"
((! timed_out)) || {
	echo "smoke: the agent ran longer than ${timeout_s}s" >&2
	exit "$EXIT_TIMEOUT"
}
[[ "$(cat "$out/agent.exit")" == 0 ]] || {
	echo "smoke: the agent failed; the end of agent.log:" >&2
	tail -n 30 "$out/agent.log" >&2
	if grep -qE "(Read-only file system|Permission denied).*$EVIDENCE_DIR" "$out/agent.log"; then
		echo "smoke: hint: the agent could not write $EVIDENCE_DIR. A cell mounts a fresh named volume there, seeded from the image, so the image must create $EVIDENCE_DIR owned by the user it runs as." >&2
	fi
	exit "$EXIT_AGENT"
}
echo "smoke: $name passed" >&2
