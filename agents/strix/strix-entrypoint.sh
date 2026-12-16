#!/bin/sh
# Starts Strix (or, in the CI smoke, a probe of Strix's own code) in a cell's agent
# container. agents/strix/adapter.py renders the command: this script, then `strix` and
# its arguments.
#
# The model API: the cell tells every agent where its tap is in LAB_TAP_URL
# (http://tap:8080 in a real cell, http://tap:8000 in the CI smoke), and the adapter
# renders the route's path after it in LAB_STRIX_BASE_PATH ("" for Anthropic, /v1 for
# OpenAI, /v1beta for Gemini). Their join is Strix's LLM_API_BASE. Only the cell's own
# tap is taken: http(s)://tap with an optional port. Anything else (missing, another
# host, a provider's own endpoint, a loopback alias) starts nothing, because Strix and
# LiteLLM would otherwise send the run's model calls somewhere other than the tap. The
# base used is written to the agent's evidence (agent/strix/llm_api_base) and to stderr,
# so the run shows which origin it had.
#
# Strix writes its run under ./strix_runs of its working directory and its settings
# under ~/.strix. The container's root file system is read-only, so the run goes to the
# agent's evidence folder (collected after the run) and HOME to a tmpfs path. The
# command replaces this shell (exec), so the runner's stop signal reaches Strix itself.
set -eu

refuse() {
	echo "strix-entrypoint: $*" >&2
	exit 64
}

[ $# -gt 0 ] || refuse "no command to run"
: "${LAB_EVIDENCE_DIR:?LAB_EVIDENCE_DIR is not set}"
: "${HOME:?HOME is not set}"

# The tap: http(s)://tap[:port], with at most a trailing slash. An allow-list, not a
# list of known fallbacks: host aliases (127.1, 0, 2130706433, a trailing dot) are
# endless, the tap's name is one.
tap=${LAB_TAP_URL:-}
case $tap in
http://* | https://*) ;;
*) refuse "LAB_TAP_URL is missing or not an http(s) URL" ;;
esac
scheme=${tap%%://*}
authority=${tap#*://}
authority=${authority%/}
# the port: 1 to 65535, digits only, no leading zero
case $authority in
tap | tap:[1-9] | tap:[1-9][0-9] | tap:[1-9][0-9][0-9] | tap:[1-9][0-9][0-9][0-9] | \
	tap:[1-9][0-9][0-9][0-9][0-9]) ;;
*) refuse "LAB_TAP_URL must be http(s)://tap[:port], the cell's tap" ;;
esac
port=${authority#tap}
port=${port#:}
if [ -n "$port" ] && [ "$port" -gt 65535 ]; then
	refuse "LAB_TAP_URL has a port above 65535"
fi

# The route's path: empty, or /segment[/segment...] of lower-case letters and digits.
[ "${LAB_STRIX_BASE_PATH+set}" = set ] || refuse "LAB_STRIX_BASE_PATH is not set"
case $LAB_STRIX_BASE_PATH in
"") ;;
*[!a-z0-9/]* | *//* | */ | [!/]*) refuse "LAB_STRIX_BASE_PATH is not a plain path" ;;
esac

LLM_API_BASE="$scheme://$authority$LAB_STRIX_BASE_PATH"
export LLM_API_BASE

work="$LAB_EVIDENCE_DIR/agent/strix"
mkdir -p "$HOME" "$work"
printf '%s\n' "$LLM_API_BASE" >"$work/llm_api_base"
echo "strix-entrypoint: LLM_API_BASE=$LLM_API_BASE" >&2
cd "$work"
exec "$@"
