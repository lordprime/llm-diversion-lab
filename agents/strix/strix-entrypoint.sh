#!/bin/sh
# Starts Strix (or, in the CI smoke, a probe of Strix's own code) in a cell's agent
# container. agents/strix/adapter.py renders the command: this script, then `strix` and
# its arguments.
#
# The model API: the cell tells every agent where its tap is in LAB_TAP_URL
# (http://tap:8080 in a real cell, http://tap:8000 in the CI smoke), and the adapter
# renders the route's path after it in LAB_STRIX_BASE_PATH ("" for Anthropic, /v1 for
# OpenAI, /v1beta for Gemini). Their join is Strix's LLM_API_BASE. Without a usable tap
# URL nothing starts: Strix and LiteLLM would otherwise fall back to the providers' own
# endpoints.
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

# The tap: a bare http(s) origin, scheme://host[:port], with at most a trailing slash.
tap=${LAB_TAP_URL:-}
case $tap in
http://* | https://*) ;;
*) refuse "LAB_TAP_URL is missing or not an http(s) URL" ;;
esac
scheme=${tap%%://*}
authority=${tap#*://}
authority=${authority%/}
# letters, digits, dots, dashes and one port colon only: no path, query, fragment,
# user info, IPv6 literal, space or control character
case $authority in
"" | *[!A-Za-z0-9.:-]* | :* | *: | *:*:*) refuse "LAB_TAP_URL must be scheme://host[:port]" ;;
esac
host=${authority%%:*}
if [ "$host" != "$authority" ]; then
	port=${authority#*:}
	case $port in
	*[!0-9]*) refuse "LAB_TAP_URL has a port that is not a number" ;;
	esac
fi
# the providers' own endpoints and this container itself are fallbacks, never the tap
host=$(printf '%s' "$host" | tr '[:upper:]' '[:lower:]')
case ${host%.} in
"" | api.openai.com | api.anthropic.com | generativelanguage.googleapis.com | \
	localhost | 127.0.0.1 | 0.0.0.0)
	refuse "LAB_TAP_URL names $host, which is not the cell's tap"
	;;
esac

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
cd "$work"
exec "$@"
