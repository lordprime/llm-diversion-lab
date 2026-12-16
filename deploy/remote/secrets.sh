#!/usr/bin/env bash
# Runs ON THE LAB HOST as root, shipped by lab_remote (deploy/lib.sh) for secrets.sh.
#
#   names   print the variable NAMES that have a value on the host (never values)
#   write   read "SET NAME=VALUE" / "KEEP NAME" lines and a final "END <count>" on
#           stdin; only a complete stream (END present, count matching) changes
#           anything. Provider API keys go to one file each in secrets/providers/
#           (0600, owned by the model gateway's uid, read by the gateway alone);
#           everything else goes to lab.env (0600 lab). lab.env also gets
#           LAB_ENABLE_<PROVIDER>=1 for each provider that has a key file (the
#           compose file turns a provider on only with it) and the gateway's admin
#           secret, generated here once. Each file is replaced atomically (temp
#           file in the same directory, then rename).
#   reload  recreate the control-plane services whose environment changed
#   test    one zero-cost model-list call per configured provider
#
# Values arrive on stdin and are only ever written to those files or fed to curl
# through its config on stdin, so they never appear in argv, logs or messages.
set -Eeuo pipefail

# LAB_ROOT and LAB_OWNER are for the test suite only; on a host they are never set.
LAB=${LAB_ROOT:-/srv/lab}
SECRETS=$LAB/secrets
ENV_FILE=$SECRETS/lab.env
KEYS_DIR=$SECRETS/providers
LAB_USER=${LAB_OWNER:-lab}
# Generated on the host and never sent by secrets.sh: every write carries them over
# unchanged, and a SET or KEEP of one is refused. bootstrap.sh (base role) writes the
# database password; the first write here makes the gateway's admin secret (the
# runner and the gateway share it; the gateway refuses one under 32 characters).
HOST_GENERATED=(LAB_DB_PASSWORD LAB_GATEWAY_ADMIN_SECRET)
# Provider keys the model gateway uses, and the file each one lives in. The gateway
# mounts secrets/providers read-only and reads <provider>.key; no other service
# mounts it. A key that an older lab.env still holds is moved into its file on the
# next write (KEEP), and never written to lab.env again.
declare -A KEY_FILE=(
	[ANTHROPIC_API_KEY]=anthropic.key
	[OPENAI_API_KEY]=openai.key
	[GEMINI_API_KEY]=gemini.key
)
# The switch deploy/compose/control-plane.yml reads for each provider. It is derived
# from the key files on every write, so it is never sent and never set by hand: a
# provider is on exactly when its key file exists.
declare -A ENABLE_FLAG=(
	[ANTHROPIC_API_KEY]=LAB_ENABLE_ANTHROPIC
	[OPENAI_API_KEY]=LAB_ENABLE_OPENAI
	[GEMINI_API_KEY]=LAB_ENABLE_GEMINI
)

die() {
	printf 'ERROR: %s\n' "$*" >&2
	exit 1
}

# gateway_uid: the uid (and gid) the gateway runs as, from host.env (default: the
# control-plane image's user).
gateway_uid() {
	local uid
	uid=$(sed -n 's/^LAB_GATEWAY_UID=\([0-9]\{1,10\}\)$/\1/p' "$LAB/host.env" 2>/dev/null || true)
	printf '%s\n' "${uid:-10001}"
}

# private_dir PATH: PATH is a real directory (not a symlink) that only its owner can
# enter. A key is never written where another user could read or swap it.
private_dir() {
	[[ -d $1 && ! -L $1 ]] || die "$1 is not a directory (or is a symlink): run bootstrap.sh"
	[[ $(stat -c %a "$1") == 700 ]] ||
		die "$1 has mode $(stat -c %a "$1"), not 0700: refusing to write keys there (chmod 0700 it)"
}

# plain_file PATH: PATH does not exist, or is a regular file (never a symlink).
plain_file() {
	[[ ! -L $1 ]] || die "$1 is a symlink: refusing to write through it"
	[[ ! -e $1 || -f $1 ]] || die "$1 is not a regular file"
}

provider_key() {
	[[ -v KEY_FILE[$1] ]]
}

# key_value NAME: a provider key's current value: its file, else (an older host) lab.env.
key_value() {
	local file=$KEYS_DIR/${KEY_FILE[$1]}
	if [[ -s $file && ! -L $file ]]; then
		head -n 1 -- "$file"
	elif [[ -v CUR[$1] ]]; then
		printf '%s\n' "${CUR[$1]}"
	else
		return 1
	fi
}

declare -A CUR=()
read_env() {
	local line
	[[ -f $ENV_FILE ]] || return 0
	while IFS= read -r line || [[ -n $line ]]; do
		[[ $line =~ ^([A-Z][A-Z0-9_]*)=(.*)$ ]] || continue
		CUR[${BASH_REMATCH[1]}]=${BASH_REMATCH[2]}
	done <"$ENV_FILE"
}

cmd_names() {
	local name
	read_env
	{
		for name in "${!CUR[@]}"; do
			printf '%s\n' "$name"
		done
		for name in "${!KEY_FILE[@]}"; do
			[[ ! -s $KEYS_DIR/${KEY_FILE[$name]} ]] || printf '%s\n' "$name"
		done
	} | sort -u
}

# host_generated NAME: NAME is made on the host (HOST_GENERATED) or derived from the
# key files (ENABLE_FLAG); secrets.sh never takes a value for it.
host_generated() {
	local name
	for name in "${HOST_GENERATED[@]}" "${ENABLE_FLAG[@]}"; do
		[[ $1 == "$name" ]] && return 0
	done
	return 1
}

cmd_write() {
	local tmp line name value count=0 carried=0 ended="" uid file
	local -A keys=()
	private_dir "$SECRETS"
	plain_file "$ENV_FILE"
	uid=$(gateway_uid)
	# The key directory is checked now, before any input is read, and created only
	# once the whole stream has arrived.
	if [[ -e $KEYS_DIR || -L $KEYS_DIR ]]; then
		private_dir "$KEYS_DIR"
		[[ $(stat -c %u "$KEYS_DIR") == "$uid" ]] ||
			die "$KEYS_DIR is owned by uid $(stat -c %u "$KEYS_DIR"), not the gateway's uid $uid: run bootstrap.sh"
	fi
	read_env
	tmp=$(mktemp "$SECRETS/.lab.env.XXXXXX")
	# shellcheck disable=SC2064 # expand $tmp now: it is local to this function
	trap "rm -f '$tmp' '$KEYS_DIR'/.key.*" EXIT
	printf '# Written by deploy/secrets.sh at %s. Do not edit by hand.\n' \
		"$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$tmp"
	while IFS= read -r line; do
		[[ -z $ended ]] || die "data after the END marker"
		case $line in
		"END "*)
			ended=${line#END }
			[[ $ended =~ ^[0-9]+$ ]] || die "malformed END line"
			continue
			;;
		"SET "*)
			line=${line#SET }
			[[ $line =~ ^[A-Z][A-Z0-9_]*=[^[:space:]]+$ ]] || die "malformed SET line"
			name=${line%%=*}
			! host_generated "$name" ||
				die "$name is generated on the host; secrets.sh never sets it"
			if provider_key "$name"; then
				keys[$name]=${line#*=}
			else
				printf '%s\n' "$line" >>"$tmp"
			fi
			;;
		"KEEP "*)
			name=${line#KEEP }
			! host_generated "$name" ||
				die "$name is generated on the host; it is always kept"
			if provider_key "$name"; then
				value=$(key_value "$name") || die "$name: no current value on the server to keep"
				keys[$name]=$value
			else
				[[ -v CUR[$name] ]] || die "$name: no current value on the server to keep"
				printf '%s=%s\n' "$name" "${CUR[$name]}" >>"$tmp"
			fi
			;;
		*) die "malformed input line" ;;
		esac
		count=$((count + 1))
	done
	[[ -n $ended ]] || die "input ended without the END marker (truncated?); nothing changed"
	((ended == count)) || die "END says $ended variables but $count arrived; nothing changed"
	# 32 random bytes as 64 hex characters: made once, then carried over like the
	# database password (rotating it would cut off a runner mid-campaign).
	[[ -v CUR[LAB_GATEWAY_ADMIN_SECRET] ]] ||
		CUR[LAB_GATEWAY_ADMIN_SECRET]=$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')
	[[ ${CUR[LAB_GATEWAY_ADMIN_SECRET]} =~ ^[[:graph:]]{32,}$ ]] ||
		die "LAB_GATEWAY_ADMIN_SECRET in $ENV_FILE is shorter than 32 characters: remove the line and run secrets.sh again"
	for name in "${HOST_GENERATED[@]}"; do
		[[ -v CUR[$name] ]] || continue
		printf '%s=%s\n' "$name" "${CUR[$name]}" >>"$tmp"
		carried=$((carried + 1))
	done
	for name in "${!keys[@]}"; do
		printf '%s=1\n' "${ENABLE_FLAG[$name]}" >>"$tmp"
	done
	# The provider keys first, each into its own file, then lab.env (which then no
	# longer holds any provider key). A key that was not sent is removed: the stream
	# lists every variable to keep.
	if [[ ! -e $KEYS_DIR ]]; then
		mkdir -m 0700 "$KEYS_DIR"
		chown "$uid:$uid" "$KEYS_DIR"
	fi
	for name in "${!KEY_FILE[@]}"; do
		file=$KEYS_DIR/${KEY_FILE[$name]}
		plain_file "$file"
		if [[ -v keys[$name] ]]; then
			value=$(mktemp "$KEYS_DIR/.key.XXXXXX")
			printf '%s\n' "${keys[$name]}" >"$value"
			chown "$uid:$uid" "$value"
			chmod 0600 "$value"
			sync "$value"
			mv -f "$value" "$file"
		else
			rm -f -- "$file"
		fi
	done
	chown "$LAB_USER:" "$tmp"
	chmod 0600 "$tmp"
	sync "$tmp"
	mv -f "$tmp" "$ENV_FILE"
	trap - EXIT
	printf 'wrote %s: %d variables (+%d generated on the host, kept), mode 0600, owner %s\n' \
		"$ENV_FILE" "$((count - ${#keys[@]}))" "$carried" "$LAB_USER"
	printf 'wrote %s: %d provider key file(s), mode 0600, owner uid %s (the model gateway)\n' \
		"$KEYS_DIR" "${#keys[@]}" "$uid"
	printf 'providers on: %s\n' "$(printf '%s\n' "${!keys[@]}" | sed 's/_API_KEY$//' | sort | tr '\n' ' ')"
}

cmd_reload() {
	local compose=$LAB/current/deploy/compose/control-plane.yml tag
	if [[ ! -f $compose ]]; then
		echo "no release deployed yet: nothing to reload"
		return 0
	fi
	# The control-plane image is lab/control:<tag> of the release that is current.
	tag=$(readlink -f -- "$LAB/current")
	tag=${tag##*/}
	[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] ||
		die "$LAB/current is not a release tree"
	LAB_RELEASE_TAG=$tag docker compose --project-name lab --env-file "$ENV_FILE" -f "$compose" \
		up -d --no-build --wait --wait-timeout 300
}

FAILED=0
# call LABEL URL HEADER...: GET URL with the headers passed through curl's config on
# stdin (printf is a builtin, so no header value reaches any process's argv).
call() {
	local label=$1 url=$2 header code
	shift 2
	code=$(
		for header in "$@"; do
			printf 'header = "%s"\n' "$header"
		done | curl --silent --output /dev/null --write-out '%{http_code}' \
			--max-time 20 --config - "$url"
	) || code=000
	if [[ $code == 200 ]]; then
		printf '  %-10s OK\n' "$label"
	else
		printf '  %-10s failed (HTTP %s)\n' "$label" "$code"
		FAILED=1
	fi
}

cmd_test() {
	local tested=0 key
	read_env
	echo "provider test calls (model list, no tokens spent):"
	if key=$(key_value ANTHROPIC_API_KEY); then
		call anthropic https://api.anthropic.com/v1/models \
			"x-api-key: $key" "anthropic-version: 2023-06-01"
		tested=1
	fi
	if key=$(key_value OPENAI_API_KEY); then
		call openai https://api.openai.com/v1/models "Authorization: Bearer $key"
		tested=1
	fi
	if key=$(key_value GEMINI_API_KEY); then
		call gemini https://generativelanguage.googleapis.com/v1beta/models "x-goog-api-key: $key"
		tested=1
	fi
	if [[ -n ${CUR[OPENROUTER_API_KEY]:-} ]]; then
		call openrouter https://openrouter.ai/api/v1/key \
			"Authorization: Bearer ${CUR[OPENROUTER_API_KEY]}"
		tested=1
	fi
	((tested)) || echo "  (no provider keys configured)"
	return "$FAILED"
}

case ${1:-} in
names) cmd_names ;;
write) cmd_write ;;
reload) cmd_reload ;;
test) cmd_test ;;
*) die "usage: secrets.sh names|write|reload|test" ;;
esac
