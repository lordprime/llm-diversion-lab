#!/usr/bin/env bash
# Package a lab host's results there and copy them, with the run evidence, to this
# workstation (DEPLOYMENT §0.6).
set -Eeuo pipefail

usage() {
	cat <<'EOF_USAGE'
Usage: deploy/fetch-results.sh <host> [--experiment ID]... [--dest DIR] [--no-evidence]
       deploy/fetch-results.sh <host> --local [--experiment ID]...

On <host> (over SSH) it builds a results package in /srv/lab/exports/<UTC time>/:
db.dump (pg_dump of the lab database), telemetry-<ID>.csv for each --experiment,
the release, deployments.jsonl, host.env, the last self-test and SHA256SUMS. Then
it copies, with rsync over SSH (read-only on the host, never deleting anything here):
  the package        -> DIR/<UTC time>/   (checked against its SHA256SUMS)
  the run evidence   -> DIR/evidence/     (/srv/lab/artifacts; only new files move)

With --local (on the host itself, as root) it only builds the package and prints
the rsync commands to run on the workstation.

Options:
  --experiment ID  export this experiment's telemetry table too (repeatable)
  --dest DIR       where to put the results here (default ./results/<host>)
  --no-evidence    copy the package only, not /srv/lab/artifacts
  --local          build the package on the host itself and print the copy commands
  -h, --help       show this help

A non-root ssh_user needs passwordless sudo for rsync on the host (as for the
other scripts): the package and the evidence are readable by root only.
EOF_USAGE
}

host="" local=0 dest="" evidence=1 experiments=()
while (($#)); do
	case $1 in
	-h | --help)
		usage
		exit 0
		;;
	--experiment)
		[[ $# -ge 2 ]] || {
			printf 'ERROR: --experiment needs an id (try --help)\n' >&2
			exit 2
		}
		experiments+=("$2")
		shift
		;;
	--dest)
		[[ $# -ge 2 ]] || {
			printf 'ERROR: --dest needs a directory (try --help)\n' >&2
			exit 2
		}
		dest=$2
		shift
		;;
	--no-evidence) evidence=0 ;;
	--local) local=1 ;;
	-*)
		printf 'ERROR: unknown option %s (try --help)\n' "$1" >&2
		exit 2
		;;
	*)
		[[ -z $host ]] || {
			printf 'ERROR: one host only (try --help)\n' >&2
			exit 2
		}
		host=$1
		;;
	esac
	shift
done

# shellcheck source=lib.sh source-path=SCRIPTDIR
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"
LAB_RUNBOOK="docs/DEPLOYMENT.md §0.6 (results), §4.2"
[[ -n $host ]] || lab_usage_error "missing <host>"
for id in "${experiments[@]}"; do
	[[ $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]] || lab_usage_error "'$id' is not an experiment id"
done
if ((local)); then
	[[ -z $dest ]] || lab_usage_error "--dest is for the workstation copy: drop it with --local"
	lab_local_mode
fi
dest=${dest:-results/$host}

lab_step "Read $host from ${LAB_HOSTS_FILE##*/}"
lab_load_host "$host"

lab_step "Package the results on $host"
out=$(lab_remote results.sh package "${experiments[@]}") || lab_fail "packaging failed on $host"
printf '%s\n' "$out"
package=$(sed -n 's/^PACKAGE=//p' <<<"$out" | tail -n 1)
[[ $package =~ ^/[A-Za-z0-9._/-]+/exports/[0-9]{8}T[0-9]{6}Z$ ]] ||
	lab_fail "the host did not name its package"
stamp=${package##*/}

target="$HOST_SSH_USER@$HOST_ADDRESS"
rsync_path=()
[[ $HOST_SSH_USER == root ]] || rsync_path=(--rsync-path="sudo -n rsync")
if ((local)); then
	sudo_part=""
	((${#rsync_path[@]} == 0)) || sudo_part=" --rsync-path='sudo -n rsync'"
	lab_info "OK: $package is ready. On the workstation, run:"
	lab_info "  rsync -a --partial -e 'ssh -p $HOST_SSH_PORT'$sudo_part $target:$package/ ./results/$host/$stamp/"
	lab_info "  rsync -a --partial -e 'ssh -p $HOST_SSH_PORT'$sudo_part $target:/srv/lab/artifacts/ ./results/$host/evidence/"
	lab_info "  (cd ./results/$host/$stamp && sha256sum --check SHA256SUMS)"
	exit 0
fi

lab_require_cmd rsync sha256sum
mkdir -p -- "$dest/$stamp"
ssh_cmd="$LAB_SSH_BIN ${LAB_SSH_OPTS[*]}"
lab_step "Copy the package to $dest/$stamp"
rsync -a --partial -e "$ssh_cmd" "${rsync_path[@]}" "$target:$package/" "$dest/$stamp/"
(cd -- "$dest/$stamp" && sha256sum --check --quiet SHA256SUMS) ||
	lab_fail "the copied package does not match its SHA256SUMS"
copied="the package"
if ((evidence)); then
	lab_step "Copy the run evidence to $dest/evidence"
	mkdir -p -- "$dest/evidence"
	rsync -a --partial -e "$ssh_cmd" "${rsync_path[@]}" "$target:/srv/lab/artifacts/" "$dest/evidence/"
	copied="the package and the evidence"
fi
lab_info "OK: $copied of $host in $dest ($stamp)"
