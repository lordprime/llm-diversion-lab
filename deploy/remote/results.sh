#!/usr/bin/env bash
# Runs ON THE LAB HOST as root, shipped by lab_remote (deploy/lib.sh) for
# fetch-results.sh.
#
#   package [EXPERIMENT...]  build a results package in exports/<UTC time>/: db.dump
#                            (pg_dump -Fc of the lab database), telemetry-<id>.csv for
#                            each experiment named (labctl export telemetry, and
#                            results-<id>/ from labctl results package where the
#                            release has it), the
#                            release, deployments.jsonl, host.env and the last
#                            self-test, plus SHA256SUMS over them. The last line is
#                            PACKAGE=<path>. The run evidence stays in artifacts/;
#                            fetch-results.sh copies it next to the package.
#
# Nothing here reads a secret: lab.env only feeds compose its variables, and no key
# file is copied. Everything written is root-only (0700 / 0600).
set -Eeuo pipefail

# LAB_ROOT is for the test suite only; on a host it is never set.
LAB=${LAB_ROOT:-/srv/lab}
ENV_FILE=$LAB/secrets/lab.env
COMPOSE_REL=deploy/compose/control-plane.yml
TAG_RE='^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$'
EXPERIMENT_RE='^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$'

die() {
	printf 'ERROR: %s\n' "$*" >&2
	exit 1
}

cmd_package() {
	local tag stamp pkg exp file
	for exp in "$@"; do
		[[ $exp =~ $EXPERIMENT_RE ]] || die "not an experiment id: $exp"
	done
	[[ -L $LAB/current ]] || die "no release is deployed (deploy/release.sh first)"
	tag=$(readlink -f -- "$LAB/current")
	tag=${tag##*/}
	[[ $tag =~ $TAG_RE ]] || die "$LAB/current is not a release tree"
	command -v labctl >/dev/null 2>&1 || die "labctl is not installed (deploy a release first)"

	stamp=$(date -u +%Y%m%dT%H%M%SZ)
	[[ -d $LAB/exports ]] || mkdir -m 0700 "$LAB/exports"
	pkg=$LAB/exports/$stamp
	mkdir -m 0700 "$pkg" || die "$pkg exists already: try again in a second"
	# A half-built package is removed, so a later fetch never copies one.
	# shellcheck disable=SC2064 # expand $pkg now: it is local to this function
	trap "rm -rf '$pkg'" EXIT
	umask 077

	echo "packaging results of release $tag into $pkg"
	# shellcheck disable=SC2016 # expanded inside the db container, not here
	LAB_RELEASE_TAG=$tag docker compose --project-name lab --env-file "$ENV_FILE" \
		-f "$LAB/current/$COMPOSE_REL" exec -T db \
		sh -c 'pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB"' </dev/null >"$pkg/db.dump" ||
		die "pg_dump of the lab database failed (is the control plane up? status.sh)"
	[[ -s $pkg/db.dump ]] || die "pg_dump wrote nothing"
	for exp in "$@"; do
		labctl export telemetry --experiment "$exp" --format csv >"$pkg/telemetry-$exp.csv" ||
			die "labctl export telemetry --experiment $exp failed"
		# The full results package of the results spec (runs.csv, calls.csv, summary.md...)
		# comes with M3 Task 8; a release without it still gets the telemetry table.
		if labctl results package --help >/dev/null 2>&1; then
			labctl results package --campaign "$exp" --out "$pkg/results-$exp" ||
				die "labctl results package --campaign $exp failed"
		fi
	done
	cp -- "$LAB/current/RELEASE" "$pkg/RELEASE"
	for file in deployments.jsonl host.env state/selftest.json; do
		[[ ! -f $LAB/$file ]] || cp -- "$LAB/$file" "$pkg/${file##*/}"
	done
	(cd "$pkg" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum -- >"$LAB/exports/.sums.$stamp" &&
		mv -- "$LAB/exports/.sums.$stamp" SHA256SUMS)
	trap - EXIT
	echo "PACKAGE=$pkg"
}

sub=${1:-}
shift || true
case $sub in
package) cmd_package "$@" ;;
*) die "usage: results.sh package [EXPERIMENT...]" ;;
esac
