#!/usr/bin/env bash
# Installed as /usr/local/sbin/lab-campaign by the lab role; run by
# lab-campaign@<id>.service. Waits for the control plane, then hands over to the
# campaign runner: `labctl campaign run --resume <id>` (M3 Task 7), which resumes the
# campaign from the database and exits 0 once every run is done.
#
# Exit codes: 2 bad campaign id, 3 labctl or its campaign command is missing (the
# unit does not restart on either), 4 the Collector did not come up (it does).
set -Eeuo pipefail

id=${1:-}
collector=${LAB_COLLECTOR_URL:-http://127.0.0.1:8100}
wait_tries=${LAB_COLLECTOR_WAIT_TRIES:-60}

if [[ $# -ne 1 || ! $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; then
	echo "usage: lab-campaign <campaign id> (letters, digits, '.', '_' or '-', at most 64)" >&2
	exit 2
fi
if ! command -v labctl >/dev/null 2>&1; then
	echo "labctl is not installed: deploy a release first (deploy/release.sh)" >&2
	exit 3
fi
if ! labctl campaign --help >/dev/null 2>&1; then
	echo "this release's labctl has no 'campaign' command yet (it comes with M3 Task 7)" >&2
	exit 3
fi

# After a reboot Docker restarts the control plane on its own; the runner needs it.
tries=0
until curl --silent --fail --max-time 4 --output /dev/null "$collector/readyz"; do
	tries=$((tries + 1))
	if ((tries >= wait_tries)); then
		echo "the Collector at $collector is not ready; is the control plane up? (status.sh)" >&2
		exit 4
	fi
	sleep 5
done

echo "starting campaign $id"
exec labctl campaign run --resume "$id"
