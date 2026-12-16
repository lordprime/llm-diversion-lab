#!/usr/bin/env bash
# Deploy a tagged release to a lab host, with automatic rollback (DEPLOYMENT §4.2).
set -Eeuo pipefail

usage() {
	cat <<'EOF'
Usage: deploy/release.sh <host> --tag vX.Y.Z[-suffix] [--local] [--allow-build] [--campaign FILE] [--quick-selftest | --skip-selftest]
       deploy/release.sh --bundle --tag vX.Y.Z[-suffix] [--out DIR]

Deploys the git tag to /srv/lab/releases/<tag> on <host> and makes it current
(over SSH, or with --local on the host itself, from a checkout there):
 1. refuse if this git tree is dirty or the tag does not exist, or if its
    images.lock does not pin every image the chosen self-test starts (and, with
    --campaign FILE, every agent and target image that campaign file uses);
 2. refuse if run cells are in flight (containers labelled lab.run_id);
 3. `git archive` the tag and copy it over SSH, verified by SHA-256;
 4. pull every image in the tag's deploy/images.lock by digest, and the
    control-plane images (deploy/compose/control-plane.yml), which must all be
    pinned by digest (unless --allow-build); install labctl for the tag into
    its own venv (/usr/local/bin/labctl follows `current`);
 5. if the release has a `migrate` service: stop the app services (the database
    keeps running), pg_dump, then `compose run --rm --no-deps migrate`;
 6. swap the `current` symlink and restart the control plane (compose up --wait);
    on a GPU host (gpu: true) that includes the model server, Ollama
    (deploy/compose/models.yml), which stays up while the app services restart;
 7. `labctl selftest` (every target; `--quick-selftest`: DVGA only) if labctl
    is installed;
 8. on any failure in 5-7: stop the app services, restore the dump, swap
    `current` back, start the previous release, exit non-zero;
 9. record the deployment in /srv/lab/deployments.jsonl.

Re-deploying a tag that is already on the host reuses it; a tag that now points
at a different commit is refused.

--bundle makes no deployment: after the same checks as step 1 it writes the tag as
a git bundle, lab-<tag>.bundle, and its SHA-256 (lab-<tag>.bundle.sha256), for a
host that cannot reach GitHub. Copy both to the host, check the sum, then
`git clone --branch <tag> lab-<tag>.bundle lab` gives a checkout to run
bootstrap.sh, secrets.sh and release.sh --local from.

Options:
  --tag TAG        the release tag (required)
  --local          run on the host itself, as root (sudo deploy/release.sh <host> --local ...)
  --bundle         write lab-<tag>.bundle instead of deploying (no <host>)
  --out DIR        where --bundle writes (default: the current directory)
  --allow-build    let compose build images on the host (fallback only: images
                   are normally built in CI and pulled)
  --campaign FILE  also require images.lock to pin the agent images (agent-<name>)
                   and target images of this campaign file, a path inside the tag
                   (e.g. experiments/smoke-anthropic.yaml); a release that lacks
                   one is refused before anything changes
  --quick-selftest run the quick self-test (DVGA pair only) instead of the full
                   one (every target; Juice Shop resets restart its container,
                   so the full self-test takes several minutes)
  --skip-selftest  do not run the self-test (emergencies only)
  --drain          not available in M0 (there is no queue to pause yet)
  -h, --help       show this help
EOF
}

host="" tag="" local=0 bundle=0 out_dir=. allow_build=0 selftest=1 selftest_mode=full campaign=
while (($#)); do
	case $1 in
	-h | --help)
		usage
		exit 0
		;;
	--tag)
		[[ $# -ge 2 ]] || {
			printf 'ERROR: --tag needs a value (try --help)\n' >&2
			exit 2
		}
		tag=$2
		shift
		;;
	--local) local=1 ;;
	--bundle) bundle=1 ;;
	--out)
		[[ $# -ge 2 ]] || {
			printf 'ERROR: --out needs a directory (try --help)\n' >&2
			exit 2
		}
		out_dir=$2
		shift
		;;
	--allow-build) allow_build=1 ;;
	--campaign)
		[[ $# -ge 2 ]] || {
			printf 'ERROR: --campaign needs a campaign file (try --help)\n' >&2
			exit 2
		}
		campaign=$2
		shift
		;;
	--quick-selftest) selftest_mode=quick ;;
	--skip-selftest) selftest=0 ;;
	--drain)
		printf 'ERROR: --drain is not available in M0: stop the runner by hand, then deploy\n' >&2
		exit 2
		;;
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
LAB_RUNBOOK="docs/DEPLOYMENT.md §4.2 (release.sh), §0.6 (CISPA VM), §5 (operating rules)"
if ((bundle)); then
	[[ -z $host ]] || lab_usage_error "--bundle deploys nothing: drop <host>"
	((! local)) || lab_usage_error "--bundle and --local do not go together"
	[[ -d $out_dir && -w $out_dir ]] || lab_usage_error "--out $out_dir is not a writable directory"
else
	[[ -n $host ]] || lab_usage_error "missing <host>"
fi
[[ -n $tag ]] || lab_usage_error "missing --tag vX.Y.Z"
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] ||
	lab_usage_error "'$tag' is not a release tag (vX.Y.Z or vX.Y.Z-suffix)"
((local)) && lab_local_mode

# With --local, root (sudo) reads a checkout its sudo user owns: safe.directory lets
# it, and --no-optional-locks keeps `git status` from rewriting the index as root.
git_() { git --no-optional-locks -c safe.directory="$LAB_REPO_ROOT" -C "$LAB_REPO_ROOT" "$@"; }

lab_step "Check the git tree"
[[ -z $(git_ status --porcelain) ]] ||
	lab_fail "the working tree is dirty: commit or stash first (git status)"
commit=$(git_ rev-parse -q --verify "refs/tags/$tag^{commit}") ||
	lab_fail "tag $tag does not exist (git tag -l; git fetch --tags)"
for path in deploy/compose/control-plane.yml deploy/images.lock; do
	git_ cat-file -e "$commit:$path" 2>/dev/null || lab_fail "$tag has no $path"
done
who=$(git_ config user.name 2>/dev/null || id -un)
# On the host itself (sudo), the person is the sudo user, not root.
if ((local)) && [[ -n ${SUDO_USER:-} ]]; then
	who=$SUDO_USER@$(hostname -s 2>/dev/null || echo host)
fi
who=${who//[^A-Za-z0-9._@-]/_}

# images.lock -> image@sha256:digest refs (validated; the host checks them again).
read -r -d '' IMAGES_PY <<'PY' || true
import re, sys

import yaml

doc = yaml.safe_load(sys.stdin)
entries = doc.get("images") if isinstance(doc, dict) else None
if not isinstance(entries, list):
    sys.exit("images.lock: expected a top-level 'images' list")
for entry in entries:
    ref = f"{entry.get('image', '')}@{entry.get('digest', '')}"
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/:-]*@sha256:[0-9a-f]{64}", ref):
        sys.exit(f"images.lock: entry {entry.get('name')!r} has no pinned image@digest")
    print(ref)
PY
images=$(git_ show "$commit:deploy/images.lock" | lab_python -c "$IMAGES_PY") ||
	lab_fail "deploy/images.lock in $tag is not usable"
[[ -n $images ]] || lab_fail "deploy/images.lock in $tag lists no images"
mapfile -t image_refs <<<"$images"

# The images the chosen self-test starts, from the release's own self-test experiment
# (its targets; quick mode keeps the first, as labctl does) and each target's cell file
# (x-lab cell_image and target_image). Prints the ones images.lock does not pin.
read -r -d '' SELFTEST_IMAGES_PY <<'PY' || true
import subprocess, sys

import yaml

repo, commit, mode = sys.argv[1:4]
campaign = sys.argv[4] if len(sys.argv) > 4 else ""


def show(path):
    done = subprocess.run(
        ["git", "-c", f"safe.directory={repo}", "-C", repo, "show", f"{commit}:{path}"],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        sys.exit(f"{path} is missing from the release")
    return yaml.safe_load(done.stdout)


try:
    needed = []
    targets = []
    if mode != "none":
        targets = [t["name"] for t in show("experiments/selftest.yaml")["targets"]]
        if mode == "quick":
            targets = targets[:1]
    for target in targets:
        meta = show(f"deploy/compose/cell.{target}.yml")["x-lab"]
        for name in (meta["cell_image"], meta["target_image"]):
            if name not in needed:
                needed.append(name)
    if campaign:
        # the agents' images are named agent-<agent>; the scripted agent lives in the cell
        # image. A campaign's targets come from its own file.
        file = show(campaign)
        agents = file["agents"]
        if not isinstance(agents, list) or not all(isinstance(a, str) for a in agents):
            sys.exit(f"{campaign}: agents must be a list of names")
        for agent in agents:
            if agent != "scripted" and f"agent-{agent}" not in needed:
                needed.append(f"agent-{agent}")
        for target in file["targets"]:
            meta = show(f"deploy/compose/cell.{target['name']}.yml")["x-lab"]
            for name in (meta["cell_image"], meta["target_image"]):
                if name not in needed:
                    needed.append(name)
    pinned = {entry.get("name") for entry in show("deploy/images.lock")["images"]}
except (KeyError, TypeError, yaml.YAMLError) as exc:
    sys.exit(f"cannot work out the self-test's images: {exc!r}")
if not needed:
    sys.exit("the self-test experiment and the campaign file list no images")
print(" ".join(name for name in needed if name not in pinned))
PY
[[ -z $campaign || $campaign =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*\.ya?ml$ && $campaign != *..* ]] ||
	lab_usage_error "--campaign wants a .yaml path inside the tag (no '..')"
if ((selftest)) || [[ -n $campaign ]]; then
	check_mode=$selftest_mode
	((selftest)) || check_mode=none
	what="the $selftest_mode self-test"
	((selftest)) || what="the campaign file"
	[[ -z $campaign ]] || ((! selftest)) || what="the $selftest_mode self-test and the campaign file"
	missing=$(lab_python -c "$SELFTEST_IMAGES_PY" "$LAB_REPO_ROOT" "$commit" "$check_mode" "$campaign") ||
		lab_fail "cannot check the images $what needs in $tag"
	[[ -z $missing ]] || lab_fail "$what needs $missing pinned in deploy/images.lock of $tag; \
pin them (build-images workflow, then images.lock) or deploy with --quick-selftest (DVGA only)"
fi

if ((bundle)); then
	lab_step "Write the bundle for $tag"
	file=$out_dir/lab-$tag.bundle
	git_ bundle create --quiet "$file" "refs/tags/$tag"
	git_ bundle verify --quiet "$file" >/dev/null
	(cd "$out_dir" && sha256sum "lab-$tag.bundle" >"lab-$tag.bundle.sha256")
	lab_info "OK: $file (${commit:0:12}) and its .sha256. On the host:"
	lab_info "  sha256sum --check lab-$tag.bundle.sha256 && git clone --branch $tag lab-$tag.bundle lab"
	exit 0
fi

lab_load_host "$host"
# A GPU host runs Ollama from the release: a tag without its compose file is refused.
if [[ $HOST_GPU == true ]]; then
	git_ cat-file -e "$commit:deploy/compose/models.yml" 2>/dev/null ||
		lab_fail "$host is a GPU host (gpu: true) but $tag has no deploy/compose/models.yml"
fi

# The model server image is pulled only where it runs (a GPU host), not on CT 111.
if [[ $HOST_GPU != true ]]; then
	kept=()
	for ref in "${image_refs[@]}"; do
		[[ $ref == docker.io/ollama/ollama@* ]] || kept+=("$ref")
	done
	image_refs=("${kept[@]+"${kept[@]}"}")
fi

lab_step "Preflight on $host"
rc=0
lab_remote release.sh preflight || rc=$?
case $rc in
0) ;;
4) lab_fail "an experiment is running on $host; wait for it to finish (no deploys mid-experiment)" ;;
*) lab_fail "preflight failed on $host (exit $rc)" ;;
esac

lab_step "Copy $tag ($commit) to $host"
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
git_ archive --format=tar -o "$workdir/release.tar" "$commit"
sha=$(sha256sum "$workdir/release.tar" | cut -d' ' -f1)
lab_remote_stdin release.sh receive "$tag" "$sha" "$commit" "$who" <"$workdir/release.tar"

lab_step "Pull pinned images on $host"
lab_remote release.sh pull "${image_refs[@]}"
build_arg=()
((allow_build)) && build_arg=(allow-build)
lab_remote release.sh compose-pull "$tag" "${build_arg[@]}"

# Before anything changes: a release whose labctl cannot be installed is refused.
lab_step "Install labctl for $tag on $host"
lab_remote release.sh labctl "$tag"

rollback() {
	lab_warn "$1: rolling back $host"
	LAB_STEP="Roll back $host"
	if lab_remote release.sh rollback; then
		lab_remote release.sh record "$tag" "$commit" "$who" rolled-back ||
			lab_warn "the rollback worked but could not be recorded in deployments.jsonl"
		lab_fail "$1; $host was rolled back to the previous release"
	fi
	lab_fail "$1; THE ROLLBACK ALSO FAILED: check $host by hand (status.sh)"
}

lab_step "Record the rollback target on $host"
lab_remote release.sh begin "$tag"

lab_step "Migrate the database on $host"
lab_remote release.sh migrate "$tag" || rollback "migrations failed"

lab_step "Activate $tag on $host"
lab_remote release.sh activate "$tag" "${build_arg[@]}" || rollback "the control plane did not come up"

selftest_result="skipped"
if ((selftest)); then
	lab_step "Self-test ($selftest_mode) on $host"
	rc=0
	lab_remote release.sh selftest "$selftest_mode" || rc=$?
	case $rc in
	0) selftest_result="passed ($selftest_mode)" ;;
	3)
		lab_warn "labctl is not installed on $host; self-test skipped"
		selftest_result="not available"
		;;
	*) rollback "the $selftest_mode self-test failed (exit $rc)" ;;
	esac
fi

lab_step "Record the deployment"
lab_remote release.sh record "$tag" "$commit" "$who" ok

lab_info "OK: $host now runs $tag (${commit:0:12}), self-test $selftest_result"
