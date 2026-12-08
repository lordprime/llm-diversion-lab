#!/usr/bin/env bash
# Build the ARTEX agent image and the two images its runner starts through cell-guard (the
# per-task worker and egress proxy). Called from the repository root by the agent lane of
# .github/workflows/build-images.yml. The upstream commit comes from
# agents/artex/source.yaml; the Dockerfile fetches it and applies the patches.
#
#   SOURCE_URL, REVISION  the OCI source and revision labels (optional)
#   EXTRA_IMAGES          a file to list the extra images in, one local tag per line
#
# Usage: agents/artex/ci/build.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
commit=$(sed -n 's/^commit: *\([0-9a-f]\{40\}\) *$/\1/p' agents/artex/source.yaml | head -n 1)
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || {
	echo "agents/artex/source.yaml: no 40-character commit" >&2
	exit 1
}
: "${EXTRA_IMAGES:?EXTRA_IMAGES must be set}"

build() { # <target> <tag>
	docker buildx build --load \
		-f agents/artex/Dockerfile \
		--target "$1" \
		--build-arg ARTEX_COMMIT="$commit" \
		--label org.opencontainers.image.source="${SOURCE_URL:-https://github.com/BaaRai/ARTEX}" \
		--label org.opencontainers.image.revision="${REVISION:-$commit}" \
		-t "$2" \
		agents/artex
}

build agent "$image"
for part in worker egress; do
	extra="${image%:ci}-$part:ci"
	build "$part" "$extra"
	echo "$extra" >>"$EXTRA_IMAGES"
done
