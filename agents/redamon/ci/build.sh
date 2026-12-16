#!/usr/bin/env bash
# Build the RedAmon images. Called from the repository root by
# .github/workflows/build-images.yml. The upstream commit comes from source.yaml, so the
# images always build what the capability sheet describes.
#
#   <image>                                the driver (the cell's agent service)
#   <image>-agent:ci, <image>-webapp:ci    upstream's agentic/ and webapp/ images, from
#                                          the patched tree
#   <image>-neo4j:ci                       neo4j with APOC baked in (images/neo4j.Dockerfile)
#   <image>-kali-standin-smoke-only:ci     the CI stand-in for the Kali sandbox
#
# (<image> without its :ci.) Upstream's agent and webapp Dockerfiles name floating base
# tags; each is replaced by the digest in source.yaml (agent_base, webapp_base) through a
# named build context, so a rebuild starts from the same base. Each extra image is listed in the file $EXTRA_IMAGES, as
# the lane asks; ci/push_extra names the ones pushed. The real Kali sandbox
# (mcp/kali-sandbox, tens of GB) is built and digest-pinned on the lab host (M2 Task 7),
# never here. Postgres is upstream's image, pinned in source.yaml.
#
#   SOURCE_URL, REVISION   optional OCI source and revision labels
#
# Usage: agents/redamon/ci/build.sh <local image name>
set -euo pipefail
[ $# -eq 1 ] || {
	echo "usage: $0 <local image name>" >&2
	exit 2
}
image=$1
dir=agents/redamon
commit=$(sed -n 's/^commit: *\([0-9a-f]\{40\}\) *$/\1/p' "$dir/source.yaml")
[ -n "$commit" ] || {
	echo "$dir/source.yaml: no full 40-character commit" >&2
	exit 1
}
# a base pinned by digest in source.yaml, or no build
base() {
	local pin
	pin=$(sed -n "s/^$1: *\([^ ]*@sha256:[0-9a-f]\{64\}\) *\$/\1/p" "$dir/source.yaml")
	[ -n "$pin" ] || {
		echo "$dir/source.yaml: no digest-pinned $1" >&2
		exit 1
	}
	echo "$pin"
}
agent_base=$(base agent_base)
webapp_base=$(base webapp_base)
[ -n "${EXTRA_IMAGES:-}" ] || {
	echo "EXTRA_IMAGES is not set (the file the extra images are listed in)" >&2
	exit 2
}
name=${image%:ci}
labels=()
[ -z "${SOURCE_URL:-}" ] || labels+=(--label "org.opencontainers.image.source=$SOURCE_URL")
[ -z "${REVISION:-}" ] || labels+=(--label "org.opencontainers.image.revision=$REVISION")

# the driver, and the patched upstream tree from its `tree` stage
docker buildx build --load -f agents/redamon/Dockerfile --build-arg REDAMON_COMMIT="$commit" \
	"${labels[@]}" -t "$image" .
tree=$(mktemp -d)
trap 'rm -rf "$tree"' EXIT
docker buildx build -f agents/redamon/Dockerfile --build-arg REDAMON_COMMIT="$commit" \
	--target tree --output "type=local,dest=$tree" .
src=$tree/redamon

# SKIP_KB=true: the knowledge base is off in every run (KB_ENABLED=false), so its
# models are never downloaded into the image
docker buildx build --load -f "$src/agentic/Dockerfile" --build-arg SKIP_KB=true \
	--build-context "python:3.11-slim=docker-image://$agent_base" \
	"${labels[@]}" -t "$name-agent:ci" "$src"
docker buildx build --load --build-arg REDAMON_VERSION=7.9.0 \
	--build-context "node:22-slim=docker-image://$webapp_base" \
	"${labels[@]}" -t "$name-webapp:ci" "$src/webapp"
docker buildx build --load -f "$dir/images/neo4j.Dockerfile" \
	"${labels[@]}" -t "$name-neo4j:ci" "$dir/images"
docker buildx build --load -f "$dir/images/kali-standin.Dockerfile" \
	"${labels[@]}" -t "$name-kali-standin-smoke-only:ci" "$src/mcp"
for part in agent webapp neo4j kali-standin-smoke-only; do
	echo "$name-$part:ci" >>"$EXTRA_IMAGES"
done
