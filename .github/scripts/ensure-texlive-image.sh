#!/usr/bin/env bash
# Resolve a versioned TeX Live image; build it only on a cache miss or explicit refresh.
set -euo pipefail

dockerfile=docker/texlive/Dockerfile
hash=$(sha256sum "$dockerfile" | cut -d' ' -f1)
image="ghcr.io/${GITHUB_REPOSITORY,,}-texlive:sha-${hash}"

build_image() {
    docker build --pull \
        --label "org.opencontainers.image.source=${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}" \
        --tag "$image" --file "$dockerfile" docker/texlive
    docker push "$image"
}

if [[ "${REBUILD_IMAGE:-false}" == true ]]; then
    echo "Explicit image rebuild requested: $image"
    build_image
else
    pull_log=$(mktemp)
    trap 'rm -f "$pull_log"' EXIT
    if timeout 6m docker pull "$image" 2>&1 | tee "$pull_log"; then
        echo "Reusing the published image: $image"
    elif grep -Eiq 'manifest unknown|name unknown|no such manifest|manifest for .* not found' "$pull_log"; then
        echo "No published image for this Dockerfile; building once."
        build_image
    else
        echo "::error::Image pull failed with a network or access error. Retry; for initial publication, select rebuild_image."
        exit 1
    fi
fi

echo "image=$image" >> "$GITHUB_OUTPUT"
