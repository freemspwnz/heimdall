#!/usr/bin/env bash
set -euo pipefail
# metadata may list multiple tags; take the first
FIRST_IMAGE=$(echo "$IMAGE" | head -n1)
docker image inspect "$FIRST_IMAGE" >/dev/null

docker run --rm "$FIRST_IMAGE" --help
docker run --rm --entrypoint python "$FIRST_IMAGE" -c "import heimdall"

if [ "$TARGET" = "full" ]; then
  docker run --rm --entrypoint python "$FIRST_IMAGE" -c "import sentence_transformers"
fi
