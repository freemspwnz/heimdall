#!/usr/bin/env bash
set -euo pipefail
FIRST_IMAGE=$(echo "$IMAGE" | head -n1)
docker pull "$FIRST_IMAGE"
