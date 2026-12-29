#!/usr/bin/env bash
set -euo pipefail

makefile="${1:-Makefile}"

grep -E '^[a-zA-Z0-9_-]+:.*?##' "$makefile" | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $1, $2}'
