#!/usr/bin/env bash
set -euo pipefail
TAG="${GITHUB_REF_NAME}"
NOTES_FILE="${RUNNER_TEMP}/release-notes.md"

if gh release view "$TAG" > /dev/null 2>&1; then
  echo "Release $TAG already exists, skipping."
  exit 0
fi

gh release create "$TAG" \
  --title "$TAG" \
  --notes-file "$NOTES_FILE"
