#!/usr/bin/env bash
set -euo pipefail
VERSION="${GITHUB_REF_NAME#v}"
NOTES_FILE="${RUNNER_TEMP}/release-notes.md"

# Extract the section between ## [$VERSION] and the next ## [
BODY=$(awk -v ver="$VERSION" '
  /^## \[/ {
    if (found) exit
    if ($0 ~ "\\[" ver "\\]") { found=1; next }
  }
  found { print }
' CHANGELOG.md)

if [ -z "$BODY" ]; then
  echo "::warning::No CHANGELOG.md section found for $VERSION, using fallback"
  BODY="Release $VERSION"
fi

printf '%s\n' "$BODY" > "$NOTES_FILE"
