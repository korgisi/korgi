#!/usr/bin/env bash
set -euo pipefail

# Tear down the temporary Fly.io App Store review demo server.
# Note: Remember to also drop/wipe the throwaway Postgres database and S3 prefix
# if they are not shared with a dedicated ephemeral store.

APP_NAME="${APP_NAME:-korgi-review-demo}"

if ! command -v flyctl >/dev/null 2>&1; then
  echo "Error: flyctl is not installed." >&2
  exit 1
fi

echo "==> Destroying Fly app '${APP_NAME}'..."
flyctl apps destroy "${APP_NAME}" --yes
echo "==> '${APP_NAME}' destroyed."
