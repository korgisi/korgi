#!/usr/bin/env bash
set -euo pipefail

# Spin up an on-demand Korgi demo server on Fly.io for Apple App Store Review.
# Required environment variables:
#   OPENROUTER_API_KEY
#   DATABASE_URL          (dedicated/throwaway Postgres database for review)
#   S3_BUCKET
#   S3_ACCESS_KEY_ID
#   S3_SECRET_ACCESS_KEY
# Optional environment variables:
#   APP_NAME              (default: korgi-review-demo)
#   ADMIN_USERNAME        (default: reviewer)
#   ADMIN_PASSWORD        (default: randomly generated)
#   SECRET_KEY            (optional; reused from existing Fly app or generated once)
#   S3_ENDPOINT           (e.g. Cloudflare R2 endpoint; omit for AWS S3)
#   S3_REGION             (default: auto when S3_ENDPOINT is set, us-east-1 for AWS S3)
#   S3_FORCE_PATH_STYLE   (default: false)
#   PUSH_RELAY_URL        (e.g. https://push.korgi.si; omit to disable push)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FLY_CONFIG="${SCRIPT_DIR}/fly.toml"

APP_NAME="${APP_NAME:-korgi-review-demo}"
ADMIN_USERNAME="${ADMIN_USERNAME:-reviewer}"
ADMIN_PASSWORD="${ADMIN_PASSWORD:-$(openssl rand -base64 18 | tr -dc 'A-Za-z0-9' | head -c 20)}"
if [ -z "${S3_REGION:-}" ]; then
  if [ -n "${S3_ENDPOINT:-}" ]; then
    S3_REGION="auto"
  else
    S3_REGION="us-east-1"
  fi
fi
S3_FORCE_PATH_STYLE="${S3_FORCE_PATH_STYLE:-false}"
PUBLIC_URL="https://${APP_NAME}.fly.dev"

required_vars=(
  OPENROUTER_API_KEY
  DATABASE_URL
  S3_BUCKET
  S3_ACCESS_KEY_ID
  S3_SECRET_ACCESS_KEY
)

for var in "${required_vars[@]}"; do
  if [ -z "${!var:-}" ]; then
    echo "Error: required environment variable ${var} is not set." >&2
    exit 1
  fi
done

if ! command -v flyctl >/dev/null 2>&1; then
  echo "Error: flyctl is not installed. Install with: brew install flyctl" >&2
  exit 1
fi

echo "==> Ensuring Fly app '${APP_NAME}' exists..."
app_existed=true
if ! flyctl status --app "${APP_NAME}" >/dev/null 2>&1; then
  flyctl apps create "${APP_NAME}"
  app_existed=false
fi

secret_args=(
  "OPENROUTER_API_KEY=${OPENROUTER_API_KEY}"
  "DATABASE_URL=${DATABASE_URL}"
  "ADMIN_USERNAME=${ADMIN_USERNAME}"
  "ADMIN_PASSWORD=${ADMIN_PASSWORD}"
  "PUBLIC_URL=${PUBLIC_URL}"
  "S3_BUCKET=${S3_BUCKET}"
  "S3_ACCESS_KEY_ID=${S3_ACCESS_KEY_ID}"
  "S3_SECRET_ACCESS_KEY=${S3_SECRET_ACCESS_KEY}"
  "S3_REGION=${S3_REGION}"
  "S3_FORCE_PATH_STYLE=${S3_FORCE_PATH_STYLE}"
)

if [ -n "${SECRET_KEY:-}" ]; then
  secret_args+=("SECRET_KEY=${SECRET_KEY}")
elif [ "${app_existed}" = false ]; then
  secret_args+=("SECRET_KEY=$(openssl rand -hex 32)")
else
  existing_secrets="$(flyctl secrets list --app "${APP_NAME}" | awk 'NR>1 {print $1}')"
  if ! printf '%s\n' "${existing_secrets}" | grep -qx "SECRET_KEY"; then
    secret_args+=("SECRET_KEY=$(openssl rand -hex 32)")
  fi
fi

if [ -n "${S3_ENDPOINT:-}" ]; then
  secret_args+=("S3_ENDPOINT=${S3_ENDPOINT}")
fi

if [ -n "${PUSH_RELAY_URL:-}" ]; then
  PUSH_RELAY_SECRET="${PUSH_RELAY_SECRET:-$(openssl rand -hex 32)}"
  secret_args+=(
    "PUSH_RELAY_URL=${PUSH_RELAY_URL}"
    "PUSH_RELAY_SECRET=${PUSH_RELAY_SECRET}"
  )
fi

echo "==> Staging secrets on '${APP_NAME}'..."
flyctl secrets set --app "${APP_NAME}" --stage "${secret_args[@]}" >/dev/null

echo "==> Deploying Korgi review demo server..."
cd "${REPO_ROOT}"
flyctl deploy \
  --config "${FLY_CONFIG}" \
  --app "${APP_NAME}" \
  --remote-only \
  --ha=false

echo "==> Verifying ${PUBLIC_URL}/healthz..."
curl -fsS "${PUBLIC_URL}/healthz" >/dev/null

cat <<EOF

===============================================================================
Korgi App Store Review Demo Server is LIVE
===============================================================================
Server URL: ${PUBLIC_URL}
Username:   ${ADMIN_USERNAME}
Password:   ${ADMIN_PASSWORD}

Copy into App Store Connect -> App Review Information -> Notes:
-------------------------------------------------------------------------------
Korgi is an open-source native iOS client for a self-hosted personal AI agent
server (https://github.com/korgisi/korgi). Users normally deploy and connect
to their own server.

For App Store review, we have provisioned a temporary demo Korgi server:
  Server URL: ${PUBLIC_URL}
  Username:   ${ADMIN_USERNAME}
  Password:   ${ADMIN_PASSWORD}

Steps to test:
1. Launch Korgi and enter the Server URL above, then tap Continue.
2. Sign in with the Username and Password above.
3. Start a new chat and send any message to verify streaming AI responses,
   bots/persona settings, and optional attachments.
-------------------------------------------------------------------------------

Tear down immediately after Apple approves the build:
  APP_NAME=${APP_NAME} ./deploy/review-demo/down.sh
===============================================================================
EOF
