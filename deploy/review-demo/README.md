# App Store Review Demo Server

On-demand Fly.io setup for spinning up a temporary Korgi server during Apple App Store review and tearing it down immediately once the build is approved.

## Prerequisites

- [Fly.io CLI](https://fly.io/docs/flyctl/install/) (`flyctl auth login`)
- A dedicated **OpenRouter API key** with a low spend cap (e.g. $5)
- A throwaway Postgres database URL (`DATABASE_URL`)
- An S3-compatible bucket (e.g. Cloudflare R2 or AWS S3) for demo attachments

## Spin up

```bash
export OPENROUTER_API_KEY="sk-or-..."
export DATABASE_URL="postgresql://..."
export S3_BUCKET="korgi-review-demo"
export S3_ACCESS_KEY_ID="..."
export S3_SECRET_ACCESS_KEY="..."
export S3_ENDPOINT="https://<account>.r2.cloudflarestorage.com"  # omit for AWS S3
# export S3_REGION="eu-central-1"                                # optional: defaults to auto with S3_ENDPOINT, us-east-1 for AWS S3
export PUSH_RELAY_URL="https://push.korgi.si"                    # optional

./deploy/review-demo/up.sh
```

`up.sh` deploys a single-machine instance with tight per-run cost/step limits (`RUN_MAX_COST_USD=0.25`, `RUN_MAX_STEPS=12`), generates a random password for the `reviewer` account, verifies `/healthz`, and prints the ready-to-paste **App Store Review Notes** block. Do not pre-configure real MCP credentials or personal secrets on the shared demo instance.

## Tear down

Once Apple approves the release:

```bash
./deploy/review-demo/down.sh
```

Then revoke the review OpenRouter API key and wipe/drop the throwaway Postgres database and demo S3 objects.

## App Store Connect Reference

- **Privacy Policy URL:** `https://korgi.si/privacy`
- **Terms of Use URL:** `https://korgi.si/terms`
- **Support URL:** `https://korgi.si/support`
- **App Privacy Nutrition Label:**
  - **Data Not Linked to You → Identifiers → Device ID → App Functionality** (ephemeral APNs device token relayed in-memory through `push.korgi.si` when push notifications are enabled; never stored).
  - Chats, memories, and encrypted credentials are stored in the user's configured Postgres database; uploaded and generated attachments are stored in the user's configured S3-compatible bucket (e.g. Cloudflare R2 or AWS S3); prompt content and referenced attachment URLs are sent to the user's configured model provider (OpenRouter) and any remote MCP servers they enable. None of this data passes through Korgi-operated servers.
