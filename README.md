# Korgi

[![As seen on Open Source Alternatives](https://www.opensourcealternatives.to/badge-osa.svg)](https://www.opensourcealternatives.to)

A self-hosted, single-user personal AI agent with native mobile clients. One Python service runs the `/api/v1` HTTP API, agent step loop, MCP integrations, and Postgres-backed background jobs — bring your own OpenRouter key, Postgres, and S3-compatible storage.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for system design and layer boundaries.

## Repositories

| Repository | Purpose |
|---|---|
| [`korgisi/korgi`](https://github.com/korgisi/korgi) | Self-hosted agent server, Docker Compose stack, and deployment templates (this repo) |
| [`korgisi/push-relay`](https://github.com/korgisi/push-relay) | Stateless APNs push relay hosted at `push.korgi.si` (no database, no payload logging) |
| [`korgisi/website`](https://github.com/korgisi/website) | Static marketing site, legal pages, and iOS universal links (`korgi.si`) |
| [`korgisi/korgi-ios`](https://github.com/korgisi/korgi-ios) | Native iOS app |

## Features

Single-process Python 3.12 ([FastAPI](https://fastapi.tiangolo.com) + [Pydantic AI](https://ai.pydantic.dev/)) service with a Postgres-backed job queue ([Procrastinate](https://procrastinate.readthedocs.io)) in the same process — no Redis required:

- **`/api/v1` HTTP API & OpenAPI** (`/api/v1/openapi.json`) with single-user env bootstrap, argon2 passwords, and opaque bearer sessions.
- **BYOK OpenRouter** model selection, per-run usage and cost tracking (for display, never billed).
- **Resilient agent step loop**: in-process asyncio runs streamed over SSE (surviving disconnects and reconnects), per-step Postgres persistence, crash recovery & resume, configurable step/token/cost/time limits, doom-loop detection, tool-error repair, context pruning & in-loop compaction, and message steering/queueing.
- **Human in the loop**: `question` tool pausing runs in `waiting_input` and resuming on answer, plus cut-off confirmation for non-read-only MCP calls.
- **MCP servers**: user-configured remote `streamable_http` MCP servers (custom headers or OAuth 2.1), with credentials encrypted at rest using `SECRET_KEY`.
- **Persistent agent**: editable persona, cross-chat user memory, cross-chat search, per-chat todos, sub-agents (`task` tool), and scheduled follow-ups / daily maintenance via Postgres-backed Procrastinate.
- **Optional encrypted push notifications**: delivered via the stateless [`korgisi/push-relay`](https://github.com/korgisi/push-relay) service (`push.korgi.si`) with optional end-to-end encrypted previews.

## Self-Hosting with Docker

Prebuilt multi-arch (`linux/amd64`, `linux/arm64`) images are published to GitHub Container Registry by `.github/workflows/docker-publish.yml` on version tags (`v*`):

- `ghcr.io/korgisi/korgi:latest` (latest stable release, plus semver tags `X.Y.Z`, `X.Y`, `X`)

### Quick start (Docker Compose)

```bash
cp .env.example .env
# Edit .env: set OPENROUTER_API_KEY, SECRET_KEY (`openssl rand -hex 32`),
# ADMIN_USERNAME / ADMIN_PASSWORD, POSTGRES_PASSWORD, and your S3 settings.

# With external S3 storage (Cloudflare R2, AWS S3, Backblaze B2):
docker compose up -d

# Or with bundled S3-compatible storage (Silo, a MinIO fork):
# Set S3_SECRET_ACCESS_KEY (at least 8 chars) and set S3_PUBLIC_ENDPOINT in .env
# to a URL your phone can reach (e.g. https://s3.example.com or
# http://<your-server-lan-ip>:9000 — not localhost or http://s3:9000).
docker compose --profile s3 up -d
```

Check health:

```bash
curl http://localhost:8080/healthz
curl http://localhost:8080/api/v1/server
```

Put a TLS reverse proxy (Caddy, Nginx, Traefik, or Cloudflare Tunnel) in front of port `8080` for HTTPS access from outside your local network, then connect from the app with your server URL and `ADMIN_USERNAME` / `ADMIN_PASSWORD`.

### Standalone container

```bash
docker run -d \
  --name korgi \
  --restart unless-stopped \
  --stop-timeout 60 \
  -p 8080:8080 \
  --env-file .env \
  ghcr.io/korgisi/korgi:latest
```

For standalone runs, set `DATABASE_URL` in `.env` to a Postgres instance reachable from inside the container and set `S3_ENDPOINT` to a reachable S3 endpoint (or leave unset for AWS S3). Run a single server instance: live run streams are fanned out in memory and the Procrastinate worker runs inside the same process. Alembic migrations (`migrations/versions/`) are applied automatically on startup. If your Postgres provider requires a custom CA certificate, mount it into the container and pass `sslmode=verify-ca&sslrootcert=/path/to/ca.crt` in `DATABASE_URL`.

## Local Development

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and Docker (for local Postgres and S3).

```bash
# Start local Postgres (port 5434) and S3-compatible storage (Silo on :9000)
docker compose -f compose.dev.yml up -d

# Configure local development env
cp .env.dev.example .env
# Fill in OPENROUTER_API_KEY and SECRET_KEY (`openssl rand -hex 32`)

# Install dependencies and start the server
uv sync
uv run python -m src.main
```

Configuration is validated at startup; an invalid value exits with the list of variables to fix. Required variables: `DATABASE_URL`, `SECRET_KEY` (≥32 chars), `OPENROUTER_API_KEY`, `ADMIN_USERNAME`, one of `ADMIN_PASSWORD` / `ADMIN_PASSWORD_HASH`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, and `S3_SECRET_ACCESS_KEY`.

### Tests & Architecture Checks

```bash
# Unit tests (no DB required)
PYTHONPATH=. uv run python -m unittest discover -s tests -p "test_*.py" -v

# Full suite including Postgres-backed tests (requires `compose.dev.yml` up)
PGHOST=localhost PGPORT=5434 PGUSER=user PGPASSWORD=password PGDATABASE=korgi_app \
PYTHONPATH=. uv run python -m unittest discover -s tests -p "test_*.py" -v

# Critical deterministic agent scenarios
SCENARIO_TAG=critical PYTHONPATH=. uv run python -m unittest discover -s tests -p "test_scenarios.py" -v

# Semgrep architecture rules & rule tests
uvx --from semgrep==1.180.0 semgrep --test --metrics=off .semgrep/rules
uvx --from semgrep==1.180.0 semgrep scan --config .semgrep/rules --metrics=off --error

# Alembic migration check
uv run alembic upgrade head && uv run alembic check
```

## Storage

Uploads and files the agent produces live in an S3-compatible bucket, never on the server's disk. Code talks to the `Storage` interface (`src/core/storage/base.py`: `put`, `get`, `sign`, `delete`) via `S3Storage`:

| Variable | Description |
|---|---|
| `S3_BUCKET` | Required; the bucket must exist |
| `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` | Required |
| `S3_REGION` | Default `us-east-1` |
| `S3_ENDPOINT` | Unset for AWS S3; provider endpoint otherwise |
| `S3_PUBLIC_ENDPOINT` | Optional override used only when signing URLs (useful when `S3_ENDPOINT` is an internal Docker URL like `http://s3:9000`) |
| `S3_FORCE_PATH_STYLE` | `true` for providers that don't serve `bucket.host` names (MinIO, Silo, Garage) |

| Provider | `S3_ENDPOINT` | `S3_REGION` | `S3_FORCE_PATH_STYLE` | Status |
|---|---|---|---|---|
| MinIO / Silo | `http://host:9000` | `us-east-1` | `true` | tested (`tests/test_s3_storage.py` against Silo) |
| AWS S3 | unset | bucket region | `false` | plain boto3 SigV4 |
| Cloudflare R2 | `https://<account>.r2.cloudflarestorage.com` | `auto` | `false` | compatible |
| Backblaze B2 | `https://s3.<region>.backblazeb2.com` | bucket region | `false` | compatible |
| Google Cloud Storage (HMAC) | `https://storage.googleapis.com` | `auto` | `false` | compatible |

To run the storage test against any S3-compatible server:

```bash
S3_TEST_ENDPOINT=http://localhost:9000 S3_TEST_BUCKET=korgi \
S3_TEST_ACCESS_KEY_ID=minioadmin S3_TEST_SECRET_ACCESS_KEY=minioadmin \
PYTHONPATH=. uv run python -m unittest discover -s tests -p "test_s3_storage.py" -v
```

## Custom UI Components via Streaming

The server streams custom UI parts alongside text using **AI SDK UI message `data-*` parts** via `emit_data` and typed `emit_*` helpers in `src/workflow/events.py`:

```python
# Emit the chat's updated todo list (persisted in the `todo` table by `todo_write`)
await emit_todo_list(queue, chat_id=chat_id, todos=items)

# Emit a run status transition
await emit_run_status(queue, run_id=run_id, status="running")

# Or emit any custom `data-{name}` part directly
await emit_data(queue, "custom", {"id": "custom:1", "value": "example"})
```

| Concept | Description |
|---|---|
| `data-*` prefix | All custom types use this prefix (`data-question`, `data-permission`, `data-todo`, `data-subagent`, `data-run-status`, `data-compaction`, `data-queued-message`) |
| `id` field | Including `"id"` in `data` promotes it to the top-level part `id` so clients can reconcile updates in place |

## Observability

The server emits no telemetry to Korgi and ships opt-in hooks rather than a bundled backend:

- **Structured JSON logs**: every application and uvicorn log line is written to `stdout` as single-line JSON (`timestamp`, `level`, `logger`, `message`, plus `trace_id`/`span_id` when inside a trace). Set `LOG_LEVEL` (`critical`, `error`, `warning`, `info`, `debug`). A rolling copy is also written to a private per-user file (`<tmp>/korgi-<uid>/server.log`, mode `0600` in a `0700` directory; override with `LOG_FILE`, or `LOG_FILE=none` to disable) for `korgi doctor`.
- **Opt-in OpenTelemetry**: disabled by default. Set `OTEL_EXPORTER_OTLP_ENDPOINT` (and standard `OTEL_*` env vars) to export OTLP/HTTP traces and logs.
  - Local Jaeger: `docker compose -f compose.dev.yml --profile observability up -d jaeger`, then `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 uv run python -m src.main` and open `http://localhost:16686`.
  - Docker Compose Jaeger: `OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 docker compose --profile observability up -d`.
- **Diagnostics (`korgi doctor`)**: prints version, redacted config, live health checks (config, database/Alembic, S3 bucket, OpenRouter key, local `/healthz`, telemetry), and scrubbed recent logs:
  ```bash
  uv run korgi doctor          # human-readable report
  uv run korgi doctor --json   # JSON output
  uv run korgi doctor --logs 100
  ```

## API Overview

- `GET /healthz`: 200 when Postgres is reachable and every background task is running, else 503.
- `GET /api/v1/server`: public server metadata (name, version, `minAppVersion`, push relay config, enabled features).
- `GET /api/v1/openapi.json`: complete OpenAPI schema for mobile clients.
- `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`, `GET /api/v1/me`, `PUT /api/v1/me/password`: single-user session auth.
- `POST /api/v1/chats/{id}/messages`, `GET /api/v1/chats/{id}/stream`, `POST /api/v1/runs/{id}/stop`, `POST /api/v1/runs/{id}/answers`, `POST /api/v1/runs/{id}/resume`, `GET /api/v1/runs/{id}`: run execution, streaming, human-in-the-loop answers, and crash resume.
- `GET|PATCH|DELETE /api/v1/chats`, `GET /api/v1/models`, `GET /api/v1/usage`, `/api/v1/bookmarks`, `/api/v1/files`, `/api/v1/notifications`, `/api/v1/devices`, `/api/v1/mcp-servers`, `/api/v1/persona`, `/api/v1/memory`, and `GET /api/v1/events` (user-level SSE).

## License

[MIT](LICENSE)
