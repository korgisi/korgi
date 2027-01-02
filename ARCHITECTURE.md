# Architecture

Korgi is a self-hosted, single-user personal AI agent. This repository (`korgisi/korgi`) is the whole backend: one Python process serves the `/api/v1` HTTP API for mobile clients, runs the agents, and runs the background tasks. Push notifications are forwarded through a separate stateless APNs relay ([`korgisi/push-relay`](https://github.com/korgisi/push-relay)). The layer boundaries below are enforced by Semgrep (`.semgrep/rules`) and review.

```
Mobile app ──HTTPS/SSE──► korgi server (one Python process)
                            ├─ FastAPI: /api/v1, SSE streams, OpenAPI
                            ├─ RunEngine: agent runs as asyncio tasks
                            ├─ Procrastinate worker: follow-ups, maintenance, titles
                            ├─► Postgres (state, job queue, LISTEN/NOTIFY)
                            ├─► S3-compatible storage (files)
                            ├─► OpenRouter (models, BYOK)
                            ├─► MCP servers (remote streamable HTTP / OAuth)
                            └─► push-relay (push.korgi.si) ──► APNs ──► iPhone
```

## Layers

| Layer | Where | Responsibility |
|-------|-------|----------------|
| Router | `src/api/routers/*.py` | One `APIRouter` per area with thin handlers: auth dependency → parsed request → one service call → response model |
| Schemas | `src/api/schemas/*.py` | Pydantic request and response models (camelCase JSON) and constants. No functions |
| Service | `src/api/services/*.py` | Business logic and orchestration for one domain, as a class. Raises `ApiError` |
| Repository | `src/domain/<entity>/repository.py` | The only code that queries a table, as a class of static methods that open `session_scope()` |
| Models | `src/db/models.py` | SQLAlchemy models: the schema source. Migrations are Alembic (`migrations/versions/`) |
| Helpers | `src/core/*`, `src/api/*.py` | Pure helpers and infrastructure (object storage, secrets, realtime, push, UI-message folding, filenames) |

Service classes only hold methods that belong to their domain. Small assisting helpers go in `src/core/*` or a feature helper module, never at the bottom of a service or inside a router.

## Database transactions

Each repository method is one transaction: `async with session_scope()` commits on success and rolls back on error. A method that must change several tables atomically does it in a single `session_scope()` (for example `ChatRepository.branch`, `ChatRunRepository.save`). Do not nest `session_scope()` calls or call one repository from inside another's transaction; compose in the service when separate commits are acceptable and the steps are idempotent (bookmarking reads the turn, then upserts the copy).

Schema changes: edit `src/db/models.py`, run `uv run alembic revision --autogenerate -m "..."`, review the file. Never edit a migration that has shipped; CI runs `alembic upgrade head && alembic check`.

## Auth and secrets

- **Single user.** One `user` row is created or updated at startup from `ADMIN_USERNAME` and `ADMIN_PASSWORD` / `ADMIN_PASSWORD_HASH` (`src/core/admin_user.py`, argon2 via `src/core/passwords.py`). There is no sign-up endpoint, no organizations, and no billing. Changing the env password replaces the stored password and invalidates all sessions; an unchanged env password leaves a password changed via `PUT /api/v1/me/password` intact.
- **Sessions.** `POST /api/v1/auth/login` issues an opaque bearer token stored hashed (SHA-256) in `session` (60-day sliding lifetime, renewed on use after an hour; `src/core/auth.py`). Failed logins are rate-limited by `LoginThrottle` (`src/core/login_throttle.py`).
- **Encryption at rest.** `SECRET_KEY` (required, ≥32 chars) configures the process-wide `SecretStore` (`src/core/secrets.py`): AES-256-GCM with an HKDF-SHA256 derived key and optional AAD context (`enc:v1:` envelope). MCP headers and OAuth tokens are stored encrypted and write-only through the API; reads return display-masked previews (`tvly-…a91f`).

## `/api/v1` (Client JSON API)

- **Routes** live in `src/api/routers/*` and are mounted in `routers/v1.py`. Every route has an `operation_id`, a tag, response models and the error responses it can return, so it appears in `GET /api/v1/openapi.json` (`src/api/openapi.py`).
- **Auth** is the `require_user` dependency (bearer session → 401). Every route requires a session except `GET /api/v1/server`, `POST /api/v1/auth/login`, and `GET /api/v1/mcp-oauth/callback`. Everything is scoped to the user: a chat, run or message of someone else is a 404, the same as one that does not exist.
- **JSON** is camelCase (`ApiModel`). Dates are `UtcDateTime` (ISO 8601 UTC with `Z`). Message `metadata` and `parts` are open dicts because they carry AI SDK UI message parts.
- **Errors** are always `{ error: { code, message, details? } }`. Raise `ApiError(ApiErrorCode.X)`; request validation is `validation_error`, unknown routes `not_found`, anything unexpected is logged and returned as `internal_error`. Clients branch on `code`, never on `message`.
- **App version:** a request whose `X-App-Version` is older than `MIN_APP_VERSION` gets 426 `app_outdated`. `GET /api/v1/server` is public and advertises server name, version, `minAppVersion`, push relay config, and enabled features.
- **Chat messages** are stored as one pydantic-ai `ModelMessage` per `message` row. `src/core/ui_messages.py` folds the rows of an agent turn into one UI message and reads usage and cost from the message's `chat_run`; bookmarks hold a copy of the turn.

## Runs

The server runs the agents inside its FastAPI process. Runs and realtime events are served by `POST /api/v1/chats/{id}/messages`, `GET /api/v1/chats/{id}/stream`, `GET /api/v1/runs/{id}`, `POST /api/v1/runs/{id}/stop`, `POST /api/v1/runs/{id}/answers`, `POST /api/v1/runs/{id}/resume` and `GET /api/v1/events`. There is no Redis: the queue is Postgres (Procrastinate) and its worker runs in the same process, which is a single instance.

- **Auth and ownership.** The endpoints resolve the user from the bearer session (`require_user`); a run executes for that user and the engine checks the chat's owner during admission (`src/runs/admission.py`).
- **Admission, limits & steering.** Interactive starts (`POST /api/v1/chats/{id}/messages` and `POST /api/v1/chats/{id}/goals`) are gated by an in-memory per-minute rate limiter (`RUN_RATE_LIMIT_PER_MINUTE`, default 30 → 429 `rate_limited` with `Retry-After` and `details.reason = "rate_limit"`), while idempotent reconnects, retries, and steering/answering existing runs bypass it. Execution concurrency is bounded by `RunSlotLimiter` (`src/runs/slots.py`, `MAX_CONCURRENT_RUNS` default 12, `0` disables): excess runs are admitted immediately (`200 OK` SSE), persisted before waiting, and queued by priority (interactive `0` > bot handoff `1` > background `2`) with reserved interactive headroom, streaming `data-run-status` transitions (`queued` → `running`, or `queued` → `aborted` on zero-cost stop). `DB_POOL_MAX_SIZE` and `max_overflow` auto-size relative to `MAX_CONCURRENT_RUNS` when `DB_POOL_MAX_SIZE` is unset. `RunEngine.start` (`src/runs/engine.py`) registers the run for the chat in an in-process map before it awaits anything, so one chat has at most one active run (the partial unique index on `chat_run` backs it up). When a user sends a message while another run owns the chat, it is stored as a queued `message` row tied to that run (`mode: "steer" | "queue"`, default `steer`) and the active run's stream is returned (`x-active-run-id`, `x-queued-message-id`, `x-queue-mode`): `steer` injects the message at the next step boundary (or auto-denies pending `permission` requests on a `waiting_input` run); `queue` starts it as the next run once the current one finishes; and if a `waiting_input` run has a pending `question` request, the message answers it and resumes the run. Pending queued messages are visible in `GET /api/v1/chats/{id}` and `GET /api/v1/chats/{id}/queue` and can be cancelled with `DELETE /api/v1/chats/{id}/queue/{message_id}`. The run id is the client-generated user message id; it is also the `chat_run` id and the stream id. A message id that already ran gets an empty stream.
- **Output.** The run is an asyncio task that publishes each AI-SDK UI-message chunk to a `RunBroadcaster` (`src/runs/broadcaster.py`). Any number of SSE clients read the bounded ring buffer at their own pace, so a client that connects late or reconnects gets the chunks from the start and then the live tail, and a slow client never holds up the run. The chat route and `GET /api/v1/chats/{id}/stream` are just subscribers; a client going away does not stop the run.
- **Persistence.** The `chat_run` row and the user's request are stored when the run starts; the step loop (`src/workflow/loop.py`) persists every completed `ModelResponse` and tool-return `ModelRequest` as soon as it finishes (`ChatRunRepository.save_steps`) along with incremental usage/cost, enforces step/token/cost/wall-clock limits (`src/core/run_limits.py`), stops repeated identical tool calls (`doom_loop`) and runs of failed tool steps (`error`), prunes old tool outputs or compacts history in-loop when approaching the model's context limit (`src/workflow/compaction.py`), and streams `data-run-status` when the run's state or `stop_reason` changes. The final transaction stores the terminal state (`stop_reason`, usage, cost). Only the text of the step in flight lives in memory only.
- **Stop.** `RunEngine.stop` sets the run's `asyncio.Event`; the run stores what it had as `aborted` (`stop_reason = user_abort`) and its stream ends.
- **Restarts and resume.** On startup, runs still `running` become `interrupted` (`RunEngine.recover`); a graceful shutdown cancels the runs in flight and each stores itself as `interrupted`. `waiting_input` runs stay paused across restarts with their pending `run_request` rows intact. Their stored steps stay. `POST /api/v1/runs/{id}/resume` (`RunEngine.resume`) continues an `interrupted` run from its stored steps: completed tool calls are never re-run, cut-off built-in tool calls are reported to the model as interrupted (side-effecting built-in tools also key idempotency on `run_id + tool_call_id`), and cut-off non-read-only MCP calls pause in `waiting_input` with a pending `permission` `run_request`.
- **Human in the loop & MCP approvals.** Runs pause in `waiting_input` on two request kinds stored in `run_request`: `question` (`CallDeferred` from `question` / `ui_prompt`, streamed as `data-question`) and `permission` (`ApprovalRequired` from live MCP tool approvals, MCP tool schema drift, or cut-off interrupted MCP calls, streamed as `data-permission`), sending an `input_needed` push notification (`chatId`, `runId`, `requestId`). `POST /api/v1/runs/{id}/answers` records the answer (including optional MCP trust `scope`: `once` | `chat` | `bot` | `server`) and resumes the same run via `DeferredToolResults` once every pending request is answered; sending a normal `steer` chat message answers pending questions or auto-denies pending permissions and resumes. Delegated child runs (`task` and `ask_bot`) bubble MCP approval and schema-drift pauses up to the parent run's `run_request` (persisting the child's paused step history in `run_request.checkpoint`) so the user approves or denies from the parent's docked composer card and the child resumes from its paused step. Pending requests are surfaced on `GET /api/v1/chats/{id}` (`pendingRequests`), `GET /api/v1/runs/{id}` (`pendingRequests`) and `GET /api/v1/chats` (`waitingRunId`).
- **Realtime.** `GET /api/v1/events` streams `chat.updated`, `notification.created` and `run.status` for the user (`src/core/realtime.py`); events are not stored or replayed.
- **Scheduled runs.** The agent's `schedule_follow_up` tool writes a `scheduled_job` row (what the user sees) and queues a `follow_up.run` job for `scheduled_for` (`src/background/queueing.py`). The queue worker (`src/background/worker.py`) runs it on the run engine through `src/workflow/scheduled_run.py` (output goes to the run's broadcaster, so an open chat attaches to it), writes the `notification`, clears the `scheduled_job` row, publishes the realtime events and pushes the notification to the user's devices via the push relay (`src/workflow/push_notifications.py`). A busy chat is queued again 30 s later instead of failing the job; other failures are retried with backoff and given up after 5 attempts. On start the worker queues rows that lost their job.
- **Maintenance.** `incognito-purge` and `file-cleanup` are periodic jobs (`src/background/maintenance.py`), once a day at each job's UTC hour; the queue remembers what it deferred, so restarts don't repeat a day.
- **Queue.** Jobs live in the `procrastinate_*` tables, created by an Alembic migration from a vendored copy of procrastinate's schema. Other background work (chat titles) goes through the same queue.
- **Health.** `GET /healthz` reports the database and the scheduler's background tasks (the queue worker); the container `HEALTHCHECK` reads it.

## Tools and MCP

- **Built-in tools** (`src/tools/`): core local tools only (`calculate`, `get_current_datetime`, `generic_http_fetch`, `retrieve_attachment`, `create_file`, `question`, `schedule_follow_up`, `memory`, `search_chats`, `todo_write`, `todo_read`, `task`). External tools—including web search—are provided by user-configured MCP servers rather than built-in integrations.
- **MCP servers** (`src/mcp/`, `src/api/routers/mcp.py`): stored in Postgres (`mcp_server`, `mcp_tool_config`) so edits apply on the next run without a restart. Remote `streamable_http` only (URL + optional encrypted headers or OAuth 2.1 with RFC 9728/8414 discovery, RFC 7591 registration, and PKCE).
- **Connection pooling, policy, and untrusted boundaries.** `McpConnectionPool` (`src/mcp/pool.py`) keeps live clients keyed by `(server_id, config_hash)`. Each run loads healthy enabled servers through `ResilientMcpToolset` (`src/mcp/toolset.py`), namespacing tools as `mcp__<slug>__<tool>`, hiding tools disabled in `mcp_tool_config`, enforcing server `approval_policy` (`auto` | `allow` | `ask`) and scoped chat/bot trust (`approved_mcp_server_ids`), requiring explicit `Once` re-approval whenever a tool's definition hash drifts (`schema_drifted = true`), intercepting binary and embedded-resource tool outputs (`src/mcp/media.py`) into `generated/{uuid}` so base64 never enters model context or Postgres `message.content`, wrapping external and recalled outputs in `<untrusted_data>` delimiters (`src/core/untrusted.py`), scrubbing configured secrets (`src/core/secret_scrub.py`), and isolating failing servers so they never break a run.

## Persistent agent

- **Persona:** editable instructions (`GET/PUT /api/v1/persona`) loaded into every run's system prompt.
- **User memory:** persistent facts stored in `user_memory`, managed via `GET/POST/PATCH/DELETE /api/v1/memory` and the agent's `memory` tool. Loaded into non-incognito runs; hidden in incognito chats.
- **Cross-chat search:** `search_chats` searches previous non-incognito chats and messages; disabled in incognito chats.
- **Per-chat todos:** `todo_write` and `todo_read` maintain an ordered task list per chat (`todo` table), streaming updates as `data-todo` and returning the latest list in `GET /api/v1/chats/{id}`. Disabled in incognito chats.
- **Sub-agents & bot consultations:** `task` (`src/tools/task.py`, `src/workflow/subagents.py`) runs a child agent (`general`, `research`, or `analyst`) in a fresh context with a restricted toolset and independent limits, and `ask_bot` (`src/workflow/bot_consult.py`) consults a specialist bot in-turn with its own persona, isolated memory, and `approved_mcp_server_ids`. Each child persists its own `chat_run` row (`parent_run_id`) without writing `message` rows into the parent chat, streams `data-subagent` / `data-bot-call` updates, bubbles clarifying questions via `ask_parent`, and bubbles MCP approval or schema-drift pauses to the parent run via `src/workflow/child_approvals.py`.

## Push relay

APNs requires notifications to be signed with the app publisher's `.p8` key, which a self-hosted server cannot hold. [`korgisi/push-relay`](https://github.com/korgisi/push-relay) is a small stateless FastAPI service (`push.korgi.si`) with no database:

- The iOS app registers its APNs token with the relay (`POST /register`), which returns a sealed `relayToken` bound to the server's `serverId` (`sha256(PUSH_RELAY_SECRET)`).
- The server forwards pushes to `PUSH_RELAY_URL` (`POST /push`) authenticated with `PUSH_RELAY_SECRET`. Payloads carry IDs, a generic fallback alert (`mutable-content: 1`), and an optional AES-256-GCM encrypted preview that only the client app can decrypt; the relay never stores user data or logs payload content.
- Push delivery is optional (off when `PUSH_RELAY_URL` is unset), never runs for incognito chats, and never fails a run.

## Agent harness and scenarios

The live eval suite (`evals/live/`, run by `.github/workflows/agent-evals.yml`) repeats a small set of cases against pinned real models through the same step loop, with external services faked. Each attempt is checked against hard outcomes (tools, stored scheduled jobs, the answer text) and scored by a pinned judge. Results are compared with the committed `evals/baselines/real-model.json`, and regressions are reported as job-summary warnings that never block a merge.

The agent is tested as a loop, not only as functions. `evals/harness/` runs the production step loop (`src/workflow/loop.py`) with a scripted model (`scripted.py`) and the real pure tools; `evals/scenarios/*` are the YAML cases. Anything new in the harness (a tool, a step decision, a limit or guard, tool-error repair, compaction, steering or queueing, resume) gets scenarios for its happy path, failure path and the limit it can trip, written before the change is considered done (AGENTS.md "Agent scenarios"). Critical scenarios run in the `agent-scenarios` CI job, which needs no provider key. The engine-level scenarios (`tests/test_engine_scenarios.py`) run the real `RunEngine` against Postgres in the same job, and drive crash-and-resume, overlapping messages and reconnect through named fault checkpoints in the step loop (`src/workflow/faults.py`).

## Files and Access

Files live in one bucket of an S3-compatible service, behind the `Storage` interface (`put`, `get`, `sign`, `delete`; `src/core/storage/`). Code never talks to boto3 directly: it calls `get_storage()`, which `main` configures once with the `S3Storage` adapter. Keys are opaque and say what kind of file it is, not who owns it:

| Prefix | Written by | When |
|--------|-----------|------|
| `uploads/{uuid}` | `POST /api/v1/files` (`FilesService`), URL attachments in `process_attachments` | user-supplied files |
| `generated/{uuid}` | tools that write files | files the agent produces |
| `generated/tool-outputs/{id}` | `spill_tool_output` (`src/core/tool_output_spill.py`) | off-prompt spilled tool/MCP outputs (persisted chats only) |

**`file` rows are the access list.** Client downloads (`FilesService.signed_url`) require a `file` row owned by the user; agent reads (`key_is_readable(key, chat_id=...)` in `src/core/file_access.py`, called by `retrieve_attachment`) allow any key backed by a `file` row in normal chats (single-user server, so regular chats and forks share objects) and pass `chat_id` on incognito runs so an incognito run can only read `file` rows attached to that incognito chat. Never decide access from the key's shape.

- **Generated-file contract.** Every file-producing built-in tool (including `create_file`), MCP binary/resource interceptor (`src/mcp/media.py`), or isolated script execution sidecar persists bytes through `persist_generated_file_for_run` / `persist_generated_files_batch` (`src/core/generated_files.py`), streams `data-file` (`transferring` -> `done` / `error`), records `GeneratedFileRef` on the run collector, and returns `GeneratedFileRef.to_tool_output()` / `GeneratedFileToolResult` (`{ success, s3_path, filename, media_type, size_bytes }`) instead of raw binary/base64 payloads.
- **Uploads & document retrieval.** `POST /api/v1/files` accepts images, PDFs, DOCX, audio, video, and common text/data formats (`text/markdown`, `text/csv`, `application/json`, `application/yaml`, etc., resolving generic `application/octet-stream` MIME types by filename extension before validation). `retrieve_attachment` reads text attachments directly and extracts `.docx` text locally with bounded stdlib ZIP/XML parsing (`src/core/docx.py`), avoiding fragile provider-side URL fetches.
- Uploads get a row with no chat; the run attaches it to the chat when the message is sent (`claim_uploads` in `src/core/messages.py` → `FileRepository.claim_for_chat`) and rejects a key the user has no row for.
- Every object the server writes gets its row in the same step. The stored assistant message carries the `file` part (`url` = key); the app signs keys when rendering and never copies or rewrites files.
- Branching a chat copies its `file` rows (same keys); objects are never copied.
- Objects are deleted only by the daily `file-cleanup` job (`src/jobs/file_cleanup.py`), once no row references the key.
