"""Entry point: `uv run python -m src.main` starts the one process that serves
the HTTP API, runs the agent runs and the queue worker."""

from __future__ import annotations

import asyncio
import logging
import sys
from functools import partial

import uvicorn
from pydantic import ValidationError

from src.api.app import create_app
from src.background.app import app as queue_app
from src.background.worker import run_worker
from src.core.admin_user import sync_admin_user
from src.core.chat_model import (
    configure_models,
    configure_openrouter_provider_sort,
    configure_reasoning_effort,
)
from src.core.generated_files import configure_max_generated_file_bytes
from src.core.logging import configure_logging, resolve_log_file
from src.core.openrouter import (
    OpenRouterClient,
    OpenRouterError,
    OpenRouterKeyRejectedError,
    configure_openrouter_attribution,
)
from src.core.push import configure_push_relay
from src.core.run_limits import (
    configure_child_run_limits,
    configure_compaction_limits,
    configure_goal_limits,
    configure_run_limits,
)
from src.core.scheduler import Scheduler
from src.core.secrets import configure_secrets
from src.core.settings import Settings
from src.core.storage import configure_storage
from src.core.storage.s3 import S3Storage
from src.db.migrate import upgrade_to_head
from src.runs.engine import RunEngine

logger = logging.getLogger(__name__)


def build_scheduler(run_engine: RunEngine) -> Scheduler:
    scheduler = Scheduler()
    scheduler.add("queue-worker", partial(run_worker, run_engine))
    return scheduler


def load_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as error:
        lines = [
            f"  {'.'.join(str(part) for part in issue['loc']).upper() or 'settings'}: {issue['msg']}"
            for issue in error.errors()
        ]
        sys.exit("Invalid configuration:\n" + "\n".join(lines))


def verify_openrouter_key(
    api_key: str, *, attribution_enabled: bool | None = None
) -> None:
    """Exit when OpenRouter refuses the key. An OpenRouter that cannot be
    reached only logs: the server still starts and answers once it is back."""

    async def check() -> None:
        client = OpenRouterClient(api_key, attribution_enabled=attribution_enabled)
        try:
            await client.check_key()
        finally:
            await client.aclose()

    try:
        asyncio.run(check())
    except OpenRouterKeyRejectedError as error:
        sys.exit(f"Invalid configuration:\n  OPENROUTER_API_KEY: {error}")
    except OpenRouterError as error:
        logger.warning("Could not verify OPENROUTER_API_KEY: %s", error)


def main() -> None:
    settings = load_settings()
    configure_logging(settings.log_level, log_file=resolve_log_file(settings.log_file))
    configure_models(
        default_model=settings.default_model,
        small_model=settings.small_model,
        retrieval_model=settings.retrieval_model,
    )
    configure_openrouter_provider_sort(settings.openrouter_provider_sort)
    configure_reasoning_effort(settings.openrouter_reasoning_effort)
    configure_openrouter_attribution(settings.openrouter_attribution_enabled)
    configure_run_limits(settings.run_limits)
    configure_child_run_limits(settings.child_run_limits)
    configure_goal_limits(settings.goal_limits)
    configure_compaction_limits(settings.compaction_limits)
    configure_max_generated_file_bytes(settings.max_generated_file_bytes)
    configure_secrets(settings.secret_key.get_secret_value())
    configure_push_relay(
        settings.push_relay_url,
        settings.push_relay_secret.get_secret_value()
        if settings.push_relay_secret is not None
        else None,
    )
    verify_openrouter_key(
        settings.openrouter_api_key.get_secret_value(),
        attribution_enabled=settings.openrouter_attribution_enabled,
    )
    configure_storage(S3Storage.from_settings(settings))
    upgrade_to_head()
    run_engine = RunEngine(max_concurrent_runs=settings.max_concurrent_runs)
    app = create_app(
        settings,
        scheduler=build_scheduler(run_engine),
        queue=queue_app,
        run_engine=run_engine,
        on_startup=partial(sync_admin_user, settings),
    )
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        log_config=None,
    )


if __name__ == "__main__":
    main()
