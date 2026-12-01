"""The task queue: a procrastinate app on the server's Postgres database.

Jobs live in `procrastinate_*` tables (created by an Alembic migration). The
worker runs inside the server process (`src/background/worker.py`); the app
is opened and closed by the FastAPI lifespan so request code can defer jobs.
"""

from __future__ import annotations

import procrastinate

from src.core.config import DATABASE_URL

# Seconds a periodic task may be overdue and still be deferred when the server
# starts, so a restart shortly after the daily run time does not skip the day.
PERIODIC_MAX_DELAY_SECONDS = 6 * 60 * 60

app = procrastinate.App(
    connector=procrastinate.PsycopgConnector(
        conninfo=DATABASE_URL, min_size=1, max_size=5
    ),
    periodic_defaults={"max_delay": PERIODIC_MAX_DELAY_SECONDS},
)
