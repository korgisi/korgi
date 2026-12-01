"""Daily maintenance as periodic jobs (cron in UTC).

The queue records each period it deferred, so a job runs once a day however
often the server restarts, and a day missed by a short outage is made up on
startup (`PERIODIC_MAX_DELAY_SECONDS`). Both jobs only delete what is older
than a TTL, so a repeat is harmless.
"""

from __future__ import annotations

from procrastinate import RetryStrategy

from src.background.app import app
from src.core.maintenance import (
    FILE_CLEANUP_JOB,
    INCOGNITO_PURGE_JOB,
    maintenance_schedule,
)
from src.jobs.file_cleanup import file_cleanup
from src.jobs.incognito_purge import incognito_purge

_HOURS = maintenance_schedule()
_RETRY = RetryStrategy(max_attempts=3, wait=10 * 60)


@app.periodic(cron=f"0 {_HOURS[INCOGNITO_PURGE_JOB]} * * *")
@app.task(name=f"maintenance.{INCOGNITO_PURGE_JOB}", retry=_RETRY)
async def run_incognito_purge(timestamp: int) -> None:
    await incognito_purge()


@app.periodic(cron=f"0 {_HOURS[FILE_CLEANUP_JOB]} * * *")
@app.task(name=f"maintenance.{FILE_CLEANUP_JOB}", retry=_RETRY)
async def run_file_cleanup(timestamp: int) -> None:
    await file_cleanup()
