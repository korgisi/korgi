"""Retry backoff for jobs that fail with an unexpected error."""

from __future__ import annotations

from procrastinate import BaseRetryStrategy, RetryDecision
from procrastinate.jobs import Job


class DoublingBackoff(BaseRetryStrategy):
    """Retry after `base_seconds`, then twice as long each time, until the job
    has run `max_attempts` times."""

    def __init__(self, *, base_seconds: int, max_attempts: int) -> None:
        self.base_seconds = base_seconds
        self.max_attempts = max_attempts

    def get_retry_decision(
        self, *, exception: BaseException, job: Job
    ) -> RetryDecision | None:
        if job.attempts + 1 >= self.max_attempts:
            return None
        return RetryDecision(retry_in={"seconds": self.base_seconds * 2**job.attempts})
