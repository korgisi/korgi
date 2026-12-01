from datetime import UTC, datetime

from pydantic_ai import RunContext

from src.deps import RunDeps


def get_current_datetime(ctx: RunContext[RunDeps]) -> str:
    """Return the current UTC time and the caller's timezone.

    The LLM should use the `timezone` value when computing `scheduled_for`
    in `schedule_follow_up` so follow-ups fire at the user's expected local time.
    """
    now_utc = datetime.now(UTC)
    user_tz = ctx.deps.timezone or "UTC"
    return f"Current UTC time: {now_utc.isoformat()}, User timezone: {user_tz}"
