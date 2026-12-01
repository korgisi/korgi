"""Constants of bearer sessions and passwords."""

from datetime import timedelta

SESSION_TTL = timedelta(days=60)
# A session is renewed to a full TTL when it is used after this long.
SESSION_RENEW_AFTER = timedelta(hours=1)

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 1024
