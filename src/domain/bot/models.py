from src.domain.user.models import MAX_PERSONA_CHARS

MAX_BOT_NAME_CHARS = 80
MAX_BOT_DESCRIPTION_CHARS = 500
MAX_BOT_AVATAR_CHARS = 64
MAX_BOT_PERSONA_CHARS = MAX_PERSONA_CHARS

MAX_BOT_CALL_DEPTH = 3
MAX_BOT_HANDOFFS = 4


class DuplicateBotNameError(RuntimeError):
    """A bot with the same case-insensitive name already exists for this user."""
