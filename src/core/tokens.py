import hashlib
import secrets


def hash_token(token: str) -> str:
    """How a bearer token is stored in `session.token_hash`."""
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    """An opaque bearer token: 256 random bits."""
    return secrets.token_urlsafe(32)
