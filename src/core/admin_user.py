"""Creates or updates the server's single account from the deploy-time env.

The env password is applied only when it differs from the one applied last
(`user.env_password_hash`), so restarting does not undo a password changed in
the app. When it differs, the stored password is replaced and every session is
signed out.
"""

from __future__ import annotations

import logging

from src.core.passwords import hash_password_async, verify_password_async
from src.core.settings import Settings
from src.domain.user.repository import UserAccount, UserRepository

logger = logging.getLogger(__name__)


async def _env_password_hash(
    settings: Settings, account: UserAccount | None
) -> tuple[str, bool]:
    """The hash of the env password and whether it differs from the one applied
    last."""
    previous = account.env_password_hash if account else None
    if settings.admin_password_hash is not None:
        env_hash = settings.admin_password_hash.get_secret_value()
        return env_hash, env_hash != previous
    assert settings.admin_password is not None
    password = settings.admin_password.get_secret_value()
    if previous is not None and await verify_password_async(previous, password):
        return previous, False
    return await hash_password_async(password), True


async def sync_admin_user(settings: Settings) -> str:
    """Returns the id of the account."""
    account = await UserRepository.get_oldest()
    env_hash, changed = await _env_password_hash(settings, account)
    replace_password = account is None or changed
    user_id = await UserRepository.apply_admin(
        user_id=account.id if account else None,
        username=settings.admin_username,
        password_hash=env_hash if replace_password else None,
        env_password_hash=env_hash,
    )
    if account is None:
        logger.info("Created the account %r", settings.admin_username)
    elif changed:
        logger.info(
            "Password of %r replaced from the env; sessions signed out",
            settings.admin_username,
        )
    return user_id
