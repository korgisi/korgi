from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

from sqlalchemy import delete, select, text, update

from src.core.run_limits import RunLimitOverrides
from src.db.engine import session_scope
from src.db.models import AuthSession, User

_UNSET = object()


@dataclass(frozen=True)
class UserContact:
    id: str
    username: str


@dataclass(frozen=True)
class UserAccount:
    id: str
    username: str
    password_hash: str
    env_password_hash: str | None


class UserRepository:
    """Reads and writes over the `user` table."""

    @staticmethod
    def _account(row: User) -> UserAccount:
        return UserAccount(
            id=row.id,
            username=row.username,
            password_hash=row.password_hash,
            env_password_hash=row.env_password_hash,
        )

    @staticmethod
    async def get_contact(user_id: str) -> UserContact | None:
        async with session_scope() as session:
            row = (
                await session.execute(
                    text('SELECT id, username FROM "user" WHERE id = :id'),
                    {"id": user_id},
                )
            ).first()
        return UserContact(id=row.id, username=row.username) if row else None

    @staticmethod
    async def get_by_id(user_id: str) -> UserAccount | None:
        async with session_scope() as session:
            row = await session.get(User, user_id)
            return UserRepository._account(row) if row else None

    @staticmethod
    async def get_by_username(username: str) -> UserAccount | None:
        async with session_scope() as session:
            row = await session.scalar(select(User).where(User.username == username))
            return UserRepository._account(row) if row else None

    @staticmethod
    async def get_oldest() -> UserAccount | None:
        """The server's account: the first user ever created."""
        async with session_scope() as session:
            row = await session.scalar(
                select(User).order_by(User.created_at, User.id).limit(1)
            )
            return UserRepository._account(row) if row else None

    @staticmethod
    async def apply_admin(
        *,
        user_id: str | None,
        username: str,
        password_hash: str | None,
        env_password_hash: str,
    ) -> str:
        """Creates the account (`user_id` None) or updates it, in one
        transaction. A new `password_hash` replaces the password and signs
        every session of the user out; None keeps the password. Returns the
        user id."""
        async with session_scope() as session:
            if user_id is None:
                user_id = str(uuid4())
                session.add(
                    User(
                        id=user_id,
                        username=username,
                        password_hash=password_hash,
                        env_password_hash=env_password_hash,
                    )
                )
                return user_id
            row = await session.get(User, user_id)
            row.username = username
            row.env_password_hash = env_password_hash
            if password_hash is not None:
                row.password_hash = password_hash
                await session.execute(
                    delete(AuthSession).where(AuthSession.user_id == user_id)
                )
            return user_id

    @staticmethod
    async def set_password(
        user_id: str, password_hash: str, *, keep_session_id: str | None = None
    ) -> int:
        """Replaces a password; with `keep_session_id`, signs every other
        session of the user out. Returns how many sessions were removed."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            row.password_hash = password_hash
            if keep_session_id is None:
                return 0
            result = await session.execute(
                delete(AuthSession).where(
                    AuthSession.user_id == user_id,
                    AuthSession.id != keep_session_id,
                )
            )
            return result.rowcount or 0

    @staticmethod
    async def get_persona(user_id: str) -> tuple[str, datetime | None]:
        """Return `(content, updated_at)` for the user's stored persona."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return "", None
            return row.persona or "", row.persona_updated_at

    @staticmethod
    async def set_persona(
        user_id: str, content: str
    ) -> tuple[str, datetime] | None:
        """Replace the user's stored persona. Returns None when no such user exists."""
        now = datetime.now(UTC).replace(tzinfo=None)
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return None
            row.persona = content or None
            row.persona_updated_at = now
            return content, now

    @staticmethod
    def _run_overrides(row: User) -> RunLimitOverrides:
        return RunLimitOverrides(
            max_steps=row.run_max_steps,
            max_cost_usd=row.run_max_cost_usd,
        )

    @staticmethod
    async def get_run_settings(user_id: str) -> RunLimitOverrides:
        """Return nullable per-user overrides for per-turn run limits."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return RunLimitOverrides()
            return UserRepository._run_overrides(row)

    @staticmethod
    async def get_retrieval_model(user_id: str) -> str | None:
        """Return nullable per-user override for the attachment retrieval model."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return None
            return row.retrieval_model

    @staticmethod
    async def get_settings(
        user_id: str,
    ) -> tuple[
        tuple[Decimal | None, int | None, int | None],
        RunLimitOverrides,
        str | None,
    ]:
        """Return nullable goal cap overrides, per-turn run limit overrides,
        and attachment retrieval model override."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return (None, None, None), RunLimitOverrides(), None
            return (
                (
                    row.goal_max_cost_usd,
                    row.goal_max_steps,
                    row.goal_max_duration_seconds,
                ),
                UserRepository._run_overrides(row),
                row.retrieval_model,
            )

    @staticmethod
    async def update_settings(
        user_id: str,
        *,
        goal_max_cost_usd: Decimal | None | object = _UNSET,
        goal_max_steps: int | None | object = _UNSET,
        goal_max_duration_seconds: int | None | object = _UNSET,
        run_max_steps: int | None | object = _UNSET,
        run_max_cost_usd: Decimal | None | object = _UNSET,
        retrieval_model: str | None | object = _UNSET,
    ) -> (
        tuple[
            tuple[Decimal | None, int | None, int | None],
            RunLimitOverrides,
            str | None,
        ]
        | None
    ):
        """Update nullable per-user goal cap, run limit, and retrieval model
        overrides atomically; omitted fields stay unchanged and `None` clears
        back to server default."""
        values: dict[str, object] = {}
        if goal_max_cost_usd is not _UNSET:
            values["goal_max_cost_usd"] = goal_max_cost_usd
        if goal_max_steps is not _UNSET:
            values["goal_max_steps"] = goal_max_steps
        if goal_max_duration_seconds is not _UNSET:
            values["goal_max_duration_seconds"] = goal_max_duration_seconds
        if run_max_steps is not _UNSET:
            values["run_max_steps"] = run_max_steps
        if run_max_cost_usd is not _UNSET:
            values["run_max_cost_usd"] = run_max_cost_usd
        if retrieval_model is not _UNSET:
            values["retrieval_model"] = retrieval_model

        async with session_scope() as session:
            if values:
                stmt = (
                    update(User)
                    .where(User.id == user_id)
                    .values(**values)
                    .returning(User)
                )
                row = (await session.scalars(stmt)).first()
            else:
                row = await session.get(User, user_id)
            if row is None:
                return None
            return (
                (
                    row.goal_max_cost_usd,
                    row.goal_max_steps,
                    row.goal_max_duration_seconds,
                ),
                UserRepository._run_overrides(row),
                row.retrieval_model,
            )

    @staticmethod
    async def get_goal_settings(
        user_id: str,
    ) -> tuple[Decimal | None, int | None, int | None]:
        """Return nullable per-user overrides `(goal_max_cost_usd, goal_max_steps,
        goal_max_duration_seconds)`."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return None, None, None
            return (
                row.goal_max_cost_usd,
                row.goal_max_steps,
                row.goal_max_duration_seconds,
            )

    @staticmethod
    async def update_goal_settings(
        user_id: str,
        *,
        goal_max_cost_usd: Decimal | None | object = _UNSET,
        goal_max_steps: int | None | object = _UNSET,
        goal_max_duration_seconds: int | None | object = _UNSET,
    ) -> tuple[Decimal | None, int | None, int | None] | None:
        """Update nullable per-user goal cap overrides; omitted fields stay
        unchanged and `None` clears the override back to the server default."""
        async with session_scope() as session:
            row = await session.get(User, user_id)
            if row is None:
                return None
            if goal_max_cost_usd is not _UNSET:
                row.goal_max_cost_usd = goal_max_cost_usd  # type: ignore[assignment]
            if goal_max_steps is not _UNSET:
                row.goal_max_steps = goal_max_steps  # type: ignore[assignment]
            if goal_max_duration_seconds is not _UNSET:
                row.goal_max_duration_seconds = goal_max_duration_seconds  # type: ignore[assignment]
            await session.flush()
            return (
                row.goal_max_cost_usd,
                row.goal_max_steps,
                row.goal_max_duration_seconds,
            )
