"""add bot routines

Revision ID: c8e4f1a2b930
Revises: b65d8379c40f
Create Date: 2026-12-07 23:10:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c8e4f1a2b930"
down_revision: str | None = "b65d8379c40f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "routine",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("bot_id", sa.Text(), nullable=False),
        sa.Column("chat_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("instruction", sa.Text(), nullable=False),
        sa.Column("cron", sa.Text(), nullable=False),
        sa.Column("timezone", sa.Text(), server_default="UTC", nullable=False),
        sa.Column(
            "enabled", sa.Boolean(), server_default=sa.text("true"), nullable=False
        ),
        sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_run_status", sa.String(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "last_run_status IS NULL OR last_run_status IN ('completed', 'failed')",
            name=op.f("routine_last_run_status_check"),
        ),
        sa.ForeignKeyConstraint(
            ["bot_id"],
            ["bot.id"],
            name=op.f("routine_bot_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["chat_id"],
            ["chat.id"],
            name=op.f("routine_chat_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["user.id"],
            name=op.f("routine_user_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("routine_pkey")),
    )
    op.create_index("routine_bot_id_idx", "routine", ["bot_id"], unique=False)
    op.create_index(
        "routine_enabled_next_run_at_idx",
        "routine",
        ["enabled", "next_run_at"],
        unique=False,
    )
    op.create_index("routine_user_id_idx", "routine", ["user_id"], unique=False)
    op.execute(
        "ALTER TYPE notification_kind ADD VALUE IF NOT EXISTS 'routine_completed'"
    )
    op.execute(
        "ALTER TYPE notification_kind ADD VALUE IF NOT EXISTS 'routine_failed'"
    )


def downgrade() -> None:
    op.execute(
        "DELETE FROM notification WHERE kind IN ('routine_completed', 'routine_failed')"
    )
    op.execute("ALTER TYPE notification_kind RENAME TO notification_kind_old")
    op.execute(
        "CREATE TYPE notification_kind AS ENUM ("
        "'scheduled_follow_up_completed', 'scheduled_follow_up_failed', "
        "'goal_completed', 'goal_paused')"
    )
    op.execute(
        "ALTER TABLE notification ALTER COLUMN kind TYPE notification_kind "
        "USING kind::text::notification_kind"
    )
    op.execute("DROP TYPE notification_kind_old")
    op.drop_index("routine_user_id_idx", table_name="routine")
    op.drop_index("routine_enabled_next_run_at_idx", table_name="routine")
    op.drop_index("routine_bot_id_idx", table_name="routine")
    op.drop_table("routine")
