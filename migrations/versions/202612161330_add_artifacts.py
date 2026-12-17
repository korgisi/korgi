"""add artifacts and artifact versions

Revision ID: d7f4a2e91c05
Revises: c3ae12388752
Create Date: 2026-12-16 13:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d7f4a2e91c05"
down_revision: str | None = "c3ae12388752"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "artifact",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("bot_id", sa.Text(), nullable=True),
        sa.Column("chat_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("language", sa.Text(), nullable=True),
        sa.Column("latest_version", sa.Integer(), server_default="1", nullable=False),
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
            "kind IN ('html', 'svg', 'markdown', 'mermaid', 'code')",
            name=op.f("artifact_kind_check"),
        ),
        sa.CheckConstraint(
            "latest_version >= 1",
            name=op.f("artifact_latest_version_check"),
        ),
        sa.ForeignKeyConstraint(
            ["bot_id"],
            ["bot.id"],
            name=op.f("artifact_bot_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["chat_id"],
            ["chat.id"],
            name=op.f("artifact_chat_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["user.id"],
            name=op.f("artifact_user_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("artifact_pkey")),
    )
    op.create_index("artifact_bot_id_idx", "artifact", ["bot_id"], unique=False)
    op.create_index(
        "artifact_chat_id_updated_at_idx",
        "artifact",
        ["chat_id", "updated_at"],
        unique=False,
    )
    op.create_index(
        "artifact_user_id_updated_at_idx",
        "artifact",
        ["user_id", "updated_at"],
        unique=False,
    )

    op.create_table(
        "artifact_version",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("artifact_id", sa.Text(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.Text(), nullable=True),
        sa.Column("bot_id", sa.Text(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "version >= 1",
            name=op.f("artifact_version_version_check"),
        ),
        sa.CheckConstraint(
            "char_length(content) <= 500000",
            name=op.f("artifact_version_content_length_check"),
        ),
        sa.ForeignKeyConstraint(
            ["artifact_id"],
            ["artifact.id"],
            name=op.f("artifact_version_artifact_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["bot_id"],
            ["bot.id"],
            name=op.f("artifact_version_bot_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["chat_run.id"],
            name=op.f("artifact_version_run_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("artifact_version_pkey")),
        sa.UniqueConstraint(
            "artifact_id",
            "version",
            name=op.f("artifact_version_artifact_id_version_key"),
        ),
        sa.UniqueConstraint(
            "idempotency_key",
            name=op.f("artifact_version_idempotency_key_key"),
        ),
    )
    op.create_index(
        "artifact_version_artifact_id_version_idx",
        "artifact_version",
        ["artifact_id", "version"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "artifact_version_artifact_id_version_idx", table_name="artifact_version"
    )
    op.drop_table("artifact_version")
    op.drop_index("artifact_user_id_updated_at_idx", table_name="artifact")
    op.drop_index("artifact_chat_id_updated_at_idx", table_name="artifact")
    op.drop_index("artifact_bot_id_idx", table_name="artifact")
    op.drop_table("artifact")
