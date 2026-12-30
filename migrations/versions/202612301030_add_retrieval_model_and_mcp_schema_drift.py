"""add retrieval_model to user and schema drift tracking to mcp_tool_config

Revision ID: c4e9b2a17f31
Revises: 9b4e1a7c3d20
Create Date: 2026-12-30 10:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4e9b2a17f31"
down_revision: str | None = "9b4e1a7c3d20"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("user", sa.Column("retrieval_model", sa.Text(), nullable=True))
    op.add_column(
        "mcp_tool_config",
        sa.Column(
            "discovered",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column("definition_hash", sa.Text(), nullable=True),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column(
            "read_only_hint",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column(
            "schema_drifted",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column("drift_reason", sa.Text(), nullable=True),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column("pending_definition_hash", sa.Text(), nullable=True),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column("pending_description", sa.Text(), nullable=True),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column("pending_read_only_hint", sa.Boolean(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("mcp_tool_config", "pending_read_only_hint")
    op.drop_column("mcp_tool_config", "pending_description")
    op.drop_column("mcp_tool_config", "pending_definition_hash")
    op.drop_column("mcp_tool_config", "drift_reason")
    op.drop_column("mcp_tool_config", "schema_drifted")
    op.drop_column("mcp_tool_config", "read_only_hint")
    op.drop_column("mcp_tool_config", "definition_hash")
    op.drop_column("mcp_tool_config", "discovered")
    op.drop_column("user", "retrieval_model")
