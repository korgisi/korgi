"""add mcp_server approval_policy, tool hints, and chat/bot approved_mcp_server_ids

Revision ID: d8f3a4b9c102
Revises: c4e9b2a17f31
Create Date: 2026-12-30 19:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d8f3a4b9c102"
down_revision: str | None = "c4e9b2a17f31"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "bot",
        sa.Column(
            "approved_mcp_server_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "chat",
        sa.Column(
            "approved_mcp_server_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "mcp_server",
        sa.Column(
            "approval_policy",
            sa.String(),
            server_default="auto",
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "approval_policy_check",
        "mcp_server",
        "approval_policy IN ('auto', 'allow', 'ask')",
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column(
            "read_only",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "mcp_tool_config",
        sa.Column(
            "destructive",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("mcp_tool_config", "destructive")
    op.drop_column("mcp_tool_config", "read_only")
    op.drop_constraint("approval_policy_check", "mcp_server", type_="check")
    op.drop_column("mcp_server", "approval_policy")
    op.drop_column("chat", "approved_mcp_server_ids")
    op.drop_column("bot", "approved_mcp_server_ids")
