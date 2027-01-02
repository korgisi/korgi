"""drop redundant mcp_tool_config.read_only and add run_request.checkpoint

Revision ID: e7a1b3c5d904
Revises: d8f3a4b9c102
Create Date: 2027-01-01 14:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e7a1b3c5d904"
down_revision: str | None = "d8f3a4b9c102"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_column("mcp_tool_config", "read_only")
    op.add_column(
        "run_request",
        sa.Column(
            "checkpoint",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("run_request", "checkpoint")
    op.add_column(
        "mcp_tool_config",
        sa.Column(
            "read_only",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
