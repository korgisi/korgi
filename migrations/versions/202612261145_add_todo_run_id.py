"""add run_id to todo

Revision ID: 9b4e1a7c3d20
Revises: d7f4a2e91c05
Create Date: 2026-12-26 11:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "9b4e1a7c3d20"
down_revision: str | None = "d7f4a2e91c05"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("todo", sa.Column("run_id", sa.Text(), nullable=True))
    op.create_foreign_key(
        op.f("todo_run_id_fkey"),
        "todo",
        "chat_run",
        ["run_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("todo_run_id_fkey"), "todo", type_="foreignkey")
    op.drop_column("todo", "run_id")
