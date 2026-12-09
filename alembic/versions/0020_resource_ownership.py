
"""Add resource ownership.

Revision ID: 0020_resource_ownership
Revises: 0019a8b1e065
"""

from alembic import op
import sqlalchemy as sa


revision = "0020_resource_ownership"
down_revision = "0019a8b1e065"
branch_labels = None
depends_on = None

OWNER_ID = "00000000-0000-4000-8000-000000000001"

TABLES = ("jobs", "resumes", "interviews")


def upgrade() -> None:

    for table in TABLES:

        op.add_column(
            table,
            sa.Column(
                "owner_id",
                sa.Uuid(),
                nullable=True,
            ),
        )

        op.execute(
            sa.text(
                f"UPDATE {table} "
                f"SET owner_id = '{OWNER_ID}' "
                "WHERE owner_id IS NULL"
            )
        )

        op.alter_column(
            table,
            "owner_id",
            existing_type=sa.Uuid(),
            nullable=False,
        )

        op.create_index(
            f"ix_{table}_owner_id",
            table,
            ["owner_id"],
            unique=False,
        )


def downgrade() -> None:

    for table in reversed(TABLES):

        op.drop_index(
            f"ix_{table}_owner_id",
            table_name=table,
        )

        op.drop_column(table, "owner_id")
