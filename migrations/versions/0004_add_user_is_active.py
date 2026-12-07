"""Add user is_active account activation flag.

Revision ID: 0004_add_user_is_active
Revises: 0003_auth_roles_and_refresh_sessions
"""

from alembic import op
import sqlalchemy as sa


revision = "0004_add_user_is_active"
down_revision = "0003_auth_roles_and_refresh_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(
            "is_active",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("1"),
        ),
    )
    op.create_index(
        "ix_users_is_active",
        "users",
        ["is_active"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_users_is_active", table_name="users")
    op.drop_column("users", "is_active")
