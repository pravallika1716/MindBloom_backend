"""Add user full_name, last_login_at and clinician assignment_status.

Revision ID: 0005_user_profile_and_assignment_status
Revises: 0004_add_user_is_active
"""

from alembic import op
import sqlalchemy as sa


revision = "0005_user_profile_and_assignment_status"
down_revision = "0004_add_user_is_active"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(
            "full_name",
            sa.String(length=120),
            nullable=True,
        ),
    )
    op.add_column(
        "users",
        sa.Column(
            "last_login_at",
            sa.DateTime(),
            nullable=True,
        ),
    )

    op.add_column(
        "clinician_participant_assignments",
        sa.Column(
            "assignment_status",
            sa.String(length=20),
            nullable=False,
            server_default="ACTIVE",
        ),
    )
    op.create_index(
        "ix_assignment_status",
        "clinician_participant_assignments",
        ["assignment_status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_assignment_status",
        table_name="clinician_participant_assignments",
    )
    op.drop_column("clinician_participant_assignments", "assignment_status")
    op.drop_column("users", "last_login_at")
    op.drop_column("users", "full_name")
