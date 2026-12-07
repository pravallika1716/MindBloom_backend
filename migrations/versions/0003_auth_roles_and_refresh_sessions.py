"""Add user roles, clinician assignments and refresh sessions.

Revision ID: 0003_auth_roles_and_refresh_sessions
Revises: 0002_add_screening_metadata
"""

from alembic import op
import sqlalchemy as sa


revision = "0003_auth_roles_and_refresh_sessions"
down_revision = "0002_add_screening_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Existing accounts become caregivers.
    op.add_column(
        "users",
        sa.Column(
            "role",
            sa.String(length=20),
            nullable=False,
            server_default="CAREGIVER"
        )
    )

    op.create_index(
        "ix_users_role",
        "users",
        ["role"],
        unique=False
    )

    # Explicit clinician-to-participant access assignments.
    op.create_table(
        "clinician_participant_assignments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "clinician_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False
        ),
        sa.Column(
            "child_id",
            sa.Integer(),
            sa.ForeignKey("child_profiles.id", ondelete="CASCADE"),
            nullable=False
        ),
        sa.Column(
            "assigned_by",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True
        ),
        sa.Column(
            "assigned_at",
            sa.DateTime(),
            nullable=False
        ),
        sa.UniqueConstraint(
            "clinician_id",
            "child_id",
            name="uq_clinician_participant"
        )
    )

    op.create_index(
        "ix_assignment_clinician_id",
        "clinician_participant_assignments",
        ["clinician_id"]
    )

    op.create_index(
        "ix_assignment_child_id",
        "clinician_participant_assignments",
        ["child_id"]
    )

    # Persisted refresh-token sessions.
    op.create_table(
        "refresh_token_sessions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False
        ),
        sa.Column("jti", sa.String(), nullable=False),
        sa.Column("token_hash", sa.String(), nullable=False),
        sa.Column("family_id", sa.String(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("revoked_at", sa.DateTime(), nullable=True),
        sa.Column("replaced_by_jti", sa.String(), nullable=True),
        sa.UniqueConstraint("jti", name="uq_refresh_session_jti"),
        sa.UniqueConstraint(
            "token_hash",
            name="uq_refresh_session_token_hash"
        )
    )

    op.create_index(
        "ix_refresh_token_sessions_user_id",
        "refresh_token_sessions",
        ["user_id"]
    )

    op.create_index(
        "ix_refresh_token_sessions_jti",
        "refresh_token_sessions",
        ["jti"]
    )

    op.create_index(
        "ix_refresh_token_sessions_family_id",
        "refresh_token_sessions",
        ["family_id"]
    )


def downgrade() -> None:
    op.drop_index(
        "ix_refresh_token_sessions_family_id",
        table_name="refresh_token_sessions"
    )

    op.drop_index(
        "ix_refresh_token_sessions_jti",
        table_name="refresh_token_sessions"
    )

    op.drop_index(
        "ix_refresh_token_sessions_user_id",
        table_name="refresh_token_sessions"
    )

    op.drop_table("refresh_token_sessions")

    op.drop_index(
        "ix_assignment_child_id",
        table_name="clinician_participant_assignments"
    )

    op.drop_index(
        "ix_assignment_clinician_id",
        table_name="clinician_participant_assignments"
    )

    op.drop_table("clinician_participant_assignments")

    op.drop_index("ix_users_role", table_name="users")

    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_column("role")