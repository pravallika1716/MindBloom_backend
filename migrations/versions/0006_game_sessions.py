"""Add game_sessions and game_events tables.

Revision ID: 0006_game_sessions
Revises: 0005_user_profile_and_assignment_status
"""

from alembic import op
import sqlalchemy as sa


revision = "0006_game_sessions"
down_revision = "0005_user_profile_and_assignment_status"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "game_sessions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(length=100), nullable=False),
        sa.Column(
            "child_id",
            sa.Integer(),
            sa.ForeignKey("child_profiles.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("game_id", sa.String(length=100), nullable=False),
        sa.Column("game_name", sa.String(length=150), nullable=False),
        sa.Column(
            "status",
            sa.String(length=20),
            nullable=False,
            server_default="IN_PROGRESS",
        ),
        sa.Column("accuracy", sa.Float(), nullable=True),
        sa.Column("completion_time_sec", sa.Float(), nullable=True),
        sa.Column("reaction_time_ms", sa.Float(), nullable=True),
        sa.Column(
            "completion_rate",
            sa.Float(),
            nullable=True,
            server_default="0.0",
        ),
        sa.Column(
            "total_attempts",
            sa.Integer(),
            nullable=True,
            server_default="0",
        ),
        sa.Column(
            "correct_matches",
            sa.Integer(),
            nullable=True,
            server_default="0",
        ),
        sa.Column(
            "wrong_attempts",
            sa.Integer(),
            nullable=True,
            server_default="0",
        ),
        sa.Column(
            "started_at",
            sa.DateTime(),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
        sa.Column("idempotency_key", sa.String(length=150), nullable=True),
    )
    op.create_index("ix_game_sessions_id", "game_sessions", ["id"], unique=False)
    op.create_index("ix_game_sessions_session_id", "game_sessions", ["session_id"], unique=True)
    op.create_index("ix_game_sessions_child_id", "game_sessions", ["child_id"], unique=False)
    op.create_index("ix_game_sessions_game_id", "game_sessions", ["game_id"], unique=False)
    op.create_index("ix_game_sessions_status", "game_sessions", ["status"], unique=False)
    op.create_index("ix_game_sessions_idempotency_key", "game_sessions", ["idempotency_key"], unique=True)
    op.create_index("ix_game_sessions_child_game", "game_sessions", ["child_id", "game_id"], unique=False)

    op.create_table(
        "game_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "session_id",
            sa.Integer(),
            sa.ForeignKey("game_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("event_type", sa.String(length=50), nullable=False),
        sa.Column("event_data", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("timestamp", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_game_events_id", "game_events", ["id"], unique=False)
    op.create_index("ix_game_events_session_id", "game_events", ["session_id"], unique=False)
    op.create_index("ix_game_events_event_type", "game_events", ["event_type"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_game_events_event_type", table_name="game_events")
    op.drop_index("ix_game_events_session_id", table_name="game_events")
    op.drop_index("ix_game_events_id", table_name="game_events")
    op.drop_table("game_events")

    op.drop_index("ix_game_sessions_child_game", table_name="game_sessions")
    op.drop_index("ix_game_sessions_idempotency_key", table_name="game_sessions")
    op.drop_index("ix_game_sessions_status", table_name="game_sessions")
    op.drop_index("ix_game_sessions_game_id", table_name="game_sessions")
    op.drop_index("ix_game_sessions_child_id", table_name="game_sessions")
    op.drop_index("ix_game_sessions_session_id", table_name="game_sessions")
    op.drop_index("ix_game_sessions_id", table_name="game_sessions")
    op.drop_table("game_sessions")
