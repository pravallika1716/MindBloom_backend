"""Add nullable assessment_id column to game_sessions.

Revision ID: 0008_add_game_session_assessment_id
Revises: 0007_assessments_and_video
"""

from alembic import op
import sqlalchemy as sa


revision = "0008_add_game_session_assessment_id"
down_revision = "0007_assessments_and_video"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("game_sessions") as batch_op:
        batch_op.add_column(sa.Column("assessment_id", sa.String(length=64), nullable=True))
        batch_op.create_index("ix_game_sessions_assessment_id", ["assessment_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("game_sessions") as batch_op:
        batch_op.drop_index("ix_game_sessions_assessment_id")
        batch_op.drop_column("assessment_id")
