"""Add nullable assessment_id column to cognitive_game_logs.

Revision ID: 0010_add_cognitive_game_log_assessment_id
Revises: 0009_add_screening_transaction_assessment_id
"""

from alembic import op
import sqlalchemy as sa


revision = "0010_add_cognitive_game_log_assessment_id"
down_revision = "0009_add_screening_transaction_assessment_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("cognitive_game_logs") as batch_op:
        batch_op.add_column(sa.Column("assessment_id", sa.String(length=64), nullable=True))
        batch_op.create_index("ix_cognitive_game_logs_assessment_id", ["assessment_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("cognitive_game_logs") as batch_op:
        batch_op.drop_index("ix_cognitive_game_logs_assessment_id")
        batch_op.drop_column("assessment_id")
