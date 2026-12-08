"""Add nullable assessment_id column to screening_transactions.

Revision ID: 0009_add_screening_transaction_assessment_id
Revises: 0008_add_game_session_assessment_id
"""

from alembic import op
import sqlalchemy as sa


revision = "0009_add_screening_transaction_assessment_id"
down_revision = "0008_add_game_session_assessment_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("screening_transactions") as batch_op:
        batch_op.add_column(sa.Column("assessment_id", sa.String(length=64), nullable=True))
        batch_op.create_index("ix_screening_transactions_assessment_id", ["assessment_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("screening_transactions") as batch_op:
        batch_op.drop_index("ix_screening_transactions_assessment_id")
        batch_op.drop_column("assessment_id")
