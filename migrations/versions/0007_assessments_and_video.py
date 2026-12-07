"""Add assessments and video_assessments tables for P6 video integration.

Revision ID: 0007_assessments_and_video
Revises: 0006_game_sessions
"""

from alembic import op
import sqlalchemy as sa


revision = "0007_assessments_and_video"
down_revision = "0006_game_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "assessments",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "participant_id",
            sa.Integer(),
            sa.ForeignKey("child_profiles.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.String(length=40),
            nullable=False,
            server_default="INITIATED",
        ),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("completed_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_assessments_id", "assessments", ["id"], unique=False)
    op.create_index("ix_assessments_participant_id", "assessments", ["participant_id"], unique=False)
    op.create_index("ix_assessments_status", "assessments", ["status"], unique=False)

    op.create_table(
        "video_assessments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "assessment_id",
            sa.String(length=64),
            sa.ForeignKey("assessments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("session_id", sa.String(length=100), nullable=False),
        sa.Column(
            "attempt_number",
            sa.Integer(),
            nullable=False,
            server_default="1",
        ),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("valid_frame_ratio", sa.Float(), nullable=True),
        sa.Column("feature_count", sa.Integer(), nullable=True),
        sa.Column("mediapipe_summary_json", sa.JSON(), nullable=False),
        sa.Column("vit_dominant_emotion", sa.String(length=50), nullable=True),
        sa.Column("vit_emotion_scores", sa.JSON(), nullable=False),
        sa.Column("vit_interpretation", sa.Text(), nullable=True),
        sa.Column("feature_vector_json", sa.JSON(), nullable=True),
        sa.Column("verification_status", sa.String(length=50), nullable=True),
        sa.Column("liveness_status", sa.String(length=50), nullable=True),
        sa.Column(
            "unverified_frames_excluded",
            sa.Integer(),
            nullable=True,
            server_default="0",
        ),
        sa.Column("video_score", sa.Float(), nullable=True),
        sa.Column("video_confidence", sa.Float(), nullable=True),
        sa.Column("predicted_class", sa.Integer(), nullable=True),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.Column("recovery_guidance", sa.Text(), nullable=True),
        sa.Column("video_report_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_video_assessments_id", "video_assessments", ["id"], unique=False)
    op.create_index("ix_video_assessments_assessment_id", "video_assessments", ["assessment_id"], unique=False)
    op.create_index("ix_video_assessments_session_id", "video_assessments", ["session_id"], unique=False)
    op.create_index("ix_video_assessments_status", "video_assessments", ["status"], unique=False)
    op.create_index(
        "ix_video_assessments_assessment_attempt",
        "video_assessments",
        ["assessment_id", "attempt_number"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_video_assessments_assessment_attempt", table_name="video_assessments")
    op.drop_index("ix_video_assessments_status", table_name="video_assessments")
    op.drop_index("ix_video_assessments_session_id", table_name="video_assessments")
    op.drop_index("ix_video_assessments_assessment_id", table_name="video_assessments")
    op.drop_index("ix_video_assessments_id", table_name="video_assessments")
    op.drop_table("video_assessments")

    op.drop_index("ix_assessments_status", table_name="assessments")
    op.drop_index("ix_assessments_participant_id", table_name="assessments")
    op.drop_index("ix_assessments_id", table_name="assessments")
    op.drop_table("assessments")
