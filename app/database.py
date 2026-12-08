import os
import datetime
import sqlite3

from sqlalchemy import (
    create_engine,
    event,
    Column,
    Integer,
    Float,
    String,
    Boolean,
    ForeignKey,
    DateTime,
    Text,
    JSON,
    UniqueConstraint,
    Index,
)
from sqlalchemy.engine import Engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.pool import StaticPool


@event.listens_for(Engine, "connect")
def _set_sqlite_foreign_keys(dbapi_connection, connection_record):
    """Ensure SQLite enforces foreign key constraints on every connection."""
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def _resolve_database_url() -> str:
    env_mode = os.environ.get("MINDBLOOM_ENV", "development").lower()
    is_testing = (
        os.environ.get("MINDBLOOM_TESTING") == "1"
        or env_mode in ("test", "testing")
        or "PYTEST_CURRENT_TEST" in os.environ
    )
    configured_url = os.environ.get("DATABASE_URL")
    if is_testing:
        if not configured_url or "mindbloom.db" in configured_url:
            return "sqlite:///:memory:"
        return configured_url
    return configured_url or "sqlite:///./mindbloom.db"


DATABASE_URL = _resolve_database_url()

connect_args = {}
engine_kwargs = {"pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}
    if DATABASE_URL in ("sqlite:///:memory:", "sqlite://") or ":memory:" in DATABASE_URL:
        engine_kwargs["poolclass"] = StaticPool

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def should_initialize_database() -> bool:
    """Return True only for normal local development startup (never in production or tests)."""
    env_mode = os.environ.get("MINDBLOOM_ENV", "development").lower()
    if env_mode in ("production", "test", "testing"):
        return False
    if os.environ.get("MINDBLOOM_TESTING") == "1":
        return False
    if os.environ.get("MINDBLOOM_SKIP_DB_INIT") == "1":
        return False
    if "PYTEST_CURRENT_TEST" in os.environ:
        return False
    return True


def init_db(target_engine=None) -> bool:
    """Initialize database schema for local development only."""
    if not should_initialize_database():
        return False
    Base.metadata.create_all(bind=target_engine or engine)
    return True


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ========================================================
# USER AUTHENTICATION & ROLE-BASED ACCESS
# ========================================================

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)

    # Existing users and new public registrations default to caregiver.
    role = Column(
        String(20),
        nullable=False,
        default="CAREGIVER",
        server_default="CAREGIVER",
        index=True
    )

    is_active = Column(
        Boolean,
        nullable=False,
        default=True,
        server_default="1",
        index=True
    )

    created_at = Column(
        DateTime,
        default=datetime.datetime.utcnow
    )

    updated_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        onupdate=datetime.datetime.utcnow
    )

    last_login_at = Column(
        DateTime,
        nullable=True
    )

    child_profiles = relationship(
        "ChildProfile",
        back_populates="owner",
        cascade="all, delete-orphan"
    )

    clinician_assignments = relationship(
        "ClinicianParticipantAssignment",
        foreign_keys="ClinicianParticipantAssignment.clinician_id",
        back_populates="clinician",
        cascade="all, delete-orphan"
    )

    refresh_sessions = relationship(
        "RefreshTokenSession",
        back_populates="user",
        cascade="all, delete-orphan"
    )


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    id = Column(Integer, primary_key=True, index=True)
    token_hash = Column(
        String,
        unique=True,
        nullable=False,
        index=True
    )
    expires_at = Column(Float, nullable=False)
    revoked_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )


# ========================================================
# CLINICIAN-PARTICIPANT ASSIGNMENTS
# ========================================================

class ClinicianParticipantAssignment(Base):
    __tablename__ = "clinician_participant_assignments"

    id = Column(Integer, primary_key=True, index=True)

    clinician_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    child_id = Column(
        Integer,
        ForeignKey("child_profiles.id", ondelete="CASCADE"),
        nullable=False
    )

    assigned_by = Column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True
    )

    assigned_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )

    assignment_status = Column(
        String(20),
        nullable=False,
        default="ACTIVE",
        server_default="ACTIVE"
    )

    __table_args__ = (
        UniqueConstraint(
            "clinician_id",
            "child_id",
            name="uq_clinician_participant"
        ),
        Index(
            "ix_assignment_clinician_id",
            "clinician_id"
        ),
        Index(
            "ix_assignment_child_id",
            "child_id"
        ),
        Index(
            "ix_assignment_status",
            "assignment_status"
        ),
    )

    clinician = relationship(
        "User",
        foreign_keys=[clinician_id],
        back_populates="clinician_assignments"
    )

    child = relationship(
        "ChildProfile",
        back_populates="clinician_assignments"
    )

    assigner = relationship(
        "User",
        foreign_keys=[assigned_by]
    )


# ========================================================
# REFRESH TOKEN SESSIONS
# ========================================================

class RefreshTokenSession(Base):
    __tablename__ = "refresh_token_sessions"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    # Store token identifiers and hashes, never plaintext tokens.
    jti = Column(
        String,
        unique=True,
        nullable=False,
        index=True
    )

    token_hash = Column(
        String,
        unique=True,
        nullable=False
    )

    # Sessions created by rotation share a family ID.
    family_id = Column(
        String,
        nullable=False,
        index=True
    )

    expires_at = Column(DateTime, nullable=False)

    created_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )

    revoked_at = Column(DateTime, nullable=True)

    replaced_by_jti = Column(String, nullable=True)

    user = relationship(
        "User",
        back_populates="refresh_sessions"
    )


# ========================================================
# CHILD PROFILES
# ========================================================

class ChildProfile(Base):
    __tablename__ = "child_profiles"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    name = Column(String, nullable=False)
    age_months = Column(Integer, nullable=False)
    sex = Column(String, nullable=False)

    family_history_asd = Column(Boolean, default=False)
    jaundice_history = Column(Boolean, default=False)

    created_at = Column(
        DateTime,
        default=datetime.datetime.utcnow
    )

    owner = relationship(
        "User",
        back_populates="child_profiles"
    )

    screenings = relationship(
        "ScreeningTransaction",
        back_populates="child",
        cascade="all, delete-orphan"
    )

    game_logs = relationship(
        "CognitiveGameLog",
        back_populates="child",
        cascade="all, delete-orphan"
    )

    biometrics = relationship(
        "ParticipantBiometrics",
        back_populates="child",
        uselist=False,
        cascade="all, delete-orphan"
    )

    clinician_assignments = relationship(
        "ClinicianParticipantAssignment",
        back_populates="child",
        cascade="all, delete-orphan"
    )

    game_sessions = relationship(
        "GameSession",
        back_populates="child",
        cascade="all, delete-orphan"
    )

    assessments = relationship(
        "Assessment",
        back_populates="child",
        cascade="all, delete-orphan",
        order_by="Assessment.created_at.desc()"
    )


# ========================================================
# PARTICIPANT BIOMETRICS
# ========================================================

class ParticipantBiometrics(Base):
    """
    Caregiver consent-governed biometric reference face template.
    Stores an embedding rather than raw facial imagery.
    """

    __tablename__ = "participant_biometrics"

    id = Column(Integer, primary_key=True, index=True)

    child_id = Column(
        Integer,
        ForeignKey("child_profiles.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True
    )

    consent_obtained = Column(
        Boolean,
        nullable=False,
        default=False
    )

    consent_caregiver_name = Column(String, nullable=True)
    consent_timestamp = Column(DateTime, nullable=True)

    face_template = Column(Text, nullable=False)

    template_model = Column(
        String,
        nullable=False,
        default="facenet512"
    )

    embedding_dimension = Column(
        Integer,
        nullable=False,
        default=512
    )

    enrolled_at = Column(
        DateTime,
        default=datetime.datetime.utcnow
    )

    updated_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        onupdate=datetime.datetime.utcnow
    )

    child = relationship(
        "ChildProfile",
        back_populates="biometrics"
    )


# ========================================================
# SCREENING TRANSACTIONS
# ========================================================

class ScreeningTransaction(Base):
    __tablename__ = "screening_transactions"

    id = Column(Integer, primary_key=True, index=True)

    child_id = Column(
        Integer,
        ForeignKey("child_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    assessment_id = Column(String(64), nullable=True, index=True)

    questionnaire_score = Column(Float, nullable=False)
    video_score = Column(Float, nullable=True)
    video_confidence = Column(Float, nullable=True)
    hybrid_risk_score = Column(Float, nullable=False)
    risk_tier = Column(String, nullable=False)

    verification_status = Column(
        String,
        nullable=True,
        default="not_applicable"
    )

    models_evaluated = Column(
        String,
        nullable=True,
        default="questionnaire"
    )

    mediapipe_summary = Column(Text, nullable=True)
    vit_summary = Column(Text, nullable=True)
    explanation = Column(Text, nullable=True)

    created_at = Column(
        DateTime,
        default=datetime.datetime.utcnow
    )

    child = relationship(
        "ChildProfile",
        back_populates="screenings"
    )


# ========================================================
# COGNITIVE GAME LOGS
# ========================================================

class CognitiveGameLog(Base):
    __tablename__ = "cognitive_game_logs"

    id = Column(Integer, primary_key=True, index=True)

    child_id = Column(
        Integer,
        ForeignKey("child_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    assessment_id = Column(String(64), nullable=True, index=True)

    game_name = Column(String, nullable=False)

    accuracy_score = Column(Float, nullable=False)
    completion_time_sec = Column(Float, nullable=False)
    reaction_time_ms = Column(Float, nullable=False)

    session_date = Column(
        DateTime,
        default=datetime.datetime.utcnow
    )

    child = relationship(
        "ChildProfile",
        back_populates="game_logs"
    )


# ========================================================
# GAME SESSIONS & EVENTS
# ========================================================

class GameSession(Base):
    __tablename__ = "game_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), unique=True, nullable=False, index=True)
    child_id = Column(
        Integer,
        ForeignKey("child_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    assessment_id = Column(String(64), nullable=True, index=True)
    game_id = Column(String(100), nullable=False, index=True)
    game_name = Column(String(150), nullable=False)
    status = Column(
        String(20),
        nullable=False,
        default="IN_PROGRESS",
        server_default="IN_PROGRESS",
        index=True
    )

    accuracy = Column(Float, nullable=True)
    completion_time_sec = Column(Float, nullable=True)
    reaction_time_ms = Column(Float, nullable=True)
    completion_rate = Column(Float, nullable=True, default=0.0)
    total_attempts = Column(Integer, nullable=True, default=0)
    correct_matches = Column(Integer, nullable=True, default=0)
    wrong_attempts = Column(Integer, nullable=True, default=0)

    started_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )
    completed_at = Column(DateTime, nullable=True)
    idempotency_key = Column(String(150), unique=True, nullable=True, index=True)

    __table_args__ = (
        Index("ix_game_sessions_child_game", "child_id", "game_id"),
    )

    child = relationship(
        "ChildProfile",
        back_populates="game_sessions"
    )

    events = relationship(
        "GameEvent",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="GameEvent.id"
    )


class GameEvent(Base):
    __tablename__ = "game_events"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(
        Integer,
        ForeignKey("game_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    event_type = Column(String(50), nullable=False, index=True)
    event_data = Column(Text, nullable=True)
    latency_ms = Column(Float, nullable=True)
    timestamp = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )

    session = relationship(
        "GameSession",
        back_populates="events"
    )


# ========================================================
# P6 VIDEO ASSESSMENTS
# ========================================================

class Assessment(Base):
    __tablename__ = "assessments"

    id = Column(String(64), primary_key=True, index=True)
    participant_id = Column(
        Integer,
        ForeignKey("child_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    status = Column(
        String(40),
        nullable=False,
        default="INITIATED",
        server_default="INITIATED",
        index=True
    )

    created_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )
    completed_at = Column(DateTime, nullable=True)

    child = relationship(
        "ChildProfile",
        back_populates="assessments"
    )

    video_assessments = relationship(
        "VideoAssessment",
        back_populates="assessment",
        cascade="all, delete-orphan",
        order_by="VideoAssessment.attempt_number"
    )

    @property
    def latest_video_assessment(self):
        """Returns the most recent video assessment attempt, or None."""
        return self.video_assessments[-1] if self.video_assessments else None


class VideoAssessment(Base):
    __tablename__ = "video_assessments"

    id = Column(Integer, primary_key=True, index=True)
    assessment_id = Column(
        String(64),
        ForeignKey("assessments.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    session_id = Column(String(100), nullable=False, index=True)
    attempt_number = Column(
        Integer,
        nullable=False,
        default=1,
        server_default="1"
    )
    status = Column(String(50), nullable=False, index=True)

    duration_seconds = Column(Float, nullable=True)
    valid_frame_ratio = Column(Float, nullable=True)
    feature_count = Column(Integer, nullable=True)

    # Actual MediaPipe summary metrics
    mediapipe_summary_json = Column(JSON, nullable=False, default=dict)

    # Actual ViT affective emotion processor outputs
    vit_dominant_emotion = Column(String(50), nullable=True)
    vit_emotion_scores = Column(JSON, nullable=False, default=dict)
    vit_interpretation = Column(Text, nullable=True)

    # Behavioral feature vector (from app.video.features)
    feature_vector_json = Column(JSON, nullable=True)

    # Biometric identity verification & liveness tracking
    verification_status = Column(String(50), nullable=True)
    liveness_status = Column(String(50), nullable=True)
    unverified_frames_excluded = Column(
        Integer,
        nullable=True,
        default=0,
        server_default="0"
    )

    # Model inference (None when video_model.pkl is absent)
    video_score = Column(Float, nullable=True)
    video_confidence = Column(Float, nullable=True)
    predicted_class = Column(Integer, nullable=True)

    detail = Column(Text, nullable=True)
    recovery_guidance = Column(Text, nullable=True)
    video_report_json = Column(JSON, nullable=False, default=dict)

    created_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        nullable=False
    )

    __table_args__ = (
        Index("ix_video_assessments_assessment_attempt", "assessment_id", "attempt_number"),
    )

    assessment = relationship(
        "Assessment",
        back_populates="video_assessments"
    )

