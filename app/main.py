import base64
import hmac
import json
import os
import sys
import uuid
import logging
import tempfile
import threading
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List, Set, Union

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, status, Request, Response, UploadFile, File, Form, Body, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import desc

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Core Machine Learning Pipelines
from app.model import load_best_model, load_metrics, load_feature_importance
from app.preprocess import load_scaler, get_feature_list
from app.utils import risk_level, top_features
from app.questionnaire import build_feature_vector_from_answers, QUESTIONS, FEATURE_ORDER

# Relational Storage Engine & Models
from app.database import (
    engine, Base, get_db, init_db, should_initialize_database,
    User, ChildProfile, ParticipantBiometrics, ScreeningTransaction, CognitiveGameLog,
    ClinicianParticipantAssignment, RefreshTokenSession,
    GameSession, GameEvent,
    Assessment, VideoAssessment
)
from app.assessment_services import CombinedVideoAssessmentService, IntegratedAssessmentService

# Authentication & Resource Authorization
from app.auth import (
    hash_password, verify_password, password_needs_rehash,
    create_access_token, decode_access_token, revoke_token,
    create_refresh_token, rotate_refresh_token, revoke_refresh_session,
    revoke_all_user_refresh_sessions,
    require_roles, get_current_user, get_current_access_token,
    require_admin_or_provision_key,
    verify_child_ownership, verify_child_caregiver_or_admin,
    get_authorized_child, get_caregiver_or_admin_child,
    rate_limit,
    ROLE_CAREGIVER, ROLE_CLINICIAN, ROLE_ADMIN, VALID_ROLES,
    TOKEN_EXPIRATION_SECONDS,
)

# Video Processing & Identity Verification
from app.video.service import run_video_session
from app.video.schemas import (
    VideoAnalyzeRequest, VideoAnalyzeResponse,
    BiometricEnrollRequest, BiometricEnrollResponse, BiometricStatusResponse,
    ScreeningReportResponse,
)
from app.video.fusion import hybrid_fusion
from app.video.config import ALLOW_SERVER_FILE_PATHS, ALLOWED_SOURCE_DIR
from app.video.verification import (
    get_face_embedder, serialize_embedding, deserialize_embedding,
    validate_and_process_enrollment_image,
    issue_liveness_challenge, read_liveness_challenge,
)

# Logging Configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# Initialize macOS camera authorization on main thread during module import
try:
    from app.video.camera_permission import initialize_camera_authorization
    initialize_camera_authorization()
except Exception as _cam_import_err:
    logger.debug("Top-level camera auth check: %s", _cam_import_err)

app_state: Dict[str, Any] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database schema only during normal local development startup.
    # Production deployments rely on Alembic migrations, and test runs use
    # isolated in-memory databases via dependency overrides.
    env_mode = os.environ.get("MINDBLOOM_ENV", "development").lower()
    if env_mode == "production":
        logger.info("Production mode: expecting database schema from Alembic migrations.")
    elif get_db in app.dependency_overrides or not should_initialize_database():
        logger.info("Skipping default database initialization (test/override mode active).")
    else:
        try:
            init_db(engine)
            logger.info("Database schema synchronized for local development.")
        except Exception as db_err:
            logger.error(f"Critical database initialization error: {str(db_err)}")

    logger.info("Loading model artefacts ...")
    try:
        app_state["model"] = load_best_model()
        app_state["scaler"] = load_scaler()
        app_state["feature_list"] = get_feature_list()
        app_state["metrics"] = load_metrics()
        app_state["feature_import"] = load_feature_importance()
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed loading artifacts: {str(e)}")
        app_state["model"] = None

    # Initialize macOS camera authorization on main thread safely
    try:
        from app.video.camera_permission import initialize_camera_authorization
        initialize_camera_authorization()
    except Exception as cam_err:
        logger.warning("Camera authorization initialization warning: %s", cam_err)

    yield
    logger.info("Shutting down...")

app = FastAPI(
    title="MindBloom Autism Risk Screening API",
    description="Multimodal autism screening with authentication, participant verification, and hybrid fusion",
    version="2.1.0",
    lifespan=lifespan,
)

DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get("MINDBLOOM_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ] or DEFAULT_ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach standard HTTP security headers to all API responses."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    if not request.url.path.startswith("/webcam-test"):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'",
        )
    if request.url.path.startswith(("/auth", "/api/v1/auth", "/profiles", "/api/v1/participants", "/api/v1/game-sessions", "/api/v1/assessments", "/predict", "/video")):
        response.headers.setdefault("Cache-Control", "no-store, no-cache, must-revalidate")
        response.headers.setdefault("Pragma", "no-cache")
    return response


# ========================================================
# PYDANTIC REQ / RESP COMMUNICATORS
# ========================================================

class RegisterInput(BaseModel):
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", description="Valid email address")
    password: str = Field(..., min_length=6, description="Minimum 6 characters")
    full_name: Optional[str] = Field(default=None, max_length=120)
    name: Optional[str] = Field(default=None, max_length=120)
    confirm_password: Optional[str] = None

class LoginInput(BaseModel):
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", description="Valid email address")
    password: str

class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = TOKEN_EXPIRATION_SECONDS
    user_id: int
    email: str
    role: str = "CAREGIVER"
    full_name: Optional[str] = None
    last_login_at: Optional[str] = None
    refresh_token: Optional[str] = None

class RefreshTokenInput(BaseModel):
    refresh_token: str

class LogoutInput(BaseModel):
    refresh_token: Optional[str] = None

class ChangePasswordInput(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=6, description="Minimum 6 characters")
    confirm_password: Optional[str] = None

class ProvisionClinicianInput(BaseModel):
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", description="Valid email address")
    password: str = Field(..., min_length=6, description="Minimum 6 characters")
    full_name: Optional[str] = Field(default=None, max_length=120)
    name: Optional[str] = Field(default=None, max_length=120)

class ClinicianAssignInput(BaseModel):
    clinician_id: int

class ProfileCreateInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    age_months: int = Field(..., ge=1, le=240)
    sex: str = Field(..., min_length=1, max_length=32)
    family_history_asd: bool = False
    jaundice_history: bool = False

class ProfileUpdateInput(BaseModel):
    name: Optional[str] = Field(default=None, max_length=120)
    age_months: Optional[int] = Field(default=None, ge=1, le=240)
    sex: Optional[str] = Field(default=None, max_length=32)
    family_history_asd: Optional[bool] = None
    jaundice_history: Optional[bool] = None
    user_id: Optional[int] = None
    caregiver_id: Optional[int] = None

class ProfileResponse(BaseModel):
    id: int
    child_id: int
    user_id: int
    caregiver_id: int
    name: str
    age_months: int
    sex: str
    family_history_asd: bool
    jaundice_history: bool
    has_biometrics: bool = False
    created_at: str

class PredictRequest(BaseModel):
    child_id: int
    features: Dict[str, Any]
    video_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    video_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mediapipe_summary: Optional[Dict[str, Any]] = None
    vit_summary: Optional[Dict[str, Any]] = None

class FeatureItem(BaseModel):
    feature: str
    importance: float

class PredictResponse(BaseModel):
    screening_id: Optional[int] = None
    questionnaire_score: float
    video_score: Optional[float] = None
    video_confidence: Optional[float] = None
    final_score: float
    risk_level: str
    top_features: List[FeatureItem]
    explanation: str
    models_evaluated: str
    disclaimer: str = "MindBloom is an experimental screening aid and not a diagnostic tool."

class GameLogInput(BaseModel):
    game_name: str
    accuracy: float
    completion_time_sec: float
    reaction_time_ms: float


class GameSessionStartInput(BaseModel):
    session_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    assessment_id: Optional[str] = None


class GameEventInput(BaseModel):
    event_type: str = Field(..., min_length=1, max_length=50)
    event_data: Optional[Union[Dict[str, Any], List[Any], str, int, float, bool]] = None
    latency_ms: Optional[float] = None


class GameSessionCompleteInput(BaseModel):
    accuracy: Optional[float] = Field(None, ge=0.0, le=100.0)
    completion_time_sec: Optional[float] = Field(None, ge=0.0)
    reaction_time_ms: Optional[float] = Field(None, ge=0.0)
    completion_rate: Optional[float] = Field(None, ge=0.0)
    total_attempts: Optional[int] = Field(None, ge=0)
    correct_matches: Optional[int] = Field(None, ge=0)
    wrong_attempts: Optional[int] = Field(None, ge=0)


class AssessmentCreateInput(BaseModel):
    participant_id: int


class AssessmentQuestionnaireSubmitInput(BaseModel):
    features: Dict[str, Any]


class VideoAssessmentStartInput(BaseModel):
    source: Optional[Union[int, str]] = 0
    duration_seconds: Optional[int] = 15
    enforce_verification: Optional[bool] = False
    assessment_id: Optional[str] = None
    challenge_action: Optional[str] = None
    challenge_token: Optional[str] = None

# ========================================================
# AUTHENTICATION & ROLE-BASED ACCESS CONTROL ENDPOINTS
# ========================================================

def _get_admin_provision_key() -> Optional[str]:
    """
    Retrieve the configured admin provisioning secret from the environment.
    Never falls back to a hardcoded secret. If unset, key-based provisioning
    is disabled and only an authenticated ADMIN user can provision clinicians.
    """
    configured = os.environ.get("MINDBLOOM_ADMIN_KEY", "").strip()
    return configured or None


@app.post(
    "/auth/register",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth_register", max_requests=20, window_seconds=60))],
)
@app.post(
    "/api/v1/auth/register",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth_register", max_requests=20, window_seconds=60))],
)
def register(user_data: RegisterInput, db: Session = Depends(get_db)):
    """
    Register a new user account.
    Public registration strictly creates CAREGIVER accounts only.
    Role escalation via public registration is completely prevented.
    """
    if user_data.confirm_password is not None and user_data.confirm_password != user_data.password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password and confirmation password do not match."
        )

    normalized_email = user_data.email.strip().casefold()
    if not normalized_email.endswith("@gmail.com"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Caregiver registration requires a valid @gmail.com email address.",
        )
    existing = db.query(User).filter(User.email == normalized_email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An account with this email already exists."
        )

    try:
        hashed = hash_password(user_data.password)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    resolved_name = (user_data.full_name or user_data.name or "").strip() or None

    new_user = User(
        email=normalized_email,
        full_name=resolved_name,
        hashed_password=hashed,
        role=ROLE_CAREGIVER,  # Strictly CAREGIVER
        is_active=True,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    logger.info("Registered user %s (ID: %s, Role: %s)", new_user.email, new_user.id, new_user.role)
    return {
        "status": "Success",
        "user_id": new_user.id,
        "email": new_user.email,
        "full_name": new_user.full_name,
        "role": new_user.role,
        "message": "User registered successfully."
    }

@app.post(
    "/auth/login",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit("auth_login", max_requests=20, window_seconds=60))],
)
@app.post(
    "/api/v1/auth/login",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit("auth_login", max_requests=20, window_seconds=60))],
)
def login(credentials: LoginInput, db: Session = Depends(get_db)):
    """Authenticate a user, issue access and refresh tokens, and upgrade legacy password hashes."""

    normalized_email = credentials.email.strip().casefold()

    user = db.query(User).filter(
        User.email == normalized_email
    ).first()

    if not user or not verify_password(
        credentials.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not getattr(user, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated.",
        )

    # Upgrade an older PBKDF2 hash to Argon2id after successful login.
    if password_needs_rehash(user.hashed_password):
        try:
            user.hashed_password = hash_password(credentials.password)
            db.add(user)
            db.commit()
            db.refresh(user)

            logger.info(
                "Password hash upgraded for user ID %s",
                user.id
            )

        except Exception:
            db.rollback()
            logger.exception(
                "Password hash upgrade failed for user ID %s",
                user.id
            )

    user.last_login_at = datetime.utcnow()
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
    )

    refresh_token = create_refresh_token(
        user_id=user.id,
        db=db,
    )

    logger.info("User logged in: %s (ID: %s, Role: %s)", user.email, user.id, user.role)

    return AuthTokenResponse(
        access_token=token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=TOKEN_EXPIRATION_SECONDS,
        user_id=user.id,
        email=user.email,
        role=user.role,
        full_name=user.full_name,
        last_login_at=user.last_login_at.isoformat() if user.last_login_at else None,
    )

@app.post(
    "/auth/refresh",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit("auth_refresh", max_requests=30, window_seconds=60))],
)
@app.post(
    "/api/v1/auth/refresh",
    response_model=AuthTokenResponse,
    dependencies=[Depends(rate_limit("auth_refresh", max_requests=30, window_seconds=60))],
)
def refresh_token_endpoint(
    payload: RefreshTokenInput,
    db: Session = Depends(get_db)
):
    """
    Rotate a refresh token, issuing a new access token and a new refresh token.
    Detects token reuse and revokes entire token family on compromise.
    """
    rotated = rotate_refresh_token(payload.refresh_token, db)
    return AuthTokenResponse(
        access_token=rotated["access_token"],
        refresh_token=rotated["refresh_token"],
        token_type="bearer",
        expires_in=rotated.get("expires_in", TOKEN_EXPIRATION_SECONDS),
        user_id=rotated["user_id"],
        email=rotated["email"],
        role=rotated["role"],
        full_name=rotated.get("full_name"),
        last_login_at=rotated.get("last_login_at"),
    )

@app.post(
    "/auth/logout",
    dependencies=[Depends(rate_limit("auth_logout", max_requests=30, window_seconds=60))],
)
@app.post(
    "/api/v1/auth/logout",
    dependencies=[Depends(rate_limit("auth_logout", max_requests=30, window_seconds=60))],
)
def logout(
    request: Request,
    payload: Optional[LogoutInput] = Body(default=None),
    current_token: str = Depends(get_current_access_token),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Invalidate current bearer token and revoke refresh session(s) for the user."""
    revoke_token(current_token, db=db)

    supplied_refresh = (
        (payload.refresh_token if payload and payload.refresh_token else None)
        or request.headers.get("X-Refresh-Token")
    )
    if supplied_refresh:
        revoke_refresh_session(supplied_refresh, db=db, user_id=current_user.id)

    # Ensure all active refresh sessions for this user are revoked upon logout
    revoke_all_user_refresh_sessions(current_user.id, db=db)

    logger.info("User logged out: ID %s", current_user.id)
    return {"status": "Success", "message": "Logged out successfully."}

@app.get("/auth/me")
@app.get("/api/v1/auth/me")
def get_me(current_user: User = Depends(get_current_user)):
    """Retrieve profile of authenticated user including role, profile metadata, and active status."""
    return {
        "user_id": current_user.id,
        "email": current_user.email,
        "full_name": getattr(current_user, "full_name", None),
        "role": current_user.role,
        "is_active": bool(getattr(current_user, "is_active", True)),
        "last_login_at": (
            current_user.last_login_at.isoformat()
            if getattr(current_user, "last_login_at", None) is not None
            else None
        ),
        "created_at": current_user.created_at.isoformat() if current_user.created_at else None
    }

@app.post(
    "/auth/change-password",
    dependencies=[Depends(rate_limit("auth_change_password", max_requests=10, window_seconds=60))],
)
@app.post(
    "/api/v1/auth/change-password",
    dependencies=[Depends(rate_limit("auth_change_password", max_requests=10, window_seconds=60))],
)
def change_password(
    payload: ChangePasswordInput,
    current_token: str = Depends(get_current_access_token),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Change password for an authenticated, active user.
    Verifies current password, rejects identical new password, validates optional
    confirmation password, hashes with Argon2id, updates updated_at, and revokes
    all refresh sessions plus the current Bearer access token.
    """
    if not verify_password(payload.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    if payload.new_password == payload.current_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from the current password.",
        )

    if payload.confirm_password is not None and payload.confirm_password != payload.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password and confirmation password do not match.",
        )

    try:
        new_hashed = hash_password(payload.new_password)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    current_user.hashed_password = new_hashed
    current_user.updated_at = datetime.utcnow()
    db.add(current_user)
    db.commit()
    db.refresh(current_user)

    # Revoke all refresh sessions for this user
    revoke_all_user_refresh_sessions(current_user.id, db=db)

    # Revoke current Bearer access token
    revoke_token(current_token, db=db)

    logger.info("Password changed and active sessions revoked for user ID %s", current_user.id)
    return {
        "status": "Success",
        "message": "Password changed successfully. Please log in again.",
    }

@app.post(
    "/auth/provision-clinician",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth_provision", max_requests=10, window_seconds=60))],
)
@app.post(
    "/api/v1/auth/provision-clinician",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth_provision", max_requests=10, window_seconds=60))],
)
def provision_clinician(
    payload: ProvisionClinicianInput,
    _admin_caller: Optional[User] = Depends(require_admin_or_provision_key),
    db: Session = Depends(get_db)
):
    """
    Protected trusted mechanism to provision clinician accounts.
    Requires header 'X-MindBloom-Admin-Key' matching configured environment secret
    OR an authenticated active user with ADMIN role.
    """
    normalized_email = payload.email.strip().casefold()
    resolved_name = (payload.full_name or payload.name or "").strip() or None
    existing_user = db.query(User).filter(User.email == normalized_email).first()

    if existing_user:
        if existing_user.role == ROLE_ADMIN:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot downgrade an administrator account to clinician."
            )
        if existing_user.role == ROLE_CLINICIAN:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Clinician account with this email already exists."
            )
        existing_user.role = ROLE_CLINICIAN
        existing_user.hashed_password = hash_password(payload.password)
        if resolved_name is not None:
            existing_user.full_name = resolved_name
        existing_user.is_active = True
        db.commit()
        db.refresh(existing_user)
        revoke_all_user_refresh_sessions(existing_user.id, db)
        return {
            "status": "Success",
            "user_id": existing_user.id,
            "email": existing_user.email,
            "full_name": existing_user.full_name,
            "role": existing_user.role,
            "message": "Existing user upgraded to clinician successfully."
        }

    hashed = hash_password(payload.password)
    new_clinician = User(
        email=normalized_email,
        full_name=resolved_name,
        hashed_password=hashed,
        role=ROLE_CLINICIAN,
        is_active=True,
    )
    db.add(new_clinician)
    db.commit()
    db.refresh(new_clinician)

    logger.info("Provisioned clinician %s (ID: %s)", new_clinician.email, new_clinician.id)
    return {
        "status": "Success",
        "user_id": new_clinician.id,
        "email": new_clinician.email,
        "full_name": new_clinician.full_name,
        "role": new_clinician.role,
        "message": "Clinician provisioned successfully."
    }

@app.post("/profiles/{child_id}/assign-clinician", status_code=status.HTTP_201_CREATED)
def assign_clinician_to_child(
    assignment_input: ClinicianAssignInput,
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Explicitly assign a clinician to a child profile.
    Can only be performed by the caregiver owner of the child or an administrator.
    """
    clinician = db.query(User).filter(User.id == assignment_input.clinician_id).first()
    if not clinician or clinician.role != ROLE_CLINICIAN or not getattr(clinician, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The specified user is not an active registered clinician."
        )

    existing = db.query(ClinicianParticipantAssignment).filter(
        ClinicianParticipantAssignment.clinician_id == clinician.id,
        ClinicianParticipantAssignment.child_id == child.id
    ).first()

    if existing:
        if getattr(existing, "assignment_status", "ACTIVE") == "ACTIVE":
            return {
                "status": "Success",
                "message": "Clinician is already assigned to this participant.",
                "assignment_id": existing.id,
                "clinician_id": clinician.id,
                "child_id": child.id,
                "assignment_status": existing.assignment_status,
            }
        existing.assignment_status = "ACTIVE"
        existing.assigned_by = current_user.id
        existing.assigned_at = datetime.utcnow()
        db.add(existing)
        db.commit()
        db.refresh(existing)
        logger.info("Reactivated clinician %s assignment to child profile %s by user %s", clinician.id, child.id, current_user.id)
        return {
            "status": "Success",
            "message": "Clinician assignment reactivated successfully.",
            "assignment_id": existing.id,
            "clinician_id": clinician.id,
            "child_id": child.id,
            "assignment_status": existing.assignment_status,
        }

    new_assignment = ClinicianParticipantAssignment(
        clinician_id=clinician.id,
        child_id=child.id,
        assigned_by=current_user.id,
        assigned_at=datetime.utcnow(),
        assignment_status="ACTIVE",
    )
    db.add(new_assignment)
    db.commit()
    db.refresh(new_assignment)

    logger.info("Assigned clinician %s to child profile %s by user %s", clinician.id, child.id, current_user.id)
    return {
        "status": "Success",
        "message": "Clinician assigned successfully.",
        "assignment_id": new_assignment.id,
        "clinician_id": clinician.id,
        "child_id": child.id,
        "assignment_status": new_assignment.assignment_status,
    }

@app.delete("/profiles/{child_id}/assign-clinician/{clinician_id}")
def unassign_clinician_from_child(
    clinician_id: int,
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    db: Session = Depends(get_db)
):
    """
    Soft-revoke an explicit clinician assignment from a child profile
    by setting assignment_status = "REVOKED".
    Can only be performed by the caregiver owner or an administrator.
    """
    assignment = db.query(ClinicianParticipantAssignment).filter(
        ClinicianParticipantAssignment.clinician_id == clinician_id,
        ClinicianParticipantAssignment.child_id == child.id
    ).first()

    if not assignment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assignment not found."
        )

    assignment.assignment_status = "REVOKED"
    db.add(assignment)
    db.commit()
    db.refresh(assignment)
    return {
        "status": "Success",
        "message": "Clinician assignment removed.",
        "assignment_id": assignment.id,
        "assignment_status": assignment.assignment_status,
    }

# ========================================================
# HEALTH (PUBLIC) & QUESTIONNAIRE (AUTHENTICATED)
# ========================================================

@app.get("/health")
def health():
    return {
        "status": "ok" if app_state.get("model") else "model_not_loaded",
        "model_ready": app_state.get("model") is not None,
    }

@app.get("/webcam-test", response_class=FileResponse, include_in_schema=False)
def webcam_test(current_user: User = Depends(get_current_user)):
    """Serve the local browser webcam verification test page (authenticated, non-production only)."""
    if os.environ.get("MINDBLOOM_ENV", "development").lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Debug webcam test page is disabled in production.",
        )
    return FileResponse(
        os.path.join(os.path.dirname(__file__), "webcam_test.html"),
        media_type="text/html",
    )

@app.post(
    "/video/challenge",
    dependencies=[Depends(rate_limit("video_challenge", max_requests=30, window_seconds=60))],
)
def create_video_challenge(current_user: User = Depends(get_current_user)):
    """Create an unpredictable, short-lived prompt for webcam liveness."""
    return issue_liveness_challenge()

@app.get("/questions")
def get_questions(current_user: User = Depends(get_current_user)):
    return {"total": len(QUESTIONS), "questions": QUESTIONS}

# ========================================================
# CHILD PROFILE / PARTICIPANT ENDPOINTS (RESOURCE-LEVEL AUTHORIZATION)
# ========================================================

def _serialize_child_profile(child: ChildProfile) -> Dict[str, Any]:
    """Serialize a ChildProfile ORM instance with legacy and v1 compatibility fields."""
    return {
        "id": child.id,
        "child_id": child.id,
        "user_id": child.user_id,
        "caregiver_id": child.user_id,
        "name": child.name,
        "age_months": child.age_months,
        "sex": child.sex,
        "family_history_asd": bool(child.family_history_asd),
        "jaundice_history": bool(child.jaundice_history),
        "has_biometrics": child.biometrics is not None,
        "created_at": child.created_at.isoformat() if child.created_at else None,
    }


@app.post("/profiles/", status_code=status.HTTP_201_CREATED)
@app.post("/profiles", status_code=status.HTTP_201_CREATED)
@app.post("/api/v1/participants", status_code=status.HTTP_201_CREATED)
@app.post("/api/v1/participants/", status_code=status.HTTP_201_CREATED)
def create_child_profile(
    profile: ProfileCreateInput,
    current_user: User = Depends(require_roles(ROLE_CAREGIVER, ROLE_ADMIN)),
    db: Session = Depends(get_db)
):
    """Create a new child profile owned by the authenticated caregiver (or admin)."""
    cleaned_name = profile.name.strip()
    cleaned_sex = profile.sex.strip()
    if not cleaned_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Participant name cannot be empty.",
        )
    if not cleaned_sex:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Participant sex cannot be empty.",
        )

    db_profile = ChildProfile(
        user_id=current_user.id,
        name=cleaned_name,
        age_months=profile.age_months,
        sex=cleaned_sex,
        family_history_asd=profile.family_history_asd,
        jaundice_history=profile.jaundice_history,
    )
    db.add(db_profile)
    db.commit()
    db.refresh(db_profile)
    logger.info("Created child profile %s for user %s", db_profile.id, current_user.id)
    return {
        "status": "Success",
        **_serialize_child_profile(db_profile),
    }


@app.get("/profiles/", response_model=List[ProfileResponse])
@app.get("/profiles", response_model=List[ProfileResponse])
@app.get("/api/v1/participants", response_model=List[ProfileResponse])
@app.get("/api/v1/participants/", response_model=List[ProfileResponse])
def list_child_profiles(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Retrieve child profiles accessible to the user:
    - Caregivers: profiles they created directly.
    - Clinicians: strictly profiles explicitly and actively assigned to them.
    - Admins: all profiles.
    """
    if current_user.role == ROLE_CLINICIAN:
        assigned_child_ids = [
            a.child_id
            for a in db.query(ClinicianParticipantAssignment).filter(
                ClinicianParticipantAssignment.clinician_id == current_user.id,
                ClinicianParticipantAssignment.assignment_status == "ACTIVE",
            ).all()
        ]
        if not assigned_child_ids:
            profiles = []
        else:
            profiles = db.query(ChildProfile).filter(
                ChildProfile.id.in_(assigned_child_ids)
            ).all()
    elif current_user.role == ROLE_ADMIN:
        profiles = db.query(ChildProfile).all()
    elif current_user.role == ROLE_CAREGIVER:
        profiles = db.query(ChildProfile).filter(ChildProfile.user_id == current_user.id).all()
    else:
        profiles = []

    return [
        ProfileResponse(
            id=p.id,
            child_id=p.id,
            user_id=p.user_id,
            caregiver_id=p.user_id,
            name=p.name,
            age_months=p.age_months,
            sex=p.sex,
            family_history_asd=bool(p.family_history_asd),
            jaundice_history=bool(p.jaundice_history),
            has_biometrics=p.biometrics is not None,
            created_at=p.created_at.isoformat() if p.created_at else ""
        )
        for p in profiles
    ]


@app.get("/profiles/{child_id}")
@app.get("/api/v1/participants/{child_id}")
def get_child_profile(
    child: ChildProfile = Depends(get_authorized_child),
):
    """Retrieve details for a specific child profile owned by or assigned to the user."""
    return _serialize_child_profile(child)


@app.patch("/profiles/{child_id}")
@app.patch("/api/v1/participants/{child_id}")
def update_child_profile(
    payload: ProfileUpdateInput,
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Partially update a participant profile (owning caregiver or admin only).
    Rejects any attempt to reassign caregiver ownership (user_id / caregiver_id).
    """
    if "user_id" in payload.model_fields_set or "caregiver_id" in payload.model_fields_set:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Participant caregiver ownership cannot be modified.",
        )

    updatable_fields = {
        "name",
        "age_months",
        "sex",
        "family_history_asd",
        "jaundice_history",
    }
    provided_updatable = updatable_fields & payload.model_fields_set
    if not provided_updatable:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one participant field must be provided for update.",
        )

    if "name" in payload.model_fields_set:
        if payload.name is None or not payload.name.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Participant name cannot be empty.",
            )
        child.name = payload.name.strip()

    if "age_months" in payload.model_fields_set:
        if payload.age_months is None or payload.age_months <= 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Participant age_months must be a positive integer.",
            )
        child.age_months = payload.age_months

    if "sex" in payload.model_fields_set:
        if payload.sex is None or not payload.sex.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Participant sex cannot be empty.",
            )
        child.sex = payload.sex.strip()

    if "family_history_asd" in payload.model_fields_set:
        if payload.family_history_asd is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="family_history_asd must be a boolean value.",
            )
        child.family_history_asd = payload.family_history_asd

    if "jaundice_history" in payload.model_fields_set:
        if payload.jaundice_history is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="jaundice_history must be a boolean value.",
            )
        child.jaundice_history = payload.jaundice_history

    db.add(child)
    db.commit()
    db.refresh(child)
    logger.info("Updated child profile %s by user %s", child.id, current_user.id)
    return {
        "status": "Success",
        **_serialize_child_profile(child),
    }


@app.delete("/profiles/{child_id}")
@app.delete("/api/v1/participants/{child_id}")
def delete_child_profile(
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Delete a child profile and all associated data (owning caregiver or admin only)."""
    deleted_child_id = child.id
    db.delete(child)
    db.commit()
    logger.info("Deleted child profile %s by user %s", deleted_child_id, current_user.id)
    return {
        "status": "Success",
        "id": deleted_child_id,
        "child_id": deleted_child_id,
        "message": f"Child profile {deleted_child_id} deleted successfully.",
    }

# ========================================================
# PARTICIPANT BIOMETRIC ENROLLMENT & PRIVACY
# ========================================================

def save_biometric_template(
    child_id: int,
    caregiver_name: str,
    embedding: np.ndarray,
    model_name: str,
    db: Session
) -> BiometricEnrollResponse:
    """Helper to persist protected 512-dim embedding and consent record."""
    serialized_template = serialize_embedding(embedding)
    existing_biometric = db.query(ParticipantBiometrics).filter(ParticipantBiometrics.child_id == child_id).first()
    if existing_biometric:
        existing_biometric.consent_obtained = True
        existing_biometric.consent_caregiver_name = caregiver_name
        existing_biometric.consent_timestamp = datetime.utcnow()
        existing_biometric.face_template = serialized_template
        existing_biometric.template_model = model_name
        existing_biometric.embedding_dimension = len(embedding)
        existing_biometric.updated_at = datetime.utcnow()
    else:
        new_bio = ParticipantBiometrics(
            child_id=child_id,
            consent_obtained=True,
            consent_caregiver_name=caregiver_name,
            consent_timestamp=datetime.utcnow(),
            face_template=serialized_template,
            template_model=model_name,
            embedding_dimension=len(embedding),
        )
        db.add(new_bio)

    db.commit()
    logger.info("Enrolled reference face template for child %s with caregiver consent (%s)", child_id, model_name)

    return BiometricEnrollResponse(
        status="Success",
        child_id=child_id,
        consent_obtained=True,
        enrolled_at=datetime.utcnow().isoformat(),
        template_model=model_name,
        embedding_dimension=len(embedding),
        detail="Biometric reference template securely generated and saved. Raw image was not retained."
    )


@app.post(
    "/profiles/{child_id}/enroll-face/upload",
    response_model=BiometricEnrollResponse,
    dependencies=[Depends(rate_limit("biometric_enroll", max_requests=15, window_seconds=60))],
)
async def enroll_child_face_upload(
    file: UploadFile = File(...),
    caregiver_consent: bool = Form(...),
    caregiver_name: str = Form(...),
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    db: Session = Depends(get_db)
):
    """
    Option A: Upload a photo of the child (owning caregiver or admin only).
    Validates file format, size, dimensions, face suitability, and sharpness.
    Extracts protected normalized 512-dim embedding without retaining raw image bytes.
    """
    if not caregiver_consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Caregiver consent is required before enrolling biometric facial data."
        )

    try:
        image_bytes = await file.read()
    except Exception as read_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read uploaded image file: {read_err}"
        )

    is_valid, face_rgb, error_msg = validate_and_process_enrollment_image(
        image_bytes, filename=file.filename
    )
    if not is_valid or face_rgb is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_msg or "Invalid image file for enrollment."
        )

    embedder = get_face_embedder()
    embedding = embedder.extract_embedding(face_rgb)
    if embedding is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to generate a valid face template from the uploaded photo."
        )

    return save_biometric_template(
        child_id=child.id,
        caregiver_name=caregiver_name,
        embedding=embedding,
        model_name=embedder.model_name,
        db=db
    )


@app.post(
    "/profiles/{child_id}/enroll-face/capture",
    response_model=BiometricEnrollResponse,
    dependencies=[Depends(rate_limit("biometric_enroll", max_requests=15, window_seconds=60))],
)
def enroll_child_face_capture(
    enroll_req: BiometricEnrollRequest,
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    db: Session = Depends(get_db)
):
    """
    Option B: Camera-captured photo of the child (owning caregiver or admin only).
    Validates face presence, sharpness, and single participant.
    Extracts protected normalized 512-dim embedding without retaining raw image bytes.
    """
    if not enroll_req.caregiver_consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Caregiver consent is required before enrolling biometric facial data."
        )

    if not enroll_req.image_base64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Camera capture enrollment requires base64-encoded image data."
        )

    raw_b64 = enroll_req.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 image data: {exc}"
        )

    is_valid, face_rgb, error_msg = validate_and_process_enrollment_image(
        image_bytes, filename="camera_capture.jpg"
    )
    if not is_valid or face_rgb is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=error_msg or "Invalid captured image for enrollment."
        )

    embedder = get_face_embedder()
    embedding = embedder.extract_embedding(face_rgb)
    if embedding is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to generate a valid face template from the captured photo."
        )

    return save_biometric_template(
        child_id=child.id,
        caregiver_name=enroll_req.caregiver_name,
        embedding=embedding,
        model_name=embedder.model_name,
        db=db
    )


@app.post(
    "/profiles/{child_id}/enroll-face",
    response_model=BiometricEnrollResponse,
    dependencies=[Depends(rate_limit("biometric_enroll", max_requests=15, window_seconds=60))],
)
def enroll_child_face(
    enroll_req: BiometricEnrollRequest,
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    db: Session = Depends(get_db)
):
    """
    Consent-based reference face template enrollment for a child profile
    (owning caregiver or admin only).
    Generates a protected, normalized 512-dim embedding.
    Never stores raw facial pixels.
    """
    # 1. Enforce explicit caregiver consent
    if not enroll_req.caregiver_consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Caregiver consent is required before enrolling biometric facial data."
        )

    # 2. Extract or decode reference face image
    face_rgb = None
    if enroll_req.image_base64:
        raw_b64 = enroll_req.image_base64
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid base64 image data: {exc}"
            )
        is_valid, face_rgb, error_msg = validate_and_process_enrollment_image(
            image_bytes, filename="enrollment.jpg"
        )
        if not is_valid or face_rgb is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_msg or "Invalid image provided for enrollment."
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A real reference image is required. Use the upload or capture enrollment endpoint.",
        )

    embedder = get_face_embedder()
    embedding = embedder.extract_embedding(face_rgb)
    if embedding is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Failed to generate a valid face template from the provided image."
        )

    return save_biometric_template(
        child_id=child.id,
        caregiver_name=enroll_req.caregiver_name,
        embedding=embedding,
        model_name=embedder.model_name,
        db=db
    )

@app.get("/profiles/{child_id}/biometrics", response_model=BiometricStatusResponse)
def get_biometric_status(
    child: ChildProfile = Depends(get_authorized_child),
):
    """Check participant biometric enrollment status."""
    bio = child.biometrics
    if not bio:
        return BiometricStatusResponse(
            child_id=child.id,
            is_enrolled=False,
            consent_obtained=False
        )

    return BiometricStatusResponse(
        child_id=child.id,
        is_enrolled=True,
        consent_obtained=bio.consent_obtained,
        consent_caregiver_name=bio.consent_caregiver_name,
        enrolled_at=bio.enrolled_at.isoformat() if bio.enrolled_at else None,
        template_model=bio.template_model
    )

@app.delete("/profiles/{child_id}/biometrics")
def delete_biometric_data(
    child: ChildProfile = Depends(get_caregiver_or_admin_child),
    db: Session = Depends(get_db)
):
    """Permanently delete biometric templates for child profile (Right to Erasure — caregiver or admin only)."""
    if child.biometrics:
        db.delete(child.biometrics)
        db.commit()
        logger.info("Deleted biometric template for child %s upon user request", child.id)

    return {
        "status": "Success",
        "message": f"Biometric reference data for child {child.id} has been permanently deleted."
    }

# ========================================================
# QUESTIONNAIRE & HYBRID PREDICTION ENDPOINTS
# ========================================================

@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(rate_limit("compute_predict", max_requests=30, window_seconds=60))],
)
def predict(
    request: PredictRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Calculate questionnaire risk score and optional hybrid fusion with video score.
    Does NOT fabricate video predictions when video is absent.
    """
    if app_state.get("model") is None:
        raise HTTPException(status_code=503, detail="Questionnaire model not loaded.")

    child = verify_child_ownership(request.child_id, current_user, db)

    model = app_state["model"]
    scaler = app_state["scaler"]
    feature_import = app_state.get("feature_import", {})

    try:
        X_raw = build_feature_vector_from_answers(request.features)
        X_scaled = scaler.transform([X_raw])
        q_score = float(model.predict_proba(X_scaled)[0][1])

        # Integrate Hybrid Fusion
        if request.video_score is not None:
            fusion_result = hybrid_fusion(
                questionnaire_score=q_score,
                video_score=request.video_score,
                video_confidence=request.video_confidence
            )
            final_score = fusion_result["hybrid_risk_score"]
            models_evaluated = "questionnaire+video_hybrid"
            explanation = (
                f"Hybrid risk score is {final_score:.2f} combining questionnaire ({q_score:.2f}, "
                f"weight {fusion_result['alpha']:.2f}) and video ({request.video_score:.2f}, "
                f"weight {1.0 - fusion_result['alpha']:.2f})."
            )
        else:
            final_score = q_score
            models_evaluated = "questionnaire_only"
            explanation = (
                f"Questionnaire-only risk score is {final_score:.2f}. "
                "No video assessment score was factored into this result."
            )

        risk = risk_level(final_score)

        top_fi = []
        if feature_import:
            for f in top_features(feature_import, n=3):
                top_fi.append(FeatureItem(**f))

        # Persist screening record associated with the child
        screening_record = ScreeningTransaction(
            child_id=child.id,
            questionnaire_score=round(q_score, 4),
            video_score=round(request.video_score, 4) if request.video_score is not None else None,
            video_confidence=round(request.video_confidence, 4) if request.video_confidence is not None else None,
            hybrid_risk_score=round(final_score, 4),
            risk_tier=risk,
            verification_status="verified" if request.video_score is not None else "not_applicable",
            models_evaluated=models_evaluated
        )
        db.add(screening_record)
        db.commit()

        logger.info("Screening saved for child %s: final_score=%.2f risk=%s", child.id, final_score, risk)

        return PredictResponse(
            questionnaire_score=round(q_score, 4),
            video_score=round(request.video_score, 4) if request.video_score is not None else None,
            video_confidence=round(request.video_confidence, 4) if request.video_confidence is not None else None,
            final_score=round(final_score, 4),
            risk_level=risk,
            top_features=top_fi,
            explanation=explanation,
            models_evaluated=models_evaluated,
            disclaimer="MindBloom is an experimental screening aid and not a diagnostic tool."
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /predict endpoint")
        raise HTTPException(status_code=400, detail=str(e))

# ========================================================
# VIDEO ANALYSIS WITH PARTICIPANT VERIFICATION
# ========================================================

_ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
_ACTIVE_UPLOAD_TEMP_PATHS: Set[str] = set()
_ACTIVE_UPLOAD_LOCK = threading.Lock()
_MACOS_SYSTEM_ROOT_SYMLINKS = {"/tmp", "/var", "/etc"}


def _contains_symlink_component(path_str: str, trusted_base_dir: Optional[str] = None) -> bool:
    """
    Return True if `path_str` or any of its parent directory components is a
    symbolic link. Walks from the leaf component up to `trusted_base_dir` (when
    specified) and up to the filesystem root, ignoring OS-level root firmlinks
    such as `/var` -> `/private/var` on macOS.
    """
    if os.path.islink(path_str):
        return True

    abs_path = os.path.abspath(path_str)
    stop_dir = os.path.abspath(trusted_base_dir) if trusted_base_dir else None

    curr = abs_path
    while True:
        if curr not in _MACOS_SYSTEM_ROOT_SYMLINKS and os.path.islink(curr):
            return True
        if stop_dir and curr == stop_dir:
            break
        parent = os.path.dirname(curr)
        if parent == curr:
            break
        curr = parent

    return False


def _validate_and_resolve_video_source(raw_source: str):
    """
    Validate and resolve the requested video source.

    - Webcam device indices must be non-negative ASCII digits in [0, 9].
    - Temporary uploaded files are only permitted when registered in
      `_ACTIVE_UPLOAD_TEMP_PATHS` by `POST /video/analyze/upload` during the
      active request lifecycle. External callers to `POST /video/analyze`
      cannot reference `/tmp` files directly.
    - Server-side file paths require `ALLOW_SERVER_FILE_PATHS=True`, must not
      contain `..` traversal segments or symbolic links in the leaf or any
      parent directory component, must have a supported video extension, and
      must canonicalize (`os.path.realpath`) inside `ALLOWED_SOURCE_DIR`.
    """
    if not isinstance(raw_source, str) or not raw_source.strip() or "\x00" in raw_source:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid video source specification.",
        )

    cleaned = raw_source.strip()
    if cleaned.isascii() and cleaned.isdigit():
        cam_idx = int(cleaned)
        if 0 <= cam_idx < 10:
            return cam_idx
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webcam device index must be between 0 and 9.",
        )

    raw_parts = cleaned.replace("\\", "/").split("/")
    if ".." in raw_parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal segments are not permitted in video sources.",
        )

    if _contains_symlink_component(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Symbolic links are not permitted as video sources.",
        )

    real_source = os.path.realpath(cleaned)
    ext = os.path.splitext(real_source)[1].lower()

    with _ACTIVE_UPLOAD_LOCK:
        is_active_upload = real_source in _ACTIVE_UPLOAD_TEMP_PATHS

    if is_active_upload:
        if ext not in _ALLOWED_VIDEO_EXTENSIONS or not os.path.isfile(real_source):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Temporary uploaded video file is invalid or missing.",
            )
        return real_source

    if not ALLOW_SERVER_FILE_PATHS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server-side video file paths are disabled. Use a webcam index or upload a video file.",
        )

    if _contains_symlink_component(cleaned, trusted_base_dir=ALLOWED_SOURCE_DIR):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Symbolic links are not permitted as video sources.",
        )

    real_allowed_root = os.path.realpath(ALLOWED_SOURCE_DIR)
    try:
        within_allowed = os.path.commonpath([real_source, real_allowed_root]) == real_allowed_root
    except ValueError:
        within_allowed = False

    if (
        not within_allowed
        or ext not in _ALLOWED_VIDEO_EXTENSIONS
        or not os.path.isfile(real_source)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Video source must be an existing supported video file under the configured source directory.",
        )

    return real_source


@app.post(
    "/video/analyze",
    response_model=VideoAnalyzeResponse,
    dependencies=[Depends(rate_limit("compute_video", max_requests=30, window_seconds=60))],
)
def analyze_video(
    request: VideoAnalyzeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Run video screening with participant identity verification.
    Ensures that only the enrolled participant's behavioral data is collected.
    """
    child = verify_child_ownership(request.child_id, current_user, db)

    # Validate source path / camera index before running session
    source = _validate_and_resolve_video_source(request.source)

    # Check biometric reference template when verification is requested.
    # Enrollment is optional: if no consented template exists, skip biometric
    # matching and record honest verification_status instead of blocking.
    reference_template = None
    effective_enforce = bool(request.enforce_verification)
    skipped_no_template = False
    if effective_enforce:
        bio = child.biometrics
        if not bio or not bio.consent_obtained:
            logger.info("Child %s has no enrolled biometric template; skipping identity verification.", child.id)
            effective_enforce = False
            skipped_no_template = True
        else:
            try:
                reference_template = deserialize_embedding(bio.face_template)
            except Exception as exc:
                logger.error("Failed deserializing template for child %s: %s", child.id, exc)
                return VideoAnalyzeResponse(
                    status="error",
                    detail="Corrupted biometric reference template.",
                    recovery_guidance="Please re-enroll the child's reference photo."
                )

    challenge_action = read_liveness_challenge(request.challenge_token) if effective_enforce else None
    if effective_enforce and challenge_action is None:
        return VideoAnalyzeResponse(status="liveness_failed", verification_status="liveness_failed",
                                    liveness_status="missing_or_expired_challenge",
                                    detail="A valid, unexpired server-issued liveness challenge is required.")

    try:
        result = run_video_session(
            source=source,
            duration_seconds=request.duration_seconds,
            reference_template=reference_template,
            enforce_verification=effective_enforce,
            challenge_action=challenge_action,
        )
    except Exception as exc:
        logger.exception("Video session crashed")
        raise HTTPException(status_code=500, detail=str(exc))

    if skipped_no_template:
        result.verification_status = "Reference photo not enrolled"

    logger.info(
        "Video analysis for child %s: status=%s verification=%s score=%s",
        child.id, result.status, result.verification_status, result.video_score
    )

    # If successful video score produced, persist transaction
    if result.status == "success" and result.video_score is not None:
        screening_record = ScreeningTransaction(
            child_id=child.id,
            questionnaire_score=0.0,
            video_score=result.video_score,
            video_confidence=result.video_confidence,
            hybrid_risk_score=result.video_score,
            risk_tier=risk_level(result.video_score),
            verification_status="verified",
            models_evaluated="video_rf"
        )
        db.add(screening_record)
        db.commit()

    # Persist assessment-linked VideoAssessment record when assessment_id is provided
    req_assessment_id = getattr(request, "assessment_id", None)
    if req_assessment_id:
        asm = db.query(Assessment).filter(
            Assessment.id == req_assessment_id,
            Assessment.participant_id == child.id,
        ).first()
        if asm is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Assessment not found for this child.",
            )
        if asm is not None:
            va_status = "success" if result.status == "success" else "failed"
            va = db.query(VideoAssessment).filter(VideoAssessment.assessment_id == asm.id).first()
            if va is None:
                va = VideoAssessment(
                    assessment_id=asm.id,
                    session_id=f"vid_{uuid.uuid4().hex[:16]}",
                )
                db.add(va)
            va.status = va_status
            va.video_score = result.video_score
            va.video_confidence = result.video_confidence
            va.predicted_class = result.predicted_class
            va.valid_frame_ratio = result.valid_frame_ratio
            va.feature_count = result.feature_count
            va.mediapipe_summary_json = getattr(result, "mediapipe_summary", None) or {}
            va.feature_vector_json = getattr(result, "feature_vector", None) or {}
            va.verification_status = result.verification_status
            va.detail = result.detail
            if va_status == "success" and asm.status not in ("COMPLETED", "VIDEO_COMPLETED"):
                asm.status = "VIDEO_COMPLETED"
            db.commit()

    return VideoAnalyzeResponse(
        status=result.status,
        video_score=result.video_score,
        video_confidence=result.video_confidence,
        predicted_class=result.predicted_class,
        session_duration_seconds=result.session_duration_seconds,
        valid_frame_ratio=result.valid_frame_ratio,
        deepface_success_ratio=(
            result.feature_vector.get("deepface_success_ratio")
            if isinstance(getattr(result, "feature_vector", None), dict)
            else None
        ),
        feature_count=result.feature_count,
        verification_status=result.verification_status,
        unverified_frames_excluded=result.unverified_frames_excluded,
        detail=result.detail,
        recovery_guidance=result.recovery_guidance,
        liveness_status=result.liveness_status,
    )


@app.post(
    "/video/analyze/upload",
    response_model=VideoAnalyzeResponse,
    dependencies=[Depends(rate_limit("compute_video_upload", max_requests=30, window_seconds=60))],
)
async def analyze_uploaded_video(
    file: UploadFile = File(...),
    child_id: int = Form(...),
    duration_seconds: Optional[int] = Form(default=None),
    enforce_verification: bool = Form(default=True),
    challenge_token: Optional[str] = Form(default=None),
    assessment_id: Optional[str] = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Analyze a validated temporary upload and delete it after processing."""
    verify_child_ownership(child_id, current_user, db)

    if not assessment_id or not assessment_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="assessment_id is required for video upload.",
        )
    asm_check = db.query(Assessment).filter(
        Assessment.id == assessment_id.strip(),
        Assessment.participant_id == child_id,
    ).first()
    if asm_check is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment not found for this child.",
        )

    extension = os.path.splitext(file.filename or "")[1].lower()
    if extension not in _ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported video type. Use MP4, MOV, AVI, MKV, or WebM.",
        )

    payload = await file.read(100 * 1024 * 1024 + 1)
    if len(payload) > 100 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded video exceeds the 100 MB limit.",
        )
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video is empty.",
        )

    temp_path = ""
    real_temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension, prefix="mindbloom-video-", delete=False
        ) as temp_file:
            temp_file.write(payload)
            temp_path = temp_file.name
        real_temp_path = os.path.realpath(temp_path)
        with _ACTIVE_UPLOAD_LOCK:
            _ACTIVE_UPLOAD_TEMP_PATHS.add(real_temp_path)

        return analyze_video(
            VideoAnalyzeRequest(
                child_id=child_id,
                source=temp_path,
                duration_seconds=duration_seconds,
                enforce_verification=enforce_verification,
                challenge_token=challenge_token,
                assessment_id=assessment_id,
            ),
            current_user=current_user,
            db=db,
        )
    finally:
        if real_temp_path:
            with _ACTIVE_UPLOAD_LOCK:
                _ACTIVE_UPLOAD_TEMP_PATHS.discard(real_temp_path)
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Could not remove temporary uploaded video %s", temp_path)


# ========================================================
# COGNITIVE GAME SESSIONS & SCREENING HISTORY
# ========================================================

AVAILABLE_GAMES = [
    {
        "id": "memory-match",
        "name": "Memory Match",
        "category": "SequenceBuilder",
        "cognitive_domain": "Visual working memory & executive function",
        "description": "Improve visual working memory and attention through gentle paired object matching.",
        "icon": "Puzzle"
    },
    {
        "id": "focus-training",
        "name": "Focus Training",
        "category": "GazeMatch / SharedFocus",
        "cognitive_domain": "Sustained visual attention & impulse control",
        "description": "Calm visual star tracking to practice sustained attention and impulse control.",
        "icon": "Brain"
    },
    {
        "id": "response-challenge",
        "name": "Response Challenge",
        "category": "SharedFocus",
        "cognitive_domain": "Speed of processing & auditory-visual coordination",
        "description": "Practice speech-prompted object, shape, and color matching with reaction observation.",
        "icon": "Timer"
    },
    {
        "id": "emotion-recognition",
        "name": "Emotion Recognition",
        "category": "EmotionSort",
        "cognitive_domain": "Affect recognition & social communication",
        "description": "Activities focused on identifying friendly facial expressions and social feelings.",
        "icon": "Sparkles"
    }
]

@app.get("/games")
@app.get("/api/v1/games")
def list_games(current_user: User = Depends(get_current_user)):
    """List the four cognitive therapy games and their neurodevelopmental targets."""
    return {"total": len(AVAILABLE_GAMES), "games": AVAILABLE_GAMES}

@app.get("/games/{game_id}")
@app.get("/api/v1/games/{game_id}")
def get_game_details(game_id: str, current_user: User = Depends(get_current_user)):
    """Retrieve details for a specific cognitive game."""
    target = game_id.lower().replace(" ", "-")
    for g in AVAILABLE_GAMES:
        if g["id"] == target or g["name"].lower().replace(" ", "-") == target:
            return g
    raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found.")

@app.post("/profiles/{child_id}/game-session/")
@app.post("/profiles/{child_id}/game-session")
@app.post("/api/v1/participants/{child_id}/games/session")
def log_cognitive_game_metrics(
    current_log: GameLogInput,
    child: ChildProfile = Depends(get_authorized_child),
    db: Session = Depends(get_db)
):
    """Log performance for a cognitive tracking game with ownership/assignment authorization."""
    last_session = db.query(CognitiveGameLog)\
        .filter(CognitiveGameLog.child_id == child.id, CognitiveGameLog.game_name == current_log.game_name)\
        .order_by(desc(CognitiveGameLog.session_date))\
        .first()

    analysis = {"status": "Baseline data point logged", "accuracy_delta": 0.0, "speed_delta_seconds": 0.0}
    if last_session:
        acc_diff = current_log.accuracy - last_session.accuracy_score
        time_diff = last_session.completion_time_sec - current_log.completion_time_sec
        analysis["accuracy_delta"] = round(acc_diff, 2)
        analysis["speed_delta_seconds"] = round(time_diff, 2)
        analysis["status"] = "Cognitive Progress Verified" if (time_diff > 0 or acc_diff > 0) else "Stable Level Maintenance"

    new_log = CognitiveGameLog(
        child_id=child.id,
        game_name=current_log.game_name,
        accuracy_score=current_log.accuracy,
        completion_time_sec=current_log.completion_time_sec,
        reaction_time_ms=current_log.reaction_time_ms
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)

    return {
        "status": "Success",
        "id": new_log.id,
        "child_id": child.id,
        "game_name": new_log.game_name,
        "accuracy": new_log.accuracy_score,
        "completion_time_sec": new_log.completion_time_sec,
        "reaction_time_ms": new_log.reaction_time_ms,
        "session_date": new_log.session_date.isoformat() if new_log.session_date else None,
        "analysis": analysis
    }

@app.get("/profiles/{child_id}/game-sessions")
@app.get("/profiles/{child_id}/game-sessions/")
@app.get("/api/v1/participants/{child_id}/games/history")
def get_child_game_sessions(
    child: ChildProfile = Depends(get_authorized_child),
    db: Session = Depends(get_db)
):
    """
    Retrieve historical cognitive game sessions for a participant.
    Protected by caregiver ownership or clinician assignment.
    """
    sessions = (
        db.query(CognitiveGameLog)
        .filter(CognitiveGameLog.child_id == child.id)
        .order_by(desc(CognitiveGameLog.session_date), desc(CognitiveGameLog.id))
        .all()
    )
    return [
        {
            "id": s.id,
            "child_id": s.child_id,
            "game_name": s.game_name,
            "accuracy_score": s.accuracy_score,
            "completion_time_sec": s.completion_time_sec,
            "reaction_time_ms": s.reaction_time_ms,
            "session_date": s.session_date.isoformat() if s.session_date else None,
        }
        for s in sessions
    ]


# ========================================================
# COGNITIVE GAME SESSION WORKFLOWS (P5)
# ========================================================

def _resolve_game_entry(game_id: str) -> Optional[Dict[str, Any]]:
    target = game_id.strip().lower().replace(" ", "-").replace("_", "-")
    for g in AVAILABLE_GAMES:
        g_id = g["id"].lower()
        g_name = g["name"].lower().replace(" ", "-")
        category_variants = [c.strip().lower().replace(" ", "-") for c in g.get("category", "").split("/")]
        if target in (g_id, g_name) or target in category_variants:
            return g
    return None


def _serialize_game_session(session: GameSession, include_events: bool = False) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "id": session.id,
        "session_id": session.session_id,
        "child_id": session.child_id,
        "participant_id": session.child_id,
        "assessment_id": session.assessment_id,
        "game_id": session.game_id,
        "game_name": session.game_name,
        "status": session.status,
        "accuracy": session.accuracy,
        "completion_time_sec": session.completion_time_sec,
        "reaction_time_ms": session.reaction_time_ms,
        "completion_rate": session.completion_rate,
        "total_attempts": session.total_attempts,
        "correct_matches": session.correct_matches,
        "wrong_attempts": session.wrong_attempts,
        "started_at": session.started_at.isoformat() if session.started_at else None,
        "completed_at": session.completed_at.isoformat() if session.completed_at else None,
        "idempotency_key": session.idempotency_key,
    }
    if include_events:
        event_list: List[Dict[str, Any]] = []
        for ev in (session.events or []):
            parsed_data = ev.event_data
            if parsed_data and isinstance(parsed_data, str) and parsed_data.startswith(("{", "[")):
                try:
                    parsed_data = json.loads(parsed_data)
                except Exception:
                    pass
            event_list.append({
                "id": ev.id,
                "session_id": session.session_id,
                "event_type": ev.event_type,
                "event_data": parsed_data,
                "latency_ms": ev.latency_ms,
                "timestamp": ev.timestamp.isoformat() if ev.timestamp else None,
            })
        payload["events"] = event_list
    return payload


def _get_authorized_game_session(
    session_id: str,
    current_user: User,
    db: Session,
) -> GameSession:
    """Helper to locate a game session and verify participant authorization."""
    session = db.query(GameSession).filter(GameSession.session_id == session_id).first()
    if not session and session_id.isdigit():
        session = db.query(GameSession).filter(GameSession.id == int(session_id)).first()

    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Game session '{session_id}' not found.",
        )

    # Authorize caller against the session's participant
    verify_child_ownership(child_id=session.child_id, current_user=current_user, db=db)
    return session


@app.post(
    "/api/v1/participants/{participant_id}/games/{game_id}/start",
    status_code=status.HTTP_201_CREATED,
)
def start_game_session(
    participant_id: int,
    game_id: str,
    response: Response,
    payload: Optional[GameSessionStartInput] = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Start a new cognitive therapy game session for a participant.
    Protected by caregiver ownership or active clinician assignment.
    Supports idempotent session creation via session_id or idempotency_key.
    """
    child = verify_child_ownership(child_id=participant_id, current_user=current_user, db=db)

    game_entry = _resolve_game_entry(game_id)
    if not game_entry:
        valid_ids = [g["id"] for g in AVAILABLE_GAMES]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid game_id '{game_id}'. Must be one of: {valid_ids}",
        )

    req_session_id = payload.session_id if payload else None
    req_idempotency_key = payload.idempotency_key if payload else None

    # Check for existing session by idempotency_key or session_id
    if req_idempotency_key:
        existing = db.query(GameSession).filter(GameSession.idempotency_key == req_idempotency_key).first()
        if existing:
            if existing.child_id != child.id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency key collision across participants.",
                )
            if response:
                response.status_code = status.HTTP_200_OK
            return _serialize_game_session(existing)

    if req_session_id:
        existing = db.query(GameSession).filter(GameSession.session_id == req_session_id).first()
        if existing:
            if existing.child_id != child.id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Session ID already assigned to another participant.",
                )
            if response:
                response.status_code = status.HTTP_200_OK
            return _serialize_game_session(existing)

    req_assessment_id = payload.assessment_id if payload else None
    if req_assessment_id:
        assessment_row = db.query(Assessment).filter(Assessment.id == req_assessment_id).first()
        if not assessment_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Assessment '{req_assessment_id}' not found.",
            )
        if assessment_row.participant_id != child.id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Assessment does not belong to the specified participant.",
            )
    if req_assessment_id and not req_session_id:
        assigned_session_id = f"asm_{req_assessment_id}_gs_{uuid.uuid4().hex[:12]}"
    else:
        assigned_session_id = req_session_id or f"gs_{uuid.uuid4().hex[:16]}"

    eff_idempotency_key = req_idempotency_key
    if req_assessment_id and not eff_idempotency_key:
        eff_idempotency_key = f"{req_assessment_id}:{assigned_session_id}"

    new_session = GameSession(
        session_id=assigned_session_id,
        child_id=child.id,
        assessment_id=req_assessment_id,
        game_id=game_entry["id"],
        game_name=game_entry["name"],
        status="IN_PROGRESS",
        idempotency_key=eff_idempotency_key,
        started_at=datetime.utcnow(),
    )
    db.add(new_session)
    db.commit()
    db.refresh(new_session)

    return _serialize_game_session(new_session)


@app.post(
    "/api/v1/game-sessions/{session_id}/events",
    status_code=status.HTTP_201_CREATED,
)
def record_game_session_event(
    session_id: str,
    payload: GameEventInput,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Append an interaction event to an active game session.
    Protected by participant ownership or active clinician assignment.
    """
    session = _get_authorized_game_session(session_id, current_user, db)

    if session.status != "IN_PROGRESS":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot record events for session with status '{session.status}'. Must be 'IN_PROGRESS'.",
        )

    event_data_str: Optional[str] = None
    if payload.event_data is not None:
        if isinstance(payload.event_data, (dict, list)):
            event_data_str = json.dumps(payload.event_data)
        else:
            event_data_str = str(payload.event_data)

    event = GameEvent(
        session_id=session.id,
        event_type=payload.event_type.strip(),
        event_data=event_data_str,
        latency_ms=payload.latency_ms,
        timestamp=datetime.utcnow(),
    )
    db.add(event)
    db.commit()
    db.refresh(event)

    return {
        "id": event.id,
        "session_id": session.session_id,
        "event_type": event.event_type,
        "event_data": payload.event_data,
        "latency_ms": event.latency_ms,
        "timestamp": event.timestamp.isoformat() if event.timestamp else None,
    }


@app.post(
    "/api/v1/game-sessions/{session_id}/complete",
    status_code=status.HTTP_200_OK,
)
def complete_game_session(
    session_id: str,
    payload: Optional[GameSessionCompleteInput] = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Complete an active game session, record metrics, and synchronize with CognitiveGameLog.
    Protected by participant ownership or active clinician assignment.
    Idempotent: returns existing completion status if already completed.
    """
    session = _get_authorized_game_session(session_id, current_user, db)

    if session.status == "COMPLETED":
        return {
            "status": "Success",
            "session": _serialize_game_session(session, include_events=True),
            "message": "Session already completed.",
        }

    session.status = "COMPLETED"
    session.completed_at = datetime.utcnow()

    if payload:
        if payload.accuracy is not None:
            session.accuracy = payload.accuracy
        if payload.completion_time_sec is not None:
            session.completion_time_sec = payload.completion_time_sec
        if payload.reaction_time_ms is not None:
            session.reaction_time_ms = payload.reaction_time_ms
        if payload.completion_rate is not None:
            session.completion_rate = payload.completion_rate
        if payload.total_attempts is not None:
            session.total_attempts = payload.total_attempts
        if payload.correct_matches is not None:
            session.correct_matches = payload.correct_matches
        if payload.wrong_attempts is not None:
            session.wrong_attempts = payload.wrong_attempts

    # Longitudinal comparison against prior session in CognitiveGameLog
    last_session = (
        db.query(CognitiveGameLog)
        .filter(
            CognitiveGameLog.child_id == session.child_id,
            CognitiveGameLog.game_name == session.game_name,
        )
        .order_by(desc(CognitiveGameLog.session_date), desc(CognitiveGameLog.id))
        .first()
    )

    acc = session.accuracy if session.accuracy is not None else 0.0
    comp_time = session.completion_time_sec if session.completion_time_sec is not None else 0.0
    react_time = session.reaction_time_ms if session.reaction_time_ms is not None else 0.0

    analysis = {
        "status": "Baseline data point logged",
        "accuracy_delta": 0.0,
        "speed_delta_seconds": 0.0,
    }
    if last_session:
        acc_diff = acc - last_session.accuracy_score
        time_diff = last_session.completion_time_sec - comp_time
        analysis["accuracy_delta"] = round(acc_diff, 2)
        analysis["speed_delta_seconds"] = round(time_diff, 2)
        analysis["status"] = (
            "Cognitive Progress Verified"
            if (time_diff > 0 or acc_diff > 0)
            else "Stable Level Maintenance"
        )

    new_log = CognitiveGameLog(
        child_id=session.child_id,
        game_name=session.game_name,
        accuracy_score=acc,
        completion_time_sec=comp_time,
        reaction_time_ms=react_time,
        session_date=session.completed_at or datetime.utcnow(),
    )
    db.add(new_log)
    db.commit()
    db.refresh(session)

    return {
        "status": "Success",
        "session": _serialize_game_session(session, include_events=True),
        "analysis": analysis,
    }


@app.get(
    "/api/v1/game-sessions/{session_id}",
    status_code=status.HTTP_200_OK,
)
def get_game_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve full details and interaction events for a specific game session.
    Protected by participant ownership or active clinician assignment.
    """
    session = _get_authorized_game_session(session_id, current_user, db)
    return _serialize_game_session(session, include_events=True)


@app.get(
    "/api/v1/participants/{participant_id}/games/progress",
    status_code=status.HTTP_200_OK,
)
def get_participant_game_progress(
    participant_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Calculate and retrieve longitudinal progress metrics across all cognitive games for a participant.
    Protected by participant ownership or active clinician assignment.
    """
    child = verify_child_ownership(child_id=participant_id, current_user=current_user, db=db)

    # Gather all cognitive game logs for this participant
    logs = (
        db.query(CognitiveGameLog)
        .filter(CognitiveGameLog.child_id == child.id)
        .order_by(CognitiveGameLog.session_date.asc(), CognitiveGameLog.id.asc())
        .all()
    )

    from collections import defaultdict
    grouped = defaultdict(list)
    for log_item in logs:
        grouped[log_item.game_name].append(log_item)

    games_progress: Dict[str, Any] = {}
    total_accuracies: List[float] = []

    for game_def in AVAILABLE_GAMES:
        g_name = game_def["name"]
        g_id = game_def["id"]
        g_logs = grouped.get(g_name, [])

        if not g_logs:
            games_progress[g_id] = {
                "game_id": g_id,
                "game_name": g_name,
                "total_sessions": 0,
                "average_accuracy": 0.0,
                "average_reaction_time_ms": 0.0,
                "average_completion_time_sec": 0.0,
                "baseline_accuracy": None,
                "latest_accuracy": None,
                "accuracy_delta": 0.0,
                "best_accuracy": None,
                "last_played_at": None,
                "recent_sessions": [],
            }
            continue

        accuracies = [lg.accuracy_score for lg in g_logs]
        total_accuracies.extend(accuracies)
        reactions = [lg.reaction_time_ms for lg in g_logs]
        completion_times = [lg.completion_time_sec for lg in g_logs]

        baseline_acc = accuracies[0]
        latest_acc = accuracies[-1]
        delta = round(latest_acc - baseline_acc, 2)

        recent = [
            {
                "id": lg.id,
                "accuracy": lg.accuracy_score,
                "completion_time_sec": lg.completion_time_sec,
                "reaction_time_ms": lg.reaction_time_ms,
                "session_date": lg.session_date.isoformat() if lg.session_date else None,
            }
            for lg in reversed(g_logs[-5:])
        ]

        games_progress[g_id] = {
            "game_id": g_id,
            "game_name": g_name,
            "total_sessions": len(g_logs),
            "average_accuracy": round(sum(accuracies) / len(accuracies), 2),
            "average_reaction_time_ms": round(sum(reactions) / len(reactions), 2),
            "average_completion_time_sec": round(sum(completion_times) / len(completion_times), 2),
            "baseline_accuracy": baseline_acc,
            "latest_accuracy": latest_acc,
            "accuracy_delta": delta,
            "best_accuracy": max(accuracies),
            "last_played_at": g_logs[-1].session_date.isoformat() if g_logs[-1].session_date else None,
            "recent_sessions": recent,
        }

    overall_avg = (
        round(sum(total_accuracies) / len(total_accuracies), 2)
        if total_accuracies
        else 0.0
    )

    last_played = None
    if logs:
        last_played = logs[-1].session_date.isoformat() if logs[-1].session_date else None

    return {
        "participant_id": child.id,
        "child_id": child.id,
        "participant_name": child.name,
        "total_sessions": len(logs),
        "overall_average_accuracy": overall_avg,
        "last_played_at": last_played,
        "games": games_progress,
    }

@app.get("/profiles/{child_id}/screenings")
def get_child_screenings(
    child: ChildProfile = Depends(get_authorized_child),
    db: Session = Depends(get_db)
):
    """Retrieve historical screening results for a child profile."""
    screenings = (
        db.query(ScreeningTransaction)
        .filter(ScreeningTransaction.child_id == child.id)
        .order_by(desc(ScreeningTransaction.created_at), desc(ScreeningTransaction.id))
        .all()
    )
    return [
        {
            "id": s.id,
            "questionnaire_score": s.questionnaire_score,
            "video_score": s.video_score,
            "video_confidence": s.video_confidence,
            "hybrid_risk_score": s.hybrid_risk_score,
            "risk_tier": s.risk_tier,
            "verification_status": s.verification_status,
            "models_evaluated": s.models_evaluated,
            "created_at": s.created_at.isoformat() if s.created_at else None
        }
        for s in screenings
    ]


@app.get("/profiles/{child_id}/history")
@app.get("/api/v1/participants/{child_id}/history")
def get_participant_history(
    child: ChildProfile = Depends(get_authorized_child),
    db: Session = Depends(get_db),
):
    """
    Retrieve combined longitudinal screening and cognitive game history for a participant,
    ordered newest-first. Protected by caregiver ownership, active clinician assignment, or admin role.
    """
    screening_rows = (
        db.query(ScreeningTransaction)
        .filter(ScreeningTransaction.child_id == child.id)
        .order_by(desc(ScreeningTransaction.created_at), desc(ScreeningTransaction.id))
        .all()
    )
    game_rows = (
        db.query(CognitiveGameLog)
        .filter(CognitiveGameLog.child_id == child.id)
        .order_by(desc(CognitiveGameLog.session_date), desc(CognitiveGameLog.id))
        .all()
    )

    screenings = [
        {
            "id": s.id,
            "child_id": s.child_id,
            "questionnaire_score": s.questionnaire_score,
            "video_score": s.video_score,
            "video_confidence": s.video_confidence,
            "hybrid_risk_score": s.hybrid_risk_score,
            "risk_tier": s.risk_tier,
            "verification_status": s.verification_status,
            "models_evaluated": s.models_evaluated,
            "created_at": s.created_at.isoformat() if s.created_at else None,
        }
        for s in screening_rows
    ]

    game_sessions = [
        {
            "id": g.id,
            "child_id": g.child_id,
            "game_name": g.game_name,
            "accuracy_score": g.accuracy_score,
            "completion_time_sec": g.completion_time_sec,
            "reaction_time_ms": g.reaction_time_ms,
            "session_date": g.session_date.isoformat() if g.session_date else None,
        }
        for g in game_rows
    ]

    combined_events: List[Dict[str, Any]] = []
    for s in screenings:
        combined_events.append(
            {
                "event_type": "screening",
                "timestamp": s["created_at"] or "",
                "id": s["id"],
                "data": s,
            }
        )
    for g in game_sessions:
        combined_events.append(
            {
                "event_type": "game_session",
                "timestamp": g["session_date"] or "",
                "id": g["id"],
                "data": g,
            }
        )
    combined_events.sort(key=lambda item: (item["timestamp"], item["id"]), reverse=True)

    return {
        "participant_id": child.id,
        "child_id": child.id,
        "participant": _serialize_child_profile(child),
        "screenings": screenings,
        "game_sessions": game_sessions,
        "history": combined_events,
        "total_screenings": len(screenings),
        "total_game_sessions": len(game_sessions),
        "total_events": len(combined_events),
    }

@app.get("/metrics")
def metrics(current_user: User = Depends(get_current_user)):
    return app_state.get("metrics", {})

@app.get("/feature-importance")
def feature_importance(
    top_n: int = Query(default=10, ge=1, le=50),
    current_user: User = Depends(get_current_user),
):
    fi = app_state.get("feature_import", {})
    if not fi:
        return {"message": "Not available"}
    return {"top_features": top_features(fi, n=top_n)}


# ========================================================
# P6 VIDEO ASSESSMENT PROTECTED APIS (§11)
# ========================================================

@app.post(
    "/api/v1/assessments",
    status_code=status.HTTP_201_CREATED,
    tags=["Assessments"],
)
def create_assessment(
    payload: AssessmentCreateInput,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Create a new assessment anchor for an authorized participant.
    Only the caregiver who owns the participant (or an administrator) may initiate an assessment anchor.
    """
    child = verify_child_caregiver_or_admin(
        child_id=payload.participant_id,
        current_user=current_user,
        db=db,
    )
    assessment_id = f"asm_{uuid.uuid4().hex[:16]}"
    assessment = Assessment(
        id=assessment_id,
        participant_id=child.id,
        status="INITIATED",
    )
    db.add(assessment)
    db.commit()
    db.refresh(assessment)
    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "status": assessment.status,
        "created_at": assessment.created_at.isoformat() if assessment.created_at else None,
    }


@app.get(
    "/api/v1/assessments/{assessment_id}",
    tags=["Assessments"],
)
def get_assessment(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve assessment details. Protected by participant ownership or active clinician assignment.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if not assessment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)
    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "status": assessment.status,
        "created_at": assessment.created_at.isoformat() if assessment.created_at else None,
        "completed_at": assessment.completed_at.isoformat() if assessment.completed_at else None,
        "video_assessments_count": len(assessment.video_assessments),
    }


@app.get(
    "/api/v1/participants/{participant_id}/assessments",
    tags=["Assessments"],
)
def list_participant_assessments(
    participant_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    List assessments belonging to a participant.
    Protected by caregiver ownership, active clinician assignment, or admin role.
    """
    child = verify_child_ownership(child_id=participant_id, current_user=current_user, db=db)
    assessments = (
        db.query(Assessment)
        .filter(Assessment.participant_id == child.id)
        .order_by(Assessment.created_at.desc())
        .all()
    )
    return [
        {
            "assessment_id": a.id,
            "participant_id": a.participant_id,
            "status": a.status,
            "created_at": a.created_at.isoformat() if a.created_at else None,
            "completed_at": a.completed_at.isoformat() if a.completed_at else None,
            "attempts_count": len(a.video_assessments),
            "latest_video": None if not a.latest_video_assessment else {
                "session_id": a.latest_video_assessment.session_id,
                "attempt_number": a.latest_video_assessment.attempt_number,
                "status": a.latest_video_assessment.status,
                "created_at": a.latest_video_assessment.created_at.isoformat() if a.latest_video_assessment.created_at else None,
            },
        }
        for a in assessments
    ]


# ========================================================
# P7 ASSESSMENT-LINKED QUESTIONNAIRE ENDPOINTS
# ========================================================

@app.get(
    "/api/v1/assessments/{assessment_id}/questionnaire",
    tags=["Assessments", "Questionnaire"],
)
def get_assessment_questionnaire(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve questionnaire questions and completion status for an assessment anchor.
    Protected by participant ownership or active clinician assignment.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if not assessment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    existing_tx = (
        db.query(ScreeningTransaction)
        .filter(
            ScreeningTransaction.child_id == assessment.participant_id,
            ScreeningTransaction.models_evaluated == f"questionnaire_only:{assessment.id}",
        )
        .first()
    )

    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "status": "completed" if existing_tx else "pending",
        "questionnaire_status": "completed" if existing_tx else "pending",
        "submitted_at": existing_tx.created_at.isoformat() if existing_tx and existing_tx.created_at else None,
        "question_count": len(QUESTIONS),
        "questions": QUESTIONS,
        "feature_order": FEATURE_ORDER,
    }


@app.post(
    "/api/v1/assessments/{assessment_id}/questionnaire",
    tags=["Assessments", "Questionnaire"],
)
def submit_assessment_questionnaire(
    assessment_id: str,
    payload: AssessmentQuestionnaireSubmitInput,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Submit questionnaire responses linked to an assessment anchor.
    Strictly restricted to the caregiver who owns the participant.
    Clinicians are forbidden from submitting questionnaire responses on behalf of caregivers.
    Repeated submissions for the same assessment are rejected with HTTP 409 Conflict.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if not assessment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )

    # 1. Role enforcement: Only the owning CAREGIVER may submit responses
    if current_user.role == ROLE_CLINICIAN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clinicians are not permitted to submit questionnaire responses on behalf of caregivers.",
        )
    child = verify_child_caregiver_or_admin(
        child_id=assessment.participant_id,
        current_user=current_user,
        db=db,
    )

    # 2. Duplicate submission prevention policy: One questionnaire per assessment anchor
    existing_tx = (
        db.query(ScreeningTransaction)
        .filter(
            ScreeningTransaction.child_id == child.id,
            ScreeningTransaction.models_evaluated == f"questionnaire_only:{assessment.id}",
        )
        .first()
    )
    if existing_tx:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Questionnaire responses have already been submitted for assessment '{assessment_id}'. Repeated submissions are rejected to preserve clinical audit integrity. Retrieve existing results via GET /api/v1/assessments/{assessment_id}/questionnaire/result.",
        )

    # 3. Model availability check
    if app_state.get("model") is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Questionnaire model not loaded.")

    model = app_state["model"]
    scaler = app_state["scaler"]
    feature_import = app_state.get("feature_import", {})

    # 4. Feature vector parsing and validation
    try:
        X_raw = build_feature_vector_from_answers(payload.features)
        X_scaled = scaler.transform([X_raw])
        q_score = float(model.predict_proba(X_scaled)[0][1])
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        logger.exception("Unexpected error processing questionnaire features for assessment %s", assessment_id)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid feature inputs: {exc}")

    # 5. Risk classification & top features
    risk = risk_level(q_score)
    top_fi = []
    if feature_import:
        for f in top_features(feature_import, n=3):
            top_fi.append(FeatureItem(**f))

    # 6. Reliable persistence using existing ScreeningTransaction columns
    # Does NOT misuse free-text explanation fields (which stores human-readable clinical explanation)
    screening_record = ScreeningTransaction(
        child_id=child.id,
        questionnaire_score=round(q_score, 4),
        video_score=None,
        video_confidence=None,
        hybrid_risk_score=round(q_score, 4),
        risk_tier=risk,
        verification_status="not_applicable",
        models_evaluated=f"questionnaire_only:{assessment.id}",
        explanation=f"Questionnaire screening completed for assessment {assessment.id}. Behavioral risk score: {q_score:.2f} ({risk} risk).",
    )
    db.add(screening_record)

    # 7. Assessment lifecycle state transition
    # Do NOT let questionnaire completion overwrite a previously completed video assessment state
    if assessment.status == "INITIATED":
        assessment.status = "QUESTIONNAIRE_COMPLETED"
    # If assessment.status is already VIDEO_COMPLETED, it remains VIDEO_COMPLETED

    db.commit()
    db.refresh(screening_record)

    integrated_res = IntegratedAssessmentService().try_integrate_if_ready(db=db, assessment_id=assessment.id)
    if integrated_res:
        db.refresh(assessment)
        db.refresh(screening_record)

    logger.info(
        "Assessment questionnaire saved: assessment_id=%s child_id=%s q_score=%.4f risk=%s",
        assessment_id, child.id, q_score, risk
    )

    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "status": assessment.status,
        "questionnaire_score": round(q_score, 4),
        "video_score": screening_record.video_score if integrated_res else None,
        "final_score": integrated_res["fusion"]["hybrid_risk_score"] if integrated_res else None,
        "risk_tier": screening_record.risk_tier,
        "risk_level": screening_record.risk_tier,
        "top_features": [f.dict() for f in top_fi],
        "models_evaluated": screening_record.models_evaluated if integrated_res else "questionnaire_only",
        "explanation": screening_record.explanation,
        "disclaimer": "MindBloom is an experimental screening aid and not a diagnostic tool.",
        "created_at": screening_record.created_at.isoformat() if screening_record.created_at else None,
    }


@app.get(
    "/api/v1/assessments/{assessment_id}/questionnaire/result",
    tags=["Assessments", "Questionnaire"],
)
def get_assessment_questionnaire_result(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve questionnaire results for an assessment anchor.
    Accessible by the owning caregiver or an actively assigned clinician.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if not assessment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    tx = (
        db.query(ScreeningTransaction)
        .filter(
            ScreeningTransaction.child_id == assessment.participant_id,
            ScreeningTransaction.models_evaluated.in_([
                f"questionnaire_only:{assessment.id}",
                f"integrated:{assessment.id}",
                f"integrated_questionnaire_only:{assessment.id}",
            ]),
        )
        .first()
    )
    if not tx:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No questionnaire results found for assessment '{assessment_id}'. Questionnaire is pending completion.",
        )

    feature_import = app_state.get("feature_import", {})
    top_fi = []
    if feature_import:
        for f in top_features(feature_import, n=3):
            top_fi.append(FeatureItem(**f))

    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "status": "completed",
        "screening_id": tx.id,
        "questionnaire_score": tx.questionnaire_score,
        "final_score": None,
        "risk_tier": tx.risk_tier,
        "risk_level": tx.risk_tier,
        "models_evaluated": "questionnaire_only",
        "explanation": tx.explanation,
        "top_features": [f.dict() for f in top_fi],
        "disclaimer": "MindBloom is an experimental screening aid and not a diagnostic tool.",
        "created_at": tx.created_at.isoformat() if tx.created_at else None,
    }


@app.post(
    "/api/v1/assessments/{assessment_id}/video/start",
    tags=["Assessments"],
)
@app.post(
    "/api/v1/mindbloom/assessments/{assessment_id}/video/start",
    tags=["Assessments"],
)
def start_assessment_video(
    assessment_id: str,
    payload: Optional[VideoAssessmentStartInput] = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Start video assessment session.
    Strictly restricted to the caregiver who directly owns the participant.
    Clinicians and administrators are strictly forbidden from initiating video sessions.
    """
    # 1. Role enforcement: Only CAREGIVER may initiate video assessment
    if current_user.role != ROLE_CAREGIVER:
        logger.warning(
            "Video initiation rejected: User %s with role %s attempted to start video assessment %s",
            current_user.id,
            current_user.role,
            assessment_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the authorized caregiver may initiate video assessments.",
        )

    # 2. Assessment existence check
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if assessment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )

    # 3. Ownership verification through participant
    child = db.query(ChildProfile).filter(ChildProfile.id == assessment.participant_id).first()
    if child is None or child.user_id != current_user.id:
        logger.warning(
            "Video initiation forbidden: Caregiver %s does not own participant %s of assessment %s",
            current_user.id,
            assessment.participant_id,
            assessment_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to initiate video assessment for this participant.",
        )

    # 4. Check for concurrent active video session
    if assessment.status == "VIDEO_PROCESSING":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A video session is already active.",
        )

    # 5. Extract configuration parameters
    source: Union[int, str] = 0
    duration_seconds: int = 15
    enforce_verification: bool = False
    challenge_action: Optional[str] = None

    if payload:
        if payload.source is not None:
            source = payload.source
        if payload.duration_seconds is not None:
            duration_seconds = int(payload.duration_seconds)
        if payload.enforce_verification is not None:
            enforce_verification = bool(payload.enforce_verification)
        if payload.challenge_action:
            challenge_action = payload.challenge_action
        elif payload.challenge_token:
            challenge_action = read_liveness_challenge(payload.challenge_token)

    # Validate video source against path traversal and symlink attacks
    if isinstance(source, str):
        if source.strip().isdigit():
            source = int(source.strip())
        else:
            source = _validate_and_resolve_video_source(source)

    # 6. Execute CombinedVideoAssessmentService
    service = CombinedVideoAssessmentService()
    record = service.run_and_persist(
        db=db,
        assessment_id=assessment_id,
        source=source,
        duration_seconds=duration_seconds,
        enforce_verification=enforce_verification,
        challenge_action=challenge_action,
    )

    if record.status == "success":
        IntegratedAssessmentService().try_integrate_if_ready(db=db, assessment_id=assessment_id)
        db.refresh(assessment)

    return {
        "assessment_id": assessment_id,
        "status": assessment.status,
        "session_id": record.session_id,
        "attempt_number": record.attempt_number,
        "video_assessment": record.video_report_json,
        "processing_core": "app.video.service.run_video_session",
    }


@app.get(
    "/api/v1/assessments/{assessment_id}/video/status",
    tags=["Assessments"],
)
@app.get(
    "/api/v1/mindbloom/assessments/{assessment_id}/video/status",
    tags=["Assessments"],
)
def get_assessment_video_status(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve video assessment status.
    Accessible by the owning caregiver or an actively assigned clinician.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if assessment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )

    # Authorize caller against participant (owner caregiver or active clinician assignment)
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    latest = assessment.latest_video_assessment
    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "status": assessment.status,
        "attempts_count": len(assessment.video_assessments),
        "video": None if latest is None else {
            "session_id": latest.session_id,
            "attempt_number": latest.attempt_number,
            "status": latest.status,
            "duration_seconds": latest.duration_seconds,
            "valid_frame_ratio": latest.valid_frame_ratio,
            "feature_count": latest.feature_count,
            "verification_status": latest.verification_status,
            "created_at": latest.created_at.isoformat() if latest.created_at else None,
        },
    }


@app.get(
    "/api/v1/assessments/{assessment_id}/video/result",
    tags=["Assessments"],
)
@app.get(
    "/api/v1/mindbloom/assessments/{assessment_id}/video/result",
    tags=["Assessments"],
)
def get_assessment_video_result(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve completed video assessment results.
    Accessible by the owning caregiver or an actively assigned clinician.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if assessment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )

    # Authorize caller against participant (owner caregiver or active clinician assignment)
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    latest = assessment.latest_video_assessment
    if latest is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No video assessment record found for assessment '{assessment_id}'.",
        )

    return {
        "assessment_id": assessment.id,
        "participant_id": assessment.participant_id,
        "session_id": latest.session_id,
        "attempt_number": latest.attempt_number,
        "total_attempts": len(assessment.video_assessments),
        "status": latest.status,
        "duration_seconds": latest.duration_seconds,
        "valid_frame_ratio": latest.valid_frame_ratio,
        "feature_count": latest.feature_count,
        "feature_vector": latest.feature_vector_json,
        "mediapipe": latest.mediapipe_summary_json,
        "vit": {
            "dominant_emotion": latest.vit_dominant_emotion,
            "emotion_scores": latest.vit_emotion_scores,
            "interpretation": latest.vit_interpretation,
        },
        "verification": {
            "verification_status": latest.verification_status,
            "liveness_status": latest.liveness_status,
            "unverified_frames_excluded": latest.unverified_frames_excluded,
        },
        "video_score": latest.video_score,
        "video_confidence": latest.video_confidence,
        "predicted_class": latest.predicted_class,
        "prediction": {
            "video_score": latest.video_score,
            "video_confidence": latest.video_confidence,
            "predicted_class": latest.predicted_class,
        },
        "detail": latest.detail,
        "recovery_guidance": latest.recovery_guidance,
        "experimental_video_prediction": (latest.video_report_json or {}).get("experimental_video_prediction"),
        "experimental_synthetic_47_prediction": (latest.video_report_json or {}).get("experimental_synthetic_47_prediction"),
        "report": latest.video_report_json,
        "created_at": latest.created_at.isoformat() if latest.created_at else None,
    }


# ========================================================
# P7 INTEGRATED ASSESSMENTS & MULTIMODAL REPORTS
# ========================================================

@app.post(
    "/api/v1/assessments/{assessment_id}/integrate",
    tags=["Assessments", "Integration"],
)
@app.post(
    "/api/v1/mindbloom/assessments/{assessment_id}/integrate",
    tags=["Assessments", "Integration"],
)
def integrate_assessment(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Synthesize multimodal clinical assessment results combining:
    - Behavioral questionnaire (AQ-10 Child)
    - Video computer vision & biometric verification
    - Cognitive therapy game telemetry
    
    Protected by caregiver ownership or active clinician assignment.
    Idempotent: Repeated invocations update the persisted assessment in place
    and return consistent clinical findings without duplicates.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if assessment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    service = IntegratedAssessmentService()
    try:
        return service.integrate(db, assessment_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )


@app.get(
    "/api/v1/assessments/{assessment_id}/integrated-result",
    tags=["Assessments", "Integration"],
)
@app.get(
    "/api/v1/mindbloom/assessments/{assessment_id}/integrated-result",
    tags=["Assessments", "Integration"],
)
def get_assessment_integrated_result(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve persisted integrated multimodal assessment result for an assessment anchor.
    Protected by caregiver ownership or active clinician assignment.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if assessment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    service = IntegratedAssessmentService()
    result = service.get_integrated_result(db, assessment_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Integrated assessment result has not been generated for assessment '{assessment_id}'. Run POST /api/v1/assessments/{assessment_id}/integrate first.",
        )
    return result


@app.get(
    "/api/v1/assessments/{assessment_id}/report",
    tags=["Assessments", "Reports"],
)
@app.get(
    "/api/v1/mindbloom/assessments/{assessment_id}/report",
    tags=["Assessments", "Reports"],
)
def get_assessment_report(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve comprehensive, evidence-grounded clinical assessment report for an assessment anchor.
    Transparently handles partial or pending assessment modalities without crashing.
    Protected by caregiver ownership or active clinician assignment.
    """
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
    if assessment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Assessment '{assessment_id}' not found.",
        )
    verify_child_ownership(child_id=assessment.participant_id, current_user=current_user, db=db)

    service = IntegratedAssessmentService()
    try:
        return service.get_clinical_report(db, assessment_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )

