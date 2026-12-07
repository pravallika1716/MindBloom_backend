"""
tests/test_p6_terminal_verification_integrity.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive tests for P6 Terminal Verification Status and Report Integrity:
1. Verified consensus + successful session + final PAUSED state → terminal status verified.
2. Genuine identity mismatch → mismatch, never verified.
3. Failed initial consensus → never verified.
4. Insufficient video data → must not be marked as successfully completed.
5. Verification disabled → not_enforced.
6. Partial assessment → neutral clinical guidance, no individualized recommendation.
7. Existing persisted video results remain readable.
"""

from unittest.mock import patch, MagicMock
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.video.service import (
    run_video_session,
    resolve_terminal_verification_status,
    VideoAnalysisResult,
)
from app.video.verification import (
    ParticipantVerifier,
    VerificationState,
    VerificationStats,
)
from app.database import Base, User, ChildProfile, Assessment, VideoAssessment
from app.main import app, get_db
from app.auth import hash_password, create_access_token


def _make_unit_vector(dim=512, seed=42):
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class _MockFrame:
    def __init__(self, index, valid=True):
        self.index = index
        self.timestamp = index / 30.0
        self.valid = valid
        self.rgb_frame = np.zeros((48, 48, 3), dtype=np.uint8) if valid else None
        self.error = None if valid else "read_error"


def _mock_landmarks(face_detected=True, num_faces=1):
    from app.video.mediapipe_processor import LandmarkFrameFeatures
    return LandmarkFrameFeatures(face_detected=face_detected, num_faces=num_faces if face_detected else 0)


class TestTerminalVerificationIntegrity:
    """
    Requirements 1-5: Unit tests for terminal verification status resolution.
    """

    def test_req1_verified_consensus_successful_session_final_paused_is_verified(self):
        """
        1. Verified consensus + successful session + final PAUSED state → terminal status verified.
        A momentary pause (e.g. camera ending, child looking away at session end)
        must not overwrite a successfully established verification result.
        """
        ref = _make_unit_vector(512)
        verifier = ParticipantVerifier(reference_template=ref)
        verifier.current_state = VerificationState.PAUSED  # instantaneous state at exit
        verifier.last_identity_state = VerificationState.VERIFIED
        verifier.stats.verified_checks = 5
        verifier.stats.mismatch_events = 0
        verifier.stats.paused_intervals = 1

        status = resolve_terminal_verification_status(
            verifier=verifier, enforce_verification=True, is_sufficient_data=True
        )
        assert status == "verified"
        assert verifier.determine_terminal_status(is_sufficient_data=True) == "verified"

    def test_req2_genuine_identity_mismatch_is_mismatch_never_verified(self):
        """
        2. Genuine identity mismatch → mismatch, never verified.
        """
        ref = _make_unit_vector(512)
        verifier = ParticipantVerifier(reference_template=ref)
        verifier.current_state = VerificationState.PAUSED
        verifier.last_identity_state = VerificationState.MISMATCH
        verifier.stats.mismatch_events = 3
        verifier.stats.verified_checks = 0

        status = resolve_terminal_verification_status(
            verifier=verifier, enforce_verification=True, is_sufficient_data=True
        )
        assert status == "mismatch"
        assert status != "verified"
        assert verifier.determine_terminal_status(is_sufficient_data=True) == "mismatch"

    @patch("app.video.service.ParticipantVerifier")
    @patch("app.video.service.MediaPipeProcessor")
    @patch("app.video.service.VideoCaptureSession")
    def test_req3_failed_initial_consensus_never_verified(
        self, mock_cap_cls, mock_mp_cls, mock_verifier_cls
    ):
        """
        3. Failed initial consensus → never verified.
        """
        mock_cap = MagicMock()
        mock_cap.frames.return_value = [_MockFrame(i) for i in range(20)]
        mock_cap_cls.return_value.__enter__.return_value = mock_cap

        mock_mp = MagicMock()
        mock_mp.process_frame.return_value = _mock_landmarks(face_detected=True, num_faces=1)
        mock_mp_cls.return_value.__enter__.return_value = mock_mp

        mock_verifier = MagicMock()
        mock_verifier.has_reference_template.return_value = True
        mock_verifier.verify_initial_consensus.return_value = {
            "verified": False,
            "status": "participant_mismatch",
            "detail": "Participant in front of the camera does not match the enrolled profile.",
            "recovery": "Verify child profile."
        }
        mock_verifier_cls.return_value = mock_verifier

        ref = _make_unit_vector(512)
        result = run_video_session(
            source=0, duration_seconds=1, enforce_verification=True, reference_template=ref
        )

        assert result.status == "participant_mismatch"
        assert result.verification_status == "participant_mismatch"
        assert result.verification_status != "verified"

    def test_req4_insufficient_video_data_must_not_be_marked_verified(self):
        """
        4. Insufficient video data → must not be marked as successfully completed.
        """
        ref = _make_unit_vector(512)
        verifier = ParticipantVerifier(reference_template=ref)
        verifier.current_state = VerificationState.PAUSED
        verifier.last_identity_state = VerificationState.VERIFIED

        status = resolve_terminal_verification_status(
            verifier=verifier, enforce_verification=True, is_sufficient_data=False
        )
        assert status == "paused"
        assert status != "verified"
        assert verifier.determine_terminal_status(is_sufficient_data=False) == "paused"

    def test_req5_verification_disabled_returns_not_enforced(self):
        """
        5. Verification disabled → not_enforced.
        """
        verifier = ParticipantVerifier(reference_template=None)
        status = resolve_terminal_verification_status(
            verifier=verifier, enforce_verification=False, is_sufficient_data=True
        )
        assert status == "not_enforced"


class TestReportIntegrityAndPersistedResults:
    """
    Requirements 6-7: Partial assessment guidance & persisted results readability.
    """

    @pytest.fixture
    def test_client_db(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)

        db = TestingSessionLocal()
        user = User(
            email="caregiver.p6@test.com",
            hashed_password=hash_password("Password123!"),
            role="CAREGIVER",
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        child = ChildProfile(
            user_id=user.id,
            name="MindBloom Test User",
            age_months=48,
            sex="FEMALE",
        )
        db.add(child)
        db.commit()
        db.refresh(child)

        # Older assessment stored with verification_status = "paused"
        asm = Assessment(
            id="asm_persisted_test_01",
            participant_id=child.id,
            status="VIDEO_COMPLETED",
        )
        db.add(asm)
        db.commit()

        video_rec = VideoAssessment(
            assessment_id=asm.id,
            session_id="vsession_persisted_test_01",
            status="video_model_not_available",
            duration_seconds=16.5,
            valid_frame_ratio=1.0,
            feature_count=47,
            verification_status="paused",
            unverified_frames_excluded=2,
            vit_dominant_emotion="neutral",
            video_report_json={"verification": {"verification_status": "paused"}},
        )
        db.add(video_rec)
        db.commit()

        def override_get_db():
            try:
                yield db
            finally:
                pass

        app.dependency_overrides[get_db] = override_get_db
        client = TestClient(app)
        token = create_access_token(user_id=user.id, email=user.email, role=user.role)

        yield client, token, child.id, asm.id

        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)

    def test_req7_existing_persisted_video_results_remain_readable(self, test_client_db):
        """
        7. Existing persisted video results remain readable without data corruption.
        """
        client, token, child_id, asm_id = test_client_db
        response = client.get(
            f"/api/v1/assessments/{asm_id}/video/result",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["assessment_id"] == asm_id
        assert data["participant_id"] == child_id
        assert data["duration_seconds"] == 16.5
        assert data["valid_frame_ratio"] == 1.0
        assert data["verification"]["verification_status"] == "paused"
        assert data["verification"]["unverified_frames_excluded"] == 2
        assert data["video_score"] is None
        assert data["vit"]["dominant_emotion"] == "neutral"

    def test_req6_partial_assessment_returns_null_scores_no_invented_data(self, test_client_db):
        """
        6. Partial assessment → neutral clinical guidance, no fabricated or invented scores.
        """
        client, token, child_id, asm_id = test_client_db
        response = client.get(
            f"/api/v1/assessments/{asm_id}/video/result",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        # Ensure offline model never fabricates a video score
        assert data["video_score"] is None
        assert data["video_confidence"] is None
        assert data["predicted_class"] is None
        assert data["status"] == "video_model_not_available"
