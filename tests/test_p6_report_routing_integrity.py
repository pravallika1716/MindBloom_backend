"""
tests/test_p6_report_routing_integrity.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive tests for P6 Report Routing & Data Integrity:
1. Caregiver can access own participant history and assessments.
2. Unauthorized caregiver is rejected (HTTP 403) from accessing another caregiver's participant history or assessments.
3. Cross-participant assessment access is strictly forbidden.
4. When video_model.pkl is unavailable, video assessment returns video_score=None,
   video_confidence=None, predicted_class=None, and status="video_model_not_available"
   (guaranteeing no synthetic or invented scores are emitted by the backend).
5. Participant without questionnaire screening correctly returns empty screenings list
   (ensuring the frontend will never fabricate questionnaire data).
6. Participant with real questionnaire screening correctly returns genuine persisted scores.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, User, ChildProfile, Assessment, VideoAssessment, ScreeningTransaction
from app.main import app, get_db
from app.auth import hash_password, create_access_token


@pytest.fixture
def test_db_setup():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    try:
        # Create 2 distinct caregiver users
        caregiver_a = User(
            email="caregiver.a@test.com",
            hashed_password=hash_password("Password123!"),
            role="CAREGIVER",
            is_active=True,
        )
        caregiver_b = User(
            email="caregiver.b@test.com",
            hashed_password=hash_password("Password123!"),
            role="CAREGIVER",
            is_active=True,
        )
        db.add_all([caregiver_a, caregiver_b])
        db.commit()

        # Caregiver A owns Participant 1 (MindBloom Test User)
        child_a = ChildProfile(
            user_id=caregiver_a.id,
            name="MindBloom Test User",
            age_months=48,
            sex="Other",
        )
        # Caregiver B owns Participant 2 (Other Child)
        child_b = ChildProfile(
            user_id=caregiver_b.id,
            name="Other Child",
            age_months=36,
            sex="Male",
        )
        db.add_all([child_a, child_b])
        db.commit()

        # Create assessment for Participant 1 with completed video (model offline)
        asm_a = Assessment(
            id="asm_test_user_01",
            participant_id=child_a.id,
            status="VIDEO_COMPLETED",
        )
        db.add(asm_a)
        db.commit()

        vid_a = VideoAssessment(
            assessment_id=asm_a.id,
            session_id="vsession_test_01",
            attempt_number=1,
            status="video_model_not_available",
            duration_seconds=16.22,
            valid_frame_ratio=1.0,
            feature_count=47,
            verification_status="verified",
            video_score=None,
            video_confidence=None,
            predicted_class=None,
            detail="Video feature extraction complete. Video classifier model (video_model.pkl) is not available; no prediction generated.",
        )
        db.add(vid_a)
        db.commit()

        # Token for Caregiver A and Caregiver B
        token_a = create_access_token(user_id=caregiver_a.id, email=caregiver_a.email, role=caregiver_a.role)
        token_b = create_access_token(user_id=caregiver_b.id, email=caregiver_b.email, role=caregiver_b.role)

        yield {
            "db": db,
            "child_a": child_a,
            "child_b": child_b,
            "asm_a": asm_a,
            "token_a": token_a,
            "token_b": token_b,
        }
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)


def test_caregiver_can_access_own_participant_report_and_assessments(test_db_setup):
    data = test_db_setup

    def override_get_db():
        yield data["db"]

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        # Caregiver A gets their own participants list
        resp = client.get("/api/v1/participants", headers={"Authorization": f"Bearer {data['token_a']}"})
        assert resp.status_code == 200
        profiles = resp.json()
        assert len(profiles) == 1
        assert profiles[0]["id"] == data["child_a"].id
        assert profiles[0]["name"] == "MindBloom Test User"

        # Caregiver A gets assessments for Participant 1
        resp = client.get(
            f"/api/v1/participants/{data['child_a'].id}/assessments",
            headers={"Authorization": f"Bearer {data['token_a']}"},
        )
        assert resp.status_code == 200
        asms = resp.json()
        assert len(asms) == 1
        assert asms[0]["assessment_id"] == data["asm_a"].id

        # Caregiver A gets video assessment result
        resp = client.get(
            f"/api/v1/assessments/{data['asm_a'].id}/video/result",
            headers={"Authorization": f"Bearer {data['token_a']}"},
        )
        assert resp.status_code == 200
        v_res = resp.json()
        assert v_res["participant_id"] == data["child_a"].id
        assert v_res["status"] == "video_model_not_available"
        # Zero invented scores:
        assert v_res["video_score"] is None
        assert v_res["video_confidence"] is None
        assert v_res["predicted_class"] is None
        assert v_res["valid_frame_ratio"] == 1.0
    finally:
        app.dependency_overrides.clear()


def test_unauthorized_caregiver_cannot_access_other_participant_data(test_db_setup):
    data = test_db_setup

    def override_get_db():
        yield data["db"]

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        # Caregiver B attempts to access Participant 1's history
        resp = client.get(
            f"/api/v1/participants/{data['child_a'].id}/history",
            headers={"Authorization": f"Bearer {data['token_b']}"},
        )
        assert resp.status_code == 403

        # Caregiver B attempts to access Participant 1's assessments
        resp = client.get(
            f"/api/v1/participants/{data['child_a'].id}/assessments",
            headers={"Authorization": f"Bearer {data['token_b']}"},
        )
        assert resp.status_code == 403

        # Caregiver B attempts to access Participant 1's assessment result
        resp = client.get(
            f"/api/v1/assessments/{data['asm_a'].id}/video/result",
            headers={"Authorization": f"Bearer {data['token_b']}"},
        )
        assert resp.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_missing_questionnaire_returns_empty_screenings_without_demo_defaults(test_db_setup):
    """
    Ensures that for a participant who has not taken a questionnaire,
    the backend returns an empty screenings list so the frontend will not display fake scores.
    """
    data = test_db_setup

    def override_get_db():
        yield data["db"]

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        resp = client.get(
            f"/api/v1/participants/{data['child_a'].id}/history",
            headers={"Authorization": f"Bearer {data['token_a']}"},
        )
        assert resp.status_code == 200
        history = resp.json()
        assert history["participant_id"] == data["child_a"].id
        assert history["total_screenings"] == 0
        assert len(history["screenings"]) == 0
    finally:
        app.dependency_overrides.clear()


def test_real_questionnaire_score_persisted_and_returned_honestly(test_db_setup):
    """
    When a genuine questionnaire screening transaction exists, it is faithfully returned.
    """
    data = test_db_setup
    db = data["db"]

    # Add a real screening transaction for Participant 1
    screening = ScreeningTransaction(
        child_id=data["child_a"].id,
        questionnaire_score=0.8125,
        video_score=None,
        video_confidence=None,
        hybrid_risk_score=0.8125,
        risk_tier="High",
        verification_status="verified",
        models_evaluated="questionnaire_only",
    )
    db.add(screening)
    db.commit()

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)

    try:
        resp = client.get(
            f"/api/v1/participants/{data['child_a'].id}/history",
            headers={"Authorization": f"Bearer {data['token_a']}"},
        )
        assert resp.status_code == 200
        history = resp.json()
        assert history["total_screenings"] == 1
        assert history["screenings"][0]["questionnaire_score"] == pytest.approx(0.8125, abs=1e-4)
        assert history["screenings"][0]["video_score"] is None
    finally:
        app.dependency_overrides.clear()
