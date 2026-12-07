"""
tests/test_p7_integrated_assessment.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive tests for MindBloom P7 CP2B:
- IntegratedAssessmentService
- POST /api/v1/assessments/{assessment_id}/integrate
- GET /api/v1/assessments/{assessment_id}/integrated-result
- GET /api/v1/assessments/{assessment_id}/report

Covers:
1. Questionnaire-only integration (no video run, alpha=1.0, is_multimodal=False)
2. Video model unavailable (video run with offline classifier, telemetry preserved, video_score=None)
3. Full available modalities (questionnaire + video classifier + cognitive game sessions)
4. Missing game sessions (questionnaire + video without games handled transparently)
5. Missing questionnaire (rejected with 400 Bad Request)
6. Idempotency (repeated integrate requests update in place; no duplicate rows)
7. Authorization / IDOR (unauthorized caregiver rejected with 403)
8. Unassigned clinician rejected with 403
9. Assigned clinician allowed on integrate, integrated-result, and report
10. Integrated-result 404 before integration, 200 after integration
11. Report retrieval with pending/missing modalities handled transparently (no crash)
12. Historical game sessions from prior dates NOT silently associated
"""

import datetime
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import (
    Base,
    User,
    ChildProfile,
    Assessment,
    VideoAssessment,
    ScreeningTransaction,
    GameSession,
    ClinicianParticipantAssignment,
)
from app.main import app, get_db
from app.auth import hash_password, create_access_token


def _sample_valid_answers():
    return {
        "A1_Score": 1,
        "A2_Score": 1,
        "A3_Score": 0,
        "A4_Score": 1,
        "A5_Score": 1,
        "A6_Score": 1,
        "A7_Score": 0,
        "A8_Score": 1,
        "A9_Score": 0,
        "A10_Score": 1,
        "age": 4.0,
        "gender": 1,
        "jaundice": 0,
        "family_history_asd": 1,
        "used_app_before": 0,
        "preeclampsia": 0,
        "birth_asphyxia": 0,
        "preterm_birth": 0,
        "low_birth_weight": 0,
        "consanguineous_marriage": 0,
        "social_communication_delay": 5.0,
        "repetitive_behaviors_score": 6.0,
        "sensory_sensitivities": 1,
        "first_words_months": 18.0,
        "two_word_phrases_months": 24.0,
        "eye_contact_age_months": 12.0,
        "social_smile_months": 6.0,
        "intellectual_disability": 0,
        "epilepsy": 0,
        "adhd": 0,
        "language_disorder": 0,
        "motor_delay": 0,
    }


@pytest.fixture
def test_setup():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()

    # Caregiver 1 (Owner)
    cg1 = User(
        email="p7_cg1@mindbloom.org",
        hashed_password=hash_password("Password123!"),
        role="CAREGIVER",
        full_name="Caregiver One",
        is_active=True,
    )
    # Caregiver 2 (Unauthorized)
    cg2 = User(
        email="p7_cg2@mindbloom.org",
        hashed_password=hash_password("Password123!"),
        role="CAREGIVER",
        full_name="Caregiver Two",
        is_active=True,
    )
    # Clinician Assigned
    clin_assigned = User(
        email="p7_clin_assigned@mindbloom.org",
        hashed_password=hash_password("Password123!"),
        role="CLINICIAN",
        full_name="Dr. Assigned",
        is_active=True,
    )
    # Clinician Unassigned
    clin_unassigned = User(
        email="p7_clin_unassigned@mindbloom.org",
        hashed_password=hash_password("Password123!"),
        role="CLINICIAN",
        full_name="Dr. Unassigned",
        is_active=True,
    )
    db.add_all([cg1, cg2, clin_assigned, clin_unassigned])
    db.commit()

    # Child Profile belonging to Caregiver 1
    child = ChildProfile(
        user_id=cg1.id,
        name="Test Participant P7",
        age_months=48,
        sex="Male",
        family_history_asd=True,
        jaundice_history=False,
    )
    db.add(child)
    db.commit()

    # Assignment for Clinician 1
    assign = ClinicianParticipantAssignment(
        clinician_id=clin_assigned.id,
        child_id=child.id,
        assignment_status="ACTIVE",
    )
    db.add(assign)
    db.commit()

    # Parent Assessment Anchor
    assessment = Assessment(
        id="asm_p7_test_001",
        participant_id=child.id,
        status="INITIATED",
        created_at=datetime.datetime.utcnow(),
    )
    db.add(assessment)
    db.commit()

    tok_cg1 = create_access_token(user_id=cg1.id, email=cg1.email, role=cg1.role)
    tok_cg2 = create_access_token(user_id=cg2.id, email=cg2.email, role=cg2.role)
    tok_clin_assigned = create_access_token(user_id=clin_assigned.id, email=clin_assigned.email, role=clin_assigned.role)
    tok_clin_unassigned = create_access_token(user_id=clin_unassigned.id, email=clin_unassigned.email, role=clin_unassigned.role)

    yield {
        "db": db,
        "cg1": cg1,
        "cg2": cg2,
        "child": child,
        "assessment": assessment,
        "tok_cg1": tok_cg1,
        "tok_cg2": tok_cg2,
        "tok_clin_assigned": tok_clin_assigned,
        "tok_clin_unassigned": tok_clin_unassigned,
    }
    db.close()
    Base.metadata.drop_all(bind=engine)


def test_integrate_questionnaire_only(test_setup):
    """
    Questionnaire submitted, but video was not conducted.
    Integration succeeds, video_score is None, alpha is 1.0, is_multimodal is False.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # 1. Submit questionnaire
            q_res = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )
            assert q_res.status_code == 200
            q_score = q_res.json()["questionnaire_score"]

            # 2. Integrate assessment
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 200
            res = resp.json()

            assert res["status"] == "Success"
            assert res["is_multimodal"] is False
            assert res["assessment_status"] == "COMPLETED"
            assert res["questionnaire"]["status"] == "COMPLETED"
            assert res["questionnaire"]["score"] == pytest.approx(q_score, 0.001)
            assert res["video"] is None
            assert res["fusion"]["alpha"] == 1.0
            assert res["fusion"]["hybrid_risk_score"] == pytest.approx(q_score, 0.001)
            assert "Questionnaire screening" in res["clinical_recommendation"] or "questionnaire" in res["clinical_recommendation"].lower()
    finally:
        app.dependency_overrides.clear()


def test_integrate_video_model_unavailable(test_setup):
    """
    Questionnaire submitted and video assessment ran, but video_model was offline.
    Integration succeeds, MediaPipe and ViT telemetry are preserved, video_score remains None,
    result is clearly identified as questionnaire-only classification.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # 1. Submit questionnaire
            q_res = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )
            assert q_res.status_code == 200
            q_score = q_res.json()["questionnaire_score"]

            # 2. Add VideoAssessment with video_model_not_available
            va = VideoAssessment(
                assessment_id=data["assessment"].id,
                session_id="vsession_p7_test_offline",
                attempt_number=1,
                status="video_model_not_available",
                duration_seconds=16.0,
                valid_frame_ratio=1.0,
                feature_count=18,
                mediapipe_summary_json={"blink_rate_per_min": 15.0, "gaze_looking_away_proportion": 0.22},
                vit_dominant_emotion="Neutral",
                vit_emotion_scores={"Neutral": 0.88, "Happy": 0.08},
                vit_interpretation="Affective display primarily Neutral across 18 valid frames.",
                verification_status="verified",
                liveness_status="passed",
                unverified_frames_excluded=0,
                video_score=None,
                video_confidence=None,
                predicted_class=None,
                detail="video_model.pkl absent; behavioral feature extraction completed successfully.",
            )
            db.add(va)
            db.commit()

            # 3. Integrate
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 200
            res = resp.json()

            assert res["is_multimodal"] is False
            assert res["video"]["video_score"] is None
            assert res["video"]["verification_status"] == "verified"
            assert res["video"]["mediapipe"]["gaze_looking_away_proportion"] == 0.22
            assert res["video"]["vit"]["dominant_emotion"] == "Neutral"
            assert res["fusion"]["alpha"] == 1.0
            assert res["fusion"]["hybrid_risk_score"] == pytest.approx(q_score, 0.001)
    finally:
        app.dependency_overrides.clear()


def test_integrate_full_modalities(test_setup):
    """
    Questionnaire, video with classifier prediction, and cognitive game session are all present.
    Calculates multimodal fusion with weighted alpha, includes descriptive game engagement metrics.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # 1. Questionnaire
            q_res = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )
            assert q_res.status_code == 200
            q_score = q_res.json()["questionnaire_score"]

            # 2. Video with classifier prediction
            va = VideoAssessment(
                assessment_id=data["assessment"].id,
                session_id="vsession_p7_test_full",
                attempt_number=1,
                status="success",
                duration_seconds=30.0,
                valid_frame_ratio=0.98,
                feature_count=35,
                mediapipe_summary_json={"gaze_looking_away_proportion": 0.40},
                vit_dominant_emotion="Focused",
                vit_emotion_scores={"Focused": 0.75},
                verification_status="verified",
                video_score=0.45,
                video_confidence=0.85,
                predicted_class=1,
            )
            db.add(va)
            db.commit()

            # 3. Game session associated with this assessment
            gs = GameSession(
                session_id=f"gs_p7_{data['assessment'].id}_1",
                child_id=data["child"].id,
                game_id="memory-match",
                game_name="Memory Match",
                status="COMPLETED",
                accuracy=88.5,
                reaction_time_ms=520.0,
                completion_time_sec=42.0,
                completion_rate=1.0,
                started_at=datetime.datetime.utcnow(),
                completed_at=datetime.datetime.utcnow(),
            )
            db.add(gs)
            db.commit()

            # 4. Integrate
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 200
            res = resp.json()

            assert res["is_multimodal"] is True
            assert res["video"]["video_score"] == 0.45
            assert res["video"]["video_confidence"] == 0.85
            assert res["fusion"]["alpha"] < 1.0
            assert res["games"]["status"] == "COMPLETED"
            assert res["games"]["total_sessions"] == 1
            assert res["games"]["average_accuracy"] == 88.5
            assert res["games"]["average_reaction_time_ms"] == 520.0
    finally:
        app.dependency_overrides.clear()


def test_integrate_missing_game_sessions(test_setup):
    """
    Questionnaire and video present, but zero game sessions conducted.
    Integration succeeds transparently with games.status == 'NO_SESSIONS'.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # Submit questionnaire
            client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )

            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 200
            res = resp.json()
            assert res["games"]["status"] == "NO_SESSIONS"
            assert res["games"]["total_sessions"] == 0
            assert res["games"]["sessions"] == []
    finally:
        app.dependency_overrides.clear()


def test_integrate_missing_questionnaire(test_setup):
    """
    Cannot integrate an assessment when questionnaire responses have not been submitted.
    Returns 400 Bad Request with diagnostic explanation.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 400
            assert "Questionnaire responses have not been submitted" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_integrate_idempotency(test_setup):
    """
    Repeated integrate requests update the assessment record in-place.
    They return identical clinical results and never create duplicate rows.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )

            # First integration
            resp1 = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp1.status_code == 200
            score1 = resp1.json()["fusion"]["hybrid_risk_score"]

            # Count rows
            count1 = db.query(ScreeningTransaction).filter(ScreeningTransaction.child_id == data["child"].id).count()
            assert count1 == 1

            # Second integration (idempotent repeat)
            resp2 = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp2.status_code == 200
            score2 = resp2.json()["fusion"]["hybrid_risk_score"]
            assert score1 == score2

            count2 = db.query(ScreeningTransaction).filter(ScreeningTransaction.child_id == data["child"].id).count()
            assert count2 == 1
    finally:
        app.dependency_overrides.clear()


def test_authorization_idor_caregiver_forbidden(test_setup):
    """
    Caregiver 2 cannot integrate, retrieve integrated result, or view report for Caregiver 1's assessment.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # Caregiver 2 integration attempt -> 403
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg2']}"},
            )
            assert resp.status_code == 403

            # Caregiver 2 result retrieval -> 403
            resp_res = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/integrated-result",
                headers={"Authorization": f"Bearer {data['tok_cg2']}"},
            )
            assert resp_res.status_code == 403

            # Caregiver 2 report retrieval -> 403
            resp_rep = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/report",
                headers={"Authorization": f"Bearer {data['tok_cg2']}"},
            )
            assert resp_rep.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_authorization_unassigned_clinician_forbidden(test_setup):
    """
    Unassigned clinician is rejected with 403 on integrate, integrated-result, and report.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_clin_unassigned']}"},
            )
            assert resp.status_code == 403

            resp_res = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/integrated-result",
                headers={"Authorization": f"Bearer {data['tok_clin_unassigned']}"},
            )
            assert resp_res.status_code == 403

            resp_rep = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/report",
                headers={"Authorization": f"Bearer {data['tok_clin_unassigned']}"},
            )
            assert resp_rep.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_authorization_assigned_clinician_allowed(test_setup):
    """
    Assigned clinician can integrate, retrieve integrated result, and view report.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # 1. Caregiver submits questionnaire
            client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )

            # 2. Assigned clinician integrates
            resp_int = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_clin_assigned']}"},
            )
            assert resp_int.status_code == 200

            # 3. Assigned clinician retrieves integrated result
            resp_res = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/integrated-result",
                headers={"Authorization": f"Bearer {data['tok_clin_assigned']}"},
            )
            assert resp_res.status_code == 200

            # 4. Assigned clinician retrieves report
            resp_rep = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/report",
                headers={"Authorization": f"Bearer {data['tok_clin_assigned']}"},
            )
            assert resp_rep.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_get_integrated_result_before_and_after_integration(test_setup):
    """
    GET /api/v1/assessments/{assessment_id}/integrated-result returns 404 before integration
    and 200 after integration.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # Before questionnaire & integration -> 404
            res_before = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/integrated-result",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert res_before.status_code == 404

            # Submit questionnaire
            client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )

            # Still not integrated -> 404
            res_mid = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/integrated-result",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert res_mid.status_code == 404

            # Integrate
            client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )

            # Now integrated -> 200
            res_after = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/integrated-result",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert res_after.status_code == 200
            assert res_after.json()["status"] == "Success"
    finally:
        app.dependency_overrides.clear()


def test_get_clinical_report_transparent_with_pending_modalities(test_setup):
    """
    GET /api/v1/assessments/{assessment_id}/report returns 200 with honest pending statuses
    when modalities are incomplete, without throwing errors or inventing fake scores.
    """
    data = test_setup
    db = data["db"]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            resp = client.get(
                f"/api/v1/assessments/{data['assessment'].id}/report",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 200
            report = resp.json()

            assert report["status"] == "Success"
            assert report["assessment_id"] == data["assessment"].id
            assert report["participant"]["id"] == data["child"].id
            assert report["is_integrated"] is False
            assert report["composite_score"] is None
            assert report["modalities"]["questionnaire"]["status"] == "PENDING"
            assert report["modalities"]["video"]["status"] == "PENDING"
            assert report["modalities"]["games"]["status"] == "NO_SESSIONS"
    finally:
        app.dependency_overrides.clear()


def test_game_session_does_not_silently_associate_old_history(test_setup):
    """
    Cognitive game sessions completed prior to the assessment lifecycle are NOT silently associated.
    """
    data = test_setup
    db = data["db"]

    # Historical session completed 3 days ago
    three_days_ago = datetime.datetime.utcnow() - datetime.timedelta(days=3)
    old_session = GameSession(
        session_id="gs_historical_old_999",
        child_id=data["child"].id,
        game_id="focus-training",
        game_name="Focus Training",
        status="COMPLETED",
        accuracy=95.0,
        reaction_time_ms=300.0,
        started_at=three_days_ago,
        completed_at=three_days_ago + datetime.timedelta(minutes=5),
    )
    db.add(old_session)
    db.commit()

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            # Submit questionnaire
            client.post(
                f"/api/v1/assessments/{data['assessment'].id}/questionnaire",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
                json={"features": _sample_valid_answers()},
            )

            # Integrate
            resp = client.post(
                f"/api/v1/assessments/{data['assessment'].id}/integrate",
                headers={"Authorization": f"Bearer {data['tok_cg1']}"},
            )
            assert resp.status_code == 200
            res = resp.json()

            # The 3-day-old session must NOT be included in this assessment's game telemetry!
            assert res["games"]["total_sessions"] == 0
            assert res["games"]["status"] == "NO_SESSIONS"
    finally:
        app.dependency_overrides.clear()
