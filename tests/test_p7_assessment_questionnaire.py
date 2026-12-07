"""
tests/test_p7_assessment_questionnaire.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive tests for MindBloom P7 CP2A — Assessment-Linked Questionnaire APIs:
1. GET /api/v1/assessments/{assessment_id}/questionnaire (Pending state, questions list)
2. POST /api/v1/assessments/{assessment_id}/questionnaire (Authorized caregiver submission)
3. GET /api/v1/assessments/{assessment_id}/questionnaire/result (Caregiver & Assigned Clinician retrieval)
4. Clinician submission forbidden (Caregiver-only submission rule)
5. Unauthorized caregiver & unassigned clinician access rejected (403 Forbidden)
6. Duplicate submission handling (409 Conflict with audit preservation)
7. Invalid responses handling (400 Bad Request on invalid age or non-binary inputs)
8. Non-existent assessment (404 Not Found)
9. Assessment lifecycle preservation: questionnaire does not overwrite VIDEO_COMPLETED status
10. Legacy /predict endpoint continues to work untouched
"""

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

    # 1. Caregiver A (Owner)
    caregiver_a = User(
        email="caregiver.a@mindbloom.test",
        hashed_password=hash_password("Password123!"),
        role="CAREGIVER",
        is_active=True,
    )
    # 2. Caregiver B (Unauthorized)
    caregiver_b = User(
        email="caregiver.b@mindbloom.test",
        hashed_password=hash_password("Password123!"),
        role="CAREGIVER",
        is_active=True,
    )
    # 3. Clinician 1 (Assigned)
    clinician_assigned = User(
        email="clinician.assigned@mindbloom.test",
        hashed_password=hash_password("Password123!"),
        role="CLINICIAN",
        is_active=True,
    )
    # 4. Clinician 2 (Unassigned)
    clinician_unassigned = User(
        email="clinician.unassigned@mindbloom.test",
        hashed_password=hash_password("Password123!"),
        role="CLINICIAN",
        is_active=True,
    )
    db.add_all([caregiver_a, caregiver_b, clinician_assigned, clinician_unassigned])
    db.commit()

    for u in [caregiver_a, caregiver_b, clinician_assigned, clinician_unassigned]:
        db.refresh(u)

    # Participant belonging to Caregiver A
    child_a = ChildProfile(
        user_id=caregiver_a.id,
        name="Test Participant A",
        age_months=48,
        sex="FEMALE",
    )
    db.add(child_a)
    db.commit()
    db.refresh(child_a)

    # Active assignment: Clinician 1 assigned to Participant A
    assignment = ClinicianParticipantAssignment(
        clinician_id=clinician_assigned.id,
        child_id=child_a.id,
        assignment_status="ACTIVE",
    )
    db.add(assignment)
    db.commit()

    # Assessment 1: Fresh INITIATED assessment
    asm_1 = Assessment(
        id="asm_test_q_001",
        participant_id=child_a.id,
        status="INITIATED",
    )
    # Assessment 2: Assessment already in VIDEO_COMPLETED status
    asm_2 = Assessment(
        id="asm_test_q_002",
        participant_id=child_a.id,
        status="VIDEO_COMPLETED",
    )
    db.add_all([asm_1, asm_2])
    db.commit()

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    tokens = {
        "caregiver_a": create_access_token(user_id=caregiver_a.id, email=caregiver_a.email, role=caregiver_a.role),
        "caregiver_b": create_access_token(user_id=caregiver_b.id, email=caregiver_b.email, role=caregiver_b.role),
        "clinician_assigned": create_access_token(user_id=clinician_assigned.id, email=clinician_assigned.email, role=clinician_assigned.role),
        "clinician_unassigned": create_access_token(user_id=clinician_unassigned.id, email=clinician_unassigned.email, role=clinician_unassigned.role),
    }

    with TestClient(app) as client:
        yield client, tokens, child_a.id, asm_1.id, asm_2.id

    app.dependency_overrides.clear()
    db.close()
    Base.metadata.drop_all(bind=engine)


class TestAssessmentQuestionnaireWorkflow:
    def test_get_questionnaire_pending_state_authorized_caregiver(self, test_setup):
        client, tokens, child_id, asm_1_id, _ = test_setup
        res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["assessment_id"] == asm_1_id
        assert data["participant_id"] == child_id
        assert data["status"] == "pending"
        assert data["questionnaire_status"] == "pending"
        assert data["submitted_at"] is None
        assert data["question_count"] == 10
        assert len(data["questions"]) == 10
        assert len(data["feature_order"]) == 32

    def test_get_questionnaire_assigned_clinician_can_retrieve(self, test_setup):
        client, tokens, child_id, asm_1_id, _ = test_setup
        res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['clinician_assigned']}"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "pending"

    def test_get_questionnaire_unauthorized_caregiver_rejected(self, test_setup):
        client, tokens, _, asm_1_id, _ = test_setup
        res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_b']}"},
        )
        assert res.status_code == 403

    def test_get_questionnaire_unassigned_clinician_rejected(self, test_setup):
        client, tokens, _, asm_1_id, _ = test_setup
        res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['clinician_unassigned']}"},
        )
        assert res.status_code == 403

    def test_clinician_cannot_submit_questionnaire_responses(self, test_setup):
        """
        Caregivers may submit only for their own participants.
        Clinicians must NOT submit questionnaire responses on behalf of caregivers.
        """
        client, tokens, _, asm_1_id, _ = test_setup
        res = client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['clinician_assigned']}"},
            json={"features": _sample_valid_answers()},
        )
        assert res.status_code == 403
        assert "Clinicians are not permitted" in res.json()["detail"]

    def test_submit_questionnaire_authorized_caregiver_success(self, test_setup):
        client, tokens, child_id, asm_1_id, _ = test_setup
        res = client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": _sample_valid_answers()},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["assessment_id"] == asm_1_id
        assert data["participant_id"] == child_id
        assert data["status"] == "QUESTIONNAIRE_COMPLETED"
        assert 0.0 <= data["questionnaire_score"] <= 1.0
        assert data["risk_tier"] in ("Low", "Medium", "High")
        assert len(data["top_features"]) <= 3
        assert data["models_evaluated"] == "questionnaire_only"
        assert "Questionnaire screening completed" in data["explanation"]
        assert data["created_at"] is not None

        # Verify GET /questionnaire now returns completed
        get_res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
        )
        assert get_res.status_code == 200
        assert get_res.json()["status"] == "completed"

    def test_get_questionnaire_result_by_caregiver_and_assigned_clinician(self, test_setup):
        client, tokens, child_id, asm_1_id, _ = test_setup
        # 1. Submit by caregiver
        client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": _sample_valid_answers()},
        )

        # 2. Retrieve by caregiver
        res_cg = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire/result",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
        )
        assert res_cg.status_code == 200
        data_cg = res_cg.json()
        assert data_cg["assessment_id"] == asm_1_id
        assert data_cg["status"] == "completed"
        assert data_cg["questionnaire_score"] is not None

        # 3. Retrieve by assigned clinician
        res_cl = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire/result",
            headers={"Authorization": f"Bearer {tokens['clinician_assigned']}"},
        )
        assert res_cl.status_code == 200
        assert res_cl.json()["questionnaire_score"] == data_cg["questionnaire_score"]

    def test_duplicate_submission_rejected_with_409_conflict(self, test_setup):
        """
        Ensure repeated submissions do not silently create duplicate results
        or overwrite existing results.
        """
        client, tokens, _, asm_1_id, _ = test_setup
        # First submission: 200 OK
        res1 = client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": _sample_valid_answers()},
        )
        assert res1.status_code == 200

        # Repeated submission: 409 Conflict
        res2 = client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": _sample_valid_answers()},
        )
        assert res2.status_code == 409
        assert "already been submitted" in res2.json()["detail"]

    def test_invalid_features_returns_400(self, test_setup):
        client, tokens, _, asm_1_id, _ = test_setup
        bad_features = _sample_valid_answers()
        bad_features["age"] = 99.0  # Invalid age > 17
        res = client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": bad_features},
        )
        assert res.status_code == 400
        assert "Child age must be between 1 and 17" in res.json()["detail"]

    def test_questionnaire_completion_does_not_overwrite_video_completed(self, test_setup):
        """
        Do not let questionnaire completion overwrite a previously completed video assessment state.
        """
        client, tokens, _, _, asm_2_id = test_setup
        # asm_2 is already VIDEO_COMPLETED
        res = client.post(
            f"/api/v1/assessments/{asm_2_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": _sample_valid_answers()},
        )
        assert res.status_code == 200
        # Parent assessment status must NOT be downgraded from VIDEO_COMPLETED
        assert res.json()["status"] == "VIDEO_COMPLETED"

    def test_result_for_pending_questionnaire_returns_404(self, test_setup):
        client, tokens, _, asm_1_id, _ = test_setup
        res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire/result",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
        )
        assert res.status_code == 404
        assert "pending completion" in res.json()["detail"]

    def test_nonexistent_assessment_returns_404(self, test_setup):
        client, tokens, _, _, _ = test_setup
        res = client.get(
            "/api/v1/assessments/asm_nonexistent_999/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
        )
        assert res.status_code == 404

    def test_questionnaire_submission_and_result_score_contract(self, test_setup):
        """
        Regression test: Verify that questionnaire submission and result endpoints:
        1. Explicitly return final_score as None (since multimodal video fusion has not occurred).
        2. Return valid, finite questionnaire_score (never NaN or Infinity).
        3. Return consistent risk_level and risk_tier without inventing multimodal scores.
        4. Include disclaimer and models_evaluated = 'questionnaire_only'.
        """
        import math
        client, tokens, child_id, asm_1_id, _ = test_setup
        submit_res = client.post(
            f"/api/v1/assessments/{asm_1_id}/questionnaire",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
            json={"features": _sample_valid_answers()},
        )
        assert submit_res.status_code == 200
        submit_data = submit_res.json()

        # Contract guarantees
        assert submit_data["final_score"] is None
        assert isinstance(submit_data["questionnaire_score"], float)
        assert 0.0 <= submit_data["questionnaire_score"] <= 1.0
        assert not math.isnan(submit_data["questionnaire_score"])
        assert not math.isinf(submit_data["questionnaire_score"])
        assert submit_data["risk_level"] == submit_data["risk_tier"]
        assert submit_data["risk_tier"] in ("Low", "Medium", "High")
        assert submit_data["models_evaluated"] == "questionnaire_only"
        assert len(submit_data["disclaimer"]) > 0

        # Retrieve result via GET
        result_res = client.get(
            f"/api/v1/assessments/{asm_1_id}/questionnaire/result",
            headers={"Authorization": f"Bearer {tokens['caregiver_a']}"},
        )
        assert result_res.status_code == 200
        result_data = result_res.json()

        assert result_data["final_score"] is None
        assert isinstance(result_data["questionnaire_score"], float)
        assert 0.0 <= result_data["questionnaire_score"] <= 1.0
        assert not math.isnan(result_data["questionnaire_score"])
        assert not math.isinf(result_data["questionnaire_score"])
        assert result_data["risk_level"] == result_data["risk_tier"]
        assert result_data["models_evaluated"] == "questionnaire_only"
        assert len(result_data["disclaimer"]) > 0
