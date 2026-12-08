"""Repeated assessment & multi-user access integration tests."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import (
    Base,
    User,
    ChildProfile,
    ClinicianParticipantAssignment,
)
from app.main import app, get_db
from app.auth import hash_password, create_access_token


@pytest.fixture()
def client_and_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    db = TestingSessionLocal()

    cg1 = User(email="cg1@test.com", hashed_password=hash_password("MindBloom@123"), role="CAREGIVER", is_active=1)
    cg2 = User(email="cg2@test.com", hashed_password=hash_password("MindBloom@123"), role="CAREGIVER", is_active=1)
    cl1 = User(email="cl1@test.com", hashed_password=hash_password("MindBloom@123"), role="CLINICIAN", is_active=1)
    cl2 = User(email="cl2@test.com", hashed_password=hash_password("MindBloom@123"), role="CLINICIAN", is_active=1)
    db.add_all([cg1, cg2, cl1, cl2])
    db.commit()
    for u in (cg1, cg2, cl1, cl2):
        db.refresh(u)

    boy1 = ChildProfile(name="Boy 1", age_months=48, sex="M", user_id=cg1.id)
    boy2 = ChildProfile(name="Boy 2", age_months=54, sex="M", user_id=cg2.id)
    db.add_all([boy1, boy2])
    db.commit()
    db.refresh(boy1)
    db.refresh(boy2)

    db.add_all([
        ClinicianParticipantAssignment(clinician_id=cl1.id, child_id=boy1.id, assigned_by=cg1.id, assignment_status="ACTIVE"),
        ClinicianParticipantAssignment(clinician_id=cl2.id, child_id=boy2.id, assigned_by=cg2.id, assignment_status="ACTIVE"),
    ])
    db.commit()

    with TestClient(app) as client:
        yield client, {"cg1": cg1, "cg2": cg2, "cl1": cl1, "cl2": cl2, "boy1": boy1, "boy2": boy2}
    db.close()
    app.dependency_overrides.clear()


def _hdr(user):
    token = create_access_token(user.id, user.email, role=user.role)
    return {"Authorization": f"Bearer {token}"}


def test_repeated_independent_assessments_and_rbac(client_and_db):
    client, ctx = client_and_db
    cg1_h = _hdr(ctx["cg1"])
    cl1_h = _hdr(ctx["cl1"])
    cg2_h = _hdr(ctx["cg2"])
    cl2_h = _hdr(ctx["cl2"])
    boy1_id = ctx["boy1"].id

    # Visit 1: Caregiver 1 creates Assessment 1 for Boy 1
    a1 = client.post("/api/v1/assessments", json={"participant_id": boy1_id}, headers=cg1_h)
    assert a1.status_code in (200, 201)
    a1_id = a1.json()["assessment_id"]

    # Questionnaire starts blank/pending and submits pattern 1 (all 1s)
    q1_get = client.get(f"/api/v1/assessments/{a1_id}/questionnaire", headers=cg1_h)
    assert q1_get.status_code == 200
    assert q1_get.json()["status"] == "pending"
    feats1 = {"age": 4, "sex": 1, "jaundice": 0, "family_asd": 0, "social_responsiveness": 5, **{f"A{i}": 1 for i in range(1, 11)}}
    q1_post = client.post(f"/api/v1/assessments/{a1_id}/questionnaire", json={"features": feats1}, headers=cg1_h)
    assert q1_post.status_code == 200, q1_post.json()
    score1 = q1_post.json()["questionnaire_score"]

    # Integrate Assessment 1
    i1 = client.post(f"/api/v1/assessments/{a1_id}/integrate", headers=cg1_h)
    assert i1.status_code == 200

    # Visit 2: Same caregiver creates Assessment 2 for the SAME Boy 1
    a2 = client.post("/api/v1/assessments", json={"participant_id": boy1_id}, headers=cg1_h)
    assert a2.status_code in (200, 201)
    a2_id = a2.json()["assessment_id"]
    assert a2_id != a1_id

    # Questionnaire starts fresh (PENDING) and submits pattern 2 (all 0s)
    q2_get = client.get(f"/api/v1/assessments/{a2_id}/questionnaire", headers=cg1_h)
    assert q2_get.status_code == 200
    assert q2_get.json()["status"] == "pending"
    feats2 = {"age": 4, "sex": 1, "jaundice": 0, "family_asd": 0, "social_responsiveness": 0, **{f"A{i}": 0 for i in range(1, 11)}}
    q2_post = client.post(f"/api/v1/assessments/{a2_id}/questionnaire", json={"features": feats2}, headers=cg1_h)
    assert q2_post.status_code == 200
    score2 = q2_post.json()["questionnaire_score"]
    assert 0.0 <= score1 <= 1.0 and 0.0 <= score2 <= 1.0

    i2 = client.post(f"/api/v1/assessments/{a2_id}/integrate", headers=cg1_h)
    assert i2.status_code == 200

    # Both reports remain independent and accessible to assigned Clinician 1
    r1 = client.get(f"/api/v1/assessments/{a1_id}/report", headers=cl1_h)
    r2 = client.get(f"/api/v1/assessments/{a2_id}/report", headers=cl1_h)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["assessment_id"] == a1_id
    assert r2.json()["assessment_id"] == a2_id

    # Assessment history lists both assessments
    hist = client.get(f"/api/v1/participants/{boy1_id}/assessments", headers=cl1_h)
    assert hist.status_code == 200
    ids = {item["assessment_id"] for item in hist.json()}
    assert {a1_id, a2_id}.issubset(ids)

    # Unauthorized Caregiver 2 and Clinician 2 cannot access Boy 1
    assert client.get(f"/api/v1/participants/{boy1_id}/assessments", headers=cg2_h).status_code == 403
    assert client.get(f"/api/v1/participants/{boy1_id}/assessments", headers=cl2_h).status_code == 403


def test_gmail_only_registration_and_no_clinician_escalation(client_and_db):
    client, _ = client_and_db

    bad = client.post(
        "/api/v1/auth/register",
        json={"email": "outsider@yahoo.com", "password": "Password123!", "full_name": "Outsider"},
    )
    assert bad.status_code == 400

    good = client.post(
        "/api/v1/auth/register",
        json={
            "email": "new.caregiver@gmail.com",
            "password": "Password123!",
            "full_name": "New Caregiver",
            "role": "CLINICIAN",
        },
    )
    assert good.status_code == 201
    assert good.json()["role"] == "CAREGIVER"


def test_strict_assessment_id_upload_linking_and_idempotency(client_and_db, monkeypatch):
    from app.video.service import VideoAnalysisResult

    client, ctx = client_and_db
    cg1_h = _hdr(ctx["cg1"])
    boy1_id = ctx["boy1"].id
    boy2_id = ctx["boy2"].id

    a1 = client.post("/api/v1/assessments", json={"participant_id": boy1_id}, headers=cg1_h)
    assert a1.status_code in (200, 201)
    a1_id = a1.json()["assessment_id"]

    # 1. Missing assessment_id rejected (400)
    missing = client.post(
        "/video/analyze/upload",
        headers=cg1_h,
        files={"file": ("v.mp4", b"fake-mp4", "video/mp4")},
        data={"child_id": str(boy1_id), "enforce_verification": "false"},
    )
    assert missing.status_code == 400

    # 2. Invalid child/assessment combination rejected (404)
    wrong_child = client.post(
        "/video/analyze/upload",
        headers=cg1_h,
        files={"file": ("v.mp4", b"fake-mp4", "video/mp4")},
        data={"child_id": str(boy1_id), "assessment_id": "asm_nonexistent", "enforce_verification": "false"},
    )
    assert wrong_child.status_code == 404

    # 3. Valid upload creates linked VideoAssessment, and retry is idempotent (no duplicates)
    fake_res = VideoAnalysisResult(
        status="success",
        video_score=0.25,
        video_confidence=0.9,
        predicted_class=0,
        session_duration_seconds=15.0,
        valid_frame_ratio=0.9,
        feature_count=47,
        feature_vector={"gaze_looking_away_proportion": 0.12, "deepface_success_ratio": 0.85},
        verification_status="Reference photo not enrolled",
    )
    monkeypatch.setattr("app.main.run_video_session", lambda **kw: fake_res)

    for _ in range(2):
        ok = client.post(
            "/video/analyze/upload",
            headers=cg1_h,
            files={"file": ("v.mp4", b"fake-mp4", "video/mp4")},
            data={"child_id": str(boy1_id), "assessment_id": a1_id, "enforce_verification": "false"},
        )
        assert ok.status_code == 200
        assert ok.json()["deepface_success_ratio"] == pytest.approx(0.85)

    st = client.get(f"/api/v1/assessments/{a1_id}/video/result", headers=cg1_h)
    assert st.status_code == 200, st.json()
    assert st.json()["video_score"] == pytest.approx(0.25)
