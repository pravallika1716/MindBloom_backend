import uuid
from fastapi.testclient import TestClient
from app.main import app
from app.database import SessionLocal, Base, engine, User, ChildProfile, Assessment, GameSession
from app.auth import create_access_token, ROLE_CAREGIVER


def _create_user_and_token(db, email_prefix: str):
    email = f"{email_prefix}_{uuid.uuid4().hex[:8]}@example.com"
    user = User(
        email=email,
        hashed_password="dummy_hash_for_test",
        role=ROLE_CAREGIVER,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(user_id=user.id, email=user.email, role=user.role)
    return user, {"Authorization": f"Bearer {token}"}


def test_game_session_persists_assessment_id_and_rejects_cross_child():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    client = TestClient(app)
    try:
        user, headers = _create_user_and_token(db, "game_asm")
        child1 = ChildProfile(name="Child One", age_months=48, sex="M", user_id=user.id)
        child2 = ChildProfile(name="Child Two", age_months=60, sex="F", user_id=user.id)
        db.add_all([child1, child2])
        db.commit()
        db.refresh(child1)
        db.refresh(child2)

        asm1 = Assessment(id=f"asm_{uuid.uuid4().hex[:16]}", participant_id=child1.id, status="INITIATED")
        asm2 = Assessment(id=f"asm_{uuid.uuid4().hex[:16]}", participant_id=child2.id, status="INITIATED")
        db.add_all([asm1, asm2])
        db.commit()

        # 1. Game session created with current assessment_id
        resp = client.post(
            f"/api/v1/participants/{child1.id}/games/memory-match/start",
            json={"assessment_id": asm1.id},
            headers=headers,
        )
        assert resp.status_code in (200, 201), resp.text
        data = resp.json()
        assert data["assessment_id"] == asm1.id
        session_id = data["session_id"]

        # Complete session and verify assessment_id is preserved
        comp = client.post(
            f"/api/v1/game-sessions/{session_id}/complete",
            json={"accuracy": 85.0, "completion_time_sec": 30.0, "completion_rate": 100.0},
            headers=headers,
        )
        assert comp.status_code == 200, comp.text
        comp_data = comp.json()
        comp_asm_id = comp_data.get("assessment_id") or comp_data.get("session", {}).get("assessment_id")
        assert comp_asm_id == asm1.id

        # 2. Game session linked to a different child's assessment is rejected
        bad_resp = client.post(
            f"/api/v1/participants/{child1.id}/games/memory-match/start",
            json={"assessment_id": asm2.id},
            headers=headers,
        )
        assert bad_resp.status_code == 400

        # 3. Historical session with NULL assessment_id
        hist = GameSession(
            session_id=f"gs_hist_{uuid.uuid4().hex[:10]}",
            child_id=child1.id,
            assessment_id=None,
            game_id="memory-match",
            game_name="Memory Match",
            status="COMPLETED",
            accuracy=70.0,
        )
        db.add(hist)
        db.commit()

        get_resp = client.get(f"/api/v1/game-sessions/{session_id}", headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.json()["assessment_id"] == asm1.id

        hist_resp = client.get(f"/api/v1/game-sessions/{hist.session_id}", headers=headers)
        assert hist_resp.status_code == 200
        assert hist_resp.json()["assessment_id"] is None
    finally:
        db.close()
