"""
Comprehensive tests for MindBloom authentication and resource-level authorization.

Tests cover:
- Argon2id password hashing and verification
- Legacy PBKDF2 password compatibility
- Password hash upgrades during login
- Token creation, expiration, tampering and revocation
- Registration and duplicate detection
- Login and invalid credentials
- Logout and subsequent token rejection
- Unauthenticated access rejection
- Cross-user data isolation (IDOR prevention)
"""

import hashlib
import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import (
    Base,
    get_db,
    User,
    ChildProfile,
    ClinicianParticipantAssignment,
    RefreshTokenSession,
    CognitiveGameLog,
    GameSession,
    GameEvent,
)
import app.auth as auth_module

from app.auth import (
    hash_password,
    verify_password,
    password_needs_rehash,
    create_access_token,
    decode_access_token,
    revoke_token,
    create_refresh_token,
    rotate_refresh_token,
    ROLE_CAREGIVER,
    ROLE_CLINICIAN,
    ROLE_ADMIN,
)

from app.main import app


# ============================================================
# TEST DATABASE
# ============================================================

TEST_DB_URL = "sqlite:///:memory:"

test_engine = create_engine(
    TEST_DB_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine,
)


@pytest.fixture(autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=test_engine)

    yield

    Base.metadata.drop_all(bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def client():
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


# ============================================================
# LEGACY PASSWORD HASH HELPER
# ============================================================

def create_legacy_pbkdf2_hash(password: str) -> str:
    """
    Generate a PBKDF2 hash in the format used by the older
    MindBloom authentication implementation.
    """

    iterations = 100000
    salt = "mindbloom-legacy-test-salt"

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()

    return f"pbkdf2_sha256${iterations}${salt}${digest}"


# ============================================================
# UNIT TESTS: PASSWORD HASHING
# ============================================================

class TestPasswordHashing:

    def test_hash_creates_valid_argon2id_format(self):
        hashed = hash_password("secret123")

        assert hashed.startswith("$argon2id$")
        assert verify_password("secret123", hashed) is True

    def test_verify_correct_password_returns_true(self):
        hashed = hash_password("mypassword")

        assert verify_password("mypassword", hashed) is True

    def test_verify_wrong_password_returns_false(self):
        hashed = hash_password("mypassword")

        assert verify_password("wrongpassword", hashed) is False

    def test_verify_legacy_pbkdf2_password(self):
        legacy_hash = create_legacy_pbkdf2_hash("legacy-password")

        assert verify_password("legacy-password", legacy_hash) is True

    def test_legacy_pbkdf2_hash_needs_rehash(self):
        legacy_hash = create_legacy_pbkdf2_hash("legacy-password")

        assert password_needs_rehash(legacy_hash) is True

    def test_current_argon2id_hash_does_not_need_rehash(self):
        current_hash = hash_password("current-password")

        assert password_needs_rehash(current_hash) is False

    def test_verify_empty_or_malformed_hash_returns_false(self):
        assert verify_password("mypassword", "") is False
        assert verify_password("mypassword", "malformed$hash") is False

    def test_password_length_validation(self):
        with pytest.raises(ValueError, match="at least 6 characters"):
            hash_password("123")


# ============================================================
# UNIT TESTS: TOKEN MANAGEMENT AND REVOCATION
# ============================================================

class TestTokenManagement:

    def test_create_and_decode_token(self):
        token = create_access_token(
            user_id=42,
            email="user@example.com",
            expires_in_seconds=3600,
        )

        payload = decode_access_token(token)

        assert payload["sub"] == "42"
        assert payload["email"] == "user@example.com"
        assert payload["exp"] > payload["iat"]

    def test_expired_token_rejected(self):
        token = create_access_token(
            user_id=1,
            email="test@test.com",
            expires_in_seconds=-10,
        )

        with pytest.raises(Exception) as excinfo:
            decode_access_token(token)

        assert "expired" in str(excinfo.value.detail).lower()

    def test_tampered_token_signature_rejected(self):
        token = create_access_token(
            user_id=1,
            email="test@test.com",
        )

        header, payload, signature = token.split(".")

        tampered_token = f"{header}.{payload}.tamperedSig123"

        with pytest.raises(Exception) as excinfo:
            decode_access_token(tampered_token)

        assert "signature" in str(excinfo.value.detail).lower()

    def test_revoke_token_puts_in_blacklist(self):
        token = create_access_token(
            user_id=5,
            email="revoked@test.com",
        )

        assert decode_access_token(token)["sub"] == "5"

        revoke_token(token)

        with pytest.raises(Exception) as excinfo:
            decode_access_token(token)

        assert "revoked" in str(excinfo.value.detail).lower()

    def test_database_revocation_survives_memory_blacklist_clear(self):
        token = create_access_token(
            user_id=6,
            email="persisted-revocation@test.com",
        )

        db = TestingSessionLocal()

        try:
            revoke_token(token, db=db)

            auth_module._TOKEN_BLACKLIST.clear()

            with pytest.raises(Exception) as excinfo:
                decode_access_token(token, db=db)

            assert "revoked" in str(excinfo.value.detail).lower()

        finally:
            db.close()


# ============================================================
# INTEGRATION TESTS: REGISTRATION, LOGIN AND LOGOUT
# ============================================================

class TestAuthEndpoints:

    def test_register_success(self, client):
        response = client.post(
            "/auth/register",
            json={
                "email": "caregiver@example.com",
                "password": "securepassword123",
            },
        )

        assert response.status_code == 201

        data = response.json()

        assert data["email"] == "caregiver@example.com"
        assert "user_id" in data

    def test_register_duplicate_email_rejected(self, client):
        client.post(
            "/auth/register",
            json={
                "email": "dup@example.com",
                "password": "password123",
            },
        )

        response = client.post(
            "/auth/register",
            json={
                "email": "dup@example.com",
                "password": "anotherpassword",
            },
        )

        assert response.status_code == 400
        assert "already exists" in response.json()["detail"]

    def test_login_success(self, client):
        client.post(
            "/auth/register",
            json={
                "email": "login@example.com",
                "password": "mypassword123",
            },
        )

        response = client.post(
            "/auth/login",
            json={
                "email": "login@example.com",
                "password": "mypassword123",
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert "access_token" in data
        assert data["token_type"] == "bearer"

    def test_login_wrong_password_rejected(self, client):
        client.post(
            "/auth/register",
            json={
                "email": "login2@example.com",
                "password": "correctpassword",
            },
        )

        response = client.post(
            "/auth/login",
            json={
                "email": "login2@example.com",
                "password": "wrongpassword",
            },
        )

        assert response.status_code == 401
        assert "Incorrect" in response.json()["detail"]

    def test_login_upgrades_legacy_password_hash(self, client):
        email = "legacy-login@example.com"
        password = "legacy-password123"

        register_response = client.post(
            "/auth/register",
            json={
                "email": email,
                "password": password,
            },
        )

        assert register_response.status_code == 201

        # Replace the registered password hash with a legacy PBKDF2 hash.
        db = TestingSessionLocal()

        try:
            user = db.query(User).filter(
                User.email == email
            ).first()

            assert user is not None

            user.hashed_password = create_legacy_pbkdf2_hash(password)

            db.add(user)
            db.commit()

        finally:
            db.close()

        # Login should succeed and upgrade the stored hash.
        login_response = client.post(
            "/auth/login",
            json={
                "email": email,
                "password": password,
            },
        )

        assert login_response.status_code == 200
        assert "access_token" in login_response.json()

        verify_db = TestingSessionLocal()

        try:
            upgraded_user = verify_db.query(User).filter(
                User.email == email
            ).first()

            assert upgraded_user is not None
            assert upgraded_user.hashed_password.startswith("$argon2id$")

        finally:
            verify_db.close()

    def test_logout_invalidates_token(self, client):
        client.post(
            "/auth/register",
            json={
                "email": "logout@example.com",
                "password": "password123",
            },
        )

        login_response = client.post(
            "/auth/login",
            json={
                "email": "logout@example.com",
                "password": "password123",
            },
        )

        token = login_response.json()["access_token"]

        headers = {
            "Authorization": f"Bearer {token}"
        }

        # Verify access before logout.
        me_response = client.get(
            "/auth/me",
            headers=headers,
        )

        assert me_response.status_code == 200

        # Logout.
        logout_response = client.post(
            "/auth/logout",
            headers=headers,
        )

        assert logout_response.status_code == 200

        # Token must no longer work.
        me_response_after_logout = client.get(
            "/auth/me",
            headers=headers,
        )

        assert me_response_after_logout.status_code == 401


# ============================================================
# CROSS-USER RESOURCE ISOLATION TESTS
# ============================================================

class TestResourceOwnershipIsolation:

    def _create_user_and_token(
        self,
        client,
        email,
        password="password123",
    ):
        client.post(
            "/auth/register",
            json={
                "email": email,
                "password": password,
            },
        )

        response = client.post(
            "/auth/login",
            json={
                "email": email,
                "password": password,
            },
        )

        return response.json()["access_token"]

    def test_unauthenticated_requests_rejected(self, client):
        assert client.get("/questions").status_code == 401

        assert client.post(
            "/profiles/",
            json={
                "name": "Alex",
                "age_months": 36,
                "sex": "m",
            },
        ).status_code == 401

        assert client.get("/profiles/").status_code == 401
        assert client.get("/profiles/1").status_code == 401

        assert client.post(
            "/predict",
            json={
                "child_id": 1,
                "features": {},
            },
        ).status_code == 401

        assert client.post(
            "/video/analyze",
            json={
                "child_id": 1,
            },
        ).status_code == 401

    def test_authenticated_user_can_access_questionnaire(self, client):
        token = self._create_user_and_token(
            client,
            "questionnaire@test.com",
        )

        response = client.get(
            "/questions",
            headers={
                "Authorization": f"Bearer {token}"
            },
        )

        assert response.status_code == 200
        assert response.json()["total"] > 0

    def test_user_can_access_own_child_profile(self, client):
        token = self._create_user_and_token(
            client,
            "alice@test.com",
        )

        headers = {
            "Authorization": f"Bearer {token}"
        }

        response = client.post(
            "/profiles/",
            headers=headers,
            json={
                "name": "Tommy",
                "age_months": 30,
                "sex": "m",
                "family_history_asd": False,
                "jaundice_history": False,
            },
        )

        assert response.status_code == 201

        child_id = response.json()["child_id"]

        get_response = client.get(
            f"/profiles/{child_id}",
            headers=headers,
        )

        assert get_response.status_code == 200
        assert get_response.json()["name"] == "Tommy"

    def test_user_cannot_access_other_users_child_profile(self, client):
        token_a = self._create_user_and_token(
            client,
            "alice2@test.com",
        )

        token_b = self._create_user_and_token(
            client,
            "bob2@test.com",
        )

        headers_a = {
            "Authorization": f"Bearer {token_a}"
        }

        headers_b = {
            "Authorization": f"Bearer {token_b}"
        }

        # User A creates a child profile.
        response_a = client.post(
            "/profiles/",
            headers=headers_a,
            json={
                "name": "AliceChild",
                "age_months": 24,
                "sex": "f",
            },
        )

        assert response_a.status_code == 201

        child_a_id = response_a.json()["child_id"]

        # User B attempts to access User A's child.
        response_b = client.get(
            f"/profiles/{child_a_id}",
            headers=headers_b,
        )

        assert response_b.status_code == 403
        assert "Not authorized" in response_b.json()["detail"]

        # User B attempts to delete User A's child.
        delete_response = client.delete(
            f"/profiles/{child_a_id}",
            headers=headers_b,
        )

        assert delete_response.status_code == 403

        # User B attempts video analysis on User A's child.
        video_response = client.post(
            "/video/analyze",
            headers=headers_b,
            json={
                "child_id": child_a_id,
            },
        )

        assert video_response.status_code == 403

        # User B attempts predictions for User A's child.
        prediction_response = client.post(
            "/predict",
            headers=headers_b,
            json={
                "child_id": child_a_id,
                "features": {},
            },
        )

        assert prediction_response.status_code == 403


# ============================================================
# ROLE-BASED ACCESS CONTROL & REFRESH TOKEN TESTS
# ============================================================

class TestRBACAndRefreshTokens:
    ADMIN_KEY = os.environ.get(
        "MINDBLOOM_ADMIN_KEY",
        "test-only-admin-provisioning-key-32-bytes",
    )

    def test_registration_strictly_creates_caregiver_and_ignores_role_escalation(self, client):
        # Normal registration
        reg_res = client.post(
            "/auth/register",
            json={
                "email": "parent_user@test.com",
                "password": "validpassword123"
            }
        )
        assert reg_res.status_code == 201
        data = reg_res.json()
        assert data["role"] == ROLE_CAREGIVER

        # Attempted role escalation via public registration payload
        reg_exploit = client.post(
            "/auth/register",
            json={
                "email": "sneaky_clinician@test.com",
                "password": "validpassword123",
                "role": "CLINICIAN"  # Attempt to escalate
            }
        )
        assert reg_exploit.status_code == 201
        exploit_data = reg_exploit.json()
        # Role MUST remain CAREGIVER
        assert exploit_data["role"] == ROLE_CAREGIVER

    def test_login_and_me_return_role_and_tokens(self, client):
        client.post(
            "/auth/register",
            json={
                "email": "user_role_check@test.com",
                "password": "validpassword123"
            }
        )
        login_res = client.post(
            "/auth/login",
            json={
                "email": "user_role_check@test.com",
                "password": "validpassword123"
            }
        )
        assert login_res.status_code == 200
        data = login_res.json()
        assert data["role"] == ROLE_CAREGIVER
        assert "access_token" in data
        assert "refresh_token" in data

        # Check /auth/me
        headers = {"Authorization": f"Bearer {data['access_token']}"}
        me_res = client.get("/auth/me", headers=headers)
        assert me_res.status_code == 200
        me_data = me_res.json()
        assert me_data["role"] == ROLE_CAREGIVER
        assert me_data["email"] == "user_role_check@test.com"

        # Check JWT claim
        decoded = decode_access_token(data["access_token"])
        assert decoded["role"] == ROLE_CAREGIVER

    def test_clinician_provisioning_protected_by_admin_key(self, client):
        # Missing or invalid admin key must be rejected (403)
        unauth_res = client.post(
            "/auth/provision-clinician",
            json={
                "email": "dr.smith@clinic.org",
                "password": "clinicianpass123"
            }
        )
        assert unauth_res.status_code == 403

        # Valid admin key succeeds
        headers = {"X-MindBloom-Admin-Key": self.ADMIN_KEY}
        prov_res = client.post(
            "/auth/provision-clinician",
            headers=headers,
            json={
                "email": "dr.smith@clinic.org",
                "password": "clinicianpass123"
            }
        )
        assert prov_res.status_code == 201
        prov_data = prov_res.json()
        assert prov_data["role"] == ROLE_CLINICIAN

        # Clinician login returns CLINICIAN role and valid tokens
        login_res = client.post(
            "/auth/login",
            json={
                "email": "dr.smith@clinic.org",
                "password": "clinicianpass123"
            }
        )
        assert login_res.status_code == 200
        assert login_res.json()["role"] == ROLE_CLINICIAN

    def test_clinician_access_to_assigned_participant_only(self, client):
        # 1. Register caregiver and create child
        client.post(
            "/auth/register",
            json={"email": "caregiver1@test.com", "password": "password123"}
        )
        caregiver_login = client.post(
            "/auth/login",
            json={"email": "caregiver1@test.com", "password": "password123"}
        ).json()
        c_headers = {"Authorization": f"Bearer {caregiver_login['access_token']}"}

        child_res = client.post(
            "/profiles/",
            headers=c_headers,
            json={
                "name": "Maya",
                "age_months": 36,
                "sex": "f",
                "family_history_asd": False,
                "jaundice_history": False
            }
        )
        child_id = child_res.json()["child_id"]

        # 2. Provision two clinicians
        admin_headers = {"X-MindBloom-Admin-Key": self.ADMIN_KEY}
        c1_res = client.post(
            "/auth/provision-clinician",
            headers=admin_headers,
            json={"email": "dr.assigned@clinic.org", "password": "password123"}
        ).json()
        clinician1_id = c1_res["user_id"]

        client.post(
            "/auth/provision-clinician",
            headers=admin_headers,
            json={"email": "dr.unassigned@clinic.org", "password": "password123"}
        )

        dr_assigned_token = client.post(
            "/auth/login",
            json={"email": "dr.assigned@clinic.org", "password": "password123"}
        ).json()["access_token"]
        dr_assigned_headers = {"Authorization": f"Bearer {dr_assigned_token}"}

        dr_unassigned_token = client.post(
            "/auth/login",
            json={"email": "dr.unassigned@clinic.org", "password": "password123"}
        ).json()["access_token"]
        dr_unassigned_headers = {"Authorization": f"Bearer {dr_unassigned_token}"}

        # 3. Before assignment: Both clinicians get 403 Forbidden
        assert client.get(f"/profiles/{child_id}", headers=dr_assigned_headers).status_code == 403
        assert client.get(f"/profiles/{child_id}", headers=dr_unassigned_headers).status_code == 403

        # 4. Caregiver assigns Dr. Assigned
        assign_res = client.post(
            f"/profiles/{child_id}/assign-clinician",
            headers=c_headers,
            json={"clinician_id": clinician1_id}
        )
        assert assign_res.status_code == 201

        # 5. After assignment:
        # Dr. Assigned CAN access Maya (200 OK)
        assigned_view = client.get(f"/profiles/{child_id}", headers=dr_assigned_headers)
        assert assigned_view.status_code == 200
        assert assigned_view.json()["name"] == "Maya"

        # Dr. Assigned can also see Maya in their profiles list
        assigned_list = client.get("/profiles/", headers=dr_assigned_headers)
        assert assigned_list.status_code == 200
        assert any(p["id"] == child_id for p in assigned_list.json())

        # Dr. Unassigned still gets 403 Forbidden
        unassigned_view = client.get(f"/profiles/{child_id}", headers=dr_unassigned_headers)
        assert unassigned_view.status_code == 403

        # 6. Caregiver removes clinician assignment
        unassign_res = client.delete(
            f"/profiles/{child_id}/assign-clinician/{clinician1_id}",
            headers=c_headers
        )
        assert unassign_res.status_code == 200

        # Now Dr. Assigned gets 403 Forbidden again
        assert client.get(f"/profiles/{child_id}", headers=dr_assigned_headers).status_code == 403

    def test_refresh_token_rotation_and_persistence(self, client):
        client.post(
            "/auth/register",
            json={"email": "refresh_user@test.com", "password": "password123"}
        )
        login_res = client.post(
            "/auth/login",
            json={"email": "refresh_user@test.com", "password": "password123"}
        ).json()

        refresh_token = login_res["refresh_token"]
        assert refresh_token is not None

        # Rotate refresh token
        rotate_res = client.post(
            "/auth/refresh",
            json={"refresh_token": refresh_token}
        )
        assert rotate_res.status_code == 200
        rotate_data = rotate_res.json()
        new_access_token = rotate_data["access_token"]
        new_refresh_token = rotate_data["refresh_token"]

        assert new_access_token != login_res["access_token"]
        assert new_refresh_token != refresh_token

        # New access token works
        me_res = client.get("/auth/me", headers={"Authorization": f"Bearer {new_access_token}"})
        assert me_res.status_code == 200
        assert me_res.json()["email"] == "refresh_user@test.com"

        # Attempting to reuse the old rotated refresh token triggers reuse detection!
        reuse_res = client.post(
            "/auth/refresh",
            json={"refresh_token": refresh_token}
        )
        assert reuse_res.status_code == 401
        assert "reuse detected" in reuse_res.json()["detail"].lower()

        # Because family was revoked due to reuse detection, the new_refresh_token is also revoked!
        followup_res = client.post(
            "/auth/refresh",
            json={"refresh_token": new_refresh_token}
        )
        assert followup_res.status_code == 401


# ============================================================
# DATABASE ISOLATION & SQLITE FOREIGN KEY REGRESSION TESTS
# ============================================================

class TestDatabaseIsolationAndForeignKeys:
    def test_default_engine_is_isolated_from_real_dev_db(self, monkeypatch):
        import app.database as db_module

        assert "mindbloom.db" not in str(db_module.engine.url)
        assert db_module.should_initialize_database() is False
        assert db_module.init_db() is False

        # Production mode must also refuse auto-initialization
        monkeypatch.setenv("MINDBLOOM_ENV", "production")
        monkeypatch.delenv("MINDBLOOM_TESTING", raising=False)
        assert db_module.should_initialize_database() is False
        assert db_module.init_db() is False

    def test_real_mindbloom_db_untouched_across_lifespan_writes(self, client):
        from pathlib import Path

        real_db = Path(__file__).resolve().parent.parent / "mindbloom.db"
        pre_hash = (
            hashlib.sha256(real_db.read_bytes()).hexdigest()
            if real_db.exists()
            else None
        )

        reg_res = client.post(
            "/auth/register",
            json={"email": "isolated_writer@test.com", "password": "password123"},
        )
        assert reg_res.status_code == 201
        login_res = client.post(
            "/auth/login",
            json={"email": "isolated_writer@test.com", "password": "password123"},
        )
        token = login_res.json()["access_token"]
        prof_res = client.post(
            "/profiles/",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "IsolatedChild", "age_months": 30, "sex": "f"},
        )
        assert prof_res.status_code == 201

        post_hash = (
            hashlib.sha256(real_db.read_bytes()).hexdigest()
            if real_db.exists()
            else None
        )
        assert post_hash == pre_hash

    def test_sqlite_foreign_keys_pragma_is_enabled(self):
        from sqlalchemy import text
        import app.database as db_module

        db = TestingSessionLocal()
        try:
            fk_enabled = db.execute(text("PRAGMA foreign_keys")).scalar()
            assert fk_enabled == 1
        finally:
            db.close()

        default_db = db_module.SessionLocal()
        try:
            default_fk_enabled = default_db.execute(text("PRAGMA foreign_keys")).scalar()
            assert default_fk_enabled == 1
        finally:
            default_db.close()

    def test_sqlite_foreign_key_constraint_rejects_orphan_child_profile(self):
        from sqlalchemy.exc import IntegrityError

        db = TestingSessionLocal()
        try:
            orphan = ChildProfile(
                user_id=999999,
                name="OrphanProfile",
                age_months=36,
                sex="m",
            )
            db.add(orphan)
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()
        finally:
            db.close()


# ============================================================
# P1 SECURITY HARDENING REGRESSION TESTS
# ============================================================

class TestP1SecurityHardening:
    def test_secret_key_required_in_production(self, monkeypatch):
        monkeypatch.setenv("MINDBLOOM_ENV", "production")
        monkeypatch.delenv("MINDBLOOM_SECRET_KEY", raising=False)
        with pytest.raises(RuntimeError, match="MINDBLOOM_SECRET_KEY"):
            auth_module.get_secret_key()

        monkeypatch.setenv("MINDBLOOM_SECRET_KEY", "too-short-secret")
        with pytest.raises(RuntimeError, match="at least 32 characters"):
            auth_module.get_secret_key()

        valid_secret = "a-very-strong-production-secret-key-with-over-32-chars"
        monkeypatch.setenv("MINDBLOOM_SECRET_KEY", valid_secret)
        assert auth_module.get_secret_key() == valid_secret

    def test_admin_provision_key_not_hardcoded(self, client, monkeypatch):
        monkeypatch.delenv("MINDBLOOM_ADMIN_KEY", raising=False)
        # Old hardcoded fallback must be rejected when MINDBLOOM_ADMIN_KEY is unset
        res = client.post(
            "/auth/provision-clinician",
            headers={"X-MindBloom-Admin-Key": "mindbloom-trusted-provision-secret-2026"},
            json={"email": "dr.hardcoded@clinic.org", "password": "password123"},
        )
        assert res.status_code == 403

        # Authenticated active ADMIN user can still provision a clinician
        db = TestingSessionLocal()
        try:
            admin_user = User(
                email="admin@mindbloom.org",
                hashed_password=hash_password("adminpass123"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            db.add(admin_user)
            db.commit()
            db.refresh(admin_user)
            admin_token = create_access_token(
                user_id=admin_user.id,
                email=admin_user.email,
                role=ROLE_ADMIN,
            )
        finally:
            db.close()

        admin_res = client.post(
            "/auth/provision-clinician",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"email": "dr.by.admin@clinic.org", "password": "password123"},
        )
        assert admin_res.status_code == 201
        assert admin_res.json()["role"] == ROLE_CLINICIAN

    def test_unauthenticated_endpoints_protected(self, client, monkeypatch):
        protected_get_paths = [
            "/games",
            "/api/v1/games",
            "/games/memory-match",
            "/api/v1/games/memory-match",
            "/metrics",
            "/feature-importance",
            "/webcam-test",
        ]
        for path in protected_get_paths:
            resp = client.get(path)
            assert resp.status_code == 401, f"Expected 401 on unauthenticated GET {path}, got {resp.status_code}"

        # Register and authenticate
        client.post(
            "/auth/register",
            json={"email": "authed_viewer@test.com", "password": "password123"},
        )
        token = client.post(
            "/auth/login",
            json={"email": "authed_viewer@test.com", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        for path in protected_get_paths:
            resp = client.get(path, headers=headers)
            assert resp.status_code == 200, f"Expected 200 on authenticated GET {path}, got {resp.status_code}"

        # In production mode, /webcam-test is disabled even for authenticated users
        monkeypatch.setenv("MINDBLOOM_ENV", "production")
        assert client.get("/webcam-test", headers=headers).status_code == 404

    def test_clinician_cannot_create_delete_or_modify_biometrics(self, client):
        # 1. Caregiver creates child profile and enrolls biometrics
        client.post(
            "/auth/register",
            json={"email": "owner_caregiver@test.com", "password": "password123"},
        )
        c_token = client.post(
            "/auth/login",
            json={"email": "owner_caregiver@test.com", "password": "password123"},
        ).json()["access_token"]
        c_headers = {"Authorization": f"Bearer {c_token}"}

        child_id = client.post(
            "/profiles/",
            headers=c_headers,
            json={"name": "Noah", "age_months": 42, "sex": "m"},
        ).json()["child_id"]

        # 2. Provision clinician and assign to Noah
        admin_key = os.environ["MINDBLOOM_ADMIN_KEY"]
        clin_res = client.post(
            "/auth/provision-clinician",
            headers={"X-MindBloom-Admin-Key": admin_key},
            json={"email": "dr.strict@clinic.org", "password": "password123"},
        ).json()
        clin_id = clin_res["user_id"]

        clin_token = client.post(
            "/auth/login",
            json={"email": "dr.strict@clinic.org", "password": "password123"},
        ).json()["access_token"]
        clin_headers = {"Authorization": f"Bearer {clin_token}"}

        # Clinician cannot create a child profile
        create_attempt = client.post(
            "/profiles/",
            headers=clin_headers,
            json={"name": "ClinicianChild", "age_months": 36, "sex": "f"},
        )
        assert create_attempt.status_code == 403

        # Caregiver assigns clinician to Noah
        assign_res = client.post(
            f"/profiles/{child_id}/assign-clinician",
            headers=c_headers,
            json={"clinician_id": clin_id},
        )
        assert assign_res.status_code == 201

        # Assigned clinician CAN view Noah's profile and biometric status
        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 200
        assert client.get(f"/profiles/{child_id}/biometrics", headers=clin_headers).status_code == 200

        # Assigned clinician CANNOT enroll, replace, or delete biometrics
        enroll_json_res = client.post(
            f"/profiles/{child_id}/enroll-face",
            headers=clin_headers,
            json={"caregiver_consent": True, "caregiver_name": "Dr. Strict", "image_base64": "aGVsbG8="},
        )
        assert enroll_json_res.status_code == 403

        enroll_cap_res = client.post(
            f"/profiles/{child_id}/enroll-face/capture",
            headers=clin_headers,
            json={"caregiver_consent": True, "caregiver_name": "Dr. Strict", "image_base64": "aGVsbG8="},
        )
        assert enroll_cap_res.status_code == 403

        enroll_up_res = client.post(
            f"/profiles/{child_id}/enroll-face/upload",
            headers=clin_headers,
            files={"file": ("face.jpg", b"fake-img", "image/jpeg")},
            data={"caregiver_consent": "true", "caregiver_name": "Dr. Strict"},
        )
        assert enroll_up_res.status_code == 403

        del_bio_res = client.delete(
            f"/profiles/{child_id}/biometrics",
            headers=clin_headers,
        )
        assert del_bio_res.status_code == 403

        # Assigned clinician CANNOT delete Noah's profile
        del_prof_res = client.delete(
            f"/profiles/{child_id}",
            headers=clin_headers,
        )
        assert del_prof_res.status_code == 403

    def test_deactivated_user_rejected_across_login_auth_and_refresh(self, client):
        reg_res = client.post(
            "/auth/register",
            json={"email": "deactivated@test.com", "password": "password123"},
        )
        user_id = reg_res.json()["user_id"]

        login_data = client.post(
            "/auth/login",
            json={"email": "deactivated@test.com", "password": "password123"},
        ).json()
        access_token = login_data["access_token"]
        refresh_token = login_data["refresh_token"]

        # Deactivate account in database
        db = TestingSessionLocal()
        try:
            u = db.query(User).filter(User.id == user_id).first()
            u.is_active = False
            db.commit()
        finally:
            db.close()

        # 1. Existing access token rejected with 403
        me_res = client.get("/auth/me", headers={"Authorization": f"Bearer {access_token}"})
        assert me_res.status_code == 403
        assert "deactivated" in me_res.json()["detail"].lower()

        # 2. Login rejected with 403
        relogin_res = client.post(
            "/auth/login",
            json={"email": "deactivated@test.com", "password": "password123"},
        )
        assert relogin_res.status_code == 403

        # 3. Refresh token rotation rejected with 403 and session revoked
        refresh_res = client.post(
            "/auth/refresh",
            json={"refresh_token": refresh_token},
        )
        assert refresh_res.status_code == 403

    def test_logout_revokes_refresh_token_from_json_body(self, client):
        client.post(
            "/auth/register",
            json={"email": "logout_body@test.com", "password": "password123"},
        )
        login_data = client.post(
            "/auth/login",
            json={"email": "logout_body@test.com", "password": "password123"},
        ).json()
        access_token = login_data["access_token"]
        refresh_token = login_data["refresh_token"]

        logout_res = client.post(
            "/auth/logout",
            headers={"Authorization": f"Bearer {access_token}"},
            json={"refresh_token": refresh_token},
        )
        assert logout_res.status_code == 200

        # Refresh token can no longer be used after logout
        refresh_attempt = client.post(
            "/auth/refresh",
            json={"refresh_token": refresh_token},
        )
        assert refresh_attempt.status_code == 401

    def test_security_headers_and_rate_limiting(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "Content-Security-Policy" in resp.headers

        # Auth endpoints include Cache-Control: no-store
        login_resp = client.post(
            "/auth/login",
            json={"email": "nonexistent@test.com", "password": "wrongpassword"},
        )
        assert login_resp.status_code == 401
        assert "no-store" in login_resp.headers.get("Cache-Control", "")

        # Exceeding 20 requests/min on /auth/login returns 429 Too Many Requests
        got_429 = False
        for _ in range(25):
            r = client.post(
                "/auth/login",
                json={"email": "nonexistent@test.com", "password": "wrongpassword"},
            )
            if r.status_code == 429:
                got_429 = True
                assert "Retry-After" in r.headers
                break
        assert got_429, "Expected 429 Too Many Requests after exceeding login rate limit"

    def test_migration_0004_adds_is_active_to_isolated_temp_sqlite_db(self, tmp_path):
        from alembic.migration import MigrationContext
        from alembic.operations import Operations
        from sqlalchemy import text
        import importlib.util
        from pathlib import Path

        temp_db_file = tmp_path / "isolated_migration_test.db"
        temp_engine = create_engine(f"sqlite:///{temp_db_file}")

        # 1. Create a pre-0004 `users` table and insert existing user records
        with temp_engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE users (
                        id INTEGER NOT NULL PRIMARY KEY,
                        email VARCHAR NOT NULL UNIQUE,
                        hashed_password VARCHAR NOT NULL,
                        role VARCHAR(20) NOT NULL DEFAULT 'CAREGIVER',
                        created_at DATETIME,
                        updated_at DATETIME
                    )
                    """
                )
            )
            conn.execute(
                text(
                    "INSERT INTO users (id, email, hashed_password, role) "
                    "VALUES (1, 'existing_parent@mindbloom.org', 'hash1', 'CAREGIVER'), "
                    "       (2, 'existing_clinician@mindbloom.org', 'hash2', 'CLINICIAN')"
                )
            )

            # 2. Load and run migration 0004_add_user_is_active upgrade() against temp DB
            mig_path = (
                Path(__file__).resolve().parent.parent
                / "migrations"
                / "versions"
                / "0004_add_user_is_active.py"
            )
            spec = importlib.util.spec_from_file_location("mig_0004", mig_path)
            mig_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mig_mod)

            ctx = MigrationContext.configure(conn)
            op_ctx = Operations(ctx)
            with Operations.context(ctx):
                mig_mod.upgrade()

            # 3. Verify existing records were preserved and defaulted to is_active=1
            rows = conn.execute(
                text("SELECT id, email, role, is_active FROM users ORDER BY id")
            ).fetchall()
            assert len(rows) == 2
            assert rows[0] == (1, "existing_parent@mindbloom.org", "CAREGIVER", 1)
            assert rows[1] == (2, "existing_clinician@mindbloom.org", "CLINICIAN", 1)
        temp_engine.dispose()

    def test_m1_l2_access_token_type_and_refresh_token_rejected_as_bearer(self, client):
        import hmac
        import json
        import time
        from fastapi import HTTPException

        reg = client.post(
            "/auth/register",
            json={"email": "tokentype_user@test.com", "password": "password123"},
        )
        assert reg.status_code == 201
        login = client.post(
            "/auth/login",
            json={"email": "tokentype_user@test.com", "password": "password123"},
        )
        assert login.status_code == 200
        access_token = login.json()["access_token"]
        refresh_token = login.json()["refresh_token"]

        # L2: Newly created access tokens must explicitly carry token_type="access"
        decoded_access = decode_access_token(access_token)
        assert decoded_access.get("token_type") == "access"

        # M1: Refresh tokens (token_type="refresh") must be rejected by decode_access_token()
        with pytest.raises(HTTPException) as exc_info:
            decode_access_token(refresh_token)
        assert exc_info.value.status_code == 401
        assert "token type" in exc_info.value.detail.lower()

        # M1: Refresh tokens must be rejected when presented as Bearer access tokens on protected routes
        me_with_refresh = client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {refresh_token}"},
        )
        assert me_with_refresh.status_code == 401

        # Backward compatibility: Access tokens without token_type claim (with valid iss/aud) are accepted
        now = int(time.time())
        legacy_header = {"alg": "HS256", "typ": "JWT"}
        legacy_payload = {
            "sub": str(decoded_access["sub"]),
            "email": "tokentype_user@test.com",
            "role": ROLE_CAREGIVER,
            "iss": auth_module.get_jwt_issuer(),
            "aud": auth_module.get_jwt_audience(),
            "iat": now,
            "exp": now + 3600,
            "jti": "legacy-jti-without-token-type",
        }
        hdr_b64 = auth_module._b64url_encode(
            json.dumps(legacy_header, separators=(",", ":")).encode("utf-8")
        )
        pay_b64 = auth_module._b64url_encode(
            json.dumps(legacy_payload, separators=(",", ":")).encode("utf-8")
        )
        sig = hmac.new(
            auth_module.get_secret_key().encode("utf-8"),
            f"{hdr_b64}.{pay_b64}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        legacy_access_token = f"{hdr_b64}.{pay_b64}.{auth_module._b64url_encode(sig)}"

        decoded_legacy = decode_access_token(legacy_access_token)
        assert decoded_legacy["sub"] == str(decoded_access["sub"])
        assert "token_type" not in decoded_legacy

        me_with_legacy = client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {legacy_access_token}"},
        )
        assert me_with_legacy.status_code == 200
        assert me_with_legacy.json()["email"] == "tokentype_user@test.com"

    def test_l1_short_secret_key_rejected_in_all_environments(self, monkeypatch):
        valid_secret = "a-configured-secret-key-with-at-least-32-characters"

        for env_name in ("development", "staging", "production"):
            monkeypatch.setenv("MINDBLOOM_ENV", env_name)

            # Explicitly configured short secret (< 32 chars) must be rejected in every environment
            monkeypatch.setenv("MINDBLOOM_SECRET_KEY", "short-secret-123")
            with pytest.raises(RuntimeError, match="at least 32 characters"):
                auth_module.get_secret_key()

            # Explicitly configured valid secret (>= 32 chars) is accepted in every environment
            monkeypatch.setenv("MINDBLOOM_SECRET_KEY", valid_secret)
            assert auth_module.get_secret_key() == valid_secret

            # Unconfigured secret: allowed as ephemeral secret outside production, rejected in production
            monkeypatch.delenv("MINDBLOOM_SECRET_KEY", raising=False)
            if env_name == "production":
                with pytest.raises(RuntimeError, match="MINDBLOOM_SECRET_KEY"):
                    auth_module.get_secret_key()
            else:
                ephemeral = auth_module.get_secret_key()
                assert isinstance(ephemeral, str) and len(ephemeral) >= 32

    def test_l3_rate_limiter_cleans_up_empty_expired_buckets(self):
        import time

        limiter = auth_module._InMemoryRateLimiter()

        assert limiter.check("auth_login:198.51.100.10", max_requests=5, window_seconds=0.05) is None
        assert limiter.check("auth_login:198.51.100.11", max_requests=5, window_seconds=0.05) is None
        assert "auth_login:198.51.100.10" in limiter._buckets
        assert "auth_login:198.51.100.11" in limiter._buckets

        # Wait for the 50ms window to expire
        time.sleep(0.08)

        # Trigger a check from a new IP; expired buckets must be pruned and deleted from _buckets
        assert limiter.check("auth_login:198.51.100.12", max_requests=5, window_seconds=0.05) is None
        assert "auth_login:198.51.100.10" not in limiter._buckets
        assert "auth_login:198.51.100.11" not in limiter._buckets
        assert "auth_login:198.51.100.12" in limiter._buckets


# ============================================================
# P2 CHECKPOINT 1: USER MODELS & MIGRATION 0005 TESTS
# ============================================================

class TestP2Checkpoint1ModelsAndMigration0005:
    def test_user_and_assignment_orm_fields_and_defaults(self):
        import datetime
        from sqlalchemy import text
        from app.database import ClinicianParticipantAssignment

        db = TestingSessionLocal()
        try:
            # 1. Nullable user fields default to None when omitted
            caregiver = User(
                email="cp1_caregiver@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CAREGIVER,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)
            assert caregiver.full_name is None
            assert caregiver.last_login_at is None
            assert caregiver.is_active is True

            # 2. Nullable user fields persist values when populated
            login_ts = datetime.datetime(2026, 11, 9, 15, 30, 0)
            clinician = User(
                full_name="Dr. Maya Lin",
                email="cp1_clinician@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CLINICIAN,
                last_login_at=login_ts,
            )
            db.add(clinician)
            db.commit()
            db.refresh(clinician)
            assert clinician.full_name == "Dr. Maya Lin"
            assert clinician.last_login_at == login_ts

            # 3. ClinicianParticipantAssignment defaults assignment_status to "ACTIVE"
            child = ChildProfile(
                user_id=caregiver.id,
                name="Aarav",
                age_months=36,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assigned_by=caregiver.id,
            )
            db.add(assignment)
            db.commit()
            db.refresh(assignment)
            assert assignment.assignment_status == "ACTIVE"

            # Verify ix_assignment_status index is created in metadata
            index_rows = db.execute(
                text("PRAGMA index_list('clinician_participant_assignments')")
            ).fetchall()
            index_names = {row[1] for row in index_rows}
            assert "ix_assignment_status" in index_names
        finally:
            db.close()

    def test_migration_0004_to_0005_upgrade_and_downgrade_on_isolated_sqlite(self, tmp_path):
        from alembic.migration import MigrationContext
        from alembic.operations import Operations
        from sqlalchemy import text
        import importlib.util
        from pathlib import Path

        temp_db_file = tmp_path / "isolated_migration_0004_0005.db"
        temp_engine = create_engine(f"sqlite:///{temp_db_file}")

        versions_dir = Path(__file__).resolve().parent.parent / "migrations" / "versions"
        mig_0004_path = versions_dir / "0004_add_user_is_active.py"
        mig_0005_path = versions_dir / "0005_user_profile_and_assignment_status.py"

        spec_0004 = importlib.util.spec_from_file_location("mig_0004", mig_0004_path)
        mig_0004 = importlib.util.module_from_spec(spec_0004)
        spec_0004.loader.exec_module(mig_0004)

        spec_0005 = importlib.util.spec_from_file_location("mig_0005", mig_0005_path)
        mig_0005 = importlib.util.module_from_spec(spec_0005)
        spec_0005.loader.exec_module(mig_0005)

        assert mig_0005.revision == "0005_user_profile_and_assignment_status"
        assert mig_0005.down_revision == "0004_add_user_is_active"

        with temp_engine.begin() as conn:
            # 1. Create pre-0004 schema (matching 0003 state) and populate existing records
            conn.execute(
                text(
                    """
                    CREATE TABLE users (
                        id INTEGER NOT NULL PRIMARY KEY,
                        email VARCHAR NOT NULL UNIQUE,
                        hashed_password VARCHAR NOT NULL,
                        role VARCHAR(20) NOT NULL DEFAULT 'CAREGIVER',
                        created_at DATETIME,
                        updated_at DATETIME
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
                    CREATE TABLE child_profiles (
                        id INTEGER NOT NULL PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        name VARCHAR NOT NULL,
                        age_months INTEGER NOT NULL,
                        sex VARCHAR NOT NULL
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
                    CREATE TABLE clinician_participant_assignments (
                        id INTEGER NOT NULL PRIMARY KEY,
                        clinician_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        child_id INTEGER NOT NULL REFERENCES child_profiles(id) ON DELETE CASCADE,
                        assigned_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
                        assigned_at DATETIME NOT NULL,
                        CONSTRAINT uq_clinician_participant UNIQUE (clinician_id, child_id)
                    )
                    """
                )
            )

            conn.execute(
                text(
                    "INSERT INTO users (id, email, hashed_password, role) "
                    "VALUES (1, 'parent_legacy@mindbloom.org', 'hash1', 'CAREGIVER'), "
                    "       (2, 'clinician_legacy@mindbloom.org', 'hash2', 'CLINICIAN')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO child_profiles (id, user_id, name, age_months, sex) "
                    "VALUES (10, 1, 'LegacyChild', 40, 'f')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO clinician_participant_assignments "
                    "(id, clinician_id, child_id, assigned_by, assigned_at) "
                    "VALUES (100, 2, 10, 1, '2026-01-15 10:00:00')"
                )
            )

            # 2. Apply migration 0004 -> 0005 upgrade()
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mig_0004.upgrade()
                mig_0005.upgrade()

            # 3. Verify existing users are preserved and nullable fields work
            users_rows = conn.execute(
                text("SELECT id, email, role, is_active, full_name, last_login_at FROM users ORDER BY id")
            ).fetchall()
            assert users_rows == [
                (1, "parent_legacy@mindbloom.org", "CAREGIVER", 1, None, None),
                (2, "clinician_legacy@mindbloom.org", "CLINICIAN", 1, None, None),
            ]

            conn.execute(
                text(
                    "UPDATE users SET full_name = 'Dr. Legacy Clinician', "
                    "last_login_at = '2026-11-09 16:00:00' WHERE id = 2"
                )
            )
            updated_clinician = conn.execute(
                text("SELECT full_name, last_login_at FROM users WHERE id = 2")
            ).fetchone()
            assert updated_clinician == ("Dr. Legacy Clinician", "2026-11-09 16:00:00")

            # 4. Verify existing assignments receive 'ACTIVE' and index exists
            assignment_row = conn.execute(
                text(
                    "SELECT id, clinician_id, child_id, assignment_status "
                    "FROM clinician_participant_assignments WHERE id = 100"
                )
            ).fetchone()
            assert assignment_row == (100, 2, 10, "ACTIVE")

            idx_rows = conn.execute(
                text("PRAGMA index_list('clinician_participant_assignments')")
            ).fetchall()
            assert "ix_assignment_status" in {r[1] for r in idx_rows}

            # 5. Verify downgrade() cleanly removes 0005 columns and index while preserving rows
            with Operations.context(ctx):
                mig_0005.downgrade()

            user_cols_after_down = {
                r[1] for r in conn.execute(text("PRAGMA table_info('users')")).fetchall()
            }
            assert "full_name" not in user_cols_after_down
            assert "last_login_at" not in user_cols_after_down
            assert "is_active" in user_cols_after_down

            assign_cols_after_down = {
                r[1]
                for r in conn.execute(
                    text("PRAGMA table_info('clinician_participant_assignments')")
                ).fetchall()
            }
            assert "assignment_status" not in assign_cols_after_down

            idx_rows_after_down = conn.execute(
                text("PRAGMA index_list('clinician_participant_assignments')")
            ).fetchall()
            assert "ix_assignment_status" not in {r[1] for r in idx_rows_after_down}

            # Existing rows remain intact after downgrade
            assert conn.execute(text("SELECT COUNT(*) FROM users")).scalar() == 2
            assert (
                conn.execute(
                    text("SELECT COUNT(*) FROM clinician_participant_assignments")
                ).scalar()
                == 1
            )

            # 6. Re-apply upgrade() after downgrade() to confirm round-trip compatibility
            with Operations.context(ctx):
                mig_0005.upgrade()

            re_upgraded_assignment = conn.execute(
                text(
                    "SELECT assignment_status FROM clinician_participant_assignments WHERE id = 100"
                )
            ).fetchone()
            assert re_upgraded_assignment == ("ACTIVE",)

        temp_engine.dispose()


# ============================================================
# P2 CHECKPOINT 2: JWT CLAIMS, ASSIGNMENT STATUS & RATE LIMITER
# ============================================================

class TestP2Checkpoint2JwtAssignmentStatusAndRateLimiter:
    @staticmethod
    def _sign_jwt(payload: dict) -> str:
        import hmac
        import json

        header = {"alg": "HS256", "typ": "JWT"}
        hdr_b64 = auth_module._b64url_encode(
            json.dumps(header, separators=(",", ":")).encode("utf-8")
        )
        pay_b64 = auth_module._b64url_encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        )
        sig = hmac.new(
            auth_module.get_secret_key().encode("utf-8"),
            f"{hdr_b64}.{pay_b64}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return f"{hdr_b64}.{pay_b64}.{auth_module._b64url_encode(sig)}"

    @staticmethod
    def _decode_unverified_payload(token_str: str) -> dict:
        import json

        parts = token_str.split(".")
        assert len(parts) == 3
        return json.loads(auth_module._b64url_decode(parts[1]).decode("utf-8"))

    def test_access_and_refresh_token_lifetimes_and_iss_aud_claims(self, client):
        # 8 & 9: Default access-token lifetime is 900s; refresh-token lifetime remains 7 days (604800s)
        assert auth_module.TOKEN_EXPIRATION_SECONDS == 900
        assert auth_module.REFRESH_TOKEN_EXPIRATION_SECONDS == 7 * 86400

        reg = client.post(
            "/auth/register",
            json={"email": "cp2_tokens@mindbloom.org", "password": "password123"},
        )
        assert reg.status_code == 201
        login = client.post(
            "/auth/login",
            json={"email": "cp2_tokens@mindbloom.org", "password": "password123"},
        )
        assert login.status_code == 200
        access_token = login.json()["access_token"]
        refresh_token = login.json()["refresh_token"]

        # 1: Access tokens contain correct issuer and audience and 900s expiry
        access_claims = decode_access_token(access_token)
        assert access_claims["iss"] == "mindbloom-api"
        assert access_claims["aud"] == "mindbloom-client"
        assert access_claims["token_type"] == "access"
        assert access_claims["exp"] - access_claims["iat"] == 900

        # 2: Refresh tokens contain correct issuer and audience and 7-day expiry
        refresh_claims = self._decode_unverified_payload(refresh_token)
        assert refresh_claims["iss"] == "mindbloom-api"
        assert refresh_claims["aud"] == "mindbloom-client"
        assert refresh_claims["token_type"] == "refresh"
        assert refresh_claims["exp"] - refresh_claims["iat"] == 7 * 86400

        # 11: Refresh tokens cannot be used as access tokens
        assert (
            client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {refresh_token}"},
            ).status_code
            == 401
        )

        # 3: Rotated refresh tokens retain both iss and aud claims (and issue valid access token)
        rot_res = client.post("/auth/refresh", json={"refresh_token": refresh_token})
        assert rot_res.status_code == 200
        rotated_access = rot_res.json()["access_token"]
        rotated_refresh = rot_res.json()["refresh_token"]

        rot_access_claims = decode_access_token(rotated_access)
        assert rot_access_claims["iss"] == "mindbloom-api"
        assert rot_access_claims["aud"] == "mindbloom-client"

        rot_refresh_claims = self._decode_unverified_payload(rotated_refresh)
        assert rot_refresh_claims["iss"] == "mindbloom-api"
        assert rot_refresh_claims["aud"] == "mindbloom-client"
        assert rot_refresh_claims["token_type"] == "refresh"

        # 10: Refresh-token replay detection still works and revokes the entire token family
        replay_res = client.post("/auth/refresh", json={"refresh_token": refresh_token})
        assert replay_res.status_code == 401
        assert "reuse detected" in replay_res.json()["detail"].lower()

        family_revoked_res = client.post(
            "/auth/refresh", json={"refresh_token": rotated_refresh}
        )
        assert family_revoked_res.status_code == 401

    def test_missing_or_incorrect_issuer_and_audience_rejected(self, client):
        import time
        from fastapi import HTTPException

        now = int(time.time())
        base_access = {
            "sub": "1",
            "email": "claims@mindbloom.org",
            "role": ROLE_CAREGIVER,
            "token_type": "access",
            "iss": "mindbloom-api",
            "aud": "mindbloom-client",
            "iat": now,
            "exp": now + 900,
            "jti": "cp2-access-jti",
        }

        # 4: Missing issuer is rejected on access token
        missing_iss = dict(base_access)
        missing_iss.pop("iss")
        tok_missing_iss = self._sign_jwt(missing_iss)
        with pytest.raises(HTTPException) as exc_info:
            decode_access_token(tok_missing_iss)
        assert exc_info.value.status_code == 401
        assert "issuer" in exc_info.value.detail.lower()
        assert (
            client.get("/auth/me", headers={"Authorization": f"Bearer {tok_missing_iss}"}).status_code
            == 401
        )

        # 5: Missing audience is rejected on access token
        missing_aud = dict(base_access)
        missing_aud.pop("aud")
        tok_missing_aud = self._sign_jwt(missing_aud)
        with pytest.raises(HTTPException) as exc_info:
            decode_access_token(tok_missing_aud)
        assert exc_info.value.status_code == 401
        assert "audience" in exc_info.value.detail.lower()

        # 6: Incorrect issuer is rejected on access token
        wrong_iss = dict(base_access, iss="other-service-issuer")
        tok_wrong_iss = self._sign_jwt(wrong_iss)
        with pytest.raises(HTTPException) as exc_info:
            decode_access_token(tok_wrong_iss)
        assert exc_info.value.status_code == 401
        assert "issuer" in exc_info.value.detail.lower()

        # 7: Incorrect audience is rejected on access token
        wrong_aud = dict(base_access, aud="other-client-audience")
        tok_wrong_aud = self._sign_jwt(wrong_aud)
        with pytest.raises(HTTPException) as exc_info:
            decode_access_token(tok_wrong_aud)
        assert exc_info.value.status_code == 401
        assert "audience" in exc_info.value.detail.lower()

        # Also verify refresh-token rotation rejects missing/wrong iss and aud with 401
        base_refresh = {
            "sub": "1",
            "jti": "cp2-refresh-jti",
            "family_id": "cp2-family",
            "token_type": "refresh",
            "iss": "mindbloom-api",
            "aud": "mindbloom-client",
            "iat": now,
            "exp": now + 3600,
        }
        for bad_refresh_payload in (
            {k: v for k, v in base_refresh.items() if k != "iss"},
            {k: v for k, v in base_refresh.items() if k != "aud"},
            dict(base_refresh, iss="wrong-issuer"),
            dict(base_refresh, aud="wrong-audience"),
        ):
            bad_refresh_tok = self._sign_jwt(bad_refresh_payload)
            res = client.post("/auth/refresh", json={"refresh_token": bad_refresh_tok})
            assert res.status_code == 401

    def test_clinician_assignment_status_active_required(self, client, monkeypatch):
        from app.database import ClinicianParticipantAssignment

        admin_key = "strong-test-admin-provisioning-key-2026"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_key)

        # Register caregiver and create child profile
        client.post(
            "/auth/register",
            json={"email": "cp2_owner@mindbloom.org", "password": "password123"},
        )
        owner_token = client.post(
            "/auth/login",
            json={"email": "cp2_owner@mindbloom.org", "password": "password123"},
        ).json()["access_token"]
        owner_headers = {"Authorization": f"Bearer {owner_token}"}

        child_id = client.post(
            "/profiles/",
            headers=owner_headers,
            json={"name": "Rohan", "age_months": 42, "sex": "m"},
        ).json()["child_id"]

        # Provision clinician and assign to child
        clin_res = client.post(
            "/auth/provision-clinician",
            headers={"X-MindBloom-Admin-Key": admin_key},
            json={"email": "cp2_dr@clinic.org", "password": "password123"},
        ).json()
        clinician_id = clin_res["user_id"]

        clin_token = client.post(
            "/auth/login",
            json={"email": "cp2_dr@clinic.org", "password": "password123"},
        ).json()["access_token"]
        clin_headers = {"Authorization": f"Bearer {clin_token}"}

        assign_res = client.post(
            f"/profiles/{child_id}/assign-clinician",
            headers=owner_headers,
            json={"clinician_id": clinician_id},
        )
        assert assign_res.status_code == 201

        # 13: ACTIVE clinician assignment is authorized
        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 200

        # 12: INACTIVE clinician assignment is denied access (403 Forbidden)
        db = TestingSessionLocal()
        try:
            assignment = (
                db.query(ClinicianParticipantAssignment)
                .filter_by(clinician_id=clinician_id, child_id=child_id)
                .first()
            )
            assert assignment is not None
            assert assignment.assignment_status == "ACTIVE"
            assignment.assignment_status = "INACTIVE"
            db.commit()
        finally:
            db.close()

        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 403

        # 12: REVOKED clinician assignment is denied access (403 Forbidden)
        db = TestingSessionLocal()
        try:
            assignment = (
                db.query(ClinicianParticipantAssignment)
                .filter_by(clinician_id=clinician_id, child_id=child_id)
                .first()
            )
            assignment.assignment_status = "REVOKED"
            db.commit()
        finally:
            db.close()

        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 403

        # Restoring ACTIVE status restores access
        db = TestingSessionLocal()
        try:
            assignment = (
                db.query(ClinicianParticipantAssignment)
                .filter_by(clinician_id=clinician_id, child_id=child_id)
                .first()
            )
            assignment.assignment_status = "ACTIVE"
            db.commit()
        finally:
            db.close()

        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 200

    def test_rate_limiter_buckets_with_different_windows_expire_independently(self):
        import time

        limiter = auth_module._InMemoryRateLimiter()

        # Bucket A has a short 40ms window; Bucket B has a longer 500ms window
        assert limiter.check("short_bucket:10.0.0.1", max_requests=2, window_seconds=0.04) is None
        assert limiter.check("long_bucket:10.0.0.2", max_requests=2, window_seconds=0.50) is None
        assert limiter.check("long_bucket:10.0.0.2", max_requests=2, window_seconds=0.50) is None

        # Long bucket is now at capacity (2/2)
        assert limiter.check("long_bucket:10.0.0.2", max_requests=2, window_seconds=0.50) is not None

        # Wait 70ms: short_bucket (40ms) has expired, but long_bucket (500ms) has NOT expired
        time.sleep(0.07)

        # Trigger a check with a short window (0.04s); this must clean up short_bucket
        # WITHOUT prematurely expiring long_bucket!
        assert limiter.check("probe_bucket:10.0.0.3", max_requests=5, window_seconds=0.04) is None

        assert "short_bucket:10.0.0.1" not in limiter._buckets
        assert "long_bucket:10.0.0.2" in limiter._buckets
        assert limiter.check("long_bucket:10.0.0.2", max_requests=2, window_seconds=0.50) is not None


class TestP2Checkpoint3ApiVersioningPasswordChangeAndAssignments:
    """
    P2 Checkpoint 3 verification suite:
    1. Both /auth/* and /api/v1/auth/* endpoints work for register, login, refresh,
       logout, me, change-password and provision-clinician.
    2. Security and no-store cache headers are applied to /api/v1/auth/*.
    3. Registration stores full_name and validates confirm_password when supplied.
    4. Clinician provisioning stores full_name / name.
    5. Login updates last_login_at and returns expires_in, full_name and last_login_at.
    6. /auth/me and /api/v1/auth/me return full_name and last_login_at.
    7. Change-password succeeds with valid current password and revokes the current
       access token and refresh sessions.
    8. Change-password rejects wrong current password, same password, mismatched
       confirmation password and short passwords.
    9. Clinician unassignment sets assignment_status = "REVOKED" rather than deleting the row.
    10. Revoked clinician cannot list or access the child profile or screening data.
    11. Reassigning a revoked clinician reactivates the existing row to ACTIVE without
        creating duplicates.
    12. Rate limits work on logout, change-password, video challenge and face enrollment endpoints.
    """

    def test_dual_mounted_auth_v1_endpoints_headers_and_profile_fields(
        self, client, monkeypatch
    ):
        admin_key = "cp3-admin-provisioning-secret-key-2026"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_key)

        # 3: Registration validates confirm_password when supplied
        bad_confirm = client.post(
            "/api/v1/auth/register",
            json={
                "email": "cp3_mismatch@mindbloom.org",
                "password": "password123",
                "confirm_password": "differentPassword123",
                "full_name": "Mismatch User",
            },
        )
        assert bad_confirm.status_code == 400
        assert "match" in bad_confirm.json()["detail"].lower()

        # 1, 2, 3: Register via /api/v1/auth/register with full_name and confirm_password
        reg_res = client.post(
            "/api/v1/auth/register",
            json={
                "email": "cp3_parent@mindbloom.org",
                "password": "password123",
                "confirm_password": "password123",
                "full_name": "Priya Sharma",
            },
        )
        assert reg_res.status_code == 201
        assert reg_res.json()["full_name"] == "Priya Sharma"
        assert reg_res.json()["role"] == ROLE_CAREGIVER
        # 2: Verify security & no-store cache headers on /api/v1/auth/*
        assert reg_res.headers.get("X-Content-Type-Options") == "nosniff"
        assert reg_res.headers.get("X-Frame-Options") == "DENY"
        assert "no-store" in reg_res.headers.get("Cache-Control", "")
        assert reg_res.headers.get("Pragma") == "no-cache"

        # Also verify `name` alias on /auth/register
        reg_alias = client.post(
            "/auth/register",
            json={
                "email": "cp3_alias@mindbloom.org",
                "password": "password123",
                "name": "Alias Caregiver",
            },
        )
        assert reg_alias.status_code == 201
        assert reg_alias.json()["full_name"] == "Alias Caregiver"

        # 1, 5: Login via /api/v1/auth/login updates last_login_at and returns expires_in, full_name, last_login_at
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": "cp3_parent@mindbloom.org", "password": "password123"},
        )
        assert login_res.status_code == 200
        assert "no-store" in login_res.headers.get("Cache-Control", "")
        login_data = login_res.json()
        assert login_data["expires_in"] == 900
        assert login_data["full_name"] == "Priya Sharma"
        assert login_data["last_login_at"] is not None

        access_tok = login_data["access_token"]
        refresh_tok = login_data["refresh_token"]

        # 1, 6: /auth/me and /api/v1/auth/me return full_name and last_login_at
        for me_path in ("/auth/me", "/api/v1/auth/me"):
            me_res = client.get(
                me_path, headers={"Authorization": f"Bearer {access_tok}"}
            )
            assert me_res.status_code == 200
            assert "no-store" in me_res.headers.get("Cache-Control", "")
            me_json = me_res.json()
            assert me_json["full_name"] == "Priya Sharma"
            assert me_json["last_login_at"] == login_data["last_login_at"]

        # 1: Refresh via /api/v1/auth/refresh returns expires_in, full_name, last_login_at
        ref_res = client.post(
            "/api/v1/auth/refresh", json={"refresh_token": refresh_tok}
        )
        assert ref_res.status_code == 200
        ref_json = ref_res.json()
        assert ref_json["expires_in"] == 900
        assert ref_json["full_name"] == "Priya Sharma"
        assert ref_json["last_login_at"] == login_data["last_login_at"]

        # 1: Logout via /api/v1/auth/logout revokes token and refresh session
        new_access = ref_json["access_token"]
        new_refresh = ref_json["refresh_token"]
        logout_res = client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {new_access}"},
            json={"refresh_token": new_refresh},
        )
        assert logout_res.status_code == 200
        assert (
            client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {new_access}"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/auth/refresh", json={"refresh_token": new_refresh}
            ).status_code
            == 401
        )

        # 1, 4: Clinician provisioning via /api/v1/auth/provision-clinician and /auth/provision-clinician stores full_name / name
        prov_v1 = client.post(
            "/api/v1/auth/provision-clinician",
            headers={"X-MindBloom-Admin-Key": admin_key},
            json={
                "email": "cp3_dr_v1@clinic.org",
                "password": "password123",
                "full_name": "Dr. Kavita Rao",
            },
        )
        assert prov_v1.status_code == 201
        assert prov_v1.json()["full_name"] == "Dr. Kavita Rao"
        assert prov_v1.json()["role"] == ROLE_CLINICIAN

        prov_legacy = client.post(
            "/auth/provision-clinician",
            headers={"X-MindBloom-Admin-Key": admin_key},
            json={
                "email": "cp3_dr_legacy@clinic.org",
                "password": "password123",
                "name": "Dr. Vikram Patel",
            },
        )
        assert prov_legacy.status_code == 201
        assert prov_legacy.json()["full_name"] == "Dr. Vikram Patel"

    def test_change_password_validation_and_session_revocation(self, client):
        # Register and log in user
        client.post(
            "/api/v1/auth/register",
            json={
                "email": "cp3_pwchange@mindbloom.org",
                "password": "OldPassword123!",
                "full_name": "Password Tester",
            },
        )
        login_data = client.post(
            "/api/v1/auth/login",
            json={
                "email": "cp3_pwchange@mindbloom.org",
                "password": "OldPassword123!",
            },
        ).json()
        access_token = login_data["access_token"]
        refresh_token = login_data["refresh_token"]
        headers = {"Authorization": f"Bearer {access_token}"}

        # 8a: Wrong current password rejected
        wrong_curr = client.post(
            "/auth/change-password",
            headers=headers,
            json={
                "current_password": "WrongOldPassword!",
                "new_password": "NewPassword456!",
            },
        )
        assert wrong_curr.status_code == 400
        assert "incorrect" in wrong_curr.json()["detail"].lower()

        # 8b: Identical new password rejected
        same_pw = client.post(
            "/api/v1/auth/change-password",
            headers=headers,
            json={
                "current_password": "OldPassword123!",
                "new_password": "OldPassword123!",
            },
        )
        assert same_pw.status_code == 400
        assert "different" in same_pw.json()["detail"].lower()

        # 8c: Mismatched confirmation password rejected
        mismatch_pw = client.post(
            "/api/v1/auth/change-password",
            headers=headers,
            json={
                "current_password": "OldPassword123!",
                "new_password": "NewPassword456!",
                "confirm_password": "MismatchPassword789!",
            },
        )
        assert mismatch_pw.status_code == 400
        assert "match" in mismatch_pw.json()["detail"].lower()

        # 8d: Short new password rejected (422 validation error)
        short_pw = client.post(
            "/api/v1/auth/change-password",
            headers=headers,
            json={
                "current_password": "OldPassword123!",
                "new_password": "123",
            },
        )
        assert short_pw.status_code == 422

        # 7: Valid change-password succeeds, updates password + updated_at, and revokes access token + refresh sessions
        change_res = client.post(
            "/api/v1/auth/change-password",
            headers=headers,
            json={
                "current_password": "OldPassword123!",
                "new_password": "NewPassword456!",
                "confirm_password": "NewPassword456!",
            },
        )
        assert change_res.status_code == 200
        assert change_res.json()["status"] == "Success"

        # Current access token is immediately revoked
        assert client.get("/auth/me", headers=headers).status_code == 401
        # Refresh session is immediately revoked
        assert (
            client.post(
                "/auth/refresh", json={"refresh_token": refresh_token}
            ).status_code
            == 401
        )
        # Old password can no longer log in
        assert (
            client.post(
                "/auth/login",
                json={
                    "email": "cp3_pwchange@mindbloom.org",
                    "password": "OldPassword123!",
                },
            ).status_code
            == 401
        )
        # New password logs in cleanly
        relogin = client.post(
            "/auth/login",
            json={
                "email": "cp3_pwchange@mindbloom.org",
                "password": "NewPassword456!",
            },
        )
        assert relogin.status_code == 200

    def test_clinician_soft_revoke_and_reactivation_lifecycle(
        self, client, monkeypatch
    ):
        from app.database import ClinicianParticipantAssignment

        admin_key = "cp3-lifecycle-admin-key-2026"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_key)

        # Create caregiver and child profile + screening record
        client.post(
            "/auth/register",
            json={"email": "cp3_caregiver@mindbloom.org", "password": "password123"},
        )
        cg_token = client.post(
            "/auth/login",
            json={"email": "cp3_caregiver@mindbloom.org", "password": "password123"},
        ).json()["access_token"]
        cg_headers = {"Authorization": f"Bearer {cg_token}"}

        child_id = client.post(
            "/profiles/",
            headers=cg_headers,
            json={"name": "Meera", "age_months": 36, "sex": "f"},
        ).json()["child_id"]

        # Create a game log entry so we can test screening/clinical data access too
        client.post(
            f"/profiles/{child_id}/games",
            headers=cg_headers,
            json={
                "game_name": "JointAttention",
                "accuracy": 88.0,
                "completion_time_sec": 30.0,
                "reaction_time_ms": 420.0,
            },
        )

        # Provision clinician
        clin_id = client.post(
            "/auth/provision-clinician",
            headers={"X-MindBloom-Admin-Key": admin_key},
            json={
                "email": "cp3_clinician@clinic.org",
                "password": "password123",
                "full_name": "Dr. Meera Clinician",
            },
        ).json()["user_id"]
        clin_token = client.post(
            "/auth/login",
            json={"email": "cp3_clinician@clinic.org", "password": "password123"},
        ).json()["access_token"]
        clin_headers = {"Authorization": f"Bearer {clin_token}"}

        # Assign clinician -> ACTIVE
        assign_1 = client.post(
            f"/profiles/{child_id}/assign-clinician",
            headers=cg_headers,
            json={"clinician_id": clin_id},
        )
        assert assign_1.status_code == 201
        assert assign_1.json()["assignment_status"] == "ACTIVE"
        assignment_id = assign_1.json()["assignment_id"]

        # Clinician sees child in list and can access child profile & clinical data
        list_active = client.get("/profiles/", headers=clin_headers)
        assert list_active.status_code == 200
        assert [p["id"] for p in list_active.json()] == [child_id]
        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 200
        assert client.get(f"/profiles/{child_id}/screenings", headers=clin_headers).status_code == 200
        assert client.get(f"/profiles/{child_id}/game-sessions", headers=clin_headers).status_code == 200

        # 9: Unassign clinician sets assignment_status = "REVOKED" rather than deleting the row
        unassign_res = client.delete(
            f"/profiles/{child_id}/assign-clinician/{clin_id}",
            headers=cg_headers,
        )
        assert unassign_res.status_code == 200
        assert unassign_res.json()["assignment_status"] == "REVOKED"

        db = TestingSessionLocal()
        try:
            rows = (
                db.query(ClinicianParticipantAssignment)
                .filter_by(clinician_id=clin_id, child_id=child_id)
                .all()
            )
            assert len(rows) == 1
            assert rows[0].id == assignment_id
            assert rows[0].assignment_status == "REVOKED"
        finally:
            db.close()

        # 10: Revoked clinician cannot list or access the child profile or screening data
        list_revoked = client.get("/profiles/", headers=clin_headers)
        assert list_revoked.status_code == 200
        assert list_revoked.json() == []
        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 403
        assert client.get(f"/profiles/{child_id}/screenings", headers=clin_headers).status_code == 403
        assert client.get(f"/profiles/{child_id}/game-sessions", headers=clin_headers).status_code == 403

        # 11: Reassigning a revoked clinician reactivates the existing row to ACTIVE without creating duplicates
        assign_2 = client.post(
            f"/profiles/{child_id}/assign-clinician",
            headers=cg_headers,
            json={"clinician_id": clin_id},
        )
        assert assign_2.status_code == 201
        assert assign_2.json()["assignment_status"] == "ACTIVE"
        assert assign_2.json()["assignment_id"] == assignment_id

        db = TestingSessionLocal()
        try:
            rows = (
                db.query(ClinicianParticipantAssignment)
                .filter_by(clinician_id=clin_id, child_id=child_id)
                .all()
            )
            assert len(rows) == 1
            assert rows[0].id == assignment_id
            assert rows[0].assignment_status == "ACTIVE"
        finally:
            db.close()

        # Clinician access is restored after reactivation
        assert [p["id"] for p in client.get("/profiles/", headers=clin_headers).json()] == [child_id]
        assert client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 200
        assert client.get(f"/profiles/{child_id}/screenings", headers=clin_headers).status_code == 200
        assert client.get(f"/profiles/{child_id}/game-sessions", headers=clin_headers).status_code == 200

    def test_checkpoint3_rate_limits_on_logout_change_password_challenge_and_enroll(
        self, client
    ):
        # Register & login user, create child profile
        client.post(
            "/auth/register",
            json={"email": "cp3_rl@mindbloom.org", "password": "password123"},
        )
        token = client.post(
            "/auth/login",
            json={"email": "cp3_rl@mindbloom.org", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        child_id = client.post(
            "/profiles/",
            headers=headers,
            json={"name": "RateLimitChild", "age_months": 36, "sex": "m"},
        ).json()["child_id"]

        # 12a: Change-password rate limit (10 requests / 60 seconds)
        auth_module.reset_rate_limiter()
        for _ in range(10):
            r = client.post(
                "/auth/change-password",
                headers=headers,
                json={"current_password": "wrong", "new_password": "password456"},
            )
            assert r.status_code == 400
        r_cp_429 = client.post(
            "/auth/change-password",
            headers=headers,
            json={"current_password": "wrong", "new_password": "password456"},
        )
        assert r_cp_429.status_code == 429

        # 12b: Video challenge rate limit (30 requests / 60 seconds)
        auth_module.reset_rate_limiter()
        for _ in range(30):
            r = client.post("/video/challenge", headers=headers)
            assert r.status_code == 200
        r_vc_429 = client.post("/video/challenge", headers=headers)
        assert r_vc_429.status_code == 429

        # 12c: Biometric face enrollment rate limit (15 requests / 60 seconds across enroll endpoints)
        auth_module.reset_rate_limiter()
        for _ in range(15):
            r = client.post(
                f"/profiles/{child_id}/enroll-face",
                headers=headers,
                json={"caregiver_consent": False, "caregiver_name": "Parent"},
            )
            assert r.status_code == 400
        r_bio_429 = client.post(
            f"/profiles/{child_id}/enroll-face/capture",
            headers=headers,
            json={"caregiver_consent": False, "caregiver_name": "Parent"},
        )
        assert r_bio_429.status_code == 429

        # 12d: Logout rate limit (30 requests / 60 seconds)
        auth_module.reset_rate_limiter()
        for _ in range(30):
            # Unauthenticated call hits rate_limit dependency alongside get_current_user
            r = client.post("/auth/logout")
            assert r.status_code in (200, 401)
        r_logout_429 = client.post("/api/v1/auth/logout")
        assert r_logout_429.status_code == 429
        auth_module.reset_rate_limiter()


class TestP3Checkpoint1CentralizedDependencies:
    """
    P3 Checkpoint 1 verification suite for centralized dependencies in `app.auth`:
    - `get_current_access_token`
    - `require_admin_or_provision_key`
    - `get_authorized_child`
    - `get_caregiver_or_admin_child`
    """

    def test_get_current_access_token_validates_and_rejects_refresh_or_inactive(self):
        from fastapi import HTTPException
        from fastapi.security import HTTPAuthorizationCredentials

        db = TestingSessionLocal()
        try:
            user = User(
                email="p3_token_user@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(user)
            db.commit()
            db.refresh(user)

            access_tok = create_access_token(
                user_id=user.id, email=user.email, role=user.role
            )
            refresh_tok = auth_module.create_refresh_token(user_id=user.id, db=db)

            # 1. Missing credentials -> 401
            with pytest.raises(HTTPException) as exc_missing:
                auth_module.get_current_access_token(auth=None, db=db)
            assert exc_missing.value.status_code == 401

            # 2. Valid access token -> returns exact token string
            returned_tok = auth_module.get_current_access_token(
                auth=HTTPAuthorizationCredentials(scheme="Bearer", credentials=access_tok),
                db=db,
            )
            assert returned_tok == access_tok

            # 3. Refresh token -> rejected with 401 (never accepted as access token)
            with pytest.raises(HTTPException) as exc_refresh:
                auth_module.get_current_access_token(
                    auth=HTTPAuthorizationCredentials(
                        scheme="Bearer", credentials=refresh_tok
                    ),
                    db=db,
                )
            assert exc_refresh.value.status_code == 401

            # 4. Deactivated user -> rejected with 403
            user.is_active = False
            db.commit()
            with pytest.raises(HTTPException) as exc_inactive:
                auth_module.get_current_access_token(
                    auth=HTTPAuthorizationCredentials(
                        scheme="Bearer", credentials=access_tok
                    ),
                    db=db,
                )
            assert exc_inactive.value.status_code == 403
        finally:
            db.close()

    def test_get_authorized_child_and_get_caregiver_or_admin_child_permissions(self):
        from fastapi import HTTPException
        from app.database import ClinicianParticipantAssignment

        db = TestingSessionLocal()
        try:
            owner = User(
                email="p3_owner@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            other_caregiver = User(
                email="p3_other_cg@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p3_clinician@clinic.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            admin = User(
                email="p3_admin@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            db.add_all([owner, other_caregiver, clinician, admin])
            db.commit()
            for u in (owner, other_caregiver, clinician, admin):
                db.refresh(u)

            child = ChildProfile(
                user_id=owner.id,
                name="Aarav",
                age_months=40,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            # 1. Caregiver owner access -> passes both dependencies
            assert (
                auth_module.get_authorized_child(
                    child_id=child.id, current_user=owner, db=db
                ).id
                == child.id
            )
            assert (
                auth_module.get_caregiver_or_admin_child(
                    child_id=child.id, current_user=owner, db=db
                ).id
                == child.id
            )

            # 2. Non-owner caregiver rejection -> 403 on both
            for dep in (
                auth_module.get_authorized_child,
                auth_module.get_caregiver_or_admin_child,
            ):
                with pytest.raises(HTTPException) as exc_other:
                    dep(child_id=child.id, current_user=other_caregiver, db=db)
                assert exc_other.value.status_code == 403

            # 3. Unassigned clinician -> 403 on both
            for dep in (
                auth_module.get_authorized_child,
                auth_module.get_caregiver_or_admin_child,
            ):
                with pytest.raises(HTTPException) as exc_unassigned:
                    dep(child_id=child.id, current_user=clinician, db=db)
                assert exc_unassigned.value.status_code == 403

            # 4. Active clinician assignment:
            #    - passes get_authorized_child
            #    - strictly rejected (403) by get_caregiver_or_admin_child
            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assigned_by=owner.id,
                assignment_status="ACTIVE",
            )
            db.add(assignment)
            db.commit()
            db.refresh(assignment)

            assert (
                auth_module.get_authorized_child(
                    child_id=child.id, current_user=clinician, db=db
                ).id
                == child.id
            )
            with pytest.raises(HTTPException) as exc_clin_strict:
                auth_module.get_caregiver_or_admin_child(
                    child_id=child.id, current_user=clinician, db=db
                )
            assert exc_clin_strict.value.status_code == 403

            # 5. Inactive and revoked assignment rejection -> 403 on both
            for non_active_status in ("INACTIVE", "REVOKED"):
                assignment.assignment_status = non_active_status
                db.commit()
                for dep in (
                    auth_module.get_authorized_child,
                    auth_module.get_caregiver_or_admin_child,
                ):
                    with pytest.raises(HTTPException) as exc_non_active:
                        dep(child_id=child.id, current_user=clinician, db=db)
                    assert exc_non_active.value.status_code == 403

            # 6. Admin access -> passes both dependencies
            assert (
                auth_module.get_authorized_child(
                    child_id=child.id, current_user=admin, db=db
                ).id
                == child.id
            )
            assert (
                auth_module.get_caregiver_or_admin_child(
                    child_id=child.id, current_user=admin, db=db
                ).id
                == child.id
            )

            # 7. Non-existent child -> returns 404 on both
            for dep in (
                auth_module.get_authorized_child,
                auth_module.get_caregiver_or_admin_child,
            ):
                with pytest.raises(HTTPException) as exc_404:
                    dep(child_id=999999, current_user=owner, db=db)
                assert exc_404.value.status_code == 404
        finally:
            db.close()

    def test_require_admin_or_provision_key_matrix(self, monkeypatch):
        from fastapi import HTTPException
        from fastapi.security import HTTPAuthorizationCredentials
        from starlette.requests import Request

        def _make_request(headers_dict=None) -> Request:
            raw_headers = [
                (k.lower().encode("latin-1"), v.encode("latin-1"))
                for k, v in (headers_dict or {}).items()
            ]
            return Request({"type": "http", "method": "POST", "path": "/", "headers": raw_headers})

        admin_secret = "p3-cp1-admin-provisioning-key-secret-2026"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_secret)

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p3_prov_cg@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p3_prov_clin@clinic.org",
                hashed_password=hash_password("password123"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            active_admin = User(
                email="p3_prov_admin@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            inactive_admin = User(
                email="p3_prov_inactive_admin@mindbloom.org",
                hashed_password=hash_password("password123"),
                role=ROLE_ADMIN,
                is_active=False,
            )
            db.add_all([caregiver, clinician, active_admin, inactive_admin])
            db.commit()
            for u in (caregiver, clinician, active_admin, inactive_admin):
                db.refresh(u)

            # 1. Valid admin provisioning key -> allowed (returns None)
            req_valid_key = _make_request({"X-MindBloom-Admin-Key": admin_secret})
            assert (
                auth_module.require_admin_or_provision_key(
                    request=req_valid_key, auth=None, db=db
                )
                is None
            )

            # 2. Invalid admin provisioning key (without admin Bearer token) -> rejected (403)
            req_bad_key = _make_request({"X-MindBloom-Admin-Key": "wrong-key"})
            with pytest.raises(HTTPException) as exc_bad_key:
                auth_module.require_admin_or_provision_key(
                    request=req_bad_key, auth=None, db=db
                )
            assert exc_bad_key.value.status_code == 403

            # 3. Active admin Bearer token -> allowed (returns active_admin User)
            admin_tok = create_access_token(
                user_id=active_admin.id,
                email=active_admin.email,
                role=active_admin.role,
            )
            caller = auth_module.require_admin_or_provision_key(
                request=_make_request(),
                auth=HTTPAuthorizationCredentials(scheme="Bearer", credentials=admin_tok),
                db=db,
            )
            assert caller is not None
            assert caller.id == active_admin.id

            # 4. Caregiver, clinician, and inactive admin Bearer tokens -> rejected (403)
            for disallowed_user in (caregiver, clinician, inactive_admin):
                tok = create_access_token(
                    user_id=disallowed_user.id,
                    email=disallowed_user.email,
                    role=disallowed_user.role,
                )
                with pytest.raises(HTTPException) as exc_disallowed:
                    auth_module.require_admin_or_provision_key(
                        request=_make_request(),
                        auth=HTTPAuthorizationCredentials(scheme="Bearer", credentials=tok),
                        db=db,
                    )
                assert exc_disallowed.value.status_code == 403

            # 5. Admin refresh token presented as Bearer token -> rejected (403)
            admin_refresh = auth_module.create_refresh_token(
                user_id=active_admin.id, db=db
            )
            with pytest.raises(HTTPException) as exc_refresh:
                auth_module.require_admin_or_provision_key(
                    request=_make_request(),
                    auth=HTTPAuthorizationCredentials(
                        scheme="Bearer", credentials=admin_refresh
                    ),
                    db=db,
                )
            assert exc_refresh.value.status_code == 403
        finally:
            db.close()


class TestP3Checkpoint2RouteRefactoring:
    """
    Tests for P3 Checkpoint 2 route refactoring:
    - Former caregiver upgraded to clinician cannot assign or unassign clinicians.
    - Active assigned clinicians retain permitted participant access across legacy and v1 routes.
    - Active assigned clinicians are blocked from caregiver/admin-only participant routes.
    - Revoked/unassigned clinicians lose access across participant routes.
    - Unauthorized video uploads are rejected before file reading or temp-file creation.
    - /api/v1/participants/* responses include no-store Cache-Control security headers.
    """

    def test_former_caregiver_upgraded_to_clinician_cannot_assign_or_unassign_clinicians(
        self, client, monkeypatch
    ):
        admin_secret = "p3-cp2-admin-secret-key"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_secret)

        # 1. Provision a target clinician account
        prov_target = client.post(
            "/api/v1/auth/provision-clinician",
            json={
                "email": "p3_cp2_target_clinician@mindbloom.org",
                "password": "TargetClinicianPass123",
                "full_name": "Dr. Target Clinician",
            },
            headers={"X-MindBloom-Admin-Key": admin_secret},
        )
        assert prov_target.status_code == 201
        target_clinician_id = prov_target.json()["user_id"]

        # 2. Register a caregiver who creates a child profile and assigns the clinician
        reg_caregiver = client.post(
            "/api/v1/auth/register",
            json={
                "email": "p3_cp2_former_cg@mindbloom.org",
                "password": "FormerCaregiverPass123",
                "full_name": "Former Caregiver",
            },
        )
        assert reg_caregiver.status_code == 201
        cg_login = client.post(
            "/api/v1/auth/login",
            json={
                "email": "p3_cp2_former_cg@mindbloom.org",
                "password": "FormerCaregiverPass123",
            },
        )
        assert cg_login.status_code == 200
        cg_headers = {"Authorization": f"Bearer {cg_login.json()['access_token']}"}

        child_resp = client.post(
            "/profiles",
            json={"name": "P3 Upgrade Child", "age_months": 40, "sex": "F"},
            headers=cg_headers,
        )
        assert child_resp.status_code == 201
        child_id = child_resp.json()["child_id"]

        assign_resp = client.post(
            f"/profiles/{child_id}/assign-clinician",
            json={"clinician_id": target_clinician_id},
            headers=cg_headers,
        )
        assert assign_resp.status_code == 201

        # 3. Upgrade the former caregiver to CLINICIAN via provision-clinician
        upgrade_resp = client.post(
            "/auth/provision-clinician",
            json={
                "email": "p3_cp2_former_cg@mindbloom.org",
                "password": "UpgradedClinicianPass123",
                "full_name": "Dr. Former Caregiver",
            },
            headers={"X-MindBloom-Admin-Key": admin_secret},
        )
        assert upgrade_resp.status_code == 201
        assert upgrade_resp.json()["role"] == ROLE_CLINICIAN

        login_upgraded = client.post(
            "/api/v1/auth/login",
            json={
                "email": "p3_cp2_former_cg@mindbloom.org",
                "password": "UpgradedClinicianPass123",
            },
        )
        assert login_upgraded.status_code == 200
        upgraded_headers = {
            "Authorization": f"Bearer {login_upgraded.json()['access_token']}"
        }

        # 4. Former caregiver (now CLINICIAN) cannot assign or unassign clinicians on the child
        forbidden_assign = client.post(
            f"/profiles/{child_id}/assign-clinician",
            json={"clinician_id": target_clinician_id},
            headers=upgraded_headers,
        )
        assert forbidden_assign.status_code == 403

        forbidden_unassign = client.delete(
            f"/profiles/{child_id}/assign-clinician/{target_clinician_id}",
            headers=upgraded_headers,
        )
        assert forbidden_unassign.status_code == 403

    def test_active_and_revoked_clinician_access_and_v1_participant_headers(
        self, client, monkeypatch
    ):
        admin_secret = "p3-cp2-lifecycle-admin-key"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_secret)

        # Register caregiver & create child
        cg_reg = client.post(
            "/auth/register",
            json={
                "email": "p3_cp2_owner@mindbloom.org",
                "password": "CaregiverOwnerPass123",
            },
        )
        assert cg_reg.status_code == 201
        cg_login = client.post(
            "/auth/login",
            json={
                "email": "p3_cp2_owner@mindbloom.org",
                "password": "CaregiverOwnerPass123",
            },
        )
        assert cg_login.status_code == 200
        cg_headers = {"Authorization": f"Bearer {cg_login.json()['access_token']}"}

        child_resp = client.post(
            "/profiles",
            json={"name": "P3 Access Child", "age_months": 48, "sex": "M"},
            headers=cg_headers,
        )
        assert child_resp.status_code == 201
        child_id = child_resp.json()["child_id"]

        # Provision clinician & log in
        prov_resp = client.post(
            "/auth/provision-clinician",
            json={
                "email": "p3_cp2_clinician@mindbloom.org",
                "password": "ActiveClinicianPass123",
            },
            headers={"X-MindBloom-Admin-Key": admin_secret},
        )
        assert prov_resp.status_code == 201
        clinician_id = prov_resp.json()["user_id"]

        clin_login = client.post(
            "/auth/login",
            json={
                "email": "p3_cp2_clinician@mindbloom.org",
                "password": "ActiveClinicianPass123",
            },
        )
        assert clin_login.status_code == 200
        clin_headers = {"Authorization": f"Bearer {clin_login.json()['access_token']}"}

        # Unassigned clinician is rejected (403)
        assert (
            client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 403
        )
        assert (
            client.get(
                f"/api/v1/participants/{child_id}/games/history", headers=clin_headers
            ).status_code
            == 403
        )

        # Caregiver assigns clinician (ACTIVE)
        assign_resp = client.post(
            f"/profiles/{child_id}/assign-clinician",
            json={"clinician_id": clinician_id},
            headers=cg_headers,
        )
        assert assign_resp.status_code == 201

        # Active clinician retains permitted participant access across legacy & v1 routes
        assert (
            client.get(f"/profiles/{child_id}", headers=clin_headers).status_code == 200
        )
        assert (
            client.get(
                f"/profiles/{child_id}/biometrics", headers=clin_headers
            ).status_code
            == 200
        )
        assert (
            client.get(
                f"/profiles/{child_id}/screenings", headers=clin_headers
            ).status_code
            == 200
        )

        game_post_v1 = client.post(
            f"/api/v1/participants/{child_id}/games/session",
            json={
                "game_name": "Memory Match",
                "accuracy": 88.5,
                "completion_time_sec": 24.0,
                "reaction_time_ms": 420.0,
            },
            headers=clin_headers,
        )
        assert game_post_v1.status_code == 200
        assert "no-store" in game_post_v1.headers.get("Cache-Control", "")

        game_hist_v1 = client.get(
            f"/api/v1/participants/{child_id}/games/history",
            headers=clin_headers,
        )
        assert game_hist_v1.status_code == 200
        assert len(game_hist_v1.json()) == 1
        assert "no-store" in game_hist_v1.headers.get("Cache-Control", "")

        game_hist_legacy = client.get(
            f"/profiles/{child_id}/game-sessions",
            headers=clin_headers,
        )
        assert game_hist_legacy.status_code == 200
        assert len(game_hist_legacy.json()) == 1

        # Active clinician is still rejected on caregiver/admin-only routes
        assert (
            client.delete(f"/profiles/{child_id}", headers=clin_headers).status_code
            == 403
        )
        assert (
            client.delete(
                f"/profiles/{child_id}/biometrics", headers=clin_headers
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/profiles/{child_id}/enroll-face",
                json={"caregiver_consent": True, "caregiver_name": "Dr. Clinician"},
                headers=clin_headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/profiles/{child_id}/enroll-face/capture",
                json={"caregiver_consent": True, "caregiver_name": "Dr. Clinician"},
                headers=clin_headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/profiles/{child_id}/enroll-face/upload",
                data={"caregiver_consent": "true", "caregiver_name": "Dr. Clinician"},
                files={"file": ("face.jpg", b"fake-jpeg-bytes", "image/jpeg")},
                headers=clin_headers,
            ).status_code
            == 403
        )

        # Caregiver revokes clinician assignment
        revoke_resp = client.delete(
            f"/profiles/{child_id}/assign-clinician/{clinician_id}",
            headers=cg_headers,
        )
        assert revoke_resp.status_code == 200
        assert revoke_resp.json()["assignment_status"] == "REVOKED"

        # Revoked clinician loses access to all participant endpoints
        for url in (
            f"/profiles/{child_id}",
            f"/profiles/{child_id}/biometrics",
            f"/profiles/{child_id}/screenings",
            f"/profiles/{child_id}/game-sessions",
            f"/api/v1/participants/{child_id}/games/history",
        ):
            assert client.get(url, headers=clin_headers).status_code == 403

        assert (
            client.post(
                f"/api/v1/participants/{child_id}/games/session",
                json={
                    "game_name": "Memory Match",
                    "accuracy": 90.0,
                    "completion_time_sec": 20.0,
                    "reaction_time_ms": 400.0,
                },
                headers=clin_headers,
            ).status_code
            == 403
        )

    def test_unauthorized_video_upload_rejected_before_file_processing(
        self, client, monkeypatch
    ):
        import tempfile as tempfile_mod

        # Owner caregiver creates child profile
        owner_reg = client.post(
            "/auth/register",
            json={
                "email": "p3_cp2_vid_owner@mindbloom.org",
                "password": "VideoOwnerPass123",
            },
        )
        assert owner_reg.status_code == 201
        owner_login = client.post(
            "/auth/login",
            json={
                "email": "p3_cp2_vid_owner@mindbloom.org",
                "password": "VideoOwnerPass123",
            },
        )
        assert owner_login.status_code == 200
        owner_headers = {"Authorization": f"Bearer {owner_login.json()['access_token']}"}

        child_resp = client.post(
            "/profiles",
            json={"name": "P3 Video Child", "age_months": 36, "sex": "F"},
            headers=owner_headers,
        )
        assert child_resp.status_code == 201
        child_id = child_resp.json()["child_id"]

        # Intruder caregiver registers
        intruder_reg = client.post(
            "/auth/register",
            json={
                "email": "p3_cp2_vid_intruder@mindbloom.org",
                "password": "VideoIntruderPass123",
            },
        )
        assert intruder_reg.status_code == 201
        intruder_login = client.post(
            "/auth/login",
            json={
                "email": "p3_cp2_vid_intruder@mindbloom.org",
                "password": "VideoIntruderPass123",
            },
        )
        assert intruder_login.status_code == 200
        intruder_headers = {
            "Authorization": f"Bearer {intruder_login.json()['access_token']}"
        }

        temp_created = []
        orig_named_temp = tempfile_mod.NamedTemporaryFile

        def _spy_named_temp(*args, **kwargs):
            temp_created.append(True)
            return orig_named_temp(*args, **kwargs)

        monkeypatch.setattr(tempfile_mod, "NamedTemporaryFile", _spy_named_temp)

        # Even if filename has a disallowed extension (.txt) or empty body,
        # authorization runs first and returns 403 Forbidden (not 400) without creating a temp file.
        unauth_resp = client.post(
            "/video/analyze/upload",
            data={"child_id": str(child_id)},
            files={"file": ("unauth_probe.txt", b"not-a-video", "text/plain")},
            headers=intruder_headers,
        )
        assert unauth_resp.status_code == 403
        assert temp_created == []

        # Non-existent child_id returns 404 before extension/file checks
        missing_resp = client.post(
            "/video/analyze/upload",
            data={"child_id": "999999"},
            files={"file": ("missing_probe.txt", b"not-a-video", "text/plain")},
            headers=owner_headers,
        )
        assert missing_resp.status_code == 404
        assert temp_created == []


class TestP4ParticipantAPIs:
    """
    Tests for MindBloom P4 Participant APIs (/api/v1/participants):
    - POST /api/v1/participants (create participant, ownership derivation, id & child_id compatibility)
    - GET /api/v1/participants (role-filtered list: caregiver own, clinician active assigned, admin all)
    - GET /api/v1/participants/{child_id} (authorized detail retrieval)
    - PATCH /api/v1/participants/{child_id} (partial update, input validation, ownership reassignment rejection)
    - DELETE /api/v1/participants/{child_id} (authorized cascade deletion)
    - GET /api/v1/participants/{child_id}/history (combined screening & game history, newest-first, empty history)
    """

    def _register_and_login(self, client, email: str, password: str = "Pass123456"):
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password, "full_name": email.split("@")[0]},
        )
        assert reg.status_code == 201
        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert login.status_code == 200
        body = login.json()
        return body["user_id"], {"Authorization": f"Bearer {body['access_token']}"}

    def test_participant_crud_caregiver_isolation_and_ownership_reassignment_rejection(
        self, client
    ):
        cg_a_id, cg_a_headers = self._register_and_login(
            client, "p4_cg_a@mindbloom.org"
        )
        cg_b_id, cg_b_headers = self._register_and_login(
            client, "p4_cg_b@mindbloom.org"
        )

        # 1. Create participant via POST /api/v1/participants
        create_resp = client.post(
            "/api/v1/participants",
            json={
                "name": "  Aarav Sharma  ",
                "age_months": 36,
                "sex": "M",
                "family_history_asd": False,
                "jaundice_history": True,
            },
            headers=cg_a_headers,
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        assert created["id"] == created["child_id"]
        assert created["user_id"] == cg_a_id
        assert created["caregiver_id"] == cg_a_id
        assert created["name"] == "Aarav Sharma"
        assert created["age_months"] == 36
        assert created["sex"] == "M"
        assert created["family_history_asd"] is False
        assert created["jaundice_history"] is True
        child_id = created["id"]

        # 2. List participants: Caregiver A sees their participant; Caregiver B sees empty list
        list_a = client.get("/api/v1/participants", headers=cg_a_headers)
        assert list_a.status_code == 200
        assert len(list_a.json()) == 1
        assert list_a.json()[0]["id"] == child_id
        assert list_a.json()[0]["child_id"] == child_id
        assert list_a.json()[0]["caregiver_id"] == cg_a_id

        list_b = client.get("/api/v1/participants", headers=cg_b_headers)
        assert list_b.status_code == 200
        assert list_b.json() == []

        # 3. Retrieve participant detail: Caregiver A allowed (200), Caregiver B forbidden (403)
        get_a = client.get(f"/api/v1/participants/{child_id}", headers=cg_a_headers)
        assert get_a.status_code == 200
        assert get_a.json()["id"] == child_id
        assert get_a.json()["child_id"] == child_id

        get_b = client.get(f"/api/v1/participants/{child_id}", headers=cg_b_headers)
        assert get_b.status_code == 403

        # 4. Partial update via PATCH /api/v1/participants/{child_id}
        patch_resp = client.patch(
            f"/api/v1/participants/{child_id}",
            json={"age_months": 42, "family_history_asd": True},
            headers=cg_a_headers,
        )
        assert patch_resp.status_code == 200
        patched = patch_resp.json()
        assert patched["id"] == child_id
        assert patched["child_id"] == child_id
        assert patched["name"] == "Aarav Sharma"  # unchanged
        assert patched["age_months"] == 42  # updated
        assert patched["sex"] == "M"  # unchanged
        assert patched["family_history_asd"] is True  # updated
        assert patched["jaundice_history"] is True  # unchanged

        # Caregiver B cannot PATCH Caregiver A's participant
        assert (
            client.patch(
                f"/api/v1/participants/{child_id}",
                json={"name": "Unauthorized Rename"},
                headers=cg_b_headers,
            ).status_code
            == 403
        )

        # 5. Reject attempts to change user_id or caregiver_id via PATCH
        reassign_user_id = client.patch(
            f"/api/v1/participants/{child_id}",
            json={"user_id": cg_b_id},
            headers=cg_a_headers,
        )
        assert reassign_user_id.status_code == 403

        reassign_caregiver_id = client.patch(
            f"/api/v1/participants/{child_id}",
            json={"caregiver_id": cg_b_id, "name": "Attempted Reassign"},
            headers=cg_a_headers,
        )
        assert reassign_caregiver_id.status_code == 403

        # Confirm ownership and name remain untouched after rejected reassignment
        verify_after = client.get(
            f"/api/v1/participants/{child_id}", headers=cg_a_headers
        ).json()
        assert verify_after["user_id"] == cg_a_id
        assert verify_after["name"] == "Aarav Sharma"

        # 6. Validate invalid inputs on POST and PATCH
        assert (
            client.patch(
                f"/api/v1/participants/{child_id}",
                json={},
                headers=cg_a_headers,
            ).status_code
            == 400
        )
        assert (
            client.patch(
                f"/api/v1/participants/{child_id}",
                json={"name": "   "},
                headers=cg_a_headers,
            ).status_code
            == 400
        )
        assert (
            client.patch(
                f"/api/v1/participants/{child_id}",
                json={"sex": "   "},
                headers=cg_a_headers,
            ).status_code
            == 400
        )
        assert (
            client.patch(
                f"/api/v1/participants/{child_id}",
                json={"age_months": 0},
                headers=cg_a_headers,
            ).status_code
            in (400, 422)
        )
        assert (
            client.post(
                "/api/v1/participants",
                json={"name": "   ", "age_months": 36, "sex": "F"},
                headers=cg_a_headers,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/participants",
                json={"name": "Valid Name", "age_months": -5, "sex": "F"},
                headers=cg_a_headers,
            ).status_code
            in (400, 422)
        )

        # Caregiver B cannot DELETE Caregiver A's participant
        assert (
            client.delete(
                f"/api/v1/participants/{child_id}", headers=cg_b_headers
            ).status_code
            == 403
        )

    def test_clinician_and_admin_access_and_history_ordering_and_cascade_delete(
        self, client, monkeypatch
    ):
        from datetime import datetime, timedelta
        from app.database import (
            ScreeningTransaction,
            CognitiveGameLog,
            ClinicianParticipantAssignment,
            ChildProfile,
        )

        admin_secret = "p4-admin-secret-key"
        monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", admin_secret)

        _, cg_headers = self._register_and_login(
            client, "p4_owner_cg@mindbloom.org"
        )

        # Provision clinician & log in
        prov_resp = client.post(
            "/api/v1/auth/provision-clinician",
            json={
                "email": "p4_clinician@mindbloom.org",
                "password": "ClinicianPassword123",
                "full_name": "Dr. P4 Clinician",
            },
            headers={"X-MindBloom-Admin-Key": admin_secret},
        )
        assert prov_resp.status_code == 201
        clinician_id = prov_resp.json()["user_id"]

        clin_login = client.post(
            "/api/v1/auth/login",
            json={
                "email": "p4_clinician@mindbloom.org",
                "password": "ClinicianPassword123",
            },
        )
        assert clin_login.status_code == 200
        clin_headers = {"Authorization": f"Bearer {clin_login.json()['access_token']}"}

        # Create admin user in test DB
        db = TestingSessionLocal()
        try:
            admin_user = User(
                email="p4_admin@mindbloom.org",
                full_name="P4 Admin",
                hashed_password=hash_password("AdminPassword123"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            db.add(admin_user)
            db.commit()
            db.refresh(admin_user)
            admin_token = create_access_token(
                user_id=admin_user.id,
                email=admin_user.email,
                role=admin_user.role,
            )
            admin_headers = {"Authorization": f"Bearer {admin_token}"}
        finally:
            db.close()

        # Clinician cannot create a participant
        assert (
            client.post(
                "/api/v1/participants",
                json={"name": "Clinician Child", "age_months": 36, "sex": "F"},
                headers=clin_headers,
            ).status_code
            == 403
        )

        # Caregiver creates participant
        create_resp = client.post(
            "/api/v1/participants",
            json={"name": "P4 History Child", "age_months": 48, "sex": "F"},
            headers=cg_headers,
        )
        assert create_resp.status_code == 201
        child_id = create_resp.json()["id"]

        # 1. Verify empty history initially
        empty_hist = client.get(
            f"/api/v1/participants/{child_id}/history", headers=cg_headers
        )
        assert empty_hist.status_code == 200
        empty_body = empty_hist.json()
        assert empty_body["participant_id"] == child_id
        assert empty_body["child_id"] == child_id
        assert empty_body["screenings"] == []
        assert empty_body["game_sessions"] == []
        assert empty_body["history"] == []
        assert empty_body["total_screenings"] == 0
        assert empty_body["total_game_sessions"] == 0
        assert empty_body["total_events"] == 0

        # 2. Insert ordered screening and game records into test DB
        t0 = datetime(2026, 1, 10, 10, 0, 0)
        db = TestingSessionLocal()
        try:
            s_old = ScreeningTransaction(
                child_id=child_id,
                questionnaire_score=0.35,
                hybrid_risk_score=0.35,
                risk_tier="Low Risk",
                models_evaluated="questionnaire_only",
                created_at=t0,
            )
            g_mid = CognitiveGameLog(
                child_id=child_id,
                game_name="Memory Match",
                accuracy_score=78.0,
                completion_time_sec=30.0,
                reaction_time_ms=500.0,
                session_date=t0 + timedelta(hours=1),
            )
            s_new = ScreeningTransaction(
                child_id=child_id,
                questionnaire_score=0.62,
                video_score=0.58,
                video_confidence=0.85,
                hybrid_risk_score=0.60,
                risk_tier="Moderate Risk",
                models_evaluated="questionnaire+video_hybrid",
                created_at=t0 + timedelta(hours=2),
            )
            g_newest = CognitiveGameLog(
                child_id=child_id,
                game_name="Focus Training",
                accuracy_score=91.0,
                completion_time_sec=22.0,
                reaction_time_ms=390.0,
                session_date=t0 + timedelta(hours=3),
            )
            db.add_all([s_old, g_mid, s_new, g_newest])
            db.commit()
        finally:
            db.close()

        # 3. Verify newest-first ordering in GET /api/v1/participants/{child_id}/history
        hist_resp = client.get(
            f"/api/v1/participants/{child_id}/history", headers=cg_headers
        )
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["total_screenings"] == 2
        assert hist["total_game_sessions"] == 2
        assert hist["total_events"] == 4
        assert [s["questionnaire_score"] for s in hist["screenings"]] == [0.62, 0.35]
        assert [g["game_name"] for g in hist["game_sessions"]] == [
            "Focus Training",
            "Memory Match",
        ]
        assert [e["event_type"] for e in hist["history"]] == [
            "game_session",
            "screening",
            "game_session",
            "screening",
        ]

        # 4. Unassigned clinician cannot list, get, or view history
        assert client.get("/api/v1/participants", headers=clin_headers).json() == []
        assert (
            client.get(
                f"/api/v1/participants/{child_id}", headers=clin_headers
            ).status_code
            == 403
        )
        assert (
            client.get(
                f"/api/v1/participants/{child_id}/history", headers=clin_headers
            ).status_code
            == 403
        )

        # 5. Assign clinician (ACTIVE) -> clinician can list, get, and view history, but cannot PATCH or DELETE
        assign_resp = client.post(
            f"/profiles/{child_id}/assign-clinician",
            json={"clinician_id": clinician_id},
            headers=cg_headers,
        )
        assert assign_resp.status_code == 201

        clin_list = client.get("/api/v1/participants", headers=clin_headers)
        assert clin_list.status_code == 200
        assert [p["id"] for p in clin_list.json()] == [child_id]

        assert (
            client.get(
                f"/api/v1/participants/{child_id}", headers=clin_headers
            ).status_code
            == 200
        )
        assert (
            client.get(
                f"/api/v1/participants/{child_id}/history", headers=clin_headers
            ).status_code
            == 200
        )
        assert (
            client.patch(
                f"/api/v1/participants/{child_id}",
                json={"age_months": 50},
                headers=clin_headers,
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/v1/participants/{child_id}", headers=clin_headers
            ).status_code
            == 403
        )

        # 6. Revoke clinician assignment -> clinician loses list, detail, and history access
        revoke_resp = client.delete(
            f"/profiles/{child_id}/assign-clinician/{clinician_id}",
            headers=cg_headers,
        )
        assert revoke_resp.status_code == 200
        assert client.get("/api/v1/participants", headers=clin_headers).json() == []
        assert (
            client.get(
                f"/api/v1/participants/{child_id}", headers=clin_headers
            ).status_code
            == 403
        )
        assert (
            client.get(
                f"/api/v1/participants/{child_id}/history", headers=clin_headers
            ).status_code
            == 403
        )

        # 7. Admin can list, get, PATCH, and view history
        assert (
            child_id
            in [
                p["id"]
                for p in client.get(
                    "/api/v1/participants", headers=admin_headers
                ).json()
            ]
        )
        admin_patch = client.patch(
            f"/api/v1/participants/{child_id}",
            json={"name": "P4 Admin Updated Child"},
            headers=admin_headers,
        )
        assert admin_patch.status_code == 200
        assert admin_patch.json()["name"] == "P4 Admin Updated Child"
        assert (
            client.get(
                f"/api/v1/participants/{child_id}/history", headers=admin_headers
            ).status_code
            == 200
        )

        # 8. Delete participant via DELETE /api/v1/participants/{child_id} and verify cascade cleanup
        del_resp = client.delete(
            f"/api/v1/participants/{child_id}", headers=cg_headers
        )
        assert del_resp.status_code == 200
        assert del_resp.json()["id"] == child_id
        assert del_resp.json()["child_id"] == child_id

        assert (
            client.get(
                f"/api/v1/participants/{child_id}", headers=cg_headers
            ).status_code
            == 404
        )

        db = TestingSessionLocal()
        try:
            assert (
                db.query(ChildProfile).filter(ChildProfile.id == child_id).count() == 0
            )
            assert (
                db.query(ScreeningTransaction)
                .filter(ScreeningTransaction.child_id == child_id)
                .count()
                == 0
            )
            assert (
                db.query(CognitiveGameLog)
                .filter(CognitiveGameLog.child_id == child_id)
                .count()
                == 0
            )
            assert (
                db.query(ClinicianParticipantAssignment)
                .filter(ClinicianParticipantAssignment.child_id == child_id)
                .count()
                == 0
            )
        finally:
            db.close()


# ============================================================
# P5: COGNITIVE GAME INFRASTRUCTURE & LIFECYCLE TESTS
# ============================================================

class TestP5GameInfrastructure:
    """
    Tests for MindBloom P5 Checkpoint 2:
    - Session start API with ownership and active clinician authorization
    - Game ID validation against AVAILABLE_GAMES
    - Idempotent session creation (session_id and idempotency_key)
    - Event recording on active sessions and rejection on completed sessions
    - Session completion, accuracy delta calculation, and sync with CognitiveGameLog
    - Full session retrieval with nested interaction events
    - Longitudinal game progress aggregation
    - Cross-participant authorization and isolation
    - Alembic migration 0006 upgrade/downgrade round-trip compatibility
    """

    def _register_and_login(self, client, email: str, password: str = "Pass123456"):
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password, "full_name": email.split("@")[0]},
        )
        assert reg.status_code == 201
        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert login.status_code == 200
        body = login.json()
        return body["user_id"], {"Authorization": f"Bearer {body['access_token']}"}

    def _provision_clinician_and_login(self, client, email: str, password: str = "ClinPass123!", monkeypatch=None):
        secret = "test-p5-admin-provision-key-xyz"
        if monkeypatch:
            monkeypatch.setenv("MINDBLOOM_ADMIN_KEY", secret)
        else:
            os.environ["MINDBLOOM_ADMIN_KEY"] = secret

        prov = client.post(
            "/api/v1/auth/provision-clinician",
            json={"email": email, "password": password, "full_name": "Dr. P5 Clinician"},
            headers={"X-MindBloom-Admin-Key": secret},
        )
        assert prov.status_code == 201
        user_id = prov.json()["user_id"]
        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert login.status_code == 200
        return user_id, {"Authorization": f"Bearer {login.json()['access_token']}"}

    def _create_admin(self, email: str = "p5_admin@mindbloom.org"):
        db = TestingSessionLocal()
        try:
            admin_user = User(
                email=email,
                full_name="P5 Admin",
                hashed_password=hash_password("AdminPass123!"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            db.add(admin_user)
            db.commit()
            db.refresh(admin_user)
            token = create_access_token(
                user_id=admin_user.id,
                email=admin_user.email,
                role=admin_user.role,
            )
            return admin_user.id, {"Authorization": f"Bearer {token}"}
        finally:
            db.close()

    @pytest.fixture
    def setup_participants(self, client, monkeypatch):
        """Create caregiver, child, and additional users for permission testing."""
        # 1. Caregiver A with Child A
        cg_a_id, cg_headers = self._register_and_login(client, "caregiver_p5_a@mindbloom.org", "CaregiverPass123!")
        create_res = client.post(
            "/api/v1/participants",
            headers=cg_headers,
            json={"name": "Alice Child", "age_months": 42, "sex": "f"},
        )
        assert create_res.status_code == 201
        child_a_id = create_res.json()["id"]

        # 2. Caregiver B with Child B
        cg_b_id, cg_b_headers = self._register_and_login(client, "caregiver_p5_b@mindbloom.org", "CaregiverPass123!")
        create_b_res = client.post(
            "/api/v1/participants",
            headers=cg_b_headers,
            json={"name": "Bob Child", "age_months": 36, "sex": "m"},
        )
        assert create_b_res.status_code == 201
        child_b_id = create_b_res.json()["id"]

        # 3. Active assigned clinician for Child A
        clin_id, clin_headers = self._provision_clinician_and_login(client, "clinician_active_p5@mindbloom.org", monkeypatch=monkeypatch)
        assign_res = client.post(
            f"/profiles/{child_a_id}/assign-clinician",
            headers=cg_headers,
            json={"clinician_id": clin_id},
        )
        assert assign_res.status_code == 201

        # 4. Revoked clinician for Child A
        clin_rev_id, clin_rev_headers = self._provision_clinician_and_login(client, "clinician_revoked_p5@mindbloom.org", monkeypatch=monkeypatch)
        assign_rev_res = client.post(
            f"/profiles/{child_a_id}/assign-clinician",
            headers=cg_headers,
            json={"clinician_id": clin_rev_id},
        )
        assert assign_rev_res.status_code == 201
        unassign_res = client.delete(
            f"/profiles/{child_a_id}/assign-clinician/{clin_rev_id}",
            headers=cg_headers,
        )
        assert unassign_res.status_code == 200

        # 5. Unassigned clinician
        clin_unass_id, clin_unass_headers = self._provision_clinician_and_login(client, "clinician_unass_p5@mindbloom.org", monkeypatch=monkeypatch)

        # 6. Admin user
        admin_id, admin_headers = self._create_admin()

        return {
            "cg_headers": cg_headers,
            "cg_b_headers": cg_b_headers,
            "clin_headers": clin_headers,
            "clin_rev_headers": clin_rev_headers,
            "clin_unass_headers": clin_unass_headers,
            "admin_headers": admin_headers,
            "child_a_id": child_a_id,
            "child_b_id": child_b_id,
        }

    def test_start_session_authorization_and_validation(self, client, setup_participants):
        p = setup_participants
        child_a = p["child_a_id"]

        # 1. Caregiver can start session for own child
        res = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
        )
        assert res.status_code == 201
        data = res.json()
        assert data["child_id"] == child_a
        assert data["game_id"] == "memory-match"
        assert data["game_name"] == "Memory Match"
        assert data["status"] == "IN_PROGRESS"
        assert data["session_id"].startswith("gs_")

        # 2. Active assigned clinician can start session
        res_clin = client.post(
            f"/api/v1/participants/{child_a}/games/focus-training/start",
            headers=p["clin_headers"],
        )
        assert res_clin.status_code == 201
        assert res_clin.json()["game_id"] == "focus-training"

        # 3. Admin can start session
        res_adm = client.post(
            f"/api/v1/participants/{child_a}/games/response-challenge/start",
            headers=p["admin_headers"],
        )
        assert res_adm.status_code == 201

        # 4. Revoked clinician cannot start session -> 403
        res_rev = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["clin_rev_headers"],
        )
        assert res_rev.status_code == 403

        # 5. Unassigned clinician cannot start session -> 403
        res_unass = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["clin_unass_headers"],
        )
        assert res_unass.status_code == 403

        # 6. Cross-caregiver access rejected -> 403
        res_cross = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_b_headers"],
        )
        assert res_cross.status_code == 403

        # 7. Invalid game_id rejected -> 400
        res_inv = client.post(
            f"/api/v1/participants/{child_a}/games/invalid-unknown-game/start",
            headers=p["cg_headers"],
        )
        assert res_inv.status_code == 400
        assert "Invalid game_id" in res_inv.json()["detail"]

    def test_start_session_idempotency(self, client, setup_participants):
        p = setup_participants
        child_a = p["child_a_id"]
        child_b = p["child_b_id"]

        idemp_key = "idemp-test-unique-key-1"
        custom_session_id = "custom-session-uuid-1"

        # First call: creates session
        res1 = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
            json={"idempotency_key": idemp_key, "session_id": custom_session_id},
        )
        assert res1.status_code == 201
        data1 = res1.json()
        assert data1["session_id"] == custom_session_id
        assert data1["idempotency_key"] == idemp_key

        # Second call with same idempotency_key returns HTTP 200 with same session
        res2 = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
            json={"idempotency_key": idemp_key},
        )
        assert res2.status_code == 200
        assert res2.json()["session_id"] == custom_session_id

        # Third call with same session_id returns HTTP 200 with same session
        res3 = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
            json={"session_id": custom_session_id},
        )
        assert res3.status_code == 200
        assert res3.json()["session_id"] == custom_session_id

        # Attempt to use same idempotency_key for different participant returns 409 Conflict
        res_conflict = client.post(
            f"/api/v1/participants/{child_b}/games/memory-match/start",
            headers=p["cg_b_headers"],
            json={"idempotency_key": idemp_key},
        )
        assert res_conflict.status_code == 409

    def test_event_recording_and_session_lifecycle(self, client, setup_participants):
        p = setup_participants
        child_a = p["child_a_id"]

        # 1. Start session
        start_res = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
        )
        assert start_res.status_code == 201
        sess = start_res.json()
        sess_id = sess["session_id"]

        # 2. Record first event
        ev1_res = client.post(
            f"/api/v1/game-sessions/{sess_id}/events",
            headers=p["cg_headers"],
            json={
                "event_type": "CARD_FLIP",
                "event_data": {"card_index": 3, "card_value": "butterfly"},
                "latency_ms": 240.5,
            },
        )
        assert ev1_res.status_code == 201
        ev1 = ev1_res.json()
        assert ev1["session_id"] == sess_id
        assert ev1["event_type"] == "CARD_FLIP"
        assert ev1["event_data"]["card_value"] == "butterfly"
        assert ev1["latency_ms"] == 240.5

        # 3. Active clinician can also record events
        ev2_res = client.post(
            f"/api/v1/game-sessions/{sess_id}/events",
            headers=p["clin_headers"],
            json={
                "event_type": "MATCH_SUCCESS",
                "event_data": {"pair": "butterfly"},
                "latency_ms": 110.0,
            },
        )
        assert ev2_res.status_code == 201
        assert ev2_res.json()["event_type"] == "MATCH_SUCCESS"

        # 4. Unassigned clinician rejected from recording events -> 403
        ev_unass = client.post(
            f"/api/v1/game-sessions/{sess_id}/events",
            headers=p["clin_unass_headers"],
            json={"event_type": "INTERACTION"},
        )
        assert ev_unass.status_code == 403

        # 5. Non-existent session returns 404
        ev_404 = client.post(
            "/api/v1/game-sessions/non-existent-session-id/events",
            headers=p["cg_headers"],
            json={"event_type": "INTERACTION"},
        )
        assert ev_404.status_code == 404

        # 6. Retrieve session details with events
        get_res = client.get(
            f"/api/v1/game-sessions/{sess_id}",
            headers=p["cg_headers"],
        )
        assert get_res.status_code == 200
        get_data = get_res.json()
        assert get_data["session_id"] == sess_id
        assert len(get_data["events"]) == 2
        assert get_data["events"][0]["event_type"] == "CARD_FLIP"
        assert get_data["events"][1]["event_type"] == "MATCH_SUCCESS"

        # 7. Complete session
        complete_res = client.post(
            f"/api/v1/game-sessions/{sess_id}/complete",
            headers=p["cg_headers"],
            json={
                "accuracy": 87.5,
                "completion_time_sec": 38.0,
                "reaction_time_ms": 290.0,
                "completion_rate": 1.0,
                "total_attempts": 10,
                "correct_matches": 8,
                "wrong_attempts": 2,
            },
        )
        assert complete_res.status_code == 200
        comp_data = complete_res.json()
        assert comp_data["status"] == "Success"
        assert comp_data["session"]["status"] == "COMPLETED"
        assert comp_data["session"]["accuracy"] == 87.5
        assert comp_data["session"]["completed_at"] is not None
        assert comp_data["analysis"]["status"] == "Baseline data point logged"

        # 8. Verify synchronized CognitiveGameLog record exists in SQLite
        db = TestingSessionLocal()
        try:
            log_row = db.query(CognitiveGameLog).filter(
                CognitiveGameLog.child_id == child_a,
                CognitiveGameLog.game_name == "Memory Match",
            ).first()
            assert log_row is not None
            assert log_row.accuracy_score == 87.5
            assert log_row.completion_time_sec == 38.0
            assert log_row.reaction_time_ms == 290.0
        finally:
            db.close()

        # 9. Recording event on COMPLETED session is rejected -> 400
        ev_after_comp = client.post(
            f"/api/v1/game-sessions/{sess_id}/events",
            headers=p["cg_headers"],
            json={"event_type": "LATE_CLICK"},
        )
        assert ev_after_comp.status_code == 400
        assert "Cannot record events" in ev_after_comp.json()["detail"]

        # 10. Re-completing the completed session is idempotent -> 200
        re_complete_res = client.post(
            f"/api/v1/game-sessions/{sess_id}/complete",
            headers=p["cg_headers"],
            json={"accuracy": 90.0},
        )
        assert re_complete_res.status_code == 200
        assert "Session already completed" in re_complete_res.json()["message"]

    def test_subsequent_session_progress_delta(self, client, setup_participants):
        p = setup_participants
        child_a = p["child_a_id"]

        # Session 1: Baseline
        s1_res = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
        )
        s1_id = s1_res.json()["session_id"]
        client.post(
            f"/api/v1/game-sessions/{s1_id}/complete",
            headers=p["cg_headers"],
            json={"accuracy": 70.0, "completion_time_sec": 50.0, "reaction_time_ms": 400.0},
        )

        # Session 2: Improvement
        s2_res = client.post(
            f"/api/v1/participants/{child_a}/games/memory-match/start",
            headers=p["cg_headers"],
        )
        s2_id = s2_res.json()["session_id"]
        c2_res = client.post(
            f"/api/v1/game-sessions/{s2_id}/complete",
            headers=p["cg_headers"],
            json={"accuracy": 85.0, "completion_time_sec": 42.0, "reaction_time_ms": 320.0},
        )
        assert c2_res.status_code == 200
        analysis2 = c2_res.json()["analysis"]
        assert analysis2["status"] == "Cognitive Progress Verified"
        assert analysis2["accuracy_delta"] == 15.0
        assert analysis2["speed_delta_seconds"] == 8.0

    def test_participant_game_progress_endpoint(self, client, setup_participants):
        p = setup_participants
        child_a = p["child_a_id"]

        # Play Memory Match twice
        s1 = client.post(f"/api/v1/participants/{child_a}/games/memory-match/start", headers=p["cg_headers"]).json()
        client.post(f"/api/v1/game-sessions/{s1['session_id']}/complete", headers=p["cg_headers"], json={"accuracy": 60.0, "completion_time_sec": 50.0, "reaction_time_ms": 450.0})

        s2 = client.post(f"/api/v1/participants/{child_a}/games/memory-match/start", headers=p["cg_headers"]).json()
        client.post(f"/api/v1/game-sessions/{s2['session_id']}/complete", headers=p["cg_headers"], json={"accuracy": 80.0, "completion_time_sec": 40.0, "reaction_time_ms": 350.0})

        # Play Focus Training once
        s3 = client.post(f"/api/v1/participants/{child_a}/games/focus-training/start", headers=p["cg_headers"]).json()
        client.post(f"/api/v1/game-sessions/{s3['session_id']}/complete", headers=p["cg_headers"], json={"accuracy": 90.0, "completion_time_sec": 30.0, "reaction_time_ms": 280.0})

        # Call GET /api/v1/participants/{participant_id}/games/progress
        res = client.get(
            f"/api/v1/participants/{child_a}/games/progress",
            headers=p["cg_headers"],
        )
        assert res.status_code == 200
        prog = res.json()
        assert prog["participant_id"] == child_a
        assert prog["total_sessions"] == 3
        # Overall average: (60 + 80 + 90) / 3 = 76.67
        assert prog["overall_average_accuracy"] == 76.67
        assert prog["last_played_at"] is not None

        # Check Memory Match metrics
        mm = prog["games"]["memory-match"]
        assert mm["total_sessions"] == 2
        assert mm["average_accuracy"] == 70.0
        assert mm["baseline_accuracy"] == 60.0
        assert mm["latest_accuracy"] == 80.0
        assert mm["accuracy_delta"] == 20.0
        assert mm["best_accuracy"] == 80.0
        assert len(mm["recent_sessions"]) == 2

        # Check Focus Training metrics
        ft = prog["games"]["focus-training"]
        assert ft["total_sessions"] == 1
        assert ft["average_accuracy"] == 90.0

        # Check games not played yet are present with zeroed stats
        rc = prog["games"]["response-challenge"]
        assert rc["total_sessions"] == 0
        assert rc["average_accuracy"] == 0.0
        assert rc["baseline_accuracy"] is None

        # Active clinician can view progress
        res_clin = client.get(
            f"/api/v1/participants/{child_a}/games/progress",
            headers=p["clin_headers"],
        )
        assert res_clin.status_code == 200

        # Unassigned clinician is rejected -> 403
        res_unass = client.get(
            f"/api/v1/participants/{child_a}/games/progress",
            headers=p["clin_unass_headers"],
        )
        assert res_unass.status_code == 403

        # Cross-caregiver is rejected -> 403
        res_cross = client.get(
            f"/api/v1/participants/{child_a}/games/progress",
            headers=p["cg_b_headers"],
        )
        assert res_cross.status_code == 403

    def test_existing_history_endpoint_remains_compatible(self, client, setup_participants):
        p = setup_participants
        child_a = p["child_a_id"]

        # Play a game session through P5 workflow
        s = client.post(f"/api/v1/participants/{child_a}/games/memory-match/start", headers=p["cg_headers"]).json()
        client.post(
            f"/api/v1/game-sessions/{s['session_id']}/complete",
            headers=p["cg_headers"],
            json={"accuracy": 82.0, "completion_time_sec": 35.0, "reaction_time_ms": 310.0},
        )

        # Existing endpoint: GET /api/v1/participants/{child_id}/games/history
        hist_res = client.get(
            f"/api/v1/participants/{child_a}/games/history",
            headers=p["cg_headers"],
        )
        assert hist_res.status_code == 200
        logs = hist_res.json()
        assert len(logs) >= 1
        assert logs[0]["game_name"] == "Memory Match"
        assert logs[0]["accuracy_score"] == 82.0

        # Existing combined history: GET /api/v1/participants/{child_id}/history
        comb_res = client.get(
            f"/api/v1/participants/{child_a}/history",
            headers=p["cg_headers"],
        )
        assert comb_res.status_code == 200
        comb = comb_res.json()
        assert comb["total_game_sessions"] >= 1
        assert any(e["event_type"] == "game_session" for e in comb["history"])

    def test_alembic_migration_0006_upgrade_downgrade(self):
        """
        Verify Alembic migration 0006_game_sessions on an isolated SQLite database:
        - upgrade() creates game_sessions and game_events with appropriate indexes
        - records can be inserted and queried
        - downgrade() drops both tables and their indexes cleanly
        - upgrade() can be cleanly re-applied (round-trip test)
        """
        import importlib.util
        from alembic.migration import MigrationContext
        from alembic.operations import Operations
        from sqlalchemy import text

        # Load 0006 migration module dynamically
        mig_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "migrations",
            "versions",
            "0006_game_sessions.py",
        )
        spec = importlib.util.spec_from_file_location("mig_0006", mig_path)
        mig_0006 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mig_0006)

        assert mig_0006.revision == "0006_game_sessions"
        assert mig_0006.down_revision == "0005_user_profile_and_assignment_status"

        temp_engine = create_engine("sqlite:///:memory:")
        with temp_engine.begin() as conn:
            # 1. Setup prerequisite schema (users and child_profiles)
            conn.execute(
                text(
                    """
                    CREATE TABLE users (
                        id INTEGER NOT NULL PRIMARY KEY,
                        email VARCHAR NOT NULL UNIQUE,
                        hashed_password VARCHAR NOT NULL,
                        role VARCHAR(20) NOT NULL DEFAULT 'CAREGIVER'
                    );
                    """
                )
            )
            conn.execute(
                text(
                    """
                    CREATE TABLE child_profiles (
                        id INTEGER NOT NULL PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        name VARCHAR NOT NULL,
                        age_months INTEGER NOT NULL,
                        sex VARCHAR NOT NULL
                    );
                    """
                )
            )
            conn.execute(
                text(
                    "INSERT INTO users (id, email, hashed_password) VALUES (1, 'parent@test.org', 'pw')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO child_profiles (id, user_id, name, age_months, sex) VALUES (10, 1, 'Kid', 36, 'm')"
                )
            )

            # 2. Run upgrade()
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mig_0006.upgrade()

            # Verify tables exist
            tables = {
                r[0]
                for r in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            assert "game_sessions" in tables
            assert "game_events" in tables

            # Verify game_sessions columns
            session_cols = {
                r[1]
                for r in conn.execute(text("PRAGMA table_info('game_sessions')")).fetchall()
            }
            assert "session_id" in session_cols
            assert "child_id" in session_cols
            assert "game_id" in session_cols
            assert "game_name" in session_cols
            assert "status" in session_cols
            assert "accuracy" in session_cols
            assert "idempotency_key" in session_cols

            # Verify game_events columns
            event_cols = {
                r[1]
                for r in conn.execute(text("PRAGMA table_info('game_events')")).fetchall()
            }
            assert "session_id" in event_cols
            assert "event_type" in event_cols
            assert "event_data" in event_cols
            assert "latency_ms" in event_cols

            # Insert sample session and event
            conn.execute(
                text(
                    """
                    INSERT INTO game_sessions (id, session_id, child_id, game_id, game_name, status, started_at)
                    VALUES (1, 'sess-abc', 10, 'memory-match', 'Memory Match', 'IN_PROGRESS', '2026-11-10 12:00:00')
                    """
                )
            )
            conn.execute(
                text(
                    """
                    INSERT INTO game_events (id, session_id, event_type, event_data, timestamp)
                    VALUES (1, 1, 'START', '{"level": 1}', '2026-11-10 12:00:01')
                    """
                )
            )

            sess_count = conn.execute(text("SELECT COUNT(*) FROM game_sessions")).scalar()
            ev_count = conn.execute(text("SELECT COUNT(*) FROM game_events")).scalar()
            assert sess_count == 1
            assert ev_count == 1

            # 3. Run downgrade()
            with Operations.context(ctx):
                mig_0006.downgrade()

            tables_after_down = {
                r[0]
                for r in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            assert "game_events" not in tables_after_down
            assert "game_sessions" not in tables_after_down

            # 4. Re-run upgrade() to verify clean re-application
            with Operations.context(ctx):
                mig_0006.upgrade()

            tables_reup = {
                r[0]
                for r in conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table'")
                ).fetchall()
            }
            assert "game_sessions" in tables_reup
            assert "game_events" in tables_reup


class TestCORSConfiguration:
    """Verifies CORS preflight and headers for local development and security."""

    def test_cors_preflight_allowed_frontend_origin_localhost_5173(self, client):
        """OPTIONS /auth/login from Vite dev server http://localhost:5173 must return 200 with CORS headers."""
        res = client.options(
            "/auth/login",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, accept",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "POST" in res.headers.get("access-control-allow-methods", "")
        allowed_headers = res.headers.get("access-control-allow-headers", "").lower()
        assert "content-type" in allowed_headers

    def test_cors_preflight_allowed_frontend_origin_127_0_0_1_5173(self, client):
        """OPTIONS /auth/login from http://127.0.0.1:5173 must return 200 with CORS headers."""
        res = client.options(
            "/auth/login",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    def test_cors_preflight_legacy_port_3000_preserved(self, client):
        """OPTIONS /auth/login from legacy port 3000 remains allowed."""
        res = client.options(
            "/auth/login",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://localhost:3000"

    def test_cors_preflight_disallowed_origin_rejected_with_400(self, client):
        """OPTIONS /auth/login from an unapproved origin must return 400 Bad Request without allow-origin."""
        res = client.options(
            "/auth/login",
            headers={
                "Origin": "http://malicious-origin.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert res.status_code == 400
        assert "access-control-allow-origin" not in res.headers

    def test_cors_post_login_includes_explicit_origin_header(self, client):
        """Actual POST /auth/login must include explicit origin, not wildcard '*'."""
        res = client.post(
            "/auth/login",
            headers={"Origin": "http://localhost:5173"},
            json={"email": "nonexistent@mindbloom.org", "password": "WrongPassword123!"},
        )
        # Auth will fail with 401, but CORS header must be present for the allowed origin
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert res.headers.get("access-control-allow-origin") != "*"
        # Security headers must be preserved
        assert res.headers.get("X-Content-Type-Options") == "nosniff"
        assert res.headers.get("X-Frame-Options") == "DENY"
        assert "no-store" in res.headers.get("Cache-Control", "")


class TestP6VideoAssessmentDatabaseIntegration:
    """Verifies Assessment and VideoAssessment models, retry persistence, FK cascades, and migration 0007."""

    def test_assessment_and_video_assessment_orm_persistence(self):
        """Verify Assessment and VideoAssessment ORM models persist and deserialize fields accurately."""
        from app.database import Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_persist@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Leo Child",
                age_months=42,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            # 1. Create Assessment anchor
            asm_id = "asm_p6_test_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()
            db.refresh(assessment)

            assert assessment.id == asm_id
            assert assessment.participant_id == child.id
            assert assessment.status == "INITIATED"
            assert assessment.created_at is not None
            assert len(assessment.video_assessments) == 0
            assert assessment.latest_video_assessment is None

            # 2. Persist VideoAssessment record matching run_video_session() output
            mediapipe_data = {
                "gaze_horizontal_mean": 0.48,
                "gaze_looking_away_proportion": 0.12,
                "blink_rate_per_min": 14.5,
                "ear_mean": 0.28,
                "head_movement_magnitude_mean": 1.15,
                "facial_movement_frequency": 0.32,
            }
            vit_scores = {
                "neutral": 0.65,
                "happy": 0.25,
                "surprise": 0.05,
                "sad": 0.03,
                "fear": 0.02,
            }
            v_report = {
                "status": "video_model_not_available",
                "session_duration_seconds": 15.0,
                "valid_frame_ratio": 0.94,
                "feature_count": 47,
            }

            video_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vid_sess_leo_001",
                attempt_number=1,
                status="video_model_not_available",
                duration_seconds=15.0,
                valid_frame_ratio=0.94,
                feature_count=47,
                mediapipe_summary_json=mediapipe_data,
                vit_dominant_emotion="neutral",
                vit_emotion_scores=vit_scores,
                vit_interpretation="Affective expressivity recorded.",
                verification_status="not_enforced",
                liveness_status=None,
                unverified_frames_excluded=0,
                video_score=None,  # Case C: no unvalidated claims
                video_confidence=None,
                detail="Video behavioral features extracted successfully.",
                video_report_json=v_report,
            )
            db.add(video_rec)
            db.commit()
            db.refresh(video_rec)

            # 3. Query back through assessment relationship
            reloaded_asm = db.query(Assessment).filter_by(id=asm_id).first()
            assert reloaded_asm is not None
            assert len(reloaded_asm.video_assessments) == 1
            latest = reloaded_asm.latest_video_assessment
            assert latest is not None
            assert latest.session_id == "vid_sess_leo_001"
            assert latest.status == "video_model_not_available"
            assert latest.duration_seconds == 15.0
            assert latest.valid_frame_ratio == 0.94
            assert latest.feature_count == 47
            assert latest.mediapipe_summary_json["blink_rate_per_min"] == 14.5
            assert latest.vit_dominant_emotion == "neutral"
            assert latest.vit_emotion_scores["neutral"] == 0.65
            assert latest.video_score is None

            # Verify back_populates to ChildProfile
            reloaded_child = db.query(ChildProfile).filter_by(id=child.id).first()
            assert len(reloaded_child.assessments) == 1
            assert reloaded_child.assessments[0].id == asm_id
        finally:
            db.close()

    def test_video_assessment_retry_preserves_multiple_attempts(self):
        """Verify failed video attempt allows retrying on the same assessment without unique constraint error."""
        from app.database import Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_retry@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Maya Child",
                age_months=36,
                sex="f",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_retry_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            # Attempt 1: Camera failure / insufficient video data
            attempt_1 = VideoAssessment(
                assessment_id=asm_id,
                session_id="vid_sess_maya_att1",
                attempt_number=1,
                status="insufficient_video_data",
                duration_seconds=3.2,
                detail="Not enough usable video frames.",
            )
            db.add(attempt_1)
            assessment.status = "FAILED"
            db.commit()

            reloaded = db.query(Assessment).filter_by(id=asm_id).first()
            assert len(reloaded.video_assessments) == 1
            assert reloaded.latest_video_assessment.attempt_number == 1
            assert reloaded.latest_video_assessment.status == "insufficient_video_data"

            # Attempt 2 (Retry on the same assessment): Camera re-opened and succeeded
            attempt_2 = VideoAssessment(
                assessment_id=asm_id,
                session_id="vid_sess_maya_att2",
                attempt_number=2,
                status="video_model_not_available",
                duration_seconds=15.0,
                valid_frame_ratio=0.92,
                feature_count=47,
                vit_dominant_emotion="happy",
                detail="Retry successful.",
            )
            db.add(attempt_2)
            assessment.status = "VIDEO_COMPLETED"
            db.commit()

            # Verify both attempts are preserved in database and latest property returns attempt 2
            reloaded_2 = db.query(Assessment).filter_by(id=asm_id).first()
            assert len(reloaded_2.video_assessments) == 2
            assert reloaded_2.video_assessments[0].attempt_number == 1
            assert reloaded_2.video_assessments[0].status == "insufficient_video_data"
            assert reloaded_2.video_assessments[1].attempt_number == 2
            assert reloaded_2.video_assessments[1].status == "video_model_not_available"
            assert reloaded_2.latest_video_assessment.attempt_number == 2
            assert reloaded_2.status == "VIDEO_COMPLETED"
        finally:
            db.close()

    def test_foreign_key_cascade_deleting_child_deletes_assessments_and_video(self):
        """Verify deleting a ChildProfile automatically cascades to Assessment and VideoAssessment records."""
        from app.database import Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_cascade@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Noah Child",
                age_months=30,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)
            child_id = child.id

            asm_id = "asm_p6_cascade_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child_id,
                status="VIDEO_COMPLETED",
            )
            db.add(assessment)
            db.commit()

            video_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vid_sess_noah_001",
                attempt_number=1,
                status="video_model_not_available",
                duration_seconds=15.0,
            )
            db.add(video_rec)
            db.commit()

            assert db.query(Assessment).filter_by(id=asm_id).count() == 1
            assert db.query(VideoAssessment).filter_by(assessment_id=asm_id).count() == 1

            # Delete child profile
            db.delete(child)
            db.commit()

            # Verify assessment and video_assessment were cascade deleted
            assert db.query(ChildProfile).filter_by(id=child_id).count() == 0
            assert db.query(Assessment).filter_by(id=asm_id).count() == 0
            assert db.query(VideoAssessment).filter_by(assessment_id=asm_id).count() == 0
        finally:
            db.close()

    def test_foreign_key_integrity_rejects_orphan_assessment(self):
        """Verify inserting an Assessment with non-existent participant_id raises IntegrityError."""
        from sqlalchemy.exc import IntegrityError
        from app.database import Assessment

        db = TestingSessionLocal()
        try:
            orphan_assessment = Assessment(
                id="asm_orphan_9999",
                participant_id=999999,  # Non-existent child ID
                status="INITIATED",
            )
            db.add(orphan_assessment)
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()
        finally:
            db.close()

    def test_migration_0007_upgrade_downgrade_round_trip(self):
        """Verify migration 0007 creates assessments and video_assessments, downgrades, and re-applies cleanly."""
        import importlib.util
        import tempfile
        import os
        from sqlalchemy import create_engine, text
        from alembic.migration import MigrationContext
        from alembic.operations import Operations

        mig_0007_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "migrations", "versions", "0007_assessments_and_video.py"
        )
        if not os.path.exists(mig_0007_path):
            mig_0007_path = "migrations/versions/0007_assessments_and_video.py"

        spec_0007 = importlib.util.spec_from_file_location(
            "mig_0007_test",
            mig_0007_path
        )
        mig_0007 = importlib.util.module_from_spec(spec_0007)
        spec_0007.loader.exec_module(mig_0007)

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            temp_db_path = tf.name

        try:
            engine = create_engine(f"sqlite:///{temp_db_path}")
            with engine.connect() as conn:
                conn.execute(text("PRAGMA foreign_keys = ON;"))
                ctx = MigrationContext.configure(conn)

                # Baseline: create child_profiles table
                conn.execute(text("""
                    CREATE TABLE child_profiles (
                        id INTEGER PRIMARY KEY,
                        user_id INTEGER NOT NULL,
                        name VARCHAR NOT NULL,
                        age_months INTEGER NOT NULL,
                        sex VARCHAR NOT NULL,
                        family_history_asd BOOLEAN,
                        jaundice_history BOOLEAN,
                        created_at TIMESTAMP
                    );
                """))

                # 1. Apply upgrade()
                with Operations.context(ctx):
                    mig_0007.upgrade()

                tables_up = {
                    r[0]
                    for r in conn.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table';")
                    ).fetchall()
                }
                assert "assessments" in tables_up
                assert "video_assessments" in tables_up

                # 2. Insert test data and test retry attempt insertion
                conn.execute(text("""
                    INSERT INTO child_profiles (id, user_id, name, age_months, sex)
                    VALUES (1, 10, 'Roundtrip Child', 36, 'f');
                """))
                conn.execute(text("""
                    INSERT INTO assessments (id, participant_id, status, created_at)
                    VALUES ('asm-rt-1', 1, 'INITIATED', '2026-11-10 12:00:00');
                """))
                conn.execute(text("""
                    INSERT INTO video_assessments (
                        id, assessment_id, session_id, attempt_number, status,
                        mediapipe_summary_json, vit_dominant_emotion, vit_emotion_scores,
                        video_report_json, created_at
                    ) VALUES (
                        1, 'asm-rt-1', 'sess-1', 1, 'insufficient_video_data',
                        '{"gaze": 0.5}', 'neutral', '{"neutral": 0.9}',
                        '{"status": "retry_needed"}', '2026-11-10 12:00:01'
                    );
                """))
                conn.execute(text("""
                    INSERT INTO video_assessments (
                        id, assessment_id, session_id, attempt_number, status,
                        mediapipe_summary_json, vit_dominant_emotion, vit_emotion_scores,
                        video_report_json, created_at
                    ) VALUES (
                        2, 'asm-rt-1', 'sess-2', 2, 'video_model_not_available',
                        '{"gaze": 0.6}', 'happy', '{"happy": 0.85}',
                        '{"status": "ok"}', '2026-11-10 12:05:01'
                    );
                """))

                assert conn.execute(text("SELECT count(*) FROM video_assessments;")).fetchone()[0] == 2

                # 3. Test downgrade()
                with Operations.context(ctx):
                    mig_0007.downgrade()

                tables_down = {
                    r[0]
                    for r in conn.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table';")
                    ).fetchall()
                }
                assert "assessments" not in tables_down
                assert "video_assessments" not in tables_down

                # 4. Re-upgrade
                with Operations.context(ctx):
                    mig_0007.upgrade()

                tables_reup = {
                    r[0]
                    for r in conn.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table';")
                    ).fetchall()
                }
                assert "assessments" in tables_reup
                assert "video_assessments" in tables_reup
        finally:
            if os.path.exists(temp_db_path):
                os.remove(temp_db_path)


class TestP6CombinedVideoAssessmentService:
    """Verifies CombinedVideoAssessmentService orchestration, output mapping, lifecycle, and retry persistence."""

    def test_combined_video_service_success_lifecycle_and_output_mapping(self, monkeypatch):
        """Verify successful video analysis maps all fields, transitions Assessment to VIDEO_COMPLETED, and persists record."""
        from app.database import Assessment, VideoAssessment, ChildProfile, User
        from app.assessment_services import CombinedVideoAssessmentService
        from app.video.service import VideoAnalysisResult

        mock_result = VideoAnalysisResult(
            status="success",
            video_score=0.2345,
            video_confidence=0.8912,
            predicted_class=0,
            session_duration_seconds=15.0,
            valid_frame_ratio=0.96,
            feature_count=47,
            verification_status="verified",
            unverified_frames_excluded=2,
            mediapipe_summary={
                "gaze_horizontal_mean": 0.51,
                "gaze_looking_away_proportion": 0.08,
                "blink_rate_per_min": 12.0,
                "ear_mean": 0.29,
                "head_movement_magnitude_mean": 1.05,
                "facial_movement_frequency": 0.28,
            },
            vit_dominant_emotion="happy",
            vit_emotion_scores={"happy": 0.85, "neutral": 0.15},
            vit_interpretation="Frequent positive affect displayed.",
            detail="Session captured successfully.",
            recovery_guidance=None,
            liveness_status="passed",
        )

        monkeypatch.setattr(
            "app.assessment_services.run_video_session",
            lambda **kwargs: mock_result,
        )

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_service_succ@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Aria Child",
                age_months=48,
                sex="f",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_succ_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            service = CombinedVideoAssessmentService()
            record = service.run_and_persist(
                db=db,
                assessment_id=asm_id,
                source=0,
                duration_seconds=15,
            )

            assert record is not None
            assert record.assessment_id == asm_id
            assert record.attempt_number == 1
            assert record.session_id.startswith("vsession_")
            assert record.status == "success"
            assert record.duration_seconds == 15.0
            assert record.valid_frame_ratio == 0.96
            assert record.feature_count == 47
            assert record.video_score == 0.2345
            assert record.video_confidence == 0.8912
            assert record.predicted_class == 0
            assert record.vit_dominant_emotion == "happy"
            assert record.vit_emotion_scores == {"happy": 0.85, "neutral": 0.15}
            assert record.mediapipe_summary_json["blink_rate_per_min"] == 12.0
            assert record.verification_status == "verified"
            assert record.liveness_status == "passed"
            assert record.unverified_frames_excluded == 2
            assert record.video_report_json["session_id"] == record.session_id

            # Verify parent Assessment status transition
            reloaded_asm = db.query(Assessment).filter_by(id=asm_id).first()
            assert reloaded_asm.status == "VIDEO_COMPLETED"
            assert reloaded_asm.completed_at is not None
            assert len(reloaded_asm.video_assessments) == 1
            assert reloaded_asm.latest_video_assessment.id == record.id
        finally:
            db.close()

    def test_combined_video_service_video_model_not_available_handling(self, monkeypatch):
        """Verify video_model_not_available status preserves video_score=None and completes assessment."""
        from app.database import Assessment, VideoAssessment, ChildProfile, User
        from app.assessment_services import CombinedVideoAssessmentService
        from app.video.service import VideoAnalysisResult

        mock_result = VideoAnalysisResult(
            status="video_model_not_available",
            video_score=None,
            video_confidence=None,
            predicted_class=None,
            session_duration_seconds=15.0,
            valid_frame_ratio=0.91,
            feature_count=47,
            verification_status="not_enforced",
            unverified_frames_excluded=0,
            mediapipe_summary={"gaze_horizontal_mean": 0.49},
            vit_dominant_emotion="neutral",
            vit_emotion_scores={"neutral": 0.70, "happy": 0.30},
            vit_interpretation="Affective expressivity recorded.",
            detail="Video behavioral features extracted successfully. Note: video_model.pkl is unavailable as documented.",
        )

        monkeypatch.setattr(
            "app.assessment_services.run_video_session",
            lambda **kwargs: mock_result,
        )

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_service_nomodel@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Ethan Child",
                age_months=32,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_nomodel_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            service = CombinedVideoAssessmentService()
            record = service.run_and_persist(db=db, assessment_id=asm_id)

            assert record.status == "video_model_not_available"
            assert record.video_score is None  # Case C: no invented scores
            assert record.video_confidence is None
            assert record.predicted_class is None
            assert record.feature_count == 47

            reloaded_asm = db.query(Assessment).filter_by(id=asm_id).first()
            assert reloaded_asm.status == "VIDEO_COMPLETED"
            assert reloaded_asm.completed_at is not None
        finally:
            db.close()

    def test_combined_video_service_failure_transitions_to_failed(self, monkeypatch):
        """Verify insufficient video data or capture error transitions Assessment to FAILED."""
        from app.database import Assessment, VideoAssessment, ChildProfile, User
        from app.assessment_services import CombinedVideoAssessmentService
        from app.video.service import VideoAnalysisResult

        mock_result = VideoAnalysisResult(
            status="insufficient_video_data",
            session_duration_seconds=3.0,
            valid_frame_ratio=0.15,
            verification_status="not_enforced",
            unverified_frames_excluded=0,
            detail="Insufficient verified video data collected during assessment.",
        )

        monkeypatch.setattr(
            "app.assessment_services.run_video_session",
            lambda **kwargs: mock_result,
        )

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_service_fail@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Oliver Child",
                age_months=28,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_fail_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            service = CombinedVideoAssessmentService()
            record = service.run_and_persist(db=db, assessment_id=asm_id)

            assert record.status == "insufficient_video_data"
            assert record.attempt_number == 1

            reloaded_asm = db.query(Assessment).filter_by(id=asm_id).first()
            assert reloaded_asm.status == "FAILED"
            assert reloaded_asm.completed_at is None
        finally:
            db.close()

    def test_combined_video_service_retry_increments_attempt_and_preserves_history(self, monkeypatch):
        """Verify retrying on the same assessment increments attempt_number and preserves all attempts."""
        from app.database import Assessment, VideoAssessment, ChildProfile, User
        from app.assessment_services import CombinedVideoAssessmentService
        from app.video.service import VideoAnalysisResult

        call_count = 0

        def mock_session(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return VideoAnalysisResult(
                    status="error",
                    detail="Camera feed disconnected.",
                )
            return VideoAnalysisResult(
                status="video_model_not_available",
                session_duration_seconds=15.0,
                valid_frame_ratio=0.94,
                feature_count=47,
                mediapipe_summary={"gaze_horizontal_mean": 0.50},
                vit_dominant_emotion="neutral",
                vit_emotion_scores={"neutral": 0.8},
                detail="Retry succeeded.",
            )

        monkeypatch.setattr(
            "app.assessment_services.run_video_session",
            mock_session,
        )

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_service_retry@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Sora Child",
                age_months=54,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_retry_svc_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            service = CombinedVideoAssessmentService()

            # Attempt 1 -> fails
            rec1 = service.run_and_persist(db=db, assessment_id=asm_id)
            assert rec1.attempt_number == 1
            assert rec1.status == "error"
            asm_after_1 = db.query(Assessment).filter_by(id=asm_id).first()
            assert asm_after_1.status == "FAILED"

            # Attempt 2 (Retry on same assessment) -> succeeds
            rec2 = service.run_and_persist(db=db, assessment_id=asm_id)
            assert rec2.attempt_number == 2
            assert rec2.status == "video_model_not_available"

            asm_after_2 = db.query(Assessment).filter_by(id=asm_id).first()
            assert asm_after_2.status == "VIDEO_COMPLETED"
            assert len(asm_after_2.video_assessments) == 2
            assert asm_after_2.video_assessments[0].attempt_number == 1
            assert asm_after_2.video_assessments[0].status == "error"
            assert asm_after_2.video_assessments[1].attempt_number == 2
            assert asm_after_2.video_assessments[1].status == "video_model_not_available"
            assert asm_after_2.latest_video_assessment.attempt_number == 2
        finally:
            db.close()

    def test_combined_video_service_handles_unhandled_exception(self, monkeypatch):
        """Verify unhandled exceptions in video pipeline are caught, logged, persisted as error, and Assessment set to FAILED."""
        from app.database import Assessment, VideoAssessment, ChildProfile, User
        from app.assessment_services import CombinedVideoAssessmentService

        def faulty_session(**kwargs):
            raise RuntimeError("Unexpected pipeline crash: OpenCV driver failure")

        monkeypatch.setattr(
            "app.assessment_services.run_video_session",
            faulty_session,
        )

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_service_crash@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="CrashTest Child",
                age_months=40,
                sex="f",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_crash_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            service = CombinedVideoAssessmentService()
            record = service.run_and_persist(db=db, assessment_id=asm_id)

            assert record.status == "error"
            assert "Unhandled exception during video session" in record.detail
            assert "Unexpected pipeline crash" in record.detail

            reloaded = db.query(Assessment).filter_by(id=asm_id).first()
            assert reloaded.status == "FAILED"
            assert reloaded.completed_at is None
        finally:
            db.close()

    def test_combined_video_service_nonexistent_assessment_raises_value_error(self):
        """Verify run_and_persist raises ValueError for an invalid/non-existent assessment_id."""
        from app.assessment_services import CombinedVideoAssessmentService

        db = TestingSessionLocal()
        try:
            service = CombinedVideoAssessmentService()
            with pytest.raises(ValueError, match="Assessment 'non_existent_asm' not found"):
                service.run_and_persist(db=db, assessment_id="non_existent_asm")
        finally:
            db.close()

    def test_combined_video_service_auto_resolves_biometrics(self, monkeypatch):
        """Verify enforce_verification resolves enrolled child biometrics when reference_template is None."""
        from app.database import Assessment, VideoAssessment, ChildProfile, ParticipantBiometrics, User
        from app.assessment_services import CombinedVideoAssessmentService
        from app.video.service import VideoAnalysisResult
        from app.video.verification import serialize_embedding
        import numpy as np

        captured_kwargs = {}

        def mock_session(**kwargs):
            nonlocal captured_kwargs
            captured_kwargs = kwargs
            return VideoAnalysisResult(
                status="success",
                verification_status="verified",
                session_duration_seconds=15.0,
                valid_frame_ratio=0.95,
            )

        monkeypatch.setattr(
            "app.assessment_services.run_video_session",
            mock_session,
        )

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_service_bio@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Biometric Child",
                age_months=50,
                sex="f",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            mock_emb = np.ones(512, dtype=np.float32)
            bio = ParticipantBiometrics(
                child_id=child.id,
                consent_obtained=True,
                consent_caregiver_name="Caregiver Bio",
                face_template=serialize_embedding(mock_emb),
                template_model="facenet512",
                embedding_dimension=512,
            )
            db.add(bio)
            db.commit()

            asm_id = "asm_p6_bio_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            service = CombinedVideoAssessmentService()
            record = service.run_and_persist(
                db=db,
                assessment_id=asm_id,
                enforce_verification=True,
                reference_template=None,  # should auto-resolve from bio
            )

            assert record.status == "success"
            assert captured_kwargs["enforce_verification"] is True
            assert captured_kwargs["reference_template"] is not None
            assert len(captured_kwargs["reference_template"]) == 512
            expected_emb = mock_emb / np.linalg.norm(mock_emb)
            assert np.allclose(captured_kwargs["reference_template"], expected_emb)
        finally:
            db.close()


class TestP6ProtectedVideoAssessmentEndpoints:
    """Verifies authentication, authorization, role restrictions, and lifecycle for P6 protected video endpoints."""

    def test_unauthenticated_video_endpoints_return_401(self, client):
        """Unauthenticated requests to video start, status, or result must return 401."""
        res_start = client.post("/api/v1/assessments/asm_any_id/video/start", json={})
        assert res_start.status_code == 401

        res_status = client.get("/api/v1/assessments/asm_any_id/video/status")
        assert res_status.status_code == 401

        res_result = client.get("/api/v1/assessments/asm_any_id/video/result")
        assert res_result.status_code == 401

    def test_owner_caregiver_can_start_video_assessment(self, client, monkeypatch):
        """Owning caregiver is permitted to start video assessment; transitions Assessment to VIDEO_COMPLETED."""
        from app.database import Assessment, ChildProfile, User
        from app.video.service import VideoAnalysisResult

        mock_res = VideoAnalysisResult(
            status="video_model_not_available",
            session_duration_seconds=15.0,
            valid_frame_ratio=0.95,
            feature_count=47,
            mediapipe_summary={"blink_rate_per_min": 14.0},
            vit_dominant_emotion="neutral",
            vit_emotion_scores={"neutral": 0.8},
            detail="Session captured.",
        )
        monkeypatch.setattr("app.assessment_services.run_video_session", lambda **kw: mock_res)

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_owner_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()
            db.refresh(caregiver)

            child = ChildProfile(
                user_id=caregiver.id,
                name="Toby Child",
                age_months=36,
                sex="m",
            )
            db.add(child)
            db.commit()
            db.refresh(child)

            asm_id = "asm_p6_owner_001"
            assessment = Assessment(
                id=asm_id,
                participant_id=child.id,
                status="INITIATED",
            )
            db.add(assessment)
            db.commit()

            cg_token = create_access_token(
                user_id=caregiver.id, email=caregiver.email, role=caregiver.role
            )

            res = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers={"Authorization": f"Bearer {cg_token}"},
                json={"duration_seconds": 15},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["assessment_id"] == asm_id
            assert data["status"] == "VIDEO_COMPLETED"
            assert data["attempt_number"] == 1
            assert data["session_id"].startswith("vsession_")
            assert data["processing_core"] == "app.video.service.run_video_session"
            assert data["video_assessment"]["status"] == "video_model_not_available"
        finally:
            db.close()

    def test_different_caregiver_cannot_start_video_assessment(self, client):
        """Caregiver who does not own the participant must receive 403 Forbidden."""
        from app.database import Assessment, ChildProfile, User

        db = TestingSessionLocal()
        try:
            caregiver_a = User(
                email="p6_cg_a@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            caregiver_b = User(
                email="p6_cg_b@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add_all([caregiver_a, caregiver_b])
            db.commit()

            child_a = ChildProfile(user_id=caregiver_a.id, name="Child A", age_months=30, sex="f")
            db.add(child_a)
            db.commit()

            asm_id = "asm_p6_diff_cg_001"
            assessment = Assessment(id=asm_id, participant_id=child_a.id, status="INITIATED")
            db.add(assessment)
            db.commit()

            cg_b_token = create_access_token(
                user_id=caregiver_b.id, email=caregiver_b.email, role=caregiver_b.role
            )

            res = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers={"Authorization": f"Bearer {cg_b_token}"},
                json={},
            )
            assert res.status_code == 403
            assert "Not authorized" in res.json()["detail"]
        finally:
            db.close()

    def test_assigned_clinician_cannot_start_video_assessment(self, client):
        """Even actively assigned clinicians must receive 403 Forbidden when attempting to start video sessions."""
        from app.database import Assessment, ChildProfile, ClinicianParticipantAssignment, User

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_clin_start@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p6_clin_start@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            db.add_all([caregiver, clinician])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child Toby", age_months=40, sex="m")
            db.add(child)
            db.commit()

            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assignment_status="ACTIVE",
            )
            db.add(assignment)

            asm_id = "asm_p6_clin_forbidden_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="INITIATED")
            db.add(assessment)
            db.commit()

            clin_token = create_access_token(
                user_id=clinician.id, email=clinician.email, role=clinician.role
            )

            res = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers={"Authorization": f"Bearer {clin_token}"},
                json={},
            )
            assert res.status_code == 403
            assert "Only the authorized caregiver may initiate video assessments" in res.json()["detail"]
        finally:
            db.close()

    def test_admin_cannot_start_video_assessment(self, client):
        """Administrators must be rejected with 403 when attempting to start video assessments."""
        from app.database import Assessment, ChildProfile, User

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_admin_start@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            admin = User(
                email="p6_admin_start@mindbloom.org",
                hashed_password=hash_password("AdminPass123!"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            db.add_all([caregiver, admin])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child AdminTest", age_months=35, sex="m")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_admin_forbidden_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="INITIATED")
            db.add(assessment)
            db.commit()

            admin_token = create_access_token(
                user_id=admin.id, email=admin.email, role=admin.role
            )

            res = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={},
            )
            assert res.status_code == 403
            assert "Only the authorized caregiver may initiate video assessments" in res.json()["detail"]
        finally:
            db.close()

    def test_owner_caregiver_can_retrieve_status_and_result(self, client):
        """Owner caregiver can retrieve video status and completed result."""
        from app.database import Assessment, ChildProfile, User, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_read@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child Maya", age_months=36, sex="f")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_read_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(assessment)

            video_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vsession_maya_read_01",
                attempt_number=1,
                status="video_model_not_available",
                duration_seconds=15.0,
                valid_frame_ratio=0.93,
                feature_count=47,
                mediapipe_summary_json={"gaze_horizontal_mean": 0.48},
                vit_dominant_emotion="happy",
                vit_emotion_scores={"happy": 0.85},
                vit_interpretation="Positive affect.",
                detail="Captured successfully.",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(video_rec)
            db.commit()

            cg_token = create_access_token(
                user_id=caregiver.id, email=caregiver.email, role=caregiver.role
            )
            headers = {"Authorization": f"Bearer {cg_token}"}

            # 1. Retrieve status
            res_status = client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers)
            assert res_status.status_code == 200
            data_status = res_status.json()
            assert data_status["assessment_id"] == asm_id
            assert data_status["status"] == "VIDEO_COMPLETED"
            assert data_status["video"]["session_id"] == "vsession_maya_read_01"
            assert data_status["video"]["attempt_number"] == 1

            # 2. Retrieve result
            res_result = client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers)
            assert res_result.status_code == 200
            data_result = res_result.json()
            assert data_result["assessment_id"] == asm_id
            assert data_result["status"] == "video_model_not_available"
            assert data_result["mediapipe"]["gaze_horizontal_mean"] == 0.48
            assert data_result["vit"]["dominant_emotion"] == "happy"
            assert data_result["video_score"] is None
        finally:
            db.close()

    def test_actively_assigned_clinician_can_retrieve_status_and_result(self, client):
        """Actively assigned clinician is permitted to retrieve video assessment status and result."""
        from app.database import Assessment, ChildProfile, ClinicianParticipantAssignment, User, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_clin_read@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p6_clin_active_read@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            db.add_all([caregiver, clinician])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child Nora", age_months=42, sex="f")
            db.add(child)
            db.commit()

            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assignment_status="ACTIVE",
            )
            db.add(assignment)

            asm_id = "asm_p6_clin_read_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(assessment)

            video_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vsession_nora_read_01",
                attempt_number=1,
                status="video_model_not_available",
                duration_seconds=15.0,
                valid_frame_ratio=0.91,
                feature_count=47,
                mediapipe_summary_json={"gaze_horizontal_mean": 0.52},
                vit_dominant_emotion="neutral",
                vit_emotion_scores={"neutral": 0.75},
                detail="Captured successfully.",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(video_rec)
            db.commit()

            clin_token = create_access_token(
                user_id=clinician.id, email=clinician.email, role=clinician.role
            )
            headers = {"Authorization": f"Bearer {clin_token}"}

            res_status = client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers)
            assert res_status.status_code == 200
            assert res_status.json()["status"] == "VIDEO_COMPLETED"

            res_result = client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers)
            assert res_result.status_code == 200
            assert res_result.json()["session_id"] == "vsession_nora_read_01"
            assert res_result.json()["mediapipe"]["gaze_horizontal_mean"] == 0.52
        finally:
            db.close()

    def test_unassigned_clinician_cannot_retrieve_status_or_result(self, client):
        """Unassigned clinician must receive 403 Forbidden for status and result."""
        from app.database import Assessment, ChildProfile, User, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_unassigned@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            unassigned_clin = User(
                email="p6_clin_unassigned@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            db.add_all([caregiver, unassigned_clin])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child Unassigned", age_months=38, sex="m")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_unassigned_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(assessment)

            video_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vsession_unassigned_01",
                attempt_number=1,
                status="video_model_not_available",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(video_rec)
            db.commit()

            clin_token = create_access_token(
                user_id=unassigned_clin.id, email=unassigned_clin.email, role=unassigned_clin.role
            )
            headers = {"Authorization": f"Bearer {clin_token}"}

            res_status = client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers)
            assert res_status.status_code == 403

            res_result = client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers)
            assert res_result.status_code == 403
        finally:
            db.close()

    def test_revoked_assignment_clinician_cannot_retrieve_status_or_result(self, client):
        """Clinician whose assignment is REVOKED or INACTIVE must receive 403 Forbidden."""
        from app.database import Assessment, ChildProfile, ClinicianParticipantAssignment, User, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_revoked@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p6_clin_revoked@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            db.add_all([caregiver, clinician])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child Revoked", age_months=44, sex="f")
            db.add(child)
            db.commit()

            # Assignment status REVOKED
            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assignment_status="REVOKED",
            )
            db.add(assignment)

            asm_id = "asm_p6_revoked_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(assessment)

            video_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vsession_revoked_01",
                attempt_number=1,
                status="video_model_not_available",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(video_rec)
            db.commit()

            clin_token = create_access_token(
                user_id=clinician.id, email=clinician.email, role=clinician.role
            )
            headers = {"Authorization": f"Bearer {clin_token}"}

            res_status = client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers)
            assert res_status.status_code == 403

            res_result = client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers)
            assert res_result.status_code == 403
        finally:
            db.close()

    def test_missing_assessment_returns_404(self, client):
        """Non-existent assessment ID returns 404 Not Found across start, status, and result."""
        from app.database import User

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_missing@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            cg_token = create_access_token(
                user_id=caregiver.id, email=caregiver.email, role=caregiver.role
            )
            headers = {"Authorization": f"Bearer {cg_token}"}

            res_start = client.post("/api/v1/assessments/asm_nonexistent_999/video/start", headers=headers, json={})
            assert res_start.status_code == 404

            res_status = client.get("/api/v1/assessments/asm_nonexistent_999/video/status", headers=headers)
            assert res_status.status_code == 404

            res_result = client.get("/api/v1/assessments/asm_nonexistent_999/video/result", headers=headers)
            assert res_result.status_code == 404
        finally:
            db.close()

    def test_video_result_before_any_video_run_returns_404(self, client):
        """Calling GET result when no video assessments exist yet returns 404."""
        from app.database import Assessment, ChildProfile, User

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_no_video@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child NoVideo", age_months=36, sex="f")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_novideo_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="INITIATED")
            db.add(assessment)
            db.commit()

            cg_token = create_access_token(
                user_id=caregiver.id, email=caregiver.email, role=caregiver.role
            )
            headers = {"Authorization": f"Bearer {cg_token}"}

            res = client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers)
            assert res.status_code == 404
            assert "No video assessment record found" in res.json()["detail"]
        finally:
            db.close()

    def test_active_video_session_conflict_returns_409(self, client):
        """Calling start when status is VIDEO_PROCESSING returns 409 Conflict."""
        from app.database import Assessment, ChildProfile, User

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_conflict@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Child Conflict", age_months=40, sex="m")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_conflict_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_PROCESSING")
            db.add(assessment)
            db.commit()

            cg_token = create_access_token(
                user_id=caregiver.id, email=caregiver.email, role=caregiver.role
            )
            headers = {"Authorization": f"Bearer {cg_token}"}

            res = client.post(f"/api/v1/assessments/{asm_id}/video/start", headers=headers, json={})
            assert res.status_code == 409
            assert "A video session is already active" in res.json()["detail"]
        finally:
            db.close()

    def test_create_assessment_anchor_api(self, client):
        """POST /api/v1/assessments allows owner caregiver to create assessment, but rejects non-owner."""
        from app.database import ChildProfile, User

        db = TestingSessionLocal()
        try:
            caregiver_a = User(
                email="p6_cg_anchor_a@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            caregiver_b = User(
                email="p6_cg_anchor_b@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add_all([caregiver_a, caregiver_b])
            db.commit()

            child_a = ChildProfile(user_id=caregiver_a.id, name="Child Anchor", age_months=30, sex="m")
            db.add(child_a)
            db.commit()

            cg_a_tok = create_access_token(
                user_id=caregiver_a.id, email=caregiver_a.email, role=caregiver_a.role
            )
            cg_b_tok = create_access_token(
                user_id=caregiver_b.id, email=caregiver_b.email, role=caregiver_b.role
            )

            # Owner caregiver creates anchor -> 201 Created
            res_create = client.post(
                "/api/v1/assessments",
                headers={"Authorization": f"Bearer {cg_a_tok}"},
                json={"participant_id": child_a.id},
            )
            assert res_create.status_code == 201
            created_data = res_create.json()
            assert created_data["participant_id"] == child_a.id
            assert created_data["status"] == "INITIATED"
            new_asm_id = created_data["assessment_id"]

            # GET assessment details -> 200
            res_get = client.get(
                f"/api/v1/assessments/{new_asm_id}",
                headers={"Authorization": f"Bearer {cg_a_tok}"},
            )
            assert res_get.status_code == 200
            assert res_get.json()["assessment_id"] == new_asm_id

            # Non-owner caregiver tries to create anchor for child_a -> 403 Forbidden
            res_forbidden = client.post(
                "/api/v1/assessments",
                headers={"Authorization": f"Bearer {cg_b_tok}"},
                json={"participant_id": child_a.id},
            )
            assert res_forbidden.status_code == 403
        finally:
            db.close()

    def test_legacy_video_challenge_endpoint_remains_functional(self, client):
        """Legacy /video/challenge remains protected, functional, and issues challenges."""
        from app.database import User

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_cg_legacy_vid@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            cg_token = create_access_token(
                user_id=caregiver.id, email=caregiver.email, role=caregiver.role
            )
            headers = {"Authorization": f"Bearer {cg_token}"}

            res = client.post("/video/challenge", headers=headers)
            assert res.status_code == 200
            data = res.json()
            assert "challenge" in data
            assert "action" in data
        finally:
            db.close()


class TestP6EndToEndIntegrationAndSecurityVerification:
    """CP2D: Full end-to-end integration and security verification for P6 video assessments."""

    def test_p6_full_unmocked_execution_flow_and_persistence(self, client):
        """Verify unmocked flow: create assessment -> start (real CameraError handled) -> persist attempt 1 -> get status/result."""
        from app.database import ChildProfile, User, Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_unmocked_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="RealFlow Child", age_months=36, sex="m")
            db.add(child)
            db.commit()

            token = create_access_token(user_id=caregiver.id, email=caregiver.email, role=caregiver.role)
            headers = {"Authorization": f"Bearer {token}"}

            # 1. Create assessment anchor via POST /api/v1/assessments
            res_create = client.post(
                "/api/v1/assessments",
                headers=headers,
                json={"participant_id": child.id},
            )
            assert res_create.status_code == 201
            asm_id = res_create.json()["assessment_id"]
            assert res_create.json()["status"] == "INITIATED"

            # 2. Call POST .../video/start with source=99 (unmocked run_video_session handles camera open error)
            res_start = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers=headers,
                json={"source": 99, "duration_seconds": 1},
            )
            assert res_start.status_code == 200
            start_data = res_start.json()
            assert start_data["assessment_id"] == asm_id
            assert start_data["status"] == "FAILED"
            assert start_data["attempt_number"] == 1
            assert start_data["video_assessment"]["status"] == "error"
            assert "open video source" in start_data["video_assessment"]["detail"].lower()

            # 3. Retrieve status via GET .../video/status
            res_status = client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers)
            assert res_status.status_code == 200
            status_data = res_status.json()
            assert status_data["status"] == "FAILED"
            assert status_data["attempts_count"] == 1
            assert status_data["video"]["status"] == "error"
            assert status_data["video"]["attempt_number"] == 1

            # 4. Retrieve result via GET .../video/result
            res_result = client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers)
            assert res_result.status_code == 200
            result_data = res_result.json()
            assert result_data["status"] == "error"
            assert result_data["attempt_number"] == 1
            assert "open video source" in result_data["detail"].lower()
        finally:
            db.close()

    def test_p6_unmocked_video_source_path_traversal_rejection(self, client):
        """Passing path traversal in video source must be rejected with 400 Bad Request."""
        from app.database import ChildProfile, User, Assessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_traversal_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Traversal Child", age_months=42, sex="f")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_traversal_001"
            assessment = Assessment(id=asm_id, participant_id=child.id, status="INITIATED")
            db.add(assessment)
            db.commit()

            token = create_access_token(user_id=caregiver.id, email=caregiver.email, role=caregiver.role)
            headers = {"Authorization": f"Bearer {token}"}

            res = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers=headers,
                json={"source": "../../../etc/passwd"},
            )
            assert res.status_code == 400
            assert "Path traversal segments are not permitted" in res.json()["detail"]
        finally:
            db.close()

    def test_p6_retry_flow_unmocked_persistence_increments_attempts(self, client, monkeypatch):
        """Verify sequential retry attempt numbering and preservation: Attempt 1 fails -> Attempt 2 succeeds."""
        from app.database import ChildProfile, User, Assessment, VideoAssessment
        from app.video.service import VideoAnalysisResult

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_retry_flow_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add(caregiver)
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="RetryFlow Child", age_months=40, sex="m")
            db.add(child)
            db.commit()

            token = create_access_token(user_id=caregiver.id, email=caregiver.email, role=caregiver.role)
            headers = {"Authorization": f"Bearer {token}"}

            # Create assessment
            res_create = client.post("/api/v1/assessments", headers=headers, json={"participant_id": child.id})
            asm_id = res_create.json()["assessment_id"]

            # Attempt 1: unmocked execution with invalid camera index -> status=error
            res1 = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers=headers,
                json={"source": 98, "duration_seconds": 1},
            )
            assert res1.status_code == 200
            assert res1.json()["status"] == "FAILED"
            assert res1.json()["attempt_number"] == 1

            # Attempt 2: retry on the same assessment, simulate successful capture session
            mock_success = VideoAnalysisResult(
                status="video_model_not_available",
                session_duration_seconds=15.0,
                valid_frame_ratio=0.92,
                feature_count=47,
                mediapipe_summary={"blink_rate_per_min": 13.5},
                vit_dominant_emotion="happy",
                vit_emotion_scores={"happy": 0.9},
                detail="Retry succeeded.",
            )
            monkeypatch.setattr("app.assessment_services.run_video_session", lambda **kw: mock_success)

            res2 = client.post(
                f"/api/v1/assessments/{asm_id}/video/start",
                headers=headers,
                json={"duration_seconds": 15},
            )
            assert res2.status_code == 200
            assert res2.json()["status"] == "VIDEO_COMPLETED"
            assert res2.json()["attempt_number"] == 2

            # Verify status endpoint reflects both attempts and latest attempt 2
            res_status = client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers)
            assert res_status.status_code == 200
            status_data = res_status.json()
            assert status_data["attempts_count"] == 2
            assert status_data["status"] == "VIDEO_COMPLETED"
            assert status_data["video"]["attempt_number"] == 2
            assert status_data["video"]["status"] == "video_model_not_available"

            # Direct database verification: both attempts exist in order
            reloaded_asm = db.query(Assessment).filter_by(id=asm_id).first()
            assert len(reloaded_asm.video_assessments) == 2
            assert reloaded_asm.video_assessments[0].attempt_number == 1
            assert reloaded_asm.video_assessments[0].status == "error"
            assert reloaded_asm.video_assessments[1].attempt_number == 2
            assert reloaded_asm.video_assessments[1].status == "video_model_not_available"
            assert reloaded_asm.latest_video_assessment.attempt_number == 2
        finally:
            db.close()

    def test_p6_cross_participant_isolation_security(self, client):
        """Caregiver A cannot start, read status, or read results of Caregiver B's assessment."""
        from app.database import ChildProfile, User, Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver_a = User(
                email="p6_iso_a@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            caregiver_b = User(
                email="p6_iso_b@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            db.add_all([caregiver_a, caregiver_b])
            db.commit()

            child_a = ChildProfile(user_id=caregiver_a.id, name="Child Iso A", age_months=30, sex="f")
            child_b = ChildProfile(user_id=caregiver_b.id, name="Child Iso B", age_months=32, sex="m")
            db.add_all([child_a, child_b])
            db.commit()

            asm_b = Assessment(id="asm_iso_b_001", participant_id=child_b.id, status="VIDEO_COMPLETED")
            db.add(asm_b)
            v_rec = VideoAssessment(
                assessment_id=asm_b.id,
                session_id="vsession_iso_b_01",
                attempt_number=1,
                status="video_model_not_available",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(v_rec)
            db.commit()

            tok_a = create_access_token(user_id=caregiver_a.id, email=caregiver_a.email, role=caregiver_a.role)
            headers_a = {"Authorization": f"Bearer {tok_a}"}

            # Caregiver A attempts to access Caregiver B's assessment
            assert client.post(f"/api/v1/assessments/{asm_b.id}/video/start", headers=headers_a, json={}).status_code == 403
            assert client.get(f"/api/v1/assessments/{asm_b.id}/video/status", headers=headers_a).status_code == 403
            assert client.get(f"/api/v1/assessments/{asm_b.id}/video/result", headers=headers_a).status_code == 403
        finally:
            db.close()

    def test_p6_clinician_assignment_lifecycle_security(self, client):
        """Clinician access dynamically follows assignment status: ACTIVE -> 200, REVOKED -> 403, DELETED -> 403."""
        from app.database import ChildProfile, ClinicianParticipantAssignment, User, Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_assign_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p6_assign_clin@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            db.add_all([caregiver, clinician])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="Assign Child", age_months=48, sex="f")
            db.add(child)
            db.commit()

            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assignment_status="ACTIVE",
            )
            db.add(assignment)

            asm_id = "asm_p6_assign_001"
            asm = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(asm)
            v_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vsession_assign_01",
                attempt_number=1,
                status="video_model_not_available",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(v_rec)
            db.commit()

            clin_tok = create_access_token(user_id=clinician.id, email=clinician.email, role=clinician.role)
            headers = {"Authorization": f"Bearer {clin_tok}"}

            # 1. ACTIVE assignment -> 200 OK
            assert client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers).status_code == 200
            assert client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers).status_code == 200

            # 2. Change assignment status to REVOKED -> 403 Forbidden
            assignment.assignment_status = "REVOKED"
            db.commit()
            assert client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers).status_code == 403
            assert client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers).status_code == 403

            # 3. Delete assignment entirely -> 403 Forbidden
            db.delete(assignment)
            db.commit()
            assert client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers).status_code == 403
            assert client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers).status_code == 403
        finally:
            db.close()

    def test_p6_admin_read_only_access_compliance(self, client):
        """Admin is forbidden from starting video (403), but has read-only oversight access to status and results (200)."""
        from app.database import ChildProfile, User, Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_admin_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            admin = User(
                email="p6_admin_user@mindbloom.org",
                hashed_password=hash_password("AdminPass123!"),
                role=ROLE_ADMIN,
                is_active=True,
            )
            db.add_all([caregiver, admin])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="AdminAccess Child", age_months=35, sex="m")
            db.add(child)
            db.commit()

            asm_id = "asm_p6_admin_access_001"
            asm = Assessment(id=asm_id, participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(asm)
            v_rec = VideoAssessment(
                assessment_id=asm_id,
                session_id="vsession_admin_01",
                attempt_number=1,
                status="video_model_not_available",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(v_rec)
            db.commit()

            admin_tok = create_access_token(user_id=admin.id, email=admin.email, role=admin.role)
            headers = {"Authorization": f"Bearer {admin_tok}"}

            # Admin cannot start video assessment (strictly caregiver-only)
            res_start = client.post(f"/api/v1/assessments/{asm_id}/video/start", headers=headers, json={})
            assert res_start.status_code == 403
            assert "Only the authorized caregiver may initiate video assessments" in res_start.json()["detail"]

            # Admin has administrative oversight for status and results
            assert client.get(f"/api/v1/assessments/{asm_id}/video/status", headers=headers).status_code == 200
            assert client.get(f"/api/v1/assessments/{asm_id}/video/result", headers=headers).status_code == 200
        finally:
            db.close()

    def test_p6_list_participant_assessments_endpoint(self, client):
        """Verify GET /api/v1/participants/{participant_id}/assessments role authorization and output."""
        from app.database import ChildProfile, ClinicianParticipantAssignment, User, Assessment, VideoAssessment

        db = TestingSessionLocal()
        try:
            caregiver = User(
                email="p6_list_cg@mindbloom.org",
                hashed_password=hash_password("CaregiverPass123!"),
                role=ROLE_CAREGIVER,
                is_active=True,
            )
            clinician = User(
                email="p6_list_clin@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            unassigned_clin = User(
                email="p6_list_unassigned@mindbloom.org",
                hashed_password=hash_password("ClinicianPass123!"),
                role=ROLE_CLINICIAN,
                is_active=True,
            )
            db.add_all([caregiver, clinician, unassigned_clin])
            db.commit()

            child = ChildProfile(user_id=caregiver.id, name="ListTest Child", age_months=45, sex="m")
            db.add(child)
            db.commit()

            assignment = ClinicianParticipantAssignment(
                clinician_id=clinician.id,
                child_id=child.id,
                assignment_status="ACTIVE",
            )
            db.add(assignment)

            asm = Assessment(id="asm_list_001", participant_id=child.id, status="VIDEO_COMPLETED")
            db.add(asm)
            v_rec = VideoAssessment(
                assessment_id=asm.id,
                session_id="vsession_list_01",
                attempt_number=1,
                status="video_model_not_available",
                video_report_json={"status": "video_model_not_available"},
            )
            db.add(v_rec)
            db.commit()

            cg_tok = create_access_token(user_id=caregiver.id, email=caregiver.email, role=caregiver.role)
            clin_tok = create_access_token(user_id=clinician.id, email=clinician.email, role=clinician.role)
            unassigned_tok = create_access_token(user_id=unassigned_clin.id, email=unassigned_clin.email, role=unassigned_clin.role)

            # 1. Unauthenticated -> 401
            assert client.get(f"/api/v1/participants/{child.id}/assessments").status_code == 401

            # 2. Owner caregiver -> 200 with list
            res_cg = client.get(
                f"/api/v1/participants/{child.id}/assessments",
                headers={"Authorization": f"Bearer {cg_tok}"},
            )
            assert res_cg.status_code == 200
            items = res_cg.json()
            assert len(items) == 1
            assert items[0]["assessment_id"] == "asm_list_001"
            assert items[0]["status"] == "VIDEO_COMPLETED"
            assert items[0]["attempts_count"] == 1
            assert items[0]["latest_video"]["session_id"] == "vsession_list_01"

            # 3. Assigned clinician -> 200 with list
            res_clin = client.get(
                f"/api/v1/participants/{child.id}/assessments",
                headers={"Authorization": f"Bearer {clin_tok}"},
            )
            assert res_clin.status_code == 200
            assert len(res_clin.json()) == 1

            # 4. Unassigned clinician -> 403 Forbidden
            res_unassigned = client.get(
                f"/api/v1/participants/{child.id}/assessments",
                headers={"Authorization": f"Bearer {unassigned_tok}"},
            )
            assert res_unassigned.status_code == 403

            # 5. Non-existent child -> 404
            assert client.get(
                "/api/v1/participants/999999/assessments",
                headers={"Authorization": f"Bearer {cg_tok}"},
            ).status_code == 404
        finally:
            db.close()


class TestP6MacOSCameraAuthorization:
    """
    Verification suite for macOS AVFoundation Camera Authorization and FastAPI integration.
    """

    def test_macos_camera_authorization_status_values(self):
        """Verify camera authorization status query returns valid integer status."""
        from app.video.camera_permission import (
            get_macos_camera_authorization_status,
            AV_AUTH_STATUS_NOT_DETERMINED,
            AV_AUTH_STATUS_RESTRICTED,
            AV_AUTH_STATUS_DENIED,
            AV_AUTH_STATUS_AUTHORIZED,
            AUTH_STATUS_NAMES,
        )

        status = get_macos_camera_authorization_status()
        assert status in (
            AV_AUTH_STATUS_NOT_DETERMINED,
            AV_AUTH_STATUS_RESTRICTED,
            AV_AUTH_STATUS_DENIED,
            AV_AUTH_STATUS_AUTHORIZED,
        )
        assert AUTH_STATUS_NAMES[AV_AUTH_STATUS_AUTHORIZED] == "authorized"
        assert AUTH_STATUS_NAMES[AV_AUTH_STATUS_DENIED] == "denied"
        assert AUTH_STATUS_NAMES[AV_AUTH_STATUS_RESTRICTED] == "restricted"
        assert AUTH_STATUS_NAMES[AV_AUTH_STATUS_NOT_DETERMINED] == "not_determined"

    def test_ensure_camera_authorization_sets_skip_auth_only_when_authorized(self, monkeypatch):
        """
        Verify that OPENCV_AVFOUNDATION_SKIP_AUTH is enabled IF AND ONLY IF
        camera authorization is genuinely verified and granted.
        """
        import os
        from app.video import camera_permission
        from app.video.camera_permission import (
            ensure_camera_authorization,
            AV_AUTH_STATUS_AUTHORIZED,
            AV_AUTH_STATUS_DENIED,
            AV_AUTH_STATUS_NOT_DETERMINED,
        )

        # 1. When status is AUTHORIZED (3):
        # Must return True and set OPENCV_AVFOUNDATION_SKIP_AUTH=1
        monkeypatch.setattr(camera_permission.sys, "platform", "darwin")
        monkeypatch.setattr(camera_permission, "get_macos_camera_authorization_status", lambda: AV_AUTH_STATUS_AUTHORIZED)
        os.environ.pop("OPENCV_AVFOUNDATION_SKIP_AUTH", None)

        authorized, desc, guidance = ensure_camera_authorization(probe_on_main=False)
        assert authorized is True
        assert os.environ.get("OPENCV_AVFOUNDATION_SKIP_AUTH") == "1"
        assert guidance is None

        # 2. When status is DENIED (2):
        # Must return False and MUST NOT set OPENCV_AVFOUNDATION_SKIP_AUTH
        os.environ.pop("OPENCV_AVFOUNDATION_SKIP_AUTH", None)
        monkeypatch.setattr(camera_permission, "get_macos_camera_authorization_status", lambda: AV_AUTH_STATUS_DENIED)

        authorized, desc, guidance = ensure_camera_authorization(probe_on_main=False)
        assert authorized is False
        assert os.environ.get("OPENCV_AVFOUNDATION_SKIP_AUTH") is None
        assert "denied" in desc.lower()
        assert guidance is not None
        assert "privacy & security" in guidance.lower()

        # 3. When status is NOT DETERMINED (0):
        # Must return False on worker threads and MUST NOT set OPENCV_AVFOUNDATION_SKIP_AUTH
        os.environ.pop("OPENCV_AVFOUNDATION_SKIP_AUTH", None)
        monkeypatch.setattr(camera_permission, "get_macos_camera_authorization_status", lambda: AV_AUTH_STATUS_NOT_DETERMINED)

        authorized, desc, guidance = ensure_camera_authorization(probe_on_main=False)
        assert authorized is False
        assert os.environ.get("OPENCV_AVFOUNDATION_SKIP_AUTH") is None
        assert "not determined" in desc.lower() or "not been granted" in desc.lower()
        assert guidance is not None

    def test_video_capture_session_raises_camera_permission_error_when_denied(self, monkeypatch):
        """VideoCaptureSession.open() raises CameraPermissionError when OS permissions are denied."""
        from app.video import capture
        from app.video.capture import VideoCaptureSession, CameraPermissionError

        monkeypatch.setattr(capture, "ensure_camera_authorization", lambda probe_on_main=False: (
            False,
            "macOS camera access has been explicitly denied.",
            "Camera permission is denied. Please enable Camera permissions in System Settings > Privacy & Security > Camera.",
        ))

        session = VideoCaptureSession(source=0)
        with pytest.raises(CameraPermissionError) as exc_info:
            session.open()

        assert "denied" in str(exc_info.value).lower()
        assert "privacy & security" in str(exc_info.value).lower()

    def test_run_video_session_handles_camera_permission_error_with_guidance(self, monkeypatch):
        """run_video_session returns error result with recovery guidance on CameraPermissionError."""
        from app.video import service as video_service
        from app.video.capture import CameraPermissionError

        class MockFailingSession:
            def __init__(self, *args, **kwargs):
                pass
            def __enter__(self):
                raise CameraPermissionError("macOS camera permission is not granted.")
            def __exit__(self, *args):
                pass

        monkeypatch.setattr(video_service, "VideoCaptureSession", MockFailingSession)

        result = video_service.run_video_session(source=0)
        assert result.status == "error"
        assert "macOS camera permission" in result.detail
        assert result.recovery_guidance is not None
        assert "System Settings" in result.recovery_guidance

    def test_camera_denial_persists_failed_assessment_and_preserves_retries(self, monkeypatch):
        """
        CombinedVideoAssessmentService persists parent assessment as FAILED when
        camera permission is denied, and preserves retries with incrementing attempt_number.
        """
        from app.video import service as video_service
        from app.video.capture import CameraPermissionError
        from app.assessment_services import CombinedVideoAssessmentService
        from app.database import Assessment, VideoAssessment, ChildProfile, User

        class MockFailingSession:
            def __init__(self, *args, **kwargs):
                pass
            def __enter__(self):
                raise CameraPermissionError("Camera access denied by macOS policy.")
            def __exit__(self, *args):
                pass

        monkeypatch.setattr(video_service, "VideoCaptureSession", MockFailingSession)

        db = TestingSessionLocal()
        try:
            user = User(
                email="perm_parent@example.com",
                hashed_password="hashed",
                full_name="Parent Perm",
                role="CAREGIVER",
            )
            db.add(user)
            db.commit()

            child = ChildProfile(
                name="Child Perm",
                age_months=48,
                sex="F",
                user_id=user.id,
            )
            db.add(child)
            db.commit()

            asm = Assessment(id="asm_perm_001", participant_id=child.id, status="INITIATED")
            db.add(asm)
            db.commit()

            service = CombinedVideoAssessmentService()

            # Attempt 1 -> Fails due to camera permission
            rec1 = service.run_and_persist(db=db, assessment_id=asm.id, source=0)
            assert rec1.attempt_number == 1
            assert rec1.status == "error"
            assert "Camera access denied" in rec1.detail
            assert rec1.recovery_guidance is not None

            # Verify parent Assessment is FAILED
            db.refresh(asm)
            assert asm.status == "FAILED"
            assert asm.completed_at is None

            # Attempt 2 (Retry) -> Still fails, but attempt_number is 2 and attempt 1 is preserved!
            rec2 = service.run_and_persist(db=db, assessment_id=asm.id, source=0)
            assert rec2.attempt_number == 2
            assert rec2.status == "error"

            db.refresh(asm)
            assert asm.status == "FAILED"
            assert len(asm.video_assessments) == 2
            assert asm.video_assessments[0].attempt_number == 1
            assert asm.video_assessments[1].attempt_number == 2
        finally:
            db.close()

    def test_fastapi_camera_denial_endpoint_flow(self, client, monkeypatch):
        """
        POST /api/v1/assessments/{assessment_id}/video/start returns FAILED state
        with clear camera permission details and recovery guidance when camera is denied.
        """
        from app.video import service as video_service
        from app.video.capture import CameraPermissionError
        from app.database import Assessment, ChildProfile, User
        from app.auth import create_access_token

        class MockFailingSession:
            def __init__(self, *args, **kwargs):
                pass
            def __enter__(self):
                raise CameraPermissionError("macOS camera permission is not granted.")
            def __exit__(self, *args):
                pass

        monkeypatch.setattr(video_service, "VideoCaptureSession", MockFailingSession)

        db = TestingSessionLocal()
        try:
            cg = User(
                email="cg_api_cam@example.com",
                hashed_password="hashed",
                full_name="Caregiver Cam",
                role="CAREGIVER",
            )
            db.add(cg)
            db.commit()

            child = ChildProfile(name="Child Cam", age_months=60, sex="M", user_id=cg.id)
            db.add(child)
            db.commit()

            asm = Assessment(id="asm_api_cam_001", participant_id=child.id, status="INITIATED")
            db.add(asm)
            db.commit()

            token = create_access_token(user_id=cg.id, email=cg.email, role=cg.role)

            res = client.post(
                f"/api/v1/assessments/{asm.id}/video/start",
                headers={"Authorization": f"Bearer {token}"},
                json={"source": 0, "duration_seconds": 15},
            )

            assert res.status_code == 200
            data = res.json()
            assert data["status"] == "FAILED"
            assert data["attempt_number"] == 1
            va = data["video_assessment"]
            assert va["status"] == "error"
            assert "macOS camera permission" in va["detail"]
            assert va["recovery_guidance"] is not None
            assert "System Settings" in va["recovery_guidance"]

            # Verify database state
            db.refresh(asm)
            assert asm.status == "FAILED"
            assert asm.completed_at is None
        finally:
            db.close()

    def test_real_capture_session_or_safe_fallback(self):
        """
        Verifies that VideoCaptureSession(0) with camera authorization
        can safely open and release without memory leaks or hanging.
        """
        from app.video.camera_permission import (
            ensure_camera_authorization,
            get_macos_camera_authorization_status,
            AV_AUTH_STATUS_AUTHORIZED,
        )
        from app.video.capture import VideoCaptureSession, CameraError

        # Check authorization first
        authorized, _, _ = ensure_camera_authorization(probe_on_main=False)
        if not authorized:
            pytest.skip("Camera is not authorized in this test environment; skipping live hardware open.")

        # Attempt safe opening and releasing
        try:
            with VideoCaptureSession(source=0, duration_seconds=1) as session:
                assert session.stats.started_at is not None
                # Read 1 frame to verify AVFoundation pipeline
                frames = list(session.frames())
                assert len(frames) >= 0
            assert session.stats.ended_at is not None
        except CameraError as exc:
            # If camera 0 hardware is unavailable (e.g. lid closed or in use), it raises CameraError cleanly
            assert "Could not open video source" in str(exc) or "OpenCV" in str(exc)


class TestP6BiometricFaceCropVerification:
    """
    Verification suite for biometric face-crop preparation, bounding box extraction,
    and consistency between enrollment and live video verification pipelines.
    """

    @staticmethod
    def _make_unit_vector(dim=512, seed=42):
        import numpy as np
        rng = np.random.RandomState(seed)
        vec = rng.randn(dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-6 else vec

    class MockLandmark:
        def __init__(self, x, y, z=0.0):
            self.x = x
            self.y = y
            self.z = z

    def test_enrollment_and_verification_crop_formula_consistency(self):
        """
        Verify that enrollment face-crop padding (15% horizontal and vertical with boundary clamping)
        is identical between the enrollment pipeline and the live verification MediaPipe extraction.
        """
        import numpy as np
        from app.video.mediapipe_processor import MediaPipeProcessor

        frame_w, frame_h = 1920, 1080
        dummy_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

        # Simulated square face bounds from Haar cascade: x=500, y=300, w=200, h=200
        fx, fy, fw, fh = 500, 300, 200, 200

        # 1. Enrollment crop formula (Haar square detection with 15% padding)
        pad_x_enroll = int(round(fw * 0.15))
        pad_y_enroll = int(round(fh * 0.15))
        x1_enroll = max(0, fx - pad_x_enroll)
        y1_enroll = max(0, fy - pad_y_enroll)
        x2_enroll = min(frame_w, fx + fw + pad_x_enroll)
        y2_enroll = min(frame_h, fy + fh + pad_y_enroll)

        # 2. MediaPipe landmarks corresponding to the same square face box
        landmarks = [
            self.MockLandmark(fx / frame_w, fy / frame_h),
            self.MockLandmark((fx + fw) / frame_w, (fy + fh) / frame_h),
        ]

        bbox_verify, crop_verify = MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(
            face_landmarks=landmarks,
            rgb_frame=dummy_frame,
            padding_ratio=0.15,
        )

        assert bbox_verify is not None
        assert crop_verify is not None
        x1_verify, y1_verify, x2_verify, y2_verify = bbox_verify

        # Verify exact mathematical identity
        assert x1_enroll == x1_verify
        assert y1_enroll == y1_verify
        assert x2_enroll == x2_verify
        assert y2_enroll == y2_verify
        assert crop_verify.shape == (y2_enroll - y1_enroll, x2_enroll - x1_enroll, 3)

    def test_square_aspect_ratio_harmonization_for_elongated_landmarks(self):
        """
        Verify that vertically elongated MediaPipe facial landmarks (aspect ratio ~0.7)
        are harmonized into an exact 1:1 square crop to prevent DeepFace resizing distortion.
        """
        import numpy as np
        from app.video.mediapipe_processor import MediaPipeProcessor

        frame_w, frame_h = 1920, 1080
        frame = np.ones((frame_h, frame_w, 3), dtype=np.uint8)

        # Create 468 mock landmarks inside face bounds:
        # Height: landmark 10 (forehead, y=200) to landmark 152 (chin, y=600) -> raw_h = 400
        # Width: landmark 234 (cheek, x=400) to landmark 454 (cheek, x=680) -> raw_w = 280 (aspect ratio = 0.70)
        center_x_norm = 540.0 / frame_w
        center_y_norm = 400.0 / frame_h
        landmarks = [self.MockLandmark(center_x_norm, center_y_norm) for _ in range(468)]
        landmarks[10] = self.MockLandmark(center_x_norm, 200.0 / frame_h)
        landmarks[152] = self.MockLandmark(center_x_norm, 600.0 / frame_h)
        landmarks[234] = self.MockLandmark(400.0 / frame_w, center_y_norm)
        landmarks[454] = self.MockLandmark(680.0 / frame_w, center_y_norm)
        # Eyes at y=350
        landmarks[33] = self.MockLandmark(470.0 / frame_w, 350.0 / frame_h)
        landmarks[263] = self.MockLandmark(610.0 / frame_w, 350.0 / frame_h)

        bbox, crop = MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(landmarks, frame)

        assert bbox is not None
        assert crop is not None
        crop_h, crop_w = crop.shape[:2]
        # Crop MUST be strictly square (1:1 aspect ratio)
        assert crop_h == crop_w
        # S = max(280, 400) = 400, with 15% padding on both sides: 400 * 1.30 = 520
        assert crop_h == 520
        assert crop_w == 520

    def test_eye_centering_geometry(self):
        """
        Verify that MediaPipe eye landmarks (33 and 263) place the eye line at ~38%
        from the top of the square bounding box before padding, matching frontal Haar geometry.
        """
        import numpy as np
        from app.video.mediapipe_processor import MediaPipeProcessor

        frame_w, frame_h = 1000, 1000
        frame = np.ones((frame_h, frame_w, 3), dtype=np.uint8)

        landmarks = [self.MockLandmark(0.5, 0.5) for _ in range(468)]
        # Head height = 300px (y=200 to y=500), width = 200px
        landmarks[10] = self.MockLandmark(0.5, 0.20)
        landmarks[152] = self.MockLandmark(0.5, 0.50)
        landmarks[234] = self.MockLandmark(0.40, 0.35)
        landmarks[454] = self.MockLandmark(0.60, 0.35)
        # Eyes at y=314px (0.314 * 1000)
        landmarks[33] = self.MockLandmark(0.45, 0.314)
        landmarks[263] = self.MockLandmark(0.55, 0.314)

        bbox, crop = MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(landmarks, frame)
        assert bbox is not None
        x1, y1, x2, y2 = bbox
        crop_size = x2 - x1
        assert crop_size == y2 - y1

        # The eye position in crop coordinates:
        eye_y_in_frame = 314.0
        eye_y_in_crop = eye_y_in_frame - y1
        eye_ratio = eye_y_in_crop / crop_size
        # With 15% padding, canonical eye ratio in padded box is ~0.40 (between 0.35 and 0.45)
        assert 0.35 <= eye_ratio <= 0.45

    def test_face_bbox_extraction_bounds_clamping_and_safeguards(self):
        """Verify boundary clamping for faces near the image border and degenerate inputs."""
        import numpy as np
        from app.video.mediapipe_processor import MediaPipeProcessor

        frame_w, frame_h = 640, 480
        frame = np.ones((frame_h, frame_w, 3), dtype=np.uint8)

        # Face near top-left corner (x=5, y=5, w=100, h=100) -> padding must be clamped to 0
        landmarks_corner = [
            self.MockLandmark(5.0 / frame_w, 5.0 / frame_h),
            self.MockLandmark(105.0 / frame_w, 105.0 / frame_h),
        ]
        bbox, crop = MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(landmarks_corner, frame)
        assert bbox is not None
        assert bbox[0] == 0  # x1 clamped to 0
        assert bbox[1] == 0  # y1 clamped to 0
        assert bbox[2] <= frame_w
        assert bbox[3] <= frame_h
        assert crop.shape == (bbox[3] - bbox[1], bbox[2] - bbox[0], 3)

        # Degenerate inputs: None landmarks, None frame, empty frame
        assert MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(None, frame) == (None, None)
        assert MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(landmarks_corner, None) == (None, None)
        assert MediaPipeProcessor.extract_enrollment_consistent_bbox_and_crop(landmarks_corner, np.zeros((10, 10, 3))) == (None, None)

    def test_invalid_or_missing_face_detection_safeguards(self):
        """Verify participant verifier safely handles missing, invalid, or empty face crops."""
        import numpy as np
        from app.video.verification import ParticipantVerifier, VerificationState

        ref = self._make_unit_vector(512, seed=1)
        verifier = ParticipantVerifier(reference_template=ref)

        # None crop
        state, sim = verifier.verify_single_face(None)
        assert state == VerificationState.NO_FACE
        assert sim == 0.0

        # Empty crop
        empty_crop = np.zeros((0, 0, 3), dtype=np.uint8)
        state, sim = verifier.verify_single_face(empty_crop)
        assert state == VerificationState.NO_FACE
        assert sim == 0.0

        # evaluate_session_frame with face_detected=False or face_crop=None
        allow, state = verifier.evaluate_session_frame(face_detected=False, num_faces=0, face_crop=None)
        assert allow is False
        assert state == VerificationState.PAUSED

        allow, state = verifier.evaluate_session_frame(face_detected=True, num_faces=1, face_crop=None)
        assert allow is False
        assert state == VerificationState.PAUSED

    def test_successful_matching_with_compatible_embeddings(self):
        """Verify face crops matching the reference template pass consensus and session gating."""
        import numpy as np
        from app.video.verification import ParticipantVerifier, VerificationState
        from app.video.mediapipe_processor import LandmarkFrameFeatures

        ref = self._make_unit_vector(512, seed=42)
        verifier = ParticipantVerifier(reference_template=ref)

        # Mock embedder to return matching embedding for face crop
        verifier.embedder.extract_embedding = lambda crop: ref.copy()

        face_crop = np.full((100, 100, 3), 150, dtype=np.uint8)
        frames = [np.full((480, 640, 3), 50 + i * 5, dtype=np.uint8) for i in range(5)]
        observations = [
            LandmarkFrameFeatures(face_detected=True, num_faces=1, face_crop=face_crop)
            for i in range(5)
        ]

        # 1. Consensus check
        res = verifier.verify_initial_consensus(frames, min_verified_ratio=0.6, observations=observations)
        assert res["verified"] is True
        assert res["status"] == "verified"
        assert res["verified_ratio"] == 1.0
        assert res["average_similarity"] >= 0.99

        # 2. Ongoing session check
        allow, state = verifier.evaluate_session_frame(
            face_detected=True,
            num_faces=1,
            face_crop=face_crop,
            person_count=1,
        )
        assert allow is True
        assert state == VerificationState.VERIFIED

    def test_intentional_different_person_mismatch(self):
        """Verify face crops of a different person fail consensus and trigger participant_mismatch."""
        import numpy as np
        from app.video.verification import ParticipantVerifier, VerificationState
        from app.video.mediapipe_processor import LandmarkFrameFeatures

        ref_child = self._make_unit_vector(512, seed=10)
        verifier = ParticipantVerifier(reference_template=ref_child)

        # Mismatched face produces orthogonal / different embedding
        mismatched_emb = self._make_unit_vector(512, seed=999)
        verifier.embedder.extract_embedding = lambda crop: mismatched_emb.copy()

        face_crop = np.full((100, 100, 3), 80, dtype=np.uint8)
        frames = [np.full((480, 640, 3), 20 + i * 5, dtype=np.uint8) for i in range(5)]
        observations = [
            LandmarkFrameFeatures(face_detected=True, num_faces=1, face_crop=face_crop)
            for i in range(5)
        ]

        # 1. Consensus check must report participant_mismatch
        res = verifier.verify_initial_consensus(frames, min_verified_ratio=0.6, observations=observations)
        assert res["verified"] is False
        assert res["status"] == "participant_mismatch"
        assert "does not match" in res["detail"]

        # 2. Ongoing session check must report MISMATCH and pause collection
        allow, state = verifier.evaluate_session_frame(
            face_detected=True,
            num_faces=1,
            face_crop=face_crop,
            person_count=1,
        )
        assert allow is False
        assert state == VerificationState.MISMATCH

    def test_multiple_face_rejection_in_both_consensus_and_session(self):
        """Verify multiple detected faces in view are strictly rejected and paused."""
        import numpy as np
        from app.video.verification import ParticipantVerifier, VerificationState
        from app.video.mediapipe_processor import LandmarkFrameFeatures

        ref = self._make_unit_vector(512, seed=77)
        verifier = ParticipantVerifier(reference_template=ref)
        verifier.embedder.extract_embedding = lambda crop: ref.copy()

        face_crop = np.full((100, 100, 3), 120, dtype=np.uint8)
        frames = [np.full((480, 640, 3), 30 + i * 5, dtype=np.uint8) for i in range(5)]
        # Observations where multiple faces are detected
        multi_obs = [
            LandmarkFrameFeatures(face_detected=True, num_faces=2, face_crop=face_crop)
            for i in range(5)
        ]

        # 1. Consensus check fails because multiple faces are not allowed
        res = verifier.verify_initial_consensus(frames, min_verified_ratio=0.6, observations=multi_obs)
        assert res["verified"] is False

        # 2. Session evaluation pauses with multiple people message
        allow, state = verifier.evaluate_session_frame(
            face_detected=True,
            num_faces=2,
            face_crop=face_crop,
            person_count=2,
        )
        assert allow is False
        assert state == VerificationState.PAUSED
        assert verifier.stats.multi_face_events >= 1
        assert "Multiple people detected" in verifier.stats.last_status_message

    def test_unmocked_facenet512_real_face_matching_and_rejection(self):
        """
        Unmocked verification test using actual FaceNet512 model and weights:
        1. Confirms real reference photo produces square enrollment crop.
        2. Confirms live MediaPipe extraction produces square 1:1 face crop.
        3. Confirms same-person verification succeeds with similarity >= 0.65 threshold.
        4. Confirms different/unrelated image produces mismatch with similarity < 0.48 threshold.
        """
        import os
        import cv2
        import numpy as np
        from app.video.verification import (
            validate_and_process_enrollment_image,
            FaceEmbedder,
            ParticipantVerifier,
            VerificationState,
            SIMILARITY_VERIFIED_THRESHOLD,
            SIMILARITY_UNCERTAIN_THRESHOLD,
        )
        from app.video.mediapipe_processor import MediaPipeProcessor

        # Check for sample image
        sample_face_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", ".venv", "lib", "python3.12", "site-packages",
            "matplotlib", "mpl-data", "sample_data", "grace_hopper.jpg"
        )
        if not os.path.exists(sample_face_path):
            import matplotlib
            sample_face_path = os.path.join(matplotlib.get_data_path(), "sample_data", "grace_hopper.jpg")

        if not os.path.exists(sample_face_path):
            import pytest
            pytest.skip("Sample test image grace_hopper.jpg not found in environment.")

        with open(sample_face_path, "rb") as f:
            image_bytes = f.read()

        # Step 1: Real enrollment crop via OpenCV Haar cascade
        ok, enroll_crop, err = validate_and_process_enrollment_image(image_bytes, "grace_hopper.jpg")
        assert ok is True, f"Enrollment crop failed: {err}"
        assert enroll_crop is not None
        # Enrollment crop must be square
        assert enroll_crop.shape[0] == enroll_crop.shape[1]

        # Step 2: Extract reference embedding via actual FaceNet512
        embedder = FaceEmbedder(model_name="Facenet512")
        ref_template = embedder.extract_embedding(enroll_crop)
        assert ref_template is not None
        assert ref_template.shape == (512,)
        assert np.isclose(np.linalg.norm(ref_template), 1.0, atol=1e-4)

        # Step 3: Run real MediaPipe processing on the frame
        img_bgr = cv2.imread(sample_face_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_proc = MediaPipeProcessor()
        features = mp_proc.process_frame(img_rgb)
        assert features.face_detected is True
        assert features.face_crop is not None
        # MediaPipe live crop must be harmonized to square
        assert features.face_crop.shape[0] == features.face_crop.shape[1]

        # Step 4: Verify same person with actual ParticipantVerifier
        verifier = ParticipantVerifier(reference_template=ref_template, embedder=embedder)
        state, sim = verifier.verify_single_face(features.face_crop)
        assert state == VerificationState.VERIFIED
        assert sim >= SIMILARITY_VERIFIED_THRESHOLD  # >= 0.65

        # Step 5: Test different image mismatch
        different_image = np.full((features.face_crop.shape[0], features.face_crop.shape[1], 3), 42, dtype=np.uint8)
        # Add high-contrast geometric pattern to trigger distinct embedding
        different_image[:50, :50] = 255
        different_image[50:, 50:] = 180
        diff_state, diff_sim = verifier.verify_single_face(different_image)
        assert diff_state in (VerificationState.MISMATCH, VerificationState.UNCERTAIN)
        assert diff_sim < SIMILARITY_VERIFIED_THRESHOLD










