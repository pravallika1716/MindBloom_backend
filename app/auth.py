
"""
app/auth.py

Secure Authentication, Password Hashing, Session Management, and
Resource-Level Authorization for MindBloom.

Features:
- Argon2id password hashing for new passwords.
- Legacy PBKDF2-HMAC-SHA256 password verification.
- Password hash upgrade detection.
- Cryptographically signed HS256 bearer tokens.
- Token expiration and revocation.
- Database-backed revoked-token checks.
- Resource-level authorization preventing IDOR.
"""

from __future__ import annotations

from collections import deque
import base64
import datetime
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time

from typing import Optional, Dict, Any, Deque, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import (
    VerifyMismatchError,
    VerificationError,
    InvalidHashError,
)

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from app.database import (
    get_db,
    User,
    ChildProfile,
    RevokedToken,
    ClinicianParticipantAssignment,
    RefreshTokenSession,
)


logger = logging.getLogger(__name__)


# ============================================================================
# SECURITY CONFIGURATION
# ============================================================================

_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)
_DEV_SECRET_WARNED = False


def get_secret_key() -> str:
    """
    Resolve the HMAC-SHA256 signing key from the environment.

    - Whenever `MINDBLOOM_SECRET_KEY` is explicitly configured in any
      environment, it must be at least 32 characters long.
    - Production (`MINDBLOOM_ENV=production`) strictly requires
      `MINDBLOOM_SECRET_KEY` (>= 32 chars) and raises RuntimeError otherwise.
    - Non-production environments use `MINDBLOOM_SECRET_KEY` when configured,
      or fall back to an ephemeral per-process CSPRNG secret (never a static
      hardcoded secret).
    """
    global _DEV_SECRET_WARNED
    env_mode = os.environ.get("MINDBLOOM_ENV", "development").lower()
    configured = os.environ.get("MINDBLOOM_SECRET_KEY", "").strip()

    if configured:
        if len(configured) < 32:
            raise RuntimeError(
                "MINDBLOOM_SECRET_KEY must be at least 32 characters long when configured."
            )
        return configured

    if env_mode == "production":
        raise RuntimeError(
            "MINDBLOOM_SECRET_KEY must be configured with at least 32 characters in production."
        )

    if not _DEV_SECRET_WARNED:
        logger.warning(
            "MINDBLOOM_SECRET_KEY is not set; using an ephemeral per-process secret for local development."
        )
        _DEV_SECRET_WARNED = True
    return _EPHEMERAL_DEV_SECRET


SECRET_KEY = get_secret_key()


def get_jwt_issuer() -> str:
    """Resolve the expected JWT issuer (`iss`) claim from the environment."""
    return os.environ.get("MINDBLOOM_JWT_ISSUER", "mindbloom-api").strip() or "mindbloom-api"


def get_jwt_audience() -> str:
    """Resolve the expected JWT audience (`aud`) claim from the environment."""
    return os.environ.get("MINDBLOOM_JWT_AUDIENCE", "mindbloom-client").strip() or "mindbloom-client"


JWT_ISSUER = get_jwt_issuer()
JWT_AUDIENCE = get_jwt_audience()


TOKEN_EXPIRATION_SECONDS = int(
    os.environ.get("MINDBLOOM_TOKEN_EXPIRE_SECONDS", 900)
)

REFRESH_TOKEN_EXPIRATION_SECONDS = int(
    os.environ.get("MINDBLOOM_REFRESH_TOKEN_EXPIRE_SECONDS", 7 * 86400)
)

PBKDF2_ITERATIONS = int(
    os.environ.get("MINDBLOOM_PBKDF2_ITERATIONS", 100000)
)

ROLE_CAREGIVER = "CAREGIVER"
ROLE_CLINICIAN = "CLINICIAN"
ROLE_ADMIN = "ADMIN"
VALID_ROLES = {ROLE_CAREGIVER, ROLE_CLINICIAN, ROLE_ADMIN}

oauth2_scheme = HTTPBearer(auto_error=False)

_TOKEN_BLACKLIST: Dict[str, float] = {}


# ============================================================================
# IN-MEMORY SLIDING-WINDOW RATE LIMITER
# ============================================================================
# NOTE ON PRODUCTION & MULTI-WORKER LIMITATIONS:
# This rate limiter stores request timestamps in process-local memory.
# It is suitable for single-process deployments and local/integration security
# hardening, but it does NOT provide distributed rate limiting across multiple
# Uvicorn/Gunicorn workers or multi-node deployments. Production deployments
# running multiple workers should enforce rate limits via a shared store
# (e.g., Redis) or an upstream reverse proxy / API gateway.

class _InMemoryRateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Tuple[float, Deque[float]]] = {}

    def check(self, key: str, max_requests: int, window_seconds: float) -> Optional[int]:
        """Return None if allowed, or retry_after seconds if rate limit is exceeded."""
        now = time.monotonic()
        window = float(window_seconds)
        with self._lock:
            # Prune expired timestamps using each bucket's own configured window duration
            empty_keys = []
            for bucket_key, (bucket_window, bucket_dq) in self._buckets.items():
                bucket_cutoff = now - bucket_window
                while bucket_dq and bucket_dq[0] <= bucket_cutoff:
                    bucket_dq.popleft()
                if not bucket_dq:
                    empty_keys.append(bucket_key)
            for bucket_key in empty_keys:
                self._buckets.pop(bucket_key, None)

            entry = self._buckets.get(key)
            if entry is None:
                dq: Deque[float] = deque()
                self._buckets[key] = (window, dq)
            else:
                _, dq = entry
                self._buckets[key] = (window, dq)
                key_cutoff = now - window
                while dq and dq[0] <= key_cutoff:
                    dq.popleft()

            if len(dq) >= max_requests:
                if not dq:
                    self._buckets.pop(key, None)
                    return 1
                retry_after = max(1, int(window - (now - dq[0])) + 1)
                return retry_after
            dq.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_rate_limiter = _InMemoryRateLimiter()


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit counters (used for deterministic test isolation)."""
    _rate_limiter.reset()


def rate_limit(bucket: str, max_requests: int = 20, window_seconds: int = 60):
    """FastAPI dependency enforcing per-IP, per-bucket sliding-window rate limits."""
    def _dependency(request: Request) -> None:
        client_host = (request.client.host if request.client else None) or "unknown"
        key = f"{bucket}:{client_host}"
        retry_after = _rate_limiter.check(key, max_requests=max_requests, window_seconds=window_seconds)
        if retry_after is not None:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please slow down and try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency


# ============================================================================
# ARGON2ID PASSWORD HASHING
# ============================================================================

_password_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    """
    Hash a password using Argon2id.

    New accounts use Argon2id.
    Existing PBKDF2 hashes remain supported through verify_password().
    """

    if not password or len(password) < 6:
        raise ValueError(
            "Password must be at least 6 characters long."
        )

    return _password_hasher.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str
) -> bool:
    """
    Verify Argon2id and legacy PBKDF2 password hashes.

    This maintains compatibility with existing user accounts.
    """

    if not plain_password or not hashed_password:
        return False

    # --------------------------------------------------------
    # ARGON2ID VERIFICATION
    # --------------------------------------------------------

    if hashed_password.startswith("$argon2id$"):

        try:
            return _password_hasher.verify(
                hashed_password,
                plain_password
            )

        except (
            VerifyMismatchError,
            VerificationError,
            InvalidHashError,
        ):
            return False

    # --------------------------------------------------------
    # LEGACY PBKDF2 VERIFICATION
    # --------------------------------------------------------

    parts = hashed_password.split("$")

    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False

    try:
        iterations = int(parts[1])
        salt = parts[2]
        expected_hash = parts[3]

        if iterations <= 0:
            return False

        dk = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations
        )

        return hmac.compare_digest(
            dk.hex(),
            expected_hash
        )

    except (ValueError, TypeError):
        return False


def password_needs_rehash(hashed_password: str) -> bool:
    """
    Determine whether a password hash needs upgrading.

    Legacy PBKDF2 hashes always require upgrading.
    Argon2id hashes are checked against current parameters.
    """

    if not hashed_password.startswith("$argon2id$"):
        return True

    try:
        return _password_hasher.check_needs_rehash(
            hashed_password
        )

    except (VerificationError, InvalidHashError):
        return True


# ============================================================================
# TOKEN MANAGEMENT
# ============================================================================

def _cleanup_blacklist() -> None:
    """Remove expired tokens from the in-memory blacklist."""

    now = time.time()

    expired = [
        token_hash
        for token_hash, expiry in _TOKEN_BLACKLIST.items()
        if expiry <= now
    ]

    for token_hash in expired:
        _TOKEN_BLACKLIST.pop(token_hash, None)


def _b64url_encode(data: bytes) -> str:
    """Encode bytes using URL-safe Base64 without padding."""

    return (
        base64.urlsafe_b64encode(data)
        .rstrip(b"=")
        .decode("utf-8")
    )


def _b64url_decode(data_str: str) -> bytes:
    """Decode URL-safe Base64."""

    padding = "=" * ((4 - len(data_str) % 4) % 4)

    return base64.urlsafe_b64decode(
        (data_str + padding).encode("utf-8")
    )


# ============================================================================
# ACCESS TOKEN CREATION
# ============================================================================

def create_access_token(
    user_id: int,
    email: str,
    role: str = ROLE_CAREGIVER,
    expires_in_seconds: Optional[int] = None
) -> str:
    """
    Generate an HS256 signed access token with role claims.

    Retains existing token format with backward-compatible defaults.
    """

    now = time.time()

    ttl = (
        TOKEN_EXPIRATION_SECONDS
        if expires_in_seconds is None
        else expires_in_seconds
    )

    exp = now + ttl

    header = {
        "alg": "HS256",
        "typ": "JWT"
    }

    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role if role in VALID_ROLES else ROLE_CAREGIVER,
        "token_type": "access",
        "iss": get_jwt_issuer(),
        "aud": get_jwt_audience(),
        "iat": int(now),
        "exp": int(exp),
        "jti": secrets.token_hex(16),
    }

    hdr_b64 = _b64url_encode(
        json.dumps(
            header,
            separators=(",", ":")
        ).encode("utf-8")
    )

    payload_b64 = _b64url_encode(
        json.dumps(
            payload,
            separators=(",", ":")
        ).encode("utf-8")
    )

    signing_input = (
        f"{hdr_b64}.{payload_b64}".encode("utf-8")
    )

    secret_key = get_secret_key()
    signature = hmac.new(
        secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256
    ).digest()

    sig_b64 = _b64url_encode(signature)

    return f"{hdr_b64}.{payload_b64}.{sig_b64}"


# ============================================================================
# ACCESS TOKEN VALIDATION
# ============================================================================

def decode_access_token(
    token: str,
    db: Optional[Session] = None
) -> Dict[str, Any]:
    """
    Validate token structure, signature, expiration and revocation.
    """

    _cleanup_blacklist()

    if not isinstance(token, str) or not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # --------------------------------------------------------
    # CHECK REVOCATION
    # --------------------------------------------------------

    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    if token_hash in _TOKEN_BLACKLIST:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if db is not None:

        revoked = db.query(RevokedToken).filter(
            RevokedToken.token_hash == token_hash,
            RevokedToken.expires_at > time.time(),
        ).first()

        if revoked:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has been revoked.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    # --------------------------------------------------------
    # CHECK TOKEN STRUCTURE
    # --------------------------------------------------------

    parts = token.split(".")

    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token structure.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    hdr_b64, payload_b64, sig_b64 = parts

    # --------------------------------------------------------
    # VERIFY SIGNATURE
    # --------------------------------------------------------

    signing_input = (
        f"{hdr_b64}.{payload_b64}".encode("utf-8")
    )

    secret_key = get_secret_key()
    expected_sig = hmac.new(
        secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256
    ).digest()

    try:
        actual_sig = _b64url_decode(sig_b64)

    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not hmac.compare_digest(
        actual_sig,
        expected_sig
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # --------------------------------------------------------
    # VALIDATE HEADER AND PAYLOAD
    # --------------------------------------------------------

    try:
        header = json.loads(
            _b64url_decode(hdr_b64).decode("utf-8")
        )

        payload = json.loads(
            _b64url_decode(payload_b64).decode("utf-8")
        )

    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token algorithm.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # --------------------------------------------------------
    # CHECK EXPIRATION
    # --------------------------------------------------------

    exp = payload.get("exp")

    if (
        not isinstance(exp, (int, float))
        or isinstance(exp, bool)
        or time.time() >= exp
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # --------------------------------------------------------
    # VALIDATE ISSUER, AUDIENCE, TOKEN TYPE & ROLE CLAIM
    # --------------------------------------------------------

    expected_issuer = get_jwt_issuer()
    if payload.get("iss") != expected_issuer:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing token issuer.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expected_audience = get_jwt_audience()
    if payload.get("aud") != expected_audience:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing token audience.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_type = payload.get("token_type")
    if token_type is not None and token_type != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type: expected access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    role = payload.get("role")
    if role is not None and role not in VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid role claim in token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return payload


# ============================================================================
# TOKEN REVOCATION
# ============================================================================

def revoke_token(
    token: str,
    db: Optional[Session] = None
) -> None:
    """
    Revoke an access token using its SHA-256 hash.

    Revocation is stored in memory and, when a database session
    is supplied, persisted in the database.
    """

    try:
        payload = decode_access_token(token)

        exp = payload.get(
            "exp",
            time.time() + 3600
        )

        token_hash = hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

        _TOKEN_BLACKLIST[token_hash] = float(exp)

        if db is not None:

            db.merge(
                RevokedToken(
                    token_hash=token_hash,
                    expires_at=float(exp)
                )
            )

            db.commit()

    except HTTPException:
        # Already invalid or expired tokens need no further action.
        pass


# ============================================================================
# FASTAPI AUTHENTICATION DEPENDENCY
# ============================================================================

def get_current_user(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(
        oauth2_scheme
    ),
    db: Session = Depends(get_db),
) -> User:
    """
    Extract and validate the authenticated user from Bearer credentials.
    """

    if not auth or not auth.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(
        auth.credentials,
        db=db
    )

    user_id_str = payload.get("sub")

    if not user_id_str:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token subject missing.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user_id = int(user_id_str)

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user identification in token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.query(User).filter(
        User.id == user_id
    ).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not getattr(user, "is_active", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated.",
        )

    return user


def get_current_access_token(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(
        oauth2_scheme
    ),
    db: Session = Depends(get_db),
) -> str:
    """
    Extract and validate the Bearer access token using the existing
    authentication flow. Rejects refresh tokens, expired/revoked tokens,
    and tokens belonging to nonexistent or deactivated users.
    """
    if not auth or not auth.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    get_current_user(auth=auth, db=db)
    return auth.credentials


# ============================================================================
# REFRESH TOKEN SESSIONS AND ROTATION
# ============================================================================

def create_refresh_token(
    user_id: int,
    db: Session,
    family_id: Optional[str] = None,
    expires_in_seconds: Optional[int] = None,
) -> str:
    """
    Generate an HS256 signed refresh token and persist its tracking session.
    """
    now = time.time()
    ttl = (
        REFRESH_TOKEN_EXPIRATION_SECONDS
        if expires_in_seconds is None
        else expires_in_seconds
    )
    exp = now + ttl
    jti = secrets.token_hex(16)
    assigned_family_id = family_id or secrets.token_hex(16)

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": str(user_id),
        "jti": jti,
        "family_id": assigned_family_id,
        "token_type": "refresh",
        "iss": get_jwt_issuer(),
        "aud": get_jwt_audience(),
        "iat": int(now),
        "exp": int(exp),
    }

    secret_key = get_secret_key()
    hdr_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{hdr_b64}.{payload_b64}".encode("utf-8")
    signature = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(signature)

    token_str = f"{hdr_b64}.{payload_b64}.{sig_b64}"
    token_hash = hashlib.sha256(token_str.encode("utf-8")).hexdigest()

    session_record = RefreshTokenSession(
        user_id=user_id,
        jti=jti,
        token_hash=token_hash,
        family_id=assigned_family_id,
        expires_at=datetime.datetime.utcfromtimestamp(exp),
        created_at=datetime.datetime.utcnow(),
    )
    db.add(session_record)
    db.commit()

    return token_str


def rotate_refresh_token(
    refresh_token: str,
    db: Session,
) -> Dict[str, Any]:
    """
    Rotate a refresh token, issuing a new access token and rotating the session.
    Detects reuse: revokes the entire token family if reuse is detected.
    """
    if not refresh_token or not isinstance(refresh_token, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    secret_key = get_secret_key()

    try:
        parts = refresh_token.split(".")
        if len(parts) != 3:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token structure.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        hdr_b64, payload_b64, sig_b64 = parts
        signing_input = f"{hdr_b64}.{payload_b64}".encode("utf-8")
        expected_sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token signature.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        header = json.loads(_b64url_decode(hdr_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise exc
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed refresh token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token algorithm.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not isinstance(payload, dict) or payload.get("token_type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type: expected refresh token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expected_issuer = get_jwt_issuer()
    if payload.get("iss") != expected_issuer:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing refresh token issuer.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    expected_audience = get_jwt_audience()
    if payload.get("aud") != expected_audience:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing refresh token audience.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()
    session = db.query(RefreshTokenSession).filter(
        RefreshTokenSession.token_hash == token_hash
    ).first()

    if not session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token session not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Reuse detection: if this session is already revoked or replaced, revoke the entire family!
    if session.revoked_at is not None or session.replaced_by_jti is not None:
        logger.warning(
            "Refresh token reuse detected for family %s, user %s. Revoking entire token family.",
            session.family_id,
            session.user_id,
        )
        db.query(RefreshTokenSession).filter(
            RefreshTokenSession.family_id == session.family_id,
            RefreshTokenSession.revoked_at.is_(None)
        ).update({"revoked_at": datetime.datetime.utcnow()}, synchronize_session=False)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token reuse detected. All sessions in this chain have been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Expiration check (both JWT exp claim and persisted DB session expiry)
    jwt_exp = payload.get("exp")
    if (
        not isinstance(jwt_exp, (int, float))
        or isinstance(jwt_exp, bool)
        or time.time() >= jwt_exp
        or session.expires_at < datetime.datetime.utcnow()
    ):
        session.revoked_at = datetime.datetime.utcnow()
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if str(session.user_id) != str(payload.get("sub")):
        session.revoked_at = datetime.datetime.utcnow()
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token subject mismatch.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.query(User).filter(User.id == session.user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not getattr(user, "is_active", True):
        revoke_all_user_refresh_sessions(user.id, db)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated.",
        )

    # Mark current session replaced and revoked
    new_jti = secrets.token_hex(16)
    session.replaced_by_jti = new_jti
    session.revoked_at = datetime.datetime.utcnow()

    # Create new rotated refresh token with the SAME family_id
    now = time.time()
    exp = now + REFRESH_TOKEN_EXPIRATION_SECONDS
    new_header = {"alg": "HS256", "typ": "JWT"}
    new_payload = {
        "sub": str(user.id),
        "jti": new_jti,
        "family_id": session.family_id,
        "token_type": "refresh",
        "iss": expected_issuer,
        "aud": expected_audience,
        "iat": int(now),
        "exp": int(exp),
    }

    n_hdr_b64 = _b64url_encode(json.dumps(new_header, separators=(",", ":")).encode("utf-8"))
    n_pld_b64 = _b64url_encode(json.dumps(new_payload, separators=(",", ":")).encode("utf-8"))
    n_sign_in = f"{n_hdr_b64}.{n_pld_b64}".encode("utf-8")
    n_sig = hmac.new(secret_key.encode("utf-8"), n_sign_in, hashlib.sha256).digest()
    n_sig_b64 = _b64url_encode(n_sig)
    new_refresh_token_str = f"{n_hdr_b64}.{n_pld_b64}.{n_sig_b64}"
    new_token_hash = hashlib.sha256(new_refresh_token_str.encode("utf-8")).hexdigest()

    new_session_record = RefreshTokenSession(
        user_id=user.id,
        jti=new_jti,
        token_hash=new_token_hash,
        family_id=session.family_id,
        expires_at=datetime.datetime.utcfromtimestamp(exp),
        created_at=datetime.datetime.utcnow(),
    )
    db.add(new_session_record)
    db.commit()

    new_access_token = create_access_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
    )

    return {
        "access_token": new_access_token,
        "refresh_token": new_refresh_token_str,
        "token_type": "bearer",
        "expires_in": TOKEN_EXPIRATION_SECONDS,
        "user_id": user.id,
        "email": user.email,
        "role": user.role,
        "full_name": getattr(user, "full_name", None),
        "last_login_at": (
            user.last_login_at.isoformat()
            if getattr(user, "last_login_at", None) is not None
            else None
        ),
    }


def revoke_refresh_session(
    refresh_token: str,
    db: Session,
    user_id: Optional[int] = None,
) -> bool:
    """
    Revoke a refresh token session and all active sessions in its family.
    When `user_id` is supplied, verifies the session belongs to that user.
    """
    if not refresh_token or not isinstance(refresh_token, str):
        return False
    token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()
    session = db.query(RefreshTokenSession).filter(
        RefreshTokenSession.token_hash == token_hash
    ).first()
    if not session:
        return False
    if user_id is not None and session.user_id != user_id:
        logger.warning(
            "User %s attempted to revoke refresh session owned by user %s",
            user_id,
            session.user_id,
        )
        return False

    now = datetime.datetime.utcnow()
    session.revoked_at = now
    db.query(RefreshTokenSession).filter(
        RefreshTokenSession.family_id == session.family_id,
        RefreshTokenSession.revoked_at.is_(None),
    ).update({"revoked_at": now}, synchronize_session=False)
    db.commit()
    return True


def revoke_all_user_refresh_sessions(user_id: int, db: Session) -> int:
    """Revoke all active refresh token sessions belonging to a user."""
    now = datetime.datetime.utcnow()
    updated = (
        db.query(RefreshTokenSession)
        .filter(
            RefreshTokenSession.user_id == user_id,
            RefreshTokenSession.revoked_at.is_(None),
        )
        .update({"revoked_at": now}, synchronize_session=False)
    )
    db.commit()
    return int(updated or 0)


# ============================================================================
# ROLE-BASED ACCESS CONTROL GUARDS
# ============================================================================

def require_roles(*allowed_roles: str):
    """
    Dependency factory to enforce role-based access control.
    """
    def role_dependency(
        current_user: User = Depends(get_current_user),
    ) -> User:
        if current_user.role not in allowed_roles:
            logger.warning(
                "Access denied: User %s (role: %s) requested endpoint requiring %s",
                current_user.id,
                current_user.role,
                allowed_roles,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access forbidden: requires one of {list(allowed_roles)} roles.",
            )
        return current_user

    return role_dependency


def require_admin_or_provision_key(
    request: Request,
    auth: Optional[HTTPAuthorizationCredentials] = Depends(
        oauth2_scheme
    ),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """
    Enforce administrative authorization for protected clinician provisioning.

    Allows EITHER:
    - Header 'X-MindBloom-Admin-Key' matching configured 'MINDBLOOM_ADMIN_KEY'
      verified via constant-time hmac.compare_digest, OR
    - An authenticated, active user with ROLE_ADMIN via Bearer access token.

    Rejects caregivers, clinicians, inactive users, refresh tokens, and invalid keys.
    """
    admin_key = request.headers.get("X-MindBloom-Admin-Key")
    configured_admin_key = os.environ.get("MINDBLOOM_ADMIN_KEY", "").strip() or None

    if admin_key and configured_admin_key and hmac.compare_digest(admin_key, configured_admin_key):
        return None

    token = (
        auth.credentials
        if isinstance(auth, HTTPAuthorizationCredentials) and auth.credentials
        else None
    )
    if not token:
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ", 1)[1].strip()

    if token:
        try:
            caller = get_current_user(
                auth=HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
                db=db,
            )
            if caller and getattr(caller, "is_active", True) and caller.role == ROLE_ADMIN:
                return caller
        except Exception:
            pass

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Forbidden: protected clinician provisioning requires administrative authorization.",
    )


# ============================================================================
# RESOURCE-LEVEL AUTHORIZATION GUARDS (IDOR & CLINICIAN ASSIGNMENT)
# ============================================================================

def verify_child_ownership(
    child_id: int,
    current_user: User,
    db: Session,
) -> ChildProfile:
    """
    Ensure the requested child profile belongs to or is assigned to the user.

    - Caregivers: Must directly own the child profile (`child.user_id == current_user.id`).
    - Clinicians: Must have an explicit assignment in `ClinicianParticipantAssignment`.
    - Admins: Have administrative access across participants.
    - 404 if child does not exist.
    - 403 if unauthorized.
    """

    child = db.query(ChildProfile).filter(
        ChildProfile.id == child_id
    ).first()

    if not child:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Child profile {child_id} not found."
        )

    # 1. Administrator access
    if current_user.role == ROLE_ADMIN:
        return child

    # 2. Clinician explicit assignment check (strictly requires ACTIVE assignment)
    if current_user.role == ROLE_CLINICIAN:
        assignment = db.query(ClinicianParticipantAssignment).filter(
            ClinicianParticipantAssignment.clinician_id == current_user.id,
            ClinicianParticipantAssignment.child_id == child.id,
            ClinicianParticipantAssignment.assignment_status == "ACTIVE",
        ).first()

        if assignment:
            return child

    # 3. Caregiver direct ownership
    elif current_user.role == ROLE_CAREGIVER and child.user_id == current_user.id:
        return child

    logger.warning(
        "Access denied: User %s (role: %s) attempted to access ChildProfile %s owned by User %s",
        current_user.id,
        current_user.role,
        child.id,
        child.user_id
    )

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Not authorized to access or modify this child profile."
    )


def verify_child_caregiver_or_admin(
    child_id: int,
    current_user: User,
    db: Session,
) -> ChildProfile:
    """
    Strictly require that the caller is the owning CAREGIVER or an ADMIN.

    Used for destructive or consent-bound operations (profile deletion,
    biometric enrollment/replacement, and biometric erasure) that an assigned
    clinician must NOT be allowed to perform.
    """
    child = db.query(ChildProfile).filter(
        ChildProfile.id == child_id
    ).first()

    if not child:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Child profile {child_id} not found."
        )

    if current_user.role == ROLE_ADMIN:
        return child

    if current_user.role == ROLE_CAREGIVER and child.user_id == current_user.id:
        return child

    logger.warning(
        "Privilege violation: User %s (role: %s) attempted caregiver/admin-only action on ChildProfile %s",
        current_user.id,
        current_user.role,
        child.id,
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Only the owning caregiver or an administrator may perform this action.",
    )


def get_authorized_child(
    child_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChildProfile:
    """
    FastAPI dependency resolving `child_id` as a path parameter and returning
    the authorized `ChildProfile` via `verify_child_ownership`.
    Permits the owning caregiver, an actively assigned clinician, or an admin.
    """
    return verify_child_ownership(child_id=child_id, current_user=current_user, db=db)


def get_caregiver_or_admin_child(
    child_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChildProfile:
    """
    FastAPI dependency resolving `child_id` as a path parameter and returning
    the authorized `ChildProfile` via `verify_child_caregiver_or_admin`.
    Strictly permits the owning caregiver or an admin; assigned clinicians are rejected.
    """
    return verify_child_caregiver_or_admin(child_id=child_id, current_user=current_user, db=db)
