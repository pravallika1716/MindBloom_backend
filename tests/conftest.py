"""
Pytest configuration for MindBloom backend tests.

Sets test isolation environment variables BEFORE any application modules are
imported so that `app.database` and `app.main` never connect to or initialize
the real development database (`mindbloom.db`).
"""

import hashlib
import os
from pathlib import Path
import pytest

# Force test environment and isolated in-memory database before importing app.*
os.environ["MINDBLOOM_TESTING"] = "1"
os.environ["MINDBLOOM_ENV"] = "test"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ.setdefault(
    "MINDBLOOM_SECRET_KEY",
    "test-only-ephemeral-secret-key-at-least-32-bytes-long",
)
os.environ.setdefault(
    "MINDBLOOM_ADMIN_KEY",
    "test-only-admin-provisioning-key-32-bytes",
)

BACKEND_ROOT = Path(__file__).resolve().parent.parent
REAL_DEV_DB_PATH = BACKEND_ROOT / "mindbloom.db"


@pytest.fixture(autouse=True)
def _reset_rate_limiter_between_tests():
    """Ensure in-memory rate-limit buckets are reset before each test."""
    from app.auth import reset_rate_limiter

    reset_rate_limiter()
    yield
    reset_rate_limiter()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="session", autouse=True)
def verify_real_database_isolation():
    """Ensure the real development database is never modified during pytest runs."""
    import app.database as db_module

    assert "mindbloom.db" not in str(db_module.engine.url), (
        f"Test suite bound to real development database URL: {db_module.engine.url}"
    )
    assert not db_module.should_initialize_database(), (
        "should_initialize_database() must be False during test execution"
    )

    pre_exists = REAL_DEV_DB_PATH.exists()
    pre_hash = _file_sha256(REAL_DEV_DB_PATH) if pre_exists else None
    pre_size = REAL_DEV_DB_PATH.stat().st_size if pre_exists else None

    yield

    post_exists = REAL_DEV_DB_PATH.exists()
    assert post_exists == pre_exists, (
        "Real development database existence changed during test suite execution!"
    )
    if pre_exists:
        post_hash = _file_sha256(REAL_DEV_DB_PATH)
        post_size = REAL_DEV_DB_PATH.stat().st_size
        assert post_size == pre_size, (
            f"mindbloom.db size changed during tests: {pre_size} -> {post_size}"
        )
        assert post_hash == pre_hash, (
            f"mindbloom.db SHA-256 checksum changed during tests: {pre_hash} -> {post_hash}"
        )
