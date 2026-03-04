"""Shared test fixtures for the test suite.

Provides database session fixtures using an in-memory SQLite database,
and common test data factories.
"""

import uuid

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.models.base import Base
from app.models.user import User, UserRole


@pytest_asyncio.fixture
async def async_engine():
    """Create an in-memory SQLite async engine for testing.

    Yields:
        The async engine instance. Tables are created before and
        dropped after each test.
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(async_engine) -> AsyncSession:
    """Provide an async database session for testing.

    Uses the in-memory SQLite engine. The session is rolled back
    after each test to ensure test isolation.

    Args:
        async_engine: The test async engine fixture.

    Yields:
        An async SQLAlchemy session.
    """
    session_factory = async_sessionmaker(
        async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        yield session


@pytest.fixture
def sample_user_id() -> uuid.UUID:
    """Provide a deterministic UUID for test users.

    Returns:
        A fixed UUID for use in tests.
    """
    return uuid.UUID("12345678-1234-5678-1234-567812345678")


@pytest_asyncio.fixture
async def sample_user(db_session: AsyncSession, sample_user_id: uuid.UUID) -> User:
    """Create and persist a sample user in the test database.

    Args:
        db_session: The test database session.
        sample_user_id: The deterministic user UUID.

    Returns:
        The persisted User instance.
    """
    user = User(
        id=sample_user_id,
        email="testuser@example.com",
        name="Test User",
        google_id="google-test-12345",
        role=UserRole.USER,
        avatar_url="https://example.com/avatar.png",
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user


@pytest_asyncio.fixture
async def admin_user(db_session: AsyncSession) -> User:
    """Create and persist an admin user in the test database.

    Args:
        db_session: The test database session.

    Returns:
        The persisted admin User instance.
    """
    user = User(
        id=uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        email="admin@example.com",
        name="Admin User",
        google_id="google-admin-12345",
        role=UserRole.ADMIN,
        avatar_url="https://example.com/admin-avatar.png",
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user
