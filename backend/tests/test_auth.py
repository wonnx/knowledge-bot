"""Tests for authentication utilities.

Tests JWT token creation/validation, mock Google OAuth verification,
and user management functions.
"""

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    GoogleUserInfo,
    create_access_token,
    create_refresh_token,
    create_token_pair,
    decode_access_token,
    decode_refresh_token,
    find_or_create_user,
    login_with_google,
    verify_google_token,
)
from app.models.user import User, UserRole


class TestJWTTokens:
    """Tests for JWT token creation and validation."""

    def test_create_and_decode_access_token(self) -> None:
        """Access token should encode claims and decode successfully."""
        data = {"sub": "user-123", "email": "test@example.com", "role": "user"}
        token = create_access_token(data)

        payload = decode_access_token(token)
        assert payload is not None
        assert payload["sub"] == "user-123"
        assert payload["email"] == "test@example.com"
        assert payload["role"] == "user"
        assert payload["type"] == "access"

    def test_decode_invalid_token_returns_none(self) -> None:
        """Invalid token should return None instead of raising."""
        result = decode_access_token("invalid-token-string")
        assert result is None

    def test_decode_empty_token_returns_none(self) -> None:
        """Empty token should return None."""
        result = decode_access_token("")
        assert result is None

    def test_create_and_decode_refresh_token(self) -> None:
        """Refresh token should encode sub claim and decode successfully."""
        data = {"sub": "user-456"}
        token = create_refresh_token(data)

        payload = decode_refresh_token(token)
        assert payload is not None
        assert payload["sub"] == "user-456"
        assert payload["type"] == "refresh"

    def test_decode_refresh_token_rejects_access_token(self) -> None:
        """decode_refresh_token should reject an access token."""
        data = {"sub": "user-123"}
        access_token = create_access_token(data)

        result = decode_refresh_token(access_token)
        assert result is None

    def test_decode_access_token_rejects_refresh_token(self) -> None:
        """decode_access_token should reject a refresh token."""
        data = {"sub": "user-123"}
        refresh_token = create_refresh_token(data)

        result = decode_access_token(refresh_token)
        assert result is None

    def test_create_token_pair(self, sample_user: User) -> None:
        """create_token_pair should return both access and refresh tokens."""
        pair = create_token_pair(sample_user)

        assert pair.token_type == "bearer"
        assert pair.access_token
        assert pair.refresh_token

        # Verify access token contents
        access_payload = decode_access_token(pair.access_token)
        assert access_payload is not None
        assert access_payload["sub"] == str(sample_user.id)
        assert access_payload["email"] == sample_user.email
        assert access_payload["role"] == "user"

        # Verify refresh token contents
        refresh_payload = decode_refresh_token(pair.refresh_token)
        assert refresh_payload is not None
        assert refresh_payload["sub"] == str(sample_user.id)


class TestGoogleOAuth:
    """Tests for mock Google OAuth token verification."""

    @pytest.mark.asyncio
    async def test_verify_mock_token_with_email(self) -> None:
        """Mock token with 'mock-{email}' format should extract user info."""
        info = await verify_google_token("mock-john.doe@company.com")

        assert isinstance(info, GoogleUserInfo)
        assert info.email == "john.doe@company.com"
        assert info.sub == "google-john.doe@company.com"
        assert info.name == "John Doe"
        assert info.picture is not None

    @pytest.mark.asyncio
    async def test_verify_mock_token_default(self) -> None:
        """Any non-mock-prefixed token should return default mock user."""
        info = await verify_google_token("some-real-looking-token")

        assert info.email == "user@example.com"
        assert info.sub == "google-mock-user-12345"
        assert info.name == "Mock User"

    @pytest.mark.asyncio
    async def test_verify_empty_token_raises(self) -> None:
        """Empty token should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid Google ID token"):
            await verify_google_token("")

    @pytest.mark.asyncio
    async def test_verify_whitespace_token_raises(self) -> None:
        """Whitespace-only token should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid Google ID token"):
            await verify_google_token("   ")


class TestFindOrCreateUser:
    """Tests for the find_or_create_user function."""

    @pytest.mark.asyncio
    async def test_create_new_user(self, db_session: AsyncSession) -> None:
        """Should create a new user when Google ID is not found."""
        google_info = GoogleUserInfo(
            sub="google-new-user-999",
            email="newuser@example.com",
            name="New User",
            picture="https://example.com/new.png",
        )

        user = await find_or_create_user(db_session, google_info)
        await db_session.commit()

        assert user.email == "newuser@example.com"
        assert user.name == "New User"
        assert user.google_id == "google-new-user-999"
        assert user.role == UserRole.USER
        assert user.avatar_url == "https://example.com/new.png"

    @pytest.mark.asyncio
    async def test_find_existing_user(
        self, db_session: AsyncSession, sample_user: User
    ) -> None:
        """Should return existing user when Google ID matches."""
        google_info = GoogleUserInfo(
            sub=sample_user.google_id,
            email=sample_user.email,
            name="Updated Name",
            picture="https://example.com/updated.png",
        )

        user = await find_or_create_user(db_session, google_info)

        assert user.id == sample_user.id
        assert user.name == "Updated Name"  # Name should be updated
        assert user.avatar_url == "https://example.com/updated.png"

    @pytest.mark.asyncio
    async def test_find_existing_user_preserves_role(
        self, db_session: AsyncSession, admin_user: User
    ) -> None:
        """Should preserve the user's existing role when found."""
        google_info = GoogleUserInfo(
            sub=admin_user.google_id,
            email=admin_user.email,
            name=admin_user.name,
        )

        user = await find_or_create_user(db_session, google_info)

        assert user.role == UserRole.ADMIN


class TestLoginWithGoogle:
    """Tests for the login_with_google flow."""

    @pytest.mark.asyncio
    async def test_login_creates_user_and_returns_tokens(
        self, db_session: AsyncSession
    ) -> None:
        """Login should create user if not exists and return token pair."""
        pair = await login_with_google(db_session, "mock-login@company.com")
        await db_session.commit()

        assert pair.access_token
        assert pair.refresh_token
        assert pair.token_type == "bearer"

        # Verify user was created in DB
        stmt = select(User).where(User.email == "login@company.com")
        result = await db_session.execute(stmt)
        user = result.scalar_one_or_none()
        assert user is not None
        assert user.google_id == "google-login@company.com"

    @pytest.mark.asyncio
    async def test_login_existing_user_returns_tokens(
        self, db_session: AsyncSession, sample_user: User
    ) -> None:
        """Login with existing user's Google ID should return valid tokens."""
        # Create a mock token that produces the sample user's Google ID
        google_info = GoogleUserInfo(
            sub=sample_user.google_id,
            email=sample_user.email,
            name=sample_user.name,
        )
        # Directly test find_or_create + token pair
        user = await find_or_create_user(db_session, google_info)
        pair = create_token_pair(user)

        access_payload = decode_access_token(pair.access_token)
        assert access_payload is not None
        assert access_payload["sub"] == str(sample_user.id)

    @pytest.mark.asyncio
    async def test_login_invalid_token_raises(self, db_session: AsyncSession) -> None:
        """Login with invalid token should raise ValueError."""
        with pytest.raises(ValueError):
            await login_with_google(db_session, "")
