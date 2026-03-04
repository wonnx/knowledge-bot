"""Authentication utilities for Google OAuth and JWT token management.

Provides mock Google OAuth token verification, JWT access/refresh token
generation and validation, and login helper functions.
"""

from datetime import datetime, timedelta, timezone
from typing import Any

from jose import JWTError, jwt
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.user import User, UserRole

# Refresh token expiration (7 days)
REFRESH_TOKEN_EXPIRE_DAYS = 7


class GoogleUserInfo(BaseModel):
    """User information returned from Google OAuth token verification.

    Attributes:
        sub: Google unique user identifier.
        email: User's email address.
        name: User's display name.
        picture: URL to the user's profile picture.
    """

    sub: str
    email: str
    name: str
    picture: str | None = None


class TokenPair(BaseModel):
    """Pair of access and refresh tokens.

    Attributes:
        access_token: JWT access token for API authentication.
        refresh_token: JWT refresh token for obtaining new access tokens.
        token_type: Token type (always "bearer").
    """

    access_token: str
    refresh_token: str
    token_type: str = "bearer"


async def verify_google_token(id_token: str) -> GoogleUserInfo:
    """Verify a Google OAuth ID token and extract user information.

    This is a mock implementation that simulates Google token verification.
    In production, this would call Google's tokeninfo endpoint or use
    the google-auth library to verify the token cryptographically.

    Args:
        id_token: The Google OAuth ID token string.

    Returns:
        GoogleUserInfo with the user's Google profile data.

    Raises:
        ValueError: If the token is invalid or empty.
    """
    if not id_token or not id_token.strip():
        raise ValueError("Invalid Google ID token")

    # Mock implementation: parse token as "mock-{email}" or return default
    if id_token.startswith("mock-"):
        email = id_token[5:]  # strip "mock-" prefix
        name = email.split("@")[0].replace(".", " ").title()
        return GoogleUserInfo(
            sub=f"google-{email}",
            email=email,
            name=name,
            picture=f"https://ui-avatars.com/api/?name={name}",
        )

    # Default mock user for any other token
    return GoogleUserInfo(
        sub="google-mock-user-12345",
        email="user@example.com",
        name="Mock User",
        picture="https://ui-avatars.com/api/?name=Mock+User",
    )


def create_access_token(
    data: dict[str, Any],
    expires_delta: timedelta | None = None,
) -> str:
    """Create a JWT access token.

    Args:
        data: Claims to encode in the token.
        expires_delta: Optional custom expiration time.

    Returns:
        Encoded JWT token string.
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.jwt_expire_minutes)
    )
    to_encode.update({"exp": expire, "type": "access"})
    return jwt.encode(to_encode, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_refresh_token(
    data: dict[str, Any],
    expires_delta: timedelta | None = None,
) -> str:
    """Create a JWT refresh token with a longer expiration.

    Args:
        data: Claims to encode in the token (typically just user ID).
        expires_delta: Optional custom expiration time.

    Returns:
        Encoded JWT refresh token string.
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    )
    to_encode.update({"exp": expire, "type": "refresh"})
    return jwt.encode(to_encode, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict[str, Any] | None:
    """Decode and validate a JWT access token.

    Args:
        token: JWT token string to decode.

    Returns:
        Decoded token payload, or None if invalid.
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
        # Accept both access tokens and tokens without a type (backward compat)
        token_type = payload.get("type")
        if token_type is not None and token_type != "access":
            return None
        return payload
    except JWTError:
        return None


def decode_refresh_token(token: str) -> dict[str, Any] | None:
    """Decode and validate a JWT refresh token.

    Args:
        token: JWT refresh token string to decode.

    Returns:
        Decoded token payload, or None if invalid or not a refresh token.
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
        if payload.get("type") != "refresh":
            return None
        return payload
    except JWTError:
        return None


def create_token_pair(user: User) -> TokenPair:
    """Create an access/refresh token pair for a user.

    Args:
        user: The User model instance.

    Returns:
        TokenPair containing access and refresh tokens.
    """
    token_data = {
        "sub": str(user.id),
        "email": user.email,
        "role": user.role.value if isinstance(user.role, UserRole) else user.role,
    }
    return TokenPair(
        access_token=create_access_token(token_data),
        refresh_token=create_refresh_token({"sub": str(user.id)}),
    )


async def find_or_create_user(
    db: AsyncSession,
    google_info: GoogleUserInfo,
) -> User:
    """Find an existing user by Google ID, or create a new one.

    Args:
        db: Async database session.
        google_info: User information from Google OAuth.

    Returns:
        The existing or newly created User instance.
    """
    stmt = select(User).where(User.google_id == google_info.sub)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if user is not None:
        # Update profile information in case it changed
        user.name = google_info.name
        if google_info.picture:
            user.avatar_url = google_info.picture
        await db.flush()
        return user

    # Create new user
    user = User(
        email=google_info.email,
        name=google_info.name,
        google_id=google_info.sub,
        avatar_url=google_info.picture,
        role=UserRole.USER,
    )
    db.add(user)
    await db.flush()
    return user


async def login_with_google(
    db: AsyncSession,
    id_token: str,
) -> TokenPair:
    """Authenticate a user via Google OAuth and return JWT tokens.

    Verifies the Google ID token, finds or creates the user in the database,
    and returns a pair of access and refresh tokens.

    Args:
        db: Async database session.
        id_token: Google OAuth ID token.

    Returns:
        TokenPair with access and refresh tokens.

    Raises:
        ValueError: If the Google token is invalid.
    """
    google_info = await verify_google_token(id_token)
    user = await find_or_create_user(db, google_info)
    return create_token_pair(user)
