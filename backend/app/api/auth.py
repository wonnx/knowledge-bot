"""Authentication API endpoints for Google OAuth and JWT token management.

Handles user login via Google OAuth ID tokens and JWT token refresh.
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import GoogleLoginRequest, RefreshRequest, TokenResponse
from app.core.auth import (
    create_token_pair,
    decode_refresh_token,
    login_with_google,
)
from app.core.dependencies import get_db
from app.models.user import User

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/google", response_model=TokenResponse)
async def google_login(
    request: GoogleLoginRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate a user via Google OAuth and return JWT tokens.

    Verifies the Google ID token, finds or creates the user in the database,
    and returns a pair of access and refresh tokens.

    Args:
        request: Google login request containing the ID token.
        db: Async database session.

    Returns:
        TokenResponse with access and refresh JWT tokens.

    Raises:
        HTTPException: If the Google token is invalid.
    """
    try:
        token_pair = await login_with_google(db, request.id_token)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
        )

    return TokenResponse(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        token_type=token_pair.token_type,
    )


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(
    request: RefreshRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Refresh JWT tokens using a valid refresh token.

    Decodes the refresh token, looks up the user, and issues a new
    pair of access and refresh tokens.

    Args:
        request: Refresh request containing the refresh token.
        db: Async database session.

    Returns:
        TokenResponse with new access and refresh JWT tokens.

    Raises:
        HTTPException: If the refresh token is invalid or the user is not found.
    """
    payload = decode_refresh_token(request.refresh_token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token",
        )

    user_id_str = payload.get("sub")
    if user_id_str is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token payload",
        )

    try:
        user_id = uuid.UUID(user_id_str)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token payload",
        )

    from sqlalchemy import select

    stmt = select(User).where(User.id == user_id)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    new_pair = create_token_pair(user)
    return TokenResponse(
        access_token=new_pair.access_token,
        refresh_token=new_pair.refresh_token,
        token_type=new_pair.token_type,
    )
