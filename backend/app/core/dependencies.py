"""FastAPI dependency injection functions.

Provides dependencies for database sessions, current user authentication,
and role-based access control.
"""

from collections.abc import AsyncGenerator

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import decode_access_token
from app.db import async_session_factory

security = HTTPBearer(auto_error=False)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Provide an async database session.

    Yields an AsyncSession that is automatically committed on success
    or rolled back on error, then closed.

    Yields:
        An async SQLAlchemy session.
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict | None:
    """Extract and validate the current user from the JWT token.

    Args:
        credentials: HTTP Bearer credentials from the request.

    Returns:
        User payload from the token, or None if no token provided.

    Raises:
        HTTPException: If token is provided but invalid.
    """
    if credentials is None:
        return None

    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


async def require_admin(
    current_user: dict | None = Depends(get_current_user),
) -> dict:
    """Require that the current user has admin role.

    Args:
        current_user: The authenticated user payload.

    Returns:
        The admin user payload.

    Raises:
        HTTPException: If user is not authenticated or not an admin.
    """
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user
