"""User ORM model.

Defines the database model for application users
authenticated via Google OAuth.
"""

import enum
from typing import TYPE_CHECKING

from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation


class UserRole(str, enum.Enum):
    """Enumeration of user roles.

    Attributes:
        ADMIN: Administrator with full access to source management and sync.
        USER: Regular user with chat and search access.
    """

    ADMIN = "admin"
    USER = "user"


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """User account model.

    Represents an application user authenticated via Google OAuth 2.0.

    Attributes:
        id: UUID primary key.
        email: Unique email address.
        name: Display name.
        role: User role (admin or user).
        google_id: Unique Google account identifier.
        avatar_url: URL to the user's profile picture.
        created_at: Timestamp of account creation.
        updated_at: Timestamp of last account update.
        conversations: List of conversations owned by this user.
    """

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(
        String(320), unique=True, nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        default=UserRole.USER,
        nullable=False,
    )
    google_id: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )
    avatar_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)

    # Relationships
    conversations: Mapped[list["Conversation"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, email={self.email!r}, role={self.role.value})>"
