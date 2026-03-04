"""SQLAlchemy base class and common mixins.

Provides the declarative base, UUID primary key mixin, and timestamp mixin
used by all ORM models in the application.
"""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """SQLAlchemy declarative base class for all ORM models."""

    pass


class UUIDPrimaryKeyMixin:
    """Mixin that adds a UUID primary key column.

    Attributes:
        id: UUID primary key, auto-generated on insert.
    """

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )


class TimestampMixin:
    """Mixin that adds created_at and updated_at timestamp columns.

    Attributes:
        created_at: Timestamp set automatically on row creation.
        updated_at: Timestamp set automatically on row creation and updated
            on every modification.
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
