"""Sync log ORM model.

Defines the database model for tracking data source
synchronization history and status.
"""

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Integer, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.source import DataSource


class SyncStatus(str, enum.Enum):
    """Enumeration of synchronization statuses.

    Attributes:
        RUNNING: Sync is currently in progress.
        COMPLETED: Sync finished successfully.
        FAILED: Sync encountered an error and stopped.
    """

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SyncLog(UUIDPrimaryKeyMixin, Base):
    """Synchronization log model.

    Records each synchronization attempt for a data source,
    tracking its status, timing, and results.

    Attributes:
        id: UUID primary key.
        source_id: Foreign key referencing the data source.
        status: Current status of the sync operation.
        started_at: Timestamp when the sync started.
        finished_at: Timestamp when the sync completed or failed.
        documents_count: Number of documents processed during sync.
        error: Error message if the sync failed.
        created_at: Timestamp of log entry creation.
        source: The data source being synced.
    """

    __tablename__ = "sync_logs"

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("data_sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[SyncStatus] = mapped_column(
        nullable=False,
        default=SyncStatus.RUNNING,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=None,
    )
    documents_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    source: Mapped["DataSource"] = relationship(
        back_populates="sync_logs",
    )

    def __repr__(self) -> str:
        return (
            f"<SyncLog(id={self.id}, source_id={self.source_id}, "
            f"status={self.status.value})>"
        )
