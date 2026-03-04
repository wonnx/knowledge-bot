"""Data source ORM model.

Defines the database model for external data source configurations
(Confluence, Jira, Slack, GitHub).
"""

import enum
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, Boolean, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.sync_log import SyncLog


class SourceType(str, enum.Enum):
    """Enumeration of supported data source types.

    Attributes:
        CONFLUENCE: Atlassian Confluence wiki.
        JIRA: Atlassian Jira issue tracker.
        SLACK: Slack messaging platform.
        GITHUB: GitHub code repository.
    """

    CONFLUENCE = "confluence"
    JIRA = "jira"
    SLACK = "slack"
    GITHUB = "github"


class DataSource(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Data source configuration model.

    Represents an external data source that can be synced
    to populate the knowledge base.

    Attributes:
        id: UUID primary key.
        name: Human-readable name for this data source.
        source_type: Type of the data source (confluence, jira, etc.).
        config: JSON configuration specific to the source type.
        enabled: Whether this source is active for synchronization.
        last_synced_at: Timestamp of the last successful sync.
        created_at: Timestamp of source creation.
        updated_at: Timestamp of last source update.
        sync_logs: List of synchronization logs for this source.
    """

    __tablename__ = "data_sources"

    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[SourceType] = mapped_column(nullable=False)
    config: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    last_synced_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=None,
    )

    # Relationships
    sync_logs: Mapped[list["SyncLog"]] = relationship(
        back_populates="source",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="SyncLog.created_at.desc()",
    )

    def __repr__(self) -> str:
        return (
            f"<DataSource(id={self.id}, name={self.name!r}, "
            f"type={self.source_type.value})>"
        )
