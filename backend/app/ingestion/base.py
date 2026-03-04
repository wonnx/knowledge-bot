"""Base ingester abstract class for data source plugins.

All data source ingesters must inherit from BaseIngester
and implement the required methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """Represents a document fetched from an external data source.

    Attributes:
        content: The text content of the document.
        metadata: Additional metadata (source URL, author, etc.).
        doc_id: Unique identifier for the document within its source.
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = ""


class BaseIngester(ABC):
    """Abstract base class for data source ingesters.

    Subclasses must implement fetch_documents and get_last_sync_cursor
    to enable incremental synchronization from external data sources.
    """

    @abstractmethod
    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch documents from the data source.

        Args:
            since: Optional cursor/timestamp for incremental sync.
                If None, performs a full sync.

        Returns:
            List of documents fetched from the source.
        """
        ...

    @abstractmethod
    async def get_last_sync_cursor(self) -> str | None:
        """Return the cursor for the last successful sync.

        Returns:
            Sync cursor string, or None if no previous sync exists.
        """
        ...
