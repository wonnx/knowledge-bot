"""Base ingester abstract class for data source plugins.

All data source ingesters must inherit from BaseIngester
and implement the required methods. The base class provides
the sync orchestration pipeline: fetch -> chunk -> embed -> upsert.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.ingestion.chunker import DocumentChunker
    from app.ingestion.embedder import DocumentEmbedder
    from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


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


@dataclass
class SyncResult:
    """Result of a sync operation.

    Attributes:
        documents_fetched: Number of documents fetched from the source.
        chunks_created: Number of chunks produced after splitting.
        vectors_upserted: Number of vectors upserted to the vector store.
        errors: List of error messages encountered during sync.
        started_at: Timestamp when the sync started.
        finished_at: Timestamp when the sync completed.
    """

    documents_fetched: int = 0
    chunks_created: int = 0
    vectors_upserted: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def success(self) -> bool:
        """Return True if the sync completed without errors."""
        return len(self.errors) == 0


class BaseIngester(ABC):
    """Abstract base class for data source ingesters.

    Subclasses must implement fetch_documents and get_last_sync_cursor
    to enable incremental synchronization from external data sources.
    The sync() method orchestrates the full pipeline:
    fetch -> chunk -> embed -> upsert.

    Attributes:
        source_type: String identifier for the data source type.
        collection_name: Name of the vector store collection for this source.
        chunker: Document chunker instance.
        embedder: Document embedder instance.
        vector_store: Vector store service instance.
    """

    def __init__(
        self,
        source_type: str,
        collection_name: str,
        chunker: DocumentChunker | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        """Initialize the base ingester with pipeline components.

        Args:
            source_type: String identifier for the data source type.
            collection_name: Name of the vector store collection.
            chunker: Document chunker instance. Creates default if None.
            embedder: Document embedder instance. Creates default if None.
            vector_store: Vector store service. Creates default if None.
        """
        from app.ingestion.chunker import DocumentChunker as _Chunker
        from app.ingestion.embedder import DocumentEmbedder as _Embedder
        from app.services.vector_store import VectorStoreService as _VectorStore

        self.source_type = source_type
        self.collection_name = collection_name
        self.chunker = chunker or _Chunker()
        self.embedder = embedder or _Embedder()
        self.vector_store = vector_store or _VectorStore(mock=True)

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

    async def sync(self, since: str | None = None) -> SyncResult:
        """Run the full sync pipeline: fetch -> chunk -> embed -> upsert.

        Orchestrates the ingestion process by fetching documents from the
        source, chunking them, generating embeddings, and upserting the
        vectors into the vector store collection.

        Args:
            since: Optional cursor/timestamp for incremental sync.
                If None, uses get_last_sync_cursor() to determine the
                starting point.

        Returns:
            SyncResult with statistics about the sync operation.
        """
        result = SyncResult(started_at=datetime.now(timezone.utc))

        try:
            # Determine sync cursor
            cursor = since or await self.get_last_sync_cursor()
            logger.info(
                "Starting sync for source_type=%s, collection=%s, cursor=%s",
                self.source_type,
                self.collection_name,
                cursor,
            )

            # Step 1: Fetch documents
            documents = await self.fetch_documents(since=cursor)
            result.documents_fetched = len(documents)
            logger.info(
                "Fetched %d documents from %s",
                len(documents),
                self.source_type,
            )

            if not documents:
                logger.info("No documents to process, sync complete.")
                result.finished_at = datetime.now(timezone.utc)
                return result

            # Step 2: Chunk documents
            all_chunks: list[Document] = []
            for doc in documents:
                try:
                    chunks = self.chunker.split(doc)
                    all_chunks.extend(chunks)
                except Exception as e:
                    error_msg = f"Failed to chunk document {doc.doc_id}: {e}"
                    logger.error(error_msg)
                    result.errors.append(error_msg)

            result.chunks_created = len(all_chunks)
            logger.info(
                "Created %d chunks from %d documents",
                len(all_chunks),
                len(documents),
            )

            if not all_chunks:
                logger.warning("No chunks produced, sync complete.")
                result.finished_at = datetime.now(timezone.utc)
                return result

            # Step 3: Generate embeddings
            try:
                embeddings = await self.embedder.embed(all_chunks)
            except Exception as e:
                error_msg = f"Failed to generate embeddings: {e}"
                logger.error(error_msg)
                result.errors.append(error_msg)
                result.finished_at = datetime.now(timezone.utc)
                return result

            # Step 4: Ensure collection exists
            if not await self.vector_store.collection_exists(
                self.collection_name,
            ):
                vector_size = len(embeddings[0]) if embeddings else 1536
                await self.vector_store.create_collection(
                    self.collection_name,
                    vector_size=vector_size,
                )
                logger.info(
                    "Created collection %s with vector_size=%d",
                    self.collection_name,
                    vector_size,
                )

            # Step 5: Upsert vectors
            ids = [
                f"{chunk.doc_id}_{i}" if chunk.doc_id else f"chunk_{i}"
                for i, chunk in enumerate(all_chunks)
            ]
            payloads = [
                {
                    "content": chunk.content,
                    "source_type": self.source_type,
                    **chunk.metadata,
                }
                for chunk in all_chunks
            ]

            try:
                await self.vector_store.upsert(
                    collection=self.collection_name,
                    ids=ids,
                    vectors=embeddings,
                    payloads=payloads,
                )
                result.vectors_upserted = len(ids)
                logger.info(
                    "Upserted %d vectors to collection %s",
                    len(ids),
                    self.collection_name,
                )
            except Exception as e:
                error_msg = f"Failed to upsert vectors: {e}"
                logger.error(error_msg)
                result.errors.append(error_msg)

        except Exception as e:
            error_msg = f"Unexpected error during sync: {e}"
            logger.error(error_msg, exc_info=True)
            result.errors.append(error_msg)
        finally:
            result.finished_at = datetime.now(timezone.utc)

        logger.info(
            "Sync complete for %s: fetched=%d, chunks=%d, upserted=%d, errors=%d",
            self.source_type,
            result.documents_fetched,
            result.chunks_created,
            result.vectors_upserted,
            len(result.errors),
        )
        return result
