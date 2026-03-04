"""Celery async tasks for data source synchronization.

Defines background tasks for periodic and manual synchronization
of external data sources. Includes mock task infrastructure for
development and testing without a real Celery broker.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.ingestion.base import SyncResult
from app.ingestion.chunker import DocumentChunker
from app.ingestion.confluence import ConfluenceIngester
from app.ingestion.embedder import DocumentEmbedder
from app.models.source import SourceType
from app.services.cache import CacheService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


def _get_ingester(
    source_type: SourceType,
    config: dict[str, Any],
    vector_store: VectorStoreService | None = None,
    cache: CacheService | None = None,
) -> ConfluenceIngester:
    """Create an ingester instance for the given source type.

    Factory function that instantiates the appropriate ingester
    subclass based on the source type.

    Args:
        source_type: Type of the data source.
        config: Source-specific configuration dictionary.
        vector_store: Optional vector store service instance.
        cache: Optional cache service instance for embedding caching.

    Returns:
        An ingester instance configured for the source type.

    Raises:
        ValueError: If the source type is not supported.
    """
    chunker = DocumentChunker()
    embedder = DocumentEmbedder(cache=cache)
    vs = vector_store or VectorStoreService(mock=True)

    if source_type == SourceType.CONFLUENCE:
        return ConfluenceIngester(
            base_url=config.get("base_url", "https://example.atlassian.net"),
            space_keys=config.get("space_keys"),
            chunker=chunker,
            embedder=embedder,
            vector_store=vs,
        )

    raise ValueError(f"Unsupported source type: {source_type}")


async def sync_source(
    source_id: str,
    source_type: SourceType,
    config: dict[str, Any],
    last_synced_at: str | None = None,
    vector_store: VectorStoreService | None = None,
    cache: CacheService | None = None,
) -> dict[str, Any]:
    """Synchronize a specific data source.

    Fetches new/updated documents from the source, chunks them,
    generates embeddings, and stores them in the vector database.
    Creates a SyncLog-compatible result dictionary for status tracking.

    Args:
        source_id: Unique identifier of the data source to sync.
        source_type: Type of the data source.
        config: Source-specific configuration dictionary.
        last_synced_at: ISO 8601 timestamp of the last sync for
            incremental sync support. If None, performs a full sync.
        vector_store: Optional vector store service instance.
        cache: Optional cache service instance.

    Returns:
        Dictionary with sync results compatible with SyncLog fields:
        - source_id: The data source ID
        - status: "completed" or "failed"
        - documents_count: Number of documents processed
        - started_at: ISO 8601 timestamp of sync start
        - finished_at: ISO 8601 timestamp of sync end
        - error: Error message if failed, None otherwise
    """
    logger.info(
        "Starting sync for source_id=%s, type=%s",
        source_id,
        source_type.value,
    )

    started_at = datetime.now(timezone.utc)
    result_dict: dict[str, Any] = {
        "source_id": source_id,
        "started_at": started_at.isoformat(),
    }

    try:
        ingester = _get_ingester(
            source_type=source_type,
            config=config,
            vector_store=vector_store,
            cache=cache,
        )

        sync_result: SyncResult = await ingester.sync(since=last_synced_at)

        if sync_result.success:
            result_dict["status"] = "completed"
            result_dict["error"] = None
        else:
            result_dict["status"] = "failed"
            result_dict["error"] = "; ".join(sync_result.errors)

        result_dict["documents_count"] = sync_result.documents_fetched
        result_dict["finished_at"] = (
            sync_result.finished_at.isoformat()
            if sync_result.finished_at
            else datetime.now(timezone.utc).isoformat()
        )

        logger.info(
            "Sync completed for source_id=%s: status=%s, docs=%d",
            source_id,
            result_dict["status"],
            result_dict["documents_count"],
        )

    except Exception as e:
        result_dict["status"] = "failed"
        result_dict["error"] = str(e)
        result_dict["documents_count"] = 0
        result_dict["finished_at"] = datetime.now(timezone.utc).isoformat()

        logger.error(
            "Sync failed for source_id=%s: %s",
            source_id,
            str(e),
            exc_info=True,
        )

    return result_dict


async def sync_all(
    sources: list[dict[str, Any]],
    vector_store: VectorStoreService | None = None,
    cache: CacheService | None = None,
) -> list[dict[str, Any]]:
    """Synchronize all enabled data sources.

    Iterates over a list of source configurations and runs sync_source
    for each enabled source. Collects results for all sources.

    Args:
        sources: List of source dictionaries, each containing:
            - id: Source ID string
            - source_type: SourceType enum value
            - config: Source configuration dictionary
            - enabled: Whether the source is active
            - last_synced_at: Optional ISO 8601 timestamp of last sync
        vector_store: Optional shared vector store service instance.
        cache: Optional shared cache service instance.

    Returns:
        List of result dictionaries from sync_source for each source.
    """
    logger.info("Starting sync_all for %d sources", len(sources))

    results: list[dict[str, Any]] = []

    for source in sources:
        if not source.get("enabled", True):
            logger.info(
                "Skipping disabled source_id=%s",
                source.get("id"),
            )
            continue

        source_id = source.get("id", str(uuid.uuid4()))
        source_type = source.get("source_type")
        config = source.get("config", {})
        last_synced_at = source.get("last_synced_at")

        if not isinstance(source_type, SourceType):
            logger.warning(
                "Invalid source_type for source_id=%s, skipping",
                source_id,
            )
            continue

        result = await sync_source(
            source_id=source_id,
            source_type=source_type,
            config=config,
            last_synced_at=last_synced_at,
            vector_store=vector_store,
            cache=cache,
        )
        results.append(result)

    logger.info(
        "sync_all complete: %d/%d sources synced",
        len(results),
        len(sources),
    )
    return results
