"""Qdrant vector store client.

Provides an interface for storing and retrieving vector embeddings
using the Qdrant vector database.
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchText,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    TextIndexParams,
    TokenizerType,
    VectorParams,
)

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result from the vector store.

    Attributes:
        id: Unique identifier of the stored vector.
        score: Similarity score (higher is more similar, range 0-1 for cosine).
        payload: Associated metadata/document data.
    """

    id: str
    score: float
    payload: dict[str, Any]


class VectorStoreService:
    """Client for interacting with the Qdrant vector database.

    Manages collections, document insertion, and similarity search.

    Attributes:
        url: Qdrant server URL.
    """

    # Fixed namespace for generating deterministic UUIDs from string IDs
    _UUID_NAMESPACE = uuid.UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")

    def __init__(self, url: str | None = None) -> None:
        """Initialize the vector store client.

        Args:
            url: Qdrant server URL. Defaults to settings.qdrant_url.
        """
        self.url = url or settings.qdrant_url
        self._client = QdrantClient(url=self.url)

    @staticmethod
    def _to_point_id(string_id: str) -> str:
        """Convert an arbitrary string ID to a UUID string for Qdrant.

        Uses uuid5 with a fixed namespace for deterministic mapping.

        Args:
            string_id: The original string identifier.

        Returns:
            A UUID string compatible with Qdrant.
        """
        try:
            # If already a valid UUID, use it directly
            uuid.UUID(string_id)
            return string_id
        except ValueError:
            return str(uuid.uuid5(VectorStoreService._UUID_NAMESPACE, string_id))

    def _ensure_text_index(self, collection: str, field: str) -> None:
        """Create a text index on a payload field if it doesn't exist.

        Args:
            collection: Collection name.
            field: Payload field to index.
        """
        try:
            self._client.create_payload_index(
                collection_name=collection,
                field_name=field,
                field_schema=TextIndexParams(
                    type="text",
                    tokenizer=TokenizerType.WORD,
                    min_token_len=1,
                    max_token_len=30,
                    lowercase=True,
                ),
            )
            logger.debug("Created text index on '%s.%s'", collection, field)
        except Exception:
            # Index may already exist — safe to ignore
            pass

    async def ensure_text_indexes(self) -> None:
        """Ensure text indexes exist on all known collections.

        Safe to call multiple times — skips if index already exists.
        """
        for collection in ["confluence", "jira", "slack", "github"]:
            if self._client.collection_exists(collection_name=collection):
                self._ensure_text_index(collection, "title")

    async def create_collection(
        self,
        name: str,
        vector_size: int = 1536,
    ) -> None:
        """Create a new vector collection.

        Args:
            name: Name of the collection to create.
            vector_size: Dimensionality of vectors to store (default 1536
                for OpenAI text-embedding-3-small).

        Raises:
            ValueError: If a collection with the given name already exists.
        """
        if self._client.collection_exists(collection_name=name):
            raise ValueError(f"Collection '{name}' already exists")
        self._client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        # Create text index on title field for keyword search
        self._ensure_text_index(name, "title")
        logger.info(
            "Created collection '%s' with vector_size=%d", name, vector_size
        )

    async def delete_collection(self, name: str) -> None:
        """Delete a vector collection.

        Args:
            name: Name of the collection to delete.

        Raises:
            KeyError: If the collection does not exist.
        """
        if not self._client.collection_exists(collection_name=name):
            raise KeyError(f"Collection '{name}' does not exist")
        self._client.delete_collection(collection_name=name)
        logger.info("Deleted collection '%s'", name)

    async def collection_exists(self, name: str) -> bool:
        """Check whether a collection exists.

        Args:
            name: Name of the collection to check.

        Returns:
            True if the collection exists, False otherwise.
        """
        return self._client.collection_exists(collection_name=name)

    async def upsert(
        self,
        collection: str,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        """Insert or update vectors in a collection.

        Args:
            collection: Name of the target collection.
            ids: List of unique identifiers for each vector.
            vectors: List of embedding vectors.
            payloads: List of metadata dictionaries for each vector.

        Raises:
            ValueError: If the input lists have different lengths.
        """
        if len(ids) != len(vectors) or len(ids) != len(payloads):
            raise ValueError(
                "ids, vectors, and payloads must have the same length"
            )

        if not self._client.collection_exists(collection_name=collection):
            raise KeyError(f"Collection '{collection}' does not exist")

        # Validate vector dimensions
        info = self._client.get_collection(collection_name=collection)
        expected_size = info.config.params.vectors.size
        for vec in vectors:
            if len(vec) != expected_size:
                raise ValueError(
                    f"Vector dimension {len(vec)} does not match "
                    f"collection dimension {expected_size}"
                )

        points = [
            PointStruct(id=self._to_point_id(vid), vector=vec, payload=pay)
            for vid, vec, pay in zip(ids, vectors, payloads)
        ]

        # Upsert in batches of 100 to avoid payload size limits
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self._client.upsert(collection_name=collection, points=batch)

        logger.debug(
            "Upserted %d vectors to collection '%s'", len(ids), collection
        )

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search for similar documents by vector similarity.

        Args:
            collection: Name of the collection to search.
            query_vector: The query embedding vector.
            limit: Maximum number of results to return.
            filters: Optional metadata filters. Keys are payload field names,
                values are the required values for those fields.

        Returns:
            List of SearchResult objects sorted by descending similarity score.
        """
        if not self._client.collection_exists(collection_name=collection):
            raise KeyError(f"Collection '{collection}' does not exist")

        query_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            query_filter = Filter(must=conditions)

        results = self._client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            SearchResult(
                id=str(point.id),
                score=point.score,
                payload=point.payload or {},
            )
            for point in results.points
        ]

    async def scroll_by_keyword(
        self,
        collection: str,
        field: str,
        keyword: str,
        limit: int = 10,
    ) -> list[SearchResult]:
        """Search documents by keyword match on a payload text field.

        Uses Qdrant's full-text match to find documents where the field
        contains the keyword substring.

        Args:
            collection: Name of the collection to search.
            field: Payload field name to match against.
            keyword: Keyword to search for.
            limit: Maximum number of results.

        Returns:
            List of SearchResult objects with score set to 1.0.
        """
        if not self._client.collection_exists(collection_name=collection):
            return []

        scroll_filter = Filter(
            must=[FieldCondition(key=field, match=MatchText(text=keyword))]
        )

        points, _ = self._client.scroll(
            collection_name=collection,
            scroll_filter=scroll_filter,
            limit=limit,
            with_payload=True,
        )

        return [
            SearchResult(
                id=str(point.id),
                score=1.0,
                payload=point.payload or {},
            )
            for point in points
        ]

    async def delete(
        self,
        collection: str,
        ids: list[str],
    ) -> None:
        """Delete vectors from a collection by their IDs.

        Args:
            collection: Name of the collection.
            ids: List of vector IDs to delete.
        """
        if not self._client.collection_exists(collection_name=collection):
            raise KeyError(f"Collection '{collection}' does not exist")
        point_ids = [self._to_point_id(vid) for vid in ids]
        self._client.delete(
            collection_name=collection,
            points_selector=PointIdsList(points=point_ids),
        )
        logger.debug(
            "Deleted %d vectors from collection '%s'", len(ids), collection
        )

    async def count(self, collection: str) -> int:
        """Get the number of vectors in a collection.

        Args:
            collection: Name of the collection.

        Returns:
            Number of vectors stored in the collection.
        """
        if not self._client.collection_exists(collection_name=collection):
            raise KeyError(f"Collection '{collection}' does not exist")
        result = self._client.count(collection_name=collection)
        return result.count
