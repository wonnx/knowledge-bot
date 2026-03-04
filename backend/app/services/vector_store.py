"""Qdrant vector store client.

Provides an interface for storing and retrieving vector embeddings,
with a mock in-memory implementation for development and testing.
"""

import math
from dataclasses import dataclass, field
from typing import Any

from app.core.config import settings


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


@dataclass
class _StoredVector:
    """Internal representation of a stored vector entry.

    Attributes:
        id: Unique identifier.
        vector: The embedding vector.
        payload: Associated metadata.
    """

    id: str
    vector: list[float]
    payload: dict[str, Any]


@dataclass
class _Collection:
    """Internal representation of a vector collection.

    Attributes:
        name: Collection name.
        vector_size: Dimensionality of vectors in this collection.
        vectors: Dictionary mapping vector IDs to stored vectors.
    """

    name: str
    vector_size: int
    vectors: dict[str, _StoredVector] = field(default_factory=dict)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity score in range [-1, 1].

    Raises:
        ValueError: If vectors have different dimensions.
    """
    if len(a) != len(b):
        raise ValueError(f"Vector dimensions do not match: {len(a)} vs {len(b)}")

    dot_product = sum(x * y for x, y in zip(a, b))
    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(x * x for x in b))

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


class VectorStoreService:
    """Client for interacting with the Qdrant vector database.

    Manages collections, document insertion, and similarity search.
    Uses a mock in-memory implementation when no Qdrant URL is configured
    or for testing purposes.

    Attributes:
        url: Qdrant server URL.
        _mock: Whether to use the in-memory mock backend.
        _collections: In-memory collection storage (mock mode).
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        mock: bool = True,
    ) -> None:
        """Initialize the vector store client.

        Args:
            url: Qdrant server URL. Defaults to settings.qdrant_url.
            mock: Force mock mode. Defaults to True for development.
        """
        self.url = url or settings.qdrant_url
        self._mock = mock
        self._collections: dict[str, _Collection] = {}
        self._client: Any = None

        if not self._mock:
            # In production, initialize the real Qdrant client:
            # from qdrant_client import QdrantClient
            # self._client = QdrantClient(url=self.url)
            pass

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
            ValueError: If a collection with the same name already exists.
        """
        if self._mock:
            if name in self._collections:
                raise ValueError(f"Collection '{name}' already exists")
            self._collections[name] = _Collection(name=name, vector_size=vector_size)
            return

        # Production: create Qdrant collection with proper config
        # from qdrant_client.models import Distance, VectorParams
        # self._client.create_collection(
        #     collection_name=name,
        #     vectors_config=VectorParams(
        #         size=vector_size, distance=Distance.COSINE
        #     ),
        # )

    async def delete_collection(self, name: str) -> None:
        """Delete a vector collection.

        Args:
            name: Name of the collection to delete.

        Raises:
            KeyError: If the collection does not exist.
        """
        if self._mock:
            if name not in self._collections:
                raise KeyError(f"Collection '{name}' does not exist")
            del self._collections[name]
            return

        # Production: self._client.delete_collection(collection_name=name)

    async def collection_exists(self, name: str) -> bool:
        """Check whether a collection exists.

        Args:
            name: Name of the collection to check.

        Returns:
            True if the collection exists, False otherwise.
        """
        if self._mock:
            return name in self._collections

        # Production: return self._client.collection_exists(collection_name=name)
        return False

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
            KeyError: If the collection does not exist.
            ValueError: If the input lists have different lengths or vectors
                have wrong dimensionality.
        """
        if len(ids) != len(vectors) or len(ids) != len(payloads):
            raise ValueError("ids, vectors, and payloads must have the same length")

        if self._mock:
            if collection not in self._collections:
                raise KeyError(f"Collection '{collection}' does not exist")

            coll = self._collections[collection]
            for vec_id, vector, payload in zip(ids, vectors, payloads):
                if len(vector) != coll.vector_size:
                    raise ValueError(
                        f"Vector dimension {len(vector)} does not match "
                        f"collection dimension {coll.vector_size}"
                    )
                coll.vectors[vec_id] = _StoredVector(
                    id=vec_id, vector=vector, payload=payload
                )
            return

        # Production: use Qdrant batch upsert
        # from qdrant_client.models import PointStruct
        # points = [
        #     PointStruct(id=vid, vector=vec, payload=pay)
        #     for vid, vec, pay in zip(ids, vectors, payloads)
        # ]
        # self._client.upsert(collection_name=collection, points=points)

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

        Raises:
            KeyError: If the collection does not exist.
        """
        if self._mock:
            if collection not in self._collections:
                raise KeyError(f"Collection '{collection}' does not exist")

            coll = self._collections[collection]
            scored: list[tuple[float, _StoredVector]] = []

            for stored in coll.vectors.values():
                # Apply metadata filters
                if filters:
                    match = all(stored.payload.get(k) == v for k, v in filters.items())
                    if not match:
                        continue

                score = _cosine_similarity(query_vector, stored.vector)
                scored.append((score, stored))

            # Sort by score descending
            scored.sort(key=lambda x: x[0], reverse=True)

            return [
                SearchResult(
                    id=stored.id,
                    score=score,
                    payload=stored.payload,
                )
                for score, stored in scored[:limit]
            ]

        # Production: use Qdrant search
        # results = self._client.search(
        #     collection_name=collection,
        #     query_vector=query_vector,
        #     limit=limit,
        #     query_filter=... (build from filters dict)
        # )
        # return [
        #     SearchResult(id=str(r.id), score=r.score, payload=r.payload)
        #     for r in results
        # ]
        return []

    async def delete(
        self,
        collection: str,
        ids: list[str],
    ) -> None:
        """Delete vectors from a collection by their IDs.

        Args:
            collection: Name of the collection.
            ids: List of vector IDs to delete.

        Raises:
            KeyError: If the collection does not exist.
        """
        if self._mock:
            if collection not in self._collections:
                raise KeyError(f"Collection '{collection}' does not exist")

            coll = self._collections[collection]
            for vec_id in ids:
                coll.vectors.pop(vec_id, None)
            return

        # Production: use Qdrant delete
        # from qdrant_client.models import PointIdsList
        # self._client.delete(
        #     collection_name=collection,
        #     points_selector=PointIdsList(points=ids),
        # )

    async def count(self, collection: str) -> int:
        """Get the number of vectors in a collection.

        Args:
            collection: Name of the collection.

        Returns:
            Number of vectors stored in the collection.

        Raises:
            KeyError: If the collection does not exist.
        """
        if self._mock:
            if collection not in self._collections:
                raise KeyError(f"Collection '{collection}' does not exist")
            return len(self._collections[collection].vectors)

        # Production: return self._client.count(collection_name=collection).count
        return 0
