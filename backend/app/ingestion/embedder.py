"""Embedding generation for document chunks.

Creates vector embeddings from text chunks using the OpenAI embeddings API.
Supports content hash-based caching to skip re-embedding unchanged documents.
"""

import hashlib
import logging

from openai import AsyncOpenAI

from app.core.config import settings
from app.ingestion.base import Document
from app.services.cache import CacheService

logger = logging.getLogger(__name__)

# Embedding dimension for text-embedding-3-small
EMBEDDING_DIMENSION = 1536

# Cache TTL for embedding hashes (7 days)
EMBEDDING_CACHE_TTL = 7 * 24 * 60 * 60


def _content_hash(content: str) -> str:
    """Compute a SHA-256 hash of the document content.

    Args:
        content: Text content to hash.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class DocumentEmbedder:
    """Generates vector embeddings for document chunks.

    Uses the OpenAI embeddings API. Supports content hash-based caching
    via CacheService to skip re-embedding documents whose content has
    not changed.

    Attributes:
        model: The embedding model identifier.
        dimension: Dimensionality of the embedding vectors.
        cache: Optional CacheService for embedding deduplication.
        batch_size: Maximum number of documents to embed in a single batch.
    """

    def __init__(
        self,
        model: str | None = None,
        dimension: int = EMBEDDING_DIMENSION,
        cache: CacheService | None = None,
        batch_size: int = 100,
    ) -> None:
        """Initialize the embedder with a model and optional cache.

        Args:
            model: Embedding model name. Defaults to settings.embedding_model.
            dimension: Dimensionality of embedding vectors.
            cache: CacheService for content hash caching. If None, no caching.
            batch_size: Maximum batch size for embedding requests.
        """
        self.model = model or settings.embedding_model
        self.dimension = dimension
        self.cache = cache
        self.batch_size = batch_size
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def embed(self, documents: list[Document]) -> list[list[float]]:
        """Generate embeddings for a list of documents.

        Processes documents in batches and uses content hash caching
        to avoid re-embedding unchanged documents.

        Args:
            documents: Documents to embed.

        Returns:
            List of embedding vectors, one per document.
        """
        if not documents:
            return []

        embeddings: list[list[float]] = []

        # Process in batches
        for batch_start in range(0, len(documents), self.batch_size):
            batch = documents[batch_start : batch_start + self.batch_size]
            batch_embeddings = await self._embed_batch(batch)
            embeddings.extend(batch_embeddings)

        logger.info(
            "Generated %d embeddings (model=%s, dimension=%d)",
            len(embeddings),
            self.model,
            self.dimension,
        )
        return embeddings

    async def _embed_batch(
        self,
        documents: list[Document],
    ) -> list[list[float]]:
        """Generate embeddings for a batch of documents.

        Checks the cache for each document's content hash. For cache
        hits, uses the cached embedding. For cache misses, calls the
        OpenAI API and stores results in the cache.

        Args:
            documents: Batch of documents to embed.

        Returns:
            List of embedding vectors for the batch.
        """
        results: list[list[float] | None] = [None] * len(documents)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        # Check cache for each document
        for i, doc in enumerate(documents):
            content_hash = _content_hash(doc.content)
            cache_key = f"embedding:{self.model}:{content_hash}"

            cached = None
            if self.cache is not None:
                cached = await self.cache.get_json(cache_key)

            if cached is not None:
                logger.debug(
                    "Cache hit for doc_id=%s (hash=%s)",
                    doc.doc_id,
                    content_hash[:12],
                )
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(doc.content)

        # Call OpenAI API for uncached documents
        if uncached_texts:
            response = await self._client.embeddings.create(
                input=uncached_texts,
                model=self.model,
            )

            for j, item in enumerate(response.data):
                idx = uncached_indices[j]
                embedding = item.embedding
                results[idx] = embedding

                # Store in cache
                if self.cache is not None:
                    doc = documents[idx]
                    content_hash = _content_hash(doc.content)
                    cache_key = f"embedding:{self.model}:{content_hash}"
                    await self.cache.set_json(
                        cache_key,
                        embedding,
                        ttl=EMBEDDING_CACHE_TTL,
                    )

                logger.debug(
                    "Generated embedding for doc_id=%s",
                    documents[idx].doc_id,
                )

        return [r for r in results if r is not None]

    async def embed_single(self, text: str) -> list[float]:
        """Generate an embedding for a single text string.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector for the text.
        """
        doc = Document(content=text, doc_id="query")
        results = await self.embed([doc])
        return results[0]
