"""Redis cache service.

Provides caching functionality for frequently accessed data and embedding
deduplication using Redis as the backend.
"""

import json
import logging
from typing import Any

import redis.asyncio as aioredis

from app.core.config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """Client for Redis-based caching operations.

    Supports key-value caching with TTL for embeddings, search results,
    and session data.

    Attributes:
        url: Redis connection URL.
    """

    def __init__(self, url: str | None = None) -> None:
        """Initialize the cache service.

        Args:
            url: Redis connection URL. Defaults to settings.redis_url.
        """
        self.url = url or settings.redis_url
        self._client: aioredis.Redis = aioredis.from_url(
            self.url, decode_responses=True
        )

    async def get(self, key: str) -> str | None:
        """Retrieve a cached value by key.

        Args:
            key: Cache key.

        Returns:
            Cached value string, or None if not found or expired.
        """
        return await self._client.get(key)

    async def set(
        self,
        key: str,
        value: str,
        ttl: int | None = None,
    ) -> None:
        """Store a value in the cache.

        Args:
            key: Cache key.
            value: Value to cache (must be a string).
            ttl: Time-to-live in seconds, or None for no expiry.
        """
        if ttl is not None:
            await self._client.setex(key, ttl, value)
        else:
            await self._client.set(key, value)

    async def delete(self, key: str) -> bool:
        """Delete a cached value by key.

        Args:
            key: Cache key to delete.

        Returns:
            True if the key existed and was deleted, False otherwise.
        """
        return bool(await self._client.delete(key))

    async def exists(self, key: str) -> bool:
        """Check whether a key exists in the cache.

        Args:
            key: Cache key to check.

        Returns:
            True if the key exists, False otherwise.
        """
        return bool(await self._client.exists(key))

    async def get_json(self, key: str) -> Any | None:
        """Retrieve and deserialize a JSON-cached value.

        Args:
            key: Cache key.

        Returns:
            Deserialized Python object, or None if not found.
        """
        value = await self.get(key)
        if value is None:
            return None
        return json.loads(value)

    async def set_json(
        self,
        key: str,
        value: Any,
        ttl: int | None = None,
    ) -> None:
        """Serialize and store a value as JSON in the cache.

        Args:
            key: Cache key.
            value: Python object to serialize and cache.
            ttl: Time-to-live in seconds, or None for no expiry.
        """
        await self.set(key, json.dumps(value), ttl=ttl)

    async def clear(self) -> None:
        """Clear all entries from the cache."""
        await self._client.flushdb()

    async def close(self) -> None:
        """Close the Redis connection.

        Should be called during application shutdown.
        """
        await self._client.close()
