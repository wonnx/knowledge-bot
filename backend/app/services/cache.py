"""Redis cache service.

Provides caching functionality for frequently accessed data and embedding
deduplication, with a mock in-memory implementation for development and testing.
"""

import json
import time
from dataclasses import dataclass
from typing import Any

from app.core.config import settings


@dataclass
class _CacheEntry:
    """Internal representation of a cached value with optional TTL.

    Attributes:
        value: The cached value as a string.
        expires_at: Unix timestamp when the entry expires, or None for no expiry.
    """

    value: str
    expires_at: float | None


class CacheService:
    """Client for Redis-based caching operations.

    Supports key-value caching with TTL for embeddings, search results,
    and session data. Uses a mock in-memory implementation when no Redis
    is available.

    Attributes:
        url: Redis connection URL.
        _mock: Whether to use the in-memory mock backend.
        _store: In-memory cache storage (mock mode).
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        mock: bool = True,
    ) -> None:
        """Initialize the cache service.

        Args:
            url: Redis connection URL. Defaults to settings.redis_url.
            mock: Force mock mode. Defaults to True for development.
        """
        self.url = url or settings.redis_url
        self._mock = mock
        self._store: dict[str, _CacheEntry] = {}
        self._client: Any = None

        if not self._mock:
            # In production, initialize the real Redis client:
            # import redis.asyncio as aioredis
            # self._client = aioredis.from_url(self.url)
            pass

    def _is_expired(self, entry: _CacheEntry) -> bool:
        """Check whether a cache entry has expired.

        Args:
            entry: The cache entry to check.

        Returns:
            True if the entry has expired, False otherwise.
        """
        if entry.expires_at is None:
            return False
        return time.time() > entry.expires_at

    def _cleanup_expired(self) -> None:
        """Remove all expired entries from the in-memory store.

        This is called lazily during get/set operations to prevent
        unbounded memory growth in the mock implementation.
        """
        now = time.time()
        expired_keys = [
            key
            for key, entry in self._store.items()
            if entry.expires_at is not None and now > entry.expires_at
        ]
        for key in expired_keys:
            del self._store[key]

    async def get(self, key: str) -> str | None:
        """Retrieve a cached value by key.

        Args:
            key: Cache key.

        Returns:
            Cached value string, or None if not found or expired.
        """
        if self._mock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if self._is_expired(entry):
                del self._store[key]
                return None
            return entry.value

        # Production: return await self._client.get(key)
        return None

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
        if self._mock:
            expires_at = time.time() + ttl if ttl is not None else None
            self._store[key] = _CacheEntry(value=value, expires_at=expires_at)
            # Periodically clean up expired entries
            if len(self._store) % 100 == 0:
                self._cleanup_expired()
            return

        # Production:
        # if ttl is not None:
        #     await self._client.setex(key, ttl, value)
        # else:
        #     await self._client.set(key, value)

    async def delete(self, key: str) -> bool:
        """Delete a cached value by key.

        Args:
            key: Cache key to delete.

        Returns:
            True if the key existed and was deleted, False otherwise.
        """
        if self._mock:
            if key in self._store:
                del self._store[key]
                return True
            return False

        # Production: return bool(await self._client.delete(key))
        return False

    async def exists(self, key: str) -> bool:
        """Check whether a key exists in the cache.

        Args:
            key: Cache key to check.

        Returns:
            True if the key exists and is not expired, False otherwise.
        """
        if self._mock:
            entry = self._store.get(key)
            if entry is None:
                return False
            if self._is_expired(entry):
                del self._store[key]
                return False
            return True

        # Production: return bool(await self._client.exists(key))
        return False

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
        """Clear all entries from the cache.

        In mock mode, clears the in-memory store. In production,
        this would flush the Redis database.
        """
        if self._mock:
            self._store.clear()
            return

        # Production: await self._client.flushdb()

    async def close(self) -> None:
        """Close the cache connection.

        Should be called during application shutdown.
        """
        if not self._mock and self._client is not None:
            # Production: await self._client.close()
            pass
