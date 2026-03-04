"""Tests for core service implementations.

Tests the mock LLM service, vector store service, and cache service.
"""

import asyncio
import math

import pytest

from app.services.cache import CacheService
from app.services.llm import MOCK_RESPONSE, ChatMessage, LLMResponse, LLMService
from app.services.vector_store import SearchResult, VectorStoreService


class TestLLMService:
    """Tests for the mock LLM service."""

    @pytest.fixture
    def llm(self) -> LLMService:
        """Create a mock LLM service instance."""
        return LLMService()

    @pytest.mark.asyncio
    async def test_chat_returns_llm_response(self, llm: LLMService) -> None:
        """chat() should return an LLMResponse with mock content."""
        messages = [ChatMessage(role="user", content="What is RAG?")]
        response = await llm.chat(messages)

        assert isinstance(response, LLMResponse)
        assert response.content == MOCK_RESPONSE
        assert response.model == llm.model
        assert "prompt_tokens" in response.usage
        assert "completion_tokens" in response.usage

    @pytest.mark.asyncio
    async def test_chat_with_system_prompt(self, llm: LLMService) -> None:
        """chat() should accept and process system prompts."""
        messages = [ChatMessage(role="user", content="Hello")]
        response = await llm.chat(
            messages, system_prompt="You are a helpful assistant."
        )

        assert isinstance(response, LLMResponse)
        assert response.content == MOCK_RESPONSE

    @pytest.mark.asyncio
    async def test_chat_stream_yields_chunks(self, llm: LLMService) -> None:
        """chat_stream() should yield string chunks."""
        messages = [ChatMessage(role="user", content="Tell me about Python.")]

        chunks: list[str] = []
        async for chunk in llm.chat_stream(messages):
            chunks.append(chunk)

        assert len(chunks) > 0
        # Reassemble and verify it matches the mock response
        full_text = "".join(chunks)
        assert full_text == MOCK_RESPONSE

    @pytest.mark.asyncio
    async def test_chat_with_stream_flag(self, llm: LLMService) -> None:
        """chat(stream=True) should return an async generator."""
        messages = [ChatMessage(role="user", content="Stream this.")]
        result = await llm.chat(messages, stream=True)

        # Result should be an async generator
        chunks: list[str] = []
        async for chunk in result:
            chunks.append(chunk)

        assert len(chunks) > 0
        assert "".join(chunks) == MOCK_RESPONSE

    @pytest.mark.asyncio
    async def test_generate_simple_interface(self, llm: LLMService) -> None:
        """generate() should return a string response."""
        result = await llm.generate("What is Python?")
        assert isinstance(result, str)
        assert result == MOCK_RESPONSE

    @pytest.mark.asyncio
    async def test_generate_with_context(self, llm: LLMService) -> None:
        """generate() with context should work correctly."""
        result = await llm.generate(
            "What is the capital?",
            context="France is a country in Western Europe.",
        )
        assert isinstance(result, str)
        assert result == MOCK_RESPONSE

    @pytest.mark.asyncio
    async def test_token_usage_estimation(self, llm: LLMService) -> None:
        """Token usage should estimate based on word count."""
        messages = [ChatMessage(role="user", content="one two three four five")]
        response = await llm.chat(messages)

        assert isinstance(response, LLMResponse)
        assert response.usage["prompt_tokens"] == 5

    def test_mock_mode_enabled_without_api_key(self) -> None:
        """LLM service should be in mock mode when no API key is set."""
        service = LLMService(api_key="")
        assert service._mock is True

    def test_mock_mode_disabled_with_api_key(self) -> None:
        """LLM service should not be in mock mode when API key is provided."""
        service = LLMService(api_key="sk-ant-test-key")
        assert service._mock is False

    @pytest.mark.asyncio
    async def test_multiple_messages_in_conversation(self, llm: LLMService) -> None:
        """chat() should handle multi-turn conversations."""
        messages = [
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello! How can I help?"),
            ChatMessage(role="user", content="What is RAG?"),
        ]
        response = await llm.chat(messages)

        assert isinstance(response, LLMResponse)
        # Token count should reflect all messages
        assert response.usage["prompt_tokens"] > 0


class TestVectorStoreService:
    """Tests for the mock vector store service."""

    @pytest.fixture
    def store(self) -> VectorStoreService:
        """Create a mock vector store service instance."""
        return VectorStoreService(mock=True)

    @pytest.mark.asyncio
    async def test_create_collection(self, store: VectorStoreService) -> None:
        """Should create a new collection successfully."""
        await store.create_collection("test_collection", vector_size=3)
        assert await store.collection_exists("test_collection")

    @pytest.mark.asyncio
    async def test_create_duplicate_collection_raises(
        self, store: VectorStoreService
    ) -> None:
        """Creating a collection with an existing name should raise."""
        await store.create_collection("test_collection", vector_size=3)
        with pytest.raises(ValueError, match="already exists"):
            await store.create_collection("test_collection", vector_size=3)

    @pytest.mark.asyncio
    async def test_delete_collection(self, store: VectorStoreService) -> None:
        """Should delete an existing collection."""
        await store.create_collection("to_delete", vector_size=3)
        await store.delete_collection("to_delete")
        assert not await store.collection_exists("to_delete")

    @pytest.mark.asyncio
    async def test_delete_nonexistent_collection_raises(
        self, store: VectorStoreService
    ) -> None:
        """Deleting a nonexistent collection should raise KeyError."""
        with pytest.raises(KeyError, match="does not exist"):
            await store.delete_collection("nonexistent")

    @pytest.mark.asyncio
    async def test_upsert_and_count(self, store: VectorStoreService) -> None:
        """Should insert vectors and report correct count."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["doc1", "doc2"],
            vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            payloads=[{"title": "Doc 1"}, {"title": "Doc 2"}],
        )

        count = await store.count("docs")
        assert count == 2

    @pytest.mark.asyncio
    async def test_upsert_updates_existing(self, store: VectorStoreService) -> None:
        """Upserting with an existing ID should update the vector."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["doc1"],
            vectors=[[1.0, 0.0, 0.0]],
            payloads=[{"title": "Original"}],
        )
        await store.upsert(
            collection="docs",
            ids=["doc1"],
            vectors=[[0.0, 1.0, 0.0]],
            payloads=[{"title": "Updated"}],
        )

        count = await store.count("docs")
        assert count == 1

        results = await store.search("docs", [0.0, 1.0, 0.0], limit=1)
        assert results[0].payload["title"] == "Updated"

    @pytest.mark.asyncio
    async def test_upsert_mismatched_lengths_raises(
        self, store: VectorStoreService
    ) -> None:
        """Upserting with mismatched list lengths should raise ValueError."""
        await store.create_collection("docs", vector_size=3)
        with pytest.raises(ValueError, match="same length"):
            await store.upsert(
                collection="docs",
                ids=["doc1", "doc2"],
                vectors=[[1.0, 0.0, 0.0]],  # Only one vector
                payloads=[{"title": "Doc 1"}, {"title": "Doc 2"}],
            )

    @pytest.mark.asyncio
    async def test_upsert_wrong_dimension_raises(
        self, store: VectorStoreService
    ) -> None:
        """Upserting a vector with wrong dimensions should raise ValueError."""
        await store.create_collection("docs", vector_size=3)
        with pytest.raises(ValueError, match="dimension"):
            await store.upsert(
                collection="docs",
                ids=["doc1"],
                vectors=[[1.0, 0.0]],  # 2D instead of 3D
                payloads=[{"title": "Doc 1"}],
            )

    @pytest.mark.asyncio
    async def test_upsert_to_nonexistent_collection_raises(
        self, store: VectorStoreService
    ) -> None:
        """Upserting to a nonexistent collection should raise KeyError."""
        with pytest.raises(KeyError, match="does not exist"):
            await store.upsert(
                collection="nonexistent",
                ids=["doc1"],
                vectors=[[1.0, 0.0, 0.0]],
                payloads=[{"title": "Doc 1"}],
            )

    @pytest.mark.asyncio
    async def test_search_cosine_similarity(self, store: VectorStoreService) -> None:
        """Search should return results ordered by cosine similarity."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["a", "b", "c"],
            vectors=[
                [1.0, 0.0, 0.0],  # Points along x-axis
                [0.0, 1.0, 0.0],  # Points along y-axis
                [0.7, 0.7, 0.0],  # Between x and y axes
            ],
            payloads=[
                {"title": "A"},
                {"title": "B"},
                {"title": "C"},
            ],
        )

        # Query close to x-axis
        results = await store.search("docs", [1.0, 0.1, 0.0], limit=3)

        assert len(results) == 3
        assert all(isinstance(r, SearchResult) for r in results)
        # "a" should be most similar to [1, 0.1, 0]
        assert results[0].id == "a"
        # Scores should be in descending order
        assert results[0].score >= results[1].score >= results[2].score

    @pytest.mark.asyncio
    async def test_search_with_limit(self, store: VectorStoreService) -> None:
        """Search should respect the limit parameter."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["a", "b", "c"],
            vectors=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            payloads=[{"title": "A"}, {"title": "B"}, {"title": "C"}],
        )

        results = await store.search("docs", [1.0, 0.0, 0.0], limit=1)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_search_with_filters(self, store: VectorStoreService) -> None:
        """Search should filter results by metadata."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["a", "b", "c"],
            vectors=[
                [1.0, 0.0, 0.0],
                [0.9, 0.1, 0.0],
                [0.8, 0.2, 0.0],
            ],
            payloads=[
                {"title": "A", "source": "confluence"},
                {"title": "B", "source": "jira"},
                {"title": "C", "source": "confluence"},
            ],
        )

        results = await store.search(
            "docs",
            [1.0, 0.0, 0.0],
            limit=10,
            filters={"source": "confluence"},
        )

        assert len(results) == 2
        assert all(r.payload["source"] == "confluence" for r in results)

    @pytest.mark.asyncio
    async def test_search_empty_collection(self, store: VectorStoreService) -> None:
        """Searching an empty collection should return empty list."""
        await store.create_collection("empty", vector_size=3)
        results = await store.search("empty", [1.0, 0.0, 0.0])
        assert results == []

    @pytest.mark.asyncio
    async def test_search_nonexistent_collection_raises(
        self, store: VectorStoreService
    ) -> None:
        """Searching a nonexistent collection should raise KeyError."""
        with pytest.raises(KeyError, match="does not exist"):
            await store.search("nonexistent", [1.0, 0.0, 0.0])

    @pytest.mark.asyncio
    async def test_delete_vectors(self, store: VectorStoreService) -> None:
        """Should delete specified vectors from collection."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["a", "b", "c"],
            vectors=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            payloads=[{"title": "A"}, {"title": "B"}, {"title": "C"}],
        )

        await store.delete("docs", ["a", "c"])

        count = await store.count("docs")
        assert count == 1

        results = await store.search("docs", [0.0, 1.0, 0.0], limit=10)
        assert len(results) == 1
        assert results[0].id == "b"

    @pytest.mark.asyncio
    async def test_delete_nonexistent_ids_is_silent(
        self, store: VectorStoreService
    ) -> None:
        """Deleting nonexistent IDs should not raise."""
        await store.create_collection("docs", vector_size=3)
        # Should not raise
        await store.delete("docs", ["nonexistent-id"])

    @pytest.mark.asyncio
    async def test_collection_exists_false(self, store: VectorStoreService) -> None:
        """collection_exists should return False for nonexistent collection."""
        assert not await store.collection_exists("nonexistent")

    @pytest.mark.asyncio
    async def test_cosine_similarity_identical_vectors(
        self, store: VectorStoreService
    ) -> None:
        """Identical vectors should have similarity score of 1.0."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["a"],
            vectors=[[1.0, 0.0, 0.0]],
            payloads=[{"title": "A"}],
        )

        results = await store.search("docs", [1.0, 0.0, 0.0], limit=1)
        assert math.isclose(results[0].score, 1.0, rel_tol=1e-9)

    @pytest.mark.asyncio
    async def test_cosine_similarity_orthogonal_vectors(
        self, store: VectorStoreService
    ) -> None:
        """Orthogonal vectors should have similarity score of 0.0."""
        await store.create_collection("docs", vector_size=3)
        await store.upsert(
            collection="docs",
            ids=["a"],
            vectors=[[1.0, 0.0, 0.0]],
            payloads=[{"title": "A"}],
        )

        results = await store.search("docs", [0.0, 1.0, 0.0], limit=1)
        assert math.isclose(results[0].score, 0.0, abs_tol=1e-9)


class TestCacheService:
    """Tests for the mock cache service."""

    @pytest.fixture
    def cache(self) -> CacheService:
        """Create a mock cache service instance."""
        return CacheService(mock=True)

    @pytest.mark.asyncio
    async def test_set_and_get(self, cache: CacheService) -> None:
        """Should store and retrieve a value."""
        await cache.set("key1", "value1")
        result = await cache.get("key1")
        assert result == "value1"

    @pytest.mark.asyncio
    async def test_get_nonexistent_key(self, cache: CacheService) -> None:
        """Getting a nonexistent key should return None."""
        result = await cache.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_overwrites_existing(self, cache: CacheService) -> None:
        """Setting an existing key should overwrite the value."""
        await cache.set("key1", "original")
        await cache.set("key1", "updated")
        result = await cache.get("key1")
        assert result == "updated"

    @pytest.mark.asyncio
    async def test_delete_existing_key(self, cache: CacheService) -> None:
        """Should delete an existing key and return True."""
        await cache.set("key1", "value1")
        deleted = await cache.delete("key1")
        assert deleted is True

        result = await cache.get("key1")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_key(self, cache: CacheService) -> None:
        """Deleting a nonexistent key should return False."""
        deleted = await cache.delete("nonexistent")
        assert deleted is False

    @pytest.mark.asyncio
    async def test_exists_true(self, cache: CacheService) -> None:
        """exists() should return True for existing keys."""
        await cache.set("key1", "value1")
        assert await cache.exists("key1") is True

    @pytest.mark.asyncio
    async def test_exists_false(self, cache: CacheService) -> None:
        """exists() should return False for nonexistent keys."""
        assert await cache.exists("nonexistent") is False

    @pytest.mark.asyncio
    async def test_ttl_expiration(self, cache: CacheService) -> None:
        """Values with TTL should expire after the specified time."""
        await cache.set("ephemeral", "will-expire", ttl=1)

        # Should be available immediately
        result = await cache.get("ephemeral")
        assert result == "will-expire"

        # Wait for expiration
        await asyncio.sleep(1.1)

        # Should be expired now
        result = await cache.get("ephemeral")
        assert result is None

    @pytest.mark.asyncio
    async def test_ttl_exists_after_expiration(self, cache: CacheService) -> None:
        """exists() should return False for expired keys."""
        await cache.set("ephemeral", "will-expire", ttl=1)
        await asyncio.sleep(1.1)
        assert await cache.exists("ephemeral") is False

    @pytest.mark.asyncio
    async def test_no_ttl_persists(self, cache: CacheService) -> None:
        """Values without TTL should persist indefinitely."""
        await cache.set("persistent", "stays-forever")

        # Should still be there
        result = await cache.get("persistent")
        assert result == "stays-forever"

    @pytest.mark.asyncio
    async def test_set_json_and_get_json(self, cache: CacheService) -> None:
        """Should serialize/deserialize JSON objects."""
        data = {"key": "value", "count": 42, "items": [1, 2, 3]}
        await cache.set_json("json-key", data)

        result = await cache.get_json("json-key")
        assert result == data

    @pytest.mark.asyncio
    async def test_get_json_nonexistent(self, cache: CacheService) -> None:
        """get_json for nonexistent key should return None."""
        result = await cache.get_json("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_json_with_ttl(self, cache: CacheService) -> None:
        """JSON values should support TTL expiration."""
        await cache.set_json("json-ttl", {"temp": True}, ttl=1)

        result = await cache.get_json("json-ttl")
        assert result == {"temp": True}

        await asyncio.sleep(1.1)

        result = await cache.get_json("json-ttl")
        assert result is None

    @pytest.mark.asyncio
    async def test_clear(self, cache: CacheService) -> None:
        """clear() should remove all entries."""
        await cache.set("key1", "value1")
        await cache.set("key2", "value2")
        await cache.set("key3", "value3")

        await cache.clear()

        assert await cache.get("key1") is None
        assert await cache.get("key2") is None
        assert await cache.get("key3") is None

    @pytest.mark.asyncio
    async def test_close_does_not_raise(self, cache: CacheService) -> None:
        """close() should not raise in mock mode."""
        await cache.close()  # Should not raise

    def test_mock_mode_enabled(self) -> None:
        """Cache service should default to mock mode."""
        service = CacheService()
        assert service._mock is True
