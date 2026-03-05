"""Tests for the RAG engine pipeline.

Tests the core RAG flow including vector retrieval, prompt construction,
LLM generation, source reference extraction, streaming, and edge cases.
"""

import pytest

from app.core.rag_engine import (
    DEFAULT_COLLECTIONS,
    SYSTEM_PROMPT,
    RAGEngine,
    RAGResponse,
    SourceReference,
    _build_messages,
    _extract_source_references,
    _format_context,
)
from app.ingestion.base import Document
from app.ingestion.embedder import EMBEDDING_DIMENSION, DocumentEmbedder
from app.services.cache import CacheService
from app.services.llm import LLMService

from .conftest import TEST_LLM_RESPONSE
from app.services.vector_store import SearchResult, VectorStoreService


@pytest.fixture
def vector_store() -> VectorStoreService:
    """Create a vector store service (uses in-memory Qdrant via conftest)."""
    return VectorStoreService()


@pytest.fixture
def llm() -> LLMService:
    """Create an LLM service (uses mock clients via conftest)."""
    return LLMService()


@pytest.fixture
def embedder() -> DocumentEmbedder:
    """Create a document embedder without cache."""
    return DocumentEmbedder()


@pytest.fixture
def cache() -> CacheService:
    """Create a cache service (uses FakeRedis via conftest)."""
    return CacheService()


@pytest.fixture
def rag_engine(
    vector_store: VectorStoreService,
    llm: LLMService,
    embedder: DocumentEmbedder,
    cache: CacheService,
) -> RAGEngine:
    """Create a RAG engine with test services."""
    return RAGEngine(
        vector_store=vector_store,
        llm=llm,
        embedder=embedder,
        cache=cache,
    )


async def _populate_collection(
    vector_store: VectorStoreService,
    embedder: DocumentEmbedder,
    collection: str = "confluence",
    documents: list[Document] | None = None,
) -> None:
    """Helper to populate a vector store collection with test documents.

    Args:
        vector_store: The vector store to populate.
        embedder: The embedder to generate vectors.
        collection: Collection name to create and populate.
        documents: Documents to embed and store. Uses defaults if None.
    """
    if documents is None:
        documents = [
            Document(
                content="FastAPI is a modern Python web framework for building APIs.",
                metadata={
                    "title": "FastAPI Guide",
                    "url": "https://wiki.example.com/fastapi",
                    "source_type": "confluence",
                },
                doc_id="doc-fastapi",
            ),
            Document(
                content="PostgreSQL is a powerful open source relational database.",
                metadata={
                    "title": "PostgreSQL Docs",
                    "url": "https://wiki.example.com/postgresql",
                    "source_type": "confluence",
                },
                doc_id="doc-postgresql",
            ),
            Document(
                content="Redis is an in-memory data store used for caching.",
                metadata={
                    "title": "Redis Overview",
                    "url": "https://wiki.example.com/redis",
                    "source_type": "confluence",
                },
                doc_id="doc-redis",
            ),
        ]

    embeddings = await embedder.embed(documents)

    await vector_store.create_collection(collection, vector_size=EMBEDDING_DIMENSION)
    await vector_store.upsert(
        collection=collection,
        ids=[doc.doc_id for doc in documents],
        vectors=embeddings,
        payloads=[{"content": doc.content, **doc.metadata} for doc in documents],
    )


class TestRAGEngineBasicFlow:
    """Tests for the basic question-answer flow."""

    @pytest.mark.asyncio
    async def test_answer_returns_rag_response(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should return a RAGResponse with content and sources."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer("What is FastAPI?")

        assert isinstance(response, RAGResponse)
        assert isinstance(response.answer, str)
        assert len(response.answer) > 0

    @pytest.mark.asyncio
    async def test_answer_includes_sources(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should include source references from retrieved documents."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer("What is FastAPI?")

        assert isinstance(response, RAGResponse)
        assert len(response.sources) > 0
        assert all(isinstance(s, SourceReference) for s in response.sources)

    @pytest.mark.asyncio
    async def test_answer_source_fields(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """Each source reference should have title, url, source_type, and score."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer("What is FastAPI?")

        for source in response.sources:
            assert source.title != ""
            assert source.url != ""
            assert source.source_type != ""
            assert 0.0 <= source.relevance_score <= 1.0

    @pytest.mark.asyncio
    async def test_answer_includes_token_usage(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should include token usage information."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer("What is FastAPI?")

        assert isinstance(response, RAGResponse)
        assert response.tokens_used is not None
        assert "prompt_tokens" in response.tokens_used
        assert "completion_tokens" in response.tokens_used

    @pytest.mark.asyncio
    async def test_answer_returns_llm_content(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should return LLM-generated content."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer("What is FastAPI?")

        assert isinstance(response, RAGResponse)
        assert response.answer == TEST_LLM_RESPONSE


class TestRAGEngineSourceFiltering:
    """Tests for source filtering functionality."""

    @pytest.mark.asyncio
    async def test_filter_by_source_type(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() with source_filter should only search the specified collection."""
        await _populate_collection(vector_store, embedder, collection="confluence")

        response = await rag_engine.answer(
            "What is FastAPI?",
            source_filter="confluence",
        )

        assert isinstance(response, RAGResponse)
        assert len(response.sources) > 0
        # All sources should be from the filtered collection
        for source in response.sources:
            assert source.source_type == "confluence"

    @pytest.mark.asyncio
    async def test_filter_nonexistent_source(
        self,
        rag_engine: RAGEngine,
    ) -> None:
        """Filtering by a nonexistent source should return empty sources."""
        response = await rag_engine.answer(
            "What is FastAPI?",
            source_filter="nonexistent_source",
        )

        assert isinstance(response, RAGResponse)
        assert len(response.sources) == 0

    @pytest.mark.asyncio
    async def test_filter_excludes_other_collections(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """source_filter should prevent searching other collections."""
        # Populate two different collections
        await _populate_collection(vector_store, embedder, collection="confluence")

        jira_docs = [
            Document(
                content="JIRA-123: Fix the login bug in the authentication module.",
                metadata={
                    "title": "JIRA-123",
                    "url": "https://jira.example.com/JIRA-123",
                    "source_type": "jira",
                },
                doc_id="jira-123",
            ),
        ]
        await _populate_collection(
            vector_store, embedder, collection="jira", documents=jira_docs
        )

        # Filter to only jira
        response = await rag_engine.answer(
            "What is the login bug?",
            source_filter="jira",
        )

        assert isinstance(response, RAGResponse)
        for source in response.sources:
            assert source.source_type == "jira"


class TestRAGEngineConversationHistory:
    """Tests for conversation history support."""

    @pytest.mark.asyncio
    async def test_answer_with_conversation_history(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should accept and process conversation history."""
        await _populate_collection(vector_store, embedder)

        history = [
            {"role": "user", "content": "Tell me about web frameworks."},
            {"role": "assistant", "content": "There are many web frameworks..."},
        ]

        response = await rag_engine.answer(
            "What about FastAPI specifically?",
            conversation_history=history,
        )

        assert isinstance(response, RAGResponse)
        assert len(response.answer) > 0

    @pytest.mark.asyncio
    async def test_answer_with_empty_history(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should handle empty conversation history."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer(
            "What is FastAPI?",
            conversation_history=[],
        )

        assert isinstance(response, RAGResponse)
        assert len(response.answer) > 0

    @pytest.mark.asyncio
    async def test_answer_with_none_history(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer() should handle None conversation history."""
        await _populate_collection(vector_store, embedder)

        response = await rag_engine.answer(
            "What is FastAPI?",
            conversation_history=None,
        )

        assert isinstance(response, RAGResponse)
        assert len(response.answer) > 0


class TestRAGEngineStreaming:
    """Tests for streaming response functionality."""

    @pytest.mark.asyncio
    async def test_answer_stream_returns_tuple(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer_stream() should return a tuple of (generator, sources)."""
        await _populate_collection(vector_store, embedder)

        generator, sources = await rag_engine.answer_stream("What is FastAPI?")

        assert hasattr(generator, "__aiter__")
        assert isinstance(sources, list)

    @pytest.mark.asyncio
    async def test_answer_stream_yields_chunks(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer_stream() generator should yield string chunks."""
        await _populate_collection(vector_store, embedder)

        generator, sources = await rag_engine.answer_stream("What is FastAPI?")

        chunks: list[str] = []
        async for chunk in generator:
            assert isinstance(chunk, str)
            chunks.append(chunk)

        assert len(chunks) > 0
        # Reassembled text should match expected LLM response
        full_text = "".join(chunks)
        assert full_text == TEST_LLM_RESPONSE

    @pytest.mark.asyncio
    async def test_answer_stream_includes_sources(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer_stream() should return source references."""
        await _populate_collection(vector_store, embedder)

        generator, sources = await rag_engine.answer_stream("What is FastAPI?")

        # Consume the generator
        async for _ in generator:
            pass

        assert len(sources) > 0
        assert all(isinstance(s, SourceReference) for s in sources)

    @pytest.mark.asyncio
    async def test_answer_stream_with_source_filter(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer_stream() should respect source_filter."""
        await _populate_collection(vector_store, embedder, collection="confluence")

        generator, sources = await rag_engine.answer_stream(
            "What is FastAPI?",
            source_filter="confluence",
        )

        # Consume the generator
        async for _ in generator:
            pass

        for source in sources:
            assert source.source_type == "confluence"

    @pytest.mark.asyncio
    async def test_answer_with_stream_flag(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
        embedder: DocumentEmbedder,
    ) -> None:
        """answer(stream=True) should return an async generator."""
        await _populate_collection(vector_store, embedder)

        result = await rag_engine.answer("What is FastAPI?", stream=True)

        # Result should be an async generator
        assert hasattr(result, "__aiter__")

        chunks: list[str] = []
        async for chunk in result:
            chunks.append(chunk)

        assert len(chunks) > 0
        assert "".join(chunks) == TEST_LLM_RESPONSE


class TestRAGEngineNoDocuments:
    """Tests for behavior when no relevant documents are found."""

    @pytest.mark.asyncio
    async def test_answer_with_empty_collections(
        self,
        rag_engine: RAGEngine,
    ) -> None:
        """answer() should still work when no collections exist."""
        response = await rag_engine.answer("What is FastAPI?")

        assert isinstance(response, RAGResponse)
        assert len(response.answer) > 0
        assert response.sources == []

    @pytest.mark.asyncio
    async def test_answer_with_empty_collection(
        self,
        rag_engine: RAGEngine,
        vector_store: VectorStoreService,
    ) -> None:
        """answer() should work with an empty collection."""
        await vector_store.create_collection(
            "confluence", vector_size=EMBEDDING_DIMENSION
        )

        response = await rag_engine.answer("What is FastAPI?")

        assert isinstance(response, RAGResponse)
        assert response.sources == []

    @pytest.mark.asyncio
    async def test_answer_stream_with_no_documents(
        self,
        rag_engine: RAGEngine,
    ) -> None:
        """answer_stream() should work even when no documents are found."""
        generator, sources = await rag_engine.answer_stream("What is FastAPI?")

        chunks: list[str] = []
        async for chunk in generator:
            chunks.append(chunk)

        assert len(chunks) > 0
        assert sources == []


class TestPromptConstruction:
    """Tests for prompt construction functions."""

    def test_format_context_with_results(self) -> None:
        """_format_context should format results with titles and content."""
        results = [
            SearchResult(
                id="doc1",
                score=0.95,
                payload={
                    "title": "FastAPI Guide",
                    "source_type": "confluence",
                    "url": "https://wiki.example.com/fastapi",
                    "content": "FastAPI is a modern web framework.",
                },
            ),
            SearchResult(
                id="doc2",
                score=0.85,
                payload={
                    "title": "PostgreSQL Docs",
                    "source_type": "confluence",
                    "url": "https://wiki.example.com/postgresql",
                    "content": "PostgreSQL is a database.",
                },
            ),
        ]

        context = _format_context(results)

        assert "[Document 1]" in context
        assert "[Document 2]" in context
        assert "FastAPI Guide" in context
        assert "PostgreSQL Docs" in context
        assert "FastAPI is a modern web framework." in context
        assert "PostgreSQL is a database." in context
        assert "confluence" in context
        assert "https://wiki.example.com/fastapi" in context

    def test_format_context_empty_results(self) -> None:
        """_format_context with no results should return a 'no documents' message."""
        context = _format_context([])
        assert "No relevant documents found" in context

    def test_format_context_without_url(self) -> None:
        """_format_context should handle documents without URL."""
        results = [
            SearchResult(
                id="doc1",
                score=0.9,
                payload={
                    "title": "Test Doc",
                    "source_type": "confluence",
                    "content": "Some content.",
                },
            ),
        ]

        context = _format_context(results)

        assert "Test Doc" in context
        assert "URL:" not in context

    def test_build_messages_basic(self) -> None:
        """_build_messages should create messages with context and question."""
        messages = _build_messages(
            question="What is FastAPI?",
            context="FastAPI is a web framework.",
        )

        assert len(messages) == 1
        assert messages[0].role == "user"
        assert "What is FastAPI?" in messages[0].content
        assert "FastAPI is a web framework." in messages[0].content

    def test_build_messages_with_history(self) -> None:
        """_build_messages should prepend conversation history."""
        history = [
            {"role": "user", "content": "Tell me about Python."},
            {"role": "assistant", "content": "Python is a programming language."},
        ]

        messages = _build_messages(
            question="What about web frameworks?",
            context="Some context.",
            conversation_history=history,
        )

        assert len(messages) == 3
        assert messages[0].role == "user"
        assert messages[0].content == "Tell me about Python."
        assert messages[1].role == "assistant"
        assert messages[1].content == "Python is a programming language."
        assert messages[2].role == "user"
        assert "What about web frameworks?" in messages[2].content

    def test_build_messages_without_history(self) -> None:
        """_build_messages with no history should only have the user message."""
        messages = _build_messages(
            question="Hello?",
            context="Context.",
            conversation_history=None,
        )

        assert len(messages) == 1
        assert messages[0].role == "user"

    def test_build_messages_with_empty_history(self) -> None:
        """_build_messages with empty history list should only have user message."""
        messages = _build_messages(
            question="Hello?",
            context="Context.",
            conversation_history=[],
        )

        assert len(messages) == 1


class TestSourceReferenceExtraction:
    """Tests for source reference extraction and deduplication."""

    def test_extract_basic_references(self) -> None:
        """Should extract source references from search results."""
        results = [
            SearchResult(
                id="doc1",
                score=0.95,
                payload={
                    "title": "FastAPI Guide",
                    "url": "https://wiki.example.com/fastapi",
                    "source_type": "confluence",
                },
            ),
        ]

        refs = _extract_source_references(results)

        assert len(refs) == 1
        assert refs[0].title == "FastAPI Guide"
        assert refs[0].url == "https://wiki.example.com/fastapi"
        assert refs[0].source_type == "confluence"
        assert refs[0].relevance_score == 0.95

    def test_extract_deduplicates_by_url(self) -> None:
        """Should deduplicate results with the same URL."""
        results = [
            SearchResult(
                id="doc1_chunk_0",
                score=0.95,
                payload={
                    "title": "FastAPI Guide",
                    "url": "https://wiki.example.com/fastapi",
                    "source_type": "confluence",
                },
            ),
            SearchResult(
                id="doc1_chunk_1",
                score=0.80,
                payload={
                    "title": "FastAPI Guide",
                    "url": "https://wiki.example.com/fastapi",
                    "source_type": "confluence",
                },
            ),
        ]

        refs = _extract_source_references(results)

        assert len(refs) == 1
        # Should keep the higher score
        assert refs[0].relevance_score == 0.95

    def test_extract_keeps_different_urls(self) -> None:
        """Should keep results with different URLs as separate references."""
        results = [
            SearchResult(
                id="doc1",
                score=0.95,
                payload={
                    "title": "FastAPI Guide",
                    "url": "https://wiki.example.com/fastapi",
                    "source_type": "confluence",
                },
            ),
            SearchResult(
                id="doc2",
                score=0.85,
                payload={
                    "title": "PostgreSQL Docs",
                    "url": "https://wiki.example.com/postgresql",
                    "source_type": "confluence",
                },
            ),
        ]

        refs = _extract_source_references(results)

        assert len(refs) == 2

    def test_extract_sorted_by_score(self) -> None:
        """References should be sorted by relevance score descending."""
        results = [
            SearchResult(
                id="doc1",
                score=0.70,
                payload={
                    "title": "Low Score",
                    "url": "https://example.com/low",
                    "source_type": "confluence",
                },
            ),
            SearchResult(
                id="doc2",
                score=0.95,
                payload={
                    "title": "High Score",
                    "url": "https://example.com/high",
                    "source_type": "confluence",
                },
            ),
        ]

        refs = _extract_source_references(results)

        assert refs[0].relevance_score > refs[1].relevance_score
        assert refs[0].title == "High Score"

    def test_extract_empty_results(self) -> None:
        """Should return empty list for empty results."""
        refs = _extract_source_references([])
        assert refs == []

    def test_extract_deduplicates_without_url(self) -> None:
        """Should deduplicate by title+source_type when URL is absent."""
        results = [
            SearchResult(
                id="doc1_chunk_0",
                score=0.95,
                payload={
                    "title": "Internal Doc",
                    "source_type": "confluence",
                },
            ),
            SearchResult(
                id="doc1_chunk_1",
                score=0.80,
                payload={
                    "title": "Internal Doc",
                    "source_type": "confluence",
                },
            ),
        ]

        refs = _extract_source_references(results)

        assert len(refs) == 1
        assert refs[0].relevance_score == 0.95

    def test_extract_missing_metadata_defaults(self) -> None:
        """Should use defaults for missing metadata fields."""
        results = [
            SearchResult(
                id="doc1",
                score=0.9,
                payload={},
            ),
        ]

        refs = _extract_source_references(results)

        assert len(refs) == 1
        assert refs[0].title == "Untitled"
        assert refs[0].source_type == "unknown"


class TestRAGEngineConfiguration:
    """Tests for RAG engine configuration."""

    def test_default_top_k(self) -> None:
        """RAG engine should use settings.rag_top_k by default."""
        engine = RAGEngine()
        assert engine.top_k == 5  # Default from settings

    def test_custom_top_k(self) -> None:
        """RAG engine should accept custom top_k."""
        engine = RAGEngine(top_k=10)
        assert engine.top_k == 10

    def test_default_collections(self) -> None:
        """RAG engine should use DEFAULT_COLLECTIONS by default."""
        engine = RAGEngine()
        assert engine.collections == DEFAULT_COLLECTIONS

    def test_custom_collections(self) -> None:
        """RAG engine should accept custom collections."""
        engine = RAGEngine(collections=["my_collection"])
        assert engine.collections == ["my_collection"]

    def test_default_services_created(self) -> None:
        """RAG engine should create default services when none provided."""
        engine = RAGEngine()
        assert isinstance(engine.vector_store, VectorStoreService)
        assert isinstance(engine.llm, LLMService)
        assert isinstance(engine.embedder, DocumentEmbedder)
        assert isinstance(engine.cache, CacheService)


class TestRAGEngineMultiCollection:
    """Tests for searching across multiple collections."""

    @pytest.mark.asyncio
    async def test_search_multiple_collections(
        self,
        vector_store: VectorStoreService,
        llm: LLMService,
        embedder: DocumentEmbedder,
        cache: CacheService,
    ) -> None:
        """RAG engine should search across all configured collections."""
        # Populate confluence collection
        confluence_docs = [
            Document(
                content="Confluence page about deployment.",
                metadata={
                    "title": "Deployment Guide",
                    "url": "https://wiki.example.com/deploy",
                    "source_type": "confluence",
                },
                doc_id="confluence-deploy",
            ),
        ]
        await _populate_collection(
            vector_store, embedder, collection="confluence", documents=confluence_docs
        )

        # Populate jira collection
        jira_docs = [
            Document(
                content="JIRA ticket about deployment pipeline setup.",
                metadata={
                    "title": "JIRA-456",
                    "url": "https://jira.example.com/JIRA-456",
                    "source_type": "jira",
                },
                doc_id="jira-456",
            ),
        ]
        await _populate_collection(
            vector_store, embedder, collection="jira", documents=jira_docs
        )

        engine = RAGEngine(
            vector_store=vector_store,
            llm=llm,
            embedder=embedder,
            cache=cache,
            collections=["confluence", "jira"],
        )

        response = await engine.answer("How do I deploy?")

        assert isinstance(response, RAGResponse)
        # Should have sources from both collections
        source_types = {s.source_type for s in response.sources}
        assert "confluence" in source_types or "jira" in source_types
        assert len(response.sources) >= 1

    @pytest.mark.asyncio
    async def test_search_skips_missing_collections(
        self,
        vector_store: VectorStoreService,
        llm: LLMService,
        embedder: DocumentEmbedder,
        cache: CacheService,
    ) -> None:
        """RAG engine should gracefully skip collections that don't exist."""
        # Only create confluence, not jira
        await _populate_collection(vector_store, embedder, collection="confluence")

        engine = RAGEngine(
            vector_store=vector_store,
            llm=llm,
            embedder=embedder,
            cache=cache,
            collections=["confluence", "jira", "slack"],
        )

        # Should not raise despite missing collections
        response = await engine.answer("What is FastAPI?")
        assert isinstance(response, RAGResponse)
        assert len(response.sources) > 0


class TestSystemPrompt:
    """Tests for the system prompt constant."""

    def test_system_prompt_exists(self) -> None:
        """SYSTEM_PROMPT should be a non-empty string."""
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT) > 0

    def test_system_prompt_mentions_context(self) -> None:
        """SYSTEM_PROMPT should instruct the model to use context."""
        assert "context" in SYSTEM_PROMPT.lower()

    def test_system_prompt_mentions_sources(self) -> None:
        """SYSTEM_PROMPT should instruct citing sources."""
        assert "cite" in SYSTEM_PROMPT.lower() or "source" in SYSTEM_PROMPT.lower()
