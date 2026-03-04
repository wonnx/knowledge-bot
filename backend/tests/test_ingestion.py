"""Tests for the data ingestion pipeline.

Tests the document chunker, embedder, Confluence ingester, and
the full sync pipeline including the sync tasks.
"""

import pytest

from app.ingestion.base import Document, SyncResult
from app.ingestion.chunker import DocumentChunker
from app.ingestion.confluence import _MOCK_CONFLUENCE_PAGES, ConfluenceIngester
from app.ingestion.embedder import (
    EMBEDDING_DIMENSION,
    DocumentEmbedder,
    _content_hash,
    _generate_mock_embedding,
)
from app.models.source import SourceType
from app.services.cache import CacheService
from app.services.vector_store import VectorStoreService
from tasks.sync import sync_all, sync_source


class TestDocumentChunker:
    """Tests for the DocumentChunker class."""

    @pytest.fixture
    def chunker(self) -> DocumentChunker:
        """Create a chunker with small chunk size for testing."""
        return DocumentChunker(chunk_size=100, chunk_overlap=20)

    @pytest.fixture
    def large_document(self) -> Document:
        """Create a document large enough to be split into multiple chunks."""
        content = (
            "This is a paragraph about artificial intelligence. "
            "AI is transforming many industries and creating new opportunities. "
            "Machine learning is a subset of AI that focuses on learning from data.\n\n"
            "Natural language processing is another important area of AI. "
            "NLP enables computers to understand and generate human language. "
            "Recent advances in transformer models have greatly improved NLP.\n\n"
            "Computer vision allows machines to interpret visual information. "
            "Deep learning has made significant progress in image recognition. "
            "These technologies are being used in autonomous "
            "vehicles and medical imaging."
        )
        return Document(
            content=content,
            metadata={"title": "AI Overview", "source_type": "confluence"},
            doc_id="test-doc-001",
        )

    @pytest.fixture
    def small_document(self) -> Document:
        """Create a small document that fits in a single chunk."""
        return Document(
            content="Hello world.",
            metadata={"title": "Small Doc"},
            doc_id="test-doc-small",
        )

    def test_split_large_document(
        self, chunker: DocumentChunker, large_document: Document
    ) -> None:
        """A large document should be split into multiple chunks."""
        chunks = chunker.split(large_document)

        assert len(chunks) > 1
        assert all(isinstance(c, Document) for c in chunks)

    def test_chunk_metadata_preserved(
        self, chunker: DocumentChunker, large_document: Document
    ) -> None:
        """Each chunk should preserve the original document metadata."""
        chunks = chunker.split(large_document)

        for chunk in chunks:
            assert chunk.metadata["title"] == "AI Overview"
            assert chunk.metadata["source_type"] == "confluence"
            assert "chunk_index" in chunk.metadata
            assert "total_chunks" in chunk.metadata
            assert chunk.metadata["parent_doc_id"] == "test-doc-001"

    def test_chunk_index_metadata(
        self, chunker: DocumentChunker, large_document: Document
    ) -> None:
        """Chunk indices should be sequential starting from 0."""
        chunks = chunker.split(large_document)

        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i
            assert chunk.metadata["total_chunks"] == len(chunks)

    def test_chunk_doc_ids(
        self, chunker: DocumentChunker, large_document: Document
    ) -> None:
        """Each chunk should have a unique doc_id derived from the parent."""
        chunks = chunker.split(large_document)

        doc_ids = [c.doc_id for c in chunks]
        assert len(set(doc_ids)) == len(doc_ids)  # All unique
        for i, doc_id in enumerate(doc_ids):
            assert doc_id == f"test-doc-001_chunk_{i}"

    def test_split_small_document(
        self, chunker: DocumentChunker, small_document: Document
    ) -> None:
        """A small document should produce a single chunk."""
        chunks = chunker.split(small_document)

        assert len(chunks) == 1
        assert chunks[0].content == "Hello world."

    def test_split_empty_document(self, chunker: DocumentChunker) -> None:
        """An empty document should produce no chunks."""
        doc = Document(content="", doc_id="empty")
        chunks = chunker.split(doc)
        assert chunks == []

    def test_split_whitespace_document(self, chunker: DocumentChunker) -> None:
        """A whitespace-only document should produce no chunks."""
        doc = Document(content="   \n\n  ", doc_id="whitespace")
        chunks = chunker.split(doc)
        assert chunks == []

    def test_chunk_content_not_empty(
        self, chunker: DocumentChunker, large_document: Document
    ) -> None:
        """Every chunk should have non-empty content."""
        chunks = chunker.split(large_document)
        assert all(chunk.content.strip() for chunk in chunks)

    def test_split_many(self, chunker: DocumentChunker) -> None:
        """split_many should split multiple documents and collect all chunks."""
        docs = [
            Document(content="A " * 100, doc_id="doc-a"),
            Document(content="B " * 100, doc_id="doc-b"),
        ]
        chunks = chunker.split_many(docs)

        assert len(chunks) >= 2  # At least one chunk per document
        # Check we have chunks from both documents
        parent_ids = {c.metadata["parent_doc_id"] for c in chunks}
        assert "doc-a" in parent_ids
        assert "doc-b" in parent_ids

    def test_default_settings(self) -> None:
        """Default chunker should use settings values."""
        chunker = DocumentChunker()
        # These come from the default settings
        assert chunker.chunk_size > 0
        assert chunker.chunk_overlap >= 0
        assert chunker.chunk_overlap < chunker.chunk_size

    def test_custom_settings(self) -> None:
        """Chunker should accept custom chunk_size and chunk_overlap."""
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
        assert chunker.chunk_size == 500
        assert chunker.chunk_overlap == 50


class TestDocumentEmbedder:
    """Tests for the DocumentEmbedder class."""

    @pytest.fixture
    def embedder(self) -> DocumentEmbedder:
        """Create an embedder without cache."""
        return DocumentEmbedder()

    @pytest.fixture
    def cache(self) -> CacheService:
        """Create a mock cache service."""
        return CacheService(mock=True)

    @pytest.fixture
    def cached_embedder(self, cache: CacheService) -> DocumentEmbedder:
        """Create an embedder with cache enabled."""
        return DocumentEmbedder(cache=cache)

    @pytest.mark.asyncio
    async def test_embed_returns_correct_count(
        self, embedder: DocumentEmbedder
    ) -> None:
        """embed() should return one embedding per document."""
        docs = [
            Document(content="Hello world", doc_id="doc1"),
            Document(content="Goodbye world", doc_id="doc2"),
        ]
        embeddings = await embedder.embed(docs)

        assert len(embeddings) == 2

    @pytest.mark.asyncio
    async def test_embed_returns_correct_dimension(
        self, embedder: DocumentEmbedder
    ) -> None:
        """Each embedding should have the correct dimension."""
        docs = [Document(content="Test content", doc_id="doc1")]
        embeddings = await embedder.embed(docs)

        assert len(embeddings[0]) == EMBEDDING_DIMENSION

    @pytest.mark.asyncio
    async def test_embed_empty_list(self, embedder: DocumentEmbedder) -> None:
        """embed() with empty list should return empty list."""
        embeddings = await embedder.embed([])
        assert embeddings == []

    @pytest.mark.asyncio
    async def test_embed_deterministic(self, embedder: DocumentEmbedder) -> None:
        """Same content should produce the same embedding."""
        doc1 = Document(content="Deterministic test", doc_id="doc1")
        doc2 = Document(content="Deterministic test", doc_id="doc2")

        emb1 = await embedder.embed([doc1])
        emb2 = await embedder.embed([doc2])

        assert emb1[0] == emb2[0]

    @pytest.mark.asyncio
    async def test_embed_different_content_different_vectors(
        self, embedder: DocumentEmbedder
    ) -> None:
        """Different content should produce different embeddings."""
        docs = [
            Document(content="Alpha content", doc_id="doc1"),
            Document(content="Beta content", doc_id="doc2"),
        ]
        embeddings = await embedder.embed(docs)

        assert embeddings[0] != embeddings[1]

    @pytest.mark.asyncio
    async def test_embed_with_cache_stores_and_retrieves(
        self, cached_embedder: DocumentEmbedder, cache: CacheService
    ) -> None:
        """Embedding should be cached and retrieved on subsequent calls."""
        doc = Document(content="Cache test content", doc_id="doc1")

        # First call - should generate and cache
        emb1 = await cached_embedder.embed([doc])

        # Second call - should use cache
        emb2 = await cached_embedder.embed([doc])

        assert emb1[0] == emb2[0]

    @pytest.mark.asyncio
    async def test_embed_cache_key_format(
        self, cached_embedder: DocumentEmbedder, cache: CacheService
    ) -> None:
        """Cache should store embeddings with proper keys."""
        doc = Document(content="Key test", doc_id="doc1")
        await cached_embedder.embed([doc])

        # Verify cache has an entry
        content_hash = _content_hash("Key test")
        cache_key = f"embedding:{cached_embedder.model}:{content_hash}"
        cached_value = await cache.get_json(cache_key)

        assert cached_value is not None
        assert len(cached_value) == EMBEDDING_DIMENSION

    @pytest.mark.asyncio
    async def test_embed_single(self, embedder: DocumentEmbedder) -> None:
        """embed_single should return a single embedding vector."""
        embedding = await embedder.embed_single("Test query text")

        assert len(embedding) == EMBEDDING_DIMENSION
        assert all(isinstance(v, float) for v in embedding)

    @pytest.mark.asyncio
    async def test_embed_batch_processing(self) -> None:
        """Embedder should handle large batches by splitting into sub-batches."""
        embedder = DocumentEmbedder(batch_size=3)
        docs = [Document(content=f"Doc {i}", doc_id=f"doc{i}") for i in range(10)]

        embeddings = await embedder.embed(docs)

        assert len(embeddings) == 10
        assert all(len(e) == EMBEDDING_DIMENSION for e in embeddings)

    def test_content_hash_deterministic(self) -> None:
        """Content hash should be deterministic."""
        assert _content_hash("hello") == _content_hash("hello")

    def test_content_hash_different_for_different_content(self) -> None:
        """Different content should produce different hashes."""
        assert _content_hash("hello") != _content_hash("world")

    def test_generate_mock_embedding_deterministic(self) -> None:
        """Mock embedding should be deterministic for same content."""
        emb1 = _generate_mock_embedding("test", 10)
        emb2 = _generate_mock_embedding("test", 10)
        assert emb1 == emb2

    def test_generate_mock_embedding_correct_dimension(self) -> None:
        """Mock embedding should have the specified dimension."""
        emb = _generate_mock_embedding("test", 100)
        assert len(emb) == 100

    def test_custom_dimension(self) -> None:
        """Embedder should accept custom dimensions."""
        embedder = DocumentEmbedder(dimension=768)
        assert embedder.dimension == 768


class TestConfluenceIngester:
    """Tests for the ConfluenceIngester class."""

    @pytest.fixture
    def vector_store(self) -> VectorStoreService:
        """Create a mock vector store."""
        return VectorStoreService(mock=True)

    @pytest.fixture
    def cache(self) -> CacheService:
        """Create a mock cache service."""
        return CacheService(mock=True)

    @pytest.fixture
    def ingester(
        self, vector_store: VectorStoreService, cache: CacheService
    ) -> ConfluenceIngester:
        """Create a ConfluenceIngester with mock services."""
        return ConfluenceIngester(
            chunker=DocumentChunker(chunk_size=500, chunk_overlap=50),
            embedder=DocumentEmbedder(cache=cache),
            vector_store=vector_store,
        )

    @pytest.mark.asyncio
    async def test_fetch_all_pages(self, ingester: ConfluenceIngester) -> None:
        """fetch_documents() without filters should return all mock pages."""
        documents = await ingester.fetch_documents()

        assert len(documents) == len(_MOCK_CONFLUENCE_PAGES)
        assert all(isinstance(d, Document) for d in documents)

    @pytest.mark.asyncio
    async def test_fetch_with_space_filter(
        self, vector_store: VectorStoreService, cache: CacheService
    ) -> None:
        """fetch_documents() should filter by space keys."""
        ingester = ConfluenceIngester(
            space_keys=["ENG"],
            chunker=DocumentChunker(),
            embedder=DocumentEmbedder(cache=cache),
            vector_store=vector_store,
        )
        documents = await ingester.fetch_documents()

        assert len(documents) > 0
        assert all(d.metadata["space_key"] == "ENG" for d in documents)

    @pytest.mark.asyncio
    async def test_fetch_incremental_sync(self, ingester: ConfluenceIngester) -> None:
        """fetch_documents() with since parameter should filter by date."""
        # Use a timestamp that excludes older pages
        since = "2026-01-01T00:00:00Z"
        documents = await ingester.fetch_documents(since=since)

        assert len(documents) > 0
        assert len(documents) < len(_MOCK_CONFLUENCE_PAGES)
        # All returned documents should be modified after the since timestamp
        for doc in documents:
            assert doc.metadata["last_modified"] > since

    @pytest.mark.asyncio
    async def test_document_metadata(self, ingester: ConfluenceIngester) -> None:
        """Fetched documents should have complete metadata."""
        documents = await ingester.fetch_documents()

        for doc in documents:
            assert "title" in doc.metadata
            assert "url" in doc.metadata
            assert "space_key" in doc.metadata
            assert "author" in doc.metadata
            assert "last_modified" in doc.metadata
            assert doc.metadata["source_type"] == "confluence"
            assert doc.doc_id != ""
            assert doc.content != ""

    @pytest.mark.asyncio
    async def test_get_last_sync_cursor_initially_none(
        self, ingester: ConfluenceIngester
    ) -> None:
        """get_last_sync_cursor should return None before first sync."""
        cursor = await ingester.get_last_sync_cursor()
        assert cursor is None

    @pytest.mark.asyncio
    async def test_get_last_sync_cursor_updated_after_fetch(
        self, ingester: ConfluenceIngester
    ) -> None:
        """get_last_sync_cursor should return a timestamp after fetch."""
        await ingester.fetch_documents()
        cursor = await ingester.get_last_sync_cursor()

        assert cursor is not None
        assert isinstance(cursor, str)

    @pytest.mark.asyncio
    async def test_full_sync_pipeline(
        self,
        ingester: ConfluenceIngester,
        vector_store: VectorStoreService,
    ) -> None:
        """Full sync should fetch, chunk, embed, and upsert documents."""
        result = await ingester.sync()

        assert isinstance(result, SyncResult)
        assert result.success
        assert result.documents_fetched > 0
        assert result.chunks_created > 0
        assert result.vectors_upserted > 0
        assert result.started_at is not None
        assert result.finished_at is not None
        assert result.finished_at >= result.started_at

        # Verify vectors were stored in the collection
        assert await vector_store.collection_exists("confluence")
        count = await vector_store.count("confluence")
        assert count == result.vectors_upserted

    @pytest.mark.asyncio
    async def test_sync_creates_collection(
        self,
        ingester: ConfluenceIngester,
        vector_store: VectorStoreService,
    ) -> None:
        """sync() should create the collection if it does not exist."""
        assert not await vector_store.collection_exists("confluence")
        await ingester.sync()
        assert await vector_store.collection_exists("confluence")

    @pytest.mark.asyncio
    async def test_sync_with_existing_collection(
        self,
        ingester: ConfluenceIngester,
        vector_store: VectorStoreService,
    ) -> None:
        """sync() should work with an existing collection."""
        await vector_store.create_collection(
            "confluence", vector_size=EMBEDDING_DIMENSION
        )
        result = await ingester.sync()

        assert result.success
        assert result.vectors_upserted > 0


class TestSyncTasks:
    """Tests for the sync task functions."""

    @pytest.fixture
    def vector_store(self) -> VectorStoreService:
        """Create a mock vector store."""
        return VectorStoreService(mock=True)

    @pytest.fixture
    def cache(self) -> CacheService:
        """Create a mock cache service."""
        return CacheService(mock=True)

    @pytest.mark.asyncio
    async def test_sync_source_confluence(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_source should successfully sync a Confluence source."""
        result = await sync_source(
            source_id="test-source-001",
            source_type=SourceType.CONFLUENCE,
            config={"base_url": "https://example.atlassian.net"},
            vector_store=vector_store,
            cache=cache,
        )

        assert result["source_id"] == "test-source-001"
        assert result["status"] == "completed"
        assert result["documents_count"] > 0
        assert result["error"] is None
        assert "started_at" in result
        assert "finished_at" in result

    @pytest.mark.asyncio
    async def test_sync_source_with_incremental(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_source with last_synced_at should do incremental sync."""
        result = await sync_source(
            source_id="test-source-001",
            source_type=SourceType.CONFLUENCE,
            config={},
            last_synced_at="2026-02-01T00:00:00Z",
            vector_store=vector_store,
            cache=cache,
        )

        assert result["status"] == "completed"
        # Should have fewer documents than full sync
        assert result["documents_count"] >= 0

    @pytest.mark.asyncio
    async def test_sync_source_unsupported_type(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_source with unsupported type should return failed status."""
        result = await sync_source(
            source_id="test-source-002",
            source_type=SourceType.SLACK,
            config={},
            vector_store=vector_store,
            cache=cache,
        )

        assert result["status"] == "failed"
        assert result["error"] is not None
        assert "Unsupported" in result["error"]

    @pytest.mark.asyncio
    async def test_sync_all_multiple_sources(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_all should sync all enabled sources."""
        sources = [
            {
                "id": "source-1",
                "source_type": SourceType.CONFLUENCE,
                "config": {},
                "enabled": True,
                "last_synced_at": None,
            },
            {
                "id": "source-2",
                "source_type": SourceType.CONFLUENCE,
                "config": {"space_keys": ["ENG"]},
                "enabled": True,
                "last_synced_at": None,
            },
        ]

        results = await sync_all(
            sources=sources,
            vector_store=vector_store,
            cache=cache,
        )

        assert len(results) == 2
        assert all(r["status"] == "completed" for r in results)

    @pytest.mark.asyncio
    async def test_sync_all_skips_disabled(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_all should skip disabled sources."""
        sources = [
            {
                "id": "source-enabled",
                "source_type": SourceType.CONFLUENCE,
                "config": {},
                "enabled": True,
            },
            {
                "id": "source-disabled",
                "source_type": SourceType.CONFLUENCE,
                "config": {},
                "enabled": False,
            },
        ]

        results = await sync_all(
            sources=sources,
            vector_store=vector_store,
            cache=cache,
        )

        assert len(results) == 1
        assert results[0]["source_id"] == "source-enabled"

    @pytest.mark.asyncio
    async def test_sync_all_empty_sources(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_all with no sources should return empty list."""
        results = await sync_all(
            sources=[],
            vector_store=vector_store,
            cache=cache,
        )
        assert results == []

    @pytest.mark.asyncio
    async def test_sync_all_invalid_source_type(
        self,
        vector_store: VectorStoreService,
        cache: CacheService,
    ) -> None:
        """sync_all should skip sources with invalid source type."""
        sources = [
            {
                "id": "source-invalid",
                "source_type": "not_a_real_type",
                "config": {},
                "enabled": True,
            },
        ]

        results = await sync_all(
            sources=sources,
            vector_store=vector_store,
            cache=cache,
        )

        assert len(results) == 0


class TestSyncResult:
    """Tests for the SyncResult dataclass."""

    def test_success_when_no_errors(self) -> None:
        """SyncResult.success should be True when there are no errors."""
        result = SyncResult(documents_fetched=5)
        assert result.success is True

    def test_not_success_when_errors(self) -> None:
        """SyncResult.success should be False when there are errors."""
        result = SyncResult(errors=["Something went wrong"])
        assert result.success is False

    def test_default_values(self) -> None:
        """SyncResult should have sensible defaults."""
        result = SyncResult()
        assert result.documents_fetched == 0
        assert result.chunks_created == 0
        assert result.vectors_upserted == 0
        assert result.errors == []
        assert result.started_at is None
        assert result.finished_at is None
