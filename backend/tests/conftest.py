"""Shared test fixtures for the test suite.

Provides database session fixtures using an in-memory SQLite database,
common test data factories, and autouse fixtures that mock external
services (Qdrant, Redis, OpenAI, Anthropic, Google OAuth) so tests
run without real infrastructure.
"""

import hashlib
import random
import time
import uuid
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import settings
from app.models.base import Base
from app.models.user import User, UserRole

# =============================================================================
# Test constants
# =============================================================================

TEST_LLM_RESPONSE = (
    "Based on the available knowledge base documents, "
    "here is the relevant information for your question."
)

# =============================================================================
# FakeRedis: in-memory Redis mock
# =============================================================================


class FakeRedis:
    """In-memory Redis mock implementing the subset used by CacheService."""

    def __init__(self, **kwargs):
        self._data: dict[str, str] = {}
        self._expiry: dict[str, float] = {}

    def _cleanup(self, key: str) -> None:
        if key in self._expiry and time.time() > self._expiry[key]:
            self._data.pop(key, None)
            self._expiry.pop(key, None)

    async def get(self, key: str) -> str | None:
        self._cleanup(key)
        return self._data.get(key)

    async def set(self, key: str, value: str) -> None:
        self._data[key] = value
        self._expiry.pop(key, None)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self._data[key] = value
        self._expiry[key] = time.time() + ttl

    async def delete(self, *keys: str) -> int:
        count = 0
        for key in keys:
            if key in self._data:
                del self._data[key]
                self._expiry.pop(key, None)
                count += 1
        return count

    async def exists(self, *keys: str) -> int:
        count = 0
        for key in keys:
            self._cleanup(key)
            if key in self._data:
                count += 1
        return count

    async def flushdb(self) -> None:
        self._data.clear()
        self._expiry.clear()

    async def close(self) -> None:
        pass


# =============================================================================
# Mock OpenAI embeddings
# =============================================================================


def _mock_embedding(text: str, dimension: int = 1536) -> list[float]:
    """Generate a deterministic embedding from text content."""
    seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    embedding = [rng.gauss(0, 1) for _ in range(dimension)]
    norm = sum(x * x for x in embedding) ** 0.5
    if norm > 0:
        embedding = [x / norm for x in embedding]
    return embedding


class _MockEmbeddingItem:
    def __init__(self, embedding: list[float]):
        self.embedding = embedding


class _MockEmbeddingResponse:
    def __init__(self, data: list[_MockEmbeddingItem]):
        self.data = data


class _MockEmbeddings:
    async def create(self, *, input: list[str], model: str) -> _MockEmbeddingResponse:
        data = [_MockEmbeddingItem(_mock_embedding(text)) for text in input]
        return _MockEmbeddingResponse(data)


class MockOpenAIForEmbeddings:
    """Mock OpenAI client that only supports embeddings."""

    def __init__(self, **kwargs):
        self.embeddings = _MockEmbeddings()


# =============================================================================
# Mock LLM clients
# =============================================================================

# -- Anthropic mocks --


class _MockAnthropicUsage:
    def __init__(self):
        self.input_tokens = 10
        self.output_tokens = 20


class _MockAnthropicContentBlock:
    def __init__(self, text: str):
        self.text = text


class _MockAnthropicMessageResponse:
    def __init__(self):
        self.content = [_MockAnthropicContentBlock(TEST_LLM_RESPONSE)]
        self.model = "claude-sonnet-4-20250514"
        self.usage = _MockAnthropicUsage()


class _MockAnthropicStreamContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    @property
    def text_stream(self):
        return self._aiter_text()

    async def _aiter_text(self):
        for i in range(0, len(TEST_LLM_RESPONSE), 10):
            yield TEST_LLM_RESPONSE[i : i + 10]


class _MockAnthropicMessages:
    async def create(self, **kwargs):
        return _MockAnthropicMessageResponse()

    def stream(self, **kwargs):
        return _MockAnthropicStreamContext()


class MockAnthropicClient:
    """Mock Anthropic async client."""

    def __init__(self, **kwargs):
        self.messages = _MockAnthropicMessages()


# -- OpenAI LLM mocks --


class _MockOpenAILLMUsage:
    def __init__(self):
        self.prompt_tokens = 10
        self.completion_tokens = 20


class _MockOpenAILLMChoice:
    def __init__(self):
        self.message = MagicMock(content=TEST_LLM_RESPONSE)


class _MockOpenAILLMResponse:
    def __init__(self):
        self.choices = [_MockOpenAILLMChoice()]
        self.model = "gpt-4o"
        self.usage = _MockOpenAILLMUsage()


class _MockOpenAIStreamDelta:
    def __init__(self, content: str):
        self.content = content


class _MockOpenAIStreamChoice:
    def __init__(self, content: str):
        self.delta = _MockOpenAIStreamDelta(content)


class _MockOpenAIStreamChunk:
    def __init__(self, content: str):
        self.choices = [_MockOpenAIStreamChoice(content)]


class _MockOpenAIStreamResponse:
    def __init__(self):
        self._chunks = [
            TEST_LLM_RESPONSE[i : i + 10]
            for i in range(0, len(TEST_LLM_RESPONSE), 10)
        ]

    def __aiter__(self):
        return self._aiter_chunks()

    async def _aiter_chunks(self):
        for chunk_text in self._chunks:
            yield _MockOpenAIStreamChunk(chunk_text)


class _MockOpenAIChatCompletions:
    async def create(self, **kwargs):
        if kwargs.get("stream"):
            return _MockOpenAIStreamResponse()
        return _MockOpenAILLMResponse()


class _MockOpenAIChat:
    def __init__(self):
        self.completions = _MockOpenAIChatCompletions()


class MockOpenAIClientForLLM:
    """Mock OpenAI client for LLM chat."""

    def __init__(self, **kwargs):
        self.chat = _MockOpenAIChat()


# =============================================================================
# Autouse fixtures - mock external services
# =============================================================================


@pytest.fixture(autouse=True)
def _disable_email_domain_restriction():
    """Disable email domain restriction for all tests."""
    with patch.object(settings, "allowed_email_domain", ""):
        yield


@pytest.fixture(autouse=True)
def _mock_qdrant():
    """Use in-memory Qdrant for all tests."""
    from qdrant_client import QdrantClient

    from app.services.vector_store import VectorStoreService

    def patched_init(self, url=None):
        self.url = url or "memory"
        self._client = QdrantClient(location=":memory:")

    with patch.object(VectorStoreService, "__init__", patched_init):
        yield


@pytest.fixture(autouse=True)
def _mock_redis():
    """Use in-memory FakeRedis for all tests."""
    with patch(
        "app.services.cache.aioredis.from_url",
        side_effect=lambda *a, **kw: FakeRedis(),
    ):
        yield


@pytest.fixture(autouse=True)
def _mock_openai_embeddings():
    """Mock OpenAI embeddings API with deterministic vectors."""
    with patch(
        "app.ingestion.embedder.AsyncOpenAI",
        MockOpenAIForEmbeddings,
    ):
        yield


@pytest.fixture(autouse=True)
def _mock_llm_keys():
    """Set dummy API keys so LLMService constructor doesn't fail."""
    with (
        patch.object(settings, "anthropic_api_key", "sk-ant-test-key"),
        patch.object(settings, "openai_api_key", "sk-test-key"),
    ):
        yield


@pytest.fixture(autouse=True)
def _mock_llm_clients():
    """Mock LLM API clients (Anthropic and OpenAI)."""
    with (
        patch("anthropic.AsyncAnthropic", MockAnthropicClient),
        patch("openai.AsyncOpenAI", MockOpenAIClientForLLM),
    ):
        yield


@pytest.fixture(autouse=True)
def _mock_google_oauth():
    """Mock Google OAuth token verification."""

    def mock_verify(token, request, client_id):
        if not token or not token.strip():
            raise ValueError("Invalid token")

        if token.startswith("mock-"):
            email = token[5:]
            name_parts = email.split("@")[0].split(".")
            name = " ".join(p.capitalize() for p in name_parts)
            return {
                "sub": f"google-{email}",
                "email": email,
                "name": name,
                "picture": f"https://example.com/photos/{email}",
            }

        return {
            "sub": "google-mock-user-12345",
            "email": "user@example.com",
            "name": "Mock User",
            "picture": None,
        }

    with patch(
        "app.core.auth.google_id_token.verify_oauth2_token",
        side_effect=mock_verify,
    ):
        yield


# =============================================================================
# Database fixtures
# =============================================================================


@pytest_asyncio.fixture
async def async_engine():
    """Create an in-memory SQLite async engine for testing.

    Yields:
        The async engine instance. Tables are created before and
        dropped after each test.
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(async_engine) -> AsyncSession:
    """Provide an async database session for testing.

    Args:
        async_engine: The test async engine fixture.

    Yields:
        An async SQLAlchemy session.
    """
    session_factory = async_sessionmaker(
        async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        yield session


@pytest.fixture
def sample_user_id() -> uuid.UUID:
    """Provide a deterministic UUID for test users.

    Returns:
        A fixed UUID for use in tests.
    """
    return uuid.UUID("12345678-1234-5678-1234-567812345678")


@pytest_asyncio.fixture
async def sample_user(db_session: AsyncSession, sample_user_id: uuid.UUID) -> User:
    """Create and persist a sample user in the test database.

    Args:
        db_session: The test database session.
        sample_user_id: The deterministic user UUID.

    Returns:
        The persisted User instance.
    """
    user = User(
        id=sample_user_id,
        email="testuser@example.com",
        name="Test User",
        google_id="google-test-12345",
        role=UserRole.USER,
        avatar_url="https://example.com/avatar.png",
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user


@pytest_asyncio.fixture
async def admin_user(db_session: AsyncSession) -> User:
    """Create and persist an admin user in the test database.

    Args:
        db_session: The test database session.

    Returns:
        The persisted admin User instance.
    """
    user = User(
        id=uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        email="admin@example.com",
        name="Admin User",
        google_id="google-admin-12345",
        role=UserRole.ADMIN,
        avatar_url="https://example.com/admin-avatar.png",
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user
