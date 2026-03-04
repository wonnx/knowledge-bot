"""Tests for all API endpoints.

Tests auth flow, chat endpoint, search endpoint, sources CRUD,
and admin endpoints using httpx AsyncClient with an in-memory
SQLite database.
"""

import json
import uuid

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.auth import create_access_token
from app.core.dependencies import get_db
from app.main import app
from app.models.base import Base
from app.models.user import User, UserRole


@pytest_asyncio.fixture
async def test_engine():
    """Create an in-memory SQLite async engine for testing.

    Yields:
        The async engine instance with all tables created.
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
async def test_session_factory(test_engine):
    """Create a session factory bound to the test engine.

    Args:
        test_engine: The test async engine fixture.

    Yields:
        An async sessionmaker instance.
    """
    factory = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    yield factory


@pytest_asyncio.fixture
async def test_session(test_session_factory):
    """Provide an async database session for testing.

    Args:
        test_session_factory: The test session factory fixture.

    Yields:
        An async SQLAlchemy session.
    """
    async with test_session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def regular_user(test_session: AsyncSession) -> User:
    """Create a regular user in the test database.

    Args:
        test_session: The test database session.

    Returns:
        The persisted regular User instance.
    """
    user = User(
        id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        email="user@example.com",
        name="Test User",
        google_id="google-test-user-111",
        role=UserRole.USER,
        avatar_url="https://example.com/user-avatar.png",
    )
    test_session.add(user)
    await test_session.commit()
    await test_session.refresh(user)
    return user


@pytest_asyncio.fixture
async def admin_user(test_session: AsyncSession) -> User:
    """Create an admin user in the test database.

    Args:
        test_session: The test database session.

    Returns:
        The persisted admin User instance.
    """
    user = User(
        id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
        email="admin@example.com",
        name="Admin User",
        google_id="google-admin-user-222",
        role=UserRole.ADMIN,
        avatar_url="https://example.com/admin-avatar.png",
    )
    test_session.add(user)
    await test_session.commit()
    await test_session.refresh(user)
    return user


@pytest.fixture
def user_token(regular_user: User) -> str:
    """Generate a valid JWT access token for the regular user.

    Args:
        regular_user: The regular test user.

    Returns:
        JWT access token string.
    """
    return create_access_token(
        {
            "sub": str(regular_user.id),
            "email": regular_user.email,
            "role": regular_user.role.value,
        }
    )


@pytest.fixture
def admin_token(admin_user: User) -> str:
    """Generate a valid JWT access token for the admin user.

    Args:
        admin_user: The admin test user.

    Returns:
        JWT access token string.
    """
    return create_access_token(
        {
            "sub": str(admin_user.id),
            "email": admin_user.email,
            "role": admin_user.role.value,
        }
    )


@pytest_asyncio.fixture
async def client(test_session_factory) -> AsyncClient:
    """Create an httpx AsyncClient with the test database session.

    Overrides the get_db dependency to use the test database.

    Args:
        test_session_factory: The test session factory fixture.

    Yields:
        An httpx AsyncClient connected to the test app.
    """

    async def override_get_db():
        async with test_session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = override_get_db

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


# =============================================================================
# Auth Tests
# =============================================================================


class TestAuthEndpoints:
    """Tests for the authentication API endpoints."""

    @pytest.mark.asyncio
    async def test_google_login_success(self, client: AsyncClient) -> None:
        """Google login with valid mock token should return JWT tokens."""
        response = await client.post(
            "/api/auth/google",
            json={"id_token": "mock-testlogin@company.com"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_google_login_default_mock_token(self, client: AsyncClient) -> None:
        """Google login with non-mock-prefixed token should return tokens."""
        response = await client.post(
            "/api/auth/google",
            json={"id_token": "some-valid-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data

    @pytest.mark.asyncio
    async def test_google_login_empty_token_fails(self, client: AsyncClient) -> None:
        """Google login with empty token should return 422 (validation error)."""
        response = await client.post(
            "/api/auth/google",
            json={"id_token": ""},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_google_login_whitespace_token_fails(
        self, client: AsyncClient
    ) -> None:
        """Google login with whitespace-only token should return 401."""
        response = await client.post(
            "/api/auth/google",
            json={"id_token": "   "},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_refresh_token_success(self, client: AsyncClient) -> None:
        """Refreshing with a valid refresh token should return new tokens."""
        # First, login to create the user
        login_response = await client.post(
            "/api/auth/google",
            json={"id_token": "mock-refresh@company.com"},
        )
        assert login_response.status_code == 200
        refresh_token = login_response.json()["refresh_token"]

        # Now refresh
        response = await client.post(
            "/api/auth/refresh",
            json={"refresh_token": refresh_token},
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_refresh_token_invalid(self, client: AsyncClient) -> None:
        """Refreshing with an invalid token should return 401."""
        response = await client.post(
            "/api/auth/refresh",
            json={"refresh_token": "invalid-token"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_refresh_token_with_access_token_fails(
        self, client: AsyncClient
    ) -> None:
        """Using an access token as a refresh token should return 401."""
        # Login first
        login_response = await client.post(
            "/api/auth/google",
            json={"id_token": "mock-accessasrefresh@company.com"},
        )
        access_token = login_response.json()["access_token"]

        response = await client.post(
            "/api/auth/refresh",
            json={"refresh_token": access_token},
        )
        assert response.status_code == 401


# =============================================================================
# Chat Tests
# =============================================================================


class TestChatEndpoints:
    """Tests for the chat API endpoints."""

    @pytest.mark.asyncio
    async def test_create_chat_unauthenticated(self, client: AsyncClient) -> None:
        """Chat without authentication should return 401."""
        response = await client.post(
            "/api/chat",
            json={"question": "What is the weather?"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_create_chat_success(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Chat with valid auth should return SSE streaming response."""
        response = await client.post(
            "/api/chat",
            json={"question": "What is knowledge management?"},
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        # Parse SSE events
        events = []
        for line in response.text.split("\n"):
            if line.startswith("data: "):
                event_data = json.loads(line[6:])
                events.append(event_data)

        # Should have chunk events, sources event, and done event
        event_types = [e["type"] for e in events]
        assert "chunk" in event_types
        assert "sources" in event_types
        assert "done" in event_types

        # Done event should contain conversation_id and message_id
        done_event = next(e for e in events if e["type"] == "done")
        assert "conversation_id" in done_event
        assert "message_id" in done_event

    @pytest.mark.asyncio
    async def test_create_chat_with_source_filter(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Chat with source filter should succeed."""
        response = await client.post(
            "/api/chat",
            json={
                "question": "What are the Jira issues?",
                "source_filter": "jira",
            },
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

    @pytest.mark.asyncio
    async def test_create_chat_follow_up(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Sending a follow-up to an existing conversation should succeed."""
        # First message
        response1 = await client.post(
            "/api/chat",
            json={"question": "Tell me about the project."},
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response1.status_code == 200

        # Parse conversation_id from done event
        conversation_id = None
        for line in response1.text.split("\n"):
            if line.startswith("data: "):
                event_data = json.loads(line[6:])
                if event_data.get("type") == "done":
                    conversation_id = event_data["conversation_id"]
                    break

        assert conversation_id is not None

        # Follow-up message
        response2 = await client.post(
            "/api/chat",
            json={
                "question": "Can you elaborate on that?",
                "conversation_id": conversation_id,
            },
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response2.status_code == 200

    @pytest.mark.asyncio
    async def test_create_chat_invalid_conversation_id(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Chat with nonexistent conversation_id should return 404."""
        fake_id = str(uuid.uuid4())
        response = await client.post(
            "/api/chat",
            json={
                "question": "Follow up?",
                "conversation_id": fake_id,
            },
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_chat_history_unauthenticated(self, client: AsyncClient) -> None:
        """Chat history without auth should return 401."""
        response = await client.get("/api/chat/history")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_chat_history_empty(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Chat history for a new user should return empty list."""
        response = await client.get(
            "/api/chat/history",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["conversations"] == []
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_get_chat_history_with_conversations(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Chat history should list conversations after chatting."""
        # Create a conversation by chatting
        await client.post(
            "/api/chat",
            json={"question": "First conversation"},
            headers={"Authorization": f"Bearer {user_token}"},
        )

        response = await client.get(
            "/api/chat/history",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 1
        assert len(data["conversations"]) >= 1

    @pytest.mark.asyncio
    async def test_get_chat_history_pagination(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Chat history pagination should work with skip and limit."""
        # Create two conversations
        await client.post(
            "/api/chat",
            json={"question": "Conversation one"},
            headers={"Authorization": f"Bearer {user_token}"},
        )
        await client.post(
            "/api/chat",
            json={"question": "Conversation two"},
            headers={"Authorization": f"Bearer {user_token}"},
        )

        # Get with limit=1
        response = await client.get(
            "/api/chat/history?skip=0&limit=1",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["conversations"]) == 1
        assert data["total"] >= 2

    @pytest.mark.asyncio
    async def test_get_conversation_detail(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Getting a conversation by ID should return full details."""
        # Create a conversation
        chat_response = await client.post(
            "/api/chat",
            json={"question": "What is this?"},
            headers={"Authorization": f"Bearer {user_token}"},
        )

        # Parse conversation_id
        conversation_id = None
        for line in chat_response.text.split("\n"):
            if line.startswith("data: "):
                event_data = json.loads(line[6:])
                if event_data.get("type") == "done":
                    conversation_id = event_data["conversation_id"]
                    break

        assert conversation_id is not None

        # Get conversation detail
        response = await client.get(
            f"/api/chat/history/{conversation_id}",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == conversation_id
        assert len(data["messages"]) >= 2  # user + assistant

    @pytest.mark.asyncio
    async def test_get_conversation_not_found(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Getting a nonexistent conversation should return 404."""
        fake_id = str(uuid.uuid4())
        response = await client.get(
            f"/api/chat/history/{fake_id}",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 404


# =============================================================================
# Search Tests
# =============================================================================


class TestSearchEndpoints:
    """Tests for the search API endpoints."""

    @pytest.mark.asyncio
    async def test_search_unauthenticated(self, client: AsyncClient) -> None:
        """Search without authentication should return 401."""
        response = await client.get("/api/search?q=test")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_search_success(self, client: AsyncClient, user_token: str) -> None:
        """Search with valid auth and query should return results structure."""
        response = await client.get(
            "/api/search?q=knowledge+management",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert data["query"] == "knowledge management"
        assert "documents" in data
        assert "total" in data
        assert isinstance(data["documents"], list)

    @pytest.mark.asyncio
    async def test_search_with_source_filter(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Search with source filter should succeed."""
        response = await client.get(
            "/api/search?q=project&source=confluence",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "project"

    @pytest.mark.asyncio
    async def test_search_empty_query_fails(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Search with empty query should return 422."""
        response = await client.get(
            "/api/search?q=",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_search_missing_query_fails(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Search without q parameter should return 422."""
        response = await client.get(
            "/api/search",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 422


# =============================================================================
# Sources Tests
# =============================================================================


class TestSourcesEndpoints:
    """Tests for the data source management API endpoints."""

    @pytest.mark.asyncio
    async def test_list_sources_unauthenticated(self, client: AsyncClient) -> None:
        """Listing sources without auth should return 401."""
        response = await client.get("/api/sources")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_sources_non_admin(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Listing sources as non-admin should return 403."""
        response = await client.get(
            "/api/sources",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_list_sources_admin_empty(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Admin listing sources when none exist should return empty list."""
        response = await client.get(
            "/api/sources",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_create_source_admin(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Admin should be able to create a new data source."""
        response = await client.post(
            "/api/sources",
            json={
                "name": "Test Confluence",
                "source_type": "confluence",
                "config": {"base_url": "https://test.atlassian.net"},
                "enabled": True,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test Confluence"
        assert data["source_type"] == "confluence"
        assert data["enabled"] is True
        assert "id" in data

    @pytest.mark.asyncio
    async def test_create_source_non_admin_rejected(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Non-admin should be rejected when creating a source."""
        response = await client.post(
            "/api/sources",
            json={
                "name": "Test Source",
                "source_type": "jira",
                "config": {},
            },
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_source_invalid_type(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Creating a source with invalid type should return 400."""
        response = await client.post(
            "/api/sources",
            json={
                "name": "Bad Source",
                "source_type": "invalid_type",
                "config": {},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_update_source_admin(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Admin should be able to update a data source."""
        # Create a source first
        create_resp = await client.post(
            "/api/sources",
            json={
                "name": "Original Name",
                "source_type": "jira",
                "config": {"project": "TEST"},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_id = create_resp.json()["id"]

        # Update it
        response = await client.put(
            f"/api/sources/{source_id}",
            json={"name": "Updated Name", "enabled": False},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Name"
        assert data["enabled"] is False

    @pytest.mark.asyncio
    async def test_update_source_not_found(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Updating a nonexistent source should return 404."""
        fake_id = str(uuid.uuid4())
        response = await client.put(
            f"/api/sources/{fake_id}",
            json={"name": "Updated"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_source_admin(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Admin should be able to delete a data source."""
        # Create a source first
        create_resp = await client.post(
            "/api/sources",
            json={
                "name": "To Delete",
                "source_type": "slack",
                "config": {},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_id = create_resp.json()["id"]

        # Delete it
        response = await client.delete(
            f"/api/sources/{source_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

        # Verify it's deleted
        list_resp = await client.get(
            "/api/sources",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_ids = [s["id"] for s in list_resp.json()]
        assert source_id not in source_ids

    @pytest.mark.asyncio
    async def test_delete_source_not_found(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Deleting a nonexistent source should return 404."""
        fake_id = str(uuid.uuid4())
        response = await client.delete(
            f"/api/sources/{fake_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_source_non_admin_rejected(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Non-admin should be rejected when deleting a source."""
        fake_id = str(uuid.uuid4())
        response = await client.delete(
            f"/api/sources/{fake_id}",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_trigger_sync_admin(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Admin should be able to trigger a manual sync."""
        # Create a source first
        create_resp = await client.post(
            "/api/sources",
            json={
                "name": "Sync Source",
                "source_type": "confluence",
                "config": {},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_id = create_resp.json()["id"]

        # Trigger sync
        response = await client.post(
            f"/api/sources/{source_id}/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert data["source_id"] == source_id
        assert "sync_log_id" in data

    @pytest.mark.asyncio
    async def test_trigger_sync_not_found(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Triggering sync on nonexistent source should return 404."""
        fake_id = str(uuid.uuid4())
        response = await client.post(
            f"/api/sources/{fake_id}/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_trigger_sync_non_admin_rejected(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Non-admin should be rejected when triggering sync."""
        fake_id = str(uuid.uuid4())
        response = await client.post(
            f"/api/sources/{fake_id}/sync",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 403


# =============================================================================
# Admin Tests
# =============================================================================


class TestAdminEndpoints:
    """Tests for the admin API endpoints."""

    @pytest.mark.asyncio
    async def test_get_sync_logs_unauthenticated(self, client: AsyncClient) -> None:
        """Sync logs without auth should return 401."""
        response = await client.get("/api/admin/sync-logs")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_sync_logs_non_admin(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Sync logs as non-admin should return 403."""
        response = await client.get(
            "/api/admin/sync-logs",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_get_sync_logs_empty(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Sync logs when none exist should return empty list."""
        response = await client.get(
            "/api/admin/sync-logs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sync_logs"] == []
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_get_sync_logs_with_data(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Sync logs should show entries after a sync is triggered."""
        # Create a source and trigger sync
        create_resp = await client.post(
            "/api/sources",
            json={
                "name": "Sync Log Test",
                "source_type": "github",
                "config": {},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_id = create_resp.json()["id"]

        await client.post(
            f"/api/sources/{source_id}/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Check sync logs
        response = await client.get(
            "/api/admin/sync-logs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 1
        assert len(data["sync_logs"]) >= 1

        log = data["sync_logs"][0]
        assert "id" in log
        assert "source_id" in log
        assert "status" in log
        assert "started_at" in log

    @pytest.mark.asyncio
    async def test_get_sync_logs_filtered_by_source(
        self, client: AsyncClient, admin_token: str
    ) -> None:
        """Sync logs should be filterable by source_id."""
        # Create two sources
        resp1 = await client.post(
            "/api/sources",
            json={"name": "Source A", "source_type": "confluence", "config": {}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_a_id = resp1.json()["id"]

        resp2 = await client.post(
            "/api/sources",
            json={"name": "Source B", "source_type": "jira", "config": {}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        source_b_id = resp2.json()["id"]

        # Trigger sync on both
        await client.post(
            f"/api/sources/{source_a_id}/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        await client.post(
            f"/api/sources/{source_b_id}/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Filter by source A
        response = await client.get(
            f"/api/admin/sync-logs?source_id={source_a_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        for log in data["sync_logs"]:
            assert log["source_id"] == source_a_id

    @pytest.mark.asyncio
    async def test_get_stats_unauthenticated(self, client: AsyncClient) -> None:
        """Stats without auth should return 401."""
        response = await client.get("/api/admin/stats")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_stats_non_admin(
        self, client: AsyncClient, user_token: str
    ) -> None:
        """Stats as non-admin should return 403."""
        response = await client.get(
            "/api/admin/stats",
            headers={"Authorization": f"Bearer {user_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_get_stats_admin(self, client: AsyncClient, admin_token: str) -> None:
        """Admin should see usage statistics."""
        response = await client.get(
            "/api/admin/stats",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "total_users" in data
        assert "total_conversations" in data
        assert "total_messages" in data
        assert "total_sources" in data
        assert "total_sync_logs" in data
        # Should have at least the admin user
        assert data["total_users"] >= 1

    @pytest.mark.asyncio
    async def test_get_stats_with_data(
        self, client: AsyncClient, admin_token: str, user_token: str
    ) -> None:
        """Stats should reflect created data."""
        # Create a source
        await client.post(
            "/api/sources",
            json={"name": "Stats Source", "source_type": "slack", "config": {}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Create a conversation via chat
        await client.post(
            "/api/chat",
            json={"question": "Stats test question"},
            headers={"Authorization": f"Bearer {user_token}"},
        )

        response = await client.get(
            "/api/admin/stats",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_sources"] >= 1
        assert data["total_conversations"] >= 1
        assert data["total_messages"] >= 1
