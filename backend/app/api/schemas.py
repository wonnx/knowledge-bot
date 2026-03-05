"""Pydantic v2 request/response schemas for all API endpoints.

Defines typed models for request validation and response serialization
across chat, search, sources, admin, and auth endpoints.
"""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

# =============================================================================
# Auth Schemas
# =============================================================================


class GoogleLoginRequest(BaseModel):
    """Request body for Google OAuth login.

    Attributes:
        id_token: Google OAuth ID token string.
    """

    id_token: str = Field(..., min_length=1, description="Google OAuth ID token")


class TokenResponse(BaseModel):
    """Response containing JWT access and refresh tokens.

    Attributes:
        access_token: JWT access token for API authentication.
        refresh_token: JWT refresh token for obtaining new access tokens.
        token_type: Token type, always "bearer".
    """

    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    """Request body for token refresh.

    Attributes:
        refresh_token: JWT refresh token to exchange for a new access token.
    """

    refresh_token: str = Field(..., min_length=1, description="JWT refresh token")


# =============================================================================
# Chat Schemas
# =============================================================================


class ChatRequest(BaseModel):
    """Request body for creating a chat message.

    Attributes:
        question: The user's question text.
        source_filter: Optional source type to restrict search scope.
        conversation_id: Optional existing conversation ID for follow-ups.
    """

    question: str = Field(
        ..., min_length=1, max_length=10000, description="User's question"
    )
    source_filter: str | None = Field(
        default=None, description="Filter by source type (e.g., confluence, jira)"
    )
    conversation_id: uuid.UUID | None = Field(
        default=None, description="Existing conversation ID for follow-up questions"
    )
    model_id: str | None = Field(
        default=None,
        description=(
            "LLM model ID (e.g., 'claude-sonnet-4-20250514', 'gpt-4o'). "
            "Uses server default if not provided."
        ),
    )


class SourceReferenceResponse(BaseModel):
    """A source document reference included in the chat response.

    Attributes:
        title: Document title.
        url: URL to the original document.
        source_type: Type of the data source.
        relevance_score: Similarity score from vector search.
    """

    title: str
    url: str
    source_type: str
    relevance_score: float


class MessageResponse(BaseModel):
    """A single message within a conversation.

    Attributes:
        id: Message UUID.
        role: Message role (user or assistant).
        content: Message text content.
        metadata: Optional metadata (e.g., source references).
        created_at: Timestamp of message creation.
    """

    id: uuid.UUID
    role: str
    content: str
    metadata: dict[str, Any] | None = None
    created_at: datetime


class ChatResponse(BaseModel):
    """Response from a non-streaming chat request.

    Attributes:
        conversation_id: UUID of the conversation.
        message: The assistant's response message.
        sources: List of source references used for the answer.
    """

    conversation_id: uuid.UUID
    message: MessageResponse
    sources: list[SourceReferenceResponse] = []


class ConversationSummaryResponse(BaseModel):
    """Summary of a conversation for listing purposes.

    Attributes:
        id: Conversation UUID.
        title: Optional conversation title.
        created_at: Timestamp of conversation creation.
        updated_at: Timestamp of last update.
        message_count: Number of messages in the conversation.
    """

    id: uuid.UUID
    title: str | None = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationListResponse(BaseModel):
    """Paginated list of conversations.

    Attributes:
        conversations: List of conversation summaries.
        total: Total number of conversations.
    """

    conversations: list[ConversationSummaryResponse]
    total: int


class ConversationDetailResponse(BaseModel):
    """Detailed conversation with all messages.

    Attributes:
        id: Conversation UUID.
        title: Optional conversation title.
        created_at: Timestamp of conversation creation.
        updated_at: Timestamp of last update.
        messages: List of messages in chronological order.
    """

    id: uuid.UUID
    title: str | None = None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageResponse]


# =============================================================================
# Search Schemas
# =============================================================================


class SearchDocumentResponse(BaseModel):
    """A single document result from vector search.

    Attributes:
        id: Vector document ID.
        score: Relevance score from vector search.
        title: Document title.
        content: Document content snippet.
        source_type: Type of the data source.
        url: URL to the original document.
        metadata: Additional metadata from the vector payload.
    """

    id: str
    score: float
    title: str = ""
    content: str = ""
    source_type: str = ""
    url: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Response from the search endpoint.

    Attributes:
        query: The original search query.
        documents: List of matching documents with scores.
        total: Number of documents returned.
    """

    query: str
    documents: list[SearchDocumentResponse]
    total: int


# =============================================================================
# Sources Schemas
# =============================================================================


class SourceCreate(BaseModel):
    """Request body for creating a new data source.

    Attributes:
        name: Human-readable name for the data source.
        source_type: Type of the data source (confluence, jira, slack, github).
        config: Source-specific configuration dictionary.
        enabled: Whether the source should be active for syncing.
    """

    name: str = Field(..., min_length=1, max_length=255)
    source_type: str = Field(
        ..., description="Source type: confluence, jira, slack, github"
    )
    config: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class SourceUpdate(BaseModel):
    """Request body for updating a data source.

    All fields are optional; only provided fields are updated.

    Attributes:
        name: Updated name for the data source.
        config: Updated configuration dictionary.
        enabled: Updated enabled status.
    """

    name: str | None = Field(default=None, min_length=1, max_length=255)
    config: dict[str, Any] | None = None
    enabled: bool | None = None


class SourceResponse(BaseModel):
    """Response representing a data source.

    Attributes:
        id: Data source UUID.
        name: Human-readable name.
        source_type: Type of the data source.
        config: Source-specific configuration.
        enabled: Whether the source is active.
        last_synced_at: Timestamp of the last successful sync.
        created_at: Timestamp of source creation.
        updated_at: Timestamp of last update.
    """

    id: uuid.UUID
    name: str
    source_type: str
    config: dict[str, Any]
    enabled: bool
    last_synced_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class SyncTriggerResponse(BaseModel):
    """Response from triggering a manual sync.

    Attributes:
        message: Status message.
        source_id: UUID of the source being synced.
        sync_log_id: UUID of the created sync log entry.
    """

    message: str
    source_id: uuid.UUID
    sync_log_id: uuid.UUID


# =============================================================================
# Admin Schemas
# =============================================================================


class SyncLogResponse(BaseModel):
    """Response representing a sync log entry.

    Attributes:
        id: Sync log UUID.
        source_id: UUID of the data source.
        source_name: Name of the data source.
        status: Sync status (running, completed, failed).
        started_at: Timestamp when the sync started.
        finished_at: Timestamp when the sync completed.
        documents_count: Number of documents processed.
        error: Error message if the sync failed.
        created_at: Timestamp of log entry creation.
    """

    id: uuid.UUID
    source_id: uuid.UUID
    source_name: str = ""
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    documents_count: int = 0
    error: str | None = None
    created_at: datetime


class SyncLogListResponse(BaseModel):
    """Paginated list of sync log entries.

    Attributes:
        sync_logs: List of sync log entries.
        total: Total number of sync log entries.
    """

    sync_logs: list[SyncLogResponse]
    total: int


class StatsResponse(BaseModel):
    """System usage statistics.

    Attributes:
        total_users: Total number of registered users.
        total_conversations: Total number of conversations.
        total_messages: Total number of messages.
        total_sources: Total number of data sources.
        total_sync_logs: Total number of sync log entries.
    """

    total_users: int = 0
    total_conversations: int = 0
    total_messages: int = 0
    total_sources: int = 0
    total_sync_logs: int = 0


# =============================================================================
# Models Schemas
# =============================================================================


class ModelInfo(BaseModel):
    """Information about an available LLM model.

    Attributes:
        id: Model identifier string.
        provider: LLM provider ('anthropic' or 'openai').
        display_name: Human-readable model name for the UI.
        available: Whether the API key for this model is configured.
    """

    id: str
    provider: str
    display_name: str
    available: bool


class ModelsResponse(BaseModel):
    """Response from the models listing endpoint.

    Attributes:
        models: List of supported models with availability.
        default_model_id: The server's default model ID.
    """

    models: list[ModelInfo]
    default_model_id: str
