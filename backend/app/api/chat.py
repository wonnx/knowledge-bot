"""Chat API endpoints for question/answer interactions.

Handles real-time Q&A with streaming SSE responses
and conversation history management.
"""

import json
import uuid
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.models import MODEL_TO_PROVIDER
from app.api.schemas import (
    ChatRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    MessageResponse,
)
from app.core.config import settings
from app.core.dependencies import get_current_user, get_db
from app.core.rag_engine import RAGEngine
from app.models.conversation import Conversation, Message, MessageRole
from app.models.user import User
from app.services.llm import LLMService

router = APIRouter(prefix="/chat", tags=["chat"])


def _resolve_llm_service(model_id: str | None) -> LLMService:
    """Create an LLMService for the requested model.

    Args:
        model_id: The model ID from the request, or None for server default.

    Returns:
        Configured LLMService instance.

    Raises:
        HTTPException: If the model is unknown or its API key is not configured.
    """
    if model_id is None:
        return LLMService()

    provider = MODEL_TO_PROVIDER.get(model_id)
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown model: {model_id}. "
                f"Available: {list(MODEL_TO_PROVIDER.keys())}"
            ),
        )

    api_keys = {
        "anthropic": settings.anthropic_api_key,
        "openai": settings.openai_api_key,
    }
    if not api_keys.get(provider):
        provider_names = {"anthropic": "Anthropic", "openai": "OpenAI"}
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The {provider_names[provider]} API key is not configured. "
            f"Please set the API key in the server environment to use this model.",
        )

    return LLMService(provider=provider, model=model_id)


def _require_user(user: User | None) -> User:
    """Ensure the user is authenticated.

    Args:
        user: The current user, or None if not authenticated.

    Returns:
        The authenticated User instance.

    Raises:
        HTTPException: If the user is not authenticated.
    """
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    return user


@router.post("")
async def create_chat(
    request: ChatRequest,
    current_user: User | None = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Send a question and receive an AI-generated answer via SSE streaming.

    Creates or resumes a conversation, saves the user message, generates
    an answer using the RAG engine, and streams the response as
    Server-Sent Events.

    Args:
        request: Chat request with question, optional source filter,
            and optional conversation ID.
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        StreamingResponse with SSE-formatted answer chunks.

    Raises:
        HTTPException: If the user is not authenticated or the conversation
            is not found.
    """
    user = _require_user(current_user)

    # Load or create conversation
    conversation: Conversation
    if request.conversation_id:
        stmt = select(Conversation).where(
            Conversation.id == request.conversation_id,
            Conversation.user_id == user.id,
        )
        result = await db.execute(stmt)
        conversation = result.scalar_one_or_none()
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            )
    else:
        # Create a new conversation with the question as title
        title = (
            request.question[:100] if len(request.question) > 100 else request.question
        )
        conversation = Conversation(
            user_id=user.id,
            title=title,
        )
        db.add(conversation)
        await db.flush()

    # Save user message
    user_message = Message(
        conversation_id=conversation.id,
        role=MessageRole.USER,
        content=request.question,
    )
    db.add(user_message)
    await db.flush()

    # Build conversation history from previous messages
    conversation_history: list[dict[str, str]] = []
    if request.conversation_id and conversation.messages:
        for msg in conversation.messages:
            # Skip the message we just added
            if msg.id == user_message.id:
                continue
            conversation_history.append(
                {"role": msg.role.value, "content": msg.content}
            )

    # Resolve LLM service from requested model
    llm_service = _resolve_llm_service(request.model_id)
    model_used = llm_service.model

    # Use RAG engine for streaming answer
    rag_engine = RAGEngine(llm=llm_service)
    stream_gen, sources = await rag_engine.answer_stream(
        question=request.question,
        conversation_history=conversation_history if conversation_history else None,
        source_filter=request.source_filter,
    )

    # Prepare source references for metadata
    source_refs = [
        {
            "title": s.title,
            "url": s.url,
            "source_type": s.source_type,
            "relevance_score": s.relevance_score,
        }
        for s in sources
    ]

    # We need to collect the full answer as we stream, then save it
    async def event_generator() -> AsyncGenerator[str, None]:
        """Generate SSE events from the RAG engine stream.

        Collects the full answer text while streaming, then saves the
        assistant message to the database after streaming completes.

        Yields:
            SSE-formatted string chunks.
        """
        full_answer_parts: list[str] = []

        try:
            async for chunk in stream_gen:
                full_answer_parts.append(chunk)
                event_data = json.dumps({"type": "chunk", "content": chunk})
                yield f"data: {event_data}\n\n"

            # Build complete answer
            full_answer = "".join(full_answer_parts)

            # Save assistant message to DB
            assistant_message = Message(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                content=full_answer,
                metadata_={"sources": source_refs, "model": model_used},
            )
            db.add(assistant_message)
            await db.flush()

            # Send sources and completion events
            sources_data = json.dumps(
                {
                    "type": "sources",
                    "sources": source_refs,
                }
            )
            yield f"data: {sources_data}\n\n"

            done_data = json.dumps(
                {
                    "type": "done",
                    "conversation_id": str(conversation.id),
                    "message_id": str(assistant_message.id),
                    "model": model_used,
                }
            )
            yield f"data: {done_data}\n\n"

        except Exception as e:
            error_data = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history", response_model=ConversationListResponse)
async def get_chat_history(
    skip: int = Query(default=0, ge=0, description="Number of records to skip"),
    limit: int = Query(
        default=20, ge=1, le=100, description="Maximum records to return"
    ),
    current_user: User | None = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ConversationListResponse:
    """Retrieve list of past conversations for the current user.

    Returns a paginated list of conversations sorted by most recent first.

    Args:
        skip: Number of records to skip for pagination.
        limit: Maximum number of records to return.
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        ConversationListResponse with paginated conversation summaries.

    Raises:
        HTTPException: If the user is not authenticated.
    """
    user = _require_user(current_user)

    # Count total conversations for this user
    count_stmt = (
        select(func.count())
        .select_from(Conversation)
        .where(Conversation.user_id == user.id)
    )
    total_result = await db.execute(count_stmt)
    total = total_result.scalar() or 0

    # Fetch conversations with pagination
    stmt = (
        select(Conversation)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(stmt)
    conversations = result.scalars().all()

    summaries = []
    for conv in conversations:
        message_count = len(conv.messages) if conv.messages else 0
        summaries.append(
            ConversationSummaryResponse(
                id=conv.id,
                title=conv.title,
                created_at=conv.created_at,
                updated_at=conv.updated_at,
                message_count=message_count,
            )
        )

    return ConversationListResponse(
        conversations=summaries,
        total=total,
    )


@router.get("/history/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: uuid.UUID,
    current_user: User | None = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ConversationDetailResponse:
    """Retrieve a specific conversation by ID with all messages.

    Args:
        conversation_id: Unique identifier of the conversation.
        current_user: The authenticated user.
        db: Async database session.

    Returns:
        ConversationDetailResponse with full conversation details.

    Raises:
        HTTPException: If the user is not authenticated or the conversation
            is not found.
    """
    user = _require_user(current_user)

    stmt = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user.id,
    )
    result = await db.execute(stmt)
    conversation = result.scalar_one_or_none()

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    messages = [
        MessageResponse(
            id=msg.id,
            role=msg.role.value,
            content=msg.content,
            metadata=msg.metadata_,
            created_at=msg.created_at,
        )
        for msg in (conversation.messages or [])
    ]

    return ConversationDetailResponse(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=messages,
    )


@router.delete("/history/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: User | None = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete a conversation and all its messages.

    Args:
        conversation_id: Unique identifier of the conversation.
        current_user: The authenticated user.
        db: Async database session.

    Raises:
        HTTPException: If the user is not authenticated or the conversation
            is not found.
    """
    user = _require_user(current_user)

    stmt = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user.id,
    )
    result = await db.execute(stmt)
    conversation = result.scalar_one_or_none()

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )

    await db.delete(conversation)
    await db.flush()
