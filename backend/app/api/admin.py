"""Admin API endpoints for monitoring and management.

Provides synchronization logs and usage statistics
for administrators. All endpoints require admin role.
"""

import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.schemas import (
    StatsResponse,
    SyncLogListResponse,
    SyncLogResponse,
)
from app.core.dependencies import get_db, require_admin
from app.models.conversation import Conversation, Message
from app.models.source import DataSource
from app.models.sync_log import SyncLog
from app.models.user import User

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/sync-logs", response_model=SyncLogListResponse)
async def get_sync_logs(
    source_id: uuid.UUID | None = Query(
        default=None, description="Filter by data source ID"
    ),
    skip: int = Query(default=0, ge=0, description="Number of records to skip"),
    limit: int = Query(
        default=20, ge=1, le=100, description="Maximum records to return"
    ),
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> SyncLogListResponse:
    """Retrieve synchronization history logs.

    Returns a paginated list of sync logs, optionally filtered by source ID.
    Requires admin role.

    Args:
        source_id: Optional data source ID to filter logs.
        skip: Number of records to skip for pagination.
        limit: Maximum number of records to return.
        admin_user: The authenticated admin user.
        db: Async database session.

    Returns:
        SyncLogListResponse with paginated sync log entries.
    """
    # Build base query
    base_filter = []
    if source_id is not None:
        base_filter.append(SyncLog.source_id == source_id)

    # Count total
    count_stmt = select(func.count()).select_from(SyncLog)
    if base_filter:
        count_stmt = count_stmt.where(*base_filter)
    total_result = await db.execute(count_stmt)
    total = total_result.scalar() or 0

    # Fetch sync logs with pagination and eager load source
    stmt = (
        select(SyncLog)
        .options(selectinload(SyncLog.source))
        .order_by(SyncLog.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    if base_filter:
        stmt = stmt.where(*base_filter)

    result = await db.execute(stmt)
    sync_logs = result.scalars().all()

    log_responses = []
    for log in sync_logs:
        source_name = ""
        if log.source:
            source_name = log.source.name

        log_responses.append(
            SyncLogResponse(
                id=log.id,
                source_id=log.source_id,
                source_name=source_name,
                status=log.status.value,
                started_at=log.started_at,
                finished_at=log.finished_at,
                documents_count=log.documents_count,
                error=log.error,
                created_at=log.created_at,
            )
        )

    return SyncLogListResponse(
        sync_logs=log_responses,
        total=total,
    )


@router.get("/stats", response_model=StatsResponse)
async def get_stats(
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> StatsResponse:
    """Retrieve usage statistics and system metrics.

    Returns counts of users, conversations, messages, data sources,
    and sync logs. Requires admin role.

    Args:
        admin_user: The authenticated admin user.
        db: Async database session.

    Returns:
        StatsResponse with system-wide statistics.
    """
    # Count users
    users_result = await db.execute(select(func.count()).select_from(User))
    total_users = users_result.scalar() or 0

    # Count conversations
    conversations_result = await db.execute(
        select(func.count()).select_from(Conversation)
    )
    total_conversations = conversations_result.scalar() or 0

    # Count messages
    messages_result = await db.execute(select(func.count()).select_from(Message))
    total_messages = messages_result.scalar() or 0

    # Count sources
    sources_result = await db.execute(select(func.count()).select_from(DataSource))
    total_sources = sources_result.scalar() or 0

    # Count sync logs
    sync_logs_result = await db.execute(select(func.count()).select_from(SyncLog))
    total_sync_logs = sync_logs_result.scalar() or 0

    return StatsResponse(
        total_users=total_users,
        total_conversations=total_conversations,
        total_messages=total_messages,
        total_sources=total_sources,
        total_sync_logs=total_sync_logs,
    )
