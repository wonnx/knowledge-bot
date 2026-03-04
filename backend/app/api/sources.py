"""Data source management API endpoints.

Provides CRUD operations for managing external data sources
(Confluence, Jira, Slack, GitHub) and triggering synchronization.
All endpoints require admin role.
"""

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import (
    SourceCreate,
    SourceResponse,
    SourceUpdate,
    SyncTriggerResponse,
)
from app.core.dependencies import get_db, require_admin
from app.models.source import DataSource, SourceType
from app.models.sync_log import SyncLog, SyncStatus
from app.models.user import User

router = APIRouter(prefix="/sources", tags=["sources"])


def _validate_source_type(source_type_str: str) -> SourceType:
    """Validate and convert a source type string to SourceType enum.

    Args:
        source_type_str: String representation of the source type.

    Returns:
        The corresponding SourceType enum value.

    Raises:
        HTTPException: If the source type is not valid.
    """
    try:
        return SourceType(source_type_str)
    except ValueError:
        valid_types = [t.value for t in SourceType]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid source type '{source_type_str}'. "
                f"Must be one of: {valid_types}"
            ),
        )


def _source_to_response(source: DataSource) -> SourceResponse:
    """Convert a DataSource model to a SourceResponse schema.

    Args:
        source: The DataSource model instance.

    Returns:
        SourceResponse schema instance.
    """
    return SourceResponse(
        id=source.id,
        name=source.name,
        source_type=source.source_type.value,
        config=source.config,
        enabled=source.enabled,
        last_synced_at=source.last_synced_at,
        created_at=source.created_at,
        updated_at=source.updated_at,
    )


@router.get("", response_model=list[SourceResponse])
async def list_sources(
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> list[SourceResponse]:
    """List all connected data sources.

    Requires admin role.

    Args:
        admin_user: The authenticated admin user.
        db: Async database session.

    Returns:
        List of all data sources.
    """
    stmt = select(DataSource).order_by(DataSource.created_at.desc())
    result = await db.execute(stmt)
    sources = result.scalars().all()
    return [_source_to_response(s) for s in sources]


@router.post("", response_model=SourceResponse, status_code=status.HTTP_201_CREATED)
async def create_source(
    request: SourceCreate,
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> SourceResponse:
    """Add a new data source connection.

    Requires admin role.

    Args:
        request: Source creation request with name, type, config.
        admin_user: The authenticated admin user.
        db: Async database session.

    Returns:
        The created SourceResponse.

    Raises:
        HTTPException: If the source type is invalid.
    """
    source_type = _validate_source_type(request.source_type)

    source = DataSource(
        name=request.name,
        source_type=source_type,
        config=request.config,
        enabled=request.enabled,
    )
    db.add(source)
    await db.flush()
    await db.refresh(source)

    return _source_to_response(source)


@router.put("/{source_id}", response_model=SourceResponse)
async def update_source(
    source_id: uuid.UUID,
    request: SourceUpdate,
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> SourceResponse:
    """Update an existing data source configuration.

    Requires admin role. Only provided fields are updated.

    Args:
        source_id: Unique identifier of the data source.
        request: Source update request with optional fields.
        admin_user: The authenticated admin user.
        db: Async database session.

    Returns:
        The updated SourceResponse.

    Raises:
        HTTPException: If the source is not found.
    """
    stmt = select(DataSource).where(DataSource.id == source_id)
    result = await db.execute(stmt)
    source = result.scalar_one_or_none()

    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Data source not found",
        )

    if request.name is not None:
        source.name = request.name
    if request.config is not None:
        source.config = request.config
    if request.enabled is not None:
        source.enabled = request.enabled

    await db.flush()
    await db.refresh(source)

    return _source_to_response(source)


@router.delete("/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_source(
    source_id: uuid.UUID,
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Remove a data source connection and clean up associated vectors.

    Requires admin role. Deletes the source and its sync logs
    from the database. In production, would also clean up
    vectors from the vector store.

    Args:
        source_id: Unique identifier of the data source.
        admin_user: The authenticated admin user.
        db: Async database session.

    Raises:
        HTTPException: If the source is not found.
    """
    stmt = select(DataSource).where(DataSource.id == source_id)
    result = await db.execute(stmt)
    source = result.scalar_one_or_none()

    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Data source not found",
        )

    # In production, also clean up vectors from the vector store:
    # vector_store = VectorStoreService()
    # try:
    #     await vector_store.delete_collection(source.source_type.value)
    # except KeyError:
    #     pass

    await db.delete(source)
    await db.flush()


@router.post("/{source_id}/sync", response_model=SyncTriggerResponse)
async def trigger_sync(
    source_id: uuid.UUID,
    admin_user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> SyncTriggerResponse:
    """Trigger manual synchronization for a data source.

    Creates a sync log entry with RUNNING status and initiates
    the sync process. In production, this would dispatch a Celery task.

    Args:
        source_id: Unique identifier of the data source.
        admin_user: The authenticated admin user.
        db: Async database session.

    Returns:
        SyncTriggerResponse with the sync log ID and status message.

    Raises:
        HTTPException: If the source is not found.
    """
    stmt = select(DataSource).where(DataSource.id == source_id)
    result = await db.execute(stmt)
    source = result.scalar_one_or_none()

    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Data source not found",
        )

    # Create sync log entry
    sync_log = SyncLog(
        source_id=source.id,
        status=SyncStatus.RUNNING,
    )
    db.add(sync_log)
    await db.flush()
    await db.refresh(sync_log)

    # In production, dispatch Celery task:
    # from tasks.sync import sync_source
    # await sync_source(
    #     source_id=str(source.id),
    #     source_type=source.source_type,
    #     config=source.config,
    #     last_synced_at=source.last_synced_at.isoformat()
    #         if source.last_synced_at else None,
    # )

    # For mock: immediately mark as completed
    sync_log.status = SyncStatus.COMPLETED
    sync_log.finished_at = datetime.now(timezone.utc)
    sync_log.documents_count = 0
    await db.flush()

    # Update source's last_synced_at
    source.last_synced_at = datetime.now(timezone.utc)
    await db.flush()

    return SyncTriggerResponse(
        message=f"Sync triggered for source '{source.name}'",
        source_id=source.id,
        sync_log_id=sync_log.id,
    )
