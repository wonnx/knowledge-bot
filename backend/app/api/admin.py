"""Admin API endpoints for monitoring and management.

Provides synchronization logs and usage statistics
for administrators.
"""

from fastapi import APIRouter

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/sync-logs")
async def get_sync_logs() -> dict:
    """Retrieve synchronization history logs.

    Returns:
        Placeholder response indicating the endpoint is not yet implemented.
    """
    return {"message": "Sync logs endpoint - not yet implemented"}


@router.get("/stats")
async def get_stats() -> dict:
    """Retrieve usage statistics and system metrics.

    Returns:
        Placeholder response indicating the endpoint is not yet implemented.
    """
    return {"message": "Stats endpoint - not yet implemented"}
