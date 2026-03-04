"""Search API endpoints for document retrieval.

Provides vector similarity search across ingested documents
without RAG-based answer generation.
"""

from fastapi import APIRouter

router = APIRouter(prefix="/search", tags=["search"])


@router.get("")
async def search_documents(q: str = "") -> dict:
    """Search documents by query string using vector similarity.

    Args:
        q: Search query string.

    Returns:
        Placeholder response indicating the endpoint is not yet implemented.
    """
    return {"message": "Search endpoint - not yet implemented", "query": q}
