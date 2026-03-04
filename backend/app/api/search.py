"""Search API endpoints for document retrieval.

Provides vector similarity search across ingested documents
without RAG-based answer generation.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.schemas import SearchDocumentResponse, SearchResponse
from app.core.dependencies import get_current_user
from app.ingestion.embedder import DocumentEmbedder
from app.models.user import User
from app.services.vector_store import VectorStoreService

router = APIRouter(prefix="/search", tags=["search"])

# Default collections to search across
DEFAULT_SEARCH_COLLECTIONS = ["confluence", "jira", "slack", "github"]


@router.get("", response_model=SearchResponse)
async def search_documents(
    q: str = Query(..., min_length=1, description="Search query string"),
    source: str | None = Query(
        default=None,
        description="Filter by source type (e.g., confluence, jira)",
    ),
    limit: int = Query(default=10, ge=1, le=50, description="Maximum results"),
    current_user: User | None = Depends(get_current_user),
) -> SearchResponse:
    """Search documents by query string using vector similarity.

    Embeds the query, searches the vector store across all collections
    (or a filtered one), and returns matching documents with relevance
    scores. No LLM generation is performed.

    Args:
        q: Search query string.
        source: Optional source type filter.
        limit: Maximum number of results to return.
        current_user: The authenticated user.

    Returns:
        SearchResponse with matching documents and scores.

    Raises:
        HTTPException: If the user is not authenticated.
    """
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    # Initialize services (mock mode)
    embedder = DocumentEmbedder()
    vector_store = VectorStoreService(mock=True)

    # Embed the query
    query_vector = await embedder.embed_single(q)

    # Determine which collections to search
    if source:
        collections = [source]
    else:
        collections = list(DEFAULT_SEARCH_COLLECTIONS)

    # Search across collections
    all_documents: list[SearchDocumentResponse] = []
    for collection in collections:
        try:
            if not await vector_store.collection_exists(collection):
                continue

            results = await vector_store.search(
                collection=collection,
                query_vector=query_vector,
                limit=limit,
            )

            for result in results:
                all_documents.append(
                    SearchDocumentResponse(
                        id=result.id,
                        score=result.score,
                        title=result.payload.get("title", ""),
                        content=result.payload.get("content", ""),
                        source_type=result.payload.get("source_type", ""),
                        url=result.payload.get("url", ""),
                        metadata={
                            k: v
                            for k, v in result.payload.items()
                            if k not in ("title", "content", "source_type", "url")
                        },
                    )
                )
        except Exception:
            # Skip collections that fail
            continue

    # Sort by score descending and limit
    all_documents.sort(key=lambda d: d.score, reverse=True)
    all_documents = all_documents[:limit]

    return SearchResponse(
        query=q,
        documents=all_documents,
        total=len(all_documents),
    )
