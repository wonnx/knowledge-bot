"""FastAPI application entrypoint.

Initializes the FastAPI app with lifespan management, CORS middleware,
health check endpoint, and API router registration.
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, auth, chat, models, search, sources
from app.core.config import settings
from app.services.cache import CacheService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown lifecycle.

    Verifies Redis connectivity on startup and cleans up on shutdown.

    Args:
        app: The FastAPI application instance.

    Yields:
        None after startup initialization completes.
    """
    # Startup
    cache = CacheService()
    try:
        await cache.set("health:ping", "pong", ttl=60)
        logger.info("Redis connection verified.")
    except Exception as e:
        logger.warning("Redis connection check failed: %s", e)

    # Ensure text indexes on Qdrant collections for keyword search
    try:
        vs = VectorStoreService()
        await vs.ensure_text_indexes()
        logger.info("Qdrant text indexes verified.")
    except Exception as e:
        logger.warning("Qdrant text index check failed: %s", e)

    yield

    # Shutdown
    try:
        await cache.close()
        logger.info("Redis connection closed.")
    except Exception:
        pass


app = FastAPI(
    title=settings.app_name,
    description="Internal knowledge base RAG chatbot API",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware - allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(auth.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(search.router, prefix="/api")
app.include_router(sources.router, prefix="/api")
app.include_router(admin.router, prefix="/api")
app.include_router(models.router, prefix="/api")


@app.get("/health")
async def health_check() -> dict:
    """Check application health status.

    Returns:
        Dictionary with status and application name.
    """
    return {"status": "ok", "app": settings.app_name}
