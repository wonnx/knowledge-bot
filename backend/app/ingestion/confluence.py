"""Confluence data source ingester.

Fetches pages from Confluence spaces for indexing. Uses a mock
implementation that returns realistic fake Confluence pages for
development and testing.
"""

import logging
from datetime import datetime, timezone

from app.ingestion.base import BaseIngester, Document
from app.ingestion.chunker import DocumentChunker
from app.ingestion.embedder import DocumentEmbedder
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)

# Mock Confluence pages for development and testing
_MOCK_CONFLUENCE_PAGES = [
    {
        "id": "confluence-page-001",
        "title": "Getting Started with Knowledge Bot",
        "space_key": "ENG",
        "author": "admin@example.com",
        "last_modified": "2025-12-01T10:00:00Z",
        "url": "https://example.atlassian.net/wiki/spaces/ENG/pages/001",
        "content": (
            "# Getting Started with Knowledge Bot\n\n"
            "Knowledge Bot is an internal RAG-based chatbot system that helps "
            "employees find information across various data sources including "
            "Confluence, Jira, Slack, and GitHub.\n\n"
            "## Quick Start\n\n"
            "1. Log in with your Google Workspace account\n"
            "2. Navigate to the Chat page\n"
            "3. Ask a question about any internal document\n"
            "4. The bot will search across all connected data sources and "
            "provide an AI-generated answer with source references\n\n"
            "## Features\n\n"
            "- **Smart Search**: Uses vector similarity search to find the "
            "most relevant documents for your question.\n"
            "- **Source Attribution**: Every answer includes links to the "
            "original source documents.\n"
            "- **Multi-source**: Searches across Confluence, Jira, Slack, "
            "and GitHub simultaneously.\n"
            "- **Conversational**: Supports follow-up questions with context "
            "from the current conversation.\n\n"
            "## Architecture\n\n"
            "The system uses a Retrieval-Augmented Generation (RAG) pipeline:\n"
            "1. Documents are ingested from various sources\n"
            "2. Text is split into chunks and embedded as vectors\n"
            "3. User queries are embedded and matched against stored vectors\n"
            "4. Relevant chunks are sent to Claude LLM for answer generation"
        ),
    },
    {
        "id": "confluence-page-002",
        "title": "API Authentication Guide",
        "space_key": "ENG",
        "author": "developer@example.com",
        "last_modified": "2025-12-15T14:30:00Z",
        "url": "https://example.atlassian.net/wiki/spaces/ENG/pages/002",
        "content": (
            "# API Authentication Guide\n\n"
            "All API endpoints require authentication using JWT tokens "
            "obtained through Google OAuth 2.0.\n\n"
            "## Authentication Flow\n\n"
            "1. Client redirects user to Google OAuth consent screen\n"
            "2. User grants access with their company Google account\n"
            "3. Google returns an authorization code\n"
            "4. Client exchanges the code for a JWT access token\n"
            "5. Client includes the JWT in all subsequent API requests\n\n"
            "## Using the API\n\n"
            "Include the JWT token in the Authorization header:\n"
            "```\n"
            "Authorization: Bearer <your-jwt-token>\n"
            "```\n\n"
            "## Token Refresh\n\n"
            "Tokens expire after 24 hours. Use the refresh endpoint to "
            "obtain a new token:\n"
            "```\n"
            "POST /api/auth/refresh\n"
            "```\n\n"
            "## Rate Limiting\n\n"
            "API requests are rate-limited to 100 requests per minute per user. "
            "If you exceed this limit, you'll receive a 429 status code."
        ),
    },
    {
        "id": "confluence-page-003",
        "title": "Data Source Configuration",
        "space_key": "DEVOPS",
        "author": "admin@example.com",
        "last_modified": "2026-01-10T09:15:00Z",
        "url": "https://example.atlassian.net/wiki/spaces/DEVOPS/pages/003",
        "content": (
            "# Data Source Configuration\n\n"
            "This guide explains how to configure external data sources "
            "for the Knowledge Bot ingestion pipeline.\n\n"
            "## Supported Sources\n\n"
            "- **Confluence**: Wiki pages from specified spaces\n"
            "- **Jira**: Issues and comments from specified projects\n"
            "- **Slack**: Messages from specified channels\n"
            "- **GitHub**: README files and documentation from repositories\n\n"
            "## Adding a New Source\n\n"
            "1. Navigate to Admin > Data Sources\n"
            "2. Click 'Add Source'\n"
            "3. Select the source type\n"
            "4. Enter the required configuration:\n"
            "   - Confluence: Space keys, API token\n"
            "   - Jira: Project keys, API token\n"
            "   - Slack: Channel IDs, Bot token\n"
            "   - GitHub: Repository URLs, Access token\n"
            "5. Click 'Save and Test Connection'\n\n"
            "## Sync Settings\n\n"
            "Each source can be configured with:\n"
            "- **Sync interval**: How often to check for new content\n"
            "- **Full sync**: Periodically re-index all content\n"
            "- **Incremental sync**: Only index changed content since last sync"
        ),
    },
    {
        "id": "confluence-page-004",
        "title": "Deployment Guide",
        "space_key": "DEVOPS",
        "author": "devops@example.com",
        "last_modified": "2026-02-20T16:45:00Z",
        "url": "https://example.atlassian.net/wiki/spaces/DEVOPS/pages/004",
        "content": (
            "# Deployment Guide\n\n"
            "Knowledge Bot is deployed on AWS using ECS Fargate with "
            "the following infrastructure components.\n\n"
            "## Infrastructure\n\n"
            "- **ECS Fargate**: Backend (FastAPI), Frontend (Next.js), "
            "Celery worker\n"
            "- **RDS PostgreSQL**: User data, conversation history, sync logs\n"
            "- **ElastiCache Redis**: Session cache, embedding cache\n"
            "- **Qdrant Cloud**: Vector database for document embeddings\n\n"
            "## Deployment Steps\n\n"
            "1. Configure AWS credentials and Terraform variables\n"
            "2. Run `terraform plan` to review changes\n"
            "3. Run `terraform apply` to provision infrastructure\n"
            "4. Build and push Docker images to ECR\n"
            "5. Deploy services using ECS task definitions\n\n"
            "## Environment Variables\n\n"
            "Required environment variables are stored in AWS Secrets Manager "
            "and injected into containers at runtime. See .env.example for "
            "the full list of required variables."
        ),
    },
    {
        "id": "confluence-page-005",
        "title": "Troubleshooting FAQ",
        "space_key": "SUPPORT",
        "author": "support@example.com",
        "last_modified": "2026-03-01T11:00:00Z",
        "url": "https://example.atlassian.net/wiki/spaces/SUPPORT/pages/005",
        "content": (
            "# Troubleshooting FAQ\n\n"
            "Common issues and their solutions for Knowledge Bot.\n\n"
            "## Q: The bot returns irrelevant answers\n\n"
            "A: This usually happens when the relevant documents haven't "
            "been indexed yet. Check the Admin dashboard to verify the "
            "data source sync status.\n\n"
            "## Q: Search returns no results\n\n"
            "A: Verify that:\n"
            "1. The data sources are properly configured\n"
            "2. The sync has completed successfully\n"
            "3. Your search query is not too specific\n\n"
            "## Q: How do I re-index a data source?\n\n"
            "A: Go to Admin > Data Sources, select the source, and click "
            "'Trigger Full Sync'. This will re-index all documents.\n\n"
            "## Q: Why is the sync taking too long?\n\n"
            "A: Large data sources may take several minutes to sync. "
            "Check the sync logs for progress. If the sync appears stuck, "
            "try restarting the Celery worker."
        ),
    },
]


class ConfluenceIngester(BaseIngester):
    """Ingester for Atlassian Confluence pages.

    Connects to a Confluence instance and fetches pages from configured
    spaces for indexing. Uses a mock implementation that returns realistic
    fake Confluence pages for development and testing.

    Attributes:
        base_url: Base URL of the Confluence instance.
        space_keys: List of Confluence space keys to sync.
        _last_sync_cursor: Stored cursor from the last sync.
    """

    def __init__(
        self,
        base_url: str = "https://example.atlassian.net",
        space_keys: list[str] | None = None,
        chunker: DocumentChunker | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        """Initialize the Confluence ingester.

        Args:
            base_url: Base URL of the Confluence instance.
            space_keys: List of space keys to sync. If None, syncs all spaces.
            chunker: Document chunker instance.
            embedder: Document embedder instance.
            vector_store: Vector store service.
        """
        super().__init__(
            source_type="confluence",
            collection_name="confluence",
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
        )
        self.base_url = base_url
        self.space_keys = space_keys
        self._last_sync_cursor: str | None = None

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch pages from Confluence.

        Returns mock Confluence pages for development. Supports incremental
        sync by filtering pages modified after the given timestamp.

        Args:
            since: ISO 8601 timestamp for incremental sync. If provided,
                only returns pages modified after this timestamp.

        Returns:
            List of documents from Confluence.
        """
        logger.info(
            "Fetching Confluence pages (base_url=%s, since=%s, spaces=%s)",
            self.base_url,
            since,
            self.space_keys,
        )

        documents: list[Document] = []

        for page in _MOCK_CONFLUENCE_PAGES:
            # Filter by space keys if configured
            if self.space_keys and page["space_key"] not in self.space_keys:
                continue

            # Filter by last modified time for incremental sync
            if since:
                page_modified = datetime.fromisoformat(
                    page["last_modified"].replace("Z", "+00:00"),
                )
                since_dt = datetime.fromisoformat(
                    since.replace("Z", "+00:00"),
                )
                if page_modified <= since_dt:
                    continue

            doc = Document(
                content=page["content"],
                metadata={
                    "title": page["title"],
                    "url": page["url"],
                    "space_key": page["space_key"],
                    "author": page["author"],
                    "last_modified": page["last_modified"],
                    "source_type": "confluence",
                },
                doc_id=page["id"],
            )
            documents.append(doc)

        # Update cursor to current time
        self._last_sync_cursor = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Fetched %d Confluence pages",
            len(documents),
        )
        return documents

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for Confluence.

        Returns:
            ISO 8601 timestamp of the last sync, or None if no
            previous sync has been performed.
        """
        return self._last_sync_cursor
