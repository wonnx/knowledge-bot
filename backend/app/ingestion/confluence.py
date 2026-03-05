"""Confluence data source ingester.

Fetches pages from Confluence spaces using the REST API for indexing.
"""

import logging
from datetime import datetime, timezone

import httpx

from app.core.config import settings
from app.ingestion.base import BaseIngester, Document
from app.ingestion.chunker import DocumentChunker
from app.ingestion.embedder import DocumentEmbedder
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


def _strip_html(html: str) -> str:
    """Remove HTML tags from a string to extract plain text.

    Args:
        html: HTML content string.

    Returns:
        Plain text with HTML tags removed.
    """
    import re

    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class ConfluenceIngester(BaseIngester):
    """Ingester for Atlassian Confluence pages.

    Connects to a Confluence instance via REST API and fetches pages
    from configured spaces for indexing.

    Attributes:
        base_url: Base URL of the Confluence instance.
        space_keys: List of Confluence space keys to sync.
        _api_token: Confluence API token.
        _username: Confluence username for basic auth.
        _last_sync_cursor: Stored cursor from the last sync.
    """

    def __init__(
        self,
        base_url: str | None = None,
        space_keys: list[str] | None = None,
        api_token: str | None = None,
        username: str | None = None,
        chunker: DocumentChunker | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        """Initialize the Confluence ingester.

        Args:
            base_url: Base URL of the Confluence instance.
            space_keys: List of space keys to sync. If None, syncs all spaces.
            api_token: Confluence API token. Defaults to settings.
            username: Confluence username. Defaults to settings.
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
        self.base_url = (base_url or settings.confluence_url).rstrip("/")
        self.space_keys = space_keys
        self._api_token = api_token or settings.confluence_api_token
        self._username = username or settings.confluence_username
        self._last_sync_cursor: str | None = None

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch pages from Confluence via REST API.

        Args:
            since: ISO 8601 timestamp for incremental sync.

        Returns:
            List of documents from Confluence.
        """
        if not self.base_url or not self._api_token or not self._username:
            logger.warning(
                "Confluence credentials not configured, skipping."
            )
            return []

        logger.info(
            "Fetching Confluence pages (base_url=%s, since=%s, spaces=%s)",
            self.base_url,
            since,
            self.space_keys,
        )

        documents: list[Document] = []
        auth = httpx.BasicAuth(self._username, self._api_token)

        async with httpx.AsyncClient(timeout=30.0) as client:
            spaces = self.space_keys or await self._get_space_keys(
                client, auth
            )

            for space_key in spaces:
                space_docs = await self._fetch_space_pages(
                    client, auth, space_key, since
                )
                documents.extend(space_docs)

        self._last_sync_cursor = datetime.now(timezone.utc).isoformat()

        logger.info("Fetched %d Confluence pages", len(documents))
        return documents

    async def _get_space_keys(
        self,
        client: httpx.AsyncClient,
        auth: httpx.BasicAuth,
    ) -> list[str]:
        """Fetch all space keys from Confluence."""
        url = f"{self.base_url}/wiki/rest/api/space"
        resp = await client.get(url, auth=auth, params={"limit": 100})
        resp.raise_for_status()
        data = resp.json()
        return [s["key"] for s in data.get("results", [])]

    async def _fetch_space_pages(
        self,
        client: httpx.AsyncClient,
        auth: httpx.BasicAuth,
        space_key: str,
        since: str | None,
    ) -> list[Document]:
        """Fetch all pages from a single Confluence space."""
        documents: list[Document] = []
        start = 0
        limit = 25

        while True:
            params: dict[str, str | int] = {
                "spaceKey": space_key,
                "expand": "body.storage,version,history",
                "limit": limit,
                "start": start,
            }

            url = f"{self.base_url}/wiki/rest/api/content"
            resp = await client.get(url, auth=auth, params=params)
            resp.raise_for_status()
            data = resp.json()

            results = data.get("results", [])
            if not results:
                break

            for page in results:
                last_modified = (
                    page.get("version", {}).get("when", "")
                    or page.get("history", {}).get("lastUpdated", {}).get(
                        "when", ""
                    )
                )

                # Incremental sync filter
                if since and last_modified:
                    try:
                        page_dt = datetime.fromisoformat(
                            last_modified.replace("Z", "+00:00")
                        )
                        since_dt = datetime.fromisoformat(
                            since.replace("Z", "+00:00")
                        )
                        if page_dt <= since_dt:
                            continue
                    except ValueError:
                        pass

                body_html = (
                    page.get("body", {})
                    .get("storage", {})
                    .get("value", "")
                )
                content = _strip_html(body_html)
                if not content.strip():
                    continue

                page_url = f"{self.base_url}/wiki{page.get('_links', {}).get('webui', '')}"
                author = (
                    page.get("history", {})
                    .get("createdBy", {})
                    .get("displayName", "")
                )

                doc = Document(
                    content=content,
                    metadata={
                        "title": page.get("title", ""),
                        "url": page_url,
                        "space_key": space_key,
                        "author": author,
                        "last_modified": last_modified,
                        "source_type": "confluence",
                    },
                    doc_id=page.get("id", ""),
                )
                documents.append(doc)

            # Check for pagination
            size = data.get("size", 0)
            if size < limit:
                break
            start += limit

        return documents

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for Confluence.

        Returns:
            ISO 8601 timestamp of the last sync, or None.
        """
        return self._last_sync_cursor
