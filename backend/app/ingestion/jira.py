"""Jira data source ingester.

Fetches issues from Jira projects using the REST API for indexing.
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


class JiraIngester(BaseIngester):
    """Ingester for Atlassian Jira issues.

    Connects to a Jira instance via REST API and fetches issues
    from configured projects for indexing.

    Attributes:
        base_url: Base URL of the Jira instance.
        project_keys: List of Jira project keys to sync.
        _api_token: Jira API token.
        _username: Jira username for basic auth.
        _last_sync_cursor: Stored cursor from the last sync.
    """

    def __init__(
        self,
        base_url: str | None = None,
        project_keys: list[str] | None = None,
        api_token: str | None = None,
        username: str | None = None,
        chunker: DocumentChunker | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        """Initialize the Jira ingester.

        Args:
            base_url: Base URL of the Jira instance.
            project_keys: List of project keys to sync.
            api_token: Jira API token. Defaults to settings.
            username: Jira username. Defaults to settings.
            chunker: Document chunker instance.
            embedder: Document embedder instance.
            vector_store: Vector store service.
        """
        super().__init__(
            source_type="jira",
            collection_name="jira",
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
        )
        self.base_url = (base_url or settings.jira_url).rstrip("/")
        self.project_keys = project_keys
        self._api_token = api_token or settings.jira_api_token
        self._username = username or settings.jira_username
        self._last_sync_cursor: str | None = None

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch issues from Jira via REST API.

        Uses the POST /rest/api/3/search/jql endpoint (Jira Cloud 2024+).

        Args:
            since: ISO 8601 timestamp for incremental sync.

        Returns:
            List of documents from Jira.
        """
        if not self.base_url or not self._api_token or not self._username:
            logger.warning("Jira credentials not configured, skipping.")
            return []

        documents: list[Document] = []
        auth = httpx.BasicAuth(self._username, self._api_token)

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Auto-discover projects if none specified
            project_keys = self.project_keys or await self._get_project_keys(
                client, auth
            )
            if not project_keys:
                logger.warning("No Jira projects found, skipping.")
                return []

            logger.info(
                "Fetching Jira issues (base_url=%s, since=%s, projects=%s)",
                self.base_url,
                since,
                project_keys,
            )

            # Build JQL query — project keys must be quoted
            keys = ", ".join(f'"{k}"' for k in project_keys)
            jql_parts: list[str] = [f"project in ({keys})"]
            if since:
                jql_parts.append(f'updated >= "{since[:10]}"')
            jql = " AND ".join(jql_parts) + " ORDER BY updated DESC"

            max_results = 50
            next_page_token: str | None = None

            while True:
                body: dict = {
                    "jql": jql,
                    "maxResults": max_results,
                    "fields": [
                        "summary", "description", "status",
                        "assignee", "reporter", "updated",
                        "project", "issuetype",
                    ],
                }
                if next_page_token:
                    body["nextPageToken"] = next_page_token

                url = f"{self.base_url}/rest/api/3/search/jql"
                resp = await client.post(
                    url, auth=auth, json=body,
                )
                resp.raise_for_status()
                data = resp.json()

                issues = data.get("issues", [])
                if not issues:
                    break

                for issue in issues:
                    fields = issue.get("fields", {})
                    summary = fields.get("summary", "")
                    description = fields.get("description")

                    # description can be ADF (Atlassian Document Format) or text
                    desc_text = ""
                    if isinstance(description, str):
                        desc_text = description
                    elif isinstance(description, dict):
                        desc_text = self._extract_adf_text(description)

                    content = f"{issue_key} {summary}\n\n{desc_text}".strip()
                    if not content:
                        continue

                    issue_key = issue.get("key", "")
                    issue_url = f"{self.base_url}/browse/{issue_key}"
                    reporter = (
                        fields.get("reporter", {}) or {}
                    ).get("displayName", "")
                    updated = fields.get("updated", "")
                    project_key = (
                        fields.get("project", {}) or {}
                    ).get("key", "")
                    status = (
                        fields.get("status", {}) or {}
                    ).get("name", "")
                    issue_type = (
                        fields.get("issuetype", {}) or {}
                    ).get("name", "")

                    doc = Document(
                        content=content,
                        metadata={
                            "title": f"[{issue_key}] {summary}",
                            "url": issue_url,
                            "project_key": project_key,
                            "author": reporter,
                            "last_modified": updated,
                            "status": status,
                            "issue_type": issue_type,
                            "source_type": "jira",
                        },
                        doc_id=issue_key,
                    )
                    documents.append(doc)

                next_page_token = data.get("nextPageToken")
                if not next_page_token:
                    break

        self._last_sync_cursor = datetime.now(timezone.utc).isoformat()
        logger.info("Fetched %d Jira issues", len(documents))
        return documents

    async def _get_project_keys(
        self,
        client: httpx.AsyncClient,
        auth: httpx.BasicAuth,
    ) -> list[str]:
        """Auto-discover all accessible Jira project keys."""
        keys: list[str] = []
        start_at = 0

        while True:
            resp = await client.get(
                f"{self.base_url}/rest/api/3/project/search",
                auth=auth,
                params={"maxResults": 50, "startAt": start_at},
            )
            if resp.status_code != 200:
                logger.warning(
                    "Failed to discover Jira projects: %s", resp.status_code
                )
                break

            data = resp.json()
            projects = data.get("values", [])
            if not projects:
                break

            keys.extend(p["key"] for p in projects)

            if data.get("isLast", True):
                break
            start_at += len(projects)

        logger.info("Auto-discovered %d Jira projects: %s", len(keys), keys)
        return keys

    def _extract_adf_text(self, adf: dict) -> str:
        """Recursively extract plain text from Atlassian Document Format.

        Args:
            adf: ADF document structure.

        Returns:
            Plain text content.
        """
        parts: list[str] = []
        if "text" in adf:
            parts.append(adf["text"])
        for child in adf.get("content", []):
            parts.append(self._extract_adf_text(child))
        return " ".join(parts).strip()

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for Jira.

        Returns:
            Sync cursor string, or None.
        """
        return self._last_sync_cursor
