"""Jira data source ingester.

Fetches issues from Jira projects for indexing.
"""

from app.ingestion.base import BaseIngester, Document


class JiraIngester(BaseIngester):
    """Ingester for Atlassian Jira issues.

    Connects to a Jira instance and fetches issues
    from configured projects for indexing.
    """

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch issues from Jira.

        Args:
            since: Optional cursor for incremental sync.

        Returns:
            List of documents from Jira.
        """
        # TODO: Implement Jira API integration
        return []

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for Jira.

        Returns:
            Sync cursor string, or None.
        """
        # TODO: Implement cursor retrieval from database
        return None
