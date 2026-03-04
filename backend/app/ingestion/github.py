"""GitHub data source ingester.

Fetches repository content, issues, and pull requests from GitHub for indexing.
"""

from app.ingestion.base import BaseIngester, Document


class GitHubIngester(BaseIngester):
    """Ingester for GitHub repository content.

    Connects to GitHub and fetches READMEs, issues,
    and pull requests from configured repositories.
    """

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch content from GitHub repositories.

        Args:
            since: Optional cursor for incremental sync.

        Returns:
            List of documents from GitHub.
        """
        # TODO: Implement GitHub API integration
        return []

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for GitHub.

        Returns:
            Sync cursor string, or None.
        """
        # TODO: Implement cursor retrieval from database
        return None
