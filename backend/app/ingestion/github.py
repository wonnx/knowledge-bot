"""GitHub data source ingester.

Fetches repository content, issues, and pull requests from GitHub
using the REST API for indexing.
"""

import base64
import logging
from datetime import datetime, timezone

import httpx

from app.core.config import settings
from app.ingestion.base import BaseIngester, Document
from app.ingestion.chunker import DocumentChunker
from app.ingestion.embedder import DocumentEmbedder
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"


class GitHubIngester(BaseIngester):
    """Ingester for GitHub repository content.

    Connects to GitHub via REST API and fetches READMEs, issues,
    and pull requests from configured repositories.

    Attributes:
        repo_names: List of repository names in "owner/repo" format.
        _token: GitHub personal access token.
        _last_sync_cursor: Stored cursor from the last sync.
    """

    def __init__(
        self,
        repo_names: list[str] | None = None,
        token: str | None = None,
        chunker: DocumentChunker | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        """Initialize the GitHub ingester.

        Args:
            repo_names: List of repos in "owner/repo" format.
            token: GitHub personal access token. Defaults to settings.
            chunker: Document chunker instance.
            embedder: Document embedder instance.
            vector_store: Vector store service.
        """
        super().__init__(
            source_type="github",
            collection_name="github",
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
        )
        self.repo_names = repo_names or []
        self._token = token or settings.github_token
        self._last_sync_cursor: str | None = None

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch content from GitHub repositories.

        Args:
            since: ISO 8601 timestamp for incremental sync.

        Returns:
            List of documents from GitHub.
        """
        if not self._token:
            logger.warning("GitHub token not configured, skipping.")
            return []

        documents: list[Document] = []
        headers = {
            "Authorization": f"token {self._token}",
            "Accept": "application/vnd.github+json",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Auto-discover repos if none specified
            repo_names = self.repo_names or await self._discover_repos(
                client, headers
            )
            if not repo_names:
                logger.warning("No GitHub repositories found, skipping.")
                return []

            logger.info(
                "Fetching GitHub content (repos=%d, since=%s)",
                len(repo_names),
                since,
            )

            for repo_name in repo_names:
                # Fetch README
                readme_doc = await self._fetch_readme(
                    client, headers, repo_name
                )
                if readme_doc:
                    documents.append(readme_doc)

                # Fetch issues (includes PRs)
                issue_docs = await self._fetch_issues(
                    client, headers, repo_name, since
                )
                documents.extend(issue_docs)

                # Fetch commits
                commit_docs = await self._fetch_commits(
                    client, headers, repo_name, since
                )
                documents.extend(commit_docs)

        self._last_sync_cursor = datetime.now(timezone.utc).isoformat()
        logger.info("Fetched %d GitHub documents", len(documents))
        return documents

    async def _fetch_readme(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        repo_name: str,
    ) -> Document | None:
        """Fetch the README file from a repository."""
        url = f"{GITHUB_API_BASE}/repos/{repo_name}/readme"
        resp = await client.get(url, headers=headers)

        if resp.status_code != 200:
            logger.debug("No README found for %s", repo_name)
            return None

        data = resp.json()
        content_b64 = data.get("content", "")
        try:
            content = base64.b64decode(content_b64).decode("utf-8")
        except Exception:
            return None

        if not content.strip():
            return None

        return Document(
            content=content,
            metadata={
                "title": f"{repo_name} - README",
                "url": data.get("html_url", ""),
                "repo": repo_name,
                "source_type": "github",
            },
            doc_id=f"{repo_name}/README",
        )

    async def _fetch_issues(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        repo_name: str,
        since: str | None,
    ) -> list[Document]:
        """Fetch issues and PRs from a repository."""
        documents: list[Document] = []
        page = 1

        while True:
            params: dict[str, str | int] = {
                "state": "all",
                "sort": "updated",
                "direction": "desc",
                "per_page": 100,
                "page": page,
            }
            if since:
                params["since"] = since

            url = f"{GITHUB_API_BASE}/repos/{repo_name}/issues"
            resp = await client.get(url, headers=headers, params=params)
            resp.raise_for_status()

            issues = resp.json()
            if not issues:
                break

            for issue in issues:
                title = issue.get("title", "")
                body = issue.get("body", "") or ""
                content = f"{title}\n\n{body}".strip()
                if not content:
                    continue

                number = issue.get("number", "")
                is_pr = "pull_request" in issue
                item_type = "PR" if is_pr else "Issue"
                user = (issue.get("user", {}) or {}).get("login", "")
                updated = issue.get("updated_at", "")
                state = issue.get("state", "")

                doc = Document(
                    content=content,
                    metadata={
                        "title": f"[{repo_name}#{number}] {title}",
                        "url": issue.get("html_url", ""),
                        "repo": repo_name,
                        "author": user,
                        "last_modified": updated,
                        "state": state,
                        "item_type": item_type,
                        "source_type": "github",
                    },
                    doc_id=f"{repo_name}#{number}",
                )
                documents.append(doc)

            # Stop if we got fewer than requested (last page)
            if len(issues) < 100:
                break
            page += 1

        return documents

    async def _fetch_commits(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        repo_name: str,
        since: str | None,
    ) -> list[Document]:
        """Fetch commit history from a repository."""
        documents: list[Document] = []
        page = 1

        while True:
            params: dict[str, str | int] = {
                "per_page": 100,
                "page": page,
            }
            if since:
                params["since"] = since

            url = f"{GITHUB_API_BASE}/repos/{repo_name}/commits"
            resp = await client.get(url, headers=headers, params=params)
            if resp.status_code != 200:
                logger.debug(
                    "Failed to fetch commits for %s: %s",
                    repo_name,
                    resp.status_code,
                )
                break

            commits = resp.json()
            if not commits:
                break

            for commit_data in commits:
                sha = commit_data.get("sha", "")[:7]
                commit = commit_data.get("commit", {})
                message = commit.get("message", "")
                if not message.strip():
                    continue

                author_info = commit.get("author", {}) or {}
                author_name = author_info.get("name", "")
                author_email = author_info.get("email", "")
                date = author_info.get("date", "")

                committer_info = commit.get("committer", {}) or {}
                committer_name = committer_info.get("name", "")
                committer_email = committer_info.get("email", "")

                # Build rich content for better search
                content_parts = [
                    f"Commit: {sha}",
                    f"Repository: {repo_name}",
                    f"Author: {author_name} <{author_email}>",
                    f"Date: {date}",
                    f"\n{message}",
                ]
                if committer_name and committer_name != author_name:
                    content_parts.insert(
                        3, f"Committer: {committer_name} <{committer_email}>"
                    )
                content = "\n".join(content_parts)

                html_url = commit_data.get("html_url", "")

                doc = Document(
                    content=content,
                    metadata={
                        "title": f"[{repo_name}@{sha}] {message.split(chr(10))[0][:80]}",
                        "url": html_url,
                        "repo": repo_name,
                        "author": author_name,
                        "author_email": author_email,
                        "last_modified": date,
                        "item_type": "commit",
                        "source_type": "github",
                    },
                    doc_id=f"{repo_name}@{commit_data.get('sha', '')}",
                )
                documents.append(doc)

            if len(commits) < 100:
                break
            page += 1

        return documents

    async def _discover_repos(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
    ) -> list[str]:
        """Auto-discover accessible repositories."""
        repos: list[str] = []
        page = 1

        while True:
            resp = await client.get(
                f"{GITHUB_API_BASE}/user/repos",
                headers=headers,
                params={
                    "per_page": 100,
                    "page": page,
                    "sort": "updated",
                    "type": "all",
                },
            )
            if resp.status_code != 200:
                logger.warning(
                    "Failed to discover GitHub repos: %s", resp.status_code
                )
                break

            data = resp.json()
            if not data:
                break

            repos.extend(r["full_name"] for r in data)

            if len(data) < 100:
                break
            page += 1

        logger.info("Auto-discovered %d GitHub repositories", len(repos))
        return repos

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for GitHub.

        Returns:
            Sync cursor string, or None.
        """
        return self._last_sync_cursor
