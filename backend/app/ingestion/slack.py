"""Slack data source ingester.

Fetches messages from Slack channels using the Web API for indexing.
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

SLACK_API_BASE = "https://slack.com/api"


class SlackIngester(BaseIngester):
    """Ingester for Slack channel messages.

    Connects to a Slack workspace via Web API and fetches messages
    from configured channels for indexing.

    Attributes:
        channel_ids: List of Slack channel IDs to sync.
        _bot_token: Slack bot OAuth token.
        _last_sync_cursor: Stored cursor from the last sync.
    """

    def __init__(
        self,
        channel_ids: list[str] | None = None,
        bot_token: str | None = None,
        chunker: DocumentChunker | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        """Initialize the Slack ingester.

        Args:
            channel_ids: List of channel IDs to sync.
            bot_token: Slack bot token. Defaults to settings.
            chunker: Document chunker instance.
            embedder: Document embedder instance.
            vector_store: Vector store service.
        """
        super().__init__(
            source_type="slack",
            collection_name="slack",
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
        )
        self.channel_ids = channel_ids or []
        self._bot_token = bot_token or settings.slack_bot_token
        self._last_sync_cursor: str | None = None

    async def fetch_documents(
        self,
        since: str | None = None,
    ) -> list[Document]:
        """Fetch messages from Slack channels via Web API.

        Args:
            since: ISO 8601 timestamp for incremental sync.

        Returns:
            List of documents from Slack.
        """
        if not self._bot_token:
            logger.warning("Slack bot token not configured, skipping.")
            return []

        documents: list[Document] = []
        headers = {"Authorization": f"Bearer {self._bot_token}"}

        # Convert ISO timestamp to Unix timestamp for Slack API
        oldest = "0"
        if since:
            try:
                dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
                oldest = str(dt.timestamp())
            except ValueError:
                pass

        async with httpx.AsyncClient(timeout=30.0) as client:
            # Get channel info for names
            channel_names = await self._get_channel_names(
                client, headers
            )

            # Auto-discover all channels if none specified
            channel_ids = self.channel_ids or list(channel_names.keys())
            if not channel_ids:
                logger.warning("No Slack channels found, skipping.")
                return []

            logger.info(
                "Fetching Slack messages (channels=%d, since=%s)",
                len(channel_ids),
                since,
            )

            for channel_id in channel_ids:
                channel_docs = await self._fetch_channel_messages(
                    client, headers, channel_id, oldest, channel_names
                )
                documents.extend(channel_docs)

        self._last_sync_cursor = datetime.now(timezone.utc).isoformat()
        logger.info("Fetched %d Slack messages", len(documents))
        return documents

    async def _get_channel_names(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
    ) -> dict[str, str]:
        """Fetch channel ID to name mapping for channels the bot belongs to.

        Uses users.conversations to get only channels where the bot
        is a member, ensuring we can actually read their history.
        """
        names: dict[str, str] = {}
        cursor = None

        while True:
            params: dict[str, str | int] = {
                "types": "public_channel,private_channel",
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor

            resp = await client.get(
                f"{SLACK_API_BASE}/users.conversations",
                headers=headers,
                params=params,
            )
            if resp.status_code != 200:
                break
            data = resp.json()
            if not data.get("ok"):
                logger.warning(
                    "Slack users.conversations error: %s",
                    data.get("error", "unknown"),
                )
                break
            for ch in data.get("channels", []):
                names[ch["id"]] = ch.get("name", ch["id"])

            cursor = (
                data.get("response_metadata", {}).get("next_cursor")
            )
            if not cursor:
                break

        logger.info(
            "Bot is a member of %d Slack channels", len(names)
        )
        return names

    async def _join_channel(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        channel_id: str,
    ) -> bool:
        """Attempt to join a channel so the bot can read messages."""
        resp = await client.post(
            f"{SLACK_API_BASE}/conversations.join",
            headers=headers,
            json={"channel": channel_id},
        )
        data = resp.json()
        if data.get("ok"):
            logger.info("Bot joined channel %s", channel_id)
            return True
        logger.debug(
            "Could not join channel %s: %s",
            channel_id,
            data.get("error", "unknown"),
        )
        return False

    async def _fetch_channel_messages(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        channel_id: str,
        oldest: str,
        channel_names: dict[str, str],
    ) -> list[Document]:
        """Fetch messages from a single Slack channel."""
        documents: list[Document] = []
        cursor = None
        channel_name = channel_names.get(channel_id, channel_id)
        joined_retry = False

        while True:
            params: dict[str, str | int] = {
                "channel": channel_id,
                "oldest": oldest,
                "limit": 100,
            }
            if cursor:
                params["cursor"] = cursor

            resp = await client.get(
                f"{SLACK_API_BASE}/conversations.history",
                headers=headers,
                params=params,
            )
            resp.raise_for_status()
            data = resp.json()

            if not data.get("ok"):
                error = data.get("error", "unknown")
                if error == "not_in_channel" and not joined_retry:
                    joined_retry = True
                    if await self._join_channel(
                        client, headers, channel_id
                    ):
                        continue  # Retry once after joining
                logger.warning(
                    "Slack API error for channel %s: %s",
                    channel_id,
                    error,
                )
                break

            messages = data.get("messages", [])
            for msg in messages:
                text = msg.get("text", "").strip()
                if not text or msg.get("subtype"):
                    continue

                ts = msg.get("ts", "")
                user = msg.get("user", "unknown")

                try:
                    msg_dt = datetime.fromtimestamp(
                        float(ts), tz=timezone.utc
                    )
                    msg_time = msg_dt.isoformat()
                except (ValueError, OSError):
                    msg_time = ts

                doc = Document(
                    content=text,
                    metadata={
                        "title": f"#{channel_name} message",
                        "url": "",
                        "channel_id": channel_id,
                        "channel_name": channel_name,
                        "author": user,
                        "last_modified": msg_time,
                        "source_type": "slack",
                    },
                    doc_id=f"{channel_id}-{ts}",
                )
                documents.append(doc)

            # Pagination
            cursor = (
                data.get("response_metadata", {}).get("next_cursor")
            )
            if not cursor:
                break

        return documents

    async def get_last_sync_cursor(self) -> str | None:
        """Return the last sync cursor for Slack.

        Returns:
            Sync cursor string, or None.
        """
        return self._last_sync_cursor
