"""RAG (Retrieval-Augmented Generation) engine pipeline.

Ties together vector search, prompt construction, and LLM generation
to answer user questions based on retrieved document context.
"""

import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

from app.core.config import settings
from app.ingestion.embedder import DocumentEmbedder
from app.services.cache import CacheService
from app.services.llm import ChatMessage, LLMResponse, LLMService
from app.services.vector_store import SearchResult, VectorStoreService

logger = logging.getLogger(__name__)

# Default system prompt for the knowledge assistant
SYSTEM_PROMPT = (
    "You are a helpful knowledge assistant. Answer based on the provided context. "
    "Cite sources when possible. If the context does not contain enough information "
    "to answer the question, say so clearly rather than making up an answer."
)

# Default collection names to search across
DEFAULT_COLLECTIONS = ["confluence", "jira", "slack", "github"]


@dataclass
class SourceReference:
    """A reference to a source document used to generate the answer.

    Attributes:
        title: Document title.
        url: URL to the original document.
        source_type: Type of the data source (e.g., "confluence", "jira").
        relevance_score: Similarity score from vector search (0-1).
    """

    title: str
    url: str
    source_type: str
    relevance_score: float


@dataclass
class RAGResponse:
    """Response from the RAG engine containing the answer and source references.

    Attributes:
        answer: The generated text answer.
        sources: List of source references used to generate the answer.
        tokens_used: Optional token usage information.
    """

    answer: str
    sources: list[SourceReference] = field(default_factory=list)
    tokens_used: dict[str, int] | None = None


def _format_context(results: list[SearchResult]) -> str:
    """Format retrieved search results into a context string for the LLM prompt.

    Each document is formatted with its title, source type, URL, and content
    to provide clear attribution in the generated answer.

    Args:
        results: List of search results from the vector store.

    Returns:
        Formatted context string with numbered documents.
    """
    if not results:
        return "No relevant documents found."

    sections: list[str] = []
    for i, result in enumerate(results, 1):
        payload = result.payload
        title = payload.get("title", "Untitled")
        source_type = payload.get("source_type", "unknown")
        url = payload.get("url", "")
        content = payload.get("content", "")

        section = f"[Document {i}]\nTitle: {title}\nSource: {source_type}\n"
        if url:
            section += f"URL: {url}\n"
        section += f"Content:\n{content}"
        sections.append(section)

    return "\n\n---\n\n".join(sections)


def _extract_source_references(results: list[SearchResult]) -> list[SourceReference]:
    """Extract and deduplicate source references from search results.

    Deduplicates by URL (or title+source_type if no URL is available),
    keeping the highest relevance score for each unique source.

    Args:
        results: List of search results from the vector store.

    Returns:
        Deduplicated list of SourceReference objects sorted by relevance score.
    """
    seen: dict[str, SourceReference] = {}

    for result in results:
        payload = result.payload
        title = payload.get("title", "Untitled")
        url = payload.get("url", "")
        source_type = payload.get("source_type", "unknown")

        # Use URL as the dedup key, or title+source_type if URL is absent
        dedup_key = url if url else f"{title}:{source_type}"

        if dedup_key in seen:
            # Keep the higher relevance score
            if result.score > seen[dedup_key].relevance_score:
                seen[dedup_key] = SourceReference(
                    title=title,
                    url=url,
                    source_type=source_type,
                    relevance_score=result.score,
                )
        else:
            seen[dedup_key] = SourceReference(
                title=title,
                url=url,
                source_type=source_type,
                relevance_score=result.score,
            )

    # Sort by relevance score descending
    references = sorted(seen.values(), key=lambda r: r.relevance_score, reverse=True)
    return references


def _build_messages(
    question: str,
    context: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> list[ChatMessage]:
    """Build the list of chat messages for the LLM call.

    Constructs a message sequence that includes optional conversation history
    followed by the current question with context.

    Args:
        question: The user's current question.
        context: Formatted context string from retrieved documents.
        conversation_history: Optional list of previous messages, each with
            "role" and "content" keys.

    Returns:
        List of ChatMessage objects ready for the LLM.
    """
    messages: list[ChatMessage] = []

    # Include conversation history for follow-up support
    if conversation_history:
        for msg in conversation_history:
            messages.append(ChatMessage(role=msg["role"], content=msg["content"]))

    # Build the user message with context
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    messages.append(ChatMessage(role="user", content=user_message))

    return messages


class RAGEngine:
    """Core RAG pipeline that ties together vector search, prompt construction, and LLM.

    Orchestrates the full flow: embed the question, search for relevant documents,
    construct a prompt with context, and generate an answer via the LLM service.

    Attributes:
        vector_store: Service for vector similarity search.
        llm: Service for LLM text generation.
        embedder: Service for generating text embeddings.
        cache: Service for caching results.
        top_k: Number of documents to retrieve per search.
        collections: List of collection names to search across.
    """

    def __init__(
        self,
        vector_store: VectorStoreService | None = None,
        llm: LLMService | None = None,
        embedder: DocumentEmbedder | None = None,
        cache: CacheService | None = None,
        top_k: int | None = None,
        collections: list[str] | None = None,
    ) -> None:
        """Initialize the RAG engine with injected dependencies.

        Args:
            vector_store: Vector store service for document retrieval.
                Defaults to a new mock instance.
            llm: LLM service for text generation. Defaults to a new mock instance.
            embedder: Document embedder for query embedding.
                Defaults to a new instance.
            cache: Cache service for result caching. Defaults to a new mock instance.
            top_k: Number of documents to retrieve per search.
                Defaults to settings.rag_top_k.
            collections: List of collection names to search across.
                Defaults to DEFAULT_COLLECTIONS.
        """
        self.vector_store = vector_store or VectorStoreService(mock=True)
        self.llm = llm or LLMService()
        self.embedder = embedder or DocumentEmbedder()
        self.cache = cache or CacheService(mock=True)
        self.top_k = top_k if top_k is not None else settings.rag_top_k
        self.collections = collections or list(DEFAULT_COLLECTIONS)

    async def _retrieve(
        self,
        question: str,
        source_filter: str | None = None,
    ) -> list[SearchResult]:
        """Embed the question and search the vector store for relevant documents.

        Searches across all configured collections (or a single filtered one)
        and returns aggregated results sorted by relevance.

        Args:
            question: The user's question to search for.
            source_filter: Optional source type to restrict search to
                (e.g., "confluence", "jira").

        Returns:
            List of SearchResult objects sorted by descending similarity score.
        """
        # Step 1: Embed the question
        query_vector = await self.embedder.embed_single(question)

        # Step 2: Determine which collections to search
        if source_filter:
            target_collections = [source_filter]
        else:
            target_collections = self.collections

        # Step 3: Search each collection and aggregate results
        all_results: list[SearchResult] = []
        for collection in target_collections:
            try:
                if not await self.vector_store.collection_exists(collection):
                    logger.debug(
                        "Collection '%s' does not exist, skipping.", collection
                    )
                    continue

                results = await self.vector_store.search(
                    collection=collection,
                    query_vector=query_vector,
                    limit=self.top_k,
                )
                all_results.extend(results)
            except Exception as e:
                logger.warning("Error searching collection '%s': %s", collection, e)

        # Sort aggregated results by score descending and take top_k
        all_results.sort(key=lambda r: r.score, reverse=True)
        return all_results[: self.top_k]

    async def answer(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
        source_filter: str | None = None,
        stream: bool = False,
    ) -> RAGResponse | AsyncGenerator[str, None]:
        """Answer a question using the RAG pipeline.

        Embeds the question, retrieves relevant documents from the vector store,
        constructs a prompt with context and conversation history, and generates
        an answer via the LLM.

        Args:
            question: The user's question.
            conversation_history: Optional list of previous messages for
                follow-up support. Each dict has "role" and "content" keys.
            source_filter: Optional source type to restrict search scope
                (e.g., "confluence", "jira").
            stream: If True, return an async generator that yields answer chunks.

        Returns:
            RAGResponse if stream=False, or async generator of string chunks
            if stream=True.
        """
        logger.info(
            "RAG answer: question=%r, source_filter=%s, stream=%s",
            question[:100],
            source_filter,
            stream,
        )

        # Step 1: Retrieve relevant documents
        results = await self._retrieve(question, source_filter=source_filter)
        logger.info("Retrieved %d documents for question.", len(results))

        # Step 2: Format context from retrieved documents
        context = _format_context(results)

        # Step 3: Extract source references
        sources = _extract_source_references(results)

        # Step 4: Build messages
        messages = _build_messages(
            question=question,
            context=context,
            conversation_history=conversation_history,
        )

        if stream:
            return self._stream_answer(messages, sources)

        # Step 5: Call LLM (non-streaming)
        response = await self.llm.chat(
            messages,
            system_prompt=SYSTEM_PROMPT,
        )

        # Handle the response
        if isinstance(response, LLMResponse):
            return RAGResponse(
                answer=response.content,
                sources=sources,
                tokens_used=response.usage,
            )

        # Fallback (should not happen for non-streaming)
        return RAGResponse(
            answer="",
            sources=sources,
        )

    async def _stream_answer(
        self,
        messages: list[ChatMessage],
        sources: list[SourceReference],
    ) -> AsyncGenerator[str, None]:
        """Internal streaming generator for answer chunks.

        Args:
            messages: Chat messages for the LLM.
            sources: Pre-computed source references.

        Yields:
            String chunks of the generated answer.
        """
        async for chunk in self.llm.chat_stream(
            messages,
            system_prompt=SYSTEM_PROMPT,
        ):
            yield chunk

    async def answer_stream(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
        source_filter: str | None = None,
    ) -> tuple[AsyncGenerator[str, None], list[SourceReference]]:
        """Answer a question with streaming response and source references.

        Similar to answer() but returns the streaming generator and source
        references separately, so the caller can process chunks as they arrive
        and then display sources after streaming is complete.

        Args:
            question: The user's question.
            conversation_history: Optional list of previous messages.
            source_filter: Optional source type to restrict search scope.

        Returns:
            Tuple of (async generator yielding answer chunks, list of source
            references).
        """
        logger.info(
            "RAG answer_stream: question=%r, source_filter=%s",
            question[:100],
            source_filter,
        )

        # Step 1: Retrieve relevant documents
        results = await self._retrieve(question, source_filter=source_filter)
        logger.info("Retrieved %d documents for streaming answer.", len(results))

        # Step 2: Format context from retrieved documents
        context = _format_context(results)

        # Step 3: Extract source references
        sources = _extract_source_references(results)

        # Step 4: Build messages
        messages = _build_messages(
            question=question,
            context=context,
            conversation_history=conversation_history,
        )

        # Step 5: Create streaming generator
        async def _generate() -> AsyncGenerator[str, None]:
            async for chunk in self.llm.chat_stream(
                messages,
                system_prompt=SYSTEM_PROMPT,
            ):
                yield chunk

        return _generate(), sources
