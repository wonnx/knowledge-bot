"""RAG (Retrieval-Augmented Generation) engine pipeline.

Ties together vector search, prompt construction, and LLM generation
to answer user questions based on retrieved document context.

Enhanced with multi-query retrieval and RRF score fusion for better recall.
"""

import json
import logging
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

from app.core.config import settings
from app.ingestion.embedder import DocumentEmbedder
from app.services.cache import CacheService
from app.services.llm import ChatMessage, LLMResponse, LLMService
from app.services.vector_store import SearchResult, VectorStoreService

logger = logging.getLogger(__name__)

# Default system prompt for the knowledge assistant
SYSTEM_PROMPT = """You are an internal knowledge assistant for the company.
Your job is to answer questions accurately based on the retrieved context documents.

## Rules
- Answer in the same language as the user's question.
- Base your answer ONLY on the provided context. Do NOT make up information.
- Synthesize information from multiple sources into a coherent answer.
- When citing sources, use the document title or URL — never say "Document 1" or refer to internal labels.
- If the context lacks enough information, say so honestly.
- Use clear formatting: headings, bullet points, or numbered lists when appropriate.
- Be concise but thorough. Provide actionable details when available.
"""

# Prompt for generating multiple search queries from a user question
_QUERY_EXPANSION_PROMPT = """Given the user's question, generate 3 different search queries that would help find relevant documents in a company knowledge base (Confluence, Jira, Slack, GitHub).

Each query should approach the question from a different angle:
1. A direct rephrasing of the question
2. A query focusing on key technical terms or project names
3. A broader query that captures related context

User question: {question}

Respond with a JSON array of 3 strings, nothing else. Example:
["query 1", "query 2", "query 3"]"""

# Default collection names to search across
DEFAULT_COLLECTIONS = ["confluence", "jira", "slack", "github"]

# Regex patterns for document ID detection
_JIRA_KEY_PATTERN = re.compile(r"\b([A-Z][A-Z0-9]+-\d+)\b")
_GITHUB_ISSUE_PATTERN = re.compile(r"#(\d+)\b")

# Number of results to fetch per query per collection before fusion
_RETRIEVAL_LIMIT_PER_QUERY = 20

# RRF constant (standard value from the original RRF paper)
_RRF_K = 60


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
        Formatted context string.
    """
    if not results:
        return "No relevant documents found."

    sections: list[str] = []
    for result in results:
        payload = result.payload
        title = payload.get("title", "Untitled")
        source_type = payload.get("source_type", "unknown")
        url = payload.get("url", "")
        content = payload.get("content", "")

        header = f"**{title}** ({source_type})"
        if url:
            header += f"\n{url}"
        section = f"{header}\n{content}"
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


def _rrf_fuse(
    ranked_lists: list[list[SearchResult]],
    k: int = _RRF_K,
) -> list[SearchResult]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion.

    RRF assigns each result a score of 1/(k + rank) for each list it
    appears in, then sums scores across lists. This produces a robust
    combined ranking even when individual scores aren't comparable.

    Args:
        ranked_lists: List of ranked search result lists.
        k: RRF constant (default 60).

    Returns:
        Fused list of SearchResult sorted by combined RRF score.
    """
    scores: dict[str, float] = {}
    best_result: dict[str, SearchResult] = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list):
            doc_id = result.id
            rrf_score = 1.0 / (k + rank + 1)
            scores[doc_id] = scores.get(doc_id, 0.0) + rrf_score

            # Keep the result with the highest original score
            if doc_id not in best_result or result.score > best_result[doc_id].score:
                best_result[doc_id] = result

    # Sort by fused score descending
    sorted_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    return [
        SearchResult(
            id=doc_id,
            score=scores[doc_id],
            payload=best_result[doc_id].payload,
        )
        for doc_id in sorted_ids
    ]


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
    """Core RAG pipeline with multi-query retrieval and RRF score fusion.

    Pipeline:
    1. Expand the user question into multiple search queries via LLM
    2. Embed each query and search the vector store
    3. Fuse results using Reciprocal Rank Fusion (RRF)
    4. Format top results as context and generate the answer

    Attributes:
        vector_store: Service for vector similarity search.
        llm: Service for LLM text generation.
        embedder: Service for generating text embeddings.
        cache: Service for caching results.
        top_k: Number of final documents to pass to the LLM.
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
            llm: LLM service for text generation.
            embedder: Document embedder for query embedding.
            cache: Cache service for result caching.
            top_k: Number of documents to pass to the LLM.
                Defaults to settings.rag_top_k.
            collections: List of collection names to search across.
                Defaults to DEFAULT_COLLECTIONS.
        """
        self.vector_store = vector_store or VectorStoreService()
        self.llm = llm or LLMService()
        self.embedder = embedder or DocumentEmbedder()
        self.cache = cache or CacheService()
        self.top_k = top_k if top_k is not None else settings.rag_top_k
        self.collections = collections or list(DEFAULT_COLLECTIONS)

    async def _expand_query(self, question: str) -> list[str]:
        """Use the LLM to generate multiple search queries from the question.

        Args:
            question: The user's original question.

        Returns:
            List of search queries (always includes the original question).
        """
        queries = [question]

        try:
            prompt = _QUERY_EXPANSION_PROMPT.format(question=question)
            response = await self.llm.chat(
                [ChatMessage(role="user", content=prompt)],
                system_prompt="You generate search queries. Respond only with a JSON array.",
            )

            if isinstance(response, LLMResponse):
                text = response.content.strip()
                # Extract JSON array from response
                start = text.find("[")
                end = text.rfind("]") + 1
                if start >= 0 and end > start:
                    expanded = json.loads(text[start:end])
                    if isinstance(expanded, list):
                        queries.extend(str(q) for q in expanded if q)
                        logger.info(
                            "Expanded query into %d search queries", len(queries)
                        )
        except Exception as e:
            logger.warning("Query expansion failed, using original query: %s", e)

        return queries

    async def _search_single_query(
        self,
        query_vector: list[float],
        target_collections: list[str],
        limit: int,
    ) -> list[SearchResult]:
        """Search all target collections with a single query vector.

        Args:
            query_vector: The embedding vector to search with.
            target_collections: Collections to search.
            limit: Max results per collection.

        Returns:
            Aggregated search results.
        """
        results: list[SearchResult] = []
        for collection in target_collections:
            try:
                if not await self.vector_store.collection_exists(collection):
                    continue
                hits = await self.vector_store.search(
                    collection=collection,
                    query_vector=query_vector,
                    limit=limit,
                )
                results.extend(hits)
            except Exception as e:
                logger.warning("Error searching collection '%s': %s", collection, e)
        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    async def _keyword_search(
        self,
        question: str,
        target_collections: list[str],
    ) -> list[SearchResult]:
        """Search for documents by detected ID patterns (Jira keys, etc.).

        Detects Jira issue keys (e.g. DT-34) and performs payload keyword
        search to ensure exact ID matches are always found.

        Args:
            question: The user's question.
            target_collections: Collections to search.

        Returns:
            List of keyword-matched SearchResult objects.
        """
        results: list[SearchResult] = []

        # Detect Jira issue keys (e.g. DT-34, PROJ-123)
        jira_keys = _JIRA_KEY_PATTERN.findall(question)
        if jira_keys and ("jira" in target_collections):
            for key in jira_keys:
                try:
                    hits = await self.vector_store.scroll_by_keyword(
                        collection="jira",
                        field="title",
                        keyword=key,
                        limit=5,
                    )
                    results.extend(hits)
                    logger.info("Keyword search for Jira key '%s': %d hits", key, len(hits))
                except Exception as e:
                    logger.warning("Keyword search failed for '%s': %s", key, e)

        return results

    async def _retrieve(
        self,
        question: str,
        source_filter: str | None = None,
    ) -> list[SearchResult]:
        """Multi-query retrieval with RRF fusion and keyword boosting.

        1. Keyword search for detected document IDs (Jira keys, etc.)
        2. Expand the question into multiple search queries
        3. Embed and search each query
        4. Fuse results using RRF
        5. Boost keyword-matched results to the top
        6. Return top_k results

        Args:
            question: The user's question to search for.
            source_filter: Optional source type to restrict search.

        Returns:
            List of SearchResult objects sorted by RRF fused score.
        """
        # Determine target collections
        if source_filter:
            target_collections = [source_filter]
        else:
            target_collections = self.collections

        # Step 0: Keyword search for exact ID matches
        keyword_results = await self._keyword_search(question, target_collections)
        keyword_ids = {r.id for r in keyword_results}

        # Step 1: Expand query
        queries = await self._expand_query(question)

        # Step 2: Embed all queries
        query_vectors: list[list[float]] = []
        for q in queries:
            vec = await self.embedder.embed_single(q)
            query_vectors.append(vec)

        # Step 3: Search with each query vector
        ranked_lists: list[list[SearchResult]] = []
        for vec in query_vectors:
            results = await self._search_single_query(
                query_vector=vec,
                target_collections=target_collections,
                limit=_RETRIEVAL_LIMIT_PER_QUERY,
            )
            ranked_lists.append(results)

        # Step 4: Fuse with RRF
        fused = _rrf_fuse(ranked_lists)

        # Step 5: Merge keyword results — prepend exact matches that aren't already in fused
        fused_ids = {r.id for r in fused}
        extra_keyword = [r for r in keyword_results if r.id not in fused_ids]
        merged = extra_keyword + fused

        # Also boost keyword-matched results already in fused to the top
        if keyword_ids:
            boosted = [r for r in merged if r.id in keyword_ids]
            rest = [r for r in merged if r.id not in keyword_ids]
            merged = boosted + rest

        logger.info(
            "Multi-query retrieval: %d queries, %d keyword hits, %d unique results, returning top %d",
            len(queries),
            len(keyword_results),
            len(merged),
            self.top_k,
        )

        return merged[: self.top_k]

    async def answer(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
        source_filter: str | None = None,
        stream: bool = False,
    ) -> RAGResponse | AsyncGenerator[str, None]:
        """Answer a question using the RAG pipeline.

        Args:
            question: The user's question.
            conversation_history: Optional list of previous messages.
            source_filter: Optional source type to restrict search scope.
            stream: If True, return an async generator that yields answer chunks.

        Returns:
            RAGResponse if stream=False, or async generator if stream=True.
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
