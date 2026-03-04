"""Document chunking strategies for the ingestion pipeline.

Splits documents into smaller chunks suitable for embedding and vector storage.
Uses LangChain's RecursiveCharacterTextSplitter for intelligent text splitting.
"""

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.ingestion.base import Document

logger = logging.getLogger(__name__)


class DocumentChunker:
    """Splits documents into smaller chunks for embedding.

    Uses LangChain's RecursiveCharacterTextSplitter to split text at
    natural boundaries (paragraphs, sentences, words) while respecting
    chunk size limits and preserving metadata through chunking.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        """Initialize the chunker with size and overlap settings.

        Args:
            chunk_size: Maximum characters per chunk.
                Defaults to settings.rag_chunk_size.
            chunk_overlap: Overlap between consecutive chunks.
                Defaults to settings.rag_chunk_overlap.
        """
        self.chunk_size = chunk_size or settings.rag_chunk_size
        self.chunk_overlap = chunk_overlap or settings.rag_chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split(self, document: Document) -> list[Document]:
        """Split a document into smaller chunks.

        Splits the document content using RecursiveCharacterTextSplitter
        and creates new Document instances for each chunk with preserved
        metadata. Each chunk receives a chunk_index metadata field.

        Args:
            document: The document to split.

        Returns:
            List of chunked documents with preserved metadata.
            Returns a single-element list with the original document
            if the content is shorter than chunk_size.
        """
        if not document.content or not document.content.strip():
            logger.debug(
                "Skipping empty document: doc_id=%s",
                document.doc_id,
            )
            return []

        text_chunks = self._splitter.split_text(document.content)

        if not text_chunks:
            return []

        chunks: list[Document] = []
        for i, chunk_text in enumerate(text_chunks):
            chunk_metadata = {
                **document.metadata,
                "chunk_index": i,
                "total_chunks": len(text_chunks),
                "parent_doc_id": document.doc_id,
            }
            chunk_doc = Document(
                content=chunk_text,
                metadata=chunk_metadata,
                doc_id=f"{document.doc_id}_chunk_{i}"
                if document.doc_id
                else f"chunk_{i}",
            )
            chunks.append(chunk_doc)

        logger.debug(
            "Split document %s into %d chunks",
            document.doc_id,
            len(chunks),
        )
        return chunks

    def split_many(self, documents: list[Document]) -> list[Document]:
        """Split multiple documents into chunks.

        Convenience method that applies split() to each document
        and collects all resulting chunks.

        Args:
            documents: List of documents to split.

        Returns:
            Flat list of all chunked documents.
        """
        all_chunks: list[Document] = []
        for doc in documents:
            all_chunks.extend(self.split(doc))
        return all_chunks
