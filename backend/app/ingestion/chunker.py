"""Document chunking strategies for the ingestion pipeline.

Splits documents into smaller chunks suitable for embedding and vector storage.
"""

from app.ingestion.base import Document


class DocumentChunker:
    """Splits documents into smaller chunks for embedding.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        """Initialize the chunker with size and overlap settings.

        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Overlap between consecutive chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, document: Document) -> list[Document]:
        """Split a document into smaller chunks.

        Args:
            document: The document to split.

        Returns:
            List of chunked documents with preserved metadata.
        """
        # TODO: Implement proper text splitting with LangChain
        return [document]
