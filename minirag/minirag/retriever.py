"""
Retriever — ingests raw text, chunks it, embeds it, and provides semantic search.
This is the main entry point for populating and querying the knowledge base.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import List, Optional

from minirag.embedder import Embedder
from minirag.vectorstore import Document, SearchResult, VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """High-level interface for indexing documents and running semantic search.

    Handles:
    - Text chunking (sentence-aware sliding window)
    - Embedding generation via Embedder
    - Storage and retrieval via VectorStore

    Args:
        embedder: An Embedder instance (or None to create with defaults).
        chunk_size: Approximate character length of each chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Example:
        >>> retriever = Retriever()
        >>> retriever.add_text("Your long document text here...")
        >>> results = retriever.query("What is the main topic?", k=3)
        >>> for r in results:
        ...     print(r.score, r.document.text[:80])
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.embedder = embedder or Embedder()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.store = VectorStore(dim=self.embedder.dim)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_text(self, text: str, metadata: Optional[dict] = None) -> int:
        """Chunk, embed, and index a raw text string.

        Args:
            text: The full text to ingest.
            metadata: Optional key-value metadata attached to every chunk.

        Returns:
            Number of chunks indexed.
        """
        chunks = self._chunk(text)
        if not chunks:
            return 0

        documents = [
            Document(
                id=str(uuid.uuid4()),
                text=chunk,
                metadata=metadata or {},
            )
            for chunk in chunks
        ]
        vectors = self.embedder.embed([d.text for d in documents])
        self.store.add(documents, vectors)
        logger.info("Indexed %d chunks from text (%d chars)", len(chunks), len(text))
        return len(chunks)

    def add_documents(self, documents: List[Document]) -> None:
        """Index pre-built Document objects directly."""
        vectors = self.embedder.embed([d.text for d in documents])
        self.store.add(documents, vectors)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def query(self, query: str, k: int = 5) -> List[SearchResult]:
        """Semantic search over the indexed knowledge base.

        Args:
            query: Natural-language question or search string.
            k: Number of results to return.

        Returns:
            List of SearchResult sorted by descending cosine similarity.
        """
        query_vec = self.embedder.embed_one(query)
        return self.store.search(query_vec, k=k)

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def _chunk(self, text: str) -> List[str]:
        """Split text into overlapping chunks, respecting sentence boundaries where possible."""
        text = text.strip()
        if not text:
            return []

        # Split into sentences on common terminators
        sentences = re.split(r"(?<=[.!?])\s+", text)

        chunks: List[str] = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= self.chunk_size:
                current = (current + " " + sentence).strip()
            else:
                if current:
                    chunks.append(current)
                # Start next chunk with overlap
                if self.chunk_overlap > 0 and current:
                    overlap_text = current[-self.chunk_overlap:]
                    current = (overlap_text + " " + sentence).strip()
                else:
                    current = sentence

        if current:
            chunks.append(current)

        return chunks

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist the vector store to disk."""
        self.store.save(path)

    def load(self, path: str) -> None:
        """Load a previously saved vector store."""
        self.store = VectorStore.load(path)

    def __repr__(self) -> str:
        return f"Retriever(chunks={len(self.store)}, chunk_size={self.chunk_size})"
