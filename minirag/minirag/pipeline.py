"""
Pipeline — the top-level RAG orchestrator.
Ties together Retriever + Generator into a single, clean interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from minirag.embedder import Embedder
from minirag.generator import Generator
from minirag.retriever import Retriever
from minirag.vectorstore import SearchResult

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Full response from a RAG query, including intermediate results."""

    query: str
    answer: str
    sources: List[SearchResult]

    def __str__(self) -> str:
        sources_str = "\n".join(
            f"  [{i+1}] ({r.score:.2%}) {r.document.text[:120]}..."
            for i, r in enumerate(self.sources)
        )
        return f"Answer: {self.answer}\n\nSources:\n{sources_str}"


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline.

    Usage:
        >>> pipeline = RAGPipeline()
        >>> pipeline.ingest("path/to/document.txt")
        >>> response = pipeline.query("What is the capital of France?")
        >>> print(response.answer)

    Or ingest raw text:
        >>> pipeline.ingest_text("Paris is the capital of France...")
        >>> response = pipeline.query("What is the capital of France?")
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        generator: Optional[Generator] = None,
        retrieval_k: int = 5,
    ):
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()
        self.retrieval_k = retrieval_k
        logger.info("RAGPipeline initialized (k=%d)", retrieval_k)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, file_path: str, encoding: str = "utf-8") -> int:
        """Read a text file and index its contents.

        Args:
            file_path: Path to a .txt file.
            encoding: File encoding.

        Returns:
            Number of chunks indexed.
        """
        path = Path(file_path)
        text = path.read_text(encoding=encoding)
        metadata = {"source": str(path), "filename": path.name}
        n = self.retriever.add_text(text, metadata=metadata)
        logger.info("Ingested %s → %d chunks", path.name, n)
        return n

    def ingest_text(self, text: str, source: str = "manual", metadata: Optional[dict] = None) -> int:
        """Index a raw string directly."""
        meta = {"source": source, **(metadata or {})}
        return self.retriever.add_text(text, metadata=meta)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> RAGResponse:
        """Run a full RAG cycle: retrieve → generate.

        Args:
            question: The user's natural-language question.

        Returns:
            RAGResponse with answer and source chunks.
        """
        logger.info("Query: %s", question)

        # Step 1: Semantic retrieval
        results = self.retriever.query(question, k=self.retrieval_k)
        logger.info("Retrieved %d chunks", len(results))

        # Step 2: Grounded generation
        answer = self.generator.generate(question, results)

        return RAGResponse(query=question, answer=answer, sources=results)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "./minirag_store") -> None:
        """Persist the vector store so you don't need to re-ingest."""
        self.retriever.save(path)

    def load(self, path: str = "./minirag_store") -> None:
        """Load a previously saved vector store."""
        self.retriever.load(path)
