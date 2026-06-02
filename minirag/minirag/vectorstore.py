"""
VectorStore — FAISS-backed index for storing and retrieving document embeddings.
Supports persistence to disk (save/load) for production use.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A text chunk with its metadata."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    """A retrieved document with its similarity score."""

    document: Document
    score: float  # cosine similarity in [0, 1]


class VectorStore:
    """FAISS-based vector index with document storage.

    Internally uses IndexFlatIP (inner product) on L2-normalized vectors,
    which is equivalent to cosine similarity and faster than IndexFlatL2.

    Args:
        dim: Embedding dimensionality (must match the Embedder used).

    Example:
        >>> store = VectorStore(dim=384)
        >>> store.add([Document(id="1", text="hello")], np.random.rand(1, 384))
        >>> results = store.search(query_vec, k=3)
    """

    def __init__(self, dim: int):
        self.dim = dim
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(dim)
        self._documents: List[Document] = []

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, documents: List[Document], vectors: np.ndarray) -> None:
        """Add documents and their pre-computed embeddings to the index.

        Args:
            documents: Document objects (must match vectors row-for-row).
            vectors: Float32 array of shape (n, dim).
        """
        if len(documents) != vectors.shape[0]:
            raise ValueError(
                f"Mismatch: {len(documents)} documents vs {vectors.shape[0]} vectors"
            )
        vectors = vectors.astype(np.float32)
        self._index.add(vectors)
        self._documents.extend(documents)
        logger.info("Added %d documents (total: %d)", len(documents), len(self._documents))

    def clear(self) -> None:
        """Remove all documents and reset the index."""
        self._index.reset()
        self._documents.clear()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[SearchResult]:
        """Retrieve the top-k most similar documents.

        Args:
            query_vector: 1-D float32 array of shape (dim,).
            k: Number of results to return.

        Returns:
            List of SearchResult sorted by descending similarity.
        """
        if self._index.ntotal == 0:
            return []

        k = min(k, self._index.ntotal)
        query = query_vector.astype(np.float32).reshape(1, -1)
        scores, indices = self._index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(SearchResult(document=self._documents[idx], score=float(score)))
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist index and documents to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "documents.pkl", "wb") as f:
            pickle.dump(self._documents, f)
        logger.info("VectorStore saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """Load a previously saved VectorStore from disk."""
        path = Path(path)
        index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "documents.pkl", "rb") as f:
            documents = pickle.load(f)
        store = cls(dim=index.d)
        store._index = index
        store._documents = documents
        logger.info("VectorStore loaded: %d documents", len(documents))
        return store

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._index.ntotal

    def __repr__(self) -> str:
        return f"VectorStore(dim={self.dim}, documents={len(self)})"
