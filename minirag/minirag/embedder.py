"""
Embedder module — converts text chunks into dense vector representations.
Uses sentence-transformers for local, API-free embedding generation.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "all-MiniLM-L6-v2"  # 384-dim, fast and accurate


class Embedder:
    """Wraps a SentenceTransformer model for batch text embedding.

    Args:
        model_name: HuggingFace model identifier (default: all-MiniLM-L6-v2).
        device: 'cpu', 'cuda', or 'mps'. Auto-detected if None.

    Example:
        >>> embedder = Embedder()
        >>> vecs = embedder.embed(["Hello world", "Another sentence"])
        >>> vecs.shape
        (2, 384)
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        logger.info("Embedding dim: %d", self.dim)

    def embed(self, texts: List[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
        """Embed a list of texts.

        Args:
            texts: Input strings to embed.
            batch_size: Number of texts per forward pass.
            normalize: L2-normalize embeddings (recommended for cosine similarity).

        Returns:
            Float32 numpy array of shape (len(texts), dim).
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=len(texts) > 128,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        """Convenience wrapper for a single string."""
        return self.embed([text])[0]
