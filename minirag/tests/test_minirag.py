"""
Unit tests for MiniRAG core components.
Run with: pytest tests/ -v
"""

import numpy as np
import pytest

from minirag.vectorstore import Document, VectorStore
from minirag.embedder import Embedder
from minirag.retriever import Retriever


# ---------------------------------------------------------------------------
# VectorStore tests
# ---------------------------------------------------------------------------


class TestVectorStore:
    DIM = 8

    def _random_vecs(self, n: int) -> np.ndarray:
        vecs = np.random.rand(n, self.DIM).astype(np.float32)
        # L2-normalize to simulate real embeddings
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / norms

    def test_add_and_len(self):
        store = VectorStore(dim=self.DIM)
        docs = [Document(id=str(i), text=f"doc {i}") for i in range(5)]
        store.add(docs, self._random_vecs(5))
        assert len(store) == 5

    def test_search_returns_k_results(self):
        store = VectorStore(dim=self.DIM)
        docs = [Document(id=str(i), text=f"doc {i}") for i in range(10)]
        store.add(docs, self._random_vecs(10))
        query = self._random_vecs(1)[0]
        results = store.search(query, k=3)
        assert len(results) == 3

    def test_search_scores_descending(self):
        store = VectorStore(dim=self.DIM)
        docs = [Document(id=str(i), text=f"doc {i}") for i in range(10)]
        store.add(docs, self._random_vecs(10))
        query = self._random_vecs(1)[0]
        results = store.search(query, k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_empty_store_returns_empty(self):
        store = VectorStore(dim=self.DIM)
        query = self._random_vecs(1)[0]
        assert store.search(query) == []

    def test_clear(self):
        store = VectorStore(dim=self.DIM)
        docs = [Document(id="1", text="hello")]
        store.add(docs, self._random_vecs(1))
        store.clear()
        assert len(store) == 0

    def test_add_mismatch_raises(self):
        store = VectorStore(dim=self.DIM)
        docs = [Document(id="1", text="a"), Document(id="2", text="b")]
        with pytest.raises(ValueError, match="Mismatch"):
            store.add(docs, self._random_vecs(3))  # 3 vecs, 2 docs

    def test_save_load(self, tmp_path):
        store = VectorStore(dim=self.DIM)
        docs = [Document(id=str(i), text=f"doc {i}", metadata={"i": i}) for i in range(5)]
        store.add(docs, self._random_vecs(5))
        store.save(tmp_path / "store")

        loaded = VectorStore.load(tmp_path / "store")
        assert len(loaded) == 5
        assert loaded._documents[2].text == "doc 2"


# ---------------------------------------------------------------------------
# Embedder tests (uses real model — mark slow if needed)
# ---------------------------------------------------------------------------


class TestEmbedder:
    @pytest.fixture(scope="class")
    def embedder(self):
        return Embedder()  # downloads model once per test session

    def test_embed_shape(self, embedder):
        vecs = embedder.embed(["hello", "world"])
        assert vecs.shape == (2, embedder.dim)

    def test_embed_normalized(self, embedder):
        vecs = embedder.embed(["hello world"], normalize=True)
        norm = np.linalg.norm(vecs[0])
        assert abs(norm - 1.0) < 1e-5

    def test_embed_empty(self, embedder):
        vecs = embedder.embed([])
        assert vecs.shape == (0, embedder.dim)

    def test_embed_one(self, embedder):
        vec = embedder.embed_one("hello")
        assert vec.shape == (embedder.dim,)


# ---------------------------------------------------------------------------
# Retriever tests
# ---------------------------------------------------------------------------


class TestRetriever:
    @pytest.fixture(scope="class")
    def retriever(self):
        return Retriever()

    @pytest.fixture(scope="class")
    def loaded_retriever(self, retriever):
        retriever.add_text(
            "The Eiffel Tower is in Paris, France. "
            "It was built in 1889 by Gustave Eiffel. "
            "It stands 330 metres tall. "
            "It is one of the most visited monuments in the world."
        )
        return retriever

    def test_ingest_returns_chunk_count(self, retriever):
        n = retriever.add_text("Short text. Another sentence here.")
        assert n >= 1

    def test_query_returns_results(self, loaded_retriever):
        results = loaded_retriever.query("Who built the Eiffel Tower?", k=3)
        assert len(results) >= 1
        # The most relevant chunk should contain "Eiffel"
        top_text = results[0].document.text
        assert "Eiffel" in top_text or "Paris" in top_text

    def test_query_scores_in_range(self, loaded_retriever):
        results = loaded_retriever.query("height of Eiffel Tower", k=3)
        for r in results:
            assert 0.0 <= r.score <= 1.01  # small float tolerance

    def test_chunking(self, retriever):
        long_text = ("This is a sentence. " * 60).strip()
        chunks = retriever._chunk(long_text)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= retriever.chunk_size + 100  # some tolerance
