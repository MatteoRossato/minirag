"""
MiniRAG — A minimal, production-quality Retrieval-Augmented Generation engine.
"""

from minirag.pipeline import RAGPipeline, RAGResponse
from minirag.retriever import Retriever
from minirag.vectorstore import Document, VectorStore

__version__ = "0.1.0"
__all__ = ["RAGPipeline", "RAGResponse", "Retriever", "VectorStore", "Document"]
