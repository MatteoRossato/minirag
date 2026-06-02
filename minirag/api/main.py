"""
MiniRAG REST API — powered by FastAPI.

Endpoints:
    POST /ingest        — Add text to the knowledge base
    POST /query         — Ask a question
    GET  /health        — Health check
    GET  /stats         — Index statistics
    DELETE /index       — Clear the knowledge base
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from minirag.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="MiniRAG API",
    description="Minimal Retrieval-Augmented Generation engine",
    version="0.1.0",
)

# Shared pipeline instance (singleton per process)
pipeline = RAGPipeline()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to index")
    source: str = Field("api", description="Label for this text's origin")
    metadata: Optional[dict] = Field(None, description="Arbitrary key-value metadata")


class IngestResponse(BaseModel):
    chunks_indexed: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to answer")
    k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve")


class SourceChunk(BaseModel):
    text: str
    score: float
    metadata: dict


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk]


class StatsResponse(BaseModel):
    total_chunks: int
    embedding_dim: int
    model_name: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["system"])
def health():
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse, tags=["system"])
def stats():
    """Return index statistics."""
    return StatsResponse(
        total_chunks=len(pipeline.retriever.store),
        embedding_dim=pipeline.retriever.embedder.dim,
        model_name=pipeline.retriever.embedder.model_name,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["knowledge base"])
def ingest(request: IngestRequest):
    """Add text to the knowledge base."""
    try:
        n = pipeline.ingest_text(
            request.text,
            source=request.source,
            metadata=request.metadata,
        )
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        chunks_indexed=n,
        total_chunks=len(pipeline.retriever.store),
    )


@app.post("/query", response_model=QueryResponse, tags=["retrieval"])
def query(request: QueryRequest):
    """Answer a question using the indexed knowledge base."""
    if len(pipeline.retriever.store) == 0:
        raise HTTPException(status_code=400, detail="Knowledge base is empty. Ingest some text first.")

    pipeline.retrieval_k = request.k

    try:
        response = pipeline.query(request.question)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))

    return QueryResponse(
        question=response.query,
        answer=response.answer,
        sources=[
            SourceChunk(
                text=r.document.text,
                score=round(r.score, 4),
                metadata=r.document.metadata,
            )
            for r in response.sources
        ],
    )


@app.delete("/index", tags=["knowledge base"])
def clear_index():
    """Clear all indexed documents."""
    pipeline.retriever.store.clear()
    return {"message": "Index cleared", "total_chunks": 0}
