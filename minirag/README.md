# MiniRAG 🔍

> A minimal, production-quality **Retrieval-Augmented Generation** engine built with Python, FAISS, and Claude.

[![CI](https://github.com/yourusername/minirag/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/minirag/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## What is RAG?

Large Language Models have a knowledge cutoff and cannot reason over private documents. **RAG** solves this by:

1. **Ingesting** documents into a vector index
2. **Retrieving** the most semantically relevant chunks at query time
3. **Grounding** the LLM response in those chunks — not hallucination

MiniRAG is a clean, well-tested implementation of this pattern you can deploy in minutes.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    RAGPipeline                       │
│                                                      │
│  ┌──────────────────┐    ┌─────────────────────────┐ │
│  │    Retriever     │    │       Generator          │ │
│  │                  │    │                          │ │
│  │  ┌────────────┐  │    │  ┌───────────────────┐  │ │
│  │  │  Embedder  │  │    │  │  Anthropic Claude  │  │ │
│  │  │(MiniLM-L6) │  │    │  │  (grounded gen.)  │  │ │
│  │  └─────┬──────┘  │    │  └───────────────────┘  │ │
│  │        │         │    │                          │ │
│  │  ┌─────▼──────┐  │    └─────────────────────────┘ │
│  │  │VectorStore │  │                                │
│  │  │  (FAISS)   │  │                                │
│  │  └────────────┘  │                                │
│  └──────────────────┘                                │
└─────────────────────────────────────────────────────┘

Ingest flow:  text → chunk → embed → FAISS index
Query flow:   question → embed → FAISS search → LLM → answer
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/yourusername/minirag.git
cd minirag
pip install -e ".[dev]"
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 3. Use it

```python
from minirag import RAGPipeline

pipeline = RAGPipeline()

# Ingest any text
pipeline.ingest_text("""
    The Eiffel Tower is a wrought-iron lattice tower in Paris, France.
    It was designed by Gustave Eiffel and built between 1887 and 1889.
    Standing at 330 metres, it was the world's tallest structure for 41 years.
""")

# Ask questions
response = pipeline.query("When was the Eiffel Tower built?")
print(response.answer)
# → "The Eiffel Tower was built between 1887 and 1889."

print(response.sources[0].score)
# → 0.87
```

### 4. Or ingest a file

```python
pipeline.ingest("path/to/document.txt")
```

---

## REST API

Start the server:

```bash
uvicorn api.main:app --reload
```

Interactive docs at **http://localhost:8000/docs**

### Ingest text

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "Your document content here", "source": "my-doc"}'
```

### Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?", "k": 3}'
```

Response:

```json
{
  "question": "What is the main topic?",
  "answer": "Based on the context...",
  "sources": [
    { "text": "...", "score": 0.89, "metadata": { "source": "my-doc" } }
  ]
}
```

---

## Run with Docker

```bash
docker build -t minirag .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY minirag
```

---

## Run Tests

```bash
pytest tests/ -v
```

Test coverage includes:
- VectorStore: add, search, save/load, edge cases
- Embedder: shape, normalization, batch handling
- Retriever: ingestion, chunking, semantic relevance

---

## Project Structure

```
minirag/
├── minirag/
│   ├── __init__.py       # Public API
│   ├── embedder.py       # sentence-transformers wrapper
│   ├── vectorstore.py    # FAISS index + persistence
│   ├── retriever.py      # Chunking + embedding + search
│   ├── generator.py      # Claude LLM integration
│   └── pipeline.py       # RAGPipeline orchestrator
├── api/
│   └── main.py           # FastAPI REST endpoints
├── tests/
│   └── test_minirag.py   # pytest unit tests
├── .github/workflows/
│   └── ci.yml            # GitHub Actions CI
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **FAISS IndexFlatIP** | Exact cosine search — no approximation error for demos/small corpora |
| **all-MiniLM-L6-v2** | 384-dim, 80MB, runs on CPU, good quality/speed tradeoff |
| **Sentence-aware chunking** | Avoids cutting sentences mid-thought, improving retrieval quality |
| **L2-normalized embeddings** | Enables inner product == cosine similarity, faster than L2 distance |
| **Dataclasses** | Clean, typed data structures without ORM overhead |

---

## Extending MiniRAG

| Feature | How |
|---------|-----|
| Swap embedding model | `Embedder(model_name="BAAI/bge-large-en-v1.5")` |
| Use a different LLM | Subclass `Generator`, replace `generate()` |
| Approximate search | Replace `IndexFlatIP` with `IndexIVFFlat` in `vectorstore.py` |
| PDF ingestion | Add `ingest_pdf()` using `pdfplumber` |
| Streaming responses | Use `client.messages.stream()` in `generator.py` |

---

## License

MIT © 2024 — see [LICENSE](LICENSE)
