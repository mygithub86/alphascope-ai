# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AlphaScope AI is a production-ready AI search tool for institutional investors. Users query financial research documents and get grounded, cited responses. The core guarantee: **every claim must be traceable to source documents** - if grounding confidence falls below 80%, the system returns "Information not found" rather than risk hallucination.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt
pip install -e ".[dev]"  # includes pytest, black, ruff, mypy

# Run API server (port 8000)
uvicorn src.api.main:app --reload

# Run Streamlit frontend (port 8501, requires API running)
streamlit run frontend/app.py

# Run all tests with coverage
pytest tests/ -v --cov=src

# Run a single test file
pytest tests/test_retrieval.py -v
pytest tests/test_faithfulness.py -v
pytest tests/test_api.py -v

# Run a single test
pytest tests/test_retrieval.py::TestSparseSearch::test_tokenizer -v

# Lint and format
ruff check src/ tests/
black src/ tests/ --check
mypy src/ --strict --ignore-missing-imports
```

## Architecture

The system processes a search query through a 4-stage pipeline:

**1. Ingestion** (`src/ingestion/`) - Documents (PDF/Markdown) are processed, chunked (512 tokens, 50 overlap via tiktoken cl100k_base), and metadata-extracted (tickers, asset class, dates, analysts). Financial tables are preserved as single chunks.

**2. Hybrid Retrieval** (`src/search/`) - Queries run through both dense search (Pinecone with OpenAI text-embedding-3-large, 3072 dims) and sparse search (in-memory BM25 with ticker-preserving tokenizer). Results are fused via Reciprocal Rank Fusion (k=60, dense weight 0.7, sparse weight 0.3), then metadata-filtered.

**3. Trust Validation** (`src/trust/`) - A LangGraph state machine validates the LLM response: extract claims -> verify each against context -> calculate faithfulness score. If score < 0.80, the response is replaced with a fallback message.

**4. Citation Linking** (`src/citations/`) - Sentences in the response are mapped to source chunks (fast mode uses word overlap; LLM mode uses gpt-4o-mini). Output format: `[Source: {filename}, Page {page}]`.

### Key Module Relationships

- `src/api/main.py` is the FastAPI app. Its lifespan handler initializes all services (EmbeddingService, HybridRetriever, GroundingAgent, ChatOpenAI). All endpoints are async.
- `src/search/hybrid_retriever.py` orchestrates DenseSearcher (Pinecone) and SparseSearcher (BM25). Dense search applies metadata filters via Pinecone's filter DSL; sparse search post-filters results.
- `src/trust/grounding_agent.py` uses LangGraph's StateGraph with nodes: `generate_draft` -> `extract_claims` -> `verify_claims` -> `calculate_score` -> `generate_final`. QuickGroundingChecker is a lightweight alternative using gpt-4o-mini.
- `src/models.py` contains all shared Pydantic models (Chunk, SearchResult, Citation, GeneratedResponse, SearchQuery, AssetClass enum).
- `src/utils/config.py` loads settings from `config/settings.yaml` with env var overrides. Access via `get_settings()` (cached with `@lru_cache`).

### API Endpoints

- `POST /api/v1/search` - Main search (query + optional filters -> grounded answer with citations)
- `GET /api/v1/documents` - List indexed documents
- `POST /api/v1/ingest` - Upload PDF/Markdown for processing and indexing
- `DELETE /api/v1/documents/{filename}` - Remove document from index
- `GET /api/v1/stats` - System statistics
- `GET /health` - Health check

### Frontend

`frontend/app.py` is a Streamlit dashboard that talks to the FastAPI backend via HTTP. It provides filter sidebar (ticker, asset class, date range), results with inline citations, faithfulness score display, and document upload.

## Configuration

All config lives in `config/settings.yaml`. Key tuning parameters:
- `search.dense_weight` / `search.sparse_weight` - balance semantic vs keyword matching
- `trust.faithfulness_threshold` - minimum grounding score (default 0.80)
- `llm.temperature` - generation temperature (default 0.1 for determinism)
- `chunking.chunk_size` / `chunking.chunk_overlap` - token-level chunking params

## Environment Variables

```
OPENAI_API_KEY=           # Required: embeddings + LLM generation/judging
PINECONE_API_KEY=         # Required: vector store
ANTHROPIC_API_KEY=        # Optional: Claude as alternative judge model
```

## Conventions

- Python 3.11+. Async-first for API endpoints and LLM calls.
- Internal imports use relative paths: `from ..models import Chunk`
- LLM calls use LangChain's ChatOpenAI with `ainvoke` (async).
- Retry logic via `tenacity` decorators (3 attempts, exponential backoff 2-10s) on embedding calls.
- Formatting: black (88 chars), ruff for linting, mypy strict mode.
- Tests use pytest with `asyncio_mode = "auto"`. Fixtures in `tests/conftest.py` provide sample chunks, metadata, queries, and mock embeddings.
