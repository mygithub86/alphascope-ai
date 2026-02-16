# AlphaScope AI

## Project Overview
Production-ready AI Search Tool for institutional investors to query a decade of financial research with 100% grounding, precise citations, and metadata filtering.

---

## Architecture Decisions

### 1. Data Ingestion Pipeline
- **PDF Processing**: `pypdf2` + `pdfplumber` for layout-aware extraction (preserves tables)
- **Markdown Processing**: Native Python markdown parsing
- **Chunking Strategy**: Layout-aware chunking with 512-token chunks, 50-token overlap
  - Financial tables kept intact as single chunks
  - Section headers preserved for context
- **Metadata Extraction**: Regex + LLM-based extraction for:
  - Ticker symbols (e.g., AAPL, MSFT)
  - Asset Class (Equity, Fixed Income, Commodities, etc.)
  - Publication Date
  - Analyst Name

### 2. Hybrid Search Architecture
```
┌─────────────────────────────────────────────────────────┐
│                    Query Input                          │
└─────────────────────┬───────────────────────────────────┘
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
┌───────────────┐           ┌───────────────┐
│ Dense Search  │           │ Sparse Search │
│ (Semantic)    │           │ (BM25)        │
│               │           │               │
│ text-embed-   │           │ Exact ticker  │
│ ding-3-large  │           │ matching      │
└───────┬───────┘           └───────┬───────┘
        │                           │
        └─────────────┬─────────────┘
                      ▼
            ┌─────────────────┐
            │ Reciprocal Rank │
            │ Fusion (RRF)    │
            └────────┬────────┘
                     ▼
            ┌─────────────────┐
            │ Metadata Filter │
            │ (Date, Ticker,  │
            │  Asset Class)   │
            └────────┬────────┘
                     ▼
              Retrieved Chunks
```

- **Vector Store**: Pinecone (serverless) - chosen for production scalability
- **Sparse Index**: BM25 via `rank_bm25` library stored in Pinecone sparse vectors
- **Fusion**: Reciprocal Rank Fusion (RRF) with k=60

### 3. Trust Layer (LLM-as-a-Judge)
- **Framework**: LangGraph for agentic orchestration
- **Validation Steps**:
  1. Grounding Check: Is every claim supported by retrieved context?
  2. Faithfulness Score: 0-100% alignment with source
  3. Hallucination Detection: Flag unsupported statements
- **Fallback**: Return "Information not found in the research database" if confidence < 80%

### 4. Citation Engine
- **Format**: `[Source: {filename}, Page {page_num}]`
- **Implementation**: Post-processing step that maps generated claims to source chunks
- **Granularity**: Sentence-level citation linking

### 5. API Design (FastAPI)
```
POST /api/v1/search
  - query: str
  - filters: {ticker?, asset_class?, date_range?}
  - top_k: int (default: 10)

GET /api/v1/documents
  - List all indexed documents with metadata

POST /api/v1/ingest
  - Upload and process new documents
```

### 6. Frontend (Streamlit)
- Clean, institutional-grade UI
- Query input with filter sidebar
- Results with inline citations
- Source document preview panel

---

## Tech Stack

| Component | Technology | Rationale |
|-----------|------------|-----------|
| Backend | Python 3.11+ | Modern async support |
| API Framework | FastAPI | High performance, OpenAPI docs |
| Orchestration | LangGraph | Stateful agentic workflows |
| Vector Store | Pinecone | Managed, serverless, hybrid search |
| Embeddings | text-embedding-3-large | Best-in-class retrieval quality |
| LLM | GPT-4o / Claude | Generation + Judge |
| PDF Processing | pdfplumber | Table extraction |
| Frontend | Streamlit | Rapid prototyping |
| Testing | pytest | Standard Python testing |

---

## Project Structure
```
alphascope-ai/
├── CLAUDE.md                 # This file - architecture & progress
├── src/
│   ├── ingestion/           # Document processing pipeline
│   │   ├── __init__.py
│   │   ├── pdf_processor.py
│   │   ├── markdown_processor.py
│   │   ├── chunker.py
│   │   └── metadata_extractor.py
│   ├── search/              # Hybrid retrieval service
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   ├── dense_search.py
│   │   ├── sparse_search.py
│   │   └── hybrid_retriever.py
│   ├── trust/               # LLM-as-a-Judge validation
│   │   ├── __init__.py
│   │   ├── grounding_agent.py
│   │   └── faithfulness_scorer.py
│   ├── citations/           # Citation engine
│   │   ├── __init__.py
│   │   └── citation_linker.py
│   ├── api/                 # FastAPI backend
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── routes/
│   │   └── schemas.py
│   └── utils/               # Shared utilities
│       ├── __init__.py
│       └── config.py
├── frontend/
│   └── app.py               # Streamlit dashboard
├── tests/
│   ├── test_retrieval.py    # Recall@K tests
│   ├── test_faithfulness.py # Generation grounding tests
│   └── test_api.py          # API integration tests
├── data/
│   ├── raw/                 # Original PDFs/Markdown
│   └── processed/           # Chunked & embedded data
├── config/
│   └── settings.yaml        # Configuration
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Progress Tracker

### Phase 1: Foundation ✅
- [x] Project structure initialized
- [x] CLAUDE.md created
- [x] requirements.txt with dependencies
- [x] Configuration management (settings.yaml)
- [x] Base utility modules (config.py, models.py)
- [x] .env.example and .gitignore

### Phase 2: Data Ingestion ✅
- [x] PDF processor with table extraction (pdf_processor.py)
- [x] Markdown processor (markdown_processor.py)
- [x] Layout-aware chunker (chunker.py)
- [x] Metadata extractor (metadata_extractor.py)
- [x] Unit tests for ingestion (conftest.py fixtures)

### Phase 3: Hybrid Search ✅
- [x] Embedding service (embeddings.py - text-embedding-3-large)
- [x] Pinecone vector store setup (dense_search.py)
- [x] Dense search implementation
- [x] BM25 sparse search (sparse_search.py)
- [x] Reciprocal Rank Fusion (hybrid_retriever.py)
- [x] Metadata filtering
- [x] Recall@K evaluation tests (test_retrieval.py)

### Phase 4: Trust Layer ✅
- [x] LangGraph agent setup (grounding_agent.py)
- [x] Grounding check node
- [x] Faithfulness scoring (faithfulness_scorer.py)
- [x] Hallucination detection
- [x] "Information not found" fallback logic
- [x] Faithfulness tests (test_faithfulness.py)

### Phase 5: Citation Engine ✅
- [x] Chunk-to-source mapping
- [x] Sentence-level citation linking (citation_linker.py)
- [x] Citation formatting (inline + footer)

### Phase 6: API ✅
- [x] FastAPI application setup (main.py)
- [x] Search endpoint (POST /api/v1/search)
- [x] Document listing endpoint (GET /api/v1/documents)
- [x] Ingestion endpoint (POST /api/v1/ingest)
- [x] API schemas (schemas.py)
- [x] API integration tests (test_api.py)

### Phase 7: Frontend ✅
- [x] Streamlit dashboard layout (frontend/app.py)
- [x] Query interface with filters
- [x] Results display with citations
- [x] Document upload interface
- [x] Metrics display (faithfulness, grounding status)

### Phase 8: Production Readiness 🔄
- [ ] Docker containerization
- [x] Environment configuration (.env.example)
- [ ] Logging and monitoring (structlog configured)
- [ ] Full documentation (README.md)

---

## Key Design Principles

1. **100% Grounding**: No hallucinated information - every claim traced to source
2. **Institutional Grade**: Clean, professional UI suitable for financial professionals
3. **Precise Citations**: Page-level references for audit trails
4. **Hybrid Retrieval**: Dense + Sparse search for best of both worlds
5. **Defensive Generation**: LLM-as-a-Judge prevents unfaithful responses

---

## Environment Variables Required
```
OPENAI_API_KEY=           # For embeddings and LLM
PINECONE_API_KEY=         # Vector store
ANTHROPIC_API_KEY=        # Optional: Claude for judge
```

---

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run API server
uvicorn src.api.main:app --reload

# Run Streamlit frontend
streamlit run frontend/app.py

# Run tests
pytest tests/ -v --cov=src

# Run specific test suite
pytest tests/test_retrieval.py -v  # Recall@K tests
pytest tests/test_faithfulness.py -v  # Grounding tests
```
