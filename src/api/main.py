"""FastAPI application for AlphaScope AI."""

import tempfile
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..citations import CitationLinker
from ..ingestion import LayoutAwareChunker, MetadataExtractor, PDFProcessor, MarkdownProcessor
from ..models import GeneratedResponse, SearchQuery
from ..search import EmbeddingService, HybridRetriever
from ..trust import GroundingAgent, FaithfulnessScorer
from ..utils.config import get_settings
from .schemas import (
    CitationResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)


# Global instances
settings = get_settings()
retriever: HybridRetriever | None = None
embedding_service: EmbeddingService | None = None
grounding_agent: GroundingAgent | None = None
citation_linker: CitationLinker | None = None
llm: ChatOpenAI | None = None

# Document tracking
indexed_documents: dict[str, DocumentInfo] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global retriever, embedding_service, grounding_agent, citation_linker, llm

    # Clear settings cache to ensure fresh load
    from src.utils.config import get_settings as _get_settings
    _get_settings.cache_clear()

    # Reload settings
    global settings
    settings = _get_settings()

    print("Starting AlphaScope AI...")
    print(f"OpenAI API Key: {settings.openai_api_key[:20]}...{settings.openai_api_key[-4:]}")
    print(f"Pinecone API Key: {settings.pinecone_api_key[:20]}...{settings.pinecone_api_key[-4:]}")

    # Initialize services
    try:
        embedding_service = EmbeddingService()
        print("[OK] Embedding service initialized")
    except Exception as e:
        print(f"[ERROR] Embedding service failed: {e}")
        raise

    try:
        retriever = HybridRetriever()
        print("[OK] Hybrid retriever initialized")
    except Exception as e:
        print(f"[ERROR] Hybrid retriever failed: {e}")
        raise

    try:
        grounding_agent = GroundingAgent()
        print("[OK] Grounding agent initialized")
    except Exception as e:
        print(f"[ERROR] Grounding agent failed: {e}")
        raise

    citation_linker = CitationLinker()
    print("[OK] Citation linker initialized")

    llm = ChatOpenAI(
        model=settings.llm.generation_model,
        temperature=settings.llm.temperature,
        api_key=settings.openai_api_key,
    )
    print("[OK] LLM initialized")
    print("AlphaScope AI ready!")

    yield

    # Cleanup (if needed)
    print("Shutting down AlphaScope AI...")


app = FastAPI(
    title="AlphaScope AI",
    description="Production-ready AI Search Tool for institutional financial research",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        stats = retriever.get_stats() if retriever else {}
        vector_connected = "dense_stats" in stats
    except Exception:
        vector_connected = False

    return HealthResponse(
        status="healthy",
        version="0.1.0",
        vector_store_connected=vector_connected,
        total_documents=len(indexed_documents),
    )


@app.post("/api/v1/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search the financial research database.

    Returns an answer with citations, grounded in the source documents.
    """
    start_time = time.time()

    if not retriever:
        raise HTTPException(status_code=503, detail="Search service not initialized")

    # Build search query
    query = SearchQuery(
        query=request.query,
        ticker=request.ticker,
        asset_class=request.asset_class,
        date_from=request.date_from,
        date_to=request.date_to,
        top_k=request.top_k,
    )

    # Retrieve relevant chunks
    search_results = retriever.search(query)

    if not search_results:
        return SearchResponse(
            query=request.query,
            answer="No relevant documents found for your query.",
            citations=[],
            faithfulness_score=1.0,
            is_grounded=True,
            total_sources=0,
            processing_time_ms=(time.time() - start_time) * 1000,
        )

    # Get source chunks
    chunks = [result.chunk for result in search_results]

    # Generate draft response
    context_text = "\n\n---\n\n".join([
        f"[Source: {chunk.metadata.filename}, Page {chunk.page_number}]\n{chunk.content}"
        for chunk in chunks
    ])

    generation_prompt = f"""You are a financial research assistant for institutional investors.
Answer the question based ONLY on the provided context.
Be precise and cite specific data points.
If the information is not in the context, say so clearly.

CONTEXT:
{context_text}

QUESTION: {request.query}

Provide a clear, professional response:"""

    draft_response = await llm.ainvoke([
        SystemMessage(content="You are a financial research analyst providing accurate, grounded responses."),
        HumanMessage(content=generation_prompt),
    ])

    draft_text = draft_response.content

    # Validate grounding
    validated_response = await grounding_agent.validate(
        query=request.query,
        context_chunks=chunks,
        draft_response=draft_text,
    )

    # Add citations
    cited_response = await citation_linker.add_citations_async(validated_response)

    # Format response
    processing_time = (time.time() - start_time) * 1000

    return SearchResponse(
        query=request.query,
        answer=cited_response.answer,
        citations=[
            CitationResponse(
                source_filename=c.source_filename,
                page_number=c.page_number,
                confidence=c.confidence,
            )
            for c in cited_response.citations
        ],
        faithfulness_score=cited_response.faithfulness_score,
        is_grounded=cited_response.is_grounded,
        total_sources=len(chunks),
        processing_time_ms=processing_time,
    )


@app.get("/api/v1/documents", response_model=DocumentListResponse)
async def list_documents():
    """List all indexed documents."""
    return DocumentListResponse(
        total=len(indexed_documents),
        documents=list(indexed_documents.values()),
    )


@app.post("/api/v1/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    metadata_override: str | None = None,
):
    """
    Ingest a new document (PDF or Markdown).

    Processes the document, extracts metadata, chunks content,
    and indexes for search.
    """
    start_time = time.time()
    temp_path = None

    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename required")

    # Determine file type
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".pdf", ".md", ".markdown"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Use PDF or Markdown.",
        )

    try:
        # Save uploaded file temporarily (Windows compatible)
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            temp_path = Path(tmp.name)

        # Process document
        if suffix == ".pdf":
            processor = PDFProcessor()
        else:
            processor = MarkdownProcessor()

        processed = processor.process(temp_path)
        hints = processor.extract_metadata_hints(processed)

        # Extract metadata
        extractor = MetadataExtractor(use_llm=False)  # Disable LLM for faster processing
        metadata = extractor.extract(processed, file.filename, hints)

        # Chunk document
        chunker = LayoutAwareChunker()
        chunks = chunker.chunk_document(processed, metadata)

        if not chunks:
            raise HTTPException(status_code=400, detail="No content could be extracted from document")

        # Generate embeddings
        chunks = embedding_service.embed_chunks(chunks)

        # Index chunks
        index_result = retriever.index_chunks(chunks)

        # Track document
        doc_info = DocumentInfo(
            filename=file.filename,
            title=metadata.title,
            ticker=metadata.ticker,
            tickers=metadata.tickers,
            asset_class=metadata.asset_class.value,
            publication_date=metadata.publication_date,
            analyst=metadata.analyst,
            total_pages=metadata.total_pages,
            chunk_count=len(chunks),
        )
        indexed_documents[file.filename] = doc_info

        processing_time = (time.time() - start_time) * 1000

        return IngestResponse(
            filename=file.filename,
            status="success",
            chunks_created=len(chunks),
            metadata={
                "ticker": metadata.ticker,
                "tickers": metadata.tickers,
                "asset_class": metadata.asset_class.value,
                "publication_date": str(metadata.publication_date) if metadata.publication_date else None,
                "analyst": metadata.analyst,
                "total_pages": metadata.total_pages,
            },
            processing_time_ms=processing_time,
        )

    except HTTPException:
        raise
    except Exception as e:
        error_detail = f"Processing failed: {str(e)}\n{traceback.format_exc()}"
        print(error_detail)  # Log to console
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    finally:
        # Cleanup temp file
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass  # Ignore cleanup errors


@app.delete("/api/v1/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document from the index."""
    if filename not in indexed_documents:
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        # Delete from vector store
        retriever.dense_searcher.delete_by_filename(filename)

        # Remove from tracking
        del indexed_documents[filename]

        return {"status": "deleted", "filename": filename}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Deletion failed: {str(e)}")


@app.get("/api/v1/stats")
async def get_stats():
    """Get system statistics."""
    if not retriever:
        raise HTTPException(status_code=503, detail="Service not initialized")

    return {
        "documents": len(indexed_documents),
        "retriever_stats": retriever.get_stats(),
        "config": {
            "embedding_model": settings.embeddings.model,
            "generation_model": settings.llm.generation_model,
            "faithfulness_threshold": settings.trust.faithfulness_threshold,
        },
    }
