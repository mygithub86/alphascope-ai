"""Pydantic schemas for API request/response models."""

from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from ..models import AssetClass


class SearchRequest(BaseModel):
    """Search API request schema."""

    query: str = Field(..., min_length=1, max_length=1000, description="Search query")
    ticker: str | None = Field(None, description="Filter by ticker symbol")
    asset_class: AssetClass | None = Field(None, description="Filter by asset class")
    date_from: date | None = Field(None, description="Filter by publication date (start)")
    date_to: date | None = Field(None, description="Filter by publication date (end)")
    top_k: int = Field(10, ge=1, le=50, description="Number of results to return")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is Apple's revenue growth outlook?",
                "ticker": "AAPL",
                "asset_class": "Equity",
                "top_k": 10,
            }
        }


class CitationResponse(BaseModel):
    """Citation information in API response."""

    source_filename: str
    page_number: int | None
    confidence: float


class SearchResponse(BaseModel):
    """Search API response schema."""

    query: str
    answer: str
    citations: list[CitationResponse]
    faithfulness_score: float = Field(..., ge=0, le=1)
    is_grounded: bool
    total_sources: int
    processing_time_ms: float

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is Apple's revenue growth outlook?",
                "answer": "According to the research, Apple's revenue is expected to grow 8-10% in 2024... [Source: AAPL_Q4_2023.pdf, Page 5]",
                "citations": [
                    {"source_filename": "AAPL_Q4_2023.pdf", "page_number": 5, "confidence": 0.95}
                ],
                "faithfulness_score": 0.92,
                "is_grounded": True,
                "total_sources": 3,
                "processing_time_ms": 1234.5,
            }
        }


class DocumentInfo(BaseModel):
    """Document information schema."""

    filename: str
    title: str | None
    ticker: str | None
    tickers: list[str]
    asset_class: str
    publication_date: date | None
    analyst: str | None
    total_pages: int
    chunk_count: int


class DocumentListResponse(BaseModel):
    """List documents API response."""

    total: int
    documents: list[DocumentInfo]


class IngestRequest(BaseModel):
    """Document ingestion request schema."""

    filename: str
    metadata_override: dict[str, Any] | None = Field(
        None, description="Override auto-extracted metadata"
    )


class IngestResponse(BaseModel):
    """Document ingestion response schema."""

    filename: str
    status: str
    chunks_created: int
    metadata: dict[str, Any]
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    vector_store_connected: bool
    total_documents: int


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str
    detail: str | None = None
    code: str | None = None
