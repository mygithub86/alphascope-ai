"""Data models for the AI Search Tool."""

from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AssetClass(str, Enum):
    """Supported asset classes for financial research."""

    EQUITY = "Equity"
    FIXED_INCOME = "Fixed Income"
    COMMODITIES = "Commodities"
    FX = "FX"
    DERIVATIVES = "Derivatives"
    REAL_ESTATE = "Real Estate"
    ALTERNATIVES = "Alternatives"
    UNKNOWN = "Unknown"


class DocumentMetadata(BaseModel):
    """Metadata extracted from financial research documents."""

    filename: str
    ticker: str | None = None
    tickers: list[str] = Field(default_factory=list)
    asset_class: AssetClass = AssetClass.UNKNOWN
    publication_date: date | None = None
    analyst: str | None = None
    title: str | None = None
    total_pages: int = 0
    source_type: str = "pdf"  # pdf, markdown


class Chunk(BaseModel):
    """A processed chunk of text from a document."""

    id: str
    content: str
    metadata: DocumentMetadata
    page_number: int | None = None
    chunk_index: int
    token_count: int
    is_table: bool = False
    section_header: str | None = None
    embedding: list[float] | None = None
    sparse_values: dict[str, Any] | None = None


class SearchResult(BaseModel):
    """A single search result with relevance scoring."""

    chunk: Chunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    combined_score: float = 0.0
    rank: int = 0


class Citation(BaseModel):
    """A citation linking a claim to its source."""

    text: str
    source_filename: str
    page_number: int | None = None
    chunk_id: str
    confidence: float = 1.0


class GeneratedResponse(BaseModel):
    """A generated response with citations and grounding info."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    faithfulness_score: float = 0.0
    is_grounded: bool = True
    source_chunks: list[Chunk] = Field(default_factory=list)
    query: str = ""


class SearchQuery(BaseModel):
    """A search query with optional filters."""

    query: str
    ticker: str | None = None
    asset_class: AssetClass | None = None
    date_from: date | None = None
    date_to: date | None = None
    top_k: int = Field(default=10, ge=1, le=100)


class IngestRequest(BaseModel):
    """Request to ingest a new document."""

    filename: str
    content_type: str  # application/pdf, text/markdown
    metadata_override: dict[str, Any] | None = None


class SearchResponse(BaseModel):
    """API response for a search query."""

    query: str
    answer: str
    citations: list[Citation]
    faithfulness_score: float
    is_grounded: bool
    total_sources: int
    processing_time_ms: float
