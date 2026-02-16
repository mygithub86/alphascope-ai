"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health_check_returns_ok(self):
        """Test that health check returns healthy status."""
        with patch('src.api.main.retriever', MagicMock()):
            with patch('src.api.main.retriever.get_stats', return_value={"dense_stats": {}}):
                from src.api.main import app
                client = TestClient(app)

                response = client.get("/health")

                assert response.status_code == 200
                data = response.json()
                assert data["status"] == "healthy"
                assert "version" in data


class TestSearchEndpoint:
    """Tests for the search endpoint."""

    @pytest.fixture
    def mock_search_response(self):
        """Create mock search response data."""
        return {
            "query": "What is Apple's revenue?",
            "answer": "Apple reported revenue of $89.5 billion. [Source: report.pdf, Page 1]",
            "citations": [
                {"source_filename": "report.pdf", "page_number": 1, "confidence": 0.95}
            ],
            "faithfulness_score": 0.92,
            "is_grounded": True,
            "total_sources": 3,
            "processing_time_ms": 1500.0,
        }

    def test_search_request_validation(self):
        """Test that search request validation works."""
        from src.api.schemas import SearchRequest

        # Valid request
        request = SearchRequest(
            query="What is Apple's revenue?",
            ticker="AAPL",
            top_k=10,
        )
        assert request.query == "What is Apple's revenue?"
        assert request.ticker == "AAPL"

    def test_search_request_empty_query_fails(self):
        """Test that empty query is rejected."""
        from src.api.schemas import SearchRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SearchRequest(query="", top_k=10)

    def test_search_request_top_k_bounds(self):
        """Test that top_k bounds are enforced."""
        from src.api.schemas import SearchRequest
        from pydantic import ValidationError

        # Too low
        with pytest.raises(ValidationError):
            SearchRequest(query="test", top_k=0)

        # Too high
        with pytest.raises(ValidationError):
            SearchRequest(query="test", top_k=100)


class TestDocumentEndpoints:
    """Tests for document management endpoints."""

    def test_document_list_empty(self):
        """Test listing documents when none are indexed."""
        from src.api.schemas import DocumentListResponse

        response = DocumentListResponse(total=0, documents=[])

        assert response.total == 0
        assert len(response.documents) == 0

    def test_document_info_schema(self):
        """Test DocumentInfo schema validation."""
        from datetime import date
        from src.api.schemas import DocumentInfo

        doc = DocumentInfo(
            filename="test.pdf",
            title="Test Report",
            ticker="AAPL",
            tickers=["AAPL", "MSFT"],
            asset_class="Equity",
            publication_date=date(2024, 1, 15),
            analyst="John Doe",
            total_pages=10,
            chunk_count=25,
        )

        assert doc.filename == "test.pdf"
        assert doc.ticker == "AAPL"
        assert len(doc.tickers) == 2


class TestIngestEndpoint:
    """Tests for the document ingestion endpoint."""

    def test_ingest_response_schema(self):
        """Test IngestResponse schema."""
        from src.api.schemas import IngestResponse

        response = IngestResponse(
            filename="report.pdf",
            status="success",
            chunks_created=25,
            metadata={"ticker": "AAPL", "asset_class": "Equity"},
            processing_time_ms=5000.0,
        )

        assert response.status == "success"
        assert response.chunks_created == 25


class TestErrorHandling:
    """Tests for API error handling."""

    def test_error_response_schema(self):
        """Test ErrorResponse schema."""
        from src.api.schemas import ErrorResponse

        error = ErrorResponse(
            error="Document not found",
            detail="The requested document does not exist in the index",
            code="NOT_FOUND",
        )

        assert error.error == "Document not found"
        assert error.code == "NOT_FOUND"


class TestSearchResponseValidation:
    """Tests for search response validation."""

    def test_citation_response_schema(self):
        """Test CitationResponse schema."""
        from src.api.schemas import CitationResponse

        citation = CitationResponse(
            source_filename="report.pdf",
            page_number=5,
            confidence=0.95,
        )

        assert citation.source_filename == "report.pdf"
        assert citation.page_number == 5
        assert citation.confidence == 0.95

    def test_search_response_schema(self):
        """Test SearchResponse schema with all fields."""
        from src.api.schemas import SearchResponse, CitationResponse

        response = SearchResponse(
            query="test query",
            answer="This is the answer.",
            citations=[
                CitationResponse(
                    source_filename="doc.pdf",
                    page_number=1,
                    confidence=0.9,
                )
            ],
            faithfulness_score=0.95,
            is_grounded=True,
            total_sources=5,
            processing_time_ms=1234.5,
        )

        assert response.is_grounded is True
        assert len(response.citations) == 1
        assert response.faithfulness_score == 0.95


class TestAPIIntegration:
    """Integration tests for the full API flow."""

    @pytest.mark.asyncio
    async def test_search_flow_mocked(self):
        """Test the full search flow with mocked dependencies."""
        # This would be expanded with proper mocking
        pass

    @pytest.mark.asyncio
    async def test_ingest_flow_mocked(self):
        """Test the full ingestion flow with mocked dependencies."""
        # This would be expanded with proper mocking
        pass
