"""Pytest configuration and fixtures."""

import pytest
from datetime import date

from src.models import AssetClass, Chunk, DocumentMetadata, SearchQuery


@pytest.fixture
def sample_metadata() -> DocumentMetadata:
    """Create sample document metadata."""
    return DocumentMetadata(
        filename="test_report.pdf",
        ticker="AAPL",
        tickers=["AAPL", "MSFT"],
        asset_class=AssetClass.EQUITY,
        publication_date=date(2024, 1, 15),
        analyst="John Smith",
        title="Apple Q4 2023 Analysis",
        total_pages=10,
        source_type="pdf",
    )


@pytest.fixture
def sample_chunks(sample_metadata) -> list[Chunk]:
    """Create sample chunks for testing."""
    return [
        Chunk(
            id="chunk_1",
            content="Apple reported revenue of $89.5 billion in Q4 2023, representing a 2% year-over-year increase. iPhone revenue was $43.8 billion.",
            metadata=sample_metadata,
            page_number=1,
            chunk_index=0,
            token_count=50,
            is_table=False,
            section_header="Revenue Overview",
        ),
        Chunk(
            id="chunk_2",
            content="Services revenue reached $22.3 billion, up 16% YoY. The company expects continued growth in this segment driven by App Store and Apple TV+.",
            metadata=sample_metadata,
            page_number=2,
            chunk_index=1,
            token_count=45,
            is_table=False,
            section_header="Services Segment",
        ),
        Chunk(
            id="chunk_3",
            content="| Segment | Q4 2023 | Q4 2022 | YoY Change |\n| iPhone | $43.8B | $42.6B | +2.8% |\n| Services | $22.3B | $19.2B | +16.1% |",
            metadata=sample_metadata,
            page_number=3,
            chunk_index=2,
            token_count=60,
            is_table=True,
            section_header=None,
        ),
    ]


@pytest.fixture
def sample_query() -> SearchQuery:
    """Create sample search query."""
    return SearchQuery(
        query="What was Apple's revenue in Q4 2023?",
        ticker="AAPL",
        asset_class=AssetClass.EQUITY,
        top_k=5,
    )


@pytest.fixture
def sample_pdf_content() -> dict:
    """Sample processed PDF content."""
    return {
        "filename": "test_report.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": "Apple Inc. Q4 2023 Earnings Report\n\nApple reported quarterly revenue of $89.5 billion.",
                "tables": [],
                "headers": ["Apple Inc. Q4 2023 Earnings Report"],
            },
            {
                "page_number": 2,
                "text": "iPhone revenue was $43.8 billion, representing the largest segment.",
                "tables": [],
                "headers": [],
            },
        ],
        "tables": [],
        "total_pages": 2,
        "full_text": "Apple Inc. Q4 2023 Earnings Report\n\nApple reported quarterly revenue of $89.5 billion.\n\niPhone revenue was $43.8 billion.",
    }


@pytest.fixture
def mock_embedding():
    """Create a mock embedding vector."""
    import numpy as np
    return list(np.random.rand(3072).astype(float))


@pytest.fixture
def grounded_response() -> str:
    """Sample grounded response."""
    return "Apple reported revenue of $89.5 billion in Q4 2023, with iPhone contributing $43.8 billion."


@pytest.fixture
def ungrounded_response() -> str:
    """Sample ungrounded response with hallucinations."""
    return "Apple reported revenue of $100 billion in Q4 2023, exceeding analyst expectations by 20%."
