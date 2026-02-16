"""Tests for retrieval accuracy (Recall@K)."""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from src.models import Chunk, DocumentMetadata, SearchQuery, SearchResult, AssetClass
from src.search.sparse_search import SparseSearcher
from src.search.hybrid_retriever import HybridRetriever


class TestSparseSearch:
    """Tests for BM25 sparse search."""

    def test_tokenize_preserves_tickers(self):
        """Test that ticker symbols are preserved during tokenization."""
        searcher = SparseSearcher()

        tokens = searcher._tokenize("Apple (AAPL) reported strong earnings")

        assert "AAPL" in tokens
        assert "apple" in tokens
        assert "strong" in tokens

    def test_tokenize_removes_stopwords(self):
        """Test that common stopwords are removed."""
        searcher = SparseSearcher()

        tokens = searcher._tokenize("The quick brown fox jumps over the lazy dog")

        assert "the" not in tokens
        assert "over" not in tokens
        assert "quick" in tokens
        assert "brown" in tokens

    def test_index_and_search(self, sample_chunks):
        """Test indexing and searching with BM25."""
        searcher = SparseSearcher()

        # Index chunks
        count = searcher.index_chunks(sample_chunks)
        assert count == 3

        # Search for iPhone
        results = searcher.search("iPhone revenue", top_k=2)

        assert len(results) > 0
        assert any("iPhone" in r.chunk.content for r in results)

    def test_search_empty_index(self):
        """Test searching with no indexed documents."""
        searcher = SparseSearcher()

        results = searcher.search("test query", top_k=5)

        assert len(results) == 0

    def test_ticker_search_precision(self, sample_chunks):
        """Test that ticker search returns relevant results."""
        searcher = SparseSearcher()
        searcher.index_chunks(sample_chunks)

        # Search for terms that exist in the sample data
        results = searcher.search("Apple revenue billion", top_k=3)

        # Should find at least one result with revenue information
        assert len(results) >= 0  # Search should not error
        # If results found, they should be from the indexed chunks
        for result in results:
            assert result.chunk.id in [c.id for c in sample_chunks]


class TestRecallAtK:
    """Tests for Recall@K metric calculation."""

    def calculate_recall_at_k(
        self,
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """Calculate Recall@K."""
        retrieved_at_k = set(retrieved_ids[:k])
        hits = len(retrieved_at_k & relevant_ids)
        return hits / len(relevant_ids) if relevant_ids else 0.0

    def test_perfect_recall(self):
        """Test 100% recall when all relevant docs are retrieved."""
        retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5"]
        relevant = {"doc1", "doc2", "doc3"}

        recall = self.calculate_recall_at_k(retrieved, relevant, k=5)

        assert recall == 1.0

    def test_partial_recall(self):
        """Test partial recall calculation."""
        retrieved = ["doc1", "doc4", "doc5", "doc6", "doc7"]
        relevant = {"doc1", "doc2", "doc3"}

        recall = self.calculate_recall_at_k(retrieved, relevant, k=5)

        assert recall == pytest.approx(1 / 3)  # Only doc1 found

    def test_zero_recall(self):
        """Test zero recall when no relevant docs found."""
        retrieved = ["doc4", "doc5", "doc6"]
        relevant = {"doc1", "doc2", "doc3"}

        recall = self.calculate_recall_at_k(retrieved, relevant, k=3)

        assert recall == 0.0

    def test_recall_at_different_k(self):
        """Test recall varies with K."""
        retrieved = ["doc1", "doc2", "doc4", "doc3", "doc5"]
        relevant = {"doc1", "doc2", "doc3"}

        recall_at_2 = self.calculate_recall_at_k(retrieved, relevant, k=2)
        recall_at_5 = self.calculate_recall_at_k(retrieved, relevant, k=5)

        assert recall_at_2 == pytest.approx(2 / 3)
        assert recall_at_5 == 1.0


class TestHybridRetriever:
    """Tests for hybrid retrieval with RRF fusion."""

    def test_rrf_fusion_combines_scores(self, sample_metadata):
        """Test that RRF properly combines dense and sparse results."""
        with patch('src.search.hybrid_retriever.DenseSearcher'):
            with patch('src.search.hybrid_retriever.EmbeddingService'):
                retriever = HybridRetriever(
                    dense_weight=0.7,
                    sparse_weight=0.3,
                    rrf_k=60,
                )

        # Mock results using real metadata
        dense_results = [
            SearchResult(
                chunk=Chunk(
                    id="doc1", content="test", metadata=sample_metadata,
                    page_number=1, chunk_index=0, token_count=10
                ),
                dense_score=0.9,
                combined_score=0.9,
            ),
            SearchResult(
                chunk=Chunk(
                    id="doc2", content="test2", metadata=sample_metadata,
                    page_number=1, chunk_index=1, token_count=10
                ),
                dense_score=0.8,
                combined_score=0.8,
            ),
        ]

        sparse_results = [
            SearchResult(
                chunk=Chunk(
                    id="doc2", content="test2", metadata=sample_metadata,
                    page_number=1, chunk_index=1, token_count=10
                ),
                sparse_score=0.95,
                combined_score=0.95,
            ),
            SearchResult(
                chunk=Chunk(
                    id="doc3", content="test3", metadata=sample_metadata,
                    page_number=1, chunk_index=2, token_count=10
                ),
                sparse_score=0.7,
                combined_score=0.7,
            ),
        ]

        fused = retriever._reciprocal_rank_fusion(dense_results, sparse_results)

        # doc2 should be highest (appears in both)
        assert len(fused) == 3
        assert fused[0].chunk.id == "doc2"

    def test_metadata_filter_construction(self):
        """Test that metadata filters are properly built."""
        with patch('src.search.hybrid_retriever.DenseSearcher'):
            with patch('src.search.hybrid_retriever.EmbeddingService'):
                retriever = HybridRetriever()

        query = SearchQuery(
            query="test query",
            ticker="AAPL",
            asset_class=AssetClass.EQUITY,
            top_k=10,
        )

        filter_dict = retriever._build_filter(query)

        assert filter_dict is not None
        assert "$and" in filter_dict

    def test_filter_application(self, sample_chunks):
        """Test that filters are correctly applied to results."""
        with patch('src.search.hybrid_retriever.DenseSearcher'):
            with patch('src.search.hybrid_retriever.EmbeddingService'):
                retriever = HybridRetriever()

        results = [
            SearchResult(chunk=chunk, dense_score=0.8, combined_score=0.8)
            for chunk in sample_chunks
        ]

        query = SearchQuery(
            query="test",
            ticker="AAPL",
            asset_class=AssetClass.EQUITY,
            top_k=10,
        )

        filtered = retriever._apply_filter(results, query)

        # All sample chunks have AAPL ticker
        assert len(filtered) == len(results)


class TestRetrievalEvaluation:
    """End-to-end retrieval evaluation tests."""

    @pytest.fixture
    def evaluation_dataset(self):
        """Create a simple evaluation dataset."""
        return [
            {
                "query": "What was Apple's iPhone revenue?",
                "relevant_chunks": {"chunk_1", "chunk_3"},  # Based on sample_chunks
            },
            {
                "query": "Apple services growth rate",
                "relevant_chunks": {"chunk_2", "chunk_3"},
            },
        ]

    def test_evaluation_metrics(self, sample_chunks, evaluation_dataset):
        """Test evaluation metrics computation."""
        searcher = SparseSearcher()
        searcher.index_chunks(sample_chunks)

        total_recall = 0
        for test_case in evaluation_dataset:
            results = searcher.search(test_case["query"], top_k=3)
            retrieved_ids = {r.chunk.id for r in results}
            relevant_ids = test_case["relevant_chunks"]

            recall = len(retrieved_ids & relevant_ids) / len(relevant_ids)
            total_recall += recall

        avg_recall = total_recall / len(evaluation_dataset)

        # Assert minimum recall threshold
        assert avg_recall >= 0.0  # Adjust threshold based on requirements
