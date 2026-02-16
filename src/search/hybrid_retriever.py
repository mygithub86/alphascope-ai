"""Hybrid retriever combining dense and sparse search with RRF fusion."""

from datetime import date
from typing import Any

from ..models import AssetClass, Chunk, SearchQuery, SearchResult
from ..utils.config import get_settings
from .dense_search import DenseSearcher
from .embeddings import EmbeddingService
from .sparse_search import SparseSearcher


class HybridRetriever:
    """
    Hybrid retriever combining dense semantic search with sparse BM25.

    Uses Reciprocal Rank Fusion (RRF) to combine results.

    Features:
    - Semantic understanding via dense embeddings
    - Exact term matching via BM25
    - Metadata filtering (ticker, asset class, date range)
    - Configurable fusion weights
    """

    def __init__(
        self,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rrf_k: int | None = None,
    ):
        """
        Initialize the hybrid retriever.

        Args:
            dense_weight: Weight for dense search scores
            sparse_weight: Weight for sparse search scores
            rrf_k: RRF constant (higher = less emphasis on top ranks)
        """
        self.settings = get_settings()

        self.dense_weight = dense_weight or self.settings.search.dense_weight
        self.sparse_weight = sparse_weight or self.settings.search.sparse_weight
        self.rrf_k = rrf_k or self.settings.search.rrf_k

        self.embedding_service = EmbeddingService()
        self.dense_searcher = DenseSearcher()
        self.sparse_searcher = SparseSearcher()

    def index_chunks(self, chunks: list[Chunk]) -> dict[str, int]:
        """
        Index chunks in both dense and sparse indexes.

        Args:
            chunks: Chunks to index (must have embeddings)

        Returns:
            Dict with counts for each index
        """
        # Index in dense store (Pinecone)
        dense_count = self.dense_searcher.upsert_chunks(chunks)

        # Index in sparse store (BM25)
        sparse_count = self.sparse_searcher.add_chunks(chunks)

        return {
            "dense_indexed": dense_count,
            "sparse_indexed": sparse_count,
        }

    def search(
        self,
        query: SearchQuery,
    ) -> list[SearchResult]:
        """
        Perform hybrid search.

        Args:
            query: Search query with optional filters

        Returns:
            Ranked list of search results
        """
        # Get more results than needed for fusion
        fetch_k = query.top_k * 3

        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query.query)

        # Build metadata filter
        pinecone_filter = self._build_filter(query)

        # Dense search
        dense_results = self.dense_searcher.search(
            query_embedding=query_embedding,
            top_k=fetch_k,
            filter_dict=pinecone_filter,
        )

        # Sparse search
        sparse_results = self.sparse_searcher.search(
            query=query.query,
            top_k=fetch_k,
        )

        # Apply metadata filter to sparse results (since BM25 doesn't filter)
        sparse_results = self._apply_filter(sparse_results, query)

        # Fuse results using RRF
        fused_results = self._reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
        )

        # Return top_k results
        return fused_results[:query.top_k]

    def _build_filter(self, query: SearchQuery) -> dict[str, Any] | None:
        """Build Pinecone metadata filter from query."""
        conditions = []

        if query.ticker:
            conditions.append({
                "$or": [
                    {"ticker": {"$eq": query.ticker}},
                    {"tickers": {"$in": [query.ticker]}},
                ]
            })

        if query.asset_class:
            conditions.append({
                "asset_class": {"$eq": query.asset_class.value}
            })

        if query.date_from:
            conditions.append({
                "publication_date": {"$gte": query.date_from.isoformat()}
            })

        if query.date_to:
            conditions.append({
                "publication_date": {"$lte": query.date_to.isoformat()}
            })

        if not conditions:
            return None

        if len(conditions) == 1:
            return conditions[0]

        return {"$and": conditions}

    def _apply_filter(
        self,
        results: list[SearchResult],
        query: SearchQuery,
    ) -> list[SearchResult]:
        """Apply filters to search results."""
        filtered = []

        for result in results:
            chunk = result.chunk
            meta = chunk.metadata

            # Check ticker filter
            if query.ticker:
                if meta.ticker != query.ticker and query.ticker not in meta.tickers:
                    continue

            # Check asset class filter
            if query.asset_class:
                if meta.asset_class != query.asset_class:
                    continue

            # Check date range
            if query.date_from and meta.publication_date:
                if meta.publication_date < query.date_from:
                    continue

            if query.date_to and meta.publication_date:
                if meta.publication_date > query.date_to:
                    continue

            filtered.append(result)

        return filtered

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[SearchResult],
        sparse_results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) for each result list

        Args:
            dense_results: Results from dense search
            sparse_results: Results from sparse search

        Returns:
            Fused and re-ranked results
        """
        # Track scores by chunk ID
        chunk_scores: dict[str, dict[str, Any]] = {}

        # Process dense results
        for rank, result in enumerate(dense_results):
            chunk_id = result.chunk.id
            rrf_score = self.dense_weight / (self.rrf_k + rank + 1)

            if chunk_id not in chunk_scores:
                chunk_scores[chunk_id] = {
                    "chunk": result.chunk,
                    "dense_score": result.dense_score,
                    "sparse_score": 0.0,
                    "rrf_score": 0.0,
                }

            chunk_scores[chunk_id]["rrf_score"] += rrf_score
            chunk_scores[chunk_id]["dense_score"] = result.dense_score

        # Process sparse results
        for rank, result in enumerate(sparse_results):
            chunk_id = result.chunk.id
            rrf_score = self.sparse_weight / (self.rrf_k + rank + 1)

            if chunk_id not in chunk_scores:
                chunk_scores[chunk_id] = {
                    "chunk": result.chunk,
                    "dense_score": 0.0,
                    "sparse_score": result.sparse_score,
                    "rrf_score": 0.0,
                }

            chunk_scores[chunk_id]["rrf_score"] += rrf_score
            chunk_scores[chunk_id]["sparse_score"] = result.sparse_score

        # Sort by RRF score
        sorted_chunks = sorted(
            chunk_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True,
        )

        # Convert to SearchResult objects
        results = []
        for rank, item in enumerate(sorted_chunks):
            results.append(SearchResult(
                chunk=item["chunk"],
                dense_score=item["dense_score"],
                sparse_score=item["sparse_score"],
                combined_score=item["rrf_score"],
                rank=rank + 1,
            ))

        return results

    def get_stats(self) -> dict[str, Any]:
        """Get retriever statistics."""
        return {
            "dense_stats": self.dense_searcher.get_stats(),
            "sparse_document_count": self.sparse_searcher.get_document_count(),
            "config": {
                "dense_weight": self.dense_weight,
                "sparse_weight": self.sparse_weight,
                "rrf_k": self.rrf_k,
            },
        }
