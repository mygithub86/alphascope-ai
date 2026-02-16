"""Sparse BM25 search for exact term matching."""

import re
from collections import Counter
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from ..models import Chunk, SearchResult


class SparseSearcher:
    """
    Sparse BM25 search for exact keyword matching.

    Particularly useful for:
    - Ticker symbol matching (AAPL, MSFT)
    - Exact financial terms
    - Analyst names
    """

    def __init__(self):
        """Initialize the sparse searcher."""
        self.documents: list[Chunk] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None

        # Financial domain stopwords to ignore
        self.stopwords = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "as", "is", "was", "are",
            "were", "been", "be", "have", "has", "had", "do", "does", "did",
            "will", "would", "could", "should", "may", "might", "must",
            "this", "that", "these", "those", "it", "its", "over", "under",
            "into", "out", "up", "down", "about", "after", "before",
        }

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """
        Index chunks for BM25 search.

        Args:
            chunks: List of chunks to index

        Returns:
            Number of chunks indexed
        """
        self.documents = chunks
        self.tokenized_corpus = [
            self._tokenize(chunk.content)
            for chunk in chunks
        ]

        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)

        return len(chunks)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """
        Add more chunks to the existing index.

        Args:
            chunks: New chunks to add

        Returns:
            Total number of chunks
        """
        self.documents.extend(chunks)

        for chunk in chunks:
            self.tokenized_corpus.append(self._tokenize(chunk.content))

        # Rebuild BM25 index
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)

        return len(self.documents)

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenize text for BM25.

        Preserves ticker symbols and financial terms.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        # Lowercase for general terms
        text_lower = text.lower()

        # Extract and preserve potential ticker symbols (uppercase 1-5 letters)
        tickers = re.findall(r'\b[A-Z]{1,5}\b', text)

        # Basic tokenization
        tokens = re.findall(r'\b\w+\b', text_lower)

        # Remove stopwords
        tokens = [t for t in tokens if t not in self.stopwords and len(t) > 1]

        # Add back tickers as-is (case-sensitive)
        tokens.extend(tickers)

        return tokens

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """
        Search using BM25.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of search results
        """
        if not self.bm25 or not self.documents:
            return []

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append(SearchResult(
                    chunk=self.documents[idx],
                    sparse_score=float(scores[idx]),
                    combined_score=float(scores[idx]),
                ))

        return results

    def get_sparse_vector(self, text: str) -> dict[str, Any]:
        """
        Generate sparse vector representation for Pinecone hybrid search.

        Args:
            text: Text to vectorize

        Returns:
            Sparse vector dict with indices and values
        """
        tokens = self._tokenize(text)
        token_counts = Counter(tokens)

        # Create vocabulary mapping
        vocab = {token: idx for idx, token in enumerate(sorted(set(tokens)))}

        indices = []
        values = []

        for token, count in token_counts.items():
            if token in vocab:
                indices.append(vocab[token])
                # Use term frequency as value
                values.append(float(count))

        return {
            "indices": indices,
            "values": values,
        }

    def get_document_count(self) -> int:
        """Get the number of indexed documents."""
        return len(self.documents)

    def clear(self):
        """Clear the index."""
        self.documents = []
        self.tokenized_corpus = []
        self.bm25 = None
