"""Embedding service using OpenAI text-embedding-3-large."""

from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from ..models import Chunk
from ..utils.config import get_settings


class EmbeddingService:
    """
    Generates embeddings using OpenAI's text-embedding-3-large model.

    Features:
    - Batch processing for efficiency
    - Retry logic for resilience
    - Configurable dimensions
    """

    def __init__(
        self,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
    ):
        """
        Initialize the embedding service.

        Args:
            model: Embedding model name
            dimensions: Output embedding dimensions
            batch_size: Batch size for processing
        """
        self.settings = get_settings()

        self.model = model or self.settings.embeddings.model
        self.dimensions = dimensions or self.settings.embeddings.dimensions
        self.batch_size = batch_size or self.settings.embeddings.batch_size

        self.client = OpenAI(api_key=self.settings.openai_api_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=self.dimensions,
        )
        return response.data[0].embedding

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimensions,
        )

        # Sort by index to maintain order
        sorted_embeddings = sorted(response.data, key=lambda x: x.index)
        return [e.embedding for e in sorted_embeddings]

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """
        Add embeddings to chunks.

        Args:
            chunks: List of chunks to embed

        Returns:
            Chunks with embeddings added
        """
        if not chunks:
            return []

        # Process in batches
        all_embeddings = []

        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            texts = [chunk.content for chunk in batch]
            embeddings = self.embed_batch(texts)
            all_embeddings.extend(embeddings)

        # Update chunks with embeddings
        for chunk, embedding in zip(chunks, all_embeddings):
            chunk.embedding = embedding

        return chunks

    def embed_query(self, query: str) -> list[float]:
        """
        Generate embedding for a search query.

        Uses the same model but can be extended for query-specific processing.

        Args:
            query: Search query

        Returns:
            Query embedding vector
        """
        return self.embed_text(query)

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the embedding model."""
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
        }
