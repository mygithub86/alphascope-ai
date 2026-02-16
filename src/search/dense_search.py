"""Dense vector search using Pinecone."""

from typing import Any

from pinecone import Pinecone, ServerlessSpec

from ..models import Chunk, DocumentMetadata, SearchResult
from ..utils.config import get_settings


class DenseSearcher:
    """
    Dense vector search using Pinecone serverless.

    Handles:
    - Index creation and management
    - Vector upserts with metadata
    - Semantic similarity search
    - Metadata filtering
    """

    def __init__(self):
        """Initialize the dense searcher."""
        self.settings = get_settings()

        self.pc = Pinecone(api_key=self.settings.pinecone_api_key)
        self.index_name = self.settings.pinecone.index_name  # alphascope-research
        self.dimension = self.settings.embeddings.dimensions

        self._index = None

    @property
    def index(self):
        """Get or create the Pinecone index."""
        if self._index is None:
            self._ensure_index_exists()
            self._index = self.pc.Index(self.index_name)
        return self._index

    def _ensure_index_exists(self):
        """Create the index if it doesn't exist."""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]

        if self.index_name not in existing_indexes:
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.settings.pinecone.metric,
                spec=ServerlessSpec(
                    cloud=self.settings.pinecone.cloud,
                    region=self.settings.pinecone.region,
                ),
            )

    def upsert_chunks(self, chunks: list[Chunk]) -> int:
        """
        Upsert chunks to the vector index.

        Args:
            chunks: List of chunks with embeddings

        Returns:
            Number of vectors upserted
        """
        if not chunks:
            return 0

        vectors = []
        for chunk in chunks:
            if chunk.embedding is None:
                continue

            metadata = self._chunk_to_metadata(chunk)
            vectors.append({
                "id": chunk.id,
                "values": chunk.embedding,
                "metadata": metadata,
            })

        # Upsert in batches of 100
        batch_size = 100
        total_upserted = 0

        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
            total_upserted += len(batch)

        return total_upserted

    def _chunk_to_metadata(self, chunk: Chunk) -> dict[str, Any]:
        """Convert chunk to Pinecone metadata format."""
        metadata = {
            "content": chunk.content[:1000],  # Pinecone metadata size limit
            "filename": chunk.metadata.filename,
            "page_number": chunk.page_number or 1,
            "chunk_index": chunk.chunk_index,
            "is_table": chunk.is_table,
            "token_count": chunk.token_count,
        }

        # Add optional fields
        if chunk.metadata.ticker:
            metadata["ticker"] = chunk.metadata.ticker
        if chunk.metadata.tickers:
            metadata["tickers"] = chunk.metadata.tickers
        if chunk.metadata.asset_class:
            metadata["asset_class"] = chunk.metadata.asset_class.value
        if chunk.metadata.publication_date:
            metadata["publication_date"] = chunk.metadata.publication_date.isoformat()
        if chunk.metadata.analyst:
            metadata["analyst"] = chunk.metadata.analyst
        if chunk.section_header:
            metadata["section_header"] = chunk.section_header

        return metadata

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filter_dict: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """
        Search for similar vectors.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_dict: Metadata filters

        Returns:
            List of search results
        """
        query_params = {
            "vector": query_embedding,
            "top_k": top_k,
            "include_metadata": True,
        }

        if filter_dict:
            query_params["filter"] = filter_dict

        results = self.index.query(**query_params)

        search_results = []
        for match in results.matches:
            chunk = self._metadata_to_chunk(match.id, match.metadata)
            search_results.append(SearchResult(
                chunk=chunk,
                dense_score=match.score,
                combined_score=match.score,
            ))

        return search_results

    def _metadata_to_chunk(self, chunk_id: str, metadata: dict[str, Any]) -> Chunk:
        """Reconstruct a Chunk from Pinecone metadata."""
        from datetime import date

        from ..models import AssetClass

        # Parse publication date
        pub_date = None
        if metadata.get("publication_date"):
            try:
                pub_date = date.fromisoformat(metadata["publication_date"])
            except ValueError:
                pass

        # Parse asset class
        asset_class = AssetClass.UNKNOWN
        if metadata.get("asset_class"):
            try:
                asset_class = AssetClass(metadata["asset_class"])
            except ValueError:
                pass

        doc_metadata = DocumentMetadata(
            filename=metadata.get("filename", "unknown"),
            ticker=metadata.get("ticker"),
            tickers=metadata.get("tickers", []),
            asset_class=asset_class,
            publication_date=pub_date,
            analyst=metadata.get("analyst"),
        )

        return Chunk(
            id=chunk_id,
            content=metadata.get("content", ""),
            metadata=doc_metadata,
            page_number=metadata.get("page_number", 1),
            chunk_index=metadata.get("chunk_index", 0),
            token_count=metadata.get("token_count", 0),
            is_table=metadata.get("is_table", False),
            section_header=metadata.get("section_header"),
        )

    def delete_by_filename(self, filename: str) -> int:
        """
        Delete all vectors for a specific document.

        Args:
            filename: Document filename

        Returns:
            Number of vectors deleted (approximate)
        """
        # Pinecone serverless uses delete with filter
        self.index.delete(filter={"filename": {"$eq": filename}})
        return -1  # Pinecone doesn't return count

    def get_stats(self) -> dict[str, Any]:
        """Get index statistics."""
        stats = self.index.describe_index_stats()
        return {
            "total_vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "namespaces": dict(stats.namespaces) if stats.namespaces else {},
        }
