"""Layout-aware chunking for financial documents."""

import re
import uuid
from typing import Any

import tiktoken

from ..models import Chunk, DocumentMetadata


class LayoutAwareChunker:
    """
    Chunks documents while preserving layout structure.

    Key features:
    - Keeps financial tables intact as single chunks
    - Preserves section headers for context
    - Uses token-based chunking with overlap
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        preserve_tables: bool = True,
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between consecutive chunks
            min_chunk_size: Minimum chunk size (won't split below this)
            preserve_tables: Keep tables as single chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.preserve_tables = preserve_tables

        # Use cl100k_base encoding (GPT-4 / text-embedding-3)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def chunk_document(
        self,
        content: dict[str, Any],
        metadata: DocumentMetadata,
    ) -> list[Chunk]:
        """
        Chunk a processed document into retrievable chunks.

        Args:
            content: Processed document content (from PDFProcessor or MarkdownProcessor)
            metadata: Document metadata

        Returns:
            List of Chunk objects
        """
        chunks = []
        chunk_index = 0

        # Handle tables separately if preserving
        if self.preserve_tables:
            for table in content.get("tables", []):
                table_chunk = self._create_table_chunk(
                    table, metadata, chunk_index
                )
                if table_chunk:
                    chunks.append(table_chunk)
                    chunk_index += 1

        # Process text content by pages (PDF) or sections (Markdown)
        if "pages" in content:
            # PDF content
            for page in content["pages"]:
                page_chunks = self._chunk_text(
                    text=page["text"],
                    metadata=metadata,
                    page_number=page["page_number"],
                    start_index=chunk_index,
                    section_header=page["headers"][0] if page.get("headers") else None,
                )
                chunks.extend(page_chunks)
                chunk_index += len(page_chunks)
        elif "sections" in content:
            # Markdown content
            for section in content["sections"]:
                section_chunks = self._chunk_text(
                    text=section["content"],
                    metadata=metadata,
                    page_number=1,
                    start_index=chunk_index,
                    section_header=section.get("title"),
                )
                chunks.extend(section_chunks)
                chunk_index += len(section_chunks)
        else:
            # Fallback: chunk full text
            full_text = content.get("full_text", "")
            text_chunks = self._chunk_text(
                text=full_text,
                metadata=metadata,
                page_number=1,
                start_index=chunk_index,
            )
            chunks.extend(text_chunks)

        return chunks

    def _chunk_text(
        self,
        text: str,
        metadata: DocumentMetadata,
        page_number: int,
        start_index: int,
        section_header: str | None = None,
    ) -> list[Chunk]:
        """
        Chunk text content using token-based splitting.

        Args:
            text: Text to chunk
            metadata: Document metadata
            page_number: Source page number
            start_index: Starting chunk index
            section_header: Section header for context

        Returns:
            List of Chunk objects
        """
        if not text.strip():
            return []

        chunks = []

        # Split into paragraphs first
        paragraphs = self._split_into_paragraphs(text)

        current_chunk_text = ""
        current_tokens = 0
        chunk_index = start_index

        for para in paragraphs:
            para_tokens = len(self.tokenizer.encode(para))

            # If single paragraph exceeds chunk size, split it
            if para_tokens > self.chunk_size:
                # Flush current chunk if any
                if current_chunk_text:
                    chunks.append(self._create_chunk(
                        text=current_chunk_text,
                        metadata=metadata,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section_header=section_header,
                    ))
                    chunk_index += 1
                    current_chunk_text = ""
                    current_tokens = 0

                # Split large paragraph
                para_chunks = self._split_large_text(
                    para, metadata, page_number, chunk_index, section_header
                )
                chunks.extend(para_chunks)
                chunk_index += len(para_chunks)
                continue

            # Check if adding paragraph exceeds limit
            if current_tokens + para_tokens > self.chunk_size:
                # Save current chunk
                if current_chunk_text:
                    chunks.append(self._create_chunk(
                        text=current_chunk_text,
                        metadata=metadata,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section_header=section_header,
                    ))
                    chunk_index += 1

                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk_text)
                current_chunk_text = overlap_text + para if overlap_text else para
                current_tokens = len(self.tokenizer.encode(current_chunk_text))
            else:
                # Add to current chunk
                current_chunk_text += "\n\n" + para if current_chunk_text else para
                current_tokens += para_tokens

        # Don't forget the last chunk
        if current_chunk_text and current_tokens >= self.min_chunk_size:
            chunks.append(self._create_chunk(
                text=current_chunk_text,
                metadata=metadata,
                page_number=page_number,
                chunk_index=chunk_index,
                section_header=section_header,
            ))
        elif current_chunk_text and chunks:
            # Append to previous chunk if too small
            last_chunk = chunks[-1]
            combined_text = last_chunk.content + "\n\n" + current_chunk_text
            chunks[-1] = self._create_chunk(
                text=combined_text,
                metadata=metadata,
                page_number=page_number,
                chunk_index=last_chunk.chunk_index,
                section_header=section_header,
            )

        return chunks

    def _split_large_text(
        self,
        text: str,
        metadata: DocumentMetadata,
        page_number: int,
        start_index: int,
        section_header: str | None,
    ) -> list[Chunk]:
        """Split text that exceeds chunk size by sentences."""
        chunks = []

        # Split by sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)

        current_chunk_text = ""
        current_tokens = 0
        chunk_index = start_index

        for sentence in sentences:
            sentence_tokens = len(self.tokenizer.encode(sentence))

            if current_tokens + sentence_tokens > self.chunk_size:
                if current_chunk_text:
                    chunks.append(self._create_chunk(
                        text=current_chunk_text,
                        metadata=metadata,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section_header=section_header,
                    ))
                    chunk_index += 1

                overlap_text = self._get_overlap_text(current_chunk_text)
                current_chunk_text = overlap_text + sentence if overlap_text else sentence
                current_tokens = len(self.tokenizer.encode(current_chunk_text))
            else:
                current_chunk_text += " " + sentence if current_chunk_text else sentence
                current_tokens += sentence_tokens

        if current_chunk_text:
            chunks.append(self._create_chunk(
                text=current_chunk_text,
                metadata=metadata,
                page_number=page_number,
                chunk_index=chunk_index,
                section_header=section_header,
            ))

        return chunks

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs."""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from end of chunk."""
        if not text:
            return ""

        tokens = self.tokenizer.encode(text)
        if len(tokens) <= self.chunk_overlap:
            return text

        overlap_tokens = tokens[-self.chunk_overlap:]
        return self.tokenizer.decode(overlap_tokens)

    def _create_chunk(
        self,
        text: str,
        metadata: DocumentMetadata,
        page_number: int,
        chunk_index: int,
        section_header: str | None = None,
    ) -> Chunk:
        """Create a Chunk object."""
        token_count = len(self.tokenizer.encode(text))

        return Chunk(
            id=f"{metadata.filename}_{chunk_index}_{uuid.uuid4().hex[:8]}",
            content=text.strip(),
            metadata=metadata,
            page_number=page_number,
            chunk_index=chunk_index,
            token_count=token_count,
            is_table=False,
            section_header=section_header,
        )

    def _create_table_chunk(
        self,
        table: dict[str, Any],
        metadata: DocumentMetadata,
        chunk_index: int,
    ) -> Chunk | None:
        """Create a chunk from a table."""
        table_content = table.get("content", "")
        if not table_content:
            return None

        token_count = len(self.tokenizer.encode(table_content))

        # Add table header for context
        formatted_content = f"[TABLE]\n{table_content}\n[/TABLE]"

        return Chunk(
            id=f"{metadata.filename}_table_{chunk_index}_{uuid.uuid4().hex[:8]}",
            content=formatted_content,
            metadata=metadata,
            page_number=table.get("page_number", 1),
            chunk_index=chunk_index,
            token_count=token_count,
            is_table=True,
            section_header=None,
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))
