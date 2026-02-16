"""Citation engine for linking claims to source documents."""

import re
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from ..models import Chunk, Citation, GeneratedResponse
from ..utils.config import get_settings


class CitationLinker:
    """
    Links claims in generated responses to source documents.

    Features:
    - Sentence-level citation linking
    - Page number references
    - Confidence scoring for citation accuracy
    """

    def __init__(self):
        """Initialize the citation linker."""
        self.settings = get_settings()

        self.citation_format = self.settings.citations.format
        self.granularity = self.settings.citations.link_granularity

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",  # Fast model for citation linking
            temperature=0,
            api_key=self.settings.openai_api_key,
        )

    def add_citations(
        self,
        response: GeneratedResponse,
    ) -> GeneratedResponse:
        """
        Add citations to a generated response.

        Args:
            response: Response with source chunks

        Returns:
            Response with citations added
        """
        if not response.source_chunks:
            return response

        # Split response into sentences
        sentences = self._split_into_sentences(response.answer)

        # Find citations for each sentence
        citations = []
        cited_text_parts = []

        for sentence in sentences:
            sentence_citations = self._find_citations_for_sentence(
                sentence, response.source_chunks
            )

            if sentence_citations:
                citations.extend(sentence_citations)

                # Format citation references
                refs = self._format_citation_refs(sentence_citations)
                cited_text_parts.append(f"{sentence} {refs}")
            else:
                cited_text_parts.append(sentence)

        # Deduplicate citations
        unique_citations = self._deduplicate_citations(citations)

        # Create updated response
        return GeneratedResponse(
            answer=" ".join(cited_text_parts),
            citations=unique_citations,
            faithfulness_score=response.faithfulness_score,
            is_grounded=response.is_grounded,
            source_chunks=response.source_chunks,
            query=response.query,
        )

    async def add_citations_async(
        self,
        response: GeneratedResponse,
    ) -> GeneratedResponse:
        """Async version using LLM for better citation matching."""
        if not response.source_chunks:
            return response

        # Use LLM to map sentences to sources
        mapping = await self._llm_citation_mapping(
            response.answer, response.source_chunks
        )

        citations = []
        for item in mapping:
            if item.get("source_index") is not None:
                chunk = response.source_chunks[item["source_index"]]
                citations.append(Citation(
                    text=item["sentence"],
                    source_filename=chunk.metadata.filename,
                    page_number=chunk.page_number,
                    chunk_id=chunk.id,
                    confidence=item.get("confidence", 1.0),
                ))

        # Add inline citations to text
        cited_answer = self._add_inline_citations(response.answer, mapping)

        return GeneratedResponse(
            answer=cited_answer,
            citations=citations,
            faithfulness_score=response.faithfulness_score,
            is_grounded=response.is_grounded,
            source_chunks=response.source_chunks,
            query=response.query,
        )

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _find_citations_for_sentence(
        self,
        sentence: str,
        chunks: list[Chunk],
    ) -> list[Citation]:
        """Find source citations for a sentence using text matching."""
        citations = []

        # Normalize sentence for matching
        sentence_lower = sentence.lower()
        sentence_words = set(re.findall(r'\b\w+\b', sentence_lower))

        # Score each chunk
        chunk_scores = []

        for chunk in chunks:
            chunk_lower = chunk.content.lower()
            chunk_words = set(re.findall(r'\b\w+\b', chunk_lower))

            # Calculate word overlap
            overlap = len(sentence_words & chunk_words)
            if overlap > 3:  # Minimum overlap threshold
                # Check for key phrase matching
                score = overlap / len(sentence_words) if sentence_words else 0

                # Boost score for exact substring matches
                for word in sentence_words:
                    if len(word) > 4 and word in chunk_lower:
                        score += 0.1

                chunk_scores.append((chunk, score))

        # Sort by score and take top matches
        chunk_scores.sort(key=lambda x: x[1], reverse=True)

        for chunk, score in chunk_scores[:2]:  # Max 2 citations per sentence
            if score > 0.3:  # Minimum confidence threshold
                citations.append(Citation(
                    text=sentence,
                    source_filename=chunk.metadata.filename,
                    page_number=chunk.page_number,
                    chunk_id=chunk.id,
                    confidence=min(score, 1.0),
                ))

        return citations

    def _format_citation_refs(self, citations: list[Citation]) -> str:
        """Format citation references for inline display."""
        refs = []
        for citation in citations:
            ref = self.citation_format.format(
                filename=citation.source_filename,
                page=citation.page_number or "N/A",
            )
            refs.append(ref)

        return " ".join(refs)

    def _deduplicate_citations(self, citations: list[Citation]) -> list[Citation]:
        """Remove duplicate citations."""
        seen = set()
        unique = []

        for citation in citations:
            key = (citation.source_filename, citation.page_number)
            if key not in seen:
                seen.add(key)
                unique.append(citation)

        return unique

    async def _llm_citation_mapping(
        self,
        answer: str,
        chunks: list[Chunk],
    ) -> list[dict[str, Any]]:
        """Use LLM to map sentences to source chunks."""
        # Format chunks with indices
        chunks_text = "\n\n".join([
            f"[{i}] {chunk.metadata.filename}, Page {chunk.page_number}:\n{chunk.content[:500]}"
            for i, chunk in enumerate(chunks)
        ])

        prompt = f"""Map each sentence in the ANSWER to its source in the DOCUMENTS.

ANSWER:
{answer}

DOCUMENTS:
{chunks_text}

For each sentence, provide the source index (0-{len(chunks)-1}) or -1 if not found.
Format each line as: SENTENCE_NUM|SOURCE_INDEX|CONFIDENCE(0-1)

Example:
1|0|0.95
2|2|0.80
3|-1|0"""

        response = await self.llm.ainvoke([HumanMessage(content=prompt)])

        # Parse response
        sentences = self._split_into_sentences(answer)
        mapping = []

        lines = response.content.strip().split('\n')
        for i, sentence in enumerate(sentences):
            source_idx = None
            confidence = 0.0

            for line in lines:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    try:
                        sent_num = int(parts[0])
                        if sent_num == i + 1:
                            idx = int(parts[1])
                            source_idx = idx if idx >= 0 else None
                            confidence = float(parts[2]) if len(parts) > 2 else 0.8
                            break
                    except ValueError:
                        continue

            mapping.append({
                "sentence": sentence,
                "source_index": source_idx,
                "confidence": confidence,
            })

        return mapping

    def _add_inline_citations(
        self,
        text: str,
        mapping: list[dict[str, Any]],
    ) -> str:
        """Add inline citation markers to text."""
        result_parts = []
        sentences = self._split_into_sentences(text)

        for i, sentence in enumerate(sentences):
            if i < len(mapping) and mapping[i].get("source_index") is not None:
                idx = mapping[i]["source_index"]
                result_parts.append(f"{sentence} [{idx + 1}]")
            else:
                result_parts.append(sentence)

        return " ".join(result_parts)

    def format_citations_footer(
        self,
        citations: list[Citation],
    ) -> str:
        """Format citations as a footer section."""
        if not citations:
            return ""

        lines = ["\n\n---\n**Sources:**"]

        for i, citation in enumerate(citations, 1):
            page_info = f"Page {citation.page_number}" if citation.page_number else ""
            lines.append(f"[{i}] {citation.source_filename} {page_info}")

        return "\n".join(lines)
