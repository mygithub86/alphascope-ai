"""Faithfulness scoring for generated responses."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..models import Chunk
from ..utils.config import get_settings


class FaithfulnessScorer:
    """
    Scores the faithfulness of generated responses to source context.

    Provides:
    - Overall faithfulness score (0-100%)
    - Per-sentence grounding status
    - Hallucination detection
    """

    SCORING_PROMPT = """You are an expert at evaluating the faithfulness of AI-generated responses.
Your task is to determine how well a response is grounded in the provided source documents.

Faithfulness means:
1. All facts in the response are present in the sources
2. No information is fabricated or hallucinated
3. Numbers, dates, and specific claims match the sources exactly
4. The response doesn't overstate or understate findings

Be strict in your evaluation - financial accuracy is critical."""

    def __init__(self):
        """Initialize the faithfulness scorer."""
        self.settings = get_settings()

        self.llm = ChatOpenAI(
            model=self.settings.trust.grounding_model,
            temperature=0,
            api_key=self.settings.openai_api_key,
        )

    async def score(
        self,
        response: str,
        context_chunks: list[Chunk],
    ) -> dict[str, Any]:
        """
        Score the faithfulness of a response.

        Args:
            response: Generated response text
            context_chunks: Source context chunks

        Returns:
            Dict with score and details
        """
        context_text = "\n\n---\n\n".join([
            f"[{chunk.metadata.filename}, Page {chunk.page_number}]\n{chunk.content}"
            for chunk in context_chunks
        ])

        prompt = f"""Evaluate the faithfulness of this response to the source documents.

RESPONSE:
{response}

SOURCE DOCUMENTS:
{context_text}

Provide your evaluation in this exact format:

OVERALL_SCORE: [0-100]
GROUNDED_SENTENCES: [count]
TOTAL_SENTENCES: [count]
HALLUCINATIONS: [list any hallucinated facts, or "None"]
UNSUPPORTED_CLAIMS: [list claims not fully supported, or "None"]
ASSESSMENT: [1-2 sentence summary]"""

        result = await self.llm.ainvoke([
            SystemMessage(content=self.SCORING_PROMPT),
            HumanMessage(content=prompt),
        ])

        return self._parse_score_response(result.content)

    def _parse_score_response(self, response: str) -> dict[str, Any]:
        """Parse the LLM's scoring response."""
        result = {
            "overall_score": 0.0,
            "grounded_sentences": 0,
            "total_sentences": 0,
            "hallucinations": [],
            "unsupported_claims": [],
            "assessment": "",
        }

        lines = response.strip().split('\n')

        for line in lines:
            line = line.strip()

            if line.startswith("OVERALL_SCORE:"):
                try:
                    score_str = line.replace("OVERALL_SCORE:", "").strip()
                    result["overall_score"] = float(score_str) / 100.0
                except ValueError:
                    pass

            elif line.startswith("GROUNDED_SENTENCES:"):
                try:
                    result["grounded_sentences"] = int(
                        line.replace("GROUNDED_SENTENCES:", "").strip()
                    )
                except ValueError:
                    pass

            elif line.startswith("TOTAL_SENTENCES:"):
                try:
                    result["total_sentences"] = int(
                        line.replace("TOTAL_SENTENCES:", "").strip()
                    )
                except ValueError:
                    pass

            elif line.startswith("HALLUCINATIONS:"):
                content = line.replace("HALLUCINATIONS:", "").strip()
                if content.lower() != "none":
                    result["hallucinations"] = [
                        h.strip() for h in content.split(",") if h.strip()
                    ]

            elif line.startswith("UNSUPPORTED_CLAIMS:"):
                content = line.replace("UNSUPPORTED_CLAIMS:", "").strip()
                if content.lower() != "none":
                    result["unsupported_claims"] = [
                        c.strip() for c in content.split(",") if c.strip()
                    ]

            elif line.startswith("ASSESSMENT:"):
                result["assessment"] = line.replace("ASSESSMENT:", "").strip()

        return result

    async def detect_hallucinations(
        self,
        response: str,
        context_chunks: list[Chunk],
    ) -> list[dict[str, str]]:
        """
        Detect specific hallucinations in a response.

        Args:
            response: Generated response
            context_chunks: Source context

        Returns:
            List of hallucination details
        """
        context_text = "\n\n".join([chunk.content for chunk in context_chunks])

        prompt = f"""Identify any hallucinated or fabricated information in this response.
A hallucination is any fact, number, date, or claim that is NOT in the source documents.

RESPONSE:
{response}

SOURCE DOCUMENTS:
{context_text}

For each hallucination found, provide:
HALLUCINATION: [the fabricated text]
TYPE: [fact/number/date/claim]
CORRECTION: [what the sources actually say, or "Not mentioned in sources"]

If no hallucinations found, respond with: NO_HALLUCINATIONS_FOUND"""

        result = await self.llm.ainvoke([
            SystemMessage(content=self.SCORING_PROMPT),
            HumanMessage(content=prompt),
        ])

        return self._parse_hallucinations(result.content)

    def _parse_hallucinations(self, response: str) -> list[dict[str, str]]:
        """Parse hallucination detection response."""
        if "NO_HALLUCINATIONS_FOUND" in response:
            return []

        hallucinations = []
        current = {}

        for line in response.strip().split('\n'):
            line = line.strip()

            if line.startswith("HALLUCINATION:"):
                if current:
                    hallucinations.append(current)
                current = {"text": line.replace("HALLUCINATION:", "").strip()}

            elif line.startswith("TYPE:"):
                current["type"] = line.replace("TYPE:", "").strip()

            elif line.startswith("CORRECTION:"):
                current["correction"] = line.replace("CORRECTION:", "").strip()

        if current:
            hallucinations.append(current)

        return hallucinations

    def score_sync(
        self,
        response: str,
        context_chunks: list[Chunk],
    ) -> dict[str, Any]:
        """Synchronous version of score."""
        import asyncio
        return asyncio.run(self.score(response, context_chunks))
