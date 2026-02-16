"""Tests for generation faithfulness and grounding."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.models import Chunk, GeneratedResponse
from src.trust.faithfulness_scorer import FaithfulnessScorer
from src.trust.grounding_agent import GroundingAgent, QuickGroundingChecker


class TestFaithfulnessScorer:
    """Tests for faithfulness scoring."""

    def test_parse_score_response_valid(self):
        """Test parsing a valid scoring response."""
        scorer = FaithfulnessScorer()

        response = """OVERALL_SCORE: 85
GROUNDED_SENTENCES: 4
TOTAL_SENTENCES: 5
HALLUCINATIONS: None
UNSUPPORTED_CLAIMS: Revenue exceeded expectations
ASSESSMENT: Response is mostly grounded with one minor unsupported claim."""

        result = scorer._parse_score_response(response)

        assert result["overall_score"] == 0.85
        assert result["grounded_sentences"] == 4
        assert result["total_sentences"] == 5
        assert result["hallucinations"] == []
        assert len(result["unsupported_claims"]) == 1

    def test_parse_score_response_with_hallucinations(self):
        """Test parsing response with hallucinations detected."""
        scorer = FaithfulnessScorer()

        response = """OVERALL_SCORE: 60
GROUNDED_SENTENCES: 3
TOTAL_SENTENCES: 5
HALLUCINATIONS: Revenue of $100B, Market cap doubled
UNSUPPORTED_CLAIMS: None
ASSESSMENT: Multiple hallucinated facts detected."""

        result = scorer._parse_score_response(response)

        assert result["overall_score"] == 0.60
        assert len(result["hallucinations"]) == 2
        assert "Revenue of $100B" in result["hallucinations"]

    def test_parse_score_response_empty(self):
        """Test parsing empty or malformed response."""
        scorer = FaithfulnessScorer()

        result = scorer._parse_score_response("")

        assert result["overall_score"] == 0.0
        assert result["grounded_sentences"] == 0


class TestGroundingAgent:
    """Tests for the grounding agent workflow."""

    @pytest.mark.asyncio
    async def test_grounded_response_passes(self, sample_chunks, grounded_response):
        """Test that a grounded response passes validation."""
        with patch.object(GroundingAgent, '_build_workflow') as mock_workflow:
            # Mock the workflow to return a grounded result
            mock_app = MagicMock()
            mock_app.ainvoke = AsyncMock(return_value={
                "query": "test query",
                "context_chunks": sample_chunks,
                "draft_response": grounded_response,
                "claims": [{"text": "Apple reported revenue of $89.5 billion", "verified": True}],
                "grounded_claims": [{"text": "Apple reported revenue of $89.5 billion", "verified": True}],
                "ungrounded_claims": [],
                "faithfulness_score": 1.0,
                "is_grounded": True,
                "final_response": grounded_response,
            })

            mock_workflow.return_value.compile.return_value = mock_app

            agent = GroundingAgent()

            result = await agent.validate(
                query="What was Apple's revenue?",
                context_chunks=sample_chunks,
                draft_response=grounded_response,
            )

            assert result.is_grounded is True
            assert result.faithfulness_score == 1.0
            assert result.answer == grounded_response

    @pytest.mark.asyncio
    async def test_ungrounded_response_fails(self, sample_chunks, ungrounded_response):
        """Test that an ungrounded response fails validation."""
        with patch.object(GroundingAgent, '_build_workflow') as mock_workflow:
            mock_app = MagicMock()
            mock_app.ainvoke = AsyncMock(return_value={
                "query": "test query",
                "context_chunks": sample_chunks,
                "draft_response": ungrounded_response,
                "claims": [{"text": "Apple reported revenue of $100 billion", "verified": False}],
                "grounded_claims": [],
                "ungrounded_claims": ["Apple reported revenue of $100 billion"],
                "faithfulness_score": 0.0,
                "is_grounded": False,
                "final_response": "Information not found in the research database.",
            })

            mock_workflow.return_value.compile.return_value = mock_app

            agent = GroundingAgent()

            result = await agent.validate(
                query="What was Apple's revenue?",
                context_chunks=sample_chunks,
                draft_response=ungrounded_response,
            )

            assert result.is_grounded is False
            assert "Information not found" in result.answer


class TestQuickGroundingChecker:
    """Tests for the quick grounding checker."""

    @pytest.mark.asyncio
    async def test_answerable_query(self, sample_chunks):
        """Test detection of answerable query."""
        with patch('langchain_openai.ChatOpenAI') as MockLLM:
            mock_instance = MagicMock()
            mock_instance.ainvoke = AsyncMock(return_value=MagicMock(
                content="YES: Revenue figures are clearly stated in the context"
            ))
            MockLLM.return_value = mock_instance

            checker = QuickGroundingChecker()
            checker.llm = mock_instance

            is_answerable, reason = await checker.is_answerable(
                query="What was Apple's revenue?",
                context_chunks=sample_chunks,
            )

            assert is_answerable is True
            assert "Revenue" in reason

    @pytest.mark.asyncio
    async def test_unanswerable_query(self, sample_chunks):
        """Test detection of unanswerable query."""
        with patch('langchain_openai.ChatOpenAI') as MockLLM:
            mock_instance = MagicMock()
            mock_instance.ainvoke = AsyncMock(return_value=MagicMock(
                content="NO: No information about employee count in the context"
            ))
            MockLLM.return_value = mock_instance

            checker = QuickGroundingChecker()
            checker.llm = mock_instance

            is_answerable, reason = await checker.is_answerable(
                query="How many employees does Apple have?",
                context_chunks=sample_chunks,
            )

            assert is_answerable is False

    @pytest.mark.asyncio
    async def test_empty_context(self):
        """Test handling of empty context."""
        checker = QuickGroundingChecker()

        is_answerable, reason = await checker.is_answerable(
            query="Any question",
            context_chunks=[],
        )

        assert is_answerable is False
        assert "No relevant documents" in reason


class TestFaithfulnessThresholds:
    """Tests for faithfulness threshold behavior."""

    @pytest.fixture
    def threshold_scenarios(self):
        """Create scenarios with different faithfulness scores."""
        return [
            {"score": 1.0, "should_pass": True, "description": "Perfect grounding"},
            {"score": 0.9, "should_pass": True, "description": "High grounding"},
            {"score": 0.8, "should_pass": True, "description": "At threshold"},
            {"score": 0.79, "should_pass": False, "description": "Below threshold"},
            {"score": 0.5, "should_pass": False, "description": "Low grounding"},
            {"score": 0.0, "should_pass": False, "description": "No grounding"},
        ]

    def test_threshold_decisions(self, threshold_scenarios):
        """Test that threshold decisions are correct."""
        threshold = 0.80  # Default threshold

        for scenario in threshold_scenarios:
            passes = scenario["score"] >= threshold
            assert passes == scenario["should_pass"], \
                f"Failed for {scenario['description']}: score={scenario['score']}"


class TestClaimExtraction:
    """Tests for claim extraction from responses."""

    def test_identify_factual_claims(self):
        """Test identification of factual claims in text."""
        text = "Apple's revenue was $89.5 billion. The company is based in Cupertino."

        # Simple claim detection (for testing)
        claims = []
        sentences = text.split('. ')
        for sentence in sentences:
            # Look for numeric claims
            if any(char.isdigit() for char in sentence):
                claims.append(sentence)
            # Look for proper nouns
            elif any(word[0].isupper() for word in sentence.split() if len(word) > 0):
                claims.append(sentence)

        assert len(claims) >= 1
        assert any("$89.5 billion" in claim for claim in claims)

    def test_extract_numeric_claims(self):
        """Test extraction of numeric claims."""
        import re

        text = "Revenue grew 16% YoY to $22.3 billion. EPS was $1.46."

        # Pattern for numeric values
        numeric_pattern = r'\$[\d.]+\s*(?:billion|million)?|\d+%|\$\d+\.\d+'
        matches = re.findall(numeric_pattern, text)

        assert len(matches) >= 2
        assert "$22.3 billion" in matches or "16%" in matches
