"""LLM-as-a-Judge agent for validating response grounding using LangGraph."""

from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from ..models import Chunk, GeneratedResponse
from ..utils.config import get_settings


class GroundingState(TypedDict):
    """State for the grounding validation workflow."""

    query: str
    context_chunks: list[Chunk]
    draft_response: str
    claims: list[dict[str, Any]]
    grounded_claims: list[dict[str, Any]]
    ungrounded_claims: list[str]
    faithfulness_score: float
    is_grounded: bool
    final_response: str


class GroundingAgent:
    """
    LangGraph-based agent for validating response grounding.

    Workflow:
    1. Extract claims from the draft response
    2. Verify each claim against the context
    3. Calculate faithfulness score
    4. Return validated response or "Information not found"
    """

    SYSTEM_PROMPT = """You are a financial research validation expert.
Your job is to ensure all claims in responses are fully supported by the provided context.
Be strict - if information is not explicitly stated in the context, mark it as ungrounded.
Financial accuracy is critical for institutional investors."""

    def __init__(self):
        """Initialize the grounding agent."""
        self.settings = get_settings()

        self.llm = ChatOpenAI(
            model=self.settings.trust.grounding_model,
            temperature=0,
            api_key=self.settings.openai_api_key,
        )

        self.threshold = self.settings.trust.faithfulness_threshold

        # Build the LangGraph workflow
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile()

    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph state machine for grounding validation."""
        workflow = StateGraph(GroundingState)

        # Add nodes
        workflow.add_node("extract_claims", self._extract_claims)
        workflow.add_node("verify_claims", self._verify_claims)
        workflow.add_node("calculate_score", self._calculate_score)
        workflow.add_node("generate_final", self._generate_final_response)

        # Define edges
        workflow.set_entry_point("extract_claims")
        workflow.add_edge("extract_claims", "verify_claims")
        workflow.add_edge("verify_claims", "calculate_score")
        workflow.add_edge("calculate_score", "generate_final")
        workflow.add_edge("generate_final", END)

        return workflow

    async def validate(
        self,
        query: str,
        context_chunks: list[Chunk],
        draft_response: str,
    ) -> GeneratedResponse:
        """
        Validate a draft response against the context.

        Args:
            query: Original user query
            context_chunks: Retrieved context chunks
            draft_response: Draft response to validate

        Returns:
            Validated GeneratedResponse
        """
        initial_state: GroundingState = {
            "query": query,
            "context_chunks": context_chunks,
            "draft_response": draft_response,
            "claims": [],
            "grounded_claims": [],
            "ungrounded_claims": [],
            "faithfulness_score": 0.0,
            "is_grounded": False,
            "final_response": "",
        }

        # Run the workflow
        final_state = await self.app.ainvoke(initial_state)

        return GeneratedResponse(
            answer=final_state["final_response"],
            citations=[],  # Citations added by CitationLinker
            faithfulness_score=final_state["faithfulness_score"],
            is_grounded=final_state["is_grounded"],
            source_chunks=context_chunks,
            query=query,
        )

    def validate_sync(
        self,
        query: str,
        context_chunks: list[Chunk],
        draft_response: str,
    ) -> GeneratedResponse:
        """Synchronous version of validate."""
        import asyncio
        return asyncio.run(self.validate(query, context_chunks, draft_response))

    async def _extract_claims(self, state: GroundingState) -> dict[str, Any]:
        """Extract factual claims from the draft response."""
        prompt = f"""Extract all factual claims from this response about financial research.
Return each claim as a separate line, numbered.
Focus on specific facts: numbers, dates, percentages, recommendations, analyst opinions.

Response to analyze:
{state['draft_response']}

Format:
1. [claim]
2. [claim]
...

If the response is a simple acknowledgment or has no factual claims, return "NO_CLAIMS"."""

        response = await self.llm.ainvoke([
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        claims_text = response.content
        claims = []

        if "NO_CLAIMS" not in claims_text:
            lines = claims_text.strip().split('\n')
            for line in lines:
                # Remove numbering and clean
                claim = line.strip()
                if claim and claim[0].isdigit():
                    claim = claim.split('.', 1)[-1].strip()
                if claim:
                    claims.append({"text": claim, "verified": False, "evidence": None})

        return {"claims": claims}

    async def _verify_claims(self, state: GroundingState) -> dict[str, Any]:
        """Verify each claim against the context."""
        if not state["claims"]:
            return {
                "grounded_claims": [],
                "ungrounded_claims": [],
            }

        context_text = "\n\n---\n\n".join([
            f"[Source: {chunk.metadata.filename}, Page {chunk.page_number}]\n{chunk.content}"
            for chunk in state["context_chunks"]
        ])

        grounded = []
        ungrounded = []

        for claim in state["claims"]:
            is_grounded, evidence = await self._verify_single_claim(
                claim["text"], context_text
            )

            if is_grounded:
                claim["verified"] = True
                claim["evidence"] = evidence
                grounded.append(claim)
            else:
                ungrounded.append(claim["text"])

        return {
            "grounded_claims": grounded,
            "ungrounded_claims": ungrounded,
        }

    async def _verify_single_claim(
        self,
        claim: str,
        context: str,
    ) -> tuple[bool, str | None]:
        """Verify a single claim against the context."""
        prompt = f"""Determine if this claim is directly supported by the context.
Be strict - the information must be explicitly stated or directly inferable.

Claim: {claim}

Context:
{context}

Respond with exactly:
SUPPORTED: [quote from context that supports this]
or
NOT_SUPPORTED: [reason why]"""

        response = await self.llm.ainvoke([
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        result = response.content.strip()

        if result.startswith("SUPPORTED:"):
            evidence = result.replace("SUPPORTED:", "").strip()
            return True, evidence
        else:
            return False, None

    async def _calculate_score(self, state: GroundingState) -> dict[str, Any]:
        """Calculate the faithfulness score."""
        total_claims = len(state["claims"])

        if total_claims == 0:
            # No factual claims - consider it grounded
            return {
                "faithfulness_score": 1.0,
                "is_grounded": True,
            }

        grounded_count = len(state["grounded_claims"])
        score = grounded_count / total_claims

        return {
            "faithfulness_score": score,
            "is_grounded": score >= self.threshold,
        }

    async def _generate_final_response(self, state: GroundingState) -> dict[str, Any]:
        """Generate the final validated response."""
        if not state["is_grounded"]:
            # Response failed grounding check
            if state["ungrounded_claims"]:
                return {
                    "final_response": (
                        "Information not found in the research database. "
                        "The available documents do not contain sufficient information "
                        "to answer this query with confidence."
                    )
                }
            else:
                return {
                    "final_response": (
                        "Information not found in the research database."
                    )
                }

        # Response is grounded - return the draft (will be enhanced with citations)
        return {"final_response": state["draft_response"]}


class QuickGroundingChecker:
    """
    Lightweight grounding checker for simple validation.

    Use this for quick checks without the full LangGraph workflow.
    """

    def __init__(self):
        """Initialize the quick checker."""
        self.settings = get_settings()
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",  # Faster model for quick checks
            temperature=0,
            api_key=self.settings.openai_api_key,
        )

    async def is_answerable(
        self,
        query: str,
        context_chunks: list[Chunk],
    ) -> tuple[bool, str]:
        """
        Quick check if a query can be answered from the context.

        Args:
            query: User query
            context_chunks: Retrieved context

        Returns:
            Tuple of (is_answerable, reason)
        """
        if not context_chunks:
            return False, "No relevant documents found"

        context_text = "\n\n".join([chunk.content for chunk in context_chunks[:5]])

        prompt = f"""Can this question be answered from the provided context?
Be conservative - only say YES if the answer is clearly in the context.

Question: {query}

Context:
{context_text}

Respond with exactly:
YES: [brief reason]
or
NO: [what's missing]"""

        response = await self.llm.ainvoke([HumanMessage(content=prompt)])
        result = response.content.strip()

        if result.startswith("YES"):
            return True, result.replace("YES:", "").strip()
        else:
            return False, result.replace("NO:", "").strip()
