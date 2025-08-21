"""
Nexus LangGraph state machine.

Graph topology:
  START → researcher → tools → researcher → … → synthesizer → END

The `researcher` node binds Gemini 1.5 Flash to all available tools and runs
a standard ReAct loop.  When the model stops emitting tool calls, the
`route_after_researcher` conditional edge sends execution to `synthesizer`,
which calls the LLM a final time with structured output to produce the
research report JSON.

Session memory is persisted to SQLite via SqliteSaver; each request
passes a `thread_id` (= session_id) in the LangGraph config dict.
"""

from __future__ import annotations

import logging
import os
from typing import Annotated, Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from .prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Structured output schema (used by the synthesizer node)
# ---------------------------------------------------------------------------

class ResearchReport(BaseModel):
    summary: str = Field(description="Concise 2-4 sentence summary of all findings.")
    key_findings: list[str] = Field(
        description="Bullet-point list of the 5-10 most important facts discovered.",
        min_length=1,
    )
    sources: list[str] = Field(
        description="All URLs or named sources consulted during research.",
    )
    confidence_score: float = Field(
        description=(
            "Confidence in the findings on a 0.0–1.0 scale. "
            "High (0.8+) = multiple independent sources agree. "
            "Medium (0.5–0.8) = some gaps or mild disagreement. "
            "Low (<0.5) = single source or conflicting information."
        ),
        ge=0.0,
        le=1.0,
    )


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    tool_call_count: int
    final_report: Optional[dict[str, Any]]


# ---------------------------------------------------------------------------
# Node factories
# ---------------------------------------------------------------------------

def _make_researcher_node(llm_with_tools):
    async def researcher(state: ResearchState) -> dict:
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = await llm_with_tools.ainvoke(msgs)

        new_count = state.get("tool_call_count", 0)
        if getattr(response, "tool_calls", None):
            new_count += len(response.tool_calls)
            logger.info("tool_calls_issued: count=%d running_total=%d", len(response.tool_calls), new_count)

        return {"messages": [response], "tool_call_count": new_count}

    return researcher


def _make_synthesizer_node(synthesis_llm):
    async def synthesizer(state: ResearchState) -> dict:
        # Reconstruct a readable transcript for the synthesis LLM
        lines: list[str] = []
        for msg in state["messages"]:
            role = getattr(msg, "type", "unknown")
            content = getattr(msg, "content", "") or ""
            if isinstance(content, list):
                # Handle multi-part content (tool result blocks etc.)
                content = " ".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                )
            if content:
                lines.append(f"[{role.upper()}] {content[:1500]}")

        transcript = "\n\n".join(lines)

        synthesis_prompt = (
            f"Research query: {state['query']}\n\n"
            f"Research conversation transcript:\n{transcript}\n\n"
            "Based solely on the information gathered above, produce a structured "
            "research report. Be precise, cite your sources, and assign a realistic "
            "confidence score."
        )

        try:
            report: ResearchReport = await synthesis_llm.ainvoke(
                [HumanMessage(content=synthesis_prompt)]
            )
            return {"final_report": report.model_dump()}
        except Exception as exc:
            logger.error("synthesizer_failed: %s", exc)
            # Graceful fallback: return partial data
            return {
                "final_report": {
                    "summary": "Synthesis failed – see raw messages.",
                    "key_findings": [],
                    "sources": [],
                    "confidence_score": 0.0,
                }
            }

    return synthesizer


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _route_after_researcher(state: ResearchState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "synthesizer"


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def create_research_graph(tools: list, checkpointer: Any) -> Any:
    """
    Build and compile the Nexus LangGraph.

    Args:
        tools:        List of LangChain-compatible tool objects.
        checkpointer: A LangGraph checkpointer (e.g. AsyncSqliteSaver) that
                      the caller has already initialised and owns the lifecycle of.

    Returns:
        A compiled LangGraph application.
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.1,
        max_retries=3,
    )
    llm_with_tools = llm.bind_tools(tools)

    synthesis_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0,
        max_retries=3,
    ).with_structured_output(ResearchReport)

    tool_node = ToolNode(tools)

    graph = StateGraph(ResearchState)
    graph.add_node("researcher", _make_researcher_node(llm_with_tools))
    graph.add_node("tools", tool_node)
    graph.add_node("synthesizer", _make_synthesizer_node(synthesis_llm))

    graph.add_edge(START, "researcher")
    graph.add_conditional_edges(
        "researcher",
        _route_after_researcher,
        {"tools": "tools", "synthesizer": "synthesizer"},
    )
    graph.add_edge("tools", "researcher")
    graph.add_edge("synthesizer", END)

    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("Graph compiled — tools: %s", [t.name for t in tools])
    return compiled
