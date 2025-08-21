from __future__ import annotations

import uuid
from typing import Optional

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The research question or topic to investigate.",
        examples=["What are the latest breakthroughs in quantum error correction?"],
    )
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description=(
            "Conversation session identifier. Reuse the same ID across requests "
            "to maintain conversational memory within a session."
        ),
    )
    max_iterations: int = Field(
        default=12,
        ge=3,
        le=30,
        description="Maximum number of LLM + tool-call iterations before forced synthesis.",
    )


class ResearchResponse(BaseModel):
    summary: str = Field(description="Concise summary of all research findings.")
    key_findings: list[str] = Field(description="Ordered list of key facts discovered.")
    sources: list[str] = Field(description="All URLs and named sources consulted.")
    confidence_score: float = Field(
        description="Confidence in findings on a 0.0–1.0 scale.",
        ge=0.0,
        le=1.0,
    )
    session_id: str = Field(description="Echo of the session ID for follow-up queries.")
    tool_calls_made: int = Field(description="Total number of tool calls executed.")
    processing_time_seconds: float = Field(
        description="Wall-clock time taken to produce the report."
    )


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    tools_loaded: int = 0
    mcp_servers: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    session_id: Optional[str] = None
