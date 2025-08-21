"""
Nexus FastAPI application.

Lifecycle:
  1. Startup: load MCP tools (filesystem + fetch servers via langchain-mcp-adapters 0.2.x),
     add Python-native tools, compile LangGraph.
  2. Each POST /research: invoke the graph with the session thread_id, return report.
  3. Shutdown: nothing special — MCP 0.2.x opens sessions per-call, no persistent conn.

All secrets come from environment variables (GOOGLE_API_KEY, GITHUB_TOKEN).
Logging is structured JSON via structlog.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent.graph import create_research_graph
from agent.tools import get_python_tools, load_mcp_tools
from api.models import ErrorResponse, HealthResponse, ResearchRequest, ResearchResponse

# ---------------------------------------------------------------------------
# Structured JSON logging
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logging.basicConfig(level=logging.INFO)
log = structlog.get_logger()

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

_app_state: dict[str, Any] = {
    "graph": None,
    "tools": [],
    "mcp_server_names": [],
}

MCP_CONFIG_PATH = os.getenv("MCP_CONFIG_PATH", "config/mcp_config.json")
DB_PATH = os.getenv("DB_PATH", "/tmp/nexus.db")


# ---------------------------------------------------------------------------
# Lifespan – startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("nexus_starting", mcp_config=MCP_CONFIG_PATH, db=DB_PATH)

    # MCP tools (langchain-mcp-adapters 0.2.x: async get_tools(), no persistent session)
    mcp_tools = await load_mcp_tools(MCP_CONFIG_PATH)
    if mcp_tools:
        import json
        try:
            raw = json.load(open(MCP_CONFIG_PATH))
            _app_state["mcp_server_names"] = list(raw.get("mcpServers", {}).keys())
        except Exception:
            pass

    python_tools = get_python_tools()
    all_tools = mcp_tools + python_tools

    log.info("tools_ready", total=len(all_tools), names=[t.name for t in all_tools])

    # AsyncSqliteSaver requires aiosqlite and must stay open for the app lifetime
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = create_research_graph(all_tools, checkpointer)
        _app_state["graph"] = graph
        _app_state["tools"] = all_tools
        log.info("nexus_ready")
        yield

    log.info("nexus_shutdown")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Nexus Research Agent",
    description=(
        "Autonomous research agent powered by LangGraph + Gemini 1.5 Flash. "
        "Integrates DuckDuckGo, web fetch, GitHub search, and MCP-backed "
        "filesystem / fetch servers. Zero paid APIs required."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request ID middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    structlog.contextvars.bind_contextvars(request_id=request_id)
    response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    structlog.contextvars.clear_contextvars()
    return response


# ---------------------------------------------------------------------------
# Exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    log.error("unhandled_exception", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="Internal server error", detail=str(exc)).model_dump(),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    """Liveness / readiness probe."""
    return HealthResponse(
        status="ok" if _app_state["graph"] is not None else "initialising",
        tools_loaded=len(_app_state["tools"]),
        mcp_servers=_app_state["mcp_server_names"],
    )


@app.post(
    "/research",
    response_model=ResearchResponse,
    tags=["research"],
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def research(req: ResearchRequest):
    """
    Submit a research query.  The agent autonomously searches the web,
    fetches URLs, queries GitHub, and synthesises a structured report.

    Pass the same **session_id** in follow-up requests to maintain
    conversational memory across multiple queries.
    """
    graph = _app_state.get("graph")
    if graph is None:
        raise HTTPException(status_code=503, detail="Agent is still initialising.")

    if not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GOOGLE_API_KEY environment variable is not set.",
        )

    log.info(
        "research_started",
        session_id=req.session_id,
        query=req.query[:120],
        max_iterations=req.max_iterations,
    )

    start_ts = time.monotonic()

    config = {
        "configurable": {"thread_id": req.session_id},
        "recursion_limit": req.max_iterations * 2,
    }

    initial_state = {
        "messages": [{"role": "human", "content": req.query}],
        "query": req.query,
        "tool_call_count": 0,
        "final_report": None,
    }

    try:
        final_state = await graph.ainvoke(initial_state, config=config)
    except Exception as exc:
        log.error("graph_invocation_failed", error=str(exc), session_id=req.session_id)
        raise HTTPException(status_code=500, detail=f"Research failed: {exc}")

    elapsed = time.monotonic() - start_ts
    report: dict = final_state.get("final_report") or {}

    if not report:
        raise HTTPException(
            status_code=500,
            detail="Agent completed but produced no final report.",
        )

    log.info(
        "research_completed",
        session_id=req.session_id,
        tool_calls=final_state.get("tool_call_count", 0),
        elapsed_s=round(elapsed, 2),
        confidence=report.get("confidence_score"),
    )

    return ResearchResponse(
        summary=report.get("summary", ""),
        key_findings=report.get("key_findings", []),
        sources=report.get("sources", []),
        confidence_score=report.get("confidence_score", 0.0),
        session_id=req.session_id,
        tool_calls_made=final_state.get("tool_call_count", 0),
        processing_time_seconds=round(elapsed, 2),
    )
