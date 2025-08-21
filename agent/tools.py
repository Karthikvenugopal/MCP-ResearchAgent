"""
MCP tool wrappers and pure-Python fallback tools for Nexus.

Load order:
  1. MCP servers (filesystem + fetch) via langchain-mcp-adapters 0.2.x
     - get_tools() is async; opens a fresh session per tool call (no persistent conn)
  2. Pure-Python tools: DuckDuckGo search, GitHub REST API, httpx fetch

All external calls use tenacity retry logic.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# Suppress the langchain-community sunset deprecation warning
warnings.filterwarnings(
    "ignore",
    message=".*langchain-community.*",
    category=DeprecationWarning,
)

from langchain_community.tools import DuckDuckGoSearchResults  # noqa: E402
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Retry decorators
# ---------------------------------------------------------------------------

_http_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)


# ---------------------------------------------------------------------------
# Fetch URL (httpx – used when MCP fetch server is unavailable)
# ---------------------------------------------------------------------------

@_http_retry
async def _do_fetch(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; NexusResearchBot/1.0; "
            "+https://github.com/nexus-agent)"
        )
    }
    async with httpx.AsyncClient(
        timeout=30.0, follow_redirects=True, headers=headers
    ) as client:
        response = await client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "text" not in content_type and "json" not in content_type:
            return f"[Non-text content at {url}: {content_type}]"
        return response.text[:8000]


@tool
async def fetch_url(url: str) -> str:
    """Fetch the full text content of a web page or document at the given URL.
    Returns up to 8 000 characters. Use this to read articles, documentation,
    or any web resource after finding it via search.

    Args:
        url: The fully-qualified URL to retrieve (must start with http/https).
    """
    try:
        return await _do_fetch(url)
    except Exception as exc:
        logger.warning("fetch_url failed", extra={"url": url, "error": str(exc)})
        return f"[Error fetching {url}: {exc}]"


# ---------------------------------------------------------------------------
# GitHub public search (no auth required; 60 req/hr unauthenticated)
# ---------------------------------------------------------------------------

@_http_retry
async def _do_github_search(query: str) -> dict[str, Any]:
    url = "https://api.github.com/search/repositories"
    params = {"q": query, "sort": "stars", "order": "desc", "per_page": 5}
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(url, params=params, headers=headers)
        r.raise_for_status()
        return r.json()


@tool
async def search_github(query: str) -> str:
    """Search GitHub for public repositories matching the query.
    Returns repository names, descriptions, star counts, and URLs.
    Useful for finding open-source implementations, libraries, or examples.

    Args:
        query: Search query string, e.g. "LangGraph ReAct agent Python".
    """
    try:
        data = await _do_github_search(query)
        items = data.get("items", [])
        if not items:
            return f"No GitHub repositories found for: {query!r}"
        results = [
            {
                "name": item["full_name"],
                "description": item.get("description") or "",
                "url": item["html_url"],
                "stars": item.get("stargazers_count", 0),
                "language": item.get("language") or "unknown",
                "updated_at": item.get("updated_at", ""),
            }
            for item in items[:5]
        ]
        return json.dumps(results, indent=2)
    except Exception as exc:
        logger.warning("search_github failed", extra={"query": query, "error": str(exc)})
        return f"[GitHub search error: {exc}]"


# ---------------------------------------------------------------------------
# DuckDuckGo web search (no API key)
# ---------------------------------------------------------------------------

def _make_ddg_tool() -> DuckDuckGoSearchResults:
    wrapper = DuckDuckGoSearchAPIWrapper(max_results=6)
    return DuckDuckGoSearchResults(
        api_wrapper=wrapper,
        name="search_web",
        description=(
            "Search the web using DuckDuckGo. Returns snippets, titles, and URLs "
            "for the most relevant results. Use this as the first step to discover "
            "sources for any research query.\n\nArgs:\n    query: The search query string."
        ),
    )


# ---------------------------------------------------------------------------
# MCP tool loader (langchain-mcp-adapters 0.2.x)
#
# In 0.2.x, MultiServerMCPClient.get_tools() is async and opens a fresh
# session per call — no persistent context manager needed.
# ---------------------------------------------------------------------------

async def load_mcp_tools(mcp_config_path: str) -> list:
    """
    Load tools from MCP servers defined in mcp_config.json.

    Returns a (possibly empty) list of LangChain-compatible tools.
    Falls back gracefully if langchain-mcp-adapters is unavailable,
    if Node.js is not installed, or if the config file is missing.
    """
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient  # type: ignore
    except ImportError:
        logger.warning("langchain-mcp-adapters not installed; MCP tools disabled")
        return []

    try:
        with open(mcp_config_path) as fh:
            raw = json.load(fh)
        servers: dict = raw.get("mcpServers", {})
        if not servers:
            return []

        client = MultiServerMCPClient(servers)
        tools = await client.get_tools()
        logger.info("MCP tools loaded: %d tools from servers: %s", len(tools), list(servers.keys()))
        return tools

    except FileNotFoundError:
        logger.warning("MCP config not found: %s", mcp_config_path)
        return []
    except Exception as exc:
        logger.warning("MCP tool load failed (will use Python fallbacks): %s", exc)
        return []


# ---------------------------------------------------------------------------
# Always-available Python-native tools
# ---------------------------------------------------------------------------

def get_python_tools() -> list:
    """Return the always-available Python-native tools."""
    return [
        _make_ddg_tool(),
        fetch_url,
        search_github,
    ]
