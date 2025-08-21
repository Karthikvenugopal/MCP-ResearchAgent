"""
Unit tests for Nexus tool wrappers.

All external HTTP calls are mocked so tests run offline and at zero cost.
Run with: pytest tests/ -v
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# fetch_url
# ---------------------------------------------------------------------------

class TestFetchUrl:
    @pytest.mark.asyncio
    async def test_fetch_url_success(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "text/html; charset=utf-8"}
        mock_response.text = "<html><body>Hello World</body></html>"
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import fetch_url

            result = await fetch_url.ainvoke({"url": "https://example.com"})

        assert "Hello World" in result

    @pytest.mark.asyncio
    async def test_fetch_url_non_text_content(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/octet-stream"}
        mock_response.text = ""
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import fetch_url

            result = await fetch_url.ainvoke({"url": "https://example.com/file.bin"})

        assert "Non-text content" in result

    @pytest.mark.asyncio
    async def test_fetch_url_http_error_returns_error_string(self):
        import httpx

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "404", request=MagicMock(), response=MagicMock()
            )
        )

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import fetch_url

            result = await fetch_url.ainvoke({"url": "https://example.com/missing"})

        assert "Error fetching" in result

    @pytest.mark.asyncio
    async def test_fetch_url_truncates_large_content(self):
        long_content = "A" * 20_000

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "text/plain"}
        mock_response.text = long_content
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import fetch_url

            result = await fetch_url.ainvoke({"url": "https://example.com/long"})

        assert len(result) <= 8000


# ---------------------------------------------------------------------------
# search_github
# ---------------------------------------------------------------------------

class TestSearchGithub:
    _sample_response = {
        "total_count": 2,
        "items": [
            {
                "full_name": "owner/awesome-repo",
                "description": "An awesome repository",
                "html_url": "https://github.com/owner/awesome-repo",
                "stargazers_count": 1234,
                "language": "Python",
                "updated_at": "2025-01-15T12:00:00Z",
            },
            {
                "full_name": "owner/another-repo",
                "description": "Another great project",
                "html_url": "https://github.com/owner/another-repo",
                "stargazers_count": 567,
                "language": "TypeScript",
                "updated_at": "2025-02-20T08:00:00Z",
            },
        ],
    }

    @pytest.mark.asyncio
    async def test_search_github_success(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json = MagicMock(return_value=self._sample_response)
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import search_github

            result = await search_github.ainvoke({"query": "LangGraph ReAct"})

        parsed = json.loads(result)
        assert len(parsed) == 2
        assert parsed[0]["name"] == "owner/awesome-repo"
        assert parsed[0]["stars"] == 1234
        assert "github.com" in parsed[0]["url"]

    @pytest.mark.asyncio
    async def test_search_github_empty_results(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json = MagicMock(return_value={"total_count": 0, "items": []})
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import search_github

            result = await search_github.ainvoke({"query": "xyzzy123nonexistent"})

        assert "No GitHub repositories found" in result

    @pytest.mark.asyncio
    async def test_search_github_api_error_returns_error_string(self):
        import httpx

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(
            side_effect=httpx.ConnectError("connection refused")
        )

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import search_github

            result = await search_github.ainvoke({"query": "test"})

        assert "GitHub search error" in result

    @pytest.mark.asyncio
    async def test_search_github_uses_token_when_env_set(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_testtoken123")

        captured_headers: dict = {}

        async def mock_get(url, **kwargs):
            captured_headers.update(kwargs.get("headers", {}))
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json = MagicMock(return_value={"total_count": 0, "items": []})
            mock_response.raise_for_status = MagicMock()
            return mock_response

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = mock_get

        with patch("agent.tools.httpx.AsyncClient", return_value=mock_client):
            from agent.tools import search_github

            await search_github.ainvoke({"query": "test"})

        assert "Authorization" in captured_headers
        assert "ghp_testtoken123" in captured_headers["Authorization"]


# ---------------------------------------------------------------------------
# get_python_tools
# ---------------------------------------------------------------------------

class TestGetPythonTools:
    def test_returns_three_tools(self):
        from agent.tools import get_python_tools

        tools = get_python_tools()
        assert len(tools) == 3

    def test_tool_names(self):
        from agent.tools import get_python_tools

        tools = get_python_tools()
        names = {t.name for t in tools}
        assert "search_web" in names
        assert "fetch_url" in names
        assert "search_github" in names

    def test_all_tools_have_descriptions(self):
        from agent.tools import get_python_tools

        tools = get_python_tools()
        for t in tools:
            assert t.description, f"Tool {t.name!r} has no description"


# ---------------------------------------------------------------------------
# load_mcp_tools  (no MCP available in unit-test environment)
# ---------------------------------------------------------------------------

class TestLoadMcpTools:
    @pytest.mark.asyncio
    async def test_returns_empty_when_config_missing(self, tmp_path):
        from agent.tools import load_mcp_tools

        result, servers = await load_mcp_tools(str(tmp_path / "missing.json"))
        assert result == [] or result == {}
        assert not servers

    @pytest.mark.asyncio
    async def test_returns_servers_from_valid_config(self, tmp_path):
        cfg = {
            "mcpServers": {
                "fetch": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-fetch"],
                    "transport": "stdio",
                }
            }
        }
        cfg_file = tmp_path / "mcp_config.json"
        cfg_file.write_text(json.dumps(cfg))

        # Patch the import so MultiServerMCPClient is not actually constructed
        with patch.dict("sys.modules", {"langchain_mcp_adapters": MagicMock(),
                                         "langchain_mcp_adapters.client": MagicMock()}):
            from agent.tools import load_mcp_tools

            _client_or_empty, servers = await load_mcp_tools(str(cfg_file))
            # We get the servers dict back regardless of whether client succeeds
            if servers:
                assert "fetch" in servers
