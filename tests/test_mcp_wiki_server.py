"""Tests for the standalone FastMCP Wikipedia server (gaia/mcp_wiki_server.py)."""
import sys
import types
from unittest.mock import MagicMock

import pytest

import gaia.mcp_wiki_server as mcp_wiki_server


class _FakeFastMCP:
    """Minimal stand-in for mcp.server.fastmcp.FastMCP when mcp is not installed."""

    def __init__(self, name: str, host: str = "127.0.0.1", port: int = 8000):
        self.name = name
        self.host = host
        self.port = port
        self.tools = {}
        self.run = MagicMock()

    def tool(self):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return decorator


def _install_fake_mcp(monkeypatch):
    mcp_mod = types.ModuleType("mcp")
    server_mod = types.ModuleType("mcp.server")
    fastmcp_mod = types.ModuleType("mcp.server.fastmcp")
    fastmcp_mod.FastMCP = _FakeFastMCP
    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.server", server_mod)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fastmcp_mod)


class TestMcpWikiServer:
    def test_parse_args_defaults(self):
        args = mcp_wiki_server.parse_args([])
        assert args.transport == "stdio"
        assert args.host == "127.0.0.1"
        assert args.port == 8000

    def test_parse_args_streamable_http(self):
        args = mcp_wiki_server.parse_args(
            ["--transport", "streamable-http", "--host", "0.0.0.0", "--port", "9001"]
        )
        assert args.transport == "streamable-http"
        assert args.host == "0.0.0.0"
        assert args.port == 9001

    def test_create_server_registers_both_wikipedia_tools(self, monkeypatch):
        _install_fake_mcp(monkeypatch)
        monkeypatch.setattr(
            mcp_wiki_server,
            "_wikipedia_page_fetch_raw",
            lambda title: f"RAW FETCH: {title}",
        )
        monkeypatch.setattr(
            mcp_wiki_server,
            "_wikipedia_page_as_of_raw",
            lambda title, date: f"RAW SNAPSHOT: {title}@{date}",
        )

        server = mcp_wiki_server.create_server(host="127.0.0.1", port=8088)
        assert server.name == "gaia-wikipedia"
        assert server.host == "127.0.0.1"
        assert server.port == 8088
        assert set(server.tools.keys()) == {
            "wikipedia_page_fetch",
            "wikipedia_page_as_of",
        }
        assert server.tools["wikipedia_page_fetch"]("Alan Turing") == "RAW FETCH: Alan Turing"
        assert (
            server.tools["wikipedia_page_as_of"]("Alan Turing", "2023-07-31")
            == "RAW SNAPSHOT: Alan Turing@2023-07-31"
        )

    def test_missing_mcp_dependency_raises_helpful_import_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "mcp", None)
        monkeypatch.setitem(sys.modules, "mcp.server", None)
        monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", None)

        with pytest.raises(ImportError, match="mcp>=1.8.0"):
            mcp_wiki_server.create_server()

    def test_main_runs_server_with_cli_transport(self, monkeypatch):
        _install_fake_mcp(monkeypatch)
        fake_server = _FakeFastMCP("gaia-wikipedia", host="0.0.0.0", port=9000)
        monkeypatch.setattr(
            mcp_wiki_server,
            "create_server",
            MagicMock(return_value=fake_server),
        )

        mcp_wiki_server.main(
            ["--transport", "streamable-http", "--host", "0.0.0.0", "--port", "9000"]
        )
        mcp_wiki_server.create_server.assert_called_once_with(host="0.0.0.0", port=9000)
        fake_server.run.assert_called_once_with(transport="streamable-http")
