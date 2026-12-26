"""Standalone FastMCP server exposing Wikipedia fetch and historical snapshot tools.

Requires ``mcp>=1.8.0``. Run via stdio (default) or Streamable HTTP::

    python -m gaia.mcp_wiki_server --transport stdio
    python -m gaia.mcp_wiki_server --transport streamable-http --host 127.0.0.1 --port 8000
"""
import argparse
from typing import Sequence

from gaia.tools.web import _wikipedia_page_as_of_raw, _wikipedia_page_fetch_raw


def create_server(host: str = "127.0.0.1", port: int = 8000):
    """Build and configure the FastMCP Wikipedia server with its two tools."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package (mcp>=1.8.0) is required to run the Wikipedia MCP server. "
            "Install it with: pip install 'mcp>=1.8.0'"
        ) from exc

    server = FastMCP("gaia-wikipedia", host=host, port=port)

    @server.tool()
    def wikipedia_page_fetch(title: str) -> str:
        """Fetch a Wikipedia page by title, including body text, tables, and navbox links."""
        return _wikipedia_page_fetch_raw(title)

    @server.tool()
    def wikipedia_page_as_of(title: str, date: str) -> str:
        """Fetch a Wikipedia page as it existed at 23:59:59 UTC on YYYY-MM-DD."""
        return _wikipedia_page_as_of_raw(title, date)

    return server


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the standalone FastMCP Wikipedia server."""
    parser = argparse.ArgumentParser(
        description="Run the GAIA Wikipedia FastMCP server (requires mcp>=1.8.0)."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for streamable-http transport (default: 8000).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for the standalone FastMCP Wikipedia server."""
    args = parse_args(argv)
    server = create_server(host=args.host, port=args.port)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
