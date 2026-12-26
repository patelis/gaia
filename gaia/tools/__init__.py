"""GAIA agent tool roster exposing the 12 core tools with lazy initialization."""
from gaia.tools.basic import python_eval
from gaia.tools.dispatcher import read_file
from gaia.tools.media import analyze_image
from gaia.tools.rag import search_session_docs
from gaia.tools.web import (
    arxiv_search,
    duck_web_search,
    fetch_webpage,
    tavily_web_search,
    wiki_search,
    wikipedia_page_as_of,
    wikipedia_page_fetch,
    youtube_transcript,
)

ALL_TOOLS = [
    tavily_web_search,
    duck_web_search,
    wiki_search,
    wikipedia_page_fetch,
    wikipedia_page_as_of,
    arxiv_search,
    fetch_webpage,
    youtube_transcript,
    read_file,
    analyze_image,
    python_eval,
    search_session_docs,
]


def get_tools() -> list:
    """Return a fresh list of the 12 bound GAIA agent tools."""
    return list(ALL_TOOLS)


__all__ = [
    "tavily_web_search",
    "duck_web_search",
    "wiki_search",
    "wikipedia_page_fetch",
    "wikipedia_page_as_of",
    "arxiv_search",
    "fetch_webpage",
    "youtube_transcript",
    "read_file",
    "analyze_image",
    "python_eval",
    "search_session_docs",
    "ALL_TOOLS",
    "get_tools",
]
