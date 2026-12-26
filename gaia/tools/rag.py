"""Session document retrieval tool for querying large ingested documents."""
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool

from gaia.session_rag import SessionDocStore


@tool
def search_session_docs(
    query: str,
    doc_id: str | None = None,
    top_k: int = 5,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Search documents stored in the current session's ephemeral document store.

    Use this tool whenever a web page, Wikipedia article, PDF, document, or
    transcript returned a Document Receipt with a ``doc_id`` instead of full text.

    Args:
        query: Targeted keywords, names, dates, or phrases to look up.
        doc_id: Optional document identifier (e.g. ``"doc_1"``) to restrict
            search to a single stored document. Omit to search across all stored
            documents in the session.
        top_k: Maximum number of matching chunks to return (default 5).

    Returns:
        Formatted matching passages with ``[doc_id#chunk_idx | Heading]`` headers,
        or a helpful message if no passages match or the store is empty.
    """
    configurable = (config or {}).get("configurable") or {}
    store = configurable.get("session_store")
    if not isinstance(store, SessionDocStore):
        return "Session document store is not available for this run."
    return store.search(query=query, doc_id=doc_id, top_k=top_k)
